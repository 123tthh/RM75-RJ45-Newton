# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/newton-manager-abstraction.md
# /home/gtk/newton_rm75_ws/external/IsaacLab/source/isaaclab_contrib/isaaclab_contrib/coupling/coupler.py
# /home/gtk/newton_rm75_ws/external/IsaacLab/source/isaaclab_contrib/isaaclab_contrib/coupling/coupler_cfg.py
# /home/gtk/newton_rm75_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/physics/newton_manager.py
# /home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/lib/python3.12/site-packages/newton/_src/solvers/mujoco/solver_mujoco.py
# /home/gtk/Downloads/CODEX_RM75_RJ45_CONNECTOR_TO_VBD_REFACTOR.md
"""RJ45-specific proxy coupler configuration.

The upstream generic coupler intentionally rejects joints whose parent and
child are owned by different entries. A rod cable root is the narrow exception
required here: its parent is an MJWarp body exposed as a VBD proxy, while its
child and cable constraints are owned by VBD.
"""

from __future__ import annotations

from dataclasses import MISSING
import re

import torch
import warp as wp
from isaaclab.physics import PhysicsManager
from isaaclab.utils.configclass import configclass
from isaaclab_contrib.coupling import CouplerProxyCfg, CouplerProxyMappingCfg
from isaaclab_contrib.coupling.coupler import NewtonCouplerManager
from isaaclab_newton.physics.vbd_manager_cfg import VBDSolverCfg
from isaaclab_newton.physics import NewtonManager
from newton import Contacts, Control, Model, State
from newton.solvers import SolverMuJoCo


@wp.kernel
def _clamp_rj45_proxy_feedback(
    coupling_wrenches: wp.array(dtype=wp.spatial_vector),
    root_body_mask: wp.array(dtype=wp.int32),
    root_force_limit: float,
    root_torque_limit: float,
    contact_force_limit: float,
    contact_torque_limit: float,
):
    """Bound harvested VBD feedback before its next MJWarp application."""
    body_id = wp.tid()
    wrench = coupling_wrenches[body_id]
    force = wp.spatial_top(wrench)
    torque = wp.spatial_bottom(wrench)
    force_limit = contact_force_limit
    torque_limit = contact_torque_limit
    if root_body_mask[body_id] != 0:
        force_limit = root_force_limit
        torque_limit = root_torque_limit
    force_norm = wp.length(force)
    torque_norm = wp.length(torque)
    if force_norm > force_limit:
        force = force * (force_limit / force_norm)
    if torque_norm > torque_limit:
        torque = torque * (torque_limit / torque_norm)
    coupling_wrenches[body_id] = wp.spatial_vector(force, torque)


@wp.kernel
def _harvest_rj45_connector_socket_contact_wrenches(
    rigid_contact_count: wp.array(dtype=wp.int32),
    rigid_contact_shape0: wp.array(dtype=wp.int32),
    rigid_contact_shape1: wp.array(dtype=wp.int32),
    rigid_contact_point0: wp.array(dtype=wp.vec3),
    rigid_contact_point1: wp.array(dtype=wp.vec3),
    rigid_contact_force: wp.array(dtype=wp.vec3),
    shape_body: wp.array(dtype=wp.int32),
    shape_to_root_body: wp.array(dtype=wp.int32),
    socket_shape_mask: wp.array(dtype=wp.int32),
    body_com: wp.array(dtype=wp.vec3),
    body_q: wp.array(dtype=wp.transform),
    out_root_wrenches: wp.array(dtype=wp.spatial_vector),
):
    """Sum only plug/latch-vs-socket contact loads at the gripper mount.

    VBD's generic proxy harvest appends the cross-entry fixed-joint reaction
    after contact harvesting.  That reaction is needed internally to enforce
    the proxy joint but is not an external socket load.  This kernel consumes
    the already-solved per-contact wrench instead and maps it to the root body
    through virtual work about that body's COM.
    """
    contact_id = wp.tid()
    if contact_id >= rigid_contact_count[0]:
        return
    shape0 = rigid_contact_shape0[contact_id]
    shape1 = rigid_contact_shape1[contact_id]
    if (
        shape0 < 0
        or shape1 < 0
        or shape0 >= shape_to_root_body.shape[0]
        or shape1 >= shape_to_root_body.shape[0]
    ):
        return

    root_body = int(-1)
    connector_body = int(-1)
    contact_point_local = wp.vec3(0.0)
    contact_force_world = wp.vec3(0.0)
    if shape_to_root_body[shape0] >= 0 and socket_shape_mask[shape1] != 0:
        root_body = shape_to_root_body[shape0]
        connector_body = shape_body[shape0]
        contact_point_local = rigid_contact_point0[contact_id]
        contact_force_world = -rigid_contact_force[contact_id]
    elif shape_to_root_body[shape1] >= 0 and socket_shape_mask[shape0] != 0:
        root_body = shape_to_root_body[shape1]
        connector_body = shape_body[shape1]
        contact_point_local = rigid_contact_point1[contact_id]
        contact_force_world = rigid_contact_force[contact_id]
    else:
        return

    if root_body < 0 or connector_body < 0:
        return
    contact_point_world = wp.transform_point(body_q[connector_body], contact_point_local)
    root_com_world = wp.transform_point(body_q[root_body], body_com[root_body])
    contact_torque_world = wp.cross(contact_point_world - root_com_world, contact_force_world)
    wp.atomic_add(
        out_root_wrenches,
        root_body,
        wp.spatial_vector(contact_force_world, contact_torque_world),
    )


@wp.kernel
def _replace_rj45_root_feedback_from_contact(
    coupling_wrenches: wp.array(dtype=wp.spatial_vector),
    root_body_mask: wp.array(dtype=wp.int32),
    root_contact_wrenches: wp.array(dtype=wp.spatial_vector),
):
    """Replace root entries only; cable/latch feedback remains relaxed."""
    body_id = wp.tid()
    if root_body_mask[body_id] != 0:
        coupling_wrenches[body_id] = root_contact_wrenches[body_id]


@wp.kernel
def _apply_official_rj45_latch_pd_drive(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_f: wp.array(dtype=wp.spatial_vector),
    body_mass: wp.array(dtype=float),
    targets_w: wp.array(dtype=wp.vec3),
    active: wp.array(dtype=wp.int32),
    plug_body_ids: wp.array(dtype=wp.int32),
    latch_body_ids: wp.array(dtype=wp.int32),
    stiffness: float,
    damping: float,
    gravity: wp.vec3,
):
    """Copy the official RJ45 gizmo's persistent plug/latch PD load.

    This is deliberately a *world-space force* rather than another arm pose
    target.  When the socket shoulder arrests the plug, the target error
    remains present at the next VBD substep and therefore supplies the load
    that bends the official one-hinge latch.  The smoke script enables it
    only for the deterministic approach/withdrawal latch-cycle check.
    """
    env_id = wp.tid()
    plug_id = plug_body_ids[env_id]
    latch_id = latch_body_ids[env_id]

    # Match example_contacts_rj45_plug.py: plug/latch weight is cancelled so
    # the PD target, contact force, and passive latch spring are the only
    # contributors to latch motion.  The official kernel applies this
    # cancellation every VBD substep, not merely while its gizmo is actively
    # pulling.  Keeping it unconditional is essential here: the project's
    # numerically dense latch otherwise rotates under gravity into its -0.2
    # rad limit before it reaches the socket shoulder.  The cable remains
    # unaffected and continues to sag under gravity.
    plug_mass = body_mass[plug_id]
    latch_mass = body_mass[latch_id]
    wp.atomic_add(body_f, plug_id, wp.spatial_vector(-gravity * plug_mass, wp.vec3(0.0)))
    wp.atomic_add(body_f, latch_id, wp.spatial_vector(-gravity * latch_mass, wp.vec3(0.0)))

    if active[env_id] == 0:
        return

    target = targets_w[env_id]
    plug_pos = wp.transform_get_translation(body_q[plug_id])
    plug_vel = wp.spatial_top(body_qd[plug_id])
    plug_multiplier = 10.0 + plug_mass
    plug_force = plug_multiplier * (stiffness * (target - plug_pos) - damping * plug_vel)
    wp.atomic_add(body_f, plug_id, wp.spatial_vector(plug_force, wp.vec3(0.0)))

    # The official scene applies the matching translational acceleration to
    # the latch body.  Its plug uses a deliberately enormous numerical mass,
    # so that term is small.  This coupled task intentionally retains a
    # physical 5-g plug and a numerically heavy 62-g latch for stable D6 and
    # cable dynamics; blindly applying ``m_latch / m_plug`` would turn an
    # 8-N plug load into a >100-N *latch* load.  The passive hinge already
    # transports the latch with the plug, so retain the official companion
    # term only in the mass regime for which it is defined.
    if plug_mass >= latch_mass:
        latch_vel = wp.spatial_top(body_qd[latch_id])
        spring_accel = (target - plug_pos) * (plug_multiplier * stiffness / plug_mass)
        latch_force = spring_accel * latch_mass - latch_vel * ((10.0 + latch_mass) * damping)
        wp.atomic_add(body_f, latch_id, wp.spatial_vector(latch_force, wp.vec3(0.0)))


@configclass
class Rj45VBDSolverCfg(VBDSolverCfg):
    """Expose SolverVBD rigid-contact fields verified in the installed API."""

    rigid_contact_hard: bool = False
    rigid_avbd_contact_alpha: float | None = 0.0
    rigid_body_contact_buffer_size: int = 512


@configclass
class Rj45ProxyMappingCfg(CouplerProxyMappingCfg):
    """Expose feedback relaxation fields supported by installed SolverCoupledProxy."""

    proxy_relaxation: float = 1.0
    proxy_relaxation_mode: str = "fixed"
    proxy_relaxation_min: float = 0.1
    proxy_relaxation_max: float = 1.0


@configclass
class Rj45CoupledSolverCfg(CouplerProxyCfg):
    """Proxy coupler that assigns the plug-root cross-entry joint to VBD."""

    class_type: type[NewtonCouplerManager] | str = (
        "rm75_rj45_coupled.physics.coupled_cfg:NewtonRj45CoupledManager"
    )
    connector_entry_name: str = "connector"
    plug_root_joint_label: str = MISSING
    plug_root_feedback_force_limit_n: float = 60.0
    plug_root_feedback_torque_limit_nm: float = 6.0
    connector_contact_feedback_force_limit_n: float = 0.25
    connector_contact_feedback_torque_limit_nm: float = 0.025
    plug_root_unrelaxed_feedback: bool = False
    """Restore raw VBD plug-root feedback while retaining relaxed cable/latch feedback."""


class NewtonRj45CoupledManager(NewtonCouplerManager):
    """Allow exactly one declared gripper-proxy-to-plug root joint."""

    _rj45_root_body_mask: wp.array | None = None
    _rj45_connector_shape_to_root: wp.array | None = None
    _rj45_socket_shape_mask: wp.array | None = None
    _rj45_root_contact_wrenches: wp.array | None = None
    _rj45_feedback_limits: tuple[float, float, float, float] = (60.0, 6.0, 0.25, 0.025)
    _rj45_root_unrelaxed_feedback: bool = False
    # Smoke-only reproduction of the official RJ45 example's gizmo force.
    # These arrays are indexed by world, not by global Newton body id.
    _official_latch_pd_targets_w: wp.array | None = None
    _official_latch_pd_active: wp.array | None = None
    _official_latch_pd_plug_ids: wp.array | None = None
    _official_latch_pd_latch_ids: wp.array | None = None
    _official_latch_pd_stiffness: float = 50.0
    _official_latch_pd_damping: float = 10.0
    _official_latch_pd_gravity: wp.vec3 | None = None

    @classmethod
    def _build_solver(cls, model: Model, solver_cfg: Rj45CoupledSolverCfg) -> None:
        """Build the upstream proxy solver and cache the per-world plug roots."""
        super()._build_solver(model, solver_cfg)
        root_joint_ids = [
            joint_id
            for joint_id, label in enumerate(model.joint_label)
            if str(label).rsplit("/", 1)[-1] == solver_cfg.plug_root_joint_label
        ]
        root_parent_ids = {
            int(model.joint_parent.numpy()[joint_id])
            for joint_id in root_joint_ids
        }
        root_mask = [int(body_id in root_parent_ids) for body_id in range(int(model.body_count))]
        cls._rj45_root_body_mask = wp.array(root_mask, dtype=wp.int32, device=model.device)
        if len(root_joint_ids) != int(model.world_count):
            raise RuntimeError(
                "[TD.3 self-check] Expected one D6 plug-root joint per world, got "
                f"{len(root_joint_ids)} for {model.world_count} worlds: {root_joint_ids}"
            )
        if not all(root_mask[parent_id] == 1 for parent_id in root_parent_ids):
            raise RuntimeError(
                "[TD.3 self-check] _rj45_root_body_mask does not cover every D6 "
                "plug-root parent"
            )
        root_parent_by_env: dict[int, int] = {}
        for joint_id in root_joint_ids:
            child_id = int(model.joint_child.numpy()[joint_id])
            child_label = str(model.body_label[child_id])
            match = re.search(r"env_(\d+)", child_label)
            if match is None:
                raise RuntimeError(f"Could not determine plug-root world from body label {child_label!r}")
            root_parent_by_env[int(match.group(1))] = int(model.joint_parent.numpy()[joint_id])
        if len(root_parent_by_env) != int(model.world_count):
            raise RuntimeError(
                "Expected one plug-root parent per world, got "
                f"{root_parent_by_env} for {model.world_count} worlds"
            )
        shape_to_root = [-1] * int(model.shape_count)
        socket_shape_mask = [0] * int(model.shape_count)
        for shape_id, label in enumerate(model.shape_label):
            label_text = str(label)
            label_lower = label_text.lower()
            if "socket" in label_lower:
                socket_shape_mask[shape_id] = 1
            if "rj45_plug" not in label_lower and "rj45_latch" not in label_lower:
                continue
            match = re.search(r"env_(\d+)", label_text)
            if match is None:
                raise RuntimeError(f"Could not determine connector-shape world from {label_text!r}")
            shape_to_root[shape_id] = root_parent_by_env[int(match.group(1))]
        if not any(socket_shape_mask):
            raise RuntimeError("No socket collision shapes found for contact-only root feedback")
        if not any(root_id >= 0 for root_id in shape_to_root):
            raise RuntimeError("No plug/latch collision shapes found for contact-only root feedback")
        cls._rj45_connector_shape_to_root = wp.array(shape_to_root, dtype=wp.int32, device=model.device)
        cls._rj45_socket_shape_mask = wp.array(socket_shape_mask, dtype=wp.int32, device=model.device)
        cls._rj45_root_contact_wrenches = wp.zeros(
            int(model.body_count), dtype=wp.spatial_vector, device=model.device
        )
        cls._rj45_feedback_limits = (
            float(solver_cfg.plug_root_feedback_force_limit_n),
            float(solver_cfg.plug_root_feedback_torque_limit_nm),
            float(solver_cfg.connector_contact_feedback_force_limit_n),
            float(solver_cfg.connector_contact_feedback_torque_limit_nm),
        )
        cls._rj45_root_unrelaxed_feedback = bool(solver_cfg.plug_root_unrelaxed_feedback)

        plug_body_by_env: dict[int, int] = {}
        latch_body_by_env: dict[int, int] = {}
        for body_id, label in enumerate(model.body_label):
            label_text = str(label)
            match = re.search(r"rj45_(plug|latch)_env_(\d+)", label_text)
            if match is None:
                continue
            kind, env_text = match.groups()
            destination = plug_body_by_env if kind == "plug" else latch_body_by_env
            destination[int(env_text)] = body_id
        expected_envs = set(range(int(model.world_count)))
        if set(plug_body_by_env) != expected_envs or set(latch_body_by_env) != expected_envs:
            raise RuntimeError(
                "Official latch PD drive requires one labelled plug and latch per world; got "
                f"plug={plug_body_by_env}, latch={latch_body_by_env}."
            )
        cls._official_latch_pd_targets_w = wp.zeros(
            int(model.world_count), dtype=wp.vec3, device=model.device
        )
        cls._official_latch_pd_active = wp.zeros(
            int(model.world_count), dtype=wp.int32, device=model.device
        )
        cls._official_latch_pd_plug_ids = wp.array(
            [plug_body_by_env[env_id] for env_id in range(int(model.world_count))],
            dtype=wp.int32,
            device=model.device,
        )
        cls._official_latch_pd_latch_ids = wp.array(
            [latch_body_by_env[env_id] for env_id in range(int(model.world_count))],
            dtype=wp.int32,
            device=model.device,
        )
        gravity = model.gravity.numpy()[0]
        cls._official_latch_pd_gravity = wp.vec3(float(gravity[0]), float(gravity[1]), float(gravity[2]))

    @classmethod
    def _step_solver(
        cls,
        state_0: State,
        state_1: State,
        control: Control,
        contacts: Contacts | None,
        substep_dt: float,
    ) -> None:
        """Step both entries, inject raw socket-contact feedback, then cap it.

        Upstream has completed VBD's contact and joint harvest plus its
        fixed-relaxation blend here.  Root entries are replaced only with the
        separately reconstructed plug/latch-vs-socket contact wrench; the VBD
        fixed-joint correction is intentionally excluded.
        """
        if (
            cls._official_latch_pd_targets_w is not None
            and cls._official_latch_pd_active is not None
            and cls._official_latch_pd_plug_ids is not None
            and cls._official_latch_pd_latch_ids is not None
            and cls._official_latch_pd_gravity is not None
            and state_0.body_f is not None
        ):
            # This has to precede ``super``: SolverCoupledProxy distributes the
            # global body-force input into its VBD entry at the beginning of
            # every coupled substep.  Adding it afterwards would miss the
            # current solve and recreate the stale/lagged control problem.
            wp.launch(
                _apply_official_rj45_latch_pd_drive,
                dim=cls._official_latch_pd_active.shape[0],
                inputs=[
                    state_0.body_q,
                    state_0.body_qd,
                    state_0.body_f,
                    NewtonManager.get_model().body_mass,
                    cls._official_latch_pd_targets_w,
                    cls._official_latch_pd_active,
                    cls._official_latch_pd_plug_ids,
                    cls._official_latch_pd_latch_ids,
                    cls._official_latch_pd_stiffness,
                    cls._official_latch_pd_damping,
                    cls._official_latch_pd_gravity,
                ],
                device=NewtonManager.get_model().device,
            )
        super()._step_solver(state_0, state_1, control, contacts, substep_dt)
        if (
            cls._rj45_root_body_mask is None
            or cls._rj45_connector_shape_to_root is None
            or cls._rj45_socket_shape_mask is None
            or cls._rj45_root_contact_wrenches is None
        ):
            return
        for mapping in getattr(NewtonManager._solver, "_proxy_mappings", ()):
            if mapping.coupling_forces is None:
                continue
            if (
                cls._rj45_root_unrelaxed_feedback
            ):
                connector_contacts = NewtonManager._solver.get_proxy_contacts("robot", "connector")
                if connector_contacts is None:
                    raise RuntimeError("Contact-only root feedback requires robot-to-connector proxy contacts")
                cls._rj45_root_contact_wrenches.zero_()
                wp.launch(
                    _harvest_rj45_connector_socket_contact_wrenches,
                    dim=int(connector_contacts.rigid_contact_max),
                    inputs=[
                        connector_contacts.rigid_contact_count,
                        connector_contacts.rigid_contact_shape0,
                        connector_contacts.rigid_contact_shape1,
                        connector_contacts.rigid_contact_point0,
                        connector_contacts.rigid_contact_point1,
                        connector_contacts.rigid_contact_force,
                        NewtonManager.get_model().shape_body,
                        cls._rj45_connector_shape_to_root,
                        cls._rj45_socket_shape_mask,
                        NewtonManager.get_model().body_com,
                        state_1.body_q,
                        cls._rj45_root_contact_wrenches,
                    ],
                    device=NewtonManager.get_model().device,
                )
                wp.launch(
                    _replace_rj45_root_feedback_from_contact,
                    dim=int(mapping.coupling_forces.shape[0]),
                    inputs=[
                        mapping.coupling_forces,
                        cls._rj45_root_body_mask,
                        cls._rj45_root_contact_wrenches,
                    ],
                    device=NewtonManager.get_model().device,
                )
            wp.launch(
                _clamp_rj45_proxy_feedback,
                dim=int(mapping.coupling_forces.shape[0]),
                inputs=[
                    mapping.coupling_forces,
                    cls._rj45_root_body_mask,
                    *cls._rj45_feedback_limits,
                ],
                device=NewtonManager.get_model().device,
            )

    @classmethod
    def _reset_solver_internals(cls, world_mask: wp.array | None) -> None:
        """Reset coupled buffers and synchronize nested MJWarp coordinates once.

        Isaac Lab deliberately calls ``reset(..., flags=0)`` so an environment's
        authored reset pose is not replaced by the model defaults.  With a nested
        ``SolverMuJoCo(update_data_interval=0)``, that also skips the normal
        state-to-``qpos`` synchronization.  The first solve would consequently
        start from the USD default pose instead of the reset pose.
        """
        super()._reset_solver_internals(world_mask)
        if world_mask is None or not bool(world_mask.numpy().any()):
            return
        coupled_solver = NewtonManager._solver
        for entry in getattr(coupled_solver, "_entries", {}).values():
            nested_solver = entry.solver
            if not isinstance(nested_solver, SolverMuJoCo):
                continue
            data = nested_solver.mj_data if nested_solver.use_mujoco_cpu else nested_solver.mjw_data
            if data is not None:
                nested_solver._update_mjc_data(data, nested_solver.model, entry.state_0)

    @classmethod
    def proxy_feedback_wrenches(cls) -> wp.array | None:
        """Expose the harvested global-body wrench buffer for observations."""
        mappings = getattr(NewtonManager._solver, "_proxy_mappings", ())
        return mappings[0].coupling_forces if mappings else None

    @classmethod
    def proxy_feedback_state(cls):
        """Expose fixed-relaxation buffers needed by the G-COUP probe."""
        mappings = getattr(NewtonManager._solver, "_proxy_mappings", ())
        if not mappings:
            return None
        mapping = mappings[0]
        return (
            mapping.coupling_forces,
            mapping.coupling_forces_previous,
            mapping.proxy_ids_global,
            float(mapping.proxy_relaxation),
            str(mapping.proxy_relaxation_mode),
        )

    @classmethod
    def plug_root_feedback_is_unrelaxed(cls) -> bool:
        """Whether root entries already contain raw VBD feedback."""
        return cls._rj45_root_unrelaxed_feedback

    @classmethod
    def plug_root_contact_wrenches_unclamped(cls) -> wp.array | None:
        """Return the contact-only root wrench before the feedback safety clamp."""
        return cls._rj45_root_contact_wrenches

    @classmethod
    def set_official_latch_pd_drive(
        cls,
        targets_w: torch.Tensor,
        active: torch.Tensor,
        *,
        stiffness: float = 50.0,
        damping: float = 10.0,
    ) -> None:
        """Set the smoke-only per-world target for the official PD drive.

        ``wp.to_torch`` gives a device view of the preallocated Warp arrays,
        so this update is GPU-to-GPU and does not introduce a host round trip
        into an Isaac Lab physics step.
        """
        if cls._official_latch_pd_targets_w is None or cls._official_latch_pd_active is None:
            raise RuntimeError("Official latch PD drive requested before Newton solver initialization")
        target_view = wp.to_torch(cls._official_latch_pd_targets_w)
        active_view = wp.to_torch(cls._official_latch_pd_active)
        if targets_w.shape != target_view.shape:
            raise ValueError(
                f"Official latch PD targets must have shape {tuple(target_view.shape)}, got {tuple(targets_w.shape)}"
            )
        if active.numel() != active_view.numel():
            raise ValueError(
                f"Official latch PD active mask must have {active_view.numel()} elements, got {active.numel()}"
            )
        target_view.copy_(targets_w.to(device=target_view.device, dtype=target_view.dtype))
        active_view.copy_(
            active.reshape(-1).to(device=active_view.device, dtype=active_view.dtype)
        )
        cls._official_latch_pd_stiffness = float(stiffness)
        cls._official_latch_pd_damping = float(damping)

    @classmethod
    def _solver_specific_clear(cls) -> None:
        cls._rj45_root_body_mask = None
        cls._rj45_connector_shape_to_root = None
        cls._rj45_socket_shape_mask = None
        cls._rj45_root_contact_wrenches = None
        cls._rj45_root_unrelaxed_feedback = False
        cls._official_latch_pd_targets_w = None
        cls._official_latch_pd_active = None
        cls._official_latch_pd_plug_ids = None
        cls._official_latch_pd_latch_ids = None
        cls._official_latch_pd_gravity = None
        cls._official_latch_pd_stiffness = 50.0
        cls._official_latch_pd_damping = 10.0
        super()._solver_specific_clear()

    @classmethod
    def _resolve_entry(cls, model: Model, entry_cfg):
        entry = super()._resolve_entry(model, entry_cfg)
        solver_cfg = getattr(PhysicsManager._cfg, "solver_cfg", None)
        if not isinstance(solver_cfg, Rj45CoupledSolverCfg):
            return entry
        if entry_cfg.name != solver_cfg.connector_entry_name:
            return entry
        unexpected_bodies = [
            (body_id, str(model.body_label[body_id]))
            for body_id in entry.bodies
            if not any(
                token in str(model.body_label[body_id])
                for token in ("rj45_plug_env_", "rj45_latch_env_", "rj45_cable_env_")
            )
        ]
        if unexpected_bodies:
            raise RuntimeError(
                "Connector entry selected non-connector bodies; tighten its body pattern: "
                f"{unexpected_bodies}"
            )

        matches = [
            joint_id
            for joint_id, label in enumerate(model.joint_label)
            if str(label).rsplit("/", 1)[-1] == solver_cfg.plug_root_joint_label
        ]
        if len(matches) != int(model.world_count):
            raise RuntimeError(
                "Expected one plug-root joint per world, "
                f"got {len(matches)} for {model.world_count} worlds: {matches}"
            )
        entry.joints[:] = list(dict.fromkeys([*entry.joints, *matches]))
        return entry

    @classmethod
    def _validate_no_cross_entry_proxy_joints(cls, model: Model, entries) -> None:
        solver_cfg = getattr(PhysicsManager._cfg, "solver_cfg", None)
        if not isinstance(solver_cfg, Rj45CoupledSolverCfg):
            return super()._validate_no_cross_entry_proxy_joints(model, entries)

        body_owner = {
            int(body): name
            for name, entry in entries.items()
            for body in entry.bodies
        }
        plug_root_joint_ids = {
            joint_id
            for joint_id, label in enumerate(model.joint_label)
            if str(label).rsplit("/", 1)[-1] == solver_cfg.plug_root_joint_label
        }
        connector_owned_joints = set(entries[solver_cfg.connector_entry_name].joints)
        allowed_proxy_bodies: set[int] = set()
        for proxy in solver_cfg.proxies:
            if proxy.destination == solver_cfg.connector_entry_name:
                allowed_proxy_bodies.update(int(body) for body in proxy.bodies)

        for joint_id, (parent_raw, child_raw) in enumerate(
            zip(model.joint_parent.numpy(), model.joint_child.numpy(), strict=True)
        ):
            parent = int(parent_raw)
            child = int(child_raw)
            parent_owner = body_owner.get(parent)
            child_owner = body_owner.get(child)
            if parent < 0 or parent_owner is None or child_owner is None or parent_owner == child_owner:
                continue
            is_declared_root = (
                joint_id in plug_root_joint_ids
                and joint_id in connector_owned_joints
                and parent in allowed_proxy_bodies
                and child_owner == solver_cfg.connector_entry_name
            )
            if not is_declared_root:
                raise ValueError(
                    f"Unsupported cross-entry joint {joint_id} between "
                    f"{parent_owner!r} and {child_owner!r}; only the declared "
                    "proxy-to-plug root joint is permitted."
                )


# Compatibility alias for early project scripts. The active manager class name
# must begin with "Newton" so Isaac Lab's backend factory selects Newton assets.
Rj45CoupledManager = NewtonRj45CoupledManager
