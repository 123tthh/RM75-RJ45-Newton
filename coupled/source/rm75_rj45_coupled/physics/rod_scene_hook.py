# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/newton-manager-abstraction.md
# /home/gtk/newton_rm75_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/cloner/newton_clone_utils.py
# /home/gtk/newton_rm75_ws/external/IsaacLab/source/isaaclab_contrib/isaaclab_contrib/deformable/deformable_object.py
# /home/gtk/newton_rm75_ws/external/newton/newton/_src/sim/builder.py
# /home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/lib/python3.12/site-packages/newton/examples/contacts/example_contacts_rj45_plug.py
# /home/gtk/Downloads/CODEX_RM75_RJ45_CONNECTOR_TO_VBD_REFACTOR.md
"""Inject the official plug/latch and a VBD rod into every cloned Newton world."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import newton
import numpy as np
import warp as wp
from isaaclab_newton.physics import NewtonManager
from newton.solvers import SolverVBD

from rm75_rj45_coupled.assets.rj45_geometry import (
    build_clear_drop_cable_centerline,
    reanchor_cable_to_plug_tail,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RJ45_DIR = PROJECT_ROOT / "assets/runtime/rj45"
CABLE_FILTERED_PREFIX_COUNT = 4
LATCH_RELATIVE_XYZ = (0.0, -0.0027972389943897724, 0.0040278686210513115)
LATCH_HINGE_AXIS_PLUG = (-1.0, 0.0, 0.0)
LATCH_LIMIT_LOWER_RAD = -0.2
LATCH_LIMIT_UPPER_RAD = 0.3
# Keep the latch's passive PD equilibrium at the undeformed, closed geometry.
# This is the official example's implicit default ``target_pos=0.0``.  A
# +0.12 rad target made the project latch spring back to an already-open pose,
# so it could not reproduce the official "deflect on entry, return to lock"
# behaviour after the socket shoulder had passed.
LATCH_SPRING_REST_RAD = 0.0
LATCH_SPRING_KE_NM_RAD = 0.15
LATCH_SPRING_KD_NMS_RAD = 0.03
LATCH_LIMIT_KD_NMS_RAD = 1.0e-4
# The official VBD RJ45 example intentionally gives the tiny latch mesh a
# large numerical density.  Matching it only for the latch keeps the same
# 0.15/0.03 PD response stable without changing the plug, D6, cable, or robot.
LATCH_NUMERICAL_DENSITY_KG_M3 = 1.0e6
# Keep connector contact geometry on the same representation as the upstream
# ``example_contacts_rj45_plug.py``.  In particular the latch shoulder must
# not be a raw triangle mesh while the socket is an SDF: that mixed pair makes
# its contact normal jump between neighbouring triangles and injects a large
# spurious moment into the one-hinge latch.  The moving meshes use the upstream
# 128^3 recipe; the static socket uses 256^3 to retain the millimetre-scale
# cavity/latch shoulder.  Cache once because this hook runs for every cloned
# world.
CONNECTOR_SDF_MAX_RESOLUTION = 128
SOCKET_SDF_MAX_RESOLUTION = 256
CONNECTOR_SDF_NARROW_BAND_M = (-0.004, 0.004)
CONNECTOR_SDF_MARGIN_M = 0.002
_CONNECTOR_SDF_MESH_CACHE: dict[tuple[str, int], newton.Mesh] = {}
MOUNT_TO_PLUG_XYZW = (
    1.1012213695082458e-07,
    -0.005845668227253238,
    -9.261106975050337e-08,
    0.0,
    -1.0,
    0.0,
    0.0,
)
BASELINK_TO_MOUNT_XYZW = (
    0.0,
    0.0,
    0.15,
    0.7071067811865475,
    0.0,
    0.0,
    0.7071067811865476,
)
BASELINK_TO_PLUG_XYZW = (
    1.1012213695082458e-07,
    9.261106974963601e-08,
    0.14415433177274675,
    0.0,
    -0.7071067811865476,
    -0.7071067811865475,
    0.0,
)
def _quat_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    xyz = left[3] * right[:3] + right[3] * left[:3] + np.cross(left[:3], right[:3])
    scalar = left[3] * right[3] - np.dot(left[:3], right[:3])
    result = np.asarray((*xyz, scalar), dtype=np.float64)
    return result / np.linalg.norm(result)


def _quat_rotate(quat: np.ndarray, vector: np.ndarray) -> np.ndarray:
    return vector + 2.0 * (
        quat[3] * np.cross(quat[:3], vector)
        + np.cross(quat[:3], np.cross(quat[:3], vector))
    )


def _inverse_transform(transform: np.ndarray) -> np.ndarray:
    inverse_quat = np.asarray((-transform[3], -transform[4], -transform[5], transform[6]))
    return np.asarray((*_quat_rotate(inverse_quat, -transform[:3]), *inverse_quat), dtype=np.float64)


def _multiply_transform(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.asarray(
        (
            *(left[:3] + _quat_rotate(left[3:7], right[:3])),
            *_quat_multiply(left[3:7], right[3:7]),
        ),
        dtype=np.float64,
    )


def _load_official_connector_sdf_mesh(
    path: Path,
    *,
    max_resolution: int = CONNECTOR_SDF_MAX_RESOLUTION,
) -> newton.Mesh:
    """Load one official connector mesh and cook its VBD SDF exactly once.

    The socket deliberately lives in this VBD builder too: a USD-stage-only
    socket cannot produce VBD contacts against the VBD plug/latch.  Keeping
    all three connector shapes here matches the upstream example's ownership
    and makes per-contact force harvesting meaningful.
    """
    resolved = str(path.resolve())
    cache_key = (resolved, int(max_resolution))
    mesh = _CONNECTOR_SDF_MESH_CACHE.get(cache_key)
    if mesh is None:
        mesh = newton.Mesh.create_from_file(resolved)
        mesh.build_sdf(
            max_resolution=int(max_resolution),
            narrow_band_range=CONNECTOR_SDF_NARROW_BAND_M,
            margin=CONNECTOR_SDF_MARGIN_M,
        )
        _CONNECTOR_SDF_MESH_CACHE[cache_key] = mesh
    return mesh


def _obj_vertices(path: Path) -> np.ndarray:
    values = [
        [float(value) for value in line.split()[1:4]]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.startswith("v ")
    ]
    if not values:
        raise RuntimeError(f"OBJ contains no vertices: {path}")
    return np.asarray(values, dtype=np.float64)


@dataclass
class Rj45RodRegistry:
    """Configuration and finalized-model index records for every environment."""

    rj45_dir: Path = RJ45_DIR
    radius_m: float = 0.0025
    density_kg_m3: float = 1000.0
    # Normal task runs use a physical plastic plug mass. The deterministic
    # official-PD smoke protocol may opt into the upstream example's very
    # large numerical plug density so its 50 / 10 target spring has the same
    # mass/damping regime as the reference VBD scene.
    plug_density_kg_m3: float = 1000.0
    bend_stiffness_nm_rad: float = 0.0005
    bend_damping_nms_rad: float = 0.003
    # Keep only the first 10 mm rigid at the plug tail. The rest is a VBD rod
    # that falls and contacts under the solver; there is no prescribed U-turn.
    strain_relief_length_m: float = 0.010
    far_end_fixed: bool = False
    # ``d6`` is the active TD.3 topology.  ``fixed`` is retained exclusively
    # for the isolated pre-D6/SDF diagnostic line; it must never be selected
    # by PPO or the normal smoke path.
    plug_root_joint_mode: str = "d6"
    # B-line D6 compliance defaults.  They match the validated G-D3 setting;
    # smoke-only overrides are intentionally explicit so PPO cannot inherit a
    # partially completed sensitivity scan.
    d6_linear_target_ke: float = 1.0e5
    d6_linear_target_kd: float = 50.0
    d6_linear_limit_m: float = 5.0e-4
    d6_linear_limit_ke: float = 1.0e5
    d6_linear_limit_kd: float = 50.0
    d6_angular_target_ke: float = 20.0
    d6_angular_target_kd: float = 0.5
    d6_angular_limit_rad: float = 0.0175
    d6_angular_limit_ke: float = 50.0
    d6_angular_limit_kd: float = 0.5
    # The stage mesh is visual-only when this is true.  The static socket must
    # be injected into each VBD world or a VBD plug/latch simply tunnels
    # through a stage-owned collider without ever generating a VBD contact.
    socket_vbd_collision: bool = True
    socket_position_m: tuple[float, float, float] = (-0.0089489848066789, -0.5000909279557826, 0.7747499998)
    socket_quaternion_xyzw: tuple[float, float, float, float] = (
        0.0,
        -0.7071067811865476,
        0.7071067811865475,
        0.0,
    )
    socket_local_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    mount_body_ids: list[int] = field(default_factory=list)
    plug_body_ids: list[int] = field(default_factory=list)
    latch_body_ids: list[int] = field(default_factory=list)
    rod_body_ids: list[tuple[int, ...]] = field(default_factory=list)
    rod_joint_ids: list[tuple[int, ...]] = field(default_factory=list)
    plug_root_joint_ids: list[int] = field(default_factory=list)
    latch_joint_ids: list[int] = field(default_factory=list)
    cable_root_joint_ids: list[int] = field(default_factory=list)
    plug_shape_ids: list[int] = field(default_factory=list)
    latch_shape_ids: list[int] = field(default_factory=list)
    socket_shape_ids: list[int] = field(default_factory=list)

    def clear_indices(self) -> None:
        self.mount_body_ids.clear()
        self.plug_body_ids.clear()
        self.latch_body_ids.clear()
        self.rod_body_ids.clear()
        self.rod_joint_ids.clear()
        self.plug_root_joint_ids.clear()
        self.latch_joint_ids.clear()
        self.cable_root_joint_ids.clear()
        self.plug_shape_ids.clear()
        self.latch_shape_ids.clear()
        self.socket_shape_ids.clear()


def _canonical_corrected_cable(registry: Rj45RodRegistry) -> tuple[np.ndarray, np.ndarray]:
    metadata = json.loads((registry.rj45_dir / "cable_curve.json").read_text(encoding="utf-8"))
    tail_anchored_points, translation = reanchor_cable_to_plug_tail(
        metadata["points_world_m"],
        _obj_vertices(registry.rj45_dir / "plug.obj"),
    )
    return tail_anchored_points, translation


def _leaf_label(label: object) -> str:
    """Return a USD/Newton leaf label while tolerating URDF name sanitization."""
    return str(label).rsplit("/", 1)[-1].removeprefix("tn__").removesuffix("_")


def _resolve_mount_attachment(
    builder: newton.ModelBuilder,
    world_idx: int,
    current_world_bodies: list[int],
) -> tuple[int, np.ndarray]:
    """Resolve either a rigid mount body or the converter's IsaacSite mount."""
    mount_bodies = [
        body_id
        for body_id in current_world_bodies
        if _leaf_label(builder.body_label[body_id]) == "rj45_mount"
    ]
    if len(mount_bodies) == 1:
        return mount_bodies[0], np.asarray(wp.transform_identity(), dtype=np.float64)

    mount_sites = [
        shape_id
        for shape_id, (label, shape_world) in enumerate(
            zip(builder.shape_label, builder.shape_world, strict=True)
        )
        if int(shape_world) == world_idx and _leaf_label(label) == "rj45_mount"
    ]
    if len(mount_sites) == 1:
        site_id = mount_sites[0]
        return (
            int(builder.shape_body[site_id]),
            np.asarray(builder.shape_transform[site_id], dtype=np.float64),
        )

    # The universal Physics USD variant can omit non-physical IsaacSite prims
    # from ModelBuilder.  Preserve the exact transform authored by the URDF and
    # payloads/base.usda instead of manufacturing a separate massless body.
    base_links = [
        body_id
        for body_id in current_world_bodies
        if _leaf_label(builder.body_label[body_id]) == "4C2_baselink"
    ]
    if not mount_sites and len(base_links) == 1:
        return base_links[0], np.asarray(BASELINK_TO_MOUNT_XYZW, dtype=np.float64)

    body_leaves = [_leaf_label(builder.body_label[body_id]) for body_id in current_world_bodies]
    shape_leaves = [
        _leaf_label(label)
        for label, shape_world in zip(builder.shape_label, builder.shape_world, strict=True)
        if int(shape_world) == world_idx
    ]
    raise RuntimeError(
        f"Expected one rigid body or IsaacSite named rj45_mount in world {world_idx}; "
        f"body candidates={mount_bodies}, site candidates={mount_sites}, "
        f"body leaves={body_leaves}, shape leaves containing mount="
        f"{[leaf for leaf in shape_leaves if 'mount' in leaf.lower()]}"
    )


def add_rj45_rod_to_builder(
    builder: newton.ModelBuilder,
    registry: Rj45RodRegistry,
    world_idx: int,
    env_position: list[float],
    env_rotation: list[float] | tuple[float, float, float, float],
) -> None:
    """Inject one cable-bearing plug into the current cloned world."""
    if world_idx == 0:
        registry.clear_indices()
    SolverVBD.register_custom_attributes(builder)
    # Exact contact broad-phase margin used by the official RJ45 VBD example.
    # Without it the small latch lip is discovered too late for the one-hinge
    # PD spring to rotate before the plug body stalls at the socket shoulder.
    builder.rigid_gap = 0.005

    current_world_bodies = [
        body_id
        for body_id, body_world in enumerate(builder.body_world)
        if int(body_world) == world_idx
    ]
    mount_body, body_to_mount = _resolve_mount_attachment(
        builder,
        world_idx,
        current_world_bodies,
    )
    body_to_plug = _multiply_transform(
        body_to_mount,
        np.asarray(MOUNT_TO_PLUG_XYZW, dtype=np.float64),
    )
    robot_body_ids = tuple(current_world_bodies)
    robot_shape_ids = tuple(
        shape_id
        for body_id in robot_body_ids
        for shape_id in builder.body_shapes[body_id]
    )
    gripper_shape_ids = tuple(
        shape_id
        for body_id in robot_body_ids
        if (
            _leaf_label(builder.body_label[body_id]) == "4C2_baselink"
            or _leaf_label(builder.body_label[body_id]).startswith("4C2_Link")
        )
        for shape_id in builder.body_shapes[body_id]
    )
    for first_index, first_shape in enumerate(robot_shape_ids):
        for second_shape in robot_shape_ids[first_index + 1 :]:
            builder.add_shape_collision_filter_pair(first_shape, second_shape)

    connector_cfg = dataclasses.replace(
        builder.default_shape_cfg,
        density=registry.plug_density_kg_m3,
        ke=1.0e5,
        kd=0.0,
        # Match the official plug/latch contact material.  Cable friction is
        # configured separately below and remains unchanged.
        mu=0.0,
        gap=0.002,
        collision_group=1,
        has_shape_collision=True,
        has_particle_collision=True,
    )
    if registry.socket_vbd_collision:
        # ``replicate_builder_mapping`` invokes this hook inside one VBD world
        # and gives the clone transform explicitly.  Add the socket as a
        # static VBD mesh (body=-1), exactly like the upstream RJ45 example,
        # rather than relying on an Isaac-stage collider owned by another
        # physics representation.
        env_xform = np.asarray((*env_position, *env_rotation), dtype=np.float64)
        socket_local_xform = np.asarray(
            (*registry.socket_position_m, *registry.socket_quaternion_xyzw),
            dtype=np.float64,
        )
        socket_world = _multiply_transform(env_xform, socket_local_xform)
        socket_shape = builder.add_shape_mesh(
            -1,
            mesh=_load_official_connector_sdf_mesh(
                registry.rj45_dir / "socket.obj",
                max_resolution=SOCKET_SDF_MAX_RESOLUTION,
            ),
            xform=wp.transform(*socket_world),
            scale=wp.vec3(*registry.socket_local_scale),
            cfg=connector_cfg,
            color=(0.20, 0.80, 0.35),
            label=f"rj45_socket_vbd_env_{world_idx}",
        )
    else:
        socket_shape = -1
    mount_world = np.asarray(builder.body_q[mount_body], dtype=np.float64)
    plug_world = _multiply_transform(mount_world, body_to_plug)
    plug_body = builder.add_link(
        xform=wp.transform(*plug_world),
        label=f"rj45_plug_env_{world_idx}",
    )
    plug_shape = builder.add_shape_mesh(
        plug_body,
        mesh=_load_official_connector_sdf_mesh(registry.rj45_dir / "plug.obj"),
        xform=wp.transform_identity(),
        cfg=connector_cfg,
        color=(0.10, 0.55, 0.95),
        label=f"rj45_plug_shape_env_{world_idx}",
    )
    latch_relative = np.asarray(
        (*LATCH_RELATIVE_XYZ, 0.0, 0.0, 0.0, 1.0),
        dtype=np.float64,
    )
    # Do not reuse the light plug material here: the official VBD scene uses
    # density=1e6 specifically to keep this small spring-loaded latch stable.
    latch_cfg = dataclasses.replace(
        connector_cfg,
        density=LATCH_NUMERICAL_DENSITY_KG_M3,
    )
    # Match the official topology exactly: one rigid latch mesh, on one
    # revolute VBD PD joint.  It visibly deflects by *rigid-body rotation*;
    # it is deliberately not a segmented beam or deformable strip.
    latch_world = _multiply_transform(plug_world, latch_relative)
    latch_body = builder.add_link(
        xform=wp.transform(*latch_world),
        label=f"rj45_latch_env_{world_idx}",
    )
    latch_shape = builder.add_shape_mesh(
        latch_body,
        mesh=_load_official_connector_sdf_mesh(registry.rj45_dir / "latch.obj"),
        xform=wp.transform_identity(),
        cfg=latch_cfg,
        color=(0.95, 0.65, 0.10),
        label=f"rj45_latch_shape_env_{world_idx}",
    )
    JointDof = newton.ModelBuilder.JointDofConfig
    if registry.plug_root_joint_mode == "fixed":
        # Exact TD.3 pre-change topology.  Used only by the socket-SDF A-line
        # diagnostic so it cannot change the default compliant-mount task.
        plug_root_joint = builder.add_joint_fixed(
            parent=mount_body,
            child=plug_body,
            parent_xform=wp.transform(*body_to_plug),
            child_xform=wp.transform_identity(),
            label="rj45_plug_root_fixed",
            collision_filter_parent=True,
        )
    elif registry.plug_root_joint_mode == "d6":
        # VBD selects a limit branch once a coordinate leaves its range.  Set
        # the limit gains explicitly: otherwise JointDofConfig silently uses
        # 1e4 N/m and 10 N*s/m, independent of the target drive gains.
        plug_root_joint = builder.add_joint_d6(
            parent=mount_body,
            child=plug_body,
            linear_axes=(
                JointDof(axis=(1.0, 0.0, 0.0), target_ke=registry.d6_linear_target_ke, target_kd=registry.d6_linear_target_kd,
                         limit_lower=-registry.d6_linear_limit_m, limit_upper=registry.d6_linear_limit_m, limit_ke=registry.d6_linear_limit_ke, limit_kd=registry.d6_linear_limit_kd),
                JointDof(axis=(0.0, 1.0, 0.0), target_ke=registry.d6_linear_target_ke, target_kd=registry.d6_linear_target_kd,
                         limit_lower=-registry.d6_linear_limit_m, limit_upper=registry.d6_linear_limit_m, limit_ke=registry.d6_linear_limit_ke, limit_kd=registry.d6_linear_limit_kd),
                JointDof(axis=(0.0, 0.0, 1.0), target_ke=registry.d6_linear_target_ke, target_kd=registry.d6_linear_target_kd,
                         limit_lower=-registry.d6_linear_limit_m, limit_upper=registry.d6_linear_limit_m, limit_ke=registry.d6_linear_limit_ke, limit_kd=registry.d6_linear_limit_kd),
            ),
            angular_axes=(
                # Keep the in-window drive compliant (20 / 0.5), but make the
                # +/- 1 deg stop only modestly firmer.  This avoids both the
                # 2.44 deg static drift seen at limit_ke=20 and the historical
                # implicit 1e4 N m/rad hard-stop default.
                JointDof(axis=(1.0, 0.0, 0.0), target_ke=registry.d6_angular_target_ke, target_kd=registry.d6_angular_target_kd,
                         limit_lower=-registry.d6_angular_limit_rad, limit_upper=registry.d6_angular_limit_rad, limit_ke=registry.d6_angular_limit_ke, limit_kd=registry.d6_angular_limit_kd),
                JointDof(axis=(0.0, 1.0, 0.0), target_ke=registry.d6_angular_target_ke, target_kd=registry.d6_angular_target_kd,
                         limit_lower=-registry.d6_angular_limit_rad, limit_upper=registry.d6_angular_limit_rad, limit_ke=registry.d6_angular_limit_ke, limit_kd=registry.d6_angular_limit_kd),
                JointDof(axis=(0.0, 0.0, 1.0), target_ke=registry.d6_angular_target_ke, target_kd=registry.d6_angular_target_kd,
                         limit_lower=-registry.d6_angular_limit_rad, limit_upper=registry.d6_angular_limit_rad, limit_ke=registry.d6_angular_limit_ke, limit_kd=registry.d6_angular_limit_kd),
            ),
            parent_xform=wp.transform(*body_to_plug),
            child_xform=wp.transform_identity(),
            label="rj45_plug_root_fixed",
            collision_filter_parent=True,
            custom_attributes={"vbd:joint_is_hard": 0},
        )
    else:
        raise ValueError(
            "plug_root_joint_mode must be 'd6' or 'fixed', got "
            f"{registry.plug_root_joint_mode!r}"
        )
    latch_joint = builder.add_joint_revolute(
        parent=plug_body,
        child=latch_body,
        axis=LATCH_HINGE_AXIS_PLUG,
        parent_xform=wp.transform(*latch_relative),
        child_xform=wp.transform_identity(),
        # Explicitly pass the official default instead of relying on builder
        # defaults: this is the VBD PD spring's rest/return angle.
        target_pos=LATCH_SPRING_REST_RAD,
        target_ke=LATCH_SPRING_KE_NM_RAD,
        target_kd=LATCH_SPRING_KD_NMS_RAD,
        limit_lower=LATCH_LIMIT_LOWER_RAD,
        limit_upper=LATCH_LIMIT_UPPER_RAD,
        limit_kd=LATCH_LIMIT_KD_NMS_RAD,
        collision_filter_parent=True,
        label=f"rj45_latch_revolute_env_{world_idx}",
        custom_attributes={"vbd:joint_is_hard": 0},
    )
    for gripper_shape in gripper_shape_ids:
        # The plug is held by rj45_plug_root_fixed. Enabling simultaneous
        # fingertip contact creates two stiff cross-solver constraints and
        # drives an unstable MJWarp/VBD feedback loop during insertion.
        builder.add_shape_collision_filter_pair(gripper_shape, plug_shape)
        builder.add_shape_collision_filter_pair(gripper_shape, latch_shape)

    corrected_points, _ = _canonical_corrected_cable(registry)
    canonical_plug_pos = np.asarray((0.0, -0.0037149800918996334, 0.010849999263882637))
    # The cloned mount already carries this world's transform.  Reusing a
    # historical hard-coded plug pose here displaced the cable by ~65 mm and
    # made it appear detached from the plug tail.  Anchor every centerline
    # point directly in the freshly built plug frame instead.
    tail_anchored_world_points = [
        plug_world[:3] + _quat_rotate(plug_world[3:7], point - canonical_plug_pos)
        for point in corrected_points
    ]
    # Do not impose an inverted-U rest shape.  Instead, leave the plug tail on
    # the clear side of the 4C2 linkage, then let the VBD rod settle under
    # gravity.  This avoids initial cable/arm interpenetration while retaining
    # one continuous, tail-anchored physical cable.
    world_points = build_clear_drop_cable_centerline(tail_anchored_world_points)
    full_cable_quaternions = newton.utils.create_parallel_transport_cable_quaternions(
        [wp.vec3(*point) for point in world_points]
    )
    centerline_lengths = np.linalg.norm(np.diff(np.asarray(world_points), axis=0), axis=1)
    centerline_distances = np.concatenate(([0.0], np.cumsum(centerline_lengths)))
    strain_relief_end = int(
        np.searchsorted(centerline_distances, registry.strain_relief_length_m, side="left")
    )
    strain_relief_end = min(max(strain_relief_end, 2), len(world_points) - 3)

    # The short tail exit is a strain-relief attached to the VBD plug.  The
    # remaining free cable is simulated by VBD and may sag under gravity.
    cable_cfg = dataclasses.replace(
        builder.default_shape_cfg,
        density=registry.density_kg_m3,
        ke=1.0e5,
        kd=0.0,
        mu=2.0,
    )
    strain_relief_shape_ids: list[int] = []
    for segment_index in range(strain_relief_end):
        start = np.asarray(world_points[segment_index])
        end = np.asarray(world_points[segment_index + 1])
        segment_world = np.asarray(
            (
                *(0.5 * (start + end)),
                *np.asarray(full_cable_quaternions[segment_index]),
            ),
            dtype=np.float64,
        )
        segment_local = _multiply_transform(_inverse_transform(plug_world), segment_world)
        strain_relief_shape = builder.add_shape_capsule(
            plug_body,
            xform=wp.transform(*segment_local),
            radius=registry.radius_m,
            half_height=0.5 * float(np.linalg.norm(end - start)),
            cfg=cable_cfg,
            color=(0.08, 0.25, 0.80),
            label=f"rj45_strain_relief_env_{world_idx}_{segment_index}",
        )
        strain_relief_shape_ids.append(strain_relief_shape)
        for robot_shape in robot_shape_ids:
            builder.add_shape_collision_filter_pair(strain_relief_shape, robot_shape)
        builder.add_shape_collision_filter_pair(strain_relief_shape, plug_shape)
        builder.add_shape_collision_filter_pair(strain_relief_shape, latch_shape)

    # Both halves meet at the same centerline node, but Viewer renders their
    # independent capsule end-caps with a visible seam after VBD deformation.
    # Add a non-colliding sleeve across the interface, overlapping half of the
    # final rigid capsule and half of the first dynamic capsule.  This changes
    # neither mass nor contacts nor cable-joint dynamics.
    transition_start = 0.5 * (
        np.asarray(world_points[strain_relief_end - 1])
        + np.asarray(world_points[strain_relief_end])
    )
    transition_end = 0.5 * (
        np.asarray(world_points[strain_relief_end])
        + np.asarray(world_points[strain_relief_end + 1])
    )
    transition_quaternion = np.asarray(
        newton.utils.create_parallel_transport_cable_quaternions(
            [wp.vec3(*transition_start), wp.vec3(*transition_end)]
        )[0]
    )
    transition_world = np.asarray(
        (
            *(0.5 * (transition_start + transition_end)),
            *transition_quaternion,
        ),
        dtype=np.float64,
    )
    transition_local = _multiply_transform(_inverse_transform(plug_world), transition_world)
    transition_visual_cfg = dataclasses.replace(
        cable_cfg,
        has_shape_collision=False,
        has_particle_collision=False,
    )
    builder.add_shape_capsule(
        plug_body,
        xform=wp.transform(*transition_local),
        radius=registry.radius_m,
        half_height=0.5 * float(np.linalg.norm(transition_end - transition_start)),
        cfg=transition_visual_cfg,
        color=(0.08, 0.25, 0.80),
        label=f"rj45_transition_sleeve_env_{world_idx}",
    )

    dynamic_world_points = world_points[strain_relief_end:]
    cable_quaternions = newton.utils.create_parallel_transport_cable_quaternions(
        [wp.vec3(*point) for point in dynamic_world_points]
    )
    rod_bodies, rod_joints = builder.add_rod(
        positions=[wp.vec3(*point) for point in dynamic_world_points],
        quaternions=cable_quaternions,
        radius=registry.radius_m,
        cfg=cable_cfg,
        bend_stiffness=registry.bend_stiffness_nm_rad,
        bend_damping=registry.bend_damping_nms_rad,
        wrap_in_articulation=False,
        label=f"rj45_cable_env_{world_idx}",
        color=(0.08, 0.25, 0.80),
        body_frame_origin="com",
    )
    rod_shape_groups = tuple(tuple(builder.body_shapes[body]) for body in rod_bodies)
    for first_index, first_shapes in enumerate(rod_shape_groups):
        for second_index in range(first_index + 1, min(first_index + 3, len(rod_shape_groups))):
            for first_shape in first_shapes:
                for second_shape in rod_shape_groups[second_index]:
                    builder.add_shape_collision_filter_pair(first_shape, second_shape)
    for cable_shape in (*rod_shape_groups[0], *rod_shape_groups[1]):
        for strain_relief_shape in strain_relief_shape_ids[-2:]:
            builder.add_shape_collision_filter_pair(cable_shape, strain_relief_shape)
    for body in rod_bodies[:CABLE_FILTERED_PREFIX_COUNT]:
        for cable_shape in builder.body_shapes[body]:
            builder.add_shape_collision_filter_pair(cable_shape, plug_shape)
            builder.add_shape_collision_filter_pair(cable_shape, latch_shape)
            for gripper_shape in gripper_shape_ids:
                builder.add_shape_collision_filter_pair(cable_shape, gripper_shape)

    # The cable root is now entirely inside the VBD connector entry.  The only
    # cross-entry joint is mount_body(MJWarp) -> plug_body(VBD).
    root_q = np.asarray(builder.body_q[rod_bodies[0]], dtype=np.float64)
    root_parent_xform = _multiply_transform(_inverse_transform(plug_world), root_q)
    cable_root_joint = builder.add_joint_fixed(
        parent=plug_body,
        child=rod_bodies[0],
        parent_xform=wp.transform(*root_parent_xform),
        child_xform=wp.transform_identity(),
        label="rj45_cable_root_fixed",
    )
    builder.add_articulation(
        sorted([plug_root_joint, latch_joint, cable_root_joint, *rod_joints]),
        label=f"rj45_connector_articulation_env_{world_idx}",
    )
    if registry.far_end_fixed:
        tail = rod_bodies[-1]
        builder.body_mass[tail] = 0.0
        builder.body_inv_mass[tail] = 0.0
        builder.body_inertia[tail] = wp.mat33(0.0)
        builder.body_inv_inertia[tail] = wp.mat33(0.0)

    registry.mount_body_ids.append(mount_body)
    registry.plug_body_ids.append(plug_body)
    registry.latch_body_ids.append(latch_body)
    registry.rod_body_ids.append(tuple(rod_bodies))
    registry.rod_joint_ids.append(tuple(rod_joints))
    registry.plug_root_joint_ids.append(plug_root_joint)
    registry.latch_joint_ids.append(latch_joint)
    registry.cable_root_joint_ids.append(cable_root_joint)
    registry.plug_shape_ids.append(plug_shape)
    registry.latch_shape_ids.append(latch_shape)
    registry.socket_shape_ids.append(socket_shape)


def _add_registered_rj45_rods(
    builder: newton.ModelBuilder,
    world_idx: int,
    env_position: list[float],
    env_rotation: list[float] | tuple[float, float, float, float],
) -> None:
    registry = getattr(NewtonManager, "_rj45_rod_registry", None)
    if registry is not None:
        add_rj45_rod_to_builder(builder, registry, world_idx, env_position, env_rotation)


def _color_rj45_rods(builder: newton.ModelBuilder) -> None:
    if getattr(NewtonManager, "_rj45_rod_registry", None) is not None:
        builder.color()


def install_rj45_rod_builder_hook(registry: Rj45RodRegistry) -> None:
    """Install hooks after SimulationContext creation and before sim.reset()."""
    NewtonManager._rj45_rod_registry = registry
    if _add_registered_rj45_rods not in NewtonManager._per_world_builder_hooks:
        NewtonManager._per_world_builder_hooks.append(_add_registered_rj45_rods)
    if hasattr(NewtonManager, "_post_replicate_hooks") and _color_rj45_rods not in NewtonManager._post_replicate_hooks:
        NewtonManager._post_replicate_hooks.append(_color_rj45_rods)
