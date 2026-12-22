# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/create_direct_rl_env.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab/envs/direct_rl_env.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/physics_static_collision.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/newton_physics.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/newton_rm75_ws/external/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/automate/assembly_env.py
# /home/gtk/rj45_newton_insertion/source/rj45_newton/tasks/rj45_insert/rj45_insert_env.py
# /home/gtk/Downloads/CODEX_RM75_RJ45_CONNECTOR_TO_VBD_REFACTOR.md
"""Isaac Lab DirectRLEnv for coupled RM75/RJ45 cable insertion."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import warp as wp

import isaaclab.sim as sim_utils
from isaaclab import cloner
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab_newton.physics import NewtonManager

from rm75_rj45_coupled.physics.coupled_cfg import NewtonRj45CoupledManager
from rm75_rj45_coupled.physics.runtime_compat import ensure_newton_usd_import_compatibility
from rm75_rj45_coupled.physics.rod_scene_hook import (
    BASELINK_TO_PLUG_XYZW,
    Rj45RodRegistry,
    install_rj45_rod_builder_hook,
)

from .constants import (
    CABLE_CURVATURE_IGNORED_ROOT_BENDS,
    CABLE_CURVATURE_LIMIT_RAD_M,
    CABLE_CURVATURE_TERMINATION_RAD_M,
    CABLE_TENSION_SUCCESS_LIMIT_N,
    CABLE_TENSION_TERMINATION_N,
    INSERTION_SUCCESS_DEPTH_M,
    PREINSERT_DISTANCE_ABOVE_SOCKET_M,
    STAGE_R_HOLD_STEPS,
    STAGE_R_SUCCESS_AXIS_RAD,
    STAGE_R_SUCCESS_POSITION_M,
    STAGE_R_SUCCESS_SPEED_M_S,
)
from .curriculum import CurriculumStage
from .env_cfg import (
    ARM_JOINT_NAMES,
    GRIPPER_CLOSED_TARGET_RAD,
    GRIPPER_JOINT_NAMES,
    GRIPPER_LEADER_JOINT_NAME,
    PROJECT_ROOT,
    Rj45CableInsertEnvCfg,
)
from .reset_anchors import (
    STAGE_ANCHOR_NAMES,
    load_reset_anchor_poses,
    load_reset_anchors,
)
from .rewards import compute_stage_r_reward
from .scene_assets import (
    SOCKET_OUTWARD_AXIS,
    SOCKET_POSITION_M,
    SOCKET_QUAT_XYZW,
    socket_pose_for_uniform_scale,
    spawn_fixture_scene,
)
from .success import compute_failure_masks, update_stage_r_success
from .task_core import AsymmetricInsertionTaskCore, TaskState


ensure_newton_usd_import_compatibility()

ARM_EXPLICIT_KP = (8.0, 8.0, 5.0, 4.0, 2.5, 2.0, 1.5)
ARM_EXPLICIT_KD = (0.8, 0.8, 0.5, 0.4, 0.25, 0.2, 0.15)
# The fixed connector load needs the nominal stiffness and damping to hold the
# arm against gravity.  Socket impact dissipation is configured in the VBD
# contact material, not by weakening the arm's static support.
INSERTION_ARM_KP_SCALE = 1.0
INSERTION_ARM_KD_SCALE = 1.0
GRIPPER_EXPLICIT_KP = 8.0
GRIPPER_EXPLICIT_KD = 0.35
GRIPPER_EFFORT_LIMIT_NM = 1.0


def _quat_conjugate(quaternion: torch.Tensor) -> torch.Tensor:
    return torch.cat((-quaternion[..., :3], quaternion[..., 3:4]), dim=-1)


def _quat_multiply(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    xyz = (
        left[..., 3:4] * right[..., :3]
        + right[..., 3:4] * left[..., :3]
        + torch.cross(left[..., :3], right[..., :3], dim=-1)
    )
    scalar = left[..., 3:4] * right[..., 3:4] - torch.sum(
        left[..., :3] * right[..., :3],
        dim=-1,
        keepdim=True,
    )
    result = torch.cat((xyz, scalar), dim=-1)
    return result / torch.clamp(torch.linalg.norm(result, dim=-1, keepdim=True), min=1.0e-9)


def _quat_rotate(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    xyz = quaternion[..., :3]
    return vector + 2.0 * (
        quaternion[..., 3:4] * torch.cross(xyz, vector, dim=-1)
        + torch.cross(xyz, torch.cross(xyz, vector, dim=-1), dim=-1)
    )


def _rotation_vector(current: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    error = _quat_multiply(target, _quat_conjugate(current))
    error = torch.where(error[..., 3:4] < 0.0, -error, error)
    xyz_norm = torch.linalg.norm(error[..., :3], dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(xyz_norm, torch.clamp(error[..., 3:4], min=-1.0, max=1.0))
    return error[..., :3] * angle / torch.clamp(xyz_norm, min=1.0e-9)


class Rj45CableInsertEnv(DirectRLEnv):
    """Far-reset reach curriculum with a 40-D actor and 66-D privileged critic."""

    cfg: Rj45CableInsertEnvCfg

    def __init__(self, cfg: Rj45CableInsertEnvCfg, render_mode: str | None = None, **kwargs):
        self._rod_registry = Rj45RodRegistry()
        super().__init__(cfg, render_mode, **kwargs)

        self._stage = CurriculumStage[str(self.cfg.stage).upper()]
        self._arm_joint_ids, resolved_joint_names = self.robot.find_joints(
            list(ARM_JOINT_NAMES),
            preserve_order=True,
        )
        if resolved_joint_names != list(ARM_JOINT_NAMES):
            raise RuntimeError(f"RM75 arm joint mismatch: {resolved_joint_names}")
        self._gripper_joint_ids, resolved_gripper_names = self.robot.find_joints(
            list(GRIPPER_JOINT_NAMES),
            preserve_order=True,
        )
        if resolved_gripper_names != list(GRIPPER_JOINT_NAMES):
            raise RuntimeError(f"4C2 gripper joint mismatch: {resolved_gripper_names}")
        leader_ids, leader_names = self.robot.find_joints(
            GRIPPER_LEADER_JOINT_NAME,
            preserve_order=True,
        )
        if len(leader_ids) != 1:
            raise RuntimeError(f"Expected one 4C2 leader joint, got {leader_names}")
        self._gripper_leader_joint_id = leader_ids[0]
        mount_ids, mount_names = self.robot.find_bodies(
            "tn__4C2_baselink_",
            preserve_order=True,
        )
        if len(mount_ids) != 1:
            raise RuntimeError(f"Expected one 4C2_baselink attachment body, got {mount_names}")
        self._mount_body_id = mount_ids[0]
        self._gravity_jacobian_body_rows: torch.Tensor | None = None
        self._ee_jacobian_body_row: int | None = None
        self._arm_jacobian_column_ids: torch.Tensor | None = None
        self._resolve_gravity_bodies()

        self._joint_lower = self.robot.data.soft_joint_pos_limits.torch[:, self._arm_joint_ids, 0]
        self._joint_upper = self.robot.data.soft_joint_pos_limits.torch[:, self._arm_joint_ids, 1]
        self._joint_target = self.robot.data.default_joint_pos.torch[:, self._arm_joint_ids].clone()
        self._joint_kp = (
            torch.tensor(ARM_EXPLICIT_KP, device=self.device, dtype=self._joint_target.dtype)
            .unsqueeze(0)
            .expand(self.num_envs, -1)
        )
        self._joint_kd = (
            torch.tensor(ARM_EXPLICIT_KD, device=self.device, dtype=self._joint_target.dtype)
            .unsqueeze(0)
            .expand(self.num_envs, -1)
        )
        self._arm_effort_limit = self.robot.data.joint_effort_limits.torch[
            :, self._arm_joint_ids
        ].clone()
        self._gravity_w = torch.tensor(
            (0.0, 0.0, -9.81),
            device=self.device,
            dtype=self._joint_target.dtype,
        )
        self._last_gravity_effort = torch.zeros_like(self._joint_target)
        self._last_arm_effort = torch.zeros_like(self._joint_target)
        self._last_joint_error = torch.zeros_like(self._joint_target)
        self._smoke_accumulate_joint_target_active = bool(
            self.cfg.smoke_accumulate_joint_target
        )
        self._smoke_arm_kp_scale = 1.0
        self._gripper_hold_target = torch.full(
            (self.num_envs, 1),
            GRIPPER_CLOSED_TARGET_RAD,
            dtype=self._joint_target.dtype,
            device=self.device,
        )
        self._last_gripper_effort = torch.zeros_like(self._gripper_hold_target)
        self._success_latched = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )
        self.actions = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)
        self.previous_actions = torch.zeros_like(self.actions)
        self._ema_actions = torch.zeros_like(self.actions)
        self._task_core = AsymmetricInsertionTaskCore(self.num_envs, self.device)
        anchor_path = self.cfg.reset_anchors_path
        if anchor_path is None:
            self._anchors = load_reset_anchors(device=self.device)
            self._anchor_positions, self._anchor_quaternions = load_reset_anchor_poses(
                device=self.device,
            )
        else:
            self._anchors = load_reset_anchors(path=anchor_path, device=self.device)
            self._anchor_positions, self._anchor_quaternions = load_reset_anchor_poses(
                path=anchor_path,
                device=self.device,
            )

        _, socket_mouth_position = socket_pose_for_uniform_scale(
            float(self.cfg.socket_uniform_scale)
        )
        self._socket_mouth_w = (
            torch.tensor(socket_mouth_position, device=self.device, dtype=torch.float32)
            .unsqueeze(0)
            .repeat(self.num_envs, 1)
            + self.scene.env_origins
        )
        self._socket_axis_w = (
            torch.tensor(SOCKET_OUTWARD_AXIS, device=self.device, dtype=torch.float32)
            .unsqueeze(0)
            .repeat(self.num_envs, 1)
        )
        target_quaternion = self._anchor_quaternions["reach_100mm"]
        self._target_quaternion_w = target_quaternion.unsqueeze(0).repeat(self.num_envs, 1)

        self._cache_cable_indices()
        self._cache_cable_reference()
        self._last_task_state: TaskState | None = None
        self._last_reward = torch.zeros(self.num_envs, device=self.device)
        self._last_terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._last_metrics: dict[str, torch.Tensor] = {}
        # DirectRLEnv resets completed environments before ``step`` returns.
        # Keep an immutable transition snapshot so diagnostics can inspect the
        # terminal state rather than the next episode's reset state.
        self._last_transition_diagnostics: dict[
            str, torch.Tensor | dict[str, torch.Tensor]
        ] = {}
        self._reward_step = -1
        # Latch event detection: track previous latch angle and hold counters
        self._previous_latch_angle = torch.zeros(self.num_envs, device=self.device)
        self._latch_deflection_hold_counter = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._latch_release_hold_counter = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )

    def _resolve_gravity_bodies(self) -> None:
        """Cache all moving arm/gripper bodies whose weight loads the arm."""
        arm_link_names = [name.replace("_joint_", "_link_") for name in ARM_JOINT_NAMES]
        arm_link_ids: list[int] = []
        for link_name in arm_link_names:
            matches = [
                body_id
                for body_id, body_name in enumerate(self.robot.body_names)
                if body_name == link_name
            ]
            if len(matches) != 1:
                raise RuntimeError(f"Unable to resolve gravity body {link_name}: {matches}")
            arm_link_ids.append(matches[0])
        gravity_body_ids = list(arm_link_ids)
        for body_id, body_name in enumerate(self.robot.body_names):
            if body_id == 0 or body_id in gravity_body_ids:
                continue
            if "4c2" in body_name.lower() or "gripper" in body_name.lower():
                gravity_body_ids.append(body_id)
        self._gravity_body_ids = gravity_body_ids

    def _setup_scene(self) -> None:
        self._rod_registry.plug_root_joint_mode = str(self.cfg.plug_root_joint_mode)
        self._rod_registry.plug_density_kg_m3 = float(self.cfg.plug_density_kg_m3)
        for name in (
            "d6_linear_target_ke",
            "d6_linear_target_kd",
            "d6_linear_limit_m",
            "d6_linear_limit_ke",
            "d6_linear_limit_kd",
            "d6_angular_target_ke",
            "d6_angular_target_kd",
            "d6_angular_limit_rad",
            "d6_angular_limit_ke",
            "d6_angular_limit_kd",
        ):
            setattr(self._rod_registry, name, float(getattr(self.cfg, name)))
        self._rod_registry.socket_vbd_collision = bool(self.cfg.socket_vbd_collision)
        self._rod_registry.socket_quaternion_xyzw = tuple(float(value) for value in SOCKET_QUAT_XYZW)
        if self.cfg.socket_local_scale is None:
            socket_position, _ = socket_pose_for_uniform_scale(
                float(self.cfg.socket_uniform_scale)
            )
            socket_scale = (float(self.cfg.socket_uniform_scale),) * 3
        else:
            socket_position = SOCKET_POSITION_M
            socket_scale = tuple(float(value) for value in self.cfg.socket_local_scale)
        self._rod_registry.socket_position_m = tuple(float(value) for value in socket_position)
        self._rod_registry.socket_local_scale = socket_scale
        install_rj45_rod_builder_hook(self._rod_registry)
        self.robot = Articulation(self.cfg.robot)
        spawn_fixture_scene(
            stage=self.scene.stage,
            socket_obj=PROJECT_ROOT / "assets/runtime/rj45/socket.obj",
            # The VBD hook owns connector collision.  Keep this USD mesh only
            # as the visible scene representation; a second stage collider
            # would double-count the same physical socket.
            socket_sdf_collision=bool(
                self.cfg.socket_sdf_collision and not self.cfg.socket_vbd_collision
            ),
            socket_stage_collision=not bool(self.cfg.socket_vbd_collision),
            socket_uniform_scale=float(self.cfg.socket_uniform_scale),
            socket_local_scale=self.cfg.socket_local_scale,
        )
        from isaaclab.assets import AssetBaseCfg
        fixtures = ["TableTop", "TableBase", "Socket"]
        assets = [self.cfg.robot] + [AssetBaseCfg(prim_path=f"/World/envs/env_.*/{x}") for x in fixtures]
        plan = cloner.clone_plan_from_env_0(
            self.scene.cfg.clone_cfg, assets, self.scene.num_envs, self.scene.cfg.env_spacing
        )
        cloner.replicate(plan)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations["robot"] = self.robot
        light_cfg = sim_utils.DomeLightCfg(intensity=1800.0, color=(0.85, 0.85, 0.85))
        light_cfg.func("/World/Light", light_cfg)

    def _cache_cable_indices(self) -> None:
        if len(self._rod_registry.rod_body_ids) != self.num_envs:
            raise RuntimeError(
                "RJ45 rod hook did not create one cable per environment: "
                f"{len(self._rod_registry.rod_body_ids)} != {self.num_envs}"
            )
        lengths = {len(body_ids) for body_ids in self._rod_registry.rod_body_ids}
        if len(lengths) != 1 or min(lengths) < 5:
            raise RuntimeError(f"Unexpected cable body topology: {sorted(lengths)}")
        self._rod_body_ids = torch.tensor(
            self._rod_registry.rod_body_ids,
            dtype=torch.long,
            device=self.device,
        )
        self._plug_global_body_ids = torch.tensor(
            self._rod_registry.plug_body_ids,
            dtype=torch.long,
            device=self.device,
        )
        self._latch_global_body_ids = torch.tensor(
            self._rod_registry.latch_body_ids,
            dtype=torch.long,
            device=self.device,
        )
        self._mount_global_body_ids = torch.tensor(
            self._rod_registry.mount_body_ids,
            dtype=torch.long,
            device=self.device,
        )
        if self.cfg.socket_vbd_collision:
            socket_shape_ids = self._rod_registry.socket_shape_ids
            if len(socket_shape_ids) != self.num_envs or any(shape_id < 0 for shape_id in socket_shape_ids):
                raise RuntimeError(
                    "VBD socket collision was requested but the per-world hook did not "
                    f"create one static socket shape per environment: {socket_shape_ids}"
                )

        model = NewtonManager.get_model()
        body_world = model.body_world.numpy()
        labels = [
            str(label).rsplit("/", 1)[-1].removeprefix("tn__").removesuffix("_")
            for label in model.body_label
        ]
        gripper_ids: list[list[int]] = []
        arm_ids: list[list[int]] = []
        for env_id in range(self.num_envs):
            world_ids = [body_id for body_id, world in enumerate(body_world) if int(world) == env_id]
            env_gripper = [
                body_id
                for body_id in world_ids
                if labels[body_id] == "4C2_baselink" or labels[body_id].startswith("4C2_Link")
            ]
            env_arm = [
                body_id
                for body_id in world_ids
                if body_id not in env_gripper
                and body_id not in self._rod_registry.rod_body_ids[env_id]
                and body_id != self._rod_registry.mount_body_ids[env_id]
                and body_id != self._rod_registry.plug_body_ids[env_id]
                and body_id != self._rod_registry.latch_body_ids[env_id]
            ]
            gripper_ids.append(env_gripper)
            arm_ids.append(env_arm)
        if len({len(ids) for ids in gripper_ids}) != 1 or len({len(ids) for ids in arm_ids}) != 1:
            raise RuntimeError("Robot body topology differs between cloned environments")
        self._gripper_global_body_ids = torch.tensor(gripper_ids, dtype=torch.long, device=self.device)
        self._arm_global_body_ids = torch.tensor(arm_ids, dtype=torch.long, device=self.device)
        # Pair diagnostics are deliberately keyed by VBD shape IDs, not by
        # the root-joint feedback wrench.  The latter correctly includes both
        # plug and latch loads, but cannot prove latch-to-socket contact.
        shape_world = model.shape_world.numpy()
        self._socket_shape_world_ids = torch.full(
            (int(model.shape_count),), -1, dtype=torch.long, device=self.device
        )
        self._latch_shape_world_ids = torch.full_like(self._socket_shape_world_ids, -1)
        for shape_id, label in enumerate(model.shape_label):
            if "socket" in str(label).lower():
                self._socket_shape_world_ids[shape_id] = int(shape_world[shape_id])
        for env_id, shape_id in enumerate(self._rod_registry.latch_shape_ids):
            self._latch_shape_world_ids[int(shape_id)] = env_id
        if self.cfg.socket_vbd_collision:
            for env_id, shape_id in enumerate(self._rod_registry.socket_shape_ids):
                if int(shape_world[int(shape_id)]) != env_id:
                    raise RuntimeError(
                        "VBD socket shape was assigned to the wrong cloned world: "
                        f"shape={shape_id}, shape_world={shape_world[int(shape_id)]}, env={env_id}"
                    )

    def _cache_cable_reference(self) -> None:
        body_q = wp.to_torch(NewtonManager.get_state_0().body_q)
        self._rod_reference_q = body_q[self._rod_body_ids].clone()
        self._plug_reference_q = body_q[self._plug_global_body_ids].clone()
        self._latch_reference_q = body_q[self._latch_global_body_ids].clone()
        self._initial_plug_position_w = self._plug_reference_q[:, :3].clone()
        self._initial_plug_quaternion_w = self._plug_reference_q[:, 3:7].clone()
        segment_lengths = torch.linalg.norm(
            self._rod_reference_q[:, 1:, :3] - self._rod_reference_q[:, :-1, :3],
            dim=-1,
        )
        self._rod_rest_length = segment_lengths.sum(dim=-1)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.previous_actions[:] = self.actions
        self.actions[:] = torch.clamp(actions, -1.0, 1.0)
        if bool(self.cfg.hold_after_success) and not bool(self.cfg.allow_post_success_smoke_action):
            self.actions[self._success_latched] = 0.0
        alpha = float(self.cfg.action_ema_alpha)
        self._ema_actions[:] = alpha * self.actions + (1.0 - alpha) * self._ema_actions
        if bool(self.cfg.hold_after_success) and not bool(self.cfg.allow_post_success_smoke_action):
            self._ema_actions[self._success_latched] = 0.0

    def _apply_action(self) -> None:
        current_q = self.robot.data.joint_pos.torch[:, self._arm_joint_ids]
        jacobian = self._ee_jacobian()
        position_delta = self._ema_actions[:, :3] * float(self.cfg.action_position_scale_m)
        socket_axis = self._socket_axis_w / torch.clamp(
            torch.linalg.norm(self._socket_axis_w, dim=-1, keepdim=True), min=1.0e-9
        )
        requested_axial_delta = torch.sum(position_delta * socket_axis, dim=-1, keepdim=True)
        lateral_delta = position_delta - requested_axial_delta * socket_axis
        bounded_axial_delta = torch.clamp(
            requested_axial_delta,
            min=-float(self.cfg.max_axial_action_step_m),
            max=float(self.cfg.max_axial_action_step_m),
        )
        task_delta = torch.cat(
            (
                lateral_delta + bounded_axial_delta * socket_axis,
                self._ema_actions[:, 3:] * float(self.cfg.action_rotation_scale_rad),
            ),
            dim=-1,
        )
        delta_q = []
        damping = float(self.cfg.ik_damping)
        for env_id in range(self.num_envs):
            jac = jacobian[env_id]
            lhs = jac @ jac.transpose(0, 1)
            eye = torch.eye(6, dtype=jac.dtype, device=jac.device)
            solved = torch.linalg.solve(
                lhs + damping * eye,
                task_delta[env_id].unsqueeze(-1),
            ).squeeze(-1)
            delta_q.append(jac.transpose(0, 1) @ solved)
        delta_q_tensor = torch.stack(delta_q, dim=0)
        max_step = float(self.cfg.ik_max_joint_step_rad)
        scale = torch.clamp(
            max_step / torch.clamp(torch.amax(torch.abs(delta_q_tensor), dim=-1, keepdim=True), min=1.0e-9),
            max=1.0,
        )
        # Normal PPO actions retain their one-step resolved-rate semantics.
        # The deterministic mount-impedance smoke test instead integrates the
        # joint target.  That distinction is essential for compliant contact:
        # a plug stopped at a latch must leave a persistent arm-position error
        # (and hence a bounded actuator/D6 load), not have its target reset to
        # the measured joint position every step.
        target_base = (
            self._joint_target
            if self._smoke_accumulate_joint_target_active
            else current_q
        )
        candidate_target = torch.clamp(
            target_base + scale * delta_q_tensor,
            min=self._joint_lower,
            max=self._joint_upper,
        )
        active_action = torch.amax(torch.abs(self._ema_actions), dim=-1, keepdim=True) > 1.0e-6
        self._joint_target[:] = torch.where(
            active_action,
            candidate_target,
            self._joint_target,
        )
        current_qd = self.robot.data.joint_vel.torch[:, self._arm_joint_ids]
        gravity_effort = self._gravity_comp()
        joint_error = self._joint_target - current_q
        if self._stage == CurriculumStage.INSERTION:
            arm_kp = (
                INSERTION_ARM_KP_SCALE
                * self._smoke_arm_kp_scale
                * self._joint_kp
            )
            arm_kd = INSERTION_ARM_KD_SCALE * self._joint_kd
        else:
            arm_kp = self._joint_kp
            arm_kd = self._joint_kd
        arm_effort = gravity_effort + arm_kp * joint_error - arm_kd * current_qd
        arm_effort = torch.clamp(
            arm_effort,
            min=-self._arm_effort_limit,
            max=self._arm_effort_limit,
        )
        self._last_gravity_effort[:] = gravity_effort
        self._last_arm_effort[:] = arm_effort
        self._last_joint_error[:] = joint_error
        self.robot.set_joint_effort_target_index(
            target=arm_effort,
            joint_ids=self._arm_joint_ids,
        )
        # The 6-D policy never commands the gripper. Apply explicit PD effort
        # toward the mechanically closed pose; plug contact supplies the
        # opposing force and the other five joints follow via NewtonMimicAPI.
        gripper_q = self.robot.data.joint_pos.torch[:, [self._gripper_leader_joint_id]]
        gripper_qd = self.robot.data.joint_vel.torch[:, [self._gripper_leader_joint_id]]
        gripper_effort = (
            GRIPPER_EXPLICIT_KP * (self._gripper_hold_target - gripper_q)
            - GRIPPER_EXPLICIT_KD * gripper_qd
        )
        gripper_effort = torch.clamp(
            gripper_effort,
            min=-GRIPPER_EFFORT_LIMIT_NM,
            max=GRIPPER_EFFORT_LIMIT_NM,
        )
        self._last_gripper_effort[:] = gripper_effort
        self.robot.set_joint_effort_target_index(
            target=gripper_effort,
            joint_ids=[self._gripper_leader_joint_id],
        )

    def set_smoke_accumulate_joint_target(self, active: bool) -> None:
        """Toggle persistent arm-target integration for a single smoke rollout.

        The caller must enable this only after the free-space approach has
        reached its mouth guard.  Enabling it at reset would integrate many
        millimetres of Cartesian error before the arm has settled and create a
        non-physical launch impulse.
        """

        self._smoke_accumulate_joint_target_active = bool(active)

    def set_smoke_arm_kp_scale(self, scale: float) -> None:
        """Scale arm stiffness for a deterministic force-probe withdrawal."""

        if scale <= 0.0:
            raise ValueError("Smoke arm KP scale must be positive")
        self._smoke_arm_kp_scale = float(scale)

    def _gravity_comp(self) -> torch.Tensor:
        """Compute arm gravity compensation from COM Jacobians and body masses."""
        jacobians = self.robot.data.body_com_jacobian_w.torch
        if self._gravity_jacobian_body_rows is None or self._arm_jacobian_column_ids is None:
            self._configure_jacobian_indices(jacobians)
        body_mass = self.robot.data.body_mass.torch[:, self._gravity_body_ids]
        linear_jacobian = jacobians[
            :, self._gravity_jacobian_body_rows, 0:3, :
        ][:, :, :, self._arm_jacobian_column_ids]
        generalized_gravity = (
            linear_jacobian * self._gravity_w.reshape(1, 1, 3, 1)
        ).sum(dim=2) * body_mass.unsqueeze(-1)
        return -generalized_gravity.sum(dim=1)

    def _configure_jacobian_indices(self, jacobians: torch.Tensor) -> None:
        """Resolve body-row and arm-DoF offsets for fixed/floating backends."""
        body_row_offset = len(self.robot.body_names) - jacobians.shape[1]
        if body_row_offset not in (0, 1):
            raise RuntimeError(f"Unexpected Jacobian body count: {tuple(jacobians.shape)}")
        gravity_rows = [body_id - body_row_offset for body_id in self._gravity_body_ids]
        if any(row < 0 or row >= jacobians.shape[1] for row in gravity_rows):
            raise RuntimeError(
                f"Gravity bodies {self._gravity_body_ids} are incompatible with "
                f"Jacobian shape {tuple(jacobians.shape)}"
            )
        base_dof_count = jacobians.shape[-1] - len(self.robot.joint_names)
        if base_dof_count not in (0, 6):
            raise RuntimeError(f"Unexpected Jacobian DoF count: {tuple(jacobians.shape)}")
        self._gravity_jacobian_body_rows = torch.tensor(
            gravity_rows,
            device=self.device,
            dtype=torch.long,
        )
        self._arm_jacobian_column_ids = torch.tensor(
            [base_dof_count + joint_id for joint_id in self._arm_joint_ids],
            device=self.device,
            dtype=torch.long,
        )

    def _ee_jacobian(self) -> torch.Tensor:
        jacobians = self.robot.data.body_link_jacobian_w.torch
        if self._arm_jacobian_column_ids is None:
            self._configure_jacobian_indices(jacobians)
        if self._ee_jacobian_body_row is None:
            body_row_offset = len(self.robot.body_names) - jacobians.shape[1]
            if body_row_offset not in (0, 1):
                raise RuntimeError(f"Unexpected Jacobian body count: {tuple(jacobians.shape)}")
            self._ee_jacobian_body_row = self._mount_body_id - body_row_offset
        plug_jacobian = jacobians[:, self._ee_jacobian_body_row, :, :][
            :, :, self._arm_jacobian_column_ids
        ].clone().contiguous()
        mount_quat = self.robot.data.body_quat_w.torch[:, self._mount_body_id]
        local_offset = torch.tensor(
            BASELINK_TO_PLUG_XYZW[:3],
            device=self.device,
            dtype=plug_jacobian.dtype,
        ).unsqueeze(0).expand(self.num_envs, -1)
        offset_w = _quat_rotate(mount_quat, local_offset)
        angular_columns = plug_jacobian[:, 3:6, :].transpose(1, 2)
        plug_jacobian[:, 0:3, :] += torch.cross(
            angular_columns,
            offset_w.unsqueeze(1).expand_as(angular_columns),
            dim=-1,
        ).transpose(1, 2)
        return plug_jacobian

    def _plug_pose_and_twist(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        state = NewtonManager.get_state_0()
        body_q = wp.to_torch(state.body_q)[self._plug_global_body_ids]
        body_qd = wp.to_torch(state.body_qd)[self._plug_global_body_ids]
        return body_q[:, :3], body_q[:, 3:7], body_qd

    def _target_position_w(self) -> torch.Tensor:
        if self._stage == CurriculumStage.REACH:
            return self._socket_mouth_w + PREINSERT_DISTANCE_ABOVE_SOCKET_M * self._socket_axis_w
        if self._stage == CurriculumStage.PREINSERT:
            return self._socket_mouth_w
        return self._socket_mouth_w - INSERTION_SUCCESS_DEPTH_M * self._socket_axis_w

    def _proxy_feedback(self) -> torch.Tensor:
        wrenches = NewtonRj45CoupledManager.proxy_feedback_wrenches()
        if wrenches is None:
            return torch.zeros(
                (NewtonManager.get_model().body_count, 6),
                dtype=torch.float32,
                device=self.device,
            )
        return wp.to_torch(wrenches)

    def _raw_proxy_feedback(self) -> torch.Tensor:
        """Return raw contact-only root feedback and reconstructed non-root harvest."""
        snapshot = NewtonRj45CoupledManager.proxy_feedback_state()
        if snapshot is None:
            return self._proxy_feedback()
        blended_wp, previous_wp, proxy_ids_wp, relaxation, mode = snapshot
        blended = wp.to_torch(blended_wp)
        if previous_wp is None or relaxation <= 0.0 or "aitken" in mode.lower():
            return blended
        previous = wp.to_torch(previous_wp)
        proxy_ids = wp.to_torch(proxy_ids_wp).long()
        raw = torch.zeros_like(blended)
        raw[proxy_ids] = (
            blended[proxy_ids] - (1.0 - relaxation) * previous
        ) / relaxation
        # The custom coupler replaces plug-root entries after upstream
        # blending with contact-only values; reconstructing them would divide
        # an already raw wrench by α.
        if NewtonRj45CoupledManager.plug_root_feedback_is_unrelaxed():
            raw[self._mount_global_body_ids] = blended[self._mount_global_body_ids]
        return raw

    def _unclamped_root_contact_feedback(self) -> torch.Tensor:
        """Return the contact-only plug-root wrench before the 60-N safety clamp."""
        wrenches = NewtonRj45CoupledManager.plug_root_contact_wrenches_unclamped()
        if wrenches is None:
            return torch.zeros(
                (NewtonManager.get_model().body_count, 6),
                dtype=torch.float32,
                device=self.device,
            )
        return wp.to_torch(wrenches)

    def _wrist_frame_wrench(self, global_wrenches: torch.Tensor) -> torch.Tensor:
        """Rotate harvested parent-body wrenches from world into wrist frame."""
        root_wrench_w = global_wrenches[self._mount_global_body_ids]
        mount_quat_w = self.robot.data.body_quat_w.torch[:, self._mount_body_id]
        world_to_wrist = _quat_conjugate(mount_quat_w)
        return torch.cat(
            (
                _quat_rotate(world_to_wrist, root_wrench_w[:, :3]),
                _quat_rotate(world_to_wrist, root_wrench_w[:, 3:]),
            ),
            dim=-1,
        )

    def _latch_angle(self) -> torch.Tensor:
        """Measure the latch twist about the plug-local -X hinge axis."""
        body_q = wp.to_torch(NewtonManager.get_state_0().body_q)
        plug_quat = body_q[self._plug_global_body_ids, 3:7]
        latch_quat = body_q[self._latch_global_body_ids, 3:7]
        relative = _quat_multiply(_quat_conjugate(plug_quat), latch_quat)
        hinge_axis = torch.tensor(
            (-1.0, 0.0, 0.0),
            dtype=relative.dtype,
            device=self.device,
        )
        sin_half = torch.sum(relative[:, :3] * hinge_axis.unsqueeze(0), dim=-1)
        angle = 2.0 * torch.atan2(sin_half, relative[:, 3])
        return torch.atan2(torch.sin(angle), torch.cos(angle)).unsqueeze(-1)

    def socket_latch_contact_summary(self) -> dict[str, torch.Tensor]:
        """Return direct VBD socket--latch contact counts and N/T magnitudes.

        This is smoke telemetry only.  It reads the installed proxy contact
        buffers after the VBD solve, so a non-zero count is evidence of the
        required physical pair rather than an inferred root wrench.  Socket
        shapes are static and can be assigned to either direction of the
        staggered proxy map; inspecting only ``robot -> connector`` therefore
        misses a real latch--socket collision in some cloned VBD scenes.
        Search every installed proxy contact buffer and retain the strongest
        matched socket--latch result per environment.
        """
        zeros = torch.zeros((self.num_envs, 1), dtype=torch.float32, device=self.device)
        count = zeros.clone()
        normal_sum = zeros.clone()
        tangent_sum = zeros.clone()
        # Coupled proxy buffers are normally sufficient.  Keep the manager's
        # global buffer as a second source because static fixture shapes can
        # be retained there instead of in a directional proxy buffer.
        contact_buffers = []
        proxy_state = NewtonManager._solver.get_proxy_collision_state()
        for source, destination in proxy_state:
            contacts = NewtonManager._solver.get_proxy_contacts(source, destination)
            if contacts is None:
                continue
            contact_buffers.append(contacts)
        global_contacts = NewtonManager.get_contacts()
        if global_contacts is not None:
            contact_buffers.append(global_contacts)
        for contacts in contact_buffers:
            contact_count = int(wp.to_torch(contacts.rigid_contact_count)[0].item())
            if contact_count <= 0:
                continue
            shape0 = wp.to_torch(contacts.rigid_contact_shape0)[:contact_count].long()
            shape1 = wp.to_torch(contacts.rigid_contact_shape1)[:contact_count].long()
            latch0 = self._latch_shape_world_ids[shape0]
            latch1 = self._latch_shape_world_ids[shape1]
            socket0 = self._socket_shape_world_ids[shape0]
            socket1 = self._socket_shape_world_ids[shape1]
            env_id = torch.where(latch0 >= 0, latch0, latch1)
            matched = ((latch0 >= 0) & (socket1 == latch0)) | (
                (latch1 >= 0) & (socket0 == latch1)
            )
            if not bool(torch.any(matched).item()):
                continue
            env_id = env_id[matched]
            force = wp.to_torch(contacts.rigid_contact_force)[:contact_count][matched]
            normal = wp.to_torch(contacts.rigid_contact_normal)[:contact_count][matched]
            # Contact normals may be oriented in either pair order.  Keep the
            # signed projection while removing the normal component; using its
            # absolute value in that subtraction would turn an opposite-oriented
            # normal force into a spurious tangential component.
            normal_projection = torch.sum(force * normal, dim=-1)
            normal_force = torch.abs(normal_projection)
            tangent_force = torch.linalg.norm(
                force - normal_projection.unsqueeze(-1) * normal,
                dim=-1,
            )
            candidate_count = zeros.clone()
            candidate_normal = zeros.clone()
            candidate_tangent = zeros.clone()
            index = env_id.unsqueeze(-1)
            candidate_count.scatter_add_(0, index, torch.ones_like(index, dtype=torch.float32))
            candidate_normal.scatter_add_(0, index, normal_force.unsqueeze(-1))
            candidate_tangent.scatter_add_(0, index, tangent_force.unsqueeze(-1))
            # A contact pair is normally present in one proxy direction.  If a
            # future coupling configuration exposes it in both directions, do
            # not double-count the same physical load.
            use_candidate = candidate_normal > normal_sum
            count = torch.where(use_candidate, candidate_count, count)
            tangent_sum = torch.where(use_candidate, candidate_tangent, tangent_sum)
            normal_sum = torch.maximum(normal_sum, candidate_normal)
        return {"count": count, "normal_n": normal_sum, "tangent_n": tangent_sum}

    def _update_latch_event_memory(
        self,
        latch_angle: torch.Tensor,
        insertion_depth: torch.Tensor,
        contact_summary: dict[str, torch.Tensor],
    ) -> None:
        """Update contact-backed latch deflection-release event memory.

        Deflection phase: requires direct socket-latch contact with sufficient
        normal force and negative latch angle.

        Release phase: after deflection, requires depth >= retention threshold
        and latch angle rebounded toward zero.
        """
        # Squeeze to ensure 1D tensors for comparison
        latch_angle_1d = latch_angle.squeeze(-1) if latch_angle.ndim > 1 else latch_angle
        insertion_depth_1d = insertion_depth.squeeze(-1) if insertion_depth.ndim > 1 else insertion_depth
        contact_count = contact_summary["count"].squeeze(-1)
        contact_force = contact_summary["normal_n"].squeeze(-1)

        # Deflection detection: contact + force + negative angle
        deflection_instant = (
            (contact_count > 0)
            & (contact_force >= float(self.cfg.latch_deflection_force_threshold_n))
            & (latch_angle_1d < float(self.cfg.latch_deflection_angle_threshold_rad))
        )
        # Hold counter for deflection stability
        self._latch_deflection_hold_counter = torch.where(
            deflection_instant,
            self._latch_deflection_hold_counter + 1,
            torch.zeros_like(self._latch_deflection_hold_counter),
        )
        deflection_held = (
            self._latch_deflection_hold_counter
            >= int(self.cfg.latch_deflection_contact_hold_steps)
        )
        self._task_core.latch_deflection_seen |= deflection_held

        # Release detection: after deflection, depth reached and angle rebounded
        release_instant = (
            self._task_core.latch_deflection_seen
            & (insertion_depth_1d >= float(self.cfg.latch_release_min_depth_m))
            & (latch_angle_1d > float(self.cfg.latch_release_angle_threshold_rad))
        )
        # Hold counter for release stability
        self._latch_release_hold_counter = torch.where(
            release_instant,
            self._latch_release_hold_counter + 1,
            torch.zeros_like(self._latch_release_hold_counter),
        )
        release_held = (
            self._latch_release_hold_counter >= int(self.cfg.latch_release_hold_steps)
        )
        self._task_core.latch_release_seen |= release_held

        # Event complete when both deflection and release seen
        self._task_core.latch_event_complete[:] = (
            self._task_core.latch_deflection_seen & self._task_core.latch_release_seen
        )

        # Update previous angle for next step
        self._previous_latch_angle.copy_(latch_angle_1d)

    def _cable_features(
        self,
        feedback: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        body_q = wp.to_torch(NewtonManager.get_state_0().body_q)
        positions = body_q[self._rod_body_ids, :3]
        first_directions = positions[:, 1:5] - positions[:, :4]
        first_directions = first_directions / torch.clamp(
            torch.linalg.norm(first_directions, dim=-1, keepdim=True),
            min=1.0e-9,
        )
        all_segments = positions[:, 1:] - positions[:, :-1]
        segment_lengths = torch.linalg.norm(all_segments, dim=-1)
        directions = all_segments / torch.clamp(segment_lengths.unsqueeze(-1), min=1.0e-9)
        bends = torch.sum(directions[:, 1:] * directions[:, :-1], dim=-1)
        bend_angles = torch.acos(torch.clamp(bends, -1.0, 1.0))
        mean_adjacent_length = 0.5 * (segment_lengths[:, 1:] + segment_lengths[:, :-1])
        curvature = bend_angles / torch.clamp(mean_adjacent_length, min=1.0e-6)
        max_curvature = torch.amax(
            curvature[:, CABLE_CURVATURE_IGNORED_ROOT_BENDS:],
            dim=-1,
            keepdim=True,
        )
        strain = (
            segment_lengths.sum(dim=-1) / torch.clamp(self._rod_rest_length, min=1.0e-9) - 1.0
        ).unsqueeze(-1)
        cable_com = positions.mean(dim=1) - self._socket_mouth_w
        cable_tail = positions[:, -1] - self._socket_mouth_w

        feedback_force = torch.linalg.norm(feedback[:, :3], dim=-1)
        gripper_contacts = (feedback_force[self._gripper_global_body_ids] > 1.0e-4).sum(dim=-1)
        arm_contacts = (feedback_force[self._arm_global_body_ids] > 1.0e-4).sum(dim=-1)
        contact_counts = torch.stack((gripper_contacts, arm_contacts), dim=-1).float()
        return (
            first_directions.reshape(self.num_envs, 12),
            cable_com,
            cable_tail,
            max_curvature,
            strain,
            contact_counts,
        )

    def _build_task_state(self) -> TaskState:
        plug_pos, plug_quat, plug_twist = self._plug_pose_and_twist()
        target_pos = self._target_position_w()
        clean_position_error = target_pos - plug_pos
        clean_rotation_error = _rotation_vector(plug_quat, self._target_quaternion_w)
        noisy_position_error = clean_position_error + torch.randn_like(clean_position_error) * float(
            self.cfg.socket_position_noise_m
        )
        noisy_rotation_error = clean_rotation_error + torch.randn_like(clean_rotation_error) * float(
            self.cfg.socket_rotation_noise_rad
        )

        plug_axis = _quat_rotate(
            plug_quat,
            torch.tensor((0.0, -1.0, 0.0), device=self.device, dtype=plug_pos.dtype)
            .unsqueeze(0)
            .expand(self.num_envs, -1),
        )
        axis_error = torch.acos(
            torch.clamp(torch.sum(plug_axis * self._socket_axis_w, dim=-1), -1.0, 1.0)
        )
        mouth_to_plug = plug_pos - self._socket_mouth_w
        axial_height = torch.sum(mouth_to_plug * self._socket_axis_w, dim=-1)
        insertion_depth = -axial_height
        lateral_vector = mouth_to_plug - axial_height.unsqueeze(-1) * self._socket_axis_w
        lateral_error = torch.linalg.norm(lateral_vector, dim=-1)

        feedback = self._proxy_feedback()
        wrist_wrench = self._wrist_frame_wrench(feedback)
        # The former cable-root proxy wrench is now the load-bearing plug-root
        # wrist wrench. Do not reinterpret insertion force as cable tension.
        cable_root_tension = torch.zeros(
            (self.num_envs, 1),
            dtype=wrist_wrench.dtype,
            device=self.device,
        )
        cable_features = self._cable_features(feedback)
        return TaskState(
            joint_pos=self.robot.data.joint_pos.torch[:, self._arm_joint_ids],
            joint_vel=self.robot.data.joint_vel.torch[:, self._arm_joint_ids],
            noisy_plug_to_target_pose=torch.cat(
                (noisy_position_error, noisy_rotation_error),
                dim=-1,
            ),
            clean_plug_to_target_pose=torch.cat(
                (clean_position_error, clean_rotation_error),
                dim=-1,
            ),
            plug_twist=plug_twist,
            wrist_wrench=wrist_wrench,
            cable_root_tension=cable_root_tension,
            previous_action=self.previous_actions,
            cable_directions=cable_features[0],
            cable_com=cable_features[1],
            cable_tail_position=cable_features[2],
            cable_max_curvature=cable_features[3],
            cable_strain=cable_features[4],
            cable_contact_counts=cable_features[5],
            latch_angle=self._latch_angle(),
            keypoint_distance=torch.linalg.norm(clean_position_error, dim=-1),
            axis_error=axis_error,
            insertion_depth=insertion_depth,
            lateral_error=lateral_error,
        )

    def _get_observations(self) -> dict[str, torch.Tensor]:
        self._last_task_state = self._build_task_state()
        return self._task_core.observations(self._last_task_state)

    def _compute_reward_and_termination(self) -> None:
        state = self._build_task_state()
        observations = self._task_core.observations(state)
        finite_mask = torch.isfinite(observations["critic"]).all(dim=-1)
        if self._stage == CurriculumStage.REACH:
            plug_speed = torch.linalg.norm(state.plug_twist[:, :3], dim=-1)
            tension = state.cable_root_tension.squeeze(-1)
            self._task_core.success_counter, success = update_stage_r_success(
                position_error=state.keypoint_distance,
                axis_error=state.axis_error,
                plug_speed=plug_speed,
                cable_tension=tension,
                counter=self._task_core.success_counter,
                position_tolerance=STAGE_R_SUCCESS_POSITION_M,
                axis_tolerance=STAGE_R_SUCCESS_AXIS_RAD,
                speed_tolerance=STAGE_R_SUCCESS_SPEED_M_S,
                tension_limit=CABLE_TENSION_SUCCESS_LIMIT_N,
                hold_steps=STAGE_R_HOLD_STEPS,
            )
            force_norm = torch.linalg.norm(state.wrist_wrench[:, :3], dim=-1)
            torque_norm = torch.linalg.norm(state.wrist_wrench[:, 3:], dim=-1)
            failures = compute_failure_masks(
                insertion_depth=state.insertion_depth,
                wrist_force_norm=force_norm,
                wrist_torque_norm=torque_norm,
                cable_tension=tension,
                cable_max_curvature=state.cable_max_curvature.squeeze(-1),
                finite_mask=finite_mask,
                total_depth_m=1.0,
                force_termination_n=45.0,
                torque_termination_nm=5.0,
                tension_termination_n=CABLE_TENSION_TERMINATION_N,
                curvature_termination_rad_m=CABLE_CURVATURE_TERMINATION_RAD_M,
            )
            joint_limit_violation = torch.any(
                (state.joint_pos <= self._joint_lower + 1.0e-3)
                | (state.joint_pos >= self._joint_upper - 1.0e-3),
                dim=-1,
            )
            reward, terms = compute_stage_r_reward(
                position_error=state.keypoint_distance,
                axis_error=state.axis_error,
                success=success,
                action=self.actions,
                previous_action=self.previous_actions,
                joint_limit_violation=joint_limit_violation,
                cable_tension=tension,
                cable_max_curvature=state.cable_max_curvature.squeeze(-1),
                tension_limit=CABLE_TENSION_SUCCESS_LIMIT_N,
                curvature_limit=CABLE_CURVATURE_LIMIT_RAD_M,
            )
            terminated = success | torch.stack(tuple(failures.values()), dim=0).any(dim=0)
            metrics = {**terms, **failures, "success": success}
        else:
            # Update latch event memory for insertion stage
            if bool(self.cfg.latch_event_required_for_success):
                contact_summary = self.socket_latch_contact_summary()
                self._update_latch_event_memory(
                    latch_angle=state.latch_angle,
                    insertion_depth=state.insertion_depth,
                    contact_summary=contact_summary,
                )
            reward, terminated, metrics = self._task_core.reward_and_done(
                state=state,
                action=self.actions,
                finite_mask=finite_mask,
                tension_termination_n=CABLE_TENSION_TERMINATION_N,
                require_latch_event=bool(self.cfg.latch_event_required_for_success),
            )
        if bool(self.cfg.hold_after_success):
            success = metrics["success"]
            newly_latched = success & ~self._success_latched
            self._success_latched |= success
            if torch.any(newly_latched) and not bool(self.cfg.allow_post_success_smoke_action):
                self._joint_target[newly_latched] = self.robot.data.joint_pos.torch[
                    newly_latched
                ][:, self._arm_joint_ids]
                self.actions[newly_latched] = 0.0
                self.previous_actions[newly_latched] = 0.0
                self._ema_actions[newly_latched] = 0.0
            failure_names = (
                "through_bottom",
                "over_force",
                "over_torque",
                "over_tension",
                "over_curvature",
                "non_finite",
            )
            terminated = torch.stack(
                tuple(metrics[name] for name in failure_names),
                dim=0,
            ).any(dim=0)
        self._last_task_state = state
        self._last_reward = reward
        self._last_terminated = terminated
        self._last_metrics = metrics
        raw_global_wrench = self._raw_proxy_feedback()
        raw_mount_wrench_world = raw_global_wrench[self._mount_global_body_ids]
        unclamped_global_wrench = self._unclamped_root_contact_feedback()
        unclamped_mount_wrench_world = unclamped_global_wrench[self._mount_global_body_ids]
        raw_wrist_wrench = self._wrist_frame_wrench(raw_global_wrench)
        attachment_quaternion = self.robot.data.body_quat_w.torch[:, self._mount_body_id]
        # Capture latch contact diagnostics for insertion stage
        latch_contact_summary = {}
        if self._stage == CurriculumStage.INSERTION:
            contact_data = self.socket_latch_contact_summary()
            latch_contact_summary = {
                "latch_contact_count": contact_data["count"].squeeze(-1).clone(),
                "latch_contact_force_n": contact_data["normal_n"].squeeze(-1).clone(),
                "latch_angle_rad": state.latch_angle.clone(),
            }
        self._last_transition_diagnostics = {
            "raw_root_wrench_world": raw_mount_wrench_world.clone(),
            "unclamped_root_wrench_world": unclamped_mount_wrench_world.clone(),
            "raw_root_force_n": torch.linalg.norm(raw_wrist_wrench[:, :3], dim=-1).clone(),
            "raw_root_force_world_n": torch.linalg.norm(
                raw_mount_wrench_world[:, :3], dim=-1
            ).clone(),
            "raw_root_torque_world_nm": torch.linalg.norm(
                raw_mount_wrench_world[:, 3:], dim=-1
            ).clone(),
            "unclamped_root_force_world_n": torch.linalg.norm(
                unclamped_mount_wrench_world[:, :3], dim=-1
            ).clone(),
            "unclamped_root_torque_world_nm": torch.linalg.norm(
                unclamped_mount_wrench_world[:, 3:], dim=-1
            ).clone(),
            "wrist_force_n": torch.linalg.norm(state.wrist_wrench[:, :3], dim=-1).clone(),
            "wrist_torque_nm": torch.linalg.norm(state.wrist_wrench[:, 3:], dim=-1).clone(),
            "attachment_body_quaternion_xyzw": attachment_quaternion.clone(),
            "insertion_depth_m": state.insertion_depth.clone(),
            "plug_speed_m_s": torch.linalg.norm(state.plug_twist[:, :3], dim=-1).clone(),
            "cable_contact_counts": state.cable_contact_counts.clone(),
            **latch_contact_summary,
            "failure_masks": {
                name: value.clone()
                for name, value in metrics.items()
                if isinstance(value, torch.Tensor) and value.dtype == torch.bool
            },
        }
        self._reward_step = self.common_step_counter
        self.extras["log"] = {
            f"task/{name}": value.float().mean()
            for name, value in metrics.items()
            if isinstance(value, torch.Tensor) and value.ndim >= 1
        }

    def transition_diagnostics(self) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        """Return the reset-safe state snapshot from the latest environment transition."""
        return self._last_transition_diagnostics

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_reward_and_termination()
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        if bool(self.cfg.hold_after_success):
            timeout &= ~self._success_latched
        return self._last_terminated, timeout

    def _get_rewards(self) -> torch.Tensor:
        if self._reward_step != self.common_step_counter:
            self._compute_reward_and_termination()
        return self._last_reward

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor) -> None:
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        super()._reset_idx(env_ids)
        names = STAGE_ANCHOR_NAMES[self._stage]
        selected = torch.randint(len(names), (len(env_ids),), device=self.device)
        selected_names = [names[int(index)] for index in selected.detach().cpu().tolist()]
        arm_position = torch.stack([self._anchors[name] for name in selected_names], dim=0)
        if float(self.cfg.reset_joint_noise_rad) > 0.0:
            arm_position += (
                2.0 * torch.rand_like(arm_position) - 1.0
            ) * float(self.cfg.reset_joint_noise_rad)
        full_position = self.robot.data.default_joint_pos.torch[env_ids].clone()
        full_velocity = self.robot.data.default_joint_vel.torch[env_ids].clone()
        full_position[:, self._arm_joint_ids] = arm_position
        self.robot.write_joint_position_to_sim_index(position=full_position, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=full_velocity, env_ids=env_ids)
        self._joint_target[env_ids] = arm_position
        self.robot.set_joint_position_target_index(
            target=arm_position,
            joint_ids=self._arm_joint_ids,
            env_ids=env_ids,
        )
        self._last_gripper_effort[env_ids] = 0.0

        target_plug_position = torch.stack(
            [self._anchor_positions[name] for name in selected_names],
            dim=0,
        ) + self.scene.env_origins[env_ids]
        target_plug_quaternion = torch.stack(
            [self._anchor_quaternions[name] for name in selected_names],
            dim=0,
        )
        self._relocate_connector(env_ids, target_plug_position, target_plug_quaternion)
        self._task_core.reset(env_ids)
        self._success_latched[env_ids] = False
        self.actions[env_ids] = 0.0
        self.previous_actions[env_ids] = 0.0
        self._ema_actions[env_ids] = 0.0
        # Reset latch event detection state
        self._previous_latch_angle[env_ids] = 0.0
        self._latch_deflection_hold_counter[env_ids] = 0
        self._latch_release_hold_counter[env_ids] = 0

    def _relocate_connector(
        self,
        env_ids: torch.Tensor,
        target_plug_position: torch.Tensor,
        target_plug_quaternion: torch.Tensor,
    ) -> None:
        delta_quaternion = _quat_multiply(
            target_plug_quaternion,
            _quat_conjugate(self._initial_plug_quaternion_w[env_ids]),
        )
        def relocated(reference_q: torch.Tensor) -> torch.Tensor:
            relative_position = (
                reference_q[..., :3] - self._initial_plug_position_w[env_ids].unsqueeze(1)
            )
            expanded_delta = delta_quaternion.unsqueeze(1).expand(-1, reference_q.shape[1], -1)
            relocated_position = target_plug_position.unsqueeze(1) + _quat_rotate(
                expanded_delta,
                relative_position,
            )
            relocated_quaternion = _quat_multiply(expanded_delta, reference_q[..., 3:7])
            return torch.cat((relocated_position, relocated_quaternion), dim=-1)

        rod_q = relocated(self._rod_reference_q[env_ids])
        latch_q = relocated(self._latch_reference_q[env_ids].unsqueeze(1)).squeeze(1)
        plug_q = torch.cat((target_plug_position, target_plug_quaternion), dim=-1)
        rod_ids = self._rod_body_ids[env_ids]
        plug_ids = self._plug_global_body_ids[env_ids]
        latch_ids = self._latch_global_body_ids[env_ids]
        for state in (NewtonManager.get_state_0(), NewtonManager.get_state_1()):
            body_q = wp.to_torch(state.body_q)
            body_qd = wp.to_torch(state.body_qd)
            body_q[rod_ids] = rod_q
            body_qd[rod_ids] = 0.0
            body_q[plug_ids] = plug_q
            body_qd[plug_ids] = 0.0
            body_q[latch_ids] = latch_q
            body_qd[latch_ids] = 0.0
