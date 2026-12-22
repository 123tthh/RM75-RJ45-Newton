# 本地文档参考：
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_newton/isaaclab_newton.assets.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_newton/isaaclab_newton.sensors.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab/sensors/contact_sensor/contact_sensor_cfg.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab/sim/spawners/shapes/shapes_cfg.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab/sim/spawners/spawner_cfg.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/create_direct_rl_env.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
# /home/gtk/rj45_newton_insertion/docs/旋转动作Probe修复思路.md
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/physics/newton_manager.py
"""仅使用 Newton 物理配置的直接式 RJ45 插入强化学习环境。"""

from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path
import torch
import isaaclab.sim as sim_utils
from isaaclab import cloner
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import matrix_from_quat
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from .constants import (
    ARM_JOINT_NAMES,
    CAVITY_CORNERS_LOCAL,
    CAVITY_DEPTH_TOTAL_M,
    CAVITY_DEPTH_USABLE_M,
    CAVITY_HALF_HEIGHT_M,
    CAVITY_HALF_WIDTH_M,
    INSERTION_AXIS_W,
    PLUG_HEAD_CORNERS_LOCAL,
    PLUG_TIP_AXIS_LOCAL,
)
from .rj45_insert_observations import build_actor_observation, build_critic_observation
from .rj45_insert_control import constrain_insertion_target_step
from .rj45_insert_rewards import RewardWeights, compute_reward_terms
from .rj45_insert_success import depth_through_bottom_in_cavity_mask, update_success_counter
from rj45_newton.utils.quaternion import (
    quat_inv_wxyz,
    quat_mul_wxyz,
    quat_normalize_wxyz,
    quat_rotate_wxyz,
    quat_to_rotvec_wxyz,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    rotvec_to_quat_wxyz,
)

RM75_URDF_JOINT_ORIGINS = (
    ((0.0, 0.0, 0.2405), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.0), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, -0.256, 0.0), (1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.0), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, -0.21, 0.0), (1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.0), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, -0.1725, 0.0), (1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
)

LINK7_TO_PLUG_FIXED = (
    ((0.0, 0.0, 0.0), (0.0, 0.0, 1.5707963)),
    ((0.0, 0.0, 0.15), (1.5707963, 0.0, 0.0)),
)

ARM_EXPLICIT_KP = (8.0, 8.0, 5.0, 4.0, 2.5, 2.0, 1.5)
ARM_EXPLICIT_KD = (0.8, 0.8, 0.5, 0.4, 0.25, 0.2, 0.15)


class Rj45InsertEnv(DirectRLEnv):
    """管理机器人、插座、动作控制、特权几何和回合统计的直接式插入环境。"""

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        """初始化关节/刚体索引、内腔真值、控制缓存、力缓存和奖励统计缓存。"""
        super().__init__(cfg, render_mode, **kwargs)
        if not self.cfg.use_cubric_transform_hierarchy:
            from isaaclab_newton.physics.newton_manager import NewtonManager

            NewtonManager._cubric = None
            NewtonManager._cubric_adapter = None
            NewtonManager._cubric_bound_fabric_id = None
        arm_joint_names = list(ARM_JOINT_NAMES)
        self._arm_joint_ids, resolved_names = self.robot.find_joints(arm_joint_names, preserve_order=True)
        if resolved_names != arm_joint_names:
            raise RuntimeError(f"RM75 arm joint mismatch: {resolved_names}")
        self._gravity_jacobian_body_rows = None
        self._ee_jacobian_body_row = None
        self._arm_jacobian_column_ids = None
        self._resolve_control_bodies()
        self._reward_weights = RewardWeights(
            keypoint=float(self.cfg.reward_keypoint_weight),
            lateral_position=float(self.cfg.reward_lateral_position_weight),
            depth_progress=float(self.cfg.reward_depth_progress_weight),
            depth_hold=float(self.cfg.reward_depth_hold_weight),
            alignment=float(self.cfg.reward_alignment_weight),
            depth=float(self.cfg.reward_depth_weight),
            latch=float(self.cfg.reward_latch_weight),
            success=float(self.cfg.reward_success_weight),
            action_l2=float(self.cfg.reward_action_l2_weight),
            force_excess=float(self.cfg.reward_force_excess_weight),
            boundary=float(self.cfg.reward_boundary_weight),
            far_from_entrance=float(self.cfg.reward_far_from_entrance_weight),
            overshoot=float(self.cfg.reward_overshoot_weight),
        )
        joint_limits = self.robot.data.soft_joint_pos_limits.torch[:, self._arm_joint_ids, :]
        self._q_lo = joint_limits[..., 0]
        self._q_hi = joint_limits[..., 1]
        self.actions = torch.zeros((self.num_envs, 6), device=self.device)
        self._ema_actions = torch.zeros_like(self.actions)
        self.success_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._placeholder = torch.zeros((self.num_envs, 7), device=self.device)
        self._contact_force_w = torch.zeros((self.num_envs, 3), device=self.device)
        self._contact_force_norm = torch.zeros(self.num_envs, device=self.device)
        self._wrench_tool = torch.zeros((self.num_envs, 6), device=self.device)
        self._wrench_ema = torch.zeros((self.num_envs, 6), device=self.device)
        self._wrench_update_step = -1
        self._contact_source = "isaaclab_contact_sensor"
        self._socket_pos_w = self._resolve_static_socket_positions()
        self._socket_quat_w = self._identity_quat()
        (
            self._cavity_entrance_center_w,
            self._cavity_basis_w,
            self._cavity_axis_w,
            self._cavity_corners_w,
        ) = self._resolve_static_cavity_geometry()
        self._insertion_axis_w = self._cavity_axis_w
        self._plug_head_corners_local = torch.tensor(
            PLUG_HEAD_CORNERS_LOCAL, device=self.device, dtype=self._socket_pos_w.dtype
        )
        self._cavity_half_extents = self._compute_cavity_half_extents_from_corners()
        cavity_corner_heights = self._cavity_corners_w[:, :, 2]
        cavity_corner_height_span = (
            torch.amax(cavity_corner_heights, dim=1) - torch.amin(cavity_corner_heights, dim=1)
        )
        if torch.any(cavity_corner_height_span > 1.0e-5):
            raise RuntimeError(
                "Socket insertion-region corners must form a horizontal rectangle: "
                f"max world-Z span={float(torch.amax(cavity_corner_height_span)):.9f} m"
            )
        self._plug_local_axis = torch.tensor(
            PLUG_TIP_AXIS_LOCAL, device=self.device, dtype=self._socket_pos_w.dtype
        ).expand(self.num_envs, -1)
        self._last_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._last_keypoint_distance = torch.zeros((self.num_envs, 4), device=self.device)
        self._last_lateral_error = torch.zeros(self.num_envs, device=self.device)
        self._previous_depth = torch.zeros(self.num_envs, device=self.device)
        self._last_insertion_depth = torch.zeros(self.num_envs, device=self.device)
        self._last_align_deg = torch.zeros(self.num_envs, device=self.device)
        self._last_in_bounds_xy = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._last_depth_within_cavity = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._last_over_force = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._last_through_bottom = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._last_boundary_escape = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._last_timeout = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._last_insertion_lateral_ready = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._last_insertion_descent_blocked = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._joint_pos_target = self.robot.data.default_joint_pos.torch[:, self._arm_joint_ids].clone()
        plug_pos, plug_quat = self._plug_pose_w()
        self._pose_target_pos = plug_pos.clone()
        self._pose_target_quat = plug_quat.clone()
        self._pose_target_update_pending = True
        self._effort_limit = self.robot.data.joint_effort_limits.torch[:, self._arm_joint_ids]
        self._joint_kp = torch.tensor(
            ARM_EXPLICIT_KP, device=self.device, dtype=self._joint_pos_target.dtype
        ).expand(self.num_envs, -1)
        self._joint_kd = torch.tensor(
            ARM_EXPLICIT_KD, device=self.device, dtype=self._joint_pos_target.dtype
        ).expand(self.num_envs, -1)
        self._ik_mixed_rotation_priority = torch.tensor(
            self.cfg.ik_mixed_rotation_priority, device=self.device, dtype=self._joint_pos_target.dtype
        )
        self._gravity_w = torch.tensor((0.0, 0.0, -9.81), device=self.device, dtype=self._joint_pos_target.dtype)
        self._gravity_only_control = False
        self._control_probe_mode = "gravity_pd"
        self._hold_target_default = False
        self._joint_kp_runtime_scale = 1.0
        self._joint_kd_runtime_scale = 1.0
        self._last_tau_grav = torch.zeros((self.num_envs, 7), device=self.device, dtype=self._joint_pos_target.dtype)
        self._last_arm_effort = torch.zeros_like(self._last_tau_grav)
        self._last_arm_pd_effort = torch.zeros_like(self._last_tau_grav)
        self._last_q_target = self._joint_pos_target.clone()
        self._last_q_error = torch.zeros_like(self._joint_pos_target)
        self._ik_diagnostics_enabled = bool(getattr(self.cfg, "ik_diagnostics_enabled", False))
        self._last_ik_diagnostics: dict[str, torch.Tensor] = {}
        self._reward_diagnostics_enabled = bool(getattr(self.cfg, "reward_diagnostics_enabled", False))
        self._last_reward_terms: dict[str, torch.Tensor] = {}
        self._episode_reward_term_names = (
            "r_kp",
            "r_axis",
            "r_lateral",
            "r_depth",
            "r_depth_progress",
            "r_depth_hold",
            "r_success",
            "p_force",
            "p_action",
            "p_boundary",
            "p_far_from_entrance",
            "p_overshoot",
        )
        self._episode_reward_term_sums = torch.zeros(
            (self.num_envs, len(self._episode_reward_term_names)),
            device=self.device,
            dtype=self._joint_pos_target.dtype,
        )
        self._episode_max_force = torch.zeros(self.num_envs, device=self.device)
        self._episode_max_joint_velocity = torch.zeros(self.num_envs, device=self.device)
        self._episode_action_norm_sum = torch.zeros(self.num_envs, device=self.device)
        self._episode_success_lateral_sum = torch.zeros(self.num_envs, device=self.device)
        self._episode_success_depth_sum = torch.zeros(self.num_envs, device=self.device)
        self._episode_success_force_sum = torch.zeros(self.num_envs, device=self.device)
        self._episode_success_count = torch.zeros(self.num_envs, device=self.device)
        self._training_max_force_hwm = torch.zeros((), device=self.device)
        self._training_max_joint_velocity_hwm = torch.zeros((), device=self.device)
        self._fk_joint_xyz = torch.tensor(
            [origin[0] for origin in RM75_URDF_JOINT_ORIGINS], device=self.device, dtype=self._joint_pos_target.dtype
        )
        self._fk_joint_axis = torch.tensor(
            [origin[2] for origin in RM75_URDF_JOINT_ORIGINS], device=self.device, dtype=self._joint_pos_target.dtype
        )
        self._fk_joint_rpy_rot = torch.stack(
            [
                self._rpy_matrix(origin[1], self.device, self._joint_pos_target.dtype)
                for origin in RM75_URDF_JOINT_ORIGINS
            ],
            dim=0,
        )
        self._fk_fixed_xyz = torch.tensor(
            [origin[0] for origin in LINK7_TO_PLUG_FIXED], device=self.device, dtype=self._joint_pos_target.dtype
        )
        self._fk_fixed_rpy_rot = torch.stack(
            [
                self._rpy_matrix(origin[1], self.device, self._joint_pos_target.dtype)
                for origin in LINK7_TO_PLUG_FIXED
            ],
            dim=0,
        )

    def _resolve_control_bodies(self) -> None:
        """解析 plug、7 个机械臂 link 及重力补偿所需刚体索引，并做资产一致性校验。"""
        plug_ids, plug_names = self.robot.find_bodies(self.cfg.tool_link, preserve_order=True)
        if len(plug_ids) != 1:
            candidates = [
                (idx, name)
                for idx, name in enumerate(self.robot.body_names)
                if self.cfg.tool_link in name or "rj45_plug" in name
            ]
            if candidates:
                plug_ids = [max(candidates, key=lambda item: len(item[1]))[0]]
                plug_names = [self.robot.body_names[plug_ids[0]]]
            else:
                plug_ids, plug_names = self.robot.find_bodies("tn__4C2_rigid_body_", preserve_order=True)
        if len(plug_ids) != 1:
            raise RuntimeError(f"Unable to resolve exactly one plug body from {self.robot.body_names}: {plug_names}")
        self._plug_body_id = plug_ids[0]

        arm_link_names = [
            name.replace("_joint_", "_link_")
            for name in ARM_JOINT_NAMES
        ]
        self._arm_link_ids = []
        resolved_link_names = []
        for link_name in arm_link_names:
            matches = [(idx, name) for idx, name in enumerate(self.robot.body_names) if name == link_name]
            if len(matches) != 1:
                raise RuntimeError(f"Unable to resolve arm link {link_name}: matches={matches}")
            self._arm_link_ids.append(matches[0][0])
            resolved_link_names.append(matches[0][1])
        gravity_body_ids = list(self._arm_link_ids)
        gravity_body_joint_counts = list(range(1, len(self._arm_link_ids) + 1))
        for body_id, body_name in enumerate(self.robot.body_names):
            if body_id == 0 or body_id in gravity_body_ids:
                continue
            lowered = body_name.lower()
            if "4c2" in lowered or "gripper" in lowered or "plug" in lowered:
                gravity_body_ids.append(body_id)
                gravity_body_joint_counts.append(len(self._arm_link_ids))
        self._gravity_body_ids = gravity_body_ids
        self._gravity_body_joint_counts = torch.tensor(
            gravity_body_joint_counts, device=self.device, dtype=torch.long
        )
        print(f"[INFO] TA.4b plug body: id={self._plug_body_id}, name={plug_names[0]}")
        print(f"[INFO] TA.4b arm link bodies: {resolved_link_names}")
        print(
            "[INFO] TA.4c gravity bodies: "
            f"{[(body_id, self.robot.body_names[body_id], int(count)) for body_id, count in zip(gravity_body_ids, gravity_body_joint_counts, strict=True)]}"
        )
        if hasattr(self, "_contact_sensor"):
            sensor_ids, sensor_names = self._contact_sensor.find_sensors("insert_collider", preserve_order=True)
            print(
                "[INFO] TA.5 contact source: "
                f"{getattr(self, '_contact_source', 'isaaclab_contact_sensor')}, "
                f"sensor_ids={sensor_ids}, sensor_names={sensor_names}"
            )

    def _setup_scene(self) -> None:
        """建立单环境模板：同步机器人根位姿、复制工装、配置碰撞并克隆并行环境。"""
        self._sync_robot_pose_from_fixture_scene()
        self.robot = Articulation(self.cfg.robot)
        self._ensure_robot_mesh_collisions()
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        self._copy_fixture_prims()
        from isaaclab.assets import AssetBaseCfg
        fixtures = [path.rsplit("/", 1)[-1] for path in self.cfg.fixture_prim_paths]
        assets = [self.cfg.robot] + [AssetBaseCfg(prim_path=f"/World/envs/env_.*/{x}") for x in fixtures]
        plan = cloner.clone_plan_from_env_0(
            self.scene.cfg.clone_cfg, assets, self.scene.num_envs, self.scene.cfg.env_spacing
        )
        cloner.replicate(plan)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations["robot"] = self.robot
        if getattr(self, "use_plug_sensor", True):
            self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
            self.scene.sensors["plug_contact"] = self._contact_sensor
        sim_utils.DomeLightCfg(intensity=2000.0).func("/World/Light", sim_utils.DomeLightCfg(intensity=2000.0))
        # 选用的机器人资产已含夹爪和 plug 固定关节，绝不可再对 plug 做运动学同步。

    def _ensure_robot_mesh_collisions(self) -> None:
        """在运行时为 plug 添加原生 box 碰撞体，不修改源机器人 USD。"""
        if not bool(getattr(self.cfg, "robot_mesh_collision_enabled", True)):
            return
        robot_path = "/World/envs/env_0/Robot"
        robot_prim = self.scene.stage.GetPrimAtPath(robot_path)
        if not robot_prim.IsValid():
            return
        plug_candidates = [
            prim
            for prim in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies())
            if prim.GetName() == self.cfg.tool_link and prim.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        if len(plug_candidates) != 1:
            raise RuntimeError(
                "Unable to resolve one rigid plug prim before collision authoring: "
                f"{[str(prim.GetPath()) for prim in plug_candidates]}"
            )
        plug_prim = plug_candidates[0]
        if plug_prim.IsInstanceProxy():
            plug_prim = self.scene.stage.GetPrimAtPath(plug_prim.GetPath())
        plug_prim.SetInstanceable(False)

        collider_path = plug_prim.GetPath().AppendChild("insert_collider")
        collider = UsdGeom.Cube.Define(self.scene.stage, collider_path)
        collider.GetSizeAttr().Set(1.0)
        collider.GetPurposeAttr().Set(UsdGeom.Tokens.guide)
        xform = UsdGeom.Xformable(collider.GetPrim())
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(*self.cfg.plug_collision_center_local_m))
        xform.AddScaleOp().Set(Gf.Vec3d(*self.cfg.plug_collision_size_m))
        collision_api = UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
        collision_api.CreateCollisionEnabledAttr(True)

        authored_collisions = 0
        plug_collision_parts = 0
        plug_visual_collisions = 0
        for child in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies()):
            parent = child.GetParent()
            is_plug_visual = child.IsA(UsdGeom.Mesh) and child.GetName() == "rj45_plug" and parent.GetName() == "rj45_plug"
            if child.HasAPI(UsdPhysics.CollisionAPI):
                authored_collisions += 1
                if child.GetPath() == collider_path:
                    plug_collision_parts += 1
                if is_plug_visual:
                    plug_visual_collisions += 1
        if authored_collisions < 16 or plug_collision_parts != 1 or plug_visual_collisions != 0:
            raise RuntimeError(
                "Invalid authored robot collision composition: "
                f"authored={authored_collisions}, plug_parts={plug_collision_parts}, "
                f"plug_visual_collisions={plug_visual_collisions}"
            )
        print(
            f"[INFO] authored robot collisions: total={authored_collisions}, "
            f"plug_parts={plug_collision_parts}, plug_visual_collisions={plug_visual_collisions}, prim={robot_path}"
        )

    def _resolve_static_socket_positions(self) -> torch.Tensor:
        """读取所有克隆环境中插座入口目标的世界坐标，并在缺失 clone 时按原点平移回退。"""
        source_path = "/World/envs/env_0/socket"
        source_prim = self.scene.stage.GetPrimAtPath(source_path)
        if not source_prim.IsValid():
            raise RuntimeError(f"Source socket prim not found after cloning: {source_path}")
        source_transform = UsdGeom.Xformable(source_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        mouth_local = Gf.Vec3d(*self.cfg.socket_mouth_center_local)
        source_translation = self._socket_target_from_transform(source_transform, mouth_local)
        source_pos = torch.tensor(
            (float(source_translation[0]), float(source_translation[1]), float(source_translation[2])),
            device=self.device,
            dtype=torch.float32,
        )
        source_local_pos = source_pos - self.scene.env_origins[0].to(device=self.device, dtype=torch.float32)

        positions = []
        for env_id in range(self.num_envs):
            prim_path = f"/World/envs/env_{env_id}/socket"
            prim = self.scene.stage.GetPrimAtPath(prim_path)
            if prim.IsValid():
                transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                translation = self._socket_target_from_transform(transform, mouth_local)
                positions.append((float(translation[0]), float(translation[1]), float(translation[2])))
            else:
                positions.append((source_local_pos + self.scene.env_origins[env_id]).detach().cpu().tolist())
        return torch.tensor(positions, device=self.device, dtype=torch.float32)

    def _resolve_static_cavity_geometry(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """为每个克隆环境解析水平入口矩形、世界系插入轴和入口四角。

        插入方向是任务不变量：plug 垂直桌面沿世界 -Z 进入 socket。socket prim 只提供
        入口位置和水平矩形尺寸，不允许用 authored socket rotation 推导插入方向。
        """
        source_path = "/World/envs/env_0/socket"
        source_prim = self.scene.stage.GetPrimAtPath(source_path)
        if not source_prim.IsValid():
            raise RuntimeError(f"Source socket prim not found after cloning: {source_path}")
        source_transform = UsdGeom.Xformable(source_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        source_center, source_basis, source_axis, source_corners = self._cavity_geometry_from_socket_prim(
            source_prim,
            source_transform,
        )
        source_origin = self.scene.env_origins[0].to(device=self.device, dtype=torch.float32)
        source_center_local = torch.tensor(source_center, device=self.device, dtype=torch.float32) - source_origin
        source_corners_local = torch.tensor(source_corners, device=self.device, dtype=torch.float32) - source_origin

        centers = []
        bases = []
        axes = []
        corners = []
        for env_id in range(self.num_envs):
            prim_path = f"/World/envs/env_{env_id}/socket"
            prim = self.scene.stage.GetPrimAtPath(prim_path)
            if prim.IsValid():
                transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                center, basis, axis, env_corners = self._cavity_geometry_from_socket_prim(prim, transform)
            else:
                env_origin = self.scene.env_origins[env_id].to(device=self.device, dtype=torch.float32)
                center = (source_center_local + env_origin).detach().cpu().tolist()
                basis = source_basis
                axis = source_axis
                env_corners = (source_corners_local + env_origin).detach().cpu().tolist()
            centers.append(center)
            bases.append(basis)
            axes.append(axis)
            corners.append(env_corners)
        return (
            torch.tensor(centers, device=self.device, dtype=torch.float32),
            torch.tensor(bases, device=self.device, dtype=torch.float32),
            torch.tensor(axes, device=self.device, dtype=torch.float32),
            torch.tensor(corners, device=self.device, dtype=torch.float32),
        )

    def _cavity_geometry_from_socket_prim(
        self, socket_prim: Usd.Prim, transform: Gf.Matrix4d
    ) -> tuple[tuple[float, float, float], list[list[float]], tuple[float, float, float], list[list[float]]]:
        """读取插座内腔入口四角，并转换为世界 -Z 插入任务使用的水平几何。"""
        corners_local = self._read_socket_inner_cavity_corners_local(socket_prim)
        if corners_local is None:
            mouth_local = Gf.Vec3d(*self.cfg.socket_mouth_center_local)
            corners_local = []
            for corner_local in CAVITY_CORNERS_LOCAL:
                corner = Gf.Vec3d(mouth_local)
                corner[0] += float(corner_local[0])
                corner[2] += float(corner_local[1])
                corners_local.append(corner)

        corners = [transform.Transform(corner_local) for corner_local in corners_local]
        center = Gf.Vec3d(0.0, 0.0, 0.0)
        for corner in corners:
            center += corner
        center /= float(len(corners))

        axis = Gf.Vec3d(*INSERTION_AXIS_W)
        axis.Normalize()

        def _dot(lhs: Gf.Vec3d, rhs: Gf.Vec3d) -> float:
            return float(lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2])

        def _project_and_normalize(vec: Gf.Vec3d, fallback: Gf.Vec3d) -> Gf.Vec3d:
            projected = vec - axis * _dot(vec, axis)
            if projected.GetLength() < 1.0e-9:
                projected = Gf.Vec3d(fallback)
            projected.Normalize()
            return projected

        # 横向基来自入口四角在水平面的投影；插入轴固定为世界 -Z。
        basis_x = _project_and_normalize(corners[1] - corners[0], Gf.Vec3d(1.0, 0.0, 0.0))
        basis_y = _project_and_normalize(corners[0] - corners[3], Gf.Vec3d(0.0, 1.0, 0.0))
        basis_z = Gf.Vec3d(-axis[0], -axis[1], -axis[2])

        return (
            (float(center[0]), float(center[1]), float(center[2])),
            [[float(component) for component in vector] for vector in (basis_x, basis_y, basis_z)],
            (float(axis[0]), float(axis[1]), float(axis[2])),
            [[float(corner[0]), float(corner[1]), float(corner[2])] for corner in corners],
        )

    def _read_socket_inner_cavity_corners_local(self, socket_prim: Usd.Prim) -> list[Gf.Vec3d] | None:
        """从作者定义的程序化插座 box 读取内腔入口四角。

        插座碰撞壳由五个局部轴对齐 Cube prim 组成；内腔入口是这些墙体局部 Y 最小处的开口面。
        其内矩形由下列墙体内侧推导：
        - wall_x_min max-X
        - wall_x_max min-X
        - wall_z_min max-Z
        - wall_z_max min-Z

        返回顺序与 ``CAVITY_CORNERS_LOCAL`` 一致：在插座原始 X/Z 横截面中依次为左上、右上、
        右下、左下。
        """
        base_path = str(socket_prim.GetPath())
        names = {
            "wall_x_min": f"{base_path}/base_link/procedural_socket/wall_x_min",
            "wall_x_max": f"{base_path}/base_link/procedural_socket/wall_x_max",
            "wall_z_min": f"{base_path}/base_link/procedural_socket/wall_z_min",
            "wall_z_max": f"{base_path}/base_link/procedural_socket/wall_z_max",
        }
        boxes: dict[str, tuple[Gf.Vec3d, Gf.Vec3d]] = {}
        for name, path in names.items():
            prim = self.scene.stage.GetPrimAtPath(path)
            if not prim.IsValid():
                return None
            values: dict[str, Gf.Vec3d] = {}
            for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                if op.GetOpName() == "xformOp:translate":
                    values["translate"] = Gf.Vec3d(op.Get())
                elif op.GetOpName() == "xformOp:scale":
                    values["scale"] = Gf.Vec3d(op.Get())
            if "translate" not in values or "scale" not in values:
                return None
            boxes[name] = (values["translate"], values["scale"])
        wall_x_min_t, wall_x_min_s = boxes["wall_x_min"]
        wall_x_max_t, wall_x_max_s = boxes["wall_x_max"]
        wall_z_min_t, wall_z_min_s = boxes["wall_z_min"]
        wall_z_max_t, wall_z_max_s = boxes["wall_z_max"]
        cavity_min_x = float(wall_x_min_t[0] + 0.5 * wall_x_min_s[0])
        cavity_max_x = float(wall_x_max_t[0] - 0.5 * wall_x_max_s[0])
        cavity_min_z = float(wall_z_min_t[2] + 0.5 * wall_z_min_s[2])
        cavity_max_z = float(wall_z_max_t[2] - 0.5 * wall_z_max_s[2])
        mouth_y = min(float(translation[1] - 0.5 * scale[1]) for translation, scale in boxes.values())
        return [
            Gf.Vec3d(cavity_min_x, mouth_y, cavity_max_z),
            Gf.Vec3d(cavity_max_x, mouth_y, cavity_max_z),
            Gf.Vec3d(cavity_max_x, mouth_y, cavity_min_z),
            Gf.Vec3d(cavity_min_x, mouth_y, cavity_min_z),
        ]

    def _compute_cavity_half_extents_from_corners(self) -> torch.Tensor:
        """将读取的入口四角投影到内腔基，得到每个环境的横向半尺寸。"""
        rel = self._cavity_corners_w - self._cavity_entrance_center_w.unsqueeze(1)
        corner_components = torch.sum(
            rel.unsqueeze(2) * self._cavity_basis_w.unsqueeze(1),
            dim=-1,
        )
        half_extents = torch.amax(torch.abs(corner_components[:, :, 0:2]), dim=1)
        if torch.any(half_extents <= 0.0):
            fallback = torch.tensor(
                (CAVITY_HALF_WIDTH_M, CAVITY_HALF_HEIGHT_M),
                device=self.device,
                dtype=self._socket_pos_w.dtype,
            )
            half_extents = torch.where(half_extents <= 0.0, fallback.unsqueeze(0), half_extents)
        return half_extents

    def _socket_target_from_transform(self, transform: Gf.Matrix4d, mouth_local: Gf.Vec3d) -> Gf.Vec3d:
        """把带键槽入口的测量目标及其横截面偏置映射到世界坐标。"""
        mouth_world = transform.Transform(mouth_local)
        origin_world = transform.Transform(Gf.Vec3d(0.0, 0.0, 0.0))
        x_axis = transform.Transform(Gf.Vec3d(1.0, 0.0, 0.0)) - origin_world
        z_axis = transform.Transform(Gf.Vec3d(0.0, 0.0, 1.0)) - origin_world
        x_axis.Normalize()
        z_axis.Normalize()
        offset_x, offset_z = self.cfg.plug_target_offset_socket_xz_m
        return mouth_world + float(offset_x) * x_axis + float(offset_z) * z_axis

    def _sync_robot_pose_from_fixture_scene(self) -> None:
        """读取 GUI 场景中已验证的机器人根位姿，作为每个并行环境的机器人初始根位姿。"""
        fixture_stage = Usd.Stage.Open(self.cfg.fixture_scene_usd, load=Usd.Stage.LoadAll)
        if fixture_stage is None:
            raise RuntimeError(f"Unable to open fixture scene: {self.cfg.fixture_scene_usd}")

        robot_prim = fixture_stage.GetPrimAtPath(self.cfg.robot_scene_prim_path)
        if not robot_prim.IsValid():
            raise RuntimeError(f"Robot prim not found in {self.cfg.fixture_scene_usd}: {self.cfg.robot_scene_prim_path}")
        transform = UsdGeom.Xformable(robot_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        translation = transform.ExtractTranslation()
        authored_quat = transform.ExtractRotationQuat()
        quat_wxyz = (
            float(authored_quat.GetReal()),
            float(authored_quat.GetImaginary()[0]),
            float(authored_quat.GetImaginary()[1]),
            float(authored_quat.GetImaginary()[2]),
        )
        if quat_wxyz[0] < 0.0:
            quat_wxyz = tuple(-value for value in quat_wxyz)
        quat_xyzw = (quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0])
        offset = tuple(float(value) for value in getattr(self.cfg, "robot_base_offset_m", (0.0, 0.0, 0.0)))

        self.cfg.robot.init_state.pos = (
            float(translation[0]) + offset[0],
            float(translation[1]) + offset[1],
            float(translation[2]) + offset[2],
        )
        self.cfg.robot.init_state.rot = quat_xyzw

    def _copy_fixture_prims(self) -> None:
        """把 GUI 场景的静态工装 prim 复制到 env_0 根节点，随后由 cloner 复制到各环境。"""
        fixture_stage = Usd.Stage.Open(self.cfg.fixture_scene_usd, load=Usd.Stage.LoadNone)
        if fixture_stage is None:
            raise RuntimeError(f"Unable to open fixture scene: {self.cfg.fixture_scene_usd}")

        source_layer = fixture_stage.GetRootLayer()
        destination_layer = self.scene.stage.GetRootLayer()
        fixture_base_dir = Path(self.cfg.fixture_scene_usd).resolve().parent
        env_path = "/World/envs/env_0"
        UsdGeom.Xform.Define(self.scene.stage, env_path)
        for source_path in self.cfg.fixture_prim_paths:
            source_prim = fixture_stage.GetPrimAtPath(source_path)
            if not source_prim.IsValid():
                raise RuntimeError(f"Fixture prim not found in {self.cfg.fixture_scene_usd}: {source_path}")
            destination_path = f"{env_path}/{source_prim.GetName()}"
            Sdf.CreatePrimInLayer(destination_layer, destination_path)
            Sdf.CopySpec(source_layer, Sdf.Path(source_path), destination_layer, Sdf.Path(destination_path))
            self._absolutize_composition_asset_paths(destination_layer, destination_path, fixture_base_dir)
            self._ensure_fixture_collision(destination_path)
            self._spawn_socket_contact_proxy(destination_path)

    def _ensure_fixture_collision(self, prim_path: str) -> None:
        """若 GUI 场景的插座 payload 缺少 CollisionAPI，则为网格补充接触参与属性。"""
        prim = self.scene.stage.GetPrimAtPath(prim_path)
        if not prim.IsValid() or prim.GetName() != "socket":
            return
        self.scene.stage.Load(prim_path)
        children = list(Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
        existing = sum(child.HasAPI(UsdPhysics.CollisionAPI) for child in children)
        if existing:
            print(f"[INFO] socket collision APIs: existing={existing}, applied=0, prim={prim_path}")
            return

        applied = 0
        for child in children:
            if child.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(child)
                applied += 1
        print(f"[INFO] socket collision APIs: existing={existing}, applied={applied}, prim={prim_path}")

    def _spawn_socket_contact_proxy(self, socket_prim_path: str) -> None:
        """在不修改可视 USD 的情况下，按需生成 Newton 友好的插座碰撞代理。"""
        socket_prim = self.scene.stage.GetPrimAtPath(socket_prim_path)
        if not bool(getattr(self.cfg, "socket_contact_proxy_enabled", True)):
            return
        if not socket_prim.IsValid() or socket_prim.GetName() != "socket":
            return
        transform = UsdGeom.Xformable(socket_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        socket_translation = transform.ExtractTranslation()
        offset = tuple(float(value) for value in self.cfg.socket_contact_proxy_offset)
        translation = (
            float(socket_translation[0]) + offset[0],
            float(socket_translation[1]) + offset[1],
            float(socket_translation[2]) + offset[2],
        )
        proxy_cfg = sim_utils.CuboidCfg(
            size=tuple(float(value) for value in self.cfg.socket_contact_proxy_size),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            activate_contact_sensors=True,
            visible=bool(getattr(self.cfg, "socket_contact_proxy_visible", False)),
        )
        proxy_path = f"{socket_prim_path.rsplit('/', 1)[0]}/socket_contact_proxy"
        proxy_cfg.func(proxy_path, proxy_cfg, translation=translation)
        print(
            "[INFO] socket contact proxy: "
            f"prim={proxy_path}, translation={translation}, size={self.cfg.socket_contact_proxy_size}"
        )

    def _absolutize_composition_asset_paths(self, layer: Sdf.Layer, prim_path: str, base_dir: Path) -> None:
        """将复制 prim 的相对 payload/reference 路径转为绝对路径，保证匿名 stage layer 可解析。"""
        prim_spec = layer.GetPrimAtPath(prim_path)
        if prim_spec is None:
            return
        self._absolutize_prim_spec_asset_paths(prim_spec, base_dir)

    def _absolutize_prim_spec_asset_paths(self, prim_spec: Sdf.PrimSpec, base_dir: Path) -> None:
        """递归修补复制 prim spec 及子节点的 payload/reference 列表操作。"""
        self._patch_payload_list(prim_spec.payloadList, base_dir)
        self._patch_reference_list(prim_spec.referenceList, base_dir)
        for child_spec in prim_spec.nameChildren:
            self._absolutize_prim_spec_asset_paths(child_spec, base_dir)

    def _patch_payload_list(self, payload_list, base_dir: Path) -> None:
        """将 payload 列表各写入形式中的相对资产路径改为绝对路径。"""
        for field_name in ("explicitItems", "prependedItems", "appendedItems"):
            items = list(getattr(payload_list, field_name))
            if items:
                setattr(payload_list, field_name, [self._absolute_payload(item, base_dir) for item in items])

    def _patch_reference_list(self, reference_list, base_dir: Path) -> None:
        """将 reference 列表各写入形式中的相对资产路径改为绝对路径。"""
        for field_name in ("explicitItems", "prependedItems", "appendedItems"):
            items = list(getattr(reference_list, field_name))
            if items:
                setattr(reference_list, field_name, [self._absolute_reference(item, base_dir) for item in items])

    def _absolute_payload(self, payload: Sdf.Payload, base_dir: Path) -> Sdf.Payload:
        """保留 primPath/layerOffset，仅替换 payload 的资产路径。"""
        asset_path = self._absolute_asset_path(payload.assetPath, base_dir)
        return Sdf.Payload(asset_path, payload.primPath, payload.layerOffset)

    def _absolute_reference(self, reference: Sdf.Reference, base_dir: Path) -> Sdf.Reference:
        """保留 primPath/layerOffset，仅替换 reference 的资产路径。"""
        asset_path = self._absolute_asset_path(reference.assetPath, base_dir)
        return Sdf.Reference(asset_path, reference.primPath, reference.layerOffset)

    def _absolute_asset_path(self, asset_path: str, base_dir: Path) -> str:
        """将普通相对文件路径相对工装目录展开；绝对路径和 URI 保持不变。"""
        if not asset_path or Path(asset_path).is_absolute() or "://" in asset_path:
            return asset_path
        return str((base_dir / asset_path).resolve())

    def _robot_asset_bottom_offset(self, quat: tuple[float, float, float, float]) -> float:
        """计算给定姿态下机器人资产包围盒最低点的局部 Z 偏移。"""
        robot_stage = Usd.Stage.Open(self.cfg.robot.spawn.usd_path)
        if robot_stage is None:
            raise RuntimeError(f"Unable to open robot asset: {self.cfg.robot.spawn.usd_path}")
        robot_prim = robot_stage.GetDefaultPrim()
        if not robot_prim or not robot_prim.IsValid():
            raise RuntimeError(f"Robot asset has no valid default prim: {self.cfg.robot.spawn.usd_path}")

        local_aabb = self._world_aabb(robot_prim)
        min_corner = local_aabb.GetMin()
        max_corner = local_aabb.GetMax()
        bottom_z = math.inf
        for x in (min_corner[0], max_corner[0]):
            for y in (min_corner[1], max_corner[1]):
                for z in (min_corner[2], max_corner[2]):
                    rotated = self._rotate_vec_by_quat((float(x), float(y), float(z)), quat)
                    bottom_z = min(bottom_z, rotated[2])
        return bottom_z

    def _world_aabb(self, prim: Usd.Prim):
        """计算并校验 prim 的世界轴对齐包围盒，拒绝空值或非有限结果。"""
        cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
            True,
            False,
        )
        aligned = cache.ComputeWorldBound(prim).ComputeAlignedBox()
        minimum = aligned.GetMin()
        maximum = aligned.GetMax()
        values = (minimum[0], minimum[1], minimum[2], maximum[0], maximum[1], maximum[2])
        if aligned.IsEmpty() or any(not math.isfinite(float(value)) for value in values):
            raise RuntimeError(f"Empty or non-finite world bound for {prim.GetPath()}: {aligned}")
        return aligned

    def _quat_from_euler_xyz_deg(self, angles_deg: tuple[float, float, float]) -> tuple[float, float, float, float]:
        """把 XYZ 欧拉角（度）转成符号规范化的 wxyz 四元数。"""
        roll, pitch, yaw = (math.radians(value) for value in angles_deg)
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        quat = (
            cy * cr * cp + sy * sr * sp,
            cy * sr * cp - sy * cr * sp,
            cy * cr * sp + sy * sr * cp,
            sy * cr * cp - cy * sr * sp,
        )
        if quat[0] < 0.0:
            quat = tuple(-value for value in quat)
        return quat

    def _rotate_vec_by_quat(
        self,
        vec: tuple[float, float, float],
        quat: tuple[float, float, float, float],
    ) -> tuple[float, float, float]:
        """使用 wxyz 四元数旋转一个三维向量。"""
        w, x, y, z = quat
        vx, vy, vz = vec
        tx = 2.0 * (y * vz - z * vy)
        ty = 2.0 * (z * vx - x * vz)
        tz = 2.0 * (x * vy - y * vx)
        return (
            vx + w * tx + y * tz - z * ty,
            vy + w * ty + z * tx - x * tz,
            vz + w * tz + x * ty - y * tx,
        )

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """规范化 batch 动作、裁剪至合法范围，并更新用于平滑控制的 EMA 动作缓存。"""
        if actions.ndim == 1:
            actions = actions.unsqueeze(0).expand(self.num_envs, -1)
        self.actions = actions.clamp(-1.0, 1.0)
        self._ema_actions = self.cfg.action_ema * self.actions + (1.0 - self.cfg.action_ema) * self._ema_actions
        self._pose_target_update_pending = True

    def _apply_action(self) -> None:
        """将六维笛卡尔动作经阻尼最小二乘 IK 与关节 PD/重力补偿转换为关节力矩。"""
        action = self._ema_actions
        self._last_insertion_lateral_ready[:] = False
        self._last_insertion_descent_blocked[:] = False
        q_current = self.robot.data.joint_pos.torch[:, self._arm_joint_ids]
        if self._pose_target_update_pending:
            action_active = torch.linalg.norm(action, dim=-1) > 1.0e-6
            if not torch.any(action_active):
                plug_pos, plug_quat = self._plug_pose_w()
                self._pose_target_pos[:] = plug_pos
                self._pose_target_quat[:] = plug_quat
                self._pose_target_update_pending = False
            else:
                q_target = self._joint_pos_target.clone()
                if torch.any(action_active):
                    active_ids = action_active.nonzero(as_tuple=False).squeeze(-1)
                    dpos = action[active_ids, 0:3] * self.cfg.action_position_scale
                    drot = action[active_ids, 3:6] * self.cfg.action_rotation_scale
                    plug_pos, plug_quat = self._plug_pose_w()
                    if self.cfg.insertion_lateral_constraint_enabled:
                        constrained_target, lateral_ready, descent_blocked = constrain_insertion_target_step(
                            plug_pos_w=plug_pos[active_ids],
                            previous_target_pos_w=self._pose_target_pos[active_ids],
                            command_delta_w=dpos,
                            cavity_entrance_center_w=self._cavity_entrance_center_w[active_ids],
                            cavity_basis_w=self._cavity_basis_w[active_ids],
                            cavity_axis_w=self._cavity_axis_w[active_ids],
                            activation_depth_m=self.cfg.insertion_lateral_constraint_activation_depth_m,
                            lateral_ready_m=self.cfg.insertion_lateral_ready_m,
                            lateral_target_limit_m=self.cfg.insertion_lateral_target_limit_m,
                            max_axial_step_m=self.cfg.insertion_max_axial_step_m,
                            deepening_start_depth_m=self.cfg.insertion_deepening_start_depth_m,
                            deep_lateral_target_limit_m=self.cfg.insertion_deep_lateral_target_limit_m,
                            deep_max_axial_step_m=self.cfg.insertion_deep_max_axial_step_m,
                        )
                        self._pose_target_pos[active_ids] = constrained_target
                        self._last_insertion_lateral_ready[active_ids] = lateral_ready
                        self._last_insertion_descent_blocked[active_ids] = descent_blocked
                    else:
                        self._pose_target_pos[active_ids] = self._pose_target_pos[active_ids] + dpos
                        self._last_insertion_lateral_ready[active_ids] = False
                        self._last_insertion_descent_blocked[active_ids] = False
                    self._pose_target_quat[active_ids] = quat_normalize_wxyz(
                        quat_mul_wxyz(rotvec_to_quat_wxyz(drot), self._pose_target_quat[active_ids])
                    )
                    self._pose_target_pos[active_ids] = self._leash_position(
                        self._pose_target_pos[active_ids],
                        plug_pos[active_ids],
                        self.cfg.leash_pos_m,
                    )
                    self._pose_target_quat[active_ids] = self._leash_orientation(
                        self._pose_target_quat[active_ids],
                        plug_quat[active_ids],
                        self.cfg.leash_rot_rad,
                    )
                    dpos_cmd = self._clamp_norm(
                        self.cfg.task_kp_pos * (self._pose_target_pos[active_ids] - plug_pos[active_ids]),
                        self.cfg.ik_max_pos_step,
                    )
                    drot_cmd = self._clamp_norm(
                        self.cfg.task_kp_rot
                        * quat_to_rotvec_wxyz(plug_quat[active_ids], self._pose_target_quat[active_ids]),
                        self.cfg.ik_max_rot_step,
                    )
                    jacobian = self._ee_jacobian()[active_ids]
                    dq_raw, dq_pos, dq_rot = self._solve_task_space_delta(jacobian, dpos_cmd, drot_cmd)
                    step_scale = self._joint_step_scale(dq_raw, math.radians(3.0))
                    dq = dq_raw * step_scale
                    dq_pos = dq_pos * step_scale
                    dq_rot = dq_rot * step_scale
                    if self._ik_diagnostics_enabled and len(active_ids) == self.num_envs:
                        self._record_ik_diagnostics(jacobian, dpos_cmd, drot_cmd, dq, dq_pos, dq_rot)

                    if self._hold_target_default:
                        q_target[active_ids] = self.robot.data.default_joint_pos.torch[
                            active_ids[:, None],
                            self._arm_joint_ids,
                        ]
                    else:
                        q_target[active_ids] = torch.clamp(
                            q_current[active_ids] + float(self.cfg.joint_target_lead_scale) * dq,
                            self._q_lo[active_ids],
                            self._q_hi[active_ids],
                        )
                    self._joint_pos_target[:] = q_target
                    self._pose_target_update_pending = False
        q_target = self._joint_pos_target
        q = q_current
        qd = self.robot.data.joint_vel.torch[:, self._arm_joint_ids]
        tau_grav = self._gravity_comp()
        q_error = q_target - q
        kp = self._joint_kp * self._joint_kp_runtime_scale
        kd = self._joint_kd * self._joint_kd_runtime_scale
        control_mode = "gravity" if self._gravity_only_control else self._control_probe_mode
        if control_mode == "gravity":
            pd_effort = torch.zeros_like(tau_grav)
        elif control_mode == "gravity_d":
            pd_effort = -kd * qd
        elif control_mode == "gravity_d_reverse":
            pd_effort = kd * qd
        elif control_mode == "gravity_p":
            pd_effort = kp * q_error
        elif control_mode == "gravity_pd":
            pd_effort = kp * q_error - kd * qd
        elif control_mode == "gravity_pd_reverse_d":
            pd_effort = kp * q_error + kd * qd
        else:
            raise RuntimeError(f"Unsupported control probe mode: {control_mode}")
        effort = tau_grav + pd_effort
        effort = torch.clamp(effort, -self._effort_limit, self._effort_limit)
        self._last_tau_grav[:] = tau_grav
        self._last_arm_pd_effort[:] = pd_effort
        self._last_arm_effort[:] = effort
        self._last_q_target[:] = q_target
        self._last_q_error[:] = q_error
        self.robot.set_joint_effort_target_index(target=effort, joint_ids=self._arm_joint_ids)

    def _solve_task_space_delta(
        self,
        jacobian: torch.Tensor,
        dpos: torch.Tensor,
        drot: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """以位置优先的阻尼最小二乘 IK 求解关节增量，并在零空间内补偿旋转任务。"""
        target_device = jacobian.device
        use_cpu_workaround = jacobian.is_cuda
        if use_cpu_workaround:
            jacobian = jacobian.detach().cpu()
            dpos = dpos.detach().cpu()
            drot = drot.detach().cpu()
        jv = jacobian[:, 0:3, :]
        jw = jacobian[:, 3:6, :]
        damping = 1.0e-3
        dq_pos = self._damped_least_squares(jv, dpos, damping)
        jv_pinv = self._damped_pseudoinverse(jv, damping)
        eye7 = torch.eye(7, device=jacobian.device, dtype=jacobian.dtype).unsqueeze(0).expand(jacobian.shape[0], -1, -1)
        nullspace = eye7 - self._batch_matmul(jv_pinv, jv)
        drot_from_pos = self._batch_matmul(jw, dq_pos.unsqueeze(-1)).squeeze(-1)
        drot_residual = drot - drot_from_pos
        jw_null = self._batch_matmul(jw, nullspace)
        dq_rot_raw = self._damped_least_squares(jw_null, drot_residual, damping)
        dq_rot = self._batch_matmul(nullspace, dq_rot_raw.unsqueeze(-1)).squeeze(-1)
        rot_active = (torch.linalg.norm(drot, dim=-1, keepdim=True) > 1.0e-9).to(dtype=dq_rot.dtype)
        pos_active = (torch.linalg.norm(dpos, dim=-1, keepdim=True) > 1.0e-9).to(dtype=dq_rot.dtype)
        rot_axis_weight = torch.abs(drot) / torch.clamp(torch.linalg.norm(drot, dim=-1, keepdim=True), min=1.0e-12)
        mixed_priority = self._ik_mixed_rotation_priority.to(device=jacobian.device, dtype=jacobian.dtype)
        mixed_axis_priority = torch.sum(rot_axis_weight * mixed_priority.unsqueeze(0), dim=-1, keepdim=True)
        mixed_rot_priority = 1.0 + pos_active * rot_active * (mixed_axis_priority - 1.0)
        dq_rot = dq_rot * rot_active * mixed_rot_priority
        dq = dq_pos + dq_rot
        if use_cpu_workaround:
            return dq.to(target_device), dq_pos.to(target_device), dq_rot.to(target_device)
        return dq, dq_pos, dq_rot

    def _record_ik_diagnostics(
        self,
        jacobian: torch.Tensor,
        dpos_cmd: torch.Tensor,
        drot_cmd: torch.Tensor,
        dq: torch.Tensor,
        dq_pos: torch.Tensor,
        dq_rot: torch.Tensor,
    ) -> None:
        """记录 IK 命令、实际一阶近似结果及平移/旋转串扰，供离线诊断使用。"""
        jv = jacobian[:, 0:3, :]
        jw = jacobian[:, 3:6, :]
        dpos_achieved = self._batch_matmul(jv, dq.unsqueeze(-1)).squeeze(-1)
        drot_achieved = self._batch_matmul(jw, dq.unsqueeze(-1)).squeeze(-1)
        rotation_from_translation = self._batch_matmul(jw, dq_pos.unsqueeze(-1)).squeeze(-1)
        translation_from_rotation = self._batch_matmul(jv, dq_rot.unsqueeze(-1)).squeeze(-1)
        self._last_ik_diagnostics = {
            "dpos_cmd": dpos_cmd.detach().clone(),
            "drot_cmd": drot_cmd.detach().clone(),
            "dpos_achieved": dpos_achieved.detach().clone(),
            "drot_achieved": drot_achieved.detach().clone(),
            "translation_task_error": torch.linalg.norm(dpos_achieved - dpos_cmd, dim=-1).detach().clone(),
            "rotation_task_error": torch.linalg.norm(drot_achieved - drot_cmd, dim=-1).detach().clone(),
            "rotation_from_translation": rotation_from_translation.detach().clone(),
            "translation_from_rotation": translation_from_rotation.detach().clone(),
        }

    def _damped_least_squares(
        self,
        task_jacobian: torch.Tensor,
        target: torch.Tensor,
        damping: float,
    ) -> torch.Tensor:
        """逐环境求解阻尼最小二乘逆解，避免批量线性代数在当前后端的布局问题。"""
        task_jacobian = task_jacobian.clone().contiguous()
        outputs = []
        for env_id in range(task_jacobian.shape[0]):
            jac = task_jacobian[env_id]
            lhs = jac @ jac.transpose(0, 1)
            eye = torch.eye(lhs.shape[-1], device=task_jacobian.device, dtype=task_jacobian.dtype)
            solved = torch.linalg.solve(lhs + damping * eye, target[env_id].unsqueeze(-1)).squeeze(-1)
            outputs.append(jac.transpose(0, 1) @ solved)
        return torch.stack(outputs, dim=0)

    def _damped_pseudoinverse(self, task_jacobian: torch.Tensor, damping: float) -> torch.Tensor:
        """逐环境计算带 Tikhonov 阻尼的任务雅可比伪逆。"""
        task_jacobian = task_jacobian.clone().contiguous()
        outputs = []
        for env_id in range(task_jacobian.shape[0]):
            jac = task_jacobian[env_id]
            lhs = jac @ jac.transpose(0, 1)
            eye = torch.eye(lhs.shape[-1], device=task_jacobian.device, dtype=task_jacobian.dtype)
            solved = torch.linalg.solve(lhs + damping * eye, jac)
            outputs.append(solved.transpose(0, 1))
        return torch.stack(outputs, dim=0)

    def _batch_matmul(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """逐并行环境执行矩阵乘法，规避不连续张量传给后端矩阵库的问题。"""
        return torch.stack([left[env_id] @ right[env_id] for env_id in range(left.shape[0])], dim=0)

    def _scale_joint_step(self, dq: torch.Tensor, max_abs_step: float) -> torch.Tensor:
        """将关节增量按统一比例缩放，使任一关节的绝对步长不超过限制。"""
        return dq * self._joint_step_scale(dq, max_abs_step)

    def _joint_step_scale(self, dq: torch.Tensor, max_abs_step: float) -> torch.Tensor:
        """计算满足最大关节步长约束的每环境缩放系数。"""
        max_abs = torch.amax(torch.abs(dq), dim=-1, keepdim=True)
        return torch.clamp(max_abs_step / torch.clamp(max_abs, min=1.0e-12), max=1.0)

    def _clamp_norm(self, values: torch.Tensor, max_norm: float) -> torch.Tensor:
        """保持方向不变地裁剪每个环境向量的二范数。"""
        norm = torch.linalg.norm(values, dim=-1, keepdim=True)
        scale = torch.clamp(float(max_norm) / torch.clamp(norm, min=1.0e-12), max=1.0)
        return values * scale

    def _leash_position(self, target: torch.Tensor, current: torch.Tensor, max_distance: float) -> torch.Tensor:
        """限制位置目标与当前 plug 位姿的最大间距，防止目标缓存远离可达控制区。"""
        error = target - current
        return current + self._clamp_norm(error, max_distance)

    def _leash_orientation(self, target: torch.Tensor, current: torch.Tensor, max_angle: float) -> torch.Tensor:
        """限制姿态目标与当前 plug 姿态的最大旋转角，防止单步 IK 旋转跳变。"""
        error = quat_to_rotvec_wxyz(current, target)
        limited = self._clamp_norm(error, max_angle)
        return quat_normalize_wxyz(quat_mul_wxyz(rotvec_to_quat_wxyz(limited), current))

    def _get_observations(self) -> dict[str, torch.Tensor]:
        """构造 actor 的带噪观测和 critic 的特权真值观测；二者维度固定。"""
        self._update_wrench_buffers()
        joint_pos = self.robot.data.joint_pos.torch[:, self._arm_joint_ids]
        plug_pos, plug_quat = self._plug_pose_w()
        socket_pos_gt = self._socket_pos_w
        socket_pos_noisy = socket_pos_gt + torch.randn_like(socket_pos_gt) * self.cfg.socket_pos_noise_m
        socket_quat = self._socket_quat_w
        wrench_placeholder = torch.zeros_like(self._wrench_ema)
        rel_gt = socket_pos_gt - plug_pos
        rel_noisy = socket_pos_noisy - plug_pos
        plug_corners_w = self._plug_head_corners_w(plug_pos, plug_quat)
        keypoint_dists = torch.linalg.norm(plug_corners_w - self._cavity_corners_w, dim=-1)
        cavity_terms = self._compute_cavity_terms(plug_pos, plug_quat)
        privileged_target_delta_w = self._actor_privileged_target_delta_w(plug_pos)
        critic_geometry = self._critic_geometry_reserved(cavity_terms)
        actor = build_actor_observation(
            joint_pos,
            plug_pos,
            plug_quat,
            wrench_placeholder,
            socket_pos_noisy,
            socket_quat,
            rel_noisy,
            self.actions,
            reserved=privileged_target_delta_w,
        )
        critic = build_critic_observation(
            actor,
            socket_pos_gt,
            rel_gt,
            wrench_placeholder,
            keypoint_dists=keypoint_dists,
            contact_force_sum=self._contact_force_norm.unsqueeze(-1),
            reserved=critic_geometry,
        )
        return {"policy": actor, "critic": critic}

    def _get_rewards(self) -> torch.Tensor:
        """基于真实内腔几何、力和动作计算奖励，并按需保存逐项诊断快照。"""
        self._update_wrench_buffers()
        plug_pos, plug_quat = self._plug_pose_w()
        terms = self._compute_task_terms(plug_pos, plug_quat)
        cavity_terms = self._compute_cavity_terms(plug_pos, plug_quat)
        force_norm = self._contact_force_norm
        latch_pressed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        reward_terms = compute_reward_terms(
            keypoint_distance=terms["keypoint_distance"],
            axis_error=terms["align_deg"],
            insertion_depth=terms["insertion_depth"],
            latch_pressed=latch_pressed,
            success=self._last_success,
            action=self.actions,
            force_norm=force_norm,
            align_threshold=math.degrees(self.cfg.align_threshold),
            force_limit=self.cfg.force_limit_n,
            reward_in_bounds_xy=cavity_terms["reward_in_bounds_xy"],
            reward_within_depth_upper_bound=cavity_terms["insertion_depth"] < CAVITY_DEPTH_TOTAL_M,
            boundary_lateral_components=cavity_terms["footprint_half_extents"],
            boundary_insertion_depth=cavity_terms["insertion_depth"],
            boundary_half_extents=cavity_terms["half_extents"],
            keypoint_decay_per_m=self.cfg.reward_keypoint_decay_per_m,
            axis_decay_deg=self.cfg.reward_axis_decay_deg,
            depth_target_m=self.cfg.reward_depth_target_m,
            depth_normalization_m=self.cfg.reward_depth_normalization_m,
            depth_sigma_m=self.cfg.reward_depth_sigma_m,
            axis_proximity_scale_m=self.cfg.reward_axis_proximity_scale_m,
            far_from_entrance_threshold_m=self.cfg.reward_far_from_entrance_threshold_m,
            lateral_error=terms["lateral_error"],
            lateral_ready_m=self.cfg.insertion_lateral_ready_m,
            lateral_reward_sigma_m=self.cfg.reward_lateral_position_sigma_m,
            depth_progress_delta_m=torch.clamp(
                terms["insertion_depth"] - self._previous_depth,
                min=0.0,
                max=self.cfg.reward_depth_progress_cap_m,
            ),
            depth_hold_min_m=self.cfg.reward_depth_hold_min_m,
            depth_hold_max_m=self.cfg.reward_depth_hold_max_m,
            weights=self._reward_weights,
        )
        self._accumulate_episode_metrics(reward_terms)
        self._log_step_metrics(cavity_terms, reward_terms)
        if self._reward_diagnostics_enabled:
            self._last_reward_terms = {
                **{name: value.detach().clone() for name, value in reward_terms.items()},
                "keypoint_distance": terms["keypoint_distance"].detach().clone(),
                "insertion_depth": terms["insertion_depth"].detach().clone(),
                "lateral_error": terms["lateral_error"].detach().clone(),
                "align_deg": terms["align_deg"].detach().clone(),
                "align_rad": terms["align_rad"].detach().clone(),
                "ee_speed": terms["ee_speed"].detach().clone(),
                "success_insertion_depth": cavity_terms["insertion_depth"].detach().clone(),
                "success_lateral_error": cavity_terms["lateral_error"].detach().clone(),
                "success_align_deg": cavity_terms["align_deg"].detach().clone(),
                "success_in_bounds_xy": cavity_terms["in_bounds_xy"].detach().clone(),
                "success_depth_within_cavity": cavity_terms["depth_within_cavity"].detach().clone(),
                "boundary_escape": cavity_terms["boundary_escape"].detach().clone(),
                "through_bottom": cavity_terms["through_bottom"].detach().clone(),
                "force_norm": force_norm.detach().clone(),
                "contact_force_w": self._contact_force_w.detach().clone(),
                "wrench_tool": self._wrench_tool.detach().clone(),
                "wrench_ema": self._wrench_ema.detach().clone(),
                "contact_source": self._contact_source,
                "success": self._last_success.detach().clone(),
                "hold_counter": self.success_counter.detach().clone(),
            }
        return reward_terms["total"]

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """计算成功、超力、穿底和超时终止标志；边界逃逸仅记录诊断。"""
        # RSL-RL 会保留 rollout 内每一步的 log 字典；每步新建对象可避免随后 reset 覆盖先前回合指标。
        self.extras["log"] = {}
        self._update_wrench_buffers()
        plug_pos, plug_quat = self._plug_pose_w()
        terms = self._compute_cavity_terms(plug_pos, plug_quat)
        self.success_counter, terminated = update_success_counter(
            terms["insertion_depth"],
            terms["lateral_error"],
            terms["align_rad"],
            terms["ee_speed"],
            self.success_counter,
            success_depth_m=self.cfg.success_depth_m,
            success_lateral_m=self.cfg.success_lateral_m,
            align_threshold=self.cfg.align_threshold,
            velocity_tolerance=self.cfg.velocity_tolerance,
            hold_steps=self.cfg.hold_steps,
            lateral_components=terms["lateral_components"],
            cavity_half_width_m=terms["half_extents"][:, 0],
            cavity_half_height_m=terms["half_extents"][:, 1],
            cavity_depth_usable_m=CAVITY_DEPTH_USABLE_M,
            cavity_depth_tolerance_m=0.0,
            insertion_region_mask=terms["in_bounds_xy"],
        )
        over_force = self._contact_force_norm > (2.0 * self.cfg.force_limit_n)
        # A side miss can project below the entrance plane without penetrating the
        # cavity bottom. Keep that state recoverable via soft penalties.
        through_bottom = depth_through_bottom_in_cavity_mask(
            terms["insertion_depth"], terms["in_bounds_xy"]
        )
        self._last_success[:] = terminated
        self._last_keypoint_distance[:] = self._compute_keypoint_distances(plug_pos, plug_quat)
        self._last_lateral_error[:] = terms["lateral_error"]
        self._previous_depth.copy_(self._last_insertion_depth)
        self._last_insertion_depth[:] = terms["insertion_depth"]
        self._last_align_deg[:] = terms["align_deg"]
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        self._last_in_bounds_xy[:] = terms["in_bounds_xy"]
        self._last_depth_within_cavity[:] = terms["depth_within_cavity"]
        # 终止原因采用互斥优先级，便于确定性评估直接统计分布。
        self._last_over_force[:] = over_force & ~terminated
        self._last_through_bottom[:] = through_bottom & ~terminated & ~over_force
        self._last_boundary_escape[:] = (
            terms["boundary_escape"] & ~terminated & ~over_force & ~through_bottom
        )
        self._last_timeout[:] = timeout & ~terminated & ~over_force & ~through_bottom
        return terminated | over_force | through_bottom, timeout

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        """重置指定环境至已验证的预插入关节位姿，并清空控制、力和回合统计缓存。"""
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        self._log_completed_episode_metrics(env_ids)
        super()._reset_idx(env_ids)
        position = self.robot.data.default_joint_pos.torch[env_ids].clone()
        velocity = self.robot.data.default_joint_vel.torch[env_ids].clone()
        self.robot.write_joint_position_to_sim_index(position=position, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=velocity, env_ids=env_ids)
        self.success_counter[env_ids] = 0
        self._last_success[env_ids] = False
        self._last_keypoint_distance[env_ids] = 0.0
        self._last_lateral_error[env_ids] = 0.0
        self._previous_depth[env_ids] = 0.0
        self._last_insertion_depth[env_ids] = 0.0
        self._last_align_deg[env_ids] = 0.0
        self._last_in_bounds_xy[env_ids] = False
        self._last_depth_within_cavity[env_ids] = False
        self._last_over_force[env_ids] = False
        self._last_through_bottom[env_ids] = False
        self._last_boundary_escape[env_ids] = False
        self._last_timeout[env_ids] = False
        self._last_insertion_lateral_ready[env_ids] = False
        self._last_insertion_descent_blocked[env_ids] = False
        self._ema_actions[env_ids] = 0.0
        self._joint_pos_target[env_ids] = position[:, self._arm_joint_ids]
        plug_pos, plug_quat = self._plug_pose_w()
        self._pose_target_pos[env_ids] = plug_pos[env_ids]
        self._pose_target_quat[env_ids] = plug_quat[env_ids]
        self._last_q_target[env_ids] = self._joint_pos_target[env_ids]
        self._last_q_error[env_ids] = 0.0
        self._last_tau_grav[env_ids] = 0.0
        self._last_arm_pd_effort[env_ids] = 0.0
        self._last_arm_effort[env_ids] = 0.0
        self._contact_force_w[env_ids] = 0.0
        self._contact_force_norm[env_ids] = 0.0
        self._wrench_tool[env_ids] = 0.0
        self._wrench_ema[env_ids] = 0.0
        self._episode_reward_term_sums[env_ids] = 0.0
        self._episode_max_force[env_ids] = 0.0
        self._episode_max_joint_velocity[env_ids] = 0.0
        self._episode_action_norm_sum[env_ids] = 0.0
        self._episode_success_lateral_sum[env_ids] = 0.0
        self._episode_success_depth_sum[env_ids] = 0.0
        self._episode_success_force_sum[env_ids] = 0.0
        self._episode_success_count[env_ids] = 0.0
        self._wrench_update_step = -1
        self.robot.set_joint_effort_target_index(
            target=torch.zeros((len(env_ids), len(self._arm_joint_ids)), device=self.device),
            joint_ids=self._arm_joint_ids,
            env_ids=env_ids,
        )

    def _accumulate_episode_metrics(self, reward_terms: dict[str, torch.Tensor]) -> None:
        """累计与策略行为解耦的任务遥测量，以便写入 RSL-RL 回合日志。"""
        stacked_terms = torch.stack(
            [reward_terms[name].detach() for name in self._episode_reward_term_names],
            dim=-1,
        )
        self._episode_reward_term_sums += stacked_terms
        self._episode_max_force = torch.maximum(self._episode_max_force, self._contact_force_norm.detach())
        arm_joint_velocity = self.robot.data.joint_vel.torch[:, self._arm_joint_ids]
        max_joint_velocity = torch.amax(torch.abs(arm_joint_velocity), dim=-1)
        self._episode_max_joint_velocity = torch.maximum(
            self._episode_max_joint_velocity,
            max_joint_velocity.detach(),
        )
        self._episode_action_norm_sum += torch.linalg.norm(self.actions.detach(), dim=-1)
        success_float = self._last_success.float()
        self._episode_success_lateral_sum += self._last_lateral_error.detach() * success_float
        self._episode_success_depth_sum += self._last_insertion_depth.detach() * success_float
        self._episode_success_force_sum += self._contact_force_norm.detach() * success_float
        self._episode_success_count += success_float
        self._training_max_force_hwm = torch.maximum(
            self._training_max_force_hwm,
            torch.amax(self._contact_force_norm.detach()),
        )
        self._training_max_joint_velocity_hwm = torch.maximum(
            self._training_max_joint_velocity_hwm,
            torch.amax(max_joint_velocity.detach()),
        )

    def _log_step_metrics(
        self,
        cavity_terms: dict[str, torch.Tensor],
        reward_terms: dict[str, torch.Tensor],
    ) -> None:
        """发布逐步几何遥测；RSL-RL 会在每个训练 iteration 内对环境和时间共同取均值。"""
        log = self.extras.setdefault("log", {})
        raw_depth = cavity_terms["insertion_depth"].detach()
        valid_depth = (
            cavity_terms["in_bounds_xy"]
            & (raw_depth >= 0.0)
            & (raw_depth < CAVITY_DEPTH_TOTAL_M)
        )
        # 无效横向位置或穿过内腔底面的轴向位移不属于插入进度，按零计入全环境均值。
        progress_depth_mm = torch.where(valid_depth, raw_depth, torch.zeros_like(raw_depth)) * 1000.0
        log["Metrics/mean_insertion_depth"] = progress_depth_mm
        log["Metrics/p95_insertion_depth"] = torch.quantile(progress_depth_mm, 0.95)
        log["Metrics/frac_envs_at_depth_5mm"] = (progress_depth_mm > 5.0).float()
        log["Metrics/frac_envs_at_depth_15mm"] = (progress_depth_mm > 15.0).float()
        log["Metrics/frac_envs_out_of_bounds"] = (~cavity_terms["in_bounds_xy"]).float().detach()
        log["Metrics/frac_envs_depth_overshoot"] = (raw_depth > CAVITY_DEPTH_USABLE_M).float()
        log["Metrics/frac_envs_through_bottom"] = cavity_terms["through_bottom"].float().detach()
        log["Metrics/frac_envs_deep_outside_cavity"] = (
            (raw_depth >= CAVITY_DEPTH_TOTAL_M) & ~cavity_terms["in_bounds_xy"]
        ).float().detach()
        log["Metrics/mean_p_boundary"] = reward_terms["p_boundary"].detach()
        log["Metrics/frac_envs_insertion_lateral_ready"] = self._last_insertion_lateral_ready.float().detach()
        log["Metrics/frac_envs_insertion_descent_blocked"] = self._last_insertion_descent_blocked.float().detach()
        # 这两个值是自训练开始以来的安全高水位，任何瞬态尖峰都会在后续 iteration 中保留。
        log["Metrics/max_qd"] = self._training_max_joint_velocity_hwm.detach()
        log["Metrics/max_force"] = self._training_max_force_hwm.detach()

    def _log_completed_episode_metrics(self, env_ids: Sequence[int]) -> None:
        """通过 Isaac Lab 的 ``extras['log']`` 接口发布已完成回合的均值指标。"""
        if not hasattr(self, "_episode_reward_term_sums"):
            return
        env_ids_tensor = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        completed_mask = self.episode_length_buf[env_ids_tensor] > 0
        if not torch.any(completed_mask):
            return
        completed_ids = env_ids_tensor[completed_mask]
        episode_steps = self.episode_length_buf[completed_ids].to(dtype=self._episode_reward_term_sums.dtype)
        per_step_terms = self._episode_reward_term_sums[completed_ids] / episode_steps.unsqueeze(-1)

        log = self.extras.setdefault("log", {})
        # RSL-RL 会串接 rollout 内的张量值再取均值；每个完成回合只发布一个值可保持正确回合加权。
        log["Metrics/success_rate"] = self._last_success[completed_ids].float().detach()
        log["Metrics/mean_max_force"] = self._episode_max_force[completed_ids].detach()
        log["Metrics/max_force"] = self._training_max_force_hwm.detach()
        log["Metrics/max_joint_velocity"] = self._training_max_joint_velocity_hwm.detach()
        log["Termination/success"] = self._last_success[completed_ids].float().detach()
        log["Termination/over_force"] = self._last_over_force[completed_ids].float().detach()
        log["Termination/through_bottom"] = self._last_through_bottom[completed_ids].float().detach()
        log["Termination/boundary_escape"] = self._last_boundary_escape[completed_ids].float().detach()
        log["Termination/timeout"] = self._last_timeout[completed_ids].float().detach()
        log["Metrics/mean_actions_norm"] = (
            self._episode_action_norm_sum[completed_ids] / episode_steps
        ).detach()
        success_mask = self._episode_success_count[completed_ids] > 0
        if torch.any(success_mask):
            successful_ids = completed_ids[success_mask]
            log["Metrics/mean_lateral_at_success"] = (
                self._episode_success_lateral_sum[successful_ids]
                / self._episode_success_count[successful_ids]
            ).detach()
            log["Metrics/mean_depth_at_success"] = (
                1000.0
                * self._episode_success_depth_sum[successful_ids]
                / self._episode_success_count[successful_ids]
            ).detach()
            log["Metrics/mean_force_at_success"] = (
                self._episode_success_force_sum[successful_ids]
                / self._episode_success_count[successful_ids]
            ).detach()
            log["Metrics/mean_max_force_at_success"] = self._episode_max_force[successful_ids].detach()
            log["Integrity/success_in_bounds"] = self._last_in_bounds_xy[successful_ids].float().detach()
            log["Integrity/success_depth_below_total"] = (
                self._last_insertion_depth[successful_ids] < CAVITY_DEPTH_TOTAL_M
            ).float().detach()
            log["Integrity/success_depth_valid"] = (
                self._last_depth_within_cavity[successful_ids]
                & (self._last_insertion_depth[successful_ids] >= self.cfg.success_depth_m)
                & (self._last_insertion_depth[successful_ids] < CAVITY_DEPTH_USABLE_M)
            ).float().detach()
        for index, name in enumerate(self._episode_reward_term_names):
            log[f"RewardTerms/{name}"] = per_step_terms[:, index].detach()
        depth_index = self._episode_reward_term_names.index("r_depth")
        force_index = self._episode_reward_term_names.index("p_force")
        depth_magnitude = torch.clamp(torch.abs(per_step_terms[:, depth_index]), min=1.0e-8)
        log["Metrics/p_force_over_r_depth"] = (
            per_step_terms[:, force_index] / depth_magnitude
        ).detach()

    def _update_wrench_buffers(self) -> None:
        """每个环境步只读取一次 plug 接触力，并构建工具坐标系下的腕部力/力矩。"""
        if self._wrench_update_step == self.common_step_counter:
            return

        force_w = self._read_plug_contact_force_w()
        plug_pos = self.robot.data.body_link_pos_w.torch[:, self._plug_body_id]
        wrist_pos = self.robot.data.body_link_pos_w.torch[:, self._arm_link_ids[-1]]
        wrist_quat_xyzw = self.robot.data.body_link_quat_w.torch[:, self._arm_link_ids[-1]]
        wrist_quat_wxyz = quat_xyzw_to_wxyz(wrist_quat_xyzw)
        rot_tool_w = matrix_from_quat(quat_wxyz_to_xyzw(wrist_quat_wxyz))
        torque_w = torch.cross(plug_pos - wrist_pos, force_w, dim=-1)
        force_tool = torch.sum(rot_tool_w * force_w.unsqueeze(-1), dim=1)
        torque_tool = torch.sum(rot_tool_w * torque_w.unsqueeze(-1), dim=1)
        wrench_tool = torch.cat((force_tool, torque_tool), dim=-1)

        alpha = float(self.cfg.wrench_ema)
        self._contact_force_w[:] = force_w
        self._contact_force_norm[:] = torch.linalg.norm(force_w, dim=-1)
        self._wrench_tool[:] = wrench_tool
        self._wrench_ema[:] = alpha * wrench_tool + (1.0 - alpha) * self._wrench_ema
        self._wrench_update_step = self.common_step_counter

    def _read_plug_contact_force_w(self) -> torch.Tensor:
        """从接触传感器提取每个 plug 的世界系合力，并严格校验张量形状。"""
        data = self._contact_sensor.data.net_forces_w
        if data is None:
            return torch.zeros_like(self._contact_force_w)
        force_w = data.torch.to(device=self.device, dtype=self._contact_force_w.dtype)
        if force_w.ndim == 3:
            force_w = force_w.sum(dim=1)
        elif force_w.ndim != 2 or force_w.shape[-1] != 3:
            raise RuntimeError(f"Unexpected contact force tensor shape: {tuple(force_w.shape)}")
        if force_w.shape != self._contact_force_w.shape:
            raise RuntimeError(
                "Unexpected plug contact force shape after sensor reduction: "
                f"got={tuple(force_w.shape)}, expected={tuple(self._contact_force_w.shape)}"
            )
        return force_w

    def _plug_pose_w(self) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 plug 刚体的世界位置及统一为 wxyz 顺序的世界姿态。"""
        pos = self.robot.data.body_link_pos_w.torch[:, self._plug_body_id]
        quat_xyzw = self.robot.data.body_link_quat_w.torch[:, self._plug_body_id]
        return pos, quat_xyzw_to_wxyz(quat_xyzw)

    def _plug_head_corners_w(self, plug_pos: torch.Tensor, plug_quat: torch.Tensor) -> torch.Tensor:
        """将 plug 配合平面的四个解析角点转换到世界坐标。"""
        plug_rot_w = matrix_from_quat(quat_wxyz_to_xyzw(plug_quat))
        # 采用逐元素归约：部分 Isaac/Newton CUDA 张量布局虽为合法 strided view，传给 einsum/cuBLAS 会失败。
        rotated_corners = torch.sum(
            plug_rot_w.unsqueeze(1) * self._plug_head_corners_local.unsqueeze(0).unsqueeze(2),
            dim=-1,
        )
        return plug_pos.unsqueeze(1) + rotated_corners

    def _compute_keypoint_distances(self, plug_pos: torch.Tensor, plug_quat: torch.Tensor) -> torch.Tensor:
        """返回 plug 配合面四角到内腔入口对应四角的成对距离。"""
        plug_corners_w = self._plug_head_corners_w(plug_pos, plug_quat)
        return torch.linalg.norm(plug_corners_w - self._cavity_corners_w, dim=-1)

    def _compute_cavity_terms(self, plug_pos: torch.Tensor, plug_quat: torch.Tensor) -> dict[str, torch.Tensor]:
        """以 live USD 内腔四角定义的水平矩形计算插入区域、深度和对齐量。"""
        rel_to_entrance = plug_pos - self._cavity_entrance_center_w
        cavity_components = torch.sum(rel_to_entrance.unsqueeze(1) * self._cavity_basis_w, dim=-1)
        insertion_depth = torch.sum(rel_to_entrance * self._cavity_axis_w, dim=-1)
        lateral_components = cavity_components[:, 0:2]
        lateral_error = torch.linalg.norm(lateral_components, dim=-1)
        center_in_bounds_xy = (
            (torch.abs(lateral_components[:, 0]) < self._cavity_half_extents[:, 0])
            & (torch.abs(lateral_components[:, 1]) < self._cavity_half_extents[:, 1])
        )
        # Shaping has a small center tolerance so a useful tilted probe does not lose all
        # positive feedback when one tight-fit corner crosses the entrance edge.  Success
        # continues to use the strict four-corner mask below.
        reward_in_bounds_xy = (
            (torch.abs(lateral_components[:, 0]) < self._cavity_half_extents[:, 0] + self.cfg.reward_center_tolerance_m)
            & (torch.abs(lateral_components[:, 1]) < self._cavity_half_extents[:, 1] + self.cfg.reward_center_tolerance_m)
        )
        plug_corners_w = self._plug_head_corners_w(plug_pos, plug_quat)
        plug_corner_rel = plug_corners_w - self._cavity_entrance_center_w.unsqueeze(1)
        plug_corner_components = torch.sum(
            plug_corner_rel.unsqueeze(2) * self._cavity_basis_w.unsqueeze(1),
            dim=-1,
        )
        footprint_half_extents = torch.amax(torch.abs(plug_corner_components[:, :, 0:2]), dim=1)
        # 插入区域就是 socket 上表面四个内角组成的矩形。必须让 plug 配合面四角全部落在
        # 该矩形内，不能只用 plug 中心点判定。
        in_bounds_xy = torch.all(
            torch.abs(plug_corner_components[:, :, 0:2])
            < self._cavity_half_extents.unsqueeze(1),
            dim=(1, 2),
        )
        depth_within_cavity = (
            (insertion_depth > 0.0)
            & (insertion_depth < CAVITY_DEPTH_TOTAL_M)
        )
        raw_through_bottom = insertion_depth >= CAVITY_DEPTH_TOTAL_M
        center_outside_margin = (
            (torch.abs(lateral_components[:, 0]) > self._cavity_half_extents[:, 0] + self.cfg.boundary_escape_center_margin_m)
            | (torch.abs(lateral_components[:, 1]) > self._cavity_half_extents[:, 1] + self.cfg.boundary_escape_center_margin_m)
        )
        # Boundary escape is diagnostic/soft-penalty only. Tight RJ45 fits can drift a corner outside
        # during useful probing; killing the episode there teaches the policy not to descend.
        boundary_escape = center_outside_margin & (insertion_depth > self.cfg.boundary_escape_depth_m)

        plug_axis_w = quat_rotate_wxyz(plug_quat, self._plug_local_axis)
        cos_align = torch.clamp(torch.sum(plug_axis_w * self._cavity_axis_w, dim=-1), -1.0, 1.0)
        align_rad = torch.acos(cos_align)
        body_link_vel = self.robot.data.body_link_vel_w.torch[:, self._plug_body_id]
        ee_speed = torch.linalg.norm(body_link_vel[:, 0:3], dim=-1)
        return {
            "insertion_depth": insertion_depth,
            "lateral_components": lateral_components,
            "lateral_error": lateral_error,
            "half_extents": self._cavity_half_extents,
            "footprint_half_extents": footprint_half_extents,
            "center_in_bounds_xy": center_in_bounds_xy,
            "reward_in_bounds_xy": reward_in_bounds_xy,
            "in_bounds_xy": in_bounds_xy,
            "depth_within_cavity": depth_within_cavity,
            "boundary_escape": boundary_escape,
            "raw_through_bottom": raw_through_bottom,
            "through_bottom": raw_through_bottom & in_bounds_xy,
            "align_rad": align_rad,
            "align_deg": torch.rad2deg(align_rad),
            "ee_speed": ee_speed,
        }

    def _critic_geometry_reserved(self, cavity_terms: dict[str, torch.Tensor]) -> torch.Tensor:
        """填充 critic 专用的六个保留几何槽位：横向、深度和壁面余量。"""
        wall_clearance = self._cavity_half_extents - cavity_terms["footprint_half_extents"]
        depth = cavity_terms["insertion_depth"].unsqueeze(-1)
        normalized_depth = depth / CAVITY_DEPTH_USABLE_M
        remaining_depth = CAVITY_DEPTH_USABLE_M - depth
        return torch.cat(
            (
                cavity_terms["lateral_components"],
                normalized_depth,
                remaining_depth,
                wall_clearance,
            ),
            dim=-1,
        )

    def _actor_privileged_target_delta_w(self, plug_pos: torch.Tensor) -> torch.Tensor:
        """由 live USD 内腔四角中心生成 actor 使用的世界系插入目标位移。

        三个预留观测槽依次为目标相对 plug 的世界 X/Y/Z 位移，并以位姿目标 leash
        归一化到 ``[-1, 1]``。目标位于四角矩形中心沿内腔轴 9.5 mm 处，因此当前水平
        socket 的 Z 分量在预插入状态下必为负，明确表示应向下试探。
        """
        target_pos_w = (
            self._cavity_entrance_center_w
            + self.cfg.reward_depth_target_m * self._cavity_axis_w
        )
        scale = max(float(self.cfg.leash_pos_m), 1.0e-6)
        return torch.clamp((target_pos_w - plug_pos) / scale, -1.0, 1.0)

    def _compute_task_terms(self, plug_pos: torch.Tensor, plug_quat: torch.Tensor) -> dict[str, torch.Tensor]:
        """计算奖励塑形使用的 socket 相对距离、深度、轴误差和末端速度。"""
        rel_plug_to_socket = plug_pos - self._socket_pos_w
        insertion_depth = (rel_plug_to_socket * self._insertion_axis_w).sum(dim=-1)
        axial_vec = insertion_depth.unsqueeze(-1) * self._insertion_axis_w
        lateral_vec = rel_plug_to_socket - axial_vec
        lateral_error = torch.linalg.norm(lateral_vec, dim=-1)
        preinsert_gap = torch.relu(-insertion_depth)
        keypoint_distance = torch.sqrt(lateral_error.square() + preinsert_gap.square() + 1.0e-12)

        plug_axis_w = quat_rotate_wxyz(plug_quat, self._plug_local_axis)
        cos_align = torch.clamp((plug_axis_w * self._insertion_axis_w).sum(dim=-1), -1.0, 1.0)
        align_rad = torch.acos(cos_align)
        align_deg = torch.rad2deg(align_rad)
        body_link_vel = self.robot.data.body_link_vel_w.torch[:, self._plug_body_id]
        ee_speed = torch.linalg.norm(body_link_vel[:, 0:3], dim=-1)
        return {
            "keypoint_distance": keypoint_distance,
            "insertion_depth": insertion_depth,
            "lateral_error": lateral_error,
            "align_rad": align_rad,
            "align_deg": align_deg,
            "ee_speed": ee_speed,
        }

    def _arm_joint_frames_w(self) -> tuple[torch.Tensor, torch.Tensor]:
        """通过 URDF 固定链前向运动学得到七个关节在世界系的位置与转轴。"""
        q = self.robot.data.joint_pos.torch[:, self._arm_joint_ids]
        pos = self.robot.data.root_pos_w.torch.clone()
        root_quat_wxyz = self.robot.data.root_quat_w.torch
        rot = matrix_from_quat(torch.cat((root_quat_wxyz[:, 1:], root_quat_wxyz[:, :1]), dim=-1))
        joint_pos_w = []
        joint_axis_w = []
        for column in range(7):
            pos = pos + self._matvec(rot, self._fk_joint_xyz[column])
            rot = self._matmul(rot, self._fk_joint_rpy_rot[column])
            axis_w = self._matvec(rot, self._fk_joint_axis[column])
            joint_pos_w.append(pos)
            joint_axis_w.append(axis_w)
            rot = self._matmul(rot, self._rot_z(q[:, column]))
        return torch.stack(joint_pos_w, dim=1), torch.stack(joint_axis_w, dim=1)

    def _gravity_comp(self) -> torch.Tensor:
        """由各刚体质心雅可比和质量计算七个机械臂关节的重力补偿力矩。"""
        body_com_jacobian_w = self.robot.data.body_com_jacobian_w.torch
        if self._gravity_jacobian_body_rows is None or self._arm_jacobian_column_ids is None:
            self._configure_gravity_jacobian_indices(body_com_jacobian_w)

        body_mass = self.robot.data.body_mass.torch[:, self._gravity_body_ids]
        linear_jacobian = body_com_jacobian_w[
            :, self._gravity_jacobian_body_rows, 0:3, :
        ][:, :, :, self._arm_jacobian_column_ids]
        generalized_gravity = (
            linear_jacobian * self._gravity_w.reshape(1, 1, 3, 1)
        ).sum(dim=2) * body_mass.unsqueeze(-1)
        return -generalized_gravity.sum(dim=1)

    def _configure_gravity_jacobian_indices(self, body_com_jacobian_w: torch.Tensor) -> None:
        """解析不同后端雅可比张量的 base/body 偏移，并缓存重力补偿索引。"""
        body_count = len(self.robot.body_names)
        jacobian_body_count = body_com_jacobian_w.shape[1]
        body_row_offset = body_count - jacobian_body_count
        if body_row_offset not in (0, 1):
            raise RuntimeError(
                "Unexpected body_com_jacobian_w body axis shape: "
                f"body_count={body_count}, jacobian_body_count={jacobian_body_count}"
            )
        body_rows = [body_id - body_row_offset for body_id in self._gravity_body_ids]
        if any(row < 0 or row >= jacobian_body_count for row in body_rows):
            raise RuntimeError(
                f"Gravity body ids {self._gravity_body_ids} are incompatible with "
                f"body_com_jacobian_w shape {tuple(body_com_jacobian_w.shape)}"
            )

        jacobian_dof_count = body_com_jacobian_w.shape[-1]
        base_dof_count = jacobian_dof_count - len(self.robot.joint_names)
        if base_dof_count not in (0, 6):
            raise RuntimeError(
                "Unexpected body_com_jacobian_w DoF axis shape: "
                f"jacobian_dof_count={jacobian_dof_count}, joint_count={len(self.robot.joint_names)}"
            )
        joint_columns = [base_dof_count + joint_id for joint_id in self._arm_joint_ids]
        self._gravity_jacobian_body_rows = torch.tensor(body_rows, device=self.device, dtype=torch.long)
        self._arm_jacobian_column_ids = torch.tensor(joint_columns, device=self.device, dtype=torch.long)
        print(
            "[INFO] TA.4c gravity Jacobian indices: "
            f"body_row_offset={body_row_offset}, base_dof_count={base_dof_count}, "
            f"body_rows={body_rows}, joint_columns={joint_columns}"
        )

    def _ee_jacobian(self) -> torch.Tensor:
        """提取 plug 刚体相对七个机械臂关节的 6×7 世界系末端雅可比。"""
        body_link_jacobian_w = self.robot.data.body_link_jacobian_w.torch
        if self._arm_jacobian_column_ids is None:
            self._configure_gravity_jacobian_indices(body_link_jacobian_w)
        if self._ee_jacobian_body_row is None:
            body_count = len(self.robot.body_names)
            jacobian_body_count = body_link_jacobian_w.shape[1]
            body_row_offset = body_count - jacobian_body_count
            if body_row_offset not in (0, 1):
                raise RuntimeError(
                    "Unexpected body_link_jacobian_w body axis shape: "
                    f"body_count={body_count}, jacobian_body_count={jacobian_body_count}"
                )
            plug_row = self._plug_body_id - body_row_offset
            if plug_row < 0 or plug_row >= jacobian_body_count:
                raise RuntimeError(
                    f"Plug body id {self._plug_body_id} is incompatible with "
                    f"body_link_jacobian_w shape {tuple(body_link_jacobian_w.shape)}"
                )
            self._ee_jacobian_body_row = plug_row
            print(
                "[INFO] TA.G1 EE Jacobian indices: "
                f"body_row_offset={body_row_offset}, plug_body_id={self._plug_body_id}, "
                f"plug_row={plug_row}, joint_columns={self._arm_jacobian_column_ids.detach().cpu().tolist()}"
            )
        return body_link_jacobian_w[:, self._ee_jacobian_body_row, :, :][:, :, self._arm_jacobian_column_ids].clone().contiguous()

    def _matvec(self, matrix: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        """显式执行批量 3×3 矩阵与单个三维向量相乘。"""
        return torch.stack(
            (
                matrix[:, 0, 0] * vector[0] + matrix[:, 0, 1] * vector[1] + matrix[:, 0, 2] * vector[2],
                matrix[:, 1, 0] * vector[0] + matrix[:, 1, 1] * vector[1] + matrix[:, 1, 2] * vector[2],
                matrix[:, 2, 0] * vector[0] + matrix[:, 2, 1] * vector[1] + matrix[:, 2, 2] * vector[2],
            ),
            dim=-1,
        )

    def _matmul(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """显式执行批量 3×3 矩阵乘法，并接受常量或逐环境右矩阵。"""
        if right.ndim == 2:
            right = right.unsqueeze(0).expand(left.shape[0], -1, -1)
        values = []
        for row in range(3):
            for col in range(3):
                values.append(
                    left[:, row, 0] * right[:, 0, col]
                    + left[:, row, 1] * right[:, 1, col]
                    + left[:, row, 2] * right[:, 2, col]
                )
        return torch.stack(values, dim=-1).reshape(left.shape[0], 3, 3)

    def _rot_z(self, angle: torch.Tensor) -> torch.Tensor:
        """生成每个环境绕局部 Z 轴旋转的 3×3 矩阵。"""
        c = torch.cos(angle)
        s = torch.sin(angle)
        zeros = torch.zeros_like(angle)
        ones = torch.ones_like(angle)
        return torch.stack(
            (
                c,
                -s,
                zeros,
                s,
                c,
                zeros,
                zeros,
                zeros,
                ones,
            ),
            dim=-1,
        ).reshape(angle.shape[0], 3, 3)

    def _rpy_matrix(
        self,
        rpy: tuple[float, float, float],
        device: str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """由常量 roll/pitch/yaw 生成右手系 3×3 旋转矩阵。"""
        roll, pitch, yaw = rpy
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        values = (
            cy * cp,
            cy * sp * sr - sy * cr,
            cy * sp * cr + sy * sr,
            sy * cp,
            sy * sp * sr + cy * cr,
            sy * sp * cr - cy * sr,
            -sp,
            cp * sr,
            cp * cr,
        )
        return torch.tensor(values, device=device, dtype=dtype).reshape(3, 3)

    def _identity_quat(self) -> torch.Tensor:
        """返回每个并行环境一个 wxyz 单位四元数。"""
        quat = torch.zeros((self.num_envs, 4), device=self.device)
        quat[:, 0] = 1.0
        return quat
