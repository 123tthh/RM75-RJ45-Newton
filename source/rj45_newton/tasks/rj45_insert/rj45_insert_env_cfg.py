# 本地文档参考：
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_newton/isaaclab_newton.sensors.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab/sensors/contact_sensor/contact_sensor_cfg.md
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/sensors/contact_sensor/contact_sensor_cfg.py
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab/sim/spawners/shapes/shapes_cfg.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab/sim/spawners/spawner_cfg.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""仅使用 Newton 后端的直接式 RJ45 插入任务配置。"""

from pathlib import Path

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass
from isaaclab_newton.sensors.contact_sensor import ContactSensorCfg

from rj45_newton.robots.rm75_6f import RM75_6F_CFG
from .constants import ACTOR_OBS_DIM, ARM_JOINT_NAMES, CRITIC_OBS_DIM, PRE_INSERT_POSE_RAD
from .rj45_insert_backend import make_newton_physics_cfg

# 项目根目录和当前训练使用的固定工装场景；不得由训练过程写回。
PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SCENE_USD = PROJECT_ROOT / "assets/scenes/5_socket_11mm.usd"


@configclass
class Rj45InsertEnvCfg(DirectRLEnvCfg):
    """集中定义仿真步长、场景、动作、控制、传感和成功判据参数。"""
    # 每个 agent 控制步包含 4 个 240 Hz 物理子步，单回合最长 8 秒。
    episode_length_s = 8.0
    decimation = 4
    action_space = 6
    observation_space = ACTOR_OBS_DIM
    state_space = CRITIC_OBS_DIM
    sim: SimulationCfg = SimulationCfg(dt=1.0 / 240.0, render_interval=decimation, physics=make_newton_physics_cfg())
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=8, env_spacing=2.5, replicate_physics=True)
    use_cubric_transform_hierarchy = False
    # 机器人、工装和场景复制配置：训练时使用预插入弯臂关节姿态。
    robot = RM75_6F_CFG
    robot.init_state.joint_pos = dict(zip(ARM_JOINT_NAMES, PRE_INSERT_POSE_RAD, strict=True))
    fixture_scene_usd: str = str(DEFAULT_SCENE_USD)
    robot_scene_prim_path: str = "/World/RM75_fixed_gripper"
    support_scene_prim_path: str = "/World/Cube"
    robot_world_rotation_deg: tuple[float, float, float] = (90.0, 180.0, 0.0)
    robot_base_offset_m: tuple[float, float, float] = (0.0, -0.15, 0.0)
    fixture_prim_paths: tuple[str, ...] = ("/World/socket", "/World/Cube", "/World/EastRural_Table")
    # 导入插座网格中带键槽入口的实测中心。网格坐标以毫米存储，场景 prim 的 scale 负责米制换算。
    socket_mouth_center_local: tuple[float, float, float] = (
        6.063201833174262,
        -5.568831136038028,
        13.21281078078374,
    )
    # plug 刚体目标相对几何入口中心的横截面偏置（插座局部 X/Z，单位米）。
    plug_target_offset_socket_xz_m: tuple[float, float] = (0.0, 0.0006)
    socket_contact_proxy_enabled = False
    socket_contact_proxy_size: tuple[float, float, float] = (0.030, 0.030, 0.030)
    socket_contact_proxy_offset: tuple[float, float, float] = (0.0, 0.0, -0.015)
    socket_contact_proxy_visible = False
    # plug 碰撞盒和接触传感器：碰撞体在运行期生成，源 USD 不被改写。
    robot_mesh_collision_enabled = True
    plug_collision_size_m: tuple[float, float, float] = (0.01418, 0.0254, 0.0104)
    plug_collision_center_local_m: tuple[float, float, float] = (0.0, -0.0123, -0.00065)
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*/tn__4C2_rigid_body_/rj45_plug",
        sensor_shape_prim_expr=[
            "/World/envs/env_.*/Robot/.*/tn__4C2_rigid_body_/rj45_plug/insert_collider",
        ],
        update_period=0.0,
        history_length=1,
        track_air_time=False,
    )
    socket_asset: str | None = None
    tool_link = "rj45_plug"
    # 六维笛卡尔动作、EMA 平滑、IK 步长和关节 PD/重力补偿控制参数。
    action_position_scale = 0.002
    action_rotation_scale = 0.004
    action_ema = 0.3
    # Insertion-only Cartesian guard, expressed in the privileged cavity frame.
    # It keeps the target over the mouth and blocks additional downward push
    # whenever measured transverse error exceeds the tight-fit tolerance.
    insertion_lateral_constraint_enabled = True
    insertion_lateral_constraint_activation_depth_m = -0.020
    insertion_lateral_ready_m = 0.0015
    insertion_lateral_target_limit_m = 0.0010
    insertion_max_axial_step_m = 0.00025
    # Once the plug has entered 2 mm, prioritize clearance over speed: shrink
    # the transverse target window and lower the downward target increment.
    insertion_deepening_start_depth_m = 0.002
    insertion_deep_lateral_target_limit_m = 0.0006
    insertion_deep_max_axial_step_m = 0.00015
    task_kp_pos = 1.0
    task_kp_rot = 0.5
    ik_max_pos_step = 0.005
    ik_max_rot_step = 0.020
    joint_target_lead_scale = 2.0
    leash_pos_m = 0.020
    leash_rot_rad = 0.200
    max_cond_jjt = 1.0e8
    ik_diagnostics_enabled = False
    reward_diagnostics_enabled = False
    ik_mixed_rotation_priority = (1.0, 0.4, 1.0)
    osc_kp_pos = 800.0
    osc_kp_rot = 60.0
    osc_damping_ratio = 1.0
    null_space_gain = 5.0
    # 观测噪声、力阈值和奖励/IK 调试开关。
    socket_pos_noise_m = 0.002
    socket_rot_noise_deg = 1.0
    force_limit_n = 30.0
    wrench_ema = 0.3
    # 归一化奖励参数。全部进入 env.yaml，训练时可由命令行覆盖，避免奖励形状隐藏在函数内。
    reward_keypoint_weight = 0.15
    # Phase-1 objective: center the measured plug over the mouth before any
    # depth reward can be collected.  Its tolerance matches the descent guard.
    reward_lateral_position_weight = 0.75
    reward_lateral_position_sigma_m = 0.0015
    reward_alignment_weight = 0.5
    reward_depth_weight = 4.0
    # Phase-2 shaping: reward only positive, aligned, in-cavity progress and
    # stable residence in the usable 8--10.5 mm mating band.
    reward_depth_progress_weight = 50.0
    reward_depth_progress_cap_m = 0.0005
    reward_depth_hold_weight = 0.75
    reward_depth_hold_min_m = 0.008
    reward_depth_hold_max_m = 0.0105
    reward_latch_weight = 0.0
    reward_success_weight = 10.0
    reward_action_l2_weight = 0.01
    reward_force_excess_weight = 0.02
    reward_boundary_weight = 200.0
    reward_far_from_entrance_weight = 0.3
    reward_overshoot_weight = 4.0
    reward_keypoint_decay_per_m = 5.0
    reward_axis_decay_deg = 15.0
    reward_depth_target_m = 0.0095
    reward_depth_normalization_m = 0.0095
    reward_depth_sigma_m = 0.0015
    reward_axis_proximity_scale_m = 0.020
    reward_far_from_entrance_threshold_m = 0.020
    # This tolerance is for shaping only. Production success continues to require all four plug corners inside.
    reward_center_tolerance_m = 0.0015
    # Boundary escape is diagnostic only. Keep insertion attempts alive so boundary penalty can teach recovery.
    boundary_escape_center_margin_m = 0.003
    boundary_escape_depth_m = 0.008
    # 11 mm 物理内腔以 8 mm 作为 real RJ45 mated 最小成功深度。
    success_depth_m = 0.008
    # 为旧奖励/探针兼容保留；生产成功判据仅使用上方基于真实内腔的 success_depth_m。
    max_depth = 0.03
    depth_threshold = 0.9
    # 连续成功判据：横向误差、轴误差、末端速度及保持步数。
    success_lateral_m = 0.002
    align_threshold = 0.05
    velocity_tolerance = 0.01
    hold_steps = 10
