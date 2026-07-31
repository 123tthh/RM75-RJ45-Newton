# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab/envs/direct_rl_env_cfg.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/open_usd.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_usd.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_tips.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/newton_rm75_ws/external/IsaacLab/source/isaaclab/isaaclab/sim/spawners/from_files/from_files_cfg.py
# /home/gtk/newton_rm75_ws/external/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/core/lift/config/franka_soft/franka_soft_env_cfg.py
# /home/gtk/newton_rm75_ws/external/IsaacLab/source/isaaclab_contrib/isaaclab_contrib/coupling/coupler_cfg.py
# /home/gtk/Downloads/CODEX_RM75_RJ45_CONNECTOR_TO_VBD_REFACTOR.md
"""DirectRLEnv and Newton proxy-coupler configuration for Stage R."""

from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass
from isaaclab_contrib.coupling import CouplerEntryCfg
from isaaclab_contrib.deformable import NewtonModelCfg
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonShapeCfg

from rm75_rj45_coupled.physics.coupled_cfg import (
    Rj45CoupledSolverCfg,
    Rj45ProxyMappingCfg,
    Rj45VBDSolverCfg,
)

from .constants import (
    ACTION_DIM,
    ACTOR_OBS_DIM,
    CABLE_CURVATURE_LIMIT_RAD_M,
    CABLE_TENSION_SUCCESS_LIMIT_N,
    CRITIC_OBS_DIM,
    PREINSERT_DISTANCE_ABOVE_SOCKET_M,
    REACH_100MM_POSE_RAD,
    RESET_DISTANCE_ABOVE_SOCKET_M,
    RESET_DISTANCE_MAX_ABOVE_SOCKET_M,
    RESET_LATERAL_MAX_M,
)

PROJECT_ROOT = Path(__file__).resolve().parents[4]
ROBOT_USD = PROJECT_ROOT / "assets/runtime/robot/usd/rm75_gripper_no_plug.usda"
ARM_JOINT_PATTERN = r".*joint_[1-7]"
ARM_JOINT_NAMES = tuple(
    f"RM75_6F_EG2_4C2_rj45_plug_RM75_6F_EG2_4C2_rj45_plug_joint_{index}"
    for index in range(1, 8)
)
GRIPPER_JOINT_NAMES = tuple(f"tn__4C2_Joint{index}_" for index in range(1, 7))
# Joint1 is the only actuator. The remaining joints are constrained by the
# NewtonMimicAPI relations authored in the imported USD.
GRIPPER_LEADER_JOINT_NAME = GRIPPER_JOINT_NAMES[0]
# The imported linkage uses 0 rad as mechanically closed and 0.82 rad as
# fully open.  The plug is held by the VBD fixed grasp attachment; fingers
# retain a small inward preload for the visual/kinematic grasp without forming
# a second rigid MJWarp<->VBD contact loop.
GRIPPER_PLUG_GRASP_POSITION_RAD = 0.19
GRIPPER_CLOSED_TARGET_RAD = 0.18

ROBOT_BODY_PATTERN = r".*/Robot"
CONNECTOR_BODY_PATTERN = r".*rj45_(plug_env_|latch_env_|cable_env_).*"
PROXY_BODY_PATTERNS = (ROBOT_BODY_PATTERN,)


def make_coupled_physics_cfg() -> NewtonCfg:
    """Create the MJWarp-arm/VBD-connector proxy topology."""
    return NewtonCfg(
        # The socket is a hollow mesh with an SDF collider; replication must
        # retain that authored representation instead of replacing it by a
        # convex hull.
        simplify_meshes=False,
        solver_cfg=Rj45CoupledSolverCfg(
            entries=[
                CouplerEntryCfg(
                    name="robot",
                    solver_cfg=MJWarpSolverCfg(
                        iterations=100,
                        ls_iterations=50,
                        cone="pyramidal",
                        integrator="euler",
                        update_data_interval=0,
                    ),
                    bodies=[ROBOT_BODY_PATTERN],
                ),
                CouplerEntryCfg(
                    name="connector",
                    solver_cfg=Rj45VBDSolverCfg(
                        iterations=12,
                        # Match the official RJ45 VBD example.  The hard
                        # branch carried large socket loads through the plug
                        # mount while suppressing the latch hinge rotation.
                        rigid_contact_hard=False,
                        rigid_avbd_contact_alpha=0.0,
                        rigid_body_contact_buffer_size=512,
                    ),
                    bodies=[CONNECTOR_BODY_PATTERN],
                    include_static_shapes=True,
                ),
            ],
            proxies=[
                Rj45ProxyMappingCfg(
                    source="robot",
                    destination="connector",
                    bodies=list(PROXY_BODY_PATTERNS),
                    mode="staggered",
                    proxy_relaxation=0.001,
                    collide_interval=1,
                )
            ],
            iterations=1,
            connector_entry_name="connector",
            plug_root_joint_label="rj45_plug_root_fixed",
            # Contact-only raw root feedback is intentionally capped below
            # the task safety terminals (45 N / 5 Nm).  The unclamped VBD
            # contact wrench remains logged for diagnosing lip impacts.
            plug_root_feedback_force_limit_n=40.0,
            plug_root_feedback_torque_limit_nm=4.0,
            connector_contact_feedback_force_limit_n=0.25,
            connector_contact_feedback_torque_limit_nm=0.025,
            # Experimental until socket-contact-only harvest excludes the
            # free-space plug-root constraint transient from the raw path.
            plug_root_unrelaxed_feedback=False,
            model_cfg=NewtonModelCfg(
                soft_contact_ke=1.0e5,
                soft_contact_kd=0.0,
                soft_contact_mu=2.0,
            ),
        ),
        default_shape_cfg=NewtonShapeCfg(
            # VBD rigid-contact material: lower peak insertion impulse while
            # preserving hard-contact constraints and latch geometry.
            gap=0.0025,
            ke=3.0e4,
            kd=0.0,
            mu=1.0,
        ),
        num_substeps=6,
        use_cuda_graph=False,
    )


@configclass
class Rj45CableInsertEnvCfg(DirectRLEnvCfg):
    """Eight-second 60 Hz reach-to-insertion curriculum."""

    episode_length_s = 8.0
    decimation = 1
    action_space = ACTION_DIM
    observation_space = ACTOR_OBS_DIM
    state_space = CRITIC_OBS_DIM
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 60.0,
        render_interval=1,
        physics=make_coupled_physics_cfg(),
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=8,
        env_spacing=2.5,
        replicate_physics=True,
    )
    viewer: ViewerCfg = ViewerCfg(
        eye=(0.42, -0.88, 1.16),
        lookat=(0.0, -0.50, 0.86),
        origin_type="world",
    )
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ROBOT_USD),
            variants={"Physics": "physics"},
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, -0.15, 0.7620000005146526),
            rot=(0.0, 0.0, 0.7071067932881645, -0.7071067690849303),
            joint_pos={
                **dict(zip(ARM_JOINT_NAMES, REACH_100MM_POSE_RAD, strict=True)),
                GRIPPER_JOINT_NAMES[0]: GRIPPER_PLUG_GRASP_POSITION_RAD,
                GRIPPER_JOINT_NAMES[1]: GRIPPER_PLUG_GRASP_POSITION_RAD,
                GRIPPER_JOINT_NAMES[2]: -GRIPPER_PLUG_GRASP_POSITION_RAD,
                GRIPPER_JOINT_NAMES[3]: -GRIPPER_PLUG_GRASP_POSITION_RAD,
                GRIPPER_JOINT_NAMES[4]: GRIPPER_PLUG_GRASP_POSITION_RAD,
                GRIPPER_JOINT_NAMES[5]: GRIPPER_PLUG_GRASP_POSITION_RAD,
            },
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=[ARM_JOINT_PATTERN],
                stiffness=0.0,
                damping=0.0,
                armature={
                    r".*joint_[1-2]": 0.01,
                    r".*joint_[3-4]": 0.005,
                    r".*joint_[5-6]": 0.001,
                    r".*joint_7": 0.01,
                },
                effort_limit_sim={
                    r".*joint_[1-2]": 60.0,
                    r".*joint_[3-4]": 30.0,
                    r".*joint_[5-7]": 10.0,
                },
                velocity_limit_sim=4.0,
            ),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=[GRIPPER_LEADER_JOINT_NAME],
                # Closed-loop effort is computed explicitly in the environment
                # because the nested MJWarp coupled entry does not consume the
                # articulation position-target buffer reliably.
                stiffness=0.0,
                damping=0.0,
                armature=0.1,
                effort_limit_sim=1.0,
                velocity_limit_sim=1.0,
            ),
        },
    )

    reset_distance_above_socket_m = RESET_DISTANCE_ABOVE_SOCKET_M
    reset_distance_max_above_socket_m = RESET_DISTANCE_MAX_ABOVE_SOCKET_M
    reset_lateral_max_m = RESET_LATERAL_MAX_M
    target_distance_above_socket_m = PREINSERT_DISTANCE_ABOVE_SOCKET_M
    stage = "reach"
    action_position_scale_m = 0.002
    # Retain lateral reach authority but bound the socket-axis push per step.
    max_axial_action_step_m = 0.0004
    action_rotation_scale_rad = 0.004
    action_ema_alpha = 0.3
    socket_position_noise_m = 0.001
    socket_rotation_noise_rad = 0.005
    reset_joint_noise_rad = 0.0
    # None selects the verified baseline.  A smoke-only branch may supply a
    # separately generated, health-ranked preinsert anchor file.
    reset_anchors_path: str | None = None
    ik_damping = 0.01
    ik_max_joint_step_rad = 0.025
    # Smoke-only impedance mode: integrate the IK joint target rather than
    # recreating a one-step velocity-like target from the measured joint
    # state.  It lets a mount->plug D6 store a bounded contact load.  PPO
    # keeps the established per-step target semantics by default.
    smoke_accumulate_joint_target = False
    cable_tension_limit_n = CABLE_TENSION_SUCCESS_LIMIT_N
    cable_curvature_limit_rad_m = CABLE_CURVATURE_LIMIT_RAD_M
    plug_root_feedback_force_limit_n = 40.0
    plug_root_feedback_torque_limit_nm = 4.0
    connector_contact_feedback_force_limit_n = 0.25
    connector_contact_feedback_torque_limit_nm = 0.025
    proxy_relaxation = 0.001
    # Active D6 mount with the verified hollow-socket SDF.  Exact mesh
    # replication is configured by ``make_coupled_physics_cfg`` above.
    plug_root_joint_mode = "d6"
    # Exact official topology: one rigid latch mesh with one VBD revolute PD
    # spring.  There is no multi-link or continuous-beam latch model.
    socket_sdf_collision = True
    # Connector contacts are owned by the VBD builder hook.  The USD socket is
    # retained for scene visualization only, which prevents a duplicate
    # stage/VBD collider while putting socket, plug and latch in one solver.
    socket_vbd_collision = True
    socket_uniform_scale = 1.0
    # Socket mesh-local Y is world -Z / insertion depth.  Widen only the two
    # transverse axes, retaining all depth, mouth, and tabletop semantics.
    # Keep mesh-local Y (world insertion-height axis) unchanged.  A 1.04
    # transverse scale is the smallest tested clearance that completed the
    # full soft-contact latch cycle and retained the plug during withdrawal.
    socket_local_scale: tuple[float, float, float] | None = (1.04, 1.0, 1.04)
    # Physical default for PPO. The official single-hinge PD smoke test may
    # override this process-locally to the upstream numerical density.
    plug_density_kg_m3 = 1000.0
    d6_linear_target_ke = 1.0e5
    d6_linear_target_kd = 50.0
    d6_linear_limit_m = 5.0e-4
    d6_linear_limit_ke = 1.0e5
    d6_linear_limit_kd = 50.0
    d6_angular_target_ke = 20.0
    d6_angular_target_kd = 0.5
    d6_angular_limit_rad = 0.0175
    d6_angular_limit_ke = 50.0
    d6_angular_limit_kd = 0.5
    # Viewer/debug mode may override this. PPO training keeps success terminal.
    hold_after_success = False
    # Smoke-only three-stage latch validation may keep an episode alive after
    # success while allowing its scripted withdrawal phase to command motion.
    # PPO retains the default strict post-success action hold.
    allow_post_success_smoke_action = False
    # Latch event detection: require contact-backed deflection-release sequence
    # for insertion success. Prevents success without proper latch engagement.
    latch_event_required_for_success = True
    latch_deflection_angle_threshold_rad = -0.10
    latch_deflection_force_threshold_n = 1.0
    latch_deflection_contact_hold_steps = 3
    latch_release_angle_threshold_rad = -0.05
    latch_release_min_depth_m = 0.008
    latch_release_hold_steps = 3
