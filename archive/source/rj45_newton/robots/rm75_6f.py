# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_tips.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""RM75-6F with rigid EG2-4C2 gripper and fixed RJ45 plug."""

from pathlib import Path
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
import isaaclab.sim as sim_utils

from rj45_newton.tasks.rj45_insert.constants import PRE_INSERT_POSE_RAD

ASSET = Path(__file__).resolve().parents[3] / "assets/scenes/RM75_fixed_gripper.usd"
ARM_JOINT_NAME_PREFIX = "RM75_6F_EG2_4C2_rj45_plug_RM75_6F_EG2_4C2_rj45_plug_"
ARM_JOINT_PATTERN = f"{ARM_JOINT_NAME_PREFIX}joint_[1-7]"
ARM_EFFORT_LIMITS = {
    f"{ARM_JOINT_NAME_PREFIX}joint_[1-2]": 60.0,
    f"{ARM_JOINT_NAME_PREFIX}joint_[3-4]": 30.0,
    f"{ARM_JOINT_NAME_PREFIX}joint_[5-7]": 10.0,
}
ARM_VELOCITY_LIMITS = {
    f"{ARM_JOINT_NAME_PREFIX}joint_[1-2]": 3.141592654,
    f"{ARM_JOINT_NAME_PREFIX}joint_[3-7]": 3.926990817,
}
# Reflected motor+gearbox inertia at each joint, order 0.001-0.01 kg*m^2 per
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_tips.md
# ("Add armature for stability and realism" - externally-driven effort joints
# need non-zero armature or the implicit solver cannot resolve high-gain PD
# torque correctly). Scaled roughly with joint effort limit (bigger joint ->
# bigger gearbox -> bigger reflected inertia); wrist joints 5-7 get the
# smallest value. The prior uniform 0.1 was 10-100x too large (Stage 1.0
# regression); zero armature reproduces the "PD-driven joint frozen" failure
# documented in docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md.
ARM_ARMATURE = {
    f"{ARM_JOINT_NAME_PREFIX}joint_[1-2]": 0.01,
    f"{ARM_JOINT_NAME_PREFIX}joint_[3-4]": 0.005,
    f"{ARM_JOINT_NAME_PREFIX}joint_[5-7]": 0.001,
}
READY_POSE_RAD = PRE_INSERT_POSE_RAD

RM75_6F_CFG = ArticulationCfg(
    prim_path="/World/envs/env_.*/Robot",
    spawn=sim_utils.UsdFileCfg(usd_path=str(ASSET), activate_contact_sensors=True),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.8169998610498672),
        rot=(0.5000000085571353, -0.4999999914428644, -0.5000000085571354, 0.4999999914428644),
        joint_pos={
            f"{ARM_JOINT_NAME_PREFIX}joint_{index}": value
            for index, value in enumerate(READY_POSE_RAD, start=1)
        }
    ),
    actuators={
        "arm": ImplicitActuatorCfg(
            joint_names_expr=[ARM_JOINT_PATTERN],
            effort_limit=ARM_EFFORT_LIMITS,
            effort_limit_sim=ARM_EFFORT_LIMITS,
            velocity_limit=ARM_VELOCITY_LIMITS,
            velocity_limit_sim=ARM_VELOCITY_LIMITS,
            stiffness={
                ARM_JOINT_PATTERN: 0.0,
            },
            damping={
                ARM_JOINT_PATTERN: 0.0,
            },
            armature=ARM_ARMATURE,
            friction=0.0,
            dynamic_friction=0.0,
            viscous_friction=0.0,
        ),
    },
)
# The imported articulation fixes the gripper and plug into the wrist chain.
# Arm control remains limited to the seven RM75 revolute joints.
