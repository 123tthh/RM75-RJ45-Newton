# 本地文档参考：
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""RJ45 插入任务的坐标系、关节、几何和观测维度常量。"""

from __future__ import annotations

import math

INSERTION_AXIS_W = (0.0, 0.0, -1.0)
APPROACH_AXIS_W = (0.0, -1.0, 0.0)
MOUTH_AXIS_W = (0.0, 0.0, 1.0)
# 指向待配合插座的 plug 局部轴。2026-07-17 以真机 exp3 末位验证：局部 +Y 误差约 2°，
# 局部 -Y 误差约 178°；不得翻转为 -Y。
PLUG_TIP_AXIS_LOCAL = (0.0, 1.0, 0.0)

# 插座内腔几何（仿真特权真值）。碰撞入口由
# scripts/asset/43_export_socket_cavity_11mm.py 生成的五个 box 拟合而来。
# 统一内腔坐标系以局部 X/Y 表示入口横向，局部 -Z 表示进入插座；它不同于源 USD 网格轴，
# 环境初始化时只转换一次。
CAVITY_HALF_WIDTH_M = 0.00750000041264754
CAVITY_HALF_HEIGHT_M = 0.006749999802940995
CAVITY_CORNERS_LOCAL = (
    (-CAVITY_HALF_WIDTH_M, +CAVITY_HALF_HEIGHT_M, 0.0),
    (+CAVITY_HALF_WIDTH_M, +CAVITY_HALF_HEIGHT_M, 0.0),
    (+CAVITY_HALF_WIDTH_M, -CAVITY_HALF_HEIGHT_M, 0.0),
    (-CAVITY_HALF_WIDTH_M, -CAVITY_HALF_HEIGHT_M, 0.0),
)
CAVITY_CENTER_LOCAL = (0.0, 0.0, 0.0)
CAVITY_AXIS_LOCAL = (0.0, 0.0, -1.0)
CAVITY_DEPTH_USABLE_M = 0.011
CAVITY_DEPTH_TOTAL_M = 0.013
CAVITY_DEPTH_SUCCESS_TOLERANCE_M = 0.001
CAVITY_DEPTH_TARGET_M = 0.0095
CAVITY_DEPTH_REWARD_SIGMA_M = 0.0015

# RJ45 插头配合平面上的四个解析角点。plug 局部 +Y 是物理 tip/插入轴，故该平面跨局部 X/Z、
# 位于 Y=0。尺寸 11.68 × 8.50 mm 来自 PROJECT_CONTEXT_AND_CONSTRAINTS.md，
# 有意小于完整 plug 刚体的 14.18 × 10.50 mm 碰撞盒。
PLUG_HEAD_HALF_WIDTH_M = 0.00584
PLUG_HEAD_HALF_HEIGHT_M = 0.00425
PLUG_HEAD_CORNERS_LOCAL = (
    (-PLUG_HEAD_HALF_WIDTH_M, 0.0, +PLUG_HEAD_HALF_HEIGHT_M),
    (+PLUG_HEAD_HALF_WIDTH_M, 0.0, +PLUG_HEAD_HALF_HEIGHT_M),
    (+PLUG_HEAD_HALF_WIDTH_M, 0.0, -PLUG_HEAD_HALF_HEIGHT_M),
    (-PLUG_HEAD_HALF_WIDTH_M, 0.0, -PLUG_HEAD_HALF_HEIGHT_M),
)

# 求解出的预插入关节角下，plug 的世界系四元数（wxyz）；来自最终 IK，局部 +Y 映射到世界 -Z。
PLUG_TARGET_QUAT_W = (
    0.7066722501885180,
    -0.7075396823787984,
    -0.0009534598928679,
    0.0010097460268444,
)

ARM_JOINT_NAME_PREFIX = "RM75_6F_EG2_4C2_rj45_plug_RM75_6F_EG2_4C2_rj45_plug_"
ARM_JOINT_NAMES = tuple(f"{ARM_JOINT_NAME_PREFIX}joint_{index}" for index in range(1, 8))
J7_INDEX = 6

ARM_JOINT_LIMITS_DEG = (
    (-178.0, 178.0),
    (-130.0, 130.0),
    (-178.0, 178.0),
    (-135.0, 135.0),
    (-178.0, 178.0),
    (-128.0, 128.0),
    (-360.0, 360.0),
)
ARM_JOINT_LIMITS_RAD = tuple((math.radians(lo), math.radians(hi)) for lo, hi in ARM_JOINT_LIMITS_DEG)

NULL_SPACE_CENTER = (0.0, 0.9, 0.0, -1.4, 0.0, 0.6, 0.0)
REALMAN_REFERENCE_START_RAD = (
    -0.0005410520681182421,
    0.5962742856513428,
    0.0006108652381980154,
    0.6912725568373941,
    -0.0003665191429188092,
    1.981280313571443,
    -0.0038222710618675817,
)
REALMAN_REFERENCE_END_RAD = (
    -0.008883725892651137,
    0.6676582520579107,
    -0.0008726646259971648,
    1.2358676433371847,
    -0.04124213022462601,
    1.2371766402761806,
    -0.07635815477475191,
)
# 使 plug tip 沿世界 +Z 位于插座入口上方 10 mm 的预插入位姿。由
# scripts/44_offline_ik_pre_insert.py 于 2026-07-17 求得：位置误差 0.0101 mm、
# 轴误差 0.0704°、仿真 FK 差异 0.000044 mm。
PRE_INSERT_POSE_RAD = (
    -0.0049358618268037,
    0.5816719015220320,
    -0.0014226011563194,
    1.4264177717682467,
    0.0007936670323298,
    1.1322762953578391,
    -0.0092370663031579,
)

ACTOR_OBS_DIM = 40
CRITIC_OBS_DIM = 65
DEFAULT_NUM_KEYPOINTS = 4
