# 新对话背景资料：RJ45 Newton 插入强化学习工程当前状态

本文件用于开启新对话时快速恢复上下文。项目路径：

```text
/home/gtk/rj45_newton_insertion
```

运行环境：

```text
Isaac Sim 6.0.1
Isaac Lab 3.0.0
Newton physics backend
Python env: /home/gtk/miniconda3/envs/newton312
GPU: RTX 5090, CUDA 13.0 driver stack
```

进入运行环境的标准前缀：

```bash
cd /home/gtk/tianji_netwon_ws/external/IsaacLab
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
cd /home/gtk/rj45_newton_insertion
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}
```

## 1. 项目目标

构建 RJ45 插头插入 socket 的强化学习工程。当前阶段是 Phase A/TA.4 系列验证：

- 资产：RM75-6F + EG2_4C2 夹爪 + RJ45 plug，plug 固定到 gripper；
- 夹爪 6 个 DoF 存在，但当前 Phase A 不参与学习；
- 控制目标为机械臂 7 关节；
- 动作空间为 plug/tool 的 6D 小位移命令；
- 控制方式为 Newton 下显式 effort control：

```text
effort = tau_grav + kp * (q_target - q) - kd * qd
```

## 2. 重要资产路径

场景：

```text
assets/scenes/2.usd
```

单独机器人：

```text
assets/RM75_FIXED_GRIPPER/RM75_FIXED_GRIPPER.usd
assets/RM75_FIXED_GRIPPER/EG2_4C2_rigid_RM75_6F_EG2_4C2_rj45_plug_rj45_plug.urdf
```

当前场景中曾调整过的贴合关系：

```text
/World/RM75 底面贴 /World/EastRural_Table 上表面
/World/Cube 下表面贴 /World/EastRural_Table 上表面
/World/socket 底面贴 /World/Cube 上表面
```

机器人姿态当前配置：

```python
robot_world_rotation_deg = (90.0, 180.0, 0.0)
```

该姿态来自前期桌面贴合和站立方向调试，不要随意改回。

## 3. 关键代码位置

环境：

```text
source/rj45_newton/tasks/rj45_insert/rj45_insert_env.py
source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py
```

机器人配置：

```text
source/rj45_newton/robots/rm75_6f.py
```

四元数 helper：

```text
source/rj45_newton/utils/quaternion.py
```

训练脚本：

```text
scripts/11_train_rsl_rl.py
```

主要 probe：

```text
scripts/04_smoke_test_env.py
scripts/06_ee_delta_check_lab.py
scripts/07_zero_action_hold.py
scripts/09_mixed_6d_action_probe.py
scripts/09b_rotation_gain_probe.py
```

## 4. 当前控制链

动作路径：

```text
6D action
  -> clamp [-1, 1]
  -> EMA
  -> dpos = action[:3] * action_position_scale
  -> drot = action[3:6] * action_rotation_scale
  -> hierarchical IK
  -> q_target
  -> gravity + explicit PD effort
  -> set_joint_effort_target_index(...)
```

当前动作尺度：

```python
action_position_scale = 0.002
action_rotation_scale = 0.004
action_ema = 0.3
```

当前 IK 逻辑：

```python
dq_pos = damped_pinv(Jv) @ dpos
N_pos = I - damped_pinv(Jv) @ Jv
drot_residual = drot - Jw @ dq_pos
dq_rot = N_pos @ damped_pinv(Jw @ N_pos) @ drot_residual
dq_raw = dq_pos + dq_rot
dq = whole_vector_scaled(dq_raw, max_joint_step=3deg)
```

重点：

- 不能恢复逐关节 elementwise clamp；
- 逐关节 clamp 会破坏零空间方向；
- 当前为了避开 Newton/CUDA Jacobian 小矩阵求解问题，IK 内部小矩阵 solve 会在 CUDA 输入时搬到 CPU，求完再搬回 CUDA。

## 5. 四元数约定

Newton articulation body quaternion：

```text
xyzw
```

项目内部姿态工具：

```text
wxyz
```

统一转换函数：

```python
from rj45_newton.utils.quaternion import quat_xyzw_to_wxyz
```

不要在新脚本里重复写：

```python
torch.cat((quat[..., 3:4], quat[..., 0:3]), dim=-1)
```

应统一调用 helper。

## 6. 最近已完成的 TA.4e 验收

### 6.1 Zero action hold

报告：

```text
logs/zero_action_hold_report.md
```

结果：

```text
ZERO_ACTION_DRIVE_STABLE = True
final_plug_drift_mm = 0.000000
tail_max_abs_qd_rad_s = 0.000005381
```

### 6.2 G1 EE delta

报告：

```text
logs/ee_delta_lab_report.md
```

结果：

```text
PHYSICS_ACTION_MAP_OK = True
G1: PASS
```

### 6.3 Mixed 6D action

报告：

```text
logs/mixed_6d_action_report.md
logs/mixed_6d_action_log.csv
```

结果：

```text
MIXED_6D_ACTION_MAP_OK = True
```

### 6.4 Rotation gain calibration

报告：

```text
logs/rotation_gain_probe_report.md
logs/rotation_gain_probe_log.csv
```

结果：

```text
ROTATION_GAIN_CALIBRATION_OK = True
```

注意：

- 该 probe 只报告实测 gain；
- 没有自动修改 `action_rotation_scale`；
- X/Y/Z 都是正 gain，但 gain 不是 1。

### 6.5 Smoke test

通过命令：

```bash
python scripts/04_smoke_test_env.py --device cuda:0 --num_envs 4 --steps 1000
```

结果：

```text
no NaN
no Inf
```

### 6.6 Pytest

结果：

```text
13 passed, 1 warning
```

### 6.7 短训练

训练使用 fixture override：

```bash
python scripts/11_train_rsl_rl.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --num_envs 16 \
  --max_iterations 20 \
  --headless \
  "env.fixture_prim_paths=['/World/socket','/World/Cube']"
```

结果：

```text
20/20 iterations completed
finite reward
finite loss
checkpoint generated
```

checkpoint：

```text
logs/rsl_rl/rj45_newton_insert/2026-07-13_16-26-14/model_19.pt
```

## 7. 已知问题和不要误判的点

### 7.1 Table fixture payload 状态

完整 fixture 包含：

```python
fixture_prim_paths = ("/World/socket", "/World/Cube", "/World/EastRural_Table")
```

旧状态：`/World/EastRural_Table` 曾引用远程 ArchVis payload，训练时需要跳过 table：

```text
"env.fixture_prim_paths=['/World/socket','/World/Cube']"
```

当前状态：该问题已修复。`/World/EastRural_Table` 已本地化为：

```text
assets/scenes/EastRural_Table_local.usda
```

`assets/scenes/2.usd` 中 `/World/socket` 和 `/World/EastRural_Table` 的 payload
均指向绝对本地项目路径。默认完整 fixture 可用于 smoke 和短训练，不再需要跳过 table。

### 7.2 Gripper DoF 未参与控制是预期

资产总 DoF：

```text
arm joint_1~joint_7 = 7
gripper EG2_4C2_Joint1~6 = 6
total = 13
```

当前 actuator 只控制 arm 7 关节。Phase A 中 plug 固定，夹爪不参与学习，这是预期，不要为了消除 actuator 数量警告而强行加 gripper actuator。

### 7.3 不要轻易改 PD/effort/gravity

之前问题已经定位并修复：

- 双重 PD 不能同时存在；
- 当前是显式 effort control；
- 重力补偿已用 Newton/IsaacLab 的真实 COM Jacobian 和 mass；
- zero-action 已经稳定。

除非新的实验明确证明问题来自出力链，否则不要先改：

- gravity compensation
- explicit PD gains
- effort limits

### 7.4 Mixed `+Y +pitch` margin 较窄

`09_mixed_6d_action_probe.py` 中 `+Y +pitch` 通过但最接近阈值：

```text
translation cos = 0.971
rotation cos = 0.802
```

当前通过配置包含：

```python
ik_mixed_rotation_priority = (1.0, 0.4, 1.0)
```

如果后续继续提高 mixed 6D 质量，优先分析 ready pose 和 Jacobian conditioning，不要直接加大 effort 或 PD。

## 8. 常用命令

### 8.1 Zero action

```bash
python scripts/07_zero_action_hold.py \
  --device cuda:0 \
  --warmup_steps 40 \
  --hold_steps 200
```

### 8.2 G1

```bash
python scripts/06_ee_delta_check_lab.py \
  --device cuda:0 \
  --hold_steps 40 \
  --settle_steps 40
```

### 8.3 Mixed 6D

```bash
python scripts/09_mixed_6d_action_probe.py --device cuda:0
```

### 8.4 Rotation gain

```bash
python scripts/09b_rotation_gain_probe.py --device cuda:0
```

### 8.5 Smoke GUI

```bash
python scripts/04_smoke_test_env.py \
  --device cuda:0 \
  --num_envs 4 \
  --steps 1000
```

如果需要 GUI，确认脚本没有传 `--headless`，并且 Isaac AppLauncher 没有被外部环境强制 headless。

### 8.6 短训练

```bash
python scripts/11_train_rsl_rl.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --num_envs 16 \
  --max_iterations 20 \
  --headless \
  "env.fixture_prim_paths=['/World/socket','/World/Cube']"
```

## 9. 新对话建议开场

如果新对话继续训练，可以直接说明：

```text
当前 TA.4e 已通过：zero-action、G1、mixed 6D、rotation gain、4-env smoke、pytest、16-env 20-iter RSL-RL。控制链为显式 gravity+PD effort，IK 为 mixed residual hierarchical IK，Newton quaternion 已集中 xyzw->wxyz。`/World/EastRural_Table` 已本地化，默认完整 fixture 可训练。下一步要做长训练/真实 keypoint reward/优化 IK 性能。
```

建议下一任务三选一：

1. 长训练并分析 reward/success 曲线；
2. 接入真实 socket orientation 和 plug/socket keypoint reward；
3. 优化 CPU IK workaround 为稳定 CUDA batch 路径。
