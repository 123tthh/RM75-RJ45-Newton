# RJ45：高精度 SDF 插入验收（6 组）

日期：2026-07-27  
状态：**初筛 6/6 已完成；后续碰撞实验固定为 SDF，不再运行三角网格对照。随后只保留 1.15×/1.20×受限两组长回合，其中 1.20×已通过 8 mm 锁定。**

## 固定的碰撞与任务语义

- socket 使用 Newton SDF 碰撞，`sdf_max_resolution=256`，窄带内/外各 4 mm、padding 2 mm。
- 仅缩放 socket 的水平截面：`(s, 1.0, s)`；深度和高度不缩放。
- plug 必须先在 mouth 的 XY 安全窗内（`|Δx|, |Δy| <= 1 mm`）且姿态误差低于 0.04 rad、连续 10 步成立，随后才允许沿插入轴推进。
- 接近阶段最大轴向步长 0.30 mm/step；到 mouth 1 mm 内降为 0.05 mm/step。
- 接触治理：8 N 起停止推进，15 N 起退让 0.20 mm、连续 6 步，再重新完成 XY/姿态对准。
- 6 mm 只作检查点；8 mm 且速度 <0.01 m/s、腕力 <30 N、腕力矩 <3 N·m 连续 10 步才算锁定成功。

## 结果

“最大深度”来自逐步 trace；“实际下降”分别为 mount/plug 的世界 Z 最大下降量。所有运行均为 timeout，未发生穿底、超力、超力矩或非有限状态。

| 水平尺度 | 横向/姿态输出 | 最大深度 (mm) | 6 mm 检查点 | mount 下降 (mm) | plug 下降 (mm) | 最大横向误差 (mm) | 最大姿态误差 (rad) | 最大 raw 接触力 (N) | 成功 |
|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| 1.15× | 受限（0.3 mm / 1 mrad） | **3.201** | 否 | 13.218 | 13.249 | 1.794 | 0.074 | 0.240 | 否 |
| 1.15× | 未受限（2 mm / 4 mrad） | -5.541 | 否 | 3.959 | 4.508 | 3.950 | 0.048 | 0.000 | 否 |
| 1.20× | 受限（0.3 mm / 1 mrad） | 2.814 | 否 | 12.830 | 12.863 | 1.873 | 0.073 | 0.140 | 否 |
| 1.20× | 未受限（2 mm / 4 mrad） | -5.058 | 否 | 4.442 | 4.990 | 4.087 | 0.051 | 0.000 | 否 |
| 1.25× | 受限（0.3 mm / 1 mrad） | 2.905 | 否 | 12.305 | 12.843 | 1.890 | 0.068 | 0.000 | 否 |
| 1.25× | 未受限（2 mm / 4 mrad） | -4.903 | 否 | 6.047 | 6.589 | 4.030 | 0.059 | 0.000 | 否 |

对应原始 JSON：

- `logs/sdf256_two_stage_1.15_limited_600_20260727.json`
- `logs/sdf256_two_stage_1.15_unlimited_600_20260727.json`
- `logs/sdf256_two_stage_1.20_limited_600_20260727.json`
- `logs/sdf256_two_stage_1.20_unlimited_600_20260727.json`
- `logs/sdf256_two_stage_1.25_limited_600_20260727.json`
- `logs/sdf256_two_stage_1.25_unlimited_600_20260727.json`

## 判断

- 横向/姿态**受限是必要条件**：未受限组尚未到 mouth 接触区，最大横向偏差约 4 mm。
- 受限组的 mount 与 plug 均真实下降约 12–13 mm，且每步 IK 改变量最大仅约 0.002 rad；所以当前失败并非“命令没有传到机械臂”或 IK 奇异。
- 在三个组的最大深度当步，XY 误差仅 0.276 / 0.413 / 0.652 mm、姿态误差仅 0.0017 / 0.0027 / 0.0033 rad，raw 接触力均为 0 N；最大深度前最后 100 步仍分别增加 1.039 / 0.830 / 0.647 mm。换言之，**没有证据显示 3 mm 处被 SDF 几何或 D6 顶住**；600-step 预算仅不足以从初始 −10 mm 继续走到 8 mm。
- 因而初筛的 600-step 预算不足以给出 6 mm 或 8 mm 基线；需要使用下述长回合完成物理可解性验收。

## 长回合：分档 XY/姿态对准（仅 SDF 受限 1.15×、1.20×）

在初筛后，teacher 的远端/中段对准速度改为：距 mouth 大于 5 mm 时 1.5 mm/5 mrad；距 mouth 1–5 mm 时 0.5 mm/2 mrad；最后 1 mm 和内腔中仍为 0.3 mm/1 mrad。XY 安全窗 hold 从 10 步降为 5 步。其余插入、力阈值和 SDF256 条件不变；每组为一个 2400-step（约 40 秒）单回合，串行运行。

| SDF 水平尺度 | 6 mm | 最大深度 | 结果 | 终止/保持 |
|---:|---|---:|---|---|
| 1.15× | 第 2025 步；速度 0.81 mm/s、腕力 0 N | 6.397 mm | 未达 8 mm | timeout；无超限 |
| **1.20×** | 第 1248 步；速度 0.52 mm/s、腕力 0 N | **8.129 mm** | **成功锁定** | 138 个连续 success 判定；无超力、超力矩、穿底或非有限状态 |

结果文件：

- `logs/sdf256_limited_1p15_alignment_schedule_2400_20260727.json`
- `logs/sdf256_limited_1p20_alignment_schedule_2400_20260727.json`

结论：1.20×/SDF256/横向受限是当前唯一通过 8 mm 并保持的深度/保持基线；1.15×仍只适合作为 6 mm 接近检查点。1.20×成功段的 raw/wrist 力为 0 N，故它验证的是具有足够装配间隙时的几何可达性与保持语义，尚不是带唇口接触载荷的力控插入验收。后续不再扩展三角网格、不受限动作或 1.25×尺度的实验。

## 11 mm 目标深度/触底探针（3000 steps）

为避免 8 mm 成功保持提前冻结动作，smoke 脚本新增了**仅当前 Python 进程**有效的 `--teacher-target-depth-m 0.011`：同步覆盖 teacher 目标和 TaskCore 成功深度；训练常量与 PPO 配置没有修改。插入阶段的 through-bottom 安全阈值仍是 `CAVITY_DEPTH_TOTAL_M = 11.2319 mm`。

| SDF 水平尺度 | 目标深度 | 最大深度 | 距 through-bottom | 最大 raw 力 | through_bottom | 结果 |
|---:|---:|---:|---:|---:|---|---|
| 1.15× | 11.000 mm | 9.164 mm | 2.068 mm | 0.56 N | 否 | timeout |
| 1.20× | 11.000 mm | 9.166 mm | 2.066 mm | 0.44 N | 否 | timeout |

结果文件：

- `logs/sdf256_limited_1p15_target11mm_3000_20260727.json`
- `logs/sdf256_limited_1p20_target11mm_3000_20260727.json`

两组都没有触底，也未出现超力、超力矩或穿底终止。二者均在约 9.16 mm 停止，接近配置的 canonical target `CAVITY_DEPTH_TARGET_M = 9.035 mm`，但当时 raw 接触载荷接近零；因此这不能解释为 SDF 物理腔底，而应优先检查深插入时 teacher 的 XY-hold/轴向 armed 状态为何停止推进。

## 1.15×：命令—实际深度差隐式接触探针（不涉及 PPO）

参考官方示例的 gizmo 软弹簧，将 scripted teacher 增加为可选的命令深度累积：仅在 XY/姿态 gate 已打开后，mouth 相对的命令深度向任务 target 累积；其与实际 insertion depth 的差作为隐式受阻信号。超过硬退让力阈值时既有状态机清除累积并退让。此机制只存在于 `scripts/08_smoke_rl_env.py`，不修改 PPO、奖励、D6 或 latch 配置。

1.15×、SDF256、3000 steps、11 mm target 的结果：

| 指标 | 实测值 |
|---|---:|
| 命令目标深度 | 11.000 mm |
| 实际最大深度 | 9.165 mm |
| 最大命令—实际深度差 | 2.818 mm |
| D6 相对 Z 改变量（相对初始） | 约 0.52 mm |
| 最大 raw/wrist 力 | 0.650 N |
| 最大 latch 角 | 0.1209 rad |
| through_bottom / 超力 / 超力矩 | 否 / 否 / 否 |

结果文件：`logs/sdf256_limited_1p15_implicit_force_target11mm_3000_20260727.json`。

结论：**命令积累逻辑工作，但没有把 D6 的位移差转换为预期的数十牛顿接触载荷。** 因此不能按“`1e5 N/m × 0.5 mm = 50 N`”的线性弹簧假设继续增压，也不能据此判定 latch 刚度错误；下一项应单独核实 VBD 中 D6 target/limit 的反力语义或从官方 VBD contact-force API 对 latch 接触对做直接测量。

## 查看推荐的 SDF 1.20×受限成功组

```bash
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl
/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python scripts/08_smoke_rl_env.py \
  --stage insertion --teacher --steps 2400 --num-envs 1 --visualizer newton \
  --socket-sdf-collision --socket-horizontal-scale 1.20 --root-raw-feedback \
  --teacher-max-insertion-step-m 0.0003 \
  --teacher-max-lateral-step-m 0.0003 \
  --teacher-max-rotation-step-rad 0.001 \
  --teacher-far-xy-step-m 0.0015 --teacher-far-rotation-step-rad 0.005 \
  --teacher-mid-xy-step-m 0.0005 --teacher-mid-rotation-step-rad 0.002 \
  --teacher-xy-cavity-half-extent-m 0.001 --teacher-xy-hold-steps 5 \
  --teacher-contact-approach-depth-m -0.001 \
  --teacher-contact-max-insertion-step-m 0.00005 \
  --teacher-force-soft-n 8 --teacher-force-retreat-n 15 \
  --teacher-force-retreat-step-m 0.0002 --teacher-force-retreat-steps 6 \
  --hold-after-success --trace-teacher-state
```

```python
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl

/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python scripts/08_smoke_rl_env.py \
    --stage insertion \
    --teacher \
    --steps 2400 \
    --num-envs 1 \
    --visualizer newton \
    --socket-sdf-collision \
    --socket-horizontal-scale 1.02 \
    --root-raw-feedback \
    --reset-anchors-path assets/runtime/rl/reset_anchors_sdf111_arm_side_1mm.json \
    --teacher-cavity-bias-toward-robot-m 0.001 \
    --teacher-max-insertion-step-m 0.0003 \
    --teacher-max-lateral-step-m 0.0003 \
    --teacher-max-rotation-step-rad 0.001 \
    --teacher-far-xy-step-m 0.0015 \
    --teacher-far-rotation-step-rad 0.005 \
    --teacher-mid-xy-step-m 0.0005 \
    --teacher-mid-rotation-step-rad 0.002 \
    --teacher-xy-cavity-half-extent-m 0.001 \
    --teacher-xy-hold-steps 5 \
    --teacher-contact-approach-depth-m -0.001 \
    --teacher-contact-max-insertion-step-m 0.00005 \
    --teacher-force-soft-n 8 \
    --teacher-force-retreat-n 15 \
    --teacher-force-retreat-step-m 0.0002 \
    --teacher-force-retreat-steps 6 \
    --hold-after-success \
    --trace-teacher-state \
    --report-file logs/sdf111_arm_side_anchor_1mm_viewer.json
```

```
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl

/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python scripts/08_smoke_rl_env.py \
    --stage insertion \
    --teacher \
    --steps 420 \
    --num-envs 1 \
    --visualizer newton \
    --root-raw-feedback \
    --socket-sdf-collision \
    --socket-horizontal-scale 1.15 \
    --latch-model flex3_beam \
    --teacher-target-depth-m 0.0105 \
    --teacher-accumulate-axial-command \
    --teacher-max-insertion-step-m 0.0003 \
    --teacher-max-lateral-step-m 0.0003 \
    --teacher-max-rotation-step-rad 0.001 \
    --teacher-xy-cavity-half-extent-m 0.001 \
    --teacher-xy-hold-steps 4 \
    --teacher-contact-approach-depth-m -0.001 \
    --teacher-contact-max-insertion-step-m 0.00005 \
    --report-file logs/sdf115_flex3_latch_viewer.json
```

