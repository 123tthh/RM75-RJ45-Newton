# 当前 RJ45 插入 RL 奖励函数说明（2026-07-24）

本文档记录当前仓库中正在训练的 RJ45 插入任务奖励函数、成功判据、终止条件和关键日志指标。

当前训练运行目录：

`logs/rsl_rl/phase_a_overshoot_fixed_fresh/2026-07-23_15-55-49_fresh_seed42_3000`

当前核心代码位置：

- 奖励函数：`source/rj45_newton/tasks/rj45_insert/rj45_insert_rewards.py`
- 环境奖励调用：`source/rj45_newton/tasks/rj45_insert/rj45_insert_env.py`
- 成功/穿底判据：`source/rj45_newton/tasks/rj45_insert/rj45_insert_success.py`
- 环境配置：`source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py`
- 几何常量：`source/rj45_newton/tasks/rj45_insert/constants.py`

## 1. 奖励总公式

当前每步奖励为：

```text
total =
    r_kp
  + r_axis
  + r_depth
  + r_latch
  + r_success
  - p_action
  - p_force
  - p_boundary
  - p_overshoot
```

其中正向奖励只在满足入口 XY 内腔门控、且没有超过内腔总深度时生效：

```text
positive_reward_gate =
    in_bounds_xy
    and insertion_depth < CAVITY_DEPTH_TOTAL_M
```

也就是说，plug 如果已经横向偏出 socket 内腔入口，或者已经穿过内腔底面，则不会继续获得 keypoint、轴对齐、深度、success 等正向奖励，只会受到动作、力、边界、过插入等惩罚。

## 2. 奖励权重

当前 `RewardWeights`：

```text
keypoint     = 0.5
alignment    = 0.5
depth        = 4.0
latch        = 0.0
success      = 10.0
action_l2    = 0.01
force_excess = 0.02
boundary     = 50.0
overshoot    = 4.0
```

## 3. 各奖励项定义

### r_kp

四角 keypoint 距离奖励：

```text
r_kp = 0.5 * exp(-5.0 * keypoint_distance) * positive_reward_gate
```

含义：plug 配合面四角越接近 socket 内腔入口对应四角，奖励越高。

### r_axis

插入轴对齐奖励：

```text
r_axis = 0.5 * exp(-axis_error_deg / 15.0) * positive_reward_gate
```

含义：plug tip-axis 与 socket 插入轴越对齐，奖励越高。当前工程统一为 plug local `+Y` 对应 world `-Z` 插入方向。

### r_depth

插入深度奖励：

```text
normalized_depth = clamp(insertion_depth, min=0) / CAVITY_DEPTH_USABLE_M
normalized_depth = clamp(normalized_depth, max=1.2)
align_factor = exp(-axis_error_deg / 15.0)

r_depth = 4.0 * normalized_depth * align_factor * positive_reward_gate
```

含义：进入 socket 越深奖励越高，但必须保持轴对齐，并且不能离开 XY 内腔门控或穿底。

### r_latch

当前未启用：

```text
r_latch = 0.0
```

### r_success

严格成功奖励：

```text
r_success = 10.0 * strict_success * positive_reward_gate
```

注意：这里使用的是严格 success，不是 through_bottom。

## 4. 惩罚项定义

### p_action

动作二范数惩罚：

```text
p_action = 0.01 * sum(action^2)
```

含义：抑制过大动作。

### p_force

超力惩罚：

```text
p_force = 0.02 * relu(force_norm - force_limit_n)^2
```

当前 `force_limit_n = 30.0 N`。只有超过 30 N 后才开始惩罚。

### p_boundary

入口 XY 边界惩罚：

```text
offset_from_bounds =
    max(abs(lateral_x) - half_width,
        abs(lateral_y) - half_height)

if offset_from_bounds > 0 and insertion_depth > -0.005:
    p_boundary = 50.0 * offset_from_bounds
else:
    p_boundary = 0
```

含义：plug 接近入口或进入入口附近后，如果 XY 投影离开内腔矩形，则惩罚。

### p_overshoot

过插入惩罚：

```text
overshoot_margin = CAVITY_DEPTH_TOTAL_M - CAVITY_DEPTH_USABLE_M
normalized_overshoot =
    relu(insertion_depth - CAVITY_DEPTH_USABLE_M) / overshoot_margin

p_overshoot = 4.0 * normalized_overshoot
```

当前几何常量：

```text
CAVITY_DEPTH_USABLE_M = 0.02238461494445798 m
CAVITY_DEPTH_TOTAL_M  = 0.022961538461538456 m
overshoot_margin      = 0.000576923517080476 m
```

因此从约 `22.385 mm` 开始进入过插入惩罚区，到约 `22.962 mm` 触发 through_bottom 终止。

## 5. 成功判据

严格 success 在 `update_success_counter()` 中计算，必须同时满足：

```text
insertion_depth > 0.018 m
insertion_depth < CAVITY_DEPTH_TOTAL_M
lateral_error < 0.002 m
in_bounds_xy == true
axis_error < 0.05 rad
ee_speed < 0.01 m/s
连续保持 hold_steps = 10
```

其中：

```text
success_depth_m    = 0.018
success_lateral_m  = 0.002
align_threshold    = 0.05 rad，约 2.86 deg
velocity_tolerance = 0.01 m/s
hold_steps         = 10
```

这意味着当前 `success_rate` 是严格 seated 成功率，不包含视觉上“插得很深但穿底”的情况。

## 6. 终止条件

当前 episode 终止条件：

```text
done =
    strict_success
    or over_force
    or through_bottom
    or boundary_escape
```

timeout 单独作为超时截断：

```text
timeout = episode_length_buf >= max_episode_length - 1
```

终止原因记录采用互斥优先级：

```text
success > over_force > through_bottom > boundary_escape > timeout
```

因此：

- `Termination/success`：严格成功终止比例
- `Termination/through_bottom`：未成功但穿过内腔底面的比例，可作为假性成功率/过插入率
- `Termination/boundary_escape`：未成功、未穿底，但 XY 离开入口边界的比例
- `Termination/timeout`：未触发以上终止条件，episode 到时结束

## 7. through_bottom 与假性成功率

`through_bottom` 的定义：

```text
insertion_depth >= CAVITY_DEPTH_TOTAL_M
```

它可以作为 `pseudo_success_rate` 使用，含义是：

```text
策略已经把 plug 插得足够深，视觉上可能像进入了 socket，
但没有在合法深度窗口内停住，因此严格判定为失败。
```

建议报告中分开记录：

```text
strict_success_rate = Metrics/success_rate
pseudo_success_rate = Termination/through_bottom
escape_rate         = Termination/boundary_escape
```

不要把 `through_bottom` 并入 `success_rate`，否则会重新引入“穿底假成功”的问题。

## 8. 当前训练最新指标快照

读取时间：2026-07-24，当前 TensorBoard 最新 step 为 `2620`。

```text
Train/mean_reward                 = 667.3494
Train/mean_episode_length         = 259.7300

Metrics/success_rate              = 0.0000
Termination/success               = 0.0000
Termination/through_bottom        = 0.15625
Termination/boundary_escape       = 0.81250
Termination/timeout               = 0.03125
Termination/over_force            = 0.0000

Metrics/mean_insertion_depth      = 15.0678 mm
Metrics/p95_insertion_depth       = 21.1164 mm
Metrics/frac_envs_depth_overshoot = 0.00537

RewardTerms/r_kp                  = 0.4744
RewardTerms/r_axis                = 0.3450
RewardTerms/r_depth               = 1.8135
RewardTerms/r_success             = 0.0000
RewardTerms/p_action              = 0.0583
RewardTerms/p_force               = 0.0000
RewardTerms/p_boundary            = 0.0036
RewardTerms/p_overshoot           = 0.0137
```

解释：

- 当前严格成功率仍为 `0`。
- `through_bottom = 15.625%` 可视为假性成功率/过插入率。
- 主要失败仍是 `boundary_escape = 81.25%`，说明策略常在插入过程中横向离开入口矩形。
- 平均插入深度约 `15.07 mm`，p95 深度约 `21.12 mm`，说明策略已经明显学会向下插入，但还没有稳定地在合法窗口内停住。

## 9. 当前奖励函数的工程含义

当前奖励设计的核心目标是：

1. 通过 `r_depth` 推动 plug 进入 socket。
2. 通过 `r_axis` 和 `r_kp` 约束姿态与入口几何。
3. 通过 `positive_reward_gate` 阻止偏出入口后继续吃到正向奖励。
4. 通过 `p_overshoot` 和 `through_bottom` 阻止穿底假成功。
5. 通过严格 `success_rate` 保证最终成功不是“插深即可”，而是合法 seated 状态。

当前训练现象说明：

```text
策略已经学会下插，但还没有学会：
1. 保持在 socket XY 内腔边界内；
2. 在 18 mm 到 22.96 mm 的合法深度窗口内减速停住；
3. 连续保持 10 个 step 以触发严格 success。
```

如果后续要加“18 mm 到达门控”，建议新增单独指标，例如：

```text
Metrics/depth_gate_rate
Termination/depth_gate
```

并保持 `Metrics/success_rate` 仍代表严格 seated 成功率。

codex resume 019f6f10-f663-7a62-b8ba-35845486d7a1
