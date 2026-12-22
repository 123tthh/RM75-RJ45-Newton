# 11mm Socket RL 参数说明（Reward / PPO / Asymmetric AC）

本文档记录当前 11mm socket 版本的奖励整形、PPO 超参数、非对称 Actor-Critic 观测设计，以及当前训练参数落盘文件地址。

## 1. 当前训练参数文件地址

刚完成的 1-iteration smoke run 参数文件：

- Agent/PPO 参数：`logs/rsl_rl/phase_a_11mm_socket_smoke/2026-07-24_10-07-27_smoke_seed42_1/params/agent.yaml`
- Env/任务参数：`logs/rsl_rl/phase_a_11mm_socket_smoke/2026-07-24_10-07-27_smoke_seed42_1/params/env.yaml`
- TensorBoard event：`logs/rsl_rl/phase_a_11mm_socket_smoke/2026-07-24_10-07-27_smoke_seed42_1/events.out.tfevents.1784858854.I-PC-088730.2471727.0`
- Smoke checkpoint：`logs/rsl_rl/phase_a_11mm_socket_smoke/2026-07-24_10-07-27_smoke_seed42_1/model_0.pt`

源码配置入口：

- PPO 配置：`source/rj45_newton/tasks/rj45_insert/agents/rsl_rl_ppo_cfg.py`
- 环境配置：`source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py`
- 奖励函数：`source/rj45_newton/tasks/rj45_insert/rj45_insert_rewards.py`
- 成功/终止：`source/rj45_newton/tasks/rj45_insert/rj45_insert_success.py`
- Actor/Critic 观测：`source/rj45_newton/tasks/rj45_insert/rj45_insert_observations.py`
- 几何常量：`source/rj45_newton/tasks/rj45_insert/constants.py`

当前 11mm 资产/场景：

- 11mm socket 资产：`assets/socket/rj51_socket_usda/rj51_socket_cavity_11mm/rj51_socket_cavity_11mm.usda`
- 11mm 训练场景副本：`assets/scenes/5_socket_11mm.usd`
- 资产生成脚本：`scripts/asset/43_export_socket_cavity_11mm.py`
- 几何验证脚本：`scripts/49_validate_new_socket_depth.py`

## 2. 11mm 几何常量

当前深度常量：

```text
CAVITY_DEPTH_USABLE_M        = 0.011
CAVITY_DEPTH_TOTAL_M         = 0.013
CAVITY_DEPTH_TARGET_M        = 0.0095
CAVITY_DEPTH_REWARD_SIGMA_M  = 0.0015
success_depth_m              = 0.008
```

含义：

- `0.011 m`：物理 socket backstop 深度，11mm。
- `0.013 m`：through_bottom 安全网阈值，超过物理 backstop 2mm 才触发。
- `0.0095 m`：奖励峰值深度，训练目标 mated depth。
- `0.0015 m`：bell-shaped 深度奖励宽度。
- `0.008 m`：严格 success 最小深度。

入口横截面保持不变：

```text
width  = 15.0 mm
height = 13.5 mm
```

## 3. Reward 整形

总奖励：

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

正向奖励门控：

```text
positive_reward_gate =
    in_bounds_xy
    and insertion_depth < CAVITY_DEPTH_TOTAL_M
```

也就是 plug 不在入口 XY 内腔区域，或超过 13mm 安全网深度时，不再给任何正向塑形奖励。

权重：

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

主要分量（当前修订）：

```text
r_kp = 0.5 * exp(-5.0 * keypoint_distance) * gate

r_axis = 0.5 * exp(-axis_error_deg / 15.0) * gate

depth_progress = clamp(insertion_depth / 0.0095, 0, 1)
depth_bell = exp(-((insertion_depth - 0.0095)^2) / (0.0015^2))
depth_score = depth_progress if insertion_depth <= 0.0095 else depth_bell
align_factor = exp(-axis_error_deg / 15.0)
r_depth = 4.0 * depth_score * align_factor * gate

r_success = 10.0 * strict_success * gate

p_action = 0.01 * sum(action^2)

p_force = 0.02 * relu(force_norm - 30.0)^2

p_boundary = 50.0 * offset_from_inner_xy_bounds

p_overshoot = 4.0 * relu(insertion_depth - 0.011) / (0.013 - 0.011)
```

手算深度激励结构，假设对齐且 gate=1：

| Depth | depth_score | r_depth |
|---:|---:|---:|
| 0 mm | 0 | 0 |
| 5 mm | 0.5263 | 2.1053 |
| 8 mm | 0.8421 | 3.3684 |
| 9.5 mm | 1.0 | 4.0 |
| 11 mm | 0.3679 | 1.4715 |
| 13 mm | gate off / through_bottom | 0 positive reward |

首个 300 轮实验中，纯窄 Gaussian 使平均插入深度从 `0.278 mm` 退化到
`0.0017 mm`。因此入口至 9.5 mm 改为归一化线性增益，目标之后保留 Gaussian
衰减。9.5 mm 仍是唯一峰值，11 mm 后挡板不受鼓励。

所有奖励权重及形状参数现集中在 `Rj45InsertEnvCfg`，并写入每次运行的
`params/env.yaml`：

```text
reward_keypoint_weight          = 0.5
reward_alignment_weight         = 0.5
reward_depth_weight             = 4.0
reward_latch_weight             = 0.0
reward_success_weight           = 10.0
reward_action_l2_weight         = 0.01
reward_force_excess_weight      = 0.02
reward_boundary_weight          = 50.0
reward_overshoot_weight         = 4.0
reward_keypoint_decay_per_m     = 5.0
reward_axis_decay_deg           = 15.0
reward_depth_target_m           = 0.0095
reward_depth_normalization_m    = 0.0095
reward_depth_sigma_m            = 0.0015
```

这些字段可由训练命令覆盖；几何 success gate 不随奖励参数变化。

## 4. Strict Success 与 Termination

严格 success 条件：

```text
insertion_depth > 0.008
insertion_depth < 0.011
lateral_error < 0.002
plug mating-face four corners inside live-USD inner rectangle
axis_error < 0.05 rad
ee_speed < 0.01 m/s
hold_steps = 10
```

终止优先级：

```text
success > over_force > through_bottom > boundary_escape > timeout
```

终止条件：

```text
over_force = contact_force_norm > 60 N
through_bottom = insertion_depth >= 0.013
boundary_escape = not in_bounds_xy and insertion_depth > 0.005
timeout = episode_length_s = 8.0 s
```

## 5. PPO 超参数

当前使用 RSL-RL PPO。

源码默认配置：

```text
num_steps_per_env = 128
max_iterations = 3000
save_interval = 50
```

当前 smoke run 命令行覆盖：

```text
max_iterations = 1
num_envs = 8
seed = 42
device = cuda:0
logger = tensorboard
experiment_name = phase_a_11mm_socket_smoke
run_name = smoke_seed42_1
```

计划中的 300 iter validation 训练应使用：

```text
num_envs = 64
max_iterations = 300
seed = 42
experiment_name = phase_a_11mm_socket_validation
run_name = fresh_seed42_300
```

PPO algorithm：

```text
algorithm = PPO
num_learning_epochs = 5
num_mini_batches = 4
learning_rate = 3.0e-4
schedule = adaptive
gamma = 0.99
lam = 0.95
entropy_coef = 0.005
desired_kl = 0.01
max_grad_norm = 1.0
optimizer = adam
value_loss_coef = 1.0
use_clipped_value_loss = true
clip_param = 0.2
normalize_advantage_per_mini_batch = false
```

网络：

```text
actor hidden_dims = [256, 128, 64]
critic hidden_dims = [256, 128, 64]
activation = elu
obs_normalization = true
actor distribution = Gaussian
init_std = 1.0
std_type = scalar
```

## 6. 非对称 Actor-Critic

当前是使用特权几何的 Actor-Critic：

- Actor 吃 40 维 policy observation；末三维是 live USD 四角中心导出的目标位移 XYZ。
- Critic 吃 65 维 privileged observation。
- Critic 进一步看到真值相对位姿、keypoint distance、接触力和 cavity margin。
- 推理时只使用 Actor，但 Phase A 的 Actor 仍可读取 socket 四角真值目标。

Actor 40 维结构：

```text
q1..q6 + sin(q7) + cos(q7)          = 8
plug/EE world position + quaternion = 7
filtered wrist wrench               = 6
noisy socket position + quaternion  = 7
noisy plug-to-socket relative pos   = 3
previous action                     = 6
live-corner target delta XYZ        = 3
total                               = 40
```

Critic 65 维结构：

```text
actor_obs                           = 40
clean socket position               = 3
clean plug-to-socket relative pos   = 3
clean wrench                        = 6
keypoint distances, K=4             = 4
contact force sum                   = 1
friction randomization placeholder  = 1
curriculum level                    = 1
cavity geometry reserved slots      = 6
total                               = 65
```

Critic 的 6 个 cavity geometry slots 当前用于：

```text
lateral_x
lateral_y
normalized_depth
remaining_depth
wall_margin_x
wall_margin_y
```

## 7. 当前 smoke run 结果

1-iteration smoke run 已正常启动并完成，说明 11mm 场景、奖励、PPO 配置可以进入 RSL-RL。

关键输出：

```text
num_envs = 8
total steps = 1024
steps per second = 65
mean_reward = 31.73
mean_episode_length = 59.33
success_rate = 0.0
through_bottom = 0.0
boundary_escape = 0.5
timeout = 0.5
r_depth = 0.0
p_overshoot = 0.0
max_force = 4.3372 N
```

该 smoke run 不是训练结果，只用于确认入口能跑通。
