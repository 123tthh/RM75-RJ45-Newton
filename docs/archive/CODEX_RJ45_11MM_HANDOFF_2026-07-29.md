# RJ45 11 mm 插入：下一轮对话交接

> 更新：2026-07-29。本文是本项目下一轮 Codex 对话的唯一工作上下文；先读本文，再修改或训练。

## 1. 任务与最终目标

在 Isaac Lab + Isaac Sim 6.0.1 Newton 后端中，训练 RM75 机械臂将 RJ45 plug 垂直插入 11 mm 深的 socket。

必须同时满足：

- plug 沿世界 `-Z`（垂直桌面）方向插入；
- 通过 socket 上表面内部腔体的四个角点（特权信息）定义水平矩形插入区域；
- 成功深度位于有效 11 mm 腔体内，目标约 9.5 mm；
- socket 外壳底部与 `Cube` 上表面接触，不允许浮空；
- 不为了让外壳接触 Cube 而移动入口、改变四角点、改变 11 mm 腔体深度。

## 2. 强制工作约束

- 用户的 `AGENTS.md` 要求：修改/调试 Isaac Sim 或 ROS 代码前，先调用 `isaac_ros2_docs`，优先读 `/home/gtk/ai_docs/` 的本地文档；禁止猜测 API。
- 新建 Python 或 C++ 头文件时，文件顶部必须注释具体参考的本地文档路径。
- Isaac Sim / Omniverse 相关任务使用前先读 NVIDIA skill finder：`/home/gtk/.codex/plugins/cache/openai-curated-remote/nvidia/1.0.4/skills/nvidia-skill-finder/SKILL.md`。
- 使用 `apply_patch` 修改本项目文件；工作树已有用户改动，不能 reset/checkout 或覆盖无关文件。
- 训练、GUI、GPU 查询通常需要受控主机权限；不要因轮询或 GUI 而停止训练，除非用户明确要求。

## 3. 运行时与核心入口

| 项目 | 路径 / 值 |
|---|---|
| 项目根目录 | `/home/gtk/rj45_newton_insertion` |
| Isaac Sim | `/home/gtk/isaacsim-6.0.1` |
| Isaac Lab | `/home/gtk/tianji_netwon_ws/external/IsaacLab` |
| Python | `/home/gtk/miniconda3/envs/newton312/bin/python` |
| Newton runtime | `source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh` |
| 训练包装器 | `scripts/11_train_rsl_rl.py` |
| Gym task | `Isaac-Rj45-Newton-Insert-Direct-v0` |
| 主环境 | `source/rj45_newton/tasks/rj45_insert/rj45_insert_env.py` |
| 环境配置 | `source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py` |
| 控制约束 | `source/rj45_newton/tasks/rj45_insert/rj45_insert_control.py` |
| 奖励 | `source/rj45_newton/tasks/rj45_insert/rj45_insert_rewards.py` |
| 成功判据 | `source/rj45_newton/tasks/rj45_insert/rj45_insert_success.py` |
| 单元测试 | `tests/test_control_and_reward.py` |

推荐训练环境：

```bash
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}
cd /home/gtk/rj45_newton_insertion
```

## 4. 几何、资产与坐标真值

### 4.1 资产链

| 用途 | 路径 |
|---|---|
| 训练场景 | `assets/scenes/5_socket_11mm.usd` |
| 11 mm procedural socket | `assets/socket/rj51_socket_usda/rj51_socket_cavity_11mm/rj51_socket_cavity_11mm.usda` |
| socket/Cube 间隙测量工具 | `scripts/asset/40_align_socket_support.py` |
| 11 mm 场景导出工具 | `scripts/asset/43_export_socket_cavity_11mm.py` |

`5_socket_11mm.usd` 的 `/World/socket` payload 指向上述 11 mm procedural socket。训练环境会复制 socket fixture；资产改动只会对**后续新建环境**生效，已运行训练或 GUI 不会热更新。

### 4.2 插入几何常量

来自 `source/rj45_newton/tasks/rj45_insert/constants.py`：

```python
CAVITY_DEPTH_USABLE_M = 0.011
CAVITY_DEPTH_TARGET_M = 0.0095
```

- `insertion_depth = dot(plug_pos - entrance_center, cavity_axis_w)`。
- 已通过 rollout 验证：插入轴为世界 `-Z`；plug 上升时 depth 变得更负。不要再改 axis basis。
- 四个内腔角点由 socket procedural wall 读取，是特权信息；它们位于同一高度，形成插入矩形。
- RJ45 plug 必须世界 `-Z` 向下插入。任何“向上飞”策略是 reward/控制漏洞，不是插入轴应当改变。

### 4.3 已完成的 socket 浮空修复（重要）

初始实测：

```text
Cube z      = [0.761999952, 0.771999952] m
socket z    = [0.783961490, 0.794961491] m
间隙        = +11.961538 mm
```

修复文件：
`assets/socket/rj51_socket_usda/rj51_socket_cavity_11mm/rj51_socket_cavity_11mm.usda`

在 `backstop` 后新增 `procedural_socket/support_extension`：

```usda
float3 xformOp:scale = (15.3, 10.366666, 16.099998)
double3 xformOp:translate = (6.063201777750983, 9.147835330628638, 10.56281119702459)
```

含义：socket 根变换将本地 `+Y` 映射到世界 `-Z`，所以该块只向下延长**外壳**。它不改变 cavity mouth、四个角点、backstop 或 11 mm 内腔深度。

验证结果（`40_align_socket_support.py --scene assets/scenes/5_socket_11mm.usd`）：

```text
socket z    = [0.771999953, 0.794961491] m
socket_bottom_minus_Cube_top = +0.000000000 m
```

**禁止**整体对 `/World/socket` 做纵向 scale 或向下 translate：两者都会破坏入口世界坐标和已训练策略的目标。若要改外壳高度，继续改 `support_extension`，而不是腔体 wall/backstop。

## 5. 当前控制和奖励设计

### 5.1 已落地的控制约束

`rj45_insert_control.py::constrain_insertion_target_step()` 实现“先横向对准，再允许下探”。主要配置位于 `rj45_insert_env_cfg.py`：

```python
insertion_lateral_constraint_enabled = True
insertion_lateral_constraint_activation_depth_m = -0.020
insertion_lateral_ready_m = 0.0015
insertion_lateral_target_limit_m = 0.0010
insertion_max_axial_step_m = 0.00025

insertion_deepening_start_depth_m = 0.002
insertion_deep_lateral_target_limit_m = 0.0006
insertion_deep_max_axial_step_m = 0.00015
```

行为：横向误差大于 1.5 mm 时禁止继续向下；深度超过 2 mm 后进一步收紧横向到 0.6 mm，并将每步轴向深度限制为 0.15 mm。

### 5.2 已落地的奖励

此前发现的漏洞及修复：

1. `boundary_escape` 以前硬终止且使用严格四角边界，导致“下探即死”；现为软 boundary penalty。
2. boundary penalty 以前只在入口附近触发；现全程生效，堵住上飞/横向逃逸。
3. `r_axis` 增加随负深度远离入口的衰减，堵住“向上保持姿态也持续拿 alignment reward”。
4. reward gate 放宽为中心+容差；严格四角仍保留给 success。
5. 新增横向、深度进步和目标深度 hold shaping。

当前关键参数：

```python
reward_lateral_position_weight = 0.75
reward_lateral_position_sigma_m = 0.0015
reward_depth_progress_weight = 100.0
reward_depth_progress_cap_m = 0.0005
reward_depth_hold_weight = 0.75
reward_depth_hold_min_m = 0.008
reward_depth_hold_max_m = 0.0105
```

`rj45_insert_rewards.py` 中新/关键项：`r_lateral`、`r_depth`（lateral gate）、`r_depth_progress`、`r_depth_hold`、`p_boundary`、`p_overshoot`。

## 6. 训练历史与当前状态

### 6.1 已知基线

| Run | Checkpoint | 主要结果 |
|---|---|---|
| phase-C 原始 | `logs/rsl_rl/phase_c_11mm_explicit_xy_then_descend_300/2026-07-28_16-54-34_fresh_seed42_300/model_299.pt` | success 51.85%，mean depth 4.36 mm，P95 9.84 mm，depth>5 mm 46.45%，OOB 10.93%，成功深度 9.48 mm。当前已知成功率最佳。 |
| 深度/hold 微调 | `.../2026-07-29_09-29-45_finetune_deep_progress_hold_300/model_598.pt` | 深度 P95 提升但成功率下降；用于下一轮的初始化。 |
| socket seated 微调（最新） | `logs/rsl_rl/phase_c_11mm_explicit_xy_then_descend_300/2026-07-29_11-32-52_finetune_socket_seated_300/model_897.pt` | 已完成 898/898。success 13.64%，mean depth 4.50 mm，P95 10.67 mm，depth>5 mm 46.92%，成功深度 8.62 mm，through-bottom 0%，OOB 32.06%。 |

最新训练日志：`logs/train_phase_e_11mm_socket_seated_300.log`。

注意：`model_897.pt` 的深插入尾部更好，但成功率明显低于 `model_299.pt`。不要仅按最新 checkpoint 继续；下一步应先在**同一、已贴合 socket 的场景**中 rollout 对比 `model_299.pt`、`model_598.pt`、`model_897.pt`，按 success/OOB/P95 决定基准模型。

### 6.2 最新训练命令（已完成）

```bash
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}
cd /home/gtk/rj45_newton_insertion
/home/gtk/miniconda3/envs/newton312/bin/python scripts/11_train_rsl_rl.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --num_envs 64 --max_iterations 300 --headless --seed 42 \
  --experiment_name phase_c_11mm_explicit_xy_then_descend_300 \
  --run_name finetune_socket_seated_300 --logger tensorboard --device cuda:0 \
  --resume --load_run 2026-07-29_09-29-45_finetune_deep_progress_hold_300 \
  --checkpoint model_598.pt
```

RSL-RL 的恢复 iteration 从 598 继续，因此结束 checkpoint 为 `model_897.pt`（而不是 `model_299.pt`）。

## 7. GUI / rollout 接口

已用 GUI 验证 socket 扩展后视觉正常。典型 rollout 命令：

```bash
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:/home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab:/home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_tasks:/home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_rl:/home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_assets:/home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_visualizers:/home/gtk/miniconda3/envs/newton312/lib/python3.12/site-packages:${PYTHONPATH}
/home/gtk/isaacsim-6.0.1/python.sh scripts/48_diag_visualize_third_run_policy.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --checkpoint logs/rsl_rl/phase_c_11mm_explicit_xy_then_descend_300/2026-07-29_11-32-52_finetune_socket_seated_300/model_897.pt \
  --output_dir logs/rollout_socket_seated_model897_gui \
  --episodes 50 --max_steps 20000 --device cuda:0 --gui
```

GUI 只用于检查时启动；开始长训前关闭，释放 GPU。

## 8. 验证与诊断

### 快速资产验证

```bash
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
PYTHONPATH=source /home/gtk/miniconda3/envs/newton312/bin/python \
  scripts/asset/40_align_socket_support.py --scene assets/scenes/5_socket_11mm.usd
```

预期：`socket_bottom_minus_Cube_top=+0.000000000 m`。不要使用 `--apply`，因为当前正确做法是外壳 extension，不是移动整个 socket。

### 单元测试

```bash
PYTHONPATH=source pytest -q tests/test_control_and_reward.py
```

此前结果：`41 passed`。任何 reward/control 修改后都应重跑，并执行 `git diff --check`。

### 判读训练指标

- `Metrics/success_rate`：主目标。
- `Metrics/mean_insertion_depth`：整体深度，容易被悬停样本稀释。
- `Metrics/p95_insertion_depth`、`frac_envs_at_depth_5mm`：是否真的有深插入轨迹。
- `Metrics/mean_depth_at_success`：成功几何是否落在 8--11 mm 窗口。
- `frac_envs_out_of_bounds`：当前最大问题；最新值 32.06%。
- `frac_envs_through_bottom` 和 `depth_overshoot`：不能为了深度盲目提高而恶化。
- `Metrics/frac_envs_insertion_lateral_ready`：最新日志有时显示 0，应核实其是采样时刻指标还是约束从未被触发；不可仅凭该项判断控制无效。

## 9. 下一步推荐顺序

1. **先评估，不立即再训练。** 在统一的 socket-seated 资产上，对 `model_299`、`model_598`、`model_897` 各做 deterministic rollout；记录 success、OOB、P95 depth、成功深度。
2. 若选择 `model_299`：它是成功率最佳基准。用小学习率、短微调验证外壳 extension 对接触的影响。
3. 若选择 `model_897`：重点降低 `out_of_bounds`，不要再单纯提高 depth reward。优先检查“先横向对准再下探”在 rollout 中是否真实执行，尤其是 lateral-ready 逻辑与目标裁剪。
4. 保持严格 success 四角判据；只允许 reward 的平滑 gate 使用中心/容差。不要放宽 success 来伪造成功率。
5. 保持 socket cavity wall/backstop 不变。任何几何变化均先执行第 8 节资产验证，再启动 GUI/训练。

## 10. 已排除或不应重复的方向

- 不使用 SDF：用户明确选择“不使用 SDF”。
- 不改 cavity axis：已验证世界 `-Z` 正确。
- 不把 boundary escape 恢复为严格四角 + 硬终止：会让 policy 学到不下探。
- 不把 boundary penalty 限制在 `depth > -0.030` 或类似窗口：policy 可继续向上逃逸。
- 不整体缩放/下移 socket 解决浮空：会改变 11 mm 腔体和入口坐标。

## 11. 文件变更提示

`assets/socket/rj51_socket_usda/rj51_socket_cavity_11mm/rj51_socket_cavity_11mm.usda` 当前在 Git 中可能显示为未跟踪文件（`??`），但它是训练场景所依赖的关键 11 mm socket 层。后续提交时必须显式纳入，不要误删。
