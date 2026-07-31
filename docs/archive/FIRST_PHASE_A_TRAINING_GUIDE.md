# RJ45 Newton Phase-A 首次训练完整指南

日期：2026-07-20

本文对应当前工程和实际运行时：Isaac Sim 6.0.1、Isaac Lab 3.0.0、
`isaaclab_newton` 1.1.0、RSL-RL PPO、RTX 5090 D。目标任务是：

```text
Isaac-Rj45-Newton-Insert-Direct-v0
```

本指南给出从进入运行时、核对配置、启动训练、监控 TensorBoard、停止和恢复，
直到定位最终 checkpoint 的全部命令和训练入口代码。训练前提与本次验收规则来自：

- `/home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md`
- `/home/gtk/rj45_newton_insertion/logs/STAGE_1a_constants_landed_report.md`
- `/home/gtk/rj45_newton_insertion/docs/CURRENT_STATUS_2026-07-20_WINDOW_HANDOFF.md`
- `/home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md`
- `/home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md`

## 1. 本次训练的固定配置

| 配置 | 值 |
|---|---|
| 环境数 | 64 |
| PPO iterations | 200 |
| 每环境每轮步数 | 128 |
| seed | 42 |
| device | `cuda:0` |
| UI | headless |
| curriculum | C0；当前环境未实例化 curriculum，无随机化 |
| logger | TensorBoard |
| experiment | `phase_a_first_run` |
| physics dt | `1/240 s` |
| control dt | `1/60 s`，`decimation=4` |
| actor observation | 40 |
| critic observation | 65 |
| action | 6D Cartesian delta |

不要为这次基线运行修改 PPO 超参数、奖励、成功条件、控制器、执行器、观测、
curriculum 或资产。

## 2. 打开训练终端

复制执行：

```bash
cd /home/gtk/tianji_netwon_ws/external/IsaacLab
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
cd /home/gtk/rj45_newton_insertion
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}
```

必须使用 runtime 配套的 Python：

```bash
/home/gtk/miniconda3/envs/newton312/bin/python --version
```

进入 runtime 后不要执行 `pip install`、`conda install`、切换 conda 环境或改变
Isaac Lab/Isaac Sim 路径。

## 3. GPU 和残留进程检查

```bash
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu \
  --format=csv,noheader
```

检查是否已有训练或 Kit 进程：

```bash
pgrep -af 'kit/kit|isaac-sim|scripts/11_train_rsl_rl.py|rsl_rl'
```

不要同时启动两个训练进程。headless 训练不能在启动后动态附着到 Isaac Lab GUI；
若删除 `--headless`，必须重启整个训练进程，而且速度会明显下降。

## 4. 当前训练代码

### 4.1 项目训练包装器

文件：`scripts/11_train_rsl_rl.py`

```python
#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/register_rl_env_gym.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_rl/isaaclab_rl.rsl_rl.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""RSL-RL training wrapper that registers the local RJ45 task before Isaac Lab parses it."""

from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys

import rj45_newton.tasks.rj45_insert  # noqa: F401


DEFAULT_TRAIN_SCRIPT = (
    Path("/home/gtk/tianji_netwon_ws/external/IsaacLab")
    / "scripts"
    / "reinforcement_learning"
    / "rsl_rl"
    / "train.py"
)


def main() -> None:
    train_script = Path(os.environ.get("ISAACLAB_RSL_RL_TRAIN", str(DEFAULT_TRAIN_SCRIPT))).expanduser()
    if not train_script.is_file():
        raise FileNotFoundError(
            f"Isaac Lab RSL-RL train.py not found: {train_script}. "
            "Set ISAACLAB_RSL_RL_TRAIN to the correct path."
        )
    sys.path.insert(0, str(train_script.parent))
    sys.argv = [str(train_script), *sys.argv[1:]]
    runpy.run_path(str(train_script), run_name="__main__")


if __name__ == "__main__":
    main()
```

不要直接绕过该包装器。它先导入本地包，使 Gym task 在 Isaac Lab 解析 CLI 前完成注册。

### 4.2 Gym task 注册

文件：`source/rj45_newton/tasks/rj45_insert/__init__.py`

```python
# Local documentation reference:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/register_rl_env_gym.md
"""Gym registration for the RJ45 direct task."""

import gymnasium as gym

gym.register(
    id="Isaac-Rj45-Newton-Insert-Direct-v0",
    entry_point="rj45_newton.tasks.rj45_insert.rj45_insert_env:Rj45InsertEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "rj45_newton.tasks.rj45_insert.rj45_insert_env_cfg:Rj45InsertEnvCfg",
        "rsl_rl_cfg_entry_point": "rj45_newton.tasks.rj45_insert.agents.rsl_rl_ppo_cfg:Rj45InsertPPORunnerCfg",
        # "rl_games_cfg_entry_point": "rj45_newton.tasks.rj45_insert.agents:rl_games_ppo_cfg.yaml",
    },
)
```

### 4.3 当前 PPO 配置

文件：`source/rj45_newton/tasks/rj45_insert/agents/rsl_rl_ppo_cfg.py`

```python
# Local documentation reference:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_rl/isaaclab_rl.rsl_rl.md
"""Primary RSL-RL PPO configuration."""

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class Rj45InsertPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 128
    max_iterations = 3000
    save_interval = 100
    experiment_name = "rj45_newton_insert"
    actor = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0))
    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
        entropy_coef=0.005, num_learning_epochs=5, num_mini_batches=4, learning_rate=3.0e-4,
        schedule="adaptive", gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0)
```

命令行中的 `--max_iterations 200` 和 `--experiment_name phase_a_first_run` 只覆盖本次
运行需要的字段，其余 PPO 参数保持上面配置不变。

### 4.4 Newton 和环境关键配置

文件：`source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py`

```python
class Rj45InsertEnvCfg(DirectRLEnvCfg):
    episode_length_s = 8.0
    decimation = 4
    action_space = 6
    observation_space = ACTOR_OBS_DIM
    state_space = CRITIC_OBS_DIM
    sim = SimulationCfg(dt=1.0 / 240.0, render_interval=decimation, physics=make_newton_physics_cfg())
    scene = InteractiveSceneCfg(num_envs=8, env_spacing=2.5, replicate_physics=True)
```

因此不需要再传历史命令中的 `physics=newton_mjwarp`。本任务已经在 config 内显式选择
Newton；`--num_envs 64` 会覆盖 config 中的默认环境数。

## 5. 启动首次 200-iteration 训练

完整命令如下：

```bash
cd /home/gtk/rj45_newton_insertion
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}

/home/gtk/miniconda3/envs/newton312/bin/python scripts/11_train_rsl_rl.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --num_envs 64 \
  --max_iterations 200 \
  --headless \
  --seed 42 \
  --experiment_name phase_a_first_run \
  --logger tensorboard \
  --device cuda:0
```

不要传：

```text
env.curriculum_enabled=false
```

当前 `Rj45InsertEnvCfg` 没有这个字段，Hydra 会拒绝未知 override。当前环境也没有实例化
`Curriculum`，所以实际已经是 C0 固定 socket、无 curriculum randomization。

## 6. 正常启动时应看到什么

关键输出应包含：

```text
Environment device    : cuda:0
Environment seed      : 42
Physics step-size     : 0.004166666666666667
Environment step-size : 0.016666666666666666
Number of environments: 64
actor in_features=40
critic in_features=65
Learning iteration 0/200
```

每轮还应看到：

```text
Mean value loss
Mean surrogate loss
Mean entropy loss
Mean reward
Mean episode length
Mean action std
```

只要 reward 或 loss 出现 NaN/Inf，应立刻停止。

## 7. TensorBoard

训练日志根目录：

```text
logs/rsl_rl/phase_a_first_run/<timestamp>_<run_name>/
```

在另一个已进入相同 runtime 的终端启动：

```bash
cd /home/gtk/rj45_newton_insertion
/home/gtk/miniconda3/envs/newton312/bin/tensorboard \
  --logdir logs/rsl_rl/phase_a_first_run \
  --host 127.0.0.1 \
  --port 6006
```

然后访问：

```text
http://127.0.0.1:6006
```

TensorBoard 至少记录 PPO loss、learning rate、mean reward、mean episode length、action std
和性能数据。

## 8. 当前监控能力的边界

`Rj45InsertEnv` 目前没有把下列 task-specific 指标放进 RSL-RL 的 `extras["log"]`：

```text
success_rate
mean_max_force
r_kp / r_axis / r_depth / r_success
p_force / p_action
max_abs_joint_velocity
```

因此本次在“不修改环境/奖励/训练代码”的硬规则下，TensorBoard 无法显示这些曲线，
也无法严格在线审计 `max |qd| > 20 rad/s`。不能把“没有这条曲线”写成“该指标为 0”。
最终报告必须标记为 unavailable，并依赖当前可用的 mean reward、episode length 和 loss，
以及 checkpoint 做后续复盘。

下一次若要完整监控，必须先单独立项给环境增加 episode accumulators 和
`extras["log"]`，完成测试后再开始新的基线；不要在正在运行的基线中途修改。

## 9. 早停规则

按 `PROJECT_CONTEXT_AND_CONSTRAINTS.md`：

- reward 或 loss 为 NaN/Inf：立即停止，判定 T4。
- `max |qd| > 20 rad/s`：立即停止；当前日志未暴露该值，必须在报告中注明。
- iter 100 时 success 为 0 且 mean reward 不增长：保存 checkpoint 后停止。
- mean reward 低于 iter 25，并一直低到 iter 100：保存 checkpoint 后停止。

当前 `save_interval=100`。RSL-RL 通常会保存 `model_0.pt`、`model_100.pt` 和最终模型；
按 Ctrl+C 触发 `KeyboardInterrupt` 时，外部 `train.py` 不会额外保存“当前这一轮”。
所以如需人工停止，优先在 checkpoint 刚写完后停止。

## 10. 安全停止

在训练终端按一次：

```text
Ctrl+C
```

然后检查：

```bash
find logs/rsl_rl/phase_a_first_run -name 'model_*.pt' -printf '%TY-%Tm-%Td %TH:%TM:%TS %p\n' | sort
```

不要直接 `kill -KILL`，除非进程已经失去响应且正常中断失败。

## 11. 从 checkpoint 恢复

下面示例从指定 run 的 `model_100.pt` 恢复：

```bash
cd /home/gtk/rj45_newton_insertion
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}

/home/gtk/miniconda3/envs/newton312/bin/python scripts/11_train_rsl_rl.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --num_envs 64 \
  --max_iterations 200 \
  --headless \
  --seed 42 \
  --experiment_name phase_a_first_run \
  --run_name resume_model100 \
  --logger tensorboard \
  --device cuda:0 \
  --resume \
  --load_run '<原始 run 目录名>' \
  --checkpoint model_100.pt
```

`--load_run` 填时间戳目录的 basename，不要填完整路径。`--checkpoint` 填模型文件名。
恢复会创建新的时间戳日志目录，并从 checkpoint 中保存的 iteration 继续计数。

## 12. 本次实际恢复命令

本次曾在 iter 20 后为 GUI 请求正常中断，但当时只有 `model_0.pt`；因此从 model 0
重新启动完整的 200 iterations：

```bash
/home/gtk/miniconda3/envs/newton312/bin/python scripts/11_train_rsl_rl.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --num_envs 64 \
  --max_iterations 200 \
  --headless \
  --seed 42 \
  --experiment_name phase_a_first_run \
  --run_name headless_resume_model0 \
  --logger tensorboard \
  --device cuda:0 \
  --resume \
  --load_run 2026-07-20_08-56-42 \
  --checkpoint model_0.pt
```

当前连续 run 的目录是：

```text
logs/rsl_rl/phase_a_first_run/2026-07-20_09-03-46_headless_resume_model0/
```

## 13. 已知警告

64-env 启动时 Newton 会为 env1–env63 输出：

```text
MuJoCo actuator ... has unresolved target '/World/envs/env_N/Robot/...'. Skipping actuator.
```

这是 handoff 已记录的并行环境问题在 64 环境下的扩展。4-env smoke 曾完成且张量有限，
但这不能证明 env1–env63 的执行器行为与 env0 等价。最终学习结论必须带上该限制；
不能仅凭 mean reward 上升宣称插入策略学会。

还可能看到 socket/table payload 的相对路径 warning。当前运行仍能解析 6 个 socket
collision API 并完成环境启动，但这些 warning 也应保留在最终报告中。

## 14. 训练产物

一个 run 目录至少包含：

```text
events.out.tfevents.*
model_*.pt
params/env.yaml
params/agent.yaml
git/IsaacLab.diff
```

最终需要保留：

```text
logs/rsl_rl/phase_a_first_run/<最终 run>/
logs/STAGE_1_PHASE_A_FIRST_TRAIN_report.md
docs/run_commands.md 中的正式训练命令
```

报告应写明配置、起止时间、checkpoint、iter 25/50/75/100/200 指标、loss/reward 趋势、
未记录指标、已知 actuator warning，以及 T1/T2/T3/T4 verdict。若关键成功率和力指标
不可用，不应强行给出“已学会”的 T1 结论。
