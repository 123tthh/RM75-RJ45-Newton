# RJ45 Newton 插入工程总览、历史与当前状态

更新时间：2026-07-21 16:30 CST

本文是本工程唯一的总体说明，合并了此前分散的 Codex 阶段任务、窗口交接、反复排查
结论和当前接口。旧日志记录当时的事实，但不覆盖当前代码、当前资产、最新 GUI 实测和
本文。已经删除的 `CODEX_*.md` 任务提示仍可从 Git 历史恢复，不应再作为执行入口。

## 1. 当前结论

工程已经从“环境和机器人不能可靠运动”推进到“可训练、可接触、可读取 socket 特权
几何，但策略仍未形成可靠插入能力”的阶段。

当前已确认：

- 正确的 RM75 七自由度、固定 EG2-4C2 和固定 RJ45 plug 资产已接入 Newton/MJWarp。
- 场景、桌面、机器人基座、socket 和 plug 可在 Isaac Lab GUI 中正确显示。
- 机器人关节 effort 路径已经修复；直接 20 N·m 测试能产生明确关节运动。
- plug-local `+Y` 是正确 tip axis，插入时对齐 world `-Z`。
- `link_7 -> plug` 固定链已经修正，不存在旧分析中的额外 10 mm Z 偏置。
- 生产 reset 是弯曲机械臂的 10 mm pre-insert 姿态，不是竖直姿态、零姿态或 74 cm 外的
  错误姿态。
- socket 入口四角、中心线和可用深度可以直接从仿真资产读取，并作为 critic 特权信息、
  success 和 reward 边界。
- 手动 GUI 探针已经实际插入过，并能读取接触力、位姿、深度和成功条件。
- 第一、第二、第三轮训练均已完成并有正式报告；第三轮最好的旧 checkpoint 是
  `model_2500.pt`，旧规则下 deterministic eval 为 3/20。
- 第三轮存在“离开 socket 入口区域仍可获得正奖励/旧 success”的假成功通道。该通道
  已关闭；同一 `model_2500.pt` 在新 gate 下为 0/20。
- 第四轮从头训练已于 2026-07-21 15:56 启动，64 env、3000 iterations、seed 42，使用
  严格 socket-mouth XY gate。本文生成时 TensorBoard 仍在写入，尚无最终结论。

当前不能宣称已经获得可靠插入策略。第三轮 deterministic 最好只有 15%，final checkpoint
为 0%，且这些旧成绩是在较宽松边界下得到的。第四轮必须完成独立 deterministic eval 和
GUI rollout 后才能定级。

## 2. 工程目标与范围

目标是在 Isaac Lab Direct RL 环境中，让 RM75 从预插入姿态完成 RJ45 plug 对 socket 的
对准、接触和插入：

1. 从弯曲且接近 socket 的稳定姿态 reset。
2. 用 world-frame 6D 末端增量控制 plug。
3. 保持 keyed roll，并使 plug-local `+Y` 对齐 world `-Z`。
4. 在 socket 入口矩形内下降。
5. 插入到足够深度，同时满足横向、姿态、速度和持续时间条件。
6. 利用接触力和 tool-frame wrench 约束危险插入。

Phase A 使用状态策略和 asymmetric actor-critic：actor 只看可部署的带噪/本体信息，
critic 可看仿真特权几何。视觉 student、真实 ROS 2 控制和 sim-to-real 属于后续阶段，
不能与当前仿真训练链混为一谈。

## 3. 运行时与文档版本口径

本仓库的实际运行、提交和日志证据来自：

- Isaac Sim 6.0.1。
- Isaac Lab GUI 标题为 3.0.0；工作区源码接口记录为 Isaac Lab 7.1.0。
- `isaaclab_newton` / Newton MJWarp，CUDA `cuda:0`。
- Python `/home/gtk/miniconda3/envs/newton312/bin/python`。
- GPU：NVIDIA GeForce RTX 5090 D。
- 历史 ROS 接口使用 ROS 2 Humble；仿真训练本身不依赖 ROS 节点。

当前外部 `AGENTS.md` 又写明 “Isaac Sim 5.1.0 & ROS 2 Rolling”。这与仓库实际运行证据
冲突。后续涉及 API 的工作必须先确认目标版本，调用 `isaac_ros2_docs`，并优先读取
`/home/gtk/ai_docs/` 下与目标版本一致的 Markdown；禁止把 5.1、6.0.1、Humble、Rolling
API 静默混用。

已实际使用的运行时入口：

```bash
cd /home/gtk/tianji_netwon_ws/external/IsaacLab
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
cd /home/gtk/rj45_newton_insertion
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}
```

修改 Isaac Sim、Isaac Lab 或 ROS 2 代码前必须：

1. 先查询 `isaac_ros2_docs`；Isaac Lab 补充资料使用挂载的 Isaac Lab 文档。
2. 不猜 API 签名、quaternion 顺序或导入时序。
3. 每个新增 Python 脚本或 C++ 头文件顶部写出具体本地文档路径。
4. 独立脚本必须先启动 `AppLauncher`/Kit，再导入依赖扩展运行时的模块。

## 4. 当前权威资产和目录

### 4.1 生产资产

| 内容 | 当前路径 |
|---|---|
| fixture 场景 | `assets/scenes/5.usd` |
| 场景机器人 wrapper | `assets/scenes/RM75_fixed_gripper.usd` |
| 固定 gripper/plug 机器人源 | `assets/RM75_FIXED_GRIPPER/RM75_fixed_gripper.usd` |
| socket 源 | `assets/socket/rj51_socket_usda/rj51_socket/rj51_socket.usda` |
| 真实参考轨迹 | `TRACK_EXAMPLE/exp1.txt`, `TRACK_EXAMPLE/exp3.txt` |

活动依赖链见 `docs/PROJECT_STRUCTURE.md` 和 `assets/README.md`。`assets/archive/` 中的旧机器人、
旧 scene、转换产物和历史导入不得进入当前环境。

当前场景资产已基本修复。除非用户重新明确授权，不得修改 `5.usd`、机器人 USD 或 socket
USD。碰撞、插入和策略实验必须通过 Isaac Lab GUI 运行，而不是在 Script Editor 中继续
修补生产 stage。

### 4.2 代码入口

| 功能 | 路径 |
|---|---|
| Gym 注册和任务包 | `source/rj45_newton/tasks/rj45_insert/` |
| 环境实现 | `rj45_insert_env.py` |
| 环境配置 | `rj45_insert_env_cfg.py` |
| 常量和几何 | `constants.py` |
| observations | `rj45_insert_observations.py` |
| rewards | `rj45_insert_rewards.py` |
| success | `rj45_insert_success.py` |
| 机器人配置 | `source/rj45_newton/robots/rm75_6f.py` |
| quaternion 边界 | `source/rj45_newton/utils/quaternion.py` |
| 训练入口 | `scripts/11_train_rsl_rl.py` |
| deterministic eval | `scripts/06_eval_policy.py` |
| GUI smoke | `scripts/04_smoke_test_env.py` |
| GUI staged contact | `scripts/19_staged_contact_probe.py` |
| 手动 pygame 插入 | `scripts/47_manual_keyboard_insertion.py` |
| 旧策略 GUI rollout | `scripts/48_diag_visualize_third_run_policy.py` |

`scripts/archive/` 是已结束的排查证据，不是当前执行入口。`script_editor/` 顶层只保留只读
诊断；所有可能写入 USD 的旧脚本都在 `script_editor/archive/stage_mutators/`。

## 5. 当前公开接口

### 5.1 环境接口

Gym task ID：

```text
Isaac-Rj45-Newton-Insert-Direct-v0
```

| 接口 | 当前含义 |
|---|---|
| action shape | `(num_envs, 6)` |
| action `[0:3]` | world-frame X/Y/Z Cartesian target delta |
| action `[3:6]` | world-frame rotation-vector target delta |
| actor observation | 40 维 |
| critic observation | 65 维 |
| physics dt | `1/240 s` |
| control decimation | `4`，即 60 Hz |
| position action scale | `0.002 m` |
| rotation action scale | `0.004 rad` |
| episode horizon | `8 s` |
| force penalty threshold | `30 N` |
| over-force termination | `60 N` |

控制链为：

```text
6D action
  -> clamp + EMA
  -> absolute plug pose target + leash
  -> analytic Jacobian IK
  -> seven-joint target
  -> explicit gravity/PD effort
  -> Newton articulation
```

### 5.2 Actor/critic observation

Actor 40 维：

- joint1–6 与 `sin/cos(joint7)`：8。
- plug position/quaternion：7。
- filtered tool-frame wrench：6。
- noisy socket position/quaternion：7。
- noisy plug-to-socket relative position：3。
- previous action：6。
- reserved task scalars：3。

Critic 65 维在 actor 基础上增加：

- clean socket position 和 clean relative position：6。
- clean wrench：6。
- 四个真实 plug-corner 到 cavity-corner 配对距离：4。
- contact force、friction、curriculum：3。
- cavity 横向分量、归一化深度、剩余深度和两个 wall clearance：6。

早期 critic 的四个 keypoint 实际是同一个距离广播四次；该错误已经修复，网络维度未改变。

### 5.3 手动 GUI 探针

手动探针会同时打开 Isaac Lab GUI 和一个独立 pygame 小窗口。按键焦点必须在 pygame
窗口：

| 按键 | 动作 |
|---|---|
| Up / Down | plug world `+X / -X` |
| Left / Right | plug world `+Y / -Y` |
| PageUp / PageDown | world `+Z / -Z`，PageDown 为插入 |
| 1 / 2 | world `+Rx / -Rx` |
| 3 / 4 | world `+Ry / -Ry` |
| 5 / 6 | world `+Rz / -Rz` |
| Space | zero-action hold |
| Backspace | reset pre-insert pose |
| P / Enter | 保存诊断 snapshot |
| Esc | 退出两个窗口 |

此前 WASD/QE 无法稳定获取焦点，因此改成 pygame 子进程和上述按键。不要恢复到直接依赖
Isaac viewport 键盘事件的旧实现。

## 6. 当前坐标、固定链和几何真值

### 6.1 坐标约定

- 世界坐标 Z-up。
- 靠近 socket 的历史主方向是 world `-Y`。
- 插入轴是 world `-Z`。
- plug tip axis 是 plug-local `+Y`。
- Newton body quaternion 读取为 `xyzw`；项目数学接口统一为 `wxyz`。
- 插入深度为沿 cavity axis 从入口向内的投影：入口上方为负，进入 cavity 后为正。

`exp3.txt` 末段验证：local `+Y` 对 world `-Z` 误差约 `2.13°`，local `-Y` 误差约
`177.87°`。因此任何把 tip axis 改回 `-Y` 的方案都是错误回退。

### 6.2 `link_7 -> plug` 固定链

权威链：

```text
Arm_to_gripper:  xyz=(0, 0, 0),    rpy=(0, 0, pi/2)
gripper_to_plug: xyz=(0, 0, 0.15), rpy=(pi/2, 0, 0)
```

旧离线 FK 使用 `Arm_to_gripper z=0.01`，制造了 10 mm 假误差。运行时测得第一段 Z 仅为
约 `-1.19e-7 m` 浮点噪声，第二段为约 `0.149999976 m`。

### 6.3 socket cavity

当前 USD 内腔入口四角（world m）：

| corner | x | y | z |
|---:|---:|---:|---:|
| 0 | -0.009452983 | -0.475139607 | 0.794961490 |
| 1 | 0.005547018 | -0.475139607 | 0.794961490 |
| 2 | 0.005547018 | -0.488639606 | 0.794961490 |
| 3 | -0.009452983 | -0.488639606 | 0.794961490 |

由此得到：

- 入口中心约 `(-0.001952983, -0.481889607, 0.794961490) m`。
- 入口尺寸 `15.0 x 13.5 mm`，半宽 `7.5 mm`、半高 `6.75 mm`。
- cavity axis 为 world `-Z`。
- 可用深度 `22.384615 mm`。
- 含 backstop 总深度 `22.961538 mm`。
- success 下限 `18 mm`，上限为可用深度加 `1 mm` 容差。

Actor 使用的 `_socket_pos_w` 保留历史的 `+0.6 mm` keyed target offset；success、边界和 critic
几何必须使用真实 cavity entrance center，不能混用两种点。

### 6.4 当前 pre-insert reset

```text
PRE_INSERT_POSE_RAD = (
  -0.0049358618268037,
   0.5816719015220320,
  -0.0014226011563194,
   1.4264177717682467,
   0.0007936670323298,
   1.1322762953578391,
  -0.0092370663031579,
)
```

目标 quaternion（project `wxyz`）：

```text
(0.7066722501885180,
 -0.7075396823787984,
 -0.0009534598928679,
  0.0010097460268444)
```

离线 IK：位置误差 `0.0101 mm`，轴误差 `0.0704°`。GUI runtime 与离线 FK 位置仅差
`0.000044 mm`。reset 时 plug 约在 socket mouth 上方 `10.006 mm`；zero-action 最大漂移
约 `0.000119 mm`。

该姿态来自正确的弯曲机械臂形态和 `exp3` 数据。不得用竖直、全零、错误 RealMan 端点或
早期桌距计算得到的 74 cm 外姿态替代。

## 7. 当前 success、reward 和 termination

### 7.1 Success

必须连续 10 个 control steps 同时满足：

- depth `> 0.018 m`。
- depth `< 0.022384615 + 0.001 m`。
- center-line lateral error `< 0.002 m`。
- XY 投影严格位于读取到的 `7.5 x 6.75 mm` 半边界内。
- tip-axis alignment error `< 0.05 rad`。
- plug linear speed `< 0.01 m/s`。

一旦 plug 已经向下超过入口 `5 mm` 且 XY 在入口矩形外，episode 立即以 boundary escape
结束，不能继续向桌面下降收集奖励。

### 7.2 Reward

权重：

| term | weight |
|---|---:|
| keypoint | 1.0 |
| alignment | 0.5 |
| positive depth | 1.0 |
| success | 10.0 |
| latch | 0.0 |
| action L2 penalty | 0.01 |
| force excess penalty | 0.02 |
| boundary penalty | 50.0 |

严格规则：`r_kp`、`r_axis`、`r_depth`、`r_latch`、`r_success` 所有正项都乘以实际
socket mouth `in_bounds_xy`。入口矩形外只能得到 action、force、boundary 等惩罚，不能
获得任何正 shaping。boundary penalty 在接近入口/入口以下且越界时启动；force penalty
在 `30 N` 以上启动。

## 8. 从开始到现在的时间线

### 8.1 2026-07-08 至 07-15：工程骨架、控制和观测

早期工作建立了 Direct RL 任务、RM75 配置、状态/视觉训练接口、6D EE action、actor/critic
布局、quaternion 工具、contact/wrench 路径、reward/success 原型和 GUI probes。

这个阶段多次出现“代码路径存在但物理没有成立”的问题：

- 使用过不含固定 plug 或层级不一致的旧机器人 USD。
- fixture 中旧 robot、重复 socket 和旧碰撞体混入活动场景。
- ContactSensor 可以创建，但 plug 没有真正接触，因此 force/wrench 仍为零。
- IK target 和 PD effort 非零，但关节几乎不动。
- 直接放大 action、target lead、gain 只能制造振荡，不能修复底层 effort 路径。

因此后续将“API/张量已接线”和“GUI 中物理行为已验证”严格区分。

### 8.2 2026-07-16：Newton actuator 阻塞与多轮隔离

主要症状：最大 target error 约 `0.2235 rad`、计算 PD effort 约 `12.25 N·m`，但 joint2/4/6
实测仅有千分之几度运动。

排查先后包括：

1. Jacobian analytic/runtime cross-check。
2. gradual ramp 与 step target 对比。
3. gravity compensation displaced-pose 验证。
4. physics config、solver、armature、applied effort dump。
5. direct integration 和 explicit/implicit PD A/B。
6. Newton effort reset MRE。
7. USD/MuJoCo actuator target 与编译后 joint id 检查。

最终结论不是“URDF 完全没有 actuator”，而是活动 scene wrapper 选择了 `Physics=physx`，
没有激活已有的 MuJoCo actuator 层。新 wrapper 明确选择 `Physics=mujoco` 后，七个 actuator
目标可解析，joint2 施加 20 N·m、20 physics steps 后移动约 `0.4267 rad`，Stage 1.0 定级 F1。

残余风险：运行时曾从七个 USD actuator 编译出十四个 actuator entry；并行 clone 对 env1+
还出现 unresolved imported actuator target warning。显式 effort 路径确实能让 clone 运动，
但未来升级 Newton/Isaac Lab 时仍需回归。

### 8.3 2026-07-17：场景、mesh、并行环境和 socket

这一阶段修复/确认了：

- 使用 `5.usd` 和固定 plug 机器人 wrapper。
- 桌面/机器人基座重叠与桌距问题。
- 多环境 GUI 中机器人视觉部件缺失的问题。
- socket collision API、plug `insert_collider` 和环境 clone。
- 1/4/16/64/128 env 无接触状态下的 mesh 性能。

socket 原始 collision mesh 约 20,614 triangles。no-contact step time 从 1 env 到 128 env 只
变化约 0.25%，没有证据支持为了性能重做当前资产。因此保留已修复 mesh，不再无依据
简化、convex hull 或提高 `nconmax`。

四环境 staged probe 曾出现 env0 提前接触、env1–3 横向偏离 5–6 mm 却到达 socket-middle
深度且 force 为零。这不是成功，而是 clone collision/target/传感器可信度不足的证据。
后续不再把“Z 到达中部”单独当作插入。

随后读取 runtime transform，修复了 link7 固定链 10 mm 偏差；使用更接近当前任务的
`exp3.txt` 解决 tip-axis 符号和初始姿态。离线 IK 与 GUI reset 高精度一致，但施加 world
`-Z` descent 后横向漂移约 `3.24 mm`，在 socket rim 产生 `9.31 N` 接触，深度未由负变正，
定级 P3。此结果说明 reset/FK/axis 正确，问题位于非零 action 的闭环下降路径。

### 8.4 2026-07-20：pre-insert 落地、手动探针与几何 bug

用户要求使用最开始桌面重叠时期的弯曲机械臂形态，而不是此前错误的竖直/零初始姿态。
最终 full-precision `PRE_INSERT_POSE_RAD` 和 `PLUG_TARGET_QUAT_W` 落入 production reset。

为人工验证插入，先尝试 WASD/QE 直接监听，但 Isaac GUI 焦点不能可靠传递。后来增加
pygame 小窗口，替换为方向键/PageUp/PageDown 和数字旋转键。人工操作已把 plug 插入，
并读取入口角点、中心线、深度和各方向接触力。

读取五个 procedural socket boxes 后发现三个关键问题：

1. 旧 success 深度为 27 mm，而 backstop 前可用深度只有 22.3846 mm，成功在物理上不可达。
2. critic 的四个 keypoint distance 是同一个标量广播四次。
3. `_socket_pos_w` 带 `+0.6 mm` target offset，不是几何入口中心。

修复后 success depth 改为 18 mm；critic 使用真实四角配对距离；六个 critic reserved slots
填入 cavity 几何；success 使用真实入口中心，actor 仍保留轻微 offset target。

### 8.5 第一轮训练：遥测不足

- 64 env，200 updates，seed 42。
- 1,638,400 transitions。
- 约 67.1 min。
- final mean reward `636.17`，曲线有限增长且全程 finite。

但该轮没有发布 success、termination reason、force、reward components 和 max joint velocity。
因此 reward 上升不能证明插入成功，只能定为 instrumentation-limited。这个教训促使后续通过
`extras["log"]` 增加 episode telemetry。

### 8.6 第二轮训练：出现低比例真实学习信号

- 64 env，正式目标 200 updates，因 resume 语义实际停在 205。
- iteration 200 success rate `5.263%`。
- success lateral `0.562 mm`。
- iteration 190 单次更新最好 `25%`。
- iteration 176–200 mean success `6.251%`。
- max force `17.29 N`，max `|qd|` 约 `1.116 rad/s`。

结论为 learning but slow：策略能够把 open-loop 约 3.64 mm 的漂移纠正到 2 mm success gate
内，但成功不稳定。期间还修复了 resume 后 stale `extras["log"]` 发布问题。

### 8.7 第三轮训练和 deterministic eval

第三轮从 iteration 200 继续到 3000：

- wall time `76,403.58 s`，约 `21.22 h`。
- final train reward `680.64`。
- last-100 mean reward `688.40`。
- final train success `14.29%`。
- last-100 mean success `9.56%`。
- train best success `46.15%` at iter 2444。

独立 deterministic eval（20 env / 20 episodes / seed 42）：

| checkpoint | success |
|---:|---:|
| 500 | 0/20 |
| 1000 | 1/20 |
| 1500 | 2/20 |
| 2000 | 2/20 |
| 2500 | 3/20 |
| 2999 | 0/20 |

旧规则下 `model_2500` 最好，但只有 15%；final 完全失败，因此定级
`F3_LEARNING_PLATEAU_LOW`。此外，一个 Isaac env 不能可靠连续构造多个 `OnPolicyRunner`；
eval 脚本已改为每个 checkpoint 创建并关闭独立 env。

### 8.8 2026-07-21：桌面/腔体外假成功和严格边界

GUI rollout 显示旧策略会横向离开 cavity。旧 success 只有 center-line lateral 阈值、深度、
姿态、速度，没有显式入口矩形和 backstop 上界；reward 的 keypoint/alignment 等正项也可在
入口区域外获得。这允许策略沿 socket/桌面附近的非物理路径优化。

修复包括：

- 从当前 USD procedural collision boxes 读取四个 inner-mouth corners。
- success 增加入口矩形和 depth upper bound。
- 越界且进入入口以下 5 mm 时 early terminate。
- 增加 `p_boundary`。
- 所有 positive reward 严格乘 `in_bounds_xy`。

旧 `model_2500` 在固定 gate 下从旧 3/20 变为 0/20，证明旧成绩含有不再允许的轨迹。

第四轮因此不能 resume 旧 checkpoint，必须从头训练。当前命令：

```bash
/home/gtk/miniconda3/envs/newton312/bin/python scripts/11_train_rsl_rl.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --num_envs 64 \
  --max_iterations 3000 \
  --headless \
  --seed 42 \
  --experiment_name phase_a_fourth_run_honest_gate \
  --run_name strict_xy_seed42_3000 \
  --logger tensorboard \
  --device cuda:0
```

运行目录：

```text
logs/rsl_rl/phase_a_fourth_run_honest_gate/
  2026-07-21_15-56-23_strict_xy_seed42_3000/
```

## 9. 反复错误和最终规则

| 反复问题 | 曾经的错误判断/尝试 | 最终根因与规则 |
|---|---|---|
| 机器人不动 | 放大 action、IK lead、PD gain | 活动 wrapper 未选择 MuJoCo physics；先验证 effort integration，再调控制器 |
| 机械臂缺部件 | 怀疑 mesh 丢失或模型坏 | 多环境 stage/visual/layout 与错误资产选择；只使用固定 plug 权威资产链 |
| 桌面重叠 | 反复改 reset 或桌距 | 场景/基座布局问题已修复；当前资产禁止再次无依据修改 |
| plug 离 socket 74 cm | 使用竖直/零姿态或错误轨迹点 | 使用弯曲 pre-insert 姿态和 `exp3`，以 runtime socket 真值闭环 |
| FK 差 10 mm | 认为 runtime plug 链错误 | 离线 `Arm_to_gripper z=0.01` 写错；实际为 0 |
| tip-axis 反向 | 使用 local `-Y` | `exp3` 和 runtime 证明 local `+Y -> world -Z` |
| socket 坐标错约 183 mm | 沿用旧 staging 文档坐标 | 运行时 keyed mouth target 约 `(-0.001953,-0.481290,0.794962)` |
| reset 对但插不进 | 继续修 reset/FK | 非零 Cartesian descent 横向漂移约 3.24 mm，rim contact 9.31 N |
| 到达 socket-middle 即成功 | 只看 Z，忽略横向/force | success 必须同时满足入口矩形、深度区间、2 mm lateral、姿态、速度和 hold |
| success 永远不触发 | 怀疑策略完全不会插入 | 旧 success 27 mm 超过可用 cavity depth；改为 18 mm |
| critic 有四 keypoints | 实际广播一个距离 | 改为四个 plug/cavity corners 的真实配对距离 |
| reward 上升即学习 | 第一轮只有 total reward | 必须记录 success、force、reward terms、velocity 和 termination |
| 并行 env 穿过 socket 无 force | 当作无碰撞插入 | 属于 clone/collision 不可信；必须逐 env overlap/contact 验证 |
| 第三轮 15% 成功 | 直接选 model_2500 继续训练 | 旧 gate 存在腔体外通道；新 gate 下为 0/20，第四轮从头训练 |
| 多 checkpoint 连续 eval | 复用同一 wrapped env | 每个 checkpoint 单独创建/关闭 Isaac env |
| 键盘控制无响应 | 在 Isaac viewport 用 WASD/QE | pygame 独立焦点窗口，使用方向键/PageUp/PageDown |
| 文档越来越多且互相冲突 | 每一轮任务单独生成 CODEX 文档 | 以本文、当前代码、正式报告和 Git 为准；阶段提示已删除 |

## 10. 训练历史汇总

| 轮次 | 环境/更新 | 结果 | 当前解释 |
|---|---|---|---|
| First | 64 env / 200 | final reward 636.17 | 遥测不足，不能证明插入 |
| Second | 64 env / 200 formal | success 5.263% at 200 | 有低比例闭环纠偏能力，但不稳定 |
| Third | resume 200 -> 3000 | best old eval 3/20；final 0/20 | 学习平台低，且旧 gate 存在假成功通道 |
| Fourth | 64 env / 3000 fresh | 2026-07-21 15:56 启动 | 严格 XY gate 下重新训练，结果待定 |

第三轮本地只保留：

- `model_2500.pt`：旧 deterministic best。
- `model_2999.pt`：旧 final。
- 参数、Git diff 和 TensorBoard event。

周期性中间 checkpoints、旧 RSL run 目录和可再生原始日志已清理。保留策略见
`logs/README.md`。

## 11. 当前验证状态和未完成工作

已完成：

- 资产链、Physics variant、七关节 effort 路径。
- 1/4 env GUI smoke 和 zero-action stability。
- runtime fixed-chain、tip-axis、socket mouth 和 pre-insert IK 验证。
- contact force、actor wrench、critic force 和 over-force reward 路径验证。
- cavity geometry 特权信息接入。
- physically reachable success depth、真实四 keypoints、critic geometry slots。
- socket-mouth success/reward 严格 gate 和旧策略回归。
- 21 个静态测试通过。

仍需完成：

1. 等第四轮 3000 iterations 正常结束。
2. 从其 checkpoints 做 deterministic eval；每个 checkpoint 使用独立 Isaac env。
3. 对最佳 checkpoint 启动 Isaac Lab GUI rollout。
4. 逐帧确认成功轨迹始终位于四角定义的入口矩形内，深度处于 18–23.3846 mm，且不是
   socket 外/桌面方向的下降。
5. 报告 success rate、lateral@success、force、episode length、reward terms 和失败模式。
6. 如果第四轮仍低成功或 0 成功，先诊断 final insertion phase 和 boundary penalty，不能
   放宽真实几何边界伪造成功。
7. 对未来更大规模训练继续关注 cloned actuator target warnings 和 per-env contact 一致性。

## 12. 关键报告和数据

| 内容 | 路径 |
|---|---|
| actuator 最终修复 | `logs/STAGE_1_0_ACTUATOR_FIX_report.md` |
| socket mesh profile | `logs/STAGE_1_0_MESH_PROFILE_report.md` |
| socket/pre-insert 状态 | `logs/STAGE_1a_socket_and_staging_report.md` |
| pre-insert 验证 | `logs/STAGE_1a_pre_insert_pose_report.md` |
| production constants | `logs/STAGE_1a_constants_landed_report.md` |
| 第一轮训练 | `logs/STAGE_1_PHASE_A_FIRST_TRAIN_report.md` |
| 第二轮训练 | `logs/STAGE_1_PHASE_A_SECOND_TRAIN_report.md` |
| 第三轮最终报告 | `logs/third_final_report/STAGE_1_PHASE_A_THIRD_TRAIN_FINAL_REPORT.md` |
| 第三轮 deterministic JSON | `logs/third_deterministic_eval/` |
| 假成功边界修复 | `logs/STAGE_1_PHASE_A_BOUNDARY_FIX_report.md` |
| socket 四角真值 | `logs/socket_inner_cavity_corners_from_usd.json` |

Git 中最关键的里程碑：

| commit | 内容 |
|---|---|
| `443174b` | 修复 RM75 Newton actuator asset selection |
| `07dac7f` | socket mesh 性能和碰撞 profile |
| `4de98ba` | Stage 1a socket observations 和 GUI layout |
| `8319e7f` | 读取 socket 和 staging pose |
| `e70d3ba` | 修复 link7 FK 并诊断 pre-insert IK |
| `dd82fc1` | 使用 exp3 验证 local `+Y` tip-axis |
| `dc8d6a5` | 落地 production pre-insert constants |
| `d180900` | 第一轮训练报告 |
| `5df462b`, `1bdb725` | 手动探针和 pygame 输入 |
| `e61df39` | 第二轮训练报告 |
| `3977348` | 第三轮 deterministic eval/final report |
| `8bccb3a` | socket cavity success boundary fix |
| `dd458a1` | 所有 positive reward 严格限制在 mouth XY 内 |
| `a018c66`, `d18cd8e`, `9a1570a` | 资产、文档、日志和脚本整理 |

## 13. 当前命令

GUI smoke：

```bash
/home/gtk/miniconda3/envs/newton312/bin/python scripts/04_smoke_test_env.py \
  --device cuda:0 --num_envs 4 --steps 1000 --gui --step_delay 0.01 --keep_open
```

GUI staged contact：

```bash
/home/gtk/miniconda3/envs/newton312/bin/python scripts/19_staged_contact_probe.py \
  --device cuda:0 --mode privileged_action --gui --step_delay 0.02 --keep_open
```

GUI manual probe：

```bash
/home/gtk/miniconda3/envs/newton312/bin/python scripts/47_manual_keyboard_insertion.py \
  --device cuda:0 --gui
```

Deterministic eval 示例：

```bash
/home/gtk/miniconda3/envs/newton312/bin/python scripts/06_eval_policy.py \
  --device cuda:0 --num_envs 20 --episodes 20 --seed 42 --max_steps 20000 \
  --checkpoints /absolute/path/to/model_2500.pt \
  --output_dir logs/deterministic_eval
```

## 14. 不可违反的规则

- 不修改当前 scene/robot/socket 资产，除非用户重新明确授权。
- 碰撞和插入实验必须打开 Isaac Lab GUI。
- reset 必须使用当前弯曲 pre-insert 姿态，不得恢复竖直/零姿态。
- plug tip axis 固定 local `+Y`，插入轴固定 world `-Z`。
- 不用旧 socket 坐标、旧 link7 10 mm 偏置或真实轨迹绝对坐标控制仿真。
- success 必须在四角入口 XY 区域内，并满足深度上下界。
- 入口区域外禁止任何 positive reward。
- 不把 zero force 的深度下降、桌面接触或 socket 外下降当作插入。
- 不用增大 action/gain 掩盖 actuator、collision 或 controller 根因。
- 不用 total reward 单独证明学习；必须 deterministic eval 和 GUI rollout。
- 每个 eval checkpoint 使用独立 Isaac env 生命周期。
- 不猜 Isaac/ROS API；先查本地文档并在新增脚本顶部注明路径。
- 旧提示、旧 handoff、旧日志与当前代码冲突时，以本文、当前代码和最新正式报告为准。
