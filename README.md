# RM75 网口主动试触与插拔

**[七轴关节力矩反馈实验](results/joint/README.md)** 使用 Newton 碰撞反力和网线牵引训练插入、保持、拔出。含前馈及 LSTM 版本的 PPO 和 SAC、Transformer、对称与非对称 Critic、残差控制、阻抗和导纳对照。已禁用插头触觉传感器。当前为无锁扣的刚性固定抓持任务，线缆采用降阶动力学。

[带线配对结果](results/joint/paired.md) 中，Transformer-PPO 使用关节外载补偿后完成 218/256 次插拔，关闭补偿时为 55/256。每项只有一个训练种子。

下文的 248/256 和两段视频是早期任务记录。新实验的观测、动力学、成功条件和权重均不同。

本项目保留了三个源仓库的提交历史。 `rigid/` 来自 RJ45-Newton-Insertion 的 795bf4a，使用固定夹爪与插头，承担本次试触训练。 `coupled/` 来自 RM75-Newton-RL 的 5efb194，含可动夹爪、线缆、卡扣和 VBD 耦合。两套资产的几何、观测和成功条件有差异，不能互换权重。

[archive/](archive/) 完整合入 [RM75_rj45_newton_insertion](https://github.com/123tthh/RM75_rj45_newton_insertion) 的 56e870d，包括[历史实验](archive/工作内容/项目总结.md)、[越界分析](archive/docs/OOB_ANALYSIS_2026-07-29.md)、相机场景与调试脚本。此目录仅用于追溯历史，运行时使用 rigid 和 coupled。旧评估脚本可能在自动重置后读取成功状态。

本机运行环境为 Conda `isaaclab-3.0.0`，Python 3.12、Newton 1.6.1、Warp 1.17.0、RSL-RL 5.5.1 和 RTX 5090。统一入口使用该环境的 Python，可用 `CONDA_PREFIX_RM75` 改写环境路径。没有修改安装包。

## 早期视频和策略

- [PPO 试触对照回放](media/RM75_RJ45_PPO.mp4) 展示种子 123 的第 1 号并行环境，选择了触觉成功、屏蔽后超时的案例。使用 Newton 每步刚体位姿与力读数，离线渲染，四分之一速度。两侧结束时间不同，左侧成功后冻结末帧。力曲线是仿真测量，两侧都记录，右侧策略收不到力和压力差。
- [完整插拔演示](media/RM75_RJ45_Newton.mp4) 使用 Newton 逐帧正运动学和逆解轨迹。夹爪固定在抓持角，线缆与卡扣按脚本显示。9.035 mm 为插头参考点深度。这段演示不验证接触、解锁或拔出力。两个视频都使用 MuJoCo 离屏绘制。
- [试触模型](results/probe_99.pt) 对应训练种子 42，128 个环境 × 64 步 × 100 轮。仅用于上述 rigid 近孔试触配置。训练运行后，曲线和中间检查点保存在指定输出目录，例如 `outputs/probe100/`。本地生成的 outputs 不纳入版本控制。
- [逐组汇总和失败样本编号](results/paired.json) 由 summarize.py 从原始回放校验生成。

## 早期虚拟触觉试触控制

策略代码在 [touch_env.py](rigid/source/rj45_newton/tasks/rj45_insert/touch_env.py)。`--probe` 开启试触。控制周期为 1/60 秒。先以约 2.5 mm 的初始高度接近，入口附近接触力超过 0.05 N 且从起点下行小于 4 mm 时触发 18 步卸力与横移窗口。抬升时序由控制器预设，PPO 输出横向两轴修正和下压速度调节，姿态由逆运动学保持。接触后不持续积累下压目标。

策略的 18 维输入包括相对起点的位移、每步位移、上一动作、滤波合力、插头局部两轴负载差及总载荷、部分上一时刻力信号和卸力阶段。负载差由 Newton 接触点局部坐标和接触力合成，模拟插头分区压力感知。真实硬件仅有腕部合力时无法直接获得这些信号。精确孔位只供训练奖励、价值网络和终止判定使用，原环境利用真实孔位纠偏的约束已关闭。奖励只为首次轻触、有效的新最大插入进度和终端成功提供相应奖励，另有居中、动作、超力和穿底等项。

成功需连续 10 步满足插入深度大于 8 mm 且小于 11 mm、插头四角在入口内、横向误差小于 2 mm、轴偏差小于 0.05 rad、速度小于 0.01 m/s。控制步测得合力超过 5 N 触发终止。评估对每个环境只取第一回合。summarize.py 检查配对重置坐标完全一致、轨迹有限、深度与刚体位姿一致、所有成功末尾 10 步深度和横向误差达标。

| 每轴随机偏移设定 | 评估种子 | 触觉 PPO | 同模型屏蔽力与压力差 | 只保留下压与卸力 |
|---|---|---:|---:|---:|
| ±1.2 mm | 123 | 124/128 | 44/128 | 38/128 |
| ±1.2 mm | 724 | 124/128 | 45/128 | 38/128 |
| ±2.4 mm | 981 | 78/128 | 12/128 | 9/128 |

前两组合计 248/256 成功，7 次超时、1 次超力、0 次穿底。按入口平面前后 1.5 mm 内测得大于 0.05 N 的口沿接触统计，202 回合满足该条件，其中 194 回合成功。宽范围组有 49 次超时、1 次超力。偏移为重置时线性化 IK 的指令范围，实际起点在 JSON 中。屏蔽组保留相同的卸力触发和阶段信息，测量的是额外力信号对这份策略的贡献。三组用同一个训练检查点，不代表不同训练种子、线缆卡扣、完整拾取、拔出或真机上的成功率。

## 关于 SAC 和 Actor-Critic

当前 PPO 使用独立的策略网络和价值网络，属于 Actor-Critic 架构。[训练脚本](rigid/scripts/12_train_touch.py) 将策略观测分给 actor，将额外的仿真信息分给 critic。

[旧 SAC 入口](coupled/scripts/18_train_sac_direct.py) 对应带线任务。原始报告记录了启动异常，当前测试环境也缺少 stable_baselines3。两个旧入口直接构造 DirectRLEnv 基类，配置类也未从包顶层导出。实际任务应通过 [Gym 注册入口](coupled/source/rm75_rj45_coupled/tasks/rj45_insert/__init__.py) 或具体环境类创建。新实验在独立的关节反馈环境里用 PyTorch 实现了同预算的 PPO 和 SAC 对照。原仓库中关于算法优劣的描述应视为历史假设。

## 复现

仓库包含 Git LFS 资产。克隆后请在项目根目录运行 `git lfs pull` 和 `git lfs fsck`，确保实际模型和几何文件已下载。


每次选择新的输出目录。运行下列命令需在本仓库根目录。

```bash
./run.sh tests
./run.sh video
./run.sh coupled --stage insertion --num-envs 2 --steps 16
./run.sh touch --probe --envs 128 --iterations 100 --out outputs/new_train
./evaluate.sh results/probe_99.pt outputs/new_eval 123 --probe
./evaluate.sh results/probe_99.pt outputs/new_holdout 724 --probe
./evaluate.sh results/probe_99.pt outputs/new_wide 981 --probe --offset-mm 2.4
./run.sh replay outputs/new_eval 1 --out outputs/new_replay.mp4
$HOME/miniconda3/envs/isaaclab-3.0.0/bin/python summarize.py outputs/new_eval outputs/new_holdout outputs/new_wide
```

评估输出中的 `rollouts.npz` 依次保存深度 m、横向距离 m、接触力 N、三维策略动作以及相对孔口的各刚体 xyz 和 xyzw。只读到该环境的首回合长度。 `results.json` 中 episodes 各列依次为接触、口沿接触、成功、超力、穿底、超时、峰值力 N、最大计奖深度 mm（上限 9）和步数。CUDA 数值可能在重复运行时变化。

## 排查记录

- 原固定插头模式向 actor 传入零力和精确目标位移。旧 model_750 在本机 4 回合均超时。原环境还在计算奖励前覆盖了上一时刻深度，已分离两帧缓存。保留旧观测接口以便复跑旧权重。
- 第一版只接入力和估算力矩，100 轮后开关触觉均为 53/128。增加虚拟压力差和接触后卸力窗口后，再运行上述配对评估。结果只支持新任务配置，无法据此判定 SAC 或 PPO 的普遍优劣。
- 耦合环境已适配本机克隆接口、VBD 配置和模型访问。修复了零动作入口未定义插入轴、跨库源资产校验路径、2 mm 内居中奖励恒定及额外百点深度奖压过终端奖的问题。原始 V2 函数留作参考。耦合任务通过 2 环境 16 步插入阶段零动作检查，仍有执行器覆盖 8/13 关节的启动提示，未验证带线接触训练。全部 83 项本地单元与契约测试通过。
