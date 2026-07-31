# RJ45 插接 Stage A —— RL 架构说明与评估（中文版）

> 用途：人看的架构说明 + 评估标准。配套 `PROJECT_CONTEXT_AND_CONSTRAINTS.md`（给 Codex 的接口契约）与 `PLAN_B_self_annotated.md`（分阶段理由）。
> 机械臂 RM75-6F（7-DOF，手腕六维力，**无关节扭矩传感器**）；后端 Newton MJWarp（唯一）；框架 Isaac Lab `DirectRLEnv` + `rsl_rl`。
> 本文回答两个问题：**架构为什么这么分层**，以及**每一层怎么判定它做对了**。

---

## 1. 一句话架构

策略每个控制步看「本体位姿 + 手腕力/力矩 + 带噪 socket 位姿」，输出一个 6-DOF EE 微小增量；OSC 阻抗（含重力补偿）把它转成关节力矩，Newton 推进一步；critic 额外拿无噪特权信息以加速学习。产物是**一个反应式闭环策略**，不是一条轨迹。

```
policy → action(6) → OSC(+重力补偿) → tau(7) → Newton step
      → 新状态 → 手腕FTS估计 + 观测构建 → {actor obs, critic obs} + reward + done → PPO
```

---

## 2. 分层与职责（每层为什么存在）

| 层 | 模块 | 职责 | 为什么单独成层 |
|---|---|---|---|
| 后端隔离 | `backend.py` | 所有 `newton/warp/mjwarp` 调用；出 Jacobian、重力补偿、plug 位姿、FTS 原始读数 | Phase A→B（Isaac Lab→Isaac Sim SIL）与 Newton API 漂移都只改这一个文件 |
| 控制 | `osc.py` / `wrench_estimator.py` | 任务空间阻抗（twist→tau，零空间，临界阻尼，重力补偿）；手腕力单源估计 | 控制律与 RL 解耦；换控制模式/传感器不动策略与奖励 |
| 观测 | `observations.py` | actor（40，带噪）/ critic（65，特权无噪）非对称构建 | 非对称 AC 是接触密集任务样本效率的关键；actor 带噪保证 Phase B 换相机零适配 |
| 任务 | `rewards.py` / `success.py` / `curriculum.py` | 奖励整形、成功判据、课程 | 任务定义与物理/控制正交，便于调而不动底层 |
| 编排 | `rj45_insert_env.py` | 拼装上面所有层，管每步生命周期与缓冲 | `DirectRLEnv` 骨架，不碰后端（经 backend 走） |
| 智能体 | `agents/rsl_rl_ppo_cfg.py` | 非对称 AC PPO 配置 | rsl_rl 主、rl_games 备（R1） |

---

## 3. 关键不变量（架构的「宪法」，评估先查这些）

这十条是从 Phase 0 踩坑里提炼的硬规则。**任何一条被违反，即使测试通过也算缺陷。**

1. **插入轴锚在世界系** `INSERTION_AXIS_W=(0,0,-1)`（开口朝 +Z）。**绝不从 `socket_rot` 推**，socket 只贡献位置。
   —— 依据：GUI 里挪 socket 会翻它的 authored 四元数，socket 局部开口轴因此翻向，插入方向被反了两次；世界 −Z 对挪动免疫。
2. **plug 是 articulation 树里的动态 fixed-joint 子体**（绝不每步 `set_pose`）。—— 否则接触力传不到手腕 FTS，策略盲插。
3. **解析几何 Jacobian** 为唯一来源（Newton 6.0.1 runtime Jacobian 本就不可用）。—— 与数值差分误差 3.7e-6。
4. **重力补偿必须进控制力矩**。—— 否则 joint_2/4 下垂蠕变，Phase 0 里 ready pose 差 27.8°、每个 EE-delta 带 ~14mm 共模漂移。
5. **actor 见 socket 位姿 GT+噪声，critic 见无噪 GT**（非对称 AC）。—— 裸喂 GT 会退化成「看到就直插」，换相机即崩。
6. **手腕力单源** = FTS + 重力/惯性补偿 + EMA(α=0.3)，不做关节力矩融合。—— RM75-6F 无关节扭矩传感器。
7. **J7 用 sin/cos 编码**（joint_pos 7→8）。—— J7 ±360° 近连续，裸角在 ±180° 翻车。
8. **课程靠随机机器人初始位姿**、socket 固定。—— reset 比搬 socket 更快更稳（IndustReal）。
9. **动作小且阻尼**：每步 `|dpos|≤5mm`、`|drot|≤~2°`；OSC 临界阻尼；动作 EMA；关节限速。—— 否则伺服甩鞭/过速。
10. **后端 import 隔离**在 `backend.py`。—— 单点应对 Phase A→B 与 Newton 漂移。

---

## 4. 逐层评估标准（怎么判定这层「对了」）

> 原则：**每层有独立的、可自动化的验收，且下层不过不进上层。** 训练前唯一硬门槛是 G1。

| 门 | 层 | 通过条件 | 评估方法 |
|---|---|---|---|
| **G0** | 后端 | Jacobian 对差分 <1e-4；重力补偿静态保持位姿误差 <0.2°（无蠕变）；plug 位姿/tip 1000 步无 NaN | 单元测试 + 静态保持脚本 |
| **G1** | 控制（**训练前硬门槛**） | 1-env 发一个世界 −Z 的 EE-delta，plug 确沿 −Z 走、临界阻尼、**不下垂** | 冒烟脚本，开重力补偿 |
| **G2** | 观测 | actor/critic 维度 = cfg；actor 与 critic 的 socket 字段只差注入的噪声；1000 步无 NaN | shape 断言 + 差值检查 |
| **G3** | 奖励/成功 | scripted 逼近轨迹上奖励单调升；success 仅在 deep&aligned&stable&hold 时触发；过力 >30N 惩罚生效 | scripted 回放 + 断言 |
| **G4** | 环境 | `gym.make`+1000 步随机 rollout 无 NaN、reset 干净、记录 `solver_step_time` | smoke 脚本 |
| **G5** | 课程 | 成功率 >0.6 时 global 晋级；C0→C5 在 plug 处范围正确 | 窗口统计 |
| **G6** | 训练 | rsl_rl PPO loss 下降；num_envs=128 下 C0 成功率 →>0.6 | W&B 曲线 |
| **G7** | 评估 | 出 per-offset-bin 成功率表 + 力统计 JSON | eval 脚本 |

**G1 特别强调**：Phase 0 变红的根源就是「重力蠕变 + 太快」。G1 不过，别烧 GPU 小时。

---

## 5. 训练评估指标（W&B，Project `rj45-newton-insert`）

**必记：**
- `success_rate`（按 curriculum 阶段分组）—— 主指标。
- `mean_reward` / `episode_length` —— 学习进展。
- `mean_max_force` / `force_over_threshold_rate` —— 是否学「假成功」/暴力插。
- `keypoint_dist_mean` / `align_deg_mean` / `insertion_depth` —— 对齐与插深分解。
- `curriculum_stage`（int）—— 晋级节奏。
- `solver_step_time_ms` —— Newton 性能，>100ms/step 或 <10FPS 则降 num_envs 或简化 collision mesh。
- `action_l2_mean` —— 是否学出抖动策略。

**收敛判据（Stage A v1）**：C0 固定 socket 成功率 >80% 且 `mean_max_force` 稳定 <30N；逐级 C1–C5 每级成功率窗口 >60% 才晋级；C5 终点成功率作为 Stage A 结论。

**失败信号与对策**：
- loss 降但 success 不涨、force 高 → 学「假成功」，收紧 success（lateral/align/hold）或加过力惩罚。
- success 卡在某级、dormant-ratio 升 → 塑性丢失（DrM 仅作诊断，不改算法），降 lr / 重置部分层 / 检查观测噪声是否过大。
- 物理发散（NaN、穿透、力尖峰）→ 不在控制器/奖励里修；回到 Stage 0 直线插入体检，查 nconmax/contact overflow、collision mesh、初始穿透。

---

## 6. 风险与回退（评估时对照）

| ID | 风险 | 回退 |
|---|---|---|
| R1 | rsl_rl + 非对称 AC + Newton 组合有未知 bug | 回退 rl_games（Factory cfg 可参考） |
| R3 | MJWarp 在 latch sharp feature 不稳 | 简化 collision mesh、先过 scripted 体检、调 solver 参数；不引入 PhysX |
| R4 | success 判据被钻空子 | 多条件 AND + hold_steps；世界 −Z 帧下的 depth/lateral |
| R-drive | 重力蠕变（Phase 0 主坑） | 重力补偿 + OSC 临界阻尼 + 关节限速；G1 把关 |
| R-dir | 插入方向反 | 世界 −Z 锚定（INV-1），socket 只取位置；已闭环 |
| R9 | num_envs 大时 step 太慢 | 记录 solver_step_time，降到 256/512 或简化 mesh |

---

## 7. 验收 checklist（Stage A 出口）

- [ ] INV-1..10 全部满足（尤其 1/3/4/5，逐条在代码里可指认）。
- [ ] G0–G7 全绿；G1 在任何训练前已过。
- [ ] 观测维度 actor=40 / critic=65，layout 表写进 docstring。
- [ ] 奖励项与 success v1 与 PLAN_B 3 一致；latch 回弹留 v2 钩子（默认关）。
- [ ] 课程 C0→C5 与晋级窗口按成功率 >0.6 工作。
- [ ] W&B 必记指标齐全；C5 终点成功率有结论。
- [ ] 后端隔离测试通过（非 backend 模块无 `import newton/warp/mjwarp`）。
- [ ] plug 焊接轴与世界 −Z 对齐已在资产层确认（不在 reward/controller 补偿）。

---

## 8. 与 Phase B 的接口（现在只留缝，不实现）

Phase B 视觉（教师-学生，不端到端、不 DrM）唯一改动点：把 actor 观测里**带噪的 socket 位姿字段**换成 `SocketPoseEstimator` 的输出，接口完全一致 → 策略网络不重训。SIL 验证：Phase A checkpoint 加载进 Isaac Sim 6.0.1（同 Newton MJWarp），成功率应 ≥ Phase A 的 80%。
