# RM75 + Newton/VBD RJ45 插入工程交接（2026-07-28）

## 1. 一句话状态

本工程已经把 **RM75（MJWarp）机械臂、VBD RJ45 plug/latch/cable、Newton
Viewer、双向接触反力回传** 接入同一 Isaac Lab 环境；官方 RJ45 的单铰链 latch
拓扑、弹簧参数与官方独立例子一致。

当前阻塞项不是 PPO，而是 **RM75 安装座顺从 D6 下的 latch–socket 进入、回弹与撤回再
啮合闭环**。在该闭环被直接接触力证据验证前，禁止启动大规模 PPO 训练。

当前 Git 工作分支：`feature/arm-impedance-latch-cycle`（`HEAD` 与 `main`
仍指向同一历史提交；本工程的大部分源文件与资产尚未纳入 Git，因此**回退依据是
下文的 tar 快照，不是切换 Git ref**）。

当前改动前的关键源文件回退快照：
`backups/20260728_1830_pre_arm_impedance_latch_refactor.tar.gz`。

## 2. 工程位置与运行环境

| 项目 | 路径 / 值 |
| --- | --- |
| 工程根目录 | `/home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl` |
| Isaac Lab Python | `/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python` |
| Newton 源码/uv 环境 | `/home/gtk/newton_rm75_ws/external/newton` |
| 官方原始例子副本 | `/home/gtk/Downloads/example_contacts_rj45_plug.py` |
| 项目 vendor 官方例子 | `assets/vendor/newton_rj45/example_contacts_rj45_plug.py` |
| RM75 资产来源 | `/home/gtk/RM75_training_robot_asset` |
| Isaac Sim 旧布局参考 | `/home/gtk/rj45_newton_insertion/assets/scenes/5.usd` |

运行 Isaac/ROS 相关代码前，优先查阅 `/home/gtk/ai_docs/`；所有项目 Python 脚本顶部
都应保留对应本地文档路径注释。

## 3. 当前物理架构

```text
MJWarp RM75 arm
  └─ gripper / attachment mount
       └─ mount -> plug：受限顺从 D6（VBD connector）
            ├─ plug：VBD 动态刚体
            ├─ latch：VBD 动态刚体 + 单 revolute hinge
            ├─ cable：VBD rod 链
            └─ socket：静态 VBD/SDF 碰撞体，紧贴桌面且带碰撞

socket–plug/latch contact
  └─ VBD plug-root 接触 wrench（仅外部接触，排除 D6 内力）
       └─ 同帧回注到 MJWarp mount / wrist F/T 观测
```

### 3.1 两种驱动拓扑必须分离

| 场景 | 唯一驱动器 | 目的 | 是否可用于 RM75 结论 |
| --- | --- | --- | --- |
| 官方例子 | `world -> plug` 自由 D6 + gizmo PD（50 N/m、10 N·s/m） | 验证官方 latch 受压、回弹、撤回再啮合 | 否，仅官方基准 |
| RM75 插入 | RM75 IK/关节控制 → mount → 顺从 D6 → plug | 验证机械臂真实插入与力回传 | 是 |

**绝不能**在 RM75 arm IK/位置控制仍在推进时，再向 VBD plug 注入官方 world-space
gizmo PD。那是两个驱动器争夺同一物体，历史上的高频振荡/弹出正来自此类叠加。

`scripts/08_smoke_rl_env.py` 中：

- `--teacher-cycle-official-pd-drive` 默认已改为 `False`；它仅保留作历史兼容诊断。
- 启用 `--teacher-latch-cycle` 且不启用上述开关时，脚本自动使用
  `rm75_mount_impedance`：累积 **mount** 的 socket 轴目标，D6 的
  `commanded_depth - actual_depth` 承载顺从接触；仅这个 smoke 会持久积分 IK
  joint target，避免每步把 arm PD 的位置误差重置为零。该积分只能在 mouth 上方 1 mm
  以内、XY/姿态 guard 已稳定后启用；自由空间保持普通 resolved-rate IK，防止初始
  target wind-up 和机械臂起始振荡。
- latch 角度是接触物理的观测和验收量，不能被写成 latch 的运动目标，更不能据此生成
  第二个 plug PD。

### 3.2 两条开发分支、入口与当前进度

本文的“分支 A/B”指**物理验证线路**，不是两个已经提交的 Git ref；它们必须保持
独立，不能将 A 的 world-space PD 注入 B 的机械臂任务。

| 分支 | 入口 | 当前进度 | 允许得出的结论 |
| --- | --- | --- | --- |
| A：官方 VBD latch 基准线 | `scripts/12_official_rj45_contact_force_probe.py`；命令见 9.1 | 已完成 scripted 插入→保持→撤回。已记录 latch 最小角约 `-0.1488 rad`、进入后回弹约 `-0.0142 rad`，并有 socket–plug / socket–latch 分开累计的法向、切向力。 | 上游单铰链刚体 latch + PD 回弹模型本身可受压偏转、回弹和再啮合；**不**代表 RM75 机械臂路径已经成功。 |
| B：RM75 双向耦合 latch 线（当前工作线） | `scripts/08_smoke_rl_env.py --stage insertion --teacher ...`；基准命令见 9.2；当前代码工作在 `feature/arm-impedance-latch-cycle`。 | 已完成：RM75→mount→D6→plug/latch/cable、G-COUP contact-only raw feedback、近口 XY guard；2026-07-29 已将 socket 改为同一 VBD world 的静态 256³ SDF，2-step builder/solver 启动通过。未完成：在改后实际 cycle 中量到 latch 接触、偏转、回弹及抗拔。 | 目前只能确认碰撞所有权和启动链正确；**尚不能**声称 1.10× 插入或 latch retention 已通过。 |

分支 B 的唯一物理目标（先从 `1.10×` 开始，之后只允许一次只减小一个尺度，例如
`1.08×`、`1.06×`）为：

1. plug 在严格 XY/姿态 guard 下进入 socket 内腔；
2. socket–latch 的 VBD 直接接触使单铰链 latch 发生真实负向旋转，而不是 teacher 写角度；
3. latch 越过内腔台肩后卸载并回弹，在约 `9.1 mm` 深度稳定保持；
4. arm/mount 仅沿 socket 轴命令撤回 `3 mm` 时，回弹后的 latch 再次与锁槽啮合，实际 plug 深度仍不低于 `8 mm`，从而阻止 plug 被拔出；
5. 全程不穿底、不爆振、不通过冻结 plug、虚假角度或无限放大 socket 制造结果。

这一定义中的“latch 形变”是官方拓扑的**刚体绕铰链转动**，不是 `flex3_beam` 或 FEM
连续形变；`flex3_beam` 仍为弃用路线。

## 4. 已对齐的官方 latch 机制

官方例子和本工程均使用：

| 项目 | 值 |
| --- | --- |
| latch 形式 | 一个 VBD 刚体 mesh，不是 FEM/布料/连续弹性梁 |
| 铰链 | `plug -> latch` 单 revolute，轴 `-X` |
| 回弹目标 | `target_pos = 0 rad` |
| 回弹刚度/阻尼 | `target_ke = 0.15 N·m/rad`；`target_kd = 0.03 N·m·s/rad` |
| 转角限位 | `[-0.2, 0.3] rad`，`limit_kd = 1e-4` |
| 官方触发机制 | 持续 gizmo PD 造成的接触力矩压弯；越过台肩后铰链 target 回弹；撤回时再次接触锁槽 |

因此 Viewer 中的“弯曲”实际是整个 latch 刚体围绕铰链转动。若将来确实需要材料连续弯曲，
应另建多段铰链/梁模型；不能把官方单铰链例子误认为 FEM。

官方基准的已知实测（2026-07-27）：latch 接触期间最小角约 `-0.1488 rad`，进入后回弹至
`-0.0142 rad`，撤回时再次啮合。详见
[`example_contacts_rj45_plug.md`](example_contacts_rj45_plug.md)。

## 5. 关键工程文件

### 5.1 启动与实验脚本

| 文件 | 职责 |
| --- | --- |
| `scripts/08_smoke_rl_env.py` | 单环境 smoke/Viewer 主入口；teacher、近口 XY 限幅、mount 阻抗累积、锁扣循环、JSON trace/验收。当前 latch 工作的主要入口。 |
| `scripts/12_official_rj45_contact_force_probe.py` | 不修改官方逻辑的独立官方基准包装器；用 `collect_rigid_contact_forces(...)` 分别统计 socket–plug 与 socket–latch 法/切向力。 |
| `scripts/11_train_rsl_rl.py` | RSL-RL PPO 训练入口；目前不要进行长训练。 |
| `scripts/07_build_reset_anchors.py` | 生成健康 IK reset anchors；用于规避 J4–J6 翻转/近奇异构型。 |
| `scripts/09_measure_rj45_geometry.py` | 测量 plug/socket 几何、深度与尺度。 |
| `scripts/10_scripted_rj45_latch_probe.py` | 早期 scripted probe；作为历史诊断参考，不替代 08/12。 |
| `scripts/06c_layout_preview_gui.py` | 仅布局/资产 GUI 检查。 |

### 5.2 物理与耦合

| 文件 | 职责 |
| --- | --- |
| `source/rm75_rj45_coupled/physics/rod_scene_hook.py` | VBD plug/latch/cable/socket 场景构建；官方 connector SDF cooking；latch 单铰链参数；rod 线缆。 |
| `source/rm75_rj45_coupled/physics/coupled_cfg.py` | MJWarp↔VBD manager、plug-root 专用接触 wrench harvest/回注、D6 及可选官方 PD compatibility 路径。 |
| `source/rm75_rj45_coupled/tasks/rj45_insert/env.py` | DirectRLEnv、socket/latch 接触摘要、观测/控制桥接。 |
| `source/rm75_rj45_coupled/tasks/rj45_insert/env_cfg.py` | 机械臂、动作、episode、接触和环境配置。 |
| `source/rm75_rj45_coupled/tasks/rj45_insert/constants.py` | 腔深、success/through-bottom 等常量。 |
| `source/rm75_rj45_coupled/tasks/rj45_insert/curriculum.py` | privileged teacher 与课程辅助。 |
| `source/rm75_rj45_coupled/tasks/rj45_insert/observations.py` | Actor 40 维 / Critic 65 维非对称观测。 |
| `source/rm75_rj45_coupled/tasks/rj45_insert/rewards.py` | 插入 shaping、力/越界/过深惩罚。 |
| `source/rm75_rj45_coupled/tasks/rj45_insert/success.py` | 严格成功与终止。 |
| `source/rm75_rj45_coupled/tasks/rj45_insert/agents/rsl_rl_ppo_cfg.py` | RSL-RL PPO 超参数和 Actor/Critic MLP。 |

### 5.3 运行时资产与文档

| 路径 | 用途 |
| --- | --- |
| `assets/runtime/rl/reset_anchors_sdf111_arm_side_1mm.json` | 当前首选：朝机械臂侧 1 mm 的健康 SDF 1.10 anchor。 |
| `assets/runtime/rl/reset_anchors.json` | 通用 reset anchor。 |
| `assets/runtime/rj45/` | runtime RJ45 USD/mesh/碰撞资产。 |
| `docs/example_contacts_rj45_plug.md` | 官方与项目拓扑对照、官方 force probe、当前 1.10× 命令与参数说明。 |
| `docs/CODEX_PLUG_D6_COMPLIANT_MOUNT.md` | D6 mount 的设计记录。 |
| `docs/CONNECTOR_TO_VBD_REFACTOR_STATUS_2026-07-24.md` | connector→VBD 重构背景。 |
| `docs/SDF_TRIANGLE_HORIZONTAL_SCALE_LATERAL_LIMIT_COMPARISON_20260727.md` | 历史 SDF/三角网格和尺度/限幅对比。 |

## 6. 当前几何与安全约定

- 后续实验固定 socket 水平缩放 `1.10×`：`socket_local_scale=[1.1, 1.0, 1.1]`。
  不再继续 1.12/1.13/1.15/1.20 扫描。
- socket 仅水平放大；深度/高度不放大。socket 底部贴桌面，二者均有碰撞。
- 当前物理腔深约 `11.2319 mm`；可用深度约 `9.2319 mm`；越过物理底深为
  `through_bottom` 失败。
- scripted 最终命令深度边界默认 `10.0 mm`；这是保护边界，不是 latch 触发深度，也不
  是 success 定义。
- 当前普通 teacher 目标深度通常为 `9.1 mm`；latch 是否开始受压必须由实际
  socket–latch 接触/角度演化决定，禁止由“到 9.0 mm”硬切状态机。
- 使用 `reset_anchors_sdf111_arm_side_1mm.json` 配合
  `--teacher-cavity-bias-toward-robot-m 0.0011`。该 bias 是固定 socket-frame 对齐修正，
  不是近口阶段临时横推。
- `flex3_beam` 已放弃。当前唯一支持/验收模型是 `rigid_pd` 单刚体单铰链 latch。

## 7. 已验证、部分验证、未解决项

### 已验证

- 官方独立 VBD 例子可在 PD 驱动下出现 latch 偏转、回弹与撤回再啮合。
- G-COUP 专用 plug-root 接触回注在有效接触样本上通过：力比约 `1.0`、方向 cosine 约
  `1.0`。
- 已排除“把 D6 内部约束 wrench 当作 socket 外部接触力”这一错误：自由空间 raw 回注为
  零，接触段才回注。
- plug/latch/socket 采用 SDF 接触路径；socket 分辨率 `256`，plug/latch 使用官方 recipe
  的缓存 SDF cooking。可视 mesh 保持 CAD 原样。
- near-mouth XY/姿态限幅已加入；远/中/近三段对齐速度分别可配置。
- 关闭 Newton Viewer 或 `Ctrl+C` 后，08 脚本会立即写入部分 JSON，不必等到设定步数。

### 部分验证 / 当前风险

- 历史 RM75 Viewer smoke 中的 stage-owned socket 未产生有效 VBD pair：例如
  `sdf106_latch_cycle_9p1mm_viewer1.json` 穿底时仍为零接触。这些日志现在仅保留为
  “旧碰撞所有权错误”的证据，**不得**用于评价 latch 刚度、插入力或 retention。
- 已改为 `rj45_socket_vbd_env_N` 静态 VBD SDF socket，且 2-step 启动报告已确认 shape
  存在；但尚未运行改后 1.10× 完整 cycle，所以 socket–latch pair、偏转、回弹与抗拔仍是
  待验收状态。latch 角度在没有直接 pair force 前只能作为诊断，不能标记通过。
- 历史 `sdf11_latch_cycle_9p1mm_viewer1.json` 表明 latch 在约 6.5–7 mm 附近已有明显负角，
  随后出现弹出/线缆曲率终止；这不能证明 latch 已越过台肩。
- 最新 `logs/sdf11_mount_impedance_latch_cycle.json`（本次 joint-target 积分修复前）最大深度
  仅 `6.073 mm`，`raw_vbd_force_n=0`、`gcoup_force_samples=0`，latch 最大偏角仅
  `0.00160 rad`。它证明当时 arm 的单步 joint target 在自由空间就未追到 9.1 mm，**不是**
  latch 刚度或 socket 尺度造成的停滞；该日志不能用于评价 latch。
- 历史外部 PD 与 arm 推进叠加曾造成触唇高频振荡、弹出和过曲率。当前分支已默认禁用此
  叠加，但尚需要人工 Viewer smoke 验证新的 mount-impedance 路径。
- cable 使用 VBD rod 多刚体链，并非粒子绳/FEM；应继续关注与 arm/gripper 的碰撞和
  `over_curvature` 终止。

### 尚未允许的事项

- 不要启动 4096 env 或长时 PPO。
- 不要将 `angle_deflection_fallback_used=true` 当成 latch 接触闭环通过。
- 不要通过无限放大 socket、降低 latch 刚度或固定焊死 plug 来“制造成功”。
- 不要把官方 world PD 作为 RM75 teacher 的第二个力源。

## 8. 推荐的接手顺序

1. **分支 A**：先跑官方基准，确认本机 Newton/Viewer/接触统计正常；它是 B 的唯一
   latch 角度、接触力和撤回行为对照。
2. **分支 B**：跑改后 1.10× 单环境 mount-impedance cycle，确认 JSON 中
   `socket_sdf_shape_labels` 为 `rj45_socket_vbd_env_0`，
   `teacher_latch_cycle_drive_mode="rm75_mount_impedance"`，且
   `official_pd_active=false`。
3. 在 B 的 entry 段直接量到 socket–latch contact pair 的非零法向力，同时 latch 负向
   偏转；随后必须看到越过台肩后的卸载/回弹。与 A 的 `scripts/12` pair 累计口径逐项比对。
4. 保持阶段验证约 `9.1 mm` 深度；撤回阶段只允许沿 socket 轴命令 `3 mm`，验证 latch
   再啮合并使实际 plug 深度保持 `>=8 mm`。
5. B 在 `1.10×` 达成以上完整序列后，才单独降低为 `1.08×`、`1.06×`；每次只改 scale。
6. 通过后才冻结物理配置、重新跑 300-step G-D3 / 2100-step 稳定性验收；仅当无伪终止、
   G-COUP 合格、锁扣序列可复现时，才进入 PPO curriculum。

## 9. 常用启动命令

### 9.1 分支 A：官方 latch/接触力基准（推荐先跑）

```bash
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl

uv run --directory /home/gtk/newton_rm75_ws/external/newton python \
  /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl/scripts/12_official_rj45_contact_force_probe.py \
  --viewer gl \
  --num-frames 540 \
  --scripted-insertion \
  --scripted-approach-distance-m 0.030 \
  --scripted-approach-frames 180 \
  --scripted-hold-frames 180 \
  --scripted-withdraw-frames 180 \
  --report-path logs/official_rj45_latch_pd_bend_probe.json \
  --log-every 30
```

检查 JSON 的 `latch_rotation_summary`、`socket_latch` 和 `scripted_phase`。官方例子
使用 `mu=0`，因此切向力应接近零。

### 9.2 分支 B：RM75 1.10× VBD-SDF mount-impedance Viewer smoke

```bash
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl

/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python scripts/08_smoke_rl_env.py \
  --stage insertion --teacher --steps 3600 --num-envs 1 --visualizer newton \
  --socket-sdf-collision --socket-horizontal-scale 1.1 --root-raw-feedback \
  --reset-anchors-path assets/runtime/rl/reset_anchors_sdf111_arm_side_1mm.json \
  --teacher-cavity-bias-toward-robot-m 0.0011 \
  --teacher-target-depth-m 0.0091 \
  --teacher-final-insertion-depth-limit-m 0.010 \
  --teacher-latch-cycle \
  --teacher-cycle-deflection-angle-rad -0.10 \
  --teacher-cycle-hold-angle-rad -0.0142 \
  --teacher-cycle-hold-angle-tolerance-rad 0.01 \
  --teacher-cycle-hold-steps 180 \
  --teacher-cycle-withdraw-steps 360 \
  --teacher-cycle-withdraw-clearance-m 0.003 \
  --teacher-cycle-withdraw-max-step-m 0.00005 \
  --teacher-cycle-retention-min-depth-m 0.008 \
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
  --trace-teacher-state \
  --report-file logs/sdf110_vbd_socket_latch_cycle.json
```

不要添加 `--teacher-cycle-official-pd-drive`。关闭 Viewer 或按 `Ctrl+C` 后会立即保存 JSON。

### 9.3 PPO 入口（当前只记录，未放行）

```bash
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl
/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python scripts/11_train_rsl_rl.py --help
```

开始训练前必须满足第 10 节的 gate。

## 10. JSON 判读与训练放行 gate

`08_smoke_rl_env.py` 的关键字段：

| 字段 | 期望 / 含义 |
| --- | --- |
| `teacher_latch_cycle_drive_mode` | 必须为 `rm75_mount_impedance`。 |
| `official_pd_active` | RM75 运行应始终为 `false`。 |
| `commanded_insertion_depth_m`、`command_minus_actual_depth_m` | mount 命令积累和 D6/接触顺从量；不能无限增长或突然翻转。 |
| `attachment_body_position_w_m` / `plug_position_w_m` | 用于区分 mount 未下行、D6 滞后、plug XY 漂移。 |
| `latch_angle_rad` | 负角表示受载可能；不是单独的成功证据。 |
| `socket_latch_contact_*` | 必须来自直接 pair force；用于确认 latch–socket 法向接触和卸载。 |
| `raw_vbd_force_n`、`wrist_force_n`、`gcoup_*` | 接触段应保持力比约 1、cosine 正且接近 1。 |
| `max_abs_arm_effort_nm`、关节速度 | 不能贴合弱腕关节的 effort/velocity 限制。 |
| `through_bottom`、`over_force`、`over_torque`、`over_curvature` | 接手时首先检查的安全失败原因。 |

PPO 放行条件：

- 至少一个单环境 run 直接量到 socket–latch 受压（法向力和负角），随后卸载并回弹；
- 9.0–9.1 mm 附近可以稳定保持，不穿底、不弹出；
- 仅轴向撤 3 mm 时重新啮合/抗拔，而不是由 arm 横向力或冻结物体伪造；
- 2100+ 步稳定性运行中没有系统性伪终止；
- G-COUP 接触段 `force_ratio ∈ [0.7, 1.3]`、方向 cosine `>0.9`；
- arm effort/velocity 未触限，尤其检查 J5–J7。

## 11. 快速故障定位

| 现象 | 首先检查 | 不要做什么 |
| --- | --- | --- |
| plug 停在口外/侧壁 | `plug_minus_cavity_xy`、near-mouth guard、anchor、cavity bias | 直接增大 socket 或加大 Z 推进。 |
| mount 下行但 plug 不下行 | D6 相对位移、`command_minus_actual_depth_m`、D6 limit/target 参数 | 立即焊死 D6。 |
| plug/latch 一接触就爆振 | 是否同时 `official_pd_active=true` 和 arm action 非零；接触 SDF；XY/姿态限幅 | 用第二个 PD 去“压住”振荡。 |
| latch 负角但无 pair force | `socket_latch_contact_summary()` 静态 contact 收集路径 | 直接将负角标为成功。 |
| wrist 力远小于 VBD | root raw feedback、是否混入 D6 constraint wrench、`gcoup_*` | 盲调 proxy relaxation。 |
| 插入后可直接拔出 | 撤回是否严格仅沿 socket 轴；latch 接触/回弹是否被直接力验证 | 通过冻结 plug 或无限加锁扣刚度伪造 retention。 |

## 12. 变更与回退纪律

1. 改任何 D6、socket SDF、latch 关节、root raw feedback、teacher 驱动链之前，先创建
   `backups/YYYYMMDD_*` 快照，并在 JSON 报告记录命令行。
2. 每次只测试一组、单环境；不要并行占用显存。
3. 物理参数、teacher 参数、几何尺度不要在同一次实验一起改。
4. 新增 Python 文件顶部必须附本地 Isaac/ROS/Newton 参考路径注释。
5. 至少运行：

   ```bash
   python3 -m py_compile scripts/08_smoke_rl_env.py \
     source/rm75_rj45_coupled/physics/coupled_cfg.py \
     source/rm75_rj45_coupled/tasks/rj45_insert/env.py
   ```

6. 若必须回到本次重构前版本，从
   `backups/20260728_1830_pre_arm_impedance_latch_refactor.tar.gz` 恢复其中的关键文件；
   不使用 destructive `git reset --hard` 覆盖用户其他未提交资产改动。

## 13. 进一步阅读

- [官方例子对照与命令](example_contacts_rj45_plug.md)
- [D6 设计记录](CODEX_PLUG_D6_COMPLIANT_MOUNT.md)
- [connector→VBD 历史状态](CONNECTOR_TO_VBD_REFACTOR_STATUS_2026-07-24.md)
- [SDF / triangle 历史比较](SDF_TRIANGLE_HORIZONTAL_SCALE_LATERAL_LIMIT_COMPARISON_20260727.md)

## 14. 2026-07-29：socket 碰撞所有权修正（当前工作）

`sdf106_latch_cycle_9p1mm_viewer1.json` 给出了决定性证据：旧版 socket 仅由
Isaac stage 持有，不能对 VBD plug/latch 形成有效碰撞。该 run 的
`max_insertion_depth_m=0.011176` 已触发 `through_bottom`，但
`raw_vbd_force_n`、wrist force 与 socket--latch 接触计数始终为零。因此它
**不能**解释为“latch 太硬”或“机械臂下压力不足”。

本次改动前的可恢复快照为：
`backups/20260729_pre_vbd_socket_collision.tar.gz`。

现实现与 Newton 官方例子保持相同的碰撞所有权：

- USD stage 的 socket 保留可视化，但关闭其物理 collision；
- 每个 VBD world 通过 builder 新增静态 `body=-1` 的
  `rj45_socket_vbd_env_N`，使用相同 pose、局部缩放与 256³ SDF；
- plug、latch、socket 现在均为 VBD shape，已有的 root contact feedback
  和 socket--latch pair 诊断才真正对应同一组 contact；
- 2-step 启动验收已通过，报告中只出现
  `socket_sdf_shape_labels=["rj45_socket_vbd_env_0"]`，且
  `socket_vbd_collision=true`。

下一次 **1.10×** 单环境 cycle 验收的硬门槛：先出现非零的 socket--plug/latch
接触，再讨论 latch 刚度、力累积、几何间隙或锁止逻辑；禁止用零接触的穿底 run。
仅在 1.10× 完整达成“偏转→回弹保持→轴向撤 3 mm 抗拔”后，才按 1.08×、1.06×
顺序缩小尺度。
判断锁扣不可弯折。
