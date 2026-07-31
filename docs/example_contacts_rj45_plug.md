# 官方 Newton RJ45 接触力探针与模型对照

本项目的探针包装脚本会加载、但不会修改
`/home/gtk/Downloads/example_contacts_rj45_plug.py`。每个 VBD 子步之后，
它调用 `SolverVBD.collect_rigid_contact_forces(...)`，分别统计
socket--plug 与 socket--latch 两个接触对的力。

## 对照结论

RM75 任务与官方例子在 **plug--latch 子拓扑** 上一致，但与官方的完整
独立场景并不完全一致。

| 项目 | 官方 `example_contacts_rj45_plug.py` | 当前 RM75 任务 | 结论 |
| --- | --- | --- | --- |
| plug | 一个 VBD 动态刚体网格 | 一个 VBD 动态刚体网格 | 一致 |
| latch | 一个 VBD 动态刚体网格 | 一个 VBD 动态刚体网格 | 一致 |
| latch 耦合 | `plug -> latch` 单转动副，铰轴 `-X` | `plug -> latch` 单转动副，铰轴 `-X` | 一致 |
| 回弹 PD | `target_pos=0`、`ke=0.15 N·m/rad`、`kd=0.03 N·m·s/rad` | 相同 | 一致 |
| 转角限位 | `[-0.2, 0.3] rad`，`limit_kd=1e-4` | 相同 | 一致 |
| 铰链类型 | `vbd:joint_is_hard=0`，非硬约束 | 相同 | 一致 |
| plug 根部 | `world -> plug` 的 D6；平动自由、转动锁定 | `RM75 mount -> plug` 的顺从 D6；平动限位 ±0.5 mm、转动限位 ±1° | 不同，RM75 必需 |
| 全局求解 | 仅 `SolverVBD` | MJWarp 机械臂 + VBD connector 的 staggered proxy 耦合 | 不同，RM75 必需 |
| socket / plug / latch 碰撞表示 | 三个 RJ45 网格均以 SDF cooking 参与 VBD 接触 | 三个网格均由 VBD builder hook 注入同一 connector world；socket 为静态 256³ SDF，plug/latch 为动态 128³ SDF | 已对齐；USD socket 仅保留可视化 |
| plug 数值密度 | `1e6 kg/m³` | 正常 RM75 任务 `1000 kg/m³` | 有意不同：RM75 使用物理质量而非官方的数值稳定化质量 |
| 刚体接触 | `rigid_contact_hard=False` | `rigid_contact_hard=False` | 已对齐；hard-contact 实测会抑制 latch 转动并把载荷传到 plug/D6 |
| cable | VBD rod；前 4 段为运动学段，通过同步函数跟随 plug | plug 尾部有刚性 strain-relief，余下为 VBD rod，首段通过固定关节连接 plug | 不同，RM75 线缆物理化改造 |

因此，当前任务中看到的 latch “弯折”是**刚体绕铰链转动**，而不是网格/FEM
连续弯曲。它与官方例子的锁扣机制和参数相同；额外的 RM75 D6、机械臂、线缆、
接触表示会改变实际载荷及进入过程，这是预期的系统级差异。

运行时 `rj45_plug_root_fixed` 是历史标签；默认 `plug_root_joint_mode="d6"` 时它
实际上是顺从 D6 关节，而不是固定焊接关节。夹爪与 plug/latch 的直接碰撞被过滤，
plug 由该 D6 安装关系保持，避免两个跨求解器刚性约束同时作用而失稳。

资产来源也已核对：`assets/runtime/rj45/rj45_plug.usd` 是项目 vendor 的同一官方
RJ45 USD 副本（记录 SHA-256：`50c95bcf...9de4b4fa`）；导出的 plug/latch 网格保留
官方 `/World/Plug`、`/World/Latch` 的相对几何与坐标关系。

## 启动官方交互 Viewer

以下命令必须作为一个完整块执行。`uv run --directory` 会切换 Newton 项目环境，
所以探针脚本必须使用绝对路径；相对 `scripts/...` 会被错误地解析到外部 Newton
仓库内。

```bash
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl

uv run --directory /home/gtk/newton_rm75_ws/external/newton python /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl/scripts/12_official_rj45_contact_force_probe.py --viewer gl --report-path /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl/logs/official_rj45_contact_force_probe.json --log-every 30
```

用平移 gizmo 将 plug 推向 socket。对于本项目的 smoke 脚本，直接关闭 Newton Viewer
窗口即会停止 rollout 并立刻写出当前的部分 JSON；无需等待设定步数。

## 可复现的官方锁扣偏转测试

该非交互测试使用**未修改的官方 gizmo PD 弹簧**（`50 N/m`、`10 N·s/m`），依次执行
接近、保持、撤回。它验证官方锁扣会在接触下绕铰链转动；不是 RM75 的指定位置控制测试。

```bash
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl

uv run --directory /home/gtk/newton_rm75_ws/external/newton python /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl/scripts/12_official_rj45_contact_force_probe.py --viewer null --num-frames 540 --scripted-insertion --scripted-approach-distance-m 0.030 --scripted-approach-frames 180 --scripted-hold-frames 180 --scripted-withdraw-frames 180 --report-path /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl/logs/official_rj45_latch_pd_bend_probe.json --log-every 30
```

2026-07-27 的实测表明：socket--latch 接触期间，锁扣相对转角达到
`-0.1488 rad`（8.53°）；插入后保持时回弹并松弛到 `-0.0142 rad`；撤回时又与
socket 重新啮合，体现预期的保持/防脱行为。请查看报告的
`latch_rotation_summary`、`scripted_phase` 与 `socket_latch` 字段。

## 力报告

`logs/official_rj45_contact_force_probe.json` 按渲染帧写入数据。对
`socket_plug` 和 `socket_latch`，均记录：

- `normal_sum_n`：该帧内各 VBD 子步平均后的法向接触力标量和；
- `tangent_sum_n`：相应切向接触力标量和；
- `normal_resultant_n` / `tangent_resultant_n`：世界坐标系下的合力向量；
- `normal_peak_n` / `tangent_peak_n`：该帧单个接触点的最大力。

法向力正值表示 socket 对 plug 或 latch 的压缩接触。官方例子使用 `mu=0`，因此
切向力应接近零。

项目的 `socket_latch_contact_summary()` 对每个接触点先计算有符号投影
`f_n = f·n`，记录法向幅值 `|f_n|`，并以 `f_t = f - f_n n` 计算切向残差。这样无论
Newton 给出的 contact pair 法线朝哪一侧，`normal_n` 都可作为无符号压力阈值，而
`tangent_n` 不会因法线符号反转被虚假放大。

## 锁扣模型的范围

官方例子将 latch 建模为**转动副上的刚体**，并非 FEM、布料或连续可变形弹片。其
被动回弹参数为 `target_ke=0.15 N·m/rad`、`target_kd=0.03 N·m·s/rad`，转角限位为
`[-0.2, 0.3] rad`。RM75 工程复制这一“一个网格、一个铰链”的拓扑和参数；如果需要
连续网格弯曲，需要另行实现多段关节或梁模型，不能把它当作官方例子已有功能。

## RM75：1.03× 仅宽度 SDF 的安装座阻抗锁扣循环

必须区分两条驱动链，不能在同一回合叠加：

- **官方基准**：`world -> plug` 自由 D6，官方 gizmo 的 `50 N/m, 10 N·s/m`
  世界坐标 PD 是唯一驱动器。使用上文的 `scripts/12_official_rj45_contact_force_probe.py`。
- **RM75 插入**：RM75 IK/关节控制驱动 mount，`mount -> plug` 的顺从 D6 传递载荷。
  teacher 累积 mount 的 socket 轴目标；“命令深度 − 实际深度”是隐式接触量。此模式
  **不**向 VBD plug 额外施加官方 gizmo PD，否则两个控制器会争夺同一 plug 并制造振荡。

`--teacher-cycle-official-pd-drive` 因此默认关闭，只保留作历史兼容诊断；它不是 RM75
锁扣循环的选项。

当前推荐基线只给 socket 的 mesh-local X 宽度留 `1.03×` 迁移容差，即报告中的
`socket_local_scale=[1.03, 1.0, 1.0]`。mesh-local Y 是插入深度轴并映射到世界 Z；
mesh-local Z 决定 latch 上方压缩间隙。二者均保持官方 `1.0`，所以既不改变世界 Z
高度/腔深，也不放大卡扣压下间隙。预插入 anchor 使用“朝机械臂侧 1 mm”的专用文件，
运行期再沿同一方向加入
`1.1 mm` cavity bias。两者共同减少 plug 靠近机械臂侧内壁时的横向偏置，不能在接近
socket 后再突然施加世界坐标系横推。

当前从 socket/plug 几何量得的物理腔深为 `11.2319 mm`；其中可用深度为
`9.2319 mm`，超过 `11.2319 mm` 属于 through-bottom 安全失败。锁扣 smoke 额外采用
**最终命令深度边界** `10.0 mm`：它不定义 latch 接触或任务 success，只防止 scripted
teacher/官方式 PD 将目标继续推进到腔底。

### 2026-07-29 接触模式、质量与尺度对照

以下各行都使用完整 RM75→gripper→D6→plug/latch/socket 场景；只改变表中参数。

| 报告 | socket local scale | plug 质量 | 子步 | approach 最小 latch 角 | latch 接触步 | 结果 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `logs/sdf103_soft_vbd_latch_cycle_9p1mm.json` | `[1.03,1,1.03]` | 5.14 g | 6 | −0.11437 rad，但直接 latch 接触为 0 | 0 | 旧角度 fallback 误放行后穿底；不能作为卡扣证据。 |
| `logs/sdf104_soft_vbd_latch_cycle_9p1mm_strict_20260729.json` | `[1.04,1,1.04]` | 5.14 g | 6 | −0.11283 rad | 546 | 峰值 latch 力 245.9 N，plug 被弹出；严格状态机不再放行撤回。 |
| `logs/sdf104_soft_vbd_density1e5_latch_cycle_9p1mm_20260729.json` | `[1.04,1,1.04]` | 437.7 g | 6 | −0.03254 rad | 68 | 能到 9.60 mm，但质量过大、偏转不足。 |
| `logs/sdf104_soft_vbd_density1e4_substeps12_latch_cycle_9p1mm_20260729.json` | `[1.04,1,1.04]` | 44.46 g | 12 | −0.07728 rad | 392 | 稳定插入并保持 9.09 mm，但双横向放大使 latch 间隙过大。 |
| `logs/sdf104_width_only_soft_vbd_density1e4_substeps12_latch_cycle_9p1mm.json` | `[1.04,1,1.00]` | 44.46 g | 12 | 原始 −0.15331 rad；直接接触合格角 N/A | 0 | 2026-07-29 GUI 关闭时的当前文件：已到 9.156 mm，但全程 approach、未撤回；`pass=false`。原始转角不能替代直接接触证据。 |
| `logs/sdf103_width_only_soft_vbd_density1e4_substeps12_latch_cycle_9p1mm_strict.json` | `[1.03,1,1.00]` | 44.46 g | 12 | **−0.14637 rad** | 插入源 **1307**；撤回源 **248** | **组合证据 `PASS`**；有效插入源证明直接接触偏转和 hold 回弹，0.1 N 精搜源证明 `39.05 N` 失去保持、`39.92 N` 完整退出。 |
| `logs/sdf103_width_only_soft_vbd_density1e4_substeps12_latch_cycle_9p1mm_gui_evidence.json` | `[1.03,1,1.00]` | 44.46 g | 12 | 原始 −0.14597 rad；直接接触合格角 N/A | 0 | Viewer 在 2873 步关闭，关闭即落盘有效；严格模式未撤回，`pass=false`。 |
| `logs/sdf103_width_only_soft_vbd_density1e4_substeps12_latch_cycle_9p1mm_gui_withdraw_probe.json` | `[1.03,1,1.00]` | 44.46 g | 12 | 原始 −0.15258 rad；直接接触合格角 N/A | 0 | 显式诊断探针完成 180 hold + 360 撤回，最终 8.704 mm、未拉出；因 Viewer 直接 pair 遥测仍为 0，总 `pass=false`，不能单独归因于 latch 阻挡。 |

1.03 推荐行的入口偏转为 8.63°，与官方探针的 8.53°接近；直接 latch 法向力峰值
10.338 N。hold 末回弹到 `−0.02653 rad`；撤回 360/360 步均存在 socket--latch
直接接触。撤回目标累计 3 mm，但 plug 最终仍保持 8.633 mm 深，因而同时满足
直接受压偏转、回弹、撤回再啮合和 retention 四层证据。该回合没有启用角度诊断
拔出开关，总判定也不依赖旧 fallback。

GUI 的物理轨迹显示相近的 8.36–8.74° 原始偏转，但本机 Viewer 回合没有暴露直接
socket--latch pair force；这与 headless 的 2151 个直接接触样本不一致。因此 GUI 用于
观察和验证关闭落盘，严格 headless 报告用于最终接触验收。诊断 GUI 已明确执行完整拔出
并保持 8.704 mm，但其 Markdown 有意标为 `EXECUTED, BLOCKING NOT PROVEN`，避免把
“未拉出”在缺少直接再啮合遥测时错误归因给 latch。

当前 1.04 GUI 文件只证明 hinge 相对转角达到 8.78°，不证明该角由 socket 入口压缩
造成：严格配对后的 `socket_latch_contact_steps=0`，而且状态机没有获得
contact→deflection→release 序列，所以没有进入 hold/withdraw。此前基于宽泛接触计数或
角度 fallback 得到的“通过”结论已经撤销；旧日志可用于回归诊断，不能作为最终验收证据。
当前问题不能仅归因于下压力不足：碰撞对配置确实存在，但该轨迹没有报告直接
socket--latch 接触。后续尺度试验只改 mesh-local X 宽度，不改世界 Z、插入轴尺度或
latch 间隙轴。

### SDF 内腔平整性

当前 socket 保留原始三角网格作为可视化几何（不改变 CAD 尺寸或装配间隙）。开启
`--socket-sdf-collision` 后，socket 使用 `256` 分辨率、内/外窄带 `±4 mm`、padding
`2 mm` 的 SDF；同时 plug 与 latch 使用官方例子的 SDF recipe（`128` 分辨率、窄带
`±4 mm`、margin `2 mm`）。这消除了此前“socket 是 SDF、latch 是三角网格”的混合接触：
锁扣尖端跨三角形时法线跳变会形成非物理的铰链冲量和弹出。它不改变可视 mesh、CAD
尺寸、装配间隙或官方 `0.15/0.03` 锁扣 PD；屏幕仍可能显示原 mesh 的低多边形外观。

锁扣循环 probe 在任一环境终止后会保存该步的 pre-reset transition trace 并停止，避免
DirectRLEnv 自动 reset 后将旧的官方 PD 目标施加到新回合，错误制造连续穿底或 NaN。

### 1.03× 仅宽度 soft-contact 可复现自动化命令

以下命令仅使用
`rigid_pd` 单刚体、单铰链锁扣，不使用已废弃的 `flex3_beam`。自动化验收以
`--visualizer none` 为准，避免把“画面看似插入”误当成直接接触、回弹和抗拔证据。

```bash
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl

/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python scripts/08_smoke_rl_env.py \
  --stage insertion \
  --teacher \
  --steps 3000 \
  --num-envs 1 \
  --visualizer none \
  --num-substeps 12 \
  --socket-sdf-collision \
  --socket-width-scale 1.03 \
  --no-connector-rigid-contact-hard \
  --root-raw-feedback \
  --plug-density-kg-m3 10000 \
  --reset-anchors-path assets/runtime/rl/reset_anchors_sdf111_arm_side_1mm.json \
  --teacher-cavity-bias-toward-robot-m 0.0011 \
  --teacher-target-depth-m 0.0091 \
  --teacher-final-insertion-depth-limit-m 0.010 \
  --teacher-latch-cycle \
  --teacher-cycle-contact-deflection-force-n 1.0 \
  --teacher-cycle-contact-deflection-hold-steps 3 \
  --teacher-cycle-contact-release-force-n 0.5 \
  --teacher-cycle-contact-release-hold-steps 3 \
  --teacher-cycle-hold-steps 180 \
  --teacher-cycle-withdraw-steps 360 \
  --teacher-cycle-withdraw-clearance-m 0.003 \
  --teacher-cycle-withdraw-max-step-m 0.00005 \
  --teacher-cycle-deflection-angle-rad -0.10 \
  --teacher-cycle-hold-angle-rad -0.0142 \
  --teacher-cycle-hold-angle-tolerance-rad 0.01 \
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
  --teacher-near-mouth-start-depth-m -0.003 \
  --teacher-near-mouth-xy-half-extent-m 0.0004 \
  --teacher-near-mouth-xy-hold-steps 12 \
  --teacher-near-mouth-lateral-step-m 0.00005 \
  --teacher-near-mouth-rotation-step-rad 0.00025 \
  --teacher-contact-approach-depth-m -0.001 \
  --teacher-contact-max-insertion-step-m 0.00005 \
  --teacher-force-soft-n 8 \
  --teacher-force-retreat-n 15 \
  --teacher-force-retreat-step-m 0.0002 \
  --teacher-force-retreat-steps 6 \
  --report-file logs/RJ45锁扣抗拔力测试/复现输出/自动化单回合/report.json
```

`logs/sdf103_width_only_soft_vbd_density1e4_substeps12_latch_cycle_9p1mm_strict.*`
现在是“有效插入源 + 完整拔出源”的权威组合证据，**不要**再把单次仿真直接输出到该文件名，
否则会覆盖组合结论。单次自动化或 GUI 观察统一写入上面的中文分层目录。

若要观察并从启动一直记录到手动关闭 Newton GUI，把 `--visualizer none` 改为
`--visualizer newton`，并把报告名改成独立文件，例如
`logs/RJ45锁扣抗拔力测试/复现输出/GUI观察回合/report.json`。
关闭 Viewer 后脚本会以 `early_stop_reason="newton_viewer_closed"` 停止，并自动写出：

- 同名 JSON：逐步 `latch_cycle_trace`；
- `*_latch_evidence.md`：直接接触弯折、撤回和 retention 的分层结论；
- `*_latch_angle.png`：latch 角度、socket--latch 法向力、插入深度三联图。

也可对已有 JSON 补生成 Markdown/PNG：

```bash
/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python \
  scripts/13_render_latch_cycle_evidence.py \
  logs/RJ45锁扣抗拔力测试/复现输出/自动化单回合/report.json
```

严格状态机默认只在直接 contact→deflection→release 后执行撤回。若直接 pair 遥测为 0，
但需要明确执行一次诊断性拔出，可在完整命令中额外加入：

```text
--teacher-cycle-angle-sequence-withdraw-probe
```

该显式诊断选项要求先持续达到 `-0.10 rad`，随后回弹至少 50%，且实际深度不少于
8 mm，才允许进入 hold/withdraw。它只负责“确实尝试拔出”，不会把角度变化伪装成
直接 socket--latch 接触，也不会绕过总验收中的 direct-contact/re-engagement 判据。

### 参数说明

| 参数（值） | 作用与取值理由 |
| --- | --- |
| `--stage insertion`、`--teacher`、`--steps 3000`、`--num-envs 1` | 仅运行单环境 scripted teacher，3000 步覆盖接近、保持、撤回和撤回后观察；不是 PPO 训练。 |
| `--visualizer none` | 关闭 Viewer，以自动化时序运行完整周期；这是当前权威验收模式。观察时可改为 `newton`，但必须单独复核其 JSON。 |
| `--num-substeps 12` | 60 Hz 控制周期不变，每周期使用 12 个 VBD 子步解析入口接触，降低 6 子步时对 GPU 接触顺序敏感的单步冲击。 |
| `--socket-sdf-collision`、`--socket-width-scale 1.03` | 使用静态 256³ socket SDF，只把 mesh-local X 宽度设为 1.03；mesh-local Y（世界 Z/插入深度）和 mesh-local Z（latch 压缩间隙）均保持 1.0。 |
| `--no-connector-rigid-contact-hard` | 显式选择与官方 example 相同的 VBD soft rigid-contact。当前任务默认已经是 `False`，命令仍显式写出，便于日志自描述和防止旧配置覆盖。 |
| `--root-raw-feedback` | 启用已验证的 plug-root 未平滑 socket 接触反力回注；不回传 D6 内部约束力。 |
| `--plug-density-kg-m3 10000` | smoke-only 数值稳定化质量，实际 plug 约 44.46 g。5.14 g 基线会被 150–246 N 入口冲击弹飞；官方 `1e6` 对应约 4.45 kg，又超过本 RM75 挂载驱动的合适范围。此值仅用于 latch 周期复现，不修改 PPO 默认 `1000 kg/m³`。 |
| `--reset-anchors-path ...sdf111_arm_side_1mm.json`、`--teacher-cavity-bias-toward-robot-m 0.0011` | 使用朝机械臂侧偏 1 mm 的健康 IK anchor，并在同方向补 1.1 mm 内腔 bias，以改善后侧内壁对齐。 |
| `--teacher-target-depth-m 0.0091` | 普通 teacher 的任务目标深度；**不**用于判断 latch 是否接触或弯折。 |
| `--teacher-final-insertion-depth-limit-m 0.010` | 最终命令深度边界，默认 10.0 mm。它将 clamp 普通 teacher 目标和官方 PD target；到达该物理深度后不再附加下压命令。当前物理腔深 11.2319 mm，因而保留约 1.23 mm 腔底余量。 |
| `--teacher-latch-cycle` | 启用接近 → 保持 → 沿 socket 轴撤回的三阶段验收；阶段转换以 socket--latch 的物理事件为准，而非固定深度。 |
| `--teacher-cycle-contact-deflection-force-n 1.0`、`--teacher-cycle-contact-deflection-hold-steps 3` | socket--latch 法向载荷至少 1 N，且 latch 相对角达到 `-0.10 rad`，连续 3 个已求解步才确认“锁扣受压偏转”。这是进入锁扣状态机的首个物理证据。 |
| `--teacher-cycle-contact-release-force-n 0.5`、`--teacher-cycle-contact-release-hold-steps 3` | 已确认偏转后，socket--latch 法向载荷连续 3 步降至 0.5 N 以下（或接触对消失）才判定已越过入口台肩，并切换至保持。它避免在 latch 尚顶住入口时过早冻结 PD。 |
| `--teacher-cycle-hold-steps 180` | 深插入后保持 180 步，给被动 latch PD 回弹至保持角的时间。 |
| `--teacher-cycle-withdraw-steps 360`、`--teacher-cycle-withdraw-clearance-m 0.003`、`--teacher-cycle-withdraw-max-step-m 0.00005` | 仅沿 socket 外法线、最多撤 3 mm；50 μm/步限制撤回冲击，检查锁扣能否再啮合而不是大行程拉脱。 |
| `--teacher-cycle-deflection-angle-rad -0.10` | 接近阶段判定“受压偏转”的目标负角，约 −5.7°；只用于验收记录，不直接把 latch 强制设角。 |
| `--teacher-cycle-hold-angle-rad -0.0142`、`--teacher-cycle-hold-angle-tolerance-rad 0.01` | 保留官方 probe 的绝对回弹角对照。总验收同时接受几何无关的回弹判据：hold 末绝对偏转不超过入口峰值的 50%，且撤回时必须直接重啮合。推荐报告从 −0.15057 rad 回弹到 −0.02653 rad。 |
| 安装座阻抗推进 | latch-cycle 在未显式给出 `--teacher-accumulate-axial-command` 时也会自动启用该模式，但**仅在** XY/姿态入窗且 plug 已到 mouth 上方 1 mm (`--teacher-contact-approach-depth-m`) 后才开始累积 **mount** 的轴向目标；自由空间继续使用原单步 resolved-rate IK，避免初始位置误差 wind-up。进入该近口区后，本 smoke 才将 IK 关节目标从“当前关节 + 单步 Δq”改为**持久目标 + Δq**。因此被阻挡的 plug 会留下真实的 arm PD/D6 位置误差，而不会每步被清零。PPO 保持原有单步 resolved-rate 语义。到达最终命令深度、力上限或退让条件时停止累积。latch 的转角只作为物理观测，绝不用于对 plug 施加第二个 PD。 |
| 无直接接触遥测时的角度观察 | 默认模式下，`latch <= -0.05 rad` 且无直接接触时仅记录 `angle_deflection_without_contact_observed=true`，不控制 phase；报告固定给出 `angle_deflection_fallback_used=false` 和 `angle_deflection_fallback_controls_phase=false`。只有显式加入 `--teacher-cycle-angle-sequence-withdraw-probe` 才允许角度序列启动诊断撤回，而且总验收仍要求直接接触。 |
| `--teacher-cycle-retention-min-depth-m 0.008` | 撤回后的保持判据：仍至少 8 mm 深时才允许认定锁扣保持。 |
| `--teacher-max-insertion-step-m 0.0003`、`--teacher-max-lateral-step-m 0.0003`、`--teacher-max-rotation-step-rad 0.001` | 常规近端笛卡尔动作上限：轴向/横向 0.3 mm，姿态 1 mrad。 |
| `--teacher-far-*`、`--teacher-mid-*` | 口部较远时允许较快对准（1.5 mm、5 mrad），1–5 mm 区间收敛到 0.5 mm、2 mrad，提高吞吐而不牺牲近口精度。 |
| `--teacher-xy-cavity-half-extent-m 0.001`、`--teacher-xy-hold-steps 5` | 普通内腔 XY 安全窗 ±1 mm，连续 5 步稳定才推进。 |
| `--teacher-near-mouth-*` | 最后 3 mm 强化为 XY ±0.4 mm、连续 12 步；横向每步最多 50 μm、姿态最多 0.25 mrad。它用于抑制触唇后的横摆和插入爆振。 |
| `--teacher-contact-approach-depth-m -0.001`、`--teacher-contact-max-insertion-step-m 0.00005` | 距 mouth 1 mm 后将轴向推进收紧至 50 μm/步。 |
| `--teacher-force-soft-n 8`、`--teacher-force-retreat-n 15`、`--teacher-force-retreat-step-m 0.0002`、`--teacher-force-retreat-steps 6` | 8 N 起软化推进；达到 15 N 时每次退 0.2 mm、最多 6 步，再重对准，防止唇口接触变成硬顶。 |
| `--report-file logs/RJ45锁扣抗拔力测试/复现输出/自动化单回合/report.json` | 单次自动化输出；检查 `teacher_latch_cycle_acceptance`、`latch_rotation_summary`、`latch_cycle_trace` 与 `contact_pair_diagnostics`。终止帧的 retention 深度来自 pre-reset transition，避免 DirectRLEnv 自动 reset 覆盖真实撤回结果；同时自动生成同名 `_latch_evidence.md` 和 `_latch_angle.png`，且不会覆盖权威组合证据。 |

`teacher_latch_cycle_acceptance` 仅当报告同时满足以下条件才通过：接近阶段出现
socket--latch 的合格法向受压和负向偏转；随后该接触载荷卸载，且实际深度已进入
8 mm 卡止区，才允许进入 hold；保持时满足官方绝对角对照或相对峰值回弹 50% 判据；
反向加载时 socket--latch 再啮合；最终 pre-reset 深度仍不少于 8 mm。深度只是释放后的
安全/卡止区门槛，不能替代直接接触触发。进入 hold 时同时冻结当前 RM75 关节目标并清空
动作 EMA，避免把入口阶段储存的推力带入回弹期。`flex3_beam` 已废弃；本协议只使用与
官方一致的单刚体、单铰链拓扑。

### 固定复现流程：从已插入状态执行 10 N → 1 N → 0.1 N 抗拔搜索

该流程只完整插入一次。插入并保持结束后保存 Newton 父状态、机器人关节状态以及
耦合 MJWarp/VBD 求解器可恢复状态；后续每一级搜索都从同一个
`已插入状态.npz` 启动。恢复验收要求连续 3 步的插入深度和 latch 角不跳变。
本次实测为 `8.733 mm` 和 `−0.01893 → −0.01890 rad`。

所有撤回动作只沿 socket 轴，`socket-width-scale=1.03` 也只改变 mesh-local X；
没有改变世界 Z 初始高度、插入轴尺度或 latch 上方间隙。目标力是控制器设定值，
最终阈值以 `gripper_axial_force_n` 的真实夹爪轴向反馈为准。

先建立已插入快照：

```bash
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl

/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python scripts/08_smoke_rl_env.py \
  --stage insertion --teacher --steps 4000 --num-envs 1 --visualizer none \
  --num-substeps 12 --socket-sdf-collision --socket-width-scale 1.03 \
  --no-connector-rigid-contact-hard --root-raw-feedback \
  --plug-density-kg-m3 10000 \
  --reset-anchors-path assets/runtime/rl/reset_anchors_sdf111_arm_side_1mm.json \
  --teacher-cavity-bias-toward-robot-m 0.0011 \
  --teacher-target-depth-m 0.0091 \
  --teacher-final-insertion-depth-limit-m 0.010 \
  --teacher-latch-cycle \
  --teacher-cycle-contact-deflection-force-n 1.0 \
  --teacher-cycle-contact-deflection-hold-steps 3 \
  --teacher-cycle-contact-release-force-n 0.5 \
  --teacher-cycle-contact-release-hold-steps 3 \
  --teacher-cycle-hold-steps 180 \
  --teacher-cycle-withdraw-steps 300 \
  --teacher-cycle-withdraw-clearance-m 0.030 \
  --teacher-cycle-withdraw-max-step-m 0.0001 \
  --teacher-cycle-deflection-angle-rad -0.10 \
  --teacher-cycle-hold-angle-rad -0.0142 \
  --teacher-cycle-hold-angle-tolerance-rad 0.01 \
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
  --teacher-near-mouth-start-depth-m -0.003 \
  --teacher-near-mouth-xy-half-extent-m 0.0004 \
  --teacher-near-mouth-xy-hold-steps 12 \
  --teacher-near-mouth-lateral-step-m 0.00005 \
  --teacher-near-mouth-rotation-step-rad 0.00025 \
  --teacher-contact-approach-depth-m -0.001 \
  --teacher-contact-max-insertion-step-m 0.00005 \
  --teacher-force-soft-n 8 \
  --teacher-force-retreat-n 15 \
  --teacher-force-retreat-step-m 0.0002 \
  --teacher-force-retreat-steps 6 \
  --teacher-cycle-progress-every 100 \
  --teacher-cycle-save-latched-snapshot \
    logs/RJ45锁扣抗拔力测试/已插入状态/已插入状态.npz \
  --teacher-cycle-stop-after-snapshot \
  --report-file \
    logs/RJ45锁扣抗拔力测试/已插入状态/插入证据/report.json
```

下列公共参数供三次搜索复用：

```bash
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl

PY=/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python
COMMON=(
  scripts/08_smoke_rl_env.py
  --stage insertion --teacher --num-envs 1 --visualizer none
  --num-substeps 12 --socket-sdf-collision --socket-width-scale 1.03
  --no-connector-rigid-contact-hard --root-raw-feedback
  --plug-density-kg-m3 10000
  --reset-anchors-path assets/runtime/rl/reset_anchors_sdf111_arm_side_1mm.json
  --teacher-cavity-bias-toward-robot-m 0.0011
  --teacher-target-depth-m 0.0091
  --teacher-final-insertion-depth-limit-m 0.010
  --teacher-latch-cycle --teacher-cycle-hold-steps 180
  --teacher-cycle-withdraw-clearance-m 0.030
  --teacher-cycle-withdraw-max-step-m 0.0003
  --teacher-cycle-retention-min-depth-m 0.008
  --teacher-cycle-withdraw-force-gain 10
  --teacher-cycle-withdraw-arm-kp-scale 10
  --teacher-cycle-progress-every 10
  --teacher-cycle-stop-on-mouth-exit
  --teacher-cycle-load-latched-snapshot
  logs/RJ45锁扣抗拔力测试/已插入状态/已插入状态.npz
)
```

10 N 粗搜先覆盖 `0–100 N`；该回合在 400 步内得到真实拉力下界 `17.54 N`。
随后同样以 10 N 大步长快速加载一次，确认释放位于真实 `30–40 N` 区间：

```bash
"$PY" "${COMMON[@]}" \
  --steps 400 --teacher-cycle-withdraw-steps 400 \
  --teacher-cycle-withdraw-force-ramp-start-n 0 \
  --teacher-cycle-withdraw-force-ramp-max-n 100 \
  --teacher-cycle-withdraw-force-step-n 10 \
  --teacher-cycle-withdraw-force-step-hold-steps 30 \
  --report-file \
    logs/RJ45锁扣抗拔力测试/分级搜索/10牛粗搜/report.json

"$PY" "${COMMON[@]}" \
  --steps 300 --teacher-cycle-withdraw-steps 300 \
  --teacher-cycle-withdraw-force-ramp-start-n 90 \
  --teacher-cycle-withdraw-force-ramp-max-n 100 \
  --teacher-cycle-withdraw-force-step-n 10 \
  --teacher-cycle-withdraw-force-step-hold-steps 1 \
  --report-file \
    logs/RJ45锁扣抗拔力测试/分级搜索/10牛快速定位/report.json
```

1 N 精搜：

```bash
"$PY" "${COMMON[@]}" \
  --steps 420 --teacher-cycle-withdraw-steps 420 \
  --teacher-cycle-withdraw-force-ramp-start-n 30 \
  --teacher-cycle-withdraw-force-ramp-max-n 40 \
  --teacher-cycle-withdraw-force-step-n 1 \
  --teacher-cycle-withdraw-force-step-hold-steps 30 \
  --report-file \
    logs/RJ45锁扣抗拔力测试/分级搜索/1牛精搜/report.json
```

0.1 N 精搜：

```bash
"$PY" "${COMMON[@]}" \
  --steps 420 --teacher-cycle-withdraw-steps 420 \
  --teacher-cycle-withdraw-force-ramp-start-n 37.0 \
  --teacher-cycle-withdraw-force-ramp-max-n 38.0 \
  --teacher-cycle-withdraw-force-step-n 0.1 \
  --teacher-cycle-withdraw-force-step-hold-steps 30 \
  --report-file \
    logs/RJ45锁扣抗拔力测试/分级搜索/0.1牛精搜/原始撤回/report.json
```

搜索回合本身只包含 withdraw 时序，因此用插入快照的来源报告合并生成最终证据，
避免把“撤回日志中没有 approach 帧”误判成 latch 未发生入口偏转：

```bash
/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python \
  scripts/13_render_latch_cycle_evidence.py \
  logs/RJ45锁扣抗拔力测试/分级搜索/0.1牛精搜/原始撤回/report.json \
  --insertion-report \
    logs/RJ45锁扣抗拔力测试/已插入状态/插入证据/report.json \
  --output-report \
    logs/RJ45锁扣抗拔力测试/分级搜索/0.1牛精搜/最终证据/report.json
```

刷新根目录下的权威组合证据时使用同一组源数据。该命令还会生成单独的
`*_latch_insertion_window.png` 插入关键窗口图：

```bash
/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python \
  scripts/13_render_latch_cycle_evidence.py \
  logs/RJ45锁扣抗拔力测试/分级搜索/0.1牛精搜/原始撤回/report.json \
  --insertion-report \
    logs/RJ45锁扣抗拔力测试/已插入状态/插入证据/report.json \
  --output-report \
    logs/sdf103_width_only_soft_vbd_density1e4_substeps12_latch_cycle_9p1mm_strict.json
```

最终 0.1 N 回合在目标力级 `37.7 N` 时跨过 `8 mm` retention 边界：

| 事件 | 真实夹爪拉力峰值 | 墙钟时间 | 事件深度 |
| --- | ---: | ---: | ---: |
| 首次失去 8 mm 保持 | **39.05 N** | 22.51 s | 7.661 mm |
| 完全退出 socket 入口 | **39.92 N** | 26.24 s | −0.963 mm |

`39.05 N` 是当前参数下的动态抗拔阈值报告值；两位小数来自逐物理步真实反馈，
不代表模型、接触离散化和控制加载率的系统不确定度只有 `0.01 N`。最终合并证据为：

- `report.json`：插入来源证据加完整撤回逐步状态与力；
- `report_force_thresholds.json`：保持/退出事件及两位小数报告依据；
- `report_timeseries.csv`：墙钟时间、目标力、真实力、深度、latch 角；
- `report_latch_angle.png`：中文标题的力、角度、深度和接触时序图；
- `report_latch_evidence.md`：明确给出总目标 `PASS` 的中文证据摘要。
