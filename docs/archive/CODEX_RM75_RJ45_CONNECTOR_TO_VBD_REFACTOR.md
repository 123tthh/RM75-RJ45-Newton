# CODEX — RM75/RJ45 连接器接触迁移到 VBD 侧（重构任务契约）

> **目的.** 把 **plug + latch + socket 接触**从 MJWarp 侧迁到 VBD 侧（对齐官方 `example_contacts_rj45_plug.py` 的做法），
> 让连接器接触在 probe 已证明稳定的求解器上跑；手臂保留在 MJWarp，通过 **一根 gripper→plug 跨-entry 关节** 双向耦合。
> latch 恢复为**真铰链体**（revolute + 回弹弹簧，官方参数照抄），不再是焊死的刚体凸块。
>
> **读法.** 本契约 = 接口与任务顺序的唯一来源。与 `CODEX_RM75_RJ45_MJWARP_VBD_COUPLED_RL_BUILD_v2_VERIFIED.md` 冲突时，
> 本契约在"连接器归属 / 反力通道 / latch 机制"三点上覆盖它，其余沿用。
>
> **决策依据.** probe 已证明：同一套 plug/latch/socket 几何，**VBD 跑满 450 帧无 NaN，MJWarp 在 ~20 mm 深插入第 164 帧 non-finite**。
> 因此把连接器接触留在 MJWarp 是错配；本重构把它移到 VBD。代价集中在**一处**：gripper→plug 跨-entry 关节的双向反力，
> 从原来线缆的 0.5 N 装饰性通道变成承重的 F/T 通道（可达 ~45 N）。这是本重构唯一的高风险面，集中在 §G-COUP。

---

## 0. Agent 操作规则

1. 每个任务有 **接口契约 + 验收 gate**。gate 不过不进下一任务。
2. 所有 `newton/warp` import 仍隔离在 backend/hook 文件；env/reward/success/curriculum 不直接 import。
3. **不新造第二套耦合机制**：复用现有 `NewtonRj45CoupledManager` / `Rj45CoupledSolverCfg` / `Rj45ProxyMappingCfg` /
   `_clamp_rj45_proxy_feedback`，只**重指向**（cable-root → plug-root）与**重调参数**。
4. 小步提交，commit message 带任务 ID（TC.1…）。
5. 不在 CI 训练到收敛；smoke 规模 num_envs ≤ 8、scripted 插入 ≤ 450 帧。

---

## 1. 目标拓扑（before → after）

```
BEFORE（现状，会在深插入 NaN）
  MJWarp entry "robot":  arm(7) + gripper + plug_shape + latch_shape   ← plug/latch 焊在 mount_body
  VBD entry   "cable":   rod
  static:                socket
  跨-entry 关节:          mount_body(MJWarp) ── rj45_cable_root_fixed ──► rod_root(VBD)
  plug↔socket 接触:       MJWarp（← 病灶）
  latch:                 焊死刚体，无铰链、无弹簧，reward/success 不引用

AFTER（本重构）
  MJWarp entry "robot":  arm(7) + gripper                              ← 只剩手臂
  VBD entry   "connector": plug ─(revolute+spring)─ latch ─ rod        ← 连接器整体进 VBD
  static:                socket（VBD collision pipeline 算接触）
  跨-entry 关节:          mount_body(MJWarp) ── rj45_plug_root_fixed ──► plug(VBD)   ← 唯一跨-entry，承重 F/T
  intra-VBD 关节:         plug ── rj45_cable_root_fixed ──► rod_root    ← 原跨-entry 降为 intra-entry
  plug↔socket / latch↔socket 接触:  VBD（← probe 已证明稳）
  latch:                 真铰链体（官方机制），latch_angle 可入观测，success_v2 可选
```

**一句话**：连接器接触从"最不成熟的 SDF→MJWarp 深插入路径"搬到"probe 验证过的 VBD 路径"；
唯一跨-entry 关节从线缆根（装饰性 0.5 N）换成 plug 根（承重 ~45 N F/T）。

---

## 2. 全局不变量（本重构新增/修改；违反=缺陷）

| ID | 不变量 | 位置 | 依据 |
|----|--------|------|------|
| **INV-C1** | **plug、latch 是 VBD 动态体**，不再是 `mount_body` 上的 shape。 | `rod_scene_hook.py` | probe：VBD 稳、MJWarp 深插入 NaN。 |
| **INV-C2** | **latch = 独立 VBD 体 + revolute + 回弹弹簧**（`target_ke=0.15, target_kd=0.03, limit[-0.2,0.3], limit_kd=1e-4, vbd:joint_is_hard=0`，官方值）。绝不焊死。 | `rod_scene_hook.py` | 官方 latch 机制；焊死无法 snap/ratchet。 |
| **INV-C3** | **唯一跨-entry 关节是 `rj45_plug_root_fixed`**（parent=MJWarp gripper mount proxy，child=VBD plug）。cable-root 变 intra-VBD。 | `coupled_cfg.py` | 承重 F/T 通道单点化，便于验收/调参。 |
| **INV-C4** | **手腕 F/T 观测源 = `proxy_feedback_wrenches()` 里 plug-root 父体的 harvested wrench**，不是 MJWarp 手臂传感器。 | `env.py` | plug 进 VBD 后，MJWarp 手臂已读不到连接器接触；只有该反馈携带插入反力。 |
| **INV-C5** | **plug-root 反馈钳制 = 60 N / 6 N·m**（>45 N 终止阈 + 裕度），contact 反馈保留给其他 proxy 体。绝不再用 0.5 N。 | `coupled_cfg.py` / `env_cfg.py` | 0.5 N 会把插入反力掐没，F/T 变假。 |
| **INV-C6** | **连接器接触在 VBD 侧**：plug/socket/latch 的 `mu>0`（0.3 量级，产生真实插入力→F/T），`kd=0` 可留（VBD 位置级稳）。 | `rod_scene_hook.py` | mu=1e-4 使 F/T 形同虚设；VBD 不需要接触阻尼。 |
| **INV-C7** | **socket 静态 shape 对 connector entry 可见**（`include_static_shapes=True` 已在，验证 socket 在其列）。 | `env_cfg.py` | 否则 VBD 算不到 plug-socket 接触。 |

---

## 3. 任务分解（依赖序）

### TC.1 — plug 建为 VBD 体（从 mount_body shape 摘出）  *(INV-C1)*
`rod_scene_hook.py`，改 `_inject_cable_bearing_plug`：

- 现状：`plug_shape = builder.add_shape_mesh(mount_body, mesh=plug.obj, xform=body_to_plug, cfg=connector_cfg, ...)`。
- 改为：
  ```
  plug_body = builder.add_link(xform=wp.transform(*plug_world_xform), label=f"rj45_plug_env_{world_idx}")
  plug_shape = builder.add_shape_mesh(plug_body, mesh=plug.obj, xform=identity, cfg=connector_cfg, ...)
  ```
  其中 `plug_world_xform` = `mount_body` 世界位姿 ∘ `MOUNT_TO_PLUG_XYZW`（保持 plug 现在的物理位置不变）。
- plug body label 必须能被 connector entry 的 body pattern 命中（见 TC.6）。
- 真实密度：`connector_cfg.density=1000`（已是）；**不取消 plug 重力**（手臂经 plug-root 关节托住它）。

**Accept (G-C1):** 单 world 构建后，plug 是独立 body（`body_count` +1/env），plug shape 挂在 plug body 上、
不在任何 robot body 的 `body_shapes` 里；plug 世界位姿与重构前一致（±1e-4 m）。

### TC.2 — latch 建为 VBD 铰链体（官方机制照抄）  *(INV-C2)*
- 现状：latch 是 `add_shape_mesh(mount_body, latch.obj, xform=latch_local, ...)`（焊死）。
- 改为独立体 + revolute：
  ```
  latch_body  = builder.add_link(xform=latch_world_xform, label=f"rj45_latch_env_{world_idx}")
  latch_shape = builder.add_shape_mesh(latch_body, mesh=latch.obj, xform=identity, cfg=connector_cfg, ...)
  rev = builder.add_joint_revolute(
      parent=plug_body, child=latch_body,
      axis=<plug-local hinge axis>,                 # 官方 = 插头局部 -X；须按你 plug 实际朝向确认
      parent_xform=wp.transform(latch_relative, quat_identity()),   # 复用现有 latch_relative 偏移
      child_xform=identity,
      target_ke=0.15, target_kd=0.03,
      limit_lower=-0.2, limit_upper=0.3, limit_kd=1.0e-4,
      collision_filter_parent=True,
      custom_attributes={"vbd:joint_is_hard": 0},
  )
  builder.add_articulation([rev])   # 或并入 plug 的 articulation
  ```
- **hinge 轴方向必须在 plug-local 帧内正确**：官方是 plug-local −X；你的 plug 由 gripper 定向，须从 `latch.obj` 相对 `plug.obj`
  的实际几何确认（写 TODO，用 GUI Show Joints 目视 latch 绕正确轴摆）。轴错=latch 朝错误方向弯。

**Accept (G-C2):** GUI Show Joints 下 latch 有一个 revolute；scripted 插入时 latch 角从 rest 被压到负角（内偏）、
出锁槽后弹回 rest（正/锁止角）；无弹簧则报错。复现 probe 里 0.009→0.118 rad 那条回弹曲线。

### TC.3 — gripper→plug 跨-entry fixed 关节（承重 F/T 通道）  *(INV-C3, INV-C4, INV-C5)*
这是本重构的**心脏**。

- 新增 fixed 关节，**label = `rj45_plug_root_fixed`**：
  ```
  plug_root = builder.add_joint_fixed(
      parent=mount_body,            # MJWarp gripper mount（作为 VBD proxy 暴露）
      child=plug_body,              # VBD plug
      parent_xform=wp.transform(*MOUNT_TO_PLUG_XYZW),   # 与现有 plug 放置一致
      child_xform=identity,
      label="rj45_plug_root_fixed",
  )
  ```
- 原 `rj45_cable_root_fixed` **改为 plug→rod**（intra-VBD，见 TC.4），不再挂 mount_body。
- proxy 映射 destination 从 cable-root 逻辑改为 plug-root（TC.6）。

**Accept (G-C3):** `_validate_no_cross_entry_proxy_joints` 只放行 `rj45_plug_root_fixed` 这一根跨-entry 关节；
cable-root 因两端都在 connector entry 而自动合法；构建不抛 "Unsupported cross-entry joint"。

### TC.4 — cable 重锚到 plug tail（跨-entry 降为 intra-entry）  *(INV-C3)*
- 现有 `reanchor_cable_to_plug_tail` 逻辑保留；`rj45_cable_root_fixed` 的 parent 从 `mount_body` 改为 `plug_body`
  （parent_xform 相应改为 plug-local 的 tail 偏移）。
- 结果：cable root 两端(plug、rod)都在 connector entry → intra-VBD，无需跨-entry 特判。

**Accept (G-C4):** cable root 关节 parent=plug_body；线缆仍从 plug 尾部垂下、受重力、不穿模（沿用你现在 OK 的线缆行为）。

### TC.5 — connector entry 收纳 plug/latch/socket 接触  *(INV-C6, INV-C7)*
`env_cfg.py::make_coupled_physics_cfg`：

- 把 VBD entry 从 `"cable"` 扩为 `"connector"`（或保留名字，只改 body pattern）：
  ```
  CouplerEntryCfg(
      name="connector",
      solver_cfg=Rj45VBDSolverCfg(iterations=12, rigid_contact_hard=True,
                                  rigid_avbd_contact_alpha=0.0, rigid_body_contact_buffer_size=512),
      bodies=[r".*rj45_(plug|latch|cable).*"],   # ← 扩 pattern，纳入 plug/latch
      include_static_shapes=True,                # ← 保留，让 socket 静态 shape 进 VBD 接触
  )
  ```
- `cable_entry_name` cfg 字段 → 若改名，同步为 `"connector"`。
- 连接器接触参数（`connector_cfg` in `rod_scene_hook.py`）：`mu` 从 `1e-4` 提到 **0.3**（真实插入摩擦→F/T 信号），
  `ke=1e5`、`kd=0`、`gap` 从 `0.002` 降到 **0.0008**（连接器亚毫米特征，2 mm gap 会提前/紊乱接触）。
- 确认 socket 静态 shape 与 connector entry 在同 `collision_group`，或未被 collision_filter 排除。

**Accept (G-C5):** scripted 插入到 20 mm+，connector entry 报告非零 plug-socket 接触数（复现 probe 的 ~54 接触量级），
全程 VBD 无 NaN（这是重构成立的核心 gate：把 probe 的 VBD 稳定性搬进 env）。

### TC.6 — 重指向 coupler manager（cable-root → plug-root）+ 反馈重调  *(INV-C3, INV-C4, INV-C5)*
`coupled_cfg.py`，改 `NewtonRj45CoupledManager`：

- 新增/重命名 cfg 字段 `plug_root_joint_label = "rj45_plug_root_fixed"`（可保留 `cable_root_joint_label` 兼容，但
  `_build_solver` / `_resolve_entry` / `_validate_no_cross_entry_proxy_joints` 全部改用 plug-root label）。
- `_build_solver`：`root_body_mask` 现在标记 **plug-root 关节的 parent 体（gripper mount）**，不是 cable-root parent。
- 反馈钳制 `_clamp_rj45_proxy_feedback`：`root_force_limit = 60.0`、`root_torque_limit = 6.0`（承重 F/T）；
  非 root 的 contact 限值保留旧值或按需调。**删除任何 0.5 N/0.25 N 作用在 plug-root 的路径**。
- `env_cfg.py` 里 `cable_root_feedback_*` 系列同步改名/改值：`plug_root_feedback_force_limit_n = 60.0`、
  `plug_root_feedback_torque_limit_nm = 6.0`。

**Accept (G-C6):** `proxy_feedback_wrenches()` 在插入接触期返回 plug-root 父体上 finite、非零、量级达 N 级（不是 0.5 N 天花板）的 wrench；
关闭接触（plug 悬空）时该 wrench→0。

### TC.7 — 手腕 F/T 观测改源  *(INV-C4)*
`env.py`：

- `wrist_wrench` 的构建从"读 MJWarp 手臂传感器"改为"读 `proxy_feedback_wrenches()` 中 plug-root 父体的 wrench"，
  经固定的 mount→wrist 帧变换旋到手腕帧（gripper 视为刚性，wrench 只做坐标旋转 + 力臂平移）。
- 保留原有 EMA/滤波（`WrenchEstimator` α=0.3）。

**Accept (G-C7):** scripted 插入时 `wrist_wrench` 主分量沿插入轴、随插深单调上升、接触前 ≈0；
与 connector entry 直接读出的 plug-socket 真实反力方向一致、量级在容差内（这是 F/T 保真的判据）。

### TC.8 — 观测/奖励接入 latch + 可选 success_v2  *(INV-C2)*
- 观测：critic 可加 `latch_angle`（1 维，特权）；actor **不**加（真机无 latch 角传感）。
  `ACTOR_OBS_DIM` 不变，`CRITIC_OBS_DIM` +1。
- 奖励：现有 depth-bell/overshoot/force 结构保留；**latch 不进 dense reward**（几何自然驱动即可）。
- success：默认仍用现有深度制 v1。**可选** `success_v2`：额外要求 `latch_angle` 回到锁止区（如 >0.10 rad）且
  拔出方向速度受阻（或直接测"施加反向 wrench 后 plug 位移 < ε"）。默认关，调稳后再开。

**Accept (G-C8):** critic 维度断言通过；开 v2 时，只有 latch 真正回弹进锁止区的 env 记为 success；
scripted "插入→保持→拔出" 里，v2 在拔出阶段仍判 latched（几何棘轮生效）。

---

## 4. 配置 diff 速查（Codex 直接改这些点）

| 文件 | 字段/位置 | before | after |
|------|-----------|--------|-------|
| `rod_scene_hook.py` | plug | `add_shape_mesh(mount_body, ...)` | `add_link` + shape on plug_body |
| `rod_scene_hook.py` | latch | `add_shape_mesh(mount_body, ...)` 焊死 | `add_link` + `add_joint_revolute`(官方弹簧) |
| `rod_scene_hook.py` | 新关节 | — | `add_joint_fixed(mount_body→plug_body, label="rj45_plug_root_fixed")` |
| `rod_scene_hook.py` | cable root | parent=`mount_body` | parent=`plug_body`（intra-VBD） |
| `rod_scene_hook.py` | `connector_cfg.mu` | `1e-4` | `0.3` |
| `rod_scene_hook.py` | `connector_cfg.gap` | `0.002` | `0.0008` |
| `env_cfg.py` | VBD entry `bodies` | `[r".*rj45_cable.*"]` | `[r".*rj45_(plug\|latch\|cable).*"]` |
| `env_cfg.py` | entry name | `"cable"` | `"connector"`（+ `cable_entry_name` 同步） |
| `env_cfg.py` | 反馈力限 | `cable_root_feedback_force_limit_n=0.50` | `plug_root_feedback_force_limit_n=60.0` |
| `env_cfg.py` | 反馈力矩限 | `0.05` | `6.0` |
| `coupled_cfg.py` | root label | `cable_root_joint_label` 指向 cable | `plug_root_joint_label="rj45_plug_root_fixed"` |
| `coupled_cfg.py` | `_clamp` root 限值 | `0.50 / 0.05` | `60.0 / 6.0` |
| `env.py` | `wrist_wrench` 源 | MJWarp 手臂传感器 | `proxy_feedback_wrenches()` @ plug-root 父体 |

**保持不动**：`proxy_relaxation`（先留 0.001，进 §G-COUP 再扫）、`num_substeps=6`（同）、
MJWarp entry(`iterations=100, ls=50, cone=pyramidal`)、curriculum、reward 结构、reset IK。

---

## 5. 门（Definition of Done）

| Gate | 内容 | 通过条件 |
|------|------|----------|
| G-C1 | plug 独立体 | plug 是 VBD body，位姿不变 |
| G-C2 | latch 铰链 | latch 有 revolute+弹簧，复现回弹曲线 |
| G-C3 | 跨-entry 单点 | 只放行 `rj45_plug_root_fixed` |
| G-C4 | cable intra-VBD | cable root 挂 plug，线缆行为不退化 |
| G-C5 | **连接器接触稳** | scripted 插 20 mm+，VBD 无 NaN，接触数达 probe 量级 |
| G-C6 | 反馈非零承重 | plug-root wrench finite、达 N 级、悬空归零 |
| **G-COUP** | **双向 F/T 保真（硬门槛）** | 见 §6，不过不进 RL |
| G-C7 | F/T 观测正确 | wrist_wrench 沿轴单调、与真实反力方向一致 |
| G-C8 | latch 观测/成功 | critic 维度对；v2 只在真回弹时判 latched |

---

## 6. §G-COUP — 双向耦合保真硬门槛（本重构唯一高风险面）

**为什么单列**：你把承重从 0.5 N 抬到 ~45 N，量级 ×90。`proxy_relaxation=0.001`（重松弛=慢/滞后）在 0.5 N 稳，
在 45 N + 刚性手臂下**未验证**。若反馈滞后/衰减，MJWarp 手臂与 VBD plug"各走各的"→ 手腕 F/T 偏小或发散，
策略在假力场上训练。这一门不过，后面训练全废。

**验收脚本（scripted，无 RL、无策略）**：plug 由手臂位置驱动沿 −socket 轴插到底 → 保持 → 拔出，全程记录并比对：

1. `F_vbd` = connector entry 里 plug 受到的**真实** socket 反力（直接读 VBD 接触）；
2. `F_ft` = `wrist_wrench` 经 §TC.7 得到的手腕反力（旋回同一帧）。

**通过条件（全部满足）**：
- 方向：插入全程 `cos∠(F_vbd, F_ft) > 0.9`；
- 量级：`|F_ft|/|F_vbd| ∈ [0.7, 1.3]`（滞后/衰减在容差内）；
- 深插入（20 mm+）稳定：600 步无 NaN、无 contact overflow；
- 拔出段：卸载后 `F_ft → 0`，不残留同数值（否则是滞后 bug）。

**若不过，按序调（不改架构）**：
1. `proxy_relaxation` 0.001 → 0.01 → 0.05 扫（提响应，观察是否引入震荡）；
2. `num_substeps` 6 → 8 → 12（给 staggered 耦合更多子步收敛）；
3. root 反馈钳制 60 N 是否被频繁触顶（触顶=真实反力>60 N，说明接触太硬，回 §TC.5 降 `ke` 或增 `gap`→接触更软）；
4. 仍不过 → 记录曲线，回来评估是否 `mode="staggered"` 需换更强的耦合模式（此时才涉及耦合机制本身的成熟度，是真正的 two-way 风险点）。

---

## 7. 风险登记（对照排查）

| ID | 风险 | 回退 |
|----|------|------|
| RC-1 | 双向反馈在 45 N 下滞后/发散（two-way 成熟度） | §G-COUP 调 relaxation/substeps；仍不行则退回"解析 detent + 单向线缆扰动"，plug 回 MJWarp 但接触软化 |
| RC-2 | VBD 摩擦行为与真实不符，F/T 偏差 | 先 mu=0.3，用 §G-COUP 标定 `|F_ft|/|F_vbd|`，反推有效 mu |
| RC-3 | latch hinge 轴在 plug-local 帧取错 | GUI Show Joints 目视，轴错则 latch 朝错误方向弯，TC.2 明确确认 |
| RC-4 | quat 约定（Isaac Lab 3.0 wxyz→xyzw） | 所有新 xform 用 xyzw；plug/latch 位姿构建后与重构前逐 env 比对 ±1e-4 |
| RC-5 | connector entry body pattern 漏命中 plug/latch | 构建后断言 connector entry body 数 = (plug+latch+rod)×envs |
| RC-6 | root 钳制触顶使 F/T 饱和 | 60 N 是安全上限；若真实插入常态 >60 N，说明接触过硬，软化接触而非抬钳制 |

---

## 8. 构建顺序

```
TC.1 plug 建体 (G-C1)  →  TC.2 latch 铰链 (G-C2)  →  TC.3 plug-root 跨-entry 关节 (G-C3)
   →  TC.4 cable 重锚 (G-C4)  →  TC.5 connector 接触 (G-C5)
   →  TC.6 manager 重指向+反馈重调 (G-C6)  →  TC.7 F/T 改源 (G-C7)
   →  【G-COUP 硬门槛：scripted 双向保真，不过不进 RL】
   →  TC.8 观测/成功接 latch (G-C8)  →  接回现有 PPO/curriculum
```

**唯一训练前硬门槛：G-COUP。** 它是本重构把风险从"分散在 MJWarp 深插入"重定位到"集中在一根关节的双向反力"之后，
那根关节到底扛不扛得住的判据。G-COUP 不过，别烧 GPU。
