# CODEX — plug/latch 独立化 + D6 柔性挂载(修复唇口卡死)

> **目的.** 把 plug 和 latch 从 `mount_body` 的焊死 shape **改为独立 VBD 体**,并用一根**6-DOF 刚性弹簧关节(D6)** 替代原 `add_joint_fixed`,给 plug 提供 ≤0.5mm/≤1° 的自对中余量,吸收手臂 IK 误差,让 plug 在唇口能顺应几何余量(每侧 0.95mm)进入 socket。
>
> **对齐诊断证据.** 用户 AABB 量测确认几何本身可装配(socket 13.7×9.9mm, plug 11.36×6.05mm,每侧余量 0.95mm),SHA-256 对齐官方 USD,collision 未被 decimate。因此塞不进去的根因**不是几何**,而是"plug 焊死在 mount 上,姿态 100% 跟随手臂 IK,零自对中余量"。这份契约只改约束拓扑,**不改几何、不改 collision 分辨率、不改 socket**。
>
> **与前份契约的关系.** 本契约**部分覆盖** `CODEX_RM75_RJ45_CONNECTOR_TO_VBD_REFACTOR.md`:
> - **INV-C3 修正**:原写 "gripper→plug 是 fixed joint",改为 "gripper→plug 是 stiff-spring D6 joint";fixed 是错的,它杀死了唇口自对中。
> - **TC.1/TC.2 现在真的落地**(此前一直未落,plug/latch 仍是 mount 的 shape)。
> - **TC.3 从 fixed 改成 D6**。
> - 其余 INV(INV-C4 F/T 观测源、INV-C5 60N 反馈钳制、INV-C6 mu>0、INV-C7 socket 静态) **保留**。
> - `NewtonRj45CoupledManager` / `_rj45_root_body_mask` / `_clamp_rj45_proxy_feedback` 全部保留;A 路径(contact-only harvest)保留;40N 泄压阀保留。
>
> **读法.** 本契约 = 接口与任务顺序的唯一来源。任务顺序不可乱,gate 不过不进下一 TC。

---

## 0. Agent 操作规则(继承)

1. 每 TC 有接口 + gate,gate 不过不进下一 TC。
2. 所有 `newton/warp` import 仍隔离在 `physics/` 和 `rod_scene_hook.py`;env/reward/success/curriculum 不直接 import。
3. 复用 `NewtonRj45CoupledManager` / `Rj45CoupledSolverCfg`,只改 body/joint 拓扑与 D6 参数。
4. commit message 带 TC ID(TD.1…)。
5. num_envs ≤ 8 做 smoke;PPO 训练启动是本契约完成后的另一件事,不在本契约内。

---

## 1. 现状核实(必须先读,以免误判为"已完成")

用 `grep` 逐条确认下列**当前**状态,如与描述不符,先反馈,不动手:

- `rod_scene_hook.py::_inject_cable_bearing_plug`:`plug_shape = builder.add_shape_mesh(mount_body, mesh=plug.obj, ...)`,**plug 挂在 `mount_body` 上,不是独立 body**。
- 同函数:`latch_shape = builder.add_shape_mesh(mount_body, mesh=latch.obj, ...)`,**latch 也挂在 `mount_body` 上,无 revolute joint**。
- 同函数第 442 行附近:`root_joint = builder.add_joint_fixed(parent=mount_body, child=rod_bodies[0], label="rj45_cable_root_fixed")`,**唯一的跨-entry joint 是 mount → rod 首节,不是 mount → plug**。
- `coupled_cfg.py::_build_solver`:`plug_root_joint_label` 目前实际指向 `rj45_cable_root_fixed`(rod root),不是真的 plug root。`_rj45_root_body_mask` 被打在 mount body 上——**这条巧合地仍然正确**(mount 依然是"承重反力回传的目标 body"),不改。

**若上述任何一条不符**,停止,回报给用户,勿臆断"或许已经改过"。

---

## 2. 全局不变量(新增/修改;违反=缺陷)

| ID | 不变量 | 位置 | 依据 |
|----|--------|------|------|
| **INV-D1** | **plug 是独立 VBD body**,`add_link` 创建,label `rj45_plug_env_{world_idx}`;shape 挂在 plug body 上,**不再是 `mount_body` 的 shape**。 | `rod_scene_hook.py` | 唇口自对中必须先给 plug 独立自由度 |
| **INV-D2** | **latch 是独立 VBD body + revolute joint**(官方参数:`target_ke=0.15, target_kd=0.03, limit[-0.2,0.3], vbd:joint_is_hard=0`),label `rj45_latch_env_{world_idx}`。 | `rod_scene_hook.py` | latch retention 机制;焊死无法 snap |
| **INV-D3** | **mount ↔ plug 是 D6 刚性弹簧关节**,不是 fixed。六个 DOF 全部提供 stiffness+damping;label 仍为 `rj45_plug_root_fixed`(**保留原 label 以复用 `_rj45_root_body_mask` 逻辑**)。 | `rod_scene_hook.py` | 用 <0.5mm/<1° 自对中余量吸收 IK 误差和唇口反力 |
| **INV-D4** | **cable root 挂 plug body**,不是 mount body;`rj45_cable_root_fixed` 的 parent 从 `mount_body` 改为 `plug_body`,变成 intra-VBD 关节。 | `rod_scene_hook.py` | 让 cable 跟 plug 走,不再跨 entry |
| **INV-D5** | **跨-entry joint 唯一性**:全场只有 `rj45_plug_root_fixed` 一根 D6 是跨-entry(mount 在 MJWarp entry,plug 在 connector entry)。`_validate_no_cross_entry_proxy_joints` 无需改逻辑,只需确认放行条件仍成立。 | `coupled_cfg.py` | 承重 F/T 通道单点化 |
| **INV-D6** | **保留 INV-C4 到 INV-C7**:F/T 观测源不变(仍读 `proxy_feedback_wrenches()` 的 mount body wrench)、40N/4N·m 泄压阀不变、A 路径 contact-only harvest 不变、raw-root-feedback 开关不变。 | `coupled_cfg.py` / `env.py` | 保留已验证成果 |

---

## 3. 任务分解

### TD.1 — plug 建为独立 VBD body  *(INV-D1)*

`rod_scene_hook.py::_inject_cable_bearing_plug`,现在的第 273 行附近:

```python
# 改前(当前):
plug_shape = builder.add_shape_mesh(
    mount_body,                    # ← plug 挂在 mount 上
    mesh=plug.obj,
    xform=body_to_plug,            # mount-local plug 位姿
    cfg=connector_cfg,
    ...
)
```

**改为**:先建 plug body,再把 shape 挂到 plug body。

```python
# 改后:
mount_q_np = np.asarray(builder.body_q[mount_body], dtype=np.float64)
plug_world_xform = _multiply_transform(mount_q_np, body_to_plug)   # world = mount ∘ mount_to_plug
plug_body = builder.add_link(
    xform=wp.transform(*plug_world_xform),
    label=f"rj45_plug_env_{world_idx}",
    body_mass=<TODO: 从现有 shape 计算的 plug 净质量>,
    body_inertia=<TODO: 同上,inertia 张量>,
)
plug_shape = builder.add_shape_mesh(
    plug_body,                     # ← 现在挂在 plug body 上
    mesh=plug.obj,
    xform=wp.transform_identity(), # ← 本地不再有偏移(偏移吃到 plug_body world xform 里)
    cfg=connector_cfg,
    ...
)
```

**TODO 说明**:plug 质量/惯量当前隐含在 mount_body 里(因为 plug shape 挂在 mount)。改为独立 body 后必须显式提供。**从 `connector_cfg.density * plug_volume` 或直接从原来 mount_body 的组合惯量里扣除 plug 部分**(哪种可行看你的资产 pipeline;若不确定,先用 `density=1000 kg/m³ + plug_bbox 估算`,后续 G-COUP 若数值稳定即可)。

**collision filter**:保留原有 `add_shape_collision_filter_pair(gripper_shape, plug_shape)` 逻辑(第 294 行)——夹爪指与 plug **仍然 filter**(避免 MJWarp↔VBD 刚性闭环)。此条继承。

**Accept (G-D1)**:
- Model 里 body_count 每 env +1(plug 独立成 body);
- plug shape 的 body_id == plug_body(不再是 mount_body);
- plug 世界位姿与改前一致(±1e-4 m,读 `body_q[plug_body]`);
- viewer 里 plug 视觉位姿不变。

---

### TD.2 — latch 建为独立 VBD body + revolute  *(INV-D2)*

同函数,第 285 行附近(latch shape 定义处):

```python
# 改前:
latch_shape = builder.add_shape_mesh(
    mount_body,                    # ← latch 挂在 mount 上,无 revolute
    mesh=latch.obj,
    xform=latch_local,
    cfg=connector_cfg,
    ...
)
```

**改为**:latch 建独立 body,plug↔latch 用 revolute。

```python
# 1) latch 独立体
plug_q_np = np.asarray(builder.body_q[plug_body], dtype=np.float64)
latch_world_xform = _multiply_transform(plug_q_np, latch_relative_to_plug)
latch_body = builder.add_link(
    xform=wp.transform(*latch_world_xform),
    label=f"rj45_latch_env_{world_idx}",
    body_mass=<TODO: latch 净质量,建议 density=1000 * latch_bbox>,
    body_inertia=<TODO: 同上>,
)
latch_shape = builder.add_shape_mesh(
    latch_body,
    mesh=latch.obj,
    xform=wp.transform_identity(),
    cfg=connector_cfg,
    ...
)

# 2) plug ↔ latch revolute (官方参数)
latch_hinge_axis_plug_local = <TODO: 从 latch/plug 几何确认,官方是 plug-local -X;GUI Show Joints 目视>
latch_joint = builder.add_joint_revolute(
    parent=plug_body,
    child=latch_body,
    axis=latch_hinge_axis_plug_local,
    parent_xform=wp.transform(*<latch_relative_translation_only>, wp.quat_identity()),
    child_xform=wp.transform_identity(),
    target_ke=0.15,                   # 官方
    target_kd=0.03,                   # 官方
    limit_lower=-0.2,                 # 官方
    limit_upper=0.3,                  # 官方
    limit_kd=1.0e-4,                  # 官方
    collision_filter_parent=True,
    custom_attributes={"vbd:joint_is_hard": 0},   # 官方
    label=f"rj45_latch_hinge_env_{world_idx}",
)
```

**hinge 轴的坐标系要点**:官方 example 里 latch hinge 是 **plug-local −X**。你的 plug 由 gripper 的姿态决定朝向,要**在 plug-local 帧里**确认这个轴,不是世界帧。**Codex 若无法从几何自动推断,标 TODO 停下让用户 GUI 目视确认**(压 Play + Show Joints,看 latch 是否绕正确轴摆动)。轴错=latch 朝错误方向弯,棘轮失效。

**Accept (G-D2)**:
- Model 里 body_count 每 env 再 +1;
- latch shape 的 body_id == latch_body;
- viewer Show Joints 下 latch 有一根 revolute;
- 用户 GUI 手动扰动 latch,能观察到绕 hinge 轴弹回(springref 生效)。

---

### TD.3 — mount ↔ plug D6 刚性弹簧关节  *(INV-D3)*  **[本契约核心]**

同函数,现有 root_joint 定义处(第 442 行)——现在这根 joint 是 mount → rod_bodies[0],**需要新增一根 mount → plug_body 的 D6**,并把 rod root 挪到 plug(见 TD.4)。

```python
# 新增:mount → plug 的 D6 刚性弹簧
# 关键:label 仍为 "rj45_plug_root_fixed" 以复用 _rj45_root_body_mask 逻辑
mount_to_plug_xform = _multiply_transform(_inverse_transform(mount_q_np), plug_world_xform)
plug_root_joint = builder.add_joint_d6(
    parent=mount_body,
    child=plug_body,
    parent_xform=wp.transform(*mount_to_plug_xform),
    child_xform=wp.transform_identity(),
    # === 关键刚度/阻尼参数(初值,G-D3 门下调) ===
    linear_axes=[
        newton.JointAxis(axis=(1, 0, 0), target_ke=5.0e4, target_kd=50.0, limit_lower=-5.0e-4, limit_upper=5.0e-4),
        newton.JointAxis(axis=(0, 1, 0), target_ke=5.0e4, target_kd=50.0, limit_lower=-5.0e-4, limit_upper=5.0e-4),
        newton.JointAxis(axis=(0, 0, 1), target_ke=5.0e4, target_kd=50.0, limit_lower=-5.0e-4, limit_upper=5.0e-4),
    ],
    angular_axes=[
        newton.JointAxis(axis=(1, 0, 0), target_ke=20.0,  target_kd=0.5,  limit_lower=-0.0175, limit_upper=0.0175),  # ±1°
        newton.JointAxis(axis=(0, 1, 0), target_ke=20.0,  target_kd=0.5,  limit_lower=-0.0175, limit_upper=0.0175),
        newton.JointAxis(axis=(0, 0, 1), target_ke=20.0,  target_kd=0.5,  limit_lower=-0.0175, limit_upper=0.0175),
    ],
    label="rj45_plug_root_fixed",    # ← 关键:label 保持不变,复用 mask
    custom_attributes={"vbd:joint_is_hard": 0},   # 软约束,允许微小 compliance
)
```

**关键 API 注意**:`add_joint_d6` 的确切签名和 `JointAxis` 参数名可能因 Newton 版本略有差异。**Codex 先在项目 venv 里 `import newton; help(newton.ModelBuilder.add_joint_d6)` 确认签名,再落地**。若签名不同,按等价语义映射(如 `linear_compliance` 代替 `target_ke=1/compliance`;`limit_*` 若不叫这个名字,查文档)。

**初值物理依据**(不是拍脑袋):
- **线性刚度 5e4 N/m + 0.5mm 限位**:60N 稳态负载下变形 = 60/5e4 = **1.2mm**,超出 0.5mm 限位 → 硬限位吃剩下的 0.7mm,近似等效"0.5mm 弹性 + 硬止动"。为什么这样选:0.5mm 是 socket 每侧余量 0.95mm 的一半,给自对中留一半余量,另一半留给唇口 lead-in。
- **线性阻尼 50 N·s/m**:临界阻尼 ≈ 2√(k·m),m≈0.01kg → 2√(5e4·0.01) ≈ 45。取 50 略过临界,防唇口撞击后 plug 振荡。
- **角刚度 20 N·m/rad + ±1° 限位**:60N 反力 × 0.01m 力臂 = 0.6 N·m,角变形 = 0.6/20 = 1.7°,超 1° 限位 → 硬止动吃剩下。同上逻辑,一半自对中一半 lead-in。
- **角阻尼 0.5 N·m·s/rad**:同临界阻尼估算。

**若 G-D3 门不过**,按此顺序调:
1. 先降**线性刚度**到 1e4(变形从 1.2mm→6mm,但硬限位仍在 0.5mm,等效更多 compliance);
2. 再放宽**限位到 1mm**;
3. 若仍不过,把**角刚度降到 5**;
4. 最后手段:允许 `vbd:joint_is_hard=0` 完全放软,退回 pure spring。

**Accept (G-D3)**:
- 静态挂起(action=0, gravity on)5 秒,plug 相对 mount 位移 <2mm、姿态偏差 <2°(即弹簧承重合理);
- Model finalize 后 `_rj45_root_body_mask` 仍正确标记 mount body(读 `joint_parent[plug_root_joint]` 应为 mount body id);
- `_validate_no_cross_entry_proxy_joints` 放行本 joint(需确认 D6 也被识别为"declared root"——见 §4)。

---

### TD.4 — cable root 重挂到 plug body  *(INV-D4)*

原第 442 行 `rj45_cable_root_fixed` 的 parent 从 `mount_body` 改为 `plug_body`:

```python
# 改前:
root_joint = builder.add_joint_fixed(
    parent=mount_body,             # ← rod 挂 mount
    child=rod_bodies[0],
    parent_xform=wp.transform(*root_parent_xform),   # mount-local
    child_xform=wp.transform_identity(),
    label="rj45_cable_root_fixed",
)

# 改后:
root_parent_xform_plug_local = _multiply_transform(
    _inverse_transform(plug_world_xform),
    np.asarray(builder.body_q[rod_bodies[0]], dtype=np.float64),
)
cable_root_joint = builder.add_joint_fixed(
    parent=plug_body,              # ← rod 现在挂 plug
    child=rod_bodies[0],
    parent_xform=wp.transform(*root_parent_xform_plug_local),
    child_xform=wp.transform_identity(),
    label="rj45_cable_root_fixed",
)
```

结果:`rj45_cable_root_fixed` 两端都在 connector entry,变 intra-VBD,不再是跨-entry。**唯一的跨-entry joint 是 `rj45_plug_root_fixed`(D6)**。

**Accept (G-D4)**:
- `rj45_cable_root_fixed` 的 parent body 现在归 connector entry(不是 MJWarp entry);
- viewer 里线缆仍从 plug 尾部垂下,重力下垂形态不变(±5mm);
- cable_tension_n 在自由空间仍为 0(挂载点变了,但物理形态一致)。

---

### TD.5 — coupled_cfg.py 校验:D6 是否被识别为 declared root  *(INV-D5)*

`_validate_no_cross_entry_proxy_joints`(第 420 行附近)的 `is_declared_root` 判定条件是"joint_id 在 `plug_root_joint_ids` 集合中 且 在 connector_owned_joints 中 且 parent 在 allowed_proxy_bodies 且 child_owner==connector_entry"。**没有对 joint_type 的检查**——理论上 D6 应该也放行。**Codex 必须验证**:model finalize 后加一行 assertion:

```python
# 在 _build_solver 末尾加,作为 self-check
plug_root_joint_ids_seen = [
    joint_id for joint_id, label in enumerate(model.joint_label)
    if str(label).rsplit("/", 1)[-1] == solver_cfg.plug_root_joint_label
]
assert len(plug_root_joint_ids_seen) == int(model.world_count), (
    f"Expected {model.world_count} plug-root joints, got {len(plug_root_joint_ids_seen)}. "
    "D6 joint may not be finalized correctly."
)
# 验证 root_mask 正确
root_parents = [int(model.joint_parent.numpy()[jid]) for jid in plug_root_joint_ids_seen]
assert all(cls._rj45_root_body_mask.numpy()[p] == 1 for p in root_parents), (
    "root_body_mask does not cover D6 joint parents"
)
```

**若 assertion 失败**(比如 Newton 的 `joint_parent` 数组不覆盖 D6 关节的 parent),说明当前 API 假设不成立,反馈用户,不硬改。

**Accept (G-D5)**:上述 assertion 全过;`_validate_no_cross_entry_proxy_joints` 不抛"Unsupported cross-entry joint"。

---

### TD.6 — connector entry body pattern 扩展  *(继承 INV-C7)*

`env_cfg.py::make_coupled_physics_cfg` 里 `CONNECTOR_BODY_PATTERN`:

```python
# 改前:
CONNECTOR_BODY_PATTERN = r".*rj45_(plug_env_|latch_env_|cable_env_).*"

# 改后:同上(pattern 本来就已经覆盖 plug/latch/cable,只需确认 TD.1/TD.2 生成的 body label 命中)
```

**Codex 验证**:TD.1 生成的 label `rj45_plug_env_{world_idx}` 和 TD.2 生成的 `rj45_latch_env_{world_idx}` 都被上述正则命中;connector entry `bodies` 列表在 finalize 后应包含所有 plug/latch/cable body。加断言:

```python
# 在 _resolve_entry 里,连 connector entry 的 body 数校验
expected_body_count_per_env = 1 (plug) + 1 (latch) + N_cable_segments
```

**Accept (G-D6)**:connector entry 的 body 总数 == `(2 + N_cable) × num_envs`。

---

### TD.7 — smoke 长鉴 + G-COUP 复验  *(总门)*

用现有 `08_smoke_rl_env.py`,不改脚本,跑三个配置:

**T7.1(自由空间冒烟)**:
```bash
python scripts/08_smoke_rl_env.py --stage reach --steps 300 --num-envs 1 \
    --root-raw-feedback --report-file logs/td_freespace.json
```
Pass:`over_force=0`、`over_torque=0`、`raw_vbd_force_n<1.0`、`wrist_force_n<1.0`(自由空间无接触)。**若这条不过,说明 D6 弹簧初始预载失衡,回去调 TD.3 静态平衡**。

**T7.2(preinsert_10mm teacher 长鉴)**:
```bash
python scripts/08_smoke_rl_env.py --stage insertion --teacher --steps 1200 --num-envs 1 \
    --root-raw-feedback --teacher-max-insertion-step-m 0.00025 \
    --report-file logs/td_teacher_lip.json
```
Pass:
- `mean_insertion_depth_m ≥ 0.008`(**这是本契约的终点判据**——plug 进 socket ≥8mm);
- `gcoup_min_force_cosine > 0.9`、`gcoup_min_force_ratio ∈ [0.7, 1.3]`(耦合仍健康);
- `over_force ≤ 1`、`over_torque ≤ 1`(2100 步内伪终止近零);
- 40N 泄压阀 clamp 触发次数 <10(峰值峰不该常态)。

**若深度过 8mm 且其余项达标 → 本契约成功,进 PPO**。

**T7.3(compliance 灵敏度扫描,仅当 T7.2 不过时)**:
按 TD.3 调参顺序扫 `target_ke` 从 5e4→1e4→5e3、`limit` 从 0.5mm→1mm→1.5mm、`angular target_ke` 从 20→5,每档跑 T7.2 一遍,找过门参数组。**每档记录 JSON 到 logs/td_scan_ke{v}_lim{v}.json**。

**若整个扫描都过不了 T7.2**,不硬调,反馈用户——此时需要重新审视 socket collision(SDF 化)或 teacher 逻辑。

**Accept (G-D7)**:T7.1 + T7.2 都过,或 T7.3 找到过门参数组。

---

## 4. 配置 diff 速查

| 文件 | 位置 | 改动 |
|------|------|------|
| `rod_scene_hook.py` | plug shape 定义(~L273) | plug 建独立 body(add_link),shape 挂 plug_body |
| `rod_scene_hook.py` | latch shape 定义(~L285) | latch 建独立 body,加 revolute 官方参数 |
| `rod_scene_hook.py` | root_joint 定义(~L442) | 新增 mount→plug 的 add_joint_d6("rj45_plug_root_fixed") |
| `rod_scene_hook.py` | 原 rj45_cable_root_fixed | parent 从 mount 改到 plug |
| `coupled_cfg.py` | `_build_solver` 末尾 | 加两条 self-check assertion(TD.5) |
| `env_cfg.py` | CONNECTOR_BODY_PATTERN | 无需改(pattern 已覆盖),仅在 `_resolve_entry` 加 body 数断言 |
| `env.py` | 无 | 保持不变,F/T 观测源、raw 通道、40N 泄压阀全保留 |

**保持不动**:
- `_rj45_root_body_mask` 逻辑(基于 joint_parent,D6 也 work);
- `_clamp_rj45_proxy_feedback` kernel;
- `proxy_relaxation=0.001`(D6 的柔性接管了 relaxation 想解决的问题,不动它);
- `num_substeps=6`;
- `connector_cfg` 里 `mu`、`ke`、`gap`(TD 之前已调,不动);
- teacher 逻辑、curriculum、reset_anchors、reward、观测。

---

## 5. 门(Definition of Done)

| Gate | 内容 | 通过条件 |
|------|------|----------|
| G-D1 | plug 独立体 | body_count +1/env,plug shape 归 plug_body,位姿不变 |
| G-D2 | latch 独立体+铰链 | body_count 再 +1/env,revolute 生效,GUI 目视弹回 |
| G-D3 | D6 静态承重 | 静态挂 5s,位移 <2mm 姿态 <2° |
| G-D4 | cable 挂 plug | rj45_cable_root_fixed parent==plug_body,线缆形态不退化 |
| G-D5 | D6 是 declared root | assertion 全过,不抛跨-entry error |
| G-D6 | connector entry 体数 | == (2+N_cable) × num_envs |
| **G-D7** | **teacher 长鉴过 8mm(核心门)** | mean_insertion_depth_m ≥ 0.008,G-COUP ratio/cos 达标,伪终止 ≤1 次/1200 步 |

---

## 6. 风险登记

| ID | 风险 | 应对 |
|----|------|------|
| RD-1 | Newton `add_joint_d6` API 签名不对 | Codex 先 `help()` 确认,不匹配即停 |
| RD-2 | plug/latch 质量/惯量估算不准致弹簧动态不稳 | 从 mount_body 组合惯量反推;若无法反推,用 density×bbox 估算,G-D3 门验证 |
| RD-3 | latch hinge 轴在 plug-local 帧取错 | GUI Show Joints 目视,轴错则 latch 弹错方向,TD.2 明确标 TODO |
| RD-4 | D6 弹簧 5e4 初值太硬,plug 无法自对中 | G-D7 走 T7.3 扫描 |
| RD-5 | D6 太软,plug 在承重下漂移过大 | G-D3 静态门先卡住,不进 T7.2 |
| RD-6 | `_rj45_root_body_mask` 依赖 `joint_parent`,若 Newton D6 内部拆成多子关节,mask 打错 | TD.5 assertion 会捕捉;若真发生,fallback 用 body label 匹配代替 joint_parent |
| RD-7 | 改完 plug 独立后,原 gripper-plug collision filter 失效 | 保留第 294 行 filter 逻辑(继承),TD.1 末尾断言 filter pair 数 unchanged |
| RD-8 | plug 独立后重力使初始位姿偏移(mount hold 不住) | D6 六轴都有 stiffness,重力被弹簧承住;若 G-D3 不过,先加 gravity comp 到 D6 target |

---

## 7. 构建顺序

```
TD.1 plug 独立 body (G-D1)  →  TD.2 latch 独立体+铰链 (G-D2)  →  TD.3 D6 关节 (G-D3)
   →  TD.4 cable root 挪到 plug (G-D4)  →  TD.5 coupled_cfg self-check (G-D5)
   →  TD.6 connector entry 断言 (G-D6)  →  TD.7 长鉴 (G-D7,核心门)
```

**唯一训练前硬门槛:G-D7**。过则直接进 PPO 训练规划(另立契约),不过则回 T7.3 扫描,扫不出参数则反馈用户重审 socket collision。

---

## 8. 与既有资产的关系

- **保留**:所有 reset_anchors、teacher 逻辑、reward、curriculum、rsl_rl PPO cfg、40N/4N·m 泄压阀、raw-root-feedback A 路径、`_wrist_frame_wrench` 帧变换。
- **不动**:socket collision(仍 triangle mesh, approximation=none)、gap=0.8mm、connector_cfg 的 mu/ke/kd、num_substeps、proxy_relaxation。
- **微改**:仅 body/joint 拓扑;所有物理参数默认继承。

一句话:**这份契约把之前"用参数调"没解决的问题,归还给"用拓扑解"——plug 现在有了它一直缺失的、恰当量的自对中自由度。**
