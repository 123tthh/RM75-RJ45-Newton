# CODEX — 增量契约:socket 各向异性水平放大 1.1× → 进 PPO

> **目的.** 在 socket **mesh-local 帧**里,对**垂直插入轴的两个方向**施加 1.1× 缩放,插入轴方向保持 1.0×。目标:让 plug 在保持深度语义、latch 保持、through-bottom 判据全部不变的前提下,能被 teacher 干净插到 ≥ 8mm。达标即进 PPO。
>
> **决策依据(受控实验交叉验证).** A 线(fixed+SDF)、B 线(D6+triangle,6 档扫描)全部止步 ≤1.14mm;C 线(均匀 1.5×)能插到 11–14mm 但 through_bottom×10、接触峰 551N。三条线合起来把根因锁死为:**当前 socket 几何余量在"接触即触发姿态门控关闭"的动力学下不足**。B 线扫描已穷尽 D6 参数空间的单调方向,继续调 D6 无用。C 线证明"增大余量即可插入",但整体+均匀放大破坏 through-bottom 语义与 F/T 保真。**各向异性水平放大是 C 的正确版本**——只补入口余量,不扰动深度。
>
> **诚实标注.** 相比"入口局部倒角(chamfer)",水平整体放大 1.1× 是一个 sim-to-real 保真度让步:入口到底**全程**都松了,不只入口松。这个 gap 会在真机 fine-tune 阶段回来。**本契约明确记账**这个让步(§7),不掩饰。
>
> **读法.** 本契约 = 唯一操作指令来源。**§2 不变量任何一条被违反即缺陷**;**§6 档位递增规则严禁跳档**。

---

## 0. Agent 操作规则(继承)

1. 每 TC 有接口 + gate,gate 不过不进下一 TC。
2. 所有 `newton/warp` import 保持隔离在 `physics/` 与 `rod_scene_hook.py`;env/reward/success/curriculum 不直接 import。
3. 复用现有 `NewtonRj45CoupledManager`、`_rj45_root_body_mask`、`_clamp_rj45_proxy_feedback`、A 路径 harvest、40N 泄压阀。
4. commit message 带 TC ID(TS.1…)。
5. num_envs ≤ 8 做 smoke,PPO 启动是本契约完成后的另一件事(另立契约)。

---

## 1. 现状核实(动手前必须逐条 grep 确认)

以下**当前状态**是本契约的起始前提;Codex 必须先 grep 校验,不符则停止反馈,勿臆断。

- **`scene_assets.py::spawn_fixture_scene`** 当前接受 `socket_uniform_scale: float`,默认 `SOCKET_UNIFORM_SCALE_DEFAULT=1.0`;`author_static_obj` 中调用 `root_xform.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))`——**均匀缩放**,scale op 是 xformOpOrder 中的最内层(即在 mesh-local 帧生效,应用顺序为 T·R·S,S 先作用于 mesh 顶点)。
- **`scene_assets.py::socket_pose_for_uniform_scale`** 是 C 线为均匀缩放设计的 mouth-Z 补偿函数(base 贴桌不变,mouth 沿世界 +Z 按 scale 抬升)。本契约的各向异性仅缩放**垂直插入轴**的两方向,深度轴 scale=1.0 → **mouth 世界 Z 不变**。
- **`env_cfg.py`** 里 `socket_uniform_scale = 1.0`;C 线通过 override 到 1.5 使用。
- **`constants.py`** 里 `CAVITY_DEPTH_TARGET_M / USABLE_M / TOTAL_M / REWARD_SIGMA_M / INSERTION_SUCCESS_DEPTH_M / INSERTION_SUCCESS_LATERAL_M` 均为当前深度语义的锚,**任何一个字节变化都会破坏 success/through-bottom 判定**。
- **`SOCKET_POSITION_M[2] = 0.7747499998`、`SOCKET_MOUTH_POSITION_M[2] = 0.7874999996`、`TABLE_SURFACE_Z_M = 0.762`**——socket 底面贴桌(base Z=0.762 与桌面重合),mouth 高出桌面 25.5mm。**本契约深度轴 scale=1.0,这三个值全部不变**。
- **socket 卧姿方向**:`SOCKET_QUAT_XYZW = (0, -0.7071, 0.7071, 0)`。以此四元数旋转 mesh-local 向量 (0,1,0) 得到世界 (0,0,-1)——**mesh-local +Y 对应世界 -Z(插入方向)**。因此:

  | mesh-local 轴 | 世界方向 | 语义 | 本契约 scale |
  |---|---|---|---|
  | X | 水平横向 | 垂直插入轴 → 缩放 | **1.1** |
  | Y | 世界 -Z(=插入深度轴) | 深度 → **不缩放** | **1.0** |
  | Z | 水平前后 | 垂直插入轴 → 缩放 | **1.1** |

  **Codex 必须验证这条推导**:在项目 venv 里跑 `python -c "from pxr import Gf; q=Gf.Quatf(0.0, Gf.Vec3f(0.0, -0.7071067811865476, 0.7071067811865475)); print(q.Transform(Gf.Vec3f(0,1,0)))"`,输出应接近 `(0, 0, -1)`。**输出不符则停,反馈用户**——可能 Newton/USD 版本 quat 约定不同,此时 §2/§3 的轴选择需要重推。

- **plug body 与 latch body** 由 `rod_scene_hook.py::_inject_cable_bearing_plug` 建立(独立 VBD body,shape 挂 plug_body / latch_body),`rj45_plug_root_fixed` 是 mount→plug 的 D6 关节。**本契约不动任何 plug/latch/D6/耦合配置**。
- **B 线 D6 参数已过 G-D3**(300 步静态漂移 0.845mm / 1.584°),配置为 `d6_linear_target_ke=1e5`、`d6_linear_limit_ke=1e5`、`d6_linear_limit_kd=50`、`d6_linear_limit_m=5e-4`、`d6_angular_target_ke=20`、`d6_angular_limit_ke=50`、`d6_angular_limit_kd=0.5`、`d6_angular_limit_rad=0.0175`。**本契约完全不动这些值**。

---

## 2. 全局不变量(新增/修改;违反 = 缺陷)

| ID | 不变量 | 位置 | 依据 |
|----|--------|------|------|
| **INV-S1** | Socket 缩放**必须在 mesh-local 帧**、**必须各向异性**。scale 向量为 `(1.1, 1.0, 1.1)`(mesh-local X, Y, Z),Y 分量**逐字节 1.0**。 | `scene_assets.py::author_static_obj` | §1 推导:mesh-local Y = 世界深度轴 |
| **INV-S2** | scale op 相对 orient op 的顺序**保持当前** T·R·S(scale 是 xformOpOrder 中最后一个,最内层生效)。**禁止**把 scale 移到 orient 之前(那样 scale 会在世界帧生效,横向轴错)。 | `scene_assets.py::author_static_obj` | USD 复合矩阵约定 |
| **INV-S3** | `SOCKET_POSITION_M`、`SOCKET_MOUTH_POSITION_M`、`SOCKET_OUTWARD_AXIS`、`SOCKET_QUAT_XYZW`、`TABLE_SURFACE_Z_M`**逐字节不变**。Y-scale=1.0 → mouth 世界 Z 天然不变;base 也天然不变。**禁止**因为放大而"顺手"调整这些常量。 | `scene_assets.py` | 深度语义、貼桌语义的锚 |
| **INV-S4** | **`constants.py` 中 `CAVITY_DEPTH_*` 和 `INSERTION_SUCCESS_*` 系列全部逐字节不变**。深度轴未缩放 → success 阈值 8mm、depth reward peak 9.035mm、through-bottom 判据全部继续有效。 | `constants.py` | success/through-bottom 语义 |
| **INV-S5** | **plug mesh 不缩放**。`connector_cfg`、`rod_scene_hook.py` 里 plug/latch 的 shape 载入不加任何 scale。**只放大 socket**。 | `rod_scene_hook.py` | 若 plug 也放大,余量差为 0,回到原点 |
| **INV-S6** | **D6 关节所有参数保持 B 线已过 G-D3 的值**(§1 末尾列出)。**禁止**"配合放大顺手调 D6"。 | `env_cfg.py` / `rod_scene_hook.py` | 分离变量,只让"几何余量"是唯一变化维度 |
| **INV-S7** | **teacher 逻辑、reward、success、curriculum、reset_anchors、rsl_rl PPO cfg 全部不动**。 | 相关文件 | 只改几何余量,不改控制/学习 |
| **INV-S8** | 40N/4N·m 泄压阀、A 路径 contact-only harvest、`proxy_relaxation=0.001`、`num_substeps=6`、`connector_cfg` 的 ke/gap/mu/kd 全部不动。 | `coupled_cfg.py` / `env_cfg.py` | 前若干轮已验证稳定 |

---

## 3. 任务分解

### TS.1 — quat → 深度轴推导脚本核对(强制第一步)

**动手前必须完成**:在项目 venv 里跑一次:

```bash
python -c "
from pxr import Gf
q = Gf.Quatf(0.0, Gf.Vec3f(0.0, -0.7071067811865476, 0.7071067811865475))
for axis, name in [((1,0,0),'X'), ((0,1,0),'Y'), ((0,0,1),'Z')]:
    out = q.Transform(Gf.Vec3f(*axis))
    print(f'mesh-local {name} = world ({out[0]:.3f}, {out[1]:.3f}, {out[2]:.3f})')
"
```

**期望输出(用于确认 §1 推导)**:mesh-local Y 应映射到世界 (0, 0, -1)。若 X 或 Z 映射到世界 ±Z,则**深度轴是 X 或 Z,而不是 Y**,需要调整 INV-S1 的 scale 向量位置(把 1.0 放到实际深度轴位置)。

**Accept (G-S1)**:输出记入 commit message 或 PR 描述;§2 中"深度轴 = mesh-local Y"确认无误。

---

### TS.2 — `scene_assets.py::author_static_obj` 支持各向异性缩放

**改动位置**(唯一):`author_static_obj` 函数签名与实现。

**改动内容**:把 `uniform_scale: float` 参数扩展为可接受 `float | tuple[float, float, float]`;或**新增**一个 `local_scale: tuple[float, float, float] | None = None` 参数,与 `uniform_scale` 二选一。**推荐后者**(保留 `uniform_scale` 供 C 线诊断路径继续使用,不破坏既有 API)。

```python
# 改后示意
def author_static_obj(
    *,
    stage: Usd.Stage,
    prim_path: str,
    obj_path: Path,
    translation: tuple[float, float, float],
    quaternion_xyzw: tuple[float, float, float, float],
    color: tuple[float, float, float],
    newton_sdf: bool = False,
    uniform_scale: float = SOCKET_UNIFORM_SCALE_DEFAULT,
    local_scale: tuple[float, float, float] | None = None,   # 新增
) -> None:
    ...
    # scale op:local_scale 优先;否则回落 uniform_scale
    if local_scale is not None:
        sx, sy, sz = (float(v) for v in local_scale)
        if not (sx > 0.0 and sy > 0.0 and sz > 0.0):
            raise ValueError(f"local_scale must be all positive, got {local_scale!r}")
        # 与 uniform_scale 互斥
        if uniform_scale != SOCKET_UNIFORM_SCALE_DEFAULT:
            raise ValueError("Pass exactly one of uniform_scale or local_scale")
        root_xform.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
    else:
        scale = float(uniform_scale)
        if scale <= 0.0:
            raise ValueError(f"uniform_scale must be positive, got {uniform_scale!r}")
        root_xform.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
```

**关键顺序不变**:`AddTranslateOp` → `AddOrientOp` → `AddScaleOp` 三个调用的**顺序保持当前代码**,只改 scale 值。这保证 scale 在 mesh-local 帧生效(INV-S2)。

**Accept (G-S2)**:
- 函数签名兼容(uniform_scale 路径调用不变);
- 新参数 `local_scale=None` 时行为与之前完全一致;
- `local_scale=(1.1, 1.0, 1.1)` 时,USD stage 里 socket prim 的 `xformOp:scale` 属性值为 `Vec3f(1.1, 1.0, 1.1)`;
- 单测新增一条:`local_scale=(1.1, 1.0, 1.1)` 与 `uniform_scale=1.1` 都设置时抛 ValueError。

---

### TS.3 — `spawn_fixture_scene` 与 `env_cfg.py` 联动

**改动 1**(`scene_assets.py::spawn_fixture_scene`):

```python
def spawn_fixture_scene(
    *,
    stage: Usd.Stage,
    socket_obj: Path,
    socket_sdf_collision: bool = False,
    socket_uniform_scale: float = SOCKET_UNIFORM_SCALE_DEFAULT,
    socket_local_scale: tuple[float, float, float] | None = None,   # 新增
) -> None:
    ...
    # 二选一
    if socket_local_scale is not None:
        socket_position = SOCKET_POSITION_M   # base 贴桌,深度轴 scale=1.0 时天然不变
        # mouth 位置也不变,由 constants.py 的 SOCKET_MOUTH_POSITION_M 直接使用
    else:
        socket_position, _ = socket_pose_for_uniform_scale(socket_uniform_scale)
    author_static_obj(
        ...,
        translation=socket_position,
        uniform_scale=socket_uniform_scale if socket_local_scale is None else SOCKET_UNIFORM_SCALE_DEFAULT,
        local_scale=socket_local_scale,
        ...,
    )
```

**关键**:local_scale 路径**不调用** `socket_pose_for_uniform_scale`——因为深度轴未缩放,base/mouth 天然贴桌/位置不变。调用了反而错。

**改动 2**(`env_cfg.py::Rj45CableInsertEnvCfg`):新增 cfg 字段

```python
    socket_local_scale: tuple[float, float, float] | None = (1.1, 1.0, 1.1)
```

**并在 make_coupled_physics_cfg 之外**——这是 env cfg 层的 socket 几何选项,通过 `spawn_fixture_scene` 传递。**保持 `socket_uniform_scale = 1.0` 不动**(向后兼容 C 线诊断)。

**改动 3**:调用链传递。`spawn_fixture_scene` 的调用点(通常在 env 构建期)加上 `socket_local_scale=cfg.socket_local_scale`。

**Accept (G-S3)**:
- env 构建后,USD stage 里 `/World/envs/env_0/Socket` 的 `xformOp:scale` = `Vec3f(1.1, 1.0, 1.1)`;
- Socket 的 xformOp:translate 为 `SOCKET_POSITION_M` 原值(**逐字节**);
- constants.py 中 `SOCKET_MOUTH_POSITION_M` / `CAVITY_DEPTH_*` 未被修改(grep 断言原值仍在)。

---

### TS.4 — 冒烟验收:自由空间 + teacher 长鉴(核心门)

**T4.1 自由空间冒烟**(300 步,reach stage):

```bash
python scripts/08_smoke_rl_env.py --stage reach --steps 300 --num-envs 1 \
    --root-raw-feedback --report-file logs/ts_freespace.json
```

Pass:`over_force=0`、`over_torque=0`、`through_bottom=0`、`raw_vbd_force_n<1.0`、无 NaN。**核实 socket 缩放没有引入意外接触**。

**T4.2 teacher 唇口穿越长鉴**(1200 步,insertion stage):

```bash
python scripts/08_smoke_rl_env.py --stage insertion --teacher --steps 1200 --num-envs 1 \
    --root-raw-feedback --teacher-max-insertion-step-m 0.00025 \
    --report-file logs/ts_teacher_insert_1p1x.json
```

**四条硬判据(全部满足才能进 PPO)**:

| 判据 | 阈值 | 意义 |
|------|------|------|
| `mean_insertion_depth_m` | ≥ **0.008** | 到达 success 深度 |
| `termination_counts["through_bottom"]` | == **0** | 未穿底(C 线在这里失败) |
| `termination_counts["over_force"]` | == **0** | 40N clamp 未被 45N 阈值击穿 |
| `termination_counts["over_torque"]` | == **0** | 4N·m clamp 未被 5N·m 阈值击穿 |

同时**G-COUP 复验**(不该退化):`gcoup_min_force_cosine > 0.9`、`gcoup_min_force_ratio ∈ [0.7, 1.3]`。

**Accept (G-S4)**:四条硬判据 + G-COUP 全过。

- **过 → 进 PPO(另立契约)**。
- **不过 → 按 §6 档位规则处理,不擅自跳档或改其他参数**。

---

## 4. 配置 diff 速查

| 文件 | 位置 | 改动 |
|------|------|------|
| `scene_assets.py` | `author_static_obj` 签名 | 新增 `local_scale` 可选参数;与 `uniform_scale` 互斥 |
| `scene_assets.py` | `author_static_obj` 实现 | 若 local_scale 非 None,`AddScaleOp().Set(Vec3f(sx,sy,sz))`;顺序保持 T·R·S |
| `scene_assets.py` | `spawn_fixture_scene` 签名 | 新增 `socket_local_scale` 参数 |
| `scene_assets.py` | `spawn_fixture_scene` 实现 | local_scale 路径**跳过** `socket_pose_for_uniform_scale`,直接用 `SOCKET_POSITION_M` |
| `env_cfg.py` | `Rj45CableInsertEnvCfg` | 新增 `socket_local_scale: tuple = (1.1, 1.0, 1.1)`;`socket_uniform_scale=1.0` 保留 |
| 构建期调用 | `spawn_fixture_scene(...)` | 新增 `socket_local_scale=cfg.socket_local_scale` |

**保持不动(逐字节)**:
- `constants.py` 全部深度/几何锚定常量;
- `SOCKET_POSITION_M`、`SOCKET_MOUTH_POSITION_M`、`SOCKET_QUAT_XYZW`、`SOCKET_OUTWARD_AXIS`、`TABLE_SURFACE_Z_M`;
- `rod_scene_hook.py`(plug、latch、D6、cable root、mount 挂载全部不动);
- `coupled_cfg.py`(A 路径、40N 泄压阀、`_rj45_root_body_mask`);
- teacher、reward、success、curriculum、reset_anchors、rsl_rl PPO cfg;
- `connector_cfg` 的接触参数(ke/gap/mu/kd);
- D6 全部参数;`proxy_relaxation`、`num_substeps`。

---

## 5. 门(Definition of Done)

| Gate | 内容 | 通过条件 |
|------|------|----------|
| G-S1 | quat 推导核对 | Python 输出记入 commit,mesh-local Y → 世界 -Z 确认 |
| G-S2 | `author_static_obj` 支持各向异性 | USD stage 里 scale 属性为 `Vec3f(1.1, 1.0, 1.1)`;单测通过 |
| G-S3 | `spawn_fixture_scene` 与 cfg 联动 | translate 逐字节原值;constants.py 全部深度常量 grep 无改动 |
| **G-S4** | **teacher 长鉴四条硬判据(核心门)** | 深度≥8mm、through_bottom=0、over_force=0、over_torque=0、G-COUP ratio/cos 达标 |

---

## 6. 档位递增规则(严禁跳档)

G-S4 不过时**只能**按下列顺序响应,严禁"配合调整 D6/teacher/接触参数":

**Case A:插入深度不足(<8mm),但 through_bottom=0 且 over_force=0**
- **动作**:scale 从 `(1.1, 1.0, 1.1)` 升到 `(1.15, 1.0, 1.15)`,重跑 G-S4。
- **严禁**:同时改 D6、改 teacher、改接触参数。

**Case B:插入到 ≥8mm 但 through_bottom > 0 或 over_force > 0**
- **说明**:几何余量够,但 teacher 推进太猛导致冲底/冲击。
- **动作**:**不动 scale,降 teacher 单步**——`--teacher-max-insertion-step-m 0.00025` → `0.0001`,重跑 G-S4。
- **严禁**:进一步放大 scale(会让穿底更严重)。

**Case C:1.15× 仍插入不足(<8mm)**
- **说明**:各向异性放大到 1.15× 仍不够,或 teacher 姿态门控本身太严。
- **动作**:**停,反馈用户**——需要审视 teacher 门控阈值(1.5mm/0.04rad 是否过松导致姿态未对齐就下压),而不是继续放大 scale 到 1.2×+(会进入 C 线的问题区)。

**Case D:任何轮出现 NaN 或 G-COUP 退化(ratio<0.7 或 cos<0.9)**
- **动作**:**立即停,反馈用户**。这不该发生(scale 变化不影响耦合通道);若发生说明有隐性 bug(scale op 顺序错、缩放帧错、或影响了其他求解路径)。

---

## 7. sim-to-real gap 记账(必须写入项目档案)

**在项目 README 或 `docs/sim2real_gaps.md`(若无则新建)追加一条**:

> **Gap:socket 各向异性水平放大 1.1×(2026-07)**
>
> - **是什么**:仿真 socket 沿 mesh-local X/Z(垂直插入轴)缩放 1.1×,Y(深度轴)不缩放。每侧水平余量从名义 0.95mm 扩大到 ~1.4mm。
> - **为什么**:补足官方 mesh 缺失的入口 lead-in 特征,让当前 teacher/策略在"接触即姿态门控关闭"的动力学下能完成插入。
> - **等价性偏差**:与真实 RJ45 相比,仿真 socket 内腔**从入口到底全程都松**,不只入口松。这与真实 socket 的"入口宽/深处紧"配合形态不同。
> - **影响**:(a) 插入 F/T 力信号偏弱;(b) latch 保持力偏低;(c) 策略学到的插入力控可能不足以应对真机紧配合。
> - **下一步(部署前必做)**:改用真正的入口 chamfer 版 socket,重跑 G-S4 并 fine-tune 策略;或在真机上做 domain randomization 覆盖公差范围。
> - **本 gap 引入时间**:_(commit hash)_ / _(日期)_
> - **本 gap 关闭标志**:socket 使用 chamfer 版且策略在 chamfer 版上重训通过 G-S4。

**加这条记账不是形式主义**——项目最容易死在"忘了自己曾经近似过什么"上。写下来,以后回来找不难。

---

## 8. 风险登记

| ID | 风险 | 应对 |
|----|------|------|
| RS-1 | Codex 在世界帧做缩放(误改 xformOp 顺序) | INV-S2 显式禁止;G-S2 断言 xformOp 属性值 |
| RS-2 | Codex 顺手动了 `CAVITY_DEPTH_*` 或 mouth-Z | INV-S3/S4 显式禁止;G-S3 grep 断言原值仍在 |
| RS-3 | Codex 把 plug 也缩放 | INV-S5 显式禁止;G-S3 检查 plug shape 相关代码 diff 为空 |
| RS-4 | quat 推导在项目 venv 里不成立(USD/Newton 版本差异) | G-S1 强制先验证,不符则停 |
| RS-5 | 1.1× 不够,Codex 擅自跳到 1.2×+ | §6 Case A/C 明确规则:先到 1.15×,不过则停 |
| RS-6 | 缩放触发 socket 与桌面接触突变 | T4.1 自由空间冒烟先跑,过了才进 T4.2 |
| RS-7 | 缩放隐性影响 SDF collision 烘焙(A 线诊断路径) | 本契约 B 线为主,`socket_sdf_collision=False`;A 线诊断路径独立 |

---

## 9. 构建顺序

```
G-S1 quat 推导核对(1 行 Python)
   → G-S2 `author_static_obj` 支持 local_scale(单测)
   → G-S3 `spawn_fixture_scene` 与 cfg 联动(grep 断言原常量不变)
   → T4.1 自由空间冒烟 300 步
   → G-S4 teacher 长鉴 1200 步(核心门)
   → 过 → 进 PPO(另立契约)
   → 不过 → §6 档位规则
```

---

## 10. 提交纪律

- **一 gate 一 commit**:G-S2、G-S3、G-S4 各自独立 commit,commit message 带 gate ID 和 JSON 路径。
- **diff 最小化**:G-S2 只允许改 `author_static_obj`;G-S3 只允许改 `spawn_fixture_scene` + `env_cfg.py` 新增字段;**任何超出 §4 表格范围的改动拒绝**。
- **JSON 归档**:所有 smoke 输出留在 `logs/ts_*.json`,不覆盖历史。
- **sim2real_gaps.md 记账在 G-S4 通过时一并提交**,不能后补。

---

## 11. 与前份契约的关系

- **接续** `CODEX_PLUG_D6_TD3_INCREMENTAL.md`——D6 拓扑保持,只补几何入口余量。
- **不覆盖任何 INV-D***。
- **不需要重跑 G-D3/D5/D6/D7**——它们由 B 线扫描已经确认稳定。

一句话:**你 B 线 D6 已经过 G-D3,现在缺的只是 1.1× 的入口余量。加上就进 PPO。**
