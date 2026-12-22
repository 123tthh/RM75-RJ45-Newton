# 旋转动作 Probe 修复思路

## 背景

`06_ee_delta_check_lab.py` 已验证 6 个平移动作均能沿正确世界轴移动，`-Z` 插入方向也通过 G1。但旋转 probe 仍失败：

- `+roll/+pitch/+yaw` 都产生了非零旋转；
- 同时伴随很大的 plug world position 漂移；
- 旋转轴与命令世界轴的 `cos_axis` 很低。

这说明问题不在 `env.step()` 路径，也不在 Newton 是否执行力矩；问题集中在 action 中的角速度目标如何被映射到 7 个机械臂关节增量。

## 根因

当前 `_apply_action()` 使用单个 6D damped least-squares：

```python
dq = J^T (J J^T + lambda I)^-1 [dpos, drot]
```

其中 `J = [Jv; Jw]`，`Jv` 是 plug link origin 的线速度 Jacobian，`Jw` 是角速度 Jacobian。

这个求解器对 6 个任务维度做一次统一最小二乘。问题是：

1. 平移行单位是 m/rad，角速度行单位是 rad/rad，数值尺度不同；
2. 纯旋转命令虽然设置了 `dpos=0`，但最小二乘仍可能为了更好满足 `drot` 而牺牲 `Jv dq ~= 0`；
3. 对插入任务而言，旋转动作应该尽量绕 plug 当前 origin 原地转，而不是拖着 plug 做大半径位移。

因此旋转 probe 的正确修复点不是改 probe，也不是把 action 从世界系预旋到 base 系，而是修改 `dq` 求解器。

实测分层 IK 后，控制器内部预测已经满足：

- `Jv * dq ~= 0`
- `Jw * dq ~= drot`

但默认 `action_rotation_scale=0.02 rad/step` 对当前显式 PD + 保守 effort limit 仍然过快。目标关节路径每步变化太大，实际动力学跟踪滞后后会偏离 kinematic 零空间路径。因此还需要把旋转动作尺度降到保守值。

最后一层实测问题是四元数顺序。IsaacLab Newton 文档中 `body_link_quat_w` 使用 `xyzw`，但本项目已有的姿态工具函数按 `wxyz` 计算。旋转 probe 原先直接把 `body_link_quat_w` 当作 `wxyz` 使用，会导致实际绕 X/Y/Z 正确转动时，报告里却显示旋转轴 `cos_axis` 接近 0。

因此最终修复包含两部分：

- 控制器仍使用 Newton 的世界系 Jacobian 求关节增量；
- 所有进入项目内部姿态误差、reward、probe 判据的 plug quaternion，都先从 Newton `xyzw` 转为项目内部 `wxyz`。

## 修复策略

采用分层任务空间 IK：

1. **平移优先**：

   ```python
   dq_pos = pinv_damped(Jv) @ dpos
   ```

2. **构造平移零空间**：

   ```python
   N = I - pinv_damped(Jv) @ Jv
   ```

3. **旋转只在平移零空间里求解**：

   ```python
   Jw_N = Jw @ N
   dq_rot = N @ (pinv_damped(Jw_N) @ drot)
   ```

4. **合成并限速**：

   ```python
   dq_raw = dq_pos + dq_rot
   dq = scale_to_max_abs(dq_raw, 3deg)
   ```

   注意：这里不能逐关节独立 `clamp`。逐元素裁剪会改变 `dq` 的方向，从而破坏上一步构造出的平移零空间，导致纯旋转动作再次产生 plug origin 大平移。正确做法是对整条 7 维关节增量向量按比例缩放，让最大关节步长不超过限制，同时保留方向。

这样做的含义：

- 平移动作仍然优先保证 `+X/-X/+Y/-Y/+Z/-Z` 方向正确；
- 纯旋转动作先锁住 plug origin 的平移，再用剩余自由度实现姿态变化；
- 7-DOF 机械臂在固定 3 个平移自由度后还剩约 4 个自由度，通常足够实现局部姿态调整。

同时将：

```python
action_rotation_scale = 0.004
```

作为当前显式 PD 控制下的保守默认值。这个尺度仍能在 40 step probe 中产生可测姿态变化，但不会像 `0.02` 那样强迫控制器快速跟踪大角度姿态目标。

## 四元数约定修复

在读取 plug link pose 时统一转换：

```python
quat_xyzw = robot.data.body_link_quat_w[:, plug_body_id]
quat_wxyz = torch.cat((quat_xyzw[:, 3:4], quat_xyzw[:, 0:3]), dim=-1)
```

修复位置：

- `source/rj45_newton/tasks/rj45_insert/rj45_insert_env.py::_plug_pose_w()`
- `scripts/06_ee_delta_check_lab.py::_plug_pose_w()`

这样可以保证：

- Newton 资产数据仍按其原始格式读取；
- 项目内 `_quat_rotate_wxyz()`、`_quat_inverse_wxyz()`、`_quat_mul_wxyz()` 不需要重写；
- reward、reset 误差统计、G1 probe 的姿态判据使用同一种四元数顺序。

## 验收标准

修复后运行：

```bash
cd /home/gtk/tianji_netwon_ws/external/IsaacLab
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
cd /home/gtk/rj45_newton_insertion
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}
/home/gtk/miniconda3/envs/newton312/bin/python scripts/06_ee_delta_check_lab.py \
  --device cuda:0 --hold_steps 40 --settle_steps 40
```

期望：

- 6 个 translation probe 仍然 PASS；
- `+roll/+pitch/+yaw` 至少不再出现几百 mm 的大漂移；
- rotation `cos_axis` 明显改善，并满足 probe 中的 dominant-axis 判据；
- `PHYSICS_ACTION_MAP_OK=True` 和 `G1: PASS` 保持不变。

## 注意

当前 `06_ee_delta_check_lab.py` 的 overall G1 只把平移和 `-Z` 作为硬门槛；旋转项即使 FAIL，G1 仍可能 PASS。修复旋转项是为了后续训练完整 6D action，而不是为了让现有 G1 文本变绿。
