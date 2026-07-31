# 显式 PD 闭环不稳的分层诊断与修复顺序

## 背景

当前 TA.4c 已把重力矩改为从 Newton/IsaacLab 的真实 `body_com_jacobian_w` 和 sim body mass 计算。有限差分势能校验显示 ready pose 下的 hold torque 已正确：

```text
tau_grav ~= [0.000, -7.000, -0.143, 2.268, 0.030, -0.407, -0.000] Nm
```

`07_zero_action_hold.py --gravity_only` 已能稳定：plug 漂移约 0 mm，`max|qd|` 约 `1e-5 rad/s`。因此下一层问题不是重力矩，而是完整显式 PD 闭环：

```text
effort = tau_grav + kp * (q_target - q) - kd * qd
```

在当前高增益下快速饱和并进入振荡。

## 诊断顺序

1. 先测 `gravity_d`

   ```text
   effort = tau_grav - kd * qd
   ```

   如果稳定，说明 D 符号正确。如果发散，立即测 `gravity_d_reverse`：

   ```text
   effort = tau_grav + kd * qd
   ```

   若 `gravity_d_reverse` 稳，说明 IsaacLab/Newton 当前读到的 `joint_vel` 符号和 effort 正方向在显式控制链里相反，后续 PD 必须使用反向 D 项。

2. 再测 `gravity_p`

   ```text
   effort = tau_grav + kp * (q_target - q)
   ```

   如果 P-only 立刻饱和，重点看 `q_target - q` 的符号、目标更新和 P 增益。

3. 再测 `gravity_pd`

   ```text
   effort = tau_grav + kp * (q_target - q) - kd * qd
   ```

   如果 `gravity_d_reverse` 才稳，则对应测试：

   ```text
   effort = tau_grav + kp * (q_target - q) + kd * qd
   ```

   也就是 `--control_probe gravity_pd_reverse_d`。

4. 强制固定 ready target

   用 `--hold_target_default` 让每步目标固定为 default ready pose，绕过 Diff-IK 目标积分：

   ```text
   q_target = default_joint_pos[arm_joints]
   ```

   如果固定 target 后稳定，问题在目标积分路径；如果仍不稳，问题在显式 PD 增益。

5. 阶梯降低增益

   旧的高增益：

   ```text
   kp = [800, 800, 500, 400, 250, 200, 150]
   kd = [80, 80, 50, 40, 25, 20, 15]
   ```

   对 Newton 显式 torque + 240 Hz 来说过硬。已验证可稳定的默认增益为旧值的 1%：

   ```text
   kp = [8, 8, 5, 4, 2.5, 2, 1.5]
   kd = [0.8, 0.8, 0.5, 0.4, 0.25, 0.2, 0.15]
   ```

   后续如果需要提高响应速度，再用运行时缩放逐级上探：

   ```text
   --kp_scale 2 --kd_scale 2
   --kp_scale 5 --kd_scale 5
   --kp_scale 10 --kd_scale 10
   ```

## 命令

纯重力：

```bash
python scripts/07_zero_action_hold.py --device cuda:0 --warmup_steps 40 --hold_steps 40 --control_probe gravity
```

D-only：

```bash
python scripts/07_zero_action_hold.py --device cuda:0 --warmup_steps 40 --hold_steps 80 --control_probe gravity_d
```

反向 D-only：

```bash
python scripts/07_zero_action_hold.py --device cuda:0 --warmup_steps 40 --hold_steps 80 --control_probe gravity_d_reverse
```

P-only，固定 ready target：

```bash
python scripts/07_zero_action_hold.py --device cuda:0 --warmup_steps 40 --hold_steps 80 --control_probe gravity_p --hold_target_default
```

低增益 PD，固定 ready target：

```bash
python scripts/07_zero_action_hold.py --device cuda:0 --warmup_steps 40 --hold_steps 200 --control_probe gravity_pd --hold_target_default
```

## 需要看的日志字段

`logs/zero_action_hold_log.csv` 中重点看 step 1-5：

```text
q*_rad
q_target*_rad
qerr*_rad
qd*_rad_s
tau_grav*
pd_effort*
effort*
max_abs_qerr_rad
max_abs_pd_effort
max_abs_effort
```

判断规则：

- `gravity_d` 稳：D 符号正确。
- `gravity_d` 不稳但 `gravity_d_reverse` 稳：默认 PD 的 D 项需要改为 `+kd * qd`。
- `gravity_d` 和 `gravity_d_reverse` 都不稳：再降低 `kd_scale`，并检查 effort/velocity 索引映射。
- 本轮实测结论：旧 `kd` 下两个 D-only 分支都不稳，`kd_scale=0.01` 稳；旧 `kp` 的 P-only 不稳；旧值 1% 的完整 PD 在固定 target 和真实零动作目标积分路径下均稳定。
- `gravity_p` 不稳且 `qerr` 极小但 effort 很大：P 增益过硬。
- `gravity_p` 不稳且 `qerr` 在零动作下增长：目标积分或目标初始化错误。
- 固定 ready target 稳、非固定不稳：Diff-IK 目标积分路径有问题。
- 固定 ready target 仍不稳：显式 PD 增益需要降低。

## 验收

最终默认控制已通过：

```text
07_zero_action_hold.py --device cuda:0 --warmup_steps 40 --hold_steps 200
ZERO_ACTION_DRIVE_STABLE = True
final_plug_drift_mm = 0.000
tail_max_abs_qd_rad_s ~= 0.000005
```

通过后再继续 G1 和 PPO。
