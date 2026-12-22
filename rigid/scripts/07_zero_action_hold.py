#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/register_rl_env_gym.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Zero-action hold probe for separating drive instability from Jacobian issues."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--warmup_steps", type=int, default=40)
parser.add_argument("--hold_steps", type=int, default=200)
parser.add_argument("--plug_drift_limit_mm", type=float, default=5.0)
parser.add_argument("--qd_limit", type=float, default=0.02)
parser.add_argument("--tail_window", type=int, default=20)
parser.add_argument("--log_csv", type=Path, default=Path("logs/zero_action_hold_log.csv"))
parser.add_argument("--report", type=Path, default=Path("logs/zero_action_hold_report.md"))
parser.add_argument("--gravity_only", action="store_true", help="Set explicit PD kp=kd=0 and hold with gravity feedforward only.")
parser.add_argument(
    "--control_probe",
    choices=("gravity", "gravity_d", "gravity_d_reverse", "gravity_p", "gravity_pd", "gravity_pd_reverse_d"),
    default="gravity_pd",
    help="Select the explicit effort branch used by the environment.",
)
parser.add_argument(
    "--hold_target_default",
    action="store_true",
    help="Force q_target to the default ready pose each step, bypassing Diff-IK target integration.",
)
parser.add_argument("--kp_scale", type=float, default=1.0, help="Runtime scale applied to explicit P gains.")
parser.add_argument("--kd_scale", type=float, default=1.0, help="Runtime scale applied to explicit D gains.")
parser.add_argument("--gui", action="store_true", help="Open the local Isaac Lab Kit GUI via '--viz kit'.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.gui:
    os.environ["HEADLESS"] = "0"
    os.environ["LIVESTREAM"] = "0"
    args_cli.visualizer = ["kit"]
    args_cli.visualizer_explicit = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import rj45_newton.tasks.rj45_insert  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from rj45_newton.tasks.rj45_insert.constants import ARM_JOINT_NAMES


def _as_torch(value):
    return value.torch if hasattr(value, "torch") else value


def _finite_obs(obs: dict[str, torch.Tensor]) -> bool:
    return all(torch.isfinite(value).all().item() for value in obs.values())


def _resolve_plug_body(robot, tool_link: str) -> tuple[int, str]:
    plug_ids, plug_names = robot.find_bodies(tool_link, preserve_order=True)
    if len(plug_ids) == 1:
        return plug_ids[0], plug_names[0]
    candidates = [(idx, name) for idx, name in enumerate(robot.body_names) if tool_link in name or "rj45_plug" in name]
    if candidates:
        idx, name = max(candidates, key=lambda item: len(item[1]))
        return idx, name
    plug_ids, plug_names = robot.find_bodies("tn__4C2_rigid_body_", preserve_order=True)
    if len(plug_ids) == 1:
        return plug_ids[0], plug_names[0]
    raise RuntimeError(f"Unable to resolve plug body for {tool_link}: {robot.body_names}")


def _resolve_arm_joint_ids(robot) -> tuple[list[int], list[str]]:
    joint_ids, joint_names = robot.find_joints(list(ARM_JOINT_NAMES), preserve_order=True)
    if len(joint_ids) != len(ARM_JOINT_NAMES):
        raise RuntimeError(f"Expected 7 arm joints, got {len(joint_ids)}: {joint_names}")
    return list(joint_ids), list(joint_names)


def _plug_pos_w(robot, plug_idx: int) -> torch.Tensor:
    return _as_torch(robot.data.body_link_pos_w)[:, plug_idx].clone()


def _arm_joint_pos_vel(robot, arm_joint_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    joint_pos = _as_torch(robot.data.joint_pos)[:, arm_joint_ids].clone()
    joint_vel = _as_torch(robot.data.joint_vel)[:, arm_joint_ids].clone()
    return joint_pos, joint_vel


def _env_arm_tensor(env_unwrapped, attr_name: str) -> torch.Tensor:
    return getattr(env_unwrapped, attr_name).detach().clone()


def _make_row(
    step: int,
    phase: str,
    plug_pos: torch.Tensor,
    plug_pos0: torch.Tensor,
    q: torch.Tensor,
    q0: torch.Tensor,
    qd: torch.Tensor,
    q_target: torch.Tensor,
    tau_grav: torch.Tensor,
    pd_effort: torch.Tensor,
    effort: torch.Tensor,
) -> dict:
    plug_delta = (plug_pos - plug_pos0)[0]
    plug_drift_mm = torch.linalg.norm(plug_delta).item() * 1000.0
    q_delta = (q - q0)[0]
    row = {
        "step": step,
        "phase": phase,
        "plug_x_m": plug_pos[0, 0].item(),
        "plug_y_m": plug_pos[0, 1].item(),
        "plug_z_m": plug_pos[0, 2].item(),
        "plug_dx_mm": plug_delta[0].item() * 1000.0,
        "plug_dy_mm": plug_delta[1].item() * 1000.0,
        "plug_dz_mm": plug_delta[2].item() * 1000.0,
        "plug_drift_mm": plug_drift_mm,
        "max_abs_joint_drift_rad": torch.max(torch.abs(q_delta)).item(),
        "max_abs_qd_rad_s": torch.max(torch.abs(qd[0])).item(),
        "max_abs_qerr_rad": torch.max(torch.abs(q_target[0] - q[0])).item(),
        "max_abs_tau_grav": torch.max(torch.abs(tau_grav[0])).item(),
        "max_abs_pd_effort": torch.max(torch.abs(pd_effort[0])).item(),
        "max_abs_effort": torch.max(torch.abs(effort[0])).item(),
    }
    for idx in range(q.shape[1]):
        row[f"q{idx + 1}_rad"] = q[0, idx].item()
        row[f"q_target{idx + 1}_rad"] = q_target[0, idx].item()
        row[f"qerr{idx + 1}_rad"] = (q_target[0, idx] - q[0, idx]).item()
        row[f"dq{idx + 1}_rad"] = q_delta[idx].item()
        row[f"qd{idx + 1}_rad_s"] = qd[0, idx].item()
        row[f"tau_grav{idx + 1}"] = tau_grav[0, idx].item()
        row[f"pd_effort{idx + 1}"] = pd_effort[0, idx].item()
        row[f"effort{idx + 1}"] = effort[0, idx].item()
    return row


def _print_row(row: dict) -> None:
    print(
        f"[ZERO_HOLD] step={row['step']:04d} phase={row['phase']} "
        f"plug_drift={row['plug_drift_mm']:.3f}mm "
        f"dxyz=({row['plug_dx_mm']:.3f},{row['plug_dy_mm']:.3f},{row['plug_dz_mm']:.3f})mm "
        f"joint_drift={row['max_abs_joint_drift_rad']:.6f}rad "
        f"max|qd|={row['max_abs_qd_rad_s']:.6f}rad/s "
        f"max|qerr|={row['max_abs_qerr_rad']:.6f}rad "
        f"max|pd|={row['max_abs_pd_effort']:.3f}Nm "
        f"max|eff|={row['max_abs_effort']:.3f}Nm"
    )


def main() -> None:
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.unwrapped._gravity_only_control = bool(args_cli.gravity_only)
    env.unwrapped._control_probe_mode = "gravity" if args_cli.gravity_only else args_cli.control_probe
    env.unwrapped._hold_target_default = bool(args_cli.hold_target_default)
    env.unwrapped._joint_kp_runtime_scale = float(args_cli.kp_scale)
    env.unwrapped._joint_kd_runtime_scale = float(args_cli.kd_scale)
    robot = env.unwrapped.scene["robot"]
    plug_idx, plug_name = _resolve_plug_body(robot, env_cfg.tool_link)
    arm_joint_ids, arm_joint_names = _resolve_arm_joint_ids(robot)
    dev = env.unwrapped.device

    obs, _ = env.reset(seed=42)
    if not _finite_obs(obs):
        raise RuntimeError("Non-finite observation after reset")

    plug_pos0 = _plug_pos_w(robot, plug_idx)
    q0, qd0 = _arm_joint_pos_vel(robot, arm_joint_ids)
    tau_ready = env.unwrapped._gravity_comp().detach().clone()
    effort_ready = torch.zeros_like(tau_ready)
    effort_limit = robot.data.joint_effort_limits.torch[:, arm_joint_ids].detach().clone()
    tau_headroom_ratio = torch.max(torch.abs(tau_ready) / torch.clamp(effort_limit, min=1.0e-6), dim=1).values
    print(f"[ZERO_HOLD] gravity_only={args_cli.gravity_only}")
    print(f"[ZERO_HOLD] control_probe={env.unwrapped._control_probe_mode}")
    print(f"[ZERO_HOLD] hold_target_default={args_cli.hold_target_default}")
    print(f"[ZERO_HOLD] kp_scale={args_cli.kp_scale}, kd_scale={args_cli.kd_scale}")
    print(f"[ZERO_HOLD] ready tau_grav={tau_ready[0].detach().cpu().tolist()}")
    print(f"[ZERO_HOLD] effort_limit={effort_limit[0].detach().cpu().tolist()}")
    print(f"[ZERO_HOLD] max |tau_grav|/limit={tau_headroom_ratio[0].item():.6f}")
    rows = [
        _make_row(
            0,
            "start",
            plug_pos0,
            plug_pos0,
            q0,
            q0,
            qd0,
            _env_arm_tensor(env.unwrapped, "_last_q_target"),
            tau_ready,
            torch.zeros_like(tau_ready),
            effort_ready,
        )
    ]
    _print_row(rows[-1])

    total_steps = args_cli.warmup_steps + args_cli.hold_steps
    print_steps = {1, args_cli.warmup_steps, total_steps}
    print_steps.update(range(0, total_steps + 1, 40))
    action = torch.zeros(env.action_space.shape, device=dev)

    for step in range(1, total_steps + 1):
        obs, reward, _, _, _ = env.step(action)
        if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
            raise RuntimeError(f"Non-finite rollout value at step {step}")
        phase = "warmup" if step <= args_cli.warmup_steps else "hold"
        plug_pos = _plug_pos_w(robot, plug_idx)
        q, qd = _arm_joint_pos_vel(robot, arm_joint_ids)
        row = _make_row(
            step,
            phase,
            plug_pos,
            plug_pos0,
            q,
            q0,
            qd,
            _env_arm_tensor(env.unwrapped, "_last_q_target"),
            _env_arm_tensor(env.unwrapped, "_last_tau_grav"),
            _env_arm_tensor(env.unwrapped, "_last_arm_pd_effort"),
            _env_arm_tensor(env.unwrapped, "_last_arm_effort"),
        )
        rows.append(row)
        if step in print_steps:
            _print_row(row)

    tail_window = max(1, min(args_cli.tail_window, len(rows) - 1))
    tail_rows = rows[-tail_window:]
    final = rows[-1]
    max_plug_drift_mm = max(row["plug_drift_mm"] for row in rows)
    max_joint_drift_rad = max(row["max_abs_joint_drift_rad"] for row in rows)
    tail_max_qd = max(row["max_abs_qd_rad_s"] for row in tail_rows)
    drive_stable = final["plug_drift_mm"] < args_cli.plug_drift_limit_mm and tail_max_qd < args_cli.qd_limit

    if drive_stable:
        conclusion_code = "DRIVE_STABLE_JACOBIAN_NEXT"
        conclusion = (
            "零动作 hold 达到 mm 级稳定，驱动/出力链先验通过。下一步应检查非零 dq 路径："
            "_ee_jacobian 与已验证 analytic_plug_jacobian 在 ready pose 处交叉校验，误差目标 <1e-3，然后重跑 G1。"
        )
    else:
        conclusion_code = "DRIVE_UNSTABLE_NOT_JACOBIAN"
        reasons = []
        if max_plug_drift_mm >= 100.0:
            reasons.append(f"plug 最大漂移 {max_plug_drift_mm:.1f} mm，达到百 mm 量级")
        if final["plug_drift_mm"] >= args_cli.plug_drift_limit_mm:
            reasons.append(f"最终 plug 漂移 {final['plug_drift_mm']:.3f} mm 超过阈值 {args_cli.plug_drift_limit_mm:.3f} mm")
        if tail_max_qd >= args_cli.qd_limit:
            reasons.append(f"末尾 {tail_window} 步 max|qd| 峰值 {tail_max_qd:.6f} rad/s 未收敛到 {args_cli.qd_limit:.6f} rad/s 以下")
        reason_text = "；".join(reasons) if reasons else "零动作 hold 未满足稳定判据"
        conclusion = (
            f"{reason_text}。重力矩若已通过 gravity-only 自检，则下一步应看 CSV 中 step 1-5 的 "
            "qerr/pd_effort/effort：若 gravity_d 稳而 gravity_p/gravity_pd 不稳，优先降低显式 P 增益或"
            "修正 q_target；若 gravity_d 也不稳，优先检查 D 符号。"
        )

    args_cli.log_csv.parent.mkdir(parents=True, exist_ok=True)
    with args_cli.log_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Zero Action Hold Probe",
        "",
        f"- task: `{args_cli.task}`",
        f"- num_envs: `1`",
        f"- warmup_steps: `{args_cli.warmup_steps}`",
        f"- hold_steps: `{args_cli.hold_steps}`",
        f"- gravity_only: `{args_cli.gravity_only}`",
        f"- control_probe: `{env.unwrapped._control_probe_mode}`",
        f"- hold_target_default: `{args_cli.hold_target_default}`",
        f"- kp_scale: `{args_cli.kp_scale}`",
        f"- kd_scale: `{args_cli.kd_scale}`",
        f"- plug body: `{plug_name}` (`{plug_idx}`)",
        f"- arm joints: `{', '.join(arm_joint_names)}`",
        f"- plug_drift_limit_mm: `{args_cli.plug_drift_limit_mm}`",
        f"- qd_limit_rad_s: `{args_cli.qd_limit}`",
        f"- ready_tau_grav: `{[round(value, 6) for value in tau_ready[0].detach().cpu().tolist()]}`",
        f"- effort_limit: `{[round(value, 6) for value in effort_limit[0].detach().cpu().tolist()]}`",
        f"- max_abs_ready_tau_grav_over_limit: `{tau_headroom_ratio[0].item():.6f}`",
        "",
        "## Summary",
        "",
        f"- final_plug_drift_mm: `{final['plug_drift_mm']:.6f}`",
        f"- max_plug_drift_mm: `{max_plug_drift_mm:.6f}`",
        f"- final_max_abs_joint_drift_rad: `{final['max_abs_joint_drift_rad']:.9f}`",
        f"- max_abs_joint_drift_rad: `{max_joint_drift_rad:.9f}`",
        f"- final_max_abs_qd_rad_s: `{final['max_abs_qd_rad_s']:.9f}`",
        f"- tail_max_abs_qd_rad_s: `{tail_max_qd:.9f}`",
        f"- ZERO_ACTION_DRIVE_STABLE: `{drive_stable}`",
        f"- ZERO_ACTION_CONCLUSION: `{conclusion_code}`",
        "",
        "## Automatic Conclusion",
        "",
        conclusion,
        "",
        "## Checkpoints",
        "",
        "| step | phase | plug drift mm | dxyz mm | max joint drift rad | max qd rad/s |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    checkpoint_steps = {0, 1, args_cli.warmup_steps, total_steps}
    checkpoint_steps.update(range(0, total_steps + 1, 40))
    for row in rows:
        if row["step"] in checkpoint_steps:
            lines.append(
                f"| {row['step']} | {row['phase']} | {row['plug_drift_mm']:.6f} | "
                f"({row['plug_dx_mm']:.3f}, {row['plug_dy_mm']:.3f}, {row['plug_dz_mm']:.3f}) | "
                f"{row['max_abs_joint_drift_rad']:.9f} | {row['max_abs_qd_rad_s']:.9f} |"
            )
    args_cli.report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"ZERO_ACTION_DRIVE_STABLE = {drive_stable}")
    print(f"ZERO_ACTION_CONCLUSION = {conclusion_code}")
    print(f"[INFO] wrote {args_cli.report}")
    print(f"[INFO] wrote {args_cli.log_csv}")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
