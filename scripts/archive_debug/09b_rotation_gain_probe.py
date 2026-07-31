#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_newton/isaaclab_newton.assets.md
"""Rotation action gain calibration probe for the RJ45 Newton insertion task."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--warmup_steps", type=int, default=40)
parser.add_argument("--settle_steps", type=int, default=20)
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
from rj45_newton.utils.quaternion import quat_to_rotvec_wxyz, quat_xyzw_to_wxyz


def _as_torch(value):
    return value.torch if hasattr(value, "torch") else value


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


def _plug_pose_w(robot, plug_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    pos = _as_torch(robot.data.body_link_pos_w)[:, plug_idx].clone()
    quat_xyzw = _as_torch(robot.data.body_link_quat_w)[:, plug_idx].clone()
    return pos, quat_xyzw_to_wxyz(quat_xyzw)


def _finite_obs(obs: dict[str, torch.Tensor]) -> bool:
    return all(torch.isfinite(value).all().item() for value in obs.values())


def _safe_cos(vec: torch.Tensor, axis: torch.Tensor) -> float:
    norm = torch.linalg.norm(vec)
    if norm.item() <= 1.0e-12:
        return 0.0
    return torch.dot(vec / norm, axis).item()


def _translation_leak_mm(vec: torch.Tensor) -> float:
    return torch.linalg.norm(vec).item() * 1000.0


def main() -> None:
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    env = gym.make(args_cli.task, cfg=env_cfg)
    robot = env.unwrapped.scene["robot"]
    plug_idx, plug_name = _resolve_plug_body(robot, env_cfg.tool_link)
    dev = env.unwrapped.device

    axes = [
        ("+X", 3, 1.0, torch.tensor([1.0, 0.0, 0.0], device=dev)),
        ("-X", 3, -1.0, torch.tensor([-1.0, 0.0, 0.0], device=dev)),
        ("+Y", 4, 1.0, torch.tensor([0.0, 1.0, 0.0], device=dev)),
        ("-Y", 4, -1.0, torch.tensor([0.0, -1.0, 0.0], device=dev)),
        ("+Z", 5, 1.0, torch.tensor([0.0, 0.0, 1.0], device=dev)),
        ("-Z", 5, -1.0, torch.tensor([0.0, 0.0, -1.0], device=dev)),
    ]
    amplitudes = (0.25, 0.50, 1.00)
    pulse_lengths = (5, 10, 20)
    rows = []

    for axis_label, action_idx, sign, axis in axes:
        for amplitude in amplitudes:
            for pulse_steps in pulse_lengths:
                env.reset(seed=42)
                for _ in range(args_cli.warmup_steps):
                    action = torch.zeros(env.action_space.shape, device=dev)
                    obs, reward, _, _, _ = env.step(action)
                    if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
                        raise RuntimeError(f"Non-finite value during warmup for {axis_label}")
                p0, q0 = _plug_pose_w(robot, plug_idx)
                for _ in range(pulse_steps):
                    action = torch.zeros(env.action_space.shape, device=dev)
                    action[..., action_idx] = sign * amplitude
                    obs, reward, _, _, _ = env.step(action)
                    if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
                        raise RuntimeError(f"Non-finite value during pulse for {axis_label}")
                if args_cli.settle_steps > 0:
                    env.unwrapped._ema_actions.zero_()
                for _ in range(args_cli.settle_steps):
                    action = torch.zeros(env.action_space.shape, device=dev)
                    obs, reward, _, _, _ = env.step(action)
                    if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
                        raise RuntimeError(f"Non-finite value during settle for {axis_label}")
                p1, q1 = _plug_pose_w(robot, plug_idx)
                d_world = (p1 - p0)[0]
                rotvec = quat_to_rotvec_wxyz(q0, q1)[0]
                command_angle = sign * amplitude * pulse_steps * float(env_cfg.action_rotation_scale)
                actual_signed = torch.dot(rotvec, axis).item()
                gain = actual_signed / max(abs(command_angle), 1.0e-12)
                cos_axis = _safe_cos(rotvec, axis)
                rows.append(
                    {
                        "axis": axis_label,
                        "amplitude": amplitude,
                        "steps": pulse_steps,
                        "command_angle_deg": math.degrees(abs(command_angle)),
                        "actual_angle_deg": math.degrees(actual_signed),
                        "actual_rot_x": rotvec[0].item(),
                        "actual_rot_y": rotvec[1].item(),
                        "actual_rot_z": rotvec[2].item(),
                        "gain": gain,
                        "cos_axis": cos_axis,
                        "translation_leak_mm": _translation_leak_mm(d_world),
                        "status": "PASS" if cos_axis > 0.9 and gain > 0.0 and torch.isfinite(rotvec).all().item() else "FAIL",
                    }
                )

    pair_ok = True
    by_key = {(row["axis"], row["amplitude"], row["steps"]): row for row in rows}
    for axis in ("X", "Y", "Z"):
        for amplitude in amplitudes:
            for steps in pulse_lengths:
                pos = by_key[(f"+{axis}", amplitude, steps)]
                neg = by_key[(f"-{axis}", amplitude, steps)]
                pair_cos = 1.0 if pos["gain"] > 0.0 and neg["gain"] > 0.0 else -1.0
                mag_ratio = abs(pos["actual_angle_deg"]) / max(abs(neg["actual_angle_deg"]), 1.0e-12)
                pos["pair_direction_cos"] = pair_cos
                neg["pair_direction_cos"] = pair_cos
                pos["pair_magnitude_ratio"] = mag_ratio
                neg["pair_magnitude_ratio"] = 1.0 / max(mag_ratio, 1.0e-12)
                ok = pair_cos > 0.95 and 0.7 <= mag_ratio <= 1.3
                pair_ok = pair_ok and ok
                if not ok:
                    pos["status"] = "FAIL"
                    neg["status"] = "FAIL"
    for row in rows:
        row.setdefault("pair_direction_cos", float("nan"))
        row.setdefault("pair_magnitude_ratio", float("nan"))

    overall = pair_ok and all(row["status"] == "PASS" for row in rows)
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = log_dir / "rotation_gain_probe_log.csv"
    report_path = log_dir / "rotation_gain_probe_report.md"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Rotation Gain Probe",
        "",
        f"- task: `{args_cli.task}`",
        f"- action_rotation_scale: `{env_cfg.action_rotation_scale}`",
        f"- warmup_steps: `{args_cli.warmup_steps}`",
        f"- settle_steps: `{args_cli.settle_steps}`",
        f"- plug body: `{plug_name}` (`{plug_idx}`)",
        f"- ROTATION_GAIN_CALIBRATION_OK = {overall}",
        "",
        "| axis | amplitude | steps | command angle deg | actual angle deg | gain | cos axis | translation leak mm | pair direction cos | pair magnitude ratio | status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['axis']} | {row['amplitude']:.2f} | {row['steps']} | "
            f"{row['command_angle_deg']:.3f} | {row['actual_angle_deg']:.3f} | "
            f"{row['gain']:.3f} | {row['cos_axis']:.3f} | {row['translation_leak_mm']:.3f} | "
            f"{row['pair_direction_cos']:.3f} | {row['pair_magnitude_ratio']:.3f} | {row['status']} |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"ROTATION_GAIN_CALIBRATION_OK = {overall}")
    print(f"[INFO] wrote {report_path}")
    print(f"[INFO] wrote {csv_path}")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
