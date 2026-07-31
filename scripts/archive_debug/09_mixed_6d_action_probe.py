#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_newton/isaaclab_newton.assets.md
"""Mixed 6D action probe for the RJ45 Newton insertion task."""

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
parser.add_argument("--pulse_steps", type=int, default=5)
parser.add_argument("--settle_steps", type=int, default=20)
parser.add_argument("--magnitude", type=float, default=0.5)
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


def _leak_mm(vec: torch.Tensor, axis: torch.Tensor) -> float:
    along = torch.dot(vec, axis) * axis
    return torch.linalg.norm(vec - along).item() * 1000.0


def _run_zero_action_check(env, robot, plug_idx: int, steps: int, dev: str) -> tuple[bool, float]:
    env.reset(seed=7)
    p0, _ = _plug_pose_w(robot, plug_idx)
    for _ in range(steps):
        action = torch.zeros(env.action_space.shape, device=dev)
        obs, reward, _, _, _ = env.step(action)
        if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
            return False, float("inf")
    p1, _ = _plug_pose_w(robot, plug_idx)
    drift_mm = torch.linalg.norm(p1 - p0, dim=-1).max().item() * 1000.0
    return drift_mm < 3.0, drift_mm


def main() -> None:
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    env_cfg.ik_diagnostics_enabled = True
    env = gym.make(args_cli.task, cfg=env_cfg)
    robot = env.unwrapped.scene["robot"]
    plug_idx, plug_name = _resolve_plug_body(robot, env_cfg.tool_link)
    dev = env.unwrapped.device

    probes = [
        ("+X +roll", (1.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        ("+Y +pitch", (0.0, 1.0, 0.0), (0.0, 1.0, 0.0)),
        ("-Z +yaw", (0.0, 0.0, -1.0), (0.0, 0.0, 1.0)),
        ("+X -pitch", (1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
        ("-Y +roll", (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)),
        ("-Z -yaw", (0.0, 0.0, -1.0), (0.0, 0.0, -1.0)),
    ]
    rows = []
    zero_ok, zero_drift_mm = _run_zero_action_check(env, robot, plug_idx, args_cli.warmup_steps, dev)

    for label, pos_axis_tuple, rot_axis_tuple in probes:
        env.reset(seed=42)
        pos_axis = torch.tensor(pos_axis_tuple, device=dev, dtype=torch.float32)
        rot_axis = torch.tensor(rot_axis_tuple, device=dev, dtype=torch.float32)
        for _ in range(args_cli.warmup_steps):
            action = torch.zeros(env.action_space.shape, device=dev)
            obs, reward, _, _, _ = env.step(action)
            if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
                raise RuntimeError(f"Non-finite rollout value during warmup for probe {label}")
        p0, q0 = _plug_pose_w(robot, plug_idx)
        last_diag = {}
        for _ in range(args_cli.pulse_steps):
            action = torch.zeros(env.action_space.shape, device=dev)
            action[..., 0:3] = pos_axis * args_cli.magnitude
            action[..., 3:6] = rot_axis * args_cli.magnitude
            obs, reward, _, _, _ = env.step(action)
            if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
                raise RuntimeError(f"Non-finite rollout value during pulse for probe {label}")
            last_diag = getattr(env.unwrapped, "_last_ik_diagnostics", {})
        if args_cli.settle_steps > 0:
            env.unwrapped._ema_actions.zero_()
        for _ in range(args_cli.settle_steps):
            action = torch.zeros(env.action_space.shape, device=dev)
            obs, reward, _, _, _ = env.step(action)
            if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
                raise RuntimeError(f"Non-finite rollout value during settle for probe {label}")
        p1, q1 = _plug_pose_w(robot, plug_idx)
        d_world = (p1 - p0)[0]
        rotvec = quat_to_rotvec_wxyz(q0, q1)[0]
        dpos_cmd = pos_axis * (args_cli.magnitude * args_cli.pulse_steps * float(env_cfg.action_position_scale))
        drot_cmd = rot_axis * (args_cli.magnitude * args_cli.pulse_steps * float(env_cfg.action_rotation_scale))
        trans_cos = _safe_cos(d_world, pos_axis)
        rot_cos = _safe_cos(rotvec, rot_axis)
        trans_along = torch.dot(d_world, pos_axis).item()
        rot_along = torch.dot(rotvec, rot_axis).item()
        trans_ratio = trans_along / max(torch.linalg.norm(dpos_cmd).item(), 1.0e-12)
        rot_ratio = rot_along / max(torch.linalg.norm(drot_cmd).item(), 1.0e-12)
        finite = torch.isfinite(d_world).all().item() and torch.isfinite(rotvec).all().item()
        correct_sign = trans_along > 0.0 and rot_along > 0.0
        status = "PASS" if finite and correct_sign and trans_cos > 0.8 and rot_cos > 0.8 and zero_ok else "FAIL"
        rotation_from_translation = last_diag.get(
            "rotation_from_translation", torch.full((1, 3), float("nan"), device=dev)
        )[0]
        translation_from_rotation = last_diag.get(
            "translation_from_rotation", torch.full((1, 3), float("nan"), device=dev)
        )[0]
        rows.append(
            {
                "probe": label,
                "cmd_dpos_x": dpos_cmd[0].item(),
                "cmd_dpos_y": dpos_cmd[1].item(),
                "cmd_dpos_z": dpos_cmd[2].item(),
                "actual_dx_mm": d_world[0].item() * 1000.0,
                "actual_dy_mm": d_world[1].item() * 1000.0,
                "actual_dz_mm": d_world[2].item() * 1000.0,
                "translation_cos": trans_cos,
                "cmd_drot_x": drot_cmd[0].item(),
                "cmd_drot_y": drot_cmd[1].item(),
                "cmd_drot_z": drot_cmd[2].item(),
                "actual_rot_x": rotvec[0].item(),
                "actual_rot_y": rotvec[1].item(),
                "actual_rot_z": rotvec[2].item(),
                "rotation_cos": rot_cos,
                "translation_magnitude_ratio": trans_ratio,
                "rotation_magnitude_ratio": rot_ratio,
                "translation_leakage_mm": _leak_mm(d_world, pos_axis),
                "translation_task_error": last_diag.get("translation_task_error", torch.tensor([float("nan")]))[0].item(),
                "rotation_task_error": last_diag.get("rotation_task_error", torch.tensor([float("nan")]))[0].item(),
                "rotation_from_translation_x": rotation_from_translation[0].item(),
                "rotation_from_translation_y": rotation_from_translation[1].item(),
                "rotation_from_translation_z": rotation_from_translation[2].item(),
                "translation_from_rotation_x_mm": translation_from_rotation[0].item() * 1000.0,
                "translation_from_rotation_y_mm": translation_from_rotation[1].item() * 1000.0,
                "translation_from_rotation_z_mm": translation_from_rotation[2].item() * 1000.0,
                "status": status,
            }
        )

    overall = zero_ok and all(row["status"] == "PASS" for row in rows)
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = log_dir / "mixed_6d_action_log.csv"
    report_path = log_dir / "mixed_6d_action_report.md"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Mixed 6D Action Probe",
        "",
        f"- task: `{args_cli.task}`",
        f"- magnitude: `{args_cli.magnitude}`",
        f"- warmup_steps: `{args_cli.warmup_steps}`",
        f"- pulse_steps: `{args_cli.pulse_steps}`",
        f"- settle_steps: `{args_cli.settle_steps}`",
        f"- plug body: `{plug_name}` (`{plug_idx}`)",
        f"- zero_action_ok: `{zero_ok}`",
        f"- zero_action_drift_mm: `{zero_drift_mm:.6f}`",
        f"- MIXED_6D_ACTION_MAP_OK = {overall}",
        "",
        "| probe | command dpos (m) | actual displacement (mm) | translation cos | command drot (rad) | actual rotvec (rad) | rotation cos | translation ratio | rotation ratio | translation leakage mm | status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['probe']} | "
            f"({row['cmd_dpos_x']:.5f}, {row['cmd_dpos_y']:.5f}, {row['cmd_dpos_z']:.5f}) | "
            f"({row['actual_dx_mm']:.3f}, {row['actual_dy_mm']:.3f}, {row['actual_dz_mm']:.3f}) | "
            f"{row['translation_cos']:.3f} | "
            f"({row['cmd_drot_x']:.5f}, {row['cmd_drot_y']:.5f}, {row['cmd_drot_z']:.5f}) | "
            f"({row['actual_rot_x']:.5f}, {row['actual_rot_y']:.5f}, {row['actual_rot_z']:.5f}) | "
            f"{row['rotation_cos']:.3f} | "
            f"{row['translation_magnitude_ratio']:.3f} | {row['rotation_magnitude_ratio']:.3f} | "
            f"{row['translation_leakage_mm']:.3f} | {row['status']} |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"MIXED_6D_ACTION_MAP_OK = {overall}")
    print(f"[INFO] wrote {report_path}")
    print(f"[INFO] wrote {csv_path}")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
