#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_newton/isaaclab_newton.assets.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Black-box Isaac Lab EE-delta action probe for the RJ45 insertion task."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--hold_steps", type=int, default=40)
parser.add_argument("--settle_steps", type=int, default=40)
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


def main() -> None:
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    env = gym.make(args_cli.task, cfg=env_cfg)
    robot = env.unwrapped.scene["robot"]
    plug_idx, plug_name = _resolve_plug_body(robot, env_cfg.tool_link)
    dev = env.unwrapped.device
    hold = args_cli.hold_steps
    settle = args_cli.settle_steps
    pos_scale = float(env_cfg.action_position_scale)

    probes = [
        ("+X", 0, 1.0, torch.tensor([1.0, 0.0, 0.0], device=dev)),
        ("-X", 0, -1.0, torch.tensor([-1.0, 0.0, 0.0], device=dev)),
        ("+Y", 1, 1.0, torch.tensor([0.0, 1.0, 0.0], device=dev)),
        ("-Y", 1, -1.0, torch.tensor([0.0, -1.0, 0.0], device=dev)),
        ("+Z", 2, 1.0, torch.tensor([0.0, 0.0, 1.0], device=dev)),
        ("-Z", 2, -1.0, torch.tensor([0.0, 0.0, -1.0], device=dev)),
        ("+roll", 3, 1.0, torch.tensor([1.0, 0.0, 0.0], device=dev)),
        ("+pitch", 4, 1.0, torch.tensor([0.0, 1.0, 0.0], device=dev)),
        ("+yaw", 5, 1.0, torch.tensor([0.0, 0.0, 1.0], device=dev)),
    ]
    rows = []

    for label, action_idx, sign, axis in probes:
        env.reset(seed=42)
        for _ in range(settle):
            action = torch.zeros(env.action_space.shape, device=dev)
            obs, reward, _, _, _ = env.step(action)
            if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
                raise RuntimeError(f"Non-finite rollout value during settle for probe {label}")
        p0, q0 = _plug_pose_w(robot, plug_idx)
        for _ in range(hold):
            action = torch.zeros(env.action_space.shape, device=dev)
            action[..., action_idx] = sign
            obs, reward, _, _, _ = env.step(action)
            if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
                raise RuntimeError(f"Non-finite rollout value during probe {label}")
        p1, q1 = _plug_pose_w(robot, plug_idx)
        d_world = (p1 - p0)[0]
        rotvec = quat_to_rotvec_wxyz(q0, q1)[0]
        if action_idx < 3:
            norm = torch.linalg.norm(d_world)
            cos_axis = torch.dot(d_world / torch.clamp(norm, min=1.0e-12), axis).item()
            along = torch.dot(d_world, axis).item()
            dominant = abs(along) > max(abs(d_world[(action_idx + 1) % 3].item()), abs(d_world[(action_idx + 2) % 3].item()))
            sane = abs(along) > 0.2 * hold * pos_scale and abs(along) < 3.0 * hold * pos_scale
            status = "PASS" if cos_axis > 0.8 and dominant and sane else "FAIL"
            angle_deg = 0.0
        else:
            angle = torch.linalg.norm(rotvec)
            cos_axis = torch.dot(rotvec / torch.clamp(angle, min=1.0e-12), axis).item()
            along = torch.dot(rotvec, axis).item()
            dominant = abs(along) > max(abs(rotvec[(action_idx - 2) % 3].item()), abs(rotvec[(action_idx - 1) % 3].item()))
            status = "PASS" if angle.item() > math.radians(0.1) and cos_axis > 0.5 and dominant else "FAIL"
            angle_deg = math.degrees(angle.item())
        rows.append(
            {
                "probe": label,
                "action_idx": action_idx,
                "axis": axis.detach().cpu().tolist(),
                "dx_mm": d_world[0].item() * 1000.0,
                "dy_mm": d_world[1].item() * 1000.0,
                "dz_mm": d_world[2].item() * 1000.0,
                "cos_axis": cos_axis,
                "along": along,
                "angle_deg": angle_deg,
                "status": status,
            }
        )

    translation_ok = all(row["status"] == "PASS" for row in rows if row["action_idx"] < 3)
    minus_z = next(row for row in rows if row["probe"] == "-Z")
    g1_core = minus_z["status"] == "PASS" and minus_z["dz_mm"] < 0.0
    overall = translation_ok and g1_core

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = log_dir / "ee_delta_lab_log.csv"
    report_path = log_dir / "ee_delta_lab_report.md"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# EE Delta Lab Probe",
        "",
        f"- task: `{args_cli.task}`",
        f"- hold_steps: `{hold}`",
        f"- settle_steps: `{settle}`",
        f"- plug body: `{plug_name}` (`{plug_idx}`)",
        f"- PHYSICS_ACTION_MAP_OK = {translation_ok}",
        f"- G1: {'PASS' if overall else 'FAIL'}",
        "",
        "| probe | achieved d_world (mm) | cos_axis | angle_deg | status |",
        "|---|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['probe']} | "
            f"({row['dx_mm']:.3f}, {row['dy_mm']:.3f}, {row['dz_mm']:.3f}) | "
            f"{row['cos_axis']:.3f} | {row['angle_deg']:.3f} | {row['status']} |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"PHYSICS_ACTION_MAP_OK = {translation_ok}")
    print(f"G1: {'PASS' if overall else 'FAIL'}")
    print(f"[INFO] wrote {report_path}")
    print(f"[INFO] wrote {csv_path}")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
