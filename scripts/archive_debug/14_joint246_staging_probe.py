#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Search joint2/4/6 bend candidates for the 5.usd RJ45 pre-insert pose."""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--num_envs", type=int, default=729)
parser.add_argument("--standoff", type=float, default=0.025)
parser.add_argument("--top_k", type=int, default=24)
parser.add_argument("--j2_min", type=float, default=-2.1)
parser.add_argument("--j2_max", type=float, default=2.1)
parser.add_argument("--j2_count", type=int, default=9)
parser.add_argument("--j4_min", type=float, default=-2.2)
parser.add_argument("--j4_max", type=float, default=0.4)
parser.add_argument("--j4_count", type=int, default=9)
parser.add_argument("--j6_min", type=float, default=-2.1)
parser.add_argument("--j6_max", type=float, default=2.1)
parser.add_argument("--j6_count", type=int, default=9)
parser.add_argument("--report", type=Path, default=Path("logs/joint246_staging_probe_report.md"))
parser.add_argument("--csv", type=Path, default=Path("logs/joint246_staging_probe.csv"))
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
from rj45_newton.tasks.rj45_insert.constants import INSERTION_AXIS_W, PLUG_TIP_AXIS_LOCAL, NULL_SPACE_CENTER
from rj45_newton.utils.quaternion import quat_rotate_wxyz


def _linspace(lo: float, hi: float, count: int) -> list[float]:
    if count <= 1:
        return [0.5 * (lo + hi)]
    return [lo + (hi - lo) * idx / (count - 1) for idx in range(count)]


def _angle_deg(vec_a: torch.Tensor, vec_b: torch.Tensor) -> torch.Tensor:
    a = vec_a / torch.clamp(torch.linalg.norm(vec_a, dim=-1, keepdim=True), min=1.0e-12)
    b = vec_b / torch.clamp(torch.linalg.norm(vec_b, dim=-1, keepdim=True), min=1.0e-12)
    return torch.rad2deg(torch.acos(torch.clamp(torch.sum(a * b, dim=-1), -1.0, 1.0)))


def _make_candidates(device: str) -> torch.Tensor:
    base = torch.tensor(NULL_SPACE_CENTER, device=device, dtype=torch.float32)
    triples = list(
        itertools.product(
            _linspace(args_cli.j2_min, args_cli.j2_max, args_cli.j2_count),
            _linspace(args_cli.j4_min, args_cli.j4_max, args_cli.j4_count),
            _linspace(args_cli.j6_min, args_cli.j6_max, args_cli.j6_count),
        )
    )
    q = base.repeat(len(triples), 1)
    for row, (j2, j4, j6) in enumerate(triples):
        q[row, 1] = j2
        q[row, 3] = j4
        q[row, 5] = j6
    return q


def main() -> None:
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    candidates = _make_candidates(device)
    if candidates.shape[0] > args_cli.num_envs:
        raise RuntimeError(
            f"Candidate count {candidates.shape[0]} exceeds --num_envs {args_cli.num_envs}; "
            "raise --num_envs or reduce grid counts."
        )
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=max(args_cli.num_envs, candidates.shape[0]))
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset(seed=42)
    u = env.unwrapped
    dev = u.device
    n = candidates.shape[0]

    full_joint_pos = u.robot.data.default_joint_pos.torch.clone()
    full_joint_vel = torch.zeros_like(u.robot.data.default_joint_vel.torch)
    full_joint_pos[:n, u._arm_joint_ids] = candidates
    u.robot.write_joint_position_to_sim_index(position=full_joint_pos[:n], env_ids=torch.arange(n, device=dev))
    u.robot.write_joint_velocity_to_sim_index(velocity=full_joint_vel[:n], env_ids=torch.arange(n, device=dev))
    u.scene.write_data_to_sim()
    u.sim.step(render=False)
    u.scene.update(float(env_cfg.sim.dt))

    plug_pos, plug_quat = u._plug_pose_w()
    socket_pos = u._socket_pos_w
    target_pos = socket_pos + torch.tensor((0.0, 0.0, args_cli.standoff), device=dev).view(1, 3)
    tip_axis = quat_rotate_wxyz(
        plug_quat[:n],
        torch.tensor(PLUG_TIP_AXIS_LOCAL, device=dev, dtype=torch.float32),
    )
    insertion_axis = torch.tensor(INSERTION_AXIS_W, device=dev, dtype=torch.float32).view(1, 3)
    pos_err = torch.linalg.norm(plug_pos[:n] - target_pos[:n], dim=-1)
    lateral = torch.linalg.norm((plug_pos[:n] - socket_pos[:n])[:, 0:2], dim=-1)
    z_err = torch.abs(plug_pos[:n, 2] - target_pos[:n, 2])
    axis_err = _angle_deg(tip_axis, insertion_axis)
    score = pos_err + 0.01 * axis_err + 0.5 * z_err

    order = torch.argsort(score)[: min(args_cli.top_k, n)]
    rows = []
    j = u._ee_jacobian()[:n]
    cond_jjt = torch.linalg.cond((j @ j.transpose(1, 2)).detach().cpu()).to(device=dev)
    for rank, idx_t in enumerate(order.detach().cpu().tolist(), start=1):
        q = candidates[idx_t].detach().cpu().tolist()
        p = plug_pos[idx_t].detach().cpu().tolist()
        s = socket_pos[idx_t].detach().cpu().tolist()
        rows.append(
            {
                "rank": rank,
                "candidate": idx_t,
                "score": float(score[idx_t].detach().cpu()),
                "pos_err_m": float(pos_err[idx_t].detach().cpu()),
                "lateral_m": float(lateral[idx_t].detach().cpu()),
                "z_err_m": float(z_err[idx_t].detach().cpu()),
                "axis_err_deg": float(axis_err[idx_t].detach().cpu()),
                "cond_jjt": float(cond_jjt[idx_t].detach().cpu()),
                "q1": q[0],
                "q2": q[1],
                "q3": q[2],
                "q4": q[3],
                "q5": q[4],
                "q6": q[5],
                "q7": q[6],
                "plug_x": p[0],
                "plug_y": p[1],
                "plug_z": p[2],
                "socket_x": s[0],
                "socket_y": s[1],
                "socket_z": s[2],
            }
        )

    args_cli.csv.parent.mkdir(parents=True, exist_ok=True)
    with args_cli.csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Joint2/4/6 Staging Probe",
        "",
        f"- candidates: `{n}`",
        f"- standoff_m: `{args_cli.standoff}`",
        f"- top_k: `{len(rows)}`",
        "",
        "| rank | score | pos_err m | lateral m | z_err m | axis deg | cond | q(rad) | plug xyz |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['rank']} | {row['score']:.6f} | {row['pos_err_m']:.6f} | "
            f"{row['lateral_m']:.6f} | {row['z_err_m']:.6f} | {row['axis_err_deg']:.3f} | "
            f"{row['cond_jjt']:.3f} | "
            f"({row['q1']:.6f}, {row['q2']:.6f}, {row['q3']:.6f}, {row['q4']:.6f}, "
            f"{row['q5']:.6f}, {row['q6']:.6f}, {row['q7']:.6f}) | "
            f"({row['plug_x']:.6f}, {row['plug_y']:.6f}, {row['plug_z']:.6f}) |"
        )
    args_cli.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    best = rows[0]
    print("JOINT246_PROBE_DONE = True")
    print(
        "BEST_PRE_INSERT_POSE_RAD = "
        f"({best['q1']}, {best['q2']}, {best['q3']}, {best['q4']}, {best['q5']}, {best['q6']}, {best['q7']})"
    )
    print(f"[INFO] wrote {args_cli.report}")
    print(f"[INFO] wrote {args_cli.csv}")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
