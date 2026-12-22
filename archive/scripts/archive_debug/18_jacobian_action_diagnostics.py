#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab/envs/direct_rl_env.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab/assets/articulation/articulation_data.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab_newton/assets/articulation/articulation_data.md
"""Diagnose sim Jacobian, IK dq, and finite-difference motion at the plug body."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--delta_m", type=float, default=0.002)
parser.add_argument("--delta_rad", type=float, default=0.004)
parser.add_argument("--report", type=Path, default=Path("logs/jacobian_action_diagnostics.md"))
parser.add_argument("--csv", type=Path, default=Path("logs/jacobian_action_diagnostics.csv"))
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
from rj45_newton.utils.quaternion import quat_to_rotvec_wxyz


def _write_arm_q(env_unwrapped, q_arm: torch.Tensor) -> None:
    env_unwrapped.robot.write_joint_state_to_sim_index(
        position=q_arm,
        velocity=torch.zeros_like(q_arm),
        joint_ids=env_unwrapped._arm_joint_ids,
    )
    env_unwrapped.scene.write_data_to_sim()
    env_unwrapped.sim.forward()
    env_unwrapped.scene.update(0.0)


def _cos_axis(vec: torch.Tensor, axis: torch.Tensor) -> float:
    return float(torch.dot(vec, axis) / torch.clamp(torch.linalg.norm(vec) * torch.linalg.norm(axis), min=1.0e-12))


def _row(label: str, axis: torch.Tensor, cmd: torch.Tensor, achieved: torch.Tensor, fd: torch.Tensor) -> dict[str, float | str]:
    return {
        "label": label,
        "cmd_x": float(cmd[0]),
        "cmd_y": float(cmd[1]),
        "cmd_z": float(cmd[2]),
        "jac_dx": float(achieved[0]),
        "jac_dy": float(achieved[1]),
        "jac_dz": float(achieved[2]),
        "fd_dx": float(fd[0]),
        "fd_dy": float(fd[1]),
        "fd_dz": float(fd[2]),
        "jac_cos": _cos_axis(achieved, axis),
        "fd_cos": _cos_axis(fd, axis),
        "fd_norm_m": float(torch.linalg.norm(fd)),
    }


def main() -> None:
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    env_cfg.ik_diagnostics_enabled = True
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset(seed=42)
    u = env.unwrapped
    dev = u.device

    q0 = u.robot.data.joint_pos.torch[:, u._arm_joint_ids].clone()
    p0, qrot0 = u._plug_pose_w()
    jac = u._ee_jacobian().clone()
    labels = [
        ("+X", torch.tensor([[args_cli.delta_m, 0.0, 0.0]], device=dev), torch.tensor([1.0, 0.0, 0.0], device=dev)),
        ("-X", torch.tensor([[-args_cli.delta_m, 0.0, 0.0]], device=dev), torch.tensor([-1.0, 0.0, 0.0], device=dev)),
        ("+Y", torch.tensor([[0.0, args_cli.delta_m, 0.0]], device=dev), torch.tensor([0.0, 1.0, 0.0], device=dev)),
        ("-Y", torch.tensor([[0.0, -args_cli.delta_m, 0.0]], device=dev), torch.tensor([0.0, -1.0, 0.0], device=dev)),
        ("+Z", torch.tensor([[0.0, 0.0, args_cli.delta_m]], device=dev), torch.tensor([0.0, 0.0, 1.0], device=dev)),
        ("-Z", torch.tensor([[0.0, 0.0, -args_cli.delta_m]], device=dev), torch.tensor([0.0, 0.0, -1.0], device=dev)),
    ]
    rows = []
    for label, dpos, axis in labels:
        _write_arm_q(u, q0)
        dq, _dq_pos, _dq_rot = u._solve_task_space_delta(jac, dpos, torch.zeros_like(dpos))
        dq = u._scale_joint_step(dq, torch.deg2rad(torch.tensor(3.0, device=dev, dtype=dq.dtype)).item())
        achieved = (jac[:, 0:3, :] @ dq.unsqueeze(-1)).squeeze(-1)[0]
        _write_arm_q(u, q0 + dq)
        p1, qrot1 = u._plug_pose_w()
        fd = (p1 - p0)[0]
        row = _row(label, axis, dpos[0], achieved, fd)
        row["rot_fd_rad"] = float(torch.linalg.norm(quat_to_rotvec_wxyz(qrot0, qrot1)[0]))
        row["max_abs_dq_rad"] = float(torch.max(torch.abs(dq[0])))
        rows.append(row)

    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    with args_cli.csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Jacobian Action Diagnostics",
        "",
        f"- task: `{args_cli.task}`",
        f"- delta_m: `{args_cli.delta_m}`",
        f"- delta_rad: `{args_cli.delta_rad}`",
        f"- plug_body_id: `{u._plug_body_id}`",
        f"- jacobian_shape: `{tuple(jac.shape)}`",
        f"- q0_rad: `{[float(v) for v in q0[0].detach().cpu().tolist()]}`",
        f"- p0_w: `{[float(v) for v in p0[0].detach().cpu().tolist()]}`",
        "",
        "| label | cmd xyz m | J*dq xyz m | FD xyz m | J cos | FD cos | max dq rad |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['label']} | ({r['cmd_x']:.6f}, {r['cmd_y']:.6f}, {r['cmd_z']:.6f}) | "
            f"({r['jac_dx']:.6f}, {r['jac_dy']:.6f}, {r['jac_dz']:.6f}) | "
            f"({r['fd_dx']:.6f}, {r['fd_dy']:.6f}, {r['fd_dz']:.6f}) | "
            f"{r['jac_cos']:.3f} | {r['fd_cos']:.3f} | {r['max_abs_dq_rad']:.6f} |"
        )
    args_cli.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[INFO] wrote {args_cli.report}")
    print(f"[INFO] wrote {args_cli.csv}")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
