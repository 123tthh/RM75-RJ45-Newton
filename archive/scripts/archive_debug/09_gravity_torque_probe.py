#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/py/source/extensions/isaacsim.core.experimental.prims/docs/index.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/isaac_lab_tutorials/tutorial_policy_deployment.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Finite-difference gravity torque probe for the RM75 arm in the Newton RJ45 task."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--eps", type=float, nargs="+", default=[1.0e-3, 3.0e-4, 1.0e-4])
parser.add_argument("--include_root", action="store_true", help="Include body 0 in the potential-energy sum.")
parser.add_argument("--report", type=Path, default=Path("logs/gravity_torque_probe_report.md"))
parser.add_argument("--contrib_csv", type=Path, default=Path("logs/gravity_torque_probe_contrib.csv"))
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


def _resolve_arm_joint_ids(robot) -> tuple[list[int], list[str]]:
    joint_ids, joint_names = robot.find_joints(list(ARM_JOINT_NAMES), preserve_order=True)
    if list(joint_names) != list(ARM_JOINT_NAMES):
        raise RuntimeError(f"Expected ordered RM75 arm joints, got: {joint_names}")
    return list(joint_ids), list(joint_names)


def _write_full_joint_state(robot, q_full: torch.Tensor) -> None:
    zero_vel = torch.zeros_like(q_full)
    robot.write_joint_state_to_sim_index(position=q_full, velocity=zero_vel, env_ids=[0])


def _body_com_pos_w(robot) -> torch.Tensor:
    return _as_torch(robot.data.body_com_pos_w).detach().clone()


def _potential_energy(robot, body_ids: list[int], gravity: float = 9.81) -> tuple[torch.Tensor, torch.Tensor]:
    mass = _as_torch(robot.data.body_mass)[:, body_ids].detach().clone()
    com_z = _body_com_pos_w(robot)[:, body_ids, 2]
    contribution = mass * gravity * com_z
    return contribution.sum(dim=1), contribution


def _finite_difference_tau(
    robot,
    arm_joint_ids: list[int],
    body_ids: list[int],
    q0_full: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, list[dict]]:
    rows = []
    tau = torch.zeros((1, len(arm_joint_ids)), device=q0_full.device, dtype=q0_full.dtype)
    for local_joint_id, sim_joint_id in enumerate(arm_joint_ids):
        q_plus = q0_full.clone()
        q_minus = q0_full.clone()
        q_plus[:, sim_joint_id] += eps
        q_minus[:, sim_joint_id] -= eps

        _write_full_joint_state(robot, q_plus)
        u_plus, contrib_plus = _potential_energy(robot, body_ids)
        _write_full_joint_state(robot, q_minus)
        u_minus, contrib_minus = _potential_energy(robot, body_ids)

        d_u = (u_plus - u_minus) / (2.0 * eps)
        tau[:, local_joint_id] = d_u
        contrib_tau = (contrib_plus - contrib_minus) / (2.0 * eps)
        for body_column, body_id in enumerate(body_ids):
            rows.append(
                {
                    "eps": eps,
                    "joint_local_index": local_joint_id,
                    "joint_name": ARM_JOINT_NAMES[local_joint_id],
                    "body_id": body_id,
                    "body_name": robot.body_names[body_id],
                    "body_mass_kg": _as_torch(robot.data.body_mass)[0, body_id].item(),
                    "tau_hold_nm": contrib_tau[0, body_column].item(),
                }
            )
    _write_full_joint_state(robot, q0_full)
    return tau, rows


def _format_list(values: torch.Tensor) -> str:
    return "[" + ", ".join(f"{value:.9f}" for value in values.detach().cpu().tolist()) + "]"


def main() -> None:
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    env = gym.make(args_cli.task, cfg=env_cfg)
    robot = env.unwrapped.scene["robot"]
    arm_joint_ids, arm_joint_names = _resolve_arm_joint_ids(robot)

    env.reset(seed=42)
    q0_full = _as_torch(robot.data.joint_pos).detach().clone()
    q0_arm = q0_full[:, arm_joint_ids].detach().clone()
    body_ids = list(range(len(robot.body_names))) if args_cli.include_root else list(range(1, len(robot.body_names)))
    if not body_ids:
        raise RuntimeError("No robot bodies selected for potential-energy gravity torque probe.")

    analytic = env.unwrapped._gravity_comp().detach().clone()
    effort_limit = _as_torch(robot.data.joint_effort_limits)[:, arm_joint_ids].detach().clone()
    all_rows = []
    eps_results: dict[float, torch.Tensor] = {}
    for eps in args_cli.eps:
        tau_hold, rows = _finite_difference_tau(robot, arm_joint_ids, body_ids, q0_full, eps)
        eps_results[eps] = tau_hold.detach().clone()
        all_rows.extend(rows)

    best_eps = min(args_cli.eps)
    tau_hold = eps_results[best_eps]
    tau_gravity_generalized = -tau_hold
    analytic_vs_hold = analytic - tau_hold
    analytic_vs_gravity = analytic - tau_gravity_generalized

    args_cli.contrib_csv.parent.mkdir(parents=True, exist_ok=True)
    with args_cli.contrib_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["eps", "joint_local_index", "joint_name", "body_id", "body_name", "body_mass_kg", "tau_hold_nm"],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    lines = [
        "# Gravity Torque Probe",
        "",
        f"- task: `{args_cli.task}`",
        f"- device: `{device}`",
        f"- include_root: `{args_cli.include_root}`",
        f"- body_count: `{len(body_ids)}`",
        f"- eps_values: `{args_cli.eps}`",
        f"- selected_eps: `{best_eps}`",
        f"- q0_arm_rad: `{_format_list(q0_arm[0])}`",
        f"- effort_limit_nm: `{_format_list(effort_limit[0])}`",
        "",
        "## Main Result",
        "",
        f"- finite_difference_tau_hold_nm: `{_format_list(tau_hold[0])}`",
        f"- finite_difference_gravity_generalized_nm: `{_format_list(tau_gravity_generalized[0])}`",
        f"- current_env_gravity_comp_nm: `{_format_list(analytic[0])}`",
        f"- env_minus_tau_hold_nm: `{_format_list(analytic_vs_hold[0])}`",
        f"- env_minus_gravity_generalized_nm: `{_format_list(analytic_vs_gravity[0])}`",
        f"- max_abs_env_minus_tau_hold_nm: `{torch.max(torch.abs(analytic_vs_hold[0])).item():.9f}`",
        f"- max_abs_env_minus_gravity_generalized_nm: `{torch.max(torch.abs(analytic_vs_gravity[0])).item():.9f}`",
        "",
        "## Epsilon Sweep",
        "",
        "| eps | tau_hold_nm |",
        "|---:|---|",
    ]
    for eps, tau in eps_results.items():
        lines.append(f"| {eps:.1e} | `{_format_list(tau[0])}` |")
    lines.extend(
        [
            "",
            "## Bodies",
            "",
            "| body_id | body_name | mass_kg |",
            "|---:|---|---:|",
        ]
    )
    masses = _as_torch(robot.data.body_mass).detach().clone()
    for body_id in body_ids:
        lines.append(f"| {body_id} | `{robot.body_names[body_id]}` | {masses[0, body_id].item():.9f} |")

    args_cli.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[GRAVITY_PROBE] tau_hold_nm={tau_hold[0].detach().cpu().tolist()}")
    print(f"[GRAVITY_PROBE] gravity_generalized_nm={tau_gravity_generalized[0].detach().cpu().tolist()}")
    print(f"[GRAVITY_PROBE] current_env_gravity_comp_nm={analytic[0].detach().cpu().tolist()}")
    print(f"[GRAVITY_PROBE] max_abs_env_minus_tau_hold={torch.max(torch.abs(analytic_vs_hold[0])).item():.9f}")
    print(f"[GRAVITY_PROBE] max_abs_env_minus_gravity_generalized={torch.max(torch.abs(analytic_vs_gravity[0])).item():.9f}")
    print(f"[INFO] wrote {args_cli.report}")
    print(f"[INFO] wrote {args_cli.contrib_csv}")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
