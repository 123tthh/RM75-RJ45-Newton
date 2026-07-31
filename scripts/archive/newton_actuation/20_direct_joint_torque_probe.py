#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_newton/isaaclab_newton.assets.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Stage 1.0 step 3 falsification probe.

Bypasses IK, gravity compensation, and the environment's PD blend entirely.
Monkey-patches ``Rj45InsertEnv._apply_action`` to call
``robot.set_joint_effort_target_index`` with a single known-large constant
torque on joint_2 (all other arm joints commanded to zero effort) on every
physics substep, through the exact same call site and
``scene.write_data_to_sim()`` / ``sim.step()`` chain used in production.

If joint_2 does not visibly rotate under a known-large, unopposed (module
gravity torque is intentionally NOT added, so joint_2 free-falls/rotates
under torque+gravity together) constant torque, the effort-application path
itself (Newton API / write_data_to_sim timing / articulation binding) is
broken, not the IK/PD layer above it.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--torque_nm", type=float, default=5.0)
parser.add_argument("--joint_index", type=int, default=1, help="0-based arm joint index to drive (default joint_2).")
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--report", type=Path, default=Path("logs/direct_joint_torque_probe_report.md"))
parser.add_argument("--csv", type=Path, default=Path("logs/direct_joint_torque_probe_log.csv"))
parser.add_argument("--gui", action="store_true", help="Open the local Isaac Lab Kit GUI via '--viz kit'.")
parser.add_argument("--step_delay", type=float, default=0.0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.gui:
    os.environ["HEADLESS"] = "0"
    os.environ["LIVESTREAM"] = "0"
    args_cli.visualizer = ["kit"]
    args_cli.visualizer_explicit = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import time

import gymnasium as gym
import torch

import rj45_newton.tasks.rj45_insert  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg


def main() -> None:
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset(seed=42)

    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    arm_joint_ids = unwrapped._arm_joint_ids
    dev = unwrapped.device

    constant_effort = torch.zeros((unwrapped.num_envs, len(arm_joint_ids)), device=dev)
    constant_effort[:, args_cli.joint_index] = float(args_cli.torque_nm)

    def _direct_apply_action() -> None:
        robot.set_joint_effort_target_index(target=constant_effort, joint_ids=arm_joint_ids)

    unwrapped._apply_action = _direct_apply_action

    q0 = robot.data.joint_pos.torch[:, arm_joint_ids].clone()
    zero_action = torch.zeros(env.action_space.shape, device=dev)

    rows = []
    for step in range(1, args_cli.steps + 1):
        env.step(zero_action)
        if args_cli.step_delay > 0.0:
            time.sleep(args_cli.step_delay)
        q = robot.data.joint_pos.torch[:, arm_joint_ids].clone()
        dq_deg = torch.rad2deg(q - q0)[0]
        row = {
            "step": step,
            "driven_joint_dq_deg": dq_deg[args_cli.joint_index].item(),
            **{f"q{i + 1}_dq_deg": dq_deg[i].item() for i in range(len(arm_joint_ids))},
        }
        rows.append(row)
        if step in (1, 5, 10, 25, 50, 75, 100) or step == args_cli.steps:
            print(f"[DIRECT_TORQUE] step={step:04d} driven_joint_dq_deg={row['driven_joint_dq_deg']:.6f}")

    driven_range_deg = max(row["driven_joint_dq_deg"] for row in rows) - min(
        row["driven_joint_dq_deg"] for row in rows
    )
    effort_path_ok = abs(driven_range_deg) > 1.0

    args_cli.csv.parent.mkdir(parents=True, exist_ok=True)
    with args_cli.csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Direct Joint Torque Falsification Probe (Stage 1.0 step 3)",
        "",
        f"- task: `{args_cli.task}`",
        f"- driven arm joint index (0-based): `{args_cli.joint_index}` (joint_{args_cli.joint_index + 1})",
        f"- constant torque: `{args_cli.torque_nm}` N·m, all other arm joints commanded `0.0` N·m",
        f"- steps: `{args_cli.steps}`",
        f"- final driven_joint_dq_deg: `{rows[-1]['driven_joint_dq_deg']:.6f}`",
        f"- driven_joint_range_deg: `{driven_range_deg:.6f}`",
        f"- EFFORT_PATH_OK (range > 1 deg): `{effort_path_ok}`",
        "",
        "## Interpretation",
        "",
        (
            "If EFFORT_PATH_OK is False, the effort-application path itself is broken "
            "(Newton API change, write_data_to_sim timing, or articulation binding), "
            "not the IK/PD layer. Compare set_joint_effort_target_index call site, "
            "ImplicitActuatorCfg stiffness/damping, and Articulation backend registration "
            "against the 2026-07-13 known-good state."
        ),
        "",
        f"CSV: `{args_cli.csv}`",
    ]
    args_cli.report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"EFFORT_PATH_OK = {effort_path_ok}")
    print(f"driven_joint_range_deg = {driven_range_deg:.6f}")
    print(f"[INFO] wrote {args_cli.report}")
    print(f"[INFO] wrote {args_cli.csv}")

    if args_cli.gui and args_cli.step_delay <= 0.0:
        time.sleep(2.0)

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
