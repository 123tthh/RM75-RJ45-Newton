#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/newton_physics.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_python.md
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/assets/articulation/articulation.py
# /home/gtk/rj45_newton_insertion/source/rj45_newton/tasks/rj45_insert/rj45_insert_env.py
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Test Newton joint-position integration after a direct velocity state write."""

from __future__ import annotations

import argparse
import csv
import os
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--output", type=Path, default=Path("logs/round4_direct_integration.csv"))
parser.add_argument("--gui", action="store_true")
parser.add_argument("--step-delay", type=float, default=0.0)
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

import rj45_newton.tasks.rj45_insert  # noqa: F401, E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


JOINT_INDEX = 1
DIRECT_VELOCITY_RAD_S = 0.1
NUM_STEPS = 10


def main() -> None:
    device = args_cli.device or "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        env.reset(seed=42)
        u = env.unwrapped
        robot = u.robot
        joint_id = int(u._arm_joint_ids[JOINT_INDEX])
        dt = float(u.physics_dt)

        qd = torch.zeros_like(robot.data.joint_vel.torch)
        qd[0, joint_id] = DIRECT_VELOCITY_RAD_S
        robot.write_joint_velocity_to_sim_index(velocity=qd)

        previous_q = float(robot.data.joint_pos.torch[0, joint_id].item())
        rows = [
            {
                "step": 0,
                "joint_pos_rad": previous_q,
                "joint_vel_rad_s": float(robot.data.joint_vel.torch[0, joint_id].item()),
                "delta_q_rad": 0.0,
                "delta_q_over_dt_rad_s": 0.0,
            }
        ]
        for step in range(1, NUM_STEPS + 1):
            u.sim.step(render=args_cli.gui)
            u.scene.update(dt=u.physics_dt)
            q_now = float(robot.data.joint_pos.torch[0, joint_id].item())
            qd_now = float(robot.data.joint_vel.torch[0, joint_id].item())
            delta_q = q_now - previous_q
            rows.append(
                {
                    "step": step,
                    "joint_pos_rad": q_now,
                    "joint_vel_rad_s": qd_now,
                    "delta_q_rad": delta_q,
                    "delta_q_over_dt_rad_s": delta_q / dt,
                }
            )
            previous_q = q_now
            if args_cli.step_delay > 0.0:
                time.sleep(args_cli.step_delay)

        output = args_cli.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        print("=== DIRECT VELOCITY INTEGRATION: JOINT 2 ===")
        print(f"physics_dt_s={dt:.12g}, direct_velocity_rad_s={DIRECT_VELOCITY_RAD_S:.9g}")
        print(f"{'step':>4} {'joint_pos_rad':>18} {'joint_vel_rad_s':>18} {'delta_q/dt':>18}")
        for row in rows:
            print(
                f"{row['step']:>4d} {row['joint_pos_rad']:>18.12g} "
                f"{row['joint_vel_rad_s']:>18.12g} {row['delta_q_over_dt_rad_s']:>18.12g}"
            )
        actual_delta = rows[-1]["joint_pos_rad"] - rows[0]["joint_pos_rad"]
        expected_delta = DIRECT_VELOCITY_RAD_S * NUM_STEPS * dt
        print(f"expected_no_force_delta_rad={expected_delta:.12g}")
        print(f"actual_delta_rad={actual_delta:.12g}")
        print(f"wrote: {output}")
    except Exception:
        traceback.print_exc()
        raise
    finally:
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
