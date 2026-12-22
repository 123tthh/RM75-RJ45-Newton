#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_python.md
# /home/gtk/rj45_newton_insertion/scripts/21_diag_pd_ramp_vs_step_repro.py
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Sweep PD-ramp amplitude without changing the script-21 control setup."""

from __future__ import annotations

import argparse
import math
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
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


AMPLITUDES_DEG = (8.0, 22.5, 45.0, 90.0)
PERIOD_STEPS = 240
JOINT_INDEX = 1
KP = 8.0
KD = 0.8


def main() -> None:
    device = args_cli.device or "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    env = gym.make(args_cli.task, cfg=env_cfg)
    results = []
    try:
        u = env.unwrapped
        robot = u.robot
        arm_joint_ids = u._arm_joint_ids

        for amp_deg in AMPLITUDES_DEG:
            env.reset(seed=42)
            q_center = robot.data.joint_pos.torch[:, arm_joint_ids].clone()
            q_min = q_center.clone()
            q_max = q_center.clone()
            amp_rad = math.radians(amp_deg)

            for step in range(PERIOD_STEPS):
                phase_angle = 2.0 * math.pi * step / PERIOD_STEPS
                q_target = q_center.clone()
                q_target[:, JOINT_INDEX] += amp_rad * math.sin(phase_angle)

                q = robot.data.joint_pos.torch[:, arm_joint_ids]
                qd = robot.data.joint_vel.torch[:, arm_joint_ids]
                tau_grav = u._gravity_comp()
                q_error = q_target - q
                kp = torch.zeros_like(q)
                kd = torch.zeros_like(q)
                kp[:, JOINT_INDEX] = KP
                kd[:, JOINT_INDEX] = KD
                pd_effort = kp * q_error - kd * qd
                effort = torch.clamp(tau_grav + pd_effort, -u._effort_limit, u._effort_limit)

                robot.set_joint_effort_target_index(target=effort, joint_ids=arm_joint_ids)
                u.scene.write_data_to_sim()
                u.sim.step(render=args_cli.gui)
                u.scene.update(dt=u.physics_dt)
                q_now = robot.data.joint_pos.torch[:, arm_joint_ids]
                q_min = torch.minimum(q_min, q_now)
                q_max = torch.maximum(q_max, q_now)
                if args_cli.step_delay > 0.0:
                    time.sleep(args_cli.step_delay)

            ranges_deg = torch.rad2deg(q_max - q_min)[0].detach().cpu().tolist()
            max_range_deg = max(ranges_deg)
            per_step_kp_delta_q = KP * amp_rad * 2.0 * math.pi / PERIOD_STEPS
            results.append((amp_deg, per_step_kp_delta_q, ranges_deg, max_range_deg, max_range_deg > 1.0))

        print("amp_deg | per-step kp*dq (N*m) | max joint range (deg) | took off?")
        print("--------|-----------------------|-----------------------|----------")
        for amp_deg, increment, ranges_deg, max_range_deg, took_off in results:
            formatted_ranges = ", ".join(f"{value:.6f}" for value in ranges_deg)
            print(f"{amp_deg:7.1f} | {increment:21.9f} | {max_range_deg:21.9f} | {took_off}")
            print(f"  joint_ranges_deg = [{formatted_ranges}]")
    finally:
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
