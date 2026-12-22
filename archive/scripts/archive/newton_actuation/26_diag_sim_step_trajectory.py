#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/newton_physics.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_tips.md
# /home/gtk/rj45_newton_insertion/scripts/24_diag_pd_ramp_amplitude_sweep.py
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Record the joint-2 PD ramp after every Newton simulation step."""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--output", type=Path, default=Path("logs/sim_step_trajectory.csv"))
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
import numpy as np
import torch

import rj45_newton.tasks.rj45_insert  # noqa: F401, E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


AMP_DEG = 90.0
PERIOD_POLICY_STEPS = 240
JOINT_INDEX = 1
KP = 8.0
KD = 0.8


def describe(values: np.ndarray) -> dict[str, float | int]:
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "25%": float(np.quantile(values, 0.25)),
        "50%": float(np.quantile(values, 0.50)),
        "75%": float(np.quantile(values, 0.75)),
        "max": float(np.max(values)),
    }


def main() -> None:
    device = args_cli.device or "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    original_decimation = int(env_cfg.decimation)
    env = gym.make(args_cli.task, cfg=env_cfg)
    rows = []
    try:
        env.reset(seed=42)
        u = env.unwrapped
        if int(u.cfg.decimation) != original_decimation:
            raise RuntimeError(
                f"decimation changed during construction: requested={original_decimation}, actual={u.cfg.decimation}"
            )

        robot = u.robot
        arm_joint_ids = u._arm_joint_ids
        joint_id = arm_joint_ids[JOINT_INDEX]
        q_center = robot.data.joint_pos.torch[:, arm_joint_ids].clone()
        previous_q = float(robot.data.joint_pos.torch[0, joint_id].item())
        amp_rad = math.radians(AMP_DEG)
        sample_index = 0

        # Keep decimation unchanged. We reproduce each policy interval explicitly
        # as four sim steps, recomputing PD effort at every sim step.
        for policy_step in range(PERIOD_POLICY_STEPS):
            phase_angle = 2.0 * math.pi * policy_step / PERIOD_POLICY_STEPS
            q_target = q_center.clone()
            q_target[:, JOINT_INDEX] += amp_rad * math.sin(phase_angle)

            for sim_substep in range(original_decimation):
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

                q_now = float(robot.data.joint_pos.torch[0, joint_id].item())
                qd_now = float(robot.data.joint_vel.torch[0, joint_id].item())
                delta_q = q_now - previous_q
                rows.append(
                    {
                        "sample_index": sample_index,
                        "policy_step": policy_step,
                        "sim_substep": sim_substep,
                        "time_s": (sample_index + 1) * float(u.physics_dt),
                        "q_target_rad": float(q_target[0, JOINT_INDEX].item()),
                        "joint_pos_rad": q_now,
                        "delta_joint_pos_rad": delta_q,
                        "joint_vel_rad_s": qd_now,
                        "commanded_effort_nm": float(effort[0, JOINT_INDEX].item()),
                        "gravity_comp_nm": float(tau_grav[0, JOINT_INDEX].item()),
                        "pd_effort_nm": float(pd_effort[0, JOINT_INDEX].item()),
                    }
                )
                previous_q = q_now
                sample_index += 1
                if args_cli.step_delay > 0.0:
                    time.sleep(args_cli.step_delay)

        output = args_cli.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        positions = np.asarray([row["joint_pos_rad"] for row in rows], dtype=float)
        velocities = np.asarray([row["joint_vel_rad_s"] for row in rows], dtype=float)
        abs_deltas = np.abs(np.asarray([row["delta_joint_pos_rad"] for row in rows], dtype=float))
        summary = {
            "samples": len(rows),
            "policy_steps": PERIOD_POLICY_STEPS,
            "sim_steps_per_policy_step": original_decimation,
            "decimation_cfg_unchanged": int(u.cfg.decimation) == original_decimation,
            "joint_pos_range_deg": math.degrees(float(np.max(positions) - np.min(positions))),
            "steps_abs_delta_q_gt_1e-5_rad": int(np.count_nonzero(abs_deltas > 1.0e-5)),
            "max_abs_joint_vel_rad_s": float(np.max(np.abs(velocities))),
            "abs_delta_joint_pos_rad_describe": describe(abs_deltas),
            "per_policy_step_target_increment_rad_at_zero_crossing": amp_rad * 2.0 * math.pi / PERIOD_POLICY_STEPS,
            "per_policy_step_kp_delta_q_nm_at_zero_crossing": KP * amp_rad * 2.0 * math.pi / PERIOD_POLICY_STEPS,
        }
        print("=== SIM-STEP TRAJECTORY SUMMARY ===")
        for key, value in summary.items():
            print(f"{key}: {value}")
        print(f"wrote: {output}")
    except Exception:
        traceback.print_exc()
        raise
    finally:
        current_decimation = int(env.unwrapped.cfg.decimation)
        print(
            "DECIMATION_RESTORE_CHECK: "
            f"original={original_decimation}, current={current_decimation}, "
            f"unchanged={current_decimation == original_decimation}"
        )
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
