#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_tips.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Stage 1.0 falsification repro: does gravity_comp() correctly hold a
DISPLACED pose (not just the ready pose)? Teleport joint_2 by +5deg via
write_joint_state_to_sim, then run pure gravity-hold (zero PD) from there and
see if it stays put or drifts.

Finding: it holds perfectly (drift 0.000000 deg over 150 steps), ruling out
"gravity_comp only valid near ready pose" as the cause of the frozen-PD
symptom documented in logs/STAGE_1_COMPLETE_report.md."""
from __future__ import annotations

import math
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args(["--headless"])
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import rj45_newton.tasks.rj45_insert  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

env_cfg = parse_env_cfg("Isaac-Rj45-Newton-Insert-Direct-v0", device="cuda:0", num_envs=1)
env = gym.make("Isaac-Rj45-Newton-Insert-Direct-v0", cfg=env_cfg)
env.reset(seed=42)
u = env.unwrapped
robot = u.robot
arm_joint_ids = u._arm_joint_ids
JOINT_INDEX = 1

full_q = robot.data.joint_pos.torch.clone()
full_qd = robot.data.joint_vel.torch.clone()
full_q[:, arm_joint_ids[JOINT_INDEX]] += math.radians(5.0)
robot.write_joint_state_to_sim(position=full_q, velocity=full_qd)
u.scene.write_data_to_sim()
u.sim.forward()

q_displaced = robot.data.joint_pos.torch[:, arm_joint_ids].clone()
print(f"[SETUP] displaced q2={q_displaced[0,JOINT_INDEX].item():.6f} rad")

for step in range(150):
    tau_grav = u._gravity_comp()
    effort = torch.clamp(tau_grav, -u._effort_limit, u._effort_limit)
    robot.set_joint_effort_target_index(target=effort, joint_ids=arm_joint_ids)
    u.scene.write_data_to_sim()
    u.sim.step(render=False)
    u.scene.update(dt=u.physics_dt)

    if step in (0, 1, 5, 10, 20, 40, 70, 100, 149):
        q_now = robot.data.joint_pos.torch[:, arm_joint_ids]
        qd_now = robot.data.joint_vel.torch[:, arm_joint_ids]
        drift_deg = math.degrees(q_now[0, JOINT_INDEX].item() - q_displaced[0, JOINT_INDEX].item())
        print(
            f"step={step:03d} q2={q_now[0,JOINT_INDEX].item():.6f} drift_deg={drift_deg:.6f} "
            f"qd2={qd_now[0,JOINT_INDEX].item():.6f} tau_grav2={tau_grav[0,JOINT_INDEX].item():.6f}"
        )

env.close()
simulation_app.close()
