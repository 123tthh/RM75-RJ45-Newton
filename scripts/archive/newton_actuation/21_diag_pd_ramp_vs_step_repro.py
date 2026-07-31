#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_tips.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Stage 1.0 falsification repro: bypass DirectRLEnv.step() entirely. Manually
drive set_joint_effort_target_index -> scene.write_data_to_sim() -> sim.step()
in a tight loop with a slowly-ramping PD target, with NO env.step(), no
_get_dones/_get_rewards/_reset_idx/event_manager involved at all.

Finding: a gradually-ramping PD target (~0.03deg/step) produces near-zero
joint response (qd ~1e-6 rad/s) even though the commanded effort magnitude is
comparable to a held-constant target that DOES move the joint immediately
(see 22_diag_gravity_comp_displaced_pose.py sibling test and
logs/STAGE_1_COMPLETE_report.md for the full writeup)."""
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
KP = 8.0
KD = 0.8
q_center = robot.data.joint_pos.torch[:, arm_joint_ids].clone()
amp = math.radians(8.0)
total_steps = 240

for step in range(80):
    phase_angle = 2.0 * math.pi * step / (total_steps - 1)
    q_target = q_center.clone()
    q_target[:, JOINT_INDEX] += amp * math.sin(phase_angle)

    q = robot.data.joint_pos.torch[:, arm_joint_ids]
    qd = robot.data.joint_vel.torch[:, arm_joint_ids]
    tau_grav = u._gravity_comp()
    q_error = q_target - q
    kp = torch.zeros_like(q)
    kd = torch.zeros_like(q)
    kp[:, JOINT_INDEX] = KP
    kd[:, JOINT_INDEX] = KD
    pd_effort = kp * q_error - kd * qd
    effort = tau_grav + pd_effort
    effort = torch.clamp(effort, -u._effort_limit, u._effort_limit)

    robot.set_joint_effort_target_index(target=effort, joint_ids=arm_joint_ids)
    u.scene.write_data_to_sim()
    u.sim.step(render=False)
    u.scene.update(dt=u.physics_dt)

    if step in (0, 1, 5, 10, 20, 40, 60, 79):
        q_now = robot.data.joint_pos.torch[:, arm_joint_ids]
        qd_now = robot.data.joint_vel.torch[:, arm_joint_ids]
        print(
            f"step={step:03d} q2={q_now[0,JOINT_INDEX].item():.6f} "
            f"qd2={qd_now[0,JOINT_INDEX].item():.8f} "
            f"eff2={effort[0,JOINT_INDEX].item():.6f} qerr2={q_error[0,JOINT_INDEX].item():.6f}"
        )

env.close()
simulation_app.close()
