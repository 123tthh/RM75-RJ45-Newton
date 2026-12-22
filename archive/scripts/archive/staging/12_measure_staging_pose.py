#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_newton/isaaclab_newton.assets.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Measure a pre-insert staging joint pose through the real env.step control path."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--standoff", type=float, default=0.025)
parser.add_argument("--max_steps", type=int, default=1200)
parser.add_argument("--approach_steps", type=int, default=760)
parser.add_argument("--approach_y_margin", type=float, default=0.05)
parser.add_argument("--pos_tol_m", type=float, default=5.0e-4)
parser.add_argument("--rot_tol_deg", type=float, default=1.0)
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
from rj45_newton.tasks.rj45_insert.constants import APPROACH_AXIS_W, INSERTION_AXIS_W, PLUG_TARGET_QUAT_W, PLUG_TIP_AXIS_LOCAL
from rj45_newton.utils.quaternion import quat_rotate_wxyz, quat_to_rotvec_wxyz


def _finite_obs(obs: dict[str, torch.Tensor]) -> bool:
    return all(torch.isfinite(value).all().item() for value in obs.values())


def _angle_deg(vec_a: torch.Tensor, vec_b: torch.Tensor) -> torch.Tensor:
    a = vec_a / torch.clamp(torch.linalg.norm(vec_a, dim=-1, keepdim=True), min=1.0e-12)
    b = vec_b / torch.clamp(torch.linalg.norm(vec_b, dim=-1, keepdim=True), min=1.0e-12)
    return torch.rad2deg(torch.acos(torch.clamp(torch.sum(a * b, dim=-1), -1.0, 1.0)))


def _step_towards_pose(env, env_cfg, p_goal: torch.Tensor, q_goal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dev = env.unwrapped.device
    p_now, q_now = env.unwrapped._plug_pose_w()
    e_pos = p_goal - p_now
    e_rot = quat_to_rotvec_wxyz(q_now, q_goal)
    action = torch.zeros(env.action_space.shape, device=dev)
    action[:, 0:3] = torch.clamp(e_pos / float(env_cfg.action_position_scale), -1.0, 1.0)
    action[:, 3:6] = torch.clamp(e_rot / float(env_cfg.action_rotation_scale), -1.0, 1.0)
    obs, reward, _, _, _ = env.step(action)
    if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
        raise RuntimeError("Non-finite rollout value while servoing staging pose")
    return torch.linalg.norm(e_pos, dim=-1), torch.linalg.norm(e_rot, dim=-1)


def main() -> None:
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    env_cfg.ik_diagnostics_enabled = True
    env_step_s = float(env_cfg.sim.dt) * float(env_cfg.decimation)
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), args_cli.max_steps * env_step_s + 1.0)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset(seed=42)
    dev = env.unwrapped.device
    target_quat = torch.tensor([PLUG_TARGET_QUAT_W], device=dev, dtype=torch.float32)
    socket_pos = env.unwrapped._socket_pos_w.clone()
    p_goal = socket_pos + torch.tensor((0.0, 0.0, args_cli.standoff), device=dev).view(1, 3)
    rot_tol_rad = math.radians(args_cli.rot_tol_deg)
    rows = []
    converged = False

    for step in range(args_cli.max_steps):
        p_now, q_now = env.unwrapped._plug_pose_w()
        if step < args_cli.approach_steps and p_now[0, 1].item() > socket_pos[0, 1].item() + args_cli.approach_y_margin:
            approach_axis = torch.tensor(APPROACH_AXIS_W, device=dev, dtype=torch.float32).view(1, 3)
            approach_goal = p_now + approach_axis * float(env_cfg.action_position_scale)
            pos_err, rot_err = _step_towards_pose(env, env_cfg, approach_goal, target_quat)
            phase = "approach_minus_y"
        else:
            p_now, q_now = env.unwrapped._plug_pose_w()
            e_pos = p_goal - p_now
            e_rot = quat_to_rotvec_wxyz(q_now, target_quat)
            pos_err = torch.linalg.norm(e_pos, dim=-1)
            rot_err = torch.linalg.norm(e_rot, dim=-1)
            if pos_err.item() < args_cli.pos_tol_m and rot_err.item() < rot_tol_rad:
                converged = True
                break
            pos_err, rot_err = _step_towards_pose(env, env_cfg, p_goal, target_quat)
            phase = "preinsert_servo"
        if pos_err.item() < args_cli.pos_tol_m and rot_err.item() < rot_tol_rad:
            converged = True
            break
        if step % 20 == 0:
            rows.append((step, phase, pos_err.item(), math.degrees(rot_err.item())))

    p_now, q_now = env.unwrapped._plug_pose_w()
    q_arm = env.unwrapped.robot.data.joint_pos.torch[:, env.unwrapped._arm_joint_ids].detach().clone()
    j = env.unwrapped._ee_jacobian()
    cond_jjt = torch.linalg.cond((j @ j.transpose(1, 2)).detach().cpu()).to(device=dev)
    tip_axis = quat_rotate_wxyz(q_now, torch.tensor(PLUG_TIP_AXIS_LOCAL, device=dev, dtype=torch.float32))
    insertion_axis = torch.tensor(INSERTION_AXIS_W, device=dev, dtype=torch.float32).view(1, 3)
    lateral = torch.linalg.norm((p_now - socket_pos)[:, 0:2], dim=-1)
    axis_err_deg = _angle_deg(tip_axis, insertion_axis)
    rot_err_deg = torch.rad2deg(torch.linalg.norm(quat_to_rotvec_wxyz(q_now, target_quat), dim=-1))

    ok = (
        converged
        and lateral.item() < 0.001
        and axis_err_deg.item() < 2.0
        and rot_err_deg.item() < 2.0
        and cond_jjt.item() < float(env_cfg.max_cond_jjt)
    )

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    report_path = log_dir / "staging_pose_report.md"
    lines = [
        "# TA.4f Staging Pose Measurement",
        "",
        f"- converged: `{converged}`",
        f"- STAGING_POSE_OK = {ok}",
        f"- standoff_m: `{args_cli.standoff}`",
        f"- approach_axis_w: `{APPROACH_AXIS_W}`",
        f"- approach_steps: `{args_cli.approach_steps}`",
        f"- approach_y_margin_m: `{args_cli.approach_y_margin}`",
        f"- plug_pos_w: `{p_now[0].detach().cpu().tolist()}`",
        f"- socket_pos_w: `{socket_pos[0].detach().cpu().tolist()}`",
        f"- joint_pos_rad: `{[float(v) for v in q_arm[0].detach().cpu().tolist()]}`",
        f"- lateral_m: `{lateral.item():.9f}`",
        f"- axis_err_deg: `{axis_err_deg.item():.6f}`",
        f"- rot_err_deg: `{rot_err_deg.item():.6f}`",
        f"- cond_jjt: `{cond_jjt.item():.6g}`",
        "",
        "## Trace",
        "",
        "| step | phase | pos_err_m | rot_err_deg |",
        "|---:|---|---:|---:|",
    ]
    for step, phase, pos_err, rot_err in rows:
        lines.append(f"| {step} | {phase} | {pos_err:.9f} | {rot_err:.6f} |")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"STAGING_POSE_OK = {ok}")
    print(f"PRE_INSERT_POSE_RAD = {tuple(float(v) for v in q_arm[0].detach().cpu().tolist())}")
    print(f"[INFO] wrote {report_path}")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
