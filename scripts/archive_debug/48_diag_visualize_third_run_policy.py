#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/register_rl_env_gym.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_rl/isaaclab_rl.rsl_rl.md
# /home/gtk/tianji_netwon_ws/external/IsaacLab/scripts/reinforcement_learning/rsl_rl/play.py
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_rl/isaaclab_rl/rsl_rl/vecenv_wrapper.py
"""GUI/CSV diagnostic for third-run policy false successes.

This script intentionally latches terminal success geometry inside ``_get_dones`` before
Isaac Lab resets the environment. That lets us inspect the state that production success
actually accepted.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata as metadata
import json
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument(
    "--checkpoint",
    type=Path,
    default=Path(
        "logs/rsl_rl/phase_a_third_run_full/"
        "2026-07-20_16-45-02_resume200_to_3000_seed42/model_2500.pt"
    ),
)
parser.add_argument("--output_dir", type=Path, default=Path("logs/desk_collision_diag_pre_fix"))
parser.add_argument("--episodes", type=int, default=10)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_steps", type=int, default=1000)
parser.add_argument("--gui", action="store_true", default=True)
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
from rsl_rl.runners import OnPolicyRunner

import rj45_newton.tasks.rj45_insert  # noqa: F401,E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402

from rj45_newton.tasks.rj45_insert.constants import CAVITY_DEPTH_USABLE_M  # noqa: E402


def _scalar(value: torch.Tensor | float | int | bool) -> float | bool:
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool:
            return bool(value.detach().cpu().item())
        return float(value.detach().cpu().item())
    if isinstance(value, bool):
        return value
    return float(value)


def _vec(value: torch.Tensor) -> list[float]:
    return [float(v) for v in value.detach().flatten().cpu().tolist()]


def _state_row(env_unwrapped, episode: int, step: int, *, terminal_success: bool = False) -> dict[str, object]:
    plug_pos, plug_quat = env_unwrapped._plug_pose_w()
    cavity_terms = env_unwrapped._compute_cavity_terms(plug_pos, plug_quat)
    lateral_xy = cavity_terms["lateral_components"][0]
    dx = _scalar(lateral_xy[0])
    dy = _scalar(lateral_xy[1])
    in_bounds_xy = (abs(dx) < 7.5e-3) and (abs(dy) < 6.75e-3)
    depth = _scalar(cavity_terms["insertion_depth"][0])
    depth_valid = (depth > 0.0) and (depth < CAVITY_DEPTH_USABLE_M + 0.001)
    force_w = env_unwrapped._contact_force_w[0]
    socket_center = env_unwrapped._cavity_entrance_center_w[0]
    row = {
        "episode": episode,
        "step": step,
        "terminal_success": terminal_success,
        "production_success_state": _scalar(env_unwrapped._last_success[0]),
        "plug_x": _scalar(plug_pos[0, 0]),
        "plug_y": _scalar(plug_pos[0, 1]),
        "plug_z": _scalar(plug_pos[0, 2]),
        "cavity_center_x": _scalar(socket_center[0]),
        "cavity_center_y": _scalar(socket_center[1]),
        "cavity_center_z": _scalar(socket_center[2]),
        "plug_minus_cavity_x_m": dx,
        "plug_minus_cavity_y_m": dy,
        "within_bounds_xy": in_bounds_xy,
        "depth_along_axis_m": depth,
        "depth_valid_range": depth_valid,
        "lateral_off_center_line_m": _scalar(cavity_terms["lateral_error"][0]),
        "axis_error_deg": _scalar(cavity_terms["align_deg"][0]),
        "ee_speed_mps": _scalar(cavity_terms["ee_speed"][0]),
        "contact_force_x_n": _scalar(force_w[0]),
        "contact_force_y_n": _scalar(force_w[1]),
        "contact_force_z_n": _scalar(force_w[2]),
        "contact_force_norm_n": _scalar(env_unwrapped._contact_force_norm[0]),
    }
    row["plug_end_below_socket_minus_25mm"] = row["plug_z"] < row["cavity_center_z"] - 0.025
    return row


def main() -> None:
    args_cli.output_dir.mkdir(parents=True, exist_ok=True)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.curriculum_enabled = False
    env_cfg.reward_diagnostics_enabled = True
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    agent_cfg.device = args_cli.device

    env = gym.make(args_cli.task, cfg=env_cfg)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    u = wrapped.unwrapped
    original_get_dones = u._get_dones
    terminal_event: dict[str, object] = {}

    def _get_dones_with_latch():
        terminated, truncated = original_get_dones()
        if bool(u._last_success[0].detach().cpu().item()):
            terminal_event.clear()
            terminal_event.update(_state_row(u, current_episode[0], current_step[0], terminal_success=True))
        return terminated, truncated

    u._get_dones = _get_dones_with_latch
    rows: list[dict[str, object]] = []
    episode_summaries: list[dict[str, object]] = []
    current_episode = [0]
    current_step = [0]

    try:
        runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(str(args_cli.checkpoint.resolve()))
        policy = runner.get_inference_policy(device=u.device)
        obs, _ = wrapped.reset()
        u.seed(args_cli.seed)
        episode = 0
        step = 0
        while episode < args_cli.episodes and step < args_cli.max_steps:
            current_episode[0] = episode
            current_step[0] = step
            with torch.inference_mode():
                actions = policy(obs)
                obs, _reward, dones, _extras = wrapped.step(actions)
            row = _state_row(u, episode, step)
            rows.append(row)
            if bool(dones[0].detach().cpu().item()):
                success = bool(terminal_event.get("terminal_success", False))
                final_row = dict(terminal_event) if success else row
                final_row["episode"] = episode
                final_row["step"] = step
                final_row["terminal_success"] = success
                final_row["done_reason"] = "success" if success else "timeout_or_failure"
                episode_summaries.append(final_row)
                print(
                    "[DIAG] "
                    f"ep={episode} success={success} "
                    f"plug=({final_row['plug_x']:.6f}, {final_row['plug_y']:.6f}, {final_row['plug_z']:.6f}) "
                    f"socket=({final_row['cavity_center_x']:.6f}, {final_row['cavity_center_y']:.6f}, {final_row['cavity_center_z']:.6f}) "
                    f"depth={final_row['depth_along_axis_m']:.6f} "
                    f"lat={final_row['lateral_off_center_line_m']:.6f} "
                    f"bounds={final_row['within_bounds_xy']} "
                    f"depth_valid={final_row['depth_valid_range']} "
                    f"force=({final_row['contact_force_x_n']:.3f}, {final_row['contact_force_y_n']:.3f}, {final_row['contact_force_z_n']:.3f})N "
                    f"end_below_socket_minus_25mm={final_row['plug_end_below_socket_minus_25mm']}",
                    flush=True,
                )
                terminal_event.clear()
                episode += 1
                step = 0
            else:
                step += 1

        traj_csv = args_cli.output_dir / "third_run_model2500_trajectory.csv"
        summary_csv = args_cli.output_dir / "third_run_model2500_episode_summary.csv"
        if rows:
            with traj_csv.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
        if episode_summaries:
            with summary_csv.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(episode_summaries[0].keys()))
                writer.writeheader()
                writer.writerows(episode_summaries)
        report = {
            "checkpoint": str(args_cli.checkpoint.resolve()),
            "episodes_requested": args_cli.episodes,
            "episodes_completed": len(episode_summaries),
            "success_count_old_gate": sum(1 for row in episode_summaries if row["terminal_success"]),
            "successes_outside_bounds": sum(
                1 for row in episode_summaries if row["terminal_success"] and not row["within_bounds_xy"]
            ),
            "successes_invalid_depth": sum(
                1 for row in episode_summaries if row["terminal_success"] and not row["depth_valid_range"]
            ),
            "episodes_ended_below_socket_minus_25mm": sum(
                1 for row in episode_summaries if row["plug_end_below_socket_minus_25mm"]
            ),
            "trajectory_csv": str(traj_csv),
            "summary_csv": str(summary_csv),
        }
        (args_cli.output_dir / "third_run_model2500_diag_summary.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, sort_keys=True), flush=True)
    finally:
        wrapped.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
