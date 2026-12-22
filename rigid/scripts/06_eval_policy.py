#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/register_rl_env_gym.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_rl/isaaclab_rl.rsl_rl.md
# /home/gtk/tianji_netwon_ws/external/IsaacLab/scripts/reinforcement_learning/rsl_rl/play.py
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_rl/isaaclab_rl/rsl_rl/vecenv_wrapper.py
"""Deterministic RSL-RL checkpoint evaluation for the RJ45 insertion task."""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--checkpoints", nargs="+", required=True, help="RSL-RL model_*.pt checkpoints to evaluate.")
parser.add_argument("--output_dir", type=Path, default=Path("logs"))
parser.add_argument("--num_envs", type=int, default=20)
parser.add_argument("--episodes", type=int, default=20)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_steps", type=int, default=20000)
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
from rsl_rl.runners import OnPolicyRunner

import rj45_newton.tasks.rj45_insert  # noqa: F401,E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402


def _iter_number(checkpoint: Path) -> int:
    stem = checkpoint.stem
    try:
        return int(stem.rsplit("_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Checkpoint name must look like model_<iter>.pt: {checkpoint}") from exc


def _as_float_list(value) -> list[float]:
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        return [float(v) for v in value.detach().flatten().cpu().tolist()]
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]
    return [float(value)]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _evaluate_checkpoint(env: RslRlVecEnvWrapper, agent_cfg, checkpoint: Path) -> dict[str, object]:
    print(f"[EVAL] loading checkpoint: {checkpoint}", flush=True)
    try:
        print(f"[EVAL] constructing runner for iter={_iter_number(checkpoint)}", flush=True)
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        print(f"[EVAL] runner constructed for iter={_iter_number(checkpoint)}", flush=True)
    except BaseException as exc:
        print(f"[EVAL] runner construction failed: {type(exc).__name__}: {exc}", flush=True)
        raise
    try:
        infos = runner.load(str(checkpoint))
    except BaseException as exc:
        print(f"[EVAL] runner.load failed: {type(exc).__name__}: {exc}", flush=True)
        raise
    info_keys = list(infos.keys()) if isinstance(infos, dict) else []
    print(f"[EVAL] loaded checkpoint iter={_iter_number(checkpoint)} infos_keys={info_keys}", flush=True)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    print(f"[EVAL] inference policy ready for iter={_iter_number(checkpoint)}", flush=True)

    obs, _ = env.reset()
    env.unwrapped.seed(args_cli.seed)
    episode_lengths = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    completed_lengths: list[float] = []
    success_values: list[float] = []
    lateral_success_values: list[float] = []
    depth_success_values: list[float] = []
    force_success_values: list[float] = []
    max_force_success_values: list[float] = []
    success_in_bounds_values: list[float] = []
    success_depth_below_total_values: list[float] = []
    success_depth_valid_values: list[float] = []
    termination_success_values: list[float] = []
    termination_over_force_values: list[float] = []
    termination_through_bottom_values: list[float] = []
    termination_boundary_escape_values: list[float] = []
    termination_timeout_values: list[float] = []
    mean_max_force_values: list[float] = []
    mean_action_norm_values: list[float] = []
    reward_values: list[float] = []

    steps = 0
    while len(completed_lengths) < args_cli.episodes and steps < args_cli.max_steps:
        with torch.inference_mode():
            actions = policy(obs)
            obs, rewards, dones, extras = env.step(actions)
        episode_lengths += 1
        done_ids = torch.nonzero(dones.to(dtype=torch.bool), as_tuple=False).flatten()
        log = extras.get("log", {}) if isinstance(extras, dict) else {}
        if len(done_ids) > 0:
            completed_lengths.extend(float(v) for v in episode_lengths[done_ids].detach().cpu().tolist())
            episode_lengths[done_ids] = 0
            success_values.extend(_as_float_list(log.get("Metrics/success_rate")))
            lateral_success_values.extend(_as_float_list(log.get("Metrics/mean_lateral_at_success")))
            depth_success_values.extend(_as_float_list(log.get("Metrics/mean_depth_at_success")))
            force_success_values.extend(_as_float_list(log.get("Metrics/mean_force_at_success")))
            max_force_success_values.extend(_as_float_list(log.get("Metrics/mean_max_force_at_success")))
            success_in_bounds_values.extend(_as_float_list(log.get("Integrity/success_in_bounds")))
            success_depth_below_total_values.extend(
                _as_float_list(
                    log.get(
                        "Integrity/success_depth_below_total",
                        log.get("Integrity/success_depth_below_23mm"),
                    )
                )
            )
            success_depth_valid_values.extend(_as_float_list(log.get("Integrity/success_depth_valid")))
            termination_success_values.extend(_as_float_list(log.get("Termination/success")))
            termination_over_force_values.extend(_as_float_list(log.get("Termination/over_force")))
            termination_through_bottom_values.extend(_as_float_list(log.get("Termination/through_bottom")))
            termination_boundary_escape_values.extend(
                _as_float_list(log.get("Termination/boundary_escape"))
            )
            termination_timeout_values.extend(_as_float_list(log.get("Termination/timeout")))
            mean_max_force_values.extend(_as_float_list(log.get("Metrics/mean_max_force")))
            mean_action_norm_values.extend(_as_float_list(log.get("Metrics/mean_actions_norm")))
            reward_values.extend(_as_float_list(rewards[done_ids]))
        steps += 1
        if steps == 1 or steps % 100 == 0:
            print(
                f"[EVAL] iter={_iter_number(checkpoint)} steps={steps} "
                f"completed={len(completed_lengths)}/{args_cli.episodes}",
                flush=True,
            )

    completed = min(len(completed_lengths), args_cli.episodes)
    success_values = success_values[:completed]
    completed_lengths = completed_lengths[:completed]
    success_count = int(round(sum(success_values)))
    termination_reason_counts = {
        "success": int(round(sum(termination_success_values[:completed]))),
        "over_force": int(round(sum(termination_over_force_values[:completed]))),
        "through_bottom": int(round(sum(termination_through_bottom_values[:completed]))),
        "boundary_escape": int(round(sum(termination_boundary_escape_values[:completed]))),
        "timeout": int(round(sum(termination_timeout_values[:completed]))),
    }
    return {
        "checkpoint": str(checkpoint),
        "iteration": _iter_number(checkpoint),
        "seed": args_cli.seed,
        "num_envs": env.num_envs,
        "requested_episodes": args_cli.episodes,
        "completed_episodes": completed,
        "steps_executed": steps,
        "success_rate": _mean(success_values),
        "success_count": success_count,
        "mean_lateral_at_success_m": _mean(lateral_success_values),
        "mean_lateral_at_success_mm": (
            1000.0 * _mean(lateral_success_values) if lateral_success_values else None
        ),
        "mean_depth_at_success_mm": _mean(depth_success_values),
        "mean_force_at_success_n": _mean(force_success_values),
        "mean_max_force_at_success_n": _mean(max_force_success_values),
        "all_successes_in_bounds": (
            all(value >= 0.5 for value in success_in_bounds_values) if success_count > 0 else None
        ),
        "all_successes_depth_below_total": (
            all(value >= 0.5 for value in success_depth_below_total_values) if success_count > 0 else None
        ),
        "all_successes_depth_valid": (
            all(value >= 0.5 for value in success_depth_valid_values) if success_count > 0 else None
        ),
        "termination_reason_counts": termination_reason_counts,
        "mean_max_force_n": _mean(mean_max_force_values[:completed]),
        "mean_episode_length": _mean(completed_lengths),
        "mean_action_norm": _mean(mean_action_norm_values[:completed]),
        "mean_terminal_reward": _mean(reward_values[:completed]),
    }


def main() -> None:
    args_cli.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EVAL] checkpoints={args_cli.checkpoints}", flush=True)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.curriculum_enabled = False
    env_cfg.reward_diagnostics_enabled = True
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    agent_cfg.device = args_cli.device

    try:
        for checkpoint_arg in args_cli.checkpoints:
            # Keep one Isaac Lab environment per checkpoint. Reusing the same wrapped environment
            # across multiple OnPolicyRunner constructions has caused Isaac context cleanup during
            # the second checkpoint in this Newton runtime.
            env = gym.make(args_cli.task, cfg=env_cfg)
            wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            checkpoint = Path(checkpoint_arg).resolve()
            try:
                result = _evaluate_checkpoint(wrapped, agent_cfg, checkpoint)
                output_path = args_cli.output_dir / f"eval_iter_{result['iteration']}.json"
                output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                print(json.dumps(result, sort_keys=True), flush=True)
            finally:
                wrapped.close()
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
