#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/register_rl_env_gym.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_rl/isaaclab_rl.rsl_rl.md
"""Compare three checkpoints on socket-seated scene with deterministic rollout."""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint to evaluate")
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_steps", type=int, default=20000)
parser.add_argument("--output_json", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

import rj45_newton.tasks.rj45_insert  # noqa: F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

from rj45_newton.tasks.rj45_insert.constants import CAVITY_DEPTH_USABLE_M, CAVITY_DEPTH_TARGET_M


def evaluate_checkpoint():
    torch.manual_seed(args_cli.seed)

    # Load environment
    env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = 1  # Single env for deterministic evaluation
    env = gym.make(args_cli.task, cfg=env_cfg)
    wrapped_env = RslRlVecEnvWrapper(env)

    # Load policy
    runner_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    runner_cfg = handle_deprecated_rsl_rl_cfg(runner_cfg, metadata.version("rsl-rl-lib"))
    runner = OnPolicyRunner(wrapped_env, runner_cfg.to_dict(), device=args_cli.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=args_cli.device)

    # Collect statistics
    successes = []
    oob_count = 0
    through_bottom_count = 0
    insertion_depths = []
    success_depths = []
    lateral_errors = []

    for ep in range(args_cli.episodes):
        obs, _ = wrapped_env.reset()
        done = False
        step = 0

        while not done and step < args_cli.max_steps:
            with torch.no_grad():
                actions = policy(obs)
            obs, rewards, dones, infos = wrapped_env.step(actions)
            done = dones[0].item()
            step += 1

        # Extract metrics from unwrapped env
        env_unwrapped = wrapped_env.unwrapped

        # Success
        success = bool(env_unwrapped._last_success[0].item())
        successes.append(success)

        # Get final state
        plug_pos, plug_quat = env_unwrapped._plug_pose_w()
        cavity_terms = env_unwrapped._compute_cavity_terms(plug_pos, plug_quat)

        depth = cavity_terms["insertion_depth"][0].item()
        insertion_depths.append(depth)

        if success:
            success_depths.append(depth)

        # Lateral error
        lateral_xy = cavity_terms["lateral_components"][0]
        lateral_err = torch.norm(lateral_xy).item()
        lateral_errors.append(lateral_err)

        # OOB check
        in_bounds = cavity_terms["in_bounds_xy"][0].item()
        if not in_bounds:
            oob_count += 1

        # Through bottom check
        if depth > CAVITY_DEPTH_USABLE_M + 0.001:
            through_bottom_count += 1

        print(f"Episode {ep+1}/{args_cli.episodes}: success={success}, depth={depth*1000:.2f}mm, "
              f"lateral_err={lateral_err*1000:.2f}mm, in_bounds={in_bounds}")

    # Compute statistics
    insertion_depths_sorted = sorted(insertion_depths)
    p95_idx = int(0.95 * len(insertion_depths_sorted))

    results = {
        "checkpoint": str(args_cli.checkpoint),
        "episodes": args_cli.episodes,
        "success_rate": sum(successes) / len(successes),
        "oob_rate": oob_count / args_cli.episodes,
        "through_bottom_rate": through_bottom_count / args_cli.episodes,
        "mean_insertion_depth_m": sum(insertion_depths) / len(insertion_depths),
        "p95_insertion_depth_m": insertion_depths_sorted[p95_idx],
        "mean_success_depth_m": sum(success_depths) / len(success_depths) if success_depths else 0.0,
        "frac_depth_gt_5mm": sum(1 for d in insertion_depths if d > 0.005) / len(insertion_depths),
        "mean_lateral_error_m": sum(lateral_errors) / len(lateral_errors),
    }

    # Save results
    args_cli.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args_cli.output_json, 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "="*60)
    print(f"Results for {args_cli.checkpoint.name}:")
    print(f"  Success rate: {results['success_rate']*100:.2f}%")
    print(f"  OOB rate: {results['oob_rate']*100:.2f}%")
    print(f"  Through bottom: {results['through_bottom_rate']*100:.2f}%")
    print(f"  Mean depth: {results['mean_insertion_depth_m']*1000:.2f} mm")
    print(f"  P95 depth: {results['p95_insertion_depth_m']*1000:.2f} mm")
    print(f"  Mean success depth: {results['mean_success_depth_m']*1000:.2f} mm")
    print(f"  Frac depth > 5mm: {results['frac_depth_gt_5mm']*100:.2f}%")
    print("="*60)

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    evaluate_checkpoint()
