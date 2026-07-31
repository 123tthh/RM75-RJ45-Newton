#!/usr/bin/env python3
# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/register_rl_env_gym.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_rl/isaaclab_rl.rsl_rl.md
"""Deterministic policy evaluation for trained RM75 RJ45 insertion checkpoints."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner


def load_checkpoint_and_config(checkpoint_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load checkpoint and extract actor state dict and training config."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    # RSL-RL checkpoint structure
    actor_state = checkpoint.get("model_state_dict", checkpoint)
    train_cfg = checkpoint.get("train_cfg", {})

    return actor_state, train_cfg


def evaluate_policy_deterministic(
    checkpoint_path: Path,
    task_name: str,
    num_envs: int,
    num_episodes: int,
    device: str,
    env_overrides: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Run deterministic evaluation of a trained policy checkpoint.

    Returns:
        Dictionary with evaluation metrics including success rate, episode lengths,
        failure modes, and latch event statistics.
    """
    # Register the task
    import rm75_rj45_coupled.tasks.rj45_insert  # noqa: F401
    from isaaclab.envs import DirectRLEnvCfg
    from omni.isaac.lab_tasks.utils.parse_cfg import parse_env_cfg

    # Parse environment configuration with overrides
    env_cfg: DirectRLEnvCfg = parse_env_cfg(
        task_name,
        device=device,
        num_envs=num_envs,
        use_fabric=True,
    )

    # Apply overrides
    for key, value in env_overrides.items():
        keys = key.split(".")
        obj = env_cfg
        for k in keys[:-1]:
            obj = getattr(obj, k)
        setattr(obj, keys[-1], value)

    # Set episode length
    env_cfg.episode_length_s = 20.0

    # Create environment
    from rm75_rj45_coupled.tasks.rj45_insert.env import Rj45CableInsertEnv
    env = Rj45CableInsertEnv(cfg=env_cfg)

    # Load checkpoint
    actor_state, train_cfg = load_checkpoint_and_config(checkpoint_path)

    # Create RSL-RL runner and load actor weights
    from rm75_rj45_coupled.tasks.rj45_insert.agents.rsl_rl_ppo_cfg import Rj45CableInsertPPORunnerCfg

    agent_cfg = Rj45CableInsertPPORunnerCfg()
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), device=device)
    runner.load(checkpoint_path)

    # Set policy to evaluation mode (deterministic)
    runner.alg.actor_critic.eval()

    # Evaluation metrics
    episode_rewards = []
    episode_lengths = []
    success_count = 0
    failure_modes = {
        "through_bottom": 0,
        "over_force": 0,
        "over_torque": 0,
        "over_tension": 0,
        "over_curvature": 0,
        "timeout": 0,
    }
    latch_deflection_seen = 0
    latch_event_complete = 0
    max_depth_reached = []

    # Run evaluation episodes
    obs, _ = env.reset(seed=seed)
    episodes_completed = 0
    current_episode_rewards = torch.zeros(num_envs, device=device)
    current_episode_lengths = torch.zeros(num_envs, dtype=torch.int32, device=device)

    print(f"Starting deterministic evaluation...")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Target episodes: {num_episodes}")
    print(f"Parallel envs: {num_envs}")

    start_time = time.time()

    while episodes_completed < num_episodes:
        with torch.no_grad():
            # Get deterministic action (mean, no sampling)
            actions = runner.alg.actor_critic.act_inference(obs["policy"])

        obs, rewards, terminated, truncated, infos = env.step(actions)
        done = terminated | truncated

        current_episode_rewards += rewards
        current_episode_lengths += 1

        # Check for episode completions
        if done.any():
            done_indices = torch.where(done)[0]

            for idx in done_indices:
                if episodes_completed >= num_episodes:
                    break

                idx_cpu = idx.item()

                # Record episode metrics
                episode_rewards.append(current_episode_rewards[idx].item())
                episode_lengths.append(current_episode_lengths[idx].item())

                # Check termination reason from infos
                if "final_info" in infos and idx_cpu < len(infos["final_info"]):
                    final_info = infos["final_info"][idx_cpu]

                    # Success detection
                    if final_info.get("success", False):
                        success_count += 1

                    # Failure mode detection
                    if final_info.get("through_bottom", False):
                        failure_modes["through_bottom"] += 1
                    if final_info.get("over_force", False):
                        failure_modes["over_force"] += 1
                    if final_info.get("over_torque", False):
                        failure_modes["over_torque"] += 1
                    if final_info.get("over_tension", False):
                        failure_modes["over_tension"] += 1
                    if final_info.get("over_curvature", False):
                        failure_modes["over_curvature"] += 1

                    # Latch event tracking
                    if final_info.get("latch_deflection_seen", False):
                        latch_deflection_seen += 1
                    if final_info.get("latch_event_complete", False):
                        latch_event_complete += 1

                    # Depth tracking
                    max_depth_reached.append(final_info.get("max_depth_m", 0.0))

                # Timeout if no other failure
                if not any(failure_modes.values()) and not success_count:
                    failure_modes["timeout"] += 1

                # Reset counters for this env
                current_episode_rewards[idx] = 0.0
                current_episode_lengths[idx] = 0

                episodes_completed += 1

                if episodes_completed % 10 == 0:
                    print(f"  Completed {episodes_completed}/{num_episodes} episodes...")

    elapsed_time = time.time() - start_time

    env.close()

    # Compute statistics
    success_rate = success_count / num_episodes
    mean_reward = sum(episode_rewards) / len(episode_rewards) if episode_rewards else 0.0
    mean_length = sum(episode_lengths) / len(episode_lengths) if episode_lengths else 0.0
    mean_max_depth = sum(max_depth_reached) / len(max_depth_reached) if max_depth_reached else 0.0

    results = {
        "checkpoint": str(checkpoint_path),
        "task": task_name,
        "num_episodes": num_episodes,
        "num_envs": num_envs,
        "seed": seed,
        "elapsed_time_s": elapsed_time,
        "success_rate": success_rate,
        "success_count": success_count,
        "mean_episode_reward": mean_reward,
        "mean_episode_length": mean_length,
        "mean_max_depth_m": mean_max_depth,
        "failure_modes": failure_modes,
        "latch_deflection_seen": latch_deflection_seen,
        "latch_event_complete": latch_event_complete,
        "latch_deflection_rate": latch_deflection_seen / num_episodes,
        "latch_event_complete_rate": latch_event_complete / num_episodes,
    }

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Deterministic policy evaluation")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to model checkpoint (.pt file)",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="Newton-RM75-RJ45-Cable-Insert-Direct-v0",
        help="Gym task ID",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=8,
        help="Number of parallel environments",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=100,
        help="Total number of evaluation episodes",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device (cuda:0 or cpu)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output JSON file for results (default: auto-generated)",
    )
    parser.add_argument(
        "--env-overrides",
        type=str,
        nargs="*",
        help="Environment config overrides in key=value format",
    )

    args = parser.parse_args()

    # Parse environment overrides
    env_overrides = {}
    if args.env_overrides:
        for override in args.env_overrides:
            key, value = override.split("=", 1)
            # Try to parse as JSON for complex types
            try:
                env_overrides[key] = json.loads(value)
            except json.JSONDecodeError:
                env_overrides[key] = value

    # Run evaluation
    results = evaluate_policy_deterministic(
        checkpoint_path=args.checkpoint,
        task_name=args.task,
        num_envs=args.num_envs,
        num_episodes=args.num_episodes,
        device=args.device,
        env_overrides=env_overrides,
        seed=args.seed,
    )

    # Print summary
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    print(f"Checkpoint: {results['checkpoint']}")
    print(f"Episodes: {results['num_episodes']}")
    print(f"Success rate: {results['success_rate']:.2%} ({results['success_count']}/{results['num_episodes']})")
    print(f"Mean reward: {results['mean_episode_reward']:.2f}")
    print(f"Mean episode length: {results['mean_episode_length']:.1f} steps")
    print(f"Mean max depth: {results['mean_max_depth_m']*1000:.2f} mm")
    print(f"\nLatch events:")
    print(f"  Deflection seen: {results['latch_deflection_rate']:.2%}")
    print(f"  Event complete: {results['latch_event_complete_rate']:.2%}")
    print(f"\nFailure modes:")
    for mode, count in results['failure_modes'].items():
        print(f"  {mode}: {count} ({count/results['num_episodes']:.2%})")
    print(f"\nElapsed time: {results['elapsed_time_s']:.1f}s")
    print("=" * 80)

    # Save results
    if args.output:
        output_path = args.output
    else:
        checkpoint_name = args.checkpoint.stem
        output_path = args.checkpoint.parent / f"eval_{checkpoint_name}_seed{args.seed}.json"

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
