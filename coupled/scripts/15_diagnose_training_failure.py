#!/usr/bin/env python3
"""Diagnose PPO training failure modes: through_bottom, lateral_boundary escape."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def analyze_tensorboard_logs(log_dir: Path) -> dict:
    """Parse TensorBoard event files for training metrics."""
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError:
        print("Warning: tensorboard not available, skipping TB analysis")
        return {}

    ea = event_accumulator.EventAccumulator(str(log_dir))
    ea.Reload()

    metrics = {}
    for tag in ea.Tags()["scalars"]:
        try:
            events = ea.Scalars(tag)
            steps = [e.step for e in events]
            values = [e.value for e in events]
            metrics[tag] = {"steps": steps, "values": values}
        except KeyError:
            continue

    return metrics


def analyze_training_run(run_dir: Path) -> dict:
    """Analyze a single training run directory."""
    print(f"\nAnalyzing: {run_dir}")

    # Load params
    params_env = run_dir / "params" / "env.yaml"
    if not params_env.exists():
        print(f"  Warning: {params_env} not found")
        env_config = {}
    else:
        import yaml
        # Use unsafe load to handle Python-specific tags
        with open(params_env) as f:
            env_config = yaml.unsafe_load(f)

    # Key configuration
    config_summary = {
        "episode_length_s": env_config.get("episode_length_s", "N/A"),
        "reset_distance_above_socket_m": env_config.get("reset_distance_above_socket_m", "N/A"),
        "reset_distance_max_above_socket_m": env_config.get("reset_distance_max_above_socket_m", "N/A"),
        "action_position_scale_m": env_config.get("action_position_scale_m", "N/A"),
        "max_axial_action_step_m": env_config.get("max_axial_action_step_m", "N/A"),
        "action_ema_alpha": env_config.get("action_ema_alpha", "N/A"),
        "smoke_accumulate_joint_target": env_config.get("smoke_accumulate_joint_target", "N/A"),
        "socket_local_scale": env_config.get("socket_local_scale", "N/A"),
        "plug_density_kg_m3": env_config.get("plug_density_kg_m3", "N/A"),
        "substeps": env_config.get("sim", {}).get("physics", {}).get("num_substeps", "N/A"),
    }

    # Find TensorBoard logs
    tb_dirs = list(run_dir.glob("*"))
    if not tb_dirs:
        print(f"  Warning: No TensorBoard logs found")
        return {
            "run_dir": str(run_dir),
            "config": config_summary,
            "metrics": {},
        }

    # Analyze metrics
    metrics = analyze_tensorboard_logs(run_dir)

    # Key failure indicators
    key_metrics = [
        "task/through_bottom",
        "task/lateral_boundary",
        "task/over_force",
        "task/overshoot",
        "task/success",
        "task/depth_progress",
        "task/latch_deflection_seen",
        "task/latch_event_complete",
        "Mean episode length",
    ]

    analysis = {
        "run_dir": str(run_dir),
        "config": config_summary,
        "metrics": {},
    }

    for metric in key_metrics:
        if metric in metrics:
            values = metrics[metric]["values"]
            steps = metrics[metric]["steps"]
            analysis["metrics"][metric] = {
                "final": values[-1] if values else 0,
                "max": max(values) if values else 0,
                "min": min(values) if values else 0,
                "mean": np.mean(values) if values else 0,
                "trend_recent_50": np.mean(values[-50:]) if len(values) >= 50 else 0,
            }

    return analysis


def plot_failure_modes(run_dir: Path, output_dir: Path):
    """Plot key failure mode trends."""
    metrics = analyze_tensorboard_logs(run_dir)

    if not metrics:
        print("No metrics to plot")
        return

    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle(f"Training Diagnostics: {run_dir.name}", fontsize=14)

    # Plot 1: Through bottom
    if "task/through_bottom" in metrics:
        ax = axes[0, 0]
        data = metrics["task/through_bottom"]
        ax.plot(data["steps"], data["values"], label="through_bottom", color="red")
        ax.set_title("Through Bottom Rate")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Rate")
        ax.grid(True)
        ax.legend()

    # Plot 2: Lateral boundary
    if "task/lateral_boundary" in metrics:
        ax = axes[0, 1]
        data = metrics["task/lateral_boundary"]
        ax.plot(data["steps"], data["values"], label="lateral_boundary", color="orange")
        ax.set_title("Lateral Boundary Penalty")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Penalty")
        ax.grid(True)
        ax.legend()

    # Plot 3: Success rate
    if "task/success" in metrics:
        ax = axes[1, 0]
        data = metrics["task/success"]
        ax.plot(data["steps"], data["values"], label="success", color="green")
        ax.set_title("Success Rate")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Rate")
        ax.grid(True)
        ax.legend()

    # Plot 4: Episode length
    if "Mean episode length" in metrics:
        ax = axes[1, 1]
        data = metrics["Mean episode length"]
        ax.plot(data["steps"], data["values"], label="episode_length", color="blue")
        ax.set_title("Mean Episode Length")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Steps")
        ax.grid(True)
        ax.legend()

    # Plot 5: Latch events
    ax = axes[2, 0]
    if "task/latch_deflection_seen" in metrics:
        data = metrics["task/latch_deflection_seen"]
        ax.plot(data["steps"], data["values"], label="deflection", color="purple")
    if "task/latch_event_complete" in metrics:
        data = metrics["task/latch_event_complete"]
        ax.plot(data["steps"], data["values"], label="complete", color="magenta")
    ax.set_title("Latch Event Rates")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Rate")
    ax.grid(True)
    ax.legend()

    # Plot 6: Depth progress
    if "task/depth_progress" in metrics:
        ax = axes[2, 1]
        data = metrics["task/depth_progress"]
        ax.plot(data["steps"], data["values"], label="depth_progress", color="teal")
        ax.set_title("Depth Progress Reward")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Reward")
        ax.grid(True)
        ax.legend()

    plt.tight_layout()
    output_path = output_dir / f"diagnosis_{run_dir.name}.png"
    plt.savefig(output_path, dpi=150)
    print(f"Plot saved to: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Diagnose PPO training failure")
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Training run directory (contains params/ and TensorBoard logs)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("logs/training_diagnosis"),
        help="Output directory for analysis results",
    )

    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    # Analyze training run
    analysis = analyze_training_run(args.run_dir)

    # Print summary
    print("\n" + "=" * 80)
    print("TRAINING DIAGNOSIS SUMMARY")
    print("=" * 80)
    print(f"\nRun: {analysis['run_dir']}")
    print("\nConfiguration:")
    for key, value in analysis["config"].items():
        print(f"  {key}: {value}")

    print("\nKey Metrics (final / max / mean / recent 50):")
    for metric, stats in analysis["metrics"].items():
        print(f"  {metric}:")
        print(f"    Final: {stats['final']:.4f}")
        print(f"    Max: {stats['max']:.4f}")
        print(f"    Mean: {stats['mean']:.4f}")
        print(f"    Recent 50: {stats['trend_recent_50']:.4f}")

    # Diagnose issues
    print("\n" + "=" * 80)
    print("DIAGNOSIS")
    print("=" * 80)

    if "task/through_bottom" in analysis["metrics"]:
        tb_rate = analysis["metrics"]["task/through_bottom"]["final"]
        if tb_rate > 0.2:
            print(f"\n⚠️  HIGH THROUGH-BOTTOM RATE: {tb_rate:.2%}")
            print("   Possible causes:")
            print("   - Reset too close to socket (check reset_distance_above_socket_m)")
            print("   - Axial action too large (check max_axial_action_step_m)")
            print("   - Accumulated joint target causing drift")
            print("   - Insufficient depth termination")

    if "task/lateral_boundary" in analysis["metrics"]:
        lb_penalty = analysis["metrics"]["task/lateral_boundary"]["final"]
        if lb_penalty < -50:
            print(f"\n⚠️  HIGH LATERAL BOUNDARY PENALTY: {lb_penalty:.2f}")
            print("   Possible causes:")
            print("   - Lateral action too large (check action_position_scale_m)")
            print("   - Reward not guiding to center")
            print("   - Policy escaping to avoid other penalties")

    if "Mean episode length" in analysis["metrics"]:
        ep_len = analysis["metrics"]["Mean episode length"]["final"]
        if ep_len < 10:
            print(f"\n⚠️  VERY SHORT EPISODES: {ep_len:.1f} steps")
            print("   Policy is terminating almost immediately")
            print("   Check reset configuration and early termination conditions")

    if "task/success" in analysis["metrics"]:
        success = analysis["metrics"]["task/success"]["max"]
        if success == 0:
            print(f"\n❌ NO SUCCESS EVER ACHIEVED")
            print("   Policy has never successfully inserted")
            print("   Consider:")
            print("   - Verify teacher/scripted controller can succeed")
            print("   - Check if latch_event_required_for_success is too strict")
            print("   - Simplify task or use curriculum")

    # Save analysis
    output_json = args.output / f"analysis_{args.run_dir.name}.json"
    with open(output_json, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"\nAnalysis saved to: {output_json}")

    # Generate plots
    plot_failure_modes(args.run_dir, args.output)

    print("=" * 80)


if __name__ == "__main__":
    main()
