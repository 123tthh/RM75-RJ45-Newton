#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/create_direct_rl_env.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
# /home/gtk/rj45_newton_insertion/docs/RL架构说明与评估.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""G3 offline reward/success acceptance probe for the RJ45 insertion task."""

from __future__ import annotations

import csv
from pathlib import Path

import torch

from rj45_newton.tasks.rj45_insert.rj45_insert_rewards import compute_reward
from rj45_newton.tasks.rj45_insert.rj45_insert_success import success_mask, update_success_counter

SUCCESS_DEPTH_M = 0.018


def main() -> None:
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    report_path = log_dir / "reward_success_probe_report.md"
    csv_path = log_dir / "reward_success_probe.csv"

    action = torch.zeros((4, 6), dtype=torch.float32)
    keypoint_distance = torch.tensor([0.060, 0.030, 0.010, 0.001])
    axis_error_deg = torch.tensor([25.0, 8.0, 2.0, 1.0])
    insertion_depth = torch.tensor([-0.020, 0.000, 0.015, 0.030])
    reward = compute_reward(
        keypoint_distance=keypoint_distance,
        axis_error=axis_error_deg,
        insertion_depth=insertion_depth,
        latch_pressed=torch.zeros(4, dtype=torch.bool),
        success=torch.tensor([False, False, False, True]),
        action=action,
        force_norm=torch.zeros(4),
        align_threshold=5.0,
        force_limit=30.0,
    )
    reward_monotone = bool(torch.all(reward[1:] > reward[:-1]).item())

    force_reward = compute_reward(
        keypoint_distance=torch.full((2,), 0.005),
        axis_error=torch.full((2,), 1.0),
        insertion_depth=torch.full((2,), 0.020),
        latch_pressed=torch.zeros(2, dtype=torch.bool),
        success=torch.zeros(2, dtype=torch.bool),
        action=torch.zeros((2, 6), dtype=torch.float32),
        force_norm=torch.tensor([30.0, 35.0]),
        align_threshold=5.0,
        force_limit=30.0,
    )
    force_penalty_engages = bool((force_reward[1] < force_reward[0]).item())

    instant_cases = {
        "not_deep": success_mask(
            torch.tensor([0.010]), torch.tensor([0.000]), torch.tensor([1.0]), torch.tensor([0.0]),
            success_depth_m=SUCCESS_DEPTH_M, success_lateral_m=0.002, success_align_deg=5.0, velocity_tolerance=0.01,
        )[0].item(),
        "deep_but_lateral": success_mask(
            torch.tensor([0.030]), torch.tensor([0.004]), torch.tensor([1.0]), torch.tensor([0.0]),
            success_depth_m=SUCCESS_DEPTH_M, success_lateral_m=0.002, success_align_deg=5.0, velocity_tolerance=0.01,
        )[0].item(),
        "deep_but_moving": success_mask(
            torch.tensor([0.030]), torch.tensor([0.000]), torch.tensor([1.0]), torch.tensor([0.05]),
            success_depth_m=SUCCESS_DEPTH_M, success_lateral_m=0.002, success_align_deg=5.0, velocity_tolerance=0.01,
        )[0].item(),
        "deep_aligned_stable": success_mask(
            torch.tensor([0.030]), torch.tensor([0.000]), torch.tensor([1.0]), torch.tensor([0.0]),
            success_depth_m=SUCCESS_DEPTH_M, success_lateral_m=0.002, success_align_deg=5.0, velocity_tolerance=0.01,
        )[0].item(),
    }
    instant_success_ok = (
        not instant_cases["not_deep"]
        and not instant_cases["deep_but_lateral"]
        and not instant_cases["deep_but_moving"]
        and instant_cases["deep_aligned_stable"]
    )

    counter = torch.zeros(1, dtype=torch.long)
    hold_values = []
    for _ in range(10):
        counter, held = update_success_counter(
            torch.tensor([0.030]),
            torch.tensor([0.0]),
            torch.tensor([0.01]),
            torch.tensor([0.0]),
            counter,
            success_depth_m=SUCCESS_DEPTH_M,
            success_lateral_m=0.002,
            align_threshold=0.05,
            velocity_tolerance=0.01,
            hold_steps=10,
        )
        hold_values.append((int(counter.item()), bool(held.item())))
    hold_success_ok = hold_values[-1][1] and not any(value for _, value in hold_values[:-1])

    rows = []
    for idx in range(4):
        rows.append(
            {
                "kind": "reward_trajectory",
                "index": idx,
                "keypoint_distance": float(keypoint_distance[idx].item()),
                "axis_error_deg": float(axis_error_deg[idx].item()),
                "insertion_depth": float(insertion_depth[idx].item()),
                "reward": float(reward[idx].item()),
                "status": "PASS",
            }
        )
    rows.append(
        {
            "kind": "force_penalty",
            "index": 0,
            "keypoint_distance": 0.005,
            "axis_error_deg": 1.0,
            "insertion_depth": 0.020,
            "reward": float(force_reward[0].item()),
            "status": "baseline",
        }
    )
    rows.append(
        {
            "kind": "force_penalty",
            "index": 1,
            "keypoint_distance": 0.005,
            "axis_error_deg": 1.0,
            "insertion_depth": 0.020,
            "reward": float(force_reward[1].item()),
            "status": "over_limit",
        }
    )
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    overall = reward_monotone and force_penalty_engages and instant_success_ok and hold_success_ok
    lines = [
        "# Reward / Success Probe",
        "",
        f"- G3_REWARD_MONOTONE: `{reward_monotone}`",
        f"- G3_FORCE_PENALTY: `{force_penalty_engages}`",
        f"- G3_SUCCESS_INSTANT: `{instant_success_ok}`",
        f"- G3_SUCCESS_HOLD: `{hold_success_ok}`",
        f"- G3: `{'PASS' if overall else 'FAIL'}`",
        "",
        "## Reward Trajectory",
        "",
        "| index | keypoint m | axis deg | depth m | reward |",
        "|---:|---:|---:|---:|---:|",
    ]
    for idx in range(4):
        lines.append(
            f"| {idx} | {keypoint_distance[idx].item():.3f} | {axis_error_deg[idx].item():.3f} | "
            f"{insertion_depth[idx].item():.3f} | {reward[idx].item():.6f} |"
        )
    lines.extend(
        [
            "",
            "## Success Cases",
            "",
            f"- not_deep: `{instant_cases['not_deep']}`",
            f"- deep_but_lateral: `{instant_cases['deep_but_lateral']}`",
            f"- deep_but_moving: `{instant_cases['deep_but_moving']}`",
            f"- deep_aligned_stable: `{instant_cases['deep_aligned_stable']}`",
            f"- hold progression: `{hold_values}`",
            "",
            "## Force Penalty",
            "",
            f"- reward at 30 N: `{force_reward[0].item():.6f}`",
            f"- reward at 35 N: `{force_reward[1].item():.6f}`",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"G3_REWARD_MONOTONE = {reward_monotone}")
    print(f"G3_FORCE_PENALTY = {force_penalty_engages}")
    print(f"G3_SUCCESS_INSTANT = {instant_success_ok}")
    print(f"G3_SUCCESS_HOLD = {hold_success_ok}")
    print(f"G3: {'PASS' if overall else 'FAIL'}")
    print(f"[INFO] wrote {report_path}")
    print(f"[INFO] wrote {csv_path}")


if __name__ == "__main__":
    main()
