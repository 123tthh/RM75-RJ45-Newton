#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Differential probe for Newton implicit joint position drives in DirectRLEnv."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--steps", type=int, default=30)
parser.add_argument("--step_deg", type=float, default=2.0)
parser.add_argument("--joint7_step_deg", type=float, default=5.0)
parser.add_argument("--response_threshold_deg", type=float, default=0.05)
parser.add_argument("--torque_delta_threshold", type=float, default=0.1)
parser.add_argument("--log_csv", type=Path, default=Path("logs/implicit_drive_probe_log.csv"))
parser.add_argument("--report", type=Path, default=Path("logs/implicit_drive_probe_report.md"))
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
from rj45_newton.tasks.rj45_insert.constants import ARM_JOINT_NAMES


def _as_torch(value):
    return value.torch if hasattr(value, "torch") else value


def _finite_obs(obs: dict[str, torch.Tensor]) -> bool:
    return all(torch.isfinite(value).all().item() for value in obs.values())


def _resolve_arm_joint_ids(robot) -> tuple[list[int], list[str]]:
    joint_ids, joint_names = robot.find_joints(list(ARM_JOINT_NAMES), preserve_order=True)
    if len(joint_ids) != len(ARM_JOINT_NAMES):
        raise RuntimeError(f"Expected 7 arm joints, got {len(joint_ids)}: {joint_names}")
    return list(joint_ids), list(joint_names)


def _arm_tensor(robot, name: str, arm_joint_ids: list[int]) -> torch.Tensor:
    return _as_torch(getattr(robot.data, name))[:, arm_joint_ids].clone()


def _reset_to_ready(env, robot, arm_joint_ids: list[int]) -> torch.Tensor:
    obs, _ = env.reset(seed=42)
    if not _finite_obs(obs):
        raise RuntimeError("Non-finite observation after reset")
    target = _arm_tensor(robot, "default_joint_pos", arm_joint_ids)
    env.unwrapped._joint_pos_target[:] = target
    robot.set_joint_position_target_index(target=target, joint_ids=arm_joint_ids)
    return target.clone()


def _rollout(env, robot, arm_joint_ids: list[int], target: torch.Tensor, steps: int, label: str, active_joint: int | None) -> list[dict]:
    action = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
    rows = []
    for step in range(steps + 1):
        q = _arm_tensor(robot, "joint_pos", arm_joint_ids)
        qd = _arm_tensor(robot, "joint_vel", arm_joint_ids)
        joint_pos_target = _arm_tensor(robot, "joint_pos_target", arm_joint_ids)
        computed = _arm_tensor(robot, "computed_torque", arm_joint_ids)
        applied = _arm_tensor(robot, "applied_torque", arm_joint_ids)
        for joint_idx in range(len(arm_joint_ids)):
            rows.append(
                {
                    "rollout": label,
                    "step": step,
                    "active_joint": "" if active_joint is None else active_joint + 1,
                    "joint": joint_idx + 1,
                    "target_rad": target[0, joint_idx].item(),
                    "buffer_target_rad": joint_pos_target[0, joint_idx].item(),
                    "q_rad": q[0, joint_idx].item(),
                    "qd_rad_s": qd[0, joint_idx].item(),
                    "computed_torque": computed[0, joint_idx].item(),
                    "applied_torque": applied[0, joint_idx].item(),
                }
            )
        if step == steps:
            break
        env.unwrapped._joint_pos_target[:] = target
        robot.set_joint_position_target_index(target=target, joint_ids=arm_joint_ids)
        obs, reward, _, _, _ = env.step(action)
        if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
            raise RuntimeError(f"Non-finite rollout value in {label} at step {step + 1}")
    return rows


def _rows_to_q_series(rows: list[dict], joint_idx: int) -> list[float]:
    return [row["q_rad"] for row in rows if row["joint"] == joint_idx + 1]


def _rows_to_series(rows: list[dict], joint_idx: int, field: str, skip_step0: bool = False) -> list[float]:
    return [
        row[field]
        for row in rows
        if row["joint"] == joint_idx + 1 and (not skip_step0 or row["step"] > 0)
    ]


def main() -> None:
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    env = gym.make(args_cli.task, cfg=env_cfg)
    robot = env.unwrapped.scene["robot"]
    arm_joint_ids, arm_joint_names = _resolve_arm_joint_ids(robot)

    default_target = _reset_to_ready(env, robot, arm_joint_ids)
    baseline_rows = _rollout(env, robot, arm_joint_ids, default_target, args_cli.steps, "baseline", None)
    all_rows = list(baseline_rows)
    summary_rows = []

    baseline_final_q = torch.tensor(
        [_rows_to_q_series(baseline_rows, joint_idx)[-1] for joint_idx in range(len(arm_joint_ids))],
        device=env.unwrapped.device,
        dtype=default_target.dtype,
    )

    for joint_idx, joint_name in enumerate(arm_joint_names):
        target = _reset_to_ready(env, robot, arm_joint_ids)
        step_deg = args_cli.joint7_step_deg if joint_idx == 6 else args_cli.step_deg
        step_rad = math.radians(step_deg)
        target[:, joint_idx] += step_rad
        rollout_rows = _rollout(env, robot, arm_joint_ids, target, args_cli.steps, f"joint_{joint_idx + 1}_step", joint_idx)
        all_rows.extend(rollout_rows)

        q_series = _rows_to_q_series(rollout_rows, joint_idx)
        baseline_series = _rows_to_q_series(baseline_rows, joint_idx)
        diff_series = [q - b for q, b in zip(q_series, baseline_series, strict=True)]
        final_diff = diff_series[-1]
        max_aligned_diff = max(diff_series)
        baseline_applied = _rows_to_series(baseline_rows, joint_idx, "applied_torque", skip_step0=True)
        rollout_applied = _rows_to_series(rollout_rows, joint_idx, "applied_torque", skip_step0=True)
        baseline_computed = _rows_to_series(baseline_rows, joint_idx, "computed_torque", skip_step0=True)
        rollout_computed = _rows_to_series(rollout_rows, joint_idx, "computed_torque", skip_step0=True)
        max_abs_applied_delta = max(abs(a - b) for a, b in zip(rollout_applied, baseline_applied, strict=True))
        max_abs_computed_delta = max(abs(a - b) for a, b in zip(rollout_computed, baseline_computed, strict=True))
        buffer_target_error = max(
            abs(row["buffer_target_rad"] - row["target_rad"])
            for row in rollout_rows
            if row["joint"] == joint_idx + 1 and row["step"] > 0
        )
        final_abs_error = abs(q_series[-1] - target[0, joint_idx].item())
        baseline_final_abs_error = abs(baseline_final_q[joint_idx].item() - default_target[0, joint_idx].item())
        threshold = math.radians(args_cli.response_threshold_deg)
        buffer_written = buffer_target_error < 1.0e-5
        actuator_torque_response = max_abs_applied_delta > args_cli.torque_delta_threshold
        dynamics_response = max_aligned_diff > threshold
        improved_vs_baseline = final_abs_error < baseline_final_abs_error
        status = "PASS" if buffer_written and actuator_torque_response and dynamics_response else "FAIL"
        summary_rows.append(
            {
                "joint": joint_idx + 1,
                "joint_name": joint_name,
                "step_deg": step_deg,
                "buffer_written": buffer_written,
                "max_abs_applied_delta": max_abs_applied_delta,
                "max_abs_computed_delta": max_abs_computed_delta,
                "actuator_torque_response": actuator_torque_response,
                "final_diff_deg": math.degrees(final_diff),
                "max_aligned_diff_deg": math.degrees(max_aligned_diff),
                "dynamics_response": dynamics_response,
                "final_abs_error_deg": math.degrees(final_abs_error),
                "baseline_final_abs_error_deg": math.degrees(baseline_final_abs_error),
                "improved_vs_baseline": improved_vs_baseline,
                "status": status,
            }
        )
        print(
            f"[IMPLICIT_DRIVE] joint_{joint_idx + 1}: status={status} "
            f"buffer_written={buffer_written} torque_delta={max_abs_applied_delta:.4f} "
            f"max_aligned_diff={math.degrees(max_aligned_diff):.4f}deg "
            f"final_diff={math.degrees(final_diff):.4f}deg "
            f"final_error={math.degrees(final_abs_error):.4f}deg"
        )

    buffer_count = sum(row["buffer_written"] for row in summary_rows)
    torque_count = sum(row["actuator_torque_response"] for row in summary_rows)
    dynamics_count = sum(row["dynamics_response"] for row in summary_rows)
    implicit_drive_active = dynamics_count >= 4
    if implicit_drive_active:
        conclusion_code = "IMPLICIT_POSITION_DRIVE_DYNAMICALLY_ACTIVE"
    elif buffer_count >= 4 and torque_count >= 4:
        conclusion_code = "IMPLICIT_ACTUATOR_COMPUTES_TORQUE_BUT_DYNAMICS_RESPONSE_NOT_CONFIRMED"
    elif buffer_count >= 4:
        conclusion_code = "POSITION_TARGET_BUFFER_WRITTEN_BUT_NO_TORQUE_RESPONSE"
    else:
        conclusion_code = "POSITION_TARGET_BUFFER_NOT_WRITTEN"

    args_cli.log_csv.parent.mkdir(parents=True, exist_ok=True)
    with args_cli.log_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    lines = [
        "# Implicit Position Drive Probe",
        "",
        f"- task: `{args_cli.task}`",
        f"- num_envs: `1`",
        f"- steps: `{args_cli.steps}`",
        f"- step_deg: `{args_cli.step_deg}`",
        f"- joint7_step_deg: `{args_cli.joint7_step_deg}`",
        f"- response_threshold_deg: `{args_cli.response_threshold_deg}`",
        f"- torque_delta_threshold: `{args_cli.torque_delta_threshold}`",
        f"- IMPLICIT_POSITION_DRIVE_ACTIVE: `{implicit_drive_active}`",
        f"- IMPLICIT_DRIVE_CONCLUSION: `{conclusion_code}`",
        "",
        "## Summary",
        "",
        "| joint | step deg | buffer | torque delta | torque response | max q diff deg | dynamics response | final error deg | baseline error deg | improved | status |",
        "|---:|---:|---|---:|---|---:|---|---:|---:|---|---|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['joint']} | {row['step_deg']:.3f} | {row['buffer_written']} | "
            f"{row['max_abs_applied_delta']:.6f} | {row['actuator_torque_response']} | "
            f"{row['max_aligned_diff_deg']:.6f} | {row['dynamics_response']} | "
            f"{row['final_abs_error_deg']:.6f} | {row['baseline_final_abs_error_deg']:.6f} | "
            f"{row['improved_vs_baseline']} | {row['status']} |"
        )
    args_cli.report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"IMPLICIT_POSITION_DRIVE_ACTIVE = {implicit_drive_active}")
    print(f"IMPLICIT_DRIVE_CONCLUSION = {conclusion_code}")
    print(f"[INFO] wrote {args_cli.report}")
    print(f"[INFO] wrote {args_cli.log_csv}")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
