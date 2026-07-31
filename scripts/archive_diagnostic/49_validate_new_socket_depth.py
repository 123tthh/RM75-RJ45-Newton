#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/5.1.0/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/5.1.0/physics/simulation_fundamentals.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Validate that the 11 mm socket scene has intact entrance geometry and backstop depth."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--steps", type=int, default=30)
parser.add_argument("--mode", choices=("held_z", "privileged_corners"), default="held_z")
parser.add_argument("--target_depth_m", type=float, default=0.0095)
parser.add_argument("--depth_increment_m", type=float, default=0.0002)
parser.add_argument("--center_tolerance_m", type=float, default=0.0003)
parser.add_argument("--step_delay", type=float, default=0.0)
parser.add_argument("--log_csv", type=Path, default=Path("logs/11mm_socket_depth_validation.csv"))
parser.add_argument("--report", type=Path, default=Path("logs/STAGE_1_PHASE_A_11MM_SOCKET_integration_report.md"))
parser.add_argument("--gui", action="store_true")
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
from rj45_newton.tasks.rj45_insert.constants import (
    CAVITY_DEPTH_TOTAL_M,
    CAVITY_DEPTH_USABLE_M,
    PRE_INSERT_POSE_RAD,
    PLUG_TARGET_QUAT_W,
)
from rj45_newton.utils.quaternion import quat_to_rotvec_wxyz


def _finite_obs(obs: dict[str, torch.Tensor]) -> bool:
    return all(torch.isfinite(value).all().item() for value in obs.values())


def _metric(env, key: str) -> float:
    terms = getattr(env.unwrapped, "_last_reward_terms", {})
    value = terms.get(key)
    if value is None:
        return float("nan")
    return float(value.reshape(-1)[0].detach().cpu().item())


def _write_pre_insert_pose(env_unwrapped) -> None:
    q_arm = torch.tensor(
        PRE_INSERT_POSE_RAD,
        device=env_unwrapped.device,
        dtype=env_unwrapped.robot.data.joint_pos.torch.dtype,
    ).view(1, -1)
    env_unwrapped.robot.write_joint_state_to_sim_index(
        position=q_arm,
        velocity=torch.zeros_like(q_arm),
        joint_ids=env_unwrapped._arm_joint_ids,
    )
    env_unwrapped.scene.write_data_to_sim()
    env_unwrapped.sim.forward()
    env_unwrapped.scene.update(0.0)


def _privileged_corner_action(env_unwrapped, target_depth_m: float) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Use live cavity corners to center the plug before making a bounded axial advance."""
    plug_pos, plug_quat = env_unwrapped._plug_pose_w()
    corners_w = env_unwrapped._cavity_corners_w
    center_w = corners_w.mean(dim=1)
    basis_w = env_unwrapped._cavity_basis_w
    axis_w = env_unwrapped._cavity_axis_w
    rel_to_center = plug_pos - center_w
    components = torch.sum(rel_to_center.unsqueeze(1) * basis_w, dim=-1)
    lateral = components[:, 0:2]
    lateral_error = torch.linalg.norm(lateral, dim=-1)
    half_extents = torch.amax(
        torch.abs(torch.sum((corners_w - center_w.unsqueeze(1)).unsqueeze(2) * basis_w.unsqueeze(1), dim=-1))[:, :, 0:2],
        dim=1,
    )
    current_depth = torch.sum(rel_to_center * axis_w, dim=-1)
    centered = lateral_error <= float(args_cli.center_tolerance_m)
    next_depth = torch.minimum(
        current_depth + float(args_cli.depth_increment_m),
        torch.full_like(current_depth, float(target_depth_m)),
    )
    commanded_depth = torch.where(centered, next_depth, current_depth)
    target_pos = center_w + commanded_depth.unsqueeze(-1) * axis_w
    action = torch.zeros((env_unwrapped.num_envs, env_unwrapped.cfg.action_space), device=env_unwrapped.device)
    action[:, 0:3] = torch.clamp(
        (target_pos - plug_pos) / float(env_unwrapped.cfg.action_position_scale),
        -1.0,
        1.0,
    )
    target_quat = torch.tensor(PLUG_TARGET_QUAT_W, device=env_unwrapped.device, dtype=plug_pos.dtype).view(1, 4)
    action[:, 3:6] = torch.clamp(
        quat_to_rotvec_wxyz(plug_quat, target_quat.expand(env_unwrapped.num_envs, -1))
        / float(env_unwrapped.cfg.action_rotation_scale),
        -1.0,
        1.0,
    )
    return action, {
        "center_w": center_w,
        "lateral": lateral,
        "lateral_error": lateral_error,
        "half_extents": half_extents,
        "current_depth": current_depth,
        "commanded_depth": commanded_depth,
        "centered": centered,
    }


def main() -> None:
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    env_cfg.reward_diagnostics_enabled = True
    env = gym.make(args_cli.task, cfg=env_cfg)
    obs, _ = env.reset(seed=42)
    if not _finite_obs(obs):
        raise RuntimeError("Non-finite observation after reset")

    u = env.unwrapped
    _write_pre_insert_pose(u)
    half_extents = u._cavity_half_extents[0].detach().cpu()
    entrance_width_mm = float(2.0 * half_extents[0] * 1000.0)
    entrance_height_mm = float(2.0 * half_extents[1] * 1000.0)

    rows: list[dict[str, float | int | str | bool]] = []
    held_z_action = torch.tensor([[0.0, 0.0, -1.0, 0.0, 0.0, 0.0]], device=u.device, dtype=torch.float32)
    corner_center_w = u._cavity_corners_w[0].mean(dim=0).detach().cpu().tolist()
    corner_positions_w = u._cavity_corners_w[0].detach().cpu().tolist()
    corner_z = u._cavity_corners_w[0, :, 2]
    corner_z_span_mm = float((torch.amax(corner_z) - torch.amin(corner_z)).detach().cpu().item() * 1000.0)
    insertion_region_horizontal = corner_z_span_mm <= 0.01
    privileged_target_delta_w = u._actor_privileged_target_delta_w(
        u._plug_pose_w()[0]
    )[0].detach().cpu().tolist()
    print(f"[11MM_VALIDATE] cavity_center_w={corner_center_w}")
    print(f"[11MM_VALIDATE] cavity_corners_w={corner_positions_w}")
    print(f"[11MM_VALIDATE] actor_privileged_target_delta_w={privileged_target_delta_w}")
    print(
        f"[11MM_VALIDATE] insertion_region={entrance_width_mm:.6f}x{entrance_height_mm:.6f}mm "
        f"corner_z_span={corner_z_span_mm:.9f}mm horizontal={insertion_region_horizontal}"
    )
    for step in range(args_cli.steps):
        if args_cli.mode == "privileged_corners":
            action, corner_state = _privileged_corner_action(u, float(args_cli.target_depth_m))
            phase = "corner_center" if not bool(corner_state["centered"][0]) else "corner_insert"
        else:
            action = held_z_action
            phase = "held_z"
            corner_state = None
        obs, reward, terminated, truncated, _ = env.step(action)
        if args_cli.step_delay > 0.0:
            time.sleep(float(args_cli.step_delay))
        if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
            raise RuntimeError(f"Non-finite rollout value at step {step}")
        live_terms = u._compute_cavity_terms(*u._plug_pose_w())
        row = {
            "step": step,
            "phase": phase,
            "depth_m": _metric(env, "success_insertion_depth"),
            "lateral_m": float(live_terms["lateral_error"][0].detach().cpu().item()),
            "lateral_x_m": float(live_terms["lateral_components"][0, 0].detach().cpu().item()),
            "lateral_y_m": float(live_terms["lateral_components"][0, 1].detach().cpu().item()),
            "center_in_corner_rectangle": bool(
                live_terms["center_in_bounds_xy"][0].detach().cpu().item()
            ),
            "in_corner_rectangle": bool(live_terms["in_bounds_xy"][0].detach().cpu().item()),
            "footprint_clearance_x_m": float(
                (live_terms["half_extents"][0, 0] - live_terms["footprint_half_extents"][0, 0])
                .detach()
                .cpu()
                .item()
            ),
            "footprint_clearance_y_m": float(
                (live_terms["half_extents"][0, 1] - live_terms["footprint_half_extents"][0, 1])
                .detach()
                .cpu()
                .item()
            ),
            "align_deg": _metric(env, "success_align_deg"),
            "force_n": _metric(env, "force_norm"),
            "r_depth": _metric(env, "r_depth"),
            "success": bool(_metric(env, "success")),
            "terminated": bool(terminated.reshape(-1)[0].detach().cpu().item()),
            "truncated": bool(truncated.reshape(-1)[0].detach().cpu().item()),
        }
        rows.append(row)
        print(
            f"[11MM_VALIDATE] step={step:03d} depth={row['depth_m'] * 1000.0:.3f}mm "
            f"phase={phase} lat=({row['lateral_x_m'] * 1000.0:.3f},{row['lateral_y_m'] * 1000.0:.3f})mm "
            f"inside={row['in_corner_rectangle']} force={row['force_n']:.3f}N "
            f"r_depth={row['r_depth']:.3f} success={row['success']}"
        )
        if row["terminated"] or row["truncated"]:
            break

    args_cli.log_csv.parent.mkdir(parents=True, exist_ok=True)
    with args_cli.log_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    max_depth_m = max(float(row["depth_m"]) for row in rows)
    max_force_n = max(float(row["force_n"]) for row in rows)
    final_depth_m = float(rows[-1]["depth_m"])
    max_depth_row = max(rows, key=lambda row: float(row["depth_m"]))
    force_at_max_depth_n = float(max_depth_row["force_n"])
    backstop_depth_reached = max_depth_m >= (CAVITY_DEPTH_USABLE_M - 0.001)
    backstop_ok = (
        backstop_depth_reached
        and max_depth_m <= (CAVITY_DEPTH_TOTAL_M - 0.001)
        and force_at_max_depth_n > 0.1
    )
    success_seen = any(bool(row["success"]) for row in rows)
    target_reached = max_depth_m >= float(args_cli.target_depth_m) - 0.00075
    target_row = max(rows, key=lambda row: float(row["depth_m"]))
    premature_contact = any(
        float(row["force_n"]) > 1.0 and float(row["depth_m"]) < 0.008 for row in rows
    )
    if args_cli.mode == "privileged_corners":
        verdict = "PASS" if (
            entrance_width_mm > 14.5
            and entrance_height_mm > 13.0
            and insertion_region_horizontal
            and target_reached
            and bool(target_row["in_corner_rectangle"])
            and not premature_contact
        ) else "FAIL"
    else:
        verdict = "PASS" if (
            entrance_width_mm > 14.5
            and entrance_height_mm > 13.0
            and insertion_region_horizontal
            and backstop_ok
        ) else "FAIL"

    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    args_cli.report.write_text(
        "\n".join(
            [
                "# 11mm socket integration validation",
                "",
                f"- task: `{args_cli.task}`",
                f"- mode: `{args_cli.mode}`",
                f"- fixture_scene_usd: `{env_cfg.fixture_scene_usd}`",
                f"- cavity_center_w_m: `{corner_center_w}`",
                f"- cavity_corners_w_m: `{corner_positions_w}`",
                f"- actor_privileged_target_delta_w_normalized: `{privileged_target_delta_w}`",
                f"- CAVITY_DEPTH_USABLE_M: `{CAVITY_DEPTH_USABLE_M:.9f}`",
                f"- CAVITY_DEPTH_TOTAL_M: `{CAVITY_DEPTH_TOTAL_M:.9f}`",
                f"- entrance_width_mm: `{entrance_width_mm:.6f}`",
                f"- entrance_height_mm: `{entrance_height_mm:.6f}`",
                f"- corner_z_span_mm: `{corner_z_span_mm:.9f}`",
                f"- insertion_region_horizontal: `{insertion_region_horizontal}`",
                f"- max_depth_mm: `{max_depth_m * 1000.0:.6f}`",
                f"- final_depth_mm: `{final_depth_m * 1000.0:.6f}`",
                f"- max_force_n: `{max_force_n:.6f}`",
                f"- force_at_max_depth_n: `{force_at_max_depth_n:.6f}`",
                f"- backstop_depth_reached_ge_10mm: `{backstop_depth_reached}`",
                f"- target_depth_m: `{args_cli.target_depth_m:.6f}`",
                f"- target_reached: `{target_reached}`",
                f"- target_in_corner_rectangle: `{target_row['in_corner_rectangle']}`",
                f"- premature_contact_before_8mm: `{premature_contact}`",
                f"- success_seen: `{success_seen}`",
                f"- backstop_ok: `{backstop_ok}`",
                f"- verdict: `{verdict}`",
                f"- csv: `{args_cli.log_csv}`",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"[11MM_VALIDATE] verdict={verdict} max_depth_mm={max_depth_m * 1000.0:.3f} max_force_n={max_force_n:.3f}")
    print(f"[11MM_VALIDATE] report={args_cli.report}")
    env.close()
    simulation_app.close()
    if verdict != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
