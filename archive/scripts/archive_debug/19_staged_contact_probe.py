#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_tips.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/new_physics_engine.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab/envs/direct_rl_env.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab/sensors/contact_sensor/contact_sensor_cfg.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab/sim/spawners/shapes/shapes_cfg.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab/sim/spawners/spawner_cfg.md
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/physics/newton_manager.py
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Privileged staged approach/insert probe for validating contact force and wrench observations."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--parallel-exploration-radius-m", type=float, default=0.0002)
parser.add_argument(
    "--replicate-physics",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="Override Isaac Lab physics replication for this run; multi-env Newton actuators use false.",
)
parser.add_argument("--approach_steps", type=int, default=420)
parser.add_argument("--align_steps", type=int, default=0)
parser.add_argument("--insert_steps", type=int, default=720)
parser.add_argument("--mode", choices=("root", "action", "privileged_action", "joint_visible"), default="root")
parser.add_argument("--direct_depth_m", type=float, default=0.04)
parser.add_argument("--preinsert_gap_m", type=float, default=0.03)
parser.add_argument("--preinsert-settle-max-steps", type=int, default=2000)
parser.add_argument("--preinsert-lateral-tolerance-m", type=float, default=0.0005)
parser.add_argument("--preinsert-align-tolerance-deg", type=float, default=0.5)
parser.add_argument("--preinsert-stable-steps", type=int, default=10)
parser.add_argument("--descent-lateral-gate-m", type=float, default=0.0015)
parser.add_argument("--descent-align-gate-deg", type=float, default=0.75)
parser.add_argument("--far-descent-lateral-gate-m", type=float, default=0.010)
parser.add_argument("--far-descent-align-gate-deg", type=float, default=3.0)
parser.add_argument("--tighten-gate-distance-m", type=float, default=0.020)
parser.add_argument(
    "--monotonic-exploration",
    action="store_true",
    help="Advance depth every active step and skip centering holds; target depth never retreats.",
)
parser.add_argument("--contact_hold_steps", type=int, default=120)
parser.add_argument("--continue-until-socket-middle", action="store_true")
parser.add_argument("--max-no-contact-search-steps", type=int, default=5000)
parser.add_argument("--warmup_hold_steps", type=int, default=0)
parser.add_argument(
    "--initial-pose",
    choices=("default", "realman_end"),
    default="default",
    help="Runtime-only reset pose override; the task configuration source is not modified.",
)
parser.add_argument("--joint_motion_steps", type=int, default=240)
parser.add_argument("--joint_motion_deg", type=float, nargs=3, default=(8.0, -6.0, 8.0))
parser.add_argument("--proxy_size_xyz", type=float, nargs=3, default=(0.060, 0.060, 0.080))
parser.add_argument("--proxy_offset_xyz", type=float, nargs=3, default=(0.0, 0.0, -0.040))
parser.add_argument(
    "--use-contact-proxy",
    action="store_true",
    help="Use the legacy box contact proxy instead of validating the socket asset collider alone.",
)
parser.add_argument("--xy_gain", type=float, default=1.0)
parser.add_argument("--rot_gain", type=float, default=1.0)
parser.add_argument("--max_action_xyz", type=float, default=1.0)
parser.add_argument("--max_action_xy", type=float, default=None)
parser.add_argument("--max_action_z", type=float, default=None)
parser.add_argument("--max_action_rot", type=float, default=1.0)
parser.add_argument("--target-offset-world-xy-m", type=float, nargs=2, default=(0.0, 0.0))
parser.add_argument("--joint_target_lead_scale", type=float, default=None)
parser.add_argument("--task_kp_pos", type=float, default=None)
parser.add_argument("--ik_max_pos_step", type=float, default=None)
parser.add_argument("--kp_scale", type=float, default=1.0)
parser.add_argument("--kd_scale", type=float, default=1.0)
parser.add_argument(
    "--control_probe",
    choices=("gravity", "gravity_d", "gravity_d_reverse", "gravity_p", "gravity_pd", "gravity_pd_reverse_d"),
    default="gravity_pd",
)
parser.add_argument("--insert_action_z", type=float, default=-1.0)
parser.add_argument("--contact_threshold_n", type=float, default=1.0e-3)
parser.add_argument("--force_limit_n", type=float, default=None)
parser.add_argument(
    "--control-decimation",
    type=int,
    default=None,
    help="Temporary physics steps per control step; does not modify the task config source.",
)
parser.add_argument("--failure-map", type=Path, default=Path("logs/insertion_failure_map.json"))
parser.add_argument("--failure-avoid-radius-m", type=float, default=0.0005)
parser.add_argument("--failure-depth-radius-m", type=float, default=0.0005)
parser.add_argument("--failure-repulsion-m", type=float, default=0.0005)
parser.add_argument("--failure-marker-radius-m", type=float, default=0.0005)
parser.add_argument(
    "--failure-avoidance",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Avoid and visualize previously recorded socket-relative contact failures.",
)
parser.add_argument(
    "--record-contact-failures",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Persist premature contact positions for subsequent probes.",
)
parser.add_argument("--report", type=Path, default=Path("logs/staged_contact_probe_report.md"))
parser.add_argument("--csv", type=Path, default=Path("logs/staged_contact_probe_log.csv"))
parser.add_argument("--gui", action="store_true", help="Open the local Isaac Lab Kit GUI via '--viz kit'.")
parser.add_argument("--camera", choices=("robot", "contact", "overview"), default="robot")
parser.add_argument("--step_delay", type=float, default=0.0, help="Wall-clock delay after each visible env step.")
parser.add_argument(
    "--gui-start-hold-seconds",
    type=float,
    default=0.0,
    help="Keep the initialized GUI pose visible for this duration before stepping physics.",
)
parser.add_argument("--progress-every", type=int, default=0, help="Print env-0 pose progress every N steps.")
parser.add_argument("--keep_open", action="store_true", help="Keep the Kit GUI open after the probe stops.")
parser.add_argument("--disable-cubric", action="store_true", help="Use Fabric hierarchy CPU transform propagation.")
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
from pxr import Gf, Usd, UsdGeom

import rj45_newton.tasks.rj45_insert  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from rj45_newton.tasks.rj45_insert.constants import (
    ARM_JOINT_NAMES,
    INSERTION_AXIS_W,
    PLUG_TARGET_QUAT_W,
    REALMAN_REFERENCE_END_RAD,
)
from rj45_newton.utils.quaternion import quat_to_rotvec_wxyz


ACTOR_WRENCH_SLICE = slice(15, 21)
CRITIC_CONTACT_FORCE_INDEX = 56
_live_csv_stream = None
_live_csv_writer: csv.DictWriter | None = None


def _open_live_csv() -> None:
    global _live_csv_stream, _live_csv_writer
    args_cli.csv.parent.mkdir(parents=True, exist_ok=True)
    _live_csv_stream = args_cli.csv.open("w", newline="", encoding="utf-8", buffering=1)
    _live_csv_writer = None


def _write_live_rows(rows: list[dict[str, float | int | str | bool]]) -> None:
    global _live_csv_writer
    if not rows or _live_csv_stream is None:
        return
    if _live_csv_writer is None:
        _live_csv_writer = csv.DictWriter(_live_csv_stream, fieldnames=list(rows[0].keys()))
        _live_csv_writer.writeheader()
    _live_csv_writer.writerows(rows)
    _live_csv_stream.flush()


def _close_live_csv() -> None:
    global _live_csv_stream, _live_csv_writer
    if _live_csv_stream is not None:
        _live_csv_stream.close()
    _live_csv_stream = None
    _live_csv_writer = None


def _load_failure_records(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("failures", [])
    if not isinstance(records, list):
        raise RuntimeError(f"Invalid failure map at {path}: 'failures' must be a list")
    required = ("socket_dx_m", "socket_dy_m", "depth_m")
    return [record for record in records if isinstance(record, dict) and all(key in record for key in required)]


def _write_failure_records(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "coordinate_frame": "socket-relative world XY plus insertion depth; depth > 0 is inside socket",
        "failures": records,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _failure_marker_position(socket_pos: torch.Tensor, record: dict[str, object]) -> tuple[float, float, float]:
    return (
        float(socket_pos[0]) + float(record["socket_dx_m"]),
        float(socket_pos[1]) + float(record["socket_dy_m"]),
        float(socket_pos[2]) - float(record["depth_m"]),
    )


def _author_failure_markers(env_unwrapped, records: list[dict[str, object]], start_index: int = 0) -> None:
    if not args_cli.gui or not records:
        return
    stage = env_unwrapped.scene.stage
    for env_id in range(env_unwrapped.num_envs):
        socket_pos = env_unwrapped._socket_pos_w[env_id].detach().cpu()
        root_path = f"/World/envs/env_{env_id}/InsertionFailureMarkers"
        root = UsdGeom.Xform.Define(stage, root_path)
        root.GetPrim().SetDisplayName("Insertion failure regions (red)")
        for offset, record in enumerate(records):
            index = start_index + offset
            marker = UsdGeom.Sphere.Define(stage, f"{root_path}/failure_{index:03d}")
            marker.CreateRadiusAttr(float(args_cli.failure_marker_radius_m))
            marker.CreateDisplayColorAttr([Gf.Vec3f(0.95, 0.02, 0.02)])
            marker.CreateDisplayOpacityAttr([0.85])
            marker.CreatePurposeAttr(UsdGeom.Tokens.guide)
            position = _failure_marker_position(socket_pos, record)
            UsdGeom.Xformable(marker.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*position))
            marker.GetPrim().SetDisplayName(f"Failed contact {index}: avoid")
    print(
        f"[INFO] Authored {len(records)} red failure marker(s) in each of "
        f"{env_unwrapped.num_envs} envs from {args_cli.failure_map}."
    )


def _record_contact_failure(
    records: list[dict[str, object]],
    row: dict[str, float | int | str | bool],
) -> bool:
    dx = float(row["plug_x"]) - float(row["socket_x"])
    dy = float(row["plug_y"]) - float(row["socket_y"])
    depth = float(row["depth"])
    duplicate_radius = 0.25 * float(args_cli.failure_avoid_radius_m)
    for record in records:
        xy_distance = math.hypot(dx - float(record["socket_dx_m"]), dy - float(record["socket_dy_m"]))
        depth_distance = abs(depth - float(record["depth_m"]))
        if xy_distance <= duplicate_radius and depth_distance <= 0.5 * float(args_cli.failure_depth_radius_m):
            record["last_seen_utc"] = datetime.now(timezone.utc).isoformat()
            record["hits"] = int(record.get("hits", 1)) + 1
            record["max_force_n"] = max(float(record.get("max_force_n", 0.0)), float(row["force_norm"]))
            _write_failure_records(args_cli.failure_map, records)
            return False
    now = datetime.now(timezone.utc).isoformat()
    records.append(
        {
            "socket_dx_m": dx,
            "socket_dy_m": dy,
            "depth_m": depth,
            "force_n": float(row["force_norm"]),
            "max_force_n": float(row["force_norm"]),
            "phase": str(row["phase"]),
            "reason": "premature_contact_before_socket_middle",
            "source_csv": str(args_cli.csv),
            "created_utc": now,
            "last_seen_utc": now,
            "hits": 1,
        }
    )
    _write_failure_records(args_cli.failure_map, records)
    return True


def _finite_obs(obs: dict[str, torch.Tensor]) -> bool:
    return all(torch.isfinite(value).all().item() for value in obs.values())


def _parallel_exploration_offsets(num_envs: int, radius_m: float) -> list[tuple[float, float]]:
    if num_envs == 1:
        return [(0.0, 0.0)]
    base = [(-radius_m, -radius_m), (radius_m, -radius_m), (-radius_m, radius_m), (radius_m, radius_m)]
    if num_envs <= len(base):
        return base[:num_envs]
    offsets = list(base)
    ring = 2
    while len(offsets) < num_envs:
        offsets.extend(
            [
                (-ring * radius_m, 0.0),
                (ring * radius_m, 0.0),
                (0.0, -ring * radius_m),
                (0.0, ring * radius_m),
            ]
        )
        ring += 1
    return offsets[:num_envs]


def _descent_gate_from_rows(
    rows: list[dict[str, float | int | str | bool]], device: str
) -> torch.Tensor:
    allowed = []
    for row in rows:
        far_from_mouth = float(row["depth"]) < -float(args_cli.tighten_gate_distance_m)
        lateral_gate = (
            float(args_cli.far_descent_lateral_gate_m)
            if far_from_mouth
            else float(args_cli.descent_lateral_gate_m)
        )
        align_gate = (
            float(args_cli.far_descent_align_gate_deg)
            if far_from_mouth
            else float(args_cli.descent_align_gate_deg)
        )
        allowed.append(
            float(row["lateral"]) <= lateral_gate
            and float(row["align_deg"]) <= align_gate
            and not bool(row["failure_avoidance_active"])
        )
    return torch.tensor(allowed, device=device, dtype=torch.bool)


def _maybe_delay() -> None:
    if args_cli.step_delay > 0.0:
        time.sleep(float(args_cli.step_delay))


def _make_action(env_unwrapped, phase: str, rot_target: torch.Tensor) -> torch.Tensor:
    plug_pos, plug_quat = env_unwrapped._plug_pose_w()
    socket_pos = env_unwrapped._socket_pos_w
    pos_scale = float(env_unwrapped.cfg.action_position_scale)
    rot_scale = float(env_unwrapped.cfg.action_rotation_scale)
    action = torch.zeros((env_unwrapped.num_envs, env_unwrapped.cfg.action_space), device=env_unwrapped.device)

    rel_socket = socket_pos - plug_pos
    if phase == "approach":
        action[:, 0] = torch.clamp(args_cli.xy_gain * rel_socket[:, 0] / pos_scale, -1.0, 1.0)
        action[:, 1] = torch.clamp(args_cli.xy_gain * rel_socket[:, 1] / pos_scale, -1.0, 1.0)
        action[:, 2] = 0.0
    elif phase == "insert":
        action[:, 0] = torch.clamp(args_cli.xy_gain * rel_socket[:, 0] / pos_scale, -1.0, 1.0)
        action[:, 1] = torch.clamp(args_cli.xy_gain * rel_socket[:, 1] / pos_scale, -1.0, 1.0)
        action[:, 2] = float(args_cli.insert_action_z)
    else:
        raise RuntimeError(f"Unknown phase: {phase}")

    rot_err = quat_to_rotvec_wxyz(plug_quat, rot_target.expand(env_unwrapped.num_envs, -1))
    action[:, 3:6] = torch.clamp(args_cli.rot_gain * rot_err / rot_scale, -1.0, 1.0)
    return action


def _make_privileged_target_action(
    env_unwrapped, target_depth: float | torch.Tensor, rot_target: torch.Tensor
) -> torch.Tensor:
    plug_pos, plug_quat = env_unwrapped._plug_pose_w()
    socket_pos = env_unwrapped._socket_pos_w
    pos_scale = float(env_unwrapped.cfg.action_position_scale)
    rot_scale = float(env_unwrapped.cfg.action_rotation_scale)
    insertion_axis = torch.tensor(INSERTION_AXIS_W, device=env_unwrapped.device, dtype=plug_pos.dtype).view(1, 3)
    current_depth = ((plug_pos - socket_pos) * insertion_axis).sum(dim=-1)
    target_depth_tensor = torch.as_tensor(target_depth, device=plug_pos.device, dtype=plug_pos.dtype).flatten()
    if target_depth_tensor.numel() == 1:
        target_depth_tensor = target_depth_tensor.expand(env_unwrapped.num_envs)
    if target_depth_tensor.numel() != env_unwrapped.num_envs:
        raise ValueError("target_depth must be scalar or have one value per environment")
    target_pos = socket_pos + target_depth_tensor.view(-1, 1) * insertion_axis
    target_pos[:, 0] += float(args_cli.target_offset_world_xy_m[0])
    target_pos[:, 1] += float(args_cli.target_offset_world_xy_m[1])
    target_pos[:, 0:2] += env_unwrapped._probe_target_offsets_xy
    avoidance_xy = torch.zeros_like(target_pos[:, 0:2])
    nearest_failure_distance = torch.full(
        (env_unwrapped.num_envs,), math.inf, device=plug_pos.device, dtype=plug_pos.dtype
    )
    avoidance_active = torch.zeros(env_unwrapped.num_envs, device=plug_pos.device, dtype=torch.bool)
    if args_cli.failure_avoidance:
        relative_xy = plug_pos[:, 0:2] - socket_pos[:, 0:2]
        for record in getattr(env_unwrapped, "_probe_failure_records", []):
            failed_xy = torch.tensor(
                [float(record["socket_dx_m"]), float(record["socket_dy_m"])],
                device=plug_pos.device,
                dtype=plug_pos.dtype,
            ).view(1, 2)
            delta_xy = relative_xy - failed_xy
            distance_xy = torch.linalg.norm(delta_xy, dim=-1)
            depth_distance = torch.abs(current_depth - float(record["depth_m"]))
            nearest_failure_distance = torch.minimum(nearest_failure_distance, distance_xy)
            in_zone = (
                distance_xy < float(args_cli.failure_avoid_radius_m)
            ) & (depth_distance < float(args_cli.failure_depth_radius_m))
            if not torch.any(in_zone):
                continue
            avoidance_active |= in_zone
            fallback = -failed_xy
            fallback /= torch.linalg.norm(fallback, dim=-1, keepdim=True).clamp_min(1.0e-9)
            direction = torch.where(
                (distance_xy > 1.0e-6).view(-1, 1),
                delta_xy / distance_xy.view(-1, 1).clamp_min(1.0e-9),
                fallback,
            )
            strength = (1.0 - distance_xy / float(args_cli.failure_avoid_radius_m)).clamp(0.0, 1.0)
            avoidance_xy += (
                direction
                * strength.view(-1, 1)
                * in_zone.view(-1, 1)
                * float(args_cli.failure_repulsion_m)
            )
        avoidance_norm = torch.linalg.norm(avoidance_xy, dim=-1, keepdim=True)
        avoidance_xy *= torch.clamp(
            float(args_cli.failure_repulsion_m) / avoidance_norm.clamp_min(1.0e-9),
            max=1.0,
        )
        target_pos[:, 0:2] += avoidance_xy
        target_pos[:, 2] = torch.where(avoidance_active, plug_pos[:, 2], target_pos[:, 2])
    env_unwrapped._probe_failure_avoidance_active = avoidance_active
    env_unwrapped._probe_nearest_failure_distance_m = nearest_failure_distance
    dpos = target_pos - plug_pos
    action = torch.zeros((env_unwrapped.num_envs, env_unwrapped.cfg.action_space), device=env_unwrapped.device)
    scaled_dpos = args_cli.xy_gain * dpos / pos_scale
    xy_limit = float(args_cli.max_action_xy if args_cli.max_action_xy is not None else args_cli.max_action_xyz)
    z_limit = float(args_cli.max_action_z if args_cli.max_action_z is not None else args_cli.max_action_xyz)
    action[:, 0:2] = torch.clamp(scaled_dpos[:, 0:2], -xy_limit, xy_limit)
    action[:, 2] = torch.clamp(scaled_dpos[:, 2], -z_limit, z_limit)
    rot_err = quat_to_rotvec_wxyz(plug_quat, rot_target.expand(env_unwrapped.num_envs, -1))
    action[:, 3:6] = torch.clamp(
        args_cli.rot_gain * rot_err / rot_scale,
        -float(args_cli.max_action_rot),
        float(args_cli.max_action_rot),
    )
    return action


def _row(
    env_unwrapped,
    obs: dict[str, torch.Tensor],
    reward: torch.Tensor,
    step: int,
    phase: str,
    env_id: int = 0,
) -> dict[str, float | int | str | bool]:
    terms = getattr(env_unwrapped, "_last_reward_terms", {})
    plug_pos, _plug_quat = env_unwrapped._plug_pose_w()
    socket_pos = env_unwrapped._socket_pos_w
    actor_wrench_norm = torch.linalg.norm(obs["policy"][:, ACTOR_WRENCH_SLICE], dim=-1)
    critic_force = obs["critic"][:, CRITIC_CONTACT_FORCE_INDEX]
    q = env_unwrapped.robot.data.joint_pos.torch[:, env_unwrapped._arm_joint_ids]
    q_target = env_unwrapped._last_q_target
    avoidance = getattr(env_unwrapped, "_probe_failure_avoidance_active", False)
    nearest_failure = getattr(env_unwrapped, "_probe_nearest_failure_distance_m", float("inf"))
    avoidance_value = bool(avoidance[env_id]) if isinstance(avoidance, torch.Tensor) else bool(avoidance)
    nearest_value = float(nearest_failure[env_id]) if isinstance(nearest_failure, torch.Tensor) else float(nearest_failure)
    return {
        "env_id": env_id,
        "step": step,
        "phase": phase,
        "plug_x": float(plug_pos[env_id, 0]),
        "plug_y": float(plug_pos[env_id, 1]),
        "plug_z": float(plug_pos[env_id, 2]),
        "socket_x": float(socket_pos[env_id, 0]),
        "socket_y": float(socket_pos[env_id, 1]),
        "socket_z": float(socket_pos[env_id, 2]),
        "depth": float(terms["insertion_depth"][env_id]) if terms else float("nan"),
        "lateral": float(terms["lateral_error"][env_id]) if terms else float("nan"),
        "align_deg": float(terms["align_deg"][env_id]) if terms else float("nan"),
        "force_norm": float(env_unwrapped._contact_force_norm[env_id]),
        "reward_force_norm": float(terms["force_norm"][env_id]) if terms and "force_norm" in terms else float("nan"),
        "actor_wrench_norm": float(actor_wrench_norm[env_id]),
        "critic_contact_force": float(critic_force[env_id]),
        "p_force": float(terms["p_force"][env_id]) if terms else float("nan"),
        "reward": float(reward[env_id]),
        "success": bool(env_unwrapped._last_success[env_id]),
        "hold_counter": int(env_unwrapped.success_counter[env_id]),
        "action_norm": float(torch.linalg.norm(env_unwrapped.actions[env_id])),
        "q_error_norm": float(torch.linalg.norm(env_unwrapped._last_q_error[env_id])),
        "pd_effort_norm": float(torch.linalg.norm(env_unwrapped._last_arm_pd_effort[env_id])),
        "failure_avoidance_active": avoidance_value,
        "nearest_failure_distance_m": nearest_value,
        "q2": float(q[env_id, 1]),
        "q4": float(q[env_id, 3]),
        "q6": float(q[env_id, 5]),
        "q2_target": float(q_target[env_id, 1]),
        "q4_target": float(q_target[env_id, 3]),
        "q6_target": float(q_target[env_id, 5]),
    }


def _write_root_pose(env_unwrapped, root_pose: torch.Tensor) -> None:
    env_unwrapped.robot.write_root_pose_to_sim_index(root_pose=root_pose)
    env_unwrapped.scene.write_data_to_sim()
    env_unwrapped.sim.forward()
    env_unwrapped.scene.update(0.0)


def _run_warmup_hold(env, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    u = env.unwrapped
    for step in range(int(args_cli.warmup_hold_steps)):
        obs, reward, terminated, truncated, _ = env.step(torch.zeros(env.action_space.shape, device=u.device))
        _maybe_delay()
        if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
            print(f"[WARN] Non-finite rollout value during warmup hold at step {step}; stopping warmup.")
            break
        if bool(terminated[0]) or bool(truncated[0]):
            print(f"[WARN] Warmup hold ended episode at step {step}; stopping warmup.")
            break
    return obs


def _run_root_probe(env, obs: dict[str, torch.Tensor]) -> list[dict[str, float | int | str | bool]]:
    u = env.unwrapped
    plug_pos0, _ = u._plug_pose_w()
    socket_pos = u._socket_pos_w
    root_pose0 = torch.cat((u.robot.data.root_pos_w.torch, u.robot.data.root_quat_w.torch), dim=-1).clone()
    target_plug_pos = socket_pos + torch.tensor(
        (0.0, 0.0, -float(args_cli.direct_depth_m)), device=u.device, dtype=plug_pos0.dtype
    ).view(1, 3)
    root_delta = target_plug_pos - plug_pos0
    total_steps = max(1, int(args_cli.approach_steps) + int(args_cli.insert_steps))
    rows = []
    for step in range(total_steps):
        alpha = (step + 1) / total_steps
        phase = "root_approach" if step < args_cli.approach_steps else "root_insert"
        root_pose = root_pose0.clone()
        root_pose[:, 0:3] = root_pose0[:, 0:3] + alpha * root_delta
        _write_root_pose(u, root_pose)
        obs, reward, terminated, truncated, _ = env.step(torch.zeros(env.action_space.shape, device=u.device))
        _maybe_delay()
        if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
            print(f"[WARN] Non-finite rollout value at step {step}; stopping probe and keeping partial rows.")
            break
        row = _row(u, obs, reward, step, phase)
        rows.append(row)
        _write_live_rows([row])
        if bool(terminated[0]) or bool(truncated[0]):
            break
    if rows:
        for hold_idx in range(int(args_cli.contact_hold_steps)):
            obs, reward, terminated, truncated, _ = env.step(torch.zeros(env.action_space.shape, device=u.device))
            _maybe_delay()
            if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
                print(f"[WARN] Non-finite rollout value at contact hold step {hold_idx}; stopping probe.")
                break
            row = _row(u, obs, reward, total_steps + hold_idx, "root_contact_hold")
            rows.append(row)
            _write_live_rows([row])
            if bool(terminated[0]) or bool(truncated[0]):
                break
    return rows


def _run_action_probe(env) -> list[dict[str, float | int | str | bool]]:
    u = env.unwrapped
    rot_target = torch.tensor([PLUG_TARGET_QUAT_W], device=u.device, dtype=torch.float32)
    total_steps = int(args_cli.approach_steps) + int(args_cli.insert_steps) + int(args_cli.contact_hold_steps)
    rows = []
    for step in range(total_steps):
        phase = "approach" if step < args_cli.approach_steps else "insert"
        action = _make_action(u, phase, rot_target)
        obs, reward, terminated, truncated, _ = env.step(action)
        _maybe_delay()
        if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
            print(f"[WARN] Non-finite rollout value at step {step}; stopping probe and keeping partial rows.")
            break
        row = _row(u, obs, reward, step, phase)
        rows.append(row)
        _write_live_rows([row])
        if bool(terminated[0]) or bool(truncated[0]):
            break
    return rows


def _run_privileged_action_probe(env) -> list[dict[str, float | int | str | bool]]:
    u = env.unwrapped
    rot_target = torch.tensor([PLUG_TARGET_QUAT_W], device=u.device, dtype=torch.float32)
    plug_pos0, _ = u._plug_pose_w()
    insertion_axis = torch.tensor(INSERTION_AXIS_W, device=u.device, dtype=plug_pos0.dtype).view(1, 3)
    initial_depth = ((plug_pos0 - u._socket_pos_w) * insertion_axis).sum(dim=-1)
    align_steps = int(args_cli.align_steps)
    approach_steps = int(args_cli.approach_steps)
    insert_steps = int(args_cli.insert_steps)
    rows: list[dict[str, float | int | str | bool]] = []
    step = 0
    finished = torch.zeros(u.num_envs, device=u.device, dtype=torch.bool)
    contact_found = torch.zeros_like(finished)
    last_rows: list[dict[str, float | int | str | bool]] = []

    def advance(phase: str, target_depth: float | torch.Tensor, active: torch.Tensor | None = None) -> bool:
        nonlocal step, finished, contact_found, last_rows
        action = _make_privileged_target_action(u, target_depth, rot_target)
        if active is None:
            active = ~finished
        action[~active] = 0.0
        obs, reward, terminated, truncated, _ = env.step(action)
        _maybe_delay()
        if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
            print(f"[WARN] Non-finite rollout value at step {step}; stopping probe and keeping partial rows.")
            return True
        last_rows = [_row(u, obs, reward, step, phase, env_id) for env_id in range(u.num_envs)]
        rows.extend(last_rows)
        _write_live_rows(last_rows)
        if int(args_cli.progress_every) > 0 and step % int(args_cli.progress_every) == 0:
            progress = last_rows[0]
            print(
                f"[PROGRESS] step={step} phase={phase} depth={float(progress['depth']):+.6f}m "
                f"lateral={float(progress['lateral']):.6f}m align={float(progress['align_deg']):.3f}deg "
                f"force={float(progress['force_norm']):.3f}N",
                flush=True,
            )
        new_contact = torch.tensor(
            [float(row["force_norm"]) > float(args_cli.contact_threshold_n) for row in last_rows],
            device=u.device,
            dtype=torch.bool,
        )
        contact_found |= new_contact
        finished |= new_contact | terminated.to(dtype=torch.bool) | truncated.to(dtype=torch.bool)
        step += 1
        return False

    stop_all = False
    for _ in range(align_steps):
        stop_all = advance("privileged_align", initial_depth)
        if stop_all or torch.all(finished):
            break

    approach_progress = torch.zeros(u.num_envs, device=u.device, dtype=torch.long)
    if not stop_all and not torch.all(finished):
        max_approach_attempts = approach_steps + max(0, int(args_cli.preinsert_settle_max_steps))
        for _ in range(max_approach_attempts):
            if args_cli.monotonic_exploration:
                descent_allowed = torch.ones_like(finished)
            elif last_rows:
                descent_allowed = _descent_gate_from_rows(last_rows, u.device)
            else:
                descent_allowed = torch.ones_like(finished)
            active = (~finished) & (approach_progress < approach_steps)
            approach_progress += (descent_allowed & active).to(dtype=torch.long)
            alpha = approach_progress.to(dtype=plug_pos0.dtype) / max(1, approach_steps)
            target_depth = (1.0 - alpha) * initial_depth + alpha * -float(args_cli.preinsert_gap_m)
            stop_all = advance("privileged_approach", target_depth, active)
            if stop_all or torch.all(finished | (approach_progress >= approach_steps)):
                break
        approach_failed = (~finished) & (approach_progress < approach_steps)
        if torch.any(approach_failed):
            failed_ids = approach_failed.nonzero(as_tuple=False).flatten().detach().cpu().tolist()
            print(f"[WARN] Gated approach did not reach pre-insert depth in envs {failed_ids}.")
            finished |= approach_failed

    preinsert_stable_count = torch.zeros(u.num_envs, device=u.device, dtype=torch.long)
    preinsert_centered = torch.zeros_like(finished)
    if args_cli.monotonic_exploration:
        preinsert_centered = ~finished
    elif not stop_all and not torch.all(finished):
        for _ in range(max(0, int(args_cli.preinsert_settle_max_steps))):
            if last_rows:
                centered_now = torch.tensor(
                    [
                        float(row["lateral"]) <= float(args_cli.preinsert_lateral_tolerance_m)
                        and float(row["align_deg"]) <= float(args_cli.preinsert_align_tolerance_deg)
                        for row in last_rows
                    ],
                    device=u.device,
                    dtype=torch.bool,
                )
                active = ~finished & ~preinsert_centered
                preinsert_stable_count = torch.where(
                    centered_now & active,
                    preinsert_stable_count + 1,
                    torch.where(active, torch.zeros_like(preinsert_stable_count), preinsert_stable_count),
                )
                preinsert_centered |= preinsert_stable_count >= int(args_cli.preinsert_stable_steps)
            active = ~finished & ~preinsert_centered
            if not torch.any(active):
                break
            stop_all = advance("privileged_preinsert_center", -float(args_cli.preinsert_gap_m), active)
            if stop_all:
                break
        center_failed = ~finished & ~preinsert_centered
        if torch.any(center_failed):
            failed_ids = center_failed.nonzero(as_tuple=False).flatten().detach().cpu().tolist()
            print(f"[WARN] Pre-insert centering did not converge in envs {failed_ids}.")
            finished |= center_failed
    u._probe_preinsert_centered = preinsert_centered.detach().clone()

    insert_progress = torch.zeros(u.num_envs, device=u.device, dtype=torch.long)
    if not stop_all and not torch.all(finished):
        max_insert_attempts = insert_steps + max(0, int(args_cli.preinsert_settle_max_steps))
        for _ in range(max_insert_attempts):
            if args_cli.monotonic_exploration:
                descent_allowed = torch.ones_like(finished)
            else:
                descent_allowed = _descent_gate_from_rows(last_rows, u.device)
            active = ~finished & (insert_progress < insert_steps)
            insert_progress += (descent_allowed & active).to(dtype=torch.long)
            alpha = insert_progress.to(dtype=plug_pos0.dtype) / max(1, insert_steps)
            target_depth = (1.0 - alpha) * -float(args_cli.preinsert_gap_m) + alpha * float(args_cli.direct_depth_m)
            stop_all = advance("privileged_insert", target_depth, active)
            if stop_all or torch.all(finished | (insert_progress >= insert_steps)):
                break

    socket_middle_depth = None
    reached_socket_middle = torch.zeros_like(finished)
    if args_cli.continue_until_socket_middle:
        socket_prim = u.scene.stage.GetPrimAtPath("/World/envs/env_0/socket")
        if not socket_prim.IsValid():
            raise RuntimeError("Runtime socket prim not found while resolving middle depth.")
        bounds = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        ).ComputeWorldBound(socket_prim).ComputeAlignedRange()
        socket_middle_z = 0.5 * (float(bounds.GetMin()[2]) + float(bounds.GetMax()[2]))
        socket_middle_depth = float(u._socket_pos_w[0, 2]) - socket_middle_z
        u._probe_socket_middle_depth_m = socket_middle_depth
        print(
            f"[INFO] no-contact descent target: socket_middle_z={socket_middle_z:.9f}, "
            f"depth={socket_middle_depth:.9f} m"
        )

        for _ in range(max(0, int(args_cli.max_no_contact_search_steps))):
            if last_rows:
                current_depth = torch.tensor(
                    [float(row["depth"]) for row in last_rows], device=u.device, dtype=plug_pos0.dtype
                )
                if args_cli.monotonic_exploration:
                    descent_allowed = torch.ones_like(finished)
                else:
                    descent_allowed = _descent_gate_from_rows(last_rows, u.device)
            else:
                current_depth = initial_depth.clone()
                descent_allowed = torch.ones_like(finished)
            reached_socket_middle |= current_depth >= socket_middle_depth
            active = ~finished & ~reached_socket_middle
            if not torch.any(active):
                break
            target_depth = torch.where(
                descent_allowed,
                torch.full_like(current_depth, socket_middle_depth),
                current_depth,
            )
            stop_all = advance("privileged_no_contact_descend", target_depth, active)
            if stop_all:
                break
        u._probe_reached_socket_middle = reached_socket_middle.detach().clone()
        incomplete = ~contact_found & ~reached_socket_middle
        if torch.any(incomplete) and not stop_all:
            incomplete_ids = incomplete.nonzero(as_tuple=False).flatten().detach().cpu().tolist()
            print(f"[WARN] No-contact search exhausted in envs {incomplete_ids}.")
    elif not stop_all:
        for _ in range(int(args_cli.contact_hold_steps)):
            stop_all = advance("privileged_contact_hold", float(args_cli.direct_depth_m), ~finished)
            if stop_all or torch.all(finished):
                break
    return rows


def _run_joint_visible_probe(env) -> list[dict[str, float | int | str | bool]]:
    u = env.unwrapped
    q_center = u.robot.data.joint_pos.torch[:, u._arm_joint_ids].clone()
    amplitudes = torch.deg2rad(
        torch.tensor(args_cli.joint_motion_deg, device=u.device, dtype=q_center.dtype)
    )
    rows = []
    total_steps = max(2, int(args_cli.joint_motion_steps))
    for step in range(total_steps):
        phase_angle = 2.0 * math.pi * step / (total_steps - 1)
        q_target = q_center.clone()
        q_target[:, 1] += amplitudes[0] * math.sin(phase_angle)
        q_target[:, 3] += amplitudes[1] * math.sin(phase_angle)
        q_target[:, 5] += amplitudes[2] * math.sin(phase_angle)
        u._joint_pos_target[:] = torch.clamp(q_target, u._q_lo, u._q_hi)
        obs, reward, terminated, truncated, _ = env.step(
            torch.zeros(env.action_space.shape, device=u.device)
        )
        _maybe_delay()
        if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
            print(f"[WARN] Non-finite joint-visible value at step {step}; stopping probe.")
            break
        row = _row(u, obs, reward, step, "joint_visible")
        rows.append(row)
        _write_live_rows([row])
        if bool(terminated[0]) or bool(truncated[0]):
            break
    return rows


def main() -> None:
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    if int(args_cli.num_envs) < 1:
        raise ValueError("--num_envs must be at least 1")
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=int(args_cli.num_envs))
    if args_cli.replicate_physics is None:
        env_cfg.scene.replicate_physics = int(args_cli.num_envs) == 1
    else:
        env_cfg.scene.replicate_physics = bool(args_cli.replicate_physics)
    print(f"[INFO] Runtime replicate_physics={env_cfg.scene.replicate_physics}.")
    env_cfg.reward_diagnostics_enabled = True
    env_cfg.socket_contact_proxy_enabled = bool(args_cli.use_contact_proxy)
    env_cfg.socket_contact_proxy_size = tuple(float(value) for value in args_cli.proxy_size_xyz)
    env_cfg.socket_contact_proxy_offset = tuple(float(value) for value in args_cli.proxy_offset_xyz)
    if args_cli.joint_target_lead_scale is not None:
        env_cfg.joint_target_lead_scale = float(args_cli.joint_target_lead_scale)
    if args_cli.task_kp_pos is not None:
        env_cfg.task_kp_pos = float(args_cli.task_kp_pos)
    if args_cli.ik_max_pos_step is not None:
        env_cfg.ik_max_pos_step = float(args_cli.ik_max_pos_step)
    if args_cli.force_limit_n is not None:
        env_cfg.force_limit_n = float(args_cli.force_limit_n)
    if args_cli.initial_pose == "realman_end":
        env_cfg.robot.init_state.joint_pos = dict(zip(ARM_JOINT_NAMES, REALMAN_REFERENCE_END_RAD, strict=True))
        print("[INFO] Runtime reset pose override: RealMan reference trajectory endpoint.")
    default_decimation = int(env_cfg.decimation)
    if args_cli.control_decimation is not None:
        if int(args_cli.control_decimation) < 1:
            raise ValueError("--control-decimation must be at least 1")
        env_cfg.decimation = int(args_cli.control_decimation)
        print(
            f"[INFO] Temporary control decimation: {default_decimation} -> {env_cfg.decimation}; "
            "task config source remains unchanged."
        )
    env_step_s = float(env_cfg.sim.dt) * float(env_cfg.decimation)
    if args_cli.mode == "joint_visible":
        total_steps = int(args_cli.joint_motion_steps)
    else:
        total_steps = (
            int(args_cli.align_steps)
            + int(args_cli.approach_steps)
            + 3 * int(args_cli.preinsert_settle_max_steps)
            + int(args_cli.insert_steps)
            + (
                int(args_cli.max_no_contact_search_steps)
                if args_cli.continue_until_socket_middle
                else int(args_cli.contact_hold_steps)
            )
        )
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), total_steps * env_step_s + 1.0)
    env = gym.make(args_cli.task, cfg=env_cfg)
    if args_cli.disable_cubric:
        from isaaclab_newton.physics.newton_manager import NewtonManager

        NewtonManager._cubric = None
        NewtonManager._cubric_adapter = None
        NewtonManager._cubric_bound_fabric_id = None
        print("[INFO] Cubric disabled; using Fabric hierarchy CPU transform propagation.")
    obs, _ = env.reset(seed=42)
    failure_records = _load_failure_records(args_cli.failure_map)
    failure_records_loaded = len(failure_records)
    env.unwrapped._probe_failure_records = failure_records
    exploration_offsets = _parallel_exploration_offsets(
        env.unwrapped.num_envs, float(args_cli.parallel_exploration_radius_m)
    )
    env.unwrapped._probe_target_offsets_xy = torch.tensor(
        exploration_offsets, device=env.unwrapped.device, dtype=torch.float32
    )
    env.unwrapped._probe_failure_avoidance_active = torch.zeros(
        env.unwrapped.num_envs, device=env.unwrapped.device, dtype=torch.bool
    )
    env.unwrapped._probe_nearest_failure_distance_m = torch.full(
        (env.unwrapped.num_envs,), math.inf, device=env.unwrapped.device
    )
    print(f"[INFO] Parallel exploration offsets (m): {exploration_offsets}")
    _author_failure_markers(env.unwrapped, failure_records)
    if args_cli.gui:
        if args_cli.camera == "contact":
            target = env.unwrapped._socket_pos_w[0].detach().cpu().tolist()
            eye = (target[0] + 0.28, target[1] + 0.32, target[2] + 0.18)
        elif args_cli.camera == "overview":
            target = env.unwrapped._socket_pos_w.mean(dim=0).detach().cpu().tolist()
            eye = (target[0] + 3.2, target[1] + 3.2, target[2] + 2.4)
        else:
            target = env.unwrapped.robot.data.body_link_pos_w.torch[0].mean(dim=0).detach().cpu().tolist()
            eye = (target[0] + 0.85, target[1] + 0.85, target[2] + 0.45)
        env.unwrapped.sim.set_camera_view(eye=eye, target=target)
        hold_deadline = time.monotonic() + max(0.0, float(args_cli.gui_start_hold_seconds))
        while simulation_app.is_running() and time.monotonic() < hold_deadline:
            simulation_app.update()
            time.sleep(0.01)
    env.unwrapped._control_probe_mode = str(args_cli.control_probe)
    env.unwrapped._joint_kp_runtime_scale = float(args_cli.kp_scale)
    env.unwrapped._joint_kd_runtime_scale = float(args_cli.kd_scale)
    if not _finite_obs(obs):
        raise RuntimeError("Non-finite observation after reset")
    obs = _run_warmup_hold(env, obs)
    _open_live_csv()
    if args_cli.mode == "root":
        rows = _run_root_probe(env, obs)
    elif args_cli.mode == "privileged_action":
        rows = _run_privileged_action_probe(env)
    elif args_cli.mode == "joint_visible":
        rows = _run_joint_visible_probe(env)
    else:
        rows = _run_action_probe(env)
    _close_live_csv()
    if not rows:
        print("[WARN] Probe produced no rows.")
        if args_cli.keep_open:
            print("[INFO] Keeping Kit open; close the window or press Ctrl+C to exit.")
            try:
                while simulation_app.is_running():
                    simulation_app.update()
                    time.sleep(0.01)
            except KeyboardInterrupt:
                pass
        env.close()
        simulation_app.close()
        return
    first_contact_rows: dict[int, dict[str, float | int | str | bool]] = {}
    for row in rows:
        env_id = int(row["env_id"])
        if env_id not in first_contact_rows and float(row["force_norm"]) > args_cli.contact_threshold_n:
            first_contact_rows[env_id] = row
    first_contact_row = min(first_contact_rows.values(), key=lambda row: int(row["step"]), default=None)
    first_contact_step = int(first_contact_row["step"]) if first_contact_row is not None else None
    first_contact_env_id = int(first_contact_row["env_id"]) if first_contact_row is not None else None
    reached_value = getattr(env.unwrapped, "_probe_reached_socket_middle", False)
    if isinstance(reached_value, torch.Tensor):
        reached_socket_middle_by_env = reached_value.detach().cpu().tolist()
    else:
        reached_socket_middle_by_env = [bool(reached_value)] * env.unwrapped.num_envs
    new_failure_records: list[dict[str, object]] = []
    if args_cli.record_contact_failures:
        for env_id, contact_row in sorted(first_contact_rows.items()):
            if bool(contact_row["success"]) or bool(reached_socket_middle_by_env[env_id]):
                continue
            old_record_count = len(failure_records)
            if _record_contact_failure(failure_records, contact_row):
                new_failure_records.append(failure_records[old_record_count])
            print(
                f"[INFO] Env {env_id} contact failure mapped at socket-relative "
                f"XY=({(float(contact_row['plug_x']) - float(contact_row['socket_x'])) * 1e3:.3f}, "
                f"{(float(contact_row['plug_y']) - float(contact_row['socket_y'])) * 1e3:.3f}) mm, "
                f"depth={float(contact_row['depth']) * 1e3:.3f} mm."
            )
    failure_recorded_count = len(new_failure_records)
    if new_failure_records:
        _author_failure_markers(
            env.unwrapped,
            new_failure_records,
            start_index=len(failure_records) - len(new_failure_records),
        )

    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    with args_cli.csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    max_force = max(float(row["force_norm"]) for row in rows)
    max_reward_force = max(float(row["reward_force_norm"]) for row in rows)
    max_actor_wrench = max(float(row["actor_wrench_norm"]) for row in rows)
    max_critic_force = max(float(row["critic_contact_force"]) for row in rows)
    max_p_force = max(float(row["p_force"]) for row in rows)
    min_lateral = min(float(row["lateral"]) for row in rows)
    max_depth = max(float(row["depth"]) for row in rows)
    max_q_error = max(float(row["q_error_norm"]) for row in rows)
    max_pd_effort = max(float(row["pd_effort_norm"]) for row in rows)
    joint_motion_deg = {
        joint: math.degrees(max(float(row[joint]) for row in rows) - min(float(row[joint]) for row in rows))
        for joint in ("q2", "q4", "q6")
    }
    final_rows = {
        env_id: next(row for row in reversed(rows) if int(row["env_id"]) == env_id)
        for env_id in range(env.unwrapped.num_envs)
    }
    final = final_rows[0]
    contact_ok = max_force > float(args_cli.contact_threshold_n)
    obs_nonzero = max_actor_wrench > float(args_cli.contact_threshold_n) and max_critic_force > float(args_cli.contact_threshold_n)
    penalty_active = max_p_force > 0.0
    lines = [
        "# Staged Contact Probe",
        "",
        f"- task: `{args_cli.task}`",
        f"- num_envs: `{env.unwrapped.num_envs}`",
        f"- replicate_physics: `{env_cfg.scene.replicate_physics}`",
        f"- parallel_exploration_offsets_m: `{exploration_offsets}`",
        f"- align_steps: `{args_cli.align_steps}`",
        f"- approach_steps: `{args_cli.approach_steps}`",
        f"- insert_steps: `{args_cli.insert_steps}`",
        f"- mode: `{args_cli.mode}`",
        f"- direct_depth_m: `{args_cli.direct_depth_m}`",
        f"- preinsert_gap_m: `{args_cli.preinsert_gap_m}`",
        f"- preinsert_settle_max_steps: `{args_cli.preinsert_settle_max_steps}`",
        f"- preinsert_lateral_tolerance_m: `{args_cli.preinsert_lateral_tolerance_m}`",
        f"- preinsert_align_tolerance_deg: `{args_cli.preinsert_align_tolerance_deg}`",
        f"- descent_lateral_gate_m: `{args_cli.descent_lateral_gate_m}`",
        f"- descent_align_gate_deg: `{args_cli.descent_align_gate_deg}`",
        f"- far_descent_lateral_gate_m: `{args_cli.far_descent_lateral_gate_m}`",
        f"- far_descent_align_gate_deg: `{args_cli.far_descent_align_gate_deg}`",
        f"- tighten_gate_distance_m: `{args_cli.tighten_gate_distance_m}`",
        f"- monotonic_exploration: `{args_cli.monotonic_exploration}`",
        f"- preinsert_centered: `{getattr(env.unwrapped, '_probe_preinsert_centered', None)}`",
        f"- contact_hold_steps: `{args_cli.contact_hold_steps}`",
        f"- continue_until_socket_middle: `{args_cli.continue_until_socket_middle}`",
        f"- max_no_contact_search_steps: `{args_cli.max_no_contact_search_steps}`",
        f"- socket_middle_depth_m: `{getattr(env.unwrapped, '_probe_socket_middle_depth_m', None)}`",
        f"- reached_socket_middle_by_env: `{reached_socket_middle_by_env}`",
        f"- warmup_hold_steps: `{args_cli.warmup_hold_steps}`",
        f"- default_control_decimation: `{default_decimation}`",
        f"- runtime_control_decimation: `{env_cfg.decimation}`",
        f"- control_frequency_hz: `{1.0 / env_step_s:.3f}`",
        f"- force_limit_n: `{env_cfg.force_limit_n}`",
        f"- control_probe: `{env.unwrapped._control_probe_mode}`",
        f"- kp_scale: `{env.unwrapped._joint_kp_runtime_scale}`",
        f"- kd_scale: `{env.unwrapped._joint_kd_runtime_scale}`",
        f"- joint_target_lead_scale: `{env_cfg.joint_target_lead_scale}`",
        f"- task_kp_pos: `{env_cfg.task_kp_pos}`",
        f"- ik_max_pos_step: `{env_cfg.ik_max_pos_step}`",
        f"- xy_gain: `{args_cli.xy_gain}`",
        f"- rot_gain: `{args_cli.rot_gain}`",
        f"- max_action_xyz: `{args_cli.max_action_xyz}`",
        f"- max_action_xy: `{args_cli.max_action_xy}`",
        f"- max_action_z: `{args_cli.max_action_z}`",
        f"- max_action_rot: `{args_cli.max_action_rot}`",
        f"- target_offset_world_xy_m: `{tuple(float(value) for value in args_cli.target_offset_world_xy_m)}`",
        f"- failure_map: `{args_cli.failure_map}`",
        f"- failure_records_loaded: `{failure_records_loaded}`",
        f"- failure_records_added_this_run: `{failure_recorded_count}`",
        f"- failure_avoidance: `{args_cli.failure_avoidance}`",
        f"- failure_avoid_radius_m: `{args_cli.failure_avoid_radius_m}`",
        f"- failure_depth_radius_m: `{args_cli.failure_depth_radius_m}`",
        f"- use_contact_proxy: `{args_cli.use_contact_proxy}`",
        f"- proxy_size_xyz: `{tuple(float(value) for value in args_cli.proxy_size_xyz)}`",
        f"- proxy_offset_xyz: `{tuple(float(value) for value in args_cli.proxy_offset_xyz)}`",
        f"- STAGED_CONTACT_FORCE_NONZERO = {contact_ok}",
        f"- STAGED_WRENCH_OBS_NONZERO = {obs_nonzero}",
        f"- STAGED_OVERFORCE_PENALTY_ACTIVE = {penalty_active}",
        f"- first_contact_step: `{first_contact_step}`",
        f"- first_contact_env_id: `{first_contact_env_id}`",
        f"- max_force_norm_n: `{max_force:.9f}`",
        f"- max_reward_force_norm_n: `{max_reward_force:.9f}`",
        f"- max_actor_wrench_norm: `{max_actor_wrench:.9f}`",
        f"- max_critic_contact_force: `{max_critic_force:.9f}`",
        f"- max_p_force: `{max_p_force:.9f}`",
        f"- max_depth_m: `{max_depth:.9f}`",
        f"- min_lateral_m: `{min_lateral:.9f}`",
        f"- max_q_error_norm_rad: `{max_q_error:.9f}`",
        f"- max_pd_effort_norm_nm: `{max_pd_effort:.9f}`",
        f"- measured_q2_range_deg: `{joint_motion_deg['q2']:.6f}`",
        f"- measured_q4_range_deg: `{joint_motion_deg['q4']:.6f}`",
        f"- measured_q6_range_deg: `{joint_motion_deg['q6']:.6f}`",
        "",
        "## Final Row (env 0)",
        "",
        f"- final_step: `{final['step']}`",
        f"- final_phase: `{final['phase']}`",
        f"- final_depth_m: `{float(final['depth']):.9f}`",
        f"- final_lateral_m: `{float(final['lateral']):.9f}`",
        f"- final_align_deg: `{float(final['align_deg']):.6f}`",
        f"- final_force_norm_n: `{float(final['force_norm']):.9f}`",
        "",
        f"- CSV: `{args_cli.csv}`",
    ]
    lines.extend(["", "## Per-Environment Final", ""])
    for env_id, env_final in final_rows.items():
        lines.append(
            f"- env {env_id}: phase=`{env_final['phase']}`, depth=`{float(env_final['depth']):.9f}` m, "
            f"lateral=`{float(env_final['lateral']):.9f}` m, align=`{float(env_final['align_deg']):.6f}` deg, "
            f"force=`{float(env_final['force_norm']):.9f}` N"
        )
    args_cli.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"STAGED_CONTACT_FORCE_NONZERO = {contact_ok}")
    print(f"STAGED_WRENCH_OBS_NONZERO = {obs_nonzero}")
    print(f"STAGED_OVERFORCE_PENALTY_ACTIVE = {penalty_active}")
    print(f"[INFO] wrote {args_cli.report}")
    print(f"[INFO] wrote {args_cli.csv}")
    if args_cli.keep_open:
        print("[INFO] Probe stopped. Keeping Kit open; close the window or press Ctrl+C to exit.")
        try:
            while simulation_app.is_running():
                simulation_app.update()
                time.sleep(0.01)
        except KeyboardInterrupt:
            pass
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
