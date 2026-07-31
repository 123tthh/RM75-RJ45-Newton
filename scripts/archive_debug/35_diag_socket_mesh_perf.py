#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/newton_physics.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_python.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab/sensors/contact_sensor/contact_sensor_data.md
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/sensors/contact_sensor/contact_sensor_data.py
"""Measure socket collision-mesh step cost, contact capacity, and contact-force stability."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--mode", choices=("perf", "contact"), required=True)
parser.add_argument("--num-envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=500, help="Timed environment steps in perf mode.")
parser.add_argument("--warmup-steps", type=int, default=40)
parser.add_argument("--contact-steps", type=int, default=600)
parser.add_argument("--settle-steps", type=int, default=20)
parser.add_argument("--standoff-m", type=float, default=0.005)
parser.add_argument("--push-force-n", type=float, default=10.0)
parser.add_argument("--push-ramp-steps", type=int, default=60)
parser.add_argument("--contact-threshold-n", type=float, default=0.05)
parser.add_argument("--max-stage-translation-m", type=float, default=0.30)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--gui", action="store_true")
parser.add_argument("--step-delay", type=float, default=0.0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.gui:
    os.environ["HEADLESS"] = "0"
    os.environ["LIVESTREAM"] = "0"
    args_cli.visualizer = ["kit"]
    args_cli.visualizer_explicit = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

import rj45_newton.tasks.rj45_insert  # noqa: F401, E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_newton.physics.newton_manager import NewtonManager  # noqa: E402
from rj45_newton.tasks.rj45_insert.constants import PLUG_TIP_AXIS_LOCAL  # noqa: E402
from rj45_newton.utils.quaternion import quat_rotate_wxyz  # noqa: E402


SOCKET_PATH = "/World/envs/env_0/socket"
# The fitted keyed opening is centered at local Y=0 and the body extends to
# positive Y, so the outward mouth normal is local -Y.
SOCKET_MOUTH_AXIS_LOCAL = (0.0, -1.0, 0.0)


def _synchronize(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(torch.device(device))


def _as_torch(value, device: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if hasattr(value, "torch"):
        return value.torch
    try:
        return wp.to_torch(value)
    except Exception:
        return torch.as_tensor(value, device=device)


def _percentile(values: np.ndarray, percentile: float) -> float:
    return float(np.percentile(values, percentile))


def _world_aabb(prim: Usd.Prim) -> tuple[np.ndarray, np.ndarray]:
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide],
        True,
        False,
    )
    box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
    return np.asarray(box.GetMin(), dtype=float), np.asarray(box.GetMax(), dtype=float)


def _find_plug_rigid_prim(stage: Usd.Stage) -> Usd.Prim:
    candidates = [
        prim
        for prim in stage.TraverseAll()
        if prim.GetName() == "rj45_plug" and prim.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one rigid rj45_plug prim, found {[str(prim.GetPath()) for prim in candidates]}")
    return candidates[0]


def _socket_runtime_pose(stage: Usd.Stage) -> dict[str, object]:
    prim = stage.GetPrimAtPath(SOCKET_PATH)
    if not prim.IsValid():
        raise RuntimeError(f"Missing runtime socket prim: {SOCKET_PATH}")
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    translation = matrix.ExtractTranslation()
    rotation = matrix.ExtractRotationQuat()
    quat_wxyz = np.asarray(
        (
            float(rotation.GetReal()),
            float(rotation.GetImaginary()[0]),
            float(rotation.GetImaginary()[1]),
            float(rotation.GetImaginary()[2]),
        ),
        dtype=float,
    )
    quat_wxyz /= max(float(np.linalg.norm(quat_wxyz)), 1.0e-12)
    if quat_wxyz[0] < 0.0:
        quat_wxyz *= -1.0
    origin = np.asarray(matrix.Transform((0.0, 0.0, 0.0)), dtype=float)
    mouth_point = np.asarray(matrix.Transform(SOCKET_MOUTH_AXIS_LOCAL), dtype=float)
    mouth_axis = mouth_point - origin
    mouth_axis /= max(float(np.linalg.norm(mouth_axis)), 1.0e-12)
    w, x, y, z = quat_wxyz
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch_term = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(pitch_term)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    alignment = float(np.dot(mouth_axis, np.asarray((0.0, 0.0, 1.0))))
    return {
        "prim_path": SOCKET_PATH,
        "position_w_m": [float(value) for value in translation],
        "quaternion_wxyz": quat_wxyz.tolist(),
        "euler_xyz_deg": [math.degrees(value) for value in (roll, pitch, yaw)],
        "mouth_axis_local": list(SOCKET_MOUTH_AXIS_LOCAL),
        "mouth_axis_w": mouth_axis.tolist(),
        "mouth_axis_dot_world_plus_z": alignment,
        "mouth_faces_world_plus_z": alignment > math.cos(math.radians(5.0)),
    }


def _contact_count(solver, device: str) -> list[int]:
    if not hasattr(solver.mjw_data, "ncon"):
        raise RuntimeError("Newton solver does not expose solver.mjw_data.ncon")
    values = _as_torch(solver.mjw_data.ncon, device).detach().flatten().cpu().tolist()
    return [int(value) for value in values]


def _contact_capacity_total(solver) -> int:
    return int(solver.get_max_contact_count())


def _sensor_force_w(env_unwrapped) -> torch.Tensor:
    data = env_unwrapped.scene["plug_contact"].data.net_forces_w
    if data is None:
        raise RuntimeError("plug_contact.data.net_forces_w is unavailable")
    force = data.torch
    if force.ndim == 3:
        force = force.sum(dim=1)
    if force.ndim != 2 or force.shape[-1] != 3:
        raise RuntimeError(f"Unexpected net_forces_w shape: {tuple(force.shape)}")
    return force


def _base_result(env_unwrapped) -> dict[str, object]:
    solver = NewtonManager._solver
    if solver is None:
        raise RuntimeError("NewtonManager._solver is not initialized")
    capacity_total = _contact_capacity_total(solver)
    capacity_per_world = capacity_total // max(int(env_unwrapped.num_envs), 1)
    return {
        "task": args_cli.task,
        "mode": args_cli.mode,
        "device": str(env_unwrapped.device),
        "gui": bool(args_cli.gui),
        "num_envs": int(env_unwrapped.num_envs),
        "physics_dt_s": float(env_unwrapped.physics_dt),
        "env_decimation": int(env_unwrapped.cfg.decimation),
        "socket_contact_proxy_enabled": bool(env_unwrapped.cfg.socket_contact_proxy_enabled),
        "socket_runtime_pose": _socket_runtime_pose(env_unwrapped.scene.stage),
        "nconmax_total": capacity_total,
        "nconmax_per_world": capacity_per_world,
        "configured_nconmax": env_unwrapped.cfg.sim.physics.solver_cfg.nconmax,
    }


def _run_perf(env, result: dict[str, object]) -> None:
    u = env.unwrapped
    action = torch.zeros(env.action_space.shape, device=u.device)
    u._pre_physics_step(action)
    warmup_force_max = 0.0
    for _ in range(int(args_cli.warmup_steps)):
        u._apply_action()
        u.scene.write_data_to_sim()
        u.sim.step(render=False)
        u.scene.update(dt=u.physics_dt)
        warmup_force_max = max(warmup_force_max, float(torch.linalg.norm(_sensor_force_w(u), dim=-1).max()))

    step_times_ms = []
    timed_force_max = 0.0
    if args_cli.gui:
        u.sim.render()
    _synchronize(str(u.device))
    for _ in range(int(args_cli.steps)):
        start = time.perf_counter_ns()
        u._apply_action()
        u.scene.write_data_to_sim()
        u.sim.step(render=False)
        u.scene.update(dt=u.physics_dt)
        _synchronize(str(u.device))
        step_times_ms.append((time.perf_counter_ns() - start) / 1.0e6)
        timed_force_max = max(timed_force_max, float(torch.linalg.norm(_sensor_force_w(u), dim=-1).max()))
    if args_cli.gui:
        u.sim.render()

    values = np.asarray(step_times_ms, dtype=float)
    plug_pos, plug_quat = u._plug_pose_w()
    result["perf"] = {
        "warmup_steps": int(args_cli.warmup_steps),
        "timed_raw_physics_steps": int(args_cli.steps),
        "mean_step_ms": float(values.mean()),
        "median_step_ms": float(np.median(values)),
        "p95_step_ms": _percentile(values, 95.0),
        "max_step_ms": float(values.max()),
        "throughput_physics_steps_per_s": float(1000.0 / values.mean()),
        "aggregate_body_steps_per_s": float(1000.0 * u.num_envs / values.mean()),
        "warmup_max_plug_force_n": warmup_force_max,
        "timed_max_plug_force_n": timed_force_max,
        "no_contact_confirmed": max(warmup_force_max, timed_force_max) < float(args_cli.contact_threshold_n),
        "final_plug_position_w_m_env0": plug_pos[0].detach().cpu().tolist(),
        "final_plug_quaternion_wxyz_env0": plug_quat[0].detach().cpu().tolist(),
    }


def _write_root_translation(env_unwrapped, delta_w: torch.Tensor) -> None:
    root_pose = torch.cat(
        (env_unwrapped.robot.data.root_pos_w.torch, env_unwrapped.robot.data.root_quat_w.torch), dim=-1
    ).clone()
    root_pose[:, 0:3] += delta_w.view(1, 3)
    env_unwrapped.robot.write_root_pose_to_sim_index(root_pose=root_pose)
    q = env_unwrapped.robot.data.joint_pos.torch[:, env_unwrapped._arm_joint_ids].clone()
    env_unwrapped.robot.write_joint_state_to_sim_index(
        position=q,
        velocity=torch.zeros_like(q),
        joint_ids=env_unwrapped._arm_joint_ids,
    )
    env_unwrapped.scene.write_data_to_sim()
    env_unwrapped.sim.forward()
    env_unwrapped.scene.update(0.0)


def _direct_effort_step(env_unwrapped, q_hold: torch.Tensor, push_force_n: float) -> dict[str, object]:
    robot = env_unwrapped.robot
    arm_ids = env_unwrapped._arm_joint_ids
    q = robot.data.joint_pos.torch[:, arm_ids]
    qd = robot.data.joint_vel.torch[:, arm_ids]
    jacobian = env_unwrapped._ee_jacobian()[:, 0:3, :]
    desired_force = torch.zeros((env_unwrapped.num_envs, 3), device=env_unwrapped.device, dtype=q.dtype)
    desired_force[:, 2] = -float(push_force_n)
    tau_push = torch.bmm(jacobian.transpose(1, 2), desired_force.unsqueeze(-1)).squeeze(-1)
    kp = env_unwrapped._joint_kp * 2.0
    kd = env_unwrapped._joint_kd * 2.0
    effort = env_unwrapped._gravity_comp() + kp * (q_hold - q) - kd * qd + tau_push
    effort = torch.clamp(effort, -env_unwrapped._effort_limit, env_unwrapped._effort_limit)
    robot.set_joint_effort_target_index(target=effort, joint_ids=arm_ids)
    env_unwrapped.scene.write_data_to_sim()
    env_unwrapped.sim.step(render=bool(args_cli.gui))
    env_unwrapped.scene.update(dt=env_unwrapped.physics_dt)
    if args_cli.step_delay > 0.0:
        time.sleep(float(args_cli.step_delay))
    return {
        "commanded_effort_nm": effort[0].detach().cpu().tolist(),
        "jacobian_transpose_push_effort_nm": tau_push[0].detach().cpu().tolist(),
    }


def _run_contact(env, result: dict[str, object]) -> None:
    if env.unwrapped.num_envs != 1:
        raise ValueError("contact mode requires --num-envs 1")
    u = env.unwrapped
    solver = NewtonManager._solver
    socket_prim = u.scene.stage.GetPrimAtPath(SOCKET_PATH)
    plug_prim = _find_plug_rigid_prim(u.scene.stage)
    socket_min, socket_max = _world_aabb(socket_prim)
    plug_min, plug_max = _world_aabb(plug_prim)
    socket_center = 0.5 * (socket_min + socket_max)
    plug_center = 0.5 * (plug_min + plug_max)
    delta = np.asarray(
        (
            socket_center[0] - plug_center[0],
            socket_center[1] - plug_center[1],
            socket_max[2] + float(args_cli.standoff_m) - plug_min[2],
        ),
        dtype=float,
    )
    delta_norm = float(np.linalg.norm(delta))
    if delta_norm > float(args_cli.max_stage_translation_m):
        raise RuntimeError(
            f"Refusing staging translation {delta.tolist()} (norm={delta_norm:.6f} m); "
            f"limit is {args_cli.max_stage_translation_m:.6f} m"
        )

    plug_pos_before, plug_quat_before = u._plug_pose_w()
    local_axis = torch.tensor(PLUG_TIP_AXIS_LOCAL, device=u.device, dtype=plug_pos_before.dtype).view(1, 3)
    plug_axis_before = quat_rotate_wxyz(plug_quat_before, local_axis)
    axis_dot_before = float(torch.dot(plug_axis_before[0], torch.tensor((0.0, 0.0, -1.0), device=u.device)))
    baseline_ncon = _contact_count(solver, str(u.device))
    baseline_force = _sensor_force_w(u)[0].detach().cpu().tolist()

    _write_root_translation(u, torch.tensor(delta, device=u.device, dtype=plug_pos_before.dtype))
    plug_pos_staged, plug_quat_staged = u._plug_pose_w()
    plug_axis_staged = quat_rotate_wxyz(plug_quat_staged, local_axis)
    q_hold = u.robot.data.joint_pos.torch[:, u._arm_joint_ids].clone()

    rows = []
    for step in range(int(args_cli.settle_steps)):
        effort_data = _direct_effort_step(u, q_hold, 0.0)
        force = _sensor_force_w(u)[0]
        rows.append(
            {
                "step": step,
                "phase": "settle",
                "push_force_command_n": 0.0,
                "net_force_w_n": force.detach().cpu().tolist(),
                "force_norm_n": float(torch.linalg.norm(force)),
                "ncon_per_world": _contact_count(solver, str(u.device)),
                **effort_data,
            }
        )

    first_contact_step = None
    force_spike_stop = False
    for contact_step in range(int(args_cli.contact_steps)):
        ramp = min(1.0, (contact_step + 1) / max(1, int(args_cli.push_ramp_steps)))
        push_force = ramp * float(args_cli.push_force_n)
        effort_data = _direct_effort_step(u, q_hold, push_force)
        force = _sensor_force_w(u)[0]
        force_norm = float(torch.linalg.norm(force))
        if first_contact_step is None and force_norm >= float(args_cli.contact_threshold_n):
            first_contact_step = contact_step
        plug_pos, _ = u._plug_pose_w()
        applied = u.robot.data.applied_torque.torch[0, u._arm_joint_ids]
        rows.append(
            {
                "step": int(args_cli.settle_steps) + contact_step,
                "phase": "push",
                "push_force_command_n": push_force,
                "net_force_w_n": force.detach().cpu().tolist(),
                "force_norm_n": force_norm,
                "ncon_per_world": _contact_count(solver, str(u.device)),
                "plug_position_w_m": plug_pos[0].detach().cpu().tolist(),
                "applied_effort_nm": applied.detach().cpu().tolist(),
                **effort_data,
            }
        )
        if force_norm > max(500.0, 50.0 * float(args_cli.push_force_n)):
            force_spike_stop = True
            break
        if first_contact_step is not None and contact_step - first_contact_step >= 80:
            break

    force_rows = [row for row in rows if row["phase"] == "push"]
    contact_rows = [row for row in force_rows if float(row["force_norm_n"]) >= float(args_cli.contact_threshold_n)]
    max_force_row = max(force_rows, key=lambda row: float(row["force_norm_n"]))
    max_ncon = max(max(row["ncon_per_world"]) for row in rows)
    nconmax_total = _contact_capacity_total(solver)
    nconmax_per_world = nconmax_total // max(int(u.num_envs), 1)
    max_applied_effort = max(
        max(abs(float(value)) for value in row.get("applied_effort_nm", [0.0])) for row in force_rows
    )
    if contact_rows:
        clean_row = contact_rows[0]
        clean_force = np.asarray(clean_row["net_force_w_n"], dtype=float)
        clean_norm = float(np.linalg.norm(clean_force))
        clean_direction = (clean_force / max(clean_norm, 1.0e-12)).tolist()
    else:
        clean_row = None
        clean_norm = 0.0
        clean_direction = None

    result["contact"] = {
        "socket_aabb_w_m": {"min": socket_min.tolist(), "max": socket_max.tolist()},
        "plug_aabb_before_staging_w_m": {"min": plug_min.tolist(), "max": plug_max.tolist()},
        "staging_translation_w_m": delta.tolist(),
        "staging_translation_norm_m": delta_norm,
        "standoff_m": float(args_cli.standoff_m),
        "plug_position_before_w_m": plug_pos_before[0].detach().cpu().tolist(),
        "plug_position_staged_w_m": plug_pos_staged[0].detach().cpu().tolist(),
        "plug_quaternion_staged_wxyz": plug_quat_staged[0].detach().cpu().tolist(),
        "plug_tip_axis_w_staged": plug_axis_staged[0].detach().cpu().tolist(),
        "plug_tip_axis_dot_world_minus_z": axis_dot_before,
        "baseline_ncon_per_world": baseline_ncon,
        "baseline_plug_force_w_n": baseline_force,
        "contact_threshold_n": float(args_cli.contact_threshold_n),
        "first_contact_push_step": first_contact_step,
        "contact_detected": bool(contact_rows),
        "clean_contact_force_w_n": None if clean_row is None else clean_row["net_force_w_n"],
        "clean_contact_force_norm_n": clean_norm,
        "clean_contact_force_direction_w": clean_direction,
        "clean_contact_force_dot_world_plus_z": None if clean_direction is None else float(clean_direction[2]),
        "max_force_w_n": max_force_row["net_force_w_n"],
        "max_force_norm_n": float(max_force_row["force_norm_n"]),
        "force_spike_stop": force_spike_stop,
        "max_observed_ncon": int(max_ncon),
        "nconmax_total": int(nconmax_total),
        "nconmax_per_world": int(nconmax_per_world),
        "ncon_utilization": float(max_ncon / max(nconmax_per_world, 1)),
        "max_abs_applied_joint_effort_nm": float(max_applied_effort),
        "rows": rows,
    }


def main() -> None:
    device = args_cli.device or "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=int(args_cli.num_envs))
    env_cfg.socket_contact_proxy_enabled = False
    env_cfg.episode_length_s = max(
        float(env_cfg.episode_length_s),
        (int(args_cli.warmup_steps) + int(args_cli.steps) + 10) * float(env_cfg.sim.dt) * int(env_cfg.decimation),
    )
    env = None
    try:
        env = gym.make(args_cli.task, cfg=env_cfg)
        env.reset(seed=42)
        result = _base_result(env.unwrapped)
        if args_cli.mode == "perf":
            _run_perf(env, result)
        else:
            _run_contact(env, result)
        output = args_cli.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2, sort_keys=True))
        print(f"[INFO] wrote {output}")
    finally:
        if env is not None:
            env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
