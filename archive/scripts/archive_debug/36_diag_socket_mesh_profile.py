#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/newton_physics.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_python.md
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/assets/articulation/articulation.py
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/physics/mjwarp_manager_cfg.py
"""Profile raw socket-mesh physics cost without modifying production assets."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--steps", type=int, default=200, help="Timed raw physics steps per state.")
parser.add_argument("--warmup-steps", type=int, default=40)
parser.add_argument("--contact-settle-steps", type=int, default=600)
parser.add_argument("--contact-threshold-n", type=float, default=0.05)
parser.add_argument("--push-force-n", type=float, default=10.0)
parser.add_argument("--output", type=Path, default=Path("logs/STAGE_1_0_MESH_PROFILE_data.json"))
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

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

import rj45_newton.tasks.rj45_insert  # noqa: F401, E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_newton.physics.newton_manager import NewtonManager  # noqa: E402


SOCKET_PATH = "/World/envs/env_0/socket"


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(torch.device(device))


def _as_torch(value, device: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if hasattr(value, "torch"):
        return value.torch
    return wp.to_torch(value).to(device=device)


def _world_aabb(prim: Usd.Prim) -> tuple[np.ndarray, np.ndarray]:
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide],
        True,
        False,
    )
    box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
    return np.asarray(box.GetMin(), dtype=float), np.asarray(box.GetMax(), dtype=float)


def _plug_prim(stage: Usd.Stage) -> Usd.Prim:
    matches = [
        prim for prim in stage.TraverseAll() if prim.GetName() == "rj45_plug" and prim.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one rigid rj45_plug, found {[str(p.GetPath()) for p in matches]}")
    return matches[0]


def _sensor_force(env_unwrapped) -> torch.Tensor:
    value = env_unwrapped.scene["plug_contact"].data.net_forces_w
    if value is None:
        raise RuntimeError("plug_contact.data.net_forces_w is unavailable")
    force = value.torch
    return force.sum(dim=1) if force.ndim == 3 else force


def _ncon(env_unwrapped) -> tuple[int, int]:
    solver = NewtonManager._solver
    if solver is None or not hasattr(solver.mjw_data, "ncon"):
        raise RuntimeError("MJWarp ncon buffer is unavailable")
    used = int(_as_torch(solver.mjw_data.ncon, str(env_unwrapped.device)).detach().flatten()[0].item())
    capacity = int(solver.get_max_contact_count()) // int(env_unwrapped.num_envs)
    return used, capacity


def _write_root_translation(env_unwrapped, delta_w: torch.Tensor) -> None:
    """Stage a measured plug AABB over the socket, then explicitly rewrite joint state."""
    root_pose = torch.cat(
        (env_unwrapped.robot.data.root_pos_w.torch, env_unwrapped.robot.data.root_quat_w.torch), dim=-1
    ).clone()
    root_pose[:, :3] += delta_w.view(1, 3)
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


def _stage_above_socket(env_unwrapped, gap_m: float) -> list[float]:
    socket_min, socket_max = _world_aabb(env_unwrapped.scene.stage.GetPrimAtPath(SOCKET_PATH))
    plug_min, plug_max = _world_aabb(_plug_prim(env_unwrapped.scene.stage))
    delta = np.asarray(
        (socket_min[0] + 0.5 * (socket_max[0] - socket_min[0]) - 0.5 * (plug_min[0] + plug_max[0]),
         socket_min[1] + 0.5 * (socket_max[1] - socket_min[1]) - 0.5 * (plug_min[1] + plug_max[1]),
         socket_max[2] + gap_m - plug_min[2]),
        dtype=np.float32,
    )
    _write_root_translation(env_unwrapped, torch.as_tensor(delta, device=env_unwrapped.device))
    return delta.tolist()


def _effort_step(env_unwrapped, q_hold: torch.Tensor, push_force_n: float) -> None:
    arm_ids = env_unwrapped._arm_joint_ids
    q = env_unwrapped.robot.data.joint_pos.torch[:, arm_ids]
    qd = env_unwrapped.robot.data.joint_vel.torch[:, arm_ids]
    jacobian = env_unwrapped._ee_jacobian()[:, :3, :]
    force = torch.zeros((env_unwrapped.num_envs, 3), device=env_unwrapped.device, dtype=q.dtype)
    force[:, 2] = -push_force_n
    tau_push = torch.bmm(jacobian.transpose(1, 2), force.unsqueeze(-1)).squeeze(-1)
    effort = env_unwrapped._gravity_comp() + 2.0 * env_unwrapped._joint_kp * (q_hold - q)
    effort -= 2.0 * env_unwrapped._joint_kd * qd
    effort = torch.clamp(effort + tau_push, -env_unwrapped._effort_limit, env_unwrapped._effort_limit)
    env_unwrapped.robot.set_joint_effort_target_index(target=effort, joint_ids=arm_ids)
    env_unwrapped.scene.write_data_to_sim()
    env_unwrapped.sim.step(render=False)
    env_unwrapped.scene.update(dt=env_unwrapped.physics_dt)


def _idle_step(env_unwrapped) -> None:
    action = torch.zeros((env_unwrapped.num_envs, 6), device=env_unwrapped.device)
    env_unwrapped._pre_physics_step(action)
    env_unwrapped._apply_action()
    env_unwrapped.scene.write_data_to_sim()
    env_unwrapped.sim.step(render=False)
    env_unwrapped.scene.update(dt=env_unwrapped.physics_dt)


def _timed(env_unwrapped, step_fn, *, record_contacts: bool) -> dict[str, object]:
    for _ in range(args_cli.warmup_steps):
        step_fn()
    _sync(str(env_unwrapped.device))
    elapsed_ms: list[float] = []
    forces: list[float] = []
    contacts: list[int] = []
    nconmax = 0
    for _ in range(args_cli.steps):
        started = time.perf_counter_ns()
        step_fn()
        _sync(str(env_unwrapped.device))
        elapsed_ms.append((time.perf_counter_ns() - started) / 1.0e6)
        forces.append(float(torch.linalg.norm(_sensor_force(env_unwrapped)[0]).item()))
        if record_contacts:
            count, nconmax = _ncon(env_unwrapped)
            contacts.append(count)
    samples = np.asarray(elapsed_ms, dtype=float)
    return {
        "median_step_ms": float(np.median(samples)),
        "p95_step_ms": float(np.percentile(samples, 95)),
        "max_step_ms": float(samples.max()),
        "mean_step_ms": float(samples.mean()),
        "steps_per_s": float(1000.0 / samples.mean()),
        "max_contact_force_n": max(forces),
        "force_std_n": float(np.std(forces)),
        "max_ncon": max(contacts, default=0),
        "nconmax_per_world": nconmax,
        "ncon_utilization": float(max(contacts, default=0) / max(nconmax, 1)),
    }


def _make_env(num_envs: int, iterations: int | None = None, ls_iterations: int | None = None):
    cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=num_envs)
    cfg.socket_contact_proxy_enabled = False
    cfg.episode_length_s = max(float(cfg.episode_length_s), 30.0)
    if iterations is not None:
        cfg.sim.physics.solver_cfg.iterations = iterations
        cfg.sim.physics.solver_cfg.ls_iterations = ls_iterations
    env = gym.make(args_cli.task, cfg=cfg)
    env.reset(seed=42)
    return env


def _profile_state(name: str, *, iterations: int | None = None, ls_iterations: int | None = None) -> dict[str, object]:
    env = _make_env(1, iterations, ls_iterations)
    try:
        u = env.unwrapped
        result: dict[str, object] = {"scenario": name}
        if name == "A_no_contact":
            result.update(_timed(u, lambda: _idle_step(u), record_contacts=False))
        elif name == "B_approach_5mm":
            result["stage_translation_w_m"] = _stage_above_socket(u, 0.005)
            q_hold = u.robot.data.joint_pos.torch[:, u._arm_joint_ids].clone()
            result.update(_timed(u, lambda: _effort_step(u, q_hold, 0.0), record_contacts=False))
        elif name == "C_contact":
            result["stage_translation_w_m"] = _stage_above_socket(u, 0.005)
            q_hold = u.robot.data.joint_pos.torch[:, u._arm_joint_ids].clone()
            contact_seen = False
            for _ in range(args_cli.contact_settle_steps):
                _effort_step(u, q_hold, args_cli.push_force_n)
                if float(torch.linalg.norm(_sensor_force(u)[0]).item()) >= args_cli.contact_threshold_n:
                    contact_seen = True
            if not contact_seen:
                raise RuntimeError("Scenario C did not establish plug contact before the timed window")
            result.update(_timed(u, lambda: _effort_step(u, q_hold, args_cli.push_force_n), record_contacts=True))
        else:
            raise ValueError(name)
        result["solver_iterations"] = int(u.cfg.sim.physics.solver_cfg.iterations)
        result["solver_ls_iterations"] = int(u.cfg.sim.physics.solver_cfg.ls_iterations)
        return result
    finally:
        env.close()


def _batch_no_contact(num_envs: int) -> dict[str, object]:
    env = _make_env(num_envs)
    try:
        data = _timed(env.unwrapped, lambda: _idle_step(env.unwrapped), record_contacts=False)
        data["num_envs"] = num_envs
        # Every global physics tick advances every cloned environment once.
        data["steps_per_s_per_env"] = data["steps_per_s"]
        data["aggregate_env_steps_per_s"] = data["steps_per_s"] * num_envs
        return data
    finally:
        env.close()


def _write_result(output: Path, result: dict[str, object]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    output = args_cli.output.resolve()
    result: dict[str, object] = {
        "task": args_cli.task,
        "device": args_cli.device,
        "timed_raw_physics_steps": args_cli.steps,
        "warmup_steps": args_cli.warmup_steps,
        "baseline_solver": {"iterations": 100, "ls_iterations": 50},
        "scenarios": {},
        "batch_no_contact": [],
    }
    try:
        for name in ("A_no_contact", "B_approach_5mm", "C_contact"):
            try:
                result["scenarios"][name] = _profile_state(name)
            except Exception as error:
                result["scenarios"][name] = {"scenario": name, "status": "aborted", "error": repr(error)}
            _write_result(output, result)
        try:
            result["solver_ab_contact_20_10"] = _profile_state("C_contact", iterations=20, ls_iterations=10)
        except Exception as error:
            result["solver_ab_contact_20_10"] = {"scenario": "C_contact", "status": "aborted", "error": repr(error)}
        _write_result(output, result)
        for count in (1, 4, 16, 64, 128):
            try:
                result["batch_no_contact"].append(_batch_no_contact(count))
            except Exception as error:
                result["batch_no_contact"].append({"num_envs": count, "status": "aborted", "error": repr(error)})
            _write_result(output, result)
        print(json.dumps(result, indent=2, sort_keys=True))
        print(f"[INFO] wrote {output}")
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
