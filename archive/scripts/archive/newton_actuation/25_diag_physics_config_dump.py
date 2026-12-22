#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/newton_physics.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_tips.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Dump effective Newton, articulation, and contact configuration as JSON."""

from __future__ import annotations

import argparse
import json
import os
import traceback
from dataclasses import asdict, is_dataclass
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--output", type=Path, default=Path("logs/physics_config_dump.json"))
parser.add_argument("--gui", action="store_true")
parser.add_argument(
    "--fixture-shell",
    action="store_true",
    help="Use fixture transforms without loading deleted fixture payload assets.",
)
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
import numpy as np
import torch
from pxr import Usd, UsdGeom

import rj45_newton.tasks.rj45_insert  # noqa: F401, E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def to_plain(value, depth: int = 0):
    if depth > 8:
        return repr(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if hasattr(value, "torch"):
        return to_plain(value.torch, depth + 1)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    if isinstance(value, dict):
        return {str(key): to_plain(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_plain(item, depth + 1) for item in value]
    if hasattr(value, "to_dict"):
        return to_plain(value.to_dict(), depth + 1)
    if is_dataclass(value):
        return to_plain(asdict(value), depth + 1)
    if hasattr(value, "numpy"):
        try:
            return to_plain(value.numpy(), depth + 1)
        except Exception:
            pass
    return repr(value)


def public_scalar_fields(obj) -> dict:
    fields = {}
    for name in dir(obj):
        if name.startswith("_"):
            continue
        try:
            value = getattr(obj, name)
        except Exception as exc:
            fields[name] = f"unavailable: {type(exc).__name__}: {exc}"
            continue
        if callable(value):
            continue
        plain = to_plain(value)
        if isinstance(plain, (bool, int, float, str, type(None))):
            fields[name] = plain
    return fields


def data_tensor(data, candidates: tuple[str, ...]):
    for name in candidates:
        if hasattr(data, name):
            return name, getattr(data, name).torch
    return None, None


def create_fixture_shell(source_path: str, destination_path: Path, cfg) -> None:
    source = Usd.Stage.Open(source_path, load=Usd.Stage.LoadNone)
    if source is None:
        raise RuntimeError(f"Unable to open fixture scene for shell generation: {source_path}")
    if destination_path.exists():
        destination_path.unlink()
    destination = Usd.Stage.CreateNew(str(destination_path))
    UsdGeom.Xform.Define(destination, "/World")
    paths = (cfg.robot_scene_prim_path, *cfg.fixture_prim_paths)
    for path in paths:
        source_prim = source.GetPrimAtPath(path)
        if not source_prim.IsValid():
            raise RuntimeError(f"Fixture shell source prim is missing: {path}")
        matrix = UsdGeom.Xformable(source_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        target = UsdGeom.Xform.Define(destination, path)
        target.AddTransformOp().Set(matrix)
    destination.GetRootLayer().Save()


def main() -> None:
    device = args_cli.device or "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    fixture_shell = None
    if args_cli.fixture_shell:
        fixture_shell = Path(f"/tmp/stage_1_0_fixture_shell_{os.getpid()}.usda")
        create_fixture_shell(env_cfg.fixture_scene_usd, fixture_shell, env_cfg)
        env_cfg.fixture_scene_usd = str(fixture_shell)
    env = None
    try:
        env = gym.make(args_cli.task, cfg=env_cfg)
        env.reset(seed=42)
        u = env.unwrapped
        robot = u.robot
        arm_ids = list(u._arm_joint_ids)

        requested_joint_fields = {
            "joint_pos_limits": ("joint_pos_limits",),
            "joint_effort_limits": ("joint_effort_limits",),
            "joint_velocity_limits": ("joint_velocity_limits", "joint_vel_limits"),
            "default_joint_armature": ("default_joint_armature", "joint_armature"),
            "default_joint_damping": ("default_joint_damping", "joint_damping"),
            "default_joint_stiffness": ("default_joint_stiffness", "joint_stiffness"),
            "joint_friction": ("joint_friction", "joint_friction_coeff"),
        }
        field_sources = {}
        field_tensors = {}
        unavailable = []
        for output_name, candidates in requested_joint_fields.items():
            source_name, tensor = data_tensor(robot.data, candidates)
            field_sources[output_name] = source_name
            field_tensors[output_name] = tensor
            if tensor is None:
                unavailable.append(f"robot.data.{output_name}: no candidate in {candidates}")

        joints = []
        for arm_index, joint_id in enumerate(arm_ids):
            row = {
                "arm_index": arm_index,
                "joint_id": int(joint_id),
                "joint_name": robot.joint_names[joint_id],
            }
            for output_name, tensor in field_tensors.items():
                row[output_name] = None if tensor is None else to_plain(tensor[0, joint_id])
            joints.append(row)

        links = []
        masses = robot.data.body_mass.torch
        inertias = robot.data.body_inertia.torch
        for body_id in u._arm_link_ids:
            links.append(
                {
                    "body_id": int(body_id),
                    "body_name": robot.body_names[body_id],
                    "mass_kg": to_plain(masses[0, body_id]),
                    "inertia_kg_m2_flat": to_plain(inertias[0, body_id]),
                }
            )

        physics_cfg = u.cfg.sim.physics
        solver_cfg = physics_cfg.solver_cfg
        runtime = {
            "physics_manager_cfg": to_plain(physics_cfg),
            "solver_cfg": to_plain(solver_cfg),
        }
        actual_contact_count = None
        try:
            from isaaclab_newton.physics.newton_manager import NewtonManager

            solver = NewtonManager._solver
            runtime["solver_class"] = f"{type(solver).__module__}.{type(solver).__qualname__}"
            runtime["max_contact_count"] = int(solver.get_max_contact_count())
            runtime["mjwarp_opt_scalar_fields"] = public_scalar_fields(solver.mjw_model.opt)
            runtime["solver_niter"] = to_plain(solver.mjw_data.solver_niter)
            for name in (
                "mjc_actuator_ctrl_source",
                "mjc_actuator_to_newton_idx",
                "mjc_dof_to_newton_dof",
            ):
                runtime[name] = to_plain(getattr(solver, name, None))
            for name in (
                "actuator_trnid",
                "actuator_trntype",
                "actuator_forcerange",
                "actuator_gainprm",
                "actuator_biasprm",
            ):
                runtime[f"mjw_model_{name}"] = to_plain(getattr(solver.mjw_model, name, None))
            if hasattr(solver.mjw_data, "ncon"):
                actual_contact_count = to_plain(solver.mjw_data.ncon)
            elif hasattr(solver, "mj_data") and hasattr(solver.mj_data, "ncon"):
                actual_contact_count = to_plain(solver.mj_data.ncon)
            else:
                unavailable.append("current contact count: neither mjw_data.ncon nor mj_data.ncon is exposed")
        except Exception as exc:
            unavailable.append(f"Newton runtime solver introspection: {type(exc).__name__}: {exc}")

        sensor_scene_key = "plug_contact"
        sensor = u.scene[sensor_scene_key]
        net_forces = sensor.data.net_forces_w
        dump = {
            "metadata": {
                "task": args_cli.task,
                "num_envs": 1,
                "device": device,
            },
            "simulation": {
                "dt": float(u.cfg.sim.dt),
                "decimation": int(u.cfg.decimation),
                "physics_material": to_plain(getattr(u.cfg.sim, "physics_material", None)),
                "render_interval": int(u.cfg.sim.render_interval),
                "physics_dt_runtime": float(u.physics_dt),
            },
            "newton": runtime,
            "articulation": {
                "joint_field_sources": field_sources,
                "arm_joints": joints,
                "arm_links": links,
            },
            "contact": {
                "scene_entity_key": sensor_scene_key,
                "sensor_prim_path_expr": sensor.cfg.prim_path,
                "sensor_shape_prim_expr": to_plain(sensor.cfg.sensor_shape_prim_expr),
                "sensor_names": to_plain(sensor.sensor_names),
                "num_sensors": int(sensor.num_sensors),
                "net_forces_w_at_rest_N": to_plain(net_forces),
                "configured_nconmax": solver_cfg.nconmax,
                "runtime_max_contact_count": runtime.get("max_contact_count"),
                "current_actual_contact_count": actual_contact_count,
            },
            "unavailable": unavailable,
        }

        output = args_cli.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(dump, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("=== PHYSICS CONFIG DUMP ===")
        print(json.dumps(dump, indent=2, sort_keys=True))
        print(f"=== WROTE {output} ===")
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        if fixture_shell is not None and fixture_shell.exists():
            fixture_shell.unlink()
        simulation_app.close()


if __name__ == "__main__":
    main()
