#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_tips.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/open_usd.md
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/assets/articulation/articulation.py
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/assets/articulation/articulation_data.py
# /home/gtk/rj45_newton_insertion/assets/RM75_FIXED_GRIPPER/EG2_4C2_rigid_RM75_6F_EG2_4C2_rj45_plug_rj45_plug.urdf
# /home/gtk/rj45_newton_insertion/source/rj45_newton/tasks/rj45_insert/rj45_insert_env.py
# /home/gtk/rj45_newton_insertion/source/rj45_newton/tasks/rj45_insert/rj45_insert_observations.py
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Dump implicit-PD parameters through Isaac Lab, Newton, and MJWarp."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--case", choices=("baseline", "armature10x"), default="baseline")
parser.add_argument("--hold", action="store_true")
parser.add_argument("--warmup-steps", type=int, default=40)
parser.add_argument("--hold-steps", type=int, default=200)
parser.add_argument("--output", type=Path)
parser.add_argument("--gui", action="store_true")
parser.add_argument("--step-delay", type=float, default=0.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()


def _as_torch(value):
    return value.torch if hasattr(value, "torch") else value


def _plain(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if hasattr(value, "numpy"):
        return value.numpy().tolist()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return repr(value)


def _scaled(value, scale: float):
    if isinstance(value, dict):
        return {key: float(item) * scale for key, item in value.items()}
    if value is None:
        raise RuntimeError("Cannot scale an unset armature configuration")
    return float(value) * scale


def _arm_values(data, arm_ids: list[int]) -> list[float]:
    return _as_torch(data)[0, arm_ids].detach().cpu().tolist()


def _root_attribute(robot, name: str, model):
    return robot.root_view.get_attribute(name, model)[:, 0]


def _vec(value) -> list[float]:
    return [float(component) for component in value]


def _world_translation(prim) -> list[float]:
    from pxr import Usd, UsdGeom

    transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return _vec(transform.ExtractTranslation())


def _world_bounds(cache, prim) -> dict:
    aligned = cache.ComputeWorldBound(prim).ComputeAlignedBox()
    minimum = _vec(aligned.GetMin())
    maximum = _vec(aligned.GetMax())
    return {
        "minimum": minimum,
        "maximum": maximum,
        "center": [(lo + hi) * 0.5 for lo, hi in zip(minimum, maximum)],
        "size": [hi - lo for lo, hi in zip(minimum, maximum)],
    }


def _dump_scene_alignment(env) -> dict:
    from pxr import Usd, UsdGeom, UsdPhysics

    u = env.unwrapped
    stage = u.scene.stage
    socket_path = "/World/envs/env_0/socket"
    proxy_path = "/World/envs/env_0/socket_contact_proxy"
    socket_prim = stage.GetPrimAtPath(socket_path)
    proxy_prim = stage.GetPrimAtPath(proxy_path)
    if not socket_prim.IsValid():
        raise RuntimeError(f"Socket prim is missing: {socket_path}")

    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy]
    bounds_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes, useExtentsHint=True)
    mesh_data = []
    for prim in Usd.PrimRange(socket_prim, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh_data.append(
            {
                "path": str(prim.GetPath()),
                "world_translation": _world_translation(prim),
                "world_bounds": _world_bounds(bounds_cache, prim),
                "collision_api": bool(prim.HasAPI(UsdPhysics.CollisionAPI)),
                "purpose": str(UsdGeom.Imageable(prim).ComputePurpose()),
            }
        )

    plug_pos, _ = u._plug_pose_w()
    socket_pos = u._socket_pos_w
    clean_rel = socket_pos - plug_pos
    observations = u._get_observations()
    actor = observations["policy"][0].detach().cpu()
    critic = observations["critic"][0].detach().cpu()
    actor_socket = actor[21:24]
    actor_rel = actor[28:31]
    critic_socket = critic[40:43]
    critic_rel = critic[43:46]

    result = {
        "source_scene_usd": str(u.cfg.fixture_scene_usd),
        "socket_prim_path": socket_path,
        "socket_root_world_translation": _world_translation(socket_prim),
        "task_socket_pos_w": socket_pos[0].detach().cpu().tolist(),
        "socket_root_world_bounds": _world_bounds(bounds_cache, socket_prim),
        "socket_meshes": mesh_data,
        "contact_proxy": {
            "path": proxy_path,
            "valid": bool(proxy_prim.IsValid()),
            "world_translation": _world_translation(proxy_prim) if proxy_prim.IsValid() else None,
            "configured_offset": list(u.cfg.socket_contact_proxy_offset),
            "configured_size": list(u.cfg.socket_contact_proxy_size),
        },
        "plug_pos_w": plug_pos[0].detach().cpu().tolist(),
        "clean_socket_minus_plug_w": clean_rel[0].detach().cpu().tolist(),
        "observation_audit": {
            "policy_socket_pos_slice_21_24": actor_socket.tolist(),
            "policy_rel_slice_28_31": actor_rel.tolist(),
            "critic_clean_socket_pos_slice_40_43": critic_socket.tolist(),
            "critic_clean_rel_slice_43_46": critic_rel.tolist(),
            "policy_socket_max_abs_error_from_clean": float((actor_socket - socket_pos[0].cpu()).abs().max()),
            "policy_rel_max_abs_error_from_clean": float((actor_rel - clean_rel[0].cpu()).abs().max()),
            "critic_socket_max_abs_error": float((critic_socket - socket_pos[0].cpu()).abs().max()),
            "critic_rel_max_abs_error": float((critic_rel - clean_rel[0].cpu()).abs().max()),
            "policy_noise_applied_in_current_env": False,
            "configured_socket_pos_noise_m": float(u.cfg.socket_pos_noise_m),
            "configured_socket_rot_noise_deg": float(u.cfg.socket_rot_noise_deg),
        },
    }
    print("\n=== SOCKET / OBSERVATION ALIGNMENT ===")
    print(f"socket root world translation: {result['socket_root_world_translation']}")
    print(f"task socket_pos_w:             {result['task_socket_pos_w']}")
    print(f"socket root world bounds:      {result['socket_root_world_bounds']}")
    print(f"contact proxy:                 {result['contact_proxy']}")
    print(f"plug_pos_w:                    {result['plug_pos_w']}")
    print(f"socket meshes found:           {len(mesh_data)}")
    print(f"observation audit:             {result['observation_audit']}")
    return result


def _dump_effective_parameters(robot, arm_ids: list[int], arm_link_ids: list[int]) -> dict:
    import warp as wp

    from isaaclab_newton.physics.newton_manager import NewtonManager

    model = NewtonManager.get_model()
    default = {
        "stiffness": _arm_values(robot.data.default_joint_stiffness, arm_ids),
        "damping": _arm_values(robot.data.default_joint_damping, arm_ids),
        "armature": _arm_values(robot.data.default_joint_armature, arm_ids),
    }
    runtime = {
        "stiffness": _arm_values(robot.data.joint_stiffness, arm_ids),
        "damping": _arm_values(robot.data.joint_damping, arm_ids),
        "armature": _arm_values(robot.data.joint_armature, arm_ids),
    }
    newton_direct = {}
    direct_names = {
        "stiffness": "joint_target_ke",
        "damping": "joint_target_kd",
        "armature": "joint_armature",
        "target_mode": "joint_target_mode",
    }
    direct_unavailable = []
    for output_name, attribute_name in direct_names.items():
        try:
            values = wp.to_torch(_root_attribute(robot, attribute_name, model))[0, arm_ids]
            newton_direct[output_name] = values.detach().cpu().tolist()
        except Exception as exc:
            newton_direct[output_name] = None
            direct_unavailable.append(f"{attribute_name}: {type(exc).__name__}: {exc}")

    masses = _as_torch(robot.data.body_mass)[0, arm_link_ids].detach().cpu()
    inertias = _as_torch(robot.data.body_inertia)[0, arm_link_ids].detach().cpu()
    links = []
    for local_index, body_id in enumerate(arm_link_ids):
        links.append(
            {
                "body_id": int(body_id),
                "body_name": robot.body_names[body_id],
                "mass_kg": float(masses[local_index]),
                "inertia_kg_m2_flat": inertias[local_index].tolist(),
            }
        )

    # All RM75 revolute joint axes are local +Z in the source URDF. This is
    # the task-requested link-inertia approximation, not a composite inertia.
    joint2_link_axis_inertia = float(inertias[1, 8])
    joint2_armature = float(runtime["armature"][1])
    joint2_effective_inertia = joint2_link_axis_inertia + joint2_armature
    stiffness = float(runtime["stiffness"][1])
    damping = float(runtime["damping"][1])
    omega_n = math.sqrt(stiffness / joint2_effective_inertia)
    critical_damping = 2.0 * math.sqrt(stiffness * joint2_effective_inertia)
    damping_ratio = damping / critical_damping

    solver = NewtonManager._solver
    if solver is None:
        raise RuntimeError("Newton solver is unavailable after environment reset")
    mjwarp_fields = {}
    for name in (
        "mjc_actuator_ctrl_source",
        "mjc_actuator_to_newton_idx",
        "mjc_dof_to_newton_dof",
        "newton_dof_to_body",
    ):
        mjwarp_fields[name] = _plain(getattr(solver, name, None))
    for name in (
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_forcerange",
        "dof_armature",
        "dof_damping",
    ):
        mjwarp_fields[f"mjw_model.{name}"] = _plain(getattr(solver.mjw_model, name, None))

    result = {
        "default": default,
        "runtime": runtime,
        "newton_model_direct": newton_direct,
        "newton_target_mode_names": [
            {0: "NONE", 1: "POSITION", 2: "VELOCITY", 3: "POSITION_VELOCITY", 4: "EFFORT"}.get(
                int(mode), f"UNKNOWN_{mode}"
            )
            for mode in (newton_direct["target_mode"] or [])
        ],
        "newton_direct_unavailable": direct_unavailable,
        "arm_links": links,
        "joint2_approximation": {
            "axis": "local +Z",
            "link_axis_inertia_kg_m2": joint2_link_axis_inertia,
            "armature_kg_m2": joint2_armature,
            "effective_inertia_kg_m2": joint2_effective_inertia,
            "stiffness_nm_rad": stiffness,
            "damping_nms_rad": damping,
            "omega_n_rad_s": omega_n,
            "critical_damping_nms_rad": critical_damping,
            "damping_ratio": damping_ratio,
        },
        "mjwarp": mjwarp_fields,
    }

    print("\n=== EFFECTIVE ARM PARAMETERS ===")
    print("field       default                       runtime                       Newton model direct")
    for name in ("stiffness", "damping", "armature"):
        print(f"{name:<11} {default[name]} | {runtime[name]} | {newton_direct[name]}")
    print(f"target_mode Newton model direct: {newton_direct['target_mode']}")
    print(f"joint2 approximation: {result['joint2_approximation']}")
    print(f"MJWarp actuator mapping: {mjwarp_fields['mjc_actuator_to_newton_idx']}")
    print(f"MJWarp actuator gainprm: {mjwarp_fields['mjw_model.actuator_gainprm']}")
    print(f"MJWarp actuator biasprm: {mjwarp_fields['mjw_model.actuator_biasprm']}")
    return result


def _run_hold(env, robot, arm_ids: list[int]) -> dict:
    import torch

    u = env.unwrapped
    action = torch.zeros((u.num_envs, u.cfg.action_space), device=u.device)

    # Match the post-step reset boundary used by scripts 29 and 30.
    env.reset(seed=42)
    ready = _as_torch(robot.data.joint_pos)[:, arm_ids].clone()
    u._joint_pos_target[:] = ready
    robot.set_joint_position_target_index(target=ready, joint_ids=arm_ids)
    env.step(action)
    env.reset(seed=42)

    q_ready = _as_torch(robot.data.joint_pos)[:, arm_ids].clone()
    plug_ready, _ = u._plug_pose_w()
    plug_ready = plug_ready.clone()
    max_joint_drift = torch.zeros(len(arm_ids), device=u.device)
    max_plug_drift_mm = 0.0
    peak_qd = 0.0
    done_steps = []
    trace = []
    total_steps = args.warmup_steps + args.hold_steps

    for step in range(1, total_steps + 1):
        u._joint_pos_target[:] = q_ready
        robot.set_joint_position_target_index(target=q_ready, joint_ids=arm_ids)
        _, _, terminated, truncated, _ = env.step(action)
        q = _as_torch(robot.data.joint_pos)[:, arm_ids].clone()
        qd = _as_torch(robot.data.joint_vel)[:, arm_ids].clone()
        plug, _ = u._plug_pose_w()
        joint_drift = torch.abs(q - q_ready)[0]
        plug_drift_mm = float(torch.linalg.norm(plug - plug_ready) * 1000.0)
        max_joint_drift = torch.maximum(max_joint_drift, joint_drift)
        max_plug_drift_mm = max(max_plug_drift_mm, plug_drift_mm)
        peak_qd = max(peak_qd, float(torch.max(torch.abs(qd))))
        done = bool(torch.any(terminated | truncated).item())
        if done:
            done_steps.append(step)
        if step <= 13 or step in {40, 80, 120, 160, 200, 240}:
            trace.append(
                {
                    "step": step,
                    "max_abs_joint_drift_deg": math.degrees(float(torch.max(joint_drift))),
                    "max_abs_qd_rad_s": float(torch.max(torch.abs(qd))),
                    "plug_drift_mm": plug_drift_mm,
                    "done": done,
                }
            )
        if args.step_delay > 0.0:
            time.sleep(args.step_delay)

    qd_final = _as_torch(robot.data.joint_vel)[:, arm_ids]
    max_joint_drift_deg = [math.degrees(float(value)) for value in max_joint_drift]
    final_max_qd = float(torch.max(torch.abs(qd_final)))
    passed = (
        not done_steps
        and max_plug_drift_mm < 1.0
        and final_max_qd < 0.05
        and max(max_joint_drift_deg) < 0.5
    )
    result = {
        "warmup_steps": args.warmup_steps,
        "hold_steps": args.hold_steps,
        "max_abs_joint_drift_deg": max_joint_drift_deg,
        "max_abs_joint_drift_all_deg": max(max_joint_drift_deg),
        "max_plug_drift_mm": max_plug_drift_mm,
        "peak_max_abs_qd_rad_s": peak_qd,
        "final_max_abs_qd_rad_s": final_max_qd,
        "done_steps": done_steps,
        "pass": passed,
        "trace": trace,
    }
    print(f"\n[ROUND2_HOLD] case={args.case} max_plug_drift_mm={max_plug_drift_mm:.9f}")
    print(f"[ROUND2_HOLD] max_abs_joint_drift_deg={max_joint_drift_deg}")
    print(f"[ROUND2_HOLD] peak_max_abs_qd_rad_s={peak_qd:.9f}")
    print(f"[ROUND2_HOLD] final_max_abs_qd_rad_s={final_max_qd:.9f}")
    print(f"[ROUND2_HOLD] done_steps={done_steps}")
    print(f"ROUND2_HOLD_PASS = {passed}")
    return result


def main() -> None:
    if args.gui:
        os.environ["HEADLESS"] = "0"
        os.environ["LIVESTREAM"] = "0"
        args.visualizer = ["kit"]
        args.visualizer_explicit = True

    app = AppLauncher(args).app
    env = None
    try:
        import gymnasium as gym

        import rj45_newton.tasks.rj45_insert  # noqa: F401
        from isaaclab_tasks.utils import parse_env_cfg

        env_cfg = parse_env_cfg(args.task, device=args.device or "cuda:0", num_envs=1)
        arm_cfg = env_cfg.robot.actuators["arm"]
        joint_pattern = arm_cfg.joint_names_expr[0]
        arm_cfg.stiffness = {joint_pattern: 800.0}
        arm_cfg.damping = {joint_pattern: 80.0}
        if args.case == "armature10x":
            arm_cfg.armature = _scaled(arm_cfg.armature, 10.0)

        env = gym.make(args.task, cfg=env_cfg)
        u = env.unwrapped
        robot = u.robot
        arm_ids = list(u._arm_joint_ids)

        def _implicit_apply_action() -> None:
            robot.set_joint_position_target_index(target=u._joint_pos_target, joint_ids=arm_ids)

        u._apply_action = _implicit_apply_action
        env.reset(seed=42)
        parameters = _dump_effective_parameters(robot, arm_ids, list(u._arm_link_ids))
        scene_alignment = _dump_scene_alignment(env)
        hold = _run_hold(env, robot, arm_ids) if args.hold else None
        result = {
            "metadata": {
                "task": args.task,
                "case": args.case,
                "device": args.device or "cuda:0",
                "gui": args.gui,
                "hold_requested": args.hold,
            },
            "parameters": parameters,
            "scene_alignment": scene_alignment,
            "hold": hold,
        }
        output = args.output or Path(f"logs/workaround_b_round2/{args.case}.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"[INFO] wrote {output}")
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
