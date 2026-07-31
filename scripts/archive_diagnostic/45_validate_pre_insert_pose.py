#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
# /home/gtk/rj45_newton_insertion/TRACK_EXAMPLE/exp3.txt
"""Validate the exp3-seeded pre-insert pose and a world -Z descent in Isaac Lab GUI."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--ik-json", type=Path, default=Path("logs/offline_ik_pre_insert.json"))
parser.add_argument("--output", type=Path, default=Path("logs/pre_insert_sim_validation.json"))
parser.add_argument("--csv", type=Path, default=Path("logs/pre_insert_descent_trace.csv"))
parser.add_argument("--descent-steps", type=int, default=30)
parser.add_argument("--gui", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

if args.gui:
    os.environ["HEADLESS"] = "0"
    os.environ["LIVESTREAM"] = "0"
    args.visualizer = ["kit"]
    args.visualizer_explicit = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import rj45_newton.tasks.rj45_insert  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rj45_newton.tasks.rj45_insert.constants import INSERTION_AXIS_W, PLUG_TIP_AXIS_LOCAL  # noqa: E402
from rj45_newton.utils.quaternion import quat_rotate_wxyz, quat_xyzw_to_wxyz  # noqa: E402


def _axis_error_deg(axis: torch.Tensor, target: torch.Tensor) -> float:
    axis = axis / torch.clamp(torch.linalg.norm(axis), min=1.0e-12)
    target = target / torch.clamp(torch.linalg.norm(target), min=1.0e-12)
    cosine = torch.clamp(torch.dot(axis, target), -1.0, 1.0)
    return float(torch.rad2deg(torch.acos(cosine)).detach().cpu())


def _sync_controller_after_joint_write(u, q_arm: torch.Tensor) -> None:
    u._joint_pos_target[:] = q_arm
    u._last_q_target[:] = q_arm
    u._last_q_error[:] = 0.0
    plug_pos, plug_quat = u._plug_pose_w()
    u._pose_target_pos[:] = plug_pos
    u._pose_target_quat[:] = plug_quat
    u._pose_target_update_pending = False


def _read_state(u, socket_pos: torch.Tensor, step: int) -> dict:
    plug_pos = u.robot.data.body_link_pos_w.torch[0, u._plug_body_id].detach().clone()
    plug_quat_xyzw = u.robot.data.body_link_quat_w.torch[0, u._plug_body_id].detach().clone()
    tip_local = torch.tensor(PLUG_TIP_AXIS_LOCAL, device=u.device, dtype=plug_pos.dtype)
    insertion_axis = torch.tensor(INSERTION_AXIS_W, device=u.device, dtype=plug_pos.dtype)
    tip_axis_w = quat_rotate_wxyz(quat_xyzw_to_wxyz(plug_quat_xyzw).unsqueeze(0), tip_local)[0]
    contact_force = float(u._contact_force_norm[0].detach().cpu())
    distance = float(torch.linalg.norm(plug_pos - socket_pos).detach().cpu())
    depth = float((socket_pos[2] - plug_pos[2]).detach().cpu())
    return {
        "step": int(step),
        "plug_position_w_m": plug_pos.detach().cpu().tolist(),
        "plug_quaternion_xyzw": plug_quat_xyzw.detach().cpu().tolist(),
        "plug_tip_axis_w": tip_axis_w.detach().cpu().tolist(),
        "axis_error_deg": _axis_error_deg(tip_axis_w, insertion_axis),
        "socket_distance_m": distance,
        # Above the mouth is negative; crossing into the socket is positive.
        "insertion_depth_m": depth,
        "contact_force_n": contact_force,
    }


def main() -> None:
    ik_result = json.loads(args.ik_json.read_text(encoding="utf-8"))
    if not ik_result.get("passed", False):
        raise RuntimeError(f"Refusing sim validation because offline IK did not pass: {args.ik_json}")

    device = args.device or "cuda:0"
    env_cfg = parse_env_cfg(args.task, device=device, num_envs=1)
    required_steps = int(args.descent_steps) + 20
    env_step_s = float(env_cfg.sim.dt) * float(env_cfg.decimation)
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), required_steps * env_step_s + 1.0)
    env = gym.make(args.task, cfg=env_cfg)
    rows: list[dict] = []
    try:
        print("[VALIDATE] environment created; resetting", flush=True)
        env.reset(seed=42)
        print("[VALIDATE] reset complete; writing IK joint state", flush=True)
        u = env.unwrapped
        q_arm = torch.tensor(
            ik_result["joint_angles_rad"], device=u.device, dtype=u.robot.data.joint_pos.torch.dtype
        ).view(1, -1)
        u.robot.write_joint_state_to_sim_index(
            position=q_arm,
            velocity=torch.zeros_like(q_arm),
            joint_ids=u._arm_joint_ids,
        )
        print("[VALIDATE] joint state written; forwarding simulation", flush=True)
        u.scene.write_data_to_sim()
        u.sim.forward()
        u.scene.update(0.0)
        print("[VALIDATE] forward complete; synchronizing controller", flush=True)
        _sync_controller_after_joint_write(u, q_arm)

        socket_pos = u._socket_pos_w[0].detach().clone()
        reset_row = _read_state(u, socket_pos, step=0)
        print(f"[VALIDATE] runtime reset row: {reset_row}", flush=True)
        rows.append(reset_row)
        predicted_pos = torch.tensor(
            ik_result["plug_position_w_m"], device=u.device, dtype=socket_pos.dtype
        )
        placement_error_m = float(
            torch.linalg.norm(
                torch.tensor(reset_row["plug_position_w_m"], device=u.device, dtype=socket_pos.dtype)
                - predicted_pos
            ).detach().cpu()
        )

        action = torch.tensor(
            [[0.0, 0.0, -1.0, 0.0, 0.0, 0.0]], device=u.device, dtype=torch.float32
        )
        finite = True
        for step in range(1, int(args.descent_steps) + 1):
            observation, reward, terminated, truncated, _ = env.step(action)
            row = _read_state(u, socket_pos, step)
            rows.append(row)
            tensors = [reward, terminated, truncated, *observation.values()]
            finite = finite and all(bool(torch.isfinite(value).all().item()) for value in tensors)
            finite = finite and all(
                math.isfinite(value)
                for value in (
                    row["socket_distance_m"],
                    row["insertion_depth_m"],
                    row["contact_force_n"],
                    row["axis_error_deg"],
                )
            )
            print(
                f"[DESCENT] step={step:02d} depth={row['insertion_depth_m']*1000.0:+.3f}mm "
                f"distance={row['socket_distance_m']*1000.0:.3f}mm "
                f"force={row['contact_force_n']:.3f}N axis={row['axis_error_deg']:.3f}deg"
            )

        depths = [float(row["insertion_depth_m"]) for row in rows]
        forces = [float(row["contact_force_n"]) for row in rows]
        distances = [float(row["socket_distance_m"]) for row in rows]
        reset_ok = reset_row["socket_distance_m"] <= 0.012 and reset_row["axis_error_deg"] < 3.0
        placement_ok = placement_error_m <= 0.005
        depth_crossed = depths[0] < 0.0 and max(depths[1:]) > 0.0
        force_ok = max(forces) > 5.0
        acceptance = {
            "reset_within_12mm_and_axis_lt_3deg": bool(reset_ok),
            "offline_fk_runtime_position_error_le_5mm": bool(placement_ok),
            "depth_crossed_negative_to_positive": bool(depth_crossed),
            "contact_force_gt_5n": bool(force_ok),
            "finite": bool(finite),
        }
        result = {
            "task": args.task,
            "ik_json": str(args.ik_json),
            "joint_angles_rad": q_arm[0].detach().cpu().tolist(),
            "socket_position_w_m": socket_pos.detach().cpu().tolist(),
            "offline_predicted_plug_position_w_m": ik_result["plug_position_w_m"],
            "runtime_reset": reset_row,
            "offline_fk_runtime_position_error_m": placement_error_m,
            "minimum_socket_distance_m": min(distances),
            "initial_insertion_depth_m": depths[0],
            "maximum_insertion_depth_m": max(depths),
            "maximum_contact_force_n": max(forces),
            "acceptance": acceptance,
            "passed": all(acceptance.values()),
            "trace": rows,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=(
                    "step",
                    "plug_x_m",
                    "plug_y_m",
                    "plug_z_m",
                    "socket_distance_m",
                    "insertion_depth_m",
                    "contact_force_n",
                    "axis_error_deg",
                ),
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        "step": row["step"],
                        "plug_x_m": row["plug_position_w_m"][0],
                        "plug_y_m": row["plug_position_w_m"][1],
                        "plug_z_m": row["plug_position_w_m"][2],
                        "socket_distance_m": row["socket_distance_m"],
                        "insertion_depth_m": row["insertion_depth_m"],
                        "contact_force_n": row["contact_force_n"],
                        "axis_error_deg": row["axis_error_deg"],
                    }
                )

        print(f"SIM_PRE_INSERT_ACCEPTANCE = {acceptance}")
        print(f"SIM_PRE_INSERT_PASS = {result['passed']}")
        print(f"[INFO] wrote {args.output}")
        print(f"[INFO] wrote {args.csv}")
        if not result["passed"]:
            raise SystemExit(2)
    except Exception as error:
        print(f"[VALIDATE_ERROR] {type(error).__name__}: {error}", flush=True)
        raise
    finally:
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
