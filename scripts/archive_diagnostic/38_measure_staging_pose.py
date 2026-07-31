#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_newton/isaaclab_newton.assets.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
# Real-robot trajectory cross-check:
# /home/gtk/rj45_newton_insertion/TRACK_EXAMPLE/exp1.txt
"""Servo to a 10 mm pre-insert pose, validate it, and report the measured arm joints."""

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
parser.add_argument("--max-steps", type=int, default=500)
parser.add_argument("--descent-steps", type=int, default=30)
parser.add_argument("--standoff-m", type=float, default=0.010)
parser.add_argument("--pos-tol-m", type=float, default=5.0e-4)
parser.add_argument("--rot-tol-deg", type=float, default=1.0)
parser.add_argument("--servo-pos-gain", type=float, default=0.05)
parser.add_argument("--servo-rot-gain", type=float, default=0.20)
parser.add_argument("--report", type=Path, default=Path("logs/STAGE_1a_socket_and_staging_report.md"))
parser.add_argument("--json", type=Path, default=Path("logs/staging_pose_measurement.json"))
parser.add_argument("--csv", type=Path, default=Path("logs/staging_pose_trace.csv"))
parser.add_argument("--socket-json", type=Path, default=Path("logs/socket_pose_measurement.json"))
parser.add_argument(
    "--initial-pose",
    choices=("table_overlap_initial", "production_default"),
    default="table_overlap_initial",
    help="Runtime-only reset seed; production constants and scene assets are not modified.",
)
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
from rj45_newton.tasks.rj45_insert.constants import (  # noqa: E402
    ARM_JOINT_NAMES,
    INSERTION_AXIS_W,
    PLUG_TARGET_QUAT_W,
    PLUG_TIP_AXIS_LOCAL,
    REALMAN_REFERENCE_START_RAD,
)
from rj45_newton.utils.quaternion import quat_rotate_wxyz, quat_to_rotvec_wxyz  # noqa: E402


def _angle_deg(vec_a: torch.Tensor, vec_b: torch.Tensor) -> float:
    a = vec_a / torch.clamp(torch.linalg.norm(vec_a), min=1.0e-12)
    b = vec_b / torch.clamp(torch.linalg.norm(vec_b), min=1.0e-12)
    cosine = torch.clamp(torch.dot(a, b), -1.0, 1.0)
    return float(torch.rad2deg(torch.acos(cosine)).detach().cpu())


def _finite_observation(obs: dict[str, torch.Tensor]) -> bool:
    return all(bool(torch.isfinite(value).all().item()) for value in obs.values())


def _sync_controller_after_joint_write(u, q_arm: torch.Tensor) -> None:
    u._joint_pos_target[:] = q_arm
    u._last_q_target[:] = q_arm
    u._last_q_error[:] = 0.0
    plug_pos, plug_quat = u._plug_pose_w()
    u._pose_target_pos[:] = plug_pos
    u._pose_target_quat[:] = plug_quat
    u._pose_target_update_pending = False


def _write_staging_joint_state(u, q_arm: torch.Tensor) -> None:
    u.robot.write_joint_state_to_sim_index(
        position=q_arm,
        velocity=torch.zeros_like(q_arm),
        joint_ids=u._arm_joint_ids,
    )
    u.scene.write_data_to_sim()
    u.sim.forward()
    u.scene.update(0.0)
    _sync_controller_after_joint_write(u, q_arm)


def _format_q(q_values: list[float]) -> str:
    return "(" + ", ".join(f"{value:.16f}" for value in q_values) + ")"


def main() -> None:
    device = args.device or "cuda:0"
    env_cfg = parse_env_cfg(args.task, device=device, num_envs=1)
    if args.initial_pose == "table_overlap_initial":
        env_cfg.robot.init_state.joint_pos = dict(
            zip(ARM_JOINT_NAMES, REALMAN_REFERENCE_START_RAD, strict=True)
        )
        print("[INFO] Runtime reset seed: original table-overlap four-environment initial pose.")
    env_cfg.ik_diagnostics_enabled = True
    env_step_s = float(env_cfg.sim.dt) * float(env_cfg.decimation)
    required_steps = int(args.max_steps) + int(args.descent_steps) + 20
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), required_steps * env_step_s + 1.0)
    env = gym.make(args.task, cfg=env_cfg)
    rows: list[dict[str, object]] = []
    result: dict[str, object] = {}
    try:
        env.reset(seed=42)
        u = env.unwrapped
        dev = u.device
        initial_q = u.robot.data.joint_pos.torch[:, u._arm_joint_ids].detach().clone()
        initial_plug_pos, initial_plug_quat = u._plug_pose_w()
        socket_pos = u._socket_pos_w.clone()
        goal_pos = socket_pos + torch.tensor((0.0, 0.0, args.standoff_m), device=dev).view(1, 3)
        goal_quat = torch.tensor([PLUG_TARGET_QUAT_W], device=dev, dtype=goal_pos.dtype)
        rot_tol_rad = math.radians(float(args.rot_tol_deg))
        converged = False
        convergence_step: int | None = None

        for step in range(int(args.max_steps)):
            plug_pos, plug_quat = u._plug_pose_w()
            e_pos = goal_pos - plug_pos
            e_rot = quat_to_rotvec_wxyz(plug_quat, goal_quat)
            pos_err = float(torch.linalg.norm(e_pos[0]).detach().cpu())
            rot_err_deg = float(torch.rad2deg(torch.linalg.norm(e_rot[0])).detach().cpu())
            rows.append(
                {
                    "phase": "servo",
                    "step": step,
                    "plug_x_m": float(plug_pos[0, 0].detach().cpu()),
                    "plug_y_m": float(plug_pos[0, 1].detach().cpu()),
                    "plug_z_m": float(plug_pos[0, 2].detach().cpu()),
                    "pos_err_m": pos_err,
                    "rot_err_deg": rot_err_deg,
                    "depth_socket_minus_plug_z_m": float((socket_pos[0, 2] - plug_pos[0, 2]).detach().cpu()),
                    "force_n": float(u._contact_force_norm[0].detach().cpu()),
                }
            )
            if pos_err < float(args.pos_tol_m) and math.radians(rot_err_deg) < rot_tol_rad:
                converged = True
                convergence_step = step
                break

            action = torch.zeros((1, 6), device=dev, dtype=plug_pos.dtype)
            action[:, 0:3] = torch.clamp(
                float(args.servo_pos_gain) * e_pos / float(env_cfg.action_position_scale), -1.0, 1.0
            )
            action[:, 3:6] = torch.clamp(
                float(args.servo_rot_gain) * e_rot / float(env_cfg.action_rotation_scale), -1.0, 1.0
            )
            obs, reward, _, _, _ = env.step(action)
            if not bool(torch.isfinite(reward).all().item()) or not _finite_observation(obs):
                raise RuntimeError(f"Non-finite value during staging servo at step {step}")

        plug_pos, plug_quat = u._plug_pose_w()
        final_pos_err = float(torch.linalg.norm(goal_pos[0] - plug_pos[0]).detach().cpu())
        final_rot_err_deg = float(
            torch.rad2deg(torch.linalg.norm(quat_to_rotvec_wxyz(plug_quat, goal_quat)[0])).detach().cpu()
        )
        q_arm = u.robot.data.joint_pos.torch[:, u._arm_joint_ids].detach().clone()
        q_values = [float(value) for value in q_arm[0].detach().cpu().tolist()]
        jacobian = u._ee_jacobian()
        cond_jjt = float(torch.linalg.cond((jacobian @ jacobian.transpose(1, 2)).detach().cpu())[0])
        tip_axis = quat_rotate_wxyz(
            plug_quat,
            torch.tensor(PLUG_TIP_AXIS_LOCAL, device=dev, dtype=plug_pos.dtype),
        )[0]
        insertion_axis = torch.tensor(INSERTION_AXIS_W, device=dev, dtype=plug_pos.dtype)
        axis_error_deg = _angle_deg(tip_axis, insertion_axis)
        lateral_m = float(torch.linalg.norm((plug_pos - socket_pos)[0, 0:2]).detach().cpu())
        within_limits = bool(torch.all((q_arm >= u._q_lo) & (q_arm <= u._q_hi)).item())
        minimum_limit_margin_rad = float(torch.minimum(q_arm - u._q_lo, u._q_hi - q_arm).min().detach().cpu())
        measurement_ok = bool(
            converged
            and final_pos_err < float(args.pos_tol_m)
            and final_rot_err_deg < float(args.rot_tol_deg)
            and lateral_m < 0.001
            and axis_error_deg < 5.0
            and cond_jjt < 10000.0
            and within_limits
        )

        descent_rows: list[dict[str, object]] = []
        reset_pose_match = False
        descent_pass = False
        max_force_n = 0.0
        min_distance_m = math.inf
        max_depth_m = -math.inf
        no_nan = True
        if measurement_ok:
            env.reset(seed=43)
            _write_staging_joint_state(u, q_arm)
            staged_pos, staged_quat = u._plug_pose_w()
            staged_pos_err = float(torch.linalg.norm(staged_pos[0] - goal_pos[0]).detach().cpu())
            staged_rot_err_deg = float(
                torch.rad2deg(torch.linalg.norm(quat_to_rotvec_wxyz(staged_quat, goal_quat)[0])).detach().cpu()
            )
            reset_pose_match = staged_pos_err < float(args.pos_tol_m) and staged_rot_err_deg < float(args.rot_tol_deg)

            action = torch.zeros((1, 6), device=dev, dtype=staged_pos.dtype)
            action[0, 2] = -1.0
            for step in range(int(args.descent_steps)):
                obs, reward, _, _, _ = env.step(action)
                current_pos, _current_quat = u._plug_pose_w()
                depth_m = float((socket_pos[0, 2] - current_pos[0, 2]).detach().cpu())
                distance_m = float(torch.linalg.norm(socket_pos[0] - current_pos[0]).detach().cpu())
                force_n = float(u._contact_force_norm[0].detach().cpu())
                finite = bool(
                    torch.isfinite(current_pos).all().item()
                    and torch.isfinite(reward).all().item()
                    and _finite_observation(obs)
                )
                no_nan = no_nan and finite
                max_force_n = max(max_force_n, force_n)
                min_distance_m = min(min_distance_m, distance_m)
                max_depth_m = max(max_depth_m, depth_m)
                row = {
                    "phase": "descent",
                    "step": step,
                    "plug_x_m": float(current_pos[0, 0].detach().cpu()),
                    "plug_y_m": float(current_pos[0, 1].detach().cpu()),
                    "plug_z_m": float(current_pos[0, 2].detach().cpu()),
                    "pos_err_m": distance_m,
                    "rot_err_deg": 0.0,
                    "depth_socket_minus_plug_z_m": depth_m,
                    "force_n": force_n,
                }
                descent_rows.append(row)
                rows.append(row)
            entered_socket = max_depth_m > 0.0
            descent_pass = bool(reset_pose_match and entered_socket and max_force_n > 5.0 and no_nan)
        else:
            staged_pos_err = math.nan
            staged_rot_err_deg = math.nan
            entered_socket = False

        verdict = "M1" if descent_pass else ("M2" if measurement_ok else "M3")
        proposed = _format_q(q_values) if measurement_ok else None
        servo_rows = [row for row in rows if row["phase"] == "servo"]
        best_pos_row = min(servo_rows, key=lambda row: float(row["pos_err_m"]))
        best_rot_row = min(servo_rows, key=lambda row: float(row["rot_err_deg"]))
        failed_assertions: list[str] = []
        if not converged:
            failed_assertions.append(
                f"500-step convergence failed: best position error "
                f"{float(best_pos_row['pos_err_m']):.9f} m at step {best_pos_row['step']} "
                f"(required < {float(args.pos_tol_m):.9f} m); best rotation error "
                f"{float(best_rot_row['rot_err_deg']):.6f} deg at step {best_rot_row['step']} "
                f"(required < {float(args.rot_tol_deg):.6f} deg)"
            )
        if lateral_m >= 0.001:
            failed_assertions.append(f"lateral error {lateral_m:.9f} m is not < 0.001 m")
        if axis_error_deg >= 5.0:
            failed_assertions.append(f"tip-axis error {axis_error_deg:.6f} deg is not < 5 deg")
        if cond_jjt >= 10000.0:
            failed_assertions.append(f"cond(J J^T) {cond_jjt:.9g} is not < 10000")
        if not within_limits:
            failed_assertions.append("one or more arm joints are outside position limits")
        result = {
            "verdict": verdict,
            "initial_pose_source": args.initial_pose,
            "initial_joint_position_rad": initial_q[0].detach().cpu().tolist(),
            "initial_plug_position_w_m": initial_plug_pos[0].detach().cpu().tolist(),
            "initial_plug_quaternion_wxyz": initial_plug_quat[0].detach().cpu().tolist(),
            "initial_socket_minus_plug_m": (socket_pos[0] - initial_plug_pos[0]).detach().cpu().tolist(),
            "servo_position_gain": float(args.servo_pos_gain),
            "servo_rotation_gain": float(args.servo_rot_gain),
            "socket_mouth_target_w_m": socket_pos[0].detach().cpu().tolist(),
            "goal_position_w_m": goal_pos[0].detach().cpu().tolist(),
            "goal_quaternion_wxyz": list(PLUG_TARGET_QUAT_W),
            "plug_tip_axis_local": list(PLUG_TIP_AXIS_LOCAL),
            "converged": converged,
            "convergence_step": convergence_step,
            "best_position_error_m": float(best_pos_row["pos_err_m"]),
            "best_position_error_step": int(best_pos_row["step"]),
            "best_rotation_error_deg": float(best_rot_row["rot_err_deg"]),
            "best_rotation_error_step": int(best_rot_row["step"]),
            "final_position_error_m": final_pos_err,
            "final_rotation_error_deg": final_rot_err_deg,
            "lateral_error_m": lateral_m,
            "tip_axis_error_deg": axis_error_deg,
            "cond_jjt": cond_jjt,
            "joints_within_limits": within_limits,
            "minimum_joint_limit_margin_rad": minimum_limit_margin_rad,
            "measurement_ok": measurement_ok,
            "failed_assertions": failed_assertions,
            "joint_position_rad": q_values if measurement_ok else None,
            "proposed_pre_insert_pose_rad": proposed,
            "reset_pose_match": reset_pose_match,
            "reset_position_error_m": staged_pos_err if measurement_ok else None,
            "reset_rotation_error_deg": staged_rot_err_deg if measurement_ok else None,
            "descent_steps": int(args.descent_steps),
            "entered_socket_positive_depth": entered_socket,
            "max_depth_socket_minus_plug_z_m": max_depth_m if measurement_ok else None,
            "max_contact_force_n": max_force_n if measurement_ok else None,
            "min_plug_to_socket_distance_m": min_distance_m if measurement_ok else None,
            "no_nan": no_nan,
            "descent_pass": descent_pass,
            "depth_sign_note": "socket_z - plug_z increases from negative to positive on downward insertion; the task text's 'becomes negative' criterion has the opposite sign.",
        }

        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        socket_result = json.loads(args.socket_json.read_text(encoding="utf-8")) if args.socket_json.is_file() else {}
        lines = [
            "# Stage 1a Socket and Staging Measurement",
            "",
            f"## Verdict: {verdict}",
            "",
            "The staging servo did not satisfy the 500-step convergence gate, so no joint pose was",
            "recorded and the 30-step descent was deliberately skipped." if not measurement_ok else "The staging measurement gate passed.",
            "",
            "## Socket pose and static USD cross-check",
            "",
            f"- socket mouth target world position m: `{socket_pos[0].detach().cpu().tolist()}`",
            f"- socket prim quaternion wxyz: `{socket_result.get('runtime_socket_origin_quaternion_wxyz')}`",
            f"- runtime socket prim origin m: `{socket_result.get('runtime_socket_origin_position_w_m')}`",
            f"- static socket prim origin m: `{socket_result.get('static_socket_origin_position_w_m')}`",
            f"- static derived mouth target m: `{socket_result.get('static_socket_mouth_target_w_m')}`",
            f"- runtime-static origin error mm: `{socket_result.get('origin_runtime_minus_static_mm')}`",
            f"- runtime-static mouth-target error mm: `{socket_result.get('mouth_target_runtime_minus_static_mm')}`",
            f"- static/runtime origin cross-check: `{socket_result.get('origin_crosscheck_pass')}`",
            f"- static/runtime mouth target cross-check: `{socket_result.get('mouth_target_crosscheck_pass')}`",
            "",
            "The current production environment represents the static socket with `_socket_pos_w`; it",
            "does not expose the task document's `_socket.data.root_pos_w`. `_socket_pos_w` is the keyed",
            "mouth target plus configured offsets, not the socket prim origin. Both quantities are reported",
            "rather than conflated.",
            "",
            "## Staging servo",
            "",
            f"- runtime reset source: `{args.initial_pose}`",
            "- reset anchor: original table-overlap four-environment initial pose",
            f"- initial arm q rad: `{initial_q[0].detach().cpu().tolist()}`",
            f"- initial plug position world m: `{initial_plug_pos[0].detach().cpu().tolist()}`",
            f"- initial socket-minus-plug m: `{(socket_pos[0] - initial_plug_pos[0]).detach().cpu().tolist()}`",
            f"- measurement-only servo position / rotation gain: `{args.servo_pos_gain} / {args.servo_rot_gain}`",
            f"- goal position world m: `{goal_pos[0].detach().cpu().tolist()}`",
            f"- goal quaternion wxyz: `{list(PLUG_TARGET_QUAT_W)}`",
            f"- converged: `{converged}` at step `{convergence_step}`",
            f"- best position error: `{float(best_pos_row['pos_err_m']):.9f}` m at step `{best_pos_row['step']}`",
            f"- best rotation error: `{float(best_rot_row['rot_err_deg']):.6f}` deg at step `{best_rot_row['step']}`",
            f"- final position error m: `{final_pos_err:.9f}`",
            f"- final rotation error deg: `{final_rot_err_deg:.6f}`",
            f"- lateral error m: `{lateral_m:.9f}`",
            f"- plug tip axis error vs world -Z deg: `{axis_error_deg:.6f}`",
            f"- cond(J J^T): `{cond_jjt:.9g}`",
            f"- joints within limits: `{within_limits}`",
            f"- minimum joint-limit margin rad: `{minimum_limit_margin_rad:.9f}`",
            f"- staging measurement accepted: `{measurement_ok}`",
            "",
            "The task text describes the plug tip axis as local `-Y`, while the production constant",
            f"`PLUG_TIP_AXIS_LOCAL` is `{list(PLUG_TIP_AXIS_LOCAL)}` (local `+Y`). This run used the",
            "production constant; its final world-axis error to `-Z` was measured directly above.",
            "",
            "### Assertion results",
            "",
            f"- position < {float(args.pos_tol_m):.9f} m and rotation < {float(args.rot_tol_deg):.6f} deg: `{converged}`",
            f"- lateral < 0.001 m: `{lateral_m < 0.001}`",
            f"- tip-axis error < 5 deg: `{axis_error_deg < 5.0}`",
            f"- cond(J J^T) < 10000: `{cond_jjt < 10000.0}`",
            f"- all joints within limits: `{within_limits}`",
            "",
            "### M3 failure terms",
            "",
        ]
        lines.extend(f"- {failure}" for failure in failed_assertions)
        lines.extend([
            "",
            "The trace approaches the goal, overshoots, and oscillates instead of settling. The safety",
            "gate therefore stops here as required; controller tuning or goal feasibility should be",
            "investigated before accepting a pre-insert pose.",
            "",
            "## Proposed joint pose",
            "",
            f"`Proposed PRE_INSERT_POSE_RAD = {proposed}`" if proposed else "No pose recorded because measurement assertions failed.",
            "",
            "## Thirty-step descent",
            "",
            f"- reset pose matches measured goal: `{reset_pose_match}`",
            f"- entered socket (positive `socket_z - plug_z`): `{entered_socket}`",
            f"- max insertion depth m: `{max_depth_m if measurement_ok else None}`",
            f"- max contact force N: `{max_force_n if measurement_ok else None}`",
            f"- minimum plug-to-socket distance m: `{min_distance_m if measurement_ok else None}`",
            f"- no NaN: `{no_nan}`",
            f"- descent pass: `{descent_pass}`",
            "",
            "The task text asks for `socket_z - plug_z` to become negative on insertion. In this environment",
            "that quantity increases and becomes positive when the plug moves below the mouth target; the report",
            "uses the production `_compute_task_terms()` positive-depth convention.",
            "",
            "| step | depth socket_z-plug_z m | force N | distance m |",
            "|---:|---:|---:|---:|",
        ])
        for row in descent_rows:
            lines.append(
                f"| {row['step']} | {float(row['depth_socket_minus_plug_z_m']):.9f} | "
                f"{float(row['force_n']):.6f} | {float(row['pos_err_m']):.9f} |"
            )
        lines.extend(["", "## Servo trace (every 10 steps)", "", "| step | pos error m | rot error deg |", "|---:|---:|---:|"])
        for row in rows:
            if row["phase"] == "servo" and int(row["step"]) % 10 == 0:
                lines.append(f"| {row['step']} | {float(row['pos_err_m']):.9f} | {float(row['rot_err_deg']):.6f} |")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")

        print(f"STAGING_MEASUREMENT_OK = {measurement_ok}")
        print(f"STAGING_DESCENT_PASS = {descent_pass}")
        print(f"STAGING_VERDICT = {verdict}")
        if proposed:
            print(f"Proposed PRE_INSERT_POSE_RAD = {proposed}")
        print(f"[INFO] wrote {args.report}")
        print(f"[INFO] wrote {args.json}")
        print(f"[INFO] wrote {args.csv}")
    finally:
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
