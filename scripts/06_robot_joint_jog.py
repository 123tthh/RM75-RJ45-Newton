# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/mjwarp-solver.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/newton-manager-abstraction.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/import_urdf.md

"""Jog RM75 J1-J7 through +delta, zero, -delta, zero under MJWarp PD."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import newton
import numpy as np
from newton.solvers import SolverMuJoCo
from rm75_rj45_coupled.assets.robot_loader import (
    add_runtime_robot,
    configure_position_pd,
    resolve_rm75_indices,
)


SUBSTEPS = 6
SIM_DT = 1.0 / 360.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--delta-deg", type=float, default=2.0)
    parser.add_argument("--settle-steps", type=int, default=60)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--robot",
        type=Path,
        default=Path("assets/runtime/robot/rm75_gripper_no_plug.urdf"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    delta = math.radians(args.delta_deg)
    if delta <= 0.0 or args.settle_steps < 20:
        raise ValueError("delta must be positive and settle-steps must be at least 20")

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    add_runtime_robot(builder, args.robot)
    model = builder.finalize(args.device)
    indices = resolve_rm75_indices(model)
    configure_position_pd(model, indices)
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    zero_target = state_0.joint_q.numpy().copy()
    target = zero_target.copy()
    control.joint_target_q.assign(target)
    control.joint_target_qd.zero_()
    solver = SolverMuJoCo(
        model,
        disable_contacts=True,
        iterations=50,
        ls_iterations=20,
        update_data_interval=0,
    )

    waypoint_values = (delta, 0.0, -delta, 0.0)
    waypoint_names = ("positive", "zero_after_positive", "negative", "zero_after_negative")
    results: list[dict] = []
    all_samples: list[dict] = []
    zero_tool_poses: list[np.ndarray] = []
    for arm_number, q_index in enumerate(indices.arm_q_indices, start=1):
        for waypoint_name, value in zip(waypoint_names, waypoint_values, strict=True):
            target[:] = zero_target
            target[q_index] = zero_target[q_index] + value
            control.joint_target_q.assign(target)
            tail: list[float] = []
            for local_step in range(args.settle_steps):
                for _ in range(SUBSTEPS):
                    solver.step(state_0, state_1, control, None, SIM_DT)
                    state_0, state_1 = state_1, state_0
                q = state_0.joint_q.numpy()
                qd = state_0.joint_qd.numpy()
                if local_step >= args.settle_steps - 15:
                    tail.append(float(q[q_index]))
                all_samples.append(
                    {
                        "joint": arm_number,
                        "waypoint": waypoint_name,
                        "local_step": local_step,
                        "q_rad": float(q[q_index]),
                        "qd_rad_s": float(qd[indices.arm_qd_indices[arm_number - 1]]),
                    }
                )
            final_q = state_0.joint_q.numpy()
            final_value = float(final_q[q_index])
            error_deg = float(abs(final_value - target[q_index]) * 180.0 / math.pi)
            record = {
                "joint": arm_number,
                "waypoint": waypoint_name,
                "target_deg": float((target[q_index] - zero_target[q_index]) * 180.0 / math.pi),
                "final_deg": float((final_value - zero_target[q_index]) * 180.0 / math.pi),
                "error_deg": error_deg,
                "tail_std_deg": float(np.std(tail) * 180.0 / math.pi),
                "finite": bool(np.isfinite(final_q).all()),
            }
            results.append(record)
            if waypoint_name.startswith("zero_"):
                zero_tool_poses.append(state_0.body_q.numpy()[indices.tool_body_id].copy())

    direction_ok = all(
        (record["waypoint"] != "positive" or record["final_deg"] > 0.5 * args.delta_deg)
        and (record["waypoint"] != "negative" or record["final_deg"] < -0.5 * args.delta_deg)
        for record in results
    )
    lower = model.joint_limit_lower.numpy()
    upper = model.joint_limit_upper.numpy()
    final_q = state_0.joint_q.numpy()
    zero_pose_pairs = [
        np.max(np.abs(zero_tool_poses[index] - zero_tool_poses[index + 1]))
        for index in range(0, len(zero_tool_poses), 2)
    ]
    summary = {
        "device": args.device,
        "delta_deg": args.delta_deg,
        "settle_steps": args.settle_steps,
        "arm_joint_labels": indices.arm_joint_labels,
        "waypoints": results,
        "direction_ok": direction_ok,
        "all_finite": all(record["finite"] for record in results),
        "max_terminal_error_deg": float(max(record["error_deg"] for record in results)),
        "max_tail_std_deg": float(max(record["tail_std_deg"] for record in results)),
        "max_zero_return_tool_pose_abs_error": float(max(zero_pose_pairs, default=0.0)),
        "joint_limit_violation": bool(np.any(final_q < lower) or np.any(final_q > upper)),
        "thresholds": {
            "max_terminal_error_deg": 0.25,
            "max_tail_std_deg": 0.05,
            "max_zero_return_tool_pose_abs_error": 1.0e-3,
        },
    }
    summary["passed"] = bool(
        summary["direction_ok"]
        and summary["all_finite"]
        and not summary["joint_limit_violation"]
        and summary["max_terminal_error_deg"] <= summary["thresholds"]["max_terminal_error_deg"]
        and summary["max_tail_std_deg"] <= summary["thresholds"]["max_tail_std_deg"]
        and summary["max_zero_return_tool_pose_abs_error"]
        <= summary["thresholds"]["max_zero_return_tool_pose_abs_error"]
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "steps.jsonl").write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in all_samples),
        encoding="utf-8",
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not summary["passed"]:
        raise RuntimeError("G4 RM75 joint jog failed")


if __name__ == "__main__":
    main()
