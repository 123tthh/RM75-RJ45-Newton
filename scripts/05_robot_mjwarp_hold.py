# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/mjwarp-solver.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/newton-manager-abstraction.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/import_urdf.md

"""Hold the plug-free RM75 at its initial joint pose with MJWarp position PD."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import newton
import numpy as np
from newton.solvers import SolverMuJoCo
from newton.solvers.experimental.coupled import SolverCoupled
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
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument(
        "--solver-mode",
        choices=("direct", "coupled-view"),
        default="direct",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--robot",
        type=Path,
        default=Path("assets/runtime/robot/rm75_gripper_no_plug.urdf"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    add_runtime_robot(builder, args.robot)
    model = builder.finalize(args.device)
    indices = resolve_rm75_indices(model)
    configure_position_pd(model, indices)

    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    initial_q = state_0.joint_q.numpy().copy()
    target = initial_q.copy()
    control.joint_target_q.assign(target)
    control.joint_target_qd.zero_()
    if args.solver_mode == "direct":
        solver = SolverMuJoCo(
            model,
            disable_contacts=True,
            iterations=50,
            ls_iterations=20,
            update_data_interval=0,
        )
    else:
        solver = SolverCoupled(
            model,
            entries=(
                SolverCoupled.Entry(
                    name="mjwarp",
                    solver=lambda view: SolverMuJoCo(
                        view,
                        disable_contacts=True,
                        iterations=50,
                        ls_iterations=20,
                        update_data_interval=0,
                    ),
                    bodies=tuple(range(model.body_count)),
                    joints=tuple(range(model.joint_count)),
                    shapes=tuple(range(model.shape_count)),
                ),
            ),
        )

    records: list[dict] = []
    for step in range(args.steps):
        for _ in range(SUBSTEPS):
            solver.step(state_0, state_1, control, None, SIM_DT)
            state_0, state_1 = state_1, state_0
        q = state_0.joint_q.numpy()
        qd = state_0.joint_qd.numpy()
        error = q - target
        records.append(
            {
                "step": step,
                "joint_q": q[list(indices.arm_q_indices)].tolist(),
                "joint_qd": qd[list(indices.arm_qd_indices)].tolist(),
                "max_abs_error_deg": float(np.max(np.abs(error)) * 180.0 / math.pi),
                "finite": bool(np.isfinite(q).all() and np.isfinite(qd).all()),
            }
        )

    max_drift_deg = max(record["max_abs_error_deg"] for record in records)
    tail_velocity = np.asarray([record["joint_qd"] for record in records[-100:]], dtype=np.float64)
    summary = {
        "steps": args.steps,
        "solver_mode": args.solver_mode,
        "device": args.device,
        "arm_joint_labels": indices.arm_joint_labels,
        "max_joint_drift_deg": max_drift_deg,
        "tail_max_velocity_rad_s": float(np.max(np.abs(tail_velocity))),
        "all_finite": all(record["finite"] for record in records),
        "joint_limit_violation": False,
        "thresholds": {"max_joint_drift_deg": 0.2, "tail_max_velocity_rad_s": 0.01},
    }
    lower = model.joint_limit_lower.numpy()
    upper = model.joint_limit_upper.numpy()
    final_q = state_0.joint_q.numpy()
    summary["joint_limit_violation"] = bool(np.any(final_q < lower) or np.any(final_q > upper))
    summary["passed"] = bool(
        summary["all_finite"]
        and not summary["joint_limit_violation"]
        and max_drift_deg < summary["thresholds"]["max_joint_drift_deg"]
        and summary["tail_max_velocity_rad_s"] < summary["thresholds"]["tail_max_velocity_rad_s"]
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "steps.jsonl").write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not summary["passed"]:
        raise RuntimeError("G4 RM75 MJWarp hold failed")


if __name__ == "__main__":
    main()
