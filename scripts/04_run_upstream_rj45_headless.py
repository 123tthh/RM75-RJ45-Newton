# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/using-vbd-solver.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/newton-manager-abstraction.md
# Upstream code vendored at:
# /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl/assets/vendor/newton_rj45/example_contacts_rj45_plug.py

"""Run the upstream one-way RJ45/VBD architecture without a viewer or gizmo."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any

import newton
import newton.utils
import numpy as np
import warp as wp
from newton.examples.contacts import example_contacts_rj45_plug as upstream
from newton.solvers import SolverVBD
from pxr import Usd


CONTROL_HZ = 60
SUBSTEPS = 6
SIM_DT = 1.0 / (CONTROL_HZ * SUBSTEPS)
INSERTION_TRAVEL_M = 0.025


def smoothstep(value: float) -> float:
    value = min(max(value, 0.0), 1.0)
    return value * value * (3.0 - 2.0 * value)


def max_curvature(positions: np.ndarray) -> float:
    if len(positions) < 3:
        return 0.0
    segments = np.diff(positions, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    valid = lengths > 1.0e-9
    directions = np.zeros_like(segments)
    directions[valid] = segments[valid] / lengths[valid, None]
    dots = np.sum(directions[:-1] * directions[1:], axis=1)
    angles = np.arccos(np.clip(dots, -1.0, 1.0))
    average_lengths = 0.5 * (lengths[:-1] + lengths[1:])
    curvature = np.divide(
        angles,
        average_lengths,
        out=np.zeros_like(angles),
        where=average_lengths > 1.0e-9,
    )
    return float(np.max(curvature, initial=0.0))


class HeadlessRj45Baseline:
    """Faithful upstream VBD topology with deterministic target motion."""

    def __init__(self, usd_path: Path, device: str):
        stage = Usd.Stage.Open(str(usd_path))
        if stage is None:
            raise RuntimeError(f"Could not open {usd_path}")
        socket_mesh, socket_pos = upstream._load_mesh(stage, "/World/Socket")
        plug_mesh, plug_canonical_pos = upstream._load_mesh(stage, "/World/Plug")
        latch_mesh, latch_canonical_pos = upstream._load_mesh(stage, "/World/Latch")

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        SolverVBD.register_custom_attributes(builder, dahl_defaults_enabled=False)
        builder.rigid_gap = 0.005
        builder.add_ground_plane()

        socket_shape = builder.add_shape_mesh(
            -1,
            mesh=socket_mesh,
            xform=wp.transform(socket_pos, wp.quat_identity()),
            cfg=upstream.SHAPE_CFG,
            label="socket",
        )
        plug_pos = wp.vec3(
            plug_canonical_pos[0],
            plug_canonical_pos[1] + upstream.PLUG_Y_OFFSET,
            plug_canonical_pos[2],
        )
        self.plug_body = builder.add_link(xform=wp.transform(plug_pos, wp.quat_identity()), label="plug")
        plug_shape = builder.add_shape_mesh(self.plug_body, mesh=plug_mesh, cfg=upstream.SHAPE_CFG, label="plug")

        latch_pos = wp.vec3(
            latch_canonical_pos[0],
            latch_canonical_pos[1] + upstream.PLUG_Y_OFFSET,
            latch_canonical_pos[2],
        )
        self.latch_body = builder.add_link(xform=wp.transform(latch_pos, wp.quat_identity()), label="latch")
        latch_shape = builder.add_shape_mesh(
            self.latch_body,
            mesh=latch_mesh,
            cfg=upstream.SHAPE_CFG,
            label="latch",
        )
        connector_shapes = (socket_shape, plug_shape, latch_shape)

        joint_dof = newton.ModelBuilder.JointDofConfig
        plug_joint = builder.add_joint_d6(
            parent=-1,
            child=self.plug_body,
            linear_axes=(
                joint_dof(axis=(1.0, 0.0, 0.0)),
                joint_dof(axis=(0.0, 1.0, 0.0)),
                joint_dof(axis=(0.0, 0.0, 1.0)),
            ),
            angular_axes=None,
            parent_xform=wp.transform(plug_pos, wp.quat_identity()),
            child_xform=wp.transform_identity(),
            label="plug_d6",
            custom_attributes={"vbd:joint_is_hard": 0},
        )
        self.latch_joint = builder.add_joint_revolute(
            parent=self.plug_body,
            child=self.latch_body,
            axis=(-1.0, 0.0, 0.0),
            parent_xform=wp.transform(latch_canonical_pos - plug_canonical_pos, wp.quat_identity()),
            child_xform=wp.transform_identity(),
            target_ke=upstream.LATCH_SPRING_KE,
            target_kd=upstream.LATCH_SPRING_KD,
            limit_lower=upstream.LATCH_LIMIT_LOWER,
            limit_upper=upstream.LATCH_LIMIT_UPPER,
            limit_kd=upstream.LATCH_LIMIT_KD,
            label="latch_revolute",
            collision_filter_parent=True,
            custom_attributes={"vbd:joint_is_hard": 0},
        )
        builder.add_articulation([plug_joint, self.latch_joint], label="connector")

        cable_points = upstream._load_cable_centerline(stage)
        cable_quaternions = newton.utils.create_parallel_transport_cable_quaternions(cable_points)
        self.rod_bodies, self.cable_joints = builder.add_rod(
            positions=cable_points,
            quaternions=cable_quaternions,
            radius=upstream.CABLE_RADIUS,
            cfg=dataclasses.replace(
                builder.default_shape_cfg,
                ke=upstream.CONTACT_KE,
                kd=upstream.CONTACT_KD,
                mu=upstream.CABLE_MU,
            ),
            bend_stiffness=1.0e1,
            bend_damping=1.0,
            label="cable",
            body_frame_origin="com",
        )
        for body_idx in self.rod_bodies[: upstream.CABLE_KINEMATIC_COUNT]:
            for cable_shape in builder.body_shapes[body_idx]:
                for connector_shape in connector_shapes:
                    builder.add_shape_collision_filter_pair(cable_shape, connector_shape)
        for body_idx in (*self.rod_bodies[: upstream.CABLE_KINEMATIC_COUNT], self.rod_bodies[-1]):
            builder.body_mass[body_idx] = 0.0
            builder.body_inv_mass[body_idx] = 0.0
            builder.body_inertia[body_idx] = wp.mat33(0.0)
            builder.body_inv_inertia[body_idx] = wp.mat33(0.0)

        anchor_ids = tuple(self.rod_bodies[: upstream.CABLE_KINEMATIC_COUNT])
        anchor_offsets = tuple(
            0.5 * (cable_points[index] + cable_points[index + 1]) - plug_pos
            for index in range(upstream.CABLE_KINEMATIC_COUNT)
        )
        anchor_rotations = tuple(cable_quaternions[index] for index in range(upstream.CABLE_KINEMATIC_COUNT))

        align_start = max(upstream.CABLE_KINEMATIC_COUNT - 1, 0)
        align_bodies = tuple(self.rod_bodies[align_start:-1])
        align_next = tuple(self.rod_bodies[align_start + 1 :])
        align_offsets = tuple(
            wp.vec3(0.0, 0.0, -0.5 * float(wp.length(cable_points[index + 2] - cable_points[index + 1])))
            for index in range(align_start, len(self.rod_bodies) - 1)
        )

        builder.color()
        self.model = builder.finalize(device)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.contacts = self.model.contacts()
        self.solver = SolverVBD(
            self.model,
            iterations=12,
            rigid_contact_hard=False,
            rigid_body_contact_buffer_size=256,
        )

        self.anchor_ids = wp.array(anchor_ids, dtype=int, device=self.model.device)
        self.anchor_offsets = wp.array(anchor_offsets, dtype=wp.vec3, device=self.model.device)
        self.anchor_rotations = wp.array(anchor_rotations, dtype=wp.quat, device=self.model.device)
        self.align_bodies = wp.array(align_bodies, dtype=int, device=self.model.device)
        self.align_next = wp.array(align_next, dtype=int, device=self.model.device)
        self.align_offsets = wp.array(align_offsets, dtype=wp.vec3, device=self.model.device)
        self.pick_body = wp.array([-1], dtype=int, device=self.model.device)
        self.pick_target = wp.array([plug_pos], dtype=wp.vec3, device=self.model.device)
        self.gravity = wp.vec3(*self.model.gravity.numpy()[0])
        self.rest_pos = np.asarray(plug_pos, dtype=np.float64)

        self.initial = {
            "body_q": self.state_0.body_q.numpy().copy(),
            "body_qd": self.state_0.body_qd.numpy().copy(),
            "joint_q": self.state_0.joint_q.numpy().copy(),
            "joint_qd": self.state_0.joint_qd.numpy().copy(),
        }
        initial_centers = self.initial["body_q"][self.rod_bodies, :3]
        self.rest_centerline_length = float(np.linalg.norm(np.diff(initial_centers, axis=0), axis=1).sum())
        self.latch_q_index = int(self.model.joint_q_start.numpy()[self.latch_joint])

    def target_for_step(self, step: int, total_steps: int) -> tuple[np.ndarray, str]:
        split = max(total_steps // 2, 1)
        target = self.rest_pos.copy()
        if step < split:
            target[0] += 0.002 * math.sin(2.0 * math.pi * step / 120.0)
            return target, "free_drag"
        denominator = max(total_steps - split - 1, 1)
        target[1] += INSERTION_TRAVEL_M * smoothstep((step - split) / denominator)
        return target, "socket_insertion"

    def step(self, target: np.ndarray) -> float:
        self.pick_target.assign([tuple(float(value) for value in target)])
        start = time.perf_counter()
        for _ in range(SUBSTEPS):
            self.state_0.clear_forces()
            wp.launch(
                upstream._apply_gizmo_force,
                dim=1,
                inputs=(
                    self.state_0.body_q,
                    self.state_0.body_qd,
                    self.state_0.body_f,
                    self.model.body_mass,
                    self.pick_target,
                    50.0,
                    10.0,
                    self.pick_body,
                    self.plug_body,
                    self.latch_body,
                    self.gravity,
                ),
                device=self.model.device,
            )
            wp.launch(
                upstream._sync_cable_anchors,
                dim=upstream.CABLE_KINEMATIC_COUNT,
                inputs=(
                    self.state_0.body_q,
                    self.state_0.body_qd,
                    self.plug_body,
                    self.anchor_ids,
                    self.anchor_offsets,
                    self.anchor_rotations,
                ),
                device=self.model.device,
            )
            self.model.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, SIM_DT)
            self.state_0, self.state_1 = self.state_1, self.state_0
            wp.launch(
                upstream._align_cable_orientations,
                dim=self.align_bodies.shape[0],
                inputs=(
                    self.state_0.body_q,
                    self.align_bodies,
                    self.align_next,
                    self.align_offsets,
                ),
                device=self.model.device,
            )
        wp.synchronize_device(self.model.device)
        return (time.perf_counter() - start) * 1000.0

    def metrics(self, step: int, phase: str, solver_step_ms: float) -> dict[str, Any]:
        body_q = self.state_0.body_q.numpy()
        joint_q = self.state_0.joint_q.numpy()
        cable_positions = body_q[self.rod_bodies, :3]
        centerline_length = float(np.linalg.norm(np.diff(cable_positions, axis=0), axis=1).sum())
        contact_counts = self.solver.body_body_contact_counts.numpy()
        overflow = int(np.count_nonzero(contact_counts > self.solver.body_body_contact_buffer_pre_alloc))
        record = {
            "step": step,
            "phase": phase,
            "plug_pose_xyzw": body_q[self.plug_body].tolist(),
            "latch_angle_rad": float(joint_q[self.latch_q_index]),
            "cable_root_pose_xyzw": body_q[self.rod_bodies[0]].tolist(),
            "cable_max_curvature_inv_m": max_curvature(cable_positions),
            "cable_centerline_length_m": centerline_length,
            "cable_length_relative_error": abs(centerline_length - self.rest_centerline_length)
            / max(self.rest_centerline_length, 1.0e-9),
            "max_contact_count": int(contact_counts.max(initial=0)),
            "contact_overflow_count": overflow,
            "finite": bool(np.isfinite(body_q).all() and np.isfinite(joint_q).all()),
            "solver_step_time_ms": solver_step_ms,
        }
        return record

    def reset_and_measure_error(self) -> float:
        for state in (self.state_0, self.state_1):
            state.body_q.assign(self.initial["body_q"])
            state.body_qd.assign(self.initial["body_qd"])
            state.joint_q.assign(self.initial["joint_q"])
            state.joint_qd.assign(self.initial["joint_qd"])
        self.contacts.clear(bump_generation=True)
        reset_q = self.state_0.body_q.numpy()
        return float(np.max(np.abs(reset_q - self.initial["body_q"])))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--asset",
        type=Path,
        default=Path("assets/vendor/newton_rj45/rj45_plug.usd"),
    )
    parser.add_argument("--max-length-relative-error", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps < 2:
        raise ValueError("--steps must be at least 2")
    simulation = HeadlessRj45Baseline(args.asset.resolve(), args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for step in range(args.steps):
        target, phase = simulation.target_for_step(step, args.steps)
        step_ms = simulation.step(target)
        record = simulation.metrics(step, phase, step_ms)
        records.append(record)
        if not record["finite"]:
            raise FloatingPointError(f"Non-finite state at step {step}")
        if record["contact_overflow_count"]:
            raise RuntimeError(f"Contact overflow at step {step}: {record}")

    reset_error = simulation.reset_and_measure_error()
    summary = {
        "steps": args.steps,
        "device": args.device,
        "control_hz": CONTROL_HZ,
        "substeps": SUBSTEPS,
        "sim_dt": SIM_DT,
        "phases": sorted({record["phase"] for record in records}),
        "all_finite": all(record["finite"] for record in records),
        "contact_overflow_total": sum(record["contact_overflow_count"] for record in records),
        "max_contact_count": max(record["max_contact_count"] for record in records),
        "max_cable_curvature_inv_m": max(record["cable_max_curvature_inv_m"] for record in records),
        "max_cable_length_relative_error": max(record["cable_length_relative_error"] for record in records),
        "max_body_translation_abs_m": max(
            max(abs(value) for value in record["plug_pose_xyzw"][:3]) for record in records
        ),
        "mean_solver_step_time_ms": float(np.mean([record["solver_step_time_ms"] for record in records])),
        "reset_max_abs_error": reset_error,
        "one_way_only": True,
        "uses_kinematic_cable_prefix": True,
        "pass_thresholds": {
            "max_length_relative_error": args.max_length_relative_error,
            "max_reset_error": 1.0e-7,
        },
    }
    summary["passed"] = bool(
        summary["all_finite"]
        and summary["contact_overflow_total"] == 0
        and summary["max_cable_length_relative_error"] <= args.max_length_relative_error
        and reset_error <= 1.0e-7
    )
    (args.output / "steps.jsonl").write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not summary["passed"]:
        raise RuntimeError("G3 upstream headless baseline did not meet thresholds")


if __name__ == "__main__":
    main()

