#!/usr/bin/env python3
# Reference documentation / source:
# - /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/newton_physics.md
# - /home/gtk/Downloads/example_contacts_rj45_plug.py
# - /home/gtk/newton_rm75_ws/external/newton/newton/_src/solvers/vbd/solver_vbd.py
"""Numerically probe socket--plug and socket--latch forces in Newton's official RJ45 example.

This wrapper deliberately leaves the external Newton checkout and the downloaded official
example untouched.  It subclasses the example, calls SolverVBD.collect_rigid_contact_forces()
after every VBD substep, and separates the two connector contact pairs by shape identity.

The reported normal force is the positive compressive component on the named dynamic part.
The tangential force is the residual after that normal projection.  ``*_sum_n`` is the sum of
per-contact magnitudes (useful for contact-load accounting), whereas ``*_resultant_n`` preserves
the world-frame vector sum (useful for net wrench direction).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp

import newton.examples


OFFICIAL_EXAMPLE = Path("/home/gtk/Downloads/example_contacts_rj45_plug.py")
DEFAULT_REPORT = Path("logs/official_rj45_contact_force_probe.json")
PAIR_NAMES = ("socket_plug", "socket_latch")


def _load_official_example() -> Any:
    if not OFFICIAL_EXAMPLE.is_file():
        raise FileNotFoundError(f"Official RJ45 source not found: {OFFICIAL_EXAMPLE}")
    spec = importlib.util.spec_from_file_location("official_rj45_contact_example", OFFICIAL_EXAMPLE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec: {OFFICIAL_EXAMPLE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


official = _load_official_example()


def _empty_pair_stats() -> dict[str, Any]:
    return {
        "contact_samples": 0,
        "normal_sum_n": 0.0,
        "tangent_sum_n": 0.0,
        "normal_resultant_n": np.zeros(3, dtype=np.float64),
        "tangent_resultant_n": np.zeros(3, dtype=np.float64),
        "normal_peak_n": 0.0,
        "tangent_peak_n": 0.0,
    }


def _json_pair_stats(stats: dict[str, Any], divisor: int) -> dict[str, Any]:
    divisor = max(divisor, 1)
    return {
        "contact_samples": int(stats["contact_samples"]),
        "normal_sum_n": float(stats["normal_sum_n"] / divisor),
        "tangent_sum_n": float(stats["tangent_sum_n"] / divisor),
        "normal_resultant_n": (stats["normal_resultant_n"] / divisor).tolist(),
        "tangent_resultant_n": (stats["tangent_resultant_n"] / divisor).tolist(),
        "normal_peak_n": float(stats["normal_peak_n"]),
        "tangent_peak_n": float(stats["tangent_peak_n"]),
    }


def _latch_angle_from_body_transforms(plug_quaternion: np.ndarray, latch_quaternion: np.ndarray) -> float:
    """Measure the actual VBD latch rotation about the official plug-local -X hinge."""
    plug_conjugate = np.asarray(
        (-plug_quaternion[0], -plug_quaternion[1], -plug_quaternion[2], plug_quaternion[3]),
        dtype=np.float64,
    )
    relative = np.asarray(
        (
            *(plug_conjugate[3] * latch_quaternion[:3]
              + latch_quaternion[3] * plug_conjugate[:3]
              + np.cross(plug_conjugate[:3], latch_quaternion[:3])),
            plug_conjugate[3] * latch_quaternion[3]
            - float(np.dot(plug_conjugate[:3], latch_quaternion[:3])),
        ),
        dtype=np.float64,
    )
    relative /= max(float(np.linalg.norm(relative)), 1.0e-12)
    angle = 2.0 * np.arctan2(-relative[0], relative[3])
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


class OfficialRj45ContactForceProbe(official.Example):
    """Official example with numeric per-pair VBD contact-force harvesting."""

    def __init__(self, viewer: Any, args: argparse.Namespace):
        # The base constructor captures its CUDA graph and dynamically dispatches simulate().
        # Keep that initial capture unchanged; force harvesting starts only after construction.
        self._force_probe_ready = False
        self._probe_args = args
        self._records: list[dict[str, Any]] = []
        self._frame_index = 0
        self._scripted_phase = "interactive"
        self._frame_pair_stats = {pair: _empty_pair_stats() for pair in PAIR_NAMES}
        super().__init__(viewer, args)

        self._force_probe_ready = True
        # Host-side reduction is intentionally not captured: this is a diagnostic, not a
        # throughput benchmark.  Disabling the base graph makes every substep observable.
        self.graph = None
        self._body_q_prev_for_force = wp.clone(self.state_0.body_q, device=self.model.device)

        shape_body = self.model.shape_body.numpy()
        socket_shapes = [idx for idx, label in enumerate(self.model.shape_label) if label == "socket"]
        plug_shapes = [idx for idx, body in enumerate(shape_body) if int(body) == int(self._plug_body)]
        latch_shapes = [idx for idx, body in enumerate(shape_body) if int(body) == int(self._latch_body)]
        if len(socket_shapes) != 1 or len(plug_shapes) != 1 or len(latch_shapes) != 1:
            raise RuntimeError(
                "Expected exactly one socket, plug, and latch collision shape; got "
                f"socket={socket_shapes}, plug={plug_shapes}, latch={latch_shapes}."
            )
        self._socket_shape = socket_shapes[0]
        self._target_shape_by_pair = {
            "socket_plug": plug_shapes[0],
            "socket_latch": latch_shapes[0],
        }

        joint_parent = self.model.joint_parent.numpy()
        joint_child = self.model.joint_child.numpy()
        latch_joint_candidates = np.where(
            (joint_parent == int(self._plug_body)) & (joint_child == int(self._latch_body))
        )[0]
        if len(latch_joint_candidates) != 1:
            raise RuntimeError(f"Expected one plug-to-latch joint, got {latch_joint_candidates.tolist()}.")
        joint_q_start = self.model.joint_q_start.numpy()
        self._latch_joint_q_index = int(joint_q_start[int(latch_joint_candidates[0])])

        print(
            "[rj45 force probe] shape ids: "
            f"socket={self._socket_shape}, plug={plug_shapes[0]}, latch={latch_shapes[0]}; "
            f"latch q index={self._latch_joint_q_index}"
        )

    def _accumulate_pair_contact(
        self,
        pair: str,
        shape0: int,
        shape1: int,
        normal_shape0_to_shape1: np.ndarray,
        force_on_body1: np.ndarray,
    ) -> None:
        """Accumulate force on the pair's dynamic target, in its outward-normal convention."""
        target_shape = self._target_shape_by_pair[pair]
        if {shape0, shape1} != {self._socket_shape, target_shape}:
            return

        # Newton returns normal shape0 -> shape1 and force applied to body1.  Re-express both
        # as force/normal on the dynamic target, so compressive normal magnitude is positive.
        if shape1 == target_shape:
            force_target = force_on_body1
            normal_toward_target = normal_shape0_to_shape1
        else:
            force_target = -force_on_body1
            normal_toward_target = -normal_shape0_to_shape1

        normal_scalar = float(np.dot(force_target, normal_toward_target))
        normal_vector = normal_scalar * normal_toward_target
        tangent_vector = force_target - normal_vector
        tangent_magnitude = float(np.linalg.norm(tangent_vector))

        stats = self._frame_pair_stats[pair]
        stats["contact_samples"] += 1
        stats["normal_sum_n"] += abs(normal_scalar)
        stats["tangent_sum_n"] += tangent_magnitude
        stats["normal_resultant_n"] += normal_vector
        stats["tangent_resultant_n"] += tangent_vector
        stats["normal_peak_n"] = max(stats["normal_peak_n"], abs(normal_scalar))
        stats["tangent_peak_n"] = max(stats["tangent_peak_n"], tangent_magnitude)

    def _collect_contact_forces(self) -> None:
        """Harvest one completed VBD substep, retaining only the two requested contact pairs."""
        _, _, _, _, force_on_body1, contact_count = self.solver.collect_rigid_contact_forces(
            self.state_1.body_q,
            self._body_q_prev_for_force,
            self.contacts,
            self.sim_dt,
        )
        active_count = int(contact_count.numpy()[0])
        if active_count <= 0:
            return

        shape0 = self.contacts.rigid_contact_shape0.numpy()[:active_count]
        shape1 = self.contacts.rigid_contact_shape1.numpy()[:active_count]
        normals = self.contacts.rigid_contact_normal.numpy()[:active_count]
        forces = force_on_body1.numpy()[:active_count]
        for idx in range(active_count):
            for pair in PAIR_NAMES:
                self._accumulate_pair_contact(
                    pair,
                    int(shape0[idx]),
                    int(shape1[idx]),
                    np.asarray(normals[idx], dtype=np.float64),
                    np.asarray(forces[idx], dtype=np.float64),
                )

    def simulate(self) -> None:
        if not self._force_probe_ready:
            super().simulate()
            return

        self._frame_pair_stats = {pair: _empty_pair_stats() for pair in PAIR_NAMES}
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            wp.launch(
                kernel=official._apply_gizmo_force,
                dim=1,
                inputs=(
                    self.state_0.body_q,
                    self.state_0.body_qd,
                    self.state_0.body_f,
                    self.model.body_mass,
                    self._pick_target,
                    self.pick_stiffness,
                    self.pick_damping,
                    self._pick_body,
                    self._plug_body,
                    self._latch_body,
                    self._gravity,
                ),
                device=self.model.device,
            )
            self.viewer.apply_forces(self.state_0)
            wp.launch(
                kernel=official._sync_cable_anchors,
                dim=official.CABLE_KINEMATIC_COUNT,
                inputs=(
                    self.state_0.body_q,
                    self.state_0.body_qd,
                    self._plug_body,
                    self._cable_anchor_indices,
                    self._cable_anchor_offsets,
                    self._cable_anchor_rotations,
                ),
                device=self.model.device,
            )
            self.model.collide(self.state_0, self.contacts)
            self._body_q_prev_for_force.assign(self.state_0.body_q)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self._collect_contact_forces()
            self.state_0, self.state_1 = self.state_1, self.state_0
            wp.launch(
                kernel=official._align_cable_orientations,
                dim=self._cable_align_count,
                inputs=(
                    self.state_0.body_q,
                    self._cable_align_indices,
                    self._cable_align_next,
                    self._cable_align_next_start_offsets,
                ),
                device=self.model.device,
            )

    def step(self) -> None:
        if self._probe_args.scripted_insertion:
            # Use the official gizmo spring, not a prescribed pose: the target
            # remains ahead of a blocked plug so force accumulates exactly as
            # it does while a user drags the official Viewer gizmo.
            target = self._scripted_target()
            self._pick_body.assign([-1])
            self._pick_target.assign([wp.vec3(*target)])
            self.simulate()
            self.sim_time += self.frame_dt
        # ViewerNull intentionally has no picking interface.  Preserve the official
        # interactive path for the GUI, while allowing a deterministic headless smoke.
        elif hasattr(self.viewer, "picking"):
            super().step()
        else:
            self._pick_body.assign([-1])
            self._pick_target.assign([self._rest_pos])
            self.simulate()
            self.sim_time += self.frame_dt
        record = self._make_record()
        self._records.append(record)
        self._frame_index += 1
        if self._frame_index % self._probe_args.log_every == 0:
            plug = record["socket_plug"]
            latch = record["socket_latch"]
            print(
                "[rj45 force probe] "
                f"frame={record['frame']} plug_y={record['plug_position_m'][1]:+.5f} m "
                f"plug N/T={plug['normal_sum_n']:.3f}/{plug['tangent_sum_n']:.3f} N "
                f"latch N/T={latch['normal_sum_n']:.3f}/{latch['tangent_sum_n']:.3f} N "
                f"latch_angle={record['latch_angle_rad']:+.4f} rad"
            )

    def _scripted_target(self) -> np.ndarray:
        """Return the official-gizmo spring target for approach/hold/withdraw."""
        approach = int(self._probe_args.scripted_approach_frames)
        hold = int(self._probe_args.scripted_hold_frames)
        withdraw = int(self._probe_args.scripted_withdraw_frames)
        frame = self._frame_index
        distance = float(self._probe_args.scripted_approach_distance_m)
        if frame < approach:
            self._scripted_phase = "approach"
            fraction = float(frame + 1) / max(approach, 1)
        elif frame < approach + hold:
            self._scripted_phase = "hold"
            fraction = 1.0
        elif frame < approach + hold + withdraw:
            self._scripted_phase = "withdraw"
            fraction = 1.0 - float(frame - approach - hold + 1) / max(withdraw, 1)
        else:
            self._scripted_phase = "settle"
            fraction = 0.0
        # In the official source the plug starts at PLUG_Y_OFFSET=-25 mm and
        # insertion is along +Y toward the static socket.
        return np.asarray(
            (self._rest_pos[0], self._rest_pos[1] + distance * fraction, self._rest_pos[2]),
            dtype=np.float64,
        )

    def _make_record(self) -> dict[str, Any]:
        body_q = self.state_0.body_q.numpy()
        return {
            "frame": self._frame_index,
            "sim_time_s": float(self.sim_time),
            "scripted_phase": self._scripted_phase,
            "plug_position_m": np.asarray(body_q[self._plug_body][:3], dtype=np.float64).tolist(),
            # SolverVBD does not guarantee that state.joint_q is synchronised
            # after a rigid-body hinge solve.  Body-relative orientation is
            # the physically rendered latch angle.
            "latch_angle_rad": _latch_angle_from_body_transforms(
                np.asarray(body_q[self._plug_body, 3:7], dtype=np.float64),
                np.asarray(body_q[self._latch_body, 3:7], dtype=np.float64),
            ),
            "substeps_per_frame": int(self.sim_substeps),
            **{
                pair: _json_pair_stats(stats, self.sim_substeps)
                for pair, stats in self._frame_pair_stats.items()
            },
        }

    def write_report(self) -> Path:
        report_path = Path(self._probe_args.report_path).expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        max_by_pair: dict[str, dict[str, float]] = {}
        for pair in PAIR_NAMES:
            max_by_pair[pair] = {
                "normal_sum_n": max((r[pair]["normal_sum_n"] for r in self._records), default=0.0),
                "tangent_sum_n": max((r[pair]["tangent_sum_n"] for r in self._records), default=0.0),
                "normal_peak_n": max((r[pair]["normal_peak_n"] for r in self._records), default=0.0),
                "tangent_peak_n": max((r[pair]["tangent_peak_n"] for r in self._records), default=0.0),
            }
        payload = {
            "official_example": str(OFFICIAL_EXAMPLE),
            "method": {
                "solver_api": "SolverVBD.collect_rigid_contact_forces(state_out.body_q, body_q_before_step, contacts, dt)",
                "force_frame": "world",
                "normal_convention": "positive compressive component on plug/latch, projected along normal toward target",
                "aggregation": "per-frame averages over VBD substeps; peak values retain individual-contact maxima",
            },
            "shape_ids": {
                "socket": self._socket_shape,
                "plug": self._target_shape_by_pair["socket_plug"],
                "latch": self._target_shape_by_pair["socket_latch"],
            },
            "frame_count": len(self._records),
            "scripted_protocol": {
                "enabled": bool(self._probe_args.scripted_insertion),
                "approach_distance_m": float(self._probe_args.scripted_approach_distance_m),
                "approach_frames": int(self._probe_args.scripted_approach_frames),
                "hold_frames": int(self._probe_args.scripted_hold_frames),
                "withdraw_frames": int(self._probe_args.scripted_withdraw_frames),
            },
            "latch_rotation_summary": {
                "max_abs_angle_rad": max(
                    (abs(record["latch_angle_rad"]) for record in self._records), default=0.0
                ),
                "final_angle_rad": (
                    float(self._records[-1]["latch_angle_rad"]) if self._records else 0.0
                ),
            },
            "max_by_pair": max_by_pair,
            "frames": self._records,
        }
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[rj45 force probe] wrote {len(self._records)} frames to {report_path}")
        return report_path


def build_parser() -> argparse.ArgumentParser:
    parser = newton.examples.create_parser()
    parser.add_argument(
        "--report-path",
        type=str,
        default=str(DEFAULT_REPORT),
        help="JSON force report written when the viewer exits.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=30,
        help="Print one contact-force line every N rendered frames (positive integer).",
    )
    parser.add_argument(
        "--scripted-insertion",
        action="store_true",
        help="Drive the unchanged official gizmo PD spring through approach, hold, and withdrawal.",
    )
    parser.add_argument(
        "--scripted-approach-distance-m",
        type=float,
        default=0.030,
        help="Positive official +Y spring-target travel used by scripted insertion [m].",
    )
    parser.add_argument("--scripted-approach-frames", type=int, default=180)
    parser.add_argument("--scripted-hold-frames", type=int, default=120)
    parser.add_argument("--scripted-withdraw-frames", type=int, default=120)
    return parser


def main() -> None:
    parser = build_parser()
    viewer, args = newton.examples.init(parser)
    if args.log_every <= 0:
        parser.error("--log-every must be positive")
    if args.scripted_approach_distance_m <= 0.0:
        parser.error("--scripted-approach-distance-m must be positive")
    if min(args.scripted_approach_frames, args.scripted_hold_frames, args.scripted_withdraw_frames) < 1:
        parser.error("scripted phase frame counts must be positive")
    probe = OfficialRj45ContactForceProbe(viewer, args)
    try:
        newton.examples.run(probe, args)
    finally:
        probe.write_report()


if __name__ == "__main__":
    main()
