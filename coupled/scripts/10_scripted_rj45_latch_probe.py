#!/usr/bin/env python3
# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/5.1.0/python_scripting/manual_standalone_python.md
# /home/gtk/newton_rm75_ws/external/newton/newton/examples/contacts/example_contacts_rj45_plug.py
# /home/gtk/newton_rm75_ws/external/newton/newton/_src/solvers/mujoco/solver_mujoco.py
# /home/gtk/newton_rm75_ws/external/newton/newton/examples/contacts/example_nut_bolt_sdf.py
"""Scripted upright RJ45 insertion/hold/withdraw collision diagnostic.

The connector is isolated from the robot so that three failure classes can be
distinguished in Newton Viewer:

1. collision geometry missing the socket shoulder or latch hook;
2. latch passive spring/reference not deflecting and returning;
3. native MuJoCo-Warp mesh contacts tunnelling during withdrawal.

The canonical Newton RJ45 scene inserts along +Y.  This probe rotates the whole
connector by -90 degrees about X, mapping +Y to world -Z.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import newton
import newton.examples
import numpy as np
import warp as wp
from newton.examples.contacts import example_contacts_rj45_plug as upstream
from newton.solvers import SolverMuJoCo, SolverVBD
from pxr import Usd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_USD = PROJECT_ROOT / "assets/runtime/rj45/rj45_plug.usd"
DEFAULT_REPORT = PROJECT_ROOT / "logs/scripted_rj45_latch_probe.json"

FPS = 60
DEFAULT_SUBSTEPS = 6
SETTLE_FRAMES = 60
INSERT_FRAMES = 120
HOLD_FRAMES = 90
WITHDRAW_FRAMES = 120
POST_FRAMES = 60
CYCLE_FRAMES = (
    SETTLE_FRAMES
    + INSERT_FRAMES
    + HOLD_FRAMES
    + WITHDRAW_FRAMES
    + POST_FRAMES
)


def _smoothstep(value: float) -> float:
    value = min(max(value, 0.0), 1.0)
    return value * value * (3.0 - 2.0 * value)


def _rotated_position(position: wp.vec3, rotation: wp.quat) -> wp.vec3:
    return wp.quat_rotate(rotation, position)


def _latch_angle_from_body_transforms(plug_quaternion: np.ndarray, latch_quaternion: np.ndarray) -> float:
    """Measure the VBD latch angle from bodies, not the optional joint-q cache."""
    plug_conjugate = np.asarray(
        (-plug_quaternion[0], -plug_quaternion[1], -plug_quaternion[2], plug_quaternion[3]),
        dtype=np.float64,
    )
    latch_relative = np.asarray(
        (
            *(plug_conjugate[3] * latch_quaternion[:3]
              + latch_quaternion[3] * plug_conjugate[:3]
              + np.cross(plug_conjugate[:3], latch_quaternion[:3])),
            plug_conjugate[3] * latch_quaternion[3]
            - float(np.dot(plug_conjugate[:3], latch_quaternion[:3])),
        ),
        dtype=np.float64,
    )
    latch_relative /= max(float(np.linalg.norm(latch_relative)), 1.0e-12)
    # The official hinge is plug-local -X.  Wrap to [-pi, pi] for a stable
    # return-to-rest measurement across the insertion and withdrawal phases.
    angle = 2.0 * math.atan2(-latch_relative[0], latch_relative[3])
    return math.atan2(math.sin(angle), math.cos(angle))


def _phase_and_depth(frame: int, travel_m: float) -> tuple[str, float]:
    cycle_frame = frame % CYCLE_FRAMES
    if cycle_frame < SETTLE_FRAMES:
        return "settle", 0.0
    cycle_frame -= SETTLE_FRAMES
    if cycle_frame < INSERT_FRAMES:
        return "insert", travel_m * _smoothstep(cycle_frame / max(INSERT_FRAMES - 1, 1))
    cycle_frame -= INSERT_FRAMES
    if cycle_frame < HOLD_FRAMES:
        return "hold", travel_m
    cycle_frame -= HOLD_FRAMES
    if cycle_frame < WITHDRAW_FRAMES:
        return "withdraw", travel_m * (
            1.0 - _smoothstep(cycle_frame / max(WITHDRAW_FRAMES - 1, 1))
        )
    return "post", 0.0


class ScriptedRj45LatchProbe:
    """Position-driven plug with a passive spring latch and exact source meshes."""

    def __init__(self, viewer, args: argparse.Namespace):
        self.viewer = viewer
        self.args = args
        self.frame_dt = 1.0 / FPS
        self.sim_substeps = args.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.frame = 0
        self.phase = "settle"
        self.commanded_depth_m = 0.0

        stage = Usd.Stage.Open(str(args.usd))
        if stage is None:
            raise RuntimeError(f"Could not open RJ45 stage: {args.usd}")
        socket_mesh, socket_canonical_pos = upstream._load_mesh(stage, "/World/Socket")
        plug_mesh, plug_canonical_pos = upstream._load_mesh(stage, "/World/Plug")
        latch_mesh, latch_canonical_pos = upstream._load_mesh(stage, "/World/Latch")

        self.mesh_inventory = {
            "socket_vertices": len(socket_mesh.vertices),
            "socket_triangles": len(socket_mesh.indices) // 3,
            "plug_vertices": len(plug_mesh.vertices),
            "plug_triangles": len(plug_mesh.indices) // 3,
            "latch_vertices": len(latch_mesh.vertices),
            "latch_triangles": len(latch_mesh.indices) // 3,
            "sdf_resolution": upstream.MESH_SDF_MAX_RESOLUTION,
        }

        upright = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -0.5 * math.pi)
        plug_canonical_offset = wp.vec3(
            plug_canonical_pos[0],
            plug_canonical_pos[1] + upstream.PLUG_Y_OFFSET,
            plug_canonical_pos[2],
        )
        latch_canonical_offset = wp.vec3(
            latch_canonical_pos[0],
            latch_canonical_pos[1] + upstream.PLUG_Y_OFFSET,
            latch_canonical_pos[2],
        )
        socket_pos = _rotated_position(socket_canonical_pos, upright)
        plug_pos = _rotated_position(plug_canonical_offset, upright)
        latch_pos = _rotated_position(latch_canonical_offset, upright)
        self.initial_plug_position = np.asarray(plug_pos, dtype=np.float64)

        # Scalar gravity is accepted by both the Newton 1.5 package used by the
        # viewer and the newer source checkout.  With the default Z up-axis,
        # -9.81 maps to world -Z.
        builder = newton.ModelBuilder(gravity=-9.81)
        SolverVBD.register_custom_attributes(builder, dahl_defaults_enabled=False)
        SolverMuJoCo.register_custom_attributes(builder)
        builder.rigid_gap = 0.005

        connector_cfg = newton.ModelBuilder.ShapeConfig(
            mu=args.friction,
            ke=args.contact_ke,
            kd=args.contact_kd,
            gap=args.contact_gap,
            density=args.density,
            mu_torsional=0.0,
            mu_rolling=0.0,
        )
        self.socket_shape = builder.add_shape_mesh(
            -1,
            mesh=socket_mesh,
            xform=wp.transform(socket_pos, upright),
            cfg=connector_cfg,
            color=(0.75, 0.75, 0.75),
            label="socket_exact_sdf",
        )
        self.plug_body = builder.add_link(
            xform=wp.transform(plug_pos, upright),
            label="scripted_plug",
        )
        self.plug_shape = builder.add_shape_mesh(
            self.plug_body,
            mesh=plug_mesh,
            cfg=connector_cfg,
            color=(0.10, 0.55, 0.95),
            label="plug_exact_sdf",
        )
        self.latch_body = builder.add_link(
            xform=wp.transform(latch_pos, upright),
            label="spring_latch",
        )
        self.latch_shape = builder.add_shape_mesh(
            self.latch_body,
            mesh=latch_mesh,
            cfg=connector_cfg,
            color=(0.95, 0.65, 0.10),
            label="latch_exact_sdf",
        )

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
            parent_xform=wp.transform(plug_pos, upright),
            child_xform=wp.transform_identity(),
            label="scripted_plug_d6",
            custom_attributes={"vbd:joint_is_hard": 0},
        )
        self.latch_joint = builder.add_joint_revolute(
            parent=self.plug_body,
            child=self.latch_body,
            axis=(-1.0, 0.0, 0.0),
            parent_xform=wp.transform(
                latch_canonical_pos - plug_canonical_pos,
                wp.quat_identity(),
            ),
            child_xform=wp.transform_identity(),
            target_ke=(args.latch_stiffness if args.solver == "vbd" else 0.0),
            target_kd=(args.latch_damping if args.solver == "vbd" else 0.0),
            limit_lower=upstream.LATCH_LIMIT_LOWER,
            limit_upper=upstream.LATCH_LIMIT_UPPER,
            limit_kd=upstream.LATCH_LIMIT_KD,
            collision_filter_parent=True,
            label="latch_revolute",
            custom_attributes={"vbd:joint_is_hard": 0},
        )
        builder.add_articulation([plug_joint, self.latch_joint], label="scripted_connector")

        builder.color()
        self.model = builder.finalize(args.device)
        self.latch_q_index = int(self.model.joint_q_start.numpy()[self.latch_joint])
        self.latch_qd_index = int(self.model.joint_qd_start.numpy()[self.latch_joint])
        self.latch_target_index = int(
            self.model.joint_target_q_start.numpy()[self.latch_joint]
        )

        passive_stiffness = self.model.mujoco.dof_passive_stiffness.numpy()
        passive_stiffness[self.latch_qd_index] = args.latch_stiffness
        self.model.mujoco.dof_passive_stiffness.assign(passive_stiffness)
        springref = self.model.mujoco.dof_springref.numpy()
        springref[self.latch_qd_index] = args.latch_springref
        self.model.mujoco.dof_springref.assign(springref)
        joint_damping = self.model.joint_damping.numpy()
        joint_damping[self.latch_qd_index] = args.latch_damping
        self.model.joint_damping.assign(joint_damping)

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        target_q = self.control.joint_target_q.numpy()
        target_q[self.latch_target_index] = args.latch_springref
        self.control.joint_target_q.assign(target_q)
        self.contacts = self.model.contacts()

        if args.solver == "vbd":
            self.solver = SolverVBD(
                self.model,
                iterations=args.iterations,
                rigid_contact_hard=False,
                rigid_body_contact_buffer_size=512,
            )
        else:
            self.solver = SolverMuJoCo(
                self.model,
                use_mujoco_contacts=args.use_mujoco_contacts,
                solver="newton",
                integrator="euler",
                cone="pyramidal",
                iterations=args.iterations,
                ls_iterations=args.ls_iterations,
                njmax=512,
                nconmax=512,
            )

        self.pick_body = wp.array([-1], dtype=int, device=self.model.device)
        self.pick_target = wp.array([plug_pos], dtype=wp.vec3, device=self.model.device)
        self.gravity = wp.vec3(*self.model.gravity.numpy()[0])
        self.history: list[dict[str, float | int | str]] = []
        self.latch_min = float("inf")
        self.latch_max = float("-inf")
        self.max_contacts = 0
        self.max_withdraw_tracking_error = 0.0
        self.failed = False
        self.failure_frame: int | None = None
        self.failure_phase: str | None = None

        self.viewer.set_model(self.model)
        self.viewer.show_collision = True
        self.viewer.show_contacts = True
        self.viewer.show_visual = True
        self.viewer.sdf_margin_mode = type(self.viewer).SDFMarginMode.MARGIN_GAP
        self.viewer.set_camera(
            pos=wp.vec3(0.12, -0.14, 0.08),
            pitch=-10.0,
            yaw=145.0,
        )
        self.viewer.camera_speed = 0.15
        print(
            json.dumps(
                {
                    "probe": "RJ45 -Z insert / hold / +Z withdraw",
                    "solver": args.solver,
                    "use_mujoco_contacts": args.use_mujoco_contacts,
                    "travel_m": args.travel,
                    "latch_springref_rad": args.latch_springref,
                    "latch_stiffness_nm_rad": args.latch_stiffness,
                    "latch_damping_nms_rad": args.latch_damping,
                    "mesh_inventory": self.mesh_inventory,
                    "viewer": {
                        "show_collision": self.viewer.show_collision,
                        "show_contacts": self.viewer.show_contacts,
                    },
                },
                indent=2,
            )
        )

    def _target(self) -> np.ndarray:
        self.phase, self.commanded_depth_m = _phase_and_depth(
            self.frame,
            self.args.travel,
        )
        target = self.initial_plug_position.copy()
        target[2] -= self.commanded_depth_m
        return target

    def _simulate(self) -> None:
        target = self._target()
        self.pick_target.assign([tuple(float(value) for value in target)])
        for _ in range(self.sim_substeps):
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
                    self.args.drive_stiffness,
                    self.args.drive_damping,
                    self.pick_body,
                    self.plug_body,
                    self.latch_body,
                    self.gravity,
                ),
                device=self.model.device,
            )
            self.viewer.apply_forces(self.state_0)
            self.model.collide(self.state_0, self.contacts)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.sim_dt,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0

    def _record(self) -> None:
        finite = all(
            np.isfinite(array.numpy()).all()
            for array in (
                self.state_0.body_q,
                self.state_0.body_qd,
                self.state_0.joint_q,
                self.state_0.joint_qd,
            )
        )
        if not finite:
            self.failed = True
            self.failure_frame = self.frame
            self.failure_phase = self.phase
            return
        body_q = self.state_0.body_q.numpy()
        plug_position = body_q[self.plug_body, :3]
        actual_depth = float(self.initial_plug_position[2] - plug_position[2])
        latch_angle = _latch_angle_from_body_transforms(
            np.asarray(body_q[self.plug_body, 3:7], dtype=np.float64),
            np.asarray(body_q[self.latch_body, 3:7], dtype=np.float64),
        )
        contact_count = int(self.contacts.rigid_contact_count.numpy()[0])
        tracking_error = abs(actual_depth - self.commanded_depth_m)
        self.latch_min = min(self.latch_min, latch_angle)
        self.latch_max = max(self.latch_max, latch_angle)
        self.max_contacts = max(self.max_contacts, contact_count)
        if self.phase == "withdraw":
            self.max_withdraw_tracking_error = max(
                self.max_withdraw_tracking_error,
                tracking_error,
            )
        record = {
            "frame": self.frame,
            "phase": self.phase,
            "commanded_depth_m": self.commanded_depth_m,
            "actual_depth_m": actual_depth,
            "tracking_error_m": tracking_error,
            "latch_angle_rad": latch_angle,
            "contacts": contact_count,
        }
        self.history.append(record)
        self.viewer.log_scalar("Commanded insertion depth [mm]", 1000.0 * self.commanded_depth_m)
        self.viewer.log_scalar("Actual insertion depth [mm]", 1000.0 * actual_depth)
        self.viewer.log_scalar("Latch angle [rad]", latch_angle)
        self.viewer.log_scalar("Newton contact count", contact_count)

    def step(self) -> None:
        if self.failed:
            return
        previous = {
            "body_q": self.state_0.body_q.numpy().copy(),
            "body_qd": self.state_0.body_qd.numpy().copy(),
            "joint_q": self.state_0.joint_q.numpy().copy(),
            "joint_qd": self.state_0.joint_qd.numpy().copy(),
        }
        self._simulate()
        self._record()
        if self.failed:
            self.state_0.body_q.assign(previous["body_q"])
            self.state_0.body_qd.assign(previous["body_qd"])
            self.state_0.joint_q.assign(previous["joint_q"])
            self.state_0.joint_qd.assign(previous["joint_qd"])
            self.state_0.clear_forces()
            self.state_1.assign(self.state_0)
            print(
                f"[DIAGNOSTIC] Non-finite MJWarp state at frame {self.failure_frame} "
                f"during phase {self.failure_phase!r}; frozen at last finite frame."
            )
            return
        self.frame += 1
        self.sim_time += self.frame_dt

    def render(self) -> None:
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    def gui(self, ui) -> None:
        latest = self.history[-1] if self.history else {}
        ui.text("Scripted RJ45 latch retention probe")
        ui.text("Trajectory: world -Z insert -> hold -> +Z withdraw")
        ui.text(f"Solver: {self.args.solver}")
        ui.text(f"MuJoCo native contacts: {self.args.use_mujoco_contacts}")
        ui.text(f"Phase: {self.phase}")
        ui.text(f"Command depth: {1000.0 * self.commanded_depth_m:.2f} mm")
        ui.text(f"Actual depth: {1000.0 * float(latest.get('actual_depth_m', 0.0)):.2f} mm")
        ui.text(f"Latch q: {float(latest.get('latch_angle_rad', 0.0)):.4f} rad")
        ui.text(f"Latch springref: {self.args.latch_springref:.4f} rad")
        ui.text(f"Contacts: {int(latest.get('contacts', 0))}")
        if self.failed:
            ui.separator()
            ui.text(
                f"FROZEN: non-finite at frame {self.failure_frame}, "
                f"phase={self.failure_phase}"
            )
        ui.separator()
        ui.text("Show Collision and Show Contacts are enabled.")
        ui.text("Blue=plug, orange=latch, gray=socket.")

    def _summary(self) -> dict[str, object]:
        latest = self.history[-1] if self.history else {}
        return {
            "solver": self.args.solver,
            "use_mujoco_contacts": self.args.use_mujoco_contacts,
            "frames": len(self.history),
            "mesh_inventory": self.mesh_inventory,
            "trajectory": {
                "axis": "world -Z insertion / +Z withdrawal",
                "travel_m": self.args.travel,
            },
            "latch": {
                "springref_rad": self.args.latch_springref,
                "stiffness_nm_rad": self.args.latch_stiffness,
                "damping_nms_rad": self.args.latch_damping,
                "min_angle_rad": self.latch_min,
                "max_angle_rad": self.latch_max,
                "deflection_range_rad": self.latch_max - self.latch_min,
            },
            "contacts": {
                "maximum_count": self.max_contacts,
            },
            "non_finite": {
                "detected": self.failed,
                "first_frame": self.failure_frame,
                "phase": self.failure_phase,
            },
            "withdrawal": {
                "maximum_tracking_error_m": self.max_withdraw_tracking_error,
                "final_actual_depth_m": float(latest.get("actual_depth_m", 0.0)),
            },
        }

    def test_final(self) -> None:
        summary = self._summary()
        self.args.report.parent.mkdir(parents=True, exist_ok=True)
        self.args.report.write_text(
            json.dumps(summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        print(f"Wrote diagnostic report: {self.args.report}")


def create_parser() -> argparse.ArgumentParser:
    parser = newton.examples.create_parser()
    parser.add_argument("--usd", type=Path, default=DEFAULT_USD)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--solver", choices=("mujoco", "vbd"), default="mujoco")
    parser.add_argument(
        "--use-mujoco-contacts",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use native MuJoCo mesh contacts; false uses Newton SDF contacts.",
    )
    parser.add_argument("--travel", type=float, default=0.027)
    parser.add_argument("--substeps", type=int, default=DEFAULT_SUBSTEPS)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--ls-iterations", type=int, default=50)
    parser.add_argument("--drive-stiffness", type=float, default=50.0)
    parser.add_argument("--drive-damping", type=float, default=10.0)
    # Match the official VBD example: closed geometry is the PD equilibrium;
    # the latch is pushed inward by the socket then returns to this angle.
    parser.add_argument("--latch-springref", type=float, default=0.0)
    parser.add_argument(
        "--latch-stiffness",
        type=float,
        default=upstream.LATCH_SPRING_KE,
    )
    parser.add_argument(
        "--latch-damping",
        type=float,
        # Pin the current source-checkout value.  The installed Newton package
        # used by the GUI still exposes an older 0.2 N*m*s/rad constant.
        default=0.03,
    )
    parser.add_argument("--contact-ke", type=float, default=upstream.CONTACT_KE)
    parser.add_argument(
        "--contact-kd",
        type=float,
        # The upstream VBD demo deliberately uses zero contact damping.  The
        # same value is unstable in the isolated MJWarp SDF probe, so use a
        # small explicit damping and leave zero available as a CLI override.
        default=100.0,
    )
    parser.add_argument("--contact-gap", type=float, default=upstream.SHAPE_CFG.gap)
    parser.add_argument("--friction", type=float, default=2.0e-5)
    # The latch mesh is only a few millimetres across.  The official probe
    # deliberately uses a large numerical density so the 0.15 N*m/rad spring
    # does not accelerate the tiny latch inertia into an unstable regime.
    parser.add_argument("--density", type=float, default=1.0e6)
    parser.set_defaults(num_frames=CYCLE_FRAMES)
    return parser


if __name__ == "__main__":
    parser = create_parser()
    viewer, cli_args = newton.examples.init(parser)
    newton.examples.run(ScriptedRj45LatchProbe(viewer, cli_args), cli_args)
