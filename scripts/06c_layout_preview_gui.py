# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/open_usd.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/import_urdf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/physics_static_collision.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_tips.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/visualization.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/using-vbd-solver.md
# Layout reference: /home/gtk/rj45_newton_insertion/assets/scenes/5.usd
# Newton contact reference:
# /home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/lib/python3.12/site-packages/newton/examples/contacts/example_contacts_rj45_plug.py

"""Newton GUI of the movable RM75 gripper with the official cable-bearing RJ45 asset."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

import newton
import newton.examples
import numpy as np
import warp as wp
import yaml
from newton.solvers import SolverMuJoCo, SolverVBD
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledProxy
from rm75_rj45_coupled.assets.robot_loader import (
    configure_gripper_pd,
    configure_position_pd,
    resolve_rm75_indices,
)
from rm75_rj45_coupled.assets.rj45_geometry import reanchor_cable_to_plug_tail


SUBSTEPS = 6
SIM_DT = 1.0 / 360.0
CABLE_KINEMATIC_COUNT = 4
CABLE_CLEAR_EXIT_TILT_DEG = 75.0
CABLE_CLEAR_EXIT_RAMP_SEGMENTS = 3
CONTACT_KE = 1.0e5
CONTACT_KD = 0.0
CONTACT_GAP = 0.002
TABLE_TOP_CENTER_Z_M = 0.737
TABLE_TOP_HALF_HEIGHT_M = 0.025
TABLE_TOP_SURFACE_Z_M = TABLE_TOP_CENTER_Z_M + TABLE_TOP_HALF_HEIGHT_M
GRIPPER_OPEN_RAD = 0.82
GRIPPER_GRASP_RAD = 0.19
GRIPPER_CLOSED_RAD = 0.0
GRIPPER_MIMIC_MULTIPLIERS = (1.0, 1.0, -1.0, -1.0, 1.0, 1.0)
PRIVILEGED_PREINSERT_Q_RAD = (
    -0.0049358618268037,
    0.5816719015220320,
    -0.0014226011563194,
    1.4264177717682467,
    0.0007936670323298,
    1.1322762953578391,
    -0.0092370663031579,
)
CONNECTOR_SHAPE_CFG = newton.ModelBuilder.ShapeConfig(
    mu=0.0,
    ke=CONTACT_KE,
    kd=CONTACT_KD,
    gap=CONTACT_GAP,
    density=1.0e6,
    mu_torsional=0.0,
    mu_rolling=0.0,
    collision_group=1,
    has_shape_collision=True,
    has_particle_collision=True,
)
DYNAMIC_CONNECTOR_SHAPE_CFG = dataclasses.replace(
    CONNECTOR_SHAPE_CFG,
    density=1000.0,
)
TABLE_SHAPE_CFG = newton.ModelBuilder.ShapeConfig(
    mu=1.0,
    ke=CONTACT_KE,
    kd=CONTACT_KD,
    gap=CONTACT_GAP,
    density=1000.0,
    collision_group=1,
    has_shape_collision=True,
    has_particle_collision=True,
)


@wp.kernel
def _clamp_coupling_wrenches(
    coupling_wrenches: wp.array[wp.spatial_vector],
    force_limit: float,
    torque_limit: float,
):
    """Bound penalty-derived feedback before the next explicit coupling step."""
    body_id = wp.tid()
    wrench = coupling_wrenches[body_id]
    force = wp.spatial_top(wrench)
    torque = wp.spatial_bottom(wrench)
    force_norm = wp.length(force)
    torque_norm = wp.length(torque)
    if force_norm > force_limit:
        force = force * (force_limit / force_norm)
    if torque_norm > torque_limit:
        torque = torque * (torque_limit / torque_norm)
    coupling_wrenches[body_id] = wp.spatial_vector(force, torque)


def create_parser() -> argparse.ArgumentParser:
    parser = newton.examples.create_parser()
    parser.add_argument(
        "--layout-report",
        type=Path,
        default=Path("logs/reference_layout_5.json"),
    )
    parser.add_argument(
        "--robot",
        type=Path,
        default=Path("assets/runtime/robot/rm75_gripper_no_plug.urdf"),
    )
    parser.add_argument(
        "--rj45-dir",
        type=Path,
        default=Path("assets/runtime/rj45"),
    )
    parser.add_argument(
        "--focus",
        choices=("overview", "tool", "socket"),
        default="overview",
    )
    parser.add_argument(
        "--cable-physics",
        choices=("static", "vbd-sag"),
        default="vbd-sag",
    )
    parser.add_argument(
        "--cable-layout",
        choices=("clear-drop", "official-loop"),
        default="clear-drop",
        help=(
            "clear-drop preserves the official plug exit and cable discretization "
            "but removes the self-intersecting demonstration loops."
        ),
    )
    parser.add_argument(
        "--coupling-mode",
        choices=("one-way-preview", "proxy-two-way"),
        default="one-way-preview",
        help="Use the patched MJWarp->VBD proxy path for robot/cable two-way feedback.",
    )
    parser.add_argument(
        "--privileged-approach",
        action="store_true",
        help="Move the arm toward the known pre-insert joint pose while logging proxy feedback.",
    )
    parser.add_argument(
        "--approach-duration-s",
        type=float,
        default=8.0,
        help="Joint-target interpolation time for privileged approach.",
    )
    parser.add_argument(
        "--proxy-relaxation",
        type=float,
        default=0.001,
        help="VBD-to-MJWarp feedback relaxation; explicit light-cable coupling needs a conservative value.",
    )
    parser.add_argument(
        "--proxy-iterations",
        type=int,
        default=1,
        help="Proxy coupling passes per physics substep.",
    )
    parser.add_argument(
        "--cable-root-feedback-force-limit",
        type=float,
        default=0.5,
        help="Maximum harvested cable-root force sent to the robot [N].",
    )
    parser.add_argument(
        "--cable-root-feedback-torque-limit",
        type=float,
        default=0.05,
        help="Maximum harvested cable-root torque sent to the robot [N*m].",
    )
    parser.add_argument(
        "--cable-contact-feedback-force-limit",
        type=float,
        default=0.25,
        help="Maximum cable/robot contact force per proxy body [N].",
    )
    parser.add_argument(
        "--cable-contact-feedback-torque-limit",
        type=float,
        default=0.025,
        help="Maximum cable/robot contact torque per proxy body [N*m].",
    )
    parser.add_argument(
        "--far-end-mode",
        choices=("free", "fixed"),
        default="free",
    )
    parser.add_argument(
        "--cable-gripper-contact",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable dynamic cable contact against the complete RM75 and gripper; "
            "--no-cable-gripper-contact is diagnostic only."
        ),
    )
    parser.add_argument(
        "--gripper-position",
        choices=("open", "grasp", "closed"),
        default="grasp",
        help="open=0.82 rad; grasp=0.19 rad around the 14.18 mm RJ45 body; closed=0 rad pad-to-pad.",
    )
    parser.add_argument(
        "--plug-world-z-rotation-deg",
        type=float,
        default=180.0,
        help="World-Z rotation applied together to the plug, latch, and cable [deg].",
    )
    parser.add_argument(
        "--plug-world-z-offset-m",
        type=float,
        default=0.010,
        help="World-Z translation applied together to the plug, latch, and cable [m].",
    )
    parser.add_argument(
        "--socket-world-x-rotation-deg",
        type=float,
        default=None,
        help="World-X upright correction [deg]; defaults to exact automatic alignment with world +Z.",
    )
    parser.add_argument(
        "--cable-density",
        type=float,
        default=1000.0,
        help="Cable capsule density [kg/m^3].",
    )
    parser.add_argument(
        "--cable-bend-stiffness",
        type=float,
        default=0.001,
        help="Per-joint cable bend stiffness [N*m/rad].",
    )
    parser.add_argument(
        "--cable-bend-damping",
        type=float,
        default=0.001,
        help="Per-joint cable bend damping [N*m*s/rad].",
    )
    return parser


def normalize_xyzw_from_wxyz(values: list[float]) -> np.ndarray:
    quaternion = np.asarray([values[1], values[2], values[3], values[0]], dtype=np.float64)
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(norm) or norm < 1.0e-12:
        raise ValueError(f"invalid layout quaternion: {values}")
    return quaternion / norm


def rotate_xyzw(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    xyz = quaternion[:3]
    w = quaternion[3]
    return vector + 2.0 * (w * np.cross(xyz, vector) + np.cross(xyz, np.cross(xyz, vector)))


def multiply_xyzw(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    xyz = left[3] * right[:3] + right[3] * left[:3] + np.cross(left[:3], right[:3])
    w = left[3] * right[3] - np.dot(left[:3], right[:3])
    result = np.asarray([*xyz, w], dtype=np.float64)
    return result / np.linalg.norm(result)


def world_z_rotation_xyzw(degrees: float) -> np.ndarray:
    half_angle = math.radians(degrees) / 2.0
    return np.asarray(
        [0.0, 0.0, math.sin(half_angle), math.cos(half_angle)],
        dtype=np.float64,
    )


def world_x_rotation_xyzw(degrees: float) -> np.ndarray:
    half_angle = math.radians(degrees) / 2.0
    return np.asarray(
        [math.sin(half_angle), 0.0, 0.0, math.cos(half_angle)],
        dtype=np.float64,
    )


def build_clear_drop_centerline(
    official_world_points: list[np.ndarray],
) -> list[np.ndarray]:
    """Replace the official double loop with a smooth, collision-ready exit path."""
    if len(official_world_points) <= CABLE_KINEMATIC_COUNT:
        raise ValueError("Cable centerline needs dynamic points after its plug exit")

    points = [np.asarray(point, dtype=np.float64).copy() for point in official_world_points]
    segment_lengths = [
        float(np.linalg.norm(points[index] - points[index - 1]))
        for index in range(1, len(points))
    ]
    if min(segment_lengths) <= 1.0e-8:
        raise ValueError("Cable centerline contains a zero-length segment")

    # Keep the exact connector root, then leave the gripper linkage slab
    # (roughly world Y +/- 12.5 mm in the grasp pose) within the filtered
    # strain-relief prefix. Preserving the original first four points sent the
    # cable straight down through 4C2_baselink before contact was enabled.
    result = [points[0]]
    exit_segment_count = max(
        1,
        min(CABLE_CLEAR_EXIT_RAMP_SEGMENTS, len(points) - 1),
    )
    for index in range(1, len(points)):
        phase = min(1.0, index / float(exit_segment_count))
        # Start the lateral bend immediately and reach the requested tilt by
        # the last filtered segment.
        tilt = math.radians(CABLE_CLEAR_EXIT_TILT_DEG) * math.sqrt(phase)
        direction = np.asarray(
            [0.0, -math.sin(tilt), -math.cos(tilt)],
            dtype=np.float64,
        )
        result.append(result[-1] + segment_lengths[index - 1] * direction)
    return result


def resolve_initial_robot_body_world_xform(
    robot_path: Path,
    robot_pos: np.ndarray,
    robot_quat: np.ndarray,
    body_leaf: str,
    gripper_command: float,
    device: str,
) -> np.ndarray:
    """Run an FK probe before body-local connector shapes are authored."""
    probe_builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    probe_builder.add_urdf(
        str(robot_path.resolve()),
        xform=wp.transform(robot_pos, wp.quat(*robot_quat)),
        floating=False,
        collapse_fixed_joints=False,
        force_position_velocity_actuation=True,
        override_root_xform=True,
    )
    probe_model = probe_builder.finalize(device)
    probe_indices = resolve_rm75_indices(probe_model)
    probe_q = probe_model.joint_q.numpy()
    for q_index, multiplier in zip(
        probe_indices.gripper_q_indices,
        GRIPPER_MIMIC_MULTIPLIERS,
        strict=True,
    ):
        probe_q[q_index] = multiplier * gripper_command
    probe_model.joint_q.assign(probe_q)
    probe_model.joint_qd.zero_()
    newton.eval_fk(
        probe_model,
        probe_model.joint_q,
        probe_model.joint_qd,
        probe_model,
    )
    body_by_leaf = {
        str(label).rsplit("/", 1)[-1]: body_id
        for body_id, label in enumerate(probe_model.body_label)
    }
    if body_leaf not in body_by_leaf:
        raise RuntimeError(f"FK probe could not resolve body {body_leaf!r}")
    return probe_model.body_q.numpy()[body_by_leaf[body_leaf]].astype(np.float64)


def find_prim(layout: dict, path: str) -> dict:
    matches = [record for record in layout["prims"] if record["path"] == path]
    if len(matches) != 1:
        raise RuntimeError(f"layout must contain exactly one {path!r}, got {len(matches)}")
    return matches[0]


def read_obj_vertices(path: Path) -> np.ndarray:
    vertices = [
        [float(value) for value in line.split()[1:4]]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.startswith("v ")
    ]
    if not vertices:
        raise RuntimeError(f"OBJ has no vertices: {path}")
    return np.asarray(vertices, dtype=np.float64)


class Example:
    """RM75, movable gripper, and cable-bearing RJ45 coupled scene."""

    def __init__(self, viewer, args) -> None:
        self.viewer = viewer
        self.sim_time = 0.0
        gripper_command = {
            "open": GRIPPER_OPEN_RAD,
            "grasp": GRIPPER_GRASP_RAD,
            "closed": GRIPPER_CLOSED_RAD,
        }[args.gripper_position]
        layout = json.loads(args.layout_report.read_text(encoding="utf-8"))
        metadata = yaml.safe_load((args.rj45_dir / "metadata.yaml").read_text(encoding="utf-8"))
        cable_data = json.loads((args.rj45_dir / "cable_curve.json").read_text(encoding="utf-8"))

        robot_record = find_prim(layout, "/World/RM75_fixed_gripper")
        socket_record = find_prim(layout, "/World/socket")
        old_plug_records = [
            record
            for record in layout["prims"]
            if record["path"].endswith("/tn__4C2_rigid_body_/rj45_plug")
        ]
        if len(old_plug_records) != 1:
            raise RuntimeError(f"could not resolve old layout plug frame: {len(old_plug_records)} matches")
        old_plug_record = old_plug_records[0]

        robot_pos = np.asarray(robot_record["world_translation_m"], dtype=np.float64)
        robot_quat = normalize_xyzw_from_wxyz(robot_record["world_quaternion_wxyz"])
        plug_pos = np.asarray(old_plug_record["world_translation_m"], dtype=np.float64)
        plug_pos[2] += args.plug_world_z_offset_m
        plug_quat = normalize_xyzw_from_wxyz(old_plug_record["world_quaternion_wxyz"])
        plug_quat = multiply_xyzw(
            world_z_rotation_xyzw(args.plug_world_z_rotation_deg),
            plug_quat,
        )
        socket_pos = np.asarray(socket_record["world_translation_m"], dtype=np.float64)
        socket_quat = normalize_xyzw_from_wxyz(socket_record["world_quaternion_wxyz"])
        socket_quat = multiply_xyzw(
            np.asarray([0.0, 0.0, 1.0, 0.0], dtype=np.float64),
            socket_quat,
        )
        socket_opening_before_upright = rotate_xyzw(
            socket_quat,
            np.asarray([0.0, -1.0, 0.0], dtype=np.float64),
        )
        socket_world_x_rotation_deg = (
            args.socket_world_x_rotation_deg
            if args.socket_world_x_rotation_deg is not None
            else math.degrees(
                math.atan2(
                    float(socket_opening_before_upright[1]),
                    float(socket_opening_before_upright[2]),
                )
            )
        )
        socket_quat = multiply_xyzw(
            world_x_rotation_xyzw(socket_world_x_rotation_deg),
            socket_quat,
        )
        socket_opening_axis_world = rotate_xyzw(
            socket_quat,
            np.asarray([0.0, -1.0, 0.0], dtype=np.float64),
        )
        if not np.allclose(
            socket_opening_axis_world,
            np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
            atol=1.0e-9,
        ):
            raise RuntimeError(
                "Socket opening axis is not aligned with world +Z: "
                f"{socket_opening_axis_world.tolist()}"
            )
        socket_local_vertices = read_obj_vertices(args.rj45_dir / "socket.obj")
        socket_rotated_vertices = np.asarray(
            [rotate_xyzw(socket_quat, vertex) for vertex in socket_local_vertices],
            dtype=np.float64,
        )
        socket_local_bottom_z = float(socket_rotated_vertices[:, 2].min())
        socket_pos[2] = TABLE_TOP_SURFACE_Z_M - socket_local_bottom_z
        socket_bottom_z = socket_pos[2] + socket_local_bottom_z
        if not math.isclose(
            socket_bottom_z,
            TABLE_TOP_SURFACE_Z_M,
            abs_tol=1.0e-9,
        ):
            raise RuntimeError(
                f"Socket/table height mismatch: {socket_bottom_z} vs {TABLE_TOP_SURFACE_Z_M}"
            )
        if not (
            CONNECTOR_SHAPE_CFG.has_shape_collision
            and TABLE_SHAPE_CFG.has_shape_collision
            and CONNECTOR_SHAPE_CFG.collision_group != 0
            and TABLE_SHAPE_CFG.collision_group != 0
        ):
            raise RuntimeError("Socket and table must both have active shape collision")

        canonical = metadata["canonical_transforms_xyzw"]
        canonical_plug_pos = np.asarray(canonical["/World/Plug"][:3], dtype=np.float64)
        canonical_latch_pos = np.asarray(canonical["/World/Latch"][:3], dtype=np.float64)
        latch_pos = plug_pos + rotate_xyzw(plug_quat, canonical_latch_pos - canonical_plug_pos)
        plug_local_vertices = read_obj_vertices(args.rj45_dir / "plug.obj")
        corrected_cable_points, cable_tail_translation = reanchor_cable_to_plug_tail(
            cable_data["points_world_m"],
            plug_local_vertices,
        )
        official_cable_points = [
            plug_pos
            + rotate_xyzw(
                plug_quat,
                np.asarray(point, dtype=np.float64) - canonical_plug_pos,
            )
            for point in corrected_cable_points
        ]
        cable_points = (
            build_clear_drop_centerline(official_cable_points)
            if args.cable_layout == "clear-drop"
            else official_cable_points
        )
        cable_quaternions = newton.utils.create_parallel_transport_cable_quaternions(
            [wp.vec3(*point) for point in cable_points]
        )
        initial_mount_world = (
            resolve_initial_robot_body_world_xform(
                args.robot,
                robot_pos,
                robot_quat,
                "rj45_mount",
                gripper_command,
                args.device or "cuda:0",
            )
            if args.coupling_mode == "proxy-two-way"
            else None
        )

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        SolverVBD.register_custom_attributes(builder, dahl_defaults_enabled=False)
        builder.rigid_gap = 0.005
        builder.add_ground_plane()
        builder.add_shape_box(
            -1,
            xform=wp.transform(
                (0.0, -0.35, TABLE_TOP_CENTER_Z_M),
                wp.quat_identity(),
            ),
            hx=0.9,
            hy=0.6,
            hz=TABLE_TOP_HALF_HEIGHT_M,
            cfg=TABLE_SHAPE_CFG,
            color=(0.42, 0.26, 0.14),
            label="layout_table_top",
        )
        builder.add_shape_box(
            -1,
            xform=wp.transform((0.0, -0.35, 0.35), wp.quat_identity()),
            hx=0.75,
            hy=0.45,
            hz=0.35,
            cfg=TABLE_SHAPE_CFG,
            color=(0.92, 0.92, 0.88),
            label="layout_table_base",
        )
        robot_body_start = len(builder.body_q)
        builder.add_urdf(
            str(args.robot.resolve()),
            xform=wp.transform(robot_pos, wp.quat(*robot_quat)),
            floating=False,
            collapse_fixed_joints=False,
            force_position_velocity_actuation=True,
            override_root_xform=True,
        )
        robot_body_ids = tuple(range(robot_body_start, len(builder.body_q)))
        robot_body_by_leaf = {
            str(builder.body_label[body_id]).rsplit("/", 1)[-1]: body_id
            for body_id in robot_body_ids
        }
        mount_body_id = robot_body_by_leaf["rj45_mount"]
        cable_anchor_initial_xform = builder.body_q[mount_body_id]
        cable_anchor_body_id = builder.add_body(
            xform=cable_anchor_initial_xform,
            label="rj45_cable_anchor_proxy",
        )
        gripper_builder_body_ids = tuple(
            body_id
            for label, body_id in robot_body_by_leaf.items()
            if label == "4C2_baselink" or label.startswith("4C2_Link")
        )
        gripper_builder_shape_ids = tuple(
            shape_id
            for body_id in gripper_builder_body_ids
            for shape_id in builder.body_shapes[body_id]
        )
        robot_collision_builder_body_ids = tuple(
            body_id for body_id in robot_body_ids if body_id != mount_body_id
        )
        robot_collision_builder_shape_ids = tuple(
            shape_id
            for body_id in robot_collision_builder_body_ids
            for shape_id in builder.body_shapes[body_id]
        )
        for first_index, first_shape in enumerate(robot_collision_builder_shape_ids):
            for second_shape in robot_collision_builder_shape_ids[first_index + 1 :]:
                # The complete robot is source-owned and solved by MJWarp. VBD
                # receives it only as cable-contact proxies, so proxy-proxy
                # separation must never be added to the robot articulation.
                builder.add_shape_collision_filter_pair(first_shape, second_shape)
        if args.cable_physics == "vbd-sag" and args.coupling_mode == "one-way-preview":
            for body_id in robot_body_ids:
                builder.body_mass[body_id] = 0.0
                builder.body_inv_mass[body_id] = 0.0
                builder.body_inertia[body_id] = wp.mat33(0.0)
                builder.body_inv_inertia[body_id] = wp.mat33(0.0)

        plug_mesh = newton.Mesh.create_from_file(str((args.rj45_dir / "plug.obj").resolve()))
        latch_mesh = newton.Mesh.create_from_file(str((args.rj45_dir / "latch.obj").resolve()))
        socket_mesh = newton.Mesh.create_from_file(str((args.rj45_dir / "socket.obj").resolve()))
        plug_shape_body = mount_body_id if args.coupling_mode == "proxy-two-way" else -1
        if plug_shape_body >= 0:
            mount_world = wp.transform(*initial_mount_world)
            plug_shape_xform = wp.transform_multiply(
                wp.transform_inverse(mount_world),
                wp.transform(plug_pos, wp.quat(*plug_quat)),
            )
            latch_shape_xform = wp.transform_multiply(
                wp.transform_inverse(mount_world),
                wp.transform(latch_pos, wp.quat(*plug_quat)),
            )
        else:
            plug_shape_xform = wp.transform(plug_pos, wp.quat(*plug_quat))
            latch_shape_xform = wp.transform(latch_pos, wp.quat(*plug_quat))
        plug_shape = builder.add_shape_mesh(
            plug_shape_body,
            mesh=plug_mesh,
            xform=plug_shape_xform,
            cfg=DYNAMIC_CONNECTOR_SHAPE_CFG,
            color=(0.10, 0.55, 0.95),
            label="official_newton_plug_preview",
        )
        latch_shape = builder.add_shape_mesh(
            plug_shape_body,
            mesh=latch_mesh,
            xform=latch_shape_xform,
            cfg=DYNAMIC_CONNECTOR_SHAPE_CFG,
            color=(0.95, 0.65, 0.10),
            label="official_newton_latch_preview",
        )
        socket_shape = builder.add_shape_mesh(
            -1,
            mesh=socket_mesh,
            xform=wp.transform(socket_pos, wp.quat(*socket_quat)),
            cfg=CONNECTOR_SHAPE_CFG,
            color=(0.20, 0.80, 0.35),
            label="official_newton_socket_preview",
        )
        connector_shapes = (plug_shape, latch_shape, socket_shape)
        for gripper_shape in gripper_builder_shape_ids:
            # Plug/latch are rigidly mounted source geometry. Letting VBD resolve
            # their intentional grasp overlap against source-owned proxy fingers
            # injects a non-physical impulse into the cable-root reaction.
            builder.add_shape_collision_filter_pair(gripper_shape, plug_shape)
            builder.add_shape_collision_filter_pair(gripper_shape, latch_shape)
        rod_bodies, cable_joint_ids = builder.add_rod(
            positions=[wp.vec3(*point) for point in cable_points],
            quaternions=cable_quaternions,
            radius=0.00325,
            cfg=dataclasses.replace(
                builder.default_shape_cfg,
                density=args.cable_density,
                ke=CONTACT_KE,
                kd=CONTACT_KD,
                mu=2.0,
            ),
            bend_stiffness=args.cable_bend_stiffness,
            bend_damping=args.cable_bend_damping,
            label="official_newton_cable_preview",
            color=(0.08, 0.25, 0.80),
            body_frame_origin="com",
            wrap_in_articulation=args.coupling_mode != "proxy-two-way",
        )
        cable_builder_shape_ids = tuple(
            tuple(builder.body_shapes[body_id]) for body_id in rod_bodies
        )
        for first_index, first_shapes in enumerate(cable_builder_shape_ids):
            # Joint-connected capsules overlap at their shared centerline point.
            # Ignore first- and second-neighbor pairs so that this intentional
            # overlap is not interpreted as cable self-contact.
            for second_index in range(
                first_index + 1,
                min(first_index + 3, len(cable_builder_shape_ids)),
            ):
                for first_shape in first_shapes:
                    for second_shape in cable_builder_shape_ids[second_index]:
                        builder.add_shape_collision_filter_pair(first_shape, second_shape)
        if not args.cable_gripper_contact:
            for body_id in rod_bodies:
                for cable_shape in builder.body_shapes[body_id]:
                    for robot_shape in robot_collision_builder_shape_ids:
                        builder.add_shape_collision_filter_pair(cable_shape, robot_shape)
        cable_joint_ids = tuple(cable_joint_ids)
        for body_id in rod_bodies[:CABLE_KINEMATIC_COUNT]:
            for cable_shape in builder.body_shapes[body_id]:
                for connector_shape in connector_shapes:
                    builder.add_shape_collision_filter_pair(cable_shape, connector_shape)
                for gripper_shape in gripper_builder_shape_ids:
                    # These segments are embedded in the plug strain relief and
                    # grasp envelope. The remaining dynamic cable still collides
                    # with every gripper link.
                    builder.add_shape_collision_filter_pair(cable_shape, gripper_shape)
        root_attachment = None
        if args.coupling_mode == "proxy-two-way":
            root_attachment = builder.add_joint_fixed(
                parent=cable_anchor_body_id,
                child=rod_bodies[0],
                parent_xform=wp.transform_multiply(
                    wp.transform_inverse(cable_anchor_initial_xform),
                    builder.body_q[rod_bodies[0]],
                ),
                child_xform=wp.transform_identity(),
                label="rj45_cable_root_fixed",
            )
            builder.add_articulation(
                [*cable_joint_ids, root_attachment],
                label="rj45_cable_articulation",
            )
        if args.cable_physics == "static":
            fixed_cable_bodies = tuple(rod_bodies)
        elif args.coupling_mode == "proxy-two-way":
            fixed_cable_bodies = (rod_bodies[-1],) if args.far_end_mode == "fixed" else ()
        elif args.far_end_mode == "fixed":
            fixed_cable_bodies = (*rod_bodies[:CABLE_KINEMATIC_COUNT], rod_bodies[-1])
        else:
            fixed_cable_bodies = tuple(rod_bodies[:CABLE_KINEMATIC_COUNT])
        for body_id in fixed_cable_bodies:
            builder.body_mass[body_id] = 0.0
            builder.body_inv_mass[body_id] = 0.0
            builder.body_inertia[body_id] = wp.mat33(0.0)
            builder.body_inv_inertia[body_id] = wp.mat33(0.0)

        builder.color()
        self.model = builder.finalize(args.device or "cuda:0")
        self.indices = resolve_rm75_indices(self.model)
        if args.coupling_mode == "proxy-two-way":
            configure_position_pd(self.model, self.indices)
            configure_gripper_pd(self.model, self.indices)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        for state in (self.state_0, self.state_1):
            joint_q = state.joint_q.numpy()
            joint_qd = state.joint_qd.numpy()
            for q_index, qd_index, multiplier in zip(
                self.indices.gripper_q_indices,
                self.indices.gripper_qd_indices,
                GRIPPER_MIMIC_MULTIPLIERS,
                strict=True,
            ):
                joint_q[q_index] = multiplier * gripper_command
                joint_qd[qd_index] = 0.0
            state.joint_q.assign(joint_q)
            state.joint_qd.assign(joint_qd)
        newton.eval_fk(
            self.model,
            self.state_0.joint_q,
            self.state_0.joint_qd,
            self.state_0,
        )
        newton.eval_fk(
            self.model,
            self.state_1.joint_q,
            self.state_1.joint_qd,
            self.state_1,
        )
        if initial_mount_world is not None:
            fk_mount_world = self.state_0.body_q.numpy()[mount_body_id]
            if not np.allclose(
                fk_mount_world,
                initial_mount_world,
                atol=2.0e-5,
            ):
                raise RuntimeError(
                    "Connector FK probe disagrees with the finalized rj45_mount pose: "
                    f"probe={initial_mount_world.tolist()}, final={fk_mount_world.tolist()}"
                )
        model_body_q = self.model.body_q.numpy()
        model_body_q[cable_anchor_body_id] = model_body_q[mount_body_id]
        self.model.body_q.assign(model_body_q)
        for state in (self.state_0, self.state_1):
            state_body_q = state.body_q.numpy()
            state_body_q[cable_anchor_body_id] = state_body_q[mount_body_id]
            state.body_q.assign(state_body_q)
        if root_attachment is not None:
            initial_body_q = self.state_0.body_q.numpy()
            mount_q = initial_body_q[mount_body_id]
            root_q = initial_body_q[rod_bodies[0]]
            inverse_mount_quat = np.asarray(
                [-mount_q[3], -mount_q[4], -mount_q[5], mount_q[6]],
                dtype=np.float64,
            )
            root_parent_position = rotate_xyzw(
                inverse_mount_quat,
                root_q[:3] - mount_q[:3],
            )
            root_parent_quaternion = multiply_xyzw(
                inverse_mount_quat,
                root_q[3:7],
            )
            joint_parent_xforms = self.model.joint_X_p.numpy()
            joint_parent_xforms[root_attachment] = np.asarray(
                [*root_parent_position, *root_parent_quaternion],
                dtype=np.float32,
            )
            self.model.joint_X_p.assign(joint_parent_xforms)
        self.control = self.model.control()
        initial_joint_target = self.control.joint_target_q.numpy().copy()
        state_joint_q = self.state_0.joint_q.numpy()
        controlled_q_indices = (
            *self.indices.arm_q_indices,
            *self.indices.gripper_q_indices,
        )
        for q_index in controlled_q_indices:
            initial_joint_target[q_index] = state_joint_q[q_index]
        self.control.joint_target_q.assign(initial_joint_target)
        self.control.joint_target_qd.zero_()
        self.contacts = self.model.contacts()
        shape_transforms = self.model.shape_transform.numpy()
        if plug_shape_body >= 0:
            mount_world_transform = wp.transform(
                *self.state_0.body_q.numpy()[mount_body_id]
            )
            plug_world_transform = wp.transform_multiply(
                mount_world_transform,
                wp.transform(*shape_transforms[plug_shape]),
            )
            latch_world_transform = wp.transform_multiply(
                mount_world_transform,
                wp.transform(*shape_transforms[latch_shape]),
            )
        else:
            plug_world_transform = wp.transform(*shape_transforms[plug_shape])
            latch_world_transform = wp.transform(*shape_transforms[latch_shape])
        plug_world_position = np.asarray(plug_world_transform.p, dtype=np.float64)
        latch_world_position = np.asarray(latch_world_transform.p, dtype=np.float64)
        if not np.allclose(
            plug_world_position,
            plug_pos,
            atol=2.0e-5,
        ):
            raise RuntimeError(
                "Plug was not authored in the requested world pose: "
                f"actual={plug_world_position.tolist()}, requested={plug_pos.tolist()}"
            )
        self.model.collide(self.state_0, self.contacts)
        initial_contact_count = int(self.contacts.rigid_contact_count.numpy()[0])
        initial_shape0 = self.contacts.rigid_contact_shape0.numpy()[:initial_contact_count]
        initial_shape1 = self.contacts.rigid_contact_shape1.numpy()[:initial_contact_count]
        cable_shape_set = {
            shape_id
            for body_id in rod_bodies
            for shape_id in self.model.body_shapes[body_id]
        }
        robot_collision_shape_set = set(robot_collision_builder_shape_ids)
        initial_cable_robot_contacts = sum(
            1
            for shape0, shape1 in zip(initial_shape0, initial_shape1, strict=True)
            if (
                int(shape0) in cable_shape_set
                and int(shape1) in robot_collision_shape_set
            )
            or (
                int(shape1) in cable_shape_set
                and int(shape0) in robot_collision_shape_set
            )
        )
        if (
            args.cable_gripper_contact
            and args.cable_layout == "clear-drop"
            and initial_cable_robot_contacts != 0
        ):
            raise RuntimeError(
                "Cable starts interpenetrating the robot despite the clear-drop layout: "
                f"{initial_cable_robot_contacts} contacts"
            )
        if args.coupling_mode == "proxy-two-way":
            shape_body = self.model.shape_body.numpy()
            joint_parent = self.model.joint_parent.numpy()
            joint_child = self.model.joint_child.numpy()
            robot_body_set = set(robot_body_ids)
            cable_body_set = set(rod_bodies)
            robot_joint_ids = tuple(
                joint_id
                for joint_id, child in enumerate(joint_child)
                if int(child) in robot_body_set
                and (int(joint_parent[joint_id]) < 0 or int(joint_parent[joint_id]) in robot_body_set)
            )
            robot_shape_ids = tuple(
                shape_id for shape_id, body_id in enumerate(shape_body) if int(body_id) in robot_body_set
            )
            cable_shape_ids = tuple(
                shape_id
                for shape_id, body_id in enumerate(shape_body)
                if int(body_id) in cable_body_set or int(body_id) < 0
            )
            proxy_body_ids = robot_collision_builder_body_ids
            proxy_shape_ids = tuple(
                shape_id for shape_id, body_id in enumerate(shape_body) if int(body_id) in set(proxy_body_ids)
            )
            proxy_shape_set = set(proxy_shape_ids)
            robot_shape_ids = tuple(shape_id for shape_id in robot_shape_ids if shape_id not in proxy_shape_set)
            entries = (
                SolverCoupled.Entry(
                    name="mjwarp",
                    solver=lambda view: SolverMuJoCo(
                        view,
                        disable_contacts=True,
                        iterations=50,
                        ls_iterations=20,
                        update_data_interval=0,
                    ),
                    bodies=robot_body_ids,
                    joints=robot_joint_ids,
                    shapes=robot_shape_ids,
                ),
                SolverCoupled.Entry(
                    name="vbd",
                    solver=lambda view: SolverVBD(
                        view,
                        iterations=12,
                        rigid_contact_hard=True,
                        rigid_avbd_contact_alpha=0.0,
                        rigid_body_contact_buffer_size=512,
                    ),
                    bodies=tuple(rod_bodies),
                    joints=(*cable_joint_ids, root_attachment),
                    shapes=tuple(dict.fromkeys((*cable_shape_ids, *proxy_shape_ids))),
                ),
            )
            coupling = SolverCoupledProxy.Config(
                proxies=(
                    SolverCoupledProxy.Proxy(
                        source="mjwarp",
                        destination="vbd",
                        bodies=proxy_body_ids,
                        mode="staggered",
                        proxy_relaxation=float(args.proxy_relaxation),
                        proxy_relaxation_mode="fixed",
                        collision_pipeline=lambda view: newton.CollisionPipeline(
                            view,
                            rigid_contact_max=4096,
                        ),
                        collide_interval=1,
                    ),
                    SolverCoupledProxy.Proxy(
                        source="mjwarp",
                        destination="vbd",
                        bodies=(mount_body_id,),
                        proxy_bodies=(cable_anchor_body_id,),
                        mode="staggered",
                        proxy_relaxation=float(args.proxy_relaxation),
                        proxy_relaxation_mode="fixed",
                    ),
                ),
                iterations=int(args.proxy_iterations),
            )
            self.solver = SolverCoupledProxy(self.model, entries=entries, coupling=coupling)
            self._proxy_feedback = tuple(
                mapping.coupling_forces for mapping in self.solver._proxy_mappings
            )
            self._proxy_feedback_limits = (
                (
                    float(args.cable_contact_feedback_force_limit),
                    float(args.cable_contact_feedback_torque_limit),
                ),
                (
                    float(args.cable_root_feedback_force_limit),
                    float(args.cable_root_feedback_torque_limit),
                ),
            )
            self._vbd_entry = self.solver._entries["vbd"]
            self._vbd_global_to_local = self._vbd_entry.body_global_to_local.numpy()
        else:
            self.solver = (
                SolverVBD(
                self.model,
                iterations=12,
                rigid_contact_hard=True,
                rigid_avbd_contact_alpha=0.0,
                rigid_body_contact_buffer_size=256,
            )
                if args.cable_physics == "vbd-sag"
                else None
            )
            self._proxy_feedback = None
            self._proxy_feedback_limits = ()
            self._vbd_entry = None
            self._vbd_global_to_local = None
        self.cable_physics = args.cable_physics
        self.cable_layout = args.cable_layout
        self._cable_gripper_contact = bool(args.cable_gripper_contact)
        self.coupling_mode = args.coupling_mode
        self.privileged_approach = bool(args.privileged_approach)
        self.approach_duration_s = float(args.approach_duration_s)
        self._initial_joint_target = initial_joint_target
        self._approach_target = initial_joint_target.copy()
        for q_index, target in zip(
            self.indices.arm_q_indices,
            PRIVILEGED_PREINSERT_Q_RAD,
            strict=True,
        ):
            self._approach_target[q_index] = target
        self.far_end_mode = args.far_end_mode
        self.gripper_position = args.gripper_position
        self.cable_density = args.cable_density
        self.cable_bend_stiffness = args.cable_bend_stiffness
        self.cable_bend_damping = args.cable_bend_damping
        self.plug_world_z_rotation_deg = args.plug_world_z_rotation_deg
        self.plug_world_z_offset_m = args.plug_world_z_offset_m
        self.cable_tail_translation_canonical = cable_tail_translation
        self.socket_world_x_rotation_deg = socket_world_x_rotation_deg
        self.socket_opening_axis_world = socket_opening_axis_world
        self.socket_bottom_z = socket_bottom_z
        self.rod_bodies = tuple(rod_bodies)
        self.robot_body_ids = tuple(robot_body_ids)
        self.robot_collision_body_ids = tuple(robot_collision_builder_body_ids)
        self.cable_anchor_body_id = cable_anchor_body_id
        body_labels = [str(label).rsplit("/", 1)[-1] for label in self.model.body_label]
        self.gripper_body_ids = tuple(
            body_id
            for body_id, label in enumerate(body_labels)
            if label == "4C2_baselink" or label.startswith("4C2_Link")
        )
        cable_masses = self.model.body_mass.numpy()[rod_bodies]
        dynamic_mass_end = -1 if args.far_end_mode == "fixed" else None
        body_transforms = self.state_0.body_q.numpy()
        self._initial_body_q = body_transforms.copy()
        self._dynamic_cable_body_ids = tuple(
            rod_bodies[CABLE_KINEMATIC_COUNT:dynamic_mass_end]
        )
        self._peak_gripper_contact_count = 0
        self._peak_robot_contact_count = 0
        self._peak_cable_contact_counts = np.zeros(len(rod_bodies), dtype=np.int64)
        self._peak_proxy_feedback = 0.0
        self._peak_arm_velocity = 0.0
        self._peak_arm_target_error = 0.0
        coupled_actuator_diagnostics = None
        if args.coupling_mode == "proxy-two-way":
            mjwarp_entry = self.solver._entries["mjwarp"]
            mjwarp_solver = mjwarp_entry.solver
            local_modes = mjwarp_entry.view.joint_target_mode.numpy()
            local_ke = mjwarp_entry.view.joint_target_ke.numpy()
            local_kd = mjwarp_entry.view.joint_target_kd.numpy()
            actuator_map = getattr(mjwarp_solver, "mjc_actuator_to_newton_idx", None)
            coupled_actuator_diagnostics = {
                "source_joint_count": int(mjwarp_entry.view.joint_count),
                "source_joint_dof_count": int(mjwarp_entry.view.joint_dof_count),
                "target_modes": sorted({int(value) for value in local_modes}),
                "positive_stiffness_dofs": int(np.count_nonzero(local_ke > 0.0)),
                "positive_damping_dofs": int(np.count_nonzero(local_kd > 0.0)),
                "mjc_actuator_to_newton_idx": (
                    None if actuator_map is None else actuator_map.numpy().tolist()
                ),
            }
            self._mjwarp_entry = mjwarp_entry
        else:
            self._mjwarp_entry = None
        print(
            json.dumps(
                {
                    "layout_preview": {
                        "body_count": int(self.model.body_count),
                        "robot_base_position_m": [float(value) for value in body_transforms[0, :3]],
                        "robot_mount_position_m": [
                            float(value)
                            for value in body_transforms[self.indices.mount_body_id, :3]
                        ],
                        "robot_mount_mass_kg": float(
                            self.model.body_mass.numpy()[self.indices.mount_body_id]
                        ),
                        "plug_world_position_m": plug_world_position.tolist(),
                        "plug_world_position_error_m": float(
                            np.linalg.norm(plug_world_position - plug_pos)
                        ),
                        "latch_world_position_m": latch_world_position.tolist(),
                        "cable_anchor_position_m": [
                            float(value)
                            for value in body_transforms[cable_anchor_body_id, :3]
                        ],
                        "cable_root_parent_xform_xyzw": (
                            None
                            if root_attachment is None
                            else self.model.joint_X_p.numpy()[root_attachment].tolist()
                        ),
                        "dynamic_connector_density_kg_m3": (
                            DYNAMIC_CONNECTOR_SHAPE_CFG.density
                        ),
                        "cable_root_position_m": [
                            float(value) for value in body_transforms[rod_bodies[0], :3]
                        ],
                        "cable_tail_position_m": [
                            float(value) for value in body_transforms[rod_bodies[-1], :3]
                        ],
                        "cable_layout": args.cable_layout,
                        "gripper_position": args.gripper_position,
                        "gripper_command_rad": gripper_command,
                        "plug_world_z_rotation_deg": args.plug_world_z_rotation_deg,
                        "plug_world_z_offset_m": args.plug_world_z_offset_m,
                        "socket_world_x_rotation_deg": socket_world_x_rotation_deg,
                        "socket_opening_axis_world": [
                            float(value) for value in socket_opening_axis_world
                        ],
                        "socket_bottom_z_m": socket_bottom_z,
                        "table_top_z_m": TABLE_TOP_SURFACE_Z_M,
                        "socket_table_surface_gap_m": (
                            socket_bottom_z - TABLE_TOP_SURFACE_Z_M
                        ),
                        "socket_collision_enabled": (
                            CONNECTOR_SHAPE_CFG.has_shape_collision
                            and CONNECTOR_SHAPE_CFG.collision_group != 0
                        ),
                        "table_collision_enabled": (
                            TABLE_SHAPE_CFG.has_shape_collision
                            and TABLE_SHAPE_CFG.collision_group != 0
                        ),
                        "gripper_body_count": len(self.gripper_body_ids),
                        "robot_collision_body_count": len(
                            self.robot_collision_body_ids
                        ),
                        "cable_gripper_contact": args.cable_gripper_contact,
                        "cable_robot_contact": args.cable_gripper_contact,
                        "initial_cable_robot_contacts": initial_cable_robot_contacts,
                        "armature_kg_m2": [
                            float(value)
                            for value in self.model.joint_armature.numpy()[
                                list(self.indices.arm_qd_indices)
                            ]
                        ],
                        "proxy_relaxation": args.proxy_relaxation,
                        "proxy_iterations": args.proxy_iterations,
                        "proxy_feedback_limits_force_torque": self._proxy_feedback_limits,
                        "coupled_actuator_diagnostics": coupled_actuator_diagnostics,
                        "dynamic_cable_mass_range_kg": [
                            float(np.min(cable_masses[CABLE_KINEMATIC_COUNT:dynamic_mass_end])),
                            float(np.max(cable_masses[CABLE_KINEMATIC_COUNT:dynamic_mass_end])),
                        ],
                    }
                },
                indent=2,
            )
        )
        self.viewer.set_model(self.model)
        camera = {
            "overview": ((0.9, -1.2, 1.65), (0.0, -0.22, 1.28), 0.35),
            "tool": ((0.55, -0.65, 1.95), (-0.02, 0.0, 1.72), 0.2),
            "socket": ((0.20, -0.72, 0.92), tuple(socket_pos), 0.08),
        }[args.focus]
        self.viewer.set_camera(pos=wp.vec3(*camera[0]), pitch=-15.0, yaw=130.0)
        if hasattr(self.viewer, "camera"):
            self.viewer.camera.look_at(camera[1])
        self.viewer.camera_speed = camera[2]

    def step(self) -> None:
        if self.solver is not None:
            if self.coupling_mode == "proxy-two-way" and self.privileged_approach:
                phase = min(max(self.sim_time / max(self.approach_duration_s, 1.0e-6), 0.0), 1.0)
                blend = phase * phase * (3.0 - 2.0 * phase)
                target = (1.0 - blend) * self._initial_joint_target + blend * self._approach_target
                self.control.joint_target_q.assign(target)
            for _ in range(SUBSTEPS):
                self.state_0.clear_forces()
                if self.coupling_mode == "proxy-two-way":
                    self.solver.step(
                        self.state_0,
                        self.state_1,
                        self.control,
                        None,
                        SIM_DT,
                    )
                else:
                    self.model.collide(self.state_0, self.contacts)
                    self.solver.step(
                        self.state_0,
                        self.state_1,
                        self.control,
                        self.contacts,
                        SIM_DT,
                    )
                if self._proxy_feedback is not None:
                    for feedback, limits in zip(
                        self._proxy_feedback,
                        self._proxy_feedback_limits,
                        strict=True,
                    ):
                        wp.launch(
                            kernel=_clamp_coupling_wrenches,
                            dim=feedback.shape[0],
                            inputs=(feedback, limits[0], limits[1]),
                            device=self.model.device,
                        )
                self.state_0, self.state_1 = self.state_1, self.state_0
            if self.coupling_mode == "proxy-two-way":
                vbd_entry = self.solver._entries["vbd"]
                vbd_solver = vbd_entry.solver
                global_to_local = vbd_entry.body_global_to_local.numpy()
                contact_body_ids = [
                    int(global_to_local[body_id])
                    for body_id in self.robot_collision_body_ids
                    if int(global_to_local[body_id]) >= 0
                ]
                gripper_contact_body_ids = [
                    int(global_to_local[body_id])
                    for body_id in self.gripper_body_ids
                    if int(global_to_local[body_id]) >= 0
                ]
            else:
                vbd_solver = self.solver
                contact_body_ids = list(self.robot_collision_body_ids)
                gripper_contact_body_ids = list(self.gripper_body_ids)
            contact_counts = vbd_solver.body_body_contact_counts.numpy()
            if contact_body_ids:
                self._peak_robot_contact_count = max(
                    self._peak_robot_contact_count,
                    int(np.max(contact_counts[contact_body_ids])),
                )
            if gripper_contact_body_ids:
                self._peak_gripper_contact_count = max(
                    self._peak_gripper_contact_count,
                    int(np.max(contact_counts[gripper_contact_body_ids])),
                )
            if self._vbd_global_to_local is None:
                cable_contact_ids = list(self.rod_bodies)
            else:
                cable_contact_ids = [
                    int(self._vbd_global_to_local[body_id]) for body_id in self.rod_bodies
                ]
            current_cable_counts = np.asarray(
                [
                    int(contact_counts[body_id]) if body_id >= 0 else 0
                    for body_id in cable_contact_ids
                ],
                dtype=np.int64,
            )
            self._peak_cable_contact_counts = np.maximum(
                self._peak_cable_contact_counts,
                current_cable_counts,
            )
            if self._proxy_feedback is not None:
                self._peak_proxy_feedback = max(
                    self._peak_proxy_feedback,
                    *(
                        float(np.max(np.linalg.norm(feedback.numpy(), axis=1)))
                        for feedback in self._proxy_feedback
                    ),
                )
            arm_q = self.state_0.joint_q.numpy()[list(self.indices.arm_q_indices)]
            arm_qd = self.state_0.joint_qd.numpy()[list(self.indices.arm_qd_indices)]
            arm_target = self.control.joint_target_q.numpy()[list(self.indices.arm_q_indices)]
            self._peak_arm_velocity = max(
                self._peak_arm_velocity,
                float(np.max(np.abs(arm_qd))),
            )
            self._peak_arm_target_error = max(
                self._peak_arm_target_error,
                float(np.max(np.abs(arm_q - arm_target))),
            )
        self.sim_time += 1.0 / 60.0

    def render(self) -> None:
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        if self.solver is not None:
            self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    def gui(self, ui) -> None:
        ui.text("RM75 + official Newton cable RJ45")
        ui.text("Layout source: previous Isaac Sim 5.usd")
        ui.text("Blue: plug/cable; orange: latch; green: socket")
        ui.text(
            f"Socket adaptation: +180 deg world Z, "
            f"+{self.socket_world_x_rotation_deg:g} deg world X (opening +Z)"
        )
        ui.text(
            "Socket opening axis world: "
            f"({self.socket_opening_axis_world[0]:.3f}, "
            f"{self.socket_opening_axis_world[1]:.3f}, "
            f"{self.socket_opening_axis_world[2]:.3f})"
        )
        ui.text(
            f"Socket/table gap: "
            f"{(self.socket_bottom_z - TABLE_TOP_SURFACE_Z_M) * 1000.0:.6f} mm"
        )
        ui.text("Socket collision: enabled; table collision: enabled")
        ui.text(f"Plug/cable world-Z rotation: {self.plug_world_z_rotation_deg:g} deg")
        ui.text(f"Plug/cable world-Z offset: {self.plug_world_z_offset_m * 1000.0:g} mm")
        ui.text(
            "Cable root: plug -Y tail / current world -Z end "
            f"(shift {self.cable_tail_translation_canonical[1] * 1000.0:.3f} mm)"
        )
        ui.text(f"Cable physics: {self.cable_physics}")
        ui.text(f"Cable initial layout: {self.cable_layout}")
        ui.text(f"Coupling: {self.coupling_mode}")
        ui.text(f"Privileged approach: {self.privileged_approach}")
        ui.text(f"Peak proxy feedback: {self._peak_proxy_feedback:.3f} N/Nm")
        if self._proxy_feedback_limits:
            ui.text(
                "Proxy feedback caps contact/root: "
                f"{self._proxy_feedback_limits[0][0]:g}/"
                f"{self._proxy_feedback_limits[1][0]:g} N"
            )
        ui.text(f"Peak arm speed: {self._peak_arm_velocity:.3f} rad/s")
        ui.text(f"Peak arm target error: {math.degrees(self._peak_arm_target_error):.3f} deg")
        ui.text(
            f"Cable density/bend: {self.cable_density:g} kg/m^3, "
            f"{self.cable_bend_stiffness:g} N*m/rad"
        )
        ui.text(f"Cable far end: {self.far_end_mode}")
        ui.text(f"Gripper pose: {self.gripper_position} (0=closed, 0.18=grasp, 0.82=open)")
        ui.text(
            "Cable-to-complete-RM75 collision: "
            f"{'enabled' if self._cable_gripper_contact else 'disabled (diagnostic)'}"
        )
        ui.text("Cable capsule orientation: solved by VBD joints")
        ui.text("One-way VBD: robot is kinematic; cable reacts to gripper")
        ui.text("Mouse wheel out: return to full table/socket overview")

    def test_final(self) -> None:
        body_q = self.state_0.body_q.numpy()
        if not np.all(np.isfinite(body_q)):
            raise AssertionError("Cable preview contains a non-finite body transform")
        dynamic_ids = list(self._dynamic_cable_body_ids)
        initial_dynamic_z = self._initial_body_q[dynamic_ids, 2]
        final_dynamic_z = body_q[dynamic_ids, 2]
        tail_body = self.rod_bodies[-1]
        robot_body_displacements = np.linalg.norm(
            body_q[list(self.robot_body_ids), :3]
            - self._initial_body_q[list(self.robot_body_ids), :3],
            axis=1,
        )
        cable_body_displacements = np.linalg.norm(
            body_q[list(self.rod_bodies), :3]
            - self._initial_body_q[list(self.rod_bodies), :3],
            axis=1,
        )
        max_cable_local_index = int(np.argmax(cable_body_displacements))
        max_cable_body_id = int(self.rod_bodies[max_cable_local_index])
        report = {
            "sim_time_s": self.sim_time,
            "cable_physics": self.cable_physics,
            "cable_layout": self.cable_layout,
            "far_end_mode": self.far_end_mode,
            "density_kg_m3": self.cable_density,
            "bend_stiffness_nm_rad": self.cable_bend_stiffness,
            "bend_damping_nms_rad": self.cable_bend_damping,
            "tail_drop_m": float(
                self._initial_body_q[tail_body, 2] - body_q[tail_body, 2]
            ),
            "dynamic_mean_drop_m": float(
                np.mean(initial_dynamic_z) - np.mean(final_dynamic_z)
            ),
            "dynamic_lowest_drop_m": float(
                np.min(initial_dynamic_z) - np.min(final_dynamic_z)
            ),
            "peak_gripper_contact_count": self._peak_gripper_contact_count,
            "peak_robot_contact_count": self._peak_robot_contact_count,
            "peak_cable_contact_counts": self._peak_cable_contact_counts.tolist(),
            "coupling_mode": self.coupling_mode,
            "privileged_approach": self.privileged_approach,
            "peak_proxy_feedback": self._peak_proxy_feedback,
            "peak_arm_velocity_rad_s": self._peak_arm_velocity,
            "peak_arm_target_error_deg": math.degrees(self._peak_arm_target_error),
            "max_body_displacement_m": float(
                np.max(np.linalg.norm(body_q[:, :3] - self._initial_body_q[:, :3], axis=1))
            ),
            "max_robot_body_displacement_m": float(np.max(robot_body_displacements)),
            "max_cable_body_displacement_m": float(np.max(cable_body_displacements)),
            "max_cable_body_index": max_cable_local_index,
            "max_cable_body_initial_position_m": self._initial_body_q[
                max_cable_body_id, :3
            ].tolist(),
            "max_cable_body_final_position_m": body_q[max_cable_body_id, :3].tolist(),
            "final_arm_q_global_rad": self.state_0.joint_q.numpy()[
                list(self.indices.arm_q_indices)
            ].tolist(),
            "final_cable_anchor_position_m": body_q[
                self.cable_anchor_body_id, :3
            ].tolist(),
            "finite": True,
        }
        if self._proxy_feedback is not None:
            report["final_proxy_feedback"] = []
            for feedback in self._proxy_feedback:
                feedback_np = feedback.numpy()
                norms = np.linalg.norm(feedback_np, axis=1)
                max_index = int(np.argmax(norms))
                report["final_proxy_feedback"].append(
                    {
                        "global_body_index": max_index,
                        "wrench_linear_angular": feedback_np[max_index].tolist(),
                        "norm": float(norms[max_index]),
                    }
                )
        if self._mjwarp_entry is not None:
            global_to_local = self._mjwarp_entry.joint_coord_global_to_local.numpy()
            source_local_q = self._mjwarp_entry.state_1.joint_q.numpy()
            report["final_arm_q_mjwarp_view_rad"] = [
                float(source_local_q[int(global_to_local[q_index])])
                for q_index in self.indices.arm_q_indices
            ]
        if self._vbd_entry is not None:
            max_cable_local_body_id = int(
                self._vbd_global_to_local[max_cable_body_id]
            )
            report["max_cable_body_vbd_state_0_position_m"] = (
                self._vbd_entry.state_0.body_q.numpy()[
                    max_cable_local_body_id, :3
                ].tolist()
            )
            report["max_cable_body_vbd_state_1_position_m"] = (
                self._vbd_entry.state_1.body_q.numpy()[
                    max_cable_local_body_id, :3
                ].tolist()
            )
        print(json.dumps({"cable_sag_verification": report}, indent=2))
        if self.cable_physics == "vbd-sag" and self.far_end_mode == "free":
            if report["tail_drop_m"] <= 0.01:
                raise AssertionError(
                    f"Cable tail did not sag at least 10 mm: {report['tail_drop_m']:.6f} m"
                )
        if self.coupling_mode == "proxy-two-way":
            robot_displacement_limit = 2.0 if self.privileged_approach else 0.5
            if report["max_robot_body_displacement_m"] >= robot_displacement_limit:
                raise AssertionError(
                    "Coupled robot became unbounded: "
                    f"max displacement={report['max_robot_body_displacement_m']:.6f} m"
                )
            if report["peak_arm_velocity_rad_s"] >= 10.0:
                raise AssertionError(
                    "Coupled arm velocity became unbounded: "
                    f"peak={report['peak_arm_velocity_rad_s']:.6f} rad/s"
                )
            if report["peak_proxy_feedback"] >= 1.0e4:
                raise AssertionError(
                    "Coupled feedback became unbounded: "
                    f"peak={report['peak_proxy_feedback']:.6f} N/Nm"
                )


if __name__ == "__main__":
    gui_viewer, cli_args = newton.examples.init(create_parser())
    newton.examples.run(Example(gui_viewer, cli_args), cli_args)
