#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/environment_setup.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/robots_simulation.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
"""Phase-0 insertion-ready end-effector frame check for RM75 plug/socket.

Isaac Sim 6.0.1 + Newton/MJWarp may initialize articulations without exposing
Jacobian tensors through the current Articulation API. This script therefore:

1. tries the runtime Articulation Jacobian first;
2. falls back to a plug-FK finite-difference Jacobian if the tensor is missing;
3. keeps socket/contact objects active while avoiding RL/training.

No dynamic_control API is used.
"""

from __future__ import annotations

raise RuntimeError(
    "Obsolete script disabled: this file uses old pre-5.usd base_link FK assumptions. "
    "Use scripts/06_ee_delta_check_lab.py with assets/scenes/5.usd instead."
)

import argparse
import importlib
import math
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path("/home/gtk/rj45_newton_insertion/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

# Script Editor can cache helper modules across runs. Force reload so changes to
# preserve_contact_objects / warning filters are picked up without restarting Kit.
if "phase0_common" in sys.modules:
    del sys.modules["phase0_common"]
import phase0_common as _phase0_common

importlib.reload(_phase0_common)

from phase0_common import (
    ARM_JOINTS,
    PROJECT_ROOT,
    ROBOT_ROOT,
    STAGE_PATH,
    CheckReport,
    ensure_mujoco_variant,
    find_articulation_root,
    find_first_path,
    get_world_transform,
    hide_or_deactivate_non_robot,
    launch_phase0_check,
    markdown_contact_overflow_note,
    open_stage_async,
    relative_translation,
    stop_timeline,
    to_numpy,
    transform_translation,
    write_csv,
)


SOCKET_CANDIDATES = (
    "/World/socket",
    "/World/Socket",
    "/World/rj45_socket",
)

RM75_URDF_JOINT_ORIGINS = (
    ((0.0, 0.0, 0.2405), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.0), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, -0.256, 0.0), (1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.0), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, -0.21, 0.0), (1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.0), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, -0.1725, 0.0), (1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
)

# Fixed chain from link_7 to rj45_plug in the selected URDF:
# Arm_to_gripper: origin xyz="0 0 0" rpy="0 0 1.5707963"
# gripper_to_plug: origin xyz="0 0 0.15" rpy="1.5707963 0 0"
LINK7_TO_PLUG_FIXED = (
    ((0.0, 0.0, 0.0), (0.0, 0.0, 1.5707963)),
    ((0.0, 0.0, 0.15), (1.5707963, 0.0, 0.0)),
)

# Non-singular "ready" pose (radians, joint_1..joint_7).
#
# The all-zeros home pose is a fully-stretched kinematic singularity: the plug
# translational Jacobian collapses to rank 1 (only one Cartesian translation
# direction is reachable), so a world/socket EE-delta test is meaningless there.
# Empirically this bent-elbow pose drops cond(J) from ~2000 to ~16 in the pure
# URDF-FK model. Joint SIGN CONVENTIONS in the imported USD may differ from the
# datasheet, so this is only a default: the cond gate below will FAIL loudly and
# tell you to re-jog if this pose is still singular in your stage. Override with
# --ready-pose "j1,j2,...,j7" (radians) after jogging the arm in the GUI to a
# pose that points the plug toward the socket AND keeps cond(J) low.
READY_POSE_RAD = (0.0, 0.9, 0.0, -1.4, 0.0, 0.6, 0.0)


def parse_ready_pose(text: str | None) -> tuple[float, ...] | None:
    if not text:
        return None
    parts = [p for p in text.replace(";", ",").split(",") if p.strip() != ""]
    if len(parts) != 7:
        raise RuntimeError(f"--ready-pose needs 7 comma-separated radians, got {len(parts)}: {text!r}")
    return tuple(float(p) for p in parts)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=Path, default=STAGE_PATH)
    parser.add_argument("--hz", type=float, default=60.0)
    parser.add_argument("--settle-seconds", type=float, default=1.5)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "logs/ee_delta_log+1.csv")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "logs/ee_delta_report+1.md")
    parser.add_argument("--ee-link", type=str, default="link_7")
    parser.add_argument("--preserve-contact", action="store_true", default=True)
    parser.add_argument("--socket-required", action="store_true", default=False)
    parser.add_argument("--numeric-jacobian-eps-deg", type=float, default=0.5)
    parser.add_argument("--numeric-jacobian-settle-steps", type=int, default=24)
    parser.add_argument("--recompute-numeric-jacobian", action="store_true", default=False)
    parser.add_argument(
        "--probe-runtime-jacobian",
        action="store_true",
        default=False,
        help="Also probe the Newton runtime Jacobian for comparison (unavailable in 6.0.1; analytic is used regardless).",
    )
    parser.add_argument(
        "--ready-pose",
        type=str,
        default=None,
        help='7 comma-separated joint targets in radians, e.g. "0,0.9,0,-1.4,0,0.6,0". '
        "Overrides READY_POSE_RAD. Use a GUI-jogged pose that aims the plug at the socket.",
    )
    parser.add_argument(
        "--skip-ready-pose",
        action="store_true",
        default=False,
        help="Stay at the current (all-zeros) pose. Not recommended: it is singular.",
    )
    parser.add_argument(
        "--no-auto-ready",
        dest="auto_ready",
        action="store_false",
        default=True,
        help="Disable IK; use READY_POSE_RAD / --ready-pose verbatim instead of aiming at the socket.",
    )
    parser.add_argument(
        "--standoff",
        type=float,
        default=0.05,
        help="IK ready pose: plug standoff distance (m) from the socket along its insertion axis.",
    )
    parser.add_argument(
        "--socket-mouth-axis",
        type=str,
        default="+y",
        choices=("+x", "-x", "+y", "-y", "+z", "-z"),
        help="Socket-LOCAL axis pointing OUT of the RJ45 mouth (the direction a plug exits). "
        "The plug approaches from this side and inserts along the opposite direction. "
        "Default +y: for this scene socket-local +Y = world +Z (mouth faces up, plug inserts down -Z). "
        "This replaces the old hardcoded socket-local X insertion axis.",
    )
    parser.add_argument(
        "--plug-axis",
        type=str,
        default="+x",
        choices=("+x", "-x", "+y", "-y", "+z", "-z"),
        help="Plug-local axis that is the physical insertion/tip direction (points into the socket).",
    )
    parser.add_argument(
        "--plug-roll-deg",
        type=float,
        default=180.0,
        help="Desired plug roll about the insertion axis relative to the socket frame. "
        "Default 180 deg matches plug_in_socket_matrix4x4≈diag(1,-1,-1) from "
        "plug_socket_world_coords+1.",
    )
    parser.add_argument(
        "--frame",
        type=str,
        default="socket",
        choices=("socket", "world"),
        help="Frame the +X/+Y/+Z/roll/pitch/yaw commands are expressed in. "
        "socket = socket-local axes. Physical insertion readiness uses the selected plug axis "
        "relative to socket +X; it is not inferred from tiny plug/socket X offsets.",
    )
    parser.add_argument(
        "--max-cond-jjt",
        type=float,
        default=1.0e4,
        help="Abort the EE-delta test if the numeric FK Jacobian JJ^T condition number "
        "exceeds this (near-singular start pose). Ready pose ~2.7e2; home ~4.0e6.",
    )
    args, _unknown = parser.parse_known_args()
    return args


def matrix_rotation(matrix) -> np.ndarray:
    return np.array([[float(matrix[i][j]) for j in range(3)] for i in range(3)], dtype=float)


def quat_wxyz_to_rot(q) -> np.ndarray:
    q = np.asarray(q, dtype=float).reshape(-1)
    if q.size != 4:
        raise RuntimeError(f"Expected quaternion with 4 values, got shape {q.shape}")
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def rpy_to_rot(rpy) -> np.ndarray:
    roll, pitch, yaw = (float(v) for v in rpy)
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def axis_angle_to_rot(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    c1 = 1.0 - c
    return np.array(
        [
            [c + x * x * c1, x * y * c1 - z * s, x * z * c1 + y * s],
            [y * x * c1 + z * s, c + y * y * c1, y * z * c1 - x * s],
            [z * x * c1 - y * s, z * y * c1 + x * s, c + z * z * c1],
        ],
        dtype=float,
    )


def transform_matrix(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0), rot=None) -> np.ndarray:
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = rpy_to_rot(rpy) if rot is None else np.asarray(rot, dtype=float)
    matrix[:3, 3] = np.asarray(xyz, dtype=float)
    return matrix


def pose_from_matrix(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(matrix[:3, 3], dtype=float), np.asarray(matrix[:3, :3], dtype=float)


def runtime_world_pose(prim_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read current runtime world pose through XformPrim tensor/Fabric API."""

    from isaacsim.core.experimental.prims import XformPrim

    positions, orientations = XformPrim(prim_path).get_world_poses()
    pos = np.asarray(to_numpy(positions), dtype=float)
    quat = np.asarray(to_numpy(orientations), dtype=float)
    if pos.ndim == 2:
        pos = pos[0]
    if quat.ndim == 2:
        quat = quat[0]
    return pos.reshape(3), quat_wxyz_to_rot(quat)


def usd_world_pose(stage, prim_path: str) -> tuple[np.ndarray, np.ndarray]:
    tf = get_world_transform(stage, prim_path)
    if tf is None:
        raise RuntimeError(f"Cannot read USD transform: {prim_path}")
    return np.array(transform_translation(tf), dtype=float), matrix_rotation(tf)


def usd_world_matrix(stage, prim_path: str) -> np.ndarray:
    pos, rot = usd_world_pose(stage, prim_path)
    return transform_matrix(pos, rot=rot)


def rm75_link7_matrix_from_q(stage, q, arm_indices: list[int]) -> np.ndarray:
    """Compute link_7 pose from RM75 URDF joint frames and current DOF values."""

    matrix = usd_world_matrix(
        stage,
        "/World/RM75_fixed_gripper/Geometry/base_link",
    )
    for joint_i, (xyz, rpy, axis) in enumerate(RM75_URDF_JOINT_ORIGINS):
        q_i = q_scalar(q, arm_indices[joint_i])
        matrix = matrix @ transform_matrix(xyz, rpy=rpy)
        matrix = matrix @ transform_matrix(rot=axis_angle_to_rot(axis, q_i))
    return matrix


def rm75_plug_pose_from_q(stage, q, arm_indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
    matrix = rm75_link7_matrix_from_q(stage, q, arm_indices)
    for xyz, rpy in LINK7_TO_PLUG_FIXED:
        matrix = matrix @ transform_matrix(xyz, rpy=rpy)
    return pose_from_matrix(matrix)


def angle_error_deg(r0: np.ndarray, r1: np.ndarray) -> float:
    r = r0.T @ r1
    value = max(-1.0, min(1.0, (float(np.trace(r)) - 1.0) * 0.5))
    return math.degrees(math.acos(value))


def rotation_vector_between(r0: np.ndarray, r1: np.ndarray) -> np.ndarray:
    """Small-angle world-frame rotation vector from r0 to r1."""

    r = r1 @ r0.T
    cos_angle = max(-1.0, min(1.0, (float(np.trace(r)) - 1.0) * 0.5))
    angle = math.acos(cos_angle)
    if angle < 1e-9:
        return np.zeros(3, dtype=float)
    denom = 2.0 * math.sin(angle)
    axis = np.array(
        [
            (r[2, 1] - r[1, 2]) / denom,
            (r[0, 2] - r[2, 0]) / denom,
            (r[1, 0] - r[0, 1]) / denom,
        ],
        dtype=float,
    )
    return axis * angle


def pose_delta_vector(pose0, pose1) -> np.ndarray:
    xyz0, rot0 = pose0
    xyz1, rot1 = pose1
    return np.concatenate([xyz1 - xyz0, rotation_vector_between(rot0, rot1)])


def q_scalar(q, dof_i: int) -> float:
    arr = np.asarray(q)
    if arr.ndim == 2:
        return float(arr[0, dof_i])
    return float(arr[dof_i])


def set_q_scalar(q, dof_i: int, value: float) -> None:
    if getattr(q, "ndim", 1) == 2:
        q[0, dof_i] = value
    else:
        q[dof_i] = value


def flatten_q(q) -> np.ndarray:
    arr = np.asarray(q, dtype=float)
    if arr.ndim == 2:
        return arr[0].copy()
    return arr.copy()


def q_debug_string(q, arm_indices: list[int] | None = None) -> str:
    arr = flatten_q(q)
    if arm_indices is not None:
        arr = arr[arm_indices]
    return np.array2string(arr, precision=6, suppress_small=False, max_line_width=200)


def q_delta_norm(q0, q1, arm_indices: list[int] | None = None) -> float:
    a = flatten_q(q0)
    b = flatten_q(q1)
    if arm_indices is not None:
        a = a[arm_indices]
        b = b[arm_indices]
    return float(np.linalg.norm(b - a))


def make_articulation_action(q_target):
    from isaacsim.core.utils.types import ArticulationAction

    return ArticulationAction(joint_positions=flatten_q(q_target))


def apply_position_action(articulation, q_target):
    """Apply a full-DOF position target through ArticulationAction.

    The active 6.0.1 experimental Articulation wrapper may not expose
    apply_action(). In that case, unwrap ArticulationAction and call the
    documented 6.0.1 target API. This is still an actuator target command, not
    an instantaneous joint-position teleport.
    """

    action = make_articulation_action(q_target)

    if hasattr(articulation, "apply_action"):
        articulation.apply_action(action)
        return "articulation.apply_action"

    if hasattr(articulation, "get_articulation_controller"):
        controller = articulation.get_articulation_controller()
        controller.apply_action(action)
        return "articulation_controller.apply_action"

    view = getattr(articulation, "_physics_articulation_view", None)
    if view is not None:
        try:
            from isaacsim.core.api.controllers.articulation_controller import ArticulationController

            controller = ArticulationController()
            controller.initialize(view)
            controller.apply_action(action)
            return "classic_controller.apply_action"
        except Exception:
            pass

    if hasattr(articulation, "set_dof_position_targets"):
        articulation.set_dof_position_targets(action.joint_positions)
        return "articulation.set_dof_position_targets_from_ArticulationAction"

    raise RuntimeError("No actuator target command path is available for this Articulation object.")


def extract_jacobian(jacobian, link_index: int, arm_indices: list[int]) -> np.ndarray:
    arr = np.asarray(jacobian, dtype=float)
    if arr.ndim == 4:
        j6 = arr[0, link_index, :, :]
    elif arr.ndim == 3:
        j6 = arr[link_index, :, :]
    else:
        raise RuntimeError(f"Unexpected Jacobian shape: {arr.shape}")
    if j6.shape[0] < 6:
        raise RuntimeError(f"Jacobian has fewer than 6 task rows: {j6.shape}")
    return np.asarray(j6[:6, arm_indices], dtype=float)


def select_link_index(link_names: list[str], requested: str = "link_7") -> int:
    lowered = [name.lower() for name in link_names]
    priority = [requested.lower(), "link_7", "tool0", "eg2_4c2"]
    for key in priority:
        for i, name in enumerate(lowered):
            if key == name or key in name:
                return i
    raise RuntimeError(
        "No valid EE Jacobian frame found. rj45_plug is intentionally excluded "
        "because it is a fixed-joint child and not an articulation DOF link."
    )


def runtime_jacobian_or_none(articulation, link_index: int, arm_indices: list[int], report: CheckReport):
    if not hasattr(articulation, "get_jacobian_matrices"):
        report.warning("Runtime Articulation Jacobian API is unavailable; using FK finite-difference fallback.")
        return None
    try:
        jacobian = to_numpy(articulation.get_jacobian_matrices())
        j = extract_jacobian(jacobian, link_index, arm_indices)
        if not np.isfinite(j).all():
            raise RuntimeError("Jacobian contains NaN/Inf")
        return j
    except Exception as exc:
        report.warning(
            "Runtime Articulation Jacobian is unavailable in this Newton/MJWarp run; "
            f"using plug-FK finite-difference fallback. Reason: {type(exc).__name__}: {exc}"
        )
        return None


async def settle_target(articulation, q_target, steps: int, report: CheckReport | None = None):
    import isaacsim.core.experimental.utils.app as app_utils

    method = apply_position_action(articulation, q_target)
    await app_utils.update_app_async(steps=max(1, int(steps)))
    q_after = to_numpy(articulation.get_dof_positions()).copy()
    if report is not None:
        report.add(f"- Command method: `{method}`")
    return q_after


async def joint_command_test(articulation, dof_names: list[str], settle_steps: int, report: CheckReport) -> bool:
    """Verify that a Newton actuator command actually changes joint_2."""

    if "joint_2" not in dof_names:
        report.block("joint_command_test failed: `joint_2` is missing from articulation DOFs.")
        return False

    joint_2_index = dof_names.index("joint_2")
    q_before = to_numpy(articulation.get_dof_positions()).copy()
    q_target = q_before.copy()
    set_q_scalar(q_target, joint_2_index, q_scalar(q_target, joint_2_index) + math.radians(5.0))

    print("[JOINT_COMMAND_TEST] joint_2 +5deg")
    print("[JOINT_COMMAND_TEST] before =", q_debug_string(q_before))
    print("[JOINT_COMMAND_TEST] target =", q_debug_string(q_target))

    q_after = await settle_target(articulation, q_target, settle_steps)

    print("[JOINT_COMMAND_TEST] after  =", q_debug_string(q_after))

    moved = abs(q_scalar(q_after, joint_2_index) - q_scalar(q_before, joint_2_index)) > math.radians(0.25)

    report.section("Newton actuator command test")
    report.add("- Test: `joint_2 +5 deg` via `ArticulationAction(joint_positions=q_target)`")
    report.add(f"- before: `{q_debug_string(q_before)}`")
    report.add(f"- target: `{q_debug_string(q_target)}`")
    report.add(f"- after: `{q_debug_string(q_after)}`")
    report.add(f"- joint_2 actual delta rad: `{q_scalar(q_after, joint_2_index) - q_scalar(q_before, joint_2_index):.6g}`")

    await settle_target(articulation, q_before, max(8, settle_steps // 2))

    if not moved:
        report.block("Newton actuator command unavailable: joint_2 did not move after ArticulationAction target command.")
        return False

    report.ok("Newton actuator command path moved joint_2.")
    return True


async def numeric_fk_jacobian(
    stage,
    articulation,
    plug_path: str,
    arm_indices: list[int],
    q_base,
    eps_rad: float,
    settle_steps: int,
    report: CheckReport,
) -> np.ndarray:
    """Estimate 6x7 Jacobian by perturbing each RM75 arm DOF and reading plug FK."""

    q0 = to_numpy(articulation.get_dof_positions()).copy()
    pose0 = rm75_plug_pose_from_q(stage, q0, arm_indices)

    j = np.zeros((6, len(arm_indices)), dtype=float)
    bad_columns: list[int] = []

    for local_i, dof_i in enumerate(arm_indices):
        q_target = q0.copy()
        set_q_scalar(q_target, dof_i, q_scalar(q_target, dof_i) + eps_rad)

        actual_dq = q_scalar(q_target, dof_i) - q_scalar(q0, dof_i)
        pose1 = rm75_plug_pose_from_q(stage, q_target, arm_indices)
        if abs(actual_dq) < 1e-9:
            bad_columns.append(local_i)
        else:
            j[:, local_i] = pose_delta_vector(pose0, pose1) / actual_dq

    if bad_columns:
        names = [ARM_JOINTS[i] for i in bad_columns]
        raise RuntimeError(f"Numeric FK Jacobian failed for columns: {names}")
    if not np.isfinite(j).all():
        raise RuntimeError("Numeric FK Jacobian contains NaN/Inf")
    if float(np.linalg.norm(j)) < 1e-9:
        raise RuntimeError("Numeric FK Jacobian is zero; runtime plug pose did not change after joint perturbations.")

    cond = float(np.linalg.cond(j @ j.T + 1e-6 * np.eye(6)))
    report.add(f"- Numeric FK Jacobian condition estimate: `{cond:.4g}`")
    return j


def solve_dls_delta(j: np.ndarray, twist: np.ndarray) -> np.ndarray:
    damping = 1e-3
    lhs = j @ j.T + damping * np.eye(6)
    dq_arm = j.T @ np.linalg.solve(lhs, twist)
    return np.clip(dq_arm, -math.radians(3.0), math.radians(3.0))


def rotate_twist(twist: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """Rotate a 6-vector twist (world = rot @ command) from command frame to world.

    The plug-FK Jacobian maps dq -> world-frame twist, so socket-frame commands
    must be rotated into world before DLS. Both the linear (0:3) and angular
    (3:6) parts rotate by the same rotation.
    """

    out = np.asarray(twist, dtype=float).copy()
    out[:3] = rot @ out[:3]
    out[3:] = rot @ out[3:]
    return out


# RM75-6F datasheet joint travel (deg), used only to clamp the IK ready-pose solve.
ARM_JOINT_LIMITS_DEG = (178.0, 130.0, 178.0, 135.0, 178.0, 128.0, 360.0)

PLUG_AXIS_LOOKUP = {
    "+x": np.array([1.0, 0.0, 0.0]),
    "-x": np.array([-1.0, 0.0, 0.0]),
    "+y": np.array([0.0, 1.0, 0.0]),
    "-y": np.array([0.0, -1.0, 0.0]),
    "+z": np.array([0.0, 0.0, 1.0]),
    "-z": np.array([0.0, 0.0, -1.0]),
}


def plug_pose_from_arm(base_mat: np.ndarray, qa) -> tuple[np.ndarray, np.ndarray]:
    """Pure-numpy plug FK from a base world matrix and the 7 arm joint values.

    Identical chain to rm75_plug_pose_from_q, but with the (constant) base_link
    world transform passed in so the IK loop never re-reads USD.
    """

    matrix = np.asarray(base_mat, dtype=float).copy()
    for i, (xyz, rpy, axis) in enumerate(RM75_URDF_JOINT_ORIGINS):
        matrix = matrix @ transform_matrix(xyz, rpy=rpy)
        matrix = matrix @ transform_matrix(rot=axis_angle_to_rot(axis, float(qa[i])))
    for xyz, rpy in LINK7_TO_PLUG_FIXED:
        matrix = matrix @ transform_matrix(xyz, rpy=rpy)
    return matrix[:3, 3].copy(), matrix[:3, :3].copy()


def analytic_plug_jacobian(base_mat: np.ndarray, qa) -> np.ndarray:
    """Exact 6x7 world geometric Jacobian of the plug frame w.r.t. the 7 arm joints.

    All RM75 arm joints are revolute about their local z. For a revolute joint i
    with world axis z_i at world position p_i, and end-effector at p_ee:
        Jv[:, i] = z_i x (p_ee - p_i)
        Jw[:, i] = z_i
    This is exact (not a finite-difference approximation) and needs no runtime
    physics, so it replaces both the unavailable Newton runtime Jacobian and the
    numeric FD fallback. Matches arm_jacobian_from_base to FD truncation level.
    """

    matrix = np.asarray(base_mat, dtype=float).copy()
    z_axes: list[np.ndarray] = []
    p_joints: list[np.ndarray] = []
    for i, (xyz, rpy, axis) in enumerate(RM75_URDF_JOINT_ORIGINS):
        matrix = matrix @ transform_matrix(xyz, rpy=rpy)
        z_world = matrix[:3, :3] @ np.asarray(axis, dtype=float)
        z_world = z_world / (np.linalg.norm(z_world) + 1e-12)
        z_axes.append(z_world)
        p_joints.append(matrix[:3, 3].copy())
        matrix = matrix @ transform_matrix(rot=axis_angle_to_rot(axis, float(qa[i])))
    for xyz, rpy in LINK7_TO_PLUG_FIXED:
        matrix = matrix @ transform_matrix(xyz, rpy=rpy)
    p_ee = matrix[:3, 3].copy()

    j = np.zeros((6, 7), dtype=float)
    for i in range(7):
        j[:3, i] = np.cross(z_axes[i], p_ee - p_joints[i])
        j[3:, i] = z_axes[i]
    return j


def arm_jacobian_from_base(base_mat: np.ndarray, qa, eps: float = 1e-5) -> np.ndarray:
    """6x7 world-twist Jacobian of the plug FK w.r.t. the 7 arm joints (numpy only)."""

    p0, r0 = plug_pose_from_arm(base_mat, qa)
    j = np.zeros((6, 7), dtype=float)
    for i in range(7):
        qp = np.asarray(qa, dtype=float).copy()
        qp[i] += eps
        p1, r1 = plug_pose_from_arm(base_mat, qp)
        j[:3, i] = (p1 - p0) / eps
        j[3:, i] = rotation_vector_between(r0, r1) / eps
    return j


def manipulability(base_mat: np.ndarray, qa) -> float:
    j = arm_jacobian_from_base(base_mat, qa)
    det = float(np.linalg.det(j @ j.T))
    return math.sqrt(max(det, 0.0))


def grad_manipulability(base_mat: np.ndarray, qa, eps: float = 1e-4) -> np.ndarray:
    w0 = manipulability(base_mat, qa)
    g = np.zeros(7, dtype=float)
    for i in range(7):
        qp = np.asarray(qa, dtype=float).copy()
        qp[i] += eps
        g[i] = (manipulability(base_mat, qp) - w0) / eps
    return g


def _damped_pinv(mat: np.ndarray, lam: float) -> np.ndarray:
    m = mat.shape[0]
    return mat.T @ np.linalg.solve(mat @ mat.T + lam * np.eye(m), np.eye(m))


def _cond_jjt(base_mat: np.ndarray, qa) -> float:
    j = arm_jacobian_from_base(base_mat, qa)
    return float(np.linalg.cond(j @ j.T + 1e-6 * np.eye(6)))


def _ik_one_sign(base_mat, socket_pos, socket_rot, mouth_out, plug_axis_local, plug_roll_rad,
                 standoff, seed_arm, limits_rad, iters=500, kmanip=5.0, knull=0.02):
    """Priority IK: position primary, plug-axis alignment secondary (in position
    null space), manipulability maximization + seed bias as null-space regularizers.

    `mouth_out` is the world unit vector pointing OUT of the socket mouth. The
    standoff pose sits on the mouth side (socket_pos + standoff*mouth_out) and the
    plug tip points into the socket (-mouth_out). Direction is deterministic here;
    there is no sign heuristic.
    """

    approach = np.asarray(mouth_out, dtype=float)
    approach = approach / (np.linalg.norm(approach) + 1e-12)
    p_target = np.asarray(socket_pos, dtype=float) + standoff * approach
    d_target = -approach                             # plug tip axis points into the socket
    r_target = desired_plug_rotation(socket_rot, plug_axis_local, d_target, plug_roll_rad)

    qa = np.asarray(seed_arm, dtype=float).copy()
    eye7 = np.eye(7)
    for _ in range(iters):
        p, r = plug_pose_from_arm(base_mat, qa)
        axis_world = r @ plug_axis_local
        axis_world = axis_world / (np.linalg.norm(axis_world) + 1e-12)
        e_pos = p_target - p
        pe = float(np.linalg.norm(e_pos))
        e_rot = rotation_vector_between(r, r_target)
        if pe < 2e-4 and float(np.linalg.norm(e_rot)) < 3e-3:
            break
        j = arm_jacobian_from_base(base_mat, qa)
        jp, jr = j[:3], j[3:]
        lam = 1e-3 + (5e-2 if pe > 0.05 else 0.0)    # more damping when far from target
        jp_pinv = _damped_pinv(jp, lam)
        null_p = eye7 - jp_pinv @ jp
        dq = jp_pinv @ e_pos
        if pe < 0.03:                                # only align full pose once position is close
            jr_n = jr @ null_p
            dq = dq + null_p @ (_damped_pinv(jr_n, 1e-3) @ (e_rot - jr @ dq))
        dq = dq + null_p @ (kmanip * grad_manipulability(base_mat, qa) + knull * (seed_arm - qa))
        dq = np.clip(dq, -0.06, 0.06)
        qa = np.clip(qa + dq, -limits_rad, limits_rad)

    p, r = plug_pose_from_arm(base_mat, qa)
    axis_world = r @ plug_axis_local
    axis_world = axis_world / (np.linalg.norm(axis_world) + 1e-12)
    pos_err = float(np.linalg.norm(p_target - p))
    axis_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(axis_world, d_target))))))
    rot_deg = angle_error_deg(r, r_target)
    return qa, pos_err, axis_deg, rot_deg, _cond_jjt(base_mat, qa)


def solve_ready_pose_ik(base_mat, socket_pos, socket_rot, mouth_out, seed_arm, plug_axis_local, plug_roll_rad,
                        standoff, gate, report):
    """Auto ready pose: aim the plug at the socket mouth, non-singular, within limits.

    `mouth_out` is the world unit vector out of the socket mouth. The approach and
    insertion direction are fully determined by it (standoff on the mouth side, tip
    pointing in), so there is no sign heuristic. Falls back to the non-singular seed
    pose if the socket cannot be reached with cond below `gate`.
    """

    limits_rad = np.radians(ARM_JOINT_LIMITS_DEG)
    mouth_out = np.asarray(mouth_out, dtype=float)
    mouth_out = mouth_out / (np.linalg.norm(mouth_out) + 1e-12)
    seed_pos, _seed_rot = plug_pose_from_arm(base_mat, seed_arm)
    # Sanity: the seed plug should be on the mouth-out side of the socket (>=0 keeps
    # the plug approaching from outside the hole). Report it; do not flip silently.
    side_value = float(np.dot(seed_pos - np.asarray(socket_pos, dtype=float), mouth_out))
    report.add(
        f"- Socket mouth-out (world): `{tuple(round(float(v), 4) for v in mouth_out)}`; "
        f"insertion direction: `{tuple(round(float(-v), 4) for v in mouth_out)}`; "
        f"seed plug on mouth side dot = `{side_value:.4g}` m"
    )
    if side_value < -1e-3:
        report.warning(
            "Seed plug is on the far side of the socket mouth; the ready pose will still aim into "
            "the mouth, but check --socket-mouth-axis points OUT of the hole (not into it)."
        )

    qa, pe, ang, rot_deg, cond = _ik_one_sign(
        base_mat, socket_pos, socket_rot, mouth_out, plug_axis_local, plug_roll_rad, standoff, seed_arm, limits_rad
    )
    valid = pe < 0.05 and rot_deg < 25.0 and cond < gate
    cand = {
        "qa": qa,
        "mouth_out": mouth_out,
        "pos_err": pe,
        "axis_deg": ang,
        "rot_deg": rot_deg,
        "cond": cond,
        "valid": valid,
    }
    if not cand["valid"]:
        report.warning(
            f"Ready-pose IK could not reach the socket with cond<{gate:.2g} "
            f"(best pos_err={cand['pos_err']*1000:.1f}mm, "
            f"axis_err={cand['axis_deg']:.1f}deg, rot_err={cand['rot_deg']:.1f}deg, cond={cand['cond']:.2g}); "
            "falling back to the non-singular seed pose. Adjust --standoff / --plug-axis / "
            "--plug-roll-deg / --socket-mouth-axis, or fix the plug weld axis, then retry."
        )
        return np.asarray(seed_arm, dtype=float).copy(), {**cand, "fallback": True}
    return cand["qa"], {**cand, "fallback": False}


def parse_plug_axis(text: str) -> np.ndarray:
    key = text.strip().lower()
    if key not in PLUG_AXIS_LOOKUP:
        raise RuntimeError(f"--plug-axis must be one of {sorted(PLUG_AXIS_LOOKUP)}, got {text!r}")
    return PLUG_AXIS_LOOKUP[key].copy()


def mouth_axis_world(socket_rot: np.ndarray, token: str) -> np.ndarray:
    """World unit vector pointing OUT of the socket mouth, from a socket-local token."""

    key = token.strip().lower()
    if key not in PLUG_AXIS_LOOKUP:
        raise RuntimeError(f"--socket-mouth-axis must be one of {sorted(PLUG_AXIS_LOOKUP)}, got {token!r}")
    local = PLUG_AXIS_LOOKUP[key]
    world = np.asarray(socket_rot, dtype=float) @ local
    return world / (np.linalg.norm(world) + 1e-12)


def _orthogonal_unit(primary: np.ndarray, preferred: np.ndarray) -> np.ndarray:
    primary = np.asarray(primary, dtype=float)
    primary = primary / (np.linalg.norm(primary) + 1e-12)
    preferred = np.asarray(preferred, dtype=float)
    secondary = preferred - primary * float(np.dot(primary, preferred))
    if float(np.linalg.norm(secondary)) < 1e-8:
        fallback = np.array([0.0, 0.0, 1.0], dtype=float)
        secondary = fallback - primary * float(np.dot(primary, fallback))
    if float(np.linalg.norm(secondary)) < 1e-8:
        fallback = np.array([0.0, 1.0, 0.0], dtype=float)
        secondary = fallback - primary * float(np.dot(primary, fallback))
    return secondary / (np.linalg.norm(secondary) + 1e-12)


def desired_plug_rotation(socket_rot: np.ndarray, plug_axis_local: np.ndarray, target_axis_world: np.ndarray,
                          plug_roll_rad: float) -> np.ndarray:
    """Build full target plug orientation from socket frame, insertion axis, and roll.

    The selected plug-local insertion axis is mapped onto target_axis_world. A
    secondary local direction is then rolled around that axis so connector
    polarity/latch orientation is checked, not only the axial direction.
    """

    plug_axis_local = np.asarray(plug_axis_local, dtype=float)
    plug_axis_local = plug_axis_local / (np.linalg.norm(plug_axis_local) + 1e-12)
    target_axis_world = np.asarray(target_axis_world, dtype=float)
    target_axis_world = target_axis_world / (np.linalg.norm(target_axis_world) + 1e-12)

    local_secondary = _orthogonal_unit(plug_axis_local, np.array([0.0, 1.0, 0.0], dtype=float))
    local_third = np.cross(plug_axis_local, local_secondary)
    local_third = local_third / (np.linalg.norm(local_third) + 1e-12)
    local_frame = np.column_stack([plug_axis_local, local_secondary, local_third])

    socket_y = np.asarray(socket_rot, dtype=float)[:, 1]
    world_secondary = _orthogonal_unit(target_axis_world, socket_y)
    world_secondary = axis_angle_to_rot(target_axis_world, plug_roll_rad) @ world_secondary
    world_secondary = _orthogonal_unit(target_axis_world, world_secondary)
    world_third = np.cross(target_axis_world, world_secondary)
    world_third = world_third / (np.linalg.norm(world_third) + 1e-12)
    world_frame = np.column_stack([target_axis_world, world_secondary, world_third])

    return world_frame @ local_frame.T


def find_socket(stage):
    for path in SOCKET_CANDIDATES:
        if stage.GetPrimAtPath(path).IsValid():
            return path
    return None


def plug_axis_check(stage, socket_path, q, arm_indices: list[int], plug_axis_local: np.ndarray):
    _plug_xyz, plug_rot = rm75_plug_pose_from_q(stage, q, arm_indices)
    _socket_xyz, socket_rot = usd_world_pose(stage, socket_path)
    plug_axis = plug_rot @ np.asarray(plug_axis_local, dtype=float).reshape(3)
    socket_axis = socket_rot[:, 0]
    plug_axis = plug_axis / (np.linalg.norm(plug_axis) + 1e-12)
    socket_axis = socket_axis / (np.linalg.norm(socket_axis) + 1e-12)
    cos_theta = float(np.dot(plug_axis, socket_axis))
    return plug_axis, socket_axis, cos_theta


def target_insertion_axis_from_offset(plug_xyz: np.ndarray, socket_xyz: np.ndarray, socket_rot: np.ndarray) -> np.ndarray:
    """Legacy diagnostic only: side inferred from plug/socket position offset.

    This is no longer used as the readiness target. After aligning socket/Cube
    to RM75, the plug and socket X coordinates can differ by only microns, so
    `dot(offset, socket +X)` is numerically unstable and can flip the insertion
    sign incorrectly.
    """

    socket_axis = np.asarray(socket_rot, dtype=float)[:, 0]
    socket_axis = socket_axis / (np.linalg.norm(socket_axis) + 1e-12)
    side_value = float(np.dot(np.asarray(plug_xyz, dtype=float) - np.asarray(socket_xyz, dtype=float), socket_axis))
    side_sign = 1.0 if side_value >= 0.0 else -1.0
    return -side_sign * socket_axis


def target_insertion_axis_from_plug_axis(plug_rot: np.ndarray, plug_axis_local: np.ndarray,
                                         socket_rot: np.ndarray) -> tuple[np.ndarray, float]:
    """Direction the selected plug-local insertion axis should point.

    The latest measured scene has plug +X parallel to socket +X while the
    plug/socket X position offset is near zero. Therefore the stable target is:
    preserve the sign of the selected plug physical axis relative to socket +X.

    Returns (target_axis_world, dot_current_plug_axis_with_socket_plus_x).
    """

    socket_axis = np.asarray(socket_rot, dtype=float)[:, 0]
    socket_axis = socket_axis / (np.linalg.norm(socket_axis) + 1e-12)
    plug_axis = np.asarray(plug_rot, dtype=float) @ np.asarray(plug_axis_local, dtype=float)
    plug_axis = plug_axis / (np.linalg.norm(plug_axis) + 1e-12)
    axis_dot = float(np.dot(plug_axis, socket_axis))
    sign = 1.0 if axis_dot >= 0.0 else -1.0
    return sign * socket_axis, axis_dot


async def run_check(args) -> int:
    import isaacsim.core.experimental.utils.app as app_utils
    from isaacsim.core.experimental.prims import Articulation

    report = CheckReport("Phase 0 EE delta check")
    rows: list[dict[str, object]] = []

    try:
        stage = await open_stage_async(args.stage, report)
        ensure_mujoco_variant(stage, report, save=True)
        hide_or_deactivate_non_robot(stage, report, preserve_contact_objects=bool(args.preserve_contact))

        art_root = find_articulation_root(stage)
        plug_path = find_first_path(stage, ("rj45_plug", "plug"), ROBOT_ROOT)
        socket_path = find_socket(stage)
        if plug_path is None:
            report.block("Plug prim not found; cannot validate plug FK frame.")
            raise RuntimeError("Plug prim not found")

        app_utils.play()
        await app_utils.update_app_async()

        articulation = Articulation(art_root)
        dof_names = list(articulation.dof_names)
        link_names = list(articulation.link_names)
        arm_indices = [dof_names.index(joint) for joint in ARM_JOINTS if joint in dof_names]
        if len(arm_indices) != 7:
            report.failure(f"Expected 7 arm DOFs; got {dof_names}")
            raise RuntimeError("Missing arm DOFs")

        link_index = select_link_index(link_names, args.ee_link)
        link_name = link_names[link_index] if link_names else "none"

        report.section("Setup")
        report.add(f"- Articulation root: `{art_root}`")
        report.add(f"- Plug prim: `{plug_path}`")
        report.add(f"- Socket prim: `{socket_path or 'not found'}`")
        report.add(f"- Runtime Jacobian probe frame: `{link_name}`")
        report.add("- Plug FK frame: `rj45_plug`")
        report.add("- Socket frame: `socket`")

        motions = [
            ("+X", np.array([0.005, 0.0, 0.0, 0.0, 0.0, 0.0])),
            ("-X", np.array([-0.005, 0.0, 0.0, 0.0, 0.0, 0.0])),
            ("+Y", np.array([0.0, 0.005, 0.0, 0.0, 0.0, 0.0])),
            ("-Y", np.array([0.0, -0.005, 0.0, 0.0, 0.0, 0.0])),
            ("+Z", np.array([0.0, 0.0, 0.005, 0.0, 0.0, 0.0])),
            ("-Z", np.array([0.0, 0.0, -0.005, 0.0, 0.0, 0.0])),
            ("+roll", np.array([0.0, 0.0, 0.0, math.radians(2.0), 0.0, 0.0])),
            ("+pitch", np.array([0.0, 0.0, 0.0, 0.0, math.radians(2.0), 0.0])),
            ("+yaw", np.array([0.0, 0.0, 0.0, 0.0, 0.0, math.radians(2.0)])),
        ]

        settle_steps = max(1, int(args.settle_seconds * args.hz))
        q_home = to_numpy(articulation.get_dof_positions()).copy()
        await settle_target(articulation, q_home, 10)

        report.section("Ready pose")
        if args.skip_ready_pose:
            report.warning(
                "Ready pose skipped (--skip-ready-pose): staying at current pose, which is "
                "likely the all-zeros stretched singularity. EE-delta results may be meaningless."
            )
        else:
            seed_arm = np.asarray(parse_ready_pose(args.ready_pose) or READY_POSE_RAD, dtype=float)
            ready = seed_arm

            if args.auto_ready and socket_path:
                base_mat = usd_world_matrix(stage, "/World/RM75_fixed_gripper/Geometry/base_link")
                socket_pos, socket_rot = usd_world_pose(stage, socket_path)
                mouth_out = mouth_axis_world(socket_rot, args.socket_mouth_axis)
                plug_axis_local = parse_plug_axis(args.plug_axis)
                plug_roll_rad = math.radians(args.plug_roll_deg)
                report.add(
                    f"- Auto ready-pose IK: standoff `{args.standoff}` m, plug axis `{args.plug_axis}`, "
                    f"plug roll `{args.plug_roll_deg}` deg, "
                    f"socket mouth axis `{args.socket_mouth_axis}` (local) -> world `{tuple(round(float(v), 4) for v in mouth_out)}`"
                )
                qa_solution, ik_meta = solve_ready_pose_ik(
                    base_mat, socket_pos, socket_rot, mouth_out, seed_arm, plug_axis_local, plug_roll_rad,
                    args.standoff, args.max_cond_jjt, report,
                )
                ready = qa_solution
                if not ik_meta["fallback"]:
                    report.ok(
                        f"IK ready pose: pos_err `{ik_meta['pos_err']*1000:.2f}` mm, "
                        f"plug/socket axis `{ik_meta['axis_deg']:.2f}` deg, "
                        f"full rot_err `{ik_meta['rot_deg']:.2f}` deg, "
                        f"cond(JJ^T) `{ik_meta['cond']:.3g}`."
                    )
            elif args.auto_ready and not socket_path:
                report.warning("Auto ready-pose IK requested but no socket found; using seed pose.")

            q_ready = q_home.copy()
            for local_i, dof_i in enumerate(arm_indices):
                set_q_scalar(q_ready, dof_i, float(ready[local_i]))
            report.add(f"- Moving arm to ready pose (rad): `{[round(float(v), 4) for v in ready]}`")
            q_after_ready = await settle_target(articulation, q_ready, max(settle_steps, int(2.0 * args.hz)))
            reached = [round(q_scalar(q_after_ready, dof_i), 4) for dof_i in arm_indices]
            report.add(f"- Reached arm pose (rad): `{reached}`")
            ready_err = math.degrees(
                max(abs(q_scalar(q_after_ready, dof_i) - ready[i]) for i, dof_i in enumerate(arm_indices))
            )
            if ready_err > 2.0:
                report.warning(
                    f"Ready pose not fully reached (max joint error {ready_err:.3g} deg); "
                    "check drive gains / effort limits or increase --settle-seconds."
                )
            else:
                report.ok(f"Ready pose reached (max joint error {ready_err:.3g} deg).")

        if not await joint_command_test(articulation, dof_names, max(20, int(0.75 * args.hz)), report):
            raise RuntimeError("Newton actuator command unavailable")

        q_home = to_numpy(articulation.get_dof_positions()).copy()

        report.section("Jacobian source")
        # Primary: exact analytic geometric Jacobian from the URDF chain. The Newton/
        # MJWarp runtime Jacobian is not exposed in Isaac Sim 6.0.1 (expected), and the
        # numeric FD fallback is only a first-order approximation of this same quantity,
        # so we compute the analytic Jacobian directly and depend on neither.
        base_mat_j = usd_world_matrix(stage, "/World/RM75_fixed_gripper/Geometry/base_link")
        qa_home = np.array([q_scalar(q_home, i) for i in arm_indices], dtype=float)
        j_control = analytic_plug_jacobian(base_mat_j, qa_home)
        jacobian_source = "analytic_geometric"
        report.ok("Using exact analytic geometric plug Jacobian (URDF chain; no runtime/FD dependency).")

        if args.probe_runtime_jacobian:
            runtime_j = runtime_jacobian_or_none(articulation, link_index, arm_indices, report)
            if runtime_j is not None:
                delta = float(np.max(np.abs(runtime_j - j_control)))
                report.add(f"- Runtime Articulation Jacobian also available; max|runtime-analytic|=`{delta:.3g}` (analytic used).")
            else:
                report.add("- Runtime Articulation Jacobian unavailable in Newton/MJWarp 6.0.1 (expected); analytic Jacobian used instead.")
        else:
            report.add("- Runtime Articulation Jacobian not probed (unavailable in Newton/MJWarp 6.0.1); analytic Jacobian used.")
        report.add(f"- Jacobian source selected: `{jacobian_source}`")

        # Conditioning gate: refuse to run the delta test from a (near-)singular
        # pose, where DLS cannot generate real EE motion and PASS/FAIL is noise.
        cond_now = float(np.linalg.cond(j_control @ j_control.T + 1e-6 * np.eye(6)))
        report.add(f"- Jacobian JJ^T condition at test pose: `{cond_now:.4g}` (gate `{args.max_cond_jjt:.4g}`)")
        if cond_now > args.max_cond_jjt:
            report.failure(
                f"Start pose is near-singular: cond(JJ^T)={cond_now:.4g} > {args.max_cond_jjt:.4g}. "
                "The plug translational Jacobian is rank-deficient here, so EE-delta results are "
                "meaningless. Jog the arm to a non-singular reach pose and pass it via --ready-pose."
            )
            raise RuntimeError("Near-singular start pose; aborting EE-delta test")

        # Command frame: express +X/+Y/+Z/roll/pitch/yaw in the socket frame so the
        # axes mean insertion / lateral / vertical, then rotate into world for DLS.
        cmd_frame = args.frame
        if cmd_frame == "socket" and socket_path:
            _sock_xyz, R_cmd = usd_world_pose(stage, socket_path)
        else:
            cmd_frame = "world"
            R_cmd = np.eye(3, dtype=float)
        report.add(f"- Command frame: `{cmd_frame}` (twists rotated into world before DLS)")

        for name, twist_cmd in motions:
            twist = rotate_twist(twist_cmd, R_cmd)
            q_start = to_numpy(articulation.get_dof_positions()).copy()
            xyz0, rot0 = rm75_plug_pose_from_q(stage, q_start, arm_indices)

            if jacobian_source == "analytic_geometric":
                qa_start = np.array([q_scalar(q_start, i) for i in arm_indices], dtype=float)
                j_control = analytic_plug_jacobian(base_mat_j, qa_start)
            elif jacobian_source == "numeric_fk_finite_difference" and args.recompute_numeric_jacobian:
                j_control = await numeric_fk_jacobian(
                    stage,
                    articulation,
                    plug_path,
                    arm_indices,
                    q_start,
                    math.radians(args.numeric_jacobian_eps_deg),
                    args.numeric_jacobian_settle_steps,
                    report,
                )

            dq_arm = solve_dls_delta(j_control, twist)
            q_target = q_start.copy()
            for local_i, dof_i in enumerate(arm_indices):
                set_q_scalar(q_target, dof_i, q_scalar(q_target, dof_i) + float(dq_arm[local_i]))

            print(f"[EE_DELTA] motion={name}")
            print("[EE_DELTA] dq        =", np.array2string(dq_arm, precision=6, suppress_small=False, max_line_width=200))
            print("[EE_DELTA] q_current =", q_debug_string(q_start, arm_indices))
            print("[EE_DELTA] q_target  =", q_debug_string(q_target, arm_indices))

            q_after = await settle_target(articulation, q_target, settle_steps)

            print("[EE_DELTA] q_after   =", q_debug_string(q_after, arm_indices))

            q_motion_norm = q_delta_norm(q_start, q_after, arm_indices)
            max_abs_dq_cmd = float(np.max(np.abs(dq_arm))) if dq_arm.size else 0.0
            if max_abs_dq_cmd > 1e-6 and q_motion_norm < math.radians(0.05):
                rows.append(
                    {
                        "motion": name,
                        "jacobian_source": jacobian_source,
                        "cmd_dx": float(twist_cmd[0]),
                        "cmd_dy": float(twist_cmd[1]),
                        "cmd_dz": float(twist_cmd[2]),
                        "cmd_rot_rad": float(np.linalg.norm(twist_cmd[3:])),
                        "dq_arm": q_debug_string(dq_arm),
                        "q_before_arm": q_debug_string(q_start, arm_indices),
                        "q_target_arm": q_debug_string(q_target, arm_indices),
                        "q_after_arm": q_debug_string(q_after, arm_indices),
                        "q_motion_norm_rad": q_motion_norm,
                        "achieved_dx": "",
                        "achieved_dy": "",
                        "achieved_dz": "",
                        "achieved_along_axis_m": "",
                        "achieved_angle_deg": "",
                        "position_error_m": "",
                        "status": "BLOCKED",
                    }
                )
                report.block(
                    f"{name}: DLS produced dq but joints did not move after ArticulationAction target command; "
                    f"q_motion_norm={q_motion_norm:.6g} rad."
                )
                await settle_target(articulation, q_start, max(5, int(0.5 * args.hz)))
                continue

            xyz1, rot1 = rm75_plug_pose_from_q(stage, q_after, arm_indices)
            dxyz = xyz1 - xyz0

            translation_cmd_norm = float(np.linalg.norm(twist[:3]))
            achieved_translation = (
                float(np.dot(dxyz, twist[:3]) / (translation_cmd_norm + 1e-12))
                if translation_cmd_norm > 0.0
                else 0.0
            )
            achieved_angle = angle_error_deg(rot0, rot1)
            position_error = float(np.linalg.norm(dxyz - twist[:3]))
            pass_translation = translation_cmd_norm == 0.0 or position_error < 0.003
            pass_rotation = float(np.linalg.norm(twist[3:])) == 0.0 or abs(achieved_angle - 2.0) < 1.5
            status = "PASS" if pass_translation and pass_rotation else "FAIL"

            rows.append(
                {
                    "motion": name,
                    "jacobian_source": jacobian_source,
                    "cmd_dx": float(twist_cmd[0]),
                    "cmd_dy": float(twist_cmd[1]),
                    "cmd_dz": float(twist_cmd[2]),
                    "cmd_rot_rad": float(np.linalg.norm(twist_cmd[3:])),
                    "dq_arm": q_debug_string(dq_arm),
                    "q_before_arm": q_debug_string(q_start, arm_indices),
                    "q_target_arm": q_debug_string(q_target, arm_indices),
                    "q_after_arm": q_debug_string(q_after, arm_indices),
                    "q_motion_norm_rad": q_motion_norm,
                    "achieved_dx": float(dxyz[0]),
                    "achieved_dy": float(dxyz[1]),
                    "achieved_dz": float(dxyz[2]),
                    "achieved_along_axis_m": achieved_translation,
                    "achieved_angle_deg": float(achieved_angle),
                    "position_error_m": position_error,
                    "status": status,
                }
            )
            if status != "PASS":
                report.failure(f"{name}: EE delta outside tolerance; dxyz={dxyz}, angle={achieved_angle:.3g} deg")

            await settle_target(articulation, q_start, max(5, int(0.5 * args.hz)))

        report.section("Plug/socket insertion readiness")
        q_now = to_numpy(articulation.get_dof_positions()).copy()
        plug_xyz, plug_rot = rm75_plug_pose_from_q(stage, q_now, arm_indices)
        report.add(f"- Plug FK world position: `{tuple(float(x) for x in plug_xyz)}`")

        if socket_path:
            socket_xyz, socket_rot = usd_world_pose(stage, socket_path)
            report.add(f"- Socket world position: `{tuple(float(x) for x in socket_xyz)}`")
            offset = socket_rot.T @ (plug_xyz - socket_xyz)
            report.add(f"- xyz offset (plug FK in socket frame): `{tuple(float(x) for x in offset)}`")
            plug_axis_local = parse_plug_axis(args.plug_axis)
            plug_axis = plug_rot @ plug_axis_local
            plug_axis = plug_axis / (np.linalg.norm(plug_axis) + 1e-12)
            mouth_out = mouth_axis_world(socket_rot, args.socket_mouth_axis)
            # Target: the plug tip axis should point INTO the socket, i.e. along -mouth_out.
            target_axis = -mouth_out
            cos_theta = float(np.dot(plug_axis, target_axis))
            desired_rot = desired_plug_rotation(socket_rot, plug_axis_local, target_axis, math.radians(args.plug_roll_deg))
            full_rot_err = angle_error_deg(plug_rot, desired_rot)
            insertion_side = float(np.dot(plug_xyz - socket_xyz, mouth_out))
            report.add(f"- Plug selected local `{args.plug_axis}` axis (world): `{plug_axis}`")
            report.add(f"- Socket mouth-out `{args.socket_mouth_axis}` (world): `{mouth_out}`")
            report.add(f"- Target insertion direction (into socket): `{target_axis}`")
            report.add(f"- Plug on mouth side (dot offset, mouth_out): `{insertion_side:.6g}` m (should be > 0 pre-insert)")
            report.add(f"- Desired plug roll about insertion axis: `{args.plug_roll_deg}` deg")
            report.add(f"- Axis alignment cos(theta) plug-tip vs target: `{cos_theta:.5f}`")
            report.add(f"- Full plug/socket rotation error: `{full_rot_err:.3f}` deg")
            if cos_theta < 0.95:
                report.warning("WARNING: plug tip axis not aligned with insertion direction. Insertion test blocked.")
            if full_rot_err > 15.0:
                report.warning("WARNING: plug roll/full orientation not aligned with socket. Insertion test blocked.")
            if insertion_side < -1e-3:
                report.warning("WARNING: plug is on the far side of the socket mouth; check --socket-mouth-axis.")
        elif args.socket_required:
            report.block("Socket required but not found.")
        else:
            report.add("- Socket not found: robot EE check PASS, insertion check BLOCKED.")

        report.write(PROJECT_ROOT / "logs/plug_socket_alignment_report+1.md")

        report.section("EE delta results")
        report.table(
            ("motion", "status", "source", "achieved dx", "achieved dy", "achieved dz", "angle deg", "position error m"),
            [
                (
                    r["motion"],
                    r["status"],
                    r["jacobian_source"],
                    r["achieved_dx"],
                    r["achieved_dy"],
                    r["achieved_dz"],
                    r["achieved_angle_deg"],
                    r["position_error_m"],
                )
                for r in rows
            ],
        )

        if not report.fail and not report.blocked:
            report.ok("EE delta check passed.")
    except Exception as exc:
        if not report.blocked:
            report.failure(f"EE delta check runtime failed: {type(exc).__name__}: {exc}")
    finally:
        await stop_timeline()
        markdown_contact_overflow_note(report)
        status = report.finalize()
        write_csv(args.csv, rows)
        report.add(f"- CSV: `{args.csv}`")
        report.write(args.report)
    return 0 if status == "PASS" else 1


def main() -> int:
    args = parse_args()
    result = launch_phase0_check(run_check, args)
    return 0 if result is None else int(result)


if __name__ == "__main__":
    # Isaac Sim Script Editor already owns the asyncio/Kit event loop.
    # Do not raise SystemExit here, otherwise Script Editor prints a fatal error.
    result = main()
    if "omni.kit.window.script_editor" not in sys.modules:
        sys.exit(result)
