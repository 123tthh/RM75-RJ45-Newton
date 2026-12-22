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

import argparse
import importlib
import math
import re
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

# Isaac Sim's imported USD may prefix the original URDF joint names, e.g.
# "RM75_..._joint_2".  The articulation still has the correct seven RM75 DOFs;
# therefore resolve them by the canonical suffix instead of requiring an exact
# string match.  This keeps 5.usd and its payload/actuator references untouched.
_ARM_DOF_SUFFIX_RE = re.compile(r"(?:^|_)joint_([1-7])$", re.IGNORECASE)


def resolve_rm75_arm_dofs(dof_names: list[str]) -> tuple[list[int], list[str]]:
    """Return RM75 arm DOF indices/names ordered canonically as joint_1..joint_7.

    Accepted examples:
      - joint_1
      - RM75_6F_EG2_4C2_rj45_plug_..._joint_1

    The function rejects missing or duplicate canonical suffixes so that a
    malformed articulation cannot silently pass the Phase-0 check.
    """

    matches: dict[int, list[tuple[int, str]]] = {i: [] for i in range(1, 8)}
    for dof_index, raw_name in enumerate(dof_names):
        name = str(raw_name)
        match = _ARM_DOF_SUFFIX_RE.search(name)
        if match is None:
            continue
        joint_number = int(match.group(1))
        matches[joint_number].append((dof_index, name))

    missing = [f"joint_{i}" for i in range(1, 8) if not matches[i]]
    duplicates = {
        f"joint_{i}": [name for _index, name in matches[i]]
        for i in range(1, 8)
        if len(matches[i]) > 1
    }
    if missing or duplicates:
        details = []
        if missing:
            details.append(f"missing={missing}")
        if duplicates:
            details.append(f"duplicates={duplicates}")
        raise RuntimeError(
            "Cannot resolve the seven RM75 arm DOFs by canonical suffix "
            f"joint_1..joint_7 ({'; '.join(details)}). Runtime DOFs: {dof_names}"
        )

    arm_indices = [matches[i][0][0] for i in range(1, 8)]
    arm_runtime_names = [matches[i][0][1] for i in range(1, 8)]
    return arm_indices, arm_runtime_names


def find_robot_prim_path_by_exact_name(stage, prim_name: str) -> str:
    """Find one exact-name prim below ROBOT_ROOT.

    The fixed-gripper asset nests ``base_link`` below an imported/payload
    namespace rather than directly at ``/World/RM75_fixed_gripper/Geometry/base_link``.
    Searching by exact prim name makes the FK code work with both layouts while
    still rejecting ambiguous assets.
    """

    root_prefix = str(ROBOT_ROOT).rstrip("/") + "/"
    matches: list[str] = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if (path == str(ROBOT_ROOT) or path.startswith(root_prefix)) and prim.GetName() == prim_name:
            matches.append(path)

    if not matches:
        raise RuntimeError(f"Robot prim named `{prim_name}` was not found below `{ROBOT_ROOT}`.")
    if len(matches) > 1:
        raise RuntimeError(
            f"Robot prim name `{prim_name}` is ambiguous below `{ROBOT_ROOT}`: {matches}"
        )
    return matches[0]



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
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "logs/ee_delta_log.csv")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "logs/ee_delta_report.md")
    parser.add_argument("--ee-link", type=str, default="link_7")
    parser.add_argument("--preserve-contact", action="store_true", default=True)
    parser.add_argument("--socket-required", action="store_true", default=False)
    parser.add_argument("--numeric-jacobian-eps-deg", type=float, default=0.5)
    parser.add_argument("--numeric-jacobian-settle-steps", type=int, default=24)
    parser.add_argument("--recompute-numeric-jacobian", action="store_true", default=False)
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
        "--frame",
        type=str,
        default="socket",
        choices=("socket", "world"),
        help="Frame the +X/+Y/+Z/roll/pitch/yaw commands are expressed in. "
        "socket = insertion(+X)/lateral(+Y)/vertical(+Z) in the socket frame (recommended).",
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

    base_link_path = find_robot_prim_path_by_exact_name(stage, "base_link")
    matrix = usd_world_matrix(stage, base_link_path)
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


async def joint_command_test(
    articulation,
    arm_indices: list[int],
    arm_runtime_names: list[str],
    settle_steps: int,
    report: CheckReport,
) -> bool:
    """Verify that the resolved RM75 joint_2 actuator command changes the DOF."""

    if len(arm_indices) != 7 or len(arm_runtime_names) != 7:
        report.block(
            "joint_command_test received an invalid RM75 arm mapping; "
            f"indices={arm_indices}, names={arm_runtime_names}"
        )
        return False

    # arm_indices is canonical joint_1..joint_7 order, so item 1 is joint_2
    # even when the runtime DOF has a long importer-generated prefix.
    joint_2_index = arm_indices[1]
    joint_2_runtime_name = arm_runtime_names[1]

    q_before = to_numpy(articulation.get_dof_positions()).copy()
    q_target = q_before.copy()
    set_q_scalar(q_target, joint_2_index, q_scalar(q_target, joint_2_index) + math.radians(5.0))

    print(f"[JOINT_COMMAND_TEST] canonical=joint_2 runtime={joint_2_runtime_name} +5deg")
    print("[JOINT_COMMAND_TEST] before =", q_debug_string(q_before))
    print("[JOINT_COMMAND_TEST] target =", q_debug_string(q_target))

    q_after = await settle_target(articulation, q_target, settle_steps)

    print("[JOINT_COMMAND_TEST] after  =", q_debug_string(q_after))

    actual_delta = q_scalar(q_after, joint_2_index) - q_scalar(q_before, joint_2_index)
    moved = abs(actual_delta) > math.radians(0.25)

    report.section("Newton actuator command test")
    report.add(f"- Canonical joint: `joint_2`")
    report.add(f"- Runtime DOF name: `{joint_2_runtime_name}`")
    report.add("- Test: `joint_2 +5 deg` via `ArticulationAction(joint_positions=q_target)`")
    report.add(f"- before: `{q_debug_string(q_before)}`")
    report.add(f"- target: `{q_debug_string(q_target)}`")
    report.add(f"- after: `{q_debug_string(q_after)}`")
    report.add(f"- joint_2 actual delta rad: `{actual_delta:.6g}`")

    await settle_target(articulation, q_before, max(8, settle_steps // 2))

    if not moved:
        report.block(
            "Newton actuator command unavailable: canonical joint_2 "
            f"(`{joint_2_runtime_name}`) did not move after the target command."
        )
        return False

    report.ok(f"Newton actuator command path moved joint_2 (`{joint_2_runtime_name}`).")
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


def find_socket(stage):
    for path in SOCKET_CANDIDATES:
        if stage.GetPrimAtPath(path).IsValid():
            return path
    return None


def plug_axis_check(stage, socket_path, q, arm_indices: list[int]):
    _plug_xyz, plug_rot = rm75_plug_pose_from_q(stage, q, arm_indices)
    _socket_xyz, socket_rot = usd_world_pose(stage, socket_path)
    plug_axis = plug_rot[:, 0]
    socket_axis = socket_rot[:, 0]
    plug_axis = plug_axis / (np.linalg.norm(plug_axis) + 1e-12)
    socket_axis = socket_axis / (np.linalg.norm(socket_axis) + 1e-12)
    cos_theta = float(np.dot(plug_axis, socket_axis))
    return plug_axis, socket_axis, cos_theta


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
        dof_names = [str(name) for name in articulation.dof_names]
        link_names = [str(name) for name in articulation.link_names]
        try:
            arm_indices, arm_runtime_names = resolve_rm75_arm_dofs(dof_names)
        except RuntimeError as exc:
            report.failure(str(exc))
            raise

        link_index = select_link_index(link_names, args.ee_link)
        link_name = link_names[link_index] if link_names else "none"

        report.section("Setup")
        report.add(f"- Articulation root: `{art_root}`")
        report.add(f"- Plug prim: `{plug_path}`")
        report.add(f"- Socket prim: `{socket_path or 'not found'}`")
        report.add(f"- Runtime Jacobian probe frame: `{link_name}`")
        report.add("- RM75 arm DOF mapping (canonical -> runtime):")
        for canonical_name, runtime_name, dof_index in zip(ARM_JOINTS, arm_runtime_names, arm_indices):
            report.add(f"  - `{canonical_name}` -> `{runtime_name}` (DOF index `{dof_index}`)")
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
            ready = parse_ready_pose(args.ready_pose) or READY_POSE_RAD
            q_ready = q_home.copy()
            for local_i, dof_i in enumerate(arm_indices):
                set_q_scalar(q_ready, dof_i, float(ready[local_i]))
            report.add(f"- Moving arm to ready pose (rad): `{[round(v, 4) for v in ready]}`")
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

        if not await joint_command_test(
            articulation,
            arm_indices,
            arm_runtime_names,
            max(20, int(0.75 * args.hz)),
            report,
        ):
            raise RuntimeError("Newton actuator command unavailable")

        q_home = to_numpy(articulation.get_dof_positions()).copy()

        report.section("Jacobian source")
        runtime_j = runtime_jacobian_or_none(articulation, link_index, arm_indices, report)
        if runtime_j is not None:
            jacobian_source = "runtime_articulation_tensor"
            report.ok("Runtime Articulation Jacobian is available.")
            j_control = runtime_j
        else:
            jacobian_source = "numeric_fk_finite_difference"
            eps_rad = math.radians(args.numeric_jacobian_eps_deg)
            report.add(f"- Numeric perturbation: `{args.numeric_jacobian_eps_deg}` deg per arm joint")
            report.add(f"- Numeric settle steps per perturbation: `{args.numeric_jacobian_settle_steps}`")
            j_control = await numeric_fk_jacobian(
                stage,
                articulation,
                plug_path,
                arm_indices,
                q_home,
                eps_rad,
                args.numeric_jacobian_settle_steps,
                report,
            )
            report.ok("Using plug-FK finite-difference Jacobian fallback.")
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

            if jacobian_source == "numeric_fk_finite_difference" and args.recompute_numeric_jacobian:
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
            elif jacobian_source == "runtime_articulation_tensor":
                runtime_j = runtime_jacobian_or_none(articulation, link_index, arm_indices, report)
                if runtime_j is not None:
                    j_control = runtime_j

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
        plug_xyz, _plug_rot = rm75_plug_pose_from_q(stage, q_now, arm_indices)
        report.add(f"- Plug FK world position: `{tuple(float(x) for x in plug_xyz)}`")

        if socket_path:
            socket_xyz, _socket_rot = usd_world_pose(stage, socket_path)
            report.add(f"- Socket world position: `{tuple(float(x) for x in socket_xyz)}`")
            socket_pos, socket_rot = usd_world_pose(stage, socket_path)
            offset = socket_rot.T @ (plug_xyz - socket_pos)
            report.add(f"- xyz offset (plug FK in socket frame): `{tuple(float(x) for x in offset)}`")
            plug_axis, socket_axis, cos_theta = plug_axis_check(stage, socket_path, q_now, arm_indices)
            report.add(f"- Plug local X axis: `{plug_axis}`")
            report.add(f"- Socket insertion axis: `{socket_axis}`")
            report.add(f"- Axis alignment cos(theta): `{cos_theta:.5f}`")
            if cos_theta < 0.95:
                report.warning("WARNING: plug axis not aligned with socket. Insertion test blocked.")
        elif args.socket_required:
            report.block("Socket required but not found.")
        else:
            report.add("- Socket not found: robot EE check PASS, insertion check BLOCKED.")

        report.write(PROJECT_ROOT / "logs/plug_socket_alignment_report.md")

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
