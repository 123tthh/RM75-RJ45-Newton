#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/open_usd.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
# /home/gtk/rj45_newton_insertion/logs/runtime_link_transforms.json
# /home/gtk/rj45_newton_insertion/logs/socket_pose_measurement.json
# /home/gtk/rj45_newton_insertion/TRACK_EXAMPLE/exp3.txt
"""Solve the corrected RM75 fixed-chain pre-insert pose without booting Isaac Sim."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


RM75_URDF_JOINT_ORIGINS = (
    ((0.0, 0.0, 0.2405), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.0), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, -0.256, 0.0), (1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.0), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, -0.21, 0.0), (1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.0), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, -0.1725, 0.0), (1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
)
LINK7_TO_PLUG_FIXED = (
    ((0.0, 0.0, 0.0), (0.0, 0.0, 1.5707963)),
    ((0.0, 0.0, 0.15), (1.5707963, 0.0, 0.0)),
)
JOINT_LIMITS_RAD = np.radians(
    np.asarray(
        (
            (-178.0, 178.0),
            (-130.0, 130.0),
            (-178.0, 178.0),
            (-135.0, 135.0),
            (-178.0, 178.0),
            (-128.0, 128.0),
            (-360.0, 360.0),
        ),
        dtype=np.float64,
    )
)
FALLBACK_SEED_RAD = np.asarray((0.0, 0.9, 0.0, -1.4, 0.0, 0.6, 0.0), dtype=np.float64)
# exp3's seated tail maps plug-local +Y to world -Z within about 2.13 deg.
PLUG_TIP_AXIS_LOCAL = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
TARGET_AXIS_W = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)


def _rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=np.float64)


def _rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=np.float64)


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64)


def _rpy_to_rot(rpy: tuple[float, float, float]) -> np.ndarray:
    roll, pitch, yaw = rpy
    return _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)


def _axis_angle_to_rot(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    vector = np.asarray(axis, dtype=np.float64)
    vector /= np.linalg.norm(vector)
    x, y, z = vector
    skew = np.asarray(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)), dtype=np.float64)
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def _transform(
    xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: np.ndarray | None = None,
) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = _rpy_to_rot(rpy) if rotation is None else rotation
    matrix[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return matrix


def fk(qa: np.ndarray, base_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(base_mat, dtype=np.float64).copy()
    for (xyz, rpy, axis), angle in zip(RM75_URDF_JOINT_ORIGINS, qa, strict=True):
        matrix = matrix @ _transform(xyz, rpy)
        matrix = matrix @ _transform(rotation=_axis_angle_to_rot(axis, float(angle)))
    for xyz, rpy in LINK7_TO_PLUG_FIXED:
        matrix = matrix @ _transform(xyz, rpy)
    return matrix[:3, 3].copy(), matrix[:3, :3].copy()


def numerical_jacobian(base_mat: np.ndarray, q: np.ndarray, epsilon: float = 1.0e-6) -> np.ndarray:
    _, rotation = fk(q, base_mat)
    jacobian = np.zeros((6, 7), dtype=np.float64)
    for index in range(7):
        q_plus = q.copy()
        q_minus = q.copy()
        q_plus[index] += epsilon
        q_minus[index] -= epsilon
        p_plus, r_plus = fk(q_plus, base_mat)
        p_minus, r_minus = fk(q_minus, base_mat)
        jacobian[:3, index] = (p_plus - p_minus) / (2.0 * epsilon)
        rotation_derivative = (r_plus - r_minus) / (2.0 * epsilon)
        omega_skew = rotation_derivative @ rotation.T
        jacobian[3:, index] = (
            0.5 * (omega_skew[2, 1] - omega_skew[1, 2]),
            0.5 * (omega_skew[0, 2] - omega_skew[2, 0]),
            0.5 * (omega_skew[1, 0] - omega_skew[0, 1]),
        )
    return jacobian


def _damped_pinv(matrix: np.ndarray, damping: float) -> np.ndarray:
    return matrix.T @ np.linalg.inv(matrix @ matrix.T + damping * np.eye(matrix.shape[0]))


def _axis_error_deg(axis_now: np.ndarray) -> float:
    cosine = float(np.clip(np.dot(axis_now, TARGET_AXIS_W), -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def _axis_rotation_error(axis_now: np.ndarray, target_axis: np.ndarray) -> np.ndarray:
    """Return the shortest world-frame rotation vector from axis_now to target_axis."""
    cross = np.cross(axis_now, target_axis)
    cross_norm = float(np.linalg.norm(cross))
    dot = float(np.clip(np.dot(axis_now, target_axis), -1.0, 1.0))
    angle = math.atan2(cross_norm, dot)
    if cross_norm > 1.0e-10:
        return cross * (angle / cross_norm)
    if dot >= 0.0:
        return np.zeros(3, dtype=np.float64)
    reference = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
    if abs(float(np.dot(axis_now, reference))) > 0.9:
        reference = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
    orthogonal = np.cross(axis_now, reference)
    orthogonal /= np.linalg.norm(orthogonal)
    return math.pi * orthogonal


def _matrix_to_quat_wxyz(rotation: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quat = np.asarray(
            (
                0.25 * scale,
                (rotation[2, 1] - rotation[1, 2]) / scale,
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[1, 0] - rotation[0, 1]) / scale,
            ),
            dtype=np.float64,
        )
    else:
        index = int(np.argmax(np.diag(rotation)))
        if index == 0:
            scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
            quat = np.asarray(
                (
                    (rotation[2, 1] - rotation[1, 2]) / scale,
                    0.25 * scale,
                    (rotation[0, 1] + rotation[1, 0]) / scale,
                    (rotation[0, 2] + rotation[2, 0]) / scale,
                ),
                dtype=np.float64,
            )
        elif index == 1:
            scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
            quat = np.asarray(
                (
                    (rotation[0, 2] - rotation[2, 0]) / scale,
                    (rotation[0, 1] + rotation[1, 0]) / scale,
                    0.25 * scale,
                    (rotation[1, 2] + rotation[2, 1]) / scale,
                ),
                dtype=np.float64,
            )
        else:
            scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
            quat = np.asarray(
                (
                    (rotation[1, 0] - rotation[0, 1]) / scale,
                    (rotation[0, 2] + rotation[2, 0]) / scale,
                    (rotation[1, 2] + rotation[2, 1]) / scale,
                    0.25 * scale,
                ),
                dtype=np.float64,
            )
    quat /= np.linalg.norm(quat)
    return quat if quat[0] >= 0.0 else -quat


def _load_base_matrix(path: Path) -> tuple[np.ndarray, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    base_rows = [row for row in payload["chain"] if row["label"] == "base_link"]
    if len(base_rows) != 1:
        raise RuntimeError(f"Expected one base_link row in {path}, got {len(base_rows)}")
    matrix = np.asarray(base_rows[0]["tensor_world_matrix_column_vector"], dtype=np.float64)
    if matrix.shape != (4, 4):
        raise RuntimeError(f"Expected a 4x4 base matrix in {path}, got {matrix.shape}")
    return matrix, payload


def _load_trajectory_seed(path: Path, tail_window: int) -> tuple[np.ndarray, dict]:
    raw_points = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        point = json.loads(line).get("point")
        if not isinstance(point, list) or len(point) != 7:
            raise RuntimeError(f"Invalid seven-joint point at {path}:{line_number}: {line!r}")
        raw_points.append([float(value) for value in point])
    if not raw_points:
        raise RuntimeError(f"No trajectory points found: {path}")
    points = np.asarray(raw_points, dtype=np.float64)
    count = min(max(int(tail_window), 1), len(points))
    tail_rad = np.radians(points[-count:] / 1000.0)
    seed = np.median(tail_rad, axis=0)
    return seed, {
        "path": str(path),
        "point_count": int(len(points)),
        "tail_window": int(count),
        "tail_median_seed_rad": seed.tolist(),
        "last_point_raw_millideg": points[-1].tolist(),
    }


def solve(
    base_mat: np.ndarray,
    socket_position_w_m: np.ndarray,
    max_iterations: int,
    seed_rad: np.ndarray,
) -> tuple[np.ndarray, list[dict]]:
    target_position = np.asarray(socket_position_w_m, dtype=np.float64) + np.asarray(
        (0.0, 0.0, 0.010), dtype=np.float64
    )
    lower, upper = JOINT_LIMITS_RAD[:, 0], JOINT_LIMITS_RAD[:, 1]
    seed_rad = np.asarray(seed_rad, dtype=np.float64)
    q = seed_rad.copy()
    history: list[dict] = []
    for iteration in range(max_iterations):
        position, rotation = fk(q, base_mat)
        position_error = target_position - position
        axis_now = rotation @ PLUG_TIP_AXIS_LOCAL
        axis_now /= np.linalg.norm(axis_now)
        axis_error = _axis_rotation_error(axis_now, TARGET_AXIS_W)
        position_error_norm = float(np.linalg.norm(position_error))
        axis_error_norm = float(np.linalg.norm(axis_error))
        if iteration == 0 or iteration % 25 == 0 or (
            position_error_norm < 5.0e-4 and axis_error_norm < 5.0e-3
        ):
            history.append(
                {
                    "iteration": iteration,
                    "position_error_m": position_error_norm,
                    "axis_error_norm": axis_error_norm,
                    "axis_error_deg": _axis_error_deg(axis_now),
                }
            )
        if position_error_norm < 5.0e-4 and axis_error_norm < 5.0e-3:
            return q, history

        jacobian = numerical_jacobian(base_mat, q)
        position_jacobian = jacobian[:3]
        rotation_jacobian = jacobian[3:]
        damping = 1.0e-3 + (5.0e-2 if position_error_norm > 0.05 else 0.0)
        position_pinv = position_jacobian.T @ np.linalg.inv(
            position_jacobian @ position_jacobian.T + damping * np.eye(3)
        )
        null_position = np.eye(7) - position_pinv @ position_jacobian
        delta_q = position_pinv @ position_error
        if position_error_norm < 0.03:
            # Jr maps joint increments to a world-frame rotation vector.  Using
            # it directly avoids the cross-product loss of sign near 180 deg.
            axis_null = rotation_jacobian @ null_position
            delta_q += null_position @ (
                _damped_pinv(axis_null, 1.0e-3) @ (axis_error - rotation_jacobian @ delta_q)
            )
        delta_q += null_position @ (0.02 * (seed_rad - q))
        delta_q = np.clip(delta_q, -0.06, 0.06)
        q = np.clip(q + delta_q, lower, upper)
    return q, history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-json", type=Path, default=Path("logs/runtime_link_transforms.json"))
    parser.add_argument("--socket-json", type=Path, default=Path("logs/socket_pose_measurement.json"))
    parser.add_argument("--trajectory", type=Path, default=Path("TRACK_EXAMPLE/exp3.txt"))
    parser.add_argument("--trajectory-tail-window", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("logs/offline_ik_pre_insert.json"))
    parser.add_argument("--max-iterations", type=int, default=1000)
    args = parser.parse_args()

    base_mat, runtime_dump = _load_base_matrix(args.runtime_json)
    socket_payload = json.loads(args.socket_json.read_text(encoding="utf-8"))
    socket_position_w_m = np.asarray(socket_payload["runtime_socket_mouth_target_w_m"], dtype=np.float64)
    if args.trajectory.is_file():
        seed_rad, seed_metadata = _load_trajectory_seed(args.trajectory, args.trajectory_tail_window)
    else:
        seed_rad = FALLBACK_SEED_RAD.copy()
        seed_metadata = {"path": None, "fallback": True, "seed_rad": seed_rad.tolist()}
    q, history = solve(base_mat, socket_position_w_m, args.max_iterations, seed_rad)
    target_position = socket_position_w_m + np.asarray((0.0, 0.0, 0.010), dtype=np.float64)
    position, rotation = fk(q, base_mat)
    axis_now = rotation @ PLUG_TIP_AXIS_LOCAL
    axis_now /= np.linalg.norm(axis_now)
    jacobian = numerical_jacobian(base_mat, q)
    jjt_singular_values = np.linalg.svd(jacobian @ jacobian.T, compute_uv=False)
    cond_jjt = float(jjt_singular_values[0] / jjt_singular_values[-1])
    margin_rad = np.minimum(q - JOINT_LIMITS_RAD[:, 0], JOINT_LIMITS_RAD[:, 1] - q)
    position_error_m = float(np.linalg.norm(target_position - position))
    axis_error_deg = _axis_error_deg(axis_now)
    min_joint_margin_deg = float(np.degrees(np.min(margin_rad)))
    quaternion_wxyz = _matrix_to_quat_wxyz(rotation)

    dump_q = np.asarray(runtime_dump["joint_position_rad"], dtype=np.float64)
    dump_predicted_position, dump_predicted_rotation = fk(dump_q, base_mat)
    dump_plug_matrix = np.asarray(
        runtime_dump["fixed_chain"]["link7_to_plug_matrix_column_vector"], dtype=np.float64
    )
    acceptance = {
        "position_error_lt_1mm": position_error_m < 1.0e-3,
        "axis_error_lt_2deg": axis_error_deg < 2.0,
        "cond_jjt_lt_5e3": cond_jjt < 5.0e3,
        "joint_margin_ge_2deg": min_joint_margin_deg >= 2.0,
        "finite": bool(np.all(np.isfinite(q)) and np.all(np.isfinite(jacobian))),
    }
    passed = all(acceptance.values())
    result = {
        "runtime_json": str(args.runtime_json),
        "seed": seed_metadata,
        "base_matrix_world_column_vector": base_mat.tolist(),
        "corrected_link7_to_plug_fixed": LINK7_TO_PLUG_FIXED,
        "runtime_dump_link7_to_plug_matrix": dump_plug_matrix.tolist(),
        "runtime_dump_q_rad": dump_q.tolist(),
        "runtime_dump_q_fk_position_w_m": dump_predicted_position.tolist(),
        "runtime_dump_q_fk_rotation_w": dump_predicted_rotation.tolist(),
        "socket_json": str(args.socket_json),
        "socket_position_w_m": socket_position_w_m.tolist(),
        "target_position_w_m": target_position.tolist(),
        "target_axis_w": TARGET_AXIS_W.tolist(),
        "plug_tip_axis_local": PLUG_TIP_AXIS_LOCAL.tolist(),
        "joint_angles_rad": q.tolist(),
        "plug_position_w_m": position.tolist(),
        "plug_rotation_w": rotation.tolist(),
        "plug_quaternion_wxyz": quaternion_wxyz.tolist(),
        "plug_tip_axis_w": axis_now.tolist(),
        "position_error_m": position_error_m,
        "axis_error_deg": axis_error_deg,
        "cond_jjt": cond_jjt,
        "joint_margin_deg": np.degrees(margin_rad).tolist(),
        "min_joint_margin_deg": min_joint_margin_deg,
        "iterations": history[-1]["iteration"] if history else args.max_iterations,
        "convergence_history": history,
        "acceptance": acceptance,
        "passed": passed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print("OFFLINE_IK_PRE_INSERT")
    print("seed_rad = (" + ", ".join(f"{value:.16f}" for value in seed_rad) + ")")
    print("q_rad = (" + ", ".join(f"{value:.16f}" for value in q) + ")")
    print("plug_position_w_m = (" + ", ".join(f"{value:.16f}" for value in position) + ")")
    print("plug_quaternion_wxyz = (" + ", ".join(f"{value:.16f}" for value in quaternion_wxyz) + ")")
    print("plug_tip_axis_w = (" + ", ".join(f"{value:.16f}" for value in axis_now) + ")")
    print(f"position_error_m = {position_error_m:.16g}")
    print(f"axis_error_deg = {axis_error_deg:.16g}")
    print(f"cond_jjt = {cond_jjt:.16g}")
    print(f"min_joint_margin_deg = {min_joint_margin_deg:.16g}")
    print(f"acceptance = {acceptance}")
    print(f"OFFLINE_IK_PASS = {passed}")
    print(f"[INFO] wrote {args.output}")
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
