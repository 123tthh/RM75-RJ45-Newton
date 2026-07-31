#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/environment_setup.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/robots_simulation.md
"""Read absolute world coordinates for the RJ45 plug and socket.

This script is intentionally read-only. It does not move the robot, modify USD,
or use the deprecated dynamic_control API. It can run from Isaac Sim 6.0.1
Script Editor or with Isaac Sim Python as a standalone script.
"""

from __future__ import annotations

import argparse
import importlib
import math
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path("/home/gtk/rj45_newton_insertion/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

if "phase0_common" in sys.modules:
    del sys.modules["phase0_common"]
import phase0_common as _phase0_common

importlib.reload(_phase0_common)

from phase0_common import (
    PROJECT_ROOT,
    ROBOT_ROOT,
    STAGE_PATH,
    CheckReport,
    find_first_path,
    get_world_transform,
    launch_phase0_check,
    open_stage_async,
    to_numpy,
    transform_translation,
    write_csv,
)


SOCKET_CANDIDATES = (
    "/World/socket",
    "/World/Socket",
    "/World/rj45_socket",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=STAGE_PATH)
    parser.add_argument("--robot", default=ROBOT_ROOT)
    parser.add_argument(
        "--plug",
        default="",
        help="Explicit plug prim path. If empty, the script searches under --robot for rj45_plug/plug.",
    )
    parser.add_argument(
        "--socket",
        default="",
        help="Explicit socket prim path. If empty, the script tries /World/socket, /World/Socket, /World/rj45_socket.",
    )
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "logs/plug_socket_world_coords+1.csv")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "logs/plug_socket_world_coords+1.md")
    parser.add_argument("--headless", action="store_true", default=True)
    args, _unknown = parser.parse_known_args()
    return args


def matrix_rotation(matrix) -> np.ndarray:
    return np.array([[float(matrix[i][j]) for j in range(3)] for i in range(3)], dtype=float)


def matrix_pose(stage, prim_path: str) -> tuple[np.ndarray, np.ndarray]:
    matrix = get_world_transform(stage, prim_path)
    if matrix is None:
        raise RuntimeError(f"Cannot read world transform: {prim_path}")
    return np.array(transform_translation(matrix), dtype=float), matrix_rotation(matrix)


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
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def runtime_xformprim_pose(prim_path: str) -> tuple[np.ndarray, np.ndarray]:
    from isaacsim.core.experimental.prims import XformPrim

    positions, orientations = XformPrim(prim_path).get_world_poses()
    pos = np.asarray(to_numpy(positions), dtype=float)
    quat = np.asarray(to_numpy(orientations), dtype=float)
    if pos.ndim == 2:
        pos = pos[0]
    if quat.ndim == 2:
        quat = quat[0]
    return pos.reshape(3), quat_wxyz_to_rot(quat)


def find_socket(stage, explicit: str) -> str | None:
    if explicit:
        prim = stage.GetPrimAtPath(explicit)
        return explicit if prim and prim.IsValid() else None
    for path in SOCKET_CANDIDATES:
        prim = stage.GetPrimAtPath(path)
        if prim and prim.IsValid():
            return path
    return None


def find_plug(stage, robot: str, explicit: str) -> str | None:
    if explicit:
        prim = stage.GetPrimAtPath(explicit)
        return explicit if prim and prim.IsValid() else None
    return find_first_path(stage, ("rj45_plug", "plug"), robot)


def vec_tuple(v) -> tuple[float, float, float]:
    arr = np.asarray(v, dtype=float).reshape(3)
    return tuple(float(x) for x in arr)


def vec_text(v) -> str:
    return str(vec_tuple(v))


def pose_matrix4(pos, rot) -> np.ndarray:
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = np.asarray(rot, dtype=float).reshape(3, 3)
    matrix[:3, 3] = np.asarray(pos, dtype=float).reshape(3)
    return matrix


def matrix_text(matrix) -> str:
    arr = np.asarray(matrix, dtype=float)
    return np.array2string(arr, precision=9, suppress_small=False)


def add_matrix_report(report: CheckReport, label: str, rot, mat4) -> None:
    report.add(f"- {label} rotation 3x3:")
    report.add("")
    report.add("```text")
    report.add(matrix_text(rot))
    report.add("```")
    report.add(f"- {label} world transform 4x4:")
    report.add("")
    report.add("```text")
    report.add(matrix_text(mat4))
    report.add("```")


def add_pose_rows(rows: list[dict[str, object]], source: str, plug_pos, plug_rot, socket_pos, socket_rot) -> None:
    offset_world = np.asarray(plug_pos, dtype=float) - np.asarray(socket_pos, dtype=float)
    offset_socket = np.asarray(socket_rot, dtype=float).T @ offset_world
    plug_mat4 = pose_matrix4(plug_pos, plug_rot)
    socket_mat4 = pose_matrix4(socket_pos, socket_rot)
    plug_in_socket_mat4 = np.linalg.inv(socket_mat4) @ plug_mat4
    plug_x = np.asarray(plug_rot, dtype=float)[:, 0]
    plug_neg_x = -plug_x
    socket_x = np.asarray(socket_rot, dtype=float)[:, 0]
    side_value = float(np.dot(offset_world, socket_x))
    approach_side_sign = 1.0 if side_value >= 0.0 else -1.0
    target_insertion_direction = -approach_side_sign * socket_x
    rows.append(
        {
            "source": source,
            "plug_world_xyz": vec_text(plug_pos),
            "socket_world_xyz": vec_text(socket_pos),
            "plug_world_rot3x3": matrix_text(plug_rot),
            "socket_world_rot3x3": matrix_text(socket_rot),
            "plug_world_matrix4x4": matrix_text(plug_mat4),
            "socket_world_matrix4x4": matrix_text(socket_mat4),
            "plug_in_socket_matrix4x4": matrix_text(plug_in_socket_mat4),
            "offset_world_plug_minus_socket": vec_text(offset_world),
            "offset_socket_frame": vec_text(offset_socket),
            "distance_m": float(np.linalg.norm(offset_world)),
            "plug_local_plus_x_world": vec_text(plug_x),
            "plug_local_minus_x_world": vec_text(plug_neg_x),
            "socket_plus_x_world": vec_text(socket_x),
            "dot_offset_with_socket_plus_x_m": side_value,
            "approach_side_sign": approach_side_sign,
            "target_insertion_direction_from_plug_side": vec_text(target_insertion_direction),
            "cos_plug_plus_x_socket_plus_x": float(
                np.dot(plug_x, socket_x) / ((np.linalg.norm(plug_x) + 1e-12) * (np.linalg.norm(socket_x) + 1e-12))
            ),
            "cos_plug_minus_x_socket_plus_x": float(
                np.dot(plug_neg_x, socket_x)
                / ((np.linalg.norm(plug_neg_x) + 1e-12) * (np.linalg.norm(socket_x) + 1e-12))
            ),
        }
    )


async def run_check(args) -> int:
    import isaacsim.core.experimental.utils.app as app_utils

    report = CheckReport("Plug/socket absolute world coordinates +1")
    rows: list[dict[str, object]] = []

    try:
        stage = await open_stage_async(args.stage, report)
        await app_utils.update_app_async()

        plug_path = find_plug(stage, args.robot, args.plug)
        socket_path = find_socket(stage, args.socket)

        report.section("Prim lookup")
        report.add(f"- Stage: `{args.stage}`")
        report.add(f"- Robot root: `{args.robot}`")
        if not plug_path:
            report.block("Plug prim not found. Pass --plug with the exact prim path.")
        else:
            report.add(f"- Plug prim: `{plug_path}`")
        if not socket_path:
            report.block("Socket prim not found. Pass --socket with the exact prim path.")
        else:
            report.add(f"- Socket prim: `{socket_path}`")

        if plug_path and socket_path:
            plug_pos, plug_rot = matrix_pose(stage, plug_path)
            socket_pos, socket_rot = matrix_pose(stage, socket_path)
            add_pose_rows(rows, "usd_compute_local_to_world", plug_pos, plug_rot, socket_pos, socket_rot)

            report.section("USD absolute world coordinates")
            report.add(f"- Plug world xyz: `{vec_text(plug_pos)}`")
            report.add(f"- Socket world xyz: `{vec_text(socket_pos)}`")
            add_matrix_report(report, "Plug USD", plug_rot, pose_matrix4(plug_pos, plug_rot))
            add_matrix_report(report, "Socket USD", socket_rot, pose_matrix4(socket_pos, socket_rot))
            report.add("- Plug pose in socket frame 4x4:")
            report.add("")
            report.add("```text")
            report.add(rows[-1]["plug_in_socket_matrix4x4"])
            report.add("```")
            report.add(f"- Offset world plug-socket: `{rows[-1]['offset_world_plug_minus_socket']}`")
            report.add(f"- Offset in socket frame: `{rows[-1]['offset_socket_frame']}`")
            report.add(f"- Distance: `{rows[-1]['distance_m']:.6g} m`")
            report.add(f"- Plug local +X in world: `{rows[-1]['plug_local_plus_x_world']}`")
            report.add(f"- Plug local -X in world: `{rows[-1]['plug_local_minus_x_world']}`")
            report.add(f"- Socket local +X in world: `{rows[-1]['socket_plus_x_world']}`")
            report.add(
                "- Coordinate note: these are prim axes. They do not by themselves define "
                "which plug-local axis is the RJ45 physical tip/latch direction."
            )
            report.add(f"- dot(offset_world, socket +X): `{rows[-1]['dot_offset_with_socket_plus_x_m']:.6g} m`")
            report.add(f"- Approach side sign: `{rows[-1]['approach_side_sign']:+g}`")
            report.add(
                f"- Target insertion direction from current plug side: "
                f"`{rows[-1]['target_insertion_direction_from_plug_side']}`"
            )
            report.add(f"- cos(plug +X, socket +X): `{rows[-1]['cos_plug_plus_x_socket_plus_x']:.6f}`")
            report.add(f"- cos(plug -X, socket +X): `{rows[-1]['cos_plug_minus_x_socket_plus_x']:.6f}`")

            report.section("Runtime XformPrim coordinates")
            try:
                runtime_plug_pos, runtime_plug_rot = runtime_xformprim_pose(plug_path)
                runtime_socket_pos, runtime_socket_rot = runtime_xformprim_pose(socket_path)
                add_pose_rows(
                    rows,
                    "runtime_xformprim",
                    runtime_plug_pos,
                    runtime_plug_rot,
                    runtime_socket_pos,
                    runtime_socket_rot,
                )
                report.add(f"- Runtime plug world xyz: `{vec_text(runtime_plug_pos)}`")
                report.add(f"- Runtime socket world xyz: `{vec_text(runtime_socket_pos)}`")
                add_matrix_report(
                    report,
                    "Runtime plug",
                    runtime_plug_rot,
                    pose_matrix4(runtime_plug_pos, runtime_plug_rot),
                )
                add_matrix_report(
                    report,
                    "Runtime socket",
                    runtime_socket_rot,
                    pose_matrix4(runtime_socket_pos, runtime_socket_rot),
                )
                report.add("- Runtime plug pose in socket frame 4x4:")
                report.add("")
                report.add("```text")
                report.add(rows[-1]["plug_in_socket_matrix4x4"])
                report.add("```")
                report.add(f"- Runtime offset world plug-socket: `{rows[-1]['offset_world_plug_minus_socket']}`")
                report.add(f"- Runtime offset in socket frame: `{rows[-1]['offset_socket_frame']}`")
                report.add(
                    f"- Runtime target insertion direction from current plug side: "
                    f"`{rows[-1]['target_insertion_direction_from_plug_side']}`"
                )
                report.add(f"- Runtime distance: `{rows[-1]['distance_m']:.6g} m`")
            except Exception as exc:
                report.warning(f"Runtime XformPrim read unavailable: {type(exc).__name__}: {exc}")

        write_csv(args.csv, rows)
        report.section("Outputs")
        report.add(f"- CSV: `{args.csv}`")
        report.add(f"- Report: `{args.report}`")
        report.finalize()
        report.write(args.report)
        return 0 if not report.fail and not report.blocked else 2

    except Exception as exc:
        report.failure(f"Coordinate read failed: {type(exc).__name__}: {exc}")
        write_csv(args.csv, rows)
        report.section("Outputs")
        report.add(f"- CSV: `{args.csv}`")
        report.add(f"- Report: `{args.report}`")
        report.finalize()
        report.write(args.report)
        return 2


if __name__ == "__main__":
    launch_phase0_check(run_check, parse_args())
