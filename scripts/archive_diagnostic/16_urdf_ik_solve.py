#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""URDF-chain multi-start IK for the corrected 5.usd fixed-plug model."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom
from scipy.optimize import least_squares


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
ARM_JOINT_LIMITS_RAD = np.radians(
    np.array(
        [
            (-178.0, 178.0),
            (-130.0, 130.0),
            (-178.0, 178.0),
            (-135.0, 135.0),
            (-178.0, 178.0),
            (-128.0, 128.0),
            (-360.0, 360.0),
        ],
        dtype=float,
    )
)
NULL_SPACE_CENTER = np.array((0.0, 0.9, 0.0, -1.4, 0.0, 0.6, 0.0), dtype=float)
BASE_PRIM = "/World/RM75_fixed_gripper/Geometry/RM75_6F_EG2_4C2_rj45_plug"
PLUG_PRIM_SUFFIX = "/rj45_plug"
SOCKET_PRIM = "/World/socket"


def _rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=float)


def _rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=float)


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=float)


def _rpy_to_rot(rpy: tuple[float, float, float]) -> np.ndarray:
    roll, pitch, yaw = rpy
    return _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)


def _axis_angle_to_rot(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    axis_v = np.asarray(axis, dtype=float)
    axis_v = axis_v / (np.linalg.norm(axis_v) + 1.0e-12)
    x, y, z = axis_v
    c, s = math.cos(angle), math.sin(angle)
    c1 = 1.0 - c
    return np.array(
        (
            (c + x * x * c1, x * y * c1 - z * s, x * z * c1 + y * s),
            (y * x * c1 + z * s, c + y * y * c1, y * z * c1 - x * s),
            (z * x * c1 - y * s, z * y * c1 + x * s, c + z * z * c1),
        ),
        dtype=float,
    )


def _transform(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0), rot=None) -> np.ndarray:
    mat = np.eye(4, dtype=float)
    mat[:3, :3] = _rpy_to_rot(rpy) if rot is None else np.asarray(rot, dtype=float)
    mat[:3, 3] = np.asarray(xyz, dtype=float)
    return mat


def _world_matrix(stage: Usd.Stage, path: str) -> np.ndarray:
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        raise RuntimeError(f"Missing prim: {path}")
    gf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    origin = np.asarray(gf.Transform((0.0, 0.0, 0.0)), dtype=float)
    x_axis = np.asarray(gf.Transform((1.0, 0.0, 0.0)), dtype=float) - origin
    y_axis = np.asarray(gf.Transform((0.0, 1.0, 0.0)), dtype=float) - origin
    z_axis = np.asarray(gf.Transform((0.0, 0.0, 1.0)), dtype=float) - origin
    mat = np.eye(4, dtype=float)
    mat[:3, 0] = x_axis
    mat[:3, 1] = y_axis
    mat[:3, 2] = z_axis
    mat[:3, 3] = origin
    return mat


def _find_plug_prim(stage: Usd.Stage) -> str:
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if path.endswith(PLUG_PRIM_SUFFIX):
            return path
    raise RuntimeError("Could not find rj45_plug prim")


def plug_pose_from_q(base_mat: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mat = np.asarray(base_mat, dtype=float).copy()
    for index, (xyz, rpy, axis) in enumerate(RM75_URDF_JOINT_ORIGINS):
        mat = mat @ _transform(xyz, rpy=rpy)
        mat = mat @ _transform(rot=_axis_angle_to_rot(axis, float(q[index])))
    for xyz, rpy in LINK7_TO_PLUG_FIXED:
        mat = mat @ _transform(xyz, rpy=rpy)
    return mat[:3, 3].copy(), mat[:3, :3].copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=Path("assets/scenes/5.usd"))
    parser.add_argument("--standoff", type=float, default=0.025)
    parser.add_argument("--socket_mouth_offset", type=float, default=0.01275)
    parser.add_argument("--tip_offset_local", type=str, default="0.0,0.00099999411,-0.00060000061")
    parser.add_argument("--restarts", type=int, default=256)
    parser.add_argument("--max_nfev", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pos_weight", type=float, default=20.0)
    parser.add_argument("--axis_weight", type=float, default=1.0)
    parser.add_argument("--seed_weight", type=float, default=0.01)
    parser.add_argument("--report", type=Path, default=Path("logs/urdf_ik_solve_report.md"))
    args = parser.parse_args()

    stage = Usd.Stage.Open(str(args.scene), load=Usd.Stage.LoadAll)
    base_mat = _world_matrix(stage, BASE_PRIM)
    plug_usd = _world_matrix(stage, _find_plug_prim(stage))
    socket_pos = _world_matrix(stage, SOCKET_PRIM)[:3, 3]
    tip_offset_local = np.fromstring(args.tip_offset_local, sep=",", dtype=float)
    target_pos = socket_pos + np.array((0.0, 0.0, args.socket_mouth_offset + args.standoff), dtype=float)
    target_axis = np.array((0.0, 0.0, -1.0), dtype=float)
    plug_axis_local = np.array((0.0, 1.0, 0.0), dtype=float)

    zero_pos, zero_rot = plug_pose_from_q(base_mat, np.zeros(7, dtype=float))
    zero_usd_delta = float(np.linalg.norm(zero_pos - plug_usd[:3, 3]))
    lo, hi = ARM_JOINT_LIMITS_RAD[:, 0], ARM_JOINT_LIMITS_RAD[:, 1]
    rng = np.random.default_rng(args.seed)
    seeds = [NULL_SPACE_CENTER, np.zeros(7, dtype=float)]
    for _ in range(max(args.restarts - len(seeds), 0)):
        seeds.append(rng.uniform(lo, hi))

    def residual(q: np.ndarray) -> np.ndarray:
        pos, rot = plug_pose_from_q(base_mat, q)
        tip = pos + rot @ tip_offset_local
        axis = rot @ plug_axis_local
        return np.concatenate(
            (
                (tip - target_pos) * args.pos_weight,
                (axis - target_axis) * args.axis_weight,
                (q - NULL_SPACE_CENTER) * args.seed_weight,
            )
        )

    candidates = []
    for restart_id, seed in enumerate(seeds):
        result = least_squares(residual, np.clip(seed, lo, hi), bounds=(lo, hi), max_nfev=args.max_nfev, xtol=1e-10, ftol=1e-10)
        q = result.x
        pos, rot = plug_pose_from_q(base_mat, q)
        tip = pos + rot @ tip_offset_local
        axis = rot @ plug_axis_local
        pos_err = float(np.linalg.norm(tip - target_pos))
        lateral = float(np.linalg.norm((tip - socket_pos)[:2]))
        axis_err = math.degrees(math.acos(float(np.clip(axis @ target_axis, -1.0, 1.0))))
        score = pos_err + 0.001 * axis_err
        candidates.append((score, pos_err, lateral, axis_err, restart_id, q, tip, pos))
    candidates.sort(key=lambda row: row[0])

    args.report.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# URDF IK Solve",
        "",
        f"- scene: `{args.scene}`",
        f"- zero_pose_delta_vs_usd_m: `{zero_usd_delta:.9f}`",
        f"- socket_pos_w: `{socket_pos.tolist()}`",
        f"- target_tip_pos_w: `{target_pos.tolist()}`",
        "",
        "| restart | score | pos_err_m | lateral_m | axis_err_deg | q_rad | tip_pos_w | plug_origin_w |",
        "|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for score, pos_err, lateral, axis_err, restart_id, q, tip, pos in candidates[:20]:
        lines.append(
            f"| {restart_id} | {score:.9f} | {pos_err:.9f} | {lateral:.9f} | {axis_err:.6f} | "
            f"({', '.join(f'{v:.9f}' for v in q)}) | "
            f"({', '.join(f'{v:.9f}' for v in tip)}) | "
            f"({', '.join(f'{v:.9f}' for v in pos)}) |"
        )
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    best = candidates[0]
    print(f"URDF_IK_POS_ERR_M = {best[1]:.9f}")
    print(f"URDF_IK_AXIS_ERR_DEG = {best[3]:.6f}")
    print(f"PRE_INSERT_POSE_RAD = {tuple(float(v) for v in best[5])}")
    print(f"[INFO] wrote {args.report}")


if __name__ == "__main__":
    main()
