#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Analyze a RealMan taught 7-DOF joint trajectory against the corrected 5.usd scene."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from pxr import Usd

from rj45_newton.tasks.rj45_insert.constants import INSERTION_AXIS_W, PLUG_TIP_AXIS_LOCAL


def _load_urdf_ik_module():
    module_path = Path(__file__).resolve().with_name("16_urdf_ik_solve.py")
    spec = importlib.util.spec_from_file_location("urdf_ik_solve", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load helper module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_points(path: Path) -> list[list[int]]:
    points = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        data = json.loads(line)
        point = data.get("point")
        if not isinstance(point, list) or len(point) != 7:
            raise RuntimeError(f"Invalid point at {path}:{line_number}: {line!r}")
        points.append([int(value) for value in point])
    if not points:
        raise RuntimeError(f"No trajectory points found: {path}")
    return points


def _angle_deg(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = vec_a / (np.linalg.norm(vec_a) + 1.0e-12)
    b = vec_b / (np.linalg.norm(vec_b) + 1.0e-12)
    return math.degrees(math.acos(float(np.clip(a @ b, -1.0, 1.0))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory", type=Path, default=Path("/home/gtk/Downloads/example.txt"))
    parser.add_argument("--scene", type=Path, default=Path("assets/scenes/5.usd"))
    parser.add_argument("--tip_offset_local", type=str, default="0.0,0.00099999411,-0.00060000061")
    parser.add_argument("--report", type=Path, default=Path("logs/realman_reference_trajectory_report.md"))
    parser.add_argument("--csv", type=Path, default=Path("logs/realman_reference_trajectory.csv"))
    args = parser.parse_args()

    urdfik = _load_urdf_ik_module()
    stage = Usd.Stage.Open(str(args.scene), load=Usd.Stage.LoadAll)
    base_mat = urdfik._world_matrix(stage, urdfik.BASE_PRIM)
    socket_pos = urdfik._world_matrix(stage, urdfik.SOCKET_PRIM)[:3, 3]
    tip_offset_local = np.fromstring(args.tip_offset_local, sep=",", dtype=float)
    plug_axis_local = np.asarray(PLUG_TIP_AXIS_LOCAL, dtype=float)
    insertion_axis = np.asarray(INSERTION_AXIS_W, dtype=float)

    rows = []
    points = _load_points(args.trajectory)
    for index, raw in enumerate(points):
        q_rad = np.radians(np.asarray(raw, dtype=float) / 1000.0)
        plug_pos, plug_rot = urdfik.plug_pose_from_q(base_mat, q_rad)
        tip_pos = plug_pos + plug_rot @ tip_offset_local
        axis_w = plug_rot @ plug_axis_local
        rel = tip_pos - socket_pos
        rows.append(
            {
                "index": index,
                "raw": raw,
                "q_rad": q_rad,
                "plug_pos": plug_pos,
                "tip_pos": tip_pos,
                "rel": rel,
                "axis_err_deg": _angle_deg(axis_w, insertion_axis),
            }
        )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", *[f"q{i + 1}_rad" for i in range(7)], "tip_x", "tip_y", "tip_z", "rel_x", "rel_y", "rel_z", "axis_err_deg"])
        for row in rows:
            writer.writerow(
                [
                    row["index"],
                    *[f"{value:.12g}" for value in row["q_rad"]],
                    *[f"{value:.12g}" for value in row["tip_pos"]],
                    *[f"{value:.12g}" for value in row["rel"]],
                    f"{row['axis_err_deg']:.12g}",
                ]
            )

    tip = np.stack([row["tip_pos"] for row in rows], axis=0)
    rel = np.stack([row["rel"] for row in rows], axis=0)
    axis_err = np.asarray([row["axis_err_deg"] for row in rows], dtype=float)
    sample_indices = [0, len(rows) // 2, len(rows) - 1]
    lines = [
        "# RealMan Reference Trajectory",
        "",
        f"- trajectory: `{args.trajectory}`",
        f"- points: `{len(rows)}`",
        f"- units: `raw / 1000 deg -> rad`",
        f"- scene: `{args.scene}`",
        f"- socket_pos_w: `{socket_pos.tolist()}`",
        f"- plug_tip_axis_local: `{tuple(float(v) for v in plug_axis_local)}`",
        f"- tip_offset_local: `{args.tip_offset_local}`",
        f"- tip_min_w: `{tip.min(axis=0).tolist()}`",
        f"- tip_max_w: `{tip.max(axis=0).tolist()}`",
        f"- rel_to_socket_min: `{rel.min(axis=0).tolist()}`",
        f"- rel_to_socket_max: `{rel.max(axis=0).tolist()}`",
        f"- axis_err_deg_min_max: `({axis_err.min():.6f}, {axis_err.max():.6f})`",
        f"- net_tip_delta_w: `{(tip[-1] - tip[0]).tolist()}`",
        "",
        "| sample | raw | q_rad | tip_pos_w | rel_to_socket | axis_err_deg |",
        "|---|---|---|---|---|---:|",
    ]
    for idx in sample_indices:
        row = rows[idx]
        lines.append(
            f"| {idx} | `{row['raw']}` | "
            f"`{[round(float(v), 6) for v in row['q_rad']]}` | "
            f"`{[round(float(v), 6) for v in row['tip_pos']]}` | "
            f"`{[round(float(v), 6) for v in row['rel']]}` | "
            f"{row['axis_err_deg']:.6f} |"
        )
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"REALMAN_REFERENCE_POINTS = {len(rows)}")
    print(f"REALMAN_REFERENCE_AXIS_ERR_MIN_MAX = ({axis_err.min():.6f}, {axis_err.max():.6f})")
    print(f"REALMAN_REFERENCE_NET_TIP_DELTA_W = {tuple(float(v) for v in tip[-1] - tip[0])}")
    print(f"[INFO] wrote {args.report}")
    print(f"[INFO] wrote {args.csv}")


if __name__ == "__main__":
    main()
