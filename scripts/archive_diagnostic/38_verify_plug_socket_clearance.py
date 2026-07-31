#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/physics_static_collision.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
"""Verify that sampled plug sections fit inside the keyed socket mouth."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from pxr import Usd
from shapely.affinity import rotate
from shapely.affinity import translate
from shapely.geometry import Polygon
from shapely.ops import unary_union
import trimesh


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOCKET_OPENING_CENTER_LOCAL = np.asarray((7.65000027, 10.7024989), dtype=float)
SOCKET_OPENING_SOURCE_SIZE_MM = np.asarray((13.0, 9.8), dtype=float)
SOCKET_SECTION_Y_MM = 0.01
PLUG_TARGET_OFFSET_XZ_MM = (0.0, 0.6)


def _area(points: np.ndarray) -> float:
    return 0.5 * abs(
        np.dot(points[:, 0], np.roll(points[:, 1], -1))
        - np.dot(points[:, 1], np.roll(points[:, 0], -1))
    )


def _section_polygons(mesh: trimesh.Trimesh, y_native: float, output_scale: float = 1.0) -> list[Polygon]:
    section = mesh.section(plane_origin=(0.0, y_native, 0.0), plane_normal=(0.0, 1.0, 0.0))
    if section is None:
        return []
    polygons = []
    for curve in section.discrete:
        points = np.asarray(curve[:, (0, 2)], dtype=float) * output_scale
        if len(points) >= 4 and _area(points) > 1.0e-4:
            polygon = Polygon(points).buffer(0)
            if not polygon.is_empty:
                polygons.append(polygon)
    return polygons


def _target_roll_and_axis_error_deg(quat_wxyz: tuple[float, float, float, float]) -> tuple[float, float]:
    w, x, y, z = quat_wxyz
    matrix = np.asarray(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        ),
        dtype=float,
    )
    plug_axis = matrix[:, 1]
    axis_error = math.degrees(math.acos(float(np.clip(np.dot(plug_axis, (0.0, 0.0, -1.0)), -1.0, 1.0))))
    roll = math.degrees(math.atan2(float(matrix[1, 0]), float(matrix[0, 0])))
    return roll, axis_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=PROJECT_ROOT / "assets/scenes/5.usd")
    parser.add_argument("--socket-mesh", type=Path, default=PROJECT_ROOT / "assets/socket/rj51_socket.STL")
    parser.add_argument(
        "--plug-mesh",
        type=Path,
        default=PROJECT_ROOT / "assets/RM75_FIXED_GRIPPER/meshes/rj45_plug.obj",
    )
    parser.add_argument("--insert-depth-mm", type=float, default=25.0)
    parser.add_argument("--samples", type=int, default=101)
    parser.add_argument("--opening-width-mm", type=float)
    parser.add_argument("--opening-height-mm", type=float)
    parser.add_argument("--opening-profile", choices=("rectangle", "legacy-keyed"), default="rectangle")
    parser.add_argument("--offset-x-mm", type=float, default=PLUG_TARGET_OFFSET_XZ_MM[0])
    parser.add_argument("--offset-z-mm", type=float, default=PLUG_TARGET_OFFSET_XZ_MM[1])
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "logs/plug_socket_clearance.json")
    args = parser.parse_args()

    stage = Usd.Stage.Open(str(args.scene), load=Usd.Stage.LoadNone)
    if stage is None:
        raise RuntimeError(f"Unable to open scene: {args.scene}")
    socket_prim = stage.GetPrimAtPath("/World/socket")
    scale = np.asarray(socket_prim.GetAttribute("xformOp:scale").Get(), dtype=float)
    opening_size_mm = SOCKET_OPENING_SOURCE_SIZE_MM * np.asarray((scale[0], scale[2])) * 1000.0
    if args.opening_width_mm is not None:
        opening_size_mm[0] = float(args.opening_width_mm)
    if args.opening_height_mm is not None:
        opening_size_mm[1] = float(args.opening_height_mm)

    socket_mesh = trimesh.load_mesh(args.socket_mesh, force="mesh")
    socket_sections = _section_polygons(socket_mesh, SOCKET_SECTION_Y_MM)
    if len(socket_sections) < 2:
        raise RuntimeError(f"Expected outer shell and keyed opening, found {len(socket_sections)} loops")
    opening_source = min(socket_sections, key=lambda polygon: polygon.area)
    if args.opening_profile == "legacy-keyed":
        opening = Polygon(
            (np.asarray(opening_source.exterior.coords) - SOCKET_OPENING_CENTER_LOCAL)
            * (opening_size_mm / SOCKET_OPENING_SOURCE_SIZE_MM)
        ).buffer(0)
    else:
        half_width, half_height = opening_size_mm * 0.5
        opening = Polygon(
            (
                (-half_width, -half_height),
                (half_width, -half_height),
                (half_width, half_height),
                (-half_width, half_height),
            )
        )

    from rj45_newton.tasks.rj45_insert.constants import PLUG_TARGET_QUAT_W

    roll_deg, axis_error_deg = _target_roll_and_axis_error_deg(PLUG_TARGET_QUAT_W)
    plug_mesh = trimesh.load_mesh(args.plug_mesh, force="mesh")
    failures = []
    sampled = 0
    transformed_sections = []
    for y_mm in np.linspace(-float(args.insert_depth_mm), -0.05, int(args.samples)):
        polygons = _section_polygons(plug_mesh, float(y_mm) / 1000.0, output_scale=1000.0)
        if not polygons:
            continue
        sampled += 1
        plug_section = rotate(unary_union(polygons), roll_deg, origin=(0.0, 0.0))
        plug_section = translate(plug_section, float(args.offset_x_mm), float(args.offset_z_mm))
        transformed_sections.append(plug_section)
        outside_area = float(plug_section.difference(opening).area)
        if outside_area > 1.0e-8:
            failures.append({"plug_y_mm": float(y_mm), "outside_area_mm2": outside_area})

    plug_swept_section = unary_union(transformed_sections) if transformed_sections else Polygon()
    result = {
        "scene": str(args.scene.resolve()),
        "socket_opening_mm": opening_size_mm.tolist(),
        "socket_opening_profile": args.opening_profile,
        "plug_bounds_mm": (np.asarray(plug_mesh.bounds) * 1000.0).tolist(),
        "target_roll_deg": roll_deg,
        "target_axis_error_deg": axis_error_deg,
        "plug_target_offset_socket_xz_mm": [float(args.offset_x_mm), float(args.offset_z_mm)],
        "socket_opening_bounds_mm": list(opening.bounds),
        "plug_swept_section_bounds_mm": list(plug_swept_section.bounds),
        "socket_opening_area_mm2": float(opening.area),
        "plug_swept_section_area_mm2": float(plug_swept_section.area),
        "sampled_sections": sampled,
        "failed_sections": len(failures),
        "max_outside_area_mm2": max((row["outside_area_mm2"] for row in failures), default=0.0),
        "clearance_pass": sampled > 0 and not failures and axis_error_deg < 0.1,
        "failures": failures[:20],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["clearance_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
