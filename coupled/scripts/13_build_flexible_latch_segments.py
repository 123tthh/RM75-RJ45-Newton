#!/usr/bin/env python3
# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/newton_physics.md
# /home/gtk/newton_rm75_ws/external/newton/newton/_src/geometry/types.py
# /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl/assets/runtime/rj45/latch.obj
"""Create watertight three-piece latch meshes for the VBD flexible-latch option.

The source latch is split along its local -Y length.  Each exported segment is
translated into its own hinge frame, so it can be attached to a serial VBD
revolute chain without visual gaps at the undeformed pose.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT_ROOT / "assets/runtime/rj45/latch.obj"
OUTPUT_DIR = PROJECT_ROOT / "assets/runtime/rj45/flexible_latch"

# The latch runs from y≈0 at the root to y≈-13.6 mm at its locking tip.
CUT_Y_M = (-0.0045, -0.0092)
# Pivots follow the unloaded latch centreline.  The root remains at its
# canonical origin; segments are exported in the following local frames.
PIVOTS_M = (
    (0.0, 0.0, 0.0),
    (0.0, CUT_Y_M[0], 0.00125),
    (0.0, CUT_Y_M[1], 0.00305),
)
NAMES = ("root", "middle", "tip")


def _above(mesh: trimesh.Trimesh, y: float) -> trimesh.Trimesh:
    result = mesh.slice_plane(
        plane_origin=np.asarray((0.0, y, 0.0)),
        plane_normal=np.asarray((0.0, 1.0, 0.0)),
        cap=True,
    )
    if result is None:
        raise RuntimeError(f"Slice y >= {y} produced no mesh")
    return result


def _below(mesh: trimesh.Trimesh, y: float) -> trimesh.Trimesh:
    result = mesh.slice_plane(
        plane_origin=np.asarray((0.0, y, 0.0)),
        plane_normal=np.asarray((0.0, -1.0, 0.0)),
        cap=True,
    )
    if result is None:
        raise RuntimeError(f"Slice y <= {y} produced no mesh")
    return result


def main() -> None:
    mesh = trimesh.load_mesh(SOURCE, process=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Expected one latch mesh, got {type(mesh).__name__}")
    if not mesh.is_watertight:
        # The source OBJ has a few authoring seams.  Close only simple holes;
        # do not alter vertices through remeshing/decimation.
        trimesh.repair.fill_holes(mesh)
        mesh.remove_unreferenced_vertices()
    if not mesh.is_watertight:
        raise RuntimeError(
            "Source latch mesh remains non-watertight after simple hole repair; "
            "do not build unreliable SDF collision segments from it."
        )

    cut_root, cut_tip = CUT_Y_M
    segments = (
        _above(mesh, cut_root),
        _below(_above(mesh, cut_tip), cut_root),
        _below(mesh, cut_tip),
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    inventory: dict[str, object] = {
        "source": str(SOURCE),
        "cut_y_m": CUT_Y_M,
        "pivots_m": PIVOTS_M,
        "segments": {},
    }
    for name, segment, pivot in zip(NAMES, segments, PIVOTS_M, strict=True):
        if not segment.is_watertight:
            raise RuntimeError(f"Segment {name} is not watertight after capping")
        segment.apply_translation(-np.asarray(pivot))
        output = OUTPUT_DIR / f"latch_{name}.obj"
        segment.export(output)
        inventory["segments"][name] = {
            "path": str(output),
            "vertices": int(len(segment.vertices)),
            "triangles": int(len(segment.faces)),
            "bounds_m": segment.bounds.tolist(),
            "watertight": bool(segment.is_watertight),
        }
    (OUTPUT_DIR / "manifest.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    print(json.dumps(inventory, indent=2))


if __name__ == "__main__":
    main()
