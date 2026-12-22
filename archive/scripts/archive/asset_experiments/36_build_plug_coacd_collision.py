#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/robot_simulation_tips.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
"""Build a deterministic multi-convex collision asset for the fixed RJ45 plug."""

from __future__ import annotations

from pathlib import Path

import coacd
import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_OBJ = PROJECT_ROOT / "assets/RM75_FIXED_GRIPPER/meshes/rj45_plug.obj"
OUTPUT_USDA = PROJECT_ROOT / "assets/RM75_FIXED_GRIPPER/meshes/rj45_plug_coacd_collision.usda"

MAX_CONVEX_HULLS = 12
MAX_HULL_VERTICES = 32
COLLISION_SCALE_XZ = 0.965
COLLISION_SCALE_Y = 0.99


def main() -> None:
    source = trimesh.load(INPUT_OBJ, force="mesh", process=True)
    vertices = np.asarray(source.vertices, dtype=np.float64)
    faces = np.asarray(source.faces, dtype=np.int32)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise RuntimeError(f"Unexpected source topology: vertices={vertices.shape}, faces={faces.shape}")

    parts = coacd.run_coacd(
        coacd.Mesh(vertices, faces),
        threshold=0.03,
        max_convex_hull=MAX_CONVEX_HULLS,
        preprocess_mode="auto",
        preprocess_resolution=60,
        resolution=1000,
        mcts_nodes=10,
        mcts_iterations=50,
        merge=True,
        decimate=True,
        max_ch_vertex=MAX_HULL_VERTICES,
        seed=0,
    )
    if not parts or len(parts) > MAX_CONVEX_HULLS:
        raise RuntimeError(f"Unexpected CoACD hull count: {len(parts)}")

    center = 0.5 * (vertices.min(axis=0) + vertices.max(axis=0))
    collision_scale = np.asarray((COLLISION_SCALE_XZ, COLLISION_SCALE_Y, COLLISION_SCALE_XZ))

    stage = Usd.Stage.CreateNew(str(OUTPUT_USDA))
    root = UsdGeom.Xform.Define(stage, "/PlugCollision")
    stage.SetDefaultPrim(root.GetPrim())
    stage.SetMetadata("upAxis", "Z")
    stage.SetMetadata("metersPerUnit", 1.0)
    stage.SetMetadata("kilogramsPerUnit", 1.0)
    root.GetPrim().SetCustomDataByKey("sourceMesh", str(INPUT_OBJ.relative_to(PROJECT_ROOT)))
    root.GetPrim().SetCustomDataByKey("generator", Path(__file__).name)
    root.GetPrim().SetCustomDataByKey(
        "collisionScale",
        ",".join(f"{value:.6f}" for value in collision_scale),
    )

    total_vertices = 0
    total_triangles = 0
    bounds_min = np.full(3, np.inf)
    bounds_max = np.full(3, -np.inf)
    for index, (part_vertices, part_faces) in enumerate(parts):
        part_vertices = np.asarray(part_vertices, dtype=np.float64)
        part_faces = np.asarray(part_faces, dtype=np.int32)
        part_vertices = center + (part_vertices - center) * collision_scale
        if len(part_vertices) > MAX_HULL_VERTICES:
            raise RuntimeError(f"Hull {index} has {len(part_vertices)} vertices")

        mesh = UsdGeom.Mesh.Define(stage, f"/PlugCollision/hull_{index:02d}")
        mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in part_vertices])
        mesh.CreateFaceVertexCountsAttr([3] * len(part_faces))
        mesh.CreateFaceVertexIndicesAttr(part_faces.reshape(-1).tolist())
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
        mesh.CreateExtentAttr(
            [
                Gf.Vec3f(*part_vertices.min(axis=0)),
                Gf.Vec3f(*part_vertices.max(axis=0)),
            ]
        )
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")

        total_vertices += len(part_vertices)
        total_triangles += len(part_faces)
        bounds_min = np.minimum(bounds_min, part_vertices.min(axis=0))
        bounds_max = np.maximum(bounds_max, part_vertices.max(axis=0))

    stage.GetRootLayer().Save()
    layer = Sdf.Layer.FindOrOpen(str(OUTPUT_USDA))
    if layer is None:
        raise RuntimeError(f"Unable to reopen output layer: {OUTPUT_USDA}")

    print(f"output={OUTPUT_USDA}")
    print(f"hulls={len(parts)} vertices={total_vertices} triangles={total_triangles}")
    print(f"collision_bounds_m={[bounds_min.tolist(), bounds_max.tolist()]}")
    print(f"collision_extents_mm={((bounds_max - bounds_min) * 1000.0).tolist()}")


if __name__ == "__main__":
    main()
