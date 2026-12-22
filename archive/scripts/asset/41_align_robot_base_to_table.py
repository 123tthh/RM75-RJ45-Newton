#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/intro_to_usd.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
"""Measure and optionally seat the runtime robot asset base on the scene table."""

from __future__ import annotations

import argparse
from pathlib import Path

from pxr import Gf, Usd, UsdGeom


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE = PROJECT_ROOT / "assets/scenes/5.usd"
DEFAULT_ROBOT_ASSET = PROJECT_ROOT / "assets/scenes/RM75_fixed_gripper.usd"
ROBOT_POSE_PATH = "/World/RM75_fixed_gripper"
TABLE_TOP_PATH = "/World/EastRural_Table/TableTop"
CONTACT_TOLERANCE_M = 1.0e-7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--robot-asset", type=Path, default=DEFAULT_ROBOT_ASSET)
    parser.add_argument("--apply", action="store_true", help="Save the robot root Z correction to the scene.")
    return parser.parse_args()


def world_aabb(prim: Usd.Prim) -> tuple[Gf.Vec3d, Gf.Vec3d]:
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
        False,
        False,
    )
    aligned = cache.ComputeWorldBound(prim).ComputeAlignedBox()
    if aligned.IsEmpty():
        raise RuntimeError(f"Empty world bound: {prim.GetPath()}")
    return aligned.GetMin(), aligned.GetMax()


def find_base_visual(stage: Usd.Stage) -> Usd.Prim:
    root = stage.GetDefaultPrim()
    candidates = [
        prim
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
        if prim.IsA(UsdGeom.Mesh)
        and prim.GetName() == "base_link"
        and UsdGeom.Imageable(prim).ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)
    ]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one base_link visual mesh, found {[str(prim.GetPath()) for prim in candidates]}")
    return candidates[0]


def main() -> None:
    args = parse_args()
    scene_path = args.scene.resolve(strict=True)
    robot_asset_path = args.robot_asset.resolve(strict=True)
    scene = Usd.Stage.Open(str(scene_path), load=Usd.Stage.LoadAll)
    robot_asset = Usd.Stage.Open(str(robot_asset_path), load=Usd.Stage.LoadAll)
    if scene is None or robot_asset is None:
        raise RuntimeError(f"Unable to open scene={scene_path} or robot={robot_asset_path}")

    robot_pose_prim = scene.GetPrimAtPath(ROBOT_POSE_PATH)
    table_top_prim = scene.GetPrimAtPath(TABLE_TOP_PATH)
    if not robot_pose_prim.IsValid() or not table_top_prim.IsValid():
        raise RuntimeError(
            f"Required scene prim missing: robot={robot_pose_prim.IsValid()} table={table_top_prim.IsValid()}"
        )

    translate_attr = robot_pose_prim.GetAttribute("xformOp:translate")
    if not translate_attr.IsValid() or translate_attr.Get() is None:
        raise RuntimeError(f"Missing authored xformOp:translate on {ROBOT_POSE_PATH}")
    old_translate = translate_attr.Get()

    transform = UsdGeom.Xformable(robot_pose_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    origin = transform.Transform(Gf.Vec3d(0.0, 0.0, 0.0))
    z_axis = transform.Transform(Gf.Vec3d(0.0, 0.0, 1.0)) - origin
    z_axis.Normalize()
    if abs(float(z_axis[0])) > 1.0e-6 or abs(float(z_axis[1])) > 1.0e-6 or float(z_axis[2]) < 0.999999:
        raise RuntimeError(f"Robot root tilts local Z; refusing scalar Z correction: axis={z_axis}")

    base_visual = find_base_visual(robot_asset)
    base_bounds = world_aabb(base_visual)
    table_bounds = world_aabb(table_top_prim)
    base_bottom_offset = float(base_bounds[0][2])
    table_top_z = float(table_bounds[1][2])
    old_base_bottom_z = float(old_translate[2]) + base_bottom_offset
    gap = old_base_bottom_z - table_top_z
    new_root_z = float(old_translate[2]) - gap

    print(f"scene={scene_path}")
    print(f"robot_asset={robot_asset_path}")
    print(f"base_visual={base_visual.GetPath()}")
    print(f"table_top_z={table_top_z:.9f} m")
    print(f"base_bottom_offset={base_bottom_offset:+.9f} m")
    print(f"old_robot_translate={tuple(float(value) for value in old_translate)}")
    print(f"old_base_bottom_z={old_base_bottom_z:.9f} m")
    print(f"base_bottom_minus_table_top={gap:+.9f} m ({gap * 1000.0:+.6f} mm)")
    print(f"candidate_robot_translate_z={new_root_z:.9f} m")

    if not args.apply:
        print("[DRY-RUN] No USD changes saved. Pass --apply to seat the robot base.")
        return

    scene.SetEditTarget(scene.GetRootLayer())
    translate_attr.Set(Gf.Vec3d(float(old_translate[0]), float(old_translate[1]), new_root_z))
    residual = new_root_z + base_bottom_offset - table_top_z
    if abs(residual) > CONTACT_TOLERANCE_M:
        translate_attr.Set(old_translate)
        raise RuntimeError(f"Correction residual {residual:+.9e} m exceeds tolerance; change reverted.")
    scene.GetRootLayer().Save()

    reopened = Usd.Stage.Open(str(scene_path), load=Usd.Stage.LoadAll)
    saved_translate = reopened.GetPrimAtPath(ROBOT_POSE_PATH).GetAttribute("xformOp:translate").Get()
    saved_residual = float(saved_translate[2]) + base_bottom_offset - table_top_z
    print(f"saved_robot_translate={tuple(float(value) for value in saved_translate)}")
    print(f"saved_base_bottom_minus_table_top={saved_residual:+.9f} m")
    if abs(saved_residual) > CONTACT_TOLERANCE_M:
        raise RuntimeError(f"Saved residual {saved_residual:+.9e} m exceeds tolerance.")
    print("[PASS] Robot base is seated on the table; X/Y and rotation were unchanged.")


if __name__ == "__main__":
    main()
