#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/intro_to_usd.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
"""Measure and optionally seat the scene socket on the Cube support surface."""

from __future__ import annotations

import argparse
from pathlib import Path

from pxr import Gf, Usd, UsdGeom


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE = PROJECT_ROOT / "assets/scenes/5.usd"
SOCKET_PATH = "/World/socket"
SUPPORT_PATH = "/World/Cube"
CONTACT_TOLERANCE_M = 1.0e-7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--apply", action="store_true", help="Save the Z correction to the scene root layer.")
    return parser.parse_args()


def world_aabb(prim: Usd.Prim) -> tuple[Gf.Vec3d, Gf.Vec3d]:
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        False,
        False,
    )
    aligned = cache.ComputeWorldBound(prim).ComputeAlignedBox()
    if aligned.IsEmpty():
        raise RuntimeError(f"Empty world bound: {prim.GetPath()}")
    return aligned.GetMin(), aligned.GetMax()


def measure_gap(stage: Usd.Stage) -> tuple[float, tuple[Gf.Vec3d, Gf.Vec3d], tuple[Gf.Vec3d, Gf.Vec3d]]:
    socket = stage.GetPrimAtPath(SOCKET_PATH)
    support = stage.GetPrimAtPath(SUPPORT_PATH)
    if not socket.IsValid() or not support.IsValid():
        raise RuntimeError(f"Required prim missing: socket={socket.IsValid()} support={support.IsValid()}")
    socket_bounds = world_aabb(socket)
    support_bounds = world_aabb(support)
    gap = float(socket_bounds[0][2] - support_bounds[1][2])
    return gap, socket_bounds, support_bounds


def print_measurement(label: str, stage: Usd.Stage) -> float:
    gap, socket_bounds, support_bounds = measure_gap(stage)
    translate = stage.GetPrimAtPath(SOCKET_PATH).GetAttribute("xformOp:translate").Get()
    print(f"[{label}] socket_translate={tuple(float(v) for v in translate)}")
    print(
        f"[{label}] Cube z=[{float(support_bounds[0][2]):.9f}, "
        f"{float(support_bounds[1][2]):.9f}] m"
    )
    print(
        f"[{label}] socket z=[{float(socket_bounds[0][2]):.9f}, "
        f"{float(socket_bounds[1][2]):.9f}] m"
    )
    print(f"[{label}] socket_bottom_minus_Cube_top={gap:+.9f} m ({gap * 1000.0:+.6f} mm)")
    return gap


def main() -> None:
    args = parse_args()
    scene_path = args.scene.resolve(strict=True)
    stage = Usd.Stage.Open(str(scene_path), load=Usd.Stage.LoadAll)
    if stage is None:
        raise RuntimeError(f"Unable to open scene: {scene_path}")

    gap = print_measurement("BEFORE", stage)
    if not args.apply:
        print("[DRY-RUN] No USD changes saved. Pass --apply to seat the socket.")
        return

    socket = stage.GetPrimAtPath(SOCKET_PATH)
    translate_attr = socket.GetAttribute("xformOp:translate")
    if not translate_attr.IsValid():
        raise RuntimeError(f"Missing xformOp:translate on {SOCKET_PATH}")
    old_translate = translate_attr.Get()
    if old_translate is None:
        raise RuntimeError(f"Unauthored xformOp:translate on {SOCKET_PATH}")

    stage.SetEditTarget(stage.GetRootLayer())
    translate_attr.Set(Gf.Vec3d(float(old_translate[0]), float(old_translate[1]), float(old_translate[2]) - gap))
    residual = print_measurement("CANDIDATE", stage)
    if abs(residual) > CONTACT_TOLERANCE_M:
        translate_attr.Set(old_translate)
        raise RuntimeError(f"Correction residual {residual:+.9e} m exceeds tolerance; change reverted.")

    stage.GetRootLayer().Save()
    reopened = Usd.Stage.Open(str(scene_path), load=Usd.Stage.LoadAll)
    if reopened is None:
        raise RuntimeError(f"Unable to reopen saved scene: {scene_path}")
    saved_residual = print_measurement("SAVED", reopened)
    if abs(saved_residual) > CONTACT_TOLERANCE_M:
        raise RuntimeError(f"Saved residual {saved_residual:+.9e} m exceeds tolerance.")
    print("[PASS] Socket bottom is seated on Cube top; X/Y, rotation, and scale were unchanged.")


if __name__ == "__main__":
    main()
