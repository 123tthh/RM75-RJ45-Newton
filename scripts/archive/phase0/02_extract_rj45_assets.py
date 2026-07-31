#!/usr/bin/env python3
# Local source references:
# /home/gtk/rj45_newton_insertion/docs/asset_sources.md
# /home/gtk/rj45_newton_insertion/assets/rj45/original/rj45_plug.usd
"""T0.3: extract cable-free RJ45 visual/collision assets and metadata."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom


PARTS = ("Socket", "Plug", "Latch")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def _export_mesh(source: Usd.Stage, name: str, destination: Path) -> int:
    src_prim = source.GetPrimAtPath(f"/World/{name}")
    if not src_prim.IsA(UsdGeom.Mesh):
        raise RuntimeError(f"Missing mesh /World/{name}")
    stage = Usd.Stage.CreateNew(str(destination))
    UsdGeom.Xform.Define(stage, "/World")
    Sdf.CopySpec(source.GetRootLayer(), src_prim.GetPath(), stage.GetRootLayer(), Sdf.Path(f"/World/{name}"))
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.GetRootLayer().Save()
    return len(UsdGeom.Mesh(src_prim).GetFaceVertexCountsAttr().Get())


def _write_keypoints(stage: Usd.Stage, destination: Path) -> None:
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Plug"))
    points = mesh.GetPointsAttr().Get()
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    zs = [float(p[2]) for p in points]
    # Four measured corners of the leading (+Y) plug face, in plug-local coordinates.
    keypoints = ((min(xs), max(ys), min(zs)), (min(xs), max(ys), max(zs)),
                 (max(xs), max(ys), min(zs)), (max(xs), max(ys), max(zs)))
    lines = ["frame: plug_local", "keypoints:"]
    for index, point in enumerate(keypoints):
        lines.append(f"  - name: lead_{index}")
        lines.append(f"    xyz: [{point[0]:.9f}, {point[1]:.9f}, {point[2]:.9f}]")
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    source_path = args.source.resolve(strict=True)
    out = args.out.resolve()
    for subdir in ("original", "visual", "collision", "metadata"):
        (out / subdir).mkdir(parents=True, exist_ok=True)
    copied = out / "original" / "rj45_plug.usd"
    if source_path != copied:
        shutil.copy2(source_path, copied)
    stage = Usd.Stage.Open(str(source_path))
    if stage is None:
        raise RuntimeError(f"Unable to open {source_path}")
    for name in PARTS:
        for category in ("visual", "collision"):
            path = out / category / f"{name.lower()}.usd"
            faces = _export_mesh(stage, name, path)
            if faces >= 6000:
                raise RuntimeError(f"{name}: {faces} faces exceeds acceptance limit")
        print(f"{name}: {faces} faces")
    _write_keypoints(stage, out / "metadata" / "keypoints.yaml")
    (out / "metadata" / "insertion_axis.yaml").write_text(
        "frame: plug_local\naxis: [0.0, 1.0, 0.0]\n", encoding="utf-8"
    )
    (out / "metadata" / "latch_joint.yaml").write_text(
        "frame: plug_local\naxis: [-1.0, 0.0, 0.0]\nlimits_rad: [-0.2, 0.3]\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
