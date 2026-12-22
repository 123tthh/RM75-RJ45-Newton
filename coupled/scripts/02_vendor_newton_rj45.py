# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_setup/asset_structure.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/open_usd.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/using-vbd-solver.md

"""Vendor the exact RJ45 example and USD shipped by the installed Newton package."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import shutil
from pathlib import Path
from typing import Any

import newton
import newton.examples
import newton.examples.contacts.example_contacts_rj45_plug as upstream_example
import newton.usd
import numpy as np
from pxr import Usd, UsdGeom


REQUIRED_PRIMS = ("/World/Socket", "/World/Plug", "/World/Latch", "/World/CableCurve")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def transform_list(prim: Usd.Prim) -> list[float]:
    return [float(value) for value in newton.usd.get_transform(prim, local=False)]


def inspect_stage(usd_path: Path) -> dict[str, Any]:
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Could not open {usd_path}")
    prim_records: dict[str, Any] = {}
    for prim_path in REQUIRED_PRIMS:
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            raise RuntimeError(f"Missing required prim {prim_path}")
        record: dict[str, Any] = {
            "type": prim.GetTypeName(),
            "canonical_transform_xyzw": transform_list(prim),
        }
        if prim.IsA(UsdGeom.Mesh):
            mesh = newton.usd.get_mesh(prim, load_normals=True)
            points = np.asarray(mesh.vertices, dtype=np.float64)
            indices = np.asarray(mesh.indices, dtype=np.int64)
            record.update(
                {
                    "vertex_count": int(points.shape[0]),
                    "triangle_count": int(indices.size // 3),
                    "bbox_min": points.min(axis=0).tolist(),
                    "bbox_max": points.max(axis=0).tolist(),
                }
            )
        elif prim.IsA(UsdGeom.BasisCurves):
            points = UsdGeom.BasisCurves(prim).GetPointsAttr().Get()
            record["point_count"] = len(points)
            record["curve_vertex_counts"] = list(UsdGeom.BasisCurves(prim).GetCurveVertexCountsAttr().Get())
        prim_records[prim_path] = record
    return {
        "default_prim": str(stage.GetDefaultPrim().GetPath()),
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage)),
        "prims": prim_records,
        "cable_curve_point_count": prim_records["/World/CableCurve"]["point_count"],
    }


def newton_direct_url() -> dict[str, Any] | None:
    raw = importlib.metadata.distribution("newton").read_text("direct_url.json")
    return json.loads(raw) if raw else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    installed_usd = Path(newton.examples.get_asset("rj45_plug.usd")).resolve()
    installed_example = Path(inspect.getsourcefile(upstream_example) or "").resolve()
    if not installed_usd.is_file() or not installed_example.is_file():
        raise FileNotFoundError("Installed Newton RJ45 example or asset is missing")

    args.output.mkdir(parents=True, exist_ok=True)
    vendored_usd = args.output / "rj45_plug.usd"
    vendored_example = args.output / "example_contacts_rj45_plug.py"
    shutil.copy2(installed_usd, vendored_usd)
    shutil.copy2(installed_example, vendored_example)

    stage_inventory = inspect_stage(vendored_usd)
    if stage_inventory["cable_curve_point_count"] < 3:
        raise RuntimeError("CableCurve contains fewer than three points")

    direct_url = newton_direct_url()
    vcs_info = (direct_url or {}).get("vcs_info", {})
    manifest = {
        "newton_version": getattr(newton, "__version__", importlib.metadata.version("newton")),
        "newton_commit": vcs_info.get("commit_id"),
        "source_example": str(installed_example),
        "source_usd": str(installed_usd),
        "vendored_example": str(vendored_example),
        "vendored_usd": str(vendored_usd),
        "example_sha256": sha256_file(vendored_example),
        "usd_sha256": sha256_file(vendored_usd),
        "stage": stage_inventory,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Newton RJ45 vendor PASS: {args.manifest}")


if __name__ == "__main__":
    main()

