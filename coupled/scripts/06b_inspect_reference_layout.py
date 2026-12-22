# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/open_usd.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/intro_to_usd.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/replicator_tutorials/tutorial_replicator_isaac_randomizers.md

"""Read-only inspection of the previous Isaac Sim USD layout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pxr import Usd, UsdGeom


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stage = Usd.Stage.Open(str(args.stage))
    if stage is None:
        raise RuntimeError(f"failed to open USD stage: {args.stage}")

    records = []
    for prim in stage.Traverse():
        record: dict[str, object] = {
            "path": str(prim.GetPath()),
            "type": prim.GetTypeName(),
            "active": prim.IsActive(),
        }
        xformable = UsdGeom.Xformable(prim)
        if xformable:
            matrix = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            translation = matrix.ExtractTranslation()
            rotation = matrix.ExtractRotationQuat()
            imaginary = rotation.GetImaginary()
            record["world_translation_m"] = [float(value) for value in translation]
            record["world_quaternion_wxyz"] = [
                float(rotation.GetReal()),
                *(float(value) for value in imaginary),
            ]
        references = prim.GetMetadata("references")
        payload = prim.GetMetadata("payload")
        if references:
            record["references"] = str(references)
        if payload:
            record["payload"] = str(payload)
        records.append(record)

    summary = {
        "stage": str(args.stage.resolve()),
        "default_prim": str(stage.GetDefaultPrim().GetPath()) if stage.GetDefaultPrim() else None,
        "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage)),
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "used_layers": [layer.realPath or layer.identifier for layer in stage.GetUsedLayers()],
        "prims": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
