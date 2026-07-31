#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/import_urdf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/ext_isaacsim_asset_importer_urdf.md
"""T0.2: import the raw RM75-6F URDF as a multi-backend USD asset."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
from pxr import Usd, UsdGeom, UsdPhysics


SPEC_LIMIT_DEG = (178.0, 130.0, 178.0, 135.0, 178.0, 128.0, 360.0)
SPEC_SPEED_DEG_S = (180.0, 180.0, 225.0, 225.0, 225.0, 225.0, 225.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing structured import directory and wrapper.",
    )
    return parser.parse_args()


def _joint_metadata(stage: Usd.Stage) -> tuple[list[dict[str, object]], list[str]]:
    rows: list[dict[str, object]] = []
    additional: list[str] = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        if re.fullmatch(r"joint_[1-7]", prim.GetName()) is None:
            additional.append(prim.GetName())
            continue
        joint = UsdPhysics.RevoluteJoint(prim)
        rows.append(
            {
                "name": prim.GetName(),
                "lower_deg": float(joint.GetLowerLimitAttr().Get()),
                "upper_deg": float(joint.GetUpperLimitAttr().Get()),
            }
        )
    return sorted(rows, key=lambda row: int(str(row["name"]).split("_")[-1])), sorted(additional)


def _write_metadata(path: Path, rows: list[dict[str, object]], additional: list[str]) -> None:
    lines = [
        "tool_flange_link: link_7",
        "end_effector_link: rj45_plug",
        "plug_is_in_articulation: true",
        "arm_joint_limits:",
    ]
    for index, row in enumerate(rows):
        expected = SPEC_LIMIT_DEG[index]
        lower = float(row["lower_deg"])
        upper = float(row["upper_deg"])
        mismatch = abs(lower + expected) > 0.2 or abs(upper - expected) > 0.2
        lines.extend(
            (
                f"  - name: {row['name']}",
                f"    lower_deg: {lower:.6f}",
                f"    upper_deg: {upper:.6f}",
                f"    spec_limit_deg: {expected:.6f}",
                f"    max_speed_deg_s: {SPEC_SPEED_DEG_S[index]:.6f}",
                f"    limit_mismatch: {str(mismatch).lower()}",
            )
        )
        print(f"{row['name']:12} [{lower:9.3f}, {upper:9.3f}] deg  spec ±{expected:6.1f}  mismatch={mismatch}")
    lines.append("additional_revolute_joints:")
    lines.extend(f"  - {name}" for name in additional)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    urdf = args.urdf.resolve(strict=True)
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    structured_asset = out.parent / urdf.stem
    if structured_asset.exists():
        if not args.force:
            raise FileExistsError(
                f"{structured_asset} already exists; pass --force to replace generated import assets"
            )
        shutil.rmtree(structured_asset)
    if out.exists() and not args.force:
        raise FileExistsError(f"{out} already exists; pass --force to replace it")
    if out.exists():
        out.unlink()

    config = URDFImporterConfig(
        urdf_path=str(urdf),
        usd_path=str(out.parent),
        merge_fixed_joints=False,
        merge_mesh=False,
        allow_self_collision=True,
        robot_type="Manipulator",
        fix_base=True,
        joint_drive_type="force",
        joint_target_type="position",
        run_asset_transformer=True,
        run_multi_physics_conversion=True,
    )
    generated = Path(URDFImporter(config).import_urdf()).resolve()
    # The 6.0 importer emits a structured asset directory. Keep that structure
    # intact and make the requested path a stable, backend-selecting wrapper.
    wrapper = Usd.Stage.CreateNew(str(out))
    root = UsdGeom.Xform.Define(wrapper, "/RM75_6F").GetPrim()
    relative_asset = generated.relative_to(out.parent).as_posix()
    root.GetReferences().AddReference(f"./{relative_asset}")
    root.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("mujoco")
    wrapper.SetDefaultPrim(root)
    wrapper.GetRootLayer().Save()

    stage = Usd.Stage.Open(str(out))
    if stage is None:
        raise RuntimeError(f"Unable to open generated USD: {out}")
    rows, additional = _joint_metadata(stage)
    if len(rows) != 7:
        raise RuntimeError(f"Expected 7 arm joints named joint_1..joint_7, found {len(rows)}")
    _write_metadata(out.with_name("rm75_6f_meta.yaml"), rows, additional)
    print(f"Additional revolute joints: {additional}")
    print(f"USD: {out}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
