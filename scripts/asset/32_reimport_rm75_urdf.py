#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/import_urdf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/ext_isaacsim_asset_importer_urdf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_usd.md
"""Re-import the fixed-plug RM75 URDF and verify its MuJoCo physics layer."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSET_ROOT = PROJECT_ROOT / "assets" / "RM75_FIXED_GRIPPER"
STEM = "EG2_4C2_rigid_RM75_6F_EG2_4C2_rj45_plug_rj45_plug"
DEFAULT_URDF = ASSET_ROOT / f"{STEM}.urdf"
RUNTIME_ASSET_DIR = ASSET_ROOT / f"{STEM}_3"
RUNTIME_SCENE = PROJECT_ROOT / "assets" / "scenes" / "RM75_fixed_gripper.usd"
BACKUP_ROOT = PROJECT_ROOT / "assets" / "archive" / "rm75_import_history" / "_backup_pre_mjcf"
EXPECTED_LIMITS = (60.0, 60.0, 30.0, 30.0, 10.0, 10.0, 10.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "logs" / "stage_1_0_reimport_verification.json",
    )
    parser.add_argument("--gui", action="store_true", help="Show the Isaac Sim viewport during import.")
    parser.add_argument(
        "--inspect-stage",
        type=Path,
        nargs="+",
        help="Only inspect one or more USD/USDZ stages; do not import or modify them.",
    )
    parser.add_argument(
        "--install-source",
        type=Path,
        help="Install a verified manual USD as the source of the stable assets/scenes wrapper.",
    )
    parser.add_argument(
        "--replace-runtime-asset",
        action="store_true",
        help="Replace the structured USD directory referenced by assets/scenes/RM75_fixed_gripper.usd.",
    )
    return parser.parse_args()


ARGS = parse_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": not ARGS.gui})

from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402


def _set_mujoco_variant(stage: Usd.Stage, *, persist: bool) -> tuple[str, str]:
    root = stage.GetDefaultPrim()
    if not root:
        raise RuntimeError("USD has no default prim")
    variants = root.GetVariantSets().GetVariantSet("Physics")
    names = variants.GetVariantNames()
    if "mujoco" not in names:
        raise RuntimeError(f"Physics variant has no 'mujoco' selection: {names}")
    authored_selection = variants.GetVariantSelection()
    if not persist:
        stage.SetEditTarget(stage.GetSessionLayer())
    if not variants.SetVariantSelection("mujoco"):
        raise RuntimeError("Failed to select the Physics=mujoco variant")
    if persist:
        stage.GetRootLayer().Save()
    return root.GetPath().pathString, authored_selection


def _inspect_mjc_actuators(stage_path: Path, *, persist_mujoco: bool = False) -> dict[str, object]:
    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise RuntimeError(f"Unable to open USD stage: {stage_path}")
    root_path, authored_selection = _set_mujoco_variant(stage, persist=persist_mujoco)
    rows = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != "MjcActuator":
            continue
        target = prim.GetRelationship("mjc:target").GetTargets()
        rows.append(
            {
                "path": prim.GetPath().pathString,
                "target": [item.pathString for item in target],
                "force_min": prim.GetAttribute("mjc:forceRange:min").Get(),
                "force_max": prim.GetAttribute("mjc:forceRange:max").Get(),
                "jnt_id_authored": prim.GetAttribute("mjc:jntId").Get(),
            }
        )
    rows.sort(key=lambda row: row["path"])
    return {
        "stage": str(stage_path),
        "root": root_path,
        "authored_physics_selection": authored_selection,
        "inspected_physics_selection": "mujoco",
        "actuators": rows,
    }


def _validate_actuators(result: dict[str, object]) -> None:
    rows = result["actuators"]
    if len(rows) != 7:
        raise RuntimeError(f"Expected 7 MjcActuator prims, found {len(rows)}")
    for index, (row, limit) in enumerate(zip(rows, EXPECTED_LIMITS, strict=True), start=1):
        targets = row["target"]
        if len(targets) != 1 or not targets[0].endswith(f"_joint_{index}"):
            raise RuntimeError(f"Actuator {index} has invalid target: {targets}")
        if float(row["force_min"]) != -limit or float(row["force_max"]) != limit:
            raise RuntimeError(
                f"Actuator {index} force range is {row['force_min']}..{row['force_max']}, expected {-limit}..{limit}"
            )


def _require_backups() -> None:
    required = (
        BACKUP_ROOT / DEFAULT_URDF.name,
        BACKUP_ROOT / RUNTIME_ASSET_DIR.name,
        BACKUP_ROOT / RUNTIME_SCENE.name,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"Mandatory pre-import backups are missing: {missing}")


def main() -> None:
    if ARGS.inspect_stage:
        payload = {
            "inspection_only": True,
            "stages": [_inspect_mjc_actuators(path.resolve(strict=True)) for path in ARGS.inspect_stage],
        }
        output = ARGS.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        print(f"wrote: {output}")
        return

    if ARGS.install_source:
        _require_backups()
        source = ARGS.install_source.resolve(strict=True)
        source_result = _inspect_mjc_actuators(source)
        _validate_actuators(source_result)

        temporary_wrapper = RUNTIME_SCENE.with_name(f".{RUNTIME_SCENE.stem}.installing.usd")
        if temporary_wrapper.exists():
            temporary_wrapper.unlink()
        stage = Usd.Stage.CreateNew(str(temporary_wrapper))
        root = UsdGeom.Xform.Define(stage, f"/{STEM}").GetPrim()
        relative_source = os.path.relpath(source, RUNTIME_SCENE.parent)
        root.GetReferences().AddReference(relative_source)
        stage.SetDefaultPrim(root)
        _set_mujoco_variant(stage, persist=True)

        installed_result = _inspect_mjc_actuators(temporary_wrapper)
        _validate_actuators(installed_result)
        temporary_wrapper.replace(RUNTIME_SCENE)
        runtime_result = _inspect_mjc_actuators(RUNTIME_SCENE)
        _validate_actuators(runtime_result)

        payload = {
            "install_source": str(source),
            "runtime_scene": str(RUNTIME_SCENE),
            "source": source_result,
            "runtime": runtime_result,
        }
        output = ARGS.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        print(f"wrote: {output}")
        return

    urdf = ARGS.urdf.resolve(strict=True)
    _require_backups()
    temporary_root = ASSET_ROOT / ".reimport_rm75_tmp"
    if temporary_root.exists():
        shutil.rmtree(temporary_root)
    temporary_root.mkdir(parents=True)

    try:
        config = URDFImporterConfig(
            urdf_path=str(urdf),
            usd_path=str(temporary_root),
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
        generated_wrapper = Path(URDFImporter(config).import_urdf()).resolve()
        generated = _inspect_mjc_actuators(generated_wrapper, persist_mujoco=True)
        _validate_actuators(generated)

        payload: dict[str, object] = {
            "urdf": str(urdf),
            "import_options": {
                "merge_fixed_joints": False,
                "merge_mesh": False,
                "allow_self_collision": True,
                "robot_type": "Manipulator",
                "fix_base": True,
                "joint_drive_type": "force",
                "joint_target_type": "position",
                "run_asset_transformer": True,
                "run_multi_physics_conversion": True,
            },
            "generated": generated,
            "runtime_replaced": False,
        }

        if ARGS.replace_runtime_asset:
            generated_dir = generated_wrapper.parent
            if RUNTIME_ASSET_DIR.exists():
                shutil.rmtree(RUNTIME_ASSET_DIR)
            shutil.move(str(generated_dir), str(RUNTIME_ASSET_DIR))
            runtime_wrapper = RUNTIME_ASSET_DIR / generated_wrapper.name

            scene_stage = Usd.Stage.Open(str(RUNTIME_SCENE))
            if scene_stage is None:
                raise RuntimeError(f"Unable to open runtime scene wrapper: {RUNTIME_SCENE}")
            _set_mujoco_variant(scene_stage, persist=True)

            runtime = _inspect_mjc_actuators(RUNTIME_SCENE, persist_mujoco=True)
            _validate_actuators(runtime)
            payload["runtime_replaced"] = True
            payload["runtime_wrapper"] = str(runtime_wrapper)
            payload["runtime_scene"] = runtime

        output = ARGS.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        print(f"wrote: {output}")
    finally:
        if temporary_root.exists():
            shutil.rmtree(temporary_root)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
