# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/import_urdf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_setup/asset_structure.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/open_usd.md

"""Inventory the read-only RM75 source assets without modifying them."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from pxr import Usd


ASSET_SUFFIXES = {".urdf", ".usd", ".usda", ".usdc", ".xml", ".mjcf", ".stl", ".obj", ".ply", ".dae", ".png", ".jpg"}
OLD_PLUG_PATTERN = re.compile(r"(?:^|[_-])(rj45|plug)(?:$|[_-])", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite_float(raw: str | None) -> bool:
    if raw is None:
        return False
    try:
        return math.isfinite(float(raw))
    except ValueError:
        return False


def mesh_path(link: ET.Element, mesh: ET.Element, urdf_path: Path) -> tuple[str, str | None]:
    raw = mesh.get("filename", "")
    if raw.startswith("file://"):
        candidate = Path(raw[7:])
    elif raw.startswith("package://"):
        return raw, None
    else:
        candidate = urdf_path.parent / raw
    return raw, str(candidate.resolve())


def inspect_urdf(path: Path) -> dict[str, Any]:
    root = ET.parse(path).getroot()
    links = list(root.findall("link"))
    joints = list(root.findall("joint"))
    link_records: list[dict[str, Any]] = []
    mesh_records: list[dict[str, Any]] = []
    finite_errors: list[str] = []

    for link in links:
        name = link.get("name", "")
        link_meshes: list[str] = []
        for mesh in link.findall("./visual/geometry/mesh") + link.findall("./collision/geometry/mesh"):
            raw, resolved = mesh_path(link, mesh, path)
            link_meshes.append(raw)
            exists = bool(resolved and Path(resolved).is_file())
            mesh_records.append({"link": name, "uri": raw, "resolved": resolved, "exists": exists})
        inertial = link.find("inertial")
        if inertial is not None:
            mass = inertial.find("mass")
            inertia = inertial.find("inertia")
            if mass is None or not finite_float(mass.get("value")):
                finite_errors.append(f"{name}: non-finite or missing mass")
            if inertia is None:
                finite_errors.append(f"{name}: missing inertia")
            else:
                for attr in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
                    if not finite_float(inertia.get(attr)):
                        finite_errors.append(f"{name}: non-finite inertia {attr}")
        link_records.append({"name": name, "meshes": link_meshes})

    joint_records: list[dict[str, Any]] = []
    for joint in joints:
        name = joint.get("name", "")
        joint_type = joint.get("type", "")
        parent = joint.find("parent")
        child = joint.find("child")
        limit = joint.find("limit")
        if joint_type in {"revolute", "continuous", "prismatic"}:
            required = ("effort", "velocity") if joint_type == "continuous" else ("lower", "upper", "effort", "velocity")
            if limit is None:
                finite_errors.append(f"{name}: missing joint limit")
            else:
                for attr in required:
                    if not finite_float(limit.get(attr)):
                        finite_errors.append(f"{name}: non-finite joint limit {attr}")
        joint_records.append(
            {
                "name": name,
                "type": joint_type,
                "parent": parent.get("link") if parent is not None else None,
                "child": child.get("link") if child is not None else None,
                "origin_xyz": (joint.find("origin").get("xyz", "0 0 0") if joint.find("origin") is not None else "0 0 0"),
                "origin_rpy": (joint.find("origin").get("rpy", "0 0 0") if joint.find("origin") is not None else "0 0 0"),
            }
        )

    plug_links = {
        record["name"]
        for record in link_records
        if record["name"].lower() == "rj45_plug"
        or any(OLD_PLUG_PATTERN.search(Path(mesh).stem) for mesh in record["meshes"])
    }
    plug_joints = [
        record
        for record in joint_records
        if record["child"] in plug_links
        or (record["type"] == "fixed" and OLD_PLUG_PATTERN.search(record["name"]))
    ]
    arm_joints = [record["name"] for record in joint_records if record["type"] in {"revolute", "continuous"}]
    gripper_candidates = [
        record["name"]
        for record in link_records
        if any(token in record["name"].lower() for token in ("gripper", "4c2", "eg2"))
    ]
    tool_candidates = [record["parent"] for record in plug_joints if record["parent"]]
    tool_candidates.extend(
        record["parent"]
        for record in joint_records
        if record["type"] == "fixed"
        and record["child"] in gripper_candidates
        and record["parent"]
    )

    return {
        "path": str(path),
        "robot_name": root.get("name"),
        "link_count": len(links),
        "joint_count": len(joints),
        "revolute_joint_count": len(arm_joints),
        "arm_joint_candidates": arm_joints,
        "gripper_body_candidates": sorted(set(gripper_candidates)),
        "tool_body_candidates": list(dict.fromkeys(tool_candidates)),
        "old_plug_link_candidates": sorted(plug_links),
        "old_plug_joint_candidates": plug_joints,
        "links": link_records,
        "joints": joint_records,
        "meshes": mesh_records,
        "unresolved_mesh_count": sum(not record["exists"] for record in mesh_records),
        "finite_errors": finite_errors,
    }


def inspect_usd(path: Path) -> dict[str, Any]:
    try:
        stage = Usd.Stage.Open(str(path), load=Usd.Stage.LoadNone)
        if stage is None:
            raise RuntimeError("Usd.Stage.Open returned None")
        prims = [str(prim.GetPath()) for prim in stage.Traverse()]
        suspicious = [prim for prim in prims if OLD_PLUG_PATTERN.search(Path(prim).name)]
        return {
            "path": str(path),
            "default_prim": str(stage.GetDefaultPrim().GetPath()) if stage.GetDefaultPrim() else None,
            "prim_count": len(prims),
            "old_plug_prim_candidates": suspicious,
            "open_error": None,
        }
    except Exception as exc:
        return {"path": str(path), "open_error": f"{type(exc).__name__}: {exc}"}


def build_inventory(asset_root: Path) -> dict[str, Any]:
    files = sorted(path for path in asset_root.rglob("*") if path.is_file())
    records = [
        {
            "relative_path": str(path.relative_to(asset_root)),
            "suffix": path.suffix.lower(),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in files
        if path.suffix.lower() in ASSET_SUFFIXES
    ]
    urdfs = [inspect_urdf(path) for path in files if path.suffix.lower() == ".urdf"]
    usds = [inspect_usd(path) for path in files if path.suffix.lower() in {".usd", ".usda", ".usdc"}]
    main_urdf = max(
        urdfs,
        key=lambda record: (record["revolute_joint_count"], record["link_count"], Path(record["path"]).stat().st_size),
        default=None,
    )
    if main_urdf is None:
        raise RuntimeError(f"No URDF found under {asset_root}")
    return {
        "asset_root": str(asset_root),
        "source_is_read_only": True,
        "file_count": len(records),
        "files": records,
        "urdf_assets": urdfs,
        "usd_assets": usds,
        "main_urdf": main_urdf["path"],
        "main_usd_candidates": [record["path"] for record in usds if not record.get("open_error")],
        "arm_joint_candidates": main_urdf["arm_joint_candidates"],
        "tool_body_candidates": main_urdf["tool_body_candidates"],
        "old_plug_removal_candidates": {
            "links": main_urdf["old_plug_link_candidates"],
            "joints": [record["name"] for record in main_urdf["old_plug_joint_candidates"]],
            "meshes": sorted(
                {
                    mesh["uri"]
                    for mesh in main_urdf["meshes"]
                    if mesh["link"] in main_urdf["old_plug_link_candidates"]
                }
            ),
        },
        "all_meshes_resolve": all(asset["unresolved_mesh_count"] == 0 for asset in urdfs),
        "all_inertial_and_limits_finite": all(not asset["finite_errors"] for asset in urdfs),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    asset_root = args.input.resolve()
    if not asset_root.is_dir():
        raise FileNotFoundError(asset_root)
    inventory = build_inventory(asset_root)
    if len(inventory["arm_joint_candidates"]) != 7:
        raise RuntimeError(f"Expected seven RM75 arm joints, got {inventory['arm_joint_candidates']}")
    if not inventory["all_meshes_resolve"]:
        raise RuntimeError("One or more URDF mesh paths do not resolve")
    if not inventory["all_inertial_and_limits_finite"]:
        raise RuntimeError("One or more URDF inertial or joint-limit values are non-finite")
    if not inventory["old_plug_removal_candidates"]["links"]:
        raise RuntimeError("Could not identify the old fixed RJ45 plug link")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(inventory, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Robot inventory PASS: {args.output}")


if __name__ == "__main__":
    main()

