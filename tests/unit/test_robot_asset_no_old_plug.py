# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/import_urdf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_setup/asset_structure.md

"""Verify that the runtime URDF removes the old plug and uses the articulated EG2-4C2."""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
RUNTIME_URDF = ROOT / "assets/runtime/robot/rm75_gripper_no_plug.urdf"
SOURCE_URDF = Path(
    "/home/gtk/RM75_training_robot_asset/RM75_FIXED_GRIPPER/"
    "EG2_4C2_rigid_RM75_6F_EG2_4C2_rj45_plug_rj45_plug.urdf"
)


def test_source_asset_is_unchanged_and_still_contains_old_plug() -> None:
    source_root = ET.parse(SOURCE_URDF).getroot()
    assert any(link.get("name") == "rj45_plug" for link in source_root.findall("link"))
    assert any(Path(mesh.get("filename", "")).name == "rj45_plug.obj" for mesh in source_root.findall(".//mesh"))


def test_source_hashes_match_read_only_inventory_snapshot() -> None:
    inventory = json.loads(
        (ROOT / "assets/source_manifest/robot_asset_inventory.json").read_text(encoding="utf-8")
    )
    asset_root = Path(inventory["asset_root"])
    for record in inventory["files"]:
        path = asset_root / record["relative_path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]


def test_runtime_robot_has_mount_but_no_old_plug_geometry_or_joint() -> None:
    root = ET.parse(RUNTIME_URDF).getroot()
    links = {link.get("name") for link in root.findall("link")}
    assert "rj45_plug" not in links
    assert "rj45_mount" in links
    assert "4C2_rigid_body" not in links
    assert {"4C2_baselink", *(f"4C2_Link{index}" for index in range(1, 7))} <= links
    assert not any(Path(mesh.get("filename", "")).name == "rj45_plug.obj" for mesh in root.findall(".//mesh"))
    assert not any(
        joint.find("child") is not None and joint.find("child").get("link") == "rj45_plug"
        for joint in root.findall("joint")
    )
    mount_joints = [
        joint
        for joint in root.findall("joint")
        if joint.find("child") is not None and joint.find("child").get("link") == "rj45_mount"
    ]
    assert len(mount_joints) == 1
    assert mount_joints[0].get("type") == "fixed"
    assert mount_joints[0].find("parent").get("link") == "4C2_baselink"
    arm_attachment = next(joint for joint in root.findall("joint") if joint.get("name") == "Arm_to_gripper")
    attachment_xyz = [
        float(value) for value in arm_attachment.find("origin").get("xyz").split()
    ]
    assert attachment_xyz[:2] == [0.0, 0.0]
    assert 0.015 < attachment_xyz[2] < 0.016


def test_runtime_gripper_has_one_leader_five_mimics_and_collision_meshes() -> None:
    root = ET.parse(RUNTIME_URDF).getroot()
    gripper_joints = {
        joint.get("name"): joint
        for joint in root.findall("joint")
        if joint.get("name", "").startswith("4C2_Joint")
    }
    assert set(gripper_joints) == {f"4C2_Joint{index}" for index in range(1, 7)}
    assert gripper_joints["4C2_Joint1"].find("mimic") is None
    for name, joint in gripper_joints.items():
        if name == "4C2_Joint1":
            continue
        mimic = joint.find("mimic")
        assert mimic is not None
        assert mimic.get("joint") == "4C2_Joint1"
    assert {
        name: joint.find("axis").get("xyz") for name, joint in gripper_joints.items()
    } == {
        "4C2_Joint1": "0 -1 0",
        "4C2_Joint2": "0 -1 0",
        "4C2_Joint3": "0 -1 0",
        "4C2_Joint4": "0 -1 0",
        "4C2_Joint5": "0 1 0",
        "4C2_Joint6": "0 -1 0",
    }

    collision_meshes = [
        mesh.get("filename", "") for mesh in root.findall("./link/collision/geometry/mesh")
    ]
    gripper_collision_meshes = [
        uri for uri in collision_meshes if uri.startswith("gripper/collision/")
    ]
    assert len(gripper_collision_meshes) == 7
    for uri in gripper_collision_meshes:
        assert (RUNTIME_URDF.parent / uri).is_file()


def test_runtime_metadata_records_zero_old_geometry() -> None:
    metadata = yaml.safe_load((ROOT / "assets/runtime/robot/metadata.yaml").read_text(encoding="utf-8"))
    assert metadata["old_plug_geometry_count"] == 0
    assert metadata["mount_link"] == "rj45_mount"
    assert len(metadata["plug_mount_T_tool_xyzw"]) == 7
    assert metadata["movable_gripper"]["leader_joint"] == "4C2_Joint1"
    assert metadata["movable_gripper"]["command_convention"] == {
        "closed_rad": 0.0,
        "open_rad": 0.82,
    }
    assert metadata["movable_gripper"]["attachment_clearance_z_m"] == 0.0
    assert math.isclose(
        metadata["movable_gripper"]["attachment_surface_offset_z_m"],
        -metadata["movable_gripper"]["gripper_base_bottom_z_m"],
        abs_tol=1.0e-7,
    )
    assert metadata["movable_gripper"]["flange_mesh_included"] is False
    assert math.isclose(
        metadata["movable_gripper"]["step_assembly_pose_rad"],
        0.8264449509573455,
        abs_tol=1.0e-12,
    )
    assert set(metadata["movable_gripper"]["mesh_origin_transforms"]) == {
        "4C2_baselink",
        *(f"4C2_Link{index}" for index in range(1, 7)),
    }
    assert len(metadata["movable_gripper"]["source_joint_signatures"]) == 6
    assert len(metadata["movable_gripper"]["runtime_joint_signatures"]) == 6
