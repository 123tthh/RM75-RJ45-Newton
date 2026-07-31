# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/import_urdf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_setup/asset_structure.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/open_usd.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/using-vbd-solver.md

"""Build runtime robot and RJ45 assets while leaving source assets untouched."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import newton.usd
import numpy as np
import yaml
from pxr import Gf, Usd, UsdGeom


PLUG_Y_OFFSET = -0.025
GRIPPER_ATTACHMENT_CLEARANCE_Z_M = 0.0
GRIPPER_STEP_ASSEMBLY_Q_RAD = 0.8264449509573455
REQUIRED_PRIMS = ("/World/Socket", "/World/Plug", "/World/Latch", "/World/CableCurve")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def binary_stl_vertices(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"STL is too short: {path}")
    triangle_count = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + triangle_count * 50:
        raise ValueError(f"Expected binary STL: {path}")
    vertices = np.empty((triangle_count * 3, 3), dtype=np.float64)
    for triangle_index in range(triangle_count):
        offset = 84 + triangle_index * 50 + 12
        vertices[triangle_index * 3 : triangle_index * 3 + 3] = np.asarray(
            struct.unpack_from("<9f", data, offset), dtype=np.float64
        ).reshape(3, 3)
    return vertices


def parse_vector(raw: str | None, default: tuple[float, ...]) -> list[float]:
    if not raw:
        return list(default)
    values = [float(value) for value in raw.split()]
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"Non-finite vector: {raw}")
    return values


def rpy_matrix(rpy: list[float]) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.asarray(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def origin_matrix(element: ET.Element | None) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    if element is None:
        return matrix
    matrix[:3, :3] = rpy_matrix(
        parse_vector(element.get("rpy"), (0.0, 0.0, 0.0))
    )
    matrix[:3, 3] = parse_vector(element.get("xyz"), (0.0, 0.0, 0.0))
    return matrix


def axis_angle_matrix(axis: list[float], angle: float) -> np.ndarray:
    normalized_axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(normalized_axis))
    if norm <= 0.0:
        raise ValueError("Joint axis has zero length")
    x, y, z = normalized_axis / norm
    c, s = math.cos(angle), math.sin(angle)
    one_minus_c = 1.0 - c
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.asarray(
        [
            [c + x * x * one_minus_c, x * y * one_minus_c - z * s, x * z * one_minus_c + y * s],
            [y * x * one_minus_c + z * s, c + y * y * one_minus_c, y * z * one_minus_c - x * s],
            [z * x * one_minus_c - y * s, z * y * one_minus_c + x * s, c + z * z * one_minus_c],
        ],
        dtype=np.float64,
    )
    return matrix


def matrix_to_xyz_rpy(matrix: np.ndarray) -> tuple[list[float], list[float]]:
    rotation = matrix[:3, :3]
    pitch = math.asin(float(np.clip(-rotation[2, 0], -1.0, 1.0)))
    roll = math.atan2(float(rotation[2, 1]), float(rotation[2, 2]))
    yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
    return matrix[:3, 3].tolist(), [roll, pitch, yaw]


def gripper_joint_command(joint: ET.Element, leader_command: float) -> float:
    if joint.get("name") == "4C2_Joint1":
        return leader_command
    mimic = joint.find("mimic")
    if mimic is None:
        return 0.0
    if mimic.get("joint") != "4C2_Joint1":
        raise ValueError(f"Unsupported mimic leader on {joint.get('name')}")
    return (
        float(mimic.get("multiplier", "1")) * leader_command
        + float(mimic.get("offset", "0"))
    )


def gripper_link_transforms(root: ET.Element, leader_command: float) -> dict[str, np.ndarray]:
    pending = list(root.findall("joint"))
    transforms = {"4C2_baselink": np.eye(4, dtype=np.float64)}
    while pending:
        progress = False
        for joint in pending[:]:
            parent = joint.find("parent")
            child = joint.find("child")
            if parent is None or child is None or parent.get("link") not in transforms:
                continue
            transform = transforms[parent.get("link")] @ origin_matrix(joint.find("origin"))
            if joint.get("type") in {"revolute", "continuous"}:
                axis = joint.find("axis")
                transform = transform @ axis_angle_matrix(
                    parse_vector(
                        axis.get("xyz") if axis is not None else None,
                        (1.0, 0.0, 0.0),
                    ),
                    gripper_joint_command(joint, leader_command),
                )
            elif joint.get("type") != "fixed":
                raise ValueError(f"Unsupported gripper joint type {joint.get('type')}")
            transforms[child.get("link")] = transform
            pending.remove(joint)
            progress = True
        if not progress:
            unresolved = [joint.get("name") for joint in pending]
            raise RuntimeError(f"Could not resolve gripper joint tree: {unresolved}")
    return transforms


def gripper_mesh_origin_transforms(root: ET.Element) -> dict[str, np.ndarray]:
    """Rebase STEP meshes exported in an open assembly into true moving-link frames."""
    zero_pose = gripper_link_transforms(root, 0.0)
    step_pose = gripper_link_transforms(root, GRIPPER_STEP_ASSEMBLY_Q_RAD)
    return {
        link_name: np.linalg.inv(step_pose[link_name]) @ zero_pose[link_name]
        for link_name in zero_pose
    }


def transformed_mesh_vertices(
    *,
    urdf_path: Path,
    link: ET.Element,
    transform: np.ndarray | None = None,
) -> np.ndarray:
    visual = link.find("visual")
    mesh = visual.find("./geometry/mesh") if visual is not None else None
    if visual is None or mesh is None:
        raise RuntimeError(f"Link {link.get('name')} must have one visual mesh")
    mesh_path = (urdf_path.parent / mesh.get("filename", "")).resolve()
    vertices = binary_stl_vertices(mesh_path)
    homogeneous = np.column_stack((vertices, np.ones(vertices.shape[0], dtype=np.float64)))
    link_transform = origin_matrix(visual.find("origin"))
    if transform is not None:
        link_transform = transform @ link_transform
    return (link_transform @ homogeneous.T).T[:, :3]


def rpy_to_xyzw(rpy: list[float]) -> list[float]:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def choose_main_urdf(robot_input: Path) -> Path:
    candidates: list[tuple[int, int, int, Path]] = []
    for path in robot_input.rglob("*.urdf"):
        root = ET.parse(path).getroot()
        revolute_count = sum(
            joint.get("type") in {"revolute", "continuous"} for joint in root.findall("joint")
        )
        candidates.append((revolute_count, len(root.findall("link")), path.stat().st_size, path))
    if not candidates:
        raise FileNotFoundError(f"No URDF found under {robot_input}")
    return max(candidates)[-1]


def old_plug_links(root: ET.Element) -> set[str]:
    result: set[str] = set()
    for link in root.findall("link"):
        name = link.get("name", "")
        meshes = link.findall("./visual/geometry/mesh") + link.findall("./collision/geometry/mesh")
        mesh_names = {Path(mesh.get("filename", "")).stem.lower() for mesh in meshes}
        if name.lower() == "rj45_plug" or any("rj45" in mesh or "plug" in mesh for mesh in mesh_names):
            result.add(name)
    return result


def joint_signature(joint: ET.Element) -> dict[str, Any]:
    origin = joint.find("origin")
    axis = joint.find("axis")
    limit = joint.find("limit")
    mimic = joint.find("mimic")
    parent = joint.find("parent")
    child = joint.find("child")
    return {
        "name": joint.get("name"),
        "type": joint.get("type"),
        "parent": parent.get("link") if parent is not None else None,
        "child": child.get("link") if child is not None else None,
        "origin_xyz": parse_vector(origin.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0)),
        "origin_rpy": parse_vector(origin.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0)),
        "axis": parse_vector(axis.get("xyz") if axis is not None else None, (1.0, 0.0, 0.0)),
        "limit_lower": float(limit.get("lower")) if limit is not None and limit.get("lower") else None,
        "limit_upper": float(limit.get("upper")) if limit is not None and limit.get("upper") else None,
        "mimic": {
            "joint": mimic.get("joint"),
            "multiplier": float(mimic.get("multiplier", "1")),
            "offset": float(mimic.get("offset", "0")),
        }
        if mimic is not None
        else None,
    }


def splice_movable_gripper(
    robot_root: ET.Element,
    *,
    source_urdf: Path,
    kinematics_urdf: Path,
    shape_urdf: Path,
) -> dict[str, Any]:
    """Replace the collapsed gripper body with the articulated EG2-4C2 model."""
    rigid_name = "4C2_rigid_body"
    rigid_link = next((link for link in robot_root.findall("link") if link.get("name") == rigid_name), None)
    if rigid_link is None:
        raise RuntimeError(f"Could not find collapsed gripper link {rigid_name!r}")
    attachment = next(
        (
            joint
            for joint in robot_root.findall("joint")
            if joint.find("child") is not None and joint.find("child").get("link") == rigid_name
        ),
        None,
    )
    if attachment is None or attachment.get("type") != "fixed":
        raise RuntimeError("Collapsed gripper must have exactly one fixed attachment joint")
    attachment_parent = attachment.find("parent")
    attachment_origin = attachment.find("origin")
    if attachment_parent is None:
        raise RuntimeError("Collapsed gripper attachment has no parent")

    kinematics_root = ET.parse(kinematics_urdf).getroot()
    shape_root = ET.parse(shape_urdf).getroot()
    expected_links = {"4C2_baselink", *(f"4C2_Link{index}" for index in range(1, 7))}
    kinematics_links = {link.get("name") for link in kinematics_root.findall("link")}
    shape_links = {link.get("name") for link in shape_root.findall("link")}
    if kinematics_links != expected_links or shape_links != expected_links:
        raise RuntimeError(
            f"EG2-4C2 link mismatch: kinematics={sorted(kinematics_links)}, shape={sorted(shape_links)}"
        )

    kinematics_joints = [joint_signature(joint) for joint in kinematics_root.findall("joint")]
    shape_joints = [joint_signature(joint) for joint in shape_root.findall("joint")]
    if kinematics_joints != shape_joints:
        raise RuntimeError("Kinematics and shape EG2-4C2 URDF joint definitions differ")
    if len(kinematics_joints) != 6:
        raise RuntimeError(f"Expected six EG2-4C2 joints, got {len(kinematics_joints)}")
    leader = next((record for record in kinematics_joints if record["name"] == "4C2_Joint1"), None)
    if leader is None or leader["mimic"] is not None:
        raise RuntimeError("4C2_Joint1 must be the independent gripper leader")
    if sum(record["mimic"] is not None for record in kinematics_joints) != 5:
        raise RuntimeError("Expected five mimic joints driven by 4C2_Joint1")

    mesh_origin_transforms = gripper_mesh_origin_transforms(kinematics_root)
    robot_root.remove(attachment)
    robot_root.remove(rigid_link)
    for link in shape_root.findall("link"):
        runtime_link = copy.deepcopy(link)
        link_name = runtime_link.get("name")
        mesh_origin_xyz, mesh_origin_rpy = matrix_to_xyz_rpy(
            mesh_origin_transforms[link_name]
        )
        mesh_origin_xyz_text = " ".join(f"{value:.12g}" for value in mesh_origin_xyz)
        mesh_origin_rpy_text = " ".join(f"{value:.12g}" for value in mesh_origin_rpy)
        for mesh in runtime_link.findall("./visual/geometry/mesh"):
            mesh.set("filename", f"gripper/meshes/{Path(mesh.get('filename', '')).name}")
        for visual in runtime_link.findall("visual"):
            origin = visual.find("origin")
            if origin is None:
                origin = ET.SubElement(visual, "origin")
            origin.set("xyz", mesh_origin_xyz_text)
            origin.set("rpy", mesh_origin_rpy_text)
        for mesh in runtime_link.findall("./collision/geometry/mesh"):
            collision_name = Path(mesh.get("filename", "")).name
            if not collision_name.endswith("_col.STL"):
                collision_name = f"{Path(collision_name).stem}_col.STL"
            mesh.set("filename", f"gripper/collision/{collision_name}")
        for collision in runtime_link.findall("collision"):
            origin = collision.find("origin")
            if origin is None:
                origin = ET.SubElement(collision, "origin")
            origin.set("xyz", mesh_origin_xyz_text)
            origin.set("rpy", mesh_origin_rpy_text)
        robot_root.append(runtime_link)
    runtime_joint_signatures: list[dict[str, Any]] = []
    for joint in kinematics_root.findall("joint"):
        runtime_joint = copy.deepcopy(joint)
        robot_root.append(runtime_joint)
        runtime_joint_signatures.append(joint_signature(runtime_joint))

    runtime_attachment = ET.Element("joint", {"name": attachment.get("name", "Arm_to_gripper"), "type": "fixed"})
    ET.SubElement(runtime_attachment, "parent", {"link": attachment_parent.get("link")})
    ET.SubElement(runtime_attachment, "child", {"link": "4C2_baselink"})
    source_origin_attributes = (
        dict(attachment_origin.attrib)
        if attachment_origin is not None
        else {"xyz": "0 0 0", "rpy": "0 0 0"}
    )
    origin_attributes = dict(source_origin_attributes)
    attachment_xyz = parse_vector(origin_attributes.get("xyz"), (0.0, 0.0, 0.0))
    parent_link = next(
        link for link in robot_root.findall("link") if link.get("name") == attachment_parent.get("link")
    )
    parent_top_z = float(
        transformed_mesh_vertices(urdf_path=source_urdf, link=parent_link)[:, 2].max()
    )
    base_link = shape_root.find("link[@name='4C2_baselink']")
    if base_link is None:
        raise RuntimeError("Shape URDF is missing 4C2_baselink")
    attachment_rotation = np.eye(4, dtype=np.float64)
    attachment_rotation[:3, :3] = rpy_matrix(
        parse_vector(origin_attributes.get("rpy"), (0.0, 0.0, 0.0))
    )
    base_bottom_z = float(
        transformed_mesh_vertices(
            urdf_path=shape_urdf,
            link=base_link,
            transform=attachment_rotation,
        )[:, 2].min()
    )
    attachment_surface_offset_z = (
        parent_top_z - base_bottom_z + GRIPPER_ATTACHMENT_CLEARANCE_Z_M
    )
    attachment_xyz[2] += attachment_surface_offset_z
    origin_attributes["xyz"] = " ".join(f"{value:.9g}" for value in attachment_xyz)
    ET.SubElement(runtime_attachment, "origin", origin_attributes)
    robot_root.append(runtime_attachment)

    return {
        "kinematics_urdf": str(kinematics_urdf),
        "kinematics_urdf_sha256": sha256_file(kinematics_urdf),
        "shape_urdf": str(shape_urdf),
        "shape_urdf_sha256": sha256_file(shape_urdf),
        "attachment_parent": attachment_parent.get("link"),
        "source_attachment_origin": source_origin_attributes,
        "attachment_origin": origin_attributes,
        "attachment_clearance_z_m": GRIPPER_ATTACHMENT_CLEARANCE_Z_M,
        "attachment_surface_offset_z_m": attachment_surface_offset_z,
        "parent_mount_surface_z_m": parent_top_z,
        "gripper_base_bottom_z_m": base_bottom_z,
        "flange_mesh_included": False,
        "flange_note": "No separate flange mesh was supplied; baselink is raised so its lower mounting plane is flush with Link7.",
        "leader_joint": "4C2_Joint1",
        "source_joint_signatures": kinematics_joints,
        "runtime_joint_signatures": runtime_joint_signatures,
        "command_convention": {"closed_rad": 0.0, "open_rad": 0.82},
        "step_assembly_pose_rad": GRIPPER_STEP_ASSEMBLY_Q_RAD,
        "mesh_origin_method": (
            "Full rigid transform inv(T_link(q_step)) @ T_link(q=0); "
            "q_step is calibrated from opposing-pad contact at q=0."
        ),
        "mesh_origin_transforms": {
            link_name: {
                "xyz_m": matrix_to_xyz_rpy(transform)[0],
                "rpy_rad": matrix_to_xyz_rpy(transform)[1],
            }
            for link_name, transform in mesh_origin_transforms.items()
        },
        "visual_mesh_root": str(shape_urdf.parent / "meshes"),
        "collision_mesh_root": str(shape_urdf.parent / "collision"),
    }


def build_robot_runtime(
    robot_input: Path,
    output: Path,
    *,
    gripper_kinematics: Path | None = None,
    gripper_shape: Path | None = None,
) -> dict[str, Any]:
    source_urdf = choose_main_urdf(robot_input)
    tree = ET.parse(source_urdf)
    root = tree.getroot()
    plug_links = old_plug_links(root)
    if not plug_links:
        raise RuntimeError("No old plug geometry link found in selected URDF")

    removed_joint_records: list[dict[str, Any]] = []
    for joint in list(root.findall("joint")):
        child = joint.find("child")
        child_name = child.get("link") if child is not None else None
        if child_name in plug_links:
            parent = joint.find("parent")
            origin = joint.find("origin")
            removed_joint_records.append(
                {
                    "name": joint.get("name"),
                    "type": joint.get("type"),
                    "parent": parent.get("link") if parent is not None else None,
                    "child": child_name,
                    "xyz": parse_vector(origin.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0)),
                    "rpy": parse_vector(origin.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0)),
                    "quat_xyzw": parse_vector(origin.get("quat_xyzw") if origin is not None else None, ())
                    if origin is not None and origin.get("quat_xyzw")
                    else None,
                }
            )
            root.remove(joint)
    if len(removed_joint_records) != 1 or removed_joint_records[0]["type"] != "fixed":
        raise RuntimeError(f"Expected one fixed old-plug joint, got {removed_joint_records}")

    for link in list(root.findall("link")):
        if link.get("name") in plug_links:
            root.remove(link)

    if (gripper_kinematics is None) != (gripper_shape is None):
        raise ValueError("--gripper-kinematics and --gripper-shape must be provided together")
    gripper_metadata = None
    if gripper_kinematics is not None and gripper_shape is not None:
        gripper_metadata = splice_movable_gripper(
            root,
            source_urdf=source_urdf,
            kinematics_urdf=gripper_kinematics,
            shape_urdf=gripper_shape,
        )
        removed_joint_records[0]["parent"] = "4C2_baselink"

    mount_name = "rj45_mount"
    if any(link.get("name") == mount_name for link in root.findall("link")):
        raise RuntimeError(f"Runtime URDF already has a {mount_name} link")
    mount_link = ET.Element("link", {"name": mount_name})
    root.append(mount_link)
    old_joint = removed_joint_records[0]
    mount_joint = ET.Element("joint", {"name": "gripper_to_rj45_mount", "type": "fixed"})
    ET.SubElement(mount_joint, "parent", {"link": old_joint["parent"]})
    ET.SubElement(mount_joint, "child", {"link": mount_name})
    ET.SubElement(
        mount_joint,
        "origin",
        {
            "xyz": " ".join(f"{value:.9g}" for value in old_joint["xyz"]),
            "rpy": " ".join(f"{value:.9g}" for value in old_joint["rpy"]),
        },
    )
    root.append(mount_joint)
    suffix = "_movable_gripper_no_plug" if gripper_metadata is not None else "_no_plug"
    root.set("name", f"{root.get('name', 'rm75')}{suffix}")

    output.mkdir(parents=True, exist_ok=True)
    runtime_urdf = output / "rm75_gripper_no_plug.urdf"
    ET.indent(tree, space="  ")
    tree.write(runtime_urdf, encoding="utf-8", xml_declaration=True)

    copied_meshes: list[str] = []
    for mesh in root.findall(".//mesh"):
        uri = mesh.get("filename", "")
        if uri.startswith(("package://", "file://")):
            raise RuntimeError(f"Runtime builder only supports relative mesh URIs, got {uri}")
        if uri.startswith("gripper/meshes/"):
            if gripper_metadata is None or gripper_shape is None:
                raise RuntimeError(f"Unexpected gripper visual mesh {uri}")
            source_mesh = (gripper_shape.parent / "meshes" / Path(uri).name).resolve()
        elif uri.startswith("gripper/collision/"):
            if gripper_metadata is None or gripper_shape is None:
                raise RuntimeError(f"Unexpected gripper collision mesh {uri}")
            source_mesh = (gripper_shape.parent / "collision" / Path(uri).name).resolve()
        else:
            source_mesh = (source_urdf.parent / uri).resolve()
        if not source_mesh.is_file():
            raise FileNotFoundError(source_mesh)
        destination = output / uri
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_mesh, destination)
        copied_meshes.append(str(destination.relative_to(output)))

    quat = old_joint["quat_xyzw"] or rpy_to_xyzw(old_joint["rpy"])
    metadata = {
        "source_urdf": str(source_urdf),
        "source_urdf_sha256": sha256_file(source_urdf),
        "runtime_urdf": str(runtime_urdf),
        "runtime_urdf_sha256": sha256_file(runtime_urdf),
        "runtime_format": "URDF for Newton ModelBuilder.add_urdf",
        "old_plug_links_removed": sorted(plug_links),
        "old_plug_joints_removed": removed_joint_records,
        "old_plug_geometry_count": 0,
        "tool_body": old_joint["parent"],
        "mount_link": mount_name,
        "plug_mount_T_tool_xyzw": [*old_joint["xyz"], *quat],
        "copied_meshes": sorted(set(copied_meshes)),
        "movable_gripper": gripper_metadata,
    }
    (output / "metadata.yaml").write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")
    return metadata


def prim_transform(prim: Usd.Prim) -> list[float]:
    return [float(value) for value in newton.usd.get_transform(prim, local=False)]


def world_curve_points(stage: Usd.Stage, prim: Usd.Prim) -> list[list[float]]:
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    points = UsdGeom.BasisCurves(prim).GetPointsAttr().Get()
    return [
        list(matrix.Transform(Gf.Vec3d(float(point[0]), float(point[1]), float(point[2]))))
        for point in points
    ]


def export_obj(prim: Usd.Prim, output: Path) -> dict[str, int]:
    mesh = newton.usd.get_mesh(prim, load_normals=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    indices = np.asarray(mesh.indices, dtype=np.int64).reshape(-1, 3)
    lines = [*(f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in vertices)]
    lines.extend(f"f {a + 1} {b + 1} {c + 1}" for a, b, c in indices)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"vertex_count": int(vertices.shape[0]), "triangle_count": int(indices.shape[0])}


def build_rj45_runtime(rj45_input: Path, output: Path, plug_mount: list[float]) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    runtime_usd = output / "rj45_plug.usd"
    shutil.copy2(rj45_input, runtime_usd)
    stage = Usd.Stage.Open(str(runtime_usd))
    if stage is None:
        raise RuntimeError(f"Could not open {runtime_usd}")
    for path in REQUIRED_PRIMS:
        if not stage.GetPrimAtPath(path).IsValid():
            raise RuntimeError(f"Missing required RJ45 prim {path}")

    mesh_exports = {
        name: export_obj(stage.GetPrimAtPath(f"/World/{name.capitalize()}"), output / f"{name}.obj")
        for name in ("socket", "plug", "latch")
    }
    curve_prim = stage.GetPrimAtPath("/World/CableCurve")
    centerline = world_curve_points(stage, curve_prim)
    cable_curve = {
        "source_prim": "/World/CableCurve",
        "point_count": len(centerline),
        "points_world_m": centerline,
        "example_plug_y_offset_m": PLUG_Y_OFFSET,
    }
    (output / "cable_curve.json").write_text(json.dumps(cable_curve, indent=2), encoding="utf-8")

    plug_tf = prim_transform(stage.GetPrimAtPath("/World/Plug"))
    first = centerline[0]
    cable_root_T_plug = [
        first[0] - plug_tf[0],
        first[1] - plug_tf[1],
        first[2] - plug_tf[2],
        0.0,
        0.0,
        0.0,
        1.0,
    ]
    metadata = {
        "source_usd": str(rj45_input),
        "source_sha256": sha256_file(rj45_input),
        "runtime_usd": str(runtime_usd),
        "runtime_sha256": sha256_file(runtime_usd),
        "required_prims": list(REQUIRED_PRIMS),
        "canonical_transforms_xyzw": {
            path: prim_transform(stage.GetPrimAtPath(path)) for path in REQUIRED_PRIMS
        },
        "mesh_exports": mesh_exports,
        "cable_curve_point_count": len(centerline),
        "axis_convention": {
            "description": "Socket outward/preinsert axis is -Y; commanded insertion travel is +Y.",
            "plug_tip_axis_local": [0.0, -1.0, 0.0],
            "socket_insertion_axis_local": [0.0, -1.0, 0.0],
            "canonical_insertion_axis_world": [0.0, -1.0, 0.0],
            "insertion_travel_axis_world": [0.0, 1.0, 0.0],
        },
        "plug_mount_T_tool_xyzw": plug_mount,
        "cable_root_T_plug_xyzw": cable_root_T_plug,
        "latch_axis_plug": [-1.0, 0.0, 0.0],
    }
    (output / "metadata.yaml").write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-input", type=Path, required=True)
    parser.add_argument("--rj45-input", type=Path, required=True)
    parser.add_argument("--gripper-kinematics", type=Path)
    parser.add_argument("--gripper-shape", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    robot_metadata = build_robot_runtime(
        args.robot_input.resolve(),
        output / "robot",
        gripper_kinematics=args.gripper_kinematics.resolve() if args.gripper_kinematics else None,
        gripper_shape=args.gripper_shape.resolve() if args.gripper_shape else None,
    )
    rj45_metadata = build_rj45_runtime(
        args.rj45_input.resolve(),
        output / "rj45",
        robot_metadata["plug_mount_T_tool_xyzw"],
    )
    frame_manifest = {
        "plug_tip_axis_local": rj45_metadata["axis_convention"]["plug_tip_axis_local"],
        "socket_insertion_axis_local": rj45_metadata["axis_convention"]["socket_insertion_axis_local"],
        "canonical_insertion_axis_world": rj45_metadata["axis_convention"]["canonical_insertion_axis_world"],
        "insertion_travel_axis_world": rj45_metadata["axis_convention"]["insertion_travel_axis_world"],
        "plug_mount_T_tool": rj45_metadata["plug_mount_T_tool_xyzw"],
        "cable_root_T_plug": rj45_metadata["cable_root_T_plug_xyzw"],
        "latch_axis_plug": rj45_metadata["latch_axis_plug"],
        "measurement_evidence": {
            "plug_bbox_tail_side": "-Y",
            "cable_curve_root_side": "-Y",
            "upstream_example_plug_offset_world_y_m": PLUG_Y_OFFSET,
            "axis_sign_convention": "outward/preinsert axis; insertion travel is its negative",
        },
    }
    manifest_path = output.parent / "source_manifest" / "frame_manifest.yaml"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(yaml.safe_dump(frame_manifest, sort_keys=False), encoding="utf-8")
    print(f"Runtime asset build PASS: {output}")


if __name__ == "__main__":
    main()
