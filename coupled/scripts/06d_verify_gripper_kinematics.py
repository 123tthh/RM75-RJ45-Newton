# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/import_urdf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_setup/asset_structure.md

"""Verify from URDF forward kinematics that EG2-4C2 closes to pad contact."""

from __future__ import annotations

import argparse
import json
import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


JAW_LINKS = ("4C2_Link5", "4C2_Link6")
LEADER_JOINT = "4C2_Joint1"
OPEN_COMMAND_RAD = 0.82
CLOSED_COMMAND_RAD = 0.0
STEP_ASSEMBLY_COMMAND_RAD = 0.8264449509573455
CLOSED_CONTACT_TOLERANCE_M = 0.00025
ASSEMBLY_TRANSFORM_TOLERANCE = 1.0e-9


def parse_vector(raw: str | None, default: tuple[float, float, float]) -> np.ndarray:
    return np.asarray([float(value) for value in raw.split()] if raw else default, dtype=np.float64)


def rpy_matrix(rpy: np.ndarray) -> np.ndarray:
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
    matrix[:3, :3] = rpy_matrix(parse_vector(element.get("rpy"), (0.0, 0.0, 0.0)))
    matrix[:3, 3] = parse_vector(element.get("xyz"), (0.0, 0.0, 0.0))
    return matrix


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    norm = float(np.linalg.norm(axis))
    if norm <= 0.0:
        raise ValueError("Joint axis has zero length")
    x, y, z = axis / norm
    c, s = math.cos(angle), math.sin(angle)
    one_minus_c = 1.0 - c
    rotation = np.asarray(
        [
            [c + x * x * one_minus_c, x * y * one_minus_c - z * s, x * z * one_minus_c + y * s],
            [y * x * one_minus_c + z * s, c + y * y * one_minus_c, y * z * one_minus_c - x * s],
            [z * x * one_minus_c - y * s, z * y * one_minus_c + x * s, c + z * z * one_minus_c],
        ],
        dtype=np.float64,
    )
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    return matrix


def read_stl_vertices(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"STL is too short: {path}")
    triangle_count = struct.unpack_from("<I", data, 80)[0]
    expected_size = 84 + triangle_count * 50
    if expected_size != len(data):
        raise ValueError(f"Only binary STL is supported by this verifier: {path}")
    vertices = np.empty((triangle_count * 3, 3), dtype=np.float64)
    for triangle_index in range(triangle_count):
        offset = 84 + triangle_index * 50 + 12
        vertices[triangle_index * 3 : triangle_index * 3 + 3] = np.asarray(
            struct.unpack_from("<9f", data, offset), dtype=np.float64
        ).reshape(3, 3)
    return vertices


def joint_command(joint: ET.Element, leader_command: float) -> float:
    if joint.get("name") == LEADER_JOINT:
        return leader_command
    mimic = joint.find("mimic")
    if mimic is None:
        return 0.0
    if mimic.get("joint") != LEADER_JOINT:
        raise ValueError(f"Unsupported mimic leader on {joint.get('name')}")
    return (
        float(mimic.get("multiplier", "1")) * leader_command
        + float(mimic.get("offset", "0"))
    )


def link_transforms(root: ET.Element, leader_command: float) -> dict[str, np.ndarray]:
    pending = [
        joint for joint in root.findall("joint") if joint.get("name", "").startswith("4C2_Joint")
    ]
    transforms = {"4C2_baselink": np.eye(4, dtype=np.float64)}
    while pending:
        progress = False
        for joint in pending[:]:
            parent = joint.find("parent").get("link")
            child = joint.find("child").get("link")
            if parent not in transforms:
                continue
            transform = transforms[parent] @ origin_matrix(joint.find("origin"))
            if joint.get("type") in {"revolute", "continuous"}:
                axis = parse_vector(joint.find("axis").get("xyz"), (1.0, 0.0, 0.0))
                transform = transform @ axis_angle_matrix(axis, joint_command(joint, leader_command))
            elif joint.get("type") != "fixed":
                raise ValueError(f"Unsupported joint type {joint.get('type')}")
            transforms[child] = transform
            pending.remove(joint)
            progress = True
        if not progress:
            unresolved = [joint.get("name") for joint in pending]
            raise RuntimeError(f"Could not resolve joint tree: {unresolved}")
    return transforms


def jaw_vertices(root: ET.Element, urdf_path: Path, command: float) -> dict[str, np.ndarray]:
    transforms = link_transforms(root, command)
    result: dict[str, np.ndarray] = {}
    for link_name in JAW_LINKS:
        link = root.find(f"link[@name='{link_name}']")
        if link is None:
            raise RuntimeError(f"Missing jaw link {link_name}")
        visual = link.find("visual")
        mesh = visual.find("./geometry/mesh") if visual is not None else None
        if mesh is None:
            raise RuntimeError(f"Jaw link {link_name} has no visual mesh")
        mesh_path = (urdf_path.parent / mesh.get("filename")).resolve()
        vertices = read_stl_vertices(mesh_path)
        homogeneous = np.column_stack((vertices, np.ones(vertices.shape[0], dtype=np.float64)))
        transform = transforms[link_name] @ origin_matrix(visual.find("origin"))
        result[link_name] = (transform @ homogeneous.T).T[:, :3]
    return result


def jaw_metrics(vertices: dict[str, np.ndarray], lateral_axis: np.ndarray) -> dict[str, float]:
    centers = {name: points.mean(axis=0) for name, points in vertices.items()}
    projected_centers = {name: float(center @ lateral_axis) for name, center in centers.items()}
    low_name, high_name = sorted(JAW_LINKS, key=projected_centers.get)
    low_projection = vertices[low_name] @ lateral_axis
    high_projection = vertices[high_name] @ lateral_axis
    return {
        "center_distance_m": abs(projected_centers[high_name] - projected_centers[low_name]),
        "inner_surface_gap_m": float(high_projection.min() - low_projection.max()),
    }


def step_assembly_transform_error(root: ET.Element) -> float:
    """Check that rebased meshes reconstruct the original hole-aligned STEP assembly."""
    zero_transforms = link_transforms(root, CLOSED_COMMAND_RAD)
    step_transforms = link_transforms(root, STEP_ASSEMBLY_COMMAND_RAD)
    errors: list[float] = []
    for link_name, zero_transform in zero_transforms.items():
        link = root.find(f"link[@name='{link_name}']")
        visual = link.find("visual") if link is not None else None
        if visual is None:
            raise RuntimeError(f"Missing visual for {link_name}")
        reconstructed = step_transforms[link_name] @ origin_matrix(visual.find("origin"))
        errors.append(float(np.max(np.abs(reconstructed - zero_transform))))
    return max(errors)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--urdf",
        type=Path,
        default=Path("assets/runtime/robot/rm75_gripper_no_plug.urdf"),
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    urdf_path = args.urdf.resolve()
    root = ET.parse(urdf_path).getroot()
    open_vertices = jaw_vertices(root, urdf_path, OPEN_COMMAND_RAD)
    closed_vertices = jaw_vertices(root, urdf_path, CLOSED_COMMAND_RAD)
    open_centers = [open_vertices[name].mean(axis=0) for name in JAW_LINKS]
    lateral_axis = open_centers[1] - open_centers[0]
    lateral_axis /= np.linalg.norm(lateral_axis)
    open_metrics = jaw_metrics(open_vertices, lateral_axis)
    closed_metrics = jaw_metrics(closed_vertices, lateral_axis)
    distance_reduction = open_metrics["center_distance_m"] - closed_metrics["center_distance_m"]
    closed_gap = closed_metrics["inner_surface_gap_m"]
    assembly_error = step_assembly_transform_error(root)
    report = {
        "urdf": str(urdf_path),
        "leader_joint": LEADER_JOINT,
        "open_command_rad": OPEN_COMMAND_RAD,
        "closed_command_rad": CLOSED_COMMAND_RAD,
        "open": open_metrics,
        "closed": closed_metrics,
        "center_distance_reduction_m": distance_reduction,
        "closed_contact_tolerance_m": CLOSED_CONTACT_TOLERANCE_M,
        "step_assembly_command_rad": STEP_ASSEMBLY_COMMAND_RAD,
        "step_assembly_max_transform_error": assembly_error,
        "assembly_transform_tolerance": ASSEMBLY_TRANSFORM_TOLERANCE,
        "passed": bool(
            distance_reduction > 0.001
            and abs(closed_gap) <= CLOSED_CONTACT_TOLERANCE_M
            and assembly_error <= ASSEMBLY_TRANSFORM_TOLERANCE
        ),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError("EG2-4C2 does not close opposing pads to contact")


if __name__ == "__main__":
    main()
