#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/open_usd.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab/isaaclab.assets.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Dump authoritative runtime base/link transforms and their USD counterparts."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--output", type=Path, default=Path("logs/runtime_link_transforms.json"))
parser.add_argument("--report", type=Path, default=Path("logs/runtime_link_transforms.md"))
parser.add_argument("--gui", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

if args.gui:
    os.environ["HEADLESS"] = "0"
    os.environ["LIVESTREAM"] = "0"
    args.visualizer = ["kit"]
    args.visualizer_explicit = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

import rj45_newton.tasks.rj45_insert  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


ROBOT_PATH = "/World/envs/env_0/Robot"


def _matrix_from_pos_quat_xyzw(pos: torch.Tensor, quat_xyzw: torch.Tensor) -> torch.Tensor:
    quat = quat_xyzw / torch.clamp(torch.linalg.norm(quat_xyzw), min=1.0e-12)
    x, y, z, w = quat.unbind()
    matrix = torch.eye(4, device=pos.device, dtype=pos.dtype)
    matrix[:3, :3] = torch.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        )
    ).reshape(3, 3)
    matrix[:3, 3] = pos
    return matrix


def _matrix_list(matrix: torch.Tensor) -> list[list[float]]:
    return [[float(value) for value in row] for row in matrix.detach().cpu().tolist()]


def _gf_matrix_list(matrix) -> list[list[float]]:
    return [[float(matrix[row][column]) for column in range(4)] for row in range(4)]


def _rotation_error_deg(lhs: torch.Tensor, rhs: torch.Tensor) -> float:
    relative = lhs[:3, :3].transpose(0, 1) @ rhs[:3, :3]
    cosine = torch.clamp((torch.trace(relative) - 1.0) * 0.5, -1.0, 1.0)
    return float(torch.rad2deg(torch.acos(cosine)).detach().cpu())


def _resolve_chain_body_ids(body_names: list[str]) -> list[int]:
    link_ids = []
    for link_index in range(1, 8):
        matches = [index for index, name in enumerate(body_names) if name.endswith(f"_link_{link_index}")]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one runtime body for link_{link_index}, got {matches}: {body_names}")
        link_ids.append(matches[0])
    base_candidates = [index for index in range(link_ids[0])]
    if len(base_candidates) != 1:
        raise RuntimeError(f"Expected one base body before link_1, got {base_candidates}: {body_names}")
    return [base_candidates[0], *link_ids]


def _find_rigid_prim_paths(stage, robot_prim, body_names: list[str]) -> dict[str, str | None]:
    paths_by_name: dict[str, list[str]] = {}
    for prim in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            paths_by_name.setdefault(prim.GetName(), []).append(str(prim.GetPath()))
    result: dict[str, str | None] = {}
    for name in body_names:
        paths = paths_by_name.get(name, [])
        result[name] = paths[0] if len(paths) == 1 else None
    return result


def _resolve_unique_body_id(body_names: list[str], label: str, predicate) -> int:
    matches = [index for index, name in enumerate(body_names) if predicate(name)]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one runtime body for {label}, got {matches}: {body_names}")
    return matches[0]


def _gf_vec3_list(value) -> list[float] | None:
    if value is None:
        return None
    return [float(value[index]) for index in range(3)]


def _gf_quat_wxyz_list(value) -> list[float] | None:
    if value is None:
        return None
    imaginary = value.GetImaginary()
    return [float(value.GetReal()), *[float(imaginary[index]) for index in range(3)]]


def _dump_fixed_joints(robot_prim) -> list[dict]:
    rows = []
    for prim in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdPhysics.FixedJoint):
            continue
        rows.append(
            {
                "name": prim.GetName(),
                "prim_path": str(prim.GetPath()),
                "body0": [str(path) for path in prim.GetRelationship("physics:body0").GetTargets()],
                "body1": [str(path) for path in prim.GetRelationship("physics:body1").GetTargets()],
                "local_pos0_m": _gf_vec3_list(prim.GetAttribute("physics:localPos0").Get()),
                "local_pos1_m": _gf_vec3_list(prim.GetAttribute("physics:localPos1").Get()),
                "local_rot0_wxyz": _gf_quat_wxyz_list(prim.GetAttribute("physics:localRot0").Get()),
                "local_rot1_wxyz": _gf_quat_wxyz_list(prim.GetAttribute("physics:localRot1").Get()),
            }
        )
    return rows


def _format_matrix(matrix: list[list[float]]) -> list[str]:
    return ["[" + ", ".join(f"{value:+.12f}" for value in row) + "]" for row in matrix]


def main() -> None:
    device = args.device or "cuda:0"
    env_cfg = parse_env_cfg(args.task, device=device, num_envs=1)
    env = gym.make(args.task, cfg=env_cfg)
    try:
        env.reset(seed=42)
        u = env.unwrapped
        u.scene.write_data_to_sim()
        u.sim.forward()
        u.scene.update(0.0)

        body_names = list(u.robot.body_names)
        chain_ids = _resolve_chain_body_ids(body_names)
        chain_labels = ["base_link", *[f"link_{index}" for index in range(1, 8)]]
        body_pos = u.robot.data.body_link_pos_w.torch[0]
        body_quat_xyzw = u.robot.data.body_link_quat_w.torch[0]
        tensor_world = [
            _matrix_from_pos_quat_xyzw(body_pos[body_id], body_quat_xyzw[body_id]) for body_id in chain_ids
        ]

        link7_body_id = chain_ids[-1]
        gripper_body_id = _resolve_unique_body_id(
            body_names, "gripper", lambda name: "4C2_rigid_body" in name
        )
        plug_body_id = _resolve_unique_body_id(body_names, "plug", lambda name: name == "rj45_plug")
        fixed_chain_body_ids = [link7_body_id, gripper_body_id, plug_body_id]
        fixed_chain_labels = ["link_7", "gripper", "plug"]
        fixed_chain_world = [
            _matrix_from_pos_quat_xyzw(body_pos[body_id], body_quat_xyzw[body_id])
            for body_id in fixed_chain_body_ids
        ]
        fixed_chain_relative = [
            torch.linalg.inv(fixed_chain_world[index]) @ fixed_chain_world[index + 1]
            for index in range(2)
        ]
        link7_to_plug = torch.linalg.inv(fixed_chain_world[0]) @ fixed_chain_world[2]

        stage = u.scene.stage
        robot_prim = stage.GetPrimAtPath(ROBOT_PATH)
        if not robot_prim.IsValid():
            raise RuntimeError(f"Runtime robot prim not found: {ROBOT_PATH}")
        rigid_paths = _find_rigid_prim_paths(stage, robot_prim, [body_names[index] for index in chain_ids])
        usd_fixed_joints = _dump_fixed_joints(robot_prim)

        rows = []
        for chain_index, (label, body_id, tensor_matrix) in enumerate(
            zip(chain_labels, chain_ids, tensor_world, strict=True)
        ):
            body_name = body_names[body_id]
            prim_path = rigid_paths[body_name]
            usd_gf_matrix = None
            usd_column_matrix = None
            position_error_m = None
            rotation_error_deg = None
            if prim_path is not None:
                prim = stage.GetPrimAtPath(prim_path)
                gf_matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                usd_gf_matrix = _gf_matrix_list(gf_matrix)
                usd_column_tensor = torch.tensor(usd_gf_matrix, device=tensor_matrix.device, dtype=tensor_matrix.dtype).T
                usd_column_matrix = _matrix_list(usd_column_tensor)
                position_error_m = float(
                    torch.linalg.norm(tensor_matrix[:3, 3] - usd_column_tensor[:3, 3]).detach().cpu()
                )
                rotation_error_deg = _rotation_error_deg(tensor_matrix, usd_column_tensor)

            relative = tensor_matrix if chain_index == 0 else torch.linalg.inv(tensor_world[chain_index - 1]) @ tensor_matrix
            rows.append(
                {
                    "label": label,
                    "body_id": body_id,
                    "body_name": body_name,
                    "rigid_prim_path": prim_path,
                    "tensor_position_w_m": body_pos[body_id].detach().cpu().tolist(),
                    "tensor_quaternion_xyzw": body_quat_xyzw[body_id].detach().cpu().tolist(),
                    "tensor_world_matrix_column_vector": _matrix_list(tensor_matrix),
                    "tensor_relative_to_parent_matrix_column_vector": _matrix_list(relative),
                    "usd_world_matrix_gf_row_vector": usd_gf_matrix,
                    "usd_world_matrix_column_vector": usd_column_matrix,
                    "tensor_usd_position_error_m": position_error_m,
                    "tensor_usd_rotation_error_deg": rotation_error_deg,
                }
            )

        exact_named_candidates: dict[str, list[str]] = {}
        requested_names = set(chain_labels)
        for prim in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies()):
            if prim.GetName() in requested_names and prim.IsA(UsdGeom.Xformable):
                exact_named_candidates.setdefault(prim.GetName(), []).append(str(prim.GetPath()))

        result = {
            "task": args.task,
            "matrix_convention": "tensor matrices use column vectors: p_world = T_world_body @ p_body",
            "newton_quaternion_order": "xyzw",
            "usd_gf_matrix_convention": "Gf native row-vector matrix; transpose is also emitted in column-vector form",
            "robot_prim_path": ROBOT_PATH,
            "joint_position_rad": u.robot.data.joint_pos.torch[0, u._arm_joint_ids].detach().cpu().tolist(),
            "all_body_names": body_names,
            "exact_named_usd_candidates": exact_named_candidates,
            "chain": rows,
            "fixed_chain": {
                "body_ids": fixed_chain_body_ids,
                "body_names": [body_names[index] for index in fixed_chain_body_ids],
                "link7_to_gripper_matrix_column_vector": _matrix_list(fixed_chain_relative[0]),
                "gripper_to_plug_matrix_column_vector": _matrix_list(fixed_chain_relative[1]),
                "link7_to_plug_matrix_column_vector": _matrix_list(link7_to_plug),
                "measured_arm_to_gripper_z_m": float(fixed_chain_relative[0][2, 3].detach().cpu()),
                "measured_gripper_to_plug_z_m": float(fixed_chain_relative[1][2, 3].detach().cpu()),
                "usd_fixed_joints": usd_fixed_joints,
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

        lines = [
            "# Runtime RM75 Link Transform Dump",
            "",
            f"- task: `{args.task}`",
            f"- robot prim: `{ROBOT_PATH}`",
            "- authoritative source: Newton `body_link_pos_w` + `body_link_quat_w` (`xyzw`)",
            "- matrix convention below: column vectors, `p_world = T_world_body @ p_body`",
            f"- reset joint position rad: `{result['joint_position_rad']}`",
            "",
        ]
        for row in rows:
            parent_label = "world" if row["label"] == "base_link" else chain_labels[chain_labels.index(row["label"]) - 1]
            lines.extend(
                [
                    f"## {row['label']}",
                    "",
                    f"- body id/name: `{row['body_id']}` / `{row['body_name']}`",
                    f"- rigid prim: `{row['rigid_prim_path']}`",
                    f"- position world m: `{row['tensor_position_w_m']}`",
                    f"- quaternion world xyzw: `{row['tensor_quaternion_xyzw']}`",
                    f"- tensor/USD position error m: `{row['tensor_usd_position_error_m']}`",
                    f"- tensor/USD rotation error deg: `{row['tensor_usd_rotation_error_deg']}`",
                    "",
                    "Tensor world matrix:",
                    "",
                    "```text",
                    *_format_matrix(row["tensor_world_matrix_column_vector"]),
                    "```",
                    "",
                    f"Tensor relative matrix `T_{parent_label}_{row['label']}`:",
                    "",
                    "```text",
                    *_format_matrix(row["tensor_relative_to_parent_matrix_column_vector"]),
                    "```",
                    "",
                ]
            )
        lines.extend(["## Exact-name USD candidates", "", f"`{exact_named_candidates}`", ""])
        lines.extend(
            [
                "## Runtime fixed chain: link_7 -> gripper -> plug",
                "",
                f"- body ids: `{fixed_chain_body_ids}`",
                f"- body names: `{result['fixed_chain']['body_names']}`",
                f"- measured Arm_to_gripper z m: `{result['fixed_chain']['measured_arm_to_gripper_z_m']}`",
                f"- measured gripper_to_plug z m: `{result['fixed_chain']['measured_gripper_to_plug_z_m']}`",
                "",
            ]
        )
        for index, matrix in enumerate(fixed_chain_relative):
            lines.extend(
                [
                    f"Tensor relative matrix `T_{fixed_chain_labels[index]}_{fixed_chain_labels[index + 1]}`:",
                    "",
                    "```text",
                    *_format_matrix(_matrix_list(matrix)),
                    "```",
                    "",
                ]
            )
        lines.extend(
            [
                "Tensor composed matrix `T_link_7_plug`:",
                "",
                "```text",
                *_format_matrix(_matrix_list(link7_to_plug)),
                "```",
                "",
                "### USD fixed-joint attributes",
                "",
                "```json",
                json.dumps(usd_fixed_joints, indent=2),
                "```",
                "",
            ]
        )
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("\n".join(lines), encoding="utf-8")

        print(f"RUNTIME_LINK_TRANSFORM_DUMP_OK = {all(math.isfinite(v) for row in rows for v in row['tensor_position_w_m'])}")
        for row in rows:
            print(f"[{row['label']}] body={row['body_name']} prim={row['rigid_prim_path']}")
            for matrix_row in _format_matrix(row["tensor_relative_to_parent_matrix_column_vector"]):
                print(f"  {matrix_row}")
        for index, matrix in enumerate(fixed_chain_relative):
            print(f"[{fixed_chain_labels[index]} -> {fixed_chain_labels[index + 1]}]")
            for matrix_row in _format_matrix(_matrix_list(matrix)):
                print(f"  {matrix_row}")
        print("[link_7 -> plug]")
        for matrix_row in _format_matrix(_matrix_list(link7_to_plug)):
            print(f"  {matrix_row}")
        print(f"[INFO] wrote {args.output}")
        print(f"[INFO] wrote {args.report}")
    finally:
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
