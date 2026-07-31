#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/intro_to_usd.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_setup/asset_transformer_rules.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/register_rl_env_gym.md
"""Export the live one-environment Newton training scene as a standalone USD.

The exporter does not edit production assets.  It resets the current task,
bakes the runtime articulation body transforms into a flattened copy, and adds
an identity camera-mount Xform under the physical link_7 body.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument(
    "--output",
    type=Path,
    default=Path("exports/isaac_sim_camera_scene/rj45_training_scene_newton.usd"),
)
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

import rj45_newton.tasks.rj45_insert  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rj45_newton.tasks.rj45_insert.constants import PRE_INSERT_POSE_RAD  # noqa: E402


ROBOT_PATH = "/World/envs/env_0/Robot"
MOUNT_NAME = "CameraMount"


def _as_torch(value) -> torch.Tensor:
    return value.torch if hasattr(value, "torch") else value


def _matrix_from_pose(position: torch.Tensor, quat_xyzw: torch.Tensor) -> Gf.Matrix4d:
    """Build a USD row-vector transform from Newton's XYZW pose."""
    x, y, z, w = (float(value) for value in quat_xyzw)
    matrix = Gf.Matrix4d(1.0)
    matrix.SetRotate(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
    matrix.SetTranslateOnly(Gf.Vec3d(*(float(value) for value in position)))
    return matrix


def _set_single_transform(prim: Usd.Prim, matrix: Gf.Matrix4d) -> None:
    if prim.IsInstanceProxy():
        raise RuntimeError(f"Cannot author a transform on instance proxy: {prim.GetPath()}")
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTransformOp().Set(matrix)


def _find_rigid_body_prims(stage: Usd.Stage, body_names: list[str]) -> dict[str, Usd.Prim]:
    robot_prim = stage.GetPrimAtPath(ROBOT_PATH)
    if not robot_prim.IsValid():
        raise RuntimeError(f"Runtime robot prim is missing: {ROBOT_PATH}")

    expected = set(body_names)
    resolved: dict[str, Usd.Prim] = {}
    for prim in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies()):
        name = prim.GetName()
        if name in expected and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            if name in resolved:
                raise RuntimeError(f"Duplicate rigid body name {name}: {resolved[name].GetPath()}, {prim.GetPath()}")
            resolved[name] = prim
    missing = expected.difference(resolved)
    if missing:
        raise RuntimeError(f"Unable to resolve runtime rigid bodies: {sorted(missing)}")
    return resolved


def _nearest_body_parent(prim: Usd.Prim, body_paths: set[Sdf.Path]) -> Sdf.Path | None:
    parent = prim.GetParent()
    while parent.IsValid() and parent.GetPath() != Sdf.Path.absoluteRootPath:
        if parent.GetPath() in body_paths:
            return parent.GetPath()
        parent = parent.GetParent()
    return None


def _bake_runtime_body_transforms(env) -> tuple[str, dict[str, list[float]], float]:
    stage = env.unwrapped.scene.stage
    robot = env.unwrapped.robot
    body_names = list(robot.body_names)
    body_prims = _find_rigid_body_prims(stage, body_names)
    body_positions = _as_torch(robot.data.body_link_pos_w)[0].detach().cpu().to(torch.float64)
    body_quats_xyzw = _as_torch(robot.data.body_link_quat_w)[0].detach().cpu().to(torch.float64)
    world_matrices = {
        name: _matrix_from_pose(body_positions[index], body_quats_xyzw[index])
        for index, name in enumerate(body_names)
    }

    robot_prim = stage.GetPrimAtPath(ROBOT_PATH)
    env_prim = robot_prim.GetParent()
    env_world = UsdGeom.Xformable(env_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    root_name = body_names[0]
    _set_single_transform(robot_prim, world_matrices[root_name] * env_world.GetInverse())

    body_paths = {prim.GetPath() for prim in body_prims.values()}
    path_to_name = {prim.GetPath(): name for name, prim in body_prims.items()}
    for name in body_names:
        prim = body_prims[name]
        parent_path = _nearest_body_parent(prim, body_paths)
        if parent_path is None:
            local_matrix = Gf.Matrix4d(1.0)
        else:
            parent_name = path_to_name[parent_path]
            local_matrix = world_matrices[name] * world_matrices[parent_name].GetInverse()
        _set_single_transform(prim, local_matrix)

    link7_name = next(name for name in body_names if name.endswith("_link_7"))
    link7_prim = body_prims[link7_name]
    mount_path = link7_prim.GetPath().AppendChild(MOUNT_NAME)
    mount = UsdGeom.Xform.Define(stage, mount_path)
    _set_single_transform(mount.GetPrim(), Gf.Matrix4d(1.0))
    mount.GetPrim().CreateAttribute("rj45:mountPurpose", Sdf.ValueTypeNames.String).Set("wrist_camera")
    mount.GetPrim().CreateAttribute("rj45:parentBody", Sdf.ValueTypeNames.String).Set(link7_name)

    max_position_error = 0.0
    for name, prim in body_prims.items():
        actual = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        expected = world_matrices[name].ExtractTranslation()
        error = (actual - expected).GetLength()
        max_position_error = max(max_position_error, float(error))

    robot_prim.CreateAttribute("rj45:sourceTask", Sdf.ValueTypeNames.String).Set(args.task)
    robot_prim.CreateAttribute("rj45:physicsBackend", Sdf.ValueTypeNames.String).Set("Newton/MuJoCo")
    robot_prim.CreateAttribute("rj45:preInsertJointPositionRad", Sdf.ValueTypeNames.DoubleArray).Set(
        list(PRE_INSERT_POSE_RAD)
    )
    robot_prim.CreateRelationship("rj45:cameraMount").SetTargets([mount_path])

    poses = {
        name: [
            *(float(value) for value in body_positions[index]),
            *(float(value) for value in body_quats_xyzw[index]),
        ]
        for index, name in enumerate(body_names)
    }
    return str(mount_path), poses, max_position_error


def _validate_export(path: Path, mount_path: str) -> dict[str, object]:
    stage = Usd.Stage.Open(str(path), load=Usd.Stage.LoadAll)
    if stage is None:
        raise RuntimeError(f"Unable to reopen exported stage: {path}")
    mount = stage.GetPrimAtPath(mount_path)
    if not mount.IsValid():
        raise RuntimeError(f"Camera mount was not exported: {mount_path}")

    counts = {
        "prims": 0,
        "meshes": 0,
        "rigid_bodies": 0,
        "revolute_joints": 0,
        "mjc_actuators": 0,
        "collision_shapes": 0,
    }
    for prim in stage.Traverse():
        counts["prims"] += 1
        counts["meshes"] += int(prim.IsA(UsdGeom.Mesh))
        counts["rigid_bodies"] += int(prim.HasAPI(UsdPhysics.RigidBodyAPI))
        counts["revolute_joints"] += int(prim.IsA(UsdPhysics.RevoluteJoint))
        counts["mjc_actuators"] += int(prim.GetTypeName() == "MjcActuator")
        counts["collision_shapes"] += int(prim.HasAPI(UsdPhysics.CollisionAPI))

    if counts["revolute_joints"] != 7:
        raise RuntimeError(f"Expected seven revolute joints, got {counts['revolute_joints']}")
    if counts["mjc_actuators"] != 7:
        raise RuntimeError(f"Expected seven Newton/MuJoCo actuators, got {counts['mjc_actuators']}")
    if counts["meshes"] == 0 or counts["rigid_bodies"] == 0 or counts["collision_shapes"] == 0:
        raise RuntimeError(f"Exported scene is incomplete: {counts}")

    local_dependencies = []
    for layer in stage.GetUsedLayers():
        if layer.realPath and Path(layer.realPath).resolve() != path.resolve():
            local_dependencies.append(layer.realPath)
    if local_dependencies:
        raise RuntimeError(f"Flattened stage still has external USD layers: {local_dependencies}")
    return counts


def main() -> None:
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    env_cfg = parse_env_cfg(args.task, device=args.device or "cuda:0", num_envs=1)
    env = gym.make(args.task, cfg=env_cfg)
    try:
        env.reset(seed=args.seed)
        mount_path, body_poses, bake_error = _bake_runtime_body_transforms(env)
        if bake_error > 1.0e-8:
            raise RuntimeError(f"Runtime pose bake exceeded tolerance: {bake_error} m")

        stage = env.unwrapped.scene.stage
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        flattened = stage.Flatten()
        if not flattened.Export(str(output)):
            raise RuntimeError(f"Failed to export flattened scene: {output}")
        counts = _validate_export(output, mount_path)

        report = {
            "output": str(output),
            "source_task": args.task,
            "seed": args.seed,
            "physics_backend": "Newton/MuJoCo",
            "launch_with": f"/home/gtk/isaacsim-6.0.1/isaac-sim.newton.sh {output}",
            "camera_mount_prim": mount_path,
            "pre_insert_joint_position_rad": list(PRE_INSERT_POSE_RAD),
            "maximum_baked_body_position_error_m": bake_error,
            "counts": counts,
            "body_pose_xyzw": body_poses,
        }
        report_path = output.with_suffix(".json")
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
    finally:
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
