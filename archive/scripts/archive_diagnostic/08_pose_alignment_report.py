# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/intro_to_usd.md
"""Report the derived robot root pose used by the RJ45 training env."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from pxr import Usd, UsdGeom


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=Path("assets/scenes/5.usd"))
    parser.add_argument("--robot-usd", type=Path, default=Path("assets/scenes/RM75_fixed_gripper.usd"))
    parser.add_argument("--robot-prim", default="/World/RM75_fixed_gripper")
    parser.add_argument("--support-prim", default="/World/Cube")
    parser.add_argument("--corr-x", type=float, default=180.0)
    parser.add_argument("--corr-y", type=float, default=90.0)
    parser.add_argument("--corr-z", type=float, default=0.0)
    return parser.parse_args()


def quat_from_euler_xyz_deg(roll_deg: float, pitch_deg: float, yaw_deg: float) -> tuple[float, float, float, float]:
    roll, pitch, yaw = (math.radians(value) for value in (roll_deg, pitch_deg, yaw_deg))
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    return (
        cy * cr * cp + sy * sr * sp,
        cy * sr * cp - sy * cr * sp,
        cy * cr * sp + sy * sr * cp,
        sy * cr * cp - cy * sr * sp,
    )


def quat_apply(quat: tuple[float, float, float, float], vec: tuple[float, float, float]) -> tuple[float, float, float]:
    w, x, y, z = quat
    vx, vy, vz = vec
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + y * tz - z * ty,
        vy + w * ty + z * tx - x * tz,
        vz + w * tz + x * ty - y * tx,
    )


def quat_to_euler_xyz_deg(quat: tuple[float, float, float, float]) -> tuple[float, float, float]:
    w, x, y, z = quat
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return tuple(math.degrees(value) for value in (roll, pitch, yaw))


def world_aabb(prim: Usd.Prim):
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        True,
        False,
    )
    return cache.ComputeWorldBound(prim).ComputeAlignedBox()


def main() -> None:
    args = parse_args()
    scene_stage = Usd.Stage.Open(str(args.scene), load=Usd.Stage.LoadNone)
    if scene_stage is None:
        raise RuntimeError(f"Unable to open scene USD: {args.scene}")
    robot_stage = Usd.Stage.Open(str(args.robot_usd))
    if robot_stage is None:
        raise RuntimeError(f"Unable to open robot USD: {args.robot_usd}")

    robot_scene_prim = scene_stage.GetPrimAtPath(args.robot_prim)
    support_prim = scene_stage.GetPrimAtPath(args.support_prim)
    robot_asset_prim = robot_stage.GetDefaultPrim()
    if not robot_scene_prim.IsValid():
        raise RuntimeError(f"Scene robot prim not found: {args.robot_prim}")
    if not support_prim.IsValid():
        raise RuntimeError(f"Support prim not found: {args.support_prim}")
    if not robot_asset_prim or not robot_asset_prim.IsValid():
        raise RuntimeError("Robot asset default prim is invalid.")

    scene_tf = UsdGeom.Xformable(robot_scene_prim).GetLocalTransformation()
    scene_translation = scene_tf.ExtractTranslation()
    scene_rotation = scene_tf.ExtractRotationQuat()
    scene_quat = (
        float(scene_rotation.GetReal()),
        float(scene_rotation.GetImaginary()[0]),
        float(scene_rotation.GetImaginary()[1]),
        float(scene_rotation.GetImaginary()[2]),
    )

    final_quat = quat_from_euler_xyz_deg(args.corr_x, args.corr_y, args.corr_z)
    if final_quat[0] < 0.0:
        final_quat = tuple(-value for value in final_quat)

    robot_asset_aabb = world_aabb(robot_asset_prim)
    support_aabb = world_aabb(support_prim)
    min_corner = robot_asset_aabb.GetMin()
    max_corner = robot_asset_aabb.GetMax()
    bottom_offset = math.inf
    for x in (min_corner[0], max_corner[0]):
        for y in (min_corner[1], max_corner[1]):
            for z in (min_corner[2], max_corner[2]):
                bottom_offset = min(bottom_offset, quat_apply(final_quat, (float(x), float(y), float(z)))[2])

    root_z = float(support_aabb.GetMin()[2]) - bottom_offset
    final_euler = quat_to_euler_xyz_deg(final_quat)

    print("Scene robot translation:", tuple(float(value) for value in scene_translation))
    print("Scene robot quat wxyz:", scene_quat)
    print("Requested world rotation xyz deg:", (args.corr_x, args.corr_y, args.corr_z))
    print("Final quat wxyz:", final_quat)
    print("Final euler xyz deg:", final_euler)
    print("Support bottom z:", float(support_aabb.GetMin()[2]))
    print("Robot asset bbox min:", tuple(float(value) for value in min_corner))
    print("Robot asset bbox max:", tuple(float(value) for value in max_corner))
    print("Robot rotated bottom offset:", bottom_offset)
    print("Suggested root pose:")
    print("  pos =", (float(scene_translation[0]), float(scene_translation[1]), root_z))
    print("  rot =", final_quat)


if __name__ == "__main__":
    main()
