#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
"""Open the unmodified project scene for visual asset inspection only."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from isaacsim import SimulationApp


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--scene", type=Path, default=Path("assets/scenes/5.usd"))
args = parser.parse_args()

simulation_app = SimulationApp({"headless": False})

import omni.usd  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402


def main() -> None:
    scene_path = args.scene.resolve(strict=True)
    context = omni.usd.get_context()
    context.open_stage(str(scene_path))
    for _ in range(30):
        simulation_app.update()

    stage = context.get_stage()
    if stage is None or Path(stage.GetRootLayer().realPath).resolve() != scene_path:
        raise RuntimeError(f"Failed to open requested stage: {scene_path}")
    robot = stage.GetPrimAtPath("/World/RM75_fixed_gripper")
    meshes = [
        prim
        for prim in Usd.PrimRange(robot, Usd.TraverseInstanceProxies())
        if prim.IsA(UsdGeom.Mesh)
    ]
    joints = [
        prim
        for prim in Usd.PrimRange(robot, Usd.TraverseInstanceProxies())
        if prim.IsA(UsdPhysics.RevoluteJoint)
    ]
    print(f"[VERIFY] open_stage={stage.GetRootLayer().realPath}")
    print(f"[VERIFY] robot_valid={robot.IsValid()} mesh_proxies={len(meshes)} revolute_joints={len(joints)}")
    print("[VERIFY] Inspection only: no simulation, transforms, or Save() calls.")
    while simulation_app.is_running():
        simulation_app.update()
        time.sleep(0.01)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
