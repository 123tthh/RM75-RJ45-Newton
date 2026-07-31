#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/reference_material/rendering_modes.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab/sim/simulation_context.md
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_visualizers/isaaclab_visualizers/kit/kit_visualizer.py
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/physics/newton_manager.py
"""Inspect Isaac Lab robot visual meshes before or after a controlled number of steps."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--steps", type=int, default=0)
parser.add_argument("--output", type=Path, default=Path("logs/lab_robot_render_diag.json"))
parser.add_argument("--gui", action="store_true")
parser.add_argument("--keep-open", action="store_true")
parser.add_argument("--disable-cubric", action="store_true")
parser.add_argument("--camera", choices=("robot", "socket"), default="robot")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

if args.gui:
    os.environ["HEADLESS"] = "0"
    os.environ["LIVESTREAM"] = "0"
    args.visualizer = ["kit"]
    args.visualizer_explicit = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import carb  # noqa: E402
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

import rj45_newton.tasks.rj45_insert  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


ROBOT_PATH = "/World/envs/env_0/Robot"
SOCKET_PATH = "/World/envs/env_0/socket"
SUPPORT_PATH = "/World/envs/env_0/Cube"
TABLE_TOP_PATH = "/World/envs/env_0/EastRural_Table/TableTop"
RENDER_PURPOSES = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy]


def _vec3(value) -> list[float]:
    return [float(value[index]) for index in range(3)]


def _world_bounds(cache: UsdGeom.BBoxCache, prim: Usd.Prim) -> dict[str, object]:
    box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
    if box.IsEmpty():
        return {"empty": True}
    minimum = _vec3(box.GetMin())
    maximum = _vec3(box.GetMax())
    finite = all(math.isfinite(value) for value in minimum + maximum)
    return {
        "empty": False,
        "finite": finite,
        "minimum": minimum,
        "maximum": maximum,
        "center": [(lo + hi) * 0.5 for lo, hi in zip(minimum, maximum, strict=True)],
        "size": [hi - lo for lo, hi in zip(minimum, maximum, strict=True)],
    }


def _snapshot(env, label: str) -> dict[str, object]:
    stage = env.unwrapped.scene.stage
    robot_prim = stage.GetPrimAtPath(ROBOT_PATH)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), RENDER_PURPOSES, useExtentsHint=False)
    socket_bounds = _world_bounds(cache, stage.GetPrimAtPath(SOCKET_PATH))
    support_bounds = _world_bounds(cache, stage.GetPrimAtPath(SUPPORT_PATH))
    table_bounds = _world_bounds(cache, stage.GetPrimAtPath(TABLE_TOP_PATH))
    fixture_gap_m = None
    if not socket_bounds.get("empty") and not support_bounds.get("empty"):
        fixture_gap_m = float(socket_bounds["minimum"][2] - support_bounds["maximum"][2])
    meshes = []
    for prim in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        imageable = UsdGeom.Imageable(prim)
        matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        meshes.append(
            {
                "path": str(prim.GetPath()),
                "active": prim.IsActive(),
                "loaded": prim.IsLoaded(),
                "instance_proxy": prim.IsInstanceProxy(),
                "visibility": str(imageable.ComputeVisibility()),
                "purpose": str(imageable.ComputePurpose()),
                "world_translation": _vec3(matrix.ExtractTranslation()),
                "world_bounds": _world_bounds(cache, prim),
            }
        )

    base_visuals = [
        mesh
        for mesh in meshes
        if mesh["purpose"] in (str(UsdGeom.Tokens.default_), str(UsdGeom.Tokens.render))
        and mesh["path"].endswith("/base_link/base_link")
    ]
    if len(base_visuals) != 1:
        raise RuntimeError(f"Expected one runtime base visual, found {[mesh['path'] for mesh in base_visuals]}")
    base_bounds = base_visuals[0]["world_bounds"]
    base_table_gap_m = float(base_bounds["minimum"][2] - table_bounds["maximum"][2])

    body_pos = env.unwrapped.robot.data.body_link_pos_w.torch[0].detach().cpu()
    result = {
        "label": label,
        "robot_valid": robot_prim.IsValid(),
        "mesh_count": len(meshes),
        "body_count": len(env.unwrapped.robot.body_names),
        "body_names": list(env.unwrapped.robot.body_names),
        "body_positions": body_pos.tolist(),
        "body_position_minimum": body_pos.amin(dim=0).tolist(),
        "body_position_maximum": body_pos.amax(dim=0).tolist(),
        "socket_bounds": socket_bounds,
        "support_bounds": support_bounds,
        "table_bounds": table_bounds,
        "base_bounds": base_bounds,
        "base_bottom_minus_table_top_m": base_table_gap_m,
        "socket_bottom_minus_support_top_m": fixture_gap_m,
        "meshes": meshes,
    }
    print(
        f"[RENDER_DIAG] {label}: meshes={len(meshes)} bodies={len(env.unwrapped.robot.body_names)} "
        f"body_min={result['body_position_minimum']} body_max={result['body_position_maximum']}"
    )
    print(
        f"[RENDER_DIAG] {label}: socket_z="
        f"{socket_bounds.get('minimum', [None, None, None])[2:3] + socket_bounds.get('maximum', [None, None, None])[2:3]} "
        f"Cube_z={support_bounds.get('minimum', [None, None, None])[2:3] + support_bounds.get('maximum', [None, None, None])[2:3]} "
        f"gap_m={fixture_gap_m}"
    )
    print(
        f"[RENDER_DIAG] {label}: base_z="
        f"{base_bounds['minimum'][2:3] + base_bounds['maximum'][2:3]} "
        f"table_z={table_bounds.get('minimum', [None, None, None])[2:3] + table_bounds.get('maximum', [None, None, None])[2:3]} "
        f"base_bottom_minus_table_top_m={base_table_gap_m}"
    )
    for mesh in meshes:
        bounds = mesh["world_bounds"]
        print(
            f"[RENDER_DIAG] mesh purpose={mesh['purpose']} visibility={mesh['visibility']} "
            f"center={bounds.get('center')} size={bounds.get('size')} path={mesh['path']}"
        )
    return result


def main() -> None:
    device = args.device if args.device is not None else "cuda:0"
    env_cfg = parse_env_cfg(args.task, device=device, num_envs=1)
    env = gym.make(args.task, cfg=env_cfg)
    try:
        if args.disable_cubric:
            from isaaclab_newton.physics.newton_manager import NewtonManager

            NewtonManager._cubric = None
            NewtonManager._cubric_adapter = None
            NewtonManager._cubric_bound_fabric_id = None
            print("[RENDER_DIAG] Cubric disabled; using Fabric hierarchy CPU fallback.")
        env.reset(seed=42)
        if args.camera == "socket":
            center = env.unwrapped._socket_pos_w[0].detach().cpu().tolist()
            eye = (center[0] + 0.16, center[1] + 0.16, center[2] + 0.12)
        else:
            center = env.unwrapped.robot.data.body_link_pos_w.torch[0].mean(dim=0).detach().cpu().tolist()
            eye = (center[0] + 0.85, center[1] + 0.85, center[2] + 0.45)
        env.unwrapped.sim.set_camera_view(eye=eye, target=center)

        settings = carb.settings.get_settings()
        setting_values = {
            "/app/useFabricSceneDelegate": settings.get("/app/useFabricSceneDelegate"),
            "/rtx/hydra/readTransformsFromFabricInRenderDelegate": settings.get(
                "/rtx/hydra/readTransformsFromFabricInRenderDelegate"
            ),
            "/UJITSO/geometry": settings.get("/UJITSO/geometry"),
            "/UJITSO/enabled": settings.get("/UJITSO/enabled"),
        }
        print(f"[RENDER_DIAG] settings={setting_values}")
        snapshots = [_snapshot(env, "post_reset")]

        action = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        for _ in range(max(0, int(args.steps))):
            env.step(action)
        if args.steps > 0:
            snapshots.append(_snapshot(env, f"post_step_{args.steps}"))

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({"settings": setting_values, "snapshots": snapshots}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[RENDER_DIAG] camera eye={eye} target={center}")
        print(f"[RENDER_DIAG] wrote {args.output}")

        if args.keep_open:
            print("[RENDER_DIAG] GUI held open for visual inspection; close the window or press Ctrl+C.")
            while simulation_app.is_running():
                simulation_app.update()
                time.sleep(0.01)
    finally:
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
