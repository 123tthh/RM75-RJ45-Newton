#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/open_usd.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Read the runtime socket mouth target and cross-check it against the static scene USD."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--output", type=Path, default=Path("logs/socket_pose_measurement.json"))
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
from pxr import Gf, Usd, UsdGeom  # noqa: E402

import rj45_newton.tasks.rj45_insert  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = PROJECT_ROOT / "assets/scenes/5.usd"


def _vec3(value: Gf.Vec3d) -> list[float]:
    return [float(value[index]) for index in range(3)]


def _quat_wxyz(matrix: Gf.Matrix4d) -> list[float]:
    quat = matrix.ExtractRotationQuat().GetNormalized()
    imag = quat.GetImaginary()
    return [float(quat.GetReal()), float(imag[0]), float(imag[1]), float(imag[2])]


def main() -> None:
    device = args.device or "cuda:0"
    env_cfg = parse_env_cfg(args.task, device=device, num_envs=1)
    env = gym.make(args.task, cfg=env_cfg)
    try:
        env.reset(seed=42)
        u = env.unwrapped

        runtime_prim = u.scene.stage.GetPrimAtPath("/World/envs/env_0/socket")
        if not runtime_prim.IsValid():
            raise RuntimeError("Runtime socket prim is missing: /World/envs/env_0/socket")
        runtime_matrix = UsdGeom.Xformable(runtime_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())

        static_stage = Usd.Stage.Open(str(SCENE_PATH), load=Usd.Stage.LoadAll)
        if static_stage is None:
            raise RuntimeError(f"Unable to open static scene: {SCENE_PATH}")
        static_prim = static_stage.GetPrimAtPath("/World/socket")
        if not static_prim.IsValid():
            raise RuntimeError("Static socket prim is missing: /World/socket")
        static_matrix = UsdGeom.Xformable(static_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())

        mouth_local = Gf.Vec3d(*u.cfg.socket_mouth_center_local)
        runtime_target = u._socket_target_from_transform(runtime_matrix, mouth_local)
        static_target = u._socket_target_from_transform(static_matrix, mouth_local)
        socket_target = u._socket_pos_w[0].detach().cpu().tolist()
        plug_pos, plug_quat = u._plug_pose_w()
        plug_pos_list = plug_pos[0].detach().cpu().tolist()
        plug_quat_list = plug_quat[0].detach().cpu().tolist()
        socket_minus_plug = (u._socket_pos_w[0] - plug_pos[0]).detach().cpu().tolist()

        runtime_origin = _vec3(runtime_matrix.ExtractTranslation())
        static_origin = _vec3(static_matrix.ExtractTranslation())
        runtime_target_list = _vec3(runtime_target)
        static_target_list = _vec3(static_target)
        origin_error_mm = [1000.0 * (runtime_origin[i] - static_origin[i]) for i in range(3)]
        target_error_mm = [1000.0 * (socket_target[i] - static_target_list[i]) for i in range(3)]

        result = {
            "scene": str(SCENE_PATH),
            "runtime_socket_prim_path": str(runtime_prim.GetPath()),
            "static_socket_prim_path": str(static_prim.GetPath()),
            "runtime_socket_origin_position_w_m": runtime_origin,
            "runtime_socket_origin_quaternion_wxyz": _quat_wxyz(runtime_matrix),
            "static_socket_origin_position_w_m": static_origin,
            "static_socket_origin_quaternion_wxyz": _quat_wxyz(static_matrix),
            "runtime_socket_mouth_target_w_m": socket_target,
            "runtime_socket_mouth_target_from_xform_w_m": runtime_target_list,
            "static_socket_mouth_target_w_m": static_target_list,
            "plug_position_w_m": plug_pos_list,
            "plug_quaternion_wxyz": plug_quat_list,
            "socket_mouth_minus_plug_m": socket_minus_plug,
            "origin_runtime_minus_static_mm": origin_error_mm,
            "mouth_target_runtime_minus_static_mm": target_error_mm,
            "origin_crosscheck_pass": max(abs(value) for value in origin_error_mm) < 1.0,
            "mouth_target_crosscheck_pass": max(abs(value) for value in target_error_mm) < 1.0,
            "note": "_socket_pos_w is the keyed-mouth target plus configured X/Z offset, not the socket prim origin.",
        }

        print(f"socket world position (mouth target): {socket_target}")
        print(f"socket world quat (wxyz, prim xform): {result['runtime_socket_origin_quaternion_wxyz']}")
        print(f"socket prim origin position: {runtime_origin}")
        print(f"plug world position: {plug_pos_list}")
        print(f"plug world quat (wxyz): {plug_quat_list}")
        print(f"socket - plug: {socket_minus_plug}")
        print(f"static socket prim origin: {static_origin}")
        print(f"static derived mouth target: {static_target_list}")
        print(f"runtime-static origin error (mm): {origin_error_mm}")
        print(f"runtime-static mouth target error (mm): {target_error_mm}")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"[INFO] wrote {args.output}")
    finally:
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
