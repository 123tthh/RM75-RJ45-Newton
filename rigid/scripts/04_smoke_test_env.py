#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/register_rl_env_gym.md
"""Smoke rollout entry point."""

import argparse
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--gui", action="store_true", help="Open the local Isaac Lab Kit GUI via '--viz kit'.")
parser.add_argument("--keep_open", action="store_true", help="Keep the Kit GUI open after the smoke rollout.")
parser.add_argument("--step_delay", type=float, default=0.0, help="Optional wall-clock delay after each env step.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.gui:
    os.environ["HEADLESS"] = "0"
    os.environ["LIVESTREAM"] = "0"
    args_cli.visualizer = ["kit"]
    args_cli.visualizer_explicit = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import rj45_newton.tasks.rj45_insert  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from pxr import Usd, UsdGeom, UsdPhysics


def _tensor_to_list(value):
    if hasattr(value, "torch"):
        value = value.torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def _print_root_pose(env, label: str) -> None:
    robot = env.unwrapped.scene["robot"]
    root_pos = _tensor_to_list(robot.data.root_pos_w)
    root_quat = _tensor_to_list(robot.data.root_quat_w)
    print(f"[DIAG] {label} robot root_pos_w:")
    for env_id, pos in enumerate(root_pos):
        print(f"[DIAG]   env{env_id}: pos={pos} quat={root_quat[env_id]}")


def _has_collision_api(prim) -> bool:
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        return True
    return any(child.HasAPI(UsdPhysics.CollisionAPI) for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))


def _collision_api_count(prim) -> int:
    return sum(1 for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()) if child.HasAPI(UsdPhysics.CollisionAPI))


def _collision_api_paths(prim) -> list[str]:
    return [
        str(child.GetPath())
        for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
        if child.HasAPI(UsdPhysics.CollisionAPI)
    ]


def _aabb_z(stage, path: str) -> tuple[float, float] | None:
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        return None
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        True,
        False,
    )
    aligned = cache.ComputeWorldBound(prim).ComputeAlignedBox()
    if aligned.IsEmpty():
        return None
    return float(aligned.GetMin()[2]), float(aligned.GetMax()[2])


def _print_fixture_diagnostics(env, max_envs: int = 4) -> None:
    stage = env.unwrapped.scene.stage
    for env_id in range(min(env.unwrapped.num_envs, max_envs)):
        for name in ("socket", "Cube", "EastRural_Table"):
            path = f"/World/envs/env_{env_id}/{name}"
            prim = stage.GetPrimAtPath(path)
            z_range = _aabb_z(stage, path)
            print(
                f"[DIAG] fixture {path}: valid={prim.IsValid()} "
                f"collision_any={_has_collision_api(prim) if prim.IsValid() else False} "
                f"collision_count={_collision_api_count(prim) if prim.IsValid() else 0} "
                f"aabb_z={z_range}"
            )
            if name == "EastRural_Table" and prim.IsValid():
                print(f"[DIAG]   table_collision_paths={_collision_api_paths(prim)}")


def _print_robot_collision_diagnostics(env, max_envs: int = 4) -> None:
    stage = env.unwrapped.scene.stage
    robot = env.unwrapped.scene["robot"]
    body_pos = _tensor_to_list(robot.data.body_link_pos_w)
    print(f"[DIAG] robot bodies: count={len(robot.body_names)} names={robot.body_names}")
    for env_id in range(min(env.unwrapped.num_envs, max_envs)):
        path = f"/World/envs/env_{env_id}/Robot"
        prim = stage.GetPrimAtPath(path)
        body_min_z = min(pos[2] for pos in body_pos[env_id])
        body_max_z = max(pos[2] for pos in body_pos[env_id])
        print(
            f"[DIAG] robot {path}: valid={prim.IsValid()} "
            f"collision_any={_has_collision_api(prim) if prim.IsValid() else False} "
            f"collision_count={_collision_api_count(prim) if prim.IsValid() else 0} "
            f"body_z_range=({body_min_z}, {body_max_z})"
        )


def main() -> None:
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    _print_fixture_diagnostics(env)
    _print_robot_collision_diagnostics(env)
    _print_root_pose(env, "post_make")
    obs, _ = env.reset(seed=42)
    _print_root_pose(env, "post_reset")
    _print_robot_collision_diagnostics(env)
    for step in range(args_cli.steps):
        action = torch.zeros((env.unwrapped.num_envs, env.unwrapped.cfg.action_space), device=env.unwrapped.device)
        obs, reward, _, _, _ = env.step(action)
        if step == 0:
            _print_root_pose(env, "post_step_1")
        assert torch.isfinite(reward).all()
        assert all(torch.isfinite(value).all() for value in obs.values())
        if args_cli.step_delay > 0.0:
            time.sleep(args_cli.step_delay)
    if args_cli.keep_open:
        print("[INFO] Smoke rollout finished. Keeping Kit open; close the window or press Ctrl+C to exit.")
        try:
            while simulation_app.is_running():
                simulation_app.update()
                time.sleep(0.01)
        except KeyboardInterrupt:
            pass
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
