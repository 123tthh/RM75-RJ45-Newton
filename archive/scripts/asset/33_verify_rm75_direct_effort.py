#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/newton_physics.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_python.md
"""Apply 20 N*m to RM75 joint 2 for 20 raw physics steps."""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--output", type=Path, default=Path("logs/stage_1_0_direct_effort.csv"))
parser.add_argument("--gui", action="store_true")
parser.add_argument("--step-delay", type=float, default=0.03)
parser.add_argument(
    "--fixture-shell",
    action="store_true",
    help="Use fixture transforms without loading deleted fixture payload assets.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.gui:
    os.environ["HEADLESS"] = "0"
    os.environ["LIVESTREAM"] = "0"
    args_cli.visualizer = ["kit"]
    args_cli.visualizer_explicit = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

import rj45_newton.tasks.rj45_insert  # noqa: F401, E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


JOINT_INDEX = 1
EFFORT_NM = 20.0
NUM_STEPS = 20


def create_fixture_shell(source_path: str, destination_path: Path, cfg) -> None:
    source = Usd.Stage.Open(source_path, load=Usd.Stage.LoadNone)
    if source is None:
        raise RuntimeError(f"Unable to open fixture scene for shell generation: {source_path}")
    if destination_path.exists():
        destination_path.unlink()
    destination = Usd.Stage.CreateNew(str(destination_path))
    UsdGeom.Xform.Define(destination, "/World")
    paths = (cfg.robot_scene_prim_path, *cfg.fixture_prim_paths)
    for path in paths:
        source_prim = source.GetPrimAtPath(path)
        if not source_prim.IsValid():
            raise RuntimeError(f"Fixture shell source prim is missing: {path}")
        matrix = UsdGeom.Xformable(source_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        target = UsdGeom.Xform.Define(destination, path)
        target.AddTransformOp().Set(matrix)
    destination.GetRootLayer().Save()


def main() -> None:
    device = args_cli.device or "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    fixture_shell = None
    if args_cli.fixture_shell:
        fixture_shell = Path(f"/tmp/stage_1_0_fixture_shell_{os.getpid()}.usda")
        create_fixture_shell(env_cfg.fixture_scene_usd, fixture_shell, env_cfg)
        env_cfg.fixture_scene_usd = str(fixture_shell)
    env = None
    try:
        env = gym.make(args_cli.task, cfg=env_cfg)
        env.reset(seed=42)
        u = env.unwrapped
        robot = u.robot
        arm_ids = u._arm_joint_ids
        joint_id = int(arm_ids[JOINT_INDEX])

        rows = []
        for step in range(NUM_STEPS + 1):
            q = float(robot.data.joint_pos.torch[0, joint_id].item())
            qd = float(robot.data.joint_vel.torch[0, joint_id].item())
            applied = float(robot.data.applied_torque.torch[0, joint_id].item())
            rows.append(
                {
                    "step": step,
                    "joint_pos_rad": q,
                    "joint_vel_rad_s": qd,
                    "applied_torque_nm": applied,
                }
            )
            if step == NUM_STEPS:
                break

            effort = torch.zeros((1, len(arm_ids)), device=device)
            effort[0, JOINT_INDEX] = EFFORT_NM
            robot.set_joint_effort_target_index(target=effort, joint_ids=arm_ids)
            u.scene.write_data_to_sim()
            u.sim.step(render=args_cli.gui)
            u.scene.update(dt=u.physics_dt)
            if args_cli.step_delay > 0.0:
                time.sleep(args_cli.step_delay)

        output = args_cli.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        delta_q = rows[-1]["joint_pos_rad"] - rows[0]["joint_pos_rad"]
        delta_qd = rows[-1]["joint_vel_rad_s"] - rows[0]["joint_vel_rad_s"]
        max_abs_qd = max(abs(row["joint_vel_rad_s"]) for row in rows)
        max_abs_applied = max(abs(row["applied_torque_nm"]) for row in rows)
        print("=== RM75 DIRECT EFFORT INTEGRATION: JOINT 2 ===")
        print(f"effort_nm={EFFORT_NM:.9g}, steps={NUM_STEPS}, physics_dt_s={float(u.physics_dt):.12g}")
        print(f"delta_joint_pos_rad={delta_q:.12g}")
        print(f"delta_joint_vel_rad_s={delta_qd:.12g}")
        print(f"max_abs_joint_vel_rad_s={max_abs_qd:.12g}")
        print(f"max_abs_applied_torque_nm={max_abs_applied:.12g}")
        print(f"wrote: {output}")
    finally:
        if env is not None:
            env.close()
        if fixture_shell is not None and fixture_shell.exists():
            fixture_shell.unlink()
        simulation_app.close()


if __name__ == "__main__":
    main()
