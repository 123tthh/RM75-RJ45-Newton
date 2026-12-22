#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/newton_physics.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_python.md
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/assets/articulation/articulation.py
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/assets/articulation/articulation_data.py
# /home/gtk/miniconda3/envs/newton312/lib/python3.12/site-packages/newton/_src/solvers/mujoco/kernels.py
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Compare commanded arm effort with Isaac Lab and raw MJWarp telemetry."""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--output", type=Path, default=Path("logs/round4_applied_effort.json"))
parser.add_argument("--gui", action="store_true")
parser.add_argument("--step-delay", type=float, default=0.0)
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
from newton import Model as NewtonModel

import rj45_newton.tasks.rj45_insert  # noqa: F401, E402
from isaaclab_newton.physics.newton_manager import NewtonManager  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


JOINT_INDEX = 1


def _torch_list(value) -> list[float]:
    tensor = value.torch if hasattr(value, "torch") else value
    if hasattr(tensor, "numpy") and not isinstance(tensor, torch.Tensor):
        return [float(item) for item in tensor.numpy().reshape(-1).tolist()]
    return [float(item) for item in tensor.detach().cpu().reshape(-1).tolist()]


def _layout_indices(layout) -> list[int]:
    if layout.slice is not None:
        return list(range(int(layout.slice.start), int(layout.slice.stop)))
    if layout.indices is not None:
        return [int(item) for item in layout.indices.numpy().reshape(-1).tolist()]
    raise RuntimeError("JOINT_DOF frequency layout exposes neither slice nor indices")


def _raw_qfrc_arm(robot, arm_joint_ids) -> tuple[list[float] | None, dict]:
    """Map articulation-local scalar arm DoFs to MJWarp qfrc_applied."""
    solver = NewtonManager._solver
    metadata: dict = {"available": False}
    try:
        if solver is None or not hasattr(solver, "mjw_data"):
            raise RuntimeError("NewtonManager._solver.mjw_data is unavailable")

        layout = robot._root_view.frequency_layouts[NewtonModel.AttributeFrequency.JOINT_DOF]
        view_dof_indices = _layout_indices(layout)
        arm_newton_dofs = [view_dof_indices[int(joint_id)] for joint_id in arm_joint_ids]

        model = NewtonManager.get_model()
        joint_qd_start = model.joint_qd_start.numpy().reshape(-1)
        joint_dof_dim = model.joint_dof_dim.numpy()
        mj_qd_start = solver.mj_qd_start.numpy().reshape(-1)
        raw_qfrc = solver.mjw_data.qfrc_applied.numpy()
        metadata["source_shapes"] = {
            "joint_qd_start": list(joint_qd_start.shape),
            "joint_dof_dim": list(joint_dof_dim.shape),
            "mj_qd_start": list(mj_qd_start.shape),
        }

        qfrc_indices = []
        newton_joint_ids = []
        for newton_dof in arm_newton_dofs:
            matches = []
            for joint_id in range(joint_dof_dim.shape[0]):
                dof_start = joint_qd_start[joint_id]
                dof_count = int(joint_dof_dim[joint_id, 0] + joint_dof_dim[joint_id, 1])
                if int(dof_start) <= newton_dof < int(dof_start) + dof_count:
                    matches.append((joint_id, newton_dof - int(dof_start)))
            if len(matches) != 1:
                raise RuntimeError(f"Newton DoF {newton_dof} maps to {len(matches)} joints: {matches}")
            joint_id, axis = matches[0]
            if joint_id >= len(mj_qd_start) or int(mj_qd_start[joint_id]) < 0:
                raise RuntimeError(f"Newton joint {joint_id} has no MJWarp qvel mapping")
            newton_joint_ids.append(joint_id)
            qfrc_indices.append(int(mj_qd_start[joint_id]) + axis)

        values = [float(raw_qfrc[0, index]) for index in qfrc_indices]
        metadata.update(
            {
                "available": True,
                "newton_dof_indices": arm_newton_dofs,
                "newton_joint_ids": newton_joint_ids,
                "mjwarp_qfrc_indices": qfrc_indices,
                "qfrc_applied_shape": list(raw_qfrc.shape),
            }
        )
        return values, metadata
    except Exception as exc:
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        return None, metadata


def _one_scenario(env, name: str, effort_builder) -> dict:
    env.reset(seed=42)
    u = env.unwrapped
    robot = u.robot
    arm_ids = u._arm_joint_ids
    q_before = robot.data.joint_pos.torch[:, arm_ids].clone()
    qd_before = robot.data.joint_vel.torch[:, arm_ids].clone()
    tau_grav = u._gravity_comp().clone()
    effort = effort_builder(tau_grav)

    # This is the exact production write sequence: one summed tensor, one target
    # call, scene flush, then one raw physics step.
    robot.set_joint_effort_target_index(target=effort, joint_ids=arm_ids)
    u.scene.write_data_to_sim()
    joint_f_before_step = _torch_list(robot.data._sim_bind_joint_effort[0])
    u.sim.step(render=args_cli.gui)
    u.scene.update(dt=u.physics_dt)

    q_after = robot.data.joint_pos.torch[:, arm_ids].clone()
    qd_after = robot.data.joint_vel.torch[:, arm_ids].clone()
    applied = robot.data.applied_torque.torch[:, arm_ids].clone()
    raw_qfrc, raw_metadata = _raw_qfrc_arm(robot, arm_ids)
    if args_cli.step_delay > 0.0:
        time.sleep(args_cli.step_delay)

    return {
        "scenario": name,
        "tau_grav_nm": _torch_list(tau_grav[0]),
        "tau_written_nm": _torch_list(effort[0]),
        "newton_joint_f_before_step_nm": joint_f_before_step,
        "applied_torque_nm": _torch_list(applied[0]),
        "raw_qfrc_applied_nm": raw_qfrc,
        "raw_qfrc_mapping": raw_metadata,
        "joint_pos_before_rad": _torch_list(q_before[0]),
        "joint_pos_after_rad": _torch_list(q_after[0]),
        "delta_joint_pos_rad": _torch_list((q_after - q_before)[0]),
        "joint_vel_before_rad_s": _torch_list(qd_before[0]),
        "joint_vel_after_rad_s": _torch_list(qd_after[0]),
        "delta_joint_vel_rad_s": _torch_list((qd_after - qd_before)[0]),
    }


def main() -> None:
    device = args_cli.device or "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        scenarios = [
            _one_scenario(env, "gravity only", lambda tau_grav: tau_grav.clone()),
            _one_scenario(
                env,
                "gravity + 3 Nm PD on joint2",
                lambda tau_grav: tau_grav
                + torch.nn.functional.one_hot(
                    torch.tensor(JOINT_INDEX, device=tau_grav.device), num_classes=tau_grav.shape[1]
                ).to(tau_grav.dtype).unsqueeze(0)
                * 3.0,
            ),
            _one_scenario(
                env,
                "50 Nm only on joint2",
                lambda tau_grav: torch.nn.functional.one_hot(
                    torch.tensor(JOINT_INDEX, device=tau_grav.device), num_classes=tau_grav.shape[1]
                ).to(tau_grav.dtype).unsqueeze(0)
                * 50.0,
            ),
        ]

        output = args_cli.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "task": args_cli.task,
            "device": device,
            "physics_dt_s": float(env.unwrapped.physics_dt),
            "joint_index": JOINT_INDEX,
            "joint_id": int(env.unwrapped._arm_joint_ids[JOINT_INDEX]),
            "scenarios": scenarios,
        }
        output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        print("=== APPLIED EFFORT VS COMMANDED: JOINT 2 ===")
        print(
            f"{'scenario':<34} {'written':>12} {'applied':>12} {'raw qfrc':>12} "
            f"{'delta qd':>14} {'delta q':>14}"
        )
        for row in scenarios:
            raw = row["raw_qfrc_applied_nm"]
            raw_j2 = "unavailable" if raw is None else f"{raw[JOINT_INDEX]:.9g}"
            print(
                f"{row['scenario']:<34} "
                f"{row['tau_written_nm'][JOINT_INDEX]:>12.9g} "
                f"{row['applied_torque_nm'][JOINT_INDEX]:>12.9g} "
                f"{raw_j2:>12} "
                f"{row['delta_joint_vel_rad_s'][JOINT_INDEX]:>14.9g} "
                f"{row['delta_joint_pos_rad'][JOINT_INDEX]:>14.9g}"
            )
        print(f"wrote: {output}")
    except Exception:
        traceback.print_exc()
        raise
    finally:
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
