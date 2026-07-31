#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/newton_physics.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/tianji_netwon_ws/external/IsaacLab/scripts/tutorials/01_assets/run_articulation.py
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_assets/isaaclab_assets/robots/cartpole.py
"""Stock-asset check for Newton effort consumption after an articulation reset.

Run:
    $ISAACLAB_PATH/isaaclab.sh -p scripts/mre_newton_effort_not_consumed.py --headless

CARTPOLE_CFG references an Isaac Sim stock asset that may download on first run.
The project failure would show applied torque matching the command while the
post-reset joint state remains unchanged. On the tested build, Cartpole moves.
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationCfg, build_simulation_context
from isaaclab_assets import CARTPOLE_CFG
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg


DT = 1.0 / 240.0
EFFORT = 20.0
VELOCITY = 1.0


def reset_state(robot: Articulation) -> None:
    position = robot.data.default_joint_pos.torch.clone()
    velocity = torch.zeros_like(robot.data.default_joint_vel.torch)
    robot.reset()
    robot.write_joint_position_to_sim_index(position=position)
    robot.write_joint_velocity_to_sim_index(velocity=velocity)
    robot.set_joint_effort_target_index(target=torch.zeros_like(position))
    robot.write_data_to_sim()


def effort_step(sim, robot: Articulation, joint_id: int) -> dict[str, float]:
    q0 = float(robot.data.joint_pos.torch[0, joint_id])
    qd0 = float(robot.data.joint_vel.torch[0, joint_id])
    command = torch.zeros_like(robot.data.joint_pos.torch)
    command[0, joint_id] = EFFORT
    robot.set_joint_effort_target_index(target=command)
    robot.write_data_to_sim()
    sim.step(render=not args.headless)
    robot.update(DT)
    return {
        "applied": float(robot.data.applied_torque.torch[0, joint_id]),
        "q0": q0,
        "q1": float(robot.data.joint_pos.torch[0, joint_id]),
        "qd0": qd0,
        "qd1": float(robot.data.joint_vel.torch[0, joint_id]),
    }


def velocity_step(sim, robot: Articulation, joint_id: int) -> dict[str, float]:
    velocity = torch.zeros_like(robot.data.joint_vel.torch)
    velocity[0, joint_id] = VELOCITY
    robot.write_joint_velocity_to_sim_index(velocity=velocity)
    q0 = float(robot.data.joint_pos.torch[0, joint_id])
    qd0 = float(robot.data.joint_vel.torch[0, joint_id])
    sim.step(render=not args.headless)
    robot.update(DT)
    return {
        "q0": q0,
        "q1": float(robot.data.joint_pos.torch[0, joint_id]),
        "qd0": qd0,
        "qd1": float(robot.data.joint_vel.torch[0, joint_id]),
    }


def delta(row: dict[str, float], key: str) -> float:
    return row[f"{key}1"] - row[f"{key}0"]


def main() -> None:
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(),
        num_substeps=4,
        use_cuda_graph=False,
    )
    sim_cfg = SimulationCfg(dt=DT, device=args.device or "cuda:0", physics=physics)
    with build_simulation_context(
        sim_cfg=sim_cfg,
        gravity_enabled=False,
        add_ground_plane=True,
    ) as sim:
        sim_utils.create_prim("/World/Origin", "Xform")
        cfg = CARTPOLE_CFG.replace(prim_path="/World/Origin/Cartpole")
        for actuator in cfg.actuators.values():
            actuator.stiffness = 0.0
            actuator.damping = 0.0
        cfg.actuators["pole_actuator"].effort_limit = 60.0
        cfg.actuators["pole_actuator"].effort_limit_sim = 60.0
        cfg.actuators["pole_actuator"].armature = 0.01
        robot = Articulation(cfg)
        sim.reset()
        joint_ids, _ = robot.find_joints("cart_to_pole")
        joint_id = int(joint_ids[0])

        before_reset = effort_step(sim, robot, joint_id)
        reset_state(robot)
        after_reset = effort_step(sim, robot, joint_id)
        reset_state(robot)
        velocity = velocity_step(sim, robot, joint_id)

        effort_dq = delta(after_reset, "q")
        effort_dqd = delta(after_reset, "qd")
        velocity_dq = delta(velocity, "q")
        reproduced = (
            abs(after_reset["applied"] - EFFORT) < 1.0e-3
            and abs(effort_dq) < 1.0e-6
            and abs(effort_dqd) < 1.0e-6
            and abs(velocity_dq) > 1.0e-4
        )

        print("=" * 60)
        print("asset: Isaac Lab stock CARTPOLE_CFG, joint: cart_to_pole")
        print(f"backend: Newton/MJWarp, dt={DT:.12g}, num_substeps=4")
        print(
            f"Pre-reset effort: cmd={EFFORT:.6g} applied={before_reset['applied']:.6g} "
            f"delta_q={delta(before_reset, 'q'):.12e} "
            f"delta_qd={delta(before_reset, 'qd'):.12e}"
        )
        print("Reset sequence: robot.reset() + separate joint position/velocity writes")
        print(f"Post-reset effort: cmd={EFFORT:.6g} applied={after_reset['applied']:.6g}")
        print(f"  joint_pos: {after_reset['q0']:.12g} -> {after_reset['q1']:.12g}")
        print(f"  joint_vel: {after_reset['qd0']:.12g} -> {after_reset['qd1']:.12g}")
        print(f"  delta_joint_pos={effort_dq:.12e} delta_joint_vel={effort_dqd:.12e}")
        print(f"Velocity test: cmd_vel={VELOCITY:.6g}")
        print(f"  joint_pos: {velocity['q0']:.12g} -> {velocity['q1']:.12g}")
        print(f"  delta_joint_pos={velocity_dq:.12e}")
        print(f"NEWTON_EFFORT_BUG_REPRODUCED: {reproduced}")


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
