#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
# /home/gtk/rj45_newton_insertion/scripts/06_ee_delta_check1.py
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Cross-check the production EE Jacobian against the offline RM75 chain."""

from __future__ import annotations

import argparse
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--gui", action="store_true")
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
import numpy as np

import rj45_newton.tasks.rj45_insert  # noqa: F401, E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


RM75_URDF_JOINT_ORIGINS = (
    ((0.0, 0.0, 0.2405), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.0), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, -0.256, 0.0), (1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.0), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, -0.21, 0.0), (1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.0), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, -0.1725, 0.0), (1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
)

LINK7_TO_PLUG_FIXED = (
    ((0.0, 0.0, 0.0), (0.0, 0.0, 1.5707963)),
    ((0.0, 0.0, 0.15), (1.5707963, 0.0, 0.0)),
)


def rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)))


def rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)))


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))


def transform_matrix(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0), rot=None) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = rot_z(rpy[2]) @ rot_y(rpy[1]) @ rot_x(rpy[0]) if rot is None else rot
    matrix[:3, 3] = xyz
    return matrix


def axis_angle_to_rot(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def quat_xyzw_to_rot(quat) -> np.ndarray:
    x, y, z, w = np.asarray(quat, dtype=float) / np.linalg.norm(quat)
    return np.array(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        )
    )


def analytic_plug_jacobian(base_mat: np.ndarray, qa) -> np.ndarray:
    matrix = np.asarray(base_mat, dtype=float).copy()
    z_axes = []
    p_joints = []
    for i, (xyz, rpy, axis) in enumerate(RM75_URDF_JOINT_ORIGINS):
        matrix = matrix @ transform_matrix(xyz, rpy=rpy)
        z_world = matrix[:3, :3] @ np.asarray(axis, dtype=float)
        z_axes.append(z_world / np.linalg.norm(z_world))
        p_joints.append(matrix[:3, 3].copy())
        matrix = matrix @ transform_matrix(rot=axis_angle_to_rot(axis, float(qa[i])))
    for xyz, rpy in LINK7_TO_PLUG_FIXED:
        matrix = matrix @ transform_matrix(xyz, rpy=rpy)
    p_ee = matrix[:3, 3]

    jacobian = np.zeros((6, 7))
    for i in range(7):
        jacobian[:3, i] = np.cross(z_axes[i], p_ee - p_joints[i])
        jacobian[3:, i] = z_axes[i]
    return jacobian


def skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))


def main() -> None:
    device = args_cli.device or "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        env.reset(seed=42)
        u = env.unwrapped
        robot = u.robot
        arm_ids = u._arm_joint_ids
        q = robot.data.joint_pos.torch[0, arm_ids].detach().cpu().numpy().astype(float)
        j_env = u._ee_jacobian()[0].detach().cpu().numpy().astype(float)

        root_pos = robot.data.root_pos_w.torch[0].detach().cpu().numpy().astype(float)
        root_quat = robot.data.root_quat_w.torch[0].detach().cpu().numpy().astype(float)
        base_mat = transform_matrix(root_pos, rot=quat_xyzw_to_rot(root_quat))
        j_analytic = analytic_plug_jacobian(base_mat, q)
        difference = j_env - j_analytic

        jv_diff = difference[:3, :7]
        jw_diff = difference[3:6, :7]
        max_abs_diff_jv = float(np.max(np.abs(jv_diff)))
        max_abs_diff_jw = float(np.max(np.abs(jw_diff)))

        # For a fixed tool offset dp, each column satisfies dJv_i = z_i x dp.
        axes = j_analytic[3:6, :7].T
        system = np.concatenate([skew(axis) for axis in axes], axis=0)
        rhs = np.concatenate([jv_diff[:, i] for i in range(7)])
        delta_p_fit, *_ = np.linalg.lstsq(system, rhs, rcond=None)
        model = np.column_stack([np.cross(axes[i], delta_p_fit) for i in range(7)])
        residual = jv_diff - model
        implied_per_column = np.stack([np.cross(jv_diff[:, i], axes[i]) for i in range(7)])

        np.set_printoptions(precision=8, suppress=True, linewidth=180)
        print(f"q_rad = {q}")
        print(f"root_pos_w = {root_pos}")
        print(f"root_quat_xyzw = {root_quat}")
        print("J_env =")
        print(j_env)
        print("J_analytic =")
        print(j_analytic)
        print("J_env_minus_J_analytic =")
        print(difference)
        print(f"max_abs_diff_Jw = {max_abs_diff_jw:.10e}")
        print(f"max_abs_diff_Jv = {max_abs_diff_jv:.10e}")
        print("delta_p_ee_min_norm_per_column_m =")
        print(implied_per_column)
        print(f"delta_p_ee_global_fit_m = {delta_p_fit}")
        print(f"max_abs_Jv_tool_offset_residual = {np.max(np.abs(residual)):.10e}")
        print(f"rms_Jv_tool_offset_residual = {np.sqrt(np.mean(residual**2)):.10e}")
    finally:
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
