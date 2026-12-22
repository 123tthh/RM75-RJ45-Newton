#!/usr/bin/env python3
# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/import_urdf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_python.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/reinforcement-learning/training_guide.md
# /home/gtk/rj45_newton_insertion/scripts/44_offline_ik_pre_insert.py
"""Build verified current-asset joint anchors 35--200 mm above the socket."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import newton
import numpy as np
import warp as wp

from rm75_rj45_coupled.assets.robot_loader import resolve_rm75_indices
from rm75_rj45_coupled.tasks.rj45_insert.constants import ARM_JOINT_LIMITS_DEG, PRE_INSERT_POSE_RAD


GRIPPER_GRASP_RAD = 0.19
GRIPPER_MIMIC_MULTIPLIERS = (1.0, 1.0, -1.0, -1.0, 1.0, 1.0)
# The predecessor training environment deliberately moved the robot 150 mm
# toward the fixture.  Preserve that reachable workspace in the new task.
ROBOT_WORLD_POS_M = (0.0, -0.15, 0.7620000005146526)
ROBOT_WORLD_QUAT_XYZW = (0.0, 0.0, 0.7071067932881645, -0.7071067690849303)
PLUG_WORLD_POS_ZERO_Q_M = (2.389999810978204e-06, -0.15, 1.8010000005101798)
PLUG_WORLD_QUAT_ZERO_Q_XYZW = (
    5.495323678676594e-16,
    0.7071067932730949,
    0.7071067691000004,
    -3.925228362908124e-16,
)
PREINSERT_HEIGHT_M = 0.010
# Must agree with ``scene_assets.SOCKET_MOUTH_POSITION_M``.
SOCKET_MOUTH_W_M = (-0.0089489848066789, -0.5000909279557826, 0.7874999996)


def quat_conjugate(quat: np.ndarray) -> np.ndarray:
    return np.asarray((-quat[0], -quat[1], -quat[2], quat[3]), dtype=np.float64)


def quat_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    xyz = left[3] * right[:3] + right[3] * left[:3] + np.cross(left[:3], right[:3])
    scalar = left[3] * right[3] - np.dot(left[:3], right[:3])
    result = np.asarray((*xyz, scalar), dtype=np.float64)
    return result / np.linalg.norm(result)


def quat_rotate(quat: np.ndarray, vector: np.ndarray) -> np.ndarray:
    xyz = quat[:3]
    return vector + 2.0 * (quat[3] * np.cross(xyz, vector) + np.cross(xyz, np.cross(xyz, vector)))


def transform_inverse(transform: np.ndarray) -> np.ndarray:
    quat_inv = quat_conjugate(transform[3:7])
    return np.asarray((*quat_rotate(quat_inv, -transform[:3]), *quat_inv), dtype=np.float64)


def transform_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.asarray(
        (
            *(left[:3] + quat_rotate(left[3:7], right[:3])),
            *quat_multiply(left[3:7], right[3:7]),
        ),
        dtype=np.float64,
    )


def rotation_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    error = quat_multiply(target, quat_conjugate(current))
    if error[3] < 0.0:
        error = -error
    xyz_norm = float(np.linalg.norm(error[:3]))
    if xyz_norm < 1.0e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(xyz_norm, float(np.clip(error[3], -1.0, 1.0)))
    return error[:3] * (angle / xyz_norm)


class CurrentAssetFk:
    """Finite-difference FK against the exact runtime URDF."""

    def __init__(self, robot: Path, device: str):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_urdf(
            str(robot.resolve()),
            xform=wp.transform(ROBOT_WORLD_POS_M, wp.quat(*ROBOT_WORLD_QUAT_XYZW)),
            floating=False,
            collapse_fixed_joints=False,
            force_position_velocity_actuation=True,
            override_root_xform=True,
        )
        self.model = builder.finalize(device)
        self.indices = resolve_rm75_indices(self.model)
        self.q_template = self.model.joint_q.numpy().copy()
        for q_index, multiplier in zip(
            self.indices.gripper_q_indices,
            GRIPPER_MIMIC_MULTIPLIERS,
            strict=True,
        ):
            self.q_template[q_index] = multiplier * GRIPPER_GRASP_RAD

        mount_zero = self.mount_pose(np.zeros(7, dtype=np.float64))
        plug_zero = np.asarray((*PLUG_WORLD_POS_ZERO_Q_M, *PLUG_WORLD_QUAT_ZERO_Q_XYZW), dtype=np.float64)
        self.mount_to_plug = transform_multiply(transform_inverse(mount_zero), plug_zero)

    def mount_pose(self, arm_q: np.ndarray) -> np.ndarray:
        q = self.q_template.copy()
        q[list(self.indices.arm_q_indices)] = arm_q
        self.model.joint_q.assign(q)
        self.model.joint_qd.zero_()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.model)
        return self.model.body_q.numpy()[self.indices.mount_body_id].astype(np.float64)

    def plug_pose(self, arm_q: np.ndarray) -> np.ndarray:
        return transform_multiply(self.mount_pose(arm_q), self.mount_to_plug)

    def jacobian(self, arm_q: np.ndarray, epsilon: float = 1.0e-5) -> np.ndarray:
        jacobian = np.zeros((6, 7), dtype=np.float64)
        for joint in range(7):
            plus = arm_q.copy()
            minus = arm_q.copy()
            plus[joint] += epsilon
            minus[joint] -= epsilon
            plus_pose = self.plug_pose(plus)
            minus_pose = self.plug_pose(minus)
            jacobian[:3, joint] = (plus_pose[:3] - minus_pose[:3]) / (2.0 * epsilon)
            jacobian[3:, joint] = rotation_error(minus_pose[3:7], plus_pose[3:7]) / (2.0 * epsilon)
        return jacobian


def solve_anchor(
    fk: CurrentAssetFk,
    *,
    seed: np.ndarray,
    target_position: np.ndarray,
    target_quaternion: np.ndarray,
    max_iterations: int,
) -> tuple[np.ndarray, dict]:
    limits = np.radians(np.asarray(ARM_JOINT_LIMITS_DEG, dtype=np.float64))
    q = np.asarray(seed, dtype=np.float64).copy()
    for iteration in range(max_iterations):
        pose = fk.plug_pose(q)
        position_error = target_position - pose[:3]
        orientation_error = rotation_error(pose[3:7], target_quaternion)
        if np.linalg.norm(position_error) < 2.5e-4 and np.linalg.norm(orientation_error) < math.radians(0.25):
            break
        jacobian = fk.jacobian(q)
        weighted_jacobian = jacobian.copy()
        weighted_error = np.concatenate((position_error, orientation_error))
        weighted_jacobian[3:] *= 0.35
        weighted_error[3:] *= 0.35
        damping = 2.0e-3 if np.linalg.norm(position_error) < 0.05 else 1.0e-2
        delta = weighted_jacobian.T @ np.linalg.solve(
            weighted_jacobian @ weighted_jacobian.T + damping * np.eye(6),
            weighted_error,
        )
        q = np.clip(q + np.clip(delta, -0.05, 0.05), limits[:, 0], limits[:, 1])

    pose = fk.plug_pose(q)
    position_error = float(np.linalg.norm(target_position - pose[:3]))
    orientation_error_rad = float(np.linalg.norm(rotation_error(pose[3:7], target_quaternion)))
    result = {
        "joint_position_rad": q.tolist(),
        "target_position_w_m": target_position.tolist(),
        "actual_position_w_m": pose[:3].tolist(),
        "position_error_m": position_error,
        "orientation_error_deg": math.degrees(orientation_error_rad),
        "iterations": iteration + 1,
        "passed": position_error < 1.0e-3 and orientation_error_rad < math.radians(1.0),
    }
    return q, result


def _joint_health(fk: CurrentAssetFk, arm_q: np.ndarray) -> tuple[float, float]:
    """Return Jacobian conditioning and normalized nearest-limit margin."""
    singular_values = np.linalg.svd(fk.jacobian(arm_q), compute_uv=False)
    condition_number = float(singular_values[0] / max(singular_values[-1], 1.0e-9))
    limits = np.radians(np.asarray(ARM_JOINT_LIMITS_DEG, dtype=np.float64))
    span = limits[:, 1] - limits[:, 0]
    margin = np.minimum(arm_q - limits[:, 0], limits[:, 1] - arm_q) / span
    return condition_number, float(np.min(margin))


def solve_preinsert_with_health(
    fk: CurrentAssetFk,
    *,
    seed: np.ndarray,
    target_position: np.ndarray,
    target_quaternion: np.ndarray,
    max_iterations: int,
    candidate_count: int,
) -> tuple[np.ndarray, dict]:
    """Choose a pose-accurate preinsert solution with healthy kinematics.

    The target has redundant seven-DOF solutions.  Multi-start selection avoids
    accepting the first J4--J6 flip merely because it satisfies Cartesian IK.
    Candidates are first required to meet the existing pose tolerances, then
    ranked by low log-condition number and generous joint-limit margin.
    """
    if candidate_count < 1:
        raise ValueError("candidate_count must be positive")
    limits = np.radians(np.asarray(ARM_JOINT_LIMITS_DEG, dtype=np.float64))
    rng = np.random.default_rng(20260727)
    seeds = [np.asarray(seed, dtype=np.float64)]
    # A broad but centered bank searches both sides of the redundant wrist
    # configuration without starting at hard joint limits.
    joint_spread = np.asarray((0.35, 0.50, 0.50, 0.65, 0.50, 0.50, 0.80))
    for _ in range(candidate_count - 1):
        trial = seed + rng.normal(loc=0.0, scale=joint_spread)
        seeds.append(np.clip(trial, limits[:, 0] + 0.02, limits[:, 1] - 0.02))

    candidates: list[tuple[np.ndarray, dict, float, float]] = []
    for candidate_seed in seeds:
        arm_q, record = solve_anchor(
            fk,
            seed=candidate_seed,
            target_position=target_position,
            target_quaternion=target_quaternion,
            max_iterations=max_iterations,
        )
        condition_number, joint_margin = _joint_health(fk, arm_q)
        candidates.append((arm_q, record, condition_number, joint_margin))

    valid = [candidate for candidate in candidates if candidate[1]["passed"]]
    pool = valid if valid else candidates
    # The margin term prevents a low-condition solution parked on a joint stop.
    best = min(pool, key=lambda item: math.log(max(item[2], 1.0)) + 0.10 / max(item[3], 1.0e-4))
    arm_q, record, condition_number, joint_margin = best
    record.update(
        {
            "jacobian_condition_number": condition_number,
            "joint_min_margin_fraction": joint_margin,
            "health_candidate_count": candidate_count,
            "health_valid_candidate_count": len(valid),
        }
    )
    return arm_q, record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot",
        type=Path,
        default=Path("assets/runtime/robot/rm75_gripper_no_plug.urdf"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("assets/runtime/rl/reset_anchors.json"),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-iterations", type=int, default=250)
    parser.add_argument(
        "--socket-mouth-w-m",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="Override the socket mouth only for a separate anchor-IK branch.",
    )
    parser.add_argument(
        "--preinsert-xy-offset-m",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        default=(0.0, 0.0),
        help=(
            "Apply this world-XY offset only to preinsert_10mm.  Use a "
            "separate output file to evaluate an arm-side cavity bias branch "
            "without changing the baseline reset anchor."
        ),
    )
    parser.add_argument(
        "--preinsert-health-candidates",
        type=int,
        default=16,
        help="Number of redundant preinsert IK candidates to rank by conditioning.",
    )
    args = parser.parse_args()

    fk = CurrentAssetFk(args.robot, args.device)
    predecessor_preinsert_q = np.asarray(PRE_INSERT_POSE_RAD, dtype=np.float64)
    predecessor_preinsert_pose = fk.plug_pose(predecessor_preinsert_q)
    socket_mouth = np.asarray(
        args.socket_mouth_w_m if args.socket_mouth_w_m is not None else SOCKET_MOUTH_W_M,
        dtype=np.float64,
    )
    preinsert_xy_offset = np.asarray(args.preinsert_xy_offset_m, dtype=np.float64)
    target_quaternion = predecessor_preinsert_pose[3:7]
    preinsert_q, preinsert_record = solve_preinsert_with_health(
        fk,
        seed=predecessor_preinsert_q,
        target_position=socket_mouth
        + np.asarray((*preinsert_xy_offset, PREINSERT_HEIGHT_M), dtype=np.float64),
        target_quaternion=target_quaternion,
        max_iterations=args.max_iterations,
        candidate_count=args.preinsert_health_candidates,
    )

    target_offsets = {
        "preinsert_35mm": (0.000, 0.000, 0.035),
        "reach_100mm": (0.000, 0.000, 0.100),
        "reach_diagonal_150mm": (0.030, -0.025, 0.150),
        "reach_diagonal_200mm": (-0.040, 0.030, 0.200),
    }
    # The environment reads every reset pose from ``anchors``; retain the
    # duplicate diagnostic record above, but also make the 10 mm terminal
    # preinsert pose available to the insertion-stage reset bank.
    anchors = {"preinsert_10mm": preinsert_record}
    seed = preinsert_q
    for name, offset in target_offsets.items():
        target = socket_mouth + np.asarray(offset, dtype=np.float64)
        seed, anchors[name] = solve_anchor(
            fk,
            seed=seed,
            target_position=target,
            target_quaternion=target_quaternion,
            max_iterations=args.max_iterations,
        )

    payload = {
        "robot_urdf": str(args.robot.resolve()),
        "robot_world_position_w_m": list(ROBOT_WORLD_POS_M),
        "socket_mouth_w_m_from_upright_socket_mesh": socket_mouth.tolist(),
        "preinsert_xy_offset_m": preinsert_xy_offset.tolist(),
        "predecessor_preinsert_joint_position_rad": predecessor_preinsert_q.tolist(),
        "predecessor_preinsert_plug_position_w_m": predecessor_preinsert_pose[:3].tolist(),
        "current_asset_preinsert_10mm": preinsert_record,
        "target_plug_quaternion_xyzw": target_quaternion.tolist(),
        "anchors": anchors,
        "passed": preinsert_record["passed"] and all(record["passed"] for record in anchors.values()),
    }
    print(json.dumps(payload, indent=2))
    if not payload["passed"]:
        raise SystemExit(2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
