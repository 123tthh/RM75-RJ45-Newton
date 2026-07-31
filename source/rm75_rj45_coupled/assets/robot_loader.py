# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/import_urdf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_setup/asset_structure.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_tips.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_python.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/mjwarp-solver.md

"""Load the plug-free RM75 URDF and resolve all indices from installed-model labels."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import newton
import numpy as np


ARM_JOINT_PATTERN = re.compile(r"joint_([1-7])$")
GRIPPER_JOINT_PATTERN = re.compile(r"4C2_Joint([1-6])$")
DEFAULT_EFFORT_LIMITS = (60.0, 60.0, 30.0, 30.0, 10.0, 10.0, 10.0)
DEFAULT_VELOCITY_LIMITS = (math.pi, math.pi, 1.25 * math.pi, 1.25 * math.pi, 1.25 * math.pi, 1.25 * math.pi, 1.25 * math.pi)
DEFAULT_ARMATURES = (0.01, 0.01, 0.005, 0.005, 0.001, 0.001, 0.001)


@dataclass(frozen=True)
class Rm75ModelIndices:
    arm_joint_ids: tuple[int, ...]
    arm_q_indices: tuple[int, ...]
    arm_qd_indices: tuple[int, ...]
    tool_body_id: int
    mount_body_id: int
    arm_joint_labels: tuple[str, ...]
    gripper_joint_ids: tuple[int, ...]
    gripper_q_indices: tuple[int, ...]
    gripper_qd_indices: tuple[int, ...]
    gripper_joint_labels: tuple[str, ...]


def label_leaf(label: str) -> str:
    return str(label).rsplit("/", 1)[-1]


def add_runtime_robot(builder: newton.ModelBuilder, urdf_path: str | Path) -> None:
    """Add the runtime URDF with a fixed base and explicit position/velocity actuation."""
    builder.add_urdf(
        str(Path(urdf_path).resolve()),
        floating=False,
        collapse_fixed_joints=False,
        force_position_velocity_actuation=True,
    )


def resolve_rm75_indices(model: newton.Model) -> Rm75ModelIndices:
    """Resolve the seven arm joints and tool frames without assuming numeric ordering."""
    numbered_joints: list[tuple[int, int, str]] = []
    for joint_id, label in enumerate(model.joint_label):
        leaf = label_leaf(label)
        match = ARM_JOINT_PATTERN.search(leaf)
        if match:
            numbered_joints.append((int(match.group(1)), joint_id, str(label)))
    numbered_joints.sort()
    if [number for number, _, _ in numbered_joints] != list(range(1, 8)):
        raise RuntimeError(f"Could not resolve exactly J1-J7 from labels: {numbered_joints}")

    q_start = model.joint_q_start.numpy()
    qd_start = model.joint_qd_start.numpy()
    arm_joint_ids = tuple(joint_id for _, joint_id, _ in numbered_joints)
    arm_q_indices = tuple(int(q_start[joint_id]) for joint_id in arm_joint_ids)
    arm_qd_indices = tuple(int(qd_start[joint_id]) for joint_id in arm_joint_ids)
    if len(set(arm_q_indices)) != 7 or len(set(arm_qd_indices)) != 7:
        raise RuntimeError("RM75 arm joints are not seven independent one-DoF joints")

    numbered_gripper_joints: list[tuple[int, int, str]] = []
    for joint_id, label in enumerate(model.joint_label):
        leaf = label_leaf(label)
        match = GRIPPER_JOINT_PATTERN.fullmatch(leaf)
        if match:
            numbered_gripper_joints.append((int(match.group(1)), joint_id, str(label)))
    numbered_gripper_joints.sort()
    if [number for number, _, _ in numbered_gripper_joints] != list(range(1, 7)):
        raise RuntimeError(f"Could not resolve exactly EG2-4C2 J1-J6 from labels: {numbered_gripper_joints}")
    gripper_joint_ids = tuple(joint_id for _, joint_id, _ in numbered_gripper_joints)
    gripper_q_indices = tuple(int(q_start[joint_id]) for joint_id in gripper_joint_ids)
    gripper_qd_indices = tuple(int(qd_start[joint_id]) for joint_id in gripper_joint_ids)
    if len(set(gripper_q_indices)) != 6 or len(set(gripper_qd_indices)) != 6:
        raise RuntimeError("EG2-4C2 joints are not six one-DoF joints")

    body_by_leaf = {label_leaf(label): index for index, label in enumerate(model.body_label)}
    for required in ("4C2_baselink", "rj45_mount"):
        if required not in body_by_leaf:
            raise RuntimeError(f"Missing required runtime body label {required!r}")
    return Rm75ModelIndices(
        arm_joint_ids=arm_joint_ids,
        arm_q_indices=arm_q_indices,
        arm_qd_indices=arm_qd_indices,
        tool_body_id=body_by_leaf["4C2_baselink"],
        mount_body_id=body_by_leaf["rj45_mount"],
        arm_joint_labels=tuple(label for _, _, label in numbered_joints),
        gripper_joint_ids=gripper_joint_ids,
        gripper_q_indices=gripper_q_indices,
        gripper_qd_indices=gripper_qd_indices,
        gripper_joint_labels=tuple(label for _, _, label in numbered_gripper_joints),
    )


def configure_position_pd(
    model: newton.Model,
    indices: Rm75ModelIndices,
    *,
    stiffness: float = 120.0,
    damping: float = 12.0,
    effort_limits: tuple[float, ...] = DEFAULT_EFFORT_LIMITS,
    velocity_limits: tuple[float, ...] = DEFAULT_VELOCITY_LIMITS,
    armatures: tuple[float, ...] = DEFAULT_ARMATURES,
) -> None:
    """Configure the installed Newton position/velocity target arrays explicitly."""
    if len(effort_limits) != 7 or len(velocity_limits) != 7 or len(armatures) != 7:
        raise ValueError("RM75 effort, velocity, and armature vectors must contain seven values")
    if not all(math.isfinite(value) and value > 0.0 for value in (*effort_limits, *velocity_limits)):
        raise ValueError("RM75 actuator limits must be finite and positive")
    if not all(math.isfinite(value) and value > 0.0 for value in armatures):
        raise ValueError("RM75 armatures must be finite and positive")
    if not math.isfinite(stiffness) or stiffness <= 0.0 or not math.isfinite(damping) or damping < 0.0:
        raise ValueError("RM75 PD gains must be finite, with stiffness > 0 and damping >= 0")

    target_ke = model.joint_target_ke.numpy()
    target_kd = model.joint_target_kd.numpy()
    target_mode = model.joint_target_mode.numpy()
    effort = model.joint_effort_limit.numpy()
    velocity = model.joint_velocity_limit.numpy()
    armature = model.joint_armature.numpy()
    for arm_index, qd_index in enumerate(indices.arm_qd_indices):
        target_ke[qd_index] = stiffness
        target_kd[qd_index] = damping
        target_mode[qd_index] = int(newton.JointTargetMode.POSITION_VELOCITY)
        effort[qd_index] = effort_limits[arm_index]
        velocity[qd_index] = velocity_limits[arm_index]
        armature[qd_index] = armatures[arm_index]
    if not all(np.isfinite(array).all() for array in (target_ke, target_kd, effort, velocity, armature)):
        raise FloatingPointError("Non-finite actuator configuration")
    model.joint_target_ke.assign(target_ke)
    model.joint_target_kd.assign(target_kd)
    model.joint_target_mode.assign(target_mode)
    model.joint_effort_limit.assign(effort)
    model.joint_velocity_limit.assign(velocity)
    model.joint_armature.assign(armature)


def configure_gripper_pd(
    model: newton.Model,
    indices: Rm75ModelIndices,
    *,
    stiffness: float = 8.0,
    damping: float = 0.35,
    effort_limit: float = 1.0,
    velocity_limit: float = 1.0,
) -> None:
    """Drive the independent EG2-4C2 joint; Newton's URDF mimic constraints synchronize J2-J6."""
    values = (stiffness, damping, effort_limit, velocity_limit)
    if not all(math.isfinite(value) and value >= 0.0 for value in values):
        raise ValueError("EG2-4C2 actuator parameters must be finite and non-negative")
    if stiffness <= 0.0 or effort_limit <= 0.0 or velocity_limit <= 0.0:
        raise ValueError("EG2-4C2 stiffness, effort limit, and velocity limit must be positive")

    leader_qd_index = indices.gripper_qd_indices[0]
    target_ke = model.joint_target_ke.numpy()
    target_kd = model.joint_target_kd.numpy()
    target_mode = model.joint_target_mode.numpy()
    effort = model.joint_effort_limit.numpy()
    velocity = model.joint_velocity_limit.numpy()
    target_ke[leader_qd_index] = stiffness
    target_kd[leader_qd_index] = damping
    target_mode[leader_qd_index] = int(newton.JointTargetMode.POSITION_VELOCITY)
    effort[leader_qd_index] = effort_limit
    velocity[leader_qd_index] = velocity_limit
    model.joint_target_ke.assign(target_ke)
    model.joint_target_kd.assign(target_kd)
    model.joint_target_mode.assign(target_mode)
    model.joint_effort_limit.assign(effort)
    model.joint_velocity_limit.assign(velocity)
