# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/reinforcement-learning/training_guide.md
# /home/gtk/Downloads/CODEX_RM75_RJ45_MJWARP_VBD_COUPLED_RL_BUILD_v2_VERIFIED.md
# /home/gtk/rj45_newton_insertion/source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py
"""GPU-batched reset curriculum and privileged Cartesian teacher utilities."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import torch

from .constants import (
    PREINSERT_DISTANCE_ABOVE_SOCKET_M,
    RESET_DISTANCE_ABOVE_SOCKET_M,
    RESET_DISTANCE_MAX_ABOVE_SOCKET_M,
    RESET_LATERAL_MAX_M,
)


class CurriculumStage(IntEnum):
    """Fixed solver topology with progressively harder reset distributions."""

    REACH = 0
    PREINSERT = 1
    INSERTION = 2


@dataclass(frozen=True)
class ResetDistribution:
    """Bounds are expressed in the socket frame, where +Z points outward."""

    height_min_m: float
    height_max_m: float
    lateral_max_m: float
    rotation_max_rad: float
    insertion_depth_min_m: float = 0.0
    insertion_depth_max_m: float = 0.0


RESET_DISTRIBUTIONS = {
    CurriculumStage.REACH: ResetDistribution(
        height_min_m=RESET_DISTANCE_ABOVE_SOCKET_M,
        height_max_m=RESET_DISTANCE_MAX_ABOVE_SOCKET_M,
        lateral_max_m=RESET_LATERAL_MAX_M,
        rotation_max_rad=0.08726646259971647,
    ),
    CurriculumStage.PREINSERT: ResetDistribution(
        height_min_m=PREINSERT_DISTANCE_ABOVE_SOCKET_M,
        height_max_m=RESET_DISTANCE_ABOVE_SOCKET_M,
        lateral_max_m=0.010,
        rotation_max_rad=0.05235987755982989,
    ),
    CurriculumStage.INSERTION: ResetDistribution(
        height_min_m=0.000,
        height_max_m=0.030,
        lateral_max_m=0.005,
        rotation_max_rad=0.08726646259971647,
        insertion_depth_min_m=0.0,
        insertion_depth_max_m=0.005,
    ),
}


def sample_reset_offsets(
    *,
    num_samples: int,
    stage: CurriculumStage,
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample socket-frame position/rotation-vector offsets for reset IK."""
    if num_samples < 0:
        raise ValueError("num_samples must be non-negative")
    cfg = RESET_DISTRIBUTIONS[CurriculumStage(stage)]
    random = torch.rand((num_samples, 5), device=device, generator=generator)
    lateral = (2.0 * random[:, :2] - 1.0) * cfg.lateral_max_m
    height = cfg.height_min_m + random[:, 2:3] * (cfg.height_max_m - cfg.height_min_m)
    if cfg.insertion_depth_max_m > 0.0:
        depth = cfg.insertion_depth_min_m + random[:, 3:4] * (
            cfg.insertion_depth_max_m - cfg.insertion_depth_min_m
        )
        height = height - depth
    position_offset = torch.cat((lateral, height), dim=-1)
    rotation_xy = (2.0 * random[:, 3:5] - 1.0) * cfg.rotation_max_rad
    rotation_offset = torch.cat((rotation_xy, torch.zeros_like(rotation_xy[:, :1])), dim=-1)
    return position_offset, rotation_offset


def privileged_teacher_action(
    *,
    clean_position_error: torch.Tensor,
    clean_rotation_error: torch.Tensor,
    insertion_axis: torch.Tensor,
    position_action_scale_m: float,
    rotation_action_scale_rad: float,
    max_insertion_step_m: float = 0.00025,
) -> torch.Tensor:
    """Create a deterministic geometry teacher for smoke/evaluation only.

    PPO never receives this action as an observation.  The helper supplies a
    reproducible scripted trajectory for validating that reset, reward,
    success, and collision logic can complete an insertion.
    """
    if clean_position_error.shape[-1] != 3 or clean_rotation_error.shape[-1] != 3:
        raise ValueError("Privileged teacher expects batched 3D position and rotation errors")
    if insertion_axis.shape != clean_position_error.shape:
        raise ValueError("insertion_axis must match clean_position_error")
    if position_action_scale_m <= 0.0 or rotation_action_scale_rad <= 0.0:
        raise ValueError("Action scales must be positive")

    axis = insertion_axis / torch.clamp(torch.linalg.norm(insertion_axis, dim=-1, keepdim=True), min=1.0e-9)
    axial_error = torch.sum(clean_position_error * axis, dim=-1, keepdim=True)
    lateral_error = clean_position_error - axial_error * axis
    lateral_ready = torch.linalg.norm(lateral_error, dim=-1, keepdim=True) < 0.0015
    rotation_ready = torch.linalg.norm(clean_rotation_error, dim=-1, keepdim=True) < 0.04
    requested_axial_step = torch.clamp(
        axial_error,
        -max_insertion_step_m,
        max_insertion_step_m,
    )
    gated_axial_step = torch.where(
        lateral_ready & rotation_ready | (axial_error < 0.0),
        requested_axial_step,
        torch.zeros_like(requested_axial_step),
    )
    position_step = lateral_error + gated_axial_step * axis
    action = torch.cat(
        (
            position_step / position_action_scale_m,
            clean_rotation_error / rotation_action_scale_rad,
        ),
        dim=-1,
    )
    return torch.clamp(action, -1.0, 1.0)
