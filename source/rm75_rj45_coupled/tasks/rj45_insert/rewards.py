# Local references:
# /home/gtk/Downloads/CODEX_RM75_RJ45_MJWARP_VBD_COUPLED_RL_BUILD_v2_VERIFIED.md
# /home/gtk/rj45_newton_insertion/source/rj45_newton/tasks/rj45_insert/rj45_insert_rewards.py
"""Reach/preinsert and privileged-geometry insertion reward terms."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .constants import CAVITY_DEPTH_REWARD_SIGMA_M, CAVITY_DEPTH_TARGET_M
from .rewards_v2 import (
    compute_lateral_centering_reward,
    compute_depth_lateral_coupled_reward,
    compute_progressive_lateral_penalty,
)


@dataclass(frozen=True)
class StageRRewardWeights:
    position: float = 4.0
    axis: float = 1.0
    success: float = 10.0
    action: float = 0.01
    action_rate: float = 0.02
    joint_limit: float = 1.0
    cable_tension: float = 0.02
    cable_curvature: float = 0.05


@dataclass(frozen=True)
class StageIRewardWeights:
    # Match the reward scale proven in /home/gtk/rj45_newton_insertion while
    # retaining the coupled task's force, torque, cable, and action penalties.
    keypoint: float = 0.15
    lateral_position: float = 0.75
    axis: float = 0.5
    depth: float = 4.0
    depth_progress: float = 50.0
    depth_hold: float = 0.75
    success: float = 10.0
    action: float = 0.01
    action_rate: float = 0.02
    force: float = 0.02
    torque: float = 0.02
    lateral_boundary: float = 200.0
    far_from_entrance: float = 0.3
    overshoot: float = 4.0
    cable_tension: float = 0.02
    cable_curvature: float = 0.05


def compute_stage_r_reward(
    *,
    position_error: torch.Tensor,
    axis_error: torch.Tensor,
    success: torch.Tensor,
    action: torch.Tensor,
    previous_action: torch.Tensor,
    joint_limit_violation: torch.Tensor,
    cable_tension: torch.Tensor,
    cable_max_curvature: torch.Tensor,
    tension_limit: float,
    curvature_limit: float,
    weights: StageRRewardWeights = StageRRewardWeights(),
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return total and individually loggable reward terms."""
    terms = {
        "position": weights.position * torch.exp(-20.0 * position_error),
        "axis": weights.axis * torch.exp(-5.0 * axis_error),
        "success": weights.success * success.float(),
        "action": -weights.action * torch.sum(action.square(), dim=-1),
        "action_rate": -weights.action_rate * torch.sum((action - previous_action).square(), dim=-1),
        "joint_limit": -weights.joint_limit * joint_limit_violation.float(),
        "cable_tension": -weights.cable_tension * torch.relu(cable_tension - tension_limit).square(),
        "cable_curvature": -weights.cable_curvature
        * (
            torch.relu(cable_max_curvature - curvature_limit)
            / max(curvature_limit, 1.0e-6)
        ).square(),
    }
    total = torch.stack(tuple(terms.values()), dim=0).sum(dim=0)
    terms["total"] = total
    return total, terms


def compute_stage_i_reward(
    *,
    keypoint_distance: torch.Tensor,
    axis_error: torch.Tensor,
    insertion_depth: torch.Tensor,
    lateral_error: torch.Tensor,
    success: torch.Tensor,
    through_bottom: torch.Tensor,
    action: torch.Tensor,
    previous_action: torch.Tensor,
    wrist_force_norm: torch.Tensor,
    wrist_torque_norm: torch.Tensor,
    cable_tension: torch.Tensor,
    cable_max_curvature: torch.Tensor,
    usable_depth_m: float,
    total_depth_m: float,
    lateral_limit_m: float,
    force_limit_n: float,
    torque_limit_nm: float,
    tension_limit_n: float,
    curvature_limit_rad_m: float,
    target_depth_m: float = CAVITY_DEPTH_TARGET_M,
    depth_sigma_m: float = CAVITY_DEPTH_REWARD_SIGMA_M,
    lateral_ready_m: float = 0.0015,
    lateral_reward_sigma_m: float = 0.0015,
    depth_progress_delta_m: torch.Tensor | None = None,
    depth_progress_cap_m: float = 0.0005,
    depth_hold_min_m: float = 0.008,
    depth_hold_max_m: float = 0.0105,
    axis_proximity_scale_m: float = 0.020,
    far_from_entrance_threshold_m: float = 0.020,
    weights: StageIRewardWeights = StageIRewardWeights(),
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Dense insertion reward computed from simulator-truth geometry.

    Positive reward is gated by the measured entrance bounds and physical
    through-bottom threshold.  Depth shaping peaks at the official Newton
    asset's canonical mated pose instead of increasing toward penetration.
    """
    if (
        depth_sigma_m <= 0.0
        or lateral_ready_m <= 0.0
        or lateral_reward_sigma_m <= 0.0
        or depth_progress_cap_m <= 0.0
        or depth_hold_min_m < 0.0
        or depth_hold_max_m <= depth_hold_min_m
        or axis_proximity_scale_m <= 0.0
        or far_from_entrance_threshold_m < 0.0
    ):
        raise ValueError("Insertion reward scales and hold band must be valid")
    if not 0.0 < target_depth_m <= usable_depth_m < total_depth_m:
        raise ValueError("Expected 0 < target_depth <= usable_depth < total_depth")
    if depth_progress_delta_m is not None and depth_progress_delta_m.shape != insertion_depth.shape:
        raise ValueError("depth_progress_delta_m must match insertion_depth")

    in_bounds = lateral_error < lateral_limit_m
    lateral_ready = lateral_error <= lateral_ready_m
    lateral_excess = torch.relu(lateral_error - lateral_limit_m)
    positive_mask = (
        in_bounds & (insertion_depth < total_depth_m) & (~through_bottom)
    ).float()
    alignment_factor = torch.exp(-axis_error / 0.2617993877991494)
    # Above the entrance, good orientation must fade with distance instead of
    # becoming a stationary reward-hacking solution.
    entrance_proximity = torch.exp(
        -torch.relu(-insertion_depth) / axis_proximity_scale_m
    )
    depth_bell = torch.exp(
        -((insertion_depth - target_depth_m).square()) / (depth_sigma_m**2)
    )
    # The target-depth Gaussian is effectively flat near the mouth.  Add the
    # old project's capped 0->2 depth ramp before the target so PPO receives a
    # useful insertion gradient, while the Gaussian remains the sole signal
    # after the physically measured target depth.
    progress_ratio = torch.clamp(insertion_depth / target_depth_m, min=0.0, max=1.0)
    depth_ramp_reward = 2.0 * progress_ratio
    depth_bell_reward = weights.depth * depth_bell
    depth_reward = torch.where(
        insertion_depth < target_depth_m,
        torch.maximum(depth_ramp_reward, depth_bell_reward),
        depth_bell_reward,
    )
    depth_reward = depth_reward * (insertion_depth > 0.0).float()
    if depth_progress_delta_m is None:
        depth_progress_reward = torch.zeros_like(insertion_depth)
    else:
        depth_progress_reward = weights.depth_progress * torch.clamp(
            depth_progress_delta_m,
            min=0.0,
            max=depth_progress_cap_m,
        )
    # V2 Rewards: Strong center attraction + depth-lateral coupling
    lateral_centering = compute_lateral_centering_reward(lateral_error, weight=20.0)
    depth_coupled = compute_depth_lateral_coupled_reward(
        insertion_depth, lateral_error, depth_weight=100.0
    )
    lateral_penalty = compute_progressive_lateral_penalty(lateral_error)

    terms = {
        "keypoint": weights.keypoint * torch.exp(-5.0 * keypoint_distance) * positive_mask,
        # V2: Replace lateral_position with strong centering reward
        "lateral_centering": lateral_centering * positive_mask,
        # V2: Depth-lateral coupling replaces separate depth reward
        "depth_coupled": depth_coupled * alignment_factor * positive_mask,
        "axis": weights.axis * alignment_factor * entrance_proximity * positive_mask,
        "depth": depth_reward * alignment_factor * lateral_ready.float() * positive_mask,
        "depth_progress": depth_progress_reward
        * (insertion_depth > 0.0).float()
        * lateral_ready.float()
        * positive_mask,
        "depth_hold": weights.depth_hold
        * (insertion_depth >= depth_hold_min_m).float()
        * (insertion_depth <= depth_hold_max_m).float()
        * (axis_error <= 0.05).float()
        * lateral_ready.float()
        * positive_mask,
        "success": weights.success * success.float() * positive_mask,
        "action": -weights.action * torch.sum(action.square(), dim=-1),
        "action_rate": -weights.action_rate * torch.sum((action - previous_action).square(), dim=-1),
        "force": -weights.force * torch.relu(wrist_force_norm - force_limit_n).square(),
        "torque": -weights.torque * torch.relu(wrist_torque_norm - torque_limit_nm).square(),
        # V2: Replace lateral_boundary with progressive penalty
        "lateral_penalty": lateral_penalty,
        "far_from_entrance": -weights.far_from_entrance
        * torch.relu(-insertion_depth - far_from_entrance_threshold_m),
        "overshoot": -weights.overshoot * torch.relu(insertion_depth - usable_depth_m) / (
            total_depth_m - usable_depth_m
        ),
        "cable_tension": -weights.cable_tension
        * torch.relu(cable_tension - tension_limit_n).square(),
        "cable_curvature": -weights.cable_curvature
        * (
            torch.relu(cable_max_curvature - curvature_limit_rad_m)
            / max(curvature_limit_rad_m, 1.0e-6)
        ).square(),
    }
    total = torch.stack(tuple(terms.values()), dim=0).sum(dim=0)
    terms["total"] = total
    return total, terms
