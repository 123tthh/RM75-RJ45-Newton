# 本地文档参考：
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""面向并行环境的 Factory 风格 RJ45 插入奖励计算。"""

from __future__ import annotations

from dataclasses import dataclass
import torch

from .constants import (
    CAVITY_DEPTH_TOTAL_M,
    CAVITY_DEPTH_REWARD_SIGMA_M,
    CAVITY_DEPTH_TARGET_M,
    CAVITY_DEPTH_USABLE_M,
    CAVITY_HALF_HEIGHT_M,
    CAVITY_HALF_WIDTH_M,
)


@dataclass(frozen=True)
class RewardWeights:
    """各奖励或惩罚分量的固定权重；本类只描述尺度，不改变几何成功门。"""
    keypoint: float = 0.15
    lateral_position: float = 0.0
    depth_progress: float = 0.0
    depth_hold: float = 0.0
    alignment: float = 0.5
    depth: float = 4.0
    latch: float = 0.0
    success: float = 10.0
    action_l2: float = 0.01
    force_excess: float = 0.02
    boundary: float = 50.0
    far_from_entrance: float = 0.3
    overshoot: float = 4.0


def compute_reward(keypoint_distance: torch.Tensor, axis_error: torch.Tensor, insertion_depth: torch.Tensor,
                   latch_pressed: torch.Tensor, success: torch.Tensor, action: torch.Tensor,
                   force_norm: torch.Tensor, *, align_threshold: float, force_limit: float,
                   reward_in_bounds_xy: torch.Tensor | None = None,
                   reward_within_depth_upper_bound: torch.Tensor | None = None,
                   boundary_lateral_components: torch.Tensor | None = None,
                   boundary_insertion_depth: torch.Tensor | None = None,
                   boundary_half_extents: torch.Tensor | None = None,
                   keypoint_decay_per_m: float = 5.0,
                   axis_decay_deg: float = 15.0,
                   depth_target_m: float = CAVITY_DEPTH_TARGET_M,
                   depth_normalization_m: float = CAVITY_DEPTH_TARGET_M,
                   depth_sigma_m: float = CAVITY_DEPTH_REWARD_SIGMA_M,
                   axis_proximity_scale_m: float = 0.020,
                   far_from_entrance_threshold_m: float = 0.020,
                   lateral_error: torch.Tensor | None = None,
                   lateral_ready_m: float = 0.0015,
                   lateral_reward_sigma_m: float = 0.0015,
                   depth_progress_delta_m: torch.Tensor | None = None,
                   depth_hold_min_m: float = 0.008,
                   depth_hold_max_m: float = 0.0105,
                   weights: RewardWeights = RewardWeights()) -> torch.Tensor:
    """计算总标量奖励；细分项由 ``compute_reward_terms`` 统一生成。"""
    terms = compute_reward_terms(
        keypoint_distance=keypoint_distance,
        axis_error=axis_error,
        insertion_depth=insertion_depth,
        latch_pressed=latch_pressed,
        success=success,
        action=action,
        force_norm=force_norm,
        align_threshold=align_threshold,
        force_limit=force_limit,
        reward_in_bounds_xy=reward_in_bounds_xy,
        reward_within_depth_upper_bound=reward_within_depth_upper_bound,
        boundary_lateral_components=boundary_lateral_components,
        boundary_insertion_depth=boundary_insertion_depth,
        boundary_half_extents=boundary_half_extents,
        keypoint_decay_per_m=keypoint_decay_per_m,
        axis_decay_deg=axis_decay_deg,
        depth_target_m=depth_target_m,
        depth_normalization_m=depth_normalization_m,
        depth_sigma_m=depth_sigma_m,
        axis_proximity_scale_m=axis_proximity_scale_m,
        far_from_entrance_threshold_m=far_from_entrance_threshold_m,
        lateral_error=lateral_error,
        lateral_ready_m=lateral_ready_m,
        lateral_reward_sigma_m=lateral_reward_sigma_m,
        depth_progress_delta_m=depth_progress_delta_m,
        depth_hold_min_m=depth_hold_min_m,
        depth_hold_max_m=depth_hold_max_m,
        weights=weights,
    )
    return terms["total"]


def compute_reward_terms(keypoint_distance: torch.Tensor, axis_error: torch.Tensor, insertion_depth: torch.Tensor,
                         latch_pressed: torch.Tensor, success: torch.Tensor, action: torch.Tensor,
                         force_norm: torch.Tensor, *, align_threshold: float, force_limit: float,
                         reward_in_bounds_xy: torch.Tensor | None = None,
                         reward_within_depth_upper_bound: torch.Tensor | None = None,
                         boundary_lateral_components: torch.Tensor | None = None,
                         boundary_insertion_depth: torch.Tensor | None = None,
                         boundary_half_extents: torch.Tensor | None = None,
                         keypoint_decay_per_m: float = 5.0,
                         axis_decay_deg: float = 15.0,
                         depth_target_m: float = CAVITY_DEPTH_TARGET_M,
                         depth_normalization_m: float = CAVITY_DEPTH_TARGET_M,
                         depth_sigma_m: float = CAVITY_DEPTH_REWARD_SIGMA_M,
                         axis_proximity_scale_m: float = 0.020,
                         far_from_entrance_threshold_m: float = 0.020,
                         lateral_error: torch.Tensor | None = None,
                         lateral_ready_m: float = 0.0015,
                         lateral_reward_sigma_m: float = 0.0015,
                         depth_progress_delta_m: torch.Tensor | None = None,
                         depth_hold_min_m: float = 0.008,
                         depth_hold_max_m: float = 0.0105,
                         weights: RewardWeights = RewardWeights()) -> dict[str, torch.Tensor]:
    """计算逐环境奖励分量，并严格屏蔽入口矩形外的一切正向塑形奖励。"""
    if (
        depth_target_m <= 0.0
        or depth_normalization_m <= 0.0
        or depth_sigma_m <= 0.0
        or axis_proximity_scale_m <= 0.0
        or far_from_entrance_threshold_m < 0.0
        or lateral_ready_m <= 0.0
        or lateral_reward_sigma_m <= 0.0
        or depth_hold_min_m < 0.0
        or depth_hold_max_m <= depth_hold_min_m
    ):
        raise ValueError("Depth reward target, normalization scale, and sigma must all be positive.")
    if keypoint_decay_per_m <= 0.0 or axis_decay_deg <= 0.0:
        raise ValueError("Reward decay scales must all be positive.")
    if reward_in_bounds_xy is None:
        positive_reward_gate = torch.ones_like(insertion_depth)
    else:
        positive_reward_gate = reward_in_bounds_xy.to(dtype=insertion_depth.dtype)
    if reward_within_depth_upper_bound is not None:
        positive_reward_gate = positive_reward_gate * reward_within_depth_upper_bound.to(
            dtype=insertion_depth.dtype
        )
    # 插座入口矩形且未穿过内腔底面时才允许正向塑形奖励；门外只能获得惩罚。
    r_kp = (
        weights.keypoint
        * torch.exp(-keypoint_decay_per_m * keypoint_distance)
        * positive_reward_gate
    )
    # Above the entrance, pure orientation should not become a stable reward-hacking strategy.
    # At the entrance this factor is one; it smoothly vanishes as the plug moves upward.
    depth_proximity = torch.exp(
        -torch.relu(-insertion_depth) / axis_proximity_scale_m
    )
    r_axis = (
        weights.alignment
        * torch.exp(-axis_error / axis_decay_deg)
        * positive_reward_gate
        * depth_proximity
    )
    # Phase 1 is a smooth, privileged XY-centering objective above the mouth.
    # The tight four-corner cavity test remains reserved for success.  Phase 2
    # begins only at the same measured lateral tolerance that unlocks the
    # Cartesian descent guard, so depth reward cannot teach a side-wall dive.
    if lateral_error is None:
        lateral_ready = torch.ones_like(insertion_depth, dtype=torch.bool)
        r_lateral = torch.zeros_like(insertion_depth)
    else:
        if lateral_error.shape != insertion_depth.shape:
            raise ValueError("lateral_error must have shape [N] matching insertion_depth.")
        lateral_ready = lateral_error <= lateral_ready_m
        r_lateral = (
            weights.lateral_position
            * torch.exp(-lateral_error / lateral_reward_sigma_m)
            * (insertion_depth <= 0.0).to(dtype=insertion_depth.dtype)
            * positive_reward_gate
        )
    # The 11 mm socket bell reward is nearly flat at the entrance. Add a capped
    # early-depth ramp so shallow descent has gradient, while the target-depth
    # Gaussian remains the only post-target signal.
    progress_ratio = torch.clamp(insertion_depth / depth_normalization_m, min=0.0, max=1.0)
    depth_progress = progress_ratio * (2.0 / weights.depth)
    depth_bell = torch.exp(
        -((insertion_depth - depth_target_m).square()) / (depth_sigma_m**2)
    )
    depth_score_before_target = torch.maximum(depth_progress, depth_bell)
    depth_score = torch.where(insertion_depth < depth_target_m, depth_score_before_target, depth_bell)
    depth_score = depth_score * (insertion_depth > 0.0).to(dtype=insertion_depth.dtype)
    align_factor = torch.exp(-axis_error / axis_decay_deg)
    r_depth = weights.depth * depth_score * align_factor * positive_reward_gate
    r_depth = r_depth * lateral_ready.to(dtype=insertion_depth.dtype)
    if depth_progress_delta_m is None:
        r_depth_progress = torch.zeros_like(insertion_depth)
    else:
        if depth_progress_delta_m.shape != insertion_depth.shape:
            raise ValueError("depth_progress_delta_m must have shape [N] matching insertion_depth.")
        r_depth_progress = (
            weights.depth_progress
            * torch.clamp(depth_progress_delta_m, min=0.0)
            * (insertion_depth > 0.0).to(dtype=insertion_depth.dtype)
            * lateral_ready.to(dtype=insertion_depth.dtype)
            * positive_reward_gate
        )
    r_depth_hold = (
        weights.depth_hold
        * (insertion_depth >= depth_hold_min_m).to(dtype=insertion_depth.dtype)
        * (insertion_depth <= depth_hold_max_m).to(dtype=insertion_depth.dtype)
        * (axis_error <= align_threshold).to(dtype=insertion_depth.dtype)
        * lateral_ready.to(dtype=insertion_depth.dtype)
        * positive_reward_gate
    )
    r_latch = weights.latch * latch_pressed.float() * positive_reward_gate
    r_success = weights.success * success.float() * positive_reward_gate
    p_action = weights.action_l2 * torch.sum(action.square(), dim=-1)
    p_force = weights.force_excess * torch.relu(force_norm - force_limit).square()
    overshoot_depth = boundary_insertion_depth if boundary_insertion_depth is not None else insertion_depth
    overshoot_margin = max(CAVITY_DEPTH_TOTAL_M - CAVITY_DEPTH_USABLE_M, 1.0e-6)
    normalized_overshoot = torch.relu(overshoot_depth - CAVITY_DEPTH_USABLE_M) / overshoot_margin
    p_overshoot = weights.overshoot * normalized_overshoot
    if boundary_lateral_components is None:
        p_boundary = torch.zeros_like(insertion_depth)
    else:
        if boundary_half_extents is None:
            boundary_half_extents = boundary_lateral_components.new_tensor(
                (CAVITY_HALF_WIDTH_M, CAVITY_HALF_HEIGHT_M)
            ).expand_as(boundary_lateral_components)
        offset_from_bounds = torch.maximum(
            torch.abs(boundary_lateral_components[..., 0]) - boundary_half_extents[..., 0],
            torch.abs(boundary_lateral_components[..., 1]) - boundary_half_extents[..., 1],
        )
        if boundary_insertion_depth is None:
            below_entrance = torch.ones_like(offset_from_bounds, dtype=torch.bool)
        else:
            # 横向逃逸在入口上方同样必须受罚，避免上升到负深度后绕过边界项。
            below_entrance = torch.ones_like(offset_from_bounds, dtype=torch.bool)
        p_boundary = torch.where(
            (offset_from_bounds > 0.0) & below_entrance,
            weights.boundary * offset_from_bounds,
            torch.zeros_like(offset_from_bounds),
        )
    # Negative depth denotes a plug above the entrance. Allow the reset/pre-insert
    # clearance, then penalize moving farther away instead of treating it as neutral.
    p_far_from_entrance = weights.far_from_entrance * torch.relu(
        -insertion_depth - far_from_entrance_threshold_m
    )
    total = (
        r_kp
        + r_axis
        + r_lateral
        + r_depth
        + r_depth_progress
        + r_depth_hold
        + r_latch
        + r_success
        - p_action
        - p_force
        - p_boundary
        - p_far_from_entrance
        - p_overshoot
    )
    return {
        "r_kp": r_kp,
        "r_axis": r_axis,
        "r_lateral": r_lateral,
        "r_depth": r_depth,
        "r_depth_progress": r_depth_progress,
        "r_depth_hold": r_depth_hold,
        "r_latch": r_latch,
        "r_success": r_success,
        "p_action": p_action,
        "p_force": p_force,
        "p_boundary": p_boundary,
        "p_far_from_entrance": p_far_from_entrance,
        "p_overshoot": p_overshoot,
        "total": total,
    }
