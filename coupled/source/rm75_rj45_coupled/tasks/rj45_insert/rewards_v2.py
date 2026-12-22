#!/usr/bin/env python3
"""V2 Reward Functions - Solve lateral escape problem

Created: 2026-07-30
Purpose: Strong center attraction + depth-lateral coupling
"""

from __future__ import annotations

import torch


def compute_lateral_centering_reward(
    lateral_error: torch.Tensor,
    target_radius_m: float = 0.003,
    max_radius_m: float = 0.010,
    weight: float = 20.0,
) -> torch.Tensor:
    """Strong center attraction reward

    Within 3mm: full reward (+20)
    3-10mm: linear decay
    >10mm: large penalty (-50)
    """
    reward = torch.zeros_like(lateral_error)

    # Target zone: full reward
    in_target = lateral_error <= target_radius_m
    reward[in_target] = weight

    # Transition zone: linear decay
    in_transition = (lateral_error > target_radius_m) & (lateral_error <= max_radius_m)
    if in_transition.any():
        normalized = (lateral_error[in_transition] - target_radius_m) / (max_radius_m - target_radius_m)
        reward[in_transition] = weight * (1.0 - normalized)

    # Out of bounds: large penalty
    out_of_bounds = lateral_error > max_radius_m
    reward[out_of_bounds] = -50.0

    return reward


def compute_depth_lateral_coupled_reward(
    depth_m: torch.Tensor,
    lateral_error: torch.Tensor,
    depth_weight: float = 100.0,
    lateral_penalty_factor: float = 3.0,
    target_depth_m: float = 0.009,
) -> torch.Tensor:
    """Depth reward attenuated by lateral error

    Only when centered, depth progress is highly rewarded
    """
    # Normalize depth
    depth_normalized = torch.clamp(depth_m / target_depth_m, 0.0, 1.0)
    base_reward = depth_weight * depth_normalized

    # Lateral attenuation: more deviation, less depth reward
    lateral_normalized = torch.clamp(lateral_error / 0.010, 0.0, 1.0)
    attenuation = torch.exp(-lateral_penalty_factor * lateral_normalized)

    return base_reward * attenuation


def compute_progressive_lateral_penalty(
    lateral_error: torch.Tensor,
    soft_limit_m: float = 0.005,
    hard_limit_m: float = 0.010,
) -> torch.Tensor:
    """Progressive lateral penalty

    <5mm: no penalty
    5-10mm: progressive penalty 0 to -20
    >10mm: fixed large penalty -50
    """
    penalty = torch.zeros_like(lateral_error)

    # Soft zone: progressive penalty
    in_soft = (lateral_error > soft_limit_m) & (lateral_error <= hard_limit_m)
    if in_soft.any():
        normalized = (lateral_error[in_soft] - soft_limit_m) / (hard_limit_m - soft_limit_m)
        penalty[in_soft] = -20.0 * normalized

    # Hard limit: fixed large penalty
    penalty[lateral_error > hard_limit_m] = -50.0

    return penalty


def compute_approach_guidance_reward(
    plug_to_socket_vector: torch.Tensor,
    plug_velocity: torch.Tensor,
    weight: float = 5.0,
) -> torch.Tensor:
    """Approach guidance reward

    Reward motion toward socket center
    """
    # Normalize direction
    distance = torch.norm(plug_to_socket_vector, dim=-1, keepdim=True)
    direction = plug_to_socket_vector / (distance + 1e-6)

    # Velocity projection in approach direction
    approach_velocity = torch.sum(plug_velocity * direction, dim=-1)

    # Only reward approaching motion
    reward = torch.clamp(approach_velocity, 0.0, 0.1) * weight

    return reward


def compute_lateral_velocity_penalty(
    lateral_velocity: torch.Tensor,
    threshold_m_s: float = 0.01,
    weight: float = -10.0,
) -> torch.Tensor:
    """Lateral velocity penalty

    Penalize excessive lateral motion
    """
    lateral_speed = torch.norm(lateral_velocity, dim=-1)
    excess_speed = torch.clamp(lateral_speed - threshold_m_s, 0.0, 1.0)

    return weight * excess_speed


# Quick test
if __name__ == "__main__":
    # Test reward functions
    lateral_errors = torch.tensor([0.001, 0.003, 0.005, 0.008, 0.010, 0.015])

    print("Lateral Centering Reward:")
    centering = compute_lateral_centering_reward(lateral_errors)
    for i, (err, rew) in enumerate(zip(lateral_errors, centering)):
        print(f"  {err*1000:.1f}mm: {rew:.2f}")

    print("\nProgressive Lateral Penalty:")
    penalty = compute_progressive_lateral_penalty(lateral_errors)
    for i, (err, pen) in enumerate(zip(lateral_errors, penalty)):
        print(f"  {err*1000:.1f}mm: {pen:.2f}")

    print("\n✅ V2 rewards module OK")
