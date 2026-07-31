# Local references:
# /home/gtk/Downloads/CODEX_RM75_RJ45_MJWARP_VBD_COUPLED_RL_BUILD_v2_VERIFIED.md
# /home/gtk/rj45_newton_insertion/source/rj45_newton/tasks/rj45_insert/rj45_insert_success.py
"""Consecutive-hold success and hard failure gates."""

from __future__ import annotations

import torch


def update_stage_r_success(
    *,
    position_error: torch.Tensor,
    axis_error: torch.Tensor,
    plug_speed: torch.Tensor,
    cable_tension: torch.Tensor,
    counter: torch.Tensor,
    position_tolerance: float,
    axis_tolerance: float,
    speed_tolerance: float,
    tension_limit: float,
    hold_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    instant = (
        (position_error < position_tolerance)
        & (axis_error < axis_tolerance)
        & (plug_speed < speed_tolerance)
        & (cable_tension < tension_limit)
    )
    updated = torch.where(instant, counter + 1, torch.zeros_like(counter))
    return updated, updated >= hold_steps


def update_insertion_success(
    *,
    insertion_depth: torch.Tensor,
    lateral_error: torch.Tensor,
    axis_error: torch.Tensor,
    plug_speed: torch.Tensor,
    wrist_force_norm: torch.Tensor,
    cable_tension: torch.Tensor,
    counter: torch.Tensor,
    depth_threshold_m: float,
    lateral_tolerance_m: float,
    axis_tolerance_rad: float,
    speed_tolerance_m_s: float,
    force_limit_n: float,
    tension_limit_n: float,
    hold_steps: int,
    latch_event_complete: torch.Tensor | None = None,
    require_latch_event: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Require a stable, low-force insertion for consecutive control steps.

    Optionally require contact-backed latch deflection-release sequence.
    """
    instant = (
        (insertion_depth >= depth_threshold_m)
        & (lateral_error < lateral_tolerance_m)
        & (axis_error < axis_tolerance_rad)
        & (plug_speed < speed_tolerance_m_s)
        & (wrist_force_norm < force_limit_n)
        & (cable_tension < tension_limit_n)
    )
    if require_latch_event and latch_event_complete is not None:
        instant = instant & latch_event_complete
    updated = torch.where(instant, counter + 1, torch.zeros_like(counter))
    return updated, updated >= hold_steps


def compute_failure_masks(
    *,
    insertion_depth: torch.Tensor,
    wrist_force_norm: torch.Tensor,
    wrist_torque_norm: torch.Tensor,
    cable_tension: torch.Tensor,
    cable_max_curvature: torch.Tensor,
    finite_mask: torch.Tensor,
    total_depth_m: float,
    force_termination_n: float,
    torque_termination_nm: float,
    tension_termination_n: float,
    curvature_termination_rad_m: float,
) -> dict[str, torch.Tensor]:
    """Return individually loggable, privileged hard-failure masks."""
    return {
        "through_bottom": insertion_depth >= total_depth_m,
        "over_force": wrist_force_norm >= force_termination_n,
        "over_torque": wrist_torque_norm >= torque_termination_nm,
        "over_tension": cable_tension >= tension_termination_n,
        "over_curvature": cable_max_curvature >= curvature_termination_rad_m,
        "non_finite": ~finite_mask,
    }
