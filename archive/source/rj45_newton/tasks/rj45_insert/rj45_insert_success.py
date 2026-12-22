# 本地文档参考：
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Phase-A 及带保护的 Phase-A-v2 插入成功判据。"""

from __future__ import annotations

import torch

from .constants import CAVITY_DEPTH_TOTAL_M, CAVITY_DEPTH_USABLE_M


def depth_through_bottom_mask(
    insertion_depth: torch.Tensor,
    *,
    cavity_depth_total_m: float = CAVITY_DEPTH_TOTAL_M,
) -> torch.Tensor:
    """返回超过 11 mm socket 物理后挡板安全余量的环境掩码。"""
    return insertion_depth >= cavity_depth_total_m


def depth_through_bottom_in_cavity_mask(
    insertion_depth: torch.Tensor,
    insertion_region_mask: torch.Tensor,
    *,
    cavity_depth_total_m: float = CAVITY_DEPTH_TOTAL_M,
) -> torch.Tensor:
    """Return true bottom penetration only when the footprint remains in the cavity."""
    return depth_through_bottom_mask(
        insertion_depth,
        cavity_depth_total_m=cavity_depth_total_m,
    ) & insertion_region_mask


def success_mask(
    insertion_depth: torch.Tensor,
    lateral_error: torch.Tensor,
    align_deg: torch.Tensor,
    ee_speed: torch.Tensor,
    *,
    success_depth_m: float,
    success_lateral_m: float,
    success_align_deg: float,
    velocity_tolerance: float,
) -> torch.Tensor:
    """计算未做连续保持计数的瞬时成功：足够深、横向居中、轴对齐且稳定。"""
    return (
        (insertion_depth > success_depth_m)
        & (lateral_error < success_lateral_m)
        & (align_deg < success_align_deg)
        & (ee_speed < velocity_tolerance)
    )


def update_success_counter(
    insertion_depth: torch.Tensor,
    lateral_error: torch.Tensor,
    axis_error: torch.Tensor,
    ee_speed: torch.Tensor,
    counter: torch.Tensor,
    *,
    success_depth_m: float,
    success_lateral_m: float,
    align_threshold: float,
    velocity_tolerance: float,
    hold_steps: int,
    lateral_components: torch.Tensor | None = None,
    cavity_half_width_m: float | None = None,
    cavity_half_height_m: float | None = None,
    cavity_depth_usable_m: float = CAVITY_DEPTH_USABLE_M,
    cavity_depth_tolerance_m: float = 0.0,
    insertion_region_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按真实内腔几何累计连续满足成功条件的步数。

    ``insertion_depth`` 与 ``lateral_error`` 必须相对真实内腔入口中心和轴线计算，
    不能使用 actor 的偏置目标。11 mm 版本中成功窗口严格为 8 mm 到 11 mm；
    13 mm 仅用于碰撞失效时的 through_bottom 安全终止。
    """
    depth_ok = (insertion_depth > success_depth_m) & (
        insertion_depth < cavity_depth_usable_m + cavity_depth_tolerance_m
    )
    lateral_ok = lateral_error < success_lateral_m
    if lateral_components is not None:
        if cavity_half_width_m is None or cavity_half_height_m is None:
            raise ValueError("cavity half extents are required when lateral_components is provided")
        in_bounds_xy = (
            (torch.abs(lateral_components[..., 0]) < cavity_half_width_m)
            & (torch.abs(lateral_components[..., 1]) < cavity_half_height_m)
        )
    else:
        in_bounds_xy = torch.ones_like(depth_ok, dtype=torch.bool)
    if insertion_region_mask is not None:
        in_bounds_xy = in_bounds_xy & insertion_region_mask
    aligned_ok = axis_error < align_threshold
    stable_ok = ee_speed < velocity_tolerance
    instant = depth_ok & lateral_ok & in_bounds_xy & aligned_ok & stable_ok
    updated = torch.where(instant, counter + 1, torch.zeros_like(counter))
    return updated, updated >= hold_steps


def success_v2(success_v1: torch.Tensor, latch_pressed: torch.Tensor, latch_rebounded: torch.Tensor) -> torch.Tensor:
    """带卡扣按下/回弹约束的后期成功判据；当前默认不启用。"""
    return success_v1 & latch_pressed & latch_rebounded
