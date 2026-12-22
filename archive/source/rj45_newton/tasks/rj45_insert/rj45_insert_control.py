# 本地文档参考：
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
# /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl/source/rm75_rj45_coupled/tasks/rj45_insert/curriculum.py
"""基于插座坐标系的紧配合 RJ45 插入动作约束模块。"""

from __future__ import annotations

import torch


def constrain_insertion_target_step(
    *,
    plug_pos_w: torch.Tensor,
    previous_target_pos_w: torch.Tensor,
    command_delta_w: torch.Tensor,
    cavity_entrance_center_w: torch.Tensor,
    cavity_basis_w: torch.Tensor,
    cavity_axis_w: torch.Tensor,
    activation_depth_m: float,
    lateral_ready_m: float,
    lateral_target_limit_m: float,
    max_axial_step_m: float,
    deepening_start_depth_m: float = 0.002,
    deep_lateral_target_limit_m: float = 0.0006,
    deep_max_axial_step_m: float = 0.00015,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """积分一步笛卡尔目标位置，并施加基于内腔坐标系的插入保护。

    参数说明：
        plug_pos_w: 插头当前实测位置（世界系），shape [N, 3]
        previous_target_pos_w: 上一步的目标位置（世界系），shape [N, 3]
        command_delta_w: 策略输出的增量指令（世界系），shape [N, 3]
        cavity_entrance_center_w: 插座入口中心（世界系），shape [N, 3]
        cavity_basis_w: 插座坐标系的3个基向量（世界系），shape [N, 3, 3]
        cavity_axis_w: 插座插入轴向量（正方向为向下插入，世界系），shape [N, 3]
        activation_depth_m: 约束激活深度阈值（米），超过此深度才启用下降保护
        lateral_ready_m: 横向对齐判定半径（米），实测插头中心需在此范围内才允许下降
        lateral_target_limit_m: 浅层阶段目标位置的横向限制半径（米）
        max_axial_step_m: 浅层阶段单步最大轴向移动量（米）
        deepening_start_depth_m: 深层阶段开始深度（米，默认2mm），超过后切换到更严格的约束
        deep_lateral_target_limit_m: 深层阶段目标位置的横向限制半径（米，默认0.6mm）
        deep_max_axial_step_m: 深层阶段单步最大轴向移动量（米，默认0.15mm）

    返回：
        target: 应用约束后的目标位置（世界系），shape [N, 3]
        lateral_ready: 横向对齐状态，shape [N]，True表示已对齐
        descent_blocked: 下降是否被阻止，shape [N]，True表示因未对齐而阻止下降

    控制逻辑：
        1. 向下为正的内腔轴向。在插座入口附近，只有当*实测*插头中心横向对齐时才允许下降；
           回退始终可用。
        2. 目标位置的两个横向坐标被钳位在以特权内腔矩形为中心的小区域内。
        3. 这是一个两阶段控制器，不仅仅是逐动作过滤器：在实测插头中心横向对齐之前，
           抑制新的下降指令*并且*丢弃任何可能在后续帧中继续将插头拉向侧壁的旧下降目标。
    """
    # 参数校验：所有距离参数必须为正值
    if (
        lateral_ready_m <= 0.0
        or lateral_target_limit_m <= 0.0
        or max_axial_step_m <= 0.0
        or deepening_start_depth_m < 0.0
        or deep_lateral_target_limit_m <= 0.0
        or deep_max_axial_step_m <= 0.0
    ):
        raise ValueError("插入约束的长度参数必须为正值。")
    if plug_pos_w.shape != previous_target_pos_w.shape or plug_pos_w.shape != command_delta_w.shape:
        raise ValueError("插头位姿、上一目标和指令增量必须具有相同形状 [N, 3]。")
    if cavity_basis_w.shape != (plug_pos_w.shape[0], 3, 3):
        raise ValueError("cavity_basis_w 必须具有形状 [N, 3, 3]。")
    if cavity_axis_w.shape != plug_pos_w.shape or cavity_entrance_center_w.shape != plug_pos_w.shape:
        raise ValueError("内腔中心和轴向必须具有形状 [N, 3]。")

    # 归一化插入轴向量
    axis = cavity_axis_w / torch.clamp(torch.linalg.norm(cavity_axis_w, dim=-1, keepdim=True), min=1.0e-9)

    # 计算插头当前相对内腔入口的位置
    current_rel = plug_pos_w - cavity_entrance_center_w
    current_depth = torch.sum(current_rel * axis, dim=-1)  # 当前插入深度（正值表示向下）
    current_components = torch.sum(current_rel.unsqueeze(1) * cavity_basis_w, dim=-1)  # 内腔坐标系分量

    # 判断横向对齐状态：横向误差 <= lateral_ready_m 则认为已对齐
    lateral_ready = torch.linalg.norm(current_components[:, :2], dim=-1) <= lateral_ready_m

    # 判断约束保护是否激活（深度超过activation_depth_m）
    guard_active = current_depth >= activation_depth_m

    # 判断是否进入深层阶段（深度超过deepening_start_depth_m，使用更严格的约束）
    deepening_phase = current_depth >= deepening_start_depth_m

    # 根据深度阶段选择对应的横向限制和轴向步长
    active_lateral_limit = torch.where(
        deepening_phase,
        torch.full_like(current_depth, deep_lateral_target_limit_m),  # 深层：0.6mm
        torch.full_like(current_depth, lateral_target_limit_m),        # 浅层：1.5mm
    ).unsqueeze(-1)
    active_axial_step = torch.where(
        deepening_phase,
        torch.full_like(current_depth, deep_max_axial_step_m),  # 深层：0.15mm/step
        torch.full_like(current_depth, max_axial_step_m),        # 浅层：0.5mm/step
    ).unsqueeze(-1)

    # 分解指令增量为轴向和横向分量
    requested_axial = torch.sum(command_delta_w * axis, dim=-1, keepdim=True)
    bounded_axial = torch.maximum(torch.minimum(requested_axial, active_axial_step), -active_axial_step)
    requested_lateral = command_delta_w - requested_axial * axis
    descending = bounded_axial.squeeze(-1) > 0.0  # 判断是否为下降指令

    # 两阶段控制器：在实测插头中心横向对齐之前，抑制新的下降指令
    # *并且*丢弃任何可能在后续帧中继续将插头拉向侧壁的旧下降目标。
    alignment_phase = guard_active & ~lateral_ready  # 对齐阶段：约束激活且未横向对齐
    descent_blocked = alignment_phase & descending   # 阻止下降：对齐阶段且尝试下降
    gated_axial = torch.where(descent_blocked.unsqueeze(-1), torch.zeros_like(bounded_axial), bounded_axial)
    unconstrained_target = previous_target_pos_w + requested_lateral + gated_axial * axis

    # 将目标位置的横向分量钳位到允许范围内
    target_rel = unconstrained_target - cavity_entrance_center_w
    target_components = torch.sum(target_rel.unsqueeze(1) * cavity_basis_w, dim=-1)
    target_lateral = torch.clamp(
        target_components[:, :2],
        min=-active_lateral_limit,
        max=active_lateral_limit,
    )
    target_depth = torch.sum(target_rel * axis, dim=-1, keepdim=True)

    # 正深度表示向下。在对齐阶段，目标深度不得超过实测插头深度，
    # 这样残留的目标不会在XY对齐完成前产生向下的跟踪力。
    # 回退（向上）始终允许。
    target_depth = torch.where(
        alignment_phase.unsqueeze(-1),
        torch.minimum(target_depth, current_depth.unsqueeze(-1)),
        target_depth,
    )

    # 重建约束后的目标位置
    constrained_target = (
        cavity_entrance_center_w
        + target_lateral[:, 0:1] * cavity_basis_w[:, 0]
        + target_lateral[:, 1:2] * cavity_basis_w[:, 1]
        + target_depth * axis
    )

    # 仅在约束激活时应用，否则保持无约束目标
    target = torch.where(guard_active.unsqueeze(-1), constrained_target, unconstrained_target)
    return target, lateral_ready, descent_blocked
