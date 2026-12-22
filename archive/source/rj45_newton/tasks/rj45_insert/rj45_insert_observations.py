# 本地文档参考：
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""含 J7 周期编码的 Actor/Critic 观测组装。

策略网络布局，共 40 维：
    q1..q6、sin(q7)、cos(q7) -> 8
    世界系 plug/末端位置和四元数 -> 7
    低通滤波后的腕部力/力矩 -> 6
    带噪插座位置和四元数 -> 7
    带噪 plug 到插座的相对位置 -> 3
    上一步动作 -> 6
    live USD 四角中心导出的世界系插入目标位移 XYZ -> 3

价值网络布局，共 65 维：
    策略网络观测 -> 40
    无噪插座位置及无噪相对位置 -> 6
    无噪力/力矩 -> 6
    关键点距离，默认 K=4 -> 4
    接触力总和、摩擦随机量、课程等级 -> 3
    内腔横向 XY、归一化深度、剩余深度、壁面余量 -> 6
"""

from __future__ import annotations

import torch

from .constants import ACTOR_OBS_DIM, CRITIC_OBS_DIM, DEFAULT_NUM_KEYPOINTS


def encode_joint_positions(joint_pos: torch.Tensor) -> torch.Tensor:
    """J1--J6 直接编码，J7 使用 sin/cos 消除绕圈时的数值不连续。"""
    return torch.cat((joint_pos[..., :6], torch.sin(joint_pos[..., 6:7]), torch.cos(joint_pos[..., 6:7])), dim=-1)


def _pad_or_trim(values: torch.Tensor, width: int) -> torch.Tensor:
    """在保持批次维不变的前提下，将观测补零或截断为固定宽度。"""
    current = values.shape[-1]
    if current == width:
        return values
    if current > width:
        return values[..., :width]
    padding = values.new_zeros((*values.shape[:-1], width - current))
    return torch.cat((values, padding), dim=-1)


def build_actor_observation(
    joint_pos: torch.Tensor,
    ee_pos_w: torch.Tensor,
    ee_quat_w: torch.Tensor,
    wrench: torch.Tensor,
    socket_pos_noisy_w: torch.Tensor,
    socket_quat_noisy_w: torch.Tensor,
    rel_plug_to_socket_noisy_w: torch.Tensor,
    previous_action: torch.Tensor,
    reserved: torch.Tensor | None = None,
) -> torch.Tensor:
    """组装供策略网络使用的 40 维观测；末三维可承载插入目标特权真值。"""
    if reserved is None:
        reserved = joint_pos.new_zeros((*joint_pos.shape[:-1], 3))
    obs = torch.cat(
        (
            encode_joint_positions(joint_pos),
            ee_pos_w,
            ee_quat_w,
            wrench,
            socket_pos_noisy_w,
            socket_quat_noisy_w,
            rel_plug_to_socket_noisy_w,
            previous_action,
            reserved,
        ),
        dim=-1,
    )
    return _pad_or_trim(obs, ACTOR_OBS_DIM)


def build_critic_observation(
    actor_obs: torch.Tensor,
    socket_pos_clean_w: torch.Tensor,
    rel_plug_to_socket_clean_w: torch.Tensor,
    wrench_clean: torch.Tensor,
    keypoint_dists: torch.Tensor | None = None,
    contact_force_sum: torch.Tensor | None = None,
    friction_rand: torch.Tensor | None = None,
    curriculum_level: torch.Tensor | None = None,
    reserved: torch.Tensor | None = None,
) -> torch.Tensor:
    """组装供价值网络使用的 65 维特权观测，训练时才允许访问真值。"""
    batch_shape = actor_obs.shape[:-1]
    if keypoint_dists is None:
        keypoint_dists = actor_obs.new_zeros((*batch_shape, DEFAULT_NUM_KEYPOINTS))
    if contact_force_sum is None:
        contact_force_sum = actor_obs.new_zeros((*batch_shape, 1))
    if friction_rand is None:
        friction_rand = actor_obs.new_zeros((*batch_shape, 1))
    if curriculum_level is None:
        curriculum_level = actor_obs.new_zeros((*batch_shape, 1))
    if reserved is None:
        reserved = actor_obs.new_zeros((*batch_shape, 6))
    obs = torch.cat(
        (
            actor_obs,
            socket_pos_clean_w,
            rel_plug_to_socket_clean_w,
            wrench_clean,
            keypoint_dists,
            contact_force_sum,
            friction_rand,
            curriculum_level,
            reserved,
        ),
        dim=-1,
    )
    return _pad_or_trim(obs, CRITIC_OBS_DIM)
