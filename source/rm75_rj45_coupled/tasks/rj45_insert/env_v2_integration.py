#!/usr/bin/env python3
"""环境配置修改 - 集成 V2 奖励函数

使用方法：
1. 如果 10mm Pilot lateral > -30，使用此配置
2. 将此文件内容合并到 env.py
3. 重新训练 50 轮验证
"""

from __future__ import annotations

import torch
from rm75_rj45_coupled.tasks.rj45_insert.rewards_v2 import compute_rewards_v2


class Rj45CableInsertEnv_V2:
    """集成 V2 奖励的环境修改"""

    def _compute_rewards(self) -> torch.Tensor:
        """计算奖励 - 使用 V2 奖励函数"""

        # 提取状态
        depth_m = self._compute_insertion_depth()
        lateral_error = torch.norm(self._plug_position_error_w[:, :2], dim=-1)

        # Plug 到 socket 的向量
        plug_to_socket = self._socket_mouth_position_w - self._plug_position_w

        # Plug 速度
        plug_velocity = self._plug_twist_w[:, :3]

        # 横向速度 (XY)
        lateral_velocity = plug_velocity[:, :2]

        # 计算其他原有奖励（保持不变）
        other_rewards = self._compute_original_rewards()

        # 使用 V2 奖励函数
        rewards_dict = compute_rewards_v2(
            depth_m=depth_m,
            lateral_error=lateral_error,
            plug_to_socket_vector=plug_to_socket,
            plug_velocity=plug_velocity,
            lateral_velocity=lateral_velocity,
            other_rewards=other_rewards,
        )

        # 记录各分量（用于 TensorBoard）
        for key, value in rewards_dict.items():
            self.extras[f"task/{key}"] = value.mean()

        # 总奖励
        total_reward = sum(rewards_dict.values())

        return total_reward

    def _compute_original_rewards(self) -> dict[str, torch.Tensor]:
        """计算原有的奖励分量（除了 lateral 相关）

        保留：
        - through_bottom 检测
        - over_force/torque/tension/curvature
        - action/action_rate
        - keypoint
        - latch events
        - 等等

        移除或降权：
        - lateral_boundary（让 V2 接管）
        - lateral_position（让 V2 接管）
        """
        rewards = {}

        # 这里列出所有原有奖励的计算
        # 除了 lateral 相关的

        # 示例：
        # rewards["through_bottom_penalty"] = ...
        # rewards["over_force_penalty"] = ...
        # 等等

        return rewards


# ============================================================================
# 配置建议
# ============================================================================

REWARD_V2_CONFIG = {
    # V2 奖励权重
    "lateral_centering_weight": 20.0,         # 中心吸引
    "depth_lateral_coupled_weight": 100.0,    # 深度-横向耦合
    "progressive_penalty_weight": 1.0,        # 渐进惩罚
    "approach_guidance_weight": 5.0,          # 接近引导
    "lateral_velocity_penalty_weight": -10.0, # 速度惩罚

    # 阈值
    "lateral_target_radius_m": 0.003,   # 3mm 目标
    "lateral_soft_limit_m": 0.005,      # 5mm 软限制
    "lateral_hard_limit_m": 0.010,      # 10mm 硬限制

    # 原有奖励降权
    "original_lateral_boundary_scale": 0.1,  # 降低到 10%
}


# ============================================================================
# 训练命令
# ============================================================================

TRAINING_COMMAND_V2 = """
# 如果 10mm Pilot lateral > -30，运行此命令

python scripts/11_train_rsl_rl.py \\
  --task Newton-RM75-RJ45-Cable-Insert-Direct-v0 \\
  --num_envs 8 \\
  --max_iterations 50 \\
  --seed 42 \\
  --device cuda:0 \\
  --visualizer none \\
  --experiment_name rm75_rj45_ppo_pilot_10mm_v2 \\
  --run_name pilot_10mm_reward_v2_seed42 \\
  --logger tensorboard \\
  env.stage=insertion \\
  env.episode_length_s=15.0 \\
  env.reset_distance_above_socket_m=0.010 \\
  env.reset_distance_max_above_socket_m=0.015 \\
  env.action_position_scale_m=0.001 \\
  env.max_axial_action_step_m=0.0002 \\
  'env.socket_local_scale=[1.03,1.0,1.0]' \\
  env.reset_anchors_path=assets/runtime/rl/reset_anchors_sdf111_arm_side_1mm.json \\
  env.plug_density_kg_m3=10000.0 \\
  env.sim.physics.num_substeps=12 \\
  env.sim.physics.solver_cfg.plug_root_unrelaxed_feedback=true \\
  env.smoke_accumulate_joint_target=false \\
  env.latch_event_required_for_success=false \\
  env.use_reward_v2=true
"""
