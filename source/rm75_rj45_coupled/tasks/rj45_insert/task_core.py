# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/create_direct_rl_env.md
# /home/gtk/Downloads/CODEX_RM75_RJ45_MJWARP_VBD_COUPLED_RL_BUILD_v2_VERIFIED.md
# /home/gtk/Downloads/CODEX_RM75_RJ45_CONNECTOR_TO_VBD_REFACTOR.md
# /home/gtk/rj45_newton_insertion/source/rj45_newton/tasks/rj45_insert/rj45_insert_env.py
"""Backend-independent asymmetric PPO task core for the coupled environment."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .constants import (
    CABLE_CURVATURE_LIMIT_RAD_M,
    CABLE_CURVATURE_TERMINATION_RAD_M,
    CABLE_TENSION_SUCCESS_LIMIT_N,
    CAVITY_DEPTH_TOTAL_M,
    CAVITY_DEPTH_USABLE_M,
    INSERTION_HOLD_STEPS,
    INSERTION_SUCCESS_AXIS_RAD,
    INSERTION_SUCCESS_DEPTH_M,
    INSERTION_SUCCESS_LATERAL_M,
    INSERTION_SUCCESS_SPEED_M_S,
    WRIST_FORCE_LIMIT_N,
    WRIST_TORQUE_LIMIT_NM,
)
from .observations import build_actor_observation, build_critic_observation
from .rewards import compute_stage_i_reward
from .success import compute_failure_masks, update_insertion_success


@dataclass
class TaskState:
    """All tensors are batched and expressed in SI units."""

    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    noisy_plug_to_target_pose: torch.Tensor
    clean_plug_to_target_pose: torch.Tensor
    plug_twist: torch.Tensor
    wrist_wrench: torch.Tensor
    cable_root_tension: torch.Tensor
    previous_action: torch.Tensor
    cable_directions: torch.Tensor
    cable_com: torch.Tensor
    cable_tail_position: torch.Tensor
    cable_max_curvature: torch.Tensor
    cable_strain: torch.Tensor
    cable_contact_counts: torch.Tensor
    latch_angle: torch.Tensor
    keypoint_distance: torch.Tensor
    axis_error: torch.Tensor
    insertion_depth: torch.Tensor
    lateral_error: torch.Tensor


class AsymmetricInsertionTaskCore:
    """Build observations/reward/done without binding to a physics backend."""

    def __init__(self, num_envs: int, device: torch.device | str):
        self.device = torch.device(device)
        self.success_counter = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.previous_insertion_depth = torch.zeros(num_envs, device=self.device)
        self.has_previous_insertion_depth = torch.zeros(
            num_envs,
            dtype=torch.bool,
            device=self.device,
        )
        # Latch event memory: track contact-backed deflection-release sequence
        self.latch_deflection_seen = torch.zeros(
            num_envs,
            dtype=torch.bool,
            device=self.device,
        )
        self.latch_release_seen = torch.zeros(
            num_envs,
            dtype=torch.bool,
            device=self.device,
        )
        self.latch_event_complete = torch.zeros(
            num_envs,
            dtype=torch.bool,
            device=self.device,
        )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.success_counter.zero_()
            self.previous_insertion_depth.zero_()
            self.has_previous_insertion_depth.zero_()
            self.latch_deflection_seen.zero_()
            self.latch_release_seen.zero_()
            self.latch_event_complete.zero_()
        else:
            self.success_counter[env_ids] = 0
            self.previous_insertion_depth[env_ids] = 0.0
            self.has_previous_insertion_depth[env_ids] = False
            self.latch_deflection_seen[env_ids] = False
            self.latch_release_seen[env_ids] = False
            self.latch_event_complete[env_ids] = False

    def observations(self, state: TaskState) -> dict[str, torch.Tensor]:
        actor = build_actor_observation(
            joint_pos=state.joint_pos,
            joint_vel=state.joint_vel,
            plug_to_target_pose=state.noisy_plug_to_target_pose,
            plug_twist=state.plug_twist,
            wrist_wrench=state.wrist_wrench,
            cable_root_tension=state.cable_root_tension,
            previous_action=state.previous_action,
        )
        critic = build_critic_observation(
            actor,
            cable_directions=state.cable_directions,
            cable_com=state.cable_com,
            cable_tail_position=state.cable_tail_position,
            cable_max_curvature=state.cable_max_curvature,
            cable_strain=state.cable_strain,
            cable_contact_counts=state.cable_contact_counts,
            clean_target_position_error=state.clean_plug_to_target_pose[:, :3],
            latch_angle=state.latch_angle,
        )
        return {"policy": actor, "critic": critic}

    def reward_and_done(
        self,
        *,
        state: TaskState,
        action: torch.Tensor,
        finite_mask: torch.Tensor,
        force_termination_n: float = 45.0,
        torque_termination_nm: float = 5.0,
        tension_termination_n: float = 1.0,
        curvature_termination_rad_m: float = CABLE_CURVATURE_TERMINATION_RAD_M,
        require_latch_event: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        plug_speed = torch.linalg.norm(state.plug_twist[:, :3], dim=-1)
        force_norm = torch.linalg.norm(state.wrist_wrench[:, :3], dim=-1)
        torque_norm = torch.linalg.norm(state.wrist_wrench[:, 3:], dim=-1)
        tension = state.cable_root_tension.squeeze(-1)
        curvature = state.cable_max_curvature.squeeze(-1)

        self.success_counter, success = update_insertion_success(
            insertion_depth=state.insertion_depth,
            lateral_error=state.lateral_error,
            axis_error=state.axis_error,
            plug_speed=plug_speed,
            wrist_force_norm=force_norm,
            cable_tension=tension,
            counter=self.success_counter,
            depth_threshold_m=INSERTION_SUCCESS_DEPTH_M,
            lateral_tolerance_m=INSERTION_SUCCESS_LATERAL_M,
            axis_tolerance_rad=INSERTION_SUCCESS_AXIS_RAD,
            speed_tolerance_m_s=INSERTION_SUCCESS_SPEED_M_S,
            force_limit_n=WRIST_FORCE_LIMIT_N,
            tension_limit_n=CABLE_TENSION_SUCCESS_LIMIT_N,
            hold_steps=INSERTION_HOLD_STEPS,
            latch_event_complete=self.latch_event_complete,
            require_latch_event=require_latch_event,
        )
        failures = compute_failure_masks(
            insertion_depth=state.insertion_depth,
            wrist_force_norm=force_norm,
            wrist_torque_norm=torque_norm,
            cable_tension=tension,
            cable_max_curvature=curvature,
            finite_mask=finite_mask,
            total_depth_m=CAVITY_DEPTH_TOTAL_M,
            force_termination_n=force_termination_n,
            torque_termination_nm=torque_termination_nm,
            tension_termination_n=tension_termination_n,
            curvature_termination_rad_m=curvature_termination_rad_m,
        )
        # V2: Add hard lateral constraint (>10mm immediate termination)
        lateral_constraint = state.lateral_error > 0.010
        terminated = success | torch.stack(tuple(failures.values()), dim=0).any(dim=0) | lateral_constraint
        depth_progress_delta = torch.where(
            self.has_previous_insertion_depth,
            state.insertion_depth - self.previous_insertion_depth,
            torch.zeros_like(state.insertion_depth),
        )
        reward, terms = compute_stage_i_reward(
            keypoint_distance=state.keypoint_distance,
            axis_error=state.axis_error,
            insertion_depth=state.insertion_depth,
            lateral_error=state.lateral_error,
            success=success,
            through_bottom=failures["through_bottom"],
            action=action,
            previous_action=state.previous_action,
            wrist_force_norm=force_norm,
            wrist_torque_norm=torque_norm,
            cable_tension=tension,
            cable_max_curvature=curvature,
            usable_depth_m=CAVITY_DEPTH_USABLE_M,
            total_depth_m=CAVITY_DEPTH_TOTAL_M,
            lateral_limit_m=INSERTION_SUCCESS_LATERAL_M,
            force_limit_n=WRIST_FORCE_LIMIT_N,
            torque_limit_nm=WRIST_TORQUE_LIMIT_NM,
            tension_limit_n=CABLE_TENSION_SUCCESS_LIMIT_N,
            curvature_limit_rad_m=CABLE_CURVATURE_LIMIT_RAD_M,
            depth_progress_delta_m=depth_progress_delta,
        )
        self.previous_insertion_depth.copy_(state.insertion_depth)
        self.has_previous_insertion_depth.fill_(True)
        metrics = {
            **terms,
            **failures,
            "success": success,
            "lateral_constraint": lateral_constraint.float(),
            "latch_deflection_seen": self.latch_deflection_seen,
            "latch_release_seen": self.latch_release_seen,
            "latch_event_complete": self.latch_event_complete,
        }
        return reward, terminated, metrics
