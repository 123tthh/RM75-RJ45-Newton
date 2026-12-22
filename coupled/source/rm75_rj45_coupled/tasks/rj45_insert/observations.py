# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/create_direct_rl_env.md
# /home/gtk/Downloads/CODEX_RM75_RJ45_MJWARP_VBD_COUPLED_RL_BUILD_v2_VERIFIED.md
# /home/gtk/Downloads/CODEX_RM75_RJ45_CONNECTOR_TO_VBD_REFACTOR.md
"""GPU-batched asymmetric 40/66 observation assembly."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .constants import ACTOR_FIELDS, ACTOR_OBS_DIM, CRITIC_EXTRA_FIELDS, CRITIC_OBS_DIM


@dataclass(frozen=True)
class ObsLayout:
    """Compute field slices instead of scattering hard-coded offsets."""

    fields: tuple[tuple[str, int], ...]

    @property
    def width(self) -> int:
        return sum(width for _, width in self.fields)

    def slices(self) -> dict[str, slice]:
        result: dict[str, slice] = {}
        start = 0
        for name, width in self.fields:
            result[name] = slice(start, start + width)
            start += width
        return result


ACTOR_LAYOUT = ObsLayout(ACTOR_FIELDS)
CRITIC_EXTRA_LAYOUT = ObsLayout(CRITIC_EXTRA_FIELDS)

if ACTOR_LAYOUT.width != ACTOR_OBS_DIM:
    raise RuntimeError(f"Actor layout is {ACTOR_LAYOUT.width}, expected {ACTOR_OBS_DIM}")
if ACTOR_LAYOUT.width + CRITIC_EXTRA_LAYOUT.width != CRITIC_OBS_DIM:
    raise RuntimeError(
        f"Critic layout is {ACTOR_LAYOUT.width + CRITIC_EXTRA_LAYOUT.width}, "
        f"expected {CRITIC_OBS_DIM}"
    )


def encode_joint_positions(joint_pos: torch.Tensor) -> torch.Tensor:
    """Use direct J1--J6 and periodic sin/cos encoding for J7."""
    if joint_pos.shape[-1] != 7:
        raise ValueError(f"Expected seven arm joints, got {joint_pos.shape}")
    return torch.cat(
        (joint_pos[..., :6], torch.sin(joint_pos[..., 6:7]), torch.cos(joint_pos[..., 6:7])),
        dim=-1,
    )


def build_actor_observation(
    *,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    plug_to_target_pose: torch.Tensor,
    plug_twist: torch.Tensor,
    wrist_wrench: torch.Tensor,
    cable_root_tension: torch.Tensor,
    previous_action: torch.Tensor,
) -> torch.Tensor:
    """Assemble exactly 40 non-privileged values."""
    actor = torch.cat(
        (
            encode_joint_positions(joint_pos),
            joint_vel,
            plug_to_target_pose,
            plug_twist,
            wrist_wrench,
            cable_root_tension,
            previous_action,
        ),
        dim=-1,
    )
    if actor.shape[-1] != ACTOR_OBS_DIM:
        raise RuntimeError(f"Actor observation has shape {actor.shape}, expected width {ACTOR_OBS_DIM}")
    return actor


def build_critic_observation(
    actor: torch.Tensor,
    *,
    cable_directions: torch.Tensor,
    cable_com: torch.Tensor,
    cable_tail_position: torch.Tensor,
    cable_max_curvature: torch.Tensor,
    cable_strain: torch.Tensor,
    cable_contact_counts: torch.Tensor,
    clean_target_position_error: torch.Tensor,
    latch_angle: torch.Tensor,
) -> torch.Tensor:
    """Append 26 privileged cable/geometry/latch values to the actor."""
    critic = torch.cat(
        (
            actor,
            cable_directions,
            cable_com,
            cable_tail_position,
            cable_max_curvature,
            cable_strain,
            cable_contact_counts,
            clean_target_position_error,
            latch_angle,
        ),
        dim=-1,
    )
    if critic.shape[-1] != CRITIC_OBS_DIM:
        raise RuntimeError(f"Critic observation has shape {critic.shape}, expected width {CRITIC_OBS_DIM}")
    return critic
