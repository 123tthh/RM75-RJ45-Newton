# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/create_direct_rl_env.md
# /home/gtk/Downloads/CODEX_RM75_RJ45_MJWARP_VBD_COUPLED_RL_BUILD_v2_VERIFIED.md
# /home/gtk/Downloads/CODEX_RM75_RJ45_CONNECTOR_TO_VBD_REFACTOR.md
"""CPU contract tests for reset anchors, 40/65 observations, success, and rewards."""

import json
from pathlib import Path

import torch

from rm75_rj45_coupled.tasks.rj45_insert.constants import ACTOR_OBS_DIM, CRITIC_OBS_DIM
from rm75_rj45_coupled.tasks.rj45_insert.curriculum import (
    CurriculumStage,
    privileged_teacher_action,
    sample_reset_offsets,
)
from rm75_rj45_coupled.tasks.rj45_insert.observations import (
    ACTOR_LAYOUT,
    CRITIC_EXTRA_LAYOUT,
    build_actor_observation,
    build_critic_observation,
)
from rm75_rj45_coupled.tasks.rj45_insert.rewards import compute_stage_i_reward, compute_stage_r_reward
from rm75_rj45_coupled.tasks.rj45_insert.reset_anchors import (
    load_reset_anchors,
    sample_reset_joint_positions,
)
from rm75_rj45_coupled.tasks.rj45_insert.success import update_insertion_success, update_stage_r_success


ROOT = Path(__file__).resolve().parents[1]


def test_latch_event_memory_sequence() -> None:
    """Verify latch event flags progress correctly through deflection->release."""
    from rm75_rj45_coupled.tasks.rj45_insert.task_core import AsymmetricInsertionTaskCore

    num_envs = 4
    device = "cpu"
    core = AsymmetricInsertionTaskCore(num_envs, device)

    # Initially all flags should be False
    assert not core.latch_deflection_seen.any()
    assert not core.latch_release_seen.any()
    assert not core.latch_event_complete.any()

    # Simulate deflection seen in env 0 and 1
    core.latch_deflection_seen[0:2] = True
    assert core.latch_deflection_seen[0] and core.latch_deflection_seen[1]
    assert not core.latch_deflection_seen[2] and not core.latch_deflection_seen[3]

    # Simulate release seen in env 0 (both deflection and release)
    core.latch_release_seen[0] = True
    core.latch_event_complete[0] = True
    assert core.latch_event_complete[0]
    assert not core.latch_event_complete[1]  # deflection only, no release

    # Reset env 0 should clear all flags
    core.reset(torch.tensor([0]))
    assert not core.latch_deflection_seen[0]
    assert not core.latch_release_seen[0]
    assert not core.latch_event_complete[0]

    # Env 1 should remain unchanged
    assert core.latch_deflection_seen[1]
    assert not core.latch_event_complete[1]


def test_latch_event_affects_success_when_required() -> None:
    """Verify success requires latch event when flag is enabled."""
    counter = torch.zeros(3, dtype=torch.long)

    # All conditions met except latch event
    latch_complete = torch.tensor([True, False, False])
    for _ in range(9):
        counter, success = update_insertion_success(
            insertion_depth=torch.tensor([0.009, 0.009, 0.009]),
            lateral_error=torch.tensor([0.001, 0.001, 0.001]),
            axis_error=torch.tensor([0.01, 0.01, 0.01]),
            plug_speed=torch.tensor([0.001, 0.001, 0.001]),
            wrist_force_norm=torch.tensor([10.0, 10.0, 10.0]),
            cable_tension=torch.tensor([0.1, 0.1, 0.1]),
            counter=counter,
            depth_threshold_m=0.008,
            lateral_tolerance_m=0.002,
            axis_tolerance_rad=0.05,
            speed_tolerance_m_s=0.01,
            force_limit_n=30.0,
            tension_limit_n=0.5,
            hold_steps=10,
            latch_event_complete=latch_complete,
            require_latch_event=True,
        )
        assert not success.any()

    # 10th step
    counter, success = update_insertion_success(
        insertion_depth=torch.tensor([0.009, 0.009, 0.009]),
        lateral_error=torch.tensor([0.001, 0.001, 0.001]),
        axis_error=torch.tensor([0.01, 0.01, 0.01]),
        plug_speed=torch.tensor([0.001, 0.001, 0.001]),
        wrist_force_norm=torch.tensor([10.0, 10.0, 10.0]),
        cable_tension=torch.tensor([0.1, 0.1, 0.1]),
        counter=counter,
        depth_threshold_m=0.008,
        lateral_tolerance_m=0.002,
        axis_tolerance_rad=0.05,
        speed_tolerance_m_s=0.01,
        force_limit_n=30.0,
        tension_limit_n=0.5,
        hold_steps=10,
        latch_event_complete=latch_complete,
        require_latch_event=True,
    )
    # Only env 0 with latch_event_complete=True should succeed
    assert success.tolist() == [True, False, False]

    # Test without requiring latch event (backward compatibility)
    counter_no_latch = torch.full((3,), 9, dtype=torch.long)
    counter_no_latch, success_no_latch = update_insertion_success(
        insertion_depth=torch.tensor([0.009, 0.009, 0.009]),
        lateral_error=torch.tensor([0.001, 0.001, 0.001]),
        axis_error=torch.tensor([0.01, 0.01, 0.01]),
        plug_speed=torch.tensor([0.001, 0.001, 0.001]),
        wrist_force_norm=torch.tensor([10.0, 10.0, 10.0]),
        cable_tension=torch.tensor([0.1, 0.1, 0.1]),
        counter=counter_no_latch,
        depth_threshold_m=0.008,
        lateral_tolerance_m=0.002,
        axis_tolerance_rad=0.05,
        speed_tolerance_m_s=0.01,
        force_limit_n=30.0,
        tension_limit_n=0.5,
        hold_steps=10,
        latch_event_complete=None,
        require_latch_event=False,
    )
    # All should succeed when latch event not required
    assert success_no_latch.all()


ROOT = Path(__file__).resolve().parents[1]


def test_asymmetric_observation_contract() -> None:
    batch = 8

    def zeros(width: int) -> torch.Tensor:
        return torch.zeros((batch, width))

    actor = build_actor_observation(
        joint_pos=zeros(7),
        joint_vel=zeros(7),
        plug_to_target_pose=zeros(6),
        plug_twist=zeros(6),
        wrist_wrench=zeros(6),
        cable_root_tension=zeros(1),
        previous_action=zeros(6),
    )
    critic = build_critic_observation(
        actor,
        cable_directions=zeros(12),
        cable_com=zeros(3),
        cable_tail_position=zeros(3),
        cable_max_curvature=zeros(1),
        cable_strain=zeros(1),
        cable_contact_counts=zeros(2),
        clean_target_position_error=zeros(3),
        latch_angle=zeros(1),
    )
    assert ACTOR_LAYOUT.width == ACTOR_OBS_DIM == actor.shape[-1]
    assert ACTOR_LAYOUT.width + CRITIC_EXTRA_LAYOUT.width == CRITIC_OBS_DIM == critic.shape[-1]
    assert torch.isfinite(actor).all()
    assert torch.isfinite(critic).all()


def test_success_requires_consecutive_hold() -> None:
    counter = torch.zeros(2, dtype=torch.long)
    for _ in range(9):
        counter, success = update_stage_r_success(
            position_error=torch.tensor([0.001, 0.010]),
            axis_error=torch.tensor([0.01, 0.01]),
            plug_speed=torch.tensor([0.001, 0.001]),
            cable_tension=torch.tensor([1.0, 1.0]),
            counter=counter,
            position_tolerance=0.005,
            axis_tolerance=0.05,
            speed_tolerance=0.02,
            tension_limit=15.0,
            hold_steps=10,
        )
        assert not success.any()
    counter, success = update_stage_r_success(
        position_error=torch.tensor([0.001, 0.010]),
        axis_error=torch.tensor([0.01, 0.01]),
        plug_speed=torch.tensor([0.001, 0.001]),
        cable_tension=torch.tensor([1.0, 1.0]),
        counter=counter,
        position_tolerance=0.005,
        axis_tolerance=0.05,
        speed_tolerance=0.02,
        tension_limit=15.0,
        hold_steps=10,
    )
    assert success.tolist() == [True, False]


def test_reward_is_finite_and_prefers_target() -> None:
    target_reward, _ = compute_stage_r_reward(
        position_error=torch.tensor([0.0]),
        axis_error=torch.tensor([0.0]),
        success=torch.tensor([True]),
        action=torch.zeros((1, 6)),
        previous_action=torch.zeros((1, 6)),
        joint_limit_violation=torch.tensor([False]),
        cable_tension=torch.tensor([1.0]),
        cable_max_curvature=torch.tensor([1.0]),
        tension_limit=15.0,
        curvature_limit=20.0,
    )
    far_reward, _ = compute_stage_r_reward(
        position_error=torch.tensor([0.10]),
        axis_error=torch.tensor([0.5]),
        success=torch.tensor([False]),
        action=torch.ones((1, 6)),
        previous_action=torch.zeros((1, 6)),
        joint_limit_violation=torch.tensor([False]),
        cable_tension=torch.tensor([1.0]),
        cable_max_curvature=torch.tensor([1.0]),
        tension_limit=15.0,
        curvature_limit=20.0,
    )
    assert torch.isfinite(target_reward).all() and torch.isfinite(far_reward).all()
    assert target_reward.item() > far_reward.item()


def test_reach_reset_distribution_is_10_to_20_cm_and_diagonal() -> None:
    offsets, rotations = sample_reset_offsets(
        num_samples=4096,
        stage=CurriculumStage.REACH,
        device="cpu",
        generator=torch.Generator().manual_seed(7),
    )
    assert offsets.shape == (4096, 3)
    assert rotations.shape == (4096, 3)
    assert torch.all((offsets[:, 2] >= 0.10) & (offsets[:, 2] <= 0.20))
    assert torch.max(torch.abs(offsets[:, :2])).item() <= 0.040001
    assert torch.any(torch.linalg.norm(offsets[:, :2], dim=-1) > 0.03)
    assert torch.isfinite(offsets).all() and torch.isfinite(rotations).all()


def test_privileged_teacher_is_bounded_and_reduces_lateral_error() -> None:
    clean_pos_error = torch.tensor([[0.010, -0.006, -0.020]])
    clean_rot_error = torch.tensor([[0.01, -0.02, 0.0]])
    axis = torch.tensor([[0.0, 0.0, -1.0]])
    action = privileged_teacher_action(
        clean_position_error=clean_pos_error,
        clean_rotation_error=clean_rot_error,
        insertion_axis=axis,
        position_action_scale_m=0.002,
        rotation_action_scale_rad=0.004,
    )
    assert action.shape == (1, 6)
    assert torch.max(torch.abs(action)).item() <= 1.0
    assert action[0, 0] > 0.0 and action[0, 1] < 0.0
    aligned_action = privileged_teacher_action(
        clean_position_error=torch.tensor([[0.0, 0.0, -0.020]]),
        clean_rotation_error=torch.zeros((1, 3)),
        insertion_axis=axis,
        position_action_scale_m=0.002,
        rotation_action_scale_rad=0.004,
    )
    # Socket +Z is outward/up; a plug above the mouth has a negative target
    # error in Z, so the teacher must command a world -Z descent.
    assert aligned_action[0, 2] < 0.0


def test_insertion_success_requires_depth_alignment_and_hold() -> None:
    counter = torch.zeros(3, dtype=torch.long)
    for _ in range(10):
        counter, success = update_insertion_success(
            insertion_depth=torch.tensor([0.019, 0.017, 0.019]),
            lateral_error=torch.tensor([0.001, 0.001, 0.003]),
            axis_error=torch.tensor([0.01, 0.01, 0.01]),
            plug_speed=torch.tensor([0.001, 0.001, 0.001]),
            wrist_force_norm=torch.tensor([5.0, 5.0, 5.0]),
            cable_tension=torch.tensor([0.1, 0.1, 0.1]),
            counter=counter,
            depth_threshold_m=0.018,
            lateral_tolerance_m=0.002,
            axis_tolerance_rad=0.05,
            speed_tolerance_m_s=0.01,
            force_limit_n=30.0,
            tension_limit_n=0.5,
            hold_steps=10,
        )
    assert success.tolist() == [True, False, False]


def test_through_bottom_masks_positive_insertion_reward() -> None:
    common = dict(
        keypoint_distance=torch.tensor([0.0]),
        axis_error=torch.tensor([0.0]),
        lateral_error=torch.tensor([0.0]),
        success=torch.tensor([False]),
        action=torch.zeros((1, 6)),
        previous_action=torch.zeros((1, 6)),
        wrist_force_norm=torch.tensor([0.0]),
        wrist_torque_norm=torch.tensor([0.0]),
        cable_tension=torch.tensor([0.0]),
        cable_max_curvature=torch.tensor([0.0]),
        usable_depth_m=0.02238461494445798,
        total_depth_m=0.022961538461538456,
        lateral_limit_m=0.002,
        force_limit_n=30.0,
        torque_limit_nm=3.0,
        tension_limit_n=0.5,
        curvature_limit_rad_m=20.0,
    )
    valid, valid_terms = compute_stage_i_reward(
        insertion_depth=torch.tensor([0.018]),
        through_bottom=torch.tensor([False]),
        **common,
    )
    invalid, invalid_terms = compute_stage_i_reward(
        insertion_depth=torch.tensor([0.023]),
        through_bottom=torch.tensor([True]),
        **common,
    )
    assert valid_terms["depth"].item() > 0.0
    assert invalid_terms["depth"].item() == 0.0
    assert invalid.item() < valid.item()


def test_insertion_reward_has_center_progress_and_hold_phases() -> None:
    common = dict(
        keypoint_distance=torch.tensor([0.010]),
        axis_error=torch.tensor([0.0]),
        success=torch.tensor([False]),
        through_bottom=torch.tensor([False]),
        action=torch.zeros((1, 6)),
        previous_action=torch.zeros((1, 6)),
        wrist_force_norm=torch.tensor([0.0]),
        wrist_torque_norm=torch.tensor([0.0]),
        cable_tension=torch.tensor([0.0]),
        cable_max_curvature=torch.tensor([0.0]),
        usable_depth_m=0.009231908888621255,
        total_depth_m=0.011231908888621255,
        lateral_limit_m=0.002,
        force_limit_n=30.0,
        torque_limit_nm=3.0,
        tension_limit_n=0.5,
        curvature_limit_rad_m=280.0,
    )
    centered_preinsert, centered_terms = compute_stage_i_reward(
        insertion_depth=torch.tensor([-0.010]),
        lateral_error=torch.tensor([0.0005]),
        **common,
    )
    outside_preinsert, outside_terms = compute_stage_i_reward(
        insertion_depth=torch.tensor([-0.010]),
        lateral_error=torch.tensor([0.0030]),
        **common,
    )
    shallow_insert, shallow_terms = compute_stage_i_reward(
        insertion_depth=torch.tensor([0.001]),
        lateral_error=torch.tensor([0.0005]),
        depth_progress_delta_m=torch.tensor([0.0002]),
        **common,
    )
    target_insert, target_terms = compute_stage_i_reward(
        insertion_depth=torch.tensor([0.009035]),
        lateral_error=torch.tensor([0.0005]),
        depth_progress_delta_m=torch.tensor([0.0002]),
        **common,
    )
    retreat, retreat_terms = compute_stage_i_reward(
        insertion_depth=torch.tensor([0.0085]),
        lateral_error=torch.tensor([0.0005]),
        depth_progress_delta_m=torch.tensor([-0.0002]),
        **common,
    )

    assert centered_terms["lateral_position"].item() > 0.0
    assert outside_terms["lateral_position"].item() == 0.0
    assert outside_terms["lateral_boundary"].item() < 0.0
    assert centered_preinsert.item() > outside_preinsert.item()
    assert shallow_terms["depth"].item() > 0.0
    assert shallow_terms["depth_progress"].item() > 0.0
    assert target_terms["depth_hold"].item() > 0.0
    assert target_insert.item() > shallow_insert.item()
    assert retreat_terms["depth_progress"].item() == 0.0


def test_current_asset_reset_anchors_cover_requested_workspace() -> None:
    payload = json.loads((ROOT / "assets/runtime/rl/reset_anchors.json").read_text(encoding="utf-8"))
    assert payload["passed"]
    assert payload["robot_world_position_w_m"][1] == -0.15
    anchors = payload["anchors"]
    assert set(anchors) == {
        "preinsert_10mm",
        "preinsert_35mm",
        "reach_100mm",
        "reach_diagonal_150mm",
        "reach_diagonal_200mm",
    }
    socket_z = payload["socket_mouth_w_m_from_upright_socket_mesh"][2]
    expected_heights = {
        "preinsert_10mm": 0.010,
        "preinsert_35mm": 0.035,
        "reach_100mm": 0.100,
        "reach_diagonal_150mm": 0.150,
        "reach_diagonal_200mm": 0.200,
    }
    for name, height in expected_heights.items():
        record = anchors[name]
        assert record["passed"]
        assert abs(record["target_position_w_m"][2] - socket_z - height) < 1.0e-9
        assert record["position_error_m"] < 0.001
        assert record["orientation_error_deg"] < 1.0


def test_reset_joint_sampler_uses_verified_reach_bank() -> None:
    anchors = load_reset_anchors(device="cpu")
    samples = sample_reset_joint_positions(
        anchors=anchors,
        num_samples=64,
        stage=CurriculumStage.REACH,
        joint_noise_rad=0.0,
        generator=torch.Generator().manual_seed(11),
    )
    bank = torch.stack(
        [
            anchors["reach_100mm"],
            anchors["reach_diagonal_150mm"],
            anchors["reach_diagonal_200mm"],
        ]
    )
    assert samples.shape == (64, 7)
    assert all(torch.any(torch.all(torch.isclose(sample, bank), dim=-1)) for sample in samples)
