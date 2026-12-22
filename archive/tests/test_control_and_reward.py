# 本地文档参考：
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
import torch

from rj45_newton.controllers.osc import osc_torque
from rj45_newton.controllers.wrench_estimator import WrenchEstimator
from rj45_newton.tasks.rj45_insert.rj45_insert_control import constrain_insertion_target_step
from rj45_newton.tasks.rj45_insert.rj45_insert_rewards import RewardWeights, compute_reward, compute_reward_terms


def _reward_terms_at(
    depth_m: float,
    axis_error_deg: float = 0.0,
    *,
    in_bounds: bool = True,
    within_depth_upper_bound: bool = True,
):
    """构造无动作、无接触的单环境奖励输入，便于精确检查各分量尺度。"""
    return compute_reward_terms(
        keypoint_distance=torch.zeros(1),
        axis_error=torch.tensor([axis_error_deg]),
        insertion_depth=torch.tensor([depth_m]),
        latch_pressed=torch.zeros(1, dtype=torch.bool),
        success=torch.zeros(1, dtype=torch.bool),
        action=torch.zeros((1, 6)),
        force_norm=torch.zeros(1),
        align_threshold=5.0,
        force_limit=30.0,
        reward_in_bounds_xy=torch.tensor([in_bounds]),
        reward_within_depth_upper_bound=torch.tensor([within_depth_upper_bound]),
        boundary_insertion_depth=torch.tensor([depth_m]),
    )


def test_reward_scale_at_entrance_is_about_one():
    """入口处只有降权后的关键点和轴对齐奖励，总密集奖励应约为 0.65。"""
    terms = _reward_terms_at(0.0)
    assert torch.isclose(terms["total"][0], torch.tensor(0.65), atol=1.0e-6)


def test_reward_scale_at_95mm_is_depth_peak():
    """对齐插入 9.5 mm 时分段深度项应处于峰值。"""
    terms = _reward_terms_at(0.0095)
    assert terms["r_depth"][0].item() > 3.0
    assert terms["total"][0].item() > 4.0


def test_depth_reward_guides_monotonic_descent_from_entrance_to_target():
    """入口至目标深度必须持续增益，防止策略再次学成悬停或向上运动。"""
    depths = (0.0, 0.002, 0.005, 0.008, 0.0095)
    rewards = [_reward_terms_at(depth)["r_depth"][0].item() for depth in depths]
    assert rewards[0] == 0.0
    assert all(next_reward > reward for reward, next_reward in zip(rewards, rewards[1:]))
    assert rewards[1] > 0.3
    assert 0.9 < rewards[2] < 1.2


def test_phase_one_lateral_reward_is_stronger_when_centered_and_depth_is_gated():
    """Before descent, center first; no depth reward may leak through while off-axis."""
    terms = compute_reward_terms(
        keypoint_distance=torch.zeros(2),
        axis_error=torch.zeros(2),
        insertion_depth=torch.tensor([-0.010, 0.004]),
        lateral_error=torch.tensor([0.0, 0.002]),
        lateral_ready_m=0.0015,
        lateral_reward_sigma_m=0.0015,
        latch_pressed=torch.zeros(2, dtype=torch.bool),
        success=torch.zeros(2, dtype=torch.bool),
        action=torch.zeros((2, 6)),
        force_norm=torch.zeros(2),
        align_threshold=5.0,
        force_limit=30.0,
        weights=RewardWeights(lateral_position=0.75),
    )
    assert torch.isclose(terms["r_lateral"][0], torch.tensor(0.75), atol=1.0e-6)
    assert terms["r_lateral"][1].item() == 0.0
    assert terms["r_depth"][1].item() == 0.0


def test_depth_progress_and_hold_rewards_require_aligned_insertion():
    """Progress and residence reward must reinforce only the final mating phase."""
    terms = compute_reward_terms(
        keypoint_distance=torch.zeros(3),
        axis_error=torch.zeros(3),
        insertion_depth=torch.tensor([0.006, 0.0095, 0.0095]),
        lateral_error=torch.tensor([0.0, 0.0, 0.002]),
        lateral_ready_m=0.0015,
        depth_progress_delta_m=torch.tensor([0.0003, 0.0003, 0.0003]),
        latch_pressed=torch.zeros(3, dtype=torch.bool),
        success=torch.zeros(3, dtype=torch.bool),
        action=torch.zeros((3, 6)),
        force_norm=torch.zeros(3),
        align_threshold=5.0,
        force_limit=30.0,
        weights=RewardWeights(depth_progress=100.0, depth_hold=0.75),
    )
    assert torch.isclose(terms["r_depth_progress"][0], torch.tensor(0.03), atol=1.0e-6)
    assert terms["r_depth_hold"][0].item() == 0.0
    assert torch.isclose(terms["r_depth_hold"][1], torch.tensor(0.75), atol=1.0e-6)
    assert terms["r_depth_progress"][2].item() == 0.0
    assert terms["r_depth_hold"][2].item() == 0.0


def test_depth_reward_normalization_and_target_are_configurable():
    """归一化尺度与峰值深度必须能由环境参数覆盖，而非隐藏为函数常量。"""
    terms = compute_reward_terms(
        keypoint_distance=torch.zeros(1),
        axis_error=torch.zeros(1),
        insertion_depth=torch.tensor([0.004]),
        latch_pressed=torch.zeros(1, dtype=torch.bool),
        success=torch.zeros(1, dtype=torch.bool),
        action=torch.zeros((1, 6)),
        force_norm=torch.zeros(1),
        align_threshold=5.0,
        force_limit=30.0,
        depth_target_m=0.008,
        depth_normalization_m=0.008,
        depth_sigma_m=0.001,
    )
    assert torch.isclose(terms["r_depth"][0], torch.tensor(1.0), atol=1.0e-6)


def test_reward_scale_at_95mm_degrades_smoothly_when_misaligned():
    """轴误差 3° 时深度奖励应平滑下降，但不得像旧硬门那样直接归零。"""
    terms = _reward_terms_at(0.0095, axis_error_deg=3.0)
    assert 3.0 < terms["r_depth"][0].item() < 4.0


def test_reward_scale_at_11mm_backstop_has_fallen_past_peak():
    """插入到 11 mm 后挡板附近时，深度奖励应已明显低于 9.5 mm 峰值。"""
    peak = _reward_terms_at(0.0095)
    backstop = _reward_terms_at(0.011)
    assert backstop["r_depth"][0].item() < peak["r_depth"][0].item()
    assert 1.0 < backstop["r_depth"][0].item() < 2.0


def test_reward_scale_outside_cavity_has_no_positive_terms():
    """入口矩形外必须屏蔽全部正奖励，仅保留可能存在的惩罚。"""
    terms = _reward_terms_at(0.0095, in_bounds=False)
    for name in ("r_kp", "r_axis", "r_depth", "r_latch", "r_success"):
        assert terms[name][0].item() == 0.0
    assert terms["total"][0].item() <= 0.0


def test_depth_upper_gate_removes_all_positive_terms_after_backstop():
    """到达物理内腔底面后，全部正奖励必须关闭且总奖励为负。"""
    terms = _reward_terms_at(0.013, within_depth_upper_bound=False)
    for name in ("r_kp", "r_axis", "r_depth", "r_latch", "r_success"):
        assert terms[name][0].item() == 0.0
    assert terms["p_overshoot"][0].item() > 0.0
    assert terms["total"][0].item() < 0.0


def test_lateral_constraint_blocks_descent_until_plug_is_centered():
    """Sideways drift at the mouth must freeze downward target motion, not add push force."""
    axis = torch.tensor([[0.0, 0.0, -1.0]])
    basis = torch.eye(3).unsqueeze(0)
    center = torch.zeros((1, 3))
    target = torch.tensor([[0.0, 0.0, 0.010]])
    command_down = torch.tensor([[0.0, 0.0, -0.001]])
    slipped_plug = torch.tensor([[0.002, 0.0, 0.010]])
    constrained, ready, blocked = constrain_insertion_target_step(
        plug_pos_w=slipped_plug,
        previous_target_pos_w=target,
        command_delta_w=command_down,
        cavity_entrance_center_w=center,
        cavity_basis_w=basis,
        cavity_axis_w=axis,
        activation_depth_m=-0.020,
        lateral_ready_m=0.0015,
        lateral_target_limit_m=0.001,
        max_axial_step_m=0.00025,
    )
    assert not ready.item()
    assert blocked.item()
    assert torch.allclose(constrained[:, 2], target[:, 2])
    assert torch.allclose(constrained[:, 0], torch.zeros(1))


def test_lateral_constraint_removes_stale_downward_target_until_aligned():
    """A previous downward target must not pull an off-center plug into the wall."""
    axis = torch.tensor([[0.0, 0.0, -1.0]])
    basis = torch.eye(3).unsqueeze(0)
    center = torch.zeros((1, 3))
    # The plug is 10 mm above the mouth, but an older command left a target
    # 2 mm inside the cavity.  Alignment mode must restore the Z target to
    # the measured plug plane while keeping the XY target centered.
    slipped_plug = torch.tensor([[0.002, 0.0, 0.010]])
    stale_downward_target = torch.tensor([[0.0, 0.0, -0.002]])
    constrained, ready, blocked = constrain_insertion_target_step(
        plug_pos_w=slipped_plug,
        previous_target_pos_w=stale_downward_target,
        command_delta_w=torch.zeros((1, 3)),
        cavity_entrance_center_w=center,
        cavity_basis_w=basis,
        cavity_axis_w=axis,
        activation_depth_m=-0.020,
        lateral_ready_m=0.0015,
        lateral_target_limit_m=0.001,
        max_axial_step_m=0.00025,
    )
    assert not ready.item()
    assert not blocked.item()  # No new descent was requested this frame.
    assert torch.allclose(constrained[:, 2], slipped_plug[:, 2])
    assert torch.allclose(constrained[:, 0], torch.zeros(1))


def test_lateral_constraint_caps_downward_step_and_allows_retreat_when_misaligned():
    """The guard limits positive insertion steps but never traps a sideways plug in the socket."""
    axis = torch.tensor([[0.0, 0.0, -1.0]])
    basis = torch.eye(3).unsqueeze(0)
    center = torch.zeros((1, 3))
    target = torch.tensor([[0.0, 0.0, 0.010]])
    centered_plug = target.clone()
    down_target, ready, blocked = constrain_insertion_target_step(
        plug_pos_w=centered_plug,
        previous_target_pos_w=target,
        command_delta_w=torch.tensor([[0.005, 0.0, -0.001]]),
        cavity_entrance_center_w=center,
        cavity_basis_w=basis,
        cavity_axis_w=axis,
        activation_depth_m=-0.020,
        lateral_ready_m=0.0015,
        lateral_target_limit_m=0.001,
        max_axial_step_m=0.00025,
    )
    assert ready.item() and not blocked.item()
    assert torch.allclose(down_target[:, 2], torch.tensor([0.00975]))
    assert torch.allclose(down_target[:, 0], torch.tensor([0.001]))

    retreat_target, _, retreat_blocked = constrain_insertion_target_step(
        plug_pos_w=torch.tensor([[0.002, 0.0, 0.010]]),
        previous_target_pos_w=target,
        command_delta_w=torch.tensor([[0.0, 0.0, 0.001]]),
        cavity_entrance_center_w=center,
        cavity_basis_w=basis,
        cavity_axis_w=axis,
        activation_depth_m=-0.020,
        lateral_ready_m=0.0015,
        lateral_target_limit_m=0.001,
        max_axial_step_m=0.00025,
    )
    assert not retreat_blocked.item()
    assert torch.allclose(retreat_target[:, 2], torch.tensor([0.01025]))


def test_lateral_constraint_tightens_target_window_and_descent_step_after_entry():
    """After 2 mm insertion, the controller must favor centered, slow final mating."""
    axis = torch.tensor([[0.0, 0.0, -1.0]])
    basis = torch.eye(3).unsqueeze(0)
    center = torch.zeros((1, 3))
    plug = torch.tensor([[0.0, 0.0, -0.003]])
    target, ready, blocked = constrain_insertion_target_step(
        plug_pos_w=plug,
        previous_target_pos_w=plug,
        command_delta_w=torch.tensor([[0.001, 0.0, -0.001]]),
        cavity_entrance_center_w=center,
        cavity_basis_w=basis,
        cavity_axis_w=axis,
        activation_depth_m=-0.020,
        lateral_ready_m=0.0015,
        lateral_target_limit_m=0.001,
        max_axial_step_m=0.00025,
        deepening_start_depth_m=0.002,
        deep_lateral_target_limit_m=0.0006,
        deep_max_axial_step_m=0.00015,
    )
    assert ready.item() and not blocked.item()
    assert torch.allclose(target[:, 0], torch.tensor([0.0006]))
    assert torch.allclose(target[:, 2], torch.tensor([-0.00315]))


def test_overshoot_penalty_starts_after_usable_depth_and_grows():
    """超过可用深度后惩罚应连续增长，且穿底时足以抵消深度奖励。"""
    at_usable = _reward_terms_at(0.011)
    in_margin = _reward_terms_at(0.012)
    at_backstop = _reward_terms_at(0.013, within_depth_upper_bound=False)
    assert at_usable["p_overshoot"][0].item() == 0.0
    assert 0.0 < in_margin["p_overshoot"][0].item() < at_backstop["p_overshoot"][0].item()
    assert at_backstop["p_overshoot"][0].item() >= 3.9


def test_reward_increases_with_keypoint_distance_and_depth():
    action = torch.zeros((2, 6))
    reward = compute_reward(
        keypoint_distance=torch.tensor([0.05, 0.005]),
        axis_error=torch.tensor([2.0, 2.0]),
        insertion_depth=torch.tensor([0.0, 0.01]),
        latch_pressed=torch.zeros(2, dtype=torch.bool),
        success=torch.zeros(2, dtype=torch.bool),
        action=action,
        force_norm=torch.zeros(2),
        align_threshold=5.0,
        force_limit=30.0,
    )
    assert reward[1] > reward[0]


def test_osc_adds_gravity_when_error_is_zero():
    jacobian = torch.zeros((1, 6, 7))
    joint_pos = torch.zeros((1, 7))
    joint_vel = torch.zeros((1, 7))
    q_center = torch.zeros((1, 7))
    gravity = torch.arange(7.0).view(1, 7)
    torque = osc_torque(
        torch.zeros((1, 6)),
        jacobian,
        joint_vel,
        800.0,
        60.0,
        1.0,
        joint_pos,
        q_center,
        5.0,
        gravity,
    )
    assert torch.allclose(torque, gravity)


def test_wrench_estimator_ema_and_bias():
    estimator = WrenchEstimator(num_envs=1, device="cpu", alpha=0.5)
    estimator.set_bias(torch.ones((1, 6)))
    first = estimator.estimate(torch.full((1, 6), 3.0))
    second = estimator.estimate(torch.full((1, 6), 3.0))
    assert torch.allclose(first, torch.ones((1, 6)))
    assert torch.allclose(second, torch.full((1, 6), 1.5))


def test_overforce_penalty_activates_above_limit():
    terms = compute_reward_terms(
        keypoint_distance=torch.zeros(2),
        axis_error=torch.zeros(2),
        insertion_depth=torch.zeros(2),
        latch_pressed=torch.zeros(2, dtype=torch.bool),
        success=torch.zeros(2, dtype=torch.bool),
        action=torch.zeros((2, 6)),
        force_norm=torch.tensor([29.0, 35.0]),
        align_threshold=5.0,
        force_limit=30.0,
    )
    assert terms["p_force"][0].item() == 0.0
    assert terms["p_force"][1].item() > 0.0


def test_boundary_penalty_activates_outside_cavity_even_above_entrance():
    terms = compute_reward_terms(
        keypoint_distance=torch.zeros(3),
        axis_error=torch.zeros(3),
        insertion_depth=torch.zeros(3),
        latch_pressed=torch.zeros(3, dtype=torch.bool),
        success=torch.zeros(3, dtype=torch.bool),
        action=torch.zeros((3, 6)),
        force_norm=torch.zeros(3),
        align_threshold=5.0,
        force_limit=30.0,
        boundary_lateral_components=torch.tensor([
            [0.000, 0.000],
            [0.008, 0.000],
            [0.008, 0.000],
        ]),
        boundary_insertion_depth=torch.tensor([0.000, -0.010, 0.000]),
    )
    assert terms["p_boundary"][0].item() == 0.0
    assert terms["p_boundary"][1].item() > 0.0
    assert terms["p_boundary"][2].item() > 0.0


def test_axis_reward_and_far_penalty_remove_upward_escape_incentive():
    """A plug far above the entrance cannot retain the full alignment reward."""
    near = _reward_terms_at(-0.010)
    far = _reward_terms_at(-0.200)
    assert far["r_axis"][0].item() < near["r_axis"][0].item() * 0.001
    assert near["p_far_from_entrance"][0].item() == 0.0
    assert far["p_far_from_entrance"][0].item() > 0.0


def test_positive_reward_is_strictly_gated_by_cavity_xy_projection():
    terms = compute_reward_terms(
        keypoint_distance=torch.zeros(2),
        axis_error=torch.zeros(2),
        insertion_depth=torch.full((2,), 0.019),
        latch_pressed=torch.ones(2, dtype=torch.bool),
        success=torch.ones(2, dtype=torch.bool),
        action=torch.zeros((2, 6)),
        force_norm=torch.zeros(2),
        align_threshold=5.0,
        force_limit=30.0,
        reward_in_bounds_xy=torch.tensor([True, False]),
        boundary_lateral_components=torch.tensor([
            [0.000, 0.000],
            [0.008, 0.000],
        ]),
        boundary_insertion_depth=torch.zeros(2),
    )
    for name in ("r_kp", "r_axis", "r_depth", "r_latch", "r_success"):
        assert terms[name][0].item() >= 0.0
        assert terms[name][1].item() == 0.0
    assert terms["total"][1].item() < 0.0
