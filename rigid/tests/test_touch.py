"""Regression checks for tactile inputs, blind ablation and reward memory."""

from types import SimpleNamespace

import torch
from rj45_newton.tasks.rj45_insert.touch_env import TouchEnv


def test_policy_has_no_cavity_truth_and_blinding_removes_force_history():
    zeros = torch.zeros(2, 3)
    clean = torch.ones(2, 2)
    env = SimpleNamespace(
        _plug_pose_w=lambda: (zeros, None),
        _compute_cavity_terms=lambda *_: {
            "lateral_components": clean,
            "insertion_depth": clean[:, 0],
            "align_rad": clean[:, 1],
        },
        episode_length_buf=torch.tensor([1, 1]),
        origin=zeros.clone(),
        prev_pos=zeros.clone(),
        command=zeros.clone(),
        _wrench_ema=torch.ones(2, 6),
        last_force=zeros + 1.0,
        _contact_force_norm=torch.ones(2),
        blind=False,
    )
    obs = TouchEnv._get_observations(env)
    clean.mul_(2.0)
    changed = TouchEnv._get_observations(env)
    assert obs["policy"].shape == (2, 18)
    assert torch.equal(obs["policy"], changed["policy"])
    assert not torch.equal(obs["critic"], changed["critic"])
    assert torch.all(obs["policy"][:, 9:] > 0)
    env.blind = True
    assert not TouchEnv._get_observations(env)["policy"].any()


def test_no_repeated_contact_or_depth_bonus():
    flags = torch.zeros(2, dtype=torch.bool)
    env = SimpleNamespace(
        _last_insertion_depth=torch.tensor([0.0, 0.004]),
        _last_lateral_error=torch.zeros(2),
        _contact_force_norm=torch.tensor([0.2, 0.2]),
        max_force=torch.zeros(2),
        seen=flags.clone(),
        lip=flags.clone(),
        best=torch.zeros(2),
        _last_in_bounds_xy=~flags,
        command=torch.zeros(2, 3),
        _last_success=flags,
        _last_over_force=flags,
        _last_through_bottom=flags,
        trace=None,
    )
    first = TouchEnv._get_rewards(env)
    again = TouchEnv._get_rewards(env)
    torch.testing.assert_close(first - again, torch.tensor([0.25, 6.0]))
    env._last_insertion_depth[:] = 0.014
    TouchEnv._get_rewards(env)
    torch.testing.assert_close(env.best, torch.tensor([0.0, 0.004]))
