# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
import torch
from rj45_newton.tasks.rj45_insert.rj45_insert_success import (
    depth_through_bottom_in_cavity_mask,
    depth_through_bottom_mask,
    update_success_counter,
)


def _step(
    depth: float,
    lateral: float,
    error: float,
    speed: float,
    counter: torch.Tensor,
    hold: int = 3,
):
    return update_success_counter(
        torch.tensor([depth]),
        torch.tensor([lateral]),
        torch.tensor([error]),
        torch.tensor([speed]),
        counter,
        success_depth_m=0.008,
        success_lateral_m=0.002,
        align_threshold=0.05,
        velocity_tolerance=0.01,
        hold_steps=hold,
    )


def test_not_deep_fails():
    counter, success = _step(0.007, 0.0, 0.0, 0.0, torch.zeros(1, dtype=torch.long))
    assert not success.item() and counter.item() == 0


def test_deep_but_lateral_fails():
    counter, success = _step(0.009, 0.003, 0.0, 0.0, torch.zeros(1, dtype=torch.long))
    assert not success.item() and counter.item() == 0


def test_deep_but_moving_fails():
    _, success = _step(0.009, 0.0, 0.0, 0.1, torch.zeros(1, dtype=torch.long))
    assert not success.item()


def test_held_succeeds():
    counter = torch.zeros(1, dtype=torch.long)
    for _ in range(3):
        counter, success = _step(0.009, 0.0, 0.0, 0.0, counter)
    assert success.item()


def test_deep_but_outside_cavity_bounds_fails():
    counter, success = update_success_counter(
        torch.tensor([0.009]),
        torch.tensor([0.001]),
        torch.tensor([0.0]),
        torch.tensor([0.0]),
        torch.zeros(1, dtype=torch.long),
        success_depth_m=0.008,
        success_lateral_m=0.002,
        align_threshold=0.05,
        velocity_tolerance=0.01,
        hold_steps=1,
        lateral_components=torch.tensor([[0.008, 0.0]]),
        cavity_half_width_m=0.0075,
        cavity_half_height_m=0.00675,
    )
    assert not success.item() and counter.item() == 0


def test_deep_but_plug_footprint_outside_insertion_rectangle_fails():
    counter, success = update_success_counter(
        torch.tensor([0.009]),
        torch.tensor([0.001]),
        torch.tensor([0.0]),
        torch.tensor([0.0]),
        torch.zeros(1, dtype=torch.long),
        success_depth_m=0.008,
        success_lateral_m=0.002,
        align_threshold=0.05,
        velocity_tolerance=0.01,
        hold_steps=1,
        lateral_components=torch.tensor([[0.001, 0.0]]),
        cavity_half_width_m=0.0075,
        cavity_half_height_m=0.00675,
        insertion_region_mask=torch.tensor([False]),
    )
    assert not success.item() and counter.item() == 0


def test_deep_but_past_backstop_fails():
    counter, success = _step(0.014, 0.0, 0.0, 0.0, torch.zeros(1, dtype=torch.long), hold=1)
    assert not success.item() and counter.item() == 0


def test_through_bottom_mask_triggers_at_physical_total_depth():
    through_bottom = depth_through_bottom_mask(torch.tensor([0.0129, 0.013, 0.030]))
    assert torch.equal(through_bottom, torch.tensor([False, True, True]))


def test_through_bottom_termination_requires_strict_cavity_footprint():
    through_bottom = depth_through_bottom_in_cavity_mask(
        torch.tensor([0.013, 0.013, 0.0129]),
        torch.tensor([True, False, True]),
    )
    assert torch.equal(through_bottom, torch.tensor([True, False, False]))
