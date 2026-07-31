# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/mjwarp-solver.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/newton-manager-abstraction.md

"""Validate generated G4 RM75 hold and jog evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def load(name: str) -> dict:
    path = ROOT / f"logs/{name}/summary.json"
    if not path.is_file():
        pytest.skip(f"Run the G4 {name} script to generate evidence")
    return json.loads(path.read_text(encoding="utf-8"))


def test_robot_hold_is_stable_and_finite() -> None:
    summary = load("g4_hold")
    assert summary["steps"] == 1000
    assert summary["all_finite"]
    assert not summary["joint_limit_violation"]
    assert summary["max_joint_drift_deg"] < summary["thresholds"]["max_joint_drift_deg"]
    assert summary["passed"]


def test_each_joint_jogs_in_the_correct_direction() -> None:
    summary = load("g4_jog")
    assert summary["direction_ok"]
    assert summary["all_finite"]
    assert not summary["joint_limit_violation"]
    assert {record["joint"] for record in summary["waypoints"]} == set(range(1, 8))
    assert summary["passed"]


def test_jog_settles_and_zero_pose_is_repeatable() -> None:
    summary = load("g4_jog")
    thresholds = summary["thresholds"]
    assert summary["max_terminal_error_deg"] <= thresholds["max_terminal_error_deg"]
    assert summary["max_tail_std_deg"] <= thresholds["max_tail_std_deg"]
    assert summary["max_zero_return_tool_pose_abs_error"] <= thresholds["max_zero_return_tool_pose_abs_error"]

