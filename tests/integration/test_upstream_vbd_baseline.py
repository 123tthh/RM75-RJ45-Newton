# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/using-vbd-solver.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/newton-manager-abstraction.md

"""Validate the generated G3 headless upstream VBD baseline evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "logs/g3_upstream_vbd/summary.json"
STEPS = ROOT / "logs/g3_upstream_vbd/steps.jsonl"


def load_summary() -> dict:
    if not SUMMARY.is_file():
        pytest.skip("Run scripts/04_run_upstream_rj45_headless.py to generate G3 evidence")
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


def test_upstream_baseline_is_finite_and_overflow_free() -> None:
    summary = load_summary()
    assert summary["steps"] == 600
    assert summary["all_finite"]
    assert summary["contact_overflow_total"] == 0
    assert summary["passed"]


def test_upstream_baseline_runs_both_scripted_phases() -> None:
    summary = load_summary()
    assert summary["phases"] == ["free_drag", "socket_insertion"]
    assert summary["one_way_only"]
    assert summary["uses_kinematic_cable_prefix"]


def test_upstream_baseline_length_and_reset_are_bounded() -> None:
    summary = load_summary()
    thresholds = summary["pass_thresholds"]
    assert summary["max_cable_length_relative_error"] <= thresholds["max_length_relative_error"]
    assert summary["reset_max_abs_error"] <= thresholds["max_reset_error"]
    assert len(STEPS.read_text(encoding="utf-8").splitlines()) == 600
