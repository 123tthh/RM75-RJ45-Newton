# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/newton_physics.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/5.1.0/sensors/isaacsim_sensors_physics_contact.md
# /home/gtk/newton_rm75_ws/external/IsaacLab/source/isaaclab/isaaclab/envs/direct_rl_env.py
"""Contract tests for latch-cycle evidence classification and artifact names."""

from __future__ import annotations

from pathlib import Path

from rm75_rj45_coupled.latch_cycle_evidence import (
    _evidence_summary,
    _force_threshold_summary,
    _insertion_key_window,
    artifact_bundle_paths,
    artifact_paths,
    insertion_evidence_from_report,
)


def _report(*, direct_contact: bool, completed: bool, retained: bool) -> dict:
    return {
        "latch_cycle_trace": [
            {
                "step": 0,
                "phase": "approach",
                "latch_angle_rad": -0.12,
                "socket_latch_contact_count": 1 if direct_contact else 0,
                "socket_latch_normal_n": 2.0 if direct_contact else 0.0,
                "insertion_depth_m": 0.009,
            },
            {
                "step": 1,
                "phase": "withdraw" if completed else "approach",
                "latch_angle_rad": -0.02,
                "socket_latch_contact_count": 1 if direct_contact else 0,
                "socket_latch_normal_n": 1.0 if direct_contact else 0.0,
                "insertion_depth_m": 0.0085,
            },
        ],
        "teacher_latch_cycle_acceptance": {
            "contact_deflection_pass": direct_contact,
            "deflection_pass": direct_contact,
            "completed": completed,
            "withdraw_reengagement_pass": completed,
            "retention_pass": retained,
        },
    }


def test_raw_angle_without_direct_contact_is_not_classified_as_bending() -> None:
    summary = _evidence_summary(_report(direct_contact=False, completed=True, retained=True))
    assert summary["raw_max_abs_angle_rad"] == 0.12
    assert not summary["direct_bend_demonstrated"]
    assert summary["withdrawal_attempted"]
    assert summary["withdrawal_retained"]
    assert summary["withdrawal_blocked_demonstrated"]
    assert not summary["goal_demonstrated"]


def test_goal_requires_both_direct_bending_and_blocked_withdrawal() -> None:
    passed = _evidence_summary(_report(direct_contact=True, completed=True, retained=True))
    pulled_out = _evidence_summary(_report(direct_contact=True, completed=True, retained=False))
    assert passed["goal_demonstrated"]
    assert not pulled_out["withdrawal_blocked_demonstrated"]
    assert not pulled_out["goal_demonstrated"]


def test_split_snapshot_run_combines_insertion_and_pullout_threshold_evidence() -> None:
    insertion_report = _report(direct_contact=True, completed=False, retained=True)
    insertion_report["teacher_latch_cycle_acceptance"].update(
        {
            "contact_release_pass": True,
            "hold_relaxation_pass": True,
            "approach_contact_angle_min_rad": -0.12,
            "hold_final_angle_rad": -0.02,
        }
    )
    pullout_report = {
        "teacher_latch_cycle_config": {"retention_min_depth_m": 0.008},
        "teacher_latch_cycle_acceptance": {
            "withdraw_reengagement_pass": True,
            "retention_pass": False,
        },
        "latch_cycle_trace": [
            {
                "step": 0,
                "phase": "withdraw",
                "latch_angle_rad": -0.02,
                "socket_latch_contact_count": 1,
                "socket_latch_normal_n": 30.0,
                "gripper_axial_force_n": -35.0,
                "insertion_depth_m": 0.0085,
            },
            {
                "step": 1,
                "phase": "withdraw",
                "latch_angle_rad": 0.01,
                "socket_latch_contact_count": 1,
                "socket_latch_normal_n": 40.0,
                "gripper_axial_force_n": -39.0,
                "insertion_depth_m": 0.0079,
            },
            {
                "step": 2,
                "phase": "withdraw",
                "latch_angle_rad": 0.03,
                "socket_latch_contact_count": 1,
                "socket_latch_normal_n": 45.0,
                "gripper_axial_force_n": -40.0,
                "insertion_depth_m": -0.0001,
            },
        ],
    }
    pullout_report["latched_snapshot_insertion_evidence"] = (
        insertion_evidence_from_report(
            insertion_report,
            Path("/tmp/insertion.json"),
        )
    )
    summary = _evidence_summary(pullout_report)
    assert summary["snapshot_direct_bend_demonstrated"]
    assert summary["withdrawal_threshold_demonstrated"]
    assert summary["goal_demonstrated"]


def test_insertion_key_window_focuses_on_deflection_and_hold_transition() -> None:
    report = {
        "control_dt_s": 0.1,
        "teacher_latch_cycle_config": {"deflection_angle_rad": -0.10},
        "latch_cycle_trace": [
            {
                "step": index,
                "wall_time_s": 10.0 + index,
                "phase": "approach" if index < 6 else "hold",
                "latch_angle_rad": angle,
                "insertion_depth_m": 0.001 * index,
                "socket_latch_contact_count": 1 if index >= 2 else 0,
                "socket_latch_normal_n": float(index),
            }
            for index, angle in enumerate(
                (0.0, -0.02, -0.05, -0.08, -0.11, -0.14, -0.04, -0.02)
            )
        ],
    }
    window = _insertion_key_window(report)
    assert window["threshold_event"]["step"] == 4
    assert window["peak_event"]["step"] == 5
    assert window["hold_event"]["step"] == 6
    assert window["rebound_event"]["step"] == 7
    assert window["direct_contact_samples"] == 6
    assert window["duration_s"] == 7.0


def test_artifacts_are_written_beside_the_json_with_stable_suffixes() -> None:
    markdown, image = artifact_paths(Path("/tmp/probe.json"))
    assert markdown == Path("/tmp/probe_latch_evidence.md")
    assert image == Path("/tmp/probe_latch_angle.png")
    bundle = artifact_bundle_paths(Path("/tmp/probe.json"))
    assert bundle["timeseries_csv"] == Path("/tmp/probe_timeseries.csv")
    assert bundle["force_thresholds_json"] == Path("/tmp/probe_force_thresholds.json")


def test_auto_reset_terminal_sample_is_excluded_from_evidence_trace() -> None:
    report = _report(direct_contact=True, completed=True, retained=True)
    report["early_stop_reason"] = "latch_cycle_environment_terminated"
    report["latch_cycle_trace"][-1]["step"] = 99
    report["latch_cycle_trace"][-1]["insertion_depth_m"] = -0.010
    report["termination_trace"] = [{"step": 99, "insertion_depth_m": 0.0085}]
    summary = _evidence_summary(report)
    assert summary["terminal_reset_sample_excluded"]
    assert len(summary["trace"]) == 1


def test_force_thresholds_use_bend_and_withdrawal_depth_crossings() -> None:
    report = {
        "control_dt_s": 0.1,
        "teacher_latch_cycle_config": {
            "deflection_angle_rad": -0.10,
            "retention_min_depth_m": 0.008,
        },
        "teacher_latch_cycle_acceptance": {"pass": True},
        "latch_cycle_trace": [
            {
                "step": 0,
                "phase": "approach",
                "latch_angle_rad": -0.05,
                "insertion_depth_m": 0.004,
                "socket_latch_contact_count": 1,
                "d6_elastic_axial_force_estimate_n": 3.0,
                "gripper_axial_force_n": 2.0,
                "unclamped_contact_axial_force_n": 4.0,
            },
            {
                "step": 1,
                "phase": "approach",
                "latch_angle_rad": -0.11,
                "insertion_depth_m": 0.006,
                "socket_latch_contact_count": 1,
                "d6_elastic_axial_force_estimate_n": 6.0,
                "gripper_axial_force_n": 5.0,
                "unclamped_contact_axial_force_n": 7.0,
            },
            {
                "step": 2,
                "phase": "withdraw",
                "latch_angle_rad": -0.09,
                "insertion_depth_m": 0.009,
                "socket_latch_contact_count": 1,
                "d6_elastic_axial_force_estimate_n": -8.0,
                "gripper_axial_force_n": -7.0,
                "unclamped_contact_axial_force_n": -9.0,
            },
            {
                "step": 3,
                "phase": "withdraw",
                "latch_angle_rad": -0.04,
                "insertion_depth_m": 0.0079,
                "socket_latch_contact_count": 0,
                "d6_elastic_axial_force_estimate_n": -12.0,
                "gripper_axial_force_n": -10.0,
                "unclamped_contact_axial_force_n": -13.0,
            },
            {
                "step": 4,
                "phase": "withdraw",
                "latch_angle_rad": 0.0,
                "insertion_depth_m": -0.0001,
                "socket_latch_contact_count": 0,
                "d6_elastic_axial_force_estimate_n": -15.0,
                "gripper_axial_force_n": -14.0,
                "unclamped_contact_axial_force_n": -16.0,
            },
        ],
    }
    summary = _evidence_summary(report)
    thresholds = _force_threshold_summary(report, summary["trace"])
    assert thresholds["bend_threshold_event"]["step"] == 1
    assert (
        thresholds["bend_threshold_event"][
            "d6_elastic_axial_force_estimate_n_push_peak_n"
        ]
        == 6.0
    )
    assert thresholds["retention_release_threshold_event"]["step"] == 3
    assert (
        thresholds["retention_release_threshold_event"][
            "d6_elastic_axial_force_estimate_n_pull_peak_n"
        ]
        == 12.0
    )
    assert thresholds["mouth_exit_threshold_event"]["step"] == 4
    assert thresholds["withdrawal_force_lower_bound"]["mouth_exited"]
