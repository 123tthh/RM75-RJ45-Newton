# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/newton_physics.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/5.1.0/sensors/isaacsim_sensors_physics_contact.md
# /home/gtk/newton_rm75_ws/external/IsaacLab/source/isaaclab/isaaclab/envs/direct_rl_env.py
"""Render reset-safe latch-cycle evidence from an RM75 smoke report."""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Any


PHASE_COLORS = {
    "approach": "#dbeafe",
    "hold": "#dcfce7",
    "withdraw": "#ffedd5",
    "complete": "#e9d5ff",
}


def artifact_paths(report_path: Path) -> tuple[Path, Path]:
    """Return the Markdown and PNG paths paired with one JSON report."""
    stem = report_path.stem
    return (
        report_path.with_name(f"{stem}_latch_evidence.md"),
        report_path.with_name(f"{stem}_latch_angle.png"),
    )


def artifact_bundle_paths(report_path: Path) -> dict[str, Path]:
    """Return every evidence artifact written beside one JSON report."""
    markdown_path, image_path = artifact_paths(report_path)
    stem = report_path.stem
    return {
        "markdown": markdown_path,
        "image": image_path,
        "timeseries_csv": report_path.with_name(f"{stem}_timeseries.csv"),
        "force_thresholds_json": report_path.with_name(
            f"{stem}_force_thresholds.json"
        ),
    }


def _phase_ranges(trace: list[dict[str, Any]]) -> list[tuple[str, int, int]]:
    if not trace:
        return []
    ranges: list[tuple[str, int, int]] = []
    phase = str(trace[0].get("phase", "unknown"))
    start = 0
    for index, sample in enumerate(trace[1:], start=1):
        next_phase = str(sample.get("phase", "unknown"))
        if next_phase == phase:
            continue
        ranges.append((phase, start, index - 1))
        phase = next_phase
        start = index
    ranges.append((phase, start, len(trace) - 1))
    return ranges


def _fmt(value: Any, digits: int = 5, suffix: str = "") -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}{suffix}"


def insertion_evidence_from_report(
    report: dict[str, Any],
    report_path: Path,
) -> dict[str, Any]:
    """Extract the insertion half of a split insertion/withdrawal experiment."""
    summary = _evidence_summary(report)
    acceptance = summary["acceptance"]
    thresholds = _force_threshold_summary(report, summary["trace"])
    return {
        "source_report_path": str(report_path.resolve()),
        "contact_deflection_pass": bool(acceptance.get("contact_deflection_pass")),
        "contact_release_pass": bool(acceptance.get("contact_release_pass")),
        "deflection_pass": bool(acceptance.get("deflection_pass")),
        "hold_relaxation_pass": bool(acceptance.get("hold_relaxation_pass")),
        "approach_contact_angle_min_rad": acceptance.get(
            "approach_contact_angle_min_rad"
        ),
        "hold_final_angle_rad": acceptance.get("hold_final_angle_rad"),
        "max_depth_m": acceptance.get("max_depth_m"),
        "socket_latch_contact_steps": int(
            acceptance.get("socket_latch_contact_steps") or 0
        ),
        "max_contact_normal_n": summary["max_contact_normal_n"],
        "bend_threshold_event": thresholds["bend_threshold_event"],
    }


def _evidence_summary(report: dict[str, Any]) -> dict[str, Any]:
    trace = [dict(sample) for sample in (report.get("latch_cycle_trace") or [])]
    control_dt_s = float(report.get("control_dt_s", 1.0 / 60.0))
    for index, sample in enumerate(trace):
        sample["time_s"] = float(sample.get("step", index)) * control_dt_s
    terminal_reset_sample_excluded = False
    termination_trace = list(report.get("termination_trace") or [])
    if (
        trace
        and termination_trace
        and report.get("early_stop_reason") == "latch_cycle_environment_terminated"
        and int(trace[-1].get("step", -1)) == int(termination_trace[-1].get("step", -2))
        and abs(
            float(trace[-1].get("insertion_depth_m", 0.0))
            - float(termination_trace[-1].get("insertion_depth_m", 0.0))
        )
        > 0.005
    ):
        # DirectRLEnv resets inside env.step().  The report separately stores
        # the pre-reset terminal transition used for acceptance, so omit the
        # one reset-state sample from time-series evidence instead of drawing
        # a fictitious instantaneous pullout.
        trace = trace[:-1]
        terminal_reset_sample_excluded = True
    acceptance = dict(report.get("teacher_latch_cycle_acceptance") or {})
    angles = [float(sample["latch_angle_rad"]) for sample in trace]
    raw_min_angle = min(angles) if angles else None
    raw_max_abs_angle = max((abs(value) for value in angles), default=None)
    contact_samples = [
        sample for sample in trace if float(sample.get("socket_latch_contact_count", 0.0)) > 0.0
    ]
    phase_counts = {
        phase: sum(str(sample.get("phase")) == phase for sample in trace)
        for phase in ("approach", "hold", "withdraw", "complete")
    }
    current_direct_bend = bool(
        acceptance.get("contact_deflection_pass") and acceptance.get("deflection_pass")
    )
    insertion_evidence = dict(report.get("latched_snapshot_insertion_evidence") or {})
    snapshot_direct_bend = bool(
        insertion_evidence.get("contact_deflection_pass")
        and insertion_evidence.get("contact_release_pass")
        and insertion_evidence.get("deflection_pass")
        and insertion_evidence.get("hold_relaxation_pass")
    )
    direct_bend = current_direct_bend or snapshot_direct_bend
    withdrawal_attempted = phase_counts["withdraw"] > 0
    withdrawal_retained = bool(
        withdrawal_attempted
        and acceptance.get("completed")
        and acceptance.get("retention_pass")
    )
    withdrawal_blocked = bool(
        acceptance.get("completed")
        and acceptance.get("withdraw_reengagement_pass")
        and acceptance.get("retention_pass")
    )
    retention_depth = float(
        (report.get("teacher_latch_cycle_config") or {}).get(
            "retention_min_depth_m", 0.008
        )
    )
    retention_release_observed = any(
        str(sample.get("phase")) == "withdraw"
        and float(sample.get("insertion_depth_m", 0.0)) < retention_depth
        for sample in trace
    )
    mouth_exit_observed = any(
        str(sample.get("phase")) == "withdraw"
        and float(sample.get("insertion_depth_m", 0.0)) <= 0.0
        for sample in trace
    )
    pull_force_observed = any(
        str(sample.get("phase")) == "withdraw"
        and _force_value(sample, "gripper_axial_force_n") < 0.0
        for sample in trace
    )
    withdrawal_threshold_demonstrated = bool(
        withdrawal_attempted
        and acceptance.get("withdraw_reengagement_pass")
        and retention_release_observed
        and mouth_exit_observed
        and pull_force_observed
    )
    withdrawal_resistance_demonstrated = (
        withdrawal_blocked or withdrawal_threshold_demonstrated
    )
    return {
        "trace": trace,
        "acceptance": acceptance,
        "raw_min_angle_rad": raw_min_angle,
        "raw_max_abs_angle_rad": raw_max_abs_angle,
        "raw_max_abs_angle_deg": (
            math.degrees(raw_max_abs_angle) if raw_max_abs_angle is not None else None
        ),
        "contact_samples": len(contact_samples),
        "max_contact_normal_n": max(
            (float(sample.get("socket_latch_normal_n", 0.0)) for sample in trace),
            default=0.0,
        ),
        "phase_counts": phase_counts,
        "terminal_reset_sample_excluded": terminal_reset_sample_excluded,
        "insertion_evidence": insertion_evidence,
        "current_direct_bend_demonstrated": current_direct_bend,
        "snapshot_direct_bend_demonstrated": snapshot_direct_bend,
        "direct_bend_demonstrated": direct_bend,
        "withdrawal_attempted": withdrawal_attempted,
        "withdrawal_retained": withdrawal_retained,
        "withdrawal_blocked_demonstrated": withdrawal_blocked,
        "withdrawal_threshold_demonstrated": withdrawal_threshold_demonstrated,
        "withdrawal_resistance_demonstrated": withdrawal_resistance_demonstrated,
        "goal_demonstrated": direct_bend and withdrawal_resistance_demonstrated,
    }


def _force_value(sample: dict[str, Any], field: str) -> float:
    value = sample.get(field, 0.0)
    return 0.0 if value is None else float(value)


def _peak_force_window(
    trace: list[dict[str, Any]],
    start: int,
    end: int,
) -> dict[str, float]:
    window = trace[max(0, start) : min(len(trace), end + 1)]
    signed_fields = (
        "gripper_axial_force_n",
        "unclamped_contact_axial_force_n",
        "d6_elastic_axial_force_estimate_n",
    )
    result: dict[str, float] = {}
    for field in signed_fields:
        values = [_force_value(sample, field) for sample in window]
        result[f"{field}_push_peak_n"] = max((max(value, 0.0) for value in values), default=0.0)
        result[f"{field}_pull_peak_n"] = max((max(-value, 0.0) for value in values), default=0.0)
    return result


def _force_threshold_summary(
    report: dict[str, Any],
    trace: list[dict[str, Any]],
) -> dict[str, Any]:
    """Estimate bend/release thresholds from sustained events and force ramps.

    Newton gripper/root feedback projected onto the socket axis is the primary
    measured load.  The center-position D6 elastic estimate is retained only
    as a quasi-static cross-check because rotation and joint-frame offsets can
    make that simplified estimate under-report the actual joint load.
    """
    config = dict(report.get("teacher_latch_cycle_config") or {})
    acceptance = dict(report.get("teacher_latch_cycle_acceptance") or {})
    deflection_angle = float(config.get("deflection_angle_rad", -0.10))
    retention_depth = float(config.get("retention_min_depth_m", 0.008))
    direct_candidates = [
        index
        for index, sample in enumerate(trace)
        if str(sample.get("phase")) == "approach"
        and _force_value(sample, "socket_latch_contact_count") > 0.0
        and float(sample.get("latch_angle_rad", 0.0)) <= deflection_angle
    ]
    angle_candidates = [
        index
        for index, sample in enumerate(trace)
        if str(sample.get("phase")) == "approach"
        and float(sample.get("latch_angle_rad", 0.0)) <= deflection_angle
    ]
    bend_index = (
        direct_candidates[0]
        if direct_candidates
        else angle_candidates[0]
        if angle_candidates
        else None
    )
    bend_event: dict[str, Any] | None = None
    if bend_index is not None:
        sample = trace[bend_index]
        bend_event = {
            "step": int(sample.get("step", bend_index)),
            "time_s": float(sample.get("time_s", 0.0)),
            "wall_time_s": (
                None
                if sample.get("wall_time_s") is None
                else float(sample["wall_time_s"])
            ),
            "direct_socket_latch_contact": bool(direct_candidates),
            "latch_angle_rad": float(sample.get("latch_angle_rad", 0.0)),
            "insertion_depth_m": float(sample.get("insertion_depth_m", 0.0)),
            **_peak_force_window(trace, bend_index - 30, bend_index + 2),
        }

    withdraw_indices = [
        index for index, sample in enumerate(trace) if str(sample.get("phase")) == "withdraw"
    ]
    withdraw_start = withdraw_indices[0] if withdraw_indices else None
    retention_release_index = next(
        (
            index
            for index in withdraw_indices
            if float(trace[index].get("insertion_depth_m", 0.0)) < retention_depth
        ),
        None,
    )
    mouth_exit_index = next(
        (
            index
            for index in withdraw_indices
            if float(trace[index].get("insertion_depth_m", 0.0)) <= 0.0
        ),
        None,
    )
    withdraw_end = withdraw_indices[-1] if withdraw_indices else None

    def _release_event(index: int | None) -> dict[str, Any] | None:
        if index is None or withdraw_start is None:
            return None
        sample = trace[index]
        return {
            "step": int(sample.get("step", index)),
            "time_s": float(sample.get("time_s", 0.0)),
            "wall_time_s": (
                None
                if sample.get("wall_time_s") is None
                else float(sample["wall_time_s"])
            ),
            "latch_angle_rad": float(sample.get("latch_angle_rad", 0.0)),
            "insertion_depth_m": float(sample.get("insertion_depth_m", 0.0)),
            **_peak_force_window(trace, index - 30, index),
        }

    lower_bound: dict[str, Any] | None = None
    if withdraw_start is not None and withdraw_end is not None:
        lower_bound = {
            "withdraw_steps_observed": len(withdraw_indices),
            "retention_depth_crossed": retention_release_index is not None,
            "mouth_exited": mouth_exit_index is not None,
            **_peak_force_window(trace, withdraw_start, withdraw_end),
        }
    return {
        "force_sign_convention": "positive=downward insertion push, negative=upward pull",
        "primary_gripper_force_field": "gripper_axial_force_n",
        "bend_threshold_event": bend_event,
        "retention_release_threshold_event": _release_event(retention_release_index),
        "mouth_exit_threshold_event": _release_event(mouth_exit_index),
        "withdrawal_force_lower_bound": lower_bound,
        "acceptance_pass": bool(acceptance.get("pass")),
    }


def _insertion_key_window(report: dict[str, Any]) -> dict[str, Any]:
    """Select the entry-deflection-to-rebound interval from an insertion trace."""
    trace = [dict(sample) for sample in (report.get("latch_cycle_trace") or [])]
    control_dt_s = float(report.get("control_dt_s", 1.0 / 60.0))
    for index, sample in enumerate(trace):
        sample["time_s"] = float(sample.get("step", index)) * control_dt_s
    approach_indices = [
        index
        for index, sample in enumerate(trace)
        if str(sample.get("phase")) == "approach"
    ]
    if not approach_indices:
        raise ValueError("Insertion report contains no approach samples")
    config = dict(report.get("teacher_latch_cycle_config") or {})
    deflection_angle = float(config.get("deflection_angle_rad", -0.10))
    peak_index = min(
        approach_indices,
        key=lambda index: float(trace[index].get("latch_angle_rad", 0.0)),
    )
    onset_angle = 0.75 * deflection_angle
    onset_candidates = [
        index
        for index in approach_indices
        if float(trace[index].get("latch_angle_rad", 0.0)) <= onset_angle
        and _force_value(trace[index], "socket_latch_contact_count") > 0.0
    ]
    if not onset_candidates:
        onset_candidates = [
            index
            for index in approach_indices
            if float(trace[index].get("latch_angle_rad", 0.0)) <= onset_angle
        ]
    onset_index = (
        onset_candidates[0] if onset_candidates else max(approach_indices[0], peak_index - 180)
    )
    threshold_candidates = [
        index
        for index in approach_indices
        if float(trace[index].get("latch_angle_rad", 0.0)) <= deflection_angle
        and _force_value(trace[index], "socket_latch_contact_count") > 0.0
    ]
    if not threshold_candidates:
        threshold_candidates = [
            index
            for index in approach_indices
            if float(trace[index].get("latch_angle_rad", 0.0)) <= deflection_angle
        ]
    threshold_index = threshold_candidates[0] if threshold_candidates else None
    hold_indices = [
        index
        for index, sample in enumerate(trace)
        if str(sample.get("phase")) == "hold"
    ]
    hold_index = hold_indices[0] if hold_indices else None
    rebound_index = (
        min(hold_indices[-1], hold_index + 60)
        if hold_index is not None
        else None
    )
    start_anchor = (
        threshold_index if threshold_index is not None else onset_index
    )
    start_index = max(approach_indices[0], start_anchor - 60)
    end_anchor = max(
        peak_index,
        rebound_index if rebound_index is not None else peak_index,
    )
    end_index = min(len(trace) - 1, end_anchor + 30)
    window_trace = trace[start_index : end_index + 1]
    use_wall_time = bool(window_trace) and all(
        sample.get("wall_time_s") is not None for sample in window_trace
    )
    time_field = "wall_time_s" if use_wall_time else "time_s"
    time_origin_s = float(window_trace[0].get(time_field, 0.0))

    def _event(index: int | None) -> dict[str, Any] | None:
        if index is None:
            return None
        sample = trace[index]
        return {
            "index": index,
            "step": int(sample.get("step", index)),
            "relative_time_s": float(sample.get(time_field, 0.0)) - time_origin_s,
            "wall_time_s": (
                None
                if sample.get("wall_time_s") is None
                else float(sample["wall_time_s"])
            ),
            "latch_angle_rad": float(sample.get("latch_angle_rad", 0.0)),
            "insertion_depth_m": float(sample.get("insertion_depth_m", 0.0)),
            "socket_latch_normal_n": _force_value(
                sample, "socket_latch_normal_n"
            ),
        }

    return {
        "trace": window_trace,
        "start_index": start_index,
        "end_index": end_index,
        "time_field": time_field,
        "time_origin_s": time_origin_s,
        "duration_s": (
            float(window_trace[-1].get(time_field, 0.0)) - time_origin_s
        ),
        "deflection_angle_rad": deflection_angle,
        "onset_event": _event(onset_index),
        "threshold_event": _event(threshold_index),
        "peak_event": _event(peak_index),
        "hold_event": _event(hold_index),
        "rebound_event": _event(rebound_index),
        "direct_contact_samples": sum(
            _force_value(sample, "socket_latch_contact_count") > 0.0
            for sample in window_trace
        ),
    }


def render_latch_insertion_window(
    report: dict[str, Any],
    image_path: Path,
) -> dict[str, Any]:
    """Render a focused static chart of entry deflection and hold rebound."""
    window = _insertion_key_window(report)
    trace = window["trace"]
    time_field = window["time_field"]
    time_origin_s = float(window["time_origin_s"])
    times = [
        float(sample.get(time_field, 0.0)) - time_origin_s for sample in trace
    ]
    angles_deg = [
        math.degrees(float(sample.get("latch_angle_rad", 0.0)))
        for sample in trace
    ]
    normal_forces = [
        _force_value(sample, "socket_latch_normal_n") for sample in trace
    ]
    gripper_forces = [
        _force_value(sample, "gripper_axial_force_n") for sample in trace
    ]
    depths_mm = [
        1000.0 * float(sample.get("insertion_depth_m", 0.0))
        for sample in trace
    ]
    contact_counts = [
        _force_value(sample, "socket_latch_contact_count") for sample in trace
    ]

    cache_dir = Path("/tmp/rm75_rj45_matplotlib")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    chinese_font_path = Path(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
    )
    if chinese_font_path.exists():
        font_manager.fontManager.addfont(str(chinese_font_path))
        matplotlib.rcParams["font.family"] = font_manager.FontProperties(
            fname=str(chinese_font_path)
        ).get_name()
    matplotlib.rcParams["axes.unicode_minus"] = False

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(14, 9),
        sharex=True,
        constrained_layout=True,
    )
    phase_ranges = _phase_ranges(trace)
    for axis in axes:
        for phase, start, end in phase_ranges:
            axis.axvspan(
                times[start],
                times[end],
                color=PHASE_COLORS.get(phase, "#f3f4f6"),
                alpha=0.38,
                linewidth=0.0,
            )

    axes[0].plot(
        times,
        angles_deg,
        color="#1d4ed8",
        linewidth=1.5,
        label="锁扣角度",
    )
    contact_times = [
        time
        for time, count in zip(times, contact_counts, strict=True)
        if count > 0.0
    ]
    contact_angles = [
        angle
        for angle, count in zip(angles_deg, contact_counts, strict=True)
        if count > 0.0
    ]
    axes[0].scatter(
        contact_times,
        contact_angles,
        s=8,
        color="#dc2626",
        alpha=0.55,
        label="直接 socket–latch 接触",
    )
    axes[0].axhline(
        math.degrees(float(window["deflection_angle_rad"])),
        color="#7c3aed",
        linestyle="--",
        linewidth=1.1,
        label="偏转判定阈值",
    )
    for label, event, color in (
        ("跨过阈值", window["threshold_event"], "#7c3aed"),
        ("最大偏转", window["peak_event"], "#b45309"),
        ("hold 回弹", window["rebound_event"], "#047857"),
    ):
        if event is None:
            continue
        event_time = float(event["relative_time_s"])
        axes[0].axvline(event_time, color=color, linestyle=":", linewidth=1.0)
        axes[0].annotate(
            f"{label}\n{math.degrees(float(event['latch_angle_rad'])):.2f}°",
            xy=(
                event_time,
                math.degrees(float(event["latch_angle_rad"])),
            ),
            xytext=(5, 10),
            textcoords="offset points",
            fontsize=9,
            color=color,
        )
    axes[0].axhline(0.0, color="#4b5563", linewidth=0.8)
    axes[0].set_ylabel("锁扣角度 [°]")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="best")

    axes[1].plot(
        times,
        normal_forces,
        color="#dc2626",
        linewidth=1.2,
        label="socket–latch 法向力",
    )
    axes[1].plot(
        times,
        gripper_forces,
        color="#0891b2",
        linewidth=1.0,
        label="夹爪反馈轴向力",
    )
    axes[1].axhline(0.0, color="#4b5563", linewidth=0.8)
    axes[1].set_ylabel("力 [N]")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="best")

    axes[2].plot(
        times,
        depths_mm,
        color="#047857",
        linewidth=1.4,
        label="插入深度",
    )
    retention_m = (
        report.get("teacher_latch_cycle_config") or {}
    ).get("retention_min_depth_m")
    if retention_m is not None:
        axes[2].axhline(
            1000.0 * float(retention_m),
            color="#c2410c",
            linestyle="--",
            linewidth=1.0,
            label="8 mm 锁止参考",
        )
    axes[2].set_ylabel("插入深度 [mm]")
    axes[2].set_xlabel(
        "关键窗口相对墙钟时间 [s]"
        if time_field == "wall_time_s"
        else "关键窗口相对仿真时间 [s]"
    )
    axes[2].grid(alpha=0.25)
    axes[2].legend(loc="best")

    peak_event = window["peak_event"]
    figure.suptitle(
        "RM75 RJ45 插入关键窗口：入口受压偏转与回弹\n"
        f"窗口={window['duration_s']:.2f} s，"
        f"直接接触样本={window['direct_contact_samples']}，"
        f"峰值偏转={math.degrees(float(peak_event['latch_angle_rad'])):.2f}°",
        fontsize=13,
    )
    image_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(image_path, dpi=170)
    plt.close(figure)
    return {
        key: value
        for key, value in window.items()
        if key != "trace"
    }


def _render_plot(
    report: dict[str, Any],
    summary: dict[str, Any],
    image_path: Path,
) -> None:
    cache_dir = Path("/tmp/rm75_rj45_matplotlib")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    chinese_font_path = Path(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
    )
    if chinese_font_path.exists():
        font_manager.fontManager.addfont(str(chinese_font_path))
        matplotlib.rcParams["font.family"] = font_manager.FontProperties(
            fname=str(chinese_font_path)
        ).get_name()
    matplotlib.rcParams["axes.unicode_minus"] = False

    trace = summary["trace"]
    use_wall_time = bool(trace) and all(
        sample.get("wall_time_s") is not None for sample in trace
    )
    time_field = "wall_time_s" if use_wall_time else "time_s"
    times = [float(sample.get(time_field, 0.0)) for sample in trace]
    angles_deg = [math.degrees(float(sample["latch_angle_rad"])) for sample in trace]
    normal_forces = [float(sample.get("socket_latch_normal_n", 0.0)) for sample in trace]
    contact_counts = [float(sample.get("socket_latch_contact_count", 0.0)) for sample in trace]
    depths_mm = [1000.0 * float(sample.get("insertion_depth_m", 0.0)) for sample in trace]
    gripper_forces = [
        _force_value(sample, "gripper_axial_force_n") for sample in trace
    ]
    contact_axial_forces = [
        _force_value(sample, "unclamped_contact_axial_force_n") for sample in trace
    ]
    d6_forces = [
        _force_value(sample, "d6_elastic_axial_force_estimate_n") for sample in trace
    ]
    withdrawal_targets = [
        -_force_value(sample, "withdrawal_force_target_n") for sample in trace
    ]

    figure, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True, constrained_layout=True)
    ranges = _phase_ranges(trace)
    for axis in axes:
        for phase, start, end in ranges:
            axis.axvspan(
                times[start],
                times[end],
                color=PHASE_COLORS.get(phase, "#f3f4f6"),
                alpha=0.45,
                linewidth=0.0,
            )

    axes[0].plot(times, angles_deg, color="#1d4ed8", linewidth=1.25, label="锁扣角度")
    contact_times = [time for time, count in zip(times, contact_counts, strict=True) if count > 0.0]
    contact_angles = [
        angle for angle, count in zip(angles_deg, contact_counts, strict=True) if count > 0.0
    ]
    if contact_times:
        axes[0].scatter(
            contact_times,
            contact_angles,
            s=7,
            color="#dc2626",
            alpha=0.65,
            label="直接 socket–latch 接触",
        )
    deflection_rad = (
        report.get("teacher_latch_cycle_config") or {}
    ).get("deflection_angle_rad")
    if deflection_rad is not None:
        axes[0].axhline(
            math.degrees(float(deflection_rad)),
            color="#7c3aed",
            linestyle="--",
            linewidth=1.0,
            label="偏转判定阈值",
        )
    axes[0].axhline(0.0, color="#4b5563", linewidth=0.8)
    axes[0].set_ylabel("锁扣角度 [°]")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="best")

    axes[1].plot(
        times,
        d6_forces,
        color="#7c3aed",
        linewidth=1.0,
        label="D6 弹性轴向力估计",
    )
    axes[1].plot(
        times,
        contact_axial_forces,
        color="#dc2626",
        linewidth=0.9,
        alpha=0.85,
        label="未限幅接触反力投影",
    )
    axes[1].plot(
        times,
        gripper_forces,
        color="#0891b2",
        linewidth=0.8,
        alpha=0.75,
        label="夹爪反馈轴向力",
    )
    if any(abs(value) > 1.0e-9 for value in withdrawal_targets):
        axes[1].plot(
            times,
            withdrawal_targets,
            color="#111827",
            linestyle="--",
            linewidth=1.0,
            label="上拉目标力（负值）",
        )
    axes[1].axhline(0.0, color="#4b5563", linewidth=0.8)
    axes[1].set_ylabel("轴向力 [N]\n(+下推 / −上拉)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="best")

    axes[2].plot(
        times,
        normal_forces,
        color="#dc2626",
        linewidth=1.0,
        label="socket–latch 法向力",
    )
    axes[2].fill_between(times, normal_forces, color="#fecaca", alpha=0.6)
    axes[2].set_ylabel("直接接触力 [N]")
    axes[2].grid(alpha=0.25)
    axes[2].legend(loc="best")

    axes[3].plot(times, depths_mm, color="#047857", linewidth=1.2, label="插入深度")
    retention_m = (
        report.get("teacher_latch_cycle_config") or {}
    ).get("retention_min_depth_m")
    if retention_m is not None:
        axes[3].axhline(
            1000.0 * float(retention_m),
            color="#c2410c",
            linestyle="--",
            linewidth=1.0,
            label="8 mm 卡止判据",
        )
    axes[3].axhline(0.0, color="#4b5563", linewidth=0.8)
    axes[3].set_ylabel("插入深度 [mm]")
    axes[3].set_xlabel("墙钟时间 [s]" if use_wall_time else "仿真时间 [s]")
    axes[3].grid(alpha=0.25)
    axes[3].legend(loc="best")

    verdict = (
        "抗拔阈值已测得"
        if summary["withdrawal_threshold_demonstrated"]
        and summary["goal_demonstrated"]
        else "保持通过"
        if summary["goal_demonstrated"]
        else "未完整证明"
    )
    insertion_suffix = ""
    if summary["snapshot_direct_bend_demonstrated"]:
        insertion_angle = summary["insertion_evidence"].get(
            "approach_contact_angle_min_rad"
        )
        insertion_suffix = (
            f"，插入源峰值偏转={math.degrees(float(insertion_angle)):.2f}°"
            if insertion_angle is not None
            else "，插入源偏转已通过"
        )
    figure.suptitle(
        "RM75 RJ45 锁扣偏转、推拉力与抗拔证据"
        f" — {verdict}\n"
        f"停止原因={report.get('early_stop_reason') or '完成设定步数'}，"
        f"撤回样本={len(trace)}，直接接触样本={summary['contact_samples']}"
        f"{insertion_suffix}",
        fontsize=13,
    )
    image_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(image_path, dpi=170)
    plt.close(figure)


def _render_markdown(
    report: dict[str, Any],
    report_path: Path,
    image_path: Path,
    summary: dict[str, Any],
) -> str:
    acceptance = summary["acceptance"]
    trace = summary["trace"]
    thresholds = _force_threshold_summary(report, trace)
    bundle = artifact_bundle_paths(report_path)
    duration_s = (
        float(trace[-1].get("step", len(trace) - 1))
        * float(report.get("control_dt_s", 1.0 / 60.0))
        if trace
        else 0.0
    )
    goal_text = (
        "PASS：已证明入口受压偏转，并测得克服锁扣保持及完整拔出的动态阈值"
        if summary["goal_demonstrated"]
        and summary["withdrawal_threshold_demonstrated"]
        else "PASS：已证明入口受压偏转并在规定撤回行程内阻止拔出"
        if summary["goal_demonstrated"]
        else "INCOMPLETE：当前日志不足以同时证明入口受压偏转和抗拔"
    )
    direct_bend_text = "PASS" if summary["direct_bend_demonstrated"] else "FAIL / NOT PROVEN"
    withdrawal_text = (
        "PASS：已测得释放/拔出阈值"
        if summary["withdrawal_threshold_demonstrated"]
        else "PASS：规定行程内保持"
        if summary["withdrawal_blocked_demonstrated"]
        else "NOT EXECUTED OR FAILED"
    )
    if summary["withdrawal_attempted"] and not summary["withdrawal_resistance_demonstrated"]:
        withdrawal_text = "EXECUTED, BLOCKING NOT PROVEN"
    rows = []
    for phase in ("approach", "hold", "withdraw", "complete"):
        phase_samples = [sample for sample in trace if str(sample.get("phase")) == phase]
        if not phase_samples:
            rows.append(f"| {phase} | 0 | N/A | N/A | 0 |")
            continue
        phase_angles = [float(sample["latch_angle_rad"]) for sample in phase_samples]
        phase_depths = [float(sample.get("insertion_depth_m", 0.0)) for sample in phase_samples]
        phase_contacts = sum(
            float(sample.get("socket_latch_contact_count", 0.0)) > 0.0
            for sample in phase_samples
        )
        rows.append(
            f"| {phase} | {len(phase_samples)} | {min(phase_angles):.5f} | "
            f"{1000.0 * max(phase_depths):.3f} | {phase_contacts} |"
        )

    bend_event = thresholds["bend_threshold_event"]
    if bend_event is None and summary["snapshot_direct_bend_demonstrated"]:
        bend_event = summary["insertion_evidence"].get("bend_threshold_event")
    retention_event = thresholds["retention_release_threshold_event"]
    mouth_exit_event = thresholds["mouth_exit_threshold_event"]
    lower_bound = thresholds["withdrawal_force_lower_bound"] or {}

    def _force_event_row(
        label: str,
        event: dict[str, Any] | None,
        direction: str,
    ) -> str:
        suffix = "push_peak_n" if direction == "push" else "pull_peak_n"
        if event is None:
            return f"| {label} | 未发生 | N/A | N/A | N/A | N/A |"
        wall_time = (
            "N/A"
            if event.get("wall_time_s") is None
            else f"{float(event['wall_time_s']):.2f} s"
        )
        return (
            f"| {label} | step {event['step']} / {event['time_s']:.2f} s | "
            f"{wall_time} | "
            f"{event[f'd6_elastic_axial_force_estimate_n_{suffix}']:.2f} | "
            f"{event[f'gripper_axial_force_n_{suffix}']:.2f} | "
            f"{event[f'unclamped_contact_axial_force_n_{suffix}']:.2f} |"
        )

    force_rows = [
        _force_event_row("入口偏转成立", bend_event, "push"),
        _force_event_row("跌破 8 mm 卡止深度", retention_event, "pull"),
        _force_event_row("退出 socket 口部", mouth_exit_event, "pull"),
    ]
    pull_lower_bound_gripper = float(
        lower_bound.get(
            "gripper_axial_force_n_pull_peak_n",
            0.0,
        )
    )

    notes = []
    if summary["snapshot_direct_bend_demonstrated"]:
        insertion_evidence = summary["insertion_evidence"]
        notes.append(
            "- 本图横轴只覆盖从已插入快照开始的撤回回合；入口偏转证据继承自"
            f"`{insertion_evidence.get('source_report_path')}`，其中直接接触下峰值偏转为"
            f"`{_fmt(insertion_evidence.get('approach_contact_angle_min_rad'))} rad`，"
            f"保持末回弹到 `{_fmt(insertion_evidence.get('hold_final_angle_rad'))} rad`。"
        )
    if (
        summary["raw_max_abs_angle_rad"] is not None
        and not summary["direct_bend_demonstrated"]
    ):
        notes.append(
            f"- 原始 hinge 角曾达到 `{summary['raw_max_abs_angle_deg']:.2f}°`，"
            "但没有满足直接 socket–latch 接触、载荷和角度的联合门槛；"
            "该转动可能来自惯性/关节动态，不能单独认定为入口受压弯折。"
        )
    if report.get("early_stop_reason") == "newton_viewer_closed":
        notes.append("- Newton GUI 被关闭后立即停止采样；图和表覆盖启动到关闭前最后一个已求解步。")
    if not summary["phase_counts"]["withdraw"]:
        notes.append("- 日志未进入 withdraw 阶段，因此没有执行抗拔验证。")
    elif (
        acceptance.get("angle_sequence_withdraw_probe_triggered")
        and not summary["direct_bend_demonstrated"]
    ):
        notes.append(
            "- 已由显式诊断角度序列触发 hold/withdraw；该模式只保证执行撤回动作，"
            "不把缺失的直接 socket–latch 接触证据补写为成功。"
        )
    if summary["withdrawal_retained"] and not summary["withdrawal_blocked_demonstrated"]:
        notes.append(
            "- 撤回后深度仍满足 retention 门槛，但 withdraw 阶段没有直接 latch 再啮合；"
            "因此只能记录“未拉出”，不能归因于 latch 阻挡。"
        )
    if acceptance.get("angle_deflection_without_contact_observed"):
        if acceptance.get("angle_sequence_withdraw_probe_triggered"):
            notes.append(
                "- 旧 `angle_deflection_fallback` 仍不控制 phase；本次 phase 转换来自"
                "显式启用并单独记录的 `angle_sequence_withdraw_probe`。"
            )
        else:
            notes.append(
                "- `angle_deflection_without_contact_observed=true` 只是一项诊断；"
                "`angle_deflection_fallback_controls_phase=false`，不会触发拔出阶段。"
            )
    if summary["terminal_reset_sample_excluded"]:
        notes.append(
            "- 图表已排除 DirectRLEnv 自动 reset 后的最后一个状态点；"
            "最终 retention 深度取自报告中的 pre-reset terminal transition。"
        )
    insertion_window = dict(
        report.get("latch_insertion_window_artifact") or {}
    )
    insertion_window_lines: list[str] = []
    if insertion_window:
        peak_event = dict(insertion_window.get("peak_event") or {})
        threshold_event = dict(insertion_window.get("threshold_event") or {})
        rebound_event = dict(insertion_window.get("rebound_event") or {})
        insertion_window_lines = [
            "## 插入关键时间窗口",
            "",
            "该图只截取 latch 明显下弯、跨过偏转阈值、达到峰值并进入 hold 回弹的"
            "关键区间，横轴从窗口起点重新计时；它不包含前段长时间自由空间接近。",
            "",
            f"- 插入数据源：`{insertion_window.get('source_report_path')}`；",
            f"- 窗口长度：`{_fmt(insertion_window.get('duration_s'), 2)} s`；",
            f"- 窗口内直接 socket–latch 接触样本："
            f"`{int(insertion_window.get('direct_contact_samples') or 0)}`；",
            f"- 跨过偏转判据：`{_fmt(threshold_event.get('latch_angle_rad'))} rad`；",
            f"- 最大入口偏转：`{_fmt(peak_event.get('latch_angle_rad'))} rad`"
            f"（`{_fmt(math.degrees(float(peak_event['latch_angle_rad'])), 2) if peak_event.get('latch_angle_rad') is not None else 'N/A'}°`）；",
            f"- hold 回弹角度：`{_fmt(rebound_event.get('latch_angle_rad'))} rad`。",
            "",
            f"![插入关键时间窗口]({insertion_window.get('image')})",
            "",
        ]

    return "\n".join(
        [
            "# RM75 RJ45 Latch 弯折与抗拔证据",
            "",
            f"结论：**{goal_text}**",
            "",
            f"- JSON：[{report_path.name}]({report_path.name})",
            f"- 图像：[{image_path.name}]({image_path.name})",
            f"- 时序 CSV：[{bundle['timeseries_csv'].name}]"
            f"({bundle['timeseries_csv'].name})",
            f"- 力阈值 JSON：[{bundle['force_thresholds_json'].name}]"
            f"({bundle['force_thresholds_json'].name})",
            f"- 停止原因：`{report.get('early_stop_reason') or 'requested_steps_completed'}`",
            f"- 有效采样：`{len(trace)}` 步，约 `{duration_s:.2f} s`",
            f"- 原始最大绝对 hinge 角：`{_fmt(summary['raw_max_abs_angle_rad'])} rad`"
            f"（`{_fmt(summary['raw_max_abs_angle_deg'], 2)}°`）",
            f"- 直接接触合格的 approach 最小角："
            f"`{_fmt(acceptance.get('approach_contact_angle_min_rad') or summary['insertion_evidence'].get('approach_contact_angle_min_rad'))} rad`",
            f"- 直接 socket–latch 接触采样：`{summary['contact_samples']}`",
            f"- 最大 socket–latch 法向力：`{summary['max_contact_normal_n']:.3f} N`",
            f"- 是否实际进入 withdraw：`{summary['withdrawal_attempted']}`",
            f"- 最终抗拔深度：`{_fmt(acceptance.get('final_depth_after_withdraw_m'))} m`",
            "",
            f"![Latch angle/contact/depth evidence]({image_path.name})",
            "",
            *insertion_window_lines,
            "## 目标判定",
            "",
            "| 证据 | 结果 |",
            "| --- | --- |",
            f"| 直接接触下入口偏转 | **{direct_bend_text}** |",
            f"| 插入后执行抗拔并由 latch 承载 | **{withdrawal_text}** |",
            f"| 总目标 | **{'PASS' if summary['goal_demonstrated'] else 'NOT PROVEN'}** |",
            "",
            "保持型回合要求入口直接接触偏转、回弹、撤回再啮合和 retention 全部通过；"
            "阈值型回合要求从已验证的插入快照启动、撤回时直接再啮合，并实际跨过"
            " 8 mm 保持边界和 socket 口部。纯角度变化不替代直接接触证据。",
            "",
            "## 推力、拉力与阈值",
            "",
            "轴向力符号统一为：**正值表示夹爪向下推入，负值表示夹爪向上拔出**。"
            "Newton 夹爪反馈投影是主测量通道；未限幅接触投影用于交叉核对，"
            "D6 中心位移弹性力仅作准静态参考。",
            "",
            "| 事件 | step / 仿真时刻 | 墙钟时刻 | D6 力峰值 [N] | 夹爪反馈峰值 [N] | 未限幅接触峰值 [N] |",
            "| --- | --- | --- | ---: | ---: | ---: |",
            *force_rows,
            "",
            (
                f"- 撤回期间夹爪实际上拉力观测下界："
                f"`{pull_lower_bound_gripper:.2f} N`。"
                if summary["withdrawal_attempted"]
                else "- 尚未执行撤回，无法给出上拉阈值或下界。"
            ),
            (
                "- 已跌破 8 mm，表中相应峰值可作为本回合克服卡止的实验阈值。"
                if retention_event is not None
                else "- 尚未跌破 8 mm；当前只能报告“至少需要大于已观测上拉峰值”的下界。"
            ),
            (
                "- 已退出 socket 口部，表中相应峰值可作为完整拔出阈值。"
                if mouth_exit_event is not None
                else "- 尚未退出 socket 口部，完整拔出阈值仍未达到。"
            ),
            "",
            "## 分阶段轨迹",
            "",
            "| phase | 样本数 | 最小角 [rad] | 最大深度 [mm] | 有直接接触的样本数 |",
            "| --- | ---: | ---: | ---: | ---: |",
            *rows,
            "",
            "## 说明",
            "",
            *(notes or ["- 无额外说明。"]),
            "",
        ]
    )


def write_latch_cycle_evidence(
    report: dict[str, Any],
    report_path: Path,
) -> tuple[Path, Path]:
    """Write Markdown, PNG, CSV, and force-threshold JSON evidence."""
    trace = list(report.get("latch_cycle_trace") or [])
    if not trace:
        raise ValueError("Report contains no latch_cycle_trace samples")
    bundle = artifact_bundle_paths(report_path)
    markdown_path = bundle["markdown"]
    image_path = bundle["image"]
    summary = _evidence_summary(report)
    _render_plot(report, summary, image_path)
    csv_fields = (
        "step",
        "time_s",
        "wall_time_s",
        "phase",
        "phase_step",
        "insertion_depth_m",
        "latch_angle_rad",
        "socket_latch_contact_count",
        "socket_latch_normal_n",
        "socket_latch_tangent_n",
        "gripper_axial_force_n",
        "gripper_push_force_n",
        "gripper_pull_force_n",
        "unclamped_contact_axial_force_n",
        "unclamped_contact_push_force_n",
        "unclamped_contact_pull_force_n",
        "d6_axial_deflection_m",
        "d6_elastic_axial_force_estimate_n",
        "withdrawal_force_target_n",
        "withdrawal_d6_pull_estimate_n",
        "withdrawal_gripper_pull_feedback_n",
        "commanded_mount_axial_step_m",
        "mount_axial_displacement_from_initial_m",
        "plug_axial_displacement_from_initial_m",
        "arm_joint_error_max_abs_rad",
        "official_pd_approach_target_travel_m",
        "official_pd_withdraw_target_travel_m",
    )
    with bundle["timeseries_csv"].open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for sample in summary["trace"]:
            writer.writerow({field: sample.get(field) for field in csv_fields})
    thresholds = _force_threshold_summary(report, summary["trace"])
    thresholds["single_run_acceptance_pass"] = thresholds["acceptance_pass"]
    thresholds["acceptance_pass"] = bool(summary["goal_demonstrated"])
    thresholds["withdrawal_threshold_demonstrated"] = bool(
        summary["withdrawal_threshold_demonstrated"]
    )
    if (
        thresholds["bend_threshold_event"] is None
        and summary["snapshot_direct_bend_demonstrated"]
    ):
        thresholds["bend_threshold_event"] = summary["insertion_evidence"].get(
            "bend_threshold_event"
        )
        thresholds["insertion_evidence_source_report"] = summary[
            "insertion_evidence"
        ].get("source_report_path")
    bundle["force_thresholds_json"].write_text(
        f"{json.dumps(thresholds, ensure_ascii=False, indent=2, sort_keys=True)}\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        _render_markdown(report, report_path, image_path, summary),
        encoding="utf-8",
    )
    return markdown_path, image_path
