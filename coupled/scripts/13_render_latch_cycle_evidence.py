#!/usr/bin/env python3
# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/newton_physics.md
# /home/gtk/newton_rm75_ws/external/IsaacLab/source/isaaclab/isaaclab/envs/direct_rl_env.py
"""Render Markdown and PNG latch evidence from an existing smoke JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rm75_rj45_coupled.latch_cycle_evidence import (
    insertion_evidence_from_report,
    render_latch_insertion_window,
    write_latch_cycle_evidence,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--insertion-report",
        type=Path,
        help="Insertion/build report that produced the loaded latched snapshot.",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        help="Write a combined report instead of modifying the input report.",
    )
    args = parser.parse_args()
    report_path = args.report.expanduser().resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if args.output_report is not None:
        report_path = args.output_report.expanduser().resolve()
    if args.insertion_report is not None:
        insertion_report_path = args.insertion_report.expanduser().resolve()
        insertion_report = json.loads(
            insertion_report_path.read_text(encoding="utf-8")
        )
        report["latched_snapshot_insertion_evidence"] = (
            insertion_evidence_from_report(
                insertion_report,
                insertion_report_path,
            )
        )
        insertion_window_path = report_path.with_name(
            f"{report_path.stem}_latch_insertion_window.png"
        )
        insertion_window = render_latch_insertion_window(
            insertion_report,
            insertion_window_path,
        )
        report["latch_insertion_window_artifact"] = {
            **insertion_window,
            "image": insertion_window_path.name,
            "source_report_path": str(insertion_report_path),
        }
    if args.output_report is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            f"{json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)}\n",
            encoding="utf-8",
        )
    markdown_path, image_path = write_latch_cycle_evidence(report, report_path)
    print(markdown_path)
    print(image_path)


if __name__ == "__main__":
    main()
