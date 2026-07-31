#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/ext_isaacsim_asset_importer_mjcf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/ext_isaacsim_asset_importer_urdf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/robots_simulation.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/environment_setup.md
"""Phase-0 RM75 joint jog check under Newton/MJWarp.

Each arm joint receives small position target steps. The script records
overshoot, steady-state error, max velocity, and effort saturation.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import math
import sys
from pathlib import Path

SCRIPTS_DIR = Path("/home/gtk/rj45_newton_insertion/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import phase0_common as _phase0_common
importlib.reload(_phase0_common)

from phase0_common import (
    ARM_JOINTS,
    PROJECT_ROOT,
    STAGE_PATH,
    CheckReport,
    ensure_mujoco_variant,
    finite_array,
    find_articulation_root,
    hide_or_deactivate_non_robot,
    launch_phase0_check,
    markdown_contact_overflow_note,
    open_stage_async,
    stop_timeline,
    to_numpy,
    write_csv,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=Path, default=STAGE_PATH)
    parser.add_argument("--hz", type=float, default=60.0)
    parser.add_argument("--settle-seconds", type=float, default=2.0)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "logs/joint_jog_log.csv")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "logs/joint_jog_report.md")
    args, _unknown = parser.parse_known_args()
    return args


def value_at(arr, index: int) -> float:
    return float(arr[0, index] if getattr(arr, "ndim", 1) == 2 else arr[index])


async def run_check(args) -> int:
    import isaacsim.core.experimental.utils.app as app_utils
    from isaacsim.core.experimental.prims import Articulation

    report = CheckReport("Phase 0 joint jog check")
    samples: list[dict[str, object]] = []
    summary_rows: list[tuple[object, ...]] = []

    try:
        stage = await open_stage_async(args.stage, report)
        ensure_mujoco_variant(stage, report, save=True)
        hide_or_deactivate_non_robot(stage, report)
        art_root = find_articulation_root(stage)
        report.add(f"- Articulation root: `{art_root}`")

        app_utils.play()
        await app_utils.update_app_async()
        articulation = Articulation(art_root)
        dof_names = list(articulation.dof_names)
        missing = [joint for joint in ARM_JOINTS if joint not in dof_names]
        if missing:
            report.failure(f"Missing arm DOFs: {missing}")
            raise RuntimeError("Cannot jog missing arm DOFs")

        q_hold = to_numpy(articulation.get_dof_positions())
        articulation.set_dof_position_targets(q_hold)
        await app_utils.update_app_async(steps=10)
        max_efforts = to_numpy(articulation.get_dof_max_efforts())

        steps = max(1, int(args.settle_seconds * args.hz))
        for joint in ARM_JOINTS:
            idx = dof_names.index(joint)
            step_deg = 5.0 if joint == "joint_7" else 2.0
            for direction in (1.0, -1.0):
                q_start = to_numpy(articulation.get_dof_positions())
                target = q_start.copy()
                target_value = value_at(q_start, idx) + direction * math.radians(step_deg)
                if getattr(target, "ndim", 1) == 2:
                    target[0, idx] = target_value
                else:
                    target[idx] = target_value
                articulation.set_dof_position_targets(target)

                q_values = []
                qdot_abs = []
                effort_abs = []
                finite = True
                for k in range(steps):
                    await app_utils.update_app_async()
                    t = k / args.hz
                    q = to_numpy(articulation.get_dof_positions())
                    qdot = to_numpy(articulation.get_dof_velocities())
                    effort = to_numpy(articulation.get_dof_efforts())
                    finite = finite and finite_array(q) and finite_array(qdot) and finite_array(effort)
                    q_i = value_at(q, idx)
                    qd_i = value_at(qdot, idx)
                    eff_i = value_at(effort, idx)
                    q_values.append(q_i)
                    qdot_abs.append(abs(qd_i))
                    effort_abs.append(abs(eff_i))
                    samples.append(
                        {
                            "joint": joint,
                            "direction": direction,
                            "t": f"{t:.6f}",
                            "target_rad": target_value,
                            "q_rad": q_i,
                            "qdot_rad_s": qd_i,
                            "effort": eff_i,
                        }
                    )

                response = [direction * (q - value_at(q_start, idx)) for q in q_values]
                commanded = abs(target_value - value_at(q_start, idx))
                overshoot = max(0.0, max(response) - commanded) if response else 0.0
                steady_error = abs((q_values[-1] if q_values else value_at(q_start, idx)) - target_value)
                max_qdot = max(qdot_abs) if qdot_abs else 0.0
                max_effort = max(effort_abs) if effort_abs else 0.0
                effort_limit = abs(value_at(max_efforts, idx)) if finite_array(max_efforts) else float("nan")
                effort_saturated = math.isfinite(effort_limit) and effort_limit > 0.0 and max_effort > 0.98 * effort_limit

                passed = finite and overshoot < math.radians(1.0) and steady_error < math.radians(0.25) and not effort_saturated
                if not passed:
                    report.failure(
                        f"{joint} dir={direction:+g}: overshoot={math.degrees(overshoot):.3g}deg "
                        f"steady_error={math.degrees(steady_error):.3g}deg max_qdot={max_qdot:.3g} effort_saturated={effort_saturated}"
                    )
                summary_rows.append(
                    (
                        joint,
                        f"{direction:+g}",
                        f"{step_deg:g}",
                        f"{math.degrees(overshoot):.6g}",
                        f"{math.degrees(steady_error):.6g}",
                        f"{max_qdot:.6g}",
                        f"{max_effort:.6g}",
                        f"{effort_limit:.6g}",
                        effort_saturated,
                        "PASS" if passed else "FAIL",
                    )
                )
                articulation.set_dof_position_targets(q_start)
                await app_utils.update_app_async(steps=max(5, int(0.5 * args.hz)))

        report.section("Joint jog metrics")
        report.table(
            (
                "joint",
                "dir",
                "step deg",
                "overshoot deg",
                "steady error deg",
                "max qdot rad/s",
                "max effort",
                "effort limit",
                "effort saturated",
                "status",
            ),
            summary_rows,
        )
        if not report.fail:
            report.ok("Joint jog check passed for all 7 RM75 arm joints.")
    except Exception as exc:
        report.failure(f"Joint jog runtime failed: {type(exc).__name__}: {exc}")
    finally:
        await stop_timeline()
        markdown_contact_overflow_note(report)
        status = report.finalize()
        write_csv(args.csv, samples)
        report.add(f"- CSV: `{args.csv}`")
        report.write(args.report)
    return 0 if status == "PASS" else 1


def main() -> int:
    args = parse_args()
    result = launch_phase0_check(run_check, args)
    return 0 if result is None else int(result)


if __name__ == "__main__":
    result = main()
    if "omni.kit.window.script_editor" not in sys.modules:
        raise SystemExit(result)
