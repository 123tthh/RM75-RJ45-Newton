#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/ext_isaacsim_asset_importer_mjcf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/ext_isaacsim_asset_importer_urdf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/robots_simulation.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/environment_setup.md
"""Phase-0 robot-only Newton/MJWarp play health check for RM75.

No RL training. This script checks that the robot can initialize, hold still,
and report finite DOF state with non-robot contact objects deactivated.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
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
    ROBOT_ROOT,
    STAGE_PATH,
    CheckReport,
    ensure_mujoco_variant,
    finite_array,
    find_articulation_root,
    find_first_path,
    get_world_transform,
    hide_or_deactivate_non_robot,
    launch_phase0_check,
    markdown_contact_overflow_note,
    norm,
    open_stage_async,
    play_steps,
    relative_translation,
    stop_timeline,
    to_numpy,
    transform_translation,
    write_csv,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=Path, default=STAGE_PATH)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--hz", type=float, default=60.0)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "logs/robot_only_check.csv")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "logs/robot_only_check_report.md")
    args, _unknown = parser.parse_known_args()
    return args


async def run_check(args) -> int:
    import isaacsim.core.experimental.utils.app as app_utils
    from isaacsim.core.experimental.prims import Articulation

    report = CheckReport("Phase 0 robot-only play check")
    rows: list[dict[str, object]] = []

    try:
        stage = await open_stage_async(args.stage, report)
        ensure_mujoco_variant(stage, report, save=True)
        hide_or_deactivate_non_robot(stage, report)

        art_root = find_articulation_root(stage)
        plug_path = find_first_path(stage, ("rj45_plug", "plug"), ROBOT_ROOT)
        report.section("Runtime setup")
        report.add(f"- Articulation root: `{art_root}`")
        report.add(f"- Plug prim: `{plug_path or 'not found'}`")

        root_initial = get_world_transform(stage, ROBOT_ROOT)
        root_initial_xyz = transform_translation(root_initial) if root_initial else (0.0, 0.0, 0.0)
        plug_initial_rel = relative_translation(stage, plug_path, ROBOT_ROOT) if plug_path else None

        app_utils.play()
        await app_utils.update_app_async()
        articulation = Articulation(art_root)
        dof_names = list(articulation.dof_names)
        arm_indices = [dof_names.index(joint) for joint in ARM_JOINTS if joint in dof_names]
        if len(arm_indices) != 7:
            report.failure(f"Expected 7 RM75 arm DOFs; got names={dof_names}")

        q0 = to_numpy(articulation.get_dof_positions())
        articulation.set_dof_position_targets(q0)
        await app_utils.update_app_async()

        steps = max(1, int(args.seconds * args.hz))
        qdot_max = 0.0
        sign_changes = [0 for _ in arm_indices]
        previous_qdot = None
        all_finite = True

        for step in range(steps + 1):
            await app_utils.update_app_async()
            t = step / args.hz
            q = to_numpy(articulation.get_dof_positions())
            qdot = to_numpy(articulation.get_dof_velocities())
            effort = to_numpy(articulation.get_dof_efforts())
            all_finite = all_finite and finite_array(q) and finite_array(qdot) and finite_array(effort)
            arm_qdot = [float(qdot[0, i] if getattr(qdot, "ndim", 1) == 2 else qdot[i]) for i in arm_indices]
            arm_q = [float(q[0, i] if getattr(q, "ndim", 1) == 2 else q[i]) for i in arm_indices]
            qdot_max = max(qdot_max, max(abs(v) for v in arm_qdot) if arm_qdot else 0.0)
            if previous_qdot is not None:
                for i, v in enumerate(arm_qdot):
                    if previous_qdot[i] * v < 0.0 and abs(v - previous_qdot[i]) > 1e-4:
                        sign_changes[i] += 1
            previous_qdot = arm_qdot
            root_now = get_world_transform(stage, ROBOT_ROOT)
            root_xyz = transform_translation(root_now) if root_now else root_initial_xyz
            plug_rel = relative_translation(stage, plug_path, ROBOT_ROOT) if plug_path else None
            row = {
                "t": f"{t:.6f}",
                "root_x": root_xyz[0],
                "root_y": root_xyz[1],
                "root_z": root_xyz[2],
                "plug_rel_x": plug_rel[0] if plug_rel else "",
                "plug_rel_y": plug_rel[1] if plug_rel else "",
                "plug_rel_z": plug_rel[2] if plug_rel else "",
                "qdot_max_abs": max(abs(v) for v in arm_qdot) if arm_qdot else "",
            }
            for joint, value in zip(ARM_JOINTS, arm_q):
                row[f"{joint}_q"] = value
            for joint, value in zip(ARM_JOINTS, arm_qdot):
                row[f"{joint}_qdot"] = value
            rows.append(row)

        root_final = get_world_transform(stage, ROBOT_ROOT)
        root_final_xyz = transform_translation(root_final) if root_final else root_initial_xyz
        root_drift = norm([root_final_xyz[i] - root_initial_xyz[i] for i in range(3)])
        final_window = rows[-max(5, int(args.hz)) :]
        final_qdot = max(float(r["qdot_max_abs"]) for r in final_window if r["qdot_max_abs"] != "")
        max_sign_changes = max(sign_changes) if sign_changes else 0

        report.section("Metrics")
        report.table(
            ("metric", "value", "criterion"),
            (
                ("root drift m", f"{root_drift:.6g}", "< 1e-4"),
                ("max |qdot| rad/s", f"{qdot_max:.6g}", "diagnostic"),
                ("final 1s max |qdot| rad/s", f"{final_qdot:.6g}", "< 0.02"),
                ("max qdot sign changes", max_sign_changes, "< 80 over 10s"),
                ("all finite", all_finite, "True"),
                ("plug initial rel xyz", plug_initial_rel or "not found", "diagnostic"),
            ),
        )

        if not all_finite:
            report.failure("NaN/Inf detected in q, qdot, or effort.")
        if root_drift > 1e-4:
            report.failure(f"Base/root moved by {root_drift:.6g} m.")
        if final_qdot > 0.02:
            report.failure(f"DOF velocity did not settle; final 1s max |qdot|={final_qdot:.6g} rad/s.")
        if max_sign_changes >= 80:
            report.failure(f"High-frequency oscillation suspected; max sign changes={max_sign_changes}.")
        if not report.fail:
            report.ok("Robot-only Newton play check passed.")
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        report.failure(f"Newton init/runtime check failed: {message}")
    finally:
        await stop_timeline()
        markdown_contact_overflow_note(report)
        status = report.finalize()
        write_csv(args.csv, rows)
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
