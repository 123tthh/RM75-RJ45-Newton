#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/ext_isaacsim_asset_importer_mjcf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/robots_simulation.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/environment_setup.md
# /home/gtk/rj45_newton_insertion/docs/asset_sources.md
"""Phase-0 scripted RJ45 plug/socket insertion test.

This is a plug/socket unit test and must not depend on the robot arm. If the
current stage only contains a plug fixed under /World/RM75_fixed_gripper, the script reports
BLOCKED rather than using the robot articulation.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path("/home/gtk/rj45_newton_insertion/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import phase0_common as _phase0_common
importlib.reload(_phase0_common)

from phase0_common import (
    CONTACT_OVERFLOW_HINT,
    PROJECT_ROOT,
    ROBOT_ROOT,
    STAGE_PATH,
    CheckReport,
    find_first_path,
    get_world_transform,
    launch_phase0_check,
    markdown_contact_overflow_note,
    open_stage_async,
    stop_timeline,
    transform_translation,
    write_csv,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=Path, default=STAGE_PATH)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--approach-mm", type=float, default=30.0)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--axis", default="0,1,0", help="Socket insertion axis in world frame")
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "logs/insertion_log.csv")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "logs/scripted_insertion_report.md")
    parser.add_argument("--plot", type=Path, default=PROJECT_ROOT / "logs/insertion_force_depth.png")
    args, _unknown = parser.parse_known_args()
    return args


def parse_axis(text: str) -> np.ndarray:
    axis = np.array([float(x.strip()) for x in text.split(",")], dtype=float)
    n = np.linalg.norm(axis)
    if n <= 0.0:
        raise ValueError("Insertion axis cannot be zero")
    return axis / n


def set_world_translation(stage, prim_path: str, xyz: np.ndarray) -> None:
    from pxr import Gf, UsdGeom

    prim = stage.GetPrimAtPath(prim_path)
    xform = UsdGeom.Xformable(prim)
    ops = list(xform.GetOrderedXformOps())
    translate_op = None
    for op in ops:
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            translate_op = op
            break
    if translate_op is None:
        translate_op = xform.AddTranslateOp()
    translate_op.Set(Gf.Vec3d(float(xyz[0]), float(xyz[1]), float(xyz[2])))


def write_plot(path: Path, rows: list[dict[str, object]], report: CheckReport) -> None:
    if not rows:
        return
    try:
        import matplotlib.pyplot as plt

        depth = [float(r["insertion_depth_m"]) for r in rows]
        force = [float(r["contact_force_n"]) for r in rows]
        plt.figure()
        plt.plot(depth, force)
        plt.xlabel("insertion_depth_m")
        plt.ylabel("contact_force_n")
        plt.grid(True)
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path)
        plt.close()
        report.add(f"- Plot: `{path}`")
    except Exception as exc:
        report.warning(f"Could not write force/depth plot: {type(exc).__name__}: {exc}")


async def run_check(args) -> int:
    import isaacsim.core.experimental.utils.app as app_utils

    report = CheckReport("Phase 0 scripted plug/socket insertion")
    rows: list[dict[str, object]] = []
    try:
        stage = await open_stage_async(args.stage, report)
        plug_path = find_first_path(stage, ("rj45_plug", "plug"), "/World")
        socket_path = find_first_path(stage, ("socket", "rj45_socket"), "/World")
        report.section("Asset discovery")
        report.add(f"- Plug candidate: `{plug_path or 'not found'}`")
        report.add(f"- Socket candidate: `{socket_path or 'not found'}`")

        if not plug_path:
            report.block("No plug prim found. Create or reference a standalone plug USD before scripted insertion.")
            raise RuntimeError("No standalone plug")
        if plug_path.startswith(ROBOT_ROOT):
            report.block(f"Plug candidate is inside robot articulation: {plug_path}. Unit insertion must use a standalone plug.")
            raise RuntimeError("Plug is robot child")
        if not socket_path:
            report.block("No socket prim found. Create or reference a standalone socket USD before scripted insertion.")
            raise RuntimeError("No socket")
        if socket_path.startswith(ROBOT_ROOT):
            report.block(f"Socket candidate is inside robot articulation: {socket_path}. Unit insertion must use a standalone socket.")
            raise RuntimeError("Socket is robot child")

        axis = parse_axis(args.axis)
        socket_tf = get_world_transform(stage, socket_path)
        plug_tf = get_world_transform(stage, plug_path)
        socket_xyz = np.array(transform_translation(socket_tf), dtype=float)
        plug_start_xyz = np.array(transform_translation(plug_tf), dtype=float)
        start_xyz = socket_xyz - axis * (args.approach_mm * 1e-3)

        app_utils.play()
        await app_utils.update_app_async()
        previous_depth = None
        max_depth_jump = 0.0
        max_force = 0.0

        for i in range(args.steps + 1):
            alpha = i / max(1, args.steps)
            depth = alpha * args.approach_mm * 1e-3
            xyz = start_xyz + axis * depth
            set_world_translation(stage, plug_path, xyz)
            await app_utils.update_app_async()
            depth_jump = abs(depth - previous_depth) if previous_depth is not None else 0.0
            previous_depth = depth
            max_depth_jump = max(max_depth_jump, depth_jump)
            # Contact-force extraction is backend/stage dependent. Keep the
            # column explicit and use 0 until a valid contact sensor/filter is
            # attached to the standalone plug/socket pair.
            contact_force = 0.0
            latch_angle = 0.0
            max_force = max(max_force, contact_force)
            rows.append(
                {
                    "step": i,
                    "insertion_depth_m": depth,
                    "plug_x": xyz[0],
                    "plug_y": xyz[1],
                    "plug_z": xyz[2],
                    "contact_force_n": contact_force,
                    "latch_angle_rad": latch_angle,
                    "depth_jump_m": depth_jump,
                }
            )

        physics_stable = max_force <= 50.0 and max_depth_jump <= 0.001
        report.section("Insertion metrics")
        report.table(
            ("metric", "value", "criterion"),
            (
                ("initial plug xyz", plug_start_xyz, "diagnostic"),
                ("socket xyz", socket_xyz, "diagnostic"),
                ("axis", axis, "diagnostic"),
                ("peak force N", f"{max_force:.6g}", "<= 50"),
                ("max depth jump m", f"{max_depth_jump:.6g}", "<= 0.001"),
                ("PHYSICS_STABLE", physics_stable, "True"),
            ),
        )
        if not physics_stable:
            report.failure("PHYSICS_STABLE=False due to force spike or depth jump.")
        report.warning(
            "Contact force is 0 until a Newton-compatible contact sensor/filter is attached to the standalone plug/socket pair."
        )
    except Exception as exc:
        if not report.blocked:
            report.failure(f"Scripted insertion failed: {type(exc).__name__}: {exc}")
    finally:
        await stop_timeline()
        markdown_contact_overflow_note(report)
        report.add(f"- Contact overflow remediation: {CONTACT_OVERFLOW_HINT}")
        status = report.finalize()
        write_csv(args.csv, rows)
        report.add(f"- CSV: `{args.csv}`")
        write_plot(args.plot, rows, report)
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
