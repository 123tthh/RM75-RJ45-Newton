#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/ext_isaacsim_asset_importer_mjcf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/ext_isaacsim_asset_importer_urdf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/robots_simulation.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/environment_setup.md
"""Shared Phase-0 utilities for RM75 Newton/MJWarp health checks."""

from __future__ import annotations

import asyncio
import csv
import math
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path("/home/gtk/rj45_newton_insertion")
STAGE_PATH = PROJECT_ROOT / "assets/scenes/5.usd"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
ROBOT_ROOT = "/World/RM75_fixed_gripper"
ARTICULATION_ROOT = "/World/RM75_fixed_gripper/Geometry"
PHYSICS_ROOT = "/World/RM75_fixed_gripper/Physics"
ARM_JOINTS = tuple(f"joint_{i}" for i in range(1, 8))
PLUG_KEYWORDS = ("rj45_plug", "plug")
SOCKET_KEYWORDS = ("socket", "rj45_socket")
CONTACT_OVERFLOW_HINT = (
    "Number of Newton contacts exceeded MJWarp limit. Do not fix this in the controller; "
    "increase nconmax, simplify collision mesh, and check initial penetration."
)


def suppress_known_newton_inertia_warnings() -> None:
    """Suppress Newton gripper micro-link inertia warnings that are non-fatal.

    Newton/MJWarp may emit Python UserWarning messages for tiny gripper links
    whose imported inertia principal moments violate the triangle inequality.
    The builder then balances those moments and continues. Isaac Script Editor
    renders stderr warnings as red "Error" lines, which obscures the actual
    PASS/FAIL report. Keep this filter narrow so real Newton initialization
    errors are still visible.
    """

    warnings.filterwarnings(
        "ignore",
        message=r".*Inertia tensor for body .*EG2_4C2.* violates triangle inequality.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r".*Balanced principal moments for body .*EG2_4C2.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module=r"newton\._src\.sim\.builder",
    )


@dataclass
class CheckReport:
    title: str
    lines: list[str] = field(default_factory=list)
    fail: list[str] = field(default_factory=list)
    warn: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.lines += [f"# {self.title}", ""]

    def section(self, title: str) -> None:
        self.lines += ["", f"## {title}", ""]
        print(f"\n## {title}")

    def add(self, text: str = "") -> None:
        self.lines.append(text)
        print(text)

    def ok(self, text: str) -> None:
        self.add(f"- **OK** — {text}")

    def warning(self, text: str) -> None:
        self.warn.append(text)
        self.add(f"- **WARN** — {text}")

    def failure(self, text: str) -> None:
        self.fail.append(text)
        self.add(f"- **FAIL** — {text}")

    def block(self, text: str) -> None:
        self.blocked.append(text)
        self.add(f"- **BLOCKED** — {text}")

    def table(self, headers: Iterable[str], rows: Iterable[Iterable[object]]) -> None:
        headers = list(headers)
        self.lines.append("| " + " | ".join(headers) + " |")
        self.lines.append("| " + " | ".join("---" for _ in headers) + " |")
        for row in rows:
            self.lines.append("| " + " | ".join(str(x).replace("|", "\\|") for x in row) + " |")
        self.lines.append("")

    def finalize(self) -> str:
        if self.fail:
            status = "FAIL"
        elif self.blocked:
            status = "BLOCKED"
        else:
            status = "PASS"
        self.section("Summary")
        self.add(f"- Overall: `{status}`")
        self.add(f"- Failures: {len(self.fail)}")
        self.add(f"- Blocked: {len(self.blocked)}")
        self.add(f"- Warnings: {len(self.warn)}")
        if self.fail:
            self.add("- Failure items:")
            for item in self.fail:
                self.add(f"  - {item}")
        if self.blocked:
            self.add("- Blocked items:")
            for item in self.blocked:
                self.add(f"  - {item}")
        if self.warn:
            self.add("- Warning items:")
            for item in self.warn:
                self.add(f"  - {item}")
        return status

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        print(f"[REPORT] {path}")


def running_in_isaac() -> bool:
    return "omni.usd" in sys.modules or "omni.kit.app" in sys.modules


def running_in_script_editor() -> bool:
    return "omni.kit.window.script_editor" in sys.modules


def maybe_start_simulation_app(headless: bool = True):
    """Start SimulationApp only when running as standalone Isaac Sim Python."""

    if running_in_isaac():
        return None
    try:
        from isaacsim import SimulationApp
    except Exception as exc:  # pragma: no cover - only hit outside Isaac Python.
        raise RuntimeError("Run this script with Isaac Sim Python or inside Script Editor") from exc
    return SimulationApp({"headless": headless})


def launch_phase0_check(run_check, args):
    """Run a Phase-0 async check from Script Editor or standalone Isaac Python.

    Isaac Sim Script Editor already has a running Kit/asyncio loop. In that
    environment, use `asyncio.ensure_future(...)` and do not call
    `run_until_complete` or raise `SystemExit`, because both produce Script
    Editor stderr noise or runtime-loop errors.
    """

    suppress_known_newton_inertia_warnings()
    if running_in_isaac():
        task = asyncio.ensure_future(run_check(args))
        print(f"[SCRIPT_EDITOR] Scheduled {run_check.__name__}; reports will be written when it completes.")
        return None

    app = maybe_start_simulation_app(headless=getattr(args, "headless", True))
    try:
        return asyncio.get_event_loop().run_until_complete(run_check(args))
    finally:
        if app is not None:
            app.close()


def to_numpy(value):
    try:
        return value.numpy()
    except Exception:
        pass
    try:
        import numpy as np

        return np.asarray(value)
    except Exception:
        return value


def finite_array(value) -> bool:
    try:
        import numpy as np

        return bool(np.isfinite(np.asarray(value, dtype=float)).all())
    except Exception:
        return False


def norm(value) -> float:
    import numpy as np

    arr = np.asarray(value, dtype=float)
    return float(np.linalg.norm(arr))


async def open_stage_async(stage_path: Path, report: CheckReport):
    import omni.usd
    import isaacsim.core.experimental.utils.app as app_utils

    ctx = omni.usd.get_context()
    current = ctx.get_stage()
    current_id = current.GetRootLayer().identifier if current else ""
    if stage_path.as_posix() not in current_id:
        report.add(f"- Opening stage: `{stage_path}`")
        ctx.open_stage(str(stage_path))
        for _ in range(20):
            await app_utils.update_app_async()
            stage = ctx.get_stage()
            if stage and stage_path.as_posix() in stage.GetRootLayer().identifier:
                return stage
        stage = ctx.get_stage()
        if not stage:
            raise RuntimeError(f"Failed to open stage: {stage_path}")
        return stage
    report.add(f"- Reusing current stage: `{current_id}`")
    return current


def get_variant_selection(prim, name: str) -> str:
    try:
        return prim.GetVariantSets().GetVariantSet(name).GetVariantSelection()
    except Exception:
        return ""


def get_variant_names(prim, name: str) -> list[str]:
    try:
        names = list(prim.GetVariantSets().GetNames())
        if name not in names:
            return []
        return list(prim.GetVariantSets().GetVariantSet(name).GetVariantNames())
    except Exception:
        return []


def ensure_mujoco_variant(stage, report: CheckReport, save: bool = True) -> bool:
    robot = stage.GetPrimAtPath(ROBOT_ROOT)
    if not robot or not robot.IsValid():
        report.failure(f"Missing robot prim: {ROBOT_ROOT}")
        return False
    variants = get_variant_names(robot, "Physics")
    old = get_variant_selection(robot, "Physics")
    report.add(f"- Physics variant options: `{variants or f'not authored on {ROBOT_ROOT}'}`")
    report.add(f"- Physics variant old selection: `{old or 'none'}`")
    if "mujoco" in variants and old != "mujoco":
        robot.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("mujoco")
    new = get_variant_selection(robot, "Physics")
    report.add(f"- Physics variant new selection: `{new or 'none'}`")
    if variants and new != "mujoco":
        report.failure("Physics variant is not `mujoco`.")
        return False
    if "mujoco" not in variants:
        report.warning(f"No `Physics` variant set on {ROBOT_ROOT}; this may be authored in a referenced layer. Runtime checks will still verify Newton initialization.")
    if save:
        try:
            stage.GetRootLayer().Save()
            report.ok("Stage root layer saved after variant check.")
        except Exception as exc:
            report.warning(f"Could not save stage root layer: {type(exc).__name__}: {exc}")
    return True


def find_articulation_root(stage) -> str:
    from pxr import Usd, UsdPhysics

    robot = stage.GetPrimAtPath(ROBOT_ROOT)
    if robot and robot.IsValid():
        for prim in Usd.PrimRange(robot):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                return str(prim.GetPath())
    return ARTICULATION_ROOT


def get_world_transform(stage, prim_path: str):
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return None
    return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)


def transform_translation(matrix) -> tuple[float, float, float]:
    t = matrix.ExtractTranslation()
    return float(t[0]), float(t[1]), float(t[2])


def relative_translation(stage, child_path: str, parent_path: str) -> tuple[float, float, float] | None:
    child = get_world_transform(stage, child_path)
    parent = get_world_transform(stage, parent_path)
    if child is None or parent is None:
        return None
    rel = child * parent.GetInverse()
    return transform_translation(rel)


def find_first_path(stage, keywords: Iterable[str], root: str = "/World") -> str | None:
    from pxr import Usd

    root_prim = stage.GetPrimAtPath(root)
    if not root_prim:
        return None
    lowered = tuple(k.lower() for k in keywords)
    for prim in Usd.PrimRange(root_prim):
        path = str(prim.GetPath())
        if any(k in path.lower() for k in lowered):
            return path
    return None


def hide_or_deactivate_non_robot(
    stage,
    report: CheckReport,
    preserve_contact_objects: bool = False,
) -> list[str]:
    """
    Disable unrelated test objects while preserving insertion contact objects.

    When preserve_contact_objects=True:
        preserved:
            /World/socket
            /World/rj45_socket
            /World/Socket
            /World/Cube  (socket base in the RJ45 scene)

    This function only changes stage active state.
    It does not modify:
        - URDF
        - joints
        - inertia
        - collision geometry
        - actuators
    """

    world = stage.GetPrimAtPath("/World")
    hidden: list[str] = []

    if not world:
        return hidden

    preserved_contact_paths = {
        "/World/socket",
        "/World/rj45_socket",
        "/World/Socket",
        "/World/Cube",
    }

    if preserve_contact_objects:
        # Inactive prims may not appear in world.GetChildren(), so explicitly
        # reactivate the known insertion objects before the child loop.
        for preserved_path in preserved_contact_paths:
            prim = stage.GetPrimAtPath(preserved_path)
            if prim and prim.IsValid():
                prim.SetActive(True)

    for child in world.GetChildren():
        path = str(child.GetPath())
        lower = path.lower()

        if path == ROBOT_ROOT:
            continue

        if "physics" in lower or "light" in lower or "camera" in lower:
            continue

        if preserve_contact_objects and path in preserved_contact_paths:
            child.SetActive(True)
            continue

        if "socket" in lower and preserve_contact_objects:
            continue

        # Keep only unrelated testing objects disabled.  /World/Cube is a socket
        # base in this RJ45 scene and is preserved above.
        if "cube" in lower:
            child.SetActive(False)
            hidden.append(path)

    if preserve_contact_objects:
        report.add(
            "- Preserved insertion contact objects: "
            "`/World/socket`, `/World/rj45_socket`, `/World/Socket`, `/World/Cube`"
        )

    report.add(f"- Deactivated unrelated non-robot test prims: `{hidden}`")
    return hidden


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


async def play_steps(steps: int):
    import isaacsim.core.experimental.utils.app as app_utils

    app_utils.play()
    for _ in range(steps):
        await app_utils.update_app_async()


async def stop_timeline():
    import isaacsim.core.experimental.utils.app as app_utils

    app_utils.stop()
    await app_utils.update_app_async()


def markdown_contact_overflow_note(report: CheckReport) -> None:
    report.section("Contact overflow policy")
    report.add(f"- {CONTACT_OVERFLOW_HINT}")


if __name__ == "__main__":
    print("phase0_common.py is a shared helper module.")
    print("Run one of these Script Editor entry points instead:")
    print("  /home/gtk/rj45_newton_insertion/scripts/04_robot_only_play_check.py")
    print("  /home/gtk/rj45_newton_insertion/scripts/05_joint_jog_check.py")
    print("  /home/gtk/rj45_newton_insertion/scripts/06_ee_delta_check.py")
    print("  /home/gtk/rj45_newton_insertion/scripts/03_scripted_insertion.py")
