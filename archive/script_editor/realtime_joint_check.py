# Isaac Sim 6.0.1 Script Editor
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/environment_setup.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/robots_simulation.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omnigraph/omnigraph_custom_ipc_nodes.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/ext_isaacsim_asset_importer_urdf.md
"""Realtime RM75 joint state check for Isaac Sim 6.0.1.

Usage:
  1. Open the RM75 stage in Isaac Sim.
  2. Set ROBOT_ROOT if needed.
  3. Run once while stopped for USD / MuJoCo actuator checks.
  4. If Newton Play starts successfully, run again for realtime DOF state.

This script is read-only and uses Isaac Sim 6.0.1's documented Articulation API.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import isaacsim.core.experimental.utils.app as app_utils
import omni.usd
from isaacsim.core.experimental.prims import Articulation
from pxr import Usd, UsdPhysics


PROJECT_ROOT = Path("/home/gtk/rj45_newton_insertion")
EXPECTED_SCENE_PATH = PROJECT_ROOT / "assets/scenes/5.usd"
REPORT_DIR = PROJECT_ROOT / "logs"
ROBOT_ROOT = "/World/RM75_fixed_gripper"
PHYSICS_ROOT = ROBOT_ROOT + "/Physics"
SCENE_PRIMS = {
    "physics_scene": "/World/PhysicsScene",
    "ground_plane": "/World/GroundPlane",
    "socket": "/World/socket",
    "cube": "/World/Cube",
    "robot": ROBOT_ROOT,
    "table": "/World/EastRural_Table",
    "environment": "/Environment",
}
ARTICULATION_ROOT_PATH = None  # None = auto-detect UsdPhysics.ArticulationRootAPI under ROBOT_ROOT.
AUTO_PLAY = False  # Keep False by default: Play can fail before this script can catch Newton backend errors.
RUN_REALTIME_IF_PLAYING = True
APP_UPDATES_AFTER_PLAY = 2
REPORT_PATH = REPORT_DIR / "realtime_joint_check_report.md"

ARM_JOINTS = tuple(f"joint_{index}" for index in range(1, 8))
GRIPPER_JOINTS = (
    "EG2_4C2_4C2_Joint1",
    "EG2_4C2_4C2_Joint2",
    "EG2_4C2_4C2_Joint3",
    "EG2_4C2_4C2_Joint4",
    "EG2_4C2_4C2_Joint5",
    "EG2_4C2_4C2_Joint6",
)
RAD_TO_DEG = 57.29577951308232
GRIPPER_LIMITS_DEG = {
    "EG2_4C2_4C2_Joint1": (0.0, 0.82 * RAD_TO_DEG),
    "EG2_4C2_4C2_Joint2": (0.0, 0.82 * RAD_TO_DEG),
    "EG2_4C2_4C2_Joint3": (-0.82 * RAD_TO_DEG, 0.0),
    "EG2_4C2_4C2_Joint4": (-0.82 * RAD_TO_DEG, 0.0),
    "EG2_4C2_4C2_Joint5": (0.0, 0.82 * RAD_TO_DEG),
    "EG2_4C2_4C2_Joint6": (0.0, 0.82 * RAD_TO_DEG),
}
GRIPPER_MASTER = "EG2_4C2_4C2_Joint1"
DISABLED_FOLLOWER_FORCE_EPS = 1.0e-9


class Report:
    def __init__(self):
        self.lines = [
            "# RM75 realtime joint check",
            "",
            "> Isaac Sim 6.0.1 Script Editor; read-only joint state and actuator validation.",
            "",
        ]

    def section(self, title: str) -> None:
        self.lines.extend(("", f"## {title}", ""))
        print("\n" + "=" * 80)
        print(title)
        print("=" * 80)

    def add(self, line: str = "") -> None:
        self.lines.append(line)
        print(line)

    def table(self, headers, rows) -> None:
        self.lines.append("| " + " | ".join(headers) + " |")
        self.lines.append("| " + " | ".join("---" for _ in headers) + " |")
        for row in rows:
            values = [str(value).replace("|", "\\|").replace("\n", " ") for value in row]
            self.lines.append("| " + " | ".join(values) + " |")
            print("  " + " | ".join(values))
        self.lines.append("")

    def write(self) -> None:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        print(f"\n[REPORT] {REPORT_PATH}")


def fmt(value) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.6g}"
    except Exception:
        return str(value)


def to_list(value):
    """Convert Warp/NumPy/list return values to plain Python values."""
    if value is None:
        return []
    try:
        value = value.numpy()
    except Exception:
        pass
    try:
        value = value.tolist()
    except Exception:
        pass
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        return value[0]
    return value


def get_stage():
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No USD stage is open.")
    return stage


def require_prim(stage, path: str):
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"Required prim missing: {path}")
    return prim


def attr_value(prim, name: str):
    if prim is None:
        return None
    attr = prim.GetAttribute(name)
    if not attr or not attr.IsValid():
        return None
    try:
        return attr.Get()
    except Exception:
        return None


def list_attr(prim, name: str):
    value = attr_value(prim, name)
    return list(value or [])


def force_range_is_legal(force_min, force_max) -> bool:
    if force_min is None or force_max is None:
        return False
    try:
        return float(force_min) < float(force_max)
    except Exception:
        return False


def targets(prim, rel_name: str) -> list[str]:
    rel = prim.GetRelationship(rel_name)
    if not rel or not rel.IsValid():
        return []
    return [str(path) for path in rel.GetTargets()]


def actuator_for_joint(stage, joint_name: str):
    prim = stage.GetPrimAtPath(f"{PHYSICS_ROOT}/{joint_name}_actuator")
    return prim if prim and prim.IsValid() else None


def find_articulation_roots(stage) -> list[str]:
    robot = require_prim(stage, ROBOT_ROOT)
    return [
        str(prim.GetPath())
        for prim in Usd.PrimRange(robot)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]


def scene_prim_check(stage, report: Report) -> None:
    report.section("Scene prim check")
    root_layer = stage.GetRootLayer().identifier
    report.add(f"- Expected scene path: {EXPECTED_SCENE_PATH}")
    report.add(f"- Current root layer: {root_layer}")
    if EXPECTED_SCENE_PATH.as_posix() not in root_layer:
        report.add("- WARNING: current open stage is not the expected `/home/gtk/rj45_newton_insertion/assets/scenes/5.usd`.")

    rows = []
    for label, path in SCENE_PRIMS.items():
        prim = stage.GetPrimAtPath(path)
        rows.append((label, path, prim.IsValid() if prim else False, prim.GetTypeName() if prim and prim.IsValid() else "—"))
    report.table(("label", "path", "exists", "type"), rows)


def static_usd_check(stage, report: Report) -> None:
    report.section("USD / MuJoCo actuator check")
    require_prim(stage, ROBOT_ROOT)
    require_prim(stage, PHYSICS_ROOT)

    rows = []
    for name in ARM_JOINTS + GRIPPER_JOINTS:
        joint = stage.GetPrimAtPath(f"{PHYSICS_ROOT}/{name}")
        actuator = actuator_for_joint(stage, name)
        if not joint or not joint.IsValid():
            rows.append((name, "MISSING", "—", "—", "—", "—", "—", "—"))
            continue
        lower = attr_value(joint, "physics:lowerLimit")
        upper = attr_value(joint, "physics:upperLimit")
        if actuator is None:
            rows.append((name, "OK", fmt(lower), fmt(upper), "MISSING", "—", "—", "—"))
            continue
        rows.append(
            (
                name,
                "OK",
                fmt(lower),
                fmt(upper),
                actuator.GetTypeName(),
                fmt(attr_value(actuator, "mjc:forceRange:min")),
                fmt(attr_value(actuator, "mjc:forceRange:max")),
                fmt(list(attr_value(actuator, "mjc:gainPrm") or [])),
            )
        )

    report.table(
        ("joint", "joint prim", "lower", "upper", "actuator type", "force min", "force max", "gainPrm"),
        rows,
    )

    bad_actuators = []
    for name in ARM_JOINTS + GRIPPER_JOINTS:
        actuator = actuator_for_joint(stage, name)
        gain = list(attr_value(actuator, "mjc:gainPrm") or []) if actuator else []
        bias = list(attr_value(actuator, "mjc:biasPrm") or []) if actuator else []
        if len(gain) < 3 or len(bias) < 3:
            bad_actuators.append(name)
    report.add(f"- Actuators with missing/short `mjc:gainPrm` or `mjc:biasPrm`: {bad_actuators}")

    illegal_gripper_limits = []
    bad_master_force_range = []
    bad_disabled_followers = []
    for name in GRIPPER_JOINTS:
        joint = stage.GetPrimAtPath(f"{PHYSICS_ROOT}/{name}")
        actuator = actuator_for_joint(stage, name)
        lower = attr_value(joint, "physics:lowerLimit")
        upper = attr_value(joint, "physics:upperLimit")
        expected_lower, expected_upper = GRIPPER_LIMITS_DEG[name]
        if lower is None or upper is None or not lower < upper:
            illegal_gripper_limits.append(f"{name}: {fmt(lower)} .. {fmt(upper)}")
        elif abs(float(lower) - expected_lower) > 1e-3 or abs(float(upper) - expected_upper) > 1e-3:
            illegal_gripper_limits.append(f"{name}: {fmt(lower)} .. {fmt(upper)} expected {expected_lower:.6g} .. {expected_upper:.6g}")
        if name == GRIPPER_MASTER and actuator:
            force_min = attr_value(actuator, "mjc:forceRange:min")
            force_max = attr_value(actuator, "mjc:forceRange:max")
            if not force_range_is_legal(force_min, force_max):
                bad_master_force_range.append(f"{name}: {fmt(force_min)} .. {fmt(force_max)}")
        elif actuator:
            force_min = attr_value(actuator, "mjc:forceRange:min")
            force_max = attr_value(actuator, "mjc:forceRange:max")
            gain = list_attr(actuator, "mjc:gainPrm")
            bias = list_attr(actuator, "mjc:biasPrm")
            zero_gain_bias = all(abs(float(value)) <= 1e-12 for value in gain + bias)
            legal_tiny_range = (
                force_min is not None
                and force_max is not None
                and float(force_min) < float(force_max)
                and abs(float(force_min)) <= DISABLED_FOLLOWER_FORCE_EPS
                and abs(float(force_max)) <= DISABLED_FOLLOWER_FORCE_EPS
            )
            if not (zero_gain_bias and legal_tiny_range):
                bad_disabled_followers.append(name)
    report.add(f"- Illegal gripper joint limits: {illegal_gripper_limits}")
    report.add(f"- Illegal Joint1 master actuator force range: {bad_master_force_range}")
    report.add(f"- Follower gripper actuators not disabled safely: {bad_disabled_followers}")
    report.add("- Joint1 is allowed to remain the only gripper master actuator, but its force range must still satisfy min < max.")


def articulation_root_check(stage, report: Report) -> None:
    report.section("Articulation root check")
    roots = find_articulation_roots(stage)
    report.add(f"- Articulation roots: {roots}")
    for path in roots:
        prim = stage.GetPrimAtPath(path)
        report.add(
            f"- {prim.GetPath()} newton:selfCollisionEnabled = "
            f"{fmt(attr_value(prim, 'newton:selfCollisionEnabled'))}"
        )


def runtime_articulation_check(stage, report: Report) -> None:
    report.section("Realtime Articulation DOF state")
    roots = find_articulation_roots(stage)
    articulation_path = ARTICULATION_ROOT_PATH or (roots[0] if roots else ROBOT_ROOT)
    report.add(f"- Wrapped articulation path: {articulation_path}")
    articulation = Articulation(articulation_path)

    report.add(f"- DOF count: {articulation.num_dofs}")
    report.add(f"- DOF names: {articulation.dof_names}")
    report.add(f"- DOF paths: {articulation.dof_paths}")
    report.add(f"- Link count: {articulation.num_links}")

    positions = to_list(articulation.get_dof_positions())
    velocities = to_list(articulation.get_dof_velocities())
    efforts = to_list(articulation.get_dof_efforts())
    stiffnesses, dampings = articulation.get_dof_gains()
    stiffnesses = to_list(stiffnesses)
    dampings = to_list(dampings)
    max_efforts = to_list(articulation.get_dof_max_efforts())

    rows = []
    for index, name in enumerate(articulation.dof_names):
        rows.append(
            (
                index,
                name,
                fmt(positions[index] if index < len(positions) else None),
                fmt(velocities[index] if index < len(velocities) else None),
                fmt(efforts[index] if index < len(efforts) else None),
                fmt(stiffnesses[index] if index < len(stiffnesses) else None),
                fmt(dampings[index] if index < len(dampings) else None),
                fmt(max_efforts[index] if index < len(max_efforts) else None),
            )
        )
    report.table(("i", "dof", "pos(rad)", "vel(rad/s)", "effort", "K", "D", "max_effort"), rows)

    missing_arm = sorted(set(ARM_JOINTS) - set(articulation.dof_names))
    extra_gripper = sorted(set(GRIPPER_JOINTS) & set(articulation.dof_names))
    report.add(f"- Missing RM75 arm DOFs: {missing_arm}")
    report.add(f"- Gripper DOFs still present in articulation: {extra_gripper}")


async def run_async() -> None:
    report = Report()
    stage = get_stage()

    report.section("Stage")
    report.add(f"- Stage root layer: {stage.GetRootLayer().identifier}")
    report.add(f"- Robot root: {ROBOT_ROOT}")
    report.add(f"- Auto play: {AUTO_PLAY}")
    report.add(f"- Timeline playing at script start: {app_utils.is_playing()}")

    scene_prim_check(stage, report)
    static_usd_check(stage, report)
    articulation_root_check(stage, report)

    if AUTO_PLAY:
        try:
            app_utils.play()
            for _ in range(APP_UPDATES_AFTER_PLAY):
                await app_utils.update_app_async()
        except Exception as error:
            report.section("Play failed")
            report.add(f"- Error: {type(error).__name__}: {error}")
            report.add("- This usually means Newton runtime/tensor simulation view failed before realtime reads.")

    if RUN_REALTIME_IF_PLAYING and app_utils.is_playing():
        try:
            runtime_articulation_check(stage, report)
        except Exception as error:
            report.section("Realtime read failed")
            report.add(f"- Error: {type(error).__name__}: {error}")
            report.add("- USD / MuJoCo checks above are still valid.")
            report.add("- Realtime DOF state requires a successfully initialized Newton tensor simulation view.")
    else:
        report.section("Realtime read skipped")
        report.add("- Timeline is not playing, so tensor-backed DOF state was not queried.")
        report.add("- This avoids triggering the Newton `create_simulation_view(... backend='newton')` failure from Script Editor.")
        report.add("- Start Play manually; if it succeeds, run this script again for realtime joint state.")

    report.write()


asyncio.ensure_future(run_async())
