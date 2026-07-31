#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/ext_isaacsim_asset_importer_urdf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/ext_isaacsim_asset_importer_mjcf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/robots_simulation.md
# Local official RM75 parameter source:
# /home/gtk/rj45_newton_insertion/script_editor/本体参数：RM75系列参数及D-H模型 _ 睿尔曼智能科技_files/本体参数：RM75系列参数及D-H模型 _ 睿尔曼智能科技.html
"""Patch RM75 Newton/MJWarp actuator parameters without changing robot geometry.

Works in Isaac Sim 6.0.1 Script Editor and with Isaac Sim Python.

Important: Isaac Sim 6.0.1's documented/generated MuJoCo USD schema uses
`mjc:*` attributes, not `mujoco:*`. This script writes `mjc:gainPrm`,
`mjc:biasPrm`, `mjc:gainType`, `mjc:biasType`, and `mjc:forceRange:min/max`.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt


DEFAULT_STAGE = Path("/home/gtk/rj45_newton_insertion/assets/scenes/5.usd")
DEFAULT_ROBOT = "/World/RM75_fixed_gripper"
DEFAULT_REPORT = Path("/home/gtk/rj45_newton_insertion/logs/rm75_newton_actuator_patch_report.md")
OFFICIAL_HTML = Path(
    "/home/gtk/rj45_newton_insertion/script_editor/"
    "本体参数：RM75系列参数及D-H模型 _ 睿尔曼智能科技_files/"
    "本体参数：RM75系列参数及D-H模型 _ 睿尔曼智能科技.html"
)

# Script Editor defaults. Command-line flags still override these when this
# file is run by Isaac Sim Python as a standalone script.
SCRIPT_EDITOR_APPLY = True
SCRIPT_EDITOR_SAVE = True
SCRIPT_EDITOR_MODE = "conservative"
SCRIPT_EDITOR_SOFT_INSERTION = False

ARM_JOINTS = tuple(f"joint_{index}" for index in range(1, 8))
GRIPPER_JOINTS = (
    "EG2_4C2_4C2_Joint1",
    "EG2_4C2_4C2_Joint2",
    "EG2_4C2_4C2_Joint3",
    "EG2_4C2_4C2_Joint4",
    "EG2_4C2_4C2_Joint5",
    "EG2_4C2_4C2_Joint6",
)
GRIPPER_MASTER = "EG2_4C2_4C2_Joint1"

RAD_TO_DEG = 180.0 / math.pi
DEG_TO_RAD = math.pi / 180.0

# Imported UsdPhysics.RevoluteJoint limits are in degrees.
OFFICIAL_ARM_LIMIT_DEG = {
    "joint_1": 178.0,
    "joint_2": 130.0,
    "joint_3": 178.0,
    "joint_4": 135.0,
    "joint_5": 178.0,
    "joint_6": 128.0,
    "joint_7": 360.0,
}
OFFICIAL_MAX_SPEED_DEG_S = {
    "joint_1": 180.0,
    "joint_2": 180.0,
    "joint_3": 225.0,
    "joint_4": 225.0,
    "joint_5": 225.0,
    "joint_6": 225.0,
    "joint_7": 225.0,
}
OFFICIAL_DOF = 7
OFFICIAL_PAYLOAD_KG = 5.0

CONSERVATIVE_E_ALLOW = {
    "joint_1": 0.12,
    "joint_2": 0.10,
    "joint_3": 0.10,
    "joint_4": 0.10,
    "joint_5": 0.10,
    "joint_6": 0.10,
    "joint_7": 0.10,
}
ESTIMATED_WN = {
    "joint_1": 8.0,
    "joint_2": 8.0,
    "joint_3": 9.0,
    "joint_4": 9.0,
    "joint_5": 10.0,
    "joint_6": 10.0,
    "joint_7": 10.0,
}
KP_MIN = {
    "joint_1": 150.0,
    "joint_2": 150.0,
    "joint_3": 80.0,
    "joint_4": 80.0,
    "joint_5": 30.0,
    "joint_6": 30.0,
    "joint_7": 30.0,
}

ARM_FORCE_RANGE_FALLBACK = {
    "joint_1": 60.0,
    "joint_2": 60.0,
    "joint_3": 30.0,
    "joint_4": 30.0,
    "joint_5": 10.0,
    "joint_6": 10.0,
    "joint_7": 10.0,
}

FALLBACK_GRIPPER_LIMIT_DEG = (-0.001 * RAD_TO_DEG, 0.001 * RAD_TO_DEG)
GRIPPER_ORIGINAL_LIMIT_DEG = {
    "EG2_4C2_4C2_Joint1": (0.0, 0.82 * RAD_TO_DEG),
    "EG2_4C2_4C2_Joint2": (0.0, 0.82 * RAD_TO_DEG),
    "EG2_4C2_4C2_Joint3": (-0.82 * RAD_TO_DEG, 0.0),
    "EG2_4C2_4C2_Joint4": (-0.82 * RAD_TO_DEG, 0.0),
    "EG2_4C2_4C2_Joint5": (0.0, 0.82 * RAD_TO_DEG),
    "EG2_4C2_4C2_Joint6": (0.0, 0.82 * RAD_TO_DEG),
}

DISABLED_GRIPPER_FORCE_EPS = 1.0e-9
GRIPPER_MASTER_FORCE_RANGE = (-1.0, 1.0)


@dataclass
class GainRow:
    joint: str
    tau_max: float
    e_allow: float
    j_eff: float | None
    kp_dyn: float | None
    kp_max: float
    kp: float
    kd: float
    source: str


class Report:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.fatal: list[str] = []
        self.warning: list[str] = []

    def section(self, title: str) -> None:
        self.lines.extend(("", f"## {title}", ""))

    def add(self, text: str = "") -> None:
        self.lines.append(text)

    def warn(self, text: str) -> None:
        self.warning.append(text)
        self.add(f"- **WARNING:** {text}")

    def fail(self, text: str) -> None:
        self.fatal.append(text)
        self.add(f"- **FATAL:** {text}")

    def table(self, headers: tuple[str, ...], rows: list[tuple[object, ...]]) -> None:
        self.add("| " + " | ".join(headers) + " |")
        self.add("| " + " | ".join("---" for _ in headers) + " |")
        for row in rows:
            self.add("| " + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") for value in row) + " |")
        self.add("")

    def write(self, path: Path) -> None:
        self.section("Summary")
        self.add(f"- Fatal count: {len(self.fatal)}")
        self.add(f"- Warning count: {len(self.warning)}")
        if self.fatal:
            self.add("- Fatal items:")
            for item in self.fatal:
                self.add(f"  - {item}")
        if self.warning:
            self.add("- Warning items:")
            for item in self.warning:
                self.add(f"  - {item}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    script_editor_run = running_from_script_editor()
    default_apply = SCRIPT_EDITOR_APPLY or script_editor_run
    default_save = SCRIPT_EDITOR_SAVE or script_editor_run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=DEFAULT_STAGE)
    parser.add_argument("--robot", default=DEFAULT_ROBOT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--mode", choices=("conservative", "estimated"), default=SCRIPT_EDITOR_MODE)
    parser.add_argument("--soft-insertion", action="store_true", default=SCRIPT_EDITOR_SOFT_INSERTION)
    parser.add_argument("--apply", action="store_true", default=default_apply, help="Write edits to the opened USD stage")
    parser.add_argument("--save", action="store_true", default=default_save, help="Save root layer after --apply")
    parser.add_argument("--dry-run", action="store_true", default=True, help="Default behavior; kept for explicitness")
    args, _unknown = parser.parse_known_args()
    if args.save and not args.apply:
        parser.error("--save requires --apply")
    return args


def running_from_script_editor() -> bool:
    script_path = Path(globals().get("__file__", "")).as_posix()
    return "/tmp/carb." in script_path or "omni.kit.window.script_editor" in sys.modules


def fmt(value: object, digits: int = 6) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def clamp(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


def prim_at(stage: Usd.Stage, path: str) -> Usd.Prim:
    prim = stage.GetPrimAtPath(path)
    return prim if prim and prim.IsValid() else Usd.Prim()


def require_prim(stage: Usd.Stage, path: str, report: Report) -> Usd.Prim:
    prim = prim_at(stage, path)
    if not prim:
        report.fail(f"Missing prim: {path}")
    return prim


def attr_value(prim: Usd.Prim, name: str):
    if not prim:
        return None
    attr = prim.GetAttribute(name)
    if not attr or not attr.IsValid():
        return None
    try:
        return attr.Get()
    except Exception:
        return None


def rel_targets(prim: Usd.Prim, name: str) -> list[str]:
    if not prim:
        return []
    rel = prim.GetRelationship(name)
    if not rel or not rel.IsValid():
        return []
    return [str(target) for target in rel.GetTargets()]


def set_or_create_attr(prim: Usd.Prim, name: str, type_name, value, apply: bool, custom: bool = False) -> str:
    attr = prim.GetAttribute(name)
    action = "set"
    if not attr or not attr.IsValid():
        attr = prim.CreateAttribute(name, type_name, custom=custom)
        action = "create"
    if apply:
        attr.Set(value)
    return action


def double_array(values: list[float]) -> Vt.DoubleArray:
    return Vt.DoubleArray([float(value) for value in values])


def gain_bias(kp: float, kd: float) -> tuple[Vt.DoubleArray, Vt.DoubleArray]:
    return (
        double_array([kp, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        double_array([0.0, -kp, -kd, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    )


def zero_array() -> Vt.DoubleArray:
    return double_array([0.0] * 10)


def physics_path(robot: str, name: str) -> str:
    return f"{robot}/Physics/{name}"


def joint_path(robot: str, joint: str) -> str:
    return physics_path(robot, joint)


def actuator_path(robot: str, joint: str) -> str:
    return physics_path(robot, f"{joint}_actuator")


def find_articulation_roots(robot_prim: Usd.Prim) -> list[str]:
    return [str(prim.GetPath()) for prim in Usd.PrimRange(robot_prim) if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]


def get_variant_selection(prim: Usd.Prim, name: str) -> str:
    if not prim:
        return ""
    try:
        return prim.GetVariantSets().GetVariantSet(name).GetVariantSelection()
    except Exception:
        return ""


def get_variant_names(prim: Usd.Prim, name: str) -> list[str]:
    if not prim:
        return []
    try:
        variant_sets = prim.GetVariantSets()
        if name not in list(variant_sets.GetNames()):
            return []
        return list(variant_sets.GetVariantSet(name).GetVariantNames())
    except Exception:
        return []


def ensure_variant_selection(prim: Usd.Prim, name: str, selection: str, apply: bool) -> tuple[str, str, list[str]]:
    """Select a variant if the requested variant set and variant exist."""

    old_selection = get_variant_selection(prim, name)
    variants = get_variant_names(prim, name)
    if selection not in variants:
        return old_selection, old_selection, variants
    if apply and old_selection != selection:
        prim.GetVariantSets().GetVariantSet(name).SetVariantSelection(selection)
    new_selection = get_variant_selection(prim, name)
    return old_selection, new_selection, variants


def get_revolute_limits(prim: Usd.Prim) -> tuple[float | None, float | None]:
    return attr_value(prim, "physics:lowerLimit"), attr_value(prim, "physics:upperLimit")


def read_force_range(actuator: Usd.Prim) -> tuple[float | None, float | None]:
    return attr_value(actuator, "mjc:forceRange:min"), attr_value(actuator, "mjc:forceRange:max")


def force_range_is_legal(force_min: float | None, force_max: float | None) -> bool:
    if force_min is None or force_max is None:
        return False
    try:
        return float(force_min) < float(force_max)
    except Exception:
        return False


def tau_max_from_actuator(actuator: Usd.Prim) -> float | None:
    force_min, force_max = read_force_range(actuator)
    values = [abs(float(value)) for value in (force_min, force_max) if value is not None]
    return max(values) if values else None


def source_gripper_limit(stage: Usd.Stage, robot: str, joint: str) -> tuple[float, float, str]:
    prim = prim_at(stage, joint_path(robot, joint))
    lower, upper = get_revolute_limits(prim)
    if lower is not None and upper is not None and float(lower) < float(upper):
        return float(lower), float(upper), "current USD"
    if joint in GRIPPER_ORIGINAL_LIMIT_DEG:
        lower, upper = GRIPPER_ORIGINAL_LIMIT_DEG[joint]
        return lower, upper, "official/imported EG2 fallback"
    return FALLBACK_GRIPPER_LIMIT_DEG[0], FALLBACK_GRIPPER_LIMIT_DEG[1], "small legal fallback"


def write_mjc_position_actuator(prim: Usd.Prim, kp: float, kd: float, apply: bool) -> dict[str, str]:
    gain, bias = gain_bias(kp, kd)
    return {
        "mjc:gainType": set_or_create_attr(prim, "mjc:gainType", Sdf.ValueTypeNames.Token, "fixed", apply),
        "mjc:biasType": set_or_create_attr(prim, "mjc:biasType", Sdf.ValueTypeNames.Token, "affine", apply),
        "mjc:gainPrm": set_or_create_attr(prim, "mjc:gainPrm", Sdf.ValueTypeNames.DoubleArray, gain, apply),
        "mjc:biasPrm": set_or_create_attr(prim, "mjc:biasPrm", Sdf.ValueTypeNames.DoubleArray, bias, apply),
    }


def write_zero_gripper_actuator(prim: Usd.Prim, apply: bool) -> dict[str, str]:
    actions = {
        "mjc:gainType": set_or_create_attr(prim, "mjc:gainType", Sdf.ValueTypeNames.Token, "fixed", apply),
        "mjc:biasType": set_or_create_attr(prim, "mjc:biasType", Sdf.ValueTypeNames.Token, "affine", apply),
        "mjc:gainPrm": set_or_create_attr(prim, "mjc:gainPrm", Sdf.ValueTypeNames.DoubleArray, zero_array(), apply),
        "mjc:biasPrm": set_or_create_attr(prim, "mjc:biasPrm", Sdf.ValueTypeNames.DoubleArray, zero_array(), apply),
        "mjc:forceRange:min": set_or_create_attr(
            prim, "mjc:forceRange:min", Sdf.ValueTypeNames.Double, -DISABLED_GRIPPER_FORCE_EPS, apply
        ),
        "mjc:forceRange:max": set_or_create_attr(
            prim, "mjc:forceRange:max", Sdf.ValueTypeNames.Double, DISABLED_GRIPPER_FORCE_EPS, apply
        ),
    }
    return actions


def repair_master_gripper_force_range_if_needed(
    prim: Usd.Prim, force_min: float | None, force_max: float | None, apply: bool
) -> tuple[str, dict[str, str]]:
    """Keep Joint1 as the weak master, but never leave an illegal actuator range.

    MJWarp/Newton rejects exact 0..0 actuator force ranges. Earlier Phase-A
    patches may have saved Joint1 with 0..0 while preserving master status; this
    function repairs only that invalid controller range and does not touch joint
    limits, mimic relationships, collision, geometry, or inertial data.
    """

    if force_range_is_legal(force_min, force_max):
        return "preserve legal range", {}

    lower, upper = GRIPPER_MASTER_FORCE_RANGE
    actions = {
        "mjc:forceRange:min": set_or_create_attr(prim, "mjc:forceRange:min", Sdf.ValueTypeNames.Double, lower, apply),
        "mjc:forceRange:max": set_or_create_attr(prim, "mjc:forceRange:max", Sdf.ValueTypeNames.Double, upper, apply),
    }
    return f"repair invalid master range to {lower:g} .. {upper:g}", actions


def repair_arm_force_range_if_needed(
    prim: Usd.Prim, joint: str, force_min: float | None, force_max: float | None, apply: bool
) -> tuple[str, dict[str, str]]:
    """Author missing/invalid arm force ranges without overwriting valid imported values."""

    if force_range_is_legal(force_min, force_max):
        return "preserve legal imported range", {}

    max_force = ARM_FORCE_RANGE_FALLBACK[joint]
    actions = {
        "mjc:forceRange:min": set_or_create_attr(prim, "mjc:forceRange:min", Sdf.ValueTypeNames.Double, -max_force, apply),
        "mjc:forceRange:max": set_or_create_attr(prim, "mjc:forceRange:max", Sdf.ValueTypeNames.Double, max_force, apply),
    }
    return f"author fallback range {-max_force:g} .. {max_force:g}", actions


def local_axis_world(joint_prim: Usd.Prim) -> Gf.Vec3d:
    axis_token = attr_value(joint_prim, "physics:axis") or "X"
    axis_map = {
        "X": Gf.Vec3d(1.0, 0.0, 0.0),
        "Y": Gf.Vec3d(0.0, 1.0, 0.0),
        "Z": Gf.Vec3d(0.0, 0.0, 1.0),
    }
    axis = axis_map.get(str(axis_token), Gf.Vec3d(1.0, 0.0, 0.0))
    body0_targets = rel_targets(joint_prim, "physics:body0")
    if body0_targets:
        body0 = joint_prim.GetStage().GetPrimAtPath(body0_targets[0])
        if body0 and body0.IsValid():
            mat = UsdGeom.Xformable(body0).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            axis = mat.TransformDir(axis)
    if axis.GetLength() > 1.0e-12:
        axis.Normalize()
    return axis


def joint_origin_world(joint_prim: Usd.Prim) -> Gf.Vec3d:
    body0_targets = rel_targets(joint_prim, "physics:body0")
    local = attr_value(joint_prim, "physics:localPos0") or Gf.Vec3f(0.0, 0.0, 0.0)
    point = Gf.Vec3d(float(local[0]), float(local[1]), float(local[2]))
    if body0_targets:
        body0 = joint_prim.GetStage().GetPrimAtPath(body0_targets[0])
        if body0 and body0.IsValid():
            mat = UsdGeom.Xformable(body0).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            return mat.Transform(point)
    return point


def body_com_world(body: Usd.Prim) -> tuple[float, Gf.Vec3d, Gf.Vec3d] | None:
    if not body or not body.HasAPI(UsdPhysics.MassAPI):
        return None
    api = UsdPhysics.MassAPI(body)
    mass = api.GetMassAttr().Get()
    inertia = api.GetDiagonalInertiaAttr().Get()
    com = api.GetCenterOfMassAttr().Get()
    if mass is None or inertia is None or com is None:
        return None
    mat = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    com_world = mat.Transform(Gf.Vec3d(float(com[0]), float(com[1]), float(com[2])))
    return float(mass), com_world, Gf.Vec3d(float(inertia[0]), float(inertia[1]), float(inertia[2]))


def estimate_j_eff(stage: Usd.Stage, robot: str, joint_name: str) -> float | None:
    joint = prim_at(stage, joint_path(robot, joint_name))
    if not joint:
        return None
    axis = local_axis_world(joint)
    origin = joint_origin_world(joint)
    root = prim_at(stage, robot)
    if not root:
        return None
    downstream = False
    total = 0.0
    for prim in Usd.PrimRange(root):
        if prim.GetPath() == joint.GetPath():
            downstream = True
        if not downstream:
            continue
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        mass_info = body_com_world(prim)
        if mass_info is None:
            continue
        mass, com_world, inertia_diag = mass_info
        r = com_world - origin
        cross = Gf.Cross(axis, r)
        parallel_axis = mass * cross.GetLength() * cross.GetLength()
        # Approximate principal inertia projection. This is intentionally conservative:
        # it uses diagonal inertia and ignores full local-to-world inertia rotation if
        # exact orientation is unavailable/referenced.
        rotational = max(0.0, float(inertia_diag[0] + inertia_diag[1] + inertia_diag[2]) / 3.0)
        total += rotational + parallel_axis
    return total if total > 1.0e-12 else None


def compute_gains(stage: Usd.Stage, robot: str, mode: str, soft: bool, report: Report) -> dict[str, GainRow]:
    rows: dict[str, GainRow] = {}
    for joint in ARM_JOINTS:
        actuator = prim_at(stage, actuator_path(robot, joint))
        tau_max = tau_max_from_actuator(actuator)
        if tau_max is None:
            tau_max = {"joint_1": 60.0, "joint_2": 60.0, "joint_3": 30.0, "joint_4": 30.0}.get(joint, 10.0)
            report.warn(f"{joint}: missing actuator force range; using fallback tau_max={tau_max:g}")
        e_allow = CONSERVATIVE_E_ALLOW[joint]
        kp_max = 0.7 * tau_max / e_allow
        j_eff = None
        kp_dyn = None
        source = "conservative"
        if mode == "estimated":
            j_eff = estimate_j_eff(stage, robot, joint)
            if j_eff is not None:
                wn = ESTIMATED_WN[joint]
                kp_dyn = j_eff * wn * wn
                kd_dyn = 2.0 * 1.0 * j_eff * wn
                kp = clamp(min(kp_dyn, kp_max), KP_MIN[joint], kp_max)
                kd = clamp(kd_dyn, 0.05 * kp, 0.15 * kp)
                source = "estimated"
            else:
                report.warn(f"{joint}: J_eff estimation failed; falling back to conservative mode")
                kp = 0.6 * tau_max / e_allow
                kd = clamp(0.08 * kp, 2.0, 40.0)
                source = "conservative fallback"
        else:
            kp = 0.6 * tau_max / e_allow
            kd = clamp(0.08 * kp, 2.0, 40.0)
        if soft:
            kp *= 0.7
            kd *= 1.2
        rows[joint] = GainRow(
            joint=joint,
            tau_max=tau_max,
            e_allow=e_allow,
            j_eff=j_eff,
            kp_dyn=kp_dyn,
            kp_max=kp_max,
            kp=kp,
            kd=kd,
            source=source,
        )
    return rows


def make_backup(stage_path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = stage_path.with_name(stage_path.name + f".bak_{stamp}")
    shutil.copy2(stage_path, backup)
    return backup


def read_official_source(report: Report) -> None:
    report.section("Official RM75 source file")
    report.add(f"- Source path: `{OFFICIAL_HTML}`")
    if not OFFICIAL_HTML.exists():
        report.warn("Official RM75 HTML source file not found; using embedded official values")
        return
    text = OFFICIAL_HTML.read_text(encoding="utf-8", errors="ignore")
    checks = {
        "J1 ±178": "关节1转动范围：±178" in text,
        "J2 ±130": "关节2转动范围：±130" in text,
        "J3 ±178": "关节3转动范围：±178" in text,
        "J4 ±135": "关节4转动范围：±135" in text,
        "J5 ±178": "关节5转动范围：±178" in text,
        "J6 ±128": "关节6转动范围：±128" in text,
        "J7 ±360": "关节7转动范围：±360" in text,
        "RM75-6F payload chart present": "RM75-6F机械臂末端负载曲线图" in text,
    }
    report.table(("official text check", "found"), [(key, value) for key, value in checks.items()])
    if not all(checks.values()):
        report.warn("Some official source text checks failed; embedded values are still used for reporting only")


def main() -> int:
    args = parse_args()
    apply = bool(args.apply)
    stage_path = args.stage.expanduser().resolve()
    report = Report()

    report.add("# RM75 Newton actuator patch report")
    report.add("")
    report.add(f"- Stage path: `{stage_path}`")
    report.add(f"- Robot path: `{args.robot}`")
    report.add(f"- Mode: `{args.mode}`")
    report.add(f"- Soft insertion: `{args.soft_insertion}`")
    report.add(f"- Apply: `{apply}`")
    report.add(f"- Save: `{args.save}`")
    report.add("- Note: Isaac Sim 6.0.1 uses `mjc:*` MuJoCo schema attributes; this script does not create `mujoco:*` custom aliases.")

    if not stage_path.exists():
        report.fail(f"Stage file does not exist: {stage_path}")
        report.write(args.report)
        return 2

    read_official_source(report)

    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        report.fail(f"Unable to open stage: {stage_path}")
        report.write(args.report)
        return 2

    robot = require_prim(stage, args.robot, report)
    physics = require_prim(stage, f"{args.robot}/Physics", report)
    del physics

    report.section("Articulation and variant checks")
    roots = find_articulation_roots(robot) if robot else []
    variant_old, variant_new, variant_names = ensure_variant_selection(robot, "Physics", "mujoco", apply)
    report.add(f"- Articulation roots: `{roots}`")
    report.add(f"- Physics variant options on robot: `{variant_names or 'not authored on this prim'}`")
    report.add(f"- Physics variant old selection: `{variant_old or 'none'}`")
    report.add(f"- Physics variant new selection: `{variant_new or 'none'}`")
    if f"{args.robot}/Geometry" not in roots:
        report.warn(f"Expected articulation root `{args.robot}/Geometry` not found")
    if "mujoco" not in variant_names:
        report.warn("Physics variant set does not expose `mujoco` on robot prim; confirm referenced asset variant manually")
    elif variant_new != "mujoco":
        if apply:
            report.fail("Failed to switch Physics variant to `mujoco`")
        else:
            report.warn("Physics variant is not `mujoco`; rerun with --apply or use Script Editor apply mode")

    report.section("Official RM75-6F reference")
    report.add(f"- DOF: {OFFICIAL_DOF}")
    report.add(f"- Payload: {OFFICIAL_PAYLOAD_KG:g} kg")
    report.table(
        ("joint", "official limit deg", "official max speed deg/s"),
        [(j, f"±{OFFICIAL_ARM_LIMIT_DEG[j]:g}", f"{OFFICIAL_MAX_SPEED_DEG_S[j]:g}") for j in ARM_JOINTS],
    )

    report.section("Arm joint / actuator validation")
    arm_rows: list[tuple[object, ...]] = []
    for joint in ARM_JOINTS:
        jprim = require_prim(stage, joint_path(args.robot, joint), report)
        aprim = require_prim(stage, actuator_path(args.robot, joint), report)
        lower, upper = get_revolute_limits(jprim)
        force_min, force_max = read_force_range(aprim)
        force_action, force_actions = repair_arm_force_range_if_needed(aprim, joint, force_min, force_max, apply)
        force_min_new, force_max_new = read_force_range(aprim)
        official = OFFICIAL_ARM_LIMIT_DEG[joint]
        if lower is not None and upper is not None:
            if float(lower) >= float(upper):
                report.fail(f"{joint}: illegal revolute range {lower} >= {upper}")
            if abs(abs(float(lower)) - official) > 1.0 or abs(abs(float(upper)) - official) > 1.0:
                report.warn(f"{joint}: USD limits {fmt(lower)}..{fmt(upper)} deg differ from official ±{official:g} deg")
        if force_action != "preserve legal imported range":
            report.warn(f"{joint}: {force_action}")
        arm_rows.append(
            (
                joint,
                fmt(lower),
                fmt(upper),
                fmt(force_min),
                fmt(force_max),
                fmt(force_min_new),
                fmt(force_max_new),
                force_action,
                force_actions,
            )
        )
    report.table(
        ("joint", "lower deg", "upper deg", "old force min", "old force max", "new force min", "new force max", "force action", "attribute actions"),
        arm_rows,
    )

    gain_rows = compute_gains(stage, args.robot, args.mode, args.soft_insertion, report)
    report.section("Arm actuator Kp/Kd calculation")
    report.table(
        ("joint", "source", "J_eff", "tau_max", "e_allow", "Kp_dyn", "Kp_max", "final Kp", "final Kd"),
        [
            (
                row.joint,
                row.source,
                fmt(row.j_eff),
                fmt(row.tau_max),
                fmt(row.e_allow),
                fmt(row.kp_dyn),
                fmt(row.kp_max),
                fmt(row.kp),
                fmt(row.kd),
            )
            for row in gain_rows.values()
        ],
    )

    report.section("Write arm `mjc:gainPrm` / `mjc:biasPrm`")
    write_rows: list[tuple[object, ...]] = []
    for joint, row in gain_rows.items():
        actuator = prim_at(stage, actuator_path(args.robot, joint))
        if not actuator:
            continue
        actions = write_mjc_position_actuator(actuator, row.kp, row.kd, apply)
        write_rows.append((joint, fmt(row.kp), fmt(row.kd), actions))
    report.table(("joint", "Kp", "Kd", "attribute actions"), write_rows)

    report.section("Gripper joint limit repair")
    grip_rows: list[tuple[object, ...]] = []
    for joint in GRIPPER_JOINTS:
        jprim = require_prim(stage, joint_path(args.robot, joint), report)
        lower_old, upper_old = get_revolute_limits(jprim)
        lower_new, upper_new, source = source_gripper_limit(stage, args.robot, joint)
        if lower_old is not None and upper_old is not None and float(lower_old) >= float(upper_old):
            if not apply:
                report.fail(f"{joint}: illegal range {fmt(lower_old)} >= {fmt(upper_old)}; rerun with --apply")
        if apply:
            joint_api = UsdPhysics.RevoluteJoint(jprim)
            joint_api.GetLowerLimitAttr().Set(float(lower_new))
            joint_api.GetUpperLimitAttr().Set(float(upper_new))
        grip_rows.append((joint, fmt(lower_old), fmt(upper_old), fmt(lower_new), fmt(upper_new), source))
    report.table(("joint", "old lower", "old upper", "new lower", "new upper", "source"), grip_rows)

    report.section("Gripper actuator Phase-A handling")
    grip_act_rows: list[tuple[object, ...]] = []
    for joint in GRIPPER_JOINTS:
        actuator = require_prim(stage, actuator_path(args.robot, joint), report)
        old_min, old_max = read_force_range(actuator)
        if joint == GRIPPER_MASTER:
            # Master is still an actuator, but weakly held.
            actions = write_mjc_position_actuator(actuator, 20.0, 2.0, apply)
            new_range, range_actions = repair_master_gripper_force_range_if_needed(actuator, old_min, old_max, apply)
            actions.update(range_actions)
            mode = "master weak hold"
        else:
            actions = write_zero_gripper_actuator(actuator, apply)
            new_range = f"{-DISABLED_GRIPPER_FORCE_EPS:g} .. {DISABLED_GRIPPER_FORCE_EPS:g}"
            mode = "follower disabled"
        grip_act_rows.append((joint, mode, fmt(old_min), fmt(old_max), new_range, actions))
    report.table(("joint", "mode", "old force min", "old force max", "new force range", "attribute actions"), grip_act_rows)
    report.add("")
    report.add(
        "Newton rejects equal actuator force ranges. Therefore follower gripper actuators use zero gain/bias plus "
        "a legal near-zero force range instead of exact `0 .. 0`; the Joint1 master actuator is also repaired to "
        "a legal force range if a previous patch left it at `0 .. 0`."
    )

    report.section("Non-goals preserved")
    report.add("- Did not modify link hierarchy.")
    report.add("- Did not modify fixed joint topology, root_joint, or gripper_to_plug.")
    report.add("- Did not modify collision or visual meshes.")
    report.add("- Did not modify arm joint limits.")
    report.add("- Did not modify inertial values; inertia warnings should be handled separately if needed.")
    report.add("- If `Number of Newton contacts exceeded MJWarp limit` appears later, handle it separately: increase nconmax, simplify collision mesh, and check initial penetration.")

    if apply and args.save:
        backup = make_backup(stage_path)
        report.section("Save")
        report.add(f"- Backup created: `{backup}`")
        stage.GetRootLayer().Save()
        report.add("- Root layer saved.")
    elif apply:
        report.section("Save")
        report.add("- Edits were applied in memory but not saved. Use `--save` to save root layer.")

    report.write(args.report)
    print(f"[REPORT] {args.report}")
    print(f"[DONE] apply={apply} save={args.save} fatal={len(report.fatal)} warning={len(report.warning)}")
    return 1 if report.fatal and not apply else 0


if __name__ == "__main__":
    exit_code = main()
    # Isaac Sim Script Editor reports SystemExit(0) as stderr noise. Avoid
    # raising it there; standalone shells still see the printed status.
    if not running_from_script_editor():
        raise SystemExit(exit_code)
