# Isaac Sim 6.0.1 Script Editor
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/ext_isaacsim_asset_importer_urdf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/ext_isaacsim_asset_importer_mjcf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_setup/asset_transformer_rules.md
"""Patch and validate the RM75 Phase-A Newton/MuJoCo articulation."""

from pathlib import Path

import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics, Vt


# Set this to the composed robot prim in the open stage.
ROBOT_ROOT = "/World/RM75_fixed_gripper"
PHYSICS_ROOT = ROBOT_ROOT + "/Physics"
REPORT_PATH = Path(
    "/home/gtk/rj45_newton_insertion/script_editor/rm75_phase_a_patch_report.md"
)

# Safe defaults: inspect first, then explicitly enable both switches.
PATCH_STAGE = True
SAVE_STAGE = True

ARM_GAINS = {
    "joint_1": (800.0, 80.0),
    "joint_2": (800.0, 80.0),
    "joint_3": (500.0, 50.0),
    "joint_4": (400.0, 40.0),
    "joint_5": (250.0, 25.0),
    "joint_6": (200.0, 20.0),
    "joint_7": (150.0, 15.0),
}

GRIPPER_GAINS = {
    "EG2_4C2_4C2_Joint1": (20.0, 2.0),
    "EG2_4C2_4C2_Joint2": (0.0, 0.0),
    "EG2_4C2_4C2_Joint3": (0.0, 0.0),
    "EG2_4C2_4C2_Joint4": (0.0, 0.0),
    "EG2_4C2_4C2_Joint5": (0.0, 0.0),
    "EG2_4C2_4C2_Joint6": (0.0, 0.0),
}

# URDF gripper limits are ±0.82 rad. UsdPhysics.RevoluteJoint limit
# attributes are authored in degrees by the Isaac Sim URDF importer.
RAD_TO_DEG = 57.29577951308232
GRIPPER_LIMITS_RAD = {
    "EG2_4C2_4C2_Joint1": (0.0, 0.82),
    "EG2_4C2_4C2_Joint2": (0.0, 0.82),
    "EG2_4C2_4C2_Joint3": (-0.82, 0.0),
    "EG2_4C2_4C2_Joint4": (-0.82, 0.0),
    "EG2_4C2_4C2_Joint5": (0.0, 0.82),
    "EG2_4C2_4C2_Joint6": (0.0, 0.82),
}
GRIPPER_LIMITS_DEG = {
    name: (lower * RAD_TO_DEG, upper * RAD_TO_DEG)
    for name, (lower, upper) in GRIPPER_LIMITS_RAD.items()
}
GRIPPER_MASTER = "EG2_4C2_4C2_Joint1"
DISABLED_FOLLOWER_FORCE_EPS = 1.0e-9


class Report:
    def __init__(self):
        self.lines = [
            "# RM75 Phase-A patch report",
            "",
            "> Isaac Sim 6.0.1; Newton/MuJoCo schema patch and validation.",
            "",
        ]

    def section(self, title):
        self.lines.extend((f"## {title}", ""))

    def add(self, text=""):
        self.lines.append(text)

    def flush(self):
        REPORT_PATH.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        print(f"[REPORT] {REPORT_PATH}")


def valid_prim(stage, path):
    prim = stage.GetPrimAtPath(path)
    return prim if prim and prim.IsValid() else None


def require_prim(stage, path):
    prim = valid_prim(stage, path)
    if prim is None:
        raise RuntimeError(f"Required prim is missing: {path}")
    return prim


def set_existing(prim, name, value):
    """Set an attribute defined by the loaded schema; never invent custom attrs."""
    attr = prim.GetAttribute(name)
    if not attr or not attr.IsValid():
        raise RuntimeError(f"Schema attribute missing: {prim.GetPath()}.{name}")
    if PATCH_STAGE:
        attr.Set(value)
    return attr.GetTypeName(), attr.Get()


def gain_bias(kp, kd):
    return (
        Vt.DoubleArray([kp, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        Vt.DoubleArray([0.0, -kp, -kd, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    )


def zero_gain_bias():
    zeros = Vt.DoubleArray([0.0] * 10)
    return zeros, zeros


def patch_arm(stage, report):
    report.section("P0 — RM75 arm actuator gainPrm / biasPrm")
    report.add("| joint | kp | kd | actuator | result |")
    report.add("| --- | ---: | ---: | --- | --- |")
    for joint, (kp, kd) in ARM_GAINS.items():
        path = f"{PHYSICS_ROOT}/{joint}_actuator"
        prim = require_prim(stage, path)
        if prim.GetTypeName() != "MjcActuator":
            raise RuntimeError(f"Expected MjcActuator at {path}, got {prim.GetTypeName()}")
        gain, bias = gain_bias(kp, kd)
        set_existing(prim, "mjc:gainType", "fixed")
        set_existing(prim, "mjc:biasType", "affine")
        set_existing(prim, "mjc:gainPrm", gain)
        set_existing(prim, "mjc:biasPrm", bias)
        report.add(f"| `{joint}` | {kp:g} | {kd:g} | `{path}` | {'PATCHED' if PATCH_STAGE else 'DRY RUN'} |")
    report.add("")
    report.add("Formula: `gainPrm=[kp,0,...]`, `biasPrm=[0,-kp,-kd,0,...]`.")
    report.add("")


def patch_gripper(stage, report):
    report.section("P1 — EG2_4C2 legal limits and Phase-A actuator lock")
    report.add("| joint | legal limit rad | USD limit deg | kp | kd | force range | result |")
    report.add("| --- | --- | --- | ---: | ---: | --- | --- |")
    for name, (kp, kd) in GRIPPER_GAINS.items():
        joint = require_prim(stage, f"{PHYSICS_ROOT}/{name}")
        actuator = require_prim(stage, f"{PHYSICS_ROOT}/{name}_actuator")
        if not joint.IsA(UsdPhysics.RevoluteJoint):
            raise RuntimeError(f"Expected revolute joint: {joint.GetPath()}")
        lower_rad, upper_rad = GRIPPER_LIMITS_RAD[name]
        lower_deg, upper_deg = GRIPPER_LIMITS_DEG[name]
        if not lower_deg < upper_deg:
            raise RuntimeError(f"Illegal gripper limit for {name}: {lower_deg} >= {upper_deg}")
        lower = UsdPhysics.RevoluteJoint(joint).GetLowerLimitAttr()
        upper = UsdPhysics.RevoluteJoint(joint).GetUpperLimitAttr()
        if PATCH_STAGE:
            lower.Set(lower_deg)
            upper.Set(upper_deg)
        gain, bias = gain_bias(kp, kd) if name == GRIPPER_MASTER else zero_gain_bias()
        set_existing(actuator, "mjc:gainType", "fixed")
        set_existing(actuator, "mjc:biasType", "affine")
        set_existing(actuator, "mjc:gainPrm", gain)
        set_existing(actuator, "mjc:biasPrm", bias)
        if name == GRIPPER_MASTER:
            force_range = "preserve existing"
        else:
            set_existing(actuator, "mjc:forceRange:min", -DISABLED_FOLLOWER_FORCE_EPS)
            set_existing(actuator, "mjc:forceRange:max", DISABLED_FOLLOWER_FORCE_EPS)
            force_range = f"{-DISABLED_FOLLOWER_FORCE_EPS:g} .. {DISABLED_FOLLOWER_FORCE_EPS:g}"
        report.add(
            f"| `{name}` | `{lower_rad:g} .. {upper_rad:g}` | "
            f"`{lower_deg:.6g} .. {upper_deg:.6g}` | {kp:g} | {kd:g} | "
            f"`{force_range}` | {'PATCHED' if PATCH_STAGE else 'DRY RUN'} |"
        )
    report.add("")
    report.add("Newton requires `lower < upper`; Phase-A no longer locks the gripper by equal joint limits.")
    report.add("Joint2~Joint6 actuator output is disabled by zero gain/bias plus a legal near-zero force range.")
    report.add("Newton requires actuator force ranges to satisfy `min < max`; exact `0 .. 0` is invalid.")
    report.add("The existing Newton mimic relationships are preserved.")
    report.add("")


def iter_robot_prims(stage):
    # Imported geometry is instanceable. TraverseInstanceProxies is required to
    # see CollisionAPI on referenced mesh instance proxies.
    prefix = ROBOT_ROOT + "/"
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if path == ROBOT_ROOT or path.startswith(prefix):
            yield prim


def validate_collisions(stage, report):
    report.section("P2 — collision validation")
    collisions = []
    plug_collisions = []
    plug_faces = 0
    for prim in iter_robot_prims(stage):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            collisions.append(str(prim.GetPath()))
            if "rj45_plug" in str(prim.GetPath()).lower():
                plug_collisions.append(str(prim.GetPath()))
                if prim.IsA(UsdGeom.Mesh):
                    counts = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get() or []
                    plug_faces += len(counts)

    articulation_roots = [
        prim for prim in iter_robot_prims(stage)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]

    report.add(f"- CollisionAPI prims: **{len(collisions)}**")
    report.add(f"- RJ45 plug collision prims: **{len(plug_collisions)}**")
    report.add(f"- RJ45 plug collision faces: **{plug_faces}**")
    report.add(f"- Articulation roots: **{len(articulation_roots)}**")
    report.add("")
    if not collisions:
        report.add("- **FAIL:** no collision prim was found, including instance proxies.")
    if not plug_collisions:
        report.add("- **FAIL:** `rj45_plug` has no CollisionAPI.")
    else:
        report.add("- **PASS:** `rj45_plug` has an explicit Newton-compatible mesh collision.")
    report.add("- Collision, plug geometry, fixed base, and root_joint are read-only in this script.")
    report.add("")


def main():
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No USD stage is open")
    require_prim(stage, ROBOT_ROOT)
    require_prim(stage, PHYSICS_ROOT)

    report = Report()
    report.add(f"- Stage: `{stage.GetRootLayer().identifier}`")
    report.add(f"- Robot: `{ROBOT_ROOT}`")
    report.add(f"- Mode: **{'PATCH' if PATCH_STAGE else 'DRY RUN'}**")
    report.add("")
    patch_arm(stage, report)
    patch_gripper(stage, report)
    validate_collisions(stage, report)

    if PATCH_STAGE and SAVE_STAGE:
        if not stage.GetRootLayer().Save():
            raise RuntimeError("Root layer save failed")
        report.add("## Save")
        report.add("")
        report.add("Root layer saved.")
    elif PATCH_STAGE:
        report.add("## Save")
        report.add("")
        report.add("Patched in memory; inspect and save manually, or set `SAVE_STAGE=True`.")
    report.flush()
    print("[DONE] RM75 Phase-A patch/validation complete")


main()
