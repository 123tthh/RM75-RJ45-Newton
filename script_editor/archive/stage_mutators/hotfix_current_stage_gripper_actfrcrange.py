#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/ext_isaacsim_asset_importer_mjcf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/robots_simulation.md
"""Isaac Sim 6.0.1 Script Editor hotfix for RM75 gripper actuator ranges.

Purpose:
  Fix Newton/MJWarp initialization failure:
    actfrcrange[0] should be smaller than actfrcrange[1]

Scope:
  - Current open USD stage only.
  - Writes only `mjc:*` actuator controller attributes.
  - Does not modify link hierarchy, joints, collision, visuals, or inertial data.
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import omni.usd
from pxr import Sdf, Vt


ROBOT_ROOT = "/World/RM75_fixed_gripper"
PHYSICS_ROOT = ROBOT_ROOT + "/Physics"
SAVE_STAGE = True

GRIPPER_MASTER = "EG2_4C2_4C2_Joint1"
GRIPPER_JOINTS = (
    "EG2_4C2_4C2_Joint1",
    "EG2_4C2_4C2_Joint2",
    "EG2_4C2_4C2_Joint3",
    "EG2_4C2_4C2_Joint4",
    "EG2_4C2_4C2_Joint5",
    "EG2_4C2_4C2_Joint6",
)

MASTER_FORCE_RANGE = (-1.0, 1.0)
FOLLOWER_FORCE_RANGE = (-1.0e-9, 1.0e-9)


def set_attr(prim, name, type_name, value):
    attr = prim.GetAttribute(name)
    action = "set"
    if not attr or not attr.IsValid():
        attr = prim.CreateAttribute(name, type_name, custom=False)
        action = "create"
    attr.Set(value)
    return action


def double_array(values):
    return Vt.DoubleArray([float(value) for value in values])


def gain_bias(kp, kd):
    return (
        double_array([kp, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        double_array([0.0, -kp, -kd, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    )


def zero_array():
    return double_array([0.0] * 10)


def get_attr(prim, name):
    attr = prim.GetAttribute(name)
    if not attr or not attr.IsValid():
        return None
    try:
        return attr.Get()
    except Exception:
        return None


def actuator_path(joint):
    return f"{PHYSICS_ROOT}/{joint}_actuator"


stage = omni.usd.get_context().get_stage()
if stage is None:
    raise RuntimeError("No USD stage is open.")

root = stage.GetPrimAtPath(ROBOT_ROOT)
if not root or not root.IsValid():
    raise RuntimeError(f"Robot root missing: {ROBOT_ROOT}")

print("=" * 90)
print("RM75 gripper actuator force-range hotfix")
print("=" * 90)
print(f"Stage root layer: {stage.GetRootLayer().identifier}")
print(f"Robot root      : {ROBOT_ROOT}")

for joint in GRIPPER_JOINTS:
    path = actuator_path(joint)
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        print(f"[BAD] Missing actuator: {path}")
        continue

    old_min = get_attr(prim, "mjc:forceRange:min")
    old_max = get_attr(prim, "mjc:forceRange:max")

    if joint == GRIPPER_MASTER:
        force_min, force_max = MASTER_FORCE_RANGE
        gain, bias = gain_bias(20.0, 2.0)
        mode = "master weak hold"
    else:
        force_min, force_max = FOLLOWER_FORCE_RANGE
        gain, bias = zero_array(), zero_array()
        mode = "follower disabled"

    actions = {
        "mjc:gainType": set_attr(prim, "mjc:gainType", Sdf.ValueTypeNames.Token, "fixed"),
        "mjc:biasType": set_attr(prim, "mjc:biasType", Sdf.ValueTypeNames.Token, "affine"),
        "mjc:gainPrm": set_attr(prim, "mjc:gainPrm", Sdf.ValueTypeNames.DoubleArray, gain),
        "mjc:biasPrm": set_attr(prim, "mjc:biasPrm", Sdf.ValueTypeNames.DoubleArray, bias),
        "mjc:forceRange:min": set_attr(prim, "mjc:forceRange:min", Sdf.ValueTypeNames.Double, force_min),
        "mjc:forceRange:max": set_attr(prim, "mjc:forceRange:max", Sdf.ValueTypeNames.Double, force_max),
    }

    new_min = get_attr(prim, "mjc:forceRange:min")
    new_max = get_attr(prim, "mjc:forceRange:max")
    status = "OK" if float(new_min) < float(new_max) else "BAD"
    print(f"[{status}] {joint}: {mode}")
    print(f"      old forceRange: {old_min} .. {old_max}")
    print(f"      new forceRange: {new_min} .. {new_max}")
    print(f"      actions       : {actions}")

if SAVE_STAGE:
    identifier = stage.GetRootLayer().identifier
    if identifier and not identifier.startswith("anon:"):
        stage_path = Path(identifier)
        if stage_path.exists():
            backup = stage_path.with_name(stage_path.name + ".bak_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
            shutil.copy2(stage_path, backup)
            print(f"[BACKUP] {backup}")
        stage.GetRootLayer().Save()
        print("[SAVED] Stage root layer saved.")
    else:
        print("[WARN] Root layer is anonymous; hotfix applied in memory but cannot save root layer.")

print("[DONE] Stop/reload stage if Newton already failed, then Play again.")
