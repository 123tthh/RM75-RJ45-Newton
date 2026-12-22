#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/environment_setup.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/robots_simulation.md
# Scene references:
# /home/gtk/rj45_newton_insertion/logs/scene_structure.md
# /home/gtk/rj45_newton_insertion/logs/stage_asset.md
"""Align socket/Cube XY position relative to the fixed-gripper RM75.

Purpose:
    - Restore /World/Cube active state.
    - Move /World/socket and /World/Cube so their X coordinate aligns with
      /World/RM75_fixed_gripper.
    - Place them at a fixed Y offset from /World/RM75_fixed_gripper.

Default policy:
    - Y_OFFSET_FROM_RM75_M = -0.30
      This puts socket/Cube on the negative-Y side of RM75. The sign is chosen
      because the previous placement was described as Y-reversed.

Run in Isaac Sim Script Editor:

    exec(open("/home/gtk/rj45_newton_insertion/script_editor/align_socket_cube_to_rm75_xy.py").read())

This script edits only:
    - /World/socket transform
    - /World/Cube transform and active state

It does not edit:
    - RM75_fixed_gripper
    - rj45_plug
    - robot joints
    - physics scene
"""

from __future__ import annotations

import math
import shutil
from datetime import datetime
from pathlib import Path

import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom


# ============================================================
# User config
# ============================================================

STAGE_PATH = Path("/home/gtk/rj45_newton_insertion/assets/scenes/5.usd")
REPORT_PATH = Path("/home/gtk/rj45_newton_insertion/logs/socket_cube_rm75_xy_align_report.md")

RM75_PATH = "/World/RM75_fixed_gripper"
SOCKET_PATH = "/World/socket"
CUBE_PATH = "/World/Cube"

# Apply and save by default because this is a scene-fix script.
APPLY = True
SAVE_STAGE = True

# Align socket/Cube X to RM75 X.
ALIGN_X_TO_RM75 = True

# Y offset from RM75. Negative sign is intentional per user report:
# "Y direction is reversed".
Y_OFFSET_FROM_RM75_M = -0.30

# Keep each object's current Z and orientation.
PRESERVE_Z = True
PRESERVE_ORIENTATION = True


# ============================================================
# Matrix helpers
# ============================================================

def matrix_rows(m):
    return [[float(m[i][j]) for j in range(4)] for i in range(4)]


def fmt_matrix(m, precision=10):
    rows = matrix_rows(m)
    return "[\n  " + "\n  ".join(
        "[" + ", ".join(f"{v: .{precision}g}" for v in row) + "]" for row in rows
    ) + "\n]"


def world_matrix(stage, path):
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"Invalid prim path: {path}")
    return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())


def translation(m):
    t = m.ExtractTranslation()
    return Gf.Vec3d(float(t[0]), float(t[1]), float(t[2]))


def translation_tuple(m):
    t = translation(m)
    return float(t[0]), float(t[1]), float(t[2])


def set_translation_only(mat, xyz):
    out = Gf.Matrix4d(mat)
    v = Gf.Vec3d(float(xyz[0]), float(xyz[1]), float(xyz[2]))
    try:
        out.SetTranslateOnly(v)
        return out
    except Exception:
        pass
    rows = matrix_rows(out)
    rows[3][0], rows[3][1], rows[3][2] = float(v[0]), float(v[1]), float(v[2])
    return Gf.Matrix4d(
        rows[0][0], rows[0][1], rows[0][2], rows[0][3],
        rows[1][0], rows[1][1], rows[1][2], rows[1][3],
        rows[2][0], rows[2][1], rows[2][2], rows[2][3],
        rows[3][0], rows[3][1], rows[3][2], rows[3][3],
    )


def local_from_world(stage, prim_path, desired_world):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"Invalid prim path: {prim_path}")
    parent = prim.GetParent()
    if parent and parent.IsValid():
        parent_world = UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    else:
        parent_world = Gf.Matrix4d(1.0)
    return desired_world * parent_world.GetInverse()


def force_single_matrix_xform(prim, local_mat):
    xf = UsdGeom.Xformable(prim)
    for prop_name in list(prim.GetPropertyNames()):
        if prop_name == "xformOpOrder" or prop_name.startswith("xformOp:"):
            try:
                prim.RemoveProperty(prop_name)
            except Exception:
                pass
    attr = prim.CreateAttribute("xformOp:transform", Sdf.ValueTypeNames.Matrix4d, custom=False)
    attr.Set(local_mat)
    order = xf.CreateXformOpOrderAttr()
    order.Set(["xformOp:transform"])


def distance_xy(a, b):
    ta = translation(a)
    tb = translation(b)
    return math.sqrt((float(ta[0] - tb[0]) ** 2) + (float(ta[1] - tb[1]) ** 2))


# ============================================================
# Stage helpers
# ============================================================

def ensure_stage():
    ctx = omni.usd.get_context()
    stage = ctx.get_stage()
    current_id = stage.GetRootLayer().identifier if stage else ""
    if STAGE_PATH.as_posix() not in current_id:
        ctx.open_stage(str(STAGE_PATH))
        stage = ctx.get_stage()
    if stage is None:
        raise RuntimeError("No USD stage is open.")
    return stage


def backup_root_layer(stage):
    root_id = stage.GetRootLayer().realPath or stage.GetRootLayer().identifier
    root_path = Path(root_id)
    if not root_path.exists():
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = root_path.with_name(root_path.name + f".bak_{stamp}")
    shutil.copy2(root_path, backup)
    return backup


def move_prim_xy(stage, prim_path, target_x, target_y):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"Invalid prim path: {prim_path}")
    prim.SetActive(True)

    current_world = world_matrix(stage, prim_path)
    current_t = translation(current_world)
    z = float(current_t[2]) if PRESERVE_Z else 0.0
    desired_world = set_translation_only(current_world, (target_x, target_y, z))
    desired_local = local_from_world(stage, prim_path, desired_world)
    force_single_matrix_xform(prim, desired_local)


def append_pose(lines, title, stage):
    rm75 = world_matrix(stage, RM75_PATH)
    socket = world_matrix(stage, SOCKET_PATH)
    cube = world_matrix(stage, CUBE_PATH)
    rm75_t = translation(rm75)
    socket_t = translation(socket)
    cube_t = translation(cube)
    lines += [
        f"## {title}",
        "",
        f"- RM75 xyz: `{translation_tuple(rm75)}`",
        f"- socket xyz: `{translation_tuple(socket)}`",
        f"- Cube xyz: `{translation_tuple(cube)}`",
        f"- socket Δx from RM75: `{float(socket_t[0] - rm75_t[0]):.9g}` m",
        f"- socket Δy from RM75: `{float(socket_t[1] - rm75_t[1]):.9g}` m",
        f"- Cube Δx from RM75: `{float(cube_t[0] - rm75_t[0]):.9g}` m",
        f"- Cube Δy from RM75: `{float(cube_t[1] - rm75_t[1]):.9g}` m",
        f"- socket/Cube XY distance: `{distance_xy(socket, cube):.9g}` m",
        "",
        "### socket world matrix",
        "",
        "```text",
        fmt_matrix(socket),
        "```",
        "",
        "### Cube world matrix",
        "",
        "```text",
        fmt_matrix(cube),
        "```",
        "",
    ]


def main():
    stage = ensure_stage()
    root_layer = stage.GetRootLayer()

    lines = [
        "# Socket/Cube XY alignment to RM75 report",
        "",
        "## Config",
        "",
        f"- Stage root layer: `{root_layer.identifier}`",
        f"- APPLY: `{APPLY}`",
        f"- SAVE_STAGE: `{SAVE_STAGE}`",
        f"- RM75_PATH: `{RM75_PATH}`",
        f"- SOCKET_PATH: `{SOCKET_PATH}`",
        f"- CUBE_PATH: `{CUBE_PATH}`",
        f"- ALIGN_X_TO_RM75: `{ALIGN_X_TO_RM75}`",
        f"- Y_OFFSET_FROM_RM75_M: `{Y_OFFSET_FROM_RM75_M}`",
        f"- PRESERVE_Z: `{PRESERVE_Z}`",
        "",
    ]

    for path in (RM75_PATH, SOCKET_PATH, CUBE_PATH):
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            raise RuntimeError(f"Missing required prim: {path}")

    cube = stage.GetPrimAtPath(CUBE_PATH)
    cube.SetActive(True)

    append_pose(lines, "Before", stage)

    rm75_world = world_matrix(stage, RM75_PATH)
    rm75_t = translation(rm75_world)
    target_x = float(rm75_t[0]) if ALIGN_X_TO_RM75 else float(translation(world_matrix(stage, SOCKET_PATH))[0])
    target_y = float(rm75_t[1]) + float(Y_OFFSET_FROM_RM75_M)

    backup = None
    if APPLY:
        if SAVE_STAGE:
            backup = backup_root_layer(stage)
        with Usd.EditContext(stage, root_layer):
            move_prim_xy(stage, SOCKET_PATH, target_x, target_y)
            move_prim_xy(stage, CUBE_PATH, target_x, target_y)

    lines += [
        "## Action",
        "",
        f"- Target X: `{target_x}`",
        f"- Target Y: `{target_y}`",
        f"- /World/Cube forced active: `True`",
        f"- Backup: `{backup}`" if backup else "- Backup: `not created`",
        "",
    ]

    append_pose(lines, "After", stage)

    socket_after = world_matrix(stage, SOCKET_PATH)
    cube_after = world_matrix(stage, CUBE_PATH)
    socket_t = translation(socket_after)
    cube_t = translation(cube_after)

    socket_ok = abs(float(socket_t[0]) - target_x) < 1e-9 and abs(float(socket_t[1]) - target_y) < 1e-9
    cube_ok = abs(float(cube_t[0]) - target_x) < 1e-9 and abs(float(cube_t[1]) - target_y) < 1e-9
    active_ok = bool(stage.GetPrimAtPath(CUBE_PATH).IsActive())
    result = "PASS" if socket_ok and cube_ok and active_ok else "FAIL"

    lines += [
        "## Verification",
        "",
        f"- socket target reached: `{socket_ok}`",
        f"- Cube target reached: `{cube_ok}`",
        f"- Cube active: `{active_ok}`",
        f"- Result: `{result}`",
        "",
    ]

    if APPLY and SAVE_STAGE:
        root_layer.Save()
        lines.append("- Stage saved.")
    elif APPLY:
        lines.append("- Stage modified in memory only. Set `SAVE_STAGE=True` and rerun to persist.")
    else:
        lines.append("- Dry-run only. Set `APPLY=True` to apply.")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[REPORT] {REPORT_PATH}")
    print(f"[VERIFY] {result} socket_ok={socket_ok} cube_ok={cube_ok} cube_active={active_ok}")
    print(f"[DONE] socket/Cube target xy=({target_x:.6g}, {target_y:.6g})")


main()
