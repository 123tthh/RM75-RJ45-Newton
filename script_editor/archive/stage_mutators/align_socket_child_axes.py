#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/environment_setup.md
# Scene references:
# /home/gtk/rj45_newton_insertion/logs/scene_structure.md
# /home/gtk/rj45_newton_insertion/logs/stage_asset.md
"""Force-align /World/socket and /World/socket/Socket coordinate frames.

Run in Isaac Sim Script Editor:

    exec(open("/home/gtk/rj45_newton_insertion/script_editor/align_socket_child_axes.py").read())

Why this version is stricter than the previous one:
    - It writes explicit xformOp:transform matrix opinions.
    - It authors into the stage root layer.
    - It verifies position and axis error after the write.
    - Default mode keeps the visible socket mesh in place and moves the parent
      /World/socket frame onto it.

This script edits only:
    - /World/socket
    - /World/socket/Socket

It does not edit:
    - RM75 robot
    - RJ45 plug
    - collision APIs
    - materials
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
PARENT_SOCKET = "/World/socket"
CHILD_SOCKET_MESH = "/World/socket/Socket"
REPORT_PATH = Path("/home/gtk/rj45_newton_insertion/logs/socket_child_axis_align_report.md")

# Apply in memory by default so Script Editor run has an immediate visible effect.
# Set SAVE_STAGE=True only after checking the report.
APPLY = True
SAVE_STAGE = True

# Recommended:
#   parent_to_child
#       Keep current visible mesh world pose.
#       Move /World/socket frame onto /World/socket/Socket frame.
#       Set /World/socket/Socket local transform to identity.
#
# Alternative:
#   child_to_parent
#       Keep /World/socket frame fixed.
#       Move /World/socket/Socket onto /World/socket.
#       Set /World/socket/Socket local transform to identity.
ALIGN_DIRECTION = "parent_to_child"

# Strict threshold for verification.
POSITION_TOL_M = 1e-9
ANGLE_TOL_DEG = 1e-6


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


def local_matrix(stage, path):
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"Invalid prim path: {path}")
    return UsdGeom.Xformable(prim).GetLocalTransformation()


def translation(m):
    t = m.ExtractTranslation()
    return Gf.Vec3d(float(t[0]), float(t[1]), float(t[2]))


def translation_tuple(m):
    t = translation(m)
    return float(t[0]), float(t[1]), float(t[2])


def col_axis(m, i):
    v = Gf.Vec3d(float(m[0][i]), float(m[1][i]), float(m[2][i]))
    if v.GetLength() > 1e-12:
        v.Normalize()
    return v


def axis_error_rows(a_world, b_world):
    rows = []
    max_angle = 0.0
    for i, name in enumerate(("X", "Y", "Z")):
        a = col_axis(a_world, i)
        b = col_axis(b_world, i)
        dot = max(-1.0, min(1.0, float(Gf.Dot(a, b))))
        angle = math.degrees(math.acos(dot))
        max_angle = max(max_angle, angle)
        rows.append((name, dot, angle))
    return rows, max_angle


def position_error(a_world, b_world):
    d = translation(a_world) - translation(b_world)
    return float(d.GetLength())


def local_from_world(stage, prim_path, desired_world):
    prim = stage.GetPrimAtPath(prim_path)
    parent = prim.GetParent()
    if parent and parent.IsValid():
        parent_world = UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    else:
        parent_world = Gf.Matrix4d(1.0)
    # Gf matrices in USD examples in this project have been used as:
    # local = world * parent_world^-1
    return desired_world * parent_world.GetInverse()


def force_single_matrix_xform(prim, local_mat):
    """Author one explicit xformOp:transform and xformOpOrder on the prim.

    This is intentionally stronger than ClearXformOpOrder()+AddTransformOp()
    because it overwrites any weaker composed xform op order with a single
    matrix op in the current edit target.
    """

    xf = UsdGeom.Xformable(prim)

    # Remove authored xform properties in current edit target when possible.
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


def write_table_axis(lines, a_world, b_world):
    rows, _max_angle = axis_error_rows(a_world, b_world)
    lines += [
        "| Axis | dot | angle deg |",
        "| --- | ---: | ---: |",
    ]
    for name, dot, angle in rows:
        lines.append(f"| {name} | {dot:.12f} | {angle:.9f} |")


def append_pose_block(lines, title, parent_world, child_world, parent_local, child_local):
    lines += [
        f"## {title}",
        "",
        f"- Parent world xyz: `{translation_tuple(parent_world)}`",
        f"- Child world xyz: `{translation_tuple(child_world)}`",
        f"- Position error parent-child: `{position_error(parent_world, child_world):.12g}` m",
        "",
        "### Axis difference",
        "",
    ]
    write_table_axis(lines, parent_world, child_world)
    lines += [
        "",
        "### Parent world matrix",
        "",
        "```text",
        fmt_matrix(parent_world),
        "```",
        "",
        "### Child world matrix",
        "",
        "```text",
        fmt_matrix(child_world),
        "```",
        "",
        "### Parent local matrix",
        "",
        "```text",
        fmt_matrix(parent_local),
        "```",
        "",
        "### Child local matrix",
        "",
        "```text",
        fmt_matrix(child_local),
        "```",
        "",
    ]


def align(stage):
    parent = stage.GetPrimAtPath(PARENT_SOCKET)
    child = stage.GetPrimAtPath(CHILD_SOCKET_MESH)
    if not parent or not parent.IsValid():
        raise RuntimeError(f"Missing parent prim: {PARENT_SOCKET}")
    if not child or not child.IsValid():
        raise RuntimeError(f"Missing child prim: {CHILD_SOCKET_MESH}")

    parent_world_before = world_matrix(stage, PARENT_SOCKET)
    child_world_before = world_matrix(stage, CHILD_SOCKET_MESH)

    if ALIGN_DIRECTION == "parent_to_child":
        # Keep the visible mesh pose. Move the parent frame to the mesh frame,
        # then make the child local transform identity.
        parent_local_new = local_from_world(stage, PARENT_SOCKET, child_world_before)
        child_local_new = Gf.Matrix4d(1.0)
        force_single_matrix_xform(parent, parent_local_new)
        force_single_matrix_xform(child, child_local_new)
        return "Moved parent /World/socket frame onto current child mesh frame; child local set to identity."

    if ALIGN_DIRECTION == "child_to_parent":
        # Keep parent frame. Move child mesh/frame to parent frame.
        force_single_matrix_xform(child, Gf.Matrix4d(1.0))
        return "Moved child mesh frame onto parent /World/socket frame; child local set to identity."

    raise RuntimeError(f"Unsupported ALIGN_DIRECTION: {ALIGN_DIRECTION!r}")


def main():
    lines = ["# Force socket frame alignment report", ""]

    stage = ensure_stage()
    root_layer = stage.GetRootLayer()

    parent = stage.GetPrimAtPath(PARENT_SOCKET)
    child = stage.GetPrimAtPath(CHILD_SOCKET_MESH)
    if not parent or not parent.IsValid():
        raise RuntimeError(f"Missing parent prim: {PARENT_SOCKET}")
    if not child or not child.IsValid():
        raise RuntimeError(f"Missing child prim: {CHILD_SOCKET_MESH}")

    before_parent_world = world_matrix(stage, PARENT_SOCKET)
    before_child_world = world_matrix(stage, CHILD_SOCKET_MESH)
    before_parent_local = local_matrix(stage, PARENT_SOCKET)
    before_child_local = local_matrix(stage, CHILD_SOCKET_MESH)

    lines += [
        "## Config",
        "",
        f"- Stage root layer: `{root_layer.identifier}`",
        f"- Parent frame: `{PARENT_SOCKET}`",
        f"- Child mesh/frame: `{CHILD_SOCKET_MESH}`",
        f"- APPLY: `{APPLY}`",
        f"- SAVE_STAGE: `{SAVE_STAGE}`",
        f"- ALIGN_DIRECTION: `{ALIGN_DIRECTION}`",
        "",
        "## Meaning of ALIGN_DIRECTION",
        "",
        "- `parent_to_child`: keep visible socket mesh in place; move `/World/socket` frame onto `/World/socket/Socket`.",
        "- `child_to_parent`: keep `/World/socket` fixed; move `/World/socket/Socket` mesh/frame onto it.",
        "",
    ]
    append_pose_block(lines, "Before", before_parent_world, before_child_world, before_parent_local, before_child_local)

    backup = None
    action = "Dry-run only. No USD edits."
    if APPLY:
        if SAVE_STAGE:
            backup = backup_root_layer(stage)
        with Usd.EditContext(stage, root_layer):
            action = align(stage)

    after_parent_world = world_matrix(stage, PARENT_SOCKET)
    after_child_world = world_matrix(stage, CHILD_SOCKET_MESH)
    after_parent_local = local_matrix(stage, PARENT_SOCKET)
    after_child_local = local_matrix(stage, CHILD_SOCKET_MESH)

    lines += [
        "## Action",
        "",
        f"- {action}",
        f"- Backup: `{backup}`" if backup else "- Backup: `not created`",
        "",
    ]
    append_pose_block(lines, "After", after_parent_world, after_child_world, after_parent_local, after_child_local)

    _rows, max_angle = axis_error_rows(after_parent_world, after_child_world)
    pos_err = position_error(after_parent_world, after_child_world)
    ok = pos_err <= POSITION_TOL_M and max_angle <= ANGLE_TOL_DEG

    lines += [
        "## Verification",
        "",
        f"- Position tolerance: `{POSITION_TOL_M}` m",
        f"- Angle tolerance: `{ANGLE_TOL_DEG}` deg",
        f"- Final position error: `{pos_err:.12g}` m",
        f"- Final max axis angle error: `{max_angle:.12g}` deg",
        f"- Result: `{'PASS' if ok else 'FAIL'}`",
        "",
    ]

    if APPLY and SAVE_STAGE:
        root_layer.Save()
        lines.append("- Stage saved.")
    elif APPLY:
        lines.append("- Stage modified in memory only. Set `SAVE_STAGE=True` and rerun to persist.")
    else:
        lines.append("- Dry-run complete. Set `APPLY=True` to align.")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[REPORT] {REPORT_PATH}")
    print(f"[DONE] APPLY={APPLY} SAVE_STAGE={SAVE_STAGE} ALIGN_DIRECTION={ALIGN_DIRECTION}")
    print(f"[VERIFY] pos_err={pos_err:.12g} m, max_axis_angle={max_angle:.12g} deg, result={'PASS' if ok else 'FAIL'}")


main()
