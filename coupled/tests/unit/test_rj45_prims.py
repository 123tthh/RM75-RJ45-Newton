# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/open_usd.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_setup/asset_structure.md

"""Verify the vendored and runtime Newton RJ45 USD content."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

from rm75_rj45_coupled.assets.rj45_geometry import (
    build_clear_drop_cable_centerline,
    reanchor_cable_to_plug_tail,
)
from rm75_rj45_coupled.tasks.rj45_insert.scene_assets import author_static_obj

ROOT = Path(__file__).resolve().parents[2]
VENDOR_USD = ROOT / "assets/vendor/newton_rj45/rj45_plug.usd"
RUNTIME_USD = ROOT / "assets/runtime/rj45/rj45_plug.usd"
REQUIRED = ("/World/Socket", "/World/Plug", "/World/Latch", "/World/CableCurve")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_runtime_usd_is_exact_vendored_asset() -> None:
    assert sha256_file(RUNTIME_USD) == sha256_file(VENDOR_USD)


def test_required_prims_and_curve_exist() -> None:
    stage = Usd.Stage.Open(str(RUNTIME_USD))
    assert stage is not None
    for path in REQUIRED:
        assert stage.GetPrimAtPath(path).IsValid()
    curve = UsdGeom.BasisCurves(stage.GetPrimAtPath("/World/CableCurve"))
    assert len(curve.GetPointsAttr().Get()) >= 3


def test_exported_meshes_and_curve_are_nonempty() -> None:
    for name in ("socket.obj", "plug.obj", "latch.obj"):
        assert (ROOT / "assets/runtime/rj45" / name).stat().st_size > 0
    curve = json.loads((ROOT / "assets/runtime/rj45/cable_curve.json").read_text(encoding="utf-8"))
    assert curve["point_count"] == len(curve["points_world_m"])
    assert curve["point_count"] >= 3


def test_runtime_cable_is_reanchored_to_plug_tail_without_rescaling() -> None:
    plug_vertices = np.asarray(
        [
            [float(value) for value in line.split()[1:4]]
            for line in (ROOT / "assets/runtime/rj45/plug.obj").read_text(encoding="utf-8").splitlines()
            if line.startswith("v ")
        ],
        dtype=np.float64,
    )
    curve = json.loads((ROOT / "assets/runtime/rj45/cable_curve.json").read_text(encoding="utf-8"))
    original = np.asarray(curve["points_world_m"], dtype=np.float64)
    corrected, translation = reanchor_cable_to_plug_tail(original, plug_vertices)
    assert np.isclose(corrected[0, 1], np.min(plug_vertices[:, 1]))
    assert translation[1] < -0.020
    assert np.allclose(np.linalg.norm(np.diff(corrected, axis=0), axis=1), np.linalg.norm(np.diff(original, axis=0), axis=1))


def test_runtime_cable_has_tail_exit_and_solver_owned_clear_drop() -> None:
    plug_vertices = np.asarray(
        [
            [float(value) for value in line.split()[1:4]]
            for line in (ROOT / "assets/runtime/rj45/plug.obj").read_text(encoding="utf-8").splitlines()
            if line.startswith("v ")
        ],
        dtype=np.float64,
    )
    curve = json.loads((ROOT / "assets/runtime/rj45/cable_curve.json").read_text(encoding="utf-8"))
    original = np.asarray(curve["points_world_m"], dtype=np.float64)
    anchored, _ = reanchor_cable_to_plug_tail(original, plug_vertices)
    clear_drop = build_clear_drop_cable_centerline(anchored)

    assert np.allclose(clear_drop[0], anchored[0])
    assert np.allclose(
        np.linalg.norm(np.diff(clear_drop, axis=0), axis=1),
        np.linalg.norm(np.diff(original, axis=0), axis=1),
    )
    root_tangent = clear_drop[1] - clear_drop[0]
    tail_tangent = clear_drop[-1] - clear_drop[-2]
    # It leaves toward the known-clear world -Y / downward corridor; VBD then
    # owns sag and contact instead of starting from a prescribed U-turn.
    assert root_tangent[1] < 0.0
    assert root_tangent[2] < 0.0
    assert tail_tangent[1] < 0.0
    assert tail_tangent[2] < 0.0


def test_socket_authoring_supports_mesh_local_anisotropic_scale() -> None:
    """The socket-only clearance edit must not be confused with uniform C-line scale."""
    stage = Usd.Stage.CreateInMemory()
    socket_obj = ROOT / "assets/runtime/rj45/socket.obj"
    author_static_obj(
        stage=stage,
        prim_path="/World/Socket",
        obj_path=socket_obj,
        translation=(0.0, 0.0, 0.0),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        color=(0.0, 1.0, 0.0),
        local_scale=(1.1, 1.0, 1.1),
    )
    socket = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Socket"))
    scale_ops = [op for op in socket.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeScale]
    assert len(scale_ops) == 1
    assert np.allclose(tuple(scale_ops[0].Get()), (1.1, 1.0, 1.1))

    with np.testing.assert_raises(ValueError):
        author_static_obj(
            stage=stage,
            prim_path="/World/InvalidSocket",
            obj_path=socket_obj,
            translation=(0.0, 0.0, 0.0),
            quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
            color=(0.0, 1.0, 0.0),
            uniform_scale=1.1,
            local_scale=(1.1, 1.0, 1.1),
        )
