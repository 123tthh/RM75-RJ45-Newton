# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/open_usd.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/reference_material/reference_conventions.md

"""Validate measured RJ45 frame metadata and axis conventions."""

from __future__ import annotations

import math
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def norm(vector: list[float]) -> float:
    return math.sqrt(dot(vector, vector))


def test_frame_axes_are_finite_normalized_and_aligned() -> None:
    manifest = yaml.safe_load((ROOT / "assets/source_manifest/frame_manifest.yaml").read_text(encoding="utf-8"))
    plug_axis = manifest["plug_tip_axis_local"]
    socket_axis = manifest["socket_insertion_axis_local"]
    world_axis = manifest["canonical_insertion_axis_world"]
    travel_axis = manifest["insertion_travel_axis_world"]
    for vector in (plug_axis, socket_axis, world_axis, travel_axis):
        assert all(math.isfinite(value) for value in vector)
        assert math.isclose(norm(vector), 1.0, abs_tol=1.0e-9)
    assert dot(plug_axis, socket_axis) > 0.999
    assert dot(socket_axis, world_axis) > 0.999
    assert dot(world_axis, travel_axis) < -0.999


def test_attachment_transforms_and_latch_axis_are_valid() -> None:
    manifest = yaml.safe_load((ROOT / "assets/source_manifest/frame_manifest.yaml").read_text(encoding="utf-8"))
    for key in ("plug_mount_T_tool", "cable_root_T_plug"):
        transform = manifest[key]
        assert len(transform) == 7
        assert all(math.isfinite(value) for value in transform)
        assert math.isclose(norm(transform[3:]), 1.0, abs_tol=1.0e-6)
    assert manifest["latch_axis_plug"] == [-1.0, 0.0, 0.0]

