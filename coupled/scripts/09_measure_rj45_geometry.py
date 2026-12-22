#!/usr/bin/env python3
# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/open_usd.md
# /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl/assets/vendor/newton_rj45/example_contacts_rj45_plug.py
# /home/gtk/rj45_newton_insertion/docs/RL_11MM_REWARD_PPO_AC_PARAMS_2026-07-24.md
"""Measure the official Newton RJ45 depth convention from vendored assets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
import yaml


ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "assets/runtime/rj45"


def main() -> None:
    metadata = yaml.safe_load((ASSET_DIR / "metadata.yaml").read_text(encoding="utf-8"))
    socket = trimesh.load(ASSET_DIR / "socket.obj", force="mesh", process=True)
    plug = trimesh.load(ASSET_DIR / "plug.obj", force="mesh", process=True)

    socket_mouth_y = float(socket.bounds[0, 1])
    socket_position = np.asarray(
        metadata["canonical_transforms_xyzw"]["/World/Socket"][:3],
        dtype=np.float64,
    )
    plug_position = np.asarray(
        metadata["canonical_transforms_xyzw"]["/World/Plug"][:3],
        dtype=np.float64,
    )
    canonical_target_depth = float(
        plug_position[1] - (socket_position[1] + socket_mouth_y)
    )

    ray_origin = np.asarray([[0.0, socket_mouth_y - 0.01, 0.0]], dtype=np.float64)
    ray_direction = np.asarray([[0.0, 1.0, 0.0]], dtype=np.float64)
    locations, _, _ = socket.ray.intersects_location(
        ray_origins=ray_origin,
        ray_directions=ray_direction,
        multiple_hits=True,
    )
    interior_hits = locations[locations[:, 1] > socket_mouth_y + 1.0e-6, 1]
    if not len(interior_hits):
        raise RuntimeError("No socket centerline backstop intersection found")
    backstop_y = float(np.min(interior_hits))
    plug_front_extension = float(plug.bounds[1, 1])
    backstop_reference_depth = backstop_y - socket_mouth_y - plug_front_extension

    report = {
        "axis_convention": metadata["axis_convention"],
        "socket_mouth_local_y_m": socket_mouth_y,
        "canonical_socket_position_m": socket_position.tolist(),
        "canonical_plug_position_m": plug_position.tolist(),
        "canonical_mated_target_depth_m": canonical_target_depth,
        "socket_centerline_backstop_local_y_m": backstop_y,
        "plug_front_extension_local_y_m": plug_front_extension,
        "backstop_reference_depth_m": backstop_reference_depth,
        "through_bottom_depth_m": backstop_reference_depth + 0.002,
        "socket_bounds_m": socket.bounds.tolist(),
        "plug_bounds_m": plug.bounds.tolist(),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
