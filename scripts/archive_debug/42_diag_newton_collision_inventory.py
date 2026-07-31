#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/physics_static_collision.md
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/physics/newton_manager.py
# /home/gtk/miniconda3/envs/newton312/lib/python3.12/site-packages/newton/_src/solvers/mujoco/solver_mujoco.py
"""Audit whether plug and socket collision shapes reached the finalized Newton/MJWarp model."""

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--num-envs", type=int, default=1, help="Number of cloned environments to audit.")
parser.add_argument("--output", type=Path, default=Path("logs/newton_collision_inventory.json"))
parser.add_argument("--gui", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

if args.gui:
    os.environ["HEADLESS"] = "0"
    os.environ["LIVESTREAM"] = "0"
    args.visualizer = ["kit"]
    args.visualizer_explicit = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import newton  # noqa: E402
import numpy as np  # noqa: E402

import rj45_newton.tasks.rj45_insert  # noqa: E402,F401
from isaaclab_newton.physics.newton_manager import NewtonManager  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def main() -> None:
    if args.num_envs < 1:
        raise ValueError("--num-envs must be at least one.")
    env_cfg = parse_env_cfg(args.task, device=args.device or "cuda:0", num_envs=args.num_envs)
    env = gym.make(args.task, cfg=env_cfg)
    try:
        env.reset(seed=42)
        model = NewtonManager.get_model()
        solver = NewtonManager._solver
        if model is None or solver is None:
            raise RuntimeError("Newton model or solver is unavailable after reset.")

        labels = list(model.shape_label)
        body_labels = list(model.body_label)
        shape_body = model.shape_body.numpy()
        shape_type = model.shape_type.numpy()
        shape_flags = model.shape_flags.numpy()
        shape_group = model.shape_collision_group.numpy()
        shape_world = model.shape_world.numpy()
        shape_scale = model.shape_scale.numpy()
        shape_margin = model.shape_margin.numpy()
        shape_gap = model.shape_gap.numpy()
        inverse_shape_map = solver.newton_shape_to_mjc_geom
        geom_to_shape = solver.mjc_geom_to_newton_shape.numpy()
        geom_contype = solver.mjw_model.geom_contype.numpy()
        geom_conaffinity = solver.mjw_model.geom_conaffinity.numpy()
        geom_margin = solver.mjw_model.geom_margin.numpy()
        geom_gap = solver.mjw_model.geom_gap.numpy()
        collide_bit = int(newton.ShapeFlags.COLLIDE_SHAPES)

        selected = []
        selected_indices = []
        for index, label in enumerate(labels):
            lowered = label.lower()
            if not any(token in lowered for token in ("socket", "insert_collider", "cube", "tabletop")):
                continue
            selected_indices.append(index)
            body_index = int(shape_body[index])
            if inverse_shape_map is None:
                mapped_geoms = np.argwhere(geom_to_shape == index).tolist()
            else:
                mapped_geom = int(inverse_shape_map.numpy()[index])
                mapped_geoms = [] if mapped_geom < 0 else [[int(shape_world[index]), mapped_geom]]
            geom_collision_masks = [
                {
                    "world": int(world),
                    "geom": int(geom),
                    "contype": int(geom_contype[geom] if geom_contype.ndim == 1 else geom_contype[world, geom]),
                    "conaffinity": int(
                        geom_conaffinity[geom]
                        if geom_conaffinity.ndim == 1
                        else geom_conaffinity[world, geom]
                    ),
                    "margin_m": float(geom_margin[geom] if geom_margin.ndim == 1 else geom_margin[world, geom]),
                    "gap_m": float(geom_gap[geom] if geom_gap.ndim == 1 else geom_gap[world, geom]),
                }
                for world, geom in mapped_geoms
            ]
            selected.append(
                {
                    "shape_index": index,
                    "label": label,
                    "body_index": body_index,
                    "body_label": None if body_index < 0 else body_labels[body_index],
                    "shape_type": int(shape_type[index]),
                    "shape_flags": int(shape_flags[index]),
                    "collide_shapes": bool(int(shape_flags[index]) & collide_bit),
                    "collision_group": int(shape_group[index]),
                    "world": int(shape_world[index]),
                    "scale": [float(value) for value in shape_scale[index]],
                    "margin_m": float(shape_margin[index]),
                    "gap_m": float(shape_gap[index]),
                    "mjc_geoms": geom_collision_masks,
                }
            )

        socket_indices = [
            row["shape_index"]
            for row in selected
            if "socket" in row["label"].lower() and row["collide_shapes"]
        ]
        plug_indices = [
            row["shape_index"]
            for row in selected
            if "insert_collider" in row["label"].lower() and row["collide_shapes"]
        ]
        excluded_pairs = {tuple(sorted((int(a), int(b)))) for a, b in model.shape_collision_filter_pairs}
        plug_socket_pairs = [
            {
                "plug_shape": plug_index,
                "socket_shape": socket_index,
                "excluded": tuple(sorted((plug_index, socket_index))) in excluded_pairs,
            }
            for plug_index in plug_indices
            for socket_index in socket_indices
        ]
        relevant_rows = [row for row in selected if row["shape_index"] in socket_indices + plug_indices]

        # `shape_world` is the finalized Newton/MJWarp world identity.  Audit it
        # per clone, rather than treating a healthy source env as evidence that
        # replicas also received the same collision shapes and masks.
        per_env = []
        for env_id in range(args.num_envs):
            env_rows = [row for row in relevant_rows if row["world"] == env_id]
            env_socket_indices = [row["shape_index"] for row in env_rows if "socket" in row["label"].lower()]
            env_plug_indices = [row["shape_index"] for row in env_rows if "insert_collider" in row["label"].lower()]
            env_pairs = [
                row
                for row in plug_socket_pairs
                if row["plug_shape"] in env_plug_indices and row["socket_shape"] in env_socket_indices
            ]
            shapes_active = bool(env_rows) and len(env_socket_indices) == 5 and len(env_plug_indices) == 1 and all(
                row["collide_shapes"]
                and row["collision_group"] != 0
                and bool(row["mjc_geoms"])
                and all(geom["contype"] != 0 and geom["conaffinity"] != 0 for geom in row["mjc_geoms"])
                for row in env_rows
            )
            pairs_active = len(env_pairs) == 5 and not any(row["excluded"] for row in env_pairs)
            per_env.append(
                {
                    "env_id": env_id,
                    "shape_world_matches_env": all(row["world"] == env_id for row in env_rows),
                    "socket_shape_indices": env_socket_indices,
                    "plug_shape_indices": env_plug_indices,
                    "plug_socket_pairs": env_pairs,
                    "collision_shapes_compiled": shapes_active,
                    "plug_socket_pair_enabled": pairs_active,
                }
            )

        compiled_ok = all(row["collision_shapes_compiled"] for row in per_env)
        pair_ok = all(row["plug_socket_pair_enabled"] for row in per_env)
        result = {
            "requested_num_envs": args.num_envs,
            "shape_count": int(model.shape_count),
            "collide_shapes_bit": collide_bit,
            "use_mujoco_contacts": bool(solver._use_mujoco_contacts),
            "selected_shapes": selected,
            "socket_shape_indices": socket_indices,
            "plug_shape_indices": plug_indices,
            "plug_socket_pairs": plug_socket_pairs,
            "per_env": per_env,
            "collision_shapes_compiled": compiled_ok,
            "plug_socket_pair_enabled": pair_ok,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        print(f"[INFO] wrote {args.output}")
        if not compiled_ok or not pair_ok:
            raise RuntimeError("Plug/socket collision shapes are not active in the finalized Newton/MJWarp model.")
    except Exception:
        traceback.print_exc()
        raise
    finally:
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
