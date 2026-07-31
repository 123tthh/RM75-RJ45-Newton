# Project Structure

Updated: 2026-07-21

This file is the authoritative map for active code and assets. Historical task
documents describe experiments at a point in time and do not override it.

## Active code

- `source/rj45_newton/tasks/rj45_insert/`: Direct RL task implementation.
- `source/rj45_newton/robots/rm75_6f.py`: active robot configuration.
- `source/rj45_newton/controllers/`: controller and wrench implementation.
- `source/rj45_newton/utils/`: shared math and USD utilities.
- `configs/`: training, evaluation and environment presets.
- `tests/`: non-GUI regression tests.
- `scripts/`: executable training and diagnostic entry points; see
  `scripts/README.md`.
- `script_editor/`: read-only diagnostics for an already-open Isaac Sim stage;
  all stage-mutating repair scripts are archived. See `script_editor/README.md`.
- `docs/INDEX.md`: current entry points and chronological engineering record.

There must be no second environment implementation under `scripts/`.

## Active asset dependency chain

```text
assets/scenes/5.usd
  -> assets/scenes/EastRural_Table_local.usda
  -> assets/scenes/RM75_fixed_gripper.usd
     -> assets/RM75_FIXED_GRIPPER/RM75_fixed_gripper.usd
        -> assets/RM75_FIXED_GRIPPER/EG2_4C2_rigid_RM75_6F_EG2_4C2_rj45_plug_rj45_plug_3/payloads/*
  -> assets/socket/rj51_socket_usda/rj51_socket/rj51_socket.usda
     -> assets/socket/rj51_socket_usda/rj51_socket/configuration/*
```

The robot is RM75 7-DOF with a fixed EG2-4C2 gripper and fixed RJ45 plug. A
robot asset without the plug is invalid for this project.

## Archive boundary

`assets/archive/` contains all superseded asset imports and converter output.
Runtime code must never reference this directory. Old files are retained rather
than deleted because some are source evidence for prior debugging and Git can
track their provenance.

`scripts/archive/` contains obsolete concepts, Phase-0 tools and completed
diagnostic investigations. `script_editor/archive/` contains historical scene
repair scripts. Both archives are excluded from current runtime interfaces.

## Generated data

- `logs/`: curated reports plus ignored generated test/training evidence; see
  `logs/README.md`.
- `__pycache__/`, `.pytest_cache/`: disposable caches; ignored and periodically
  removed.

## Current runtime

- Isaac Sim 6.0.1
- Isaac Lab 7.1.0
- Newton/MJWarp on CUDA
- ROS 2 Humble
- Python environment: `/home/gtk/miniconda3/envs/newton312`

Before changing Isaac Sim or ROS 2 code, query `isaac_ros2_docs` and prefer the
matching local documentation under `/home/gtk/ai_docs/`.
