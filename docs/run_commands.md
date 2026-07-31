# Canonical Commands

These commands use the active assets listed in `docs/PROJECT_STRUCTURE.md`.
Commands from historical task reports may reference archived assets and must not
be copied into the current workflow.

## Enter the runtime

Do not install packages after entering the runtime.

```bash
cd /home/gtk/tianji_netwon_ws/external/IsaacLab
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
cd /home/gtk/rj45_newton_insertion
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}
```

## Static tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=source \
  /home/gtk/miniconda3/envs/newton312/bin/python -c \
  "import sys; sys.path.insert(0, '/home/gtk/miniconda3/envs/env_isaaclab/lib/python3.11/site-packages'); import pytest; raise SystemExit(pytest.main(['-q']))"
```

The Newton Python environment supplies torch/runtime packages; the separate
`env_isaaclab` site-packages path supplies the pure-Python pytest package. This
combination was verified with 21 passing tests on 2026-07-21 and does not install
or modify either environment.

## GUI smoke

All Isaac experiments for the current debugging session must be visible in the
GUI.

```bash
/home/gtk/miniconda3/envs/newton312/bin/python scripts/04_smoke_test_env.py \
  --device cuda:0 --num_envs 4 --steps 1000 --gui --step_delay 0.01 --keep_open
```

Acceptance requires visible robot motion, finite observations, valid socket and
robot collisions, and no Newton contact-capacity failure.

## GUI staged contact

```bash
/home/gtk/miniconda3/envs/newton312/bin/python scripts/19_staged_contact_probe.py \
  --device cuda:0 --mode privileged_action --gui --step_delay 0.02 --keep_open
```

This probe must use simulation plug/socket poses, produce visible approach and
insertion motion, and measure non-zero contact force before TA.5 can pass.

## GUI reward sanity

```bash
/home/gtk/miniconda3/envs/newton312/bin/python scripts/10_reward_sanity_probe.py \
  --device cuda:0 --gui
```

## Current strict-boundary training

The fourth run starts from scratch because third-run checkpoints were trained
against the superseded loose success/reward boundary:

```bash
/home/gtk/miniconda3/envs/newton312/bin/python scripts/11_train_rsl_rl.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --num_envs 64 \
  --max_iterations 3000 \
  --headless \
  --seed 42 \
  --experiment_name phase_a_fourth_run_honest_gate \
  --run_name strict_xy_seed42_3000 \
  --logger tensorboard \
  --device cuda:0
```

The environment selects Newton in `Rj45InsertEnvCfg`. Do not resume old
`model_2500.pt` or `model_2999.pt` into this run.

## Deterministic checkpoint evaluation

```bash
/home/gtk/miniconda3/envs/newton312/bin/python scripts/06_eval_policy.py \
  --device cuda:0 --num_envs 20 --episodes 20 --seed 42 --max_steps 20000 \
  --checkpoints /absolute/path/to/model_<iteration>.pt \
  --output_dir logs/deterministic_eval
```

The evaluator creates and closes one Isaac environment per checkpoint. Do not
reintroduce shared wrapped-environment lifetime across checkpoints.

## Asset maintenance

```bash
/home/gtk/miniconda3/envs/newton312/bin/python scripts/asset/32_fit_rj51_socket_to_keyed_opening.py
```

The fixed-plug robot re-import tool is `scripts/asset/32_reimport_rm75_urdf.py`.
It targets the active `_3` structured payload and requires the backup under
`assets/archive/rm75_import_history/_backup_pre_mjcf/`.

## Standalone Newton camera scene

The flattened single-environment snapshot is independent of the production
scene layers and opens directly in Isaac Sim 6.0.1 Newton:

```bash
/home/gtk/isaacsim-6.0.1/isaac-sim.newton.sh \
  /home/gtk/rj45_newton_insertion/exports/isaac_sim_camera_scene/rj45_training_scene_newton.usd
```

Search the Stage for `CameraMount`. It is parented directly below the physical
`link_7` body. Add a Camera as its child and tune only the camera's local pose.

Regenerate the snapshot without modifying production assets:

```bash
/home/gtk/miniconda3/envs/newton312/bin/python \
  scripts/asset/42_export_newton_camera_scene.py --device cuda:0 --headless
```
