# RM75 Pose Alignment Guide

This guide covers the specific pose mismatch seen in the RJ45 Newton training
env: the robot USD is imported correctly, but the spawned `Robot` lies on the
table because the robot asset frame does not match the orientation you want in
the training stage.

References:

- `/home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md`
- `/home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/intro_to_usd.md`

## Files that matter

- Scene USD:
  `/home/gtk/rj45_newton_insertion/assets/scenes/2.usd`
- Robot USD:
  `/home/gtk/rj45_newton_insertion/assets/RM75_FIXED_GRIPPER/RM75_FIXED_GRIPPER.usd`
- Env config:
  `/home/gtk/rj45_newton_insertion/source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py`
- Pose-sync logic:
  `/home/gtk/rj45_newton_insertion/source/rj45_newton/tasks/rj45_insert/rj45_insert_env.py`
- Fallback robot root pose:
  `/home/gtk/rj45_newton_insertion/source/rj45_newton/robots/rm75_6f.py`

## Current rule

The training env now computes robot root pose as:

1. Read `/World/RM75` authored transform from `2.usd`.
2. Use the scene robot `X/Y` position only.
3. Use an explicit training-world orientation:
   `robot_world_rotation_deg = (180.0, 90.0, 0.0)`
4. Compute the rotated robot asset bottom.
5. Snap that bottom to `/World/Cube` bottom Z.

This preserves the scene X/Y position while making orientation debugging
explicit and repeatable.

## Fast diagnosis

Run the offline report first. This does not launch Isaac Sim.

```bash
cd /home/gtk/rj45_newton_insertion
/home/gtk/miniconda3/envs/newton312/bin/python scripts/08_pose_alignment_report.py
```

To try a different world rotation without editing code:

```bash
cd /home/gtk/rj45_newton_insertion
/home/gtk/miniconda3/envs/newton312/bin/python scripts/08_pose_alignment_report.py \
  --corr-x 180 \
  --corr-y -90 \
  --corr-z 0
```

The script prints:

- scene robot translation
- scene robot quaternion
- requested world Euler XYZ degrees
- final quaternion
- final Euler XYZ degrees
- suggested root `pos` and `rot`

## How to change the correction

Edit this line in:
`source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py`

```python
robot_world_rotation_deg: tuple[float, float, float] = (180.0, 90.0, 0.0)
```

Use XYZ degrees in this order:

- first value: rotation around `X`
- second value: rotation around `Y`
- third value: rotation around `Z`

For the common failure modes:

- Robot lies flat but points the wrong way:
  try changing `Y` between `90` and `-90`
- Robot is upside down relative to the table:
  flip `X` between `0` and `180`
- Tool direction is mirrored in-plane:
  try `Z += 180`

Examples:

```python
(180.0, 90.0, 0.0)
(180.0, -90.0, 0.0)
(0.0, 90.0, 0.0)
(180.0, 90.0, 180.0)
```

## Validation workflow

1. Offline pose report:

```bash
cd /home/gtk/rj45_newton_insertion
/home/gtk/miniconda3/envs/newton312/bin/python scripts/08_pose_alignment_report.py
```

2. Lightweight code validation:

```bash
cd /home/gtk/rj45_newton_insertion
python3 -m compileall -q source scripts/04_smoke_test_env.py tests
env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=source python3 -m pytest -q
```

3. Newton smoke with GUI:

```bash
cd /home/gtk/tianji_netwon_ws/external/IsaacLab
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
cd /home/gtk/rj45_newton_insertion
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}
/home/gtk/miniconda3/envs/newton312/bin/python scripts/04_smoke_test_env.py \
  --gui --keep_open --step_delay 0.02 \
  --device cuda:0 --num_envs 4 --steps 1000
```

## What not to edit first

Do not first edit `rm75_6f.py` fallback `init_state.rot` by hand.

Reason:

- `rj45_insert_env.py` overwrites the runtime root pose from `2.usd`
- the real control knob is `robot_world_rotation_deg`
- `rm75_6f.py` fallback is only for consistency when that sync path is bypassed

## Surface alignment assumptions

This workflow assumes the GUI scene already satisfies:

- `/World/RM75` bottom touches `/World/EastRural_Table` top
- `/World/Cube` bottom touches `/World/EastRural_Table` top
- `/World/socket` bottom touches `/World/Cube` top

If those constraints are wrong inside `2.usd`, fix them in Isaac Sim first and
save the stage, then re-run the report script and GUI smoke.
