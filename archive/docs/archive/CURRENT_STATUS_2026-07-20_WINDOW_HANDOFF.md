# RJ45 Newton Insertion — 2026-07-20 Window Handoff

> This file is an uncommitted handoff for the next conversation. Do **not** add or commit it unless
> the user explicitly changes that instruction.

Date: 2026-07-20, Asia/Shanghai

## 1. Current bottom line

- The RM75 + rigid EG2-4C2 + fixed RJ45 plug loads and runs in Isaac Lab/Newton in one and four
  environments.
- The `link_7 -> plug` analytic fixed chain is corrected and agrees with the runtime articulation.
- The plug tip convention is resolved: plug-local `+Y` points toward the mating socket and should
  align with world `-Z` during insertion. Do not flip it back to local `-Y`.
- A full-precision pre-insert joint pose is now landed in production reset. It places the plug about
  10 mm above the measured socket mouth, and the zero-action controller holds it stably.
- There is still **no validated insertion success**. The scripted `-Z` descent drifts laterally by
  about 3.24 mm, hits the socket rim at 9.31 N, and never crosses from negative to positive depth.
  This remains classification **P3**: IK and runtime placement match, descent does not enter.
- The production success lateral threshold is 2 mm. Therefore the measured 3.24 mm drift blocks
  success. The depth reward itself has no lateral mask; it is zero in the P3 trace because depth
  never became positive.
- No Isaac Lab/Kit process is running at handoff time.

## 2. User constraints that remain active

1. Do not modify the current scene assets. They are considered essentially repaired.
2. Run all later collision/insertion experiments through Isaac Lab GUI.
3. Before writing, refactoring, or debugging Isaac Sim/ROS 2 code, query the `isaac_ros2_docs`
   MCP server first and prefer Markdown under `/home/gtk/ai_docs/`.
4. Every generated Python script or C++ header must cite the exact local documentation paths at
   its top.
5. Do not guess Isaac Sim or ROS 2 API signatures.
6. Preserve the very dirty worktree. Existing deletes, asset moves, scene edits, and unrelated
   source edits belong to the user. Stage only exact task hunks; never use broad `git add .`.
7. The user explicitly requested that this handoff file remain uncommitted.

## 3. Runtime and launch interface

Observed runtime, despite an older instruction line mentioning Isaac Sim 5.1:

- Isaac Sim runtime: `6.0.1`
- Isaac Lab GUI: `3.0.0`
- `isaaclab_newton`: `1.1.0`
- Python: `/home/gtk/miniconda3/envs/newton312/bin/python`
- Runtime entry script:
  `/home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh`
- Project Python package root: `/home/gtk/rj45_newton_insertion/source`
- GPU used: `cuda:0`, RTX 5090 D

Canonical GUI launch pattern:

```bash
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}
/home/gtk/miniconda3/envs/newton312/bin/python <script> --device cuda:0 --gui
```

The environment does not contain `pytest`. Relevant test functions were invoked directly with the
Newton Python environment; Python compilation was checked with `python -m py_compile`.

Local documentation used in this window:

- `/home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md`
- `/home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md`
- `/home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/open_usd.md`
- `/home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md`
- `/home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/utilities/debugging/ext_isaacsim_util_debug_draw.md`

## 4. Task and public interfaces

Gym task ID:

```text
Isaac-Rj45-Newton-Insert-Direct-v0
```

Key environment interface:

| Interface | Current meaning |
|---|---|
| action shape | `(num_envs, 6)` |
| action `[0:3]` | world-frame Cartesian target delta X/Y/Z |
| action `[3:6]` | rotation-vector target delta |
| actor observation | 40 values |
| critic observation | 65 values |
| physics step | `1/240 s` |
| control decimation | `4`, hence 60 Hz |
| position action scale | `0.002 m` |
| rotation action scale | `0.004 rad` |
| insertion direction | world `-Z` |
| plug tip direction | plug-local `+Y` |
| Newton body quaternion order | `xyzw` |
| project target quaternion order | `wxyz` |
| insertion depth | `socket_z - plug_z`; above mouth is negative, insertion is positive |

Important runtime APIs already verified in this project:

- Boot: `AppLauncher(args)` must occur before Omniverse/Isaac runtime imports.
- Config: `parse_env_cfg(task_id, device=device, num_envs=N)`.
- Environment: `gym.make(task_id, cfg=env_cfg)`.
- Joint state write:
  `robot.write_joint_state_to_sim_index(position=q, velocity=qd, joint_ids=arm_joint_ids)`.
- Runtime plug state:
  `robot.data.body_link_pos_w.torch[:, plug_body_id]` and
  `robot.data.body_link_quat_w.torch[:, plug_body_id]`.
- Environment wrappers: `env.unwrapped._plug_pose_w()` returns plug position plus project `wxyz`
  quaternion; `env.unwrapped._socket_pos_w` holds the keyed socket-mouth target.
- Contact: `env.unwrapped._contact_force_norm`, sourced from the Isaac Lab Newton contact sensor on
  `insert_collider`.
- After a diagnostic joint write, the established synchronization sequence is:
  `scene.write_data_to_sim()`, `sim.forward()`, `scene.update(0.0)`, then synchronize the private
  joint and Cartesian controller targets before stepping.

## 5. Active scene, robot, and collision context

- Fixture scene: `assets/scenes/5.usd`
- Robot asset: `assets/scenes/RM75_fixed_gripper.usd`
- Runtime robot: `/World/envs/env_N/Robot`
- Runtime socket: `/World/envs/env_N/socket`
- Runtime plug body name: `rj45_plug`, observed body id `9`
- Runtime plug collider: one authored box named `insert_collider`
- Current box size: `14.18 x 25.4 x 10.4 mm`
- Current box local center: `(0.0, -12.3, -0.65) mm`
- Socket collision APIs reported: 6 existing shapes
- Static opening: `14.6 x 13.0 mm`
- Plug swept cross-section: about `14.18 x 10.50 mm`
- `logs/plug_socket_clearance.json`: all 101 centered sections passed, zero outside area

The static centered clearance pass does not mean the current controlled path enters. At roughly
3.2 mm lateral offset, rim contact is geometrically expected. The 9.31 N measured force confirms
that the active collision/contact path is working.

## 6. Fixed chain and coordinate conventions resolved in this window

Authoritative `link_7 -> plug` fixed chain:

```text
Arm_to_gripper:  xyz=(0, 0, 0),    rpy=(0, 0, pi/2)
gripper_to_plug: xyz=(0, 0, 0.15), rpy=(pi/2, 0, 0)
```

The old analytic constant incorrectly used `Arm_to_gripper z=0.01`. It is now `z=0`.
Runtime measurements:

- `Arm_to_gripper z = -1.1920928955078125e-7 m` (float noise around zero)
- `gripper_to_plug z = 0.1499999761581421 m`
- composed `link_7 -> plug z = 0.1499999761581421 m`

The environment reward/observation/success paths use Newton body-link state through
`_plug_pose_w()`, not the analytic fixed-chain constant, so the old 10 mm FK error did not directly
bias those production state paths.

Tip-axis evidence:

- `PLUG_TIP_AXIS_LOCAL = (0, +1, 0)` is correct.
- The median of the final 100 samples in `TRACK_EXAMPLE/exp3.txt` maps local `+Y` to world `-Z`
  within about `2.13 deg`.
- The opposite local `-Y` direction is about `177.87 deg` from world `-Z`.
- The downloaded task file that mandated local `-Y` was wrong for this asset/runtime chain.

Socket target:

```text
(-0.0019529827404767275, -0.4812895953655243, 0.7949615120887756) m
```

Source: `logs/socket_pose_measurement.json`, field `runtime_socket_mouth_target_w_m`. The older
`(-0.00126, -0.29874, 0.79993)` coordinate in a task document is stale and about 183 mm away.

## 7. Landed production constants

Current `source/rj45_newton/tasks/rj45_insert/constants.py`:

```python
PLUG_TIP_AXIS_LOCAL = (0.0, 1.0, 0.0)

PRE_INSERT_POSE_RAD = (
    -0.0049358618268037,
    0.5816719015220320,
    -0.0014226011563194,
    1.4264177717682467,
    0.0007936670323298,
    1.1322762953578391,
    -0.0092370663031579,
)

PLUG_TARGET_QUAT_W = (
    0.7066722501885180,
    -0.7075396823787984,
    -0.0009534598928679,
    0.0010097460268444,
)
```

`rj45_insert_env_cfg.py` explicitly maps the pose to reset with:

```python
robot.init_state.joint_pos = dict(zip(ARM_JOINT_NAMES, PRE_INSERT_POSE_RAD, strict=True))
```

Note: the historical `logs/STAGE_1a_pre_insert_pose_report.md` says the pose was not wired because
the original task stopped at P3. That statement was superseded by the later, explicit user task
`docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md` and commit `dc8d6a5`.

## 8. Offline IK result

Script: `scripts/44_offline_ik_pre_insert.py`

Inputs:

- runtime base matrix from `logs/runtime_link_transforms.json`;
- corrected fixed chain;
- current socket-mouth JSON;
- median of the final 100 `exp3` points as the seed;
- plug-local `+Y` aligned to world `-Z`;
- target 10 mm above the mouth.

Accepted result:

- iterations: 4 updates
- position error: `0.0101489 mm`
- axis error: `0.0704345 deg`
- `cond(J J^T) = 255.803`
- minimum joint-limit margin: `53.2723 deg`
- predicted plug position:
  `(-0.0019529290073342, -0.4812812329700, 0.8049672625141) m`
- predicted quaternion is the landed `PLUG_TARGET_QUAT_W`
- output JSON: `logs/offline_ik_pre_insert.json`

## 9. Isaac Lab GUI validation and P3 failure

Script: `scripts/45_validate_pre_insert_pose.py`

At reset after explicit joint-state write:

- runtime plug position:
  `(-0.0019528962439, -0.4812812507153, 0.8049672842026) m`
- socket distance: `10.005776 mm`
- insertion depth: `-10.005772 mm`
- axis error: `0.068528 deg`
- offline-FK/runtime position delta: `0.0000443 mm`

The script then applied `[0, 0, -1, 0, 0, 0]` for 30 steps:

- step 20: depth `-2.165 mm`, distance `3.231 mm`, force `0 N`
- step 22: depth `-0.774 mm`, distance `3.069 mm`, force `0 N`
- step 23: depth `-0.146 mm`, distance `3.241 mm`, force `9.310 N`
- step 24: depth `-0.060 mm`, distance `3.304 mm`, force `2.359 N`
- step 30: depth `-0.350 mm`, distance `3.333 mm`, force `0.712 N`

Acceptance results:

- reset within 12 mm and axis below 3 deg: pass
- offline FK/runtime discrepancy below 5 mm: pass
- contact above 5 N: pass
- finite tensors: pass
- depth crossed negative to positive: **fail**

The immediate observed failure is lateral drift during the non-zero Cartesian descent, not reset
placement, offline FK, tip-axis sign, zero-action stability, or absence of contact.

The user viewed a temporary GUI overlay in this window: green local `+Y`, magenta local `-Y`, red
world `-Z`. The demo-only source edits were reverted afterward; `scripts/45_validate_pre_insert_pose.py`
is clean relative to commit `dd82fc1`.

## 10. Regression results after landing reset constants

Four-environment GUI smoke:

```bash
scripts/04_smoke_test_env.py --device cuda:0 --gui --num_envs 4 --steps 200
```

Result: completed, all reward and observation tensors finite. Newton printed existing warnings that
env1-env3 cloned MuJoCo actuator targets were unresolved/skipped, but the 200-step smoke completed
without assertion failure. Treat those warnings as a known parallel-environment concern; they were
not changed in the narrow constants task.

One-environment GUI zero-action hold:

```bash
scripts/07_zero_action_hold.py --device cuda:0 --gui \
  --warmup_steps 40 --hold_steps 200 \
  --report logs/constants_landed_zero_action_hold_report.md \
  --log_csv logs/constants_landed_zero_action_hold_log.csv
```

Result:

- `ZERO_ACTION_DRIVE_STABLE=True`
- final plug drift: `0.000061 mm`
- maximum plug drift: `0.000119 mm`
- final maximum joint drift: `6.3e-8 rad`
- last-20-step maximum `|qd|`: `1.919e-6 rad/s`
- maximum gravity torque/limit ratio: `0.192651`

Thus the landed reset pose is stable under zero action. The problematic motion appears only when the
Cartesian descent command exercises the IK/control path.

## 11. Reward and success audit

Source files:

- `source/rj45_newton/tasks/rj45_insert/rj45_insert_rewards.py`
- `source/rj45_newton/tasks/rj45_insert/rj45_insert_success.py`
- `source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py`
- `source/rj45_newton/tasks/rj45_insert/rj45_insert_curriculum.py`

Production success gates:

- depth: `insertion_depth > 0.9 * 0.03 = 0.027 m`
- lateral: `< 0.002 m` (**BLOCKING** at 3.24 mm)
- alignment: `< 0.05 rad = 2.864789 deg`
- plug linear speed: `< 0.01 m/s`
- hold: 10 consecutive steps; the counter resets on any failed step
- over-force termination: `force_norm > 60 N`
- episode timeout: 8 s

Reward terms and weights:

| Term | Formula / mask | Weight |
|---|---|---:|
| `r_kp` | `exp(-5 * keypoint_distance)`, no boolean mask | `1.0` |
| `r_axis` | `exp(-axis_error_deg / 15)`, no lateral mask | `0.5` |
| `r_depth` | `clamp(depth,min=0) * (axis_error_deg < 2.864789)` | `1.0` |
| `r_latch` | `latch_pressed.float()`, current env false | `0.0` |
| `r_success` | `success.float()` | `10.0` |
| `p_action` | `sum(action^2)` | `0.01` |
| `p_force` | `relu(force_norm - 30)^2` | `0.02` |

- Largest weight: success `10.0`.
- Smallest: latch `0.0`; smallest non-zero: action `0.01`.
- No `w_overshoot` production term exists.
- `force_limit_n=30 N`; the 9.31 N rim hit does not activate the force penalty.
- C0 and C5 define perturbation/randomization ranges, not separate reward or success thresholds.
  Current reward/success masks remain fixed across curriculum stages; the curriculum module is not
  instantiated by the current environment.

Full table: `logs/STAGE_1a_constants_landed_report.md`.

## 12. Work completed and commits in this window

### `e70d3ba fix link7 FK and diagnose preinsert IK`

- corrected the 10 mm `LINK7_TO_PLUG_FIXED` analytic-FK error;
- corrected duplicate tracked probe constant;
- added the pure-NumPy offline IK script;
- initially documented P4 because the downloaded task's local `-Y` premise was wrong.

### `dd82fc1 validate exp3 preinsert tip-axis convention`

- used `exp3` terminal data as the closer real-robot seed;
- corrected diagnostic tip-axis convention to local `+Y`;
- replaced the stale socket coordinate with the measured runtime mouth target;
- obtained an accepted offline IK solution;
- added and ran GUI simulator validation;
- documented the P3 rim-contact failure.

### `dc8d6a5 land verified preinsert constants`

- landed `PLUG_TIP_AXIS_LOCAL`, `PRE_INSERT_POSE_RAD`, and `PLUG_TARGET_QUAT_W`;
- explicitly mapped production reset from `PRE_INSERT_POSE_RAD` in `env_cfg`;
- ran 4-env smoke, zero-action hold, and runtime plug-position checks in GUI;
- committed the full reward/success threshold audit.

Relevant earlier commits:

- `8319e7f measure socket and preinsert staging pose`
- `4de98ba wire Stage 1a socket observations and fix GUI layout`
- `07dac7f profile socket mesh collision performance`
- `443174b fix RM75 Newton actuator asset selection`

Current `HEAD`: `dc8d6a5` on branch `main`.

## 13. Authoritative reports and data

- `logs/STAGE_1a_pre_insert_pose_report.md`: detailed FK, axis, IK, and P3 validation report.
- `logs/STAGE_1a_constants_landed_report.md`: constants landing, regression, and threshold audit.
- `logs/offline_ik_pre_insert.json`: full IK inputs, output, and acceptance metrics.
- `logs/pre_insert_sim_validation.json`: runtime reset and 30-step descent trace.
- `logs/pre_insert_descent_trace.csv`: per-step depth/distance/contact/axis trace.
- `logs/constants_landed_zero_action_hold_report.md`: zero-action stability summary.
- `logs/constants_landed_zero_action_hold_log.csv`: full zero-action trace.
- `logs/socket_pose_measurement.json`: authoritative keyed socket-mouth target.
- `logs/runtime_link_transforms.json`: authoritative runtime base/link/fixed-chain transforms.
- `TRACK_EXAMPLE/exp3.txt`: 4203-point real-robot trajectory used for the IK seed and tip-axis
  cross-check; currently untracked.

## 14. Working-tree warning

The repository remains intentionally very dirty due to pre-existing user work:

- many tracked old assets/scripts are shown deleted because of a large archive/reorganization;
- new `assets/archive/`, `assets/socket/`, and `scripts/archive/` trees are untracked;
- `assets/scenes/5.usd` has user changes and must not be modified;
- `source/rj45_newton/tasks/rj45_insert/rj45_insert_env.py` has unrelated socket/collision edits;
- `source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py` remains modified after `dc8d6a5`
  because its socket-mouth/collision configuration changes predated the narrow constants task and
  were deliberately left unstaged;
- `scripts/19_staged_contact_probe.py`, `scripts/38_measure_staging_pose.py`, README files, and
  asset scripts also have unrelated changes.

Do not assume `git status` should be clean. Before future commits:

1. inspect `git diff` and `git diff --cached`;
2. stage exact files/hunks only;
3. never stage `rj45_insert_env_cfg.py` wholesale without reviewing the existing socket/collision
   hunks;
4. keep this handoff file untracked per user instruction.

## 15. Safe reproduction commands for the next conversation

Offline IK, no Isaac boot:

```bash
python3 scripts/44_offline_ik_pre_insert.py
```

GUI pose + descent reproduction:

```bash
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}
/home/gtk/miniconda3/envs/newton312/bin/python \
  scripts/45_validate_pre_insert_pose.py --device cuda:0 --gui
```

Four-env GUI smoke:

```bash
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}
/home/gtk/miniconda3/envs/newton312/bin/python \
  scripts/04_smoke_test_env.py --device cuda:0 --gui --num_envs 4 --steps 200
```

Zero-action GUI hold:

```bash
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}
/home/gtk/miniconda3/envs/newton312/bin/python \
  scripts/07_zero_action_hold.py --device cuda:0 --gui \
  --warmup_steps 40 --hold_steps 200
```

## 16. Open decision for the next round

The remaining controlled-descent problem is well isolated:

```text
verified reset/FK/axis + stable zero-action hold
                    |
                    v
      non-zero world -Z Cartesian action
                    |
                    v
       about 3.24 mm lateral drift at mouth
                    |
                    v
       9.31 N rim contact, depth stays negative
```

The next conversation should first decide whether it is investigating the non-zero IK/controller
path, adjusting task success/reward thresholds, or moving directly into parallel training. Those are
separate scopes. Do not silently retune controller gains or thresholds, and do not change scene
assets, while pursuing another scope.
