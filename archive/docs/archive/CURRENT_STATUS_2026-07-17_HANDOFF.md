# RJ45 Newton Insertion Current Status and Handoff

Date: 2026-07-17 15:31 CST

## 1. Bottom Line

There is **no validated RJ45 insertion success yet**.

The current project can:

- load `assets/scenes/5.usd` in the Isaac Lab GUI;
- render the complete RM75 + fixed gripper + fixed plug model;
- command visible robot motion in one and four environments;
- read a non-zero scripted contact force;
- propagate that force into actor and critic observations;
- exercise the over-force reward penalty in an earlier single-env run;
- record every step of plug XYZ, socket XYZ, pose error, force, reward, and selected joint state to CSV.

The current project cannot yet claim:

- a collision-valid seated plug;
- reliable collision behavior in all four parallel environments;
- a stable, non-oscillatory Cartesian approach;
- a new 1000-step smoke result after the latest controller changes;
- a new TA.G3 reward sanity result after the latest controller changes;
- a meaningful four-env training run. Training should not start while collision validity is unresolved.

No Isaac Lab/Kit process is running when this document was written.

## 2. Runtime and Documentation

The runtime actually observed in terminal logs is:

- Isaac Sim: `6.0.1`
- Isaac Lab GUI: `3.0.0`
- Newton backend: `isaaclab_newton 1.1.0`
- Python: `/home/gtk/miniconda3/envs/newton312/bin/python`
- Newton runtime entry script: `/home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh`

This conflicts with the newest user-provided AGENTS text saying "Isaac Sim 5.1.0 & ROS 2 Rolling". The active process logs are unambiguously 6.0.1. The next agent must resolve this version-policy conflict before changing APIs. ROS 2 is not involved in the latest insertion probes.

Local documentation consulted before the latest changes:

- `/home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md`
- `/home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/new_physics_engine.md`
- `/home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/newton_physics.md`
- `/home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_python.md`
- `/home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_tips.md`

## 3. Active Assets and Scene

The task configuration points to:

- fixture scene: `assets/scenes/5.usd`
- robot asset: `assets/scenes/RM75_fixed_gripper.usd`
- scene robot source prim: `/World/RM75_fixed_gripper`
- runtime robot prim: `/World/envs/env_N/Robot`
- runtime socket prim: `/World/envs/env_N/socket`

The robot is **not** supposed to use the old plug-less asset. The current robot asset contains the fixed gripper and fixed RJ45 plug.

Runtime setup is in:

- `source/rj45_newton/tasks/rj45_insert/rj45_insert_env.py`
- `source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py`
- `source/rj45_newton/robots/rm75_6f.py`

The environment copies the socket, support cube, and table from `5.usd`, then clones env 0. It also authors one plug box collider at runtime.

Current configured plug collision box:

- size: `14.18 x 25.4 x 10.4 mm`
- local center: `(0.0, -12.3, -0.65) mm`

Static clearance report:

- file: `logs/plug_socket_clearance.json`
- socket opening: `14.6 x 13.0 mm`
- sampled plug section: approximately `14.18 x 10.5 mm`
- static centered clearance check: pass

The latest runtime printed `socket collision APIs: existing=6`, but that does **not** prove that every cloned Newton world has valid socket collision shapes and masks.

## 4. Current Probe Implementation

Main probe:

- `scripts/19_staged_contact_probe.py`

Important additions made in the latest work:

1. `--initial-pose realman_end`
   - Runtime-only reset override using `REALMAN_REFERENCE_END_RAD`.
   - Does not modify the default task configuration.
   - Reduced initial axial distance from about `158 mm` to about `17.7 mm`.

2. Live CSV logging
   - Every environment step is written and flushed immediately.
   - An interrupted run still keeps plug XYZ history.
   - CSV includes `env_id`, step, phase, plug/socket XYZ, depth, lateral error, alignment, contact force, observation force, force penalty, reward, joint error, effort, and q2/q4/q6 state/targets.

3. Four-env exploration
   - Latest offsets: `(-0.5,-0.5)`, `(+0.5,-0.5)`, `(-0.5,+0.5)`, `(+0.5,+0.5)` mm.

4. Persistent failed-contact map
   - file: `logs/insertion_failure_map.json`
   - red GUI markers are authored for recorded failed regions;
   - avoidance boundary is `0.5 mm`.

5. Monotonic target-depth mode
   - `--monotonic-exploration`
   - commanded depth only advances downward;
   - it skips the old centering hold that could block forever;
   - this only guarantees a monotonic **target**, not monotonic measured plug Z.

6. GUI diagnostics
   - configurable initial GUI hold;
   - periodic depth/lateral/force terminal output;
   - experiments remain visible and can keep Kit open after completion.

The source task config still has permanent `decimation=4`. Temporary decimation overrides were only applied in individual diagnostic runs.

### 4.1 Public task and control interfaces

Gym task ID:

```text
Isaac-Rj45-Newton-Insert-Direct-v0
```

Environment interface:

| Interface | Current value/meaning |
|---|---|
| action shape | `(num_envs, 6)` |
| action `[0:3]` | world-frame delta target for X, Y, Z |
| action `[3:6]` | rotation-vector delta target |
| actor observation size | `40` |
| critic observation size | `65` |
| physics dt | `1/240 s` |
| permanent decimation | `4` (`60 Hz` control) |
| insertion axis | world `-Z` |
| plug tip local axis | plug `+Y` |
| target keyed orientation | `PLUG_TARGET_QUAT_W = (0.70710678, -0.70710678, 0, 0)` in WXYZ order |

The action is first clamped to `[-1, 1]`, then EMA-filtered. Position action is multiplied by `action_position_scale=0.002 m`; rotation action is multiplied by `action_rotation_scale=0.004 rad`. The accumulated Cartesian target is leashed to the measured plug pose, converted to a joint delta through the analytic Jacobian, then tracked by explicit gravity + PD effort.

The privileged probe does not use a learned policy. It reads:

- `env.unwrapped._plug_pose_w()`;
- `env.unwrapped._socket_pos_w`;
- `PLUG_TARGET_QUAT_W`;

and constructs one absolute socket-relative Cartesian target per env. This is the privileged-information interface requested for exploration.

### 4.2 New command-line interfaces in `scripts/19_staged_contact_probe.py`

| CLI option | Added behavior |
|---|---|
| `--num_envs N` | Batch probe for N cloned environments. |
| `--parallel-exploration-radius-m R` | Assign per-env quadrant/radial XY offsets. Four envs use the four sign combinations. |
| `--replicate-physics` / `--no-replicate-physics` | Runtime-only Isaac Lab replication override. |
| `--initial-pose default|realman_end` | Runtime-only reset-joint override. `realman_end` uses the official reference trajectory endpoint. |
| `--monotonic-exploration` | Increment approach/insert depth every active step and skip the blocking preinsert-center hold. |
| `--control-decimation N` | Runtime-only control decimation override; source config is not edited. |
| `--max_action_xy`, `--max_action_z` | Separate lateral and axial action limits. |
| `--far-descent-lateral-gate-m` | Far-field lateral gate. |
| `--far-descent-align-gate-deg` | Far-field orientation gate. |
| `--tighten-gate-distance-m` | Distance where far gates switch to final tight gates. |
| `--failure-map PATH` | Persistent JSON failed-contact map. |
| `--failure-avoid-radius-m` | XY exclusion boundary around prior failures. Current value is `0.5 mm`. |
| `--failure-depth-radius-m` | Depth band for activating failure avoidance. |
| `--failure-repulsion-m` | Lateral target displacement away from a failed region. |
| `--failure-marker-radius-m` | Red GUI marker radius. |
| `--gui-start-hold-seconds S` | Display initialized GUI pose before stepping. |
| `--progress-every N` | Print env-0 depth/lateral/force every N steps. |

Existing probe options still used by the latest command include `--mode privileged_action`, `--align_steps`, `--approach_steps`, `--insert_steps`, `--preinsert_gap_m`, `--continue-until-socket-middle`, `--xy_gain`, `--rot_gain`, `--task_kp_pos`, `--ik_max_pos_step`, `--kp_scale`, `--kd_scale`, `--force_limit_n`, `--report`, and `--csv`.

### 4.3 New internal probe interfaces

New/expanded functions in `scripts/19_staged_contact_probe.py`:

| Function | Purpose |
|---|---|
| `_open_live_csv()` | Opens/truncates the requested CSV with line buffering before the probe loop. |
| `_write_live_rows(rows)` | Writes and flushes each step immediately. |
| `_close_live_csv()` | Closes the stream after a normal run. |
| `_load_failure_records(path)` | Loads valid failed-contact entries from JSON. |
| `_author_failure_markers(...)` | Creates red guide spheres in every GUI env. |
| `_parallel_exploration_offsets(...)` | Generates deterministic per-env XY targets. |
| `_descent_gate_from_rows(...)` | Selects far or near lateral/orientation gates from measured depth. |
| `_make_privileged_target_action(...)` | Builds batched 6D actions from plug/socket ground truth and failure-map repulsion. |
| `_run_privileged_action_probe(...)` | Maintains per-env `finished`, contact, depth progress, and socket-middle state. |
| `_row(...)` | Produces one structured telemetry row for one env. |

Runtime-only attributes attached by the probe to `env.unwrapped`:

| Attribute | Type/meaning |
|---|---|
| `_probe_target_offsets_xy` | `(N,2)` tensor of per-env exploration targets. |
| `_probe_failure_records` | Loaded JSON failure records. |
| `_probe_failure_avoidance_active` | Per-env boolean tensor. |
| `_probe_nearest_failure_distance_m` | Per-env distance to the closest failed XY point. |
| `_probe_preinsert_centered` | Per-env centering result. |
| `_probe_reached_socket_middle` | Per-env socket-middle result. This is not sufficient for success. |
| `_probe_socket_middle_depth_m` | Scalar socket-middle depth derived from env-0 USD bounds. |
| `_control_probe_mode` | Explicit controller mode, normally `gravity_pd`. |
| `_joint_kp_runtime_scale` / `_joint_kd_runtime_scale` | Runtime-only PD gain scales. |

### 4.4 Live CSV schema

Each CSV row currently contains:

```text
env_id, step, phase,
plug_x, plug_y, plug_z,
socket_x, socket_y, socket_z,
depth, lateral, align_deg,
force_norm, reward_force_norm,
actor_wrench_norm, critic_contact_force,
p_force, reward, success, hold_counter,
action_norm, q_error_norm, pd_effort_norm,
failure_avoidance_active, nearest_failure_distance_m,
q2, q4, q6, q2_target, q4_target, q6_target
```

Known missing telemetry: Cartesian `_pose_target_pos` and `_pose_target_quat` are not yet logged. Add them before further controller analysis so commanded monotonic depth can be compared directly with measured plug depth.

### 4.5 Modified task/environment code

`source/rj45_newton/tasks/rj45_insert/constants.py`:

- defines world `-Z` insertion and plug local `+Y` tip axes;
- defines keyed target quaternion;
- stores `REALMAN_REFERENCE_START_RAD` and `REALMAN_REFERENCE_END_RAD`;
- keeps the permanent default reset at `REALMAN_REFERENCE_START_RAD`.

`source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py`:

- points fixture loading to `assets/scenes/5.usd`;
- selects `/World/RM75_fixed_gripper` from that scene for root-pose synchronization;
- copies socket, Cube, and table fixture prims;
- stores the measured socket-mouth local point and `+0.6 mm` keyed target offset;
- configures the runtime plug box collider;
- configures the plug contact sensor and actor/critic dimensions;
- exposes action scaling, IK limits, controller parameters, force limit, and success thresholds.

`source/rj45_newton/tasks/rj45_insert/rj45_insert_env.py`:

- `_sync_robot_pose_from_fixture_scene()` reads the GUI-authored robot root pose from `5.usd`;
- `_copy_fixture_prims()` copies static scene prim specs into env 0;
- `_setup_scene()` creates the articulation, copies fixtures, clones environments, and creates the contact sensor;
- `_ensure_robot_mesh_collisions()` disables plug instancing and authors one native box collider named `insert_collider`;
- `_ensure_fixture_collision()` checks/applies `CollisionAPI` under the socket;
- `_resolve_static_socket_positions()` computes the socket keyed-mouth target separately for every env;
- `_pre_physics_step()` clamps and EMA-filters 6D actions;
- `_apply_action()` accumulates Cartesian targets, applies leash limits, solves analytic-Jacobian IK, computes gravity + explicit PD effort, clamps effort, and calls `set_joint_effort_target_index()`;
- `_update_wrench_buffers()` reads plug contact force and constructs tool-frame wrench;
- `_get_observations()` places wrench/contact data in actor and critic observations;
- `_get_rewards()` computes reward terms including force penalty;
- `_get_dones()` evaluates success, over-force, and timeout;
- `_reset_idx()` restores joint state and clears all controller/contact buffers.

`source/rj45_newton/robots/rm75_6f.py`:

- uses `assets/scenes/RM75_fixed_gripper.usd`;
- selects seven RM75 revolute joints;
- uses zero implicit stiffness/damping because effort control is explicit in the environment;
- assigns per-joint effort, velocity, and armature values;
- sets the permanent default joint state from `PRE_INSERT_POSE_RAD`.

These environment/source changes affect all task users. The new initial-pose, decimation, exploration, and gain overrides in script 19 are diagnostic runtime changes only.

## 5. Controller Status

The environment uses explicit gravity compensation plus joint PD effort. The USD/MuJoCo actuator stiffness and damping remain zero; effort is sent from the environment.

Increasing task and joint gains to accelerate motion was a failed experiment:

- visible movement returned;
- lateral peak-to-peak motion became about `60 mm`;
- the approach diverged and failed its gate.

Using the RealMan endpoint and restoring low task gains improved the starting geometry. Increasing only damping from `kd_scale=1` to `kd_scale=3` reduced but did not eliminate periodic motion.

Evidence from `logs/gui_realman_end_kd3_xyz.csv`:

- 876 steps retained after manual stop;
- initial depth about `-17.7 mm`;
- the plug repeatedly cycled between roughly `-21 mm` and `-11 mm` during approach;
- lateral error also cycled rather than converging permanently.

The latest monotonic-target run still had measured Z reversals:

- env 1: 34 reversals;
- env 2: 30 reversals;
- env 3: 31 reversals.

Therefore the remaining oscillation is in the actual closed-loop dynamics/IK tracking, not in the high-level target-depth schedule alone.

## 6. Latest Four-Environment Experiment

Primary artifacts:

- report: `logs/gui_4env_monotonic_kd3_report.md`
- full trajectory: `logs/gui_4env_monotonic_kd3_xyz.csv` (about 3 MB)
- failure map: `logs/insertion_failure_map.json`

Configuration:

- four envs;
- RealMan reference endpoint reset pose;
- four `0.5 mm` quadrant offsets;
- no initial align-only phase;
- 1200 monotonic approach steps;
- 400 monotonic insert steps;
- then descend toward socket middle if no contact;
- `kd_scale=3`;
- force limit `5 N`;
- live GUI and live CSV.

Measured result:

| Env | Result | Final depth | Final lateral | Max force |
|---|---|---:|---:|---:|
| 0 | Premature contact, frozen and mapped | `-0.468 mm` | `5.499 mm` | `1.025 N` |
| 1 | Reached nominal socket-middle depth without contact | `11.528 mm` | `4.966 mm` | `0 N` |
| 2 | Passed beyond nominal socket-middle depth without contact | `15.267 mm` | `4.995 mm` | `0 N` |
| 3 | Reached nominal socket-middle depth without contact | `11.923 mm` | `6.364 mm` | `0 N` |

The env 1-3 rows are **not insertion successes**. With a `14.6 x 13.0 mm` opening and a roughly `14.18 x 10.5 mm` plug section, lateral offsets of `5-6 mm` should collide with the shell. Reaching the socket-middle Z with zero force indicates one or more of:

- cloned env socket collision shapes are absent or assigned to the wrong Newton world;
- collision masks/pairs are invalid in env 1-3;
- the contact sensor is only valid for env 0;
- the measured socket target and collision opening are not colocated;
- the runtime collision geometry differs from the static clearance geometry.

This ambiguity was not resolved before handoff.

Newton also emitted 21 warnings in four-env runs:

```text
MuJoCo actuator N has unresolved target '/World/envs/env_1...env_3/Robot/Physics/...joint_N'. Skipping actuator.
```

Despite those warnings, live CSV proves env 1-3 joints and plug XYZ did move. The explicit effort path appears to move them, but the warnings still make the cloned actuator model untrustworthy and must be fixed or explicitly proven irrelevant.

## 7. TA.5 and Reward Status

Latest four-env result:

- `STAGED_CONTACT_FORCE_NONZERO = True`
- `STAGED_WRENCH_OBS_NONZERO = True`
- actor wrench max: `0.307707`
- critic contact force max: `1.024630 N`
- `STAGED_OVERFORCE_PENALTY_ACTIVE = False`

The latest over-force penalty is false because force only reached about `1.025 N`, below the configured penalty threshold. The path itself was proven active in an earlier single-env run:

- report: `logs/gui_continuous_to_socket_middle_report.md`
- first contact: step `1087`
- max contact force: `7.927719 N`
- actor wrench: non-zero
- critic force: non-zero
- max force penalty: `0.171431`

Therefore:

- scripted force non-zero: **proven**;
- wrench/contact in actor and critic obs: **proven**;
- over-force reward path: **proven in an earlier run**;
- collision-correct insertion: **not proven**;
- TA.5 end-to-end completion: **not complete**.

The requested 1000-step smoke and TA.G3 reward sanity were not rerun after the latest scene/controller/logging changes. Any older pass must not be treated as coverage of the present state.

## 8. Why I Did Not Solve the Insertion

Technical blockers:

1. The actual Cartesian controller remains underdamped/coupled. A monotonic target does not produce monotonic measured Z.
2. Four-env Newton cloning emits unresolved actuator target warnings.
3. Three parallel envs reached impossible depths with zero contact, so collision validity is unresolved.
4. The current success proxy initially treated "reached socket middle" as progress even when collision geometry made that result physically impossible.
5. There is no final per-env Newton collision inventory proving plug shape, all socket shapes, world assignment, masks, and non-excluded pairs.

My execution errors:

1. I changed speed, step size, and gate parameters before establishing a strict per-env collision invariant.
2. I launched four-env exploration despite unresolved actuator warnings instead of first proving all four cloned worlds independently.
3. Early runs wrote CSV only at experiment completion, which made interrupted oscillation runs harder to analyze. This is now fixed.
4. I did not log the Cartesian pose target itself, only measured plug XYZ and joint targets. That made target-vs-tracking separation slower.
5. I allowed the criterion "reached socket middle without contact" to remain in the report without an immediate geometry feasibility check. The latest report is now explicitly classified as invalid, but the code still needs a hard failure gate.
6. Too much time was spent iterating controller parameters instead of isolating collision cloning with a deliberate overlap test in every env.

Because collision validity and control stability are both unresolved, claiming insertion or starting training would be technically dishonest.

## 9. Required Next Steps

The next model should proceed in this order:

1. Do not change `5.usd` or robot assets first.
2. Extend `scripts/42_diag_newton_collision_inventory.py` to `--num-envs 4`.
3. For each Newton world, list plug/socket shape labels, `shape_world`, MuJoCo geom mapping, collision group, `contype`, `conaffinity`, and excluded pairs.
4. Add a deliberate overlap test in each env separately. Require non-zero plug contact force in env 0, 1, 2, and 3.
5. Fix cloning/world assignment before any further exploration if an env fails the overlap test.
6. Add pose-target XYZ/depth to the live CSV.
7. Add a hard success invariant: depth, keyed roll, lateral clearance, and collision-feasible trajectory must all pass. "Reached middle with zero contact" must not by itself mean success.
8. Tune controller damping/anti-windup with one env and the RealMan endpoint until measured Z reversals are materially reduced.
9. Repeat four-env monotonic quadrant exploration only after steps 2-8 pass.
10. Rerun TA.5, 1000-step smoke, and TA.G3 reward sanity.
11. Only then run four-env RL training with privileged plug/socket state.

## 10. Reproduction Command for the Latest Invalid Four-Env Result

```bash
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
cd /home/gtk/rj45_newton_insertion
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}
export PYTHONUNBUFFERED=1
/home/gtk/miniconda3/envs/newton312/bin/python scripts/19_staged_contact_probe.py \
  --device cuda:0 --mode privileged_action \
  --num_envs 4 --no-replicate-physics \
  --initial-pose realman_end --monotonic-exploration \
  --parallel-exploration-radius-m 0.0005 \
  --gui --camera overview --disable-cubric --keep_open \
  --gui-start-hold-seconds 3 --progress-every 20 --step_delay 0.005 \
  --align_steps 0 --approach_steps 1200 --insert_steps 400 \
  --preinsert_gap_m 0.001 --preinsert-settle-max-steps 0 \
  --direct_depth_m 0.002 --continue-until-socket-middle \
  --max-no-contact-search-steps 800 \
  --max_action_xy 0.12 --max_action_z 0.25 --max_action_rot 0.2 \
  --xy_gain 0.5 --rot_gain 0.5 \
  --joint_target_lead_scale 2.0 --task_kp_pos 0.6 \
  --ik_max_pos_step 0.0015 --kp_scale 1.0 --kd_scale 3.0 \
  --force_limit_n 5 --contact_hold_steps 0 \
  --report logs/gui_4env_monotonic_kd3_report.md \
  --csv logs/gui_4env_monotonic_kd3_xyz.csv \
  --kit_args "--/app/useFabricSceneDelegate=true --/rtx/hydra/readTransformsFromFabricInRenderDelegate=true --/UJITSO/geometry=false"
```

## 11. Repository Warning

The Git worktree is heavily dirty. It contains many deleted legacy assets, modified source files, and untracked archive/diagnostic files from the broader cleanup effort. Do **not** use `git reset --hard`, `git checkout --`, or bulk restore. Review current asset references before changing or deleting anything.

The most relevant current modifications are:

- `scripts/19_staged_contact_probe.py`
- `source/rj45_newton/tasks/rj45_insert/constants.py`
- `source/rj45_newton/tasks/rj45_insert/rj45_insert_env.py`
- `source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py`
- `assets/scenes/5.usd`
- `assets/scenes/RM75_fixed_gripper.usd`
- `logs/insertion_failure_map.json`

## 13. Robot Base Status: Resolved

The earlier floating-base problem is **resolved** and is no longer the current blocker. The GUI was corrected so the robot base is seated on the table's upper surface, and the user confirmed the scene is currently normal.

The old `(0.0, -0.15, 0.0)` runtime offset and the absence of a Z compensation describe the historical cause only. They must not be reported as an active failure or reworked again without a new regression in the GUI.

## 14. Actual Current Blockers

The current problem is the insertion/contact pipeline, not robot base placement:

1. In the latest four-env run, env0 contacted prematurely at about `-0.468 mm` depth and `5.499 mm` lateral error.
2. Env1–3 reached nominal socket-middle depth with zero contact at `5.0–6.4 mm` lateral error. Given the measured `14.6 x 13.0 mm` socket opening and approximately `14.18 x 10.5 mm` plug section, these are invalid collision results, not successful insertions.
3. Newton emitted unresolved MuJoCo actuator target warnings for env1–3. The explicit effort path still moved them, but the cloned actuator/collision model is not yet trustworthy.
4. The measured plug trajectory still has Z reversals even when the commanded target is monotonic. Damping reduced the amplitude but did not remove the coupled IK/PD oscillation.
5. A valid insertion success has not been demonstrated with simultaneous depth, keyed alignment, lateral clearance, and nonzero/consistent collision evidence.
6. TA.5, 1000-step smoke, and TA.G3 have not been rerun after the final scene/controller/logging changes.

The next model should focus exclusively on per-env Newton collision inventory and deliberate overlap tests, then stabilize the single-env insertion controller before rerunning parallel exploration. Do not reopen the already-resolved base/table placement unless the GUI visibly regresses.
