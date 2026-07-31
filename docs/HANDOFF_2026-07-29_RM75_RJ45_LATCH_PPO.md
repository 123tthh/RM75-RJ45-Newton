# RM75–RJ45 Newton Latch and PPO Insertion Handoff

**Date:** 2026-07-29  
**Project:** `/home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl`  
**Branch / HEAD:** `feature/arm-impedance-latch-cycle` / `bc570f1`  
**Status:** latch insertion and pull-out physics are proven; PPO reward migration and
one-iteration preflight are complete; **formal PPO training is not running and was
not started after the final reward change**.

This document supersedes the PPO and latch-status portions of
`docs/HANDOFF_2026-07-28_RM75_RJ45_NEWTON.md`. The older handoff remains useful
for the early coupling history, but its statements that the latch cycle was still
unproven and that 1.10× was the active geometry are obsolete.

## 1. Executive summary

The project couples an RM75 arm and gripper to the upstream Newton RJ45
plug/latch/cable assets. It does not create a replacement plug, socket, or latch.
The current latch is the upstream example's single rigid latch mesh on one passive
revolute PD hinge.

The original blocking problem was that the arm appeared to insert the plug, but the
latch did not visibly deflect at the socket entrance and the plug could be withdrawn
too easily. That problem has now been resolved and measured:

- The proven socket geometry is width-only scale `[1.03, 1.00, 1.00]`.
- Socket insertion depth / world-Z geometry is unchanged.
- Plug, latch, and socket use VBD SDF contact in the same Newton world.
- VBD rigid contact is in the upstream soft mode:
  `rigid_contact_hard = false`.
- The validated smoke configuration uses plug density `10,000 kg/m³`, 12 Newton
  substeps per 60 Hz control step, and unrelaxed contact-only root feedback.
- Direct socket–latch contact produced a measured latch deflection of
  `-0.14637 rad` in the canonical evidence and `-0.14878 rad` in the latest teacher
  calibration.
- The latch rebounded to approximately `-0.0189 rad` after passing the entrance
  shoulder.
- A staged `10 N -> 1 N -> 0.1 N` pull-out search measured:
  - loss of the 8 mm retention boundary at `39.05 N`;
  - complete exit from the socket mouth at `39.92 N`.

PPO preparation performed on 2026-07-29:

1. Compared the current reward implementation against
   `/home/gtk/rj45_newton_insertion`.
2. Added the missing entrance-centering, shallow-depth ramp, positive depth
   increment, target-band hold, and far-from-entrance terms.
3. Preserved the current coupled-task action, force, torque, cable, overshoot, and
   through-bottom penalties.
4. Ran a real teacher insertion using the proven physical configuration.
5. Ran 38 CPU tests, Ruff, and one RSL-RL PPO iteration.
6. Stopped after preflight as requested. There is no formal training process.

## 2. Runtime and documentation contract

The user-supplied environment contract is Isaac Sim 5.1.0 and ROS 2 Rolling.
The executable used for the checks in this handoff was:

```text
/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python
```

The workspace also contains locally indexed Isaac/Newton documentation under
`/home/gtk/ai_docs/`. Some existing source headers cite locally cached 6.0.1
documentation pages. Those citations are reference inputs, not proof that every
runtime API is version-identical. Before changing Isaac Sim, Isaac Lab, Newton, or
ROS APIs:

1. query the local `isaac_ros2_docs` service first;
2. prefer the Markdown files under `/home/gtk/ai_docs/`;
3. do not infer an API signature;
4. place the exact local reference paths at the top of every new Python script or
   C++ header.

The reward/PPO work in this handoff used the already documented DirectRLEnv and
RSL-RL interfaces; it did not introduce a guessed simulator API.

## 3. Background and original target

The required physical sequence is:

1. RM75 moves the gripper-held plug toward the socket.
2. The plug enters the socket mouth without changing the socket or plug world-Z
   placement.
3. The socket entrance directly contacts the latch.
4. That contact produces visible and measured negative latch hinge rotation.
5. The latch passes the entrance shoulder and passively rebounds.
6. During withdrawal, the rebound latch re-engages the socket feature and resists
   extraction.
7. Sufficient upward load eventually releases and extracts the plug; the force
   threshold is measured from feedback rather than inferred from a command.

The following shortcuts are outside the target:

- building a second plug/socket/latch when the upstream assets already exist;
- changing the Z height or the socket insertion-axis scale;
- prescribing the latch angle from a teacher;
- welding the plug in place;
- treating an angle change without direct socket–latch contact as proof;
- injecting the upstream free-plug world-space PD while the RM75 mount is also
  driving the plug;
- replacing the official latch with the abandoned `flex3_beam` experiment.

## 4. Upstream example and model fidelity

Primary upstream code:

```text
/home/gtk/Downloads/example_contacts_rj45_plug.py
```

Vendored project copy:

```text
assets/vendor/newton_rj45/example_contacts_rj45_plug.py
```

The project reproduces the relevant upstream latch model:

| Item | Value |
| --- | ---: |
| Latch representation | one rigid VBD mesh |
| Parent | plug |
| Joint | one revolute hinge |
| Hinge axis in plug frame | `(-1, 0, 0)` |
| Passive target angle | `0 rad` |
| Spring stiffness | `0.15 N·m/rad` |
| Spring damping | `0.03 N·m·s/rad` |
| Joint limits | `[-0.2, 0.3] rad` |
| Limit damping | `1e-4 N·m·s/rad` |
| Latch numerical density | `1e6 kg/m³` |
| Moving connector SDF maximum resolution | 128 |
| Static socket SDF maximum resolution | 256 |

Definitions are in:

- `source/rm75_rj45_coupled/physics/rod_scene_hook.py`;
- `source/rm75_rj45_coupled/tasks/rj45_insert/env_cfg.py`.

The upstream free-plug example uses a world-to-plug gizmo PD. The RM75 task must
not use that driver. The RM75 chain is:

```text
PPO or scripted Cartesian command
  -> RM75 resolved-rate IK / joint effort controller
  -> gripper attachment body
  -> compliant D6 mount
  -> VBD plug
  -> passive plug–latch hinge
  -> VBD socket contact
```

This separation is essential. Two simultaneous plug drivers previously caused
oscillation and ejection.

## 5. Current coupled physics architecture

```text
MJWarp world
  RM75 arm
    gripper and attachment body
      proxy-coupled wrench input

VBD connector world
  compliant D6 mount -> plug
  plug -> one-hinge latch
  plug -> cable/strain-relief rod chain
  static 256³ SDF socket

Contact feedback
  VBD socket/plug/latch contacts
    -> contact-only plug-root wrench harvest
    -> same-step feedback to MJWarp mount
    -> wrist-frame 6-D force/torque observation
```

Important implementation files:

| File | Responsibility |
| --- | --- |
| `source/rm75_rj45_coupled/physics/rod_scene_hook.py` | builds the upstream plug/latch, cable rod, compliant mount, and per-environment static VBD socket |
| `source/rm75_rj45_coupled/physics/coupled_cfg.py` | MJWarp/VBD coupler, proxy contact feedback, D6 and feedback diagnostics |
| `source/rm75_rj45_coupled/tasks/rj45_insert/env_cfg.py` | DirectRLEnv, arm/gripper, physics and task configuration |
| `source/rm75_rj45_coupled/tasks/rj45_insert/env.py` | action application, task-state construction, direct contact summaries, reset and logging |
| `source/rm75_rj45_coupled/tasks/rj45_insert/task_core.py` | backend-independent observations, reward, success, and done logic |
| `source/rm75_rj45_coupled/tasks/rj45_insert/rewards.py` | reach and insertion reward terms |
| `source/rm75_rj45_coupled/tasks/rj45_insert/success.py` | consecutive success and hard-failure masks |
| `source/rm75_rj45_coupled/tasks/rj45_insert/observations.py` | exact Actor 40 / Critic 66 tensor assembly |
| `source/rm75_rj45_coupled/tasks/rj45_insert/agents/rsl_rl_ppo_cfg.py` | RSL-RL PPO networks and optimizer settings |
| `scripts/08_smoke_rl_env.py` | teacher insertion, latch cycle, snapshot, withdrawal and JSON evidence |
| `scripts/11_train_rsl_rl.py` | registered RSL-RL training entry point |
| `scripts/12_official_rj45_contact_force_probe.py` | isolated upstream-example baseline |
| `scripts/13_render_latch_cycle_evidence.py` | Markdown, PNG, CSV and force-threshold evidence generation |

## 6. Proven physical configuration

The following values were used both for the canonical latch evidence and the
2026-07-29 teacher-prior calibration:

| Parameter | Proven value | Reason |
| --- | ---: | --- |
| socket collision | VBD SDF | retains the hollow cavity in the same solver as plug/latch |
| socket local scale | `[1.03, 1.00, 1.00]` | width-only migration compensation |
| insertion-axis / world-Z scale | `1.00` | user requirement; never change Z geometry |
| VBD rigid contact | soft (`false`) | matches upstream example contact path |
| control rate | 60 Hz | environment control step |
| Newton substeps | 12 | resolves the small entrance/latch contact more reliably |
| plug density | `10,000 kg/m³` | stable RM75 smoke mass; plug mass about 44.46 g |
| latch density | `1,000,000 kg/m³` | upstream numerical latch mass |
| root feedback | unrelaxed, contact-only | preserves the measured socket load without D6 internal force contamination |
| D6 linear target stiffness | `100,000 N/m` | compliant load-bearing mount |
| D6 linear travel limit | `±0.5 mm` | bounded compliance |
| teacher target depth | `9.1 mm` | insertion/hold target |
| task reward target depth | `9.0350197 mm` | measured canonical mated pose |
| task usable depth | `9.2319089 mm` | physical usable cavity |
| task through-bottom depth | `11.2319089 mm` | hard failure boundary |

The class defaults in `env_cfg.py` do not yet encode every proven override:

- default socket scale is still `(1.04, 1.0, 1.04)`;
- default plug density is still `1000 kg/m³`;
- default physics substeps are still 6;
- default unrelaxed root feedback is false;
- default accumulated joint-target mode is false.

Therefore every insertion PPO launch must include the explicit overrides shown in
Section 13 until the defaults are deliberately frozen and revalidated.

## 7. Environment, action and reset interfaces

### 7.1 Gym and RSL-RL entry points

Gym task ID:

```text
Newton-RM75-RJ45-Cable-Insert-Direct-v0
```

Registration:

```text
source/rm75_rj45_coupled/tasks/rj45_insert/__init__.py
```

Training wrapper:

```text
scripts/11_train_rsl_rl.py
```

The wrapper imports the task registration and forwards the remaining command line
to Isaac Lab's unified `run_train_cli`, adding `--rl_library rsl_rl` if absent.

### 7.2 Action: 6 dimensions

The action is clipped to `[-1, 1]` and interpreted as:

| Slice | Meaning | Scale |
| --- | --- | ---: |
| `0:3` | world Cartesian position increment | `0.002 m` per unit before axial clamp |
| `3:6` | rotation-vector increment | `0.004 rad` per unit |

Additional control details:

- action EMA coefficient: `0.3`;
- socket-axis translation is clamped to `±0.0004 m` per control step;
- damped least-squares resolved-rate IK maps the 6-D task increment to seven arm
  joints;
- maximum IK joint increment is `0.025 rad` per step;
- the gripper is not part of the 6-D action; it uses explicit PD effort to retain
  the plug;
- `env.smoke_accumulate_joint_target=true` integrates the RM75 joint target and
  permits bounded contact load to build through the D6. The proven teacher uses
  this behavior after the mouth guard. The new PPO preflight also used it.

The configuration name contains `smoke`, but the physical implication is important:
with one-step target semantics, every step rebuilds the target from the measured
joint pose; with accumulation, repeated policy commands can retain a position error
and push against the latch. Rename and formalize this option before treating it as a
permanent production interface.

### 7.3 Reset and episode

- Episode length: 8 s.
- Insertion stage anchor bank: only `preinsert_10mm`.
- Validated anchor file:
  `assets/runtime/rl/reset_anchors_sdf111_arm_side_1mm.json`.
- The teacher also uses a fixed 1.1 mm cavity bias toward the robot for the proven
  approach.
- Formal curriculum randomization is not yet active for insertion resets. Stabilize
  the fixed-anchor policy first, then introduce small lateral/rotation perturbations.

## 8. Observation interface

The current task has the same 40-D Actor width as the older
`/home/gtk/rj45_newton_insertion` task, but the fields are not identical. Do not
copy a checkpoint between the projects based only on tensor width.

### 8.1 Actor observation: 40 dimensions

| Field | Width | Source / note |
| --- | ---: | --- |
| joint position | 8 | J1–J6 directly; `sin(J7), cos(J7)` |
| joint velocity | 7 | RM75 joint velocities |
| noisy plug-to-target pose | 6 | noisy position error + rotation-vector error |
| plug twist | 6 | plug linear and angular velocity |
| wrist wrench | 6 | contact-backed wrist-frame force and torque |
| cable-root tension | 1 | currently a zero placeholder; plug-root wrench is no longer mislabeled as cable tension |
| previous action | 6 | previous Cartesian action |
| **Total** | **40** | policy input |

The Actor receives noisy target error, not privileged clean geometry. This retains
the older project's real-sensor-mimicking principle while adapting the fields to
the coupled cable task.

### 8.2 Critic observation: 66 dimensions

The Critic receives the entire 40-D Actor observation plus 26 privileged values:

| Extra field | Width |
| --- | ---: |
| first four cable segment directions | 12 |
| cable center of mass relative to socket | 3 |
| cable tail position relative to socket | 3 |
| maximum cable curvature | 1 |
| cable strain | 1 |
| gripper and arm cable-contact counts | 2 |
| clean target position error | 3 |
| latch hinge angle | 1 |
| **Privileged extra** | **26** |
| **Critic total** | **66** |

The screenshots from the older project described a 65-D critic with cavity wall
margin, depth and friction/curriculum fields. The current coupled implementation is
66-D and prioritizes cable and latch state. That is intentional, but future work may
replace the zero cable-tension placeholder and add direct cavity-margin/contact
features after an explicit interface version change.

## 9. Reward design after the 2026-07-29 migration

The former current-project reward used only a narrow target-depth Gaussian. At a
10 mm pre-insert reset and throughout shallow insertion, that Gaussian was
effectively zero. The initial PPO policy therefore mostly observed lateral-boundary
penalties and could learn that moving less was safer.

The new reward retains the current coupled safety terms and imports the useful
two-phase shaping concepts from:

```text
/home/gtk/rj45_newton_insertion/source/rj45_newton/tasks/rj45_insert/rj45_insert_rewards.py
```

Implementation:

```text
source/rm75_rj45_coupled/tasks/rj45_insert/rewards.py
```

### 9.1 Positive reward gate

Positive shaping is allowed only when:

- lateral center error is less than `2 mm`;
- insertion depth is below the physical through-bottom depth;
- the `through_bottom` failure mask is false.

Depth-related terms use the tighter `1.5 mm` lateral-ready gate.

### 9.2 Reward terms and weights

| Logged term | Weight / form | Purpose |
| --- | --- | --- |
| `keypoint` | `0.15 * exp(-5 d)` | coarse clean target proximity |
| `lateral_position` | `0.75 * exp(-e_xy / 1.5 mm)` above the mouth | phase 1: center before descent |
| `axis` | `0.5 * exp(-axis/15°)` with entrance-distance fade | align without rewarding a stationary far-away pose |
| `depth` | target Gaussian plus a `0 -> 2` shallow-depth ramp | phase 2: eliminate the shallow insertion dead zone |
| `depth_progress` | `50 * clamp(positive Δdepth, 0, 0.5 mm)` | reward only forward progress |
| `depth_hold` | `0.75` inside `8–10.5 mm`, aligned and laterally ready | stabilize the mated pose |
| `success` | `10` | terminal task success |
| `action` | `-0.01 ||a||²` | action magnitude |
| `action_rate` | `-0.02 ||a-a_prev||²` | smoothness |
| `force` | `-0.02 relu(F-30 N)²` | excessive wrist force |
| `torque` | `-0.02 relu(T-3 N·m)²` | excessive wrist torque |
| `lateral_boundary` | `-200 * relu(e_xy-2 mm)` | recover from / avoid mouth escape |
| `far_from_entrance` | `-0.3 * relu(-depth-20 mm)` | prevent retreat reward hacking |
| `overshoot` | normalized penalty beyond usable depth | protect the cavity bottom |
| `cable_tension` | excess-squared penalty | cable safety |
| `cable_curvature` | normalized excess-squared penalty | cable safety |

For depth below the measured target, the reward uses the maximum of:

- a linear `0 -> 2` reward from mouth depth to target depth; and
- the `4.0`-peak target-depth Gaussian.

After the target depth, only the Gaussian remains. Retreat receives no
`depth_progress` reward.

### 9.3 State added for progress reward

`AsymmetricInsertionTaskCore` now stores per-environment:

- `previous_insertion_depth`;
- `has_previous_insertion_depth`.

Both are reset with the environment. The first post-reset transition receives zero
progress delta, preventing a reset pose from being rewarded as an action-produced
insertion.

### 9.4 Deliberate omission: no raw angle-only latch reward

The reward does not pay the policy merely for a large latch angle. Angle-only reward
could be hacked by striking or trapping the latch without completing insertion.
Latch angle remains a privileged Critic feature and a diagnostic.

Before a long run, the preferred hardening is a privileged episode-memory flag such
as `latch_deflection_seen` that requires:

1. a direct socket–latch contact pair;
2. sufficient normal force;
3. negative hinge deflection;
4. later release/rebound at valid depth.

Use that contact-backed event in success/metrics. Do not substitute an angle-only
gate.

## 10. Success and failure interfaces

Insertion success requires all conditions for 10 consecutive control steps:

| Condition | Threshold |
| --- | ---: |
| insertion depth | `>= 8 mm` |
| lateral error | `< 2 mm` |
| axis error | `< 0.05 rad` |
| plug speed | `< 0.01 m/s` |
| wrist force | `< 30 N` |
| cable tension | `< 0.5 N` |

Hard failures:

| Failure | Threshold |
| --- | ---: |
| `through_bottom` | depth `>= 11.2319089 mm` |
| `over_force` | wrist force `>= 45 N` |
| `over_torque` | wrist torque `>= 5 N·m` |
| `over_tension` | cable tension `>= 1 N` |
| `over_curvature` | cable curvature `>= 305 rad/m` |
| `non_finite` | any non-finite Critic observation |

Current limitation: success is geometric/kinematic/force-based and does not yet
remember that the latch completed the direct contact–deflection–release sequence.
The fixed proven geometry makes bypass difficult, but the contact-backed success
gate described above is still recommended before a long run.

## 11. Verified latch and pull-out evidence

### 11.1 Canonical combined result

Human-readable evidence:

```text
logs/sdf103_width_only_soft_vbd_density1e4_substeps12_latch_cycle_9p1mm_strict_latch_evidence.md
```

Canonical combined JSON:

```text
logs/sdf103_width_only_soft_vbd_density1e4_substeps12_latch_cycle_9p1mm_strict.json
```

Insertion-focused plot:

```text
logs/sdf103_width_only_soft_vbd_density1e4_substeps12_latch_cycle_9p1mm_strict_latch_insertion_window.png
```

Full plot:

```text
logs/sdf103_width_only_soft_vbd_density1e4_substeps12_latch_cycle_9p1mm_strict_latch_angle.png
```

Canonical source reports:

```text
logs/RJ45锁扣抗拔力测试/已插入状态/插入证据/report.json
logs/RJ45锁扣抗拔力测试/分级搜索/0.1牛精搜/原始撤回/report.json
logs/RJ45锁扣抗拔力测试/分级搜索/0.1牛精搜/最终证据/report.json
```

Measured results:

| Event | Result |
| --- | ---: |
| direct-contact insertion deflection | `-0.14637 rad` (`-8.39°`) |
| hold rebound angle | about `-0.0189 rad` |
| direct insertion socket–latch samples | 1307 in source report |
| loss of 8 mm retention | `39.05 N` gripper feedback |
| complete mouth exit | `39.92 N` gripper feedback |
| wall time at retention loss | `22.51 s` in pull-out run |
| wall time at mouth exit | `26.24 s` in pull-out run |

The two-decimal force values are per-step report precision. They do not imply that
contact discretization, controller loading rate, and model uncertainty are only
`0.01 N`.

### 11.2 Latest teacher-prior calibration

Directory:

```text
logs/PPO插入训练/教师先验/
```

Artifacts:

```text
教师插入奖励校准.json
教师插入奖励校准_latch_evidence.md
教师插入奖励校准_latch_angle.png
教师插入奖励校准_timeseries.csv
教师插入奖励校准_force_thresholds.json
已插入状态.npz
```

This run intentionally stopped after saving the latched snapshot, so its overall
pull-out acceptance is incomplete by design. Its insertion evidence is valid:

| Metric | Value |
| --- | ---: |
| completed solved steps | 2001 |
| early stop | `latched_snapshot_saved` |
| Actor / Critic shape | `40 / 66` |
| socket–latch contact steps | 1162 |
| direct-contact approach minimum angle | `-0.148776 rad` |
| maximum depth | `9.181261 mm` |
| hold final angle | `-0.018460 rad` |
| final saved depth | `8.737683 mm` |
| maximum socket–latch normal load in evidence report | `9.083 N` |
| through-bottom / non-finite / safety failures | 0 |
| G-COUP force ratio | exactly 1.0 on recorded samples |
| G-COUP minimum cosine | `0.99999988` |

The final task reward at the held insertion was `5.211904`:

```text
depth          3.816415
depth_hold     0.750000
axis           0.496170
keypoint       0.149279
depth_progress 0.000060
action        -0.000006
action_rate   -0.000012
total          5.211904
```

This verifies that the migrated reward is positive and dominated by insertion depth,
hold, alignment, and proximity at the physically validated mated state.

## 12. Prior work and experiment history

### 12.1 Completed engineering work

1. Imported the existing RM75/gripper and upstream RJ45 assets without duplicating
   them.
2. Moved plug, latch, cable and static socket collision ownership into the VBD
   connector world.
3. Added the compliant D6 arm-mount-to-plug connection.
4. Separated D6 internal reaction from external socket-contact feedback.
5. Added same-step contact-only feedback to the MJWarp mount and wrist observation.
6. Matched the upstream single-hinge latch spring, limits, rest angle and numerical
   density.
7. Replaced mixed raw-triangle/SDF connector contact with cached connector SDFs.
8. Added direct shape-pair socket–plug and socket–latch diagnostics.
9. Added far/mid/near-mouth teacher guards and persistent mount impedance after the
   mouth guard.
10. Added close-on-window/Ctrl-C partial JSON writing.
11. Added latch angle, force, depth, wall-clock plots and Markdown evidence.
12. Added inserted-state snapshot save/restore.
13. Implemented efficient staged pull-out force search rather than a single very
    slow `0–100 N` linear ramp.
14. Combined insertion and pull-out sources without deleting or overwriting the
    original evidence.
15. Migrated the older project's useful insertion reward phases to the current
    coupled task.

### 12.2 Important failed or non-authoritative trials

| Trial | Observation | Interpretation |
| --- | --- | --- |
| socket scale 1.00 | often could not insert after asset migration | migration/clearance mismatch; not proof that the latch model is wrong |
| 1.06 and larger transverse scaling | contact possible, but excessive clearance risk | useful diagnosis, not final geometry |
| 1.04 both transverse axes | could insert/hold, but enlarged latch clearance | not preferred because it changes more than width |
| light plug around 5.14 g, 6 substeps | large entrance impulse/ejection | insufficient numerical stability for this coupled RM75 path |
| very high plug density | stable but physically unsuitable for RM75 drive | numerical comparison only |
| raw latch angle with zero direct pair telemetry | visible bend but no strict proof | angle alone is non-authoritative |
| teacher/arm plus upstream world PD | oscillation/ejection | invalid dual-driver topology |
| long conservative `0–100 N` ramp | unnecessarily slow | replaced by `10 N -> 1 N -> 0.1 N` staged search |
| GUI run written to the canonical evidence name | overwrote the combined report | canonical output is now regenerated from immutable insertion/pull-out sources |

Detailed experiment commands and parameter explanations are preserved in:

```text
docs/example_contacts_rj45_plug.md
```

## 13. Reproduction commands

### 13.1 Upstream isolated contact/latch baseline

```bash
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl

uv run --directory /home/gtk/newton_rm75_ws/external/newton python \
  scripts/12_official_rj45_contact_force_probe.py \
  --viewer null \
  --num-frames 540 \
  --scripted-insertion \
  --scripted-approach-distance-m 0.030 \
  --scripted-approach-frames 180 \
  --scripted-hold-frames 180 \
  --scripted-withdraw-frames 180 \
  --report-path logs/official_rj45_latch_pd_bend_probe.json \
  --log-every 30
```

### 13.2 Reproduce the latest teacher-prior insertion

```bash
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl

/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python \
  scripts/08_smoke_rl_env.py \
  --stage insertion --teacher --steps 3000 --num-envs 1 \
  --visualizer none \
  --socket-sdf-collision --socket-width-scale 1.03 \
  --no-connector-rigid-contact-hard \
  --plug-density-kg-m3 10000 --num-substeps 12 --root-raw-feedback \
  --reset-anchors-path assets/runtime/rl/reset_anchors_sdf111_arm_side_1mm.json \
  --teacher-cavity-bias-toward-robot-m 0.0011 \
  --teacher-target-depth-m 0.0091 \
  --teacher-final-insertion-depth-limit-m 0.010 \
  --teacher-latch-cycle \
  --teacher-cycle-contact-deflection-force-n 1.0 \
  --teacher-cycle-contact-deflection-hold-steps 3 \
  --teacher-cycle-contact-release-force-n 0.5 \
  --teacher-cycle-contact-release-hold-steps 3 \
  --teacher-cycle-hold-steps 30 \
  --teacher-cycle-save-latched-snapshot \
    logs/PPO插入训练/教师先验/已插入状态.npz \
  --teacher-cycle-stop-after-snapshot \
  --teacher-cycle-deflection-angle-rad -0.10 \
  --teacher-cycle-hold-angle-rad -0.0142 \
  --teacher-cycle-hold-angle-tolerance-rad 0.01 \
  --teacher-cycle-retention-min-depth-m 0.008 \
  --teacher-max-insertion-step-m 0.0003 \
  --teacher-max-lateral-step-m 0.0003 \
  --teacher-max-rotation-step-rad 0.001 \
  --teacher-far-xy-step-m 0.0015 \
  --teacher-far-rotation-step-rad 0.005 \
  --teacher-mid-xy-step-m 0.0005 \
  --teacher-mid-rotation-step-rad 0.002 \
  --teacher-xy-cavity-half-extent-m 0.001 \
  --teacher-xy-hold-steps 5 \
  --teacher-near-mouth-start-depth-m -0.003 \
  --teacher-near-mouth-xy-half-extent-m 0.0004 \
  --teacher-near-mouth-xy-hold-steps 12 \
  --teacher-near-mouth-lateral-step-m 0.00005 \
  --teacher-near-mouth-rotation-step-rad 0.00025 \
  --teacher-contact-approach-depth-m -0.001 \
  --teacher-contact-max-insertion-step-m 0.00005 \
  --teacher-force-soft-n 8 \
  --teacher-force-retreat-n 15 \
  --teacher-force-retreat-step-m 0.0002 \
  --teacher-force-retreat-steps 6 \
  --report-file logs/PPO插入训练/教师先验/教师插入奖励校准.json
```

### 13.3 Regenerate the canonical combined evidence and insertion zoom

This command reads the separate insertion and pull-out sources. It does not rerun
physics:

```bash
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl

/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python \
  scripts/13_render_latch_cycle_evidence.py \
  logs/RJ45锁扣抗拔力测试/分级搜索/0.1牛精搜/原始撤回/report.json \
  --insertion-report \
    logs/RJ45锁扣抗拔力测试/已插入状态/插入证据/report.json \
  --output-report \
    logs/sdf103_width_only_soft_vbd_density1e4_substeps12_latch_cycle_9p1mm_strict.json
```

The exact staged `10 N -> 1 N -> 0.1 N` force-search commands are in
`docs/example_contacts_rj45_plug.md`, Section
“Fixed reproduction flow: execute the pull-out search from the inserted state”
(the section title is currently in Chinese).

## 14. PPO configuration and completed preflight

### 14.1 RSL-RL configuration

| Setting | Value |
| --- | --- |
| rollout steps per environment | 128 |
| configured maximum iterations | 3000 |
| save interval | 100 iterations |
| Actor MLP | `40 -> 256 -> 128 -> 64 -> 6`, ELU |
| Critic MLP | `66 -> 256 -> 128 -> 64 -> 1`, ELU |
| observation normalization | enabled for Actor and Critic |
| initial Gaussian action std | 1.0 |
| value loss coefficient | 1.0 |
| clipped value loss | enabled |
| PPO clip | 0.2 |
| entropy coefficient | 0.005 |
| learning epochs | 5 |
| mini-batches | 4 |
| learning rate | `3e-4`, adaptive |
| gamma / lambda | `0.99 / 0.95` |
| desired KL | 0.01 |
| max gradient norm | 1.0 |

### 14.2 New-reward preflight command

This command has already completed. It is safe to rerun, but it is not a useful
training run:

```bash
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl

/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python \
  scripts/11_train_rsl_rl.py \
  --task Newton-RM75-RJ45-Cable-Insert-Direct-v0 \
  --num_envs 1 \
  --max_iterations 1 \
  --seed 42 \
  --device cuda:0 \
  --visualizer none \
  --experiment_name rm75_rj45_ppo_insertion_reward_preflight \
  --run_name sdf103_teacher_calibrated_seed42 \
  --logger tensorboard \
  env.stage=insertion \
  'env.socket_local_scale=[1.03,1.0,1.0]' \
  env.reset_anchors_path=assets/runtime/rl/reset_anchors_sdf111_arm_side_1mm.json \
  env.plug_density_kg_m3=10000.0 \
  env.sim.physics.num_substeps=12 \
  env.sim.physics.solver_cfg.plug_root_unrelaxed_feedback=true \
  env.smoke_accumulate_joint_target=true
```

Output directory:

```text
logs/rsl_rl/rm75_rj45_ppo_insertion_reward_preflight/
  2026-07-29_18-04-50_sdf103_teacher_calibrated_seed42/
```

Observed preflight:

| Metric | Value |
| --- | ---: |
| iterations | 1 |
| total transitions | 128 |
| speed | 6 steps/s |
| Actor / Critic input | 40 / 66 |
| non-finite failures | 0 |
| through-bottom failures | 0 |
| over-force / torque / cable failures | 0 |
| mean task reward | `-1.6630` |
| lateral boundary term | `-1.5432` |
| lateral centering term | `+0.0168` |
| depth / progress / hold | 0 for this random rollout |

The negative random-policy reward is expected: the untrained Gaussian policy leaves
the tight mouth region. The useful checks are correct tensor interfaces, new reward
keys, finite optimization, valid simulator startup, and absence of false penetration
or safety failures.

### 14.3 Aborted old-reward provisional run

Before the older-project reward reference was supplied, a provisional 8-environment
run was started and then terminated. It reached only iteration 4 / 5120 transitions.
It used the old reward and is not a formal result:

```text
logs/rsl_rl/rm75_rj45_ppo_insertion/
  2026-07-29_17-52-37_sdf103_width_only_impedance_seed42/
logs/PPO插入训练/正式训练.log
```

Do not resume its checkpoint. The stale `logs/PPO插入训练/正式训练.pid` does not name
a live process.

## 15. Candidate future launch — do not run without approval

No formal process is active. Confirm with:

```bash
pgrep -af '[s]cripts/11_train_rsl_rl.py'
```

Recommended next execution is not 3000 iterations. First:

1. add the contact-backed latch event memory to success and metrics;
2. repeat CPU tests and the teacher insertion;
3. run an 8-environment, 20–50 iteration pilot;
4. inspect success, depth, boundary, force, latch-event and through-bottom curves;
5. only then authorize a longer run.

A candidate pilot command, intentionally recorded but not executed, is:

```bash
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl

/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python \
  scripts/11_train_rsl_rl.py \
  --task Newton-RM75-RJ45-Cable-Insert-Direct-v0 \
  --num_envs 8 \
  --max_iterations 50 \
  --seed 42 \
  --device cuda:0 \
  --visualizer none \
  --experiment_name rm75_rj45_ppo_insertion_pilot \
  --run_name sdf103_teacher_calibrated_seed42 \
  --logger tensorboard \
  env.stage=insertion \
  'env.socket_local_scale=[1.03,1.0,1.0]' \
  env.reset_anchors_path=assets/runtime/rl/reset_anchors_sdf111_arm_side_1mm.json \
  env.plug_density_kg_m3=10000.0 \
  env.sim.physics.num_substeps=12 \
  env.sim.physics.solver_cfg.plug_root_unrelaxed_feedback=true \
  env.smoke_accumulate_joint_target=true
```

## 16. Validation performed for this handoff

Code quality:

```text
Ruff: passed
```

CPU tests:

```text
38 passed in 3.95 s
```

Test command:

```bash
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  /home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python \
  -m pytest -q tests/unit tests/test_task_contracts.py
```

The plugin-autoload variable avoids an unrelated ROS Humble `launch_testing`
entry-point importing Python 3.10 packages into the Python 3.12 Isaac Lab
environment.

Physics checks:

- teacher insertion completed;
- direct socket–latch contact was present;
- deflection and rebound were measured;
- inserted-state snapshot was saved;
- new reward was positive at the held insertion;
- one PPO iteration completed;
- no PPO process remained after the check.

## 17. Known risks and recommended order of work

### P0 — before long PPO

1. Add direct-contact-backed latch event memory to the task success/metrics.
2. Decide whether accumulated joint-target control is the production PPO action
   semantics; rename the `smoke_` option if retained.
3. Freeze proven physics defaults or continue to require explicit overrides.
4. Add a regression test that a restored teacher insertion satisfies the new latch
   event sequence without through-bottom.

### P1 — pilot training

1. Run 8 environments for 20–50 iterations.
2. Track every reward term, success, direct latch event, maximum depth, force,
   through-bottom and lateral escape.
3. Evaluate deterministic checkpoints from the fixed 10 mm anchor.
4. Reject a checkpoint that reaches depth without direct latch deflection/rebound.

### P2 — curriculum and robustness

1. Add small lateral and attitude reset noise only after fixed-anchor learning is
   stable.
2. Add sensor noise/domain randomization gradually.
3. Replace the Actor's zero cable-tension placeholder with a valid cable-only
   measurement or remove it in a versioned observation interface.
4. Consider adding privileged wall-margin/four-corner geometry to the Critic, based
   on the older project, without silently changing checkpoint compatibility.
5. Validate multiple seeds before a long training commitment.

## 18. Final state at handoff

- Physical insertion with direct latch deflection: **proven**.
- Passive rebound after entrance shoulder: **proven**.
- Pull-out resistance and release threshold: **proven for the current model and
  loading protocol**.
- Canonical evidence preserved: **yes**.
- Teacher-prior insertion after reward migration: **completed**.
- New reward contract tests: **passed**.
- RSL-RL Actor 40 / Critic 66 preflight: **passed**.
- Formal PPO training: **not running**.
- Long-run checkpoint suitable for evaluation: **none**.

