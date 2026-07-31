# RJ45 Newton insertion current status

Date: 2026-07-16

## Executive status

The correct robot and fixture assets are now loaded in Isaac Lab, the robot base has been moved 0.15 m toward the socket, and the contact/wrench observation and over-force reward plumbing exists in code. However, the task is **not ready for insertion, TA.5 acceptance, reward acceptance, or training**.

The current blocking defect is below the IK layer: the environment computes non-zero joint target errors and non-zero PD efforts, but the Newton articulation does not physically move. The latest GUI test commanded visible motion on joints 2/4/6 and measured only 0.003 deg / 0.012 deg / 0.000 deg of actual range. Consequently the plug cannot reach the socket, no real contact force is produced, and TA.5 cannot pass.

Any older document or report claiming that TA.5 contact force or over-force behavior has already passed is superseded by the GUI measurements listed below.

## Completed work

### Asset and scene correction

- Robot asset source is `assets/scenes/RM75_fixed_gripper.usd`.
- The loaded articulation contains the rigid gripper and fixed RJ45 plug; runtime resolves the plug body as `rj45_plug` (body id 9).
- Fixture source is `assets/scenes/5.usd`.
- The fixture loader copies the socket, support cube, and table into each environment.
- Robot meshes receive collision APIs at runtime; the socket receives collision APIs and an optional collision proxy.
- Old `assets/RM75_FIXED_GRIPPER/RM75_FIXED_GRIPPER.usd` is not used by the active robot configuration.

### Scene placement

- Authored `5.usd` positions were measured as robot `(0, 0, 0.773466)` and socket `(0, -0.5, 0.784750)` in world coordinates.
- The robot base offset is `(0, -0.15, 0)`, moving the base 15 cm toward the socket along world -Y.
- GUI startup confirmed the active robot root at world Y = `-0.15`.

### Task plumbing implemented

- A plug `ContactSensor` is registered and initializes successfully on the Newton backend.
- Contact force is converted into a tool-frame six-axis wrench and EMA-filtered.
- Actor observation receives filtered wrench data.
- Critic observation receives clean wrench and contact-force magnitude.
- Reward code contains the squared over-force penalty and exposes `p_force` diagnostics.
- Over-force termination exists at twice the configured force limit.
- Absolute pose-target state, leash limiting, Jacobian IK, privileged socket/plug position access, and staged probe code are present.
- `scripts/19_staged_contact_probe.py` can run GUI-visible staged, privileged, root, and direct joint-control diagnostics and writes per-step CSV evidence.

### Stability work

- The pre-armature zero-action baseline passed: maximum plug drift `0.000175 mm`, maximum joint drift `2.79e-7 rad`, `ZERO_ACTION_DRIVE_STABLE=True`.
- Based on the local Newton actuator documentation, armature was changed from `0.0` to `0.1` for all seven externally driven joints.
- GUI startup confirms the runtime articulation uses armature `0.100` on every arm joint.

The zero-action acceptance test must be rerun after the armature change; the earlier pass is only a baseline, not a current acceptance result.

## Latest measured evidence

### Joint effort path: blocking failure

GUI test: `logs/joint_visible_gui_report.md`

- Requested smooth joint target amplitudes: joint2 `+/-8 deg`, joint4 `-/+6 deg`, joint6 `+/-8 deg`.
- Maximum joint-target error norm: `0.223508 rad`.
- Maximum computed PD effort norm: `12.251966 N m`.
- Measured joint2 range: `0.003190 deg`.
- Measured joint4 range: `0.011649 deg`.
- Measured joint6 range: `0.000000 deg`.

This proves that targets and PD calculations are non-zero, while physical joint motion is effectively zero. Increasing IK action amplitude cannot solve this defect.

### Staged action probes: no insertion

- Low-lead GUI run moved the plug only about `0.08 mm`.
- Higher visible-action GUI run moved the plug only about `0.185 mm`.
- No staged run produced non-zero contact force, actor wrench, or critic contact force.
- Best recent starting geometry remains approximately 180 mm above the socket and 45.5 mm laterally offset.

Relevant reports:

- `logs/staged_insert_attempt_gui_lowlead_report.md`
- `logs/staged_insert_attempt_gui_visible_report.md`
- `logs/staged_contact_probe_gui_small_amp_report.md`

### Reward sanity: not accepted

Latest `logs/reward_sanity_report.md` result:

- `REWARD_SHAPING_OK=False`.
- E1 clean approach failed.
- E2 misaligned descent passed only the negative success gate.
- E3 observed no contact force.
- `OVERFORCE_PENALTY_ACTIVE=False`.

The reward code path exists, but it has not been physically activated because the plug has not contacted the socket.

## Acceptance status

| Gate | Status | Evidence |
| --- | --- | --- |
| Correct fixed-plug robot asset | Complete | Runtime body list includes fixed gripper and `rj45_plug` |
| Correct `5.usd` fixture | Complete | Socket/table/support copied from `assets/scenes/5.usd` |
| Robot base moved 15 cm toward socket | Complete | Runtime root Y = `-0.15` |
| Robot mesh/socket collision setup | Implemented | Collision API and proxy startup logs |
| Zero-action hold | Previously passed; rerun required | Armature changed after the pass |
| Visible joint control | **Failed / blocker** | Non-zero PD effort, effectively zero joint movement |
| +Z/-Z and Jacobian action map | Not accepted | Cannot validate while effort does not move articulation |
| Staged contact probe | Failed | Plug does not reach socket; force remains zero |
| TA.5 contact force non-zero | Not complete | No physical contact observed |
| Wrench in actor/critic observations | Implemented, not physically validated | Values remain zero without contact |
| Over-force penalty path | Implemented, not physically validated | `p_force` remains zero in valid latest runs |
| 1000-step smoke after latest changes | Not run | Blocked behind control repair and stability rerun |
| TA.G3 reward sanity rerun | Failed/stale | Latest report has E1/E3 failures |
| Four-environment training | Not started | Required control/contact/reward gates are not met |

## Current blocker and likely fault boundary

`Rj45InsertEnv._apply_action()` computes gravity plus PD effort and calls `robot.set_joint_effort_target_index()`. Runtime diagnostics show the calculated effort is non-zero. Isaac Lab's Newton articulation then passes buffered effort through `write_data_to_sim()`, but the simulated joints do not respond.

The remaining investigation is the actuator/control-mode boundary, not IK geometry. The active robot uses `ImplicitActuatorCfg` with zero stiffness and damping while supplying manual effort targets. The next check is whether Newton requires an explicit actuator configuration or a different articulation effort binding for these imported joints. This must be proven with the direct joint probe before returning to Cartesian IK.

## Required next sequence

1. Repair the Newton joint effort path and rerun the GUI `joint_visible` probe until joints 2/4/6 visibly move and the measured ranges are materially non-zero.
2. Rerun zero-action hold with armature `0.1`; reject any collapse, drift, or non-finite state.
3. Validate the Jacobian Cartesian action map in GUI, beginning with a small world -Y move followed by world -Z.
4. Use privileged plug/socket positions for a staged approach and insertion attempt.
5. Require real non-zero plug contact force before evaluating wrench observations or over-force reward.
6. Rerun TA.5, the 1000-step four-environment smoke test, and TA.G3 reward sanity.
7. Start four-environment training only after all preceding gates pass.

## Modified implementation files

- `source/rj45_newton/robots/rm75_6f.py`
- `source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py`
- `source/rj45_newton/tasks/rj45_insert/rj45_insert_env.py`
- `scripts/19_staged_contact_probe.py`

The Python files contain local documentation references in their headers as required by `AGENTS.md`.
