# Script Index

The importable task implementation is under `source/rj45_newton/`. Files in
this directory are command-line entry points or diagnostics, not alternate
environment implementations.

## Runtime and training

- `00_check_env.py`: runtime/import version check.
- `04_smoke_test_env.py`: short environment reset/step smoke test.
- `06_eval_policy.py`: policy evaluation.
- `11_train_rsl_rl.py`: RSL-RL training entry point.

`11_train_rsl_rl.py` is the only implemented training launcher. The obsolete
`05_train_state_policy.py` guidance wrapper was deleted; the unimplemented
Phase-B vision stub is retained under `archive/concepts/`.

## Current acceptance diagnostics

- `06_ee_delta_check_lab.py`: end-effector delta behavior.
- `10_reward_sanity_probe.py`: TA.G3 reward sanity.
- `18_jacobian_action_diagnostics.py`: Jacobian/action-map diagnostics.
- `19_staged_contact_probe.py`: GUI staged contact/insertion probe.
- `35_diag_socket_mesh_perf.py`: socket collision performance/contact probe.
- `36_diag_socket_mesh_profile.py`: socket mesh and triangle profiling.
- `37_read_socket_pose.py`: socket world-frame measurement.
- `38_measure_staging_pose.py`: current staging/pre-insert measurement.
- `42_diag_newton_collision_inventory.py`: active collision inventory.
- `43_dump_runtime_link_transforms.py`: runtime fixed-chain transform dump.
- `44_offline_ik_pre_insert.py`: offline pre-insert IK verification.
- `45_validate_pre_insert_pose.py`: Isaac Lab runtime pose validation.
- `47_manual_keyboard_insertion.py`: GUI manual contact/insertion probe.
- `48_diag_visualize_third_run_policy.py`: policy rollout visualization.

The resolved Stage 1.0 Newton actuation investigations (`20` through `31` and
the effort MRE) are under `archive/newton_actuation/`. Historical task documents
may still show their former top-level paths.

## Asset tools

Asset import and inspection tools live in `asset/`. They must write to the
active paths listed in `assets/README.md` and preserve backups under
`assets/archive/`.

- `asset/32_fit_rj51_socket_to_keyed_opening.py`: one-off keyed-opening fit.
- `asset/32_reimport_rm75_urdf.py`: fixed-plug RM75 re-import.
- `asset/33_verify_rm75_direct_effort.py`: post-import effort verification.
- `asset/40_align_socket_support.py`: historical socket/support alignment.
- `asset/41_align_robot_base_to_table.py`: historical robot/table alignment.

These tools can modify assets. Do not run them against the repaired production
scene without an explicit asset-editing task and backup.

## Archived code

- `archive/concepts/` contains non-runnable design skeletons.
- `archive/newton_actuation/` contains the completed 2026-07-16 actuator,
  damping and effort-path investigation.
- `archive/phase0/` contains the superseded standalone Phase-0 workflow, which
  referenced the removed `2.usd` and old asset tree.
- `archive/staging/` contains the superseded first staging-pose measurement;
  use top-level `38_measure_staging_pose.py` now.

Do not import or execute code from `scripts/archive/` for current acceptance.
