# Isaac Sim Script Editor Index

Updated: 2026-07-21

Script Editor runs inside the open Omniverse Kit process and all tabs share the
same Python environment. Reference:
`/home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/development_tools/omniverse_script_editor.md`.

## Active read-only diagnostics

- `rm75_articulation_diagnostic.py` — topology, actuator, inertia, collision,
  gripper and runtime DOF audit.
- `realtime_joint_check.py` — live joint/actuator consistency check.

Both scripts are read-only and write generated reports under
`/home/gtk/rj45_newton_insertion/logs/`.

## Archive boundary

- `archive/stage_mutators/` contains completed repair scripts that can edit or
  save a stage. Do not run them against the current production scene.
- `archive/scene_inspection/` contains superseded generic stage exporters.
- `archive/reports/` contains the corresponding historical reports.

In particular, the archived `rm75_phase_a_patch.py` was last stored with its
mutation/save switches enabled. It is historical evidence, not a safe current
entry point. The downloaded vendor web snapshot was removed; parameter evidence
remains in `docs/官方模型.md` and Git history.

Current scene assets are considered repaired. Use the standalone Isaac Lab GUI
scripts in `scripts/` for collision, insertion and policy experiments.
