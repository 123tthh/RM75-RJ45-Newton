# Documentation Index

Updated: 2026-07-21

## Current entry points

1. `PROJECT_CONTEXT_AND_CONSTRAINTS.md` — authoritative project history, repeated-debugging
   conclusions, current geometry, public interfaces, training history and open work.
2. `PROJECT_STRUCTURE.md` — active code/asset dependency map and archive boundaries.
3. `run_commands.md` — current runtime, GUI, training and evaluation commands.
4. `asset_sources.md` and `../assets/README.md` — asset provenance and active/archive split.
5. `../scripts/README.md` — runnable scripts, asset tools and archived diagnostics.
6. `../script_editor/README.md` — read-only in-Kit diagnostics and archived stage mutators.
7. `../logs/README.md` — retained reports, checkpoints and generated-output policy.

## Current formal evidence

- `../logs/STAGE_1_0_ACTUATOR_FIX_report.md` — final Newton actuator fix.
- `../logs/STAGE_1a_constants_landed_report.md` — verified pre-insert reset and threshold audit.
- `../logs/STAGE_1_PHASE_A_FIRST_TRAIN_report.md` — instrumentation-limited first run.
- `../logs/STAGE_1_PHASE_A_SECOND_TRAIN_report.md` — low but real second-run learning signal.
- `../logs/third_final_report/STAGE_1_PHASE_A_THIRD_TRAIN_FINAL_REPORT.md` — third-run training and
  deterministic checkpoint comparison.
- `../logs/STAGE_1_PHASE_A_BOUNDARY_FIX_report.md` — socket-mouth false-success closure.
- `../logs/socket_inner_cavity_corners_from_usd.json` — current measured inner-mouth corners.

## Retained historical references

- `CURRENT_STATUS_2026-07-16.md`, `CURRENT_STATUS_2026-07-17_HANDOFF.md` and
  `CURRENT_STATUS_2026-07-20_WINDOW_HANDOFF.md` record what was believed at those times. They are
  useful evidence of failed paths, not current instructions.
- `PLAN_B_self_annotated.md`, `RL架构说明与评估.md`, `POSE_ALIGNMENT_GUIDE.md` and
  `RM75_位姿对齐指南_中文版.md` retain design rationale and alignment background.
- `官方模型.md` retains the RealMan model/parameter extract used during asset diagnosis.
- `FIRST_PHASE_A_TRAINING_GUIDE.md` describes the first-run workflow and is historical; current
  fourth-run commands are in `run_commands.md` and the master context.

## Removed prompt documents

The former `CODEX_*.md`, `CLAUDE_CODE_stage1_actuation_contact_staging.md`,
`PLAN_A_codex_build.md` and `PLAN_A2_RL_framework_harness.md` files were stage-by-stage agent
prompts. They accumulated stale coordinates, superseded hypotheses and repeated instructions, so
their verified conclusions were consolidated into `PROJECT_CONTEXT_AND_CONSTRAINTS.md` and the
prompt files were deleted.

Git history remains the recovery path when an exact historical task statement is needed.
