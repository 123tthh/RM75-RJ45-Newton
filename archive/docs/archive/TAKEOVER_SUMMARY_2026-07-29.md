# Takeover Summary - 2026-07-29

## Work Completed

### 1. Saved Current State
- Created git stash: `stash@{0}: On main: Pre-takeover snapshot 2026-07-29`
- All modified and untracked files preserved
- Can restore with: `git stash pop stash@{0}`

### 2. Problem Analysis
Created comprehensive OOB analysis in `docs/OOB_ANALYSIS_2026-07-29.md`:

**Key Issue**: OOB rate increased from 10.93% (model_299) to 32.06% (model_897)
- Success rate dropped from 51.85% to 13.64%
- Critical finding: `frac_envs_insertion_lateral_ready = 0.0` suggests lateral alignment never achieved

**Root Causes Identified**:
1. **Boundary penalty too weak**: Linear penalty of 50.0 weight can't compete with depth reward of 4.0
2. **Depth progress reward too high**: Weight of 100.0 (25x depth reward) incentivizes blind diving
3. **Reward gate inconsistency**: 2mm tolerance wider than 1.5mm lateral-ready threshold
4. **Lateral control constraint possibly bypassed**

### 3. Implemented Fixes

Modified `source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py`:

```python
# Fix 1: Increase boundary penalty weight
reward_boundary_weight = 200.0  # Was: 50.0 (4x increase)

# Fix 2: Reduce depth progress reward weight  
reward_depth_progress_weight = 50.0  # Was: 100.0 (50% reduction)

# Fix 3: Tighten reward gate to match control constraint
reward_center_tolerance_m = 0.0015  # Was: 0.002 (matches lateral_ready_m)
```

**Rationale**:
- 4x boundary penalty makes OOB violations more expensive
- 50% reduction in depth progress prevents blind diving for quick gains
- Consistent tolerance ensures reward gating matches control constraints

### 4. Checkpoint Evaluation

Created evaluation infrastructure:
- `scripts/50_compare_checkpoints.py`: Deterministic rollout evaluation script
- `scripts/51_batch_evaluate_checkpoints.sh`: Batch runner for all three checkpoints
- Fixed API compatibility issue with `handle_deprecated_rsl_rl_cfg()`

**Evaluation in progress** (background task) comparing:
- model_299.pt (baseline: 51.85% success, 10.93% OOB)
- model_598.pt (depth tuning: unknown performance on socket-seated scene)
- model_897.pt (latest: 13.64% success, 32.06% OOB)

All evaluated on the **same socket-seated scene** with 100 episodes each.

## Files Modified

### Source Code
- `source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py` (parameter fixes)

### Scripts Created
- `scripts/50_compare_checkpoints.py` (evaluation)
- `scripts/51_batch_evaluate_checkpoints.sh` (batch runner)

### Documentation Created
- `docs/OOB_ANALYSIS_2026-07-29.md` (detailed analysis)
- `docs/TAKEOVER_SUMMARY_2026-07-29.md` (this file)

## Next Steps (Recommended Order)

### Immediate (waiting for evaluation results)
1. **Review evaluation results** when background task completes
2. **Select best baseline checkpoint** based on:
   - Success rate (primary)
   - OOB rate (secondary)
   - P95 depth (tertiary)
   - Mean success depth (should be 8-11mm)

### Short-term (after selecting baseline)
3. **Verify fixes with short training run** (50 iterations):
   ```bash
   /home/gtk/miniconda3/envs/newton312/bin/python scripts/11_train_rsl_rl.py \
     --task Isaac-Rj45-Newton-Insert-Direct-v0 \
     --num_envs 64 --max_iterations 50 --headless --seed 42 \
     --experiment_name phase_d_11mm_oob_fixes_test \
     --run_name test_boundary_200_depth_progress_50 \
     --logger tensorboard --device cuda:0 \
     --resume --load_run <SELECTED_BASELINE_RUN> \
     --checkpoint <SELECTED_MODEL>.pt
   ```

4. **Monitor key metrics during test run**:
   - `frac_envs_out_of_bounds` (should decrease)
   - `success_rate` (should stabilize or increase)
   - `frac_envs_insertion_lateral_ready` (should become > 0.0)
   - `RewardTerms/p_boundary` (should increase when OOB)
   - `RewardTerms/r_depth_progress` (should be lower but still positive)

5. **If test successful, run full training** (300 iterations):
   - Same command but `--max_iterations 300`
   - Target: OOB < 15%, success > 40%

### Medium-term (if fixes insufficient)
6. **Implement exponential boundary penalty** if linear penalty still too weak:
   ```python
   normalized_oob = offset_from_bounds / 0.001
   p_boundary = weights.boundary * (torch.exp(normalized_oob) - 1.0)
   ```

7. **Investigate lateral-ready metric**: Check if it's only computed at episode end vs during episodes

8. **Consider curriculum modifications**: Progressive tightening of boundary tolerance

### Long-term (only if simpler fixes fail)
9. **Make OOB terminal** (controversial - handoff doc says to avoid)
10. **Revisit control constraint logic** to ensure it's actually enforcing lateral alignment

## Important Constraints (DO NOT VIOLATE)

From handoff document:
- ✅ Keep socket cavity wall/backstop unchanged
- ✅ Keep cavity axis as world -Z (verified correct)
- ✅ Keep success criteria strict (four corners inside)
- ✅ Do NOT整体 scale/translate /World/socket
- ✅ Socket floating fix (support_extension) is complete and correct
- ✅ Keep boundary escape diagnostic-only (for now)
- ✅ Use model_299 as baseline unless evaluation proves otherwise

## Current Status

### Completed Tasks
- [x] Save current state (git stash)
- [x] Analyze OOB problem
- [x] Implement parameter fixes
- [x] Create evaluation infrastructure
- [x] Launch checkpoint comparison

### In Progress
- [⏳] Checkpoint evaluation (background task running)

### Blocked/Waiting
- [ ] Select baseline checkpoint (waiting for evaluation)
- [ ] Test training run with fixes (waiting for baseline selection)
- [ ] Full training run (waiting for test validation)

## Recovery Instructions

If you need to revert all changes:
```bash
git stash pop stash@{0}
```

If you need to revert just the parameter changes:
```bash
git checkout source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py
```

## Contact Points

- Handoff document: `docs/CODEX_RJ45_11MM_HANDOFF_2026-07-29.md`
- OOB analysis: `docs/OOB_ANALYSIS_2026-07-29.md`
- Latest training log: `logs/train_phase_e_11mm_socket_seated_300.log`
- Evaluation output: `logs/checkpoint_comparison_YYYYMMDD_HHMMSS/`
