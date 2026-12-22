# RJ45 11mm Insertion Project - Current State & Next Steps

**Date**: 2026-07-29  
**Status**: OOB rate fix implemented, checkpoint evaluation in progress

---

## 🎯 Project Goal

Train RM75 robot arm to insert RJ45 plug vertically into 11mm deep socket with:
- Success depth: 8-11mm (target ~9.5mm)
- Plug aligned with world -Z axis
- All four plug corners inside socket entrance rectangle
- Socket properly seated on Cube surface (no floating)

---

## 📊 Current Problem

**Critical Issue**: Out-of-bounds (OOB) rate increased dramatically during socket-seated training

| Metric | Baseline (model_299) | Latest (model_897) | Change |
|--------|---------------------|-------------------|--------|
| Success rate | 51.85% | 13.64% | **-74%** ❌ |
| OOB rate | 10.93% | 32.06% | **+193%** ❌ |
| Mean depth | 4.36mm | 4.50mm | +3% |
| P95 depth | 9.84mm | 10.67mm | +8% |
| Success depth | 9.48mm | 8.62mm | -9% |

**Root cause**: Agents learned to exploit OOB trajectories because boundary penalty (50.0) was too weak compared to depth reward (4.0) and depth progress reward (100.0).

---

## ✅ Fixes Implemented

Modified `source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py`:

```python
# 1. Increased boundary penalty (4x stronger)
reward_boundary_weight = 200.0  # was: 50.0

# 2. Reduced depth progress reward (50% reduction)  
reward_depth_progress_weight = 50.0  # was: 100.0

# 3. Tightened reward gate to match control constraint
reward_center_tolerance_m = 0.0015  # was: 0.002
```

**Expected impact**:
- Stronger penalty for going OOB discourages lateral escapes
- Lower depth progress reward reduces incentive for blind diving
- Consistent tolerance prevents reward exploitation before proper alignment

---

## 🔄 In Progress

**Checkpoint Evaluation** (running in background):
- Comparing model_299.pt vs model_598.pt vs model_897.pt
- 100 episodes each on socket-seated scene
- Will determine which baseline to use for next training run

**Monitor progress**:
```bash
./scripts/52_monitor_eval_progress.sh
```

**Expected completion**: ~30-60 minutes (300 episodes total)

---

## 📋 Next Steps

### Step 1: Review Evaluation Results
Once evaluation completes, check:
```bash
cat logs/checkpoint_comparison_*/model_*.json
```

Select baseline based on:
1. **Success rate** (primary criterion)
2. **OOB rate** (must be low)
3. **P95 depth** (should reach deep insertion)
4. **Success depth** (should be 8-11mm)

**Likely choice**: model_299.pt (unless evaluation reveals otherwise)

### Step 2: Short Test Run (50 iterations)
Validate fixes with quick training:

```bash
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}
cd /home/gtk/rj45_newton_insertion

/home/gtk/miniconda3/envs/newton312/bin/python scripts/11_train_rsl_rl.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --num_envs 64 --max_iterations 50 --headless --seed 42 \
  --experiment_name phase_d_11mm_oob_fixes_test \
  --run_name test_boundary_200_depth_progress_50 \
  --logger tensorboard --device cuda:0 \
  --resume --load_run 2026-07-28_16-54-34_fresh_seed42_300 \
  --checkpoint model_299.pt
```

**Monitor these metrics**:
- `frac_envs_out_of_bounds` ← should **decrease**
- `success_rate` ← should **stabilize** or increase
- `RewardTerms/p_boundary` ← should be **higher** when OOB occurs
- `frac_envs_insertion_lateral_ready` ← should become **> 0.0**

**Success criteria for test run**:
- OOB rate drops below 25% (from 32%)
- Success rate stays above 10%
- No crashes or NaN losses

### Step 3: Full Training Run (300 iterations)
If test successful, run full training:

```bash
/home/gtk/miniconda3/envs/newton312/bin/python scripts/11_train_rsl_rl.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --num_envs 64 --max_iterations 300 --headless --seed 42 \
  --experiment_name phase_d_11mm_oob_fixes_full \
  --run_name finetune_boundary_200_depth_50 \
  --logger tensorboard --device cuda:0 \
  --resume --load_run 2026-07-28_16-54-34_fresh_seed42_300 \
  --checkpoint model_299.pt
```

**Target metrics**:
- Success rate: > 40% (ideally recover toward 50%)
- OOB rate: < 15%
- P95 depth: > 9mm
- Success depth: 8-11mm

### Step 4: If Fixes Insufficient
If OOB rate still > 20% after full training:

**Option A - Exponential boundary penalty**:
```python
# In rj45_insert_rewards.py, replace linear penalty with:
normalized_oob = offset_from_bounds / 0.001
p_boundary = weights.boundary * (torch.exp(normalized_oob) - 1.0)
```

**Option B - Further reduce depth progress**:
```python
reward_depth_progress_weight = 25.0  # Even more conservative
```

**Option C - Make OOB terminal** (last resort):
```python
# In rj45_insert_env_cfg.py:
boundary_escape_terminates = True  # New flag
```

---

## 🛠️ Tools & Scripts

| Script | Purpose |
|--------|---------|
| `scripts/50_compare_checkpoints.py` | Evaluate single checkpoint |
| `scripts/51_batch_evaluate_checkpoints.sh` | Compare all 3 checkpoints |
| `scripts/52_monitor_eval_progress.sh` | Monitor evaluation status |
| `scripts/11_train_rsl_rl.py` | Main training wrapper |

---

## 📚 Key Documents

| Document | Description |
|----------|-------------|
| `docs/CODEX_RJ45_11MM_HANDOFF_2026-07-29.md` | Original handoff document |
| `docs/OOB_ANALYSIS_2026-07-29.md` | Detailed OOB problem analysis |
| `docs/TAKEOVER_SUMMARY_2026-07-29.md` | Work completed summary |
| `docs/CURRENT_STATUS.md` | This file |

---

## 🔒 Constraints (DO NOT VIOLATE)

✅ Socket cavity geometry is **FIXED** - do not modify wall/backstop  
✅ Cavity axis is world **-Z** - verified correct, do not change  
✅ Success criteria uses **strict four-corner** check - keep it  
✅ Socket floating fix complete - do not touch `support_extension`  
✅ Boundary escape is **diagnostic only** (for now)  
✅ Use `model_299` as baseline (unless evaluation proves otherwise)

---

## 💾 Recovery

**Restore original state**:
```bash
git stash pop stash@{0}
```

**Revert only parameter changes**:
```bash
git checkout source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py
```

---

## 📞 Status Summary

**Completed** ✅:
- Problem diagnosis (OOB rate analysis)
- Parameter fixes implemented
- Evaluation infrastructure created
- Git state saved

**In Progress** ⏳:
- Checkpoint comparison evaluation

**Blocked** 🔒:
- Baseline selection (waiting for evaluation)
- Test training run (waiting for baseline)
- Full training run (waiting for test validation)

---

**Last Updated**: 2026-07-29 14:10  
**Next Action**: Wait for checkpoint evaluation to complete (~30min), then select baseline and run test training.
