# Codex Task — Fix reward-scale imbalance (r_depth) + 300-iter validation before committing to long train

> Fourth run: G4_NOT_LEARNING, 0/20 at every checkpoint. This is an HONEST 0 (the desk-strike
> exploit is closed), unlike prior runs' fake 15-46%. Root cause is a **reward-scale bug**, not a
> physics or geometry problem:
>
> - `r_depth = weights.depth(1.0) × insertion_depth(meters) × aligned × gate`
> - `insertion_depth` is in **meters**, so at full 22 mm insertion, `r_depth = 1.0 × 0.022 = 0.022`
> - Meanwhile `r_kp = 1.0 × exp(-5·kp_dist)` maxes at **1.0** — **45× larger than r_depth**
> - Policy's optimal strategy: hover at entrance collecting r_kp≈1.0 + r_axis≈0.5, because
>   descending 18 mm only adds +0.022 while risking p_boundary, p_force, and losing the `aligned`
>   mask. Hovering is rational. **This is a reward-shaping scale error, not a PPO failure.**
>
> Two secondary issues compound it:
> - `r_depth × aligned` uses a **hard boolean** mask (`axis_error < 2.865°`). When plug contacts a
>   wall and momentarily rotates past 2.865°, r_depth drops to zero — teaching the policy that
>   descending is dangerous.
> - `r_success = 10.0 × success` is a **sparse cliff** — needs 10 consecutive steps of
>   depth+lateral+align+velocity all satisfied, which random exploration essentially never hits
>   without dense depth guidance. r_success has been ~0 throughout all runs.
>
> This task fixes the three scale issues, then runs a SHORT 300-iter validation to confirm r_depth
> actually rises before committing to a 17h run.
>
> **Time budget: 1 hour edits + ~1 hour for 300-iter validation + report.**

---

## 0. Context you must load

- `source/rj45_newton/tasks/rj45_insert/rj45_insert_rewards.py` — the reward code (lines 55-109)
- `source/rj45_newton/tasks/rj45_insert/rj45_insert_env_cfg.py` — where RewardWeights defaults live
- `constants.py` — CAVITY_DEPTH_USABLE_M (0.022384615)
- `logs/STAGE_1_PHASE_A_FOURTH_TRAIN_report.md` — G4 verdict
- `logs/eval_fourth/` — the 0/20 eval results

Do NOT change: success criterion (the honest cavity-bounds gate stays), controller, actuator,
observations, assets, curriculum, PPO hyperparameters.

---

## 1. Sub-task 1 — fix r_depth scale (normalize + raise weight)

In `rj45_insert_rewards.py`, line 72:

```python
# BEFORE:
r_depth = weights.depth * insertion_depth.clamp(min=0.0) * aligned * positive_reward_gate

# AFTER: normalize depth to [0,1] over usable cavity depth, use soft align factor
normalized_depth = (insertion_depth.clamp(min=0.0) / CAVITY_DEPTH_USABLE_M).clamp(max=1.2)
align_factor = torch.exp(-axis_error / 15.0)   # same smooth form as r_axis, NOT a hard boolean
r_depth = weights.depth * normalized_depth * align_factor * positive_reward_gate
```

Two changes here:
- `insertion_depth / CAVITY_DEPTH_USABLE_M` → normalized 0..1 (at full insertion ≈ 1.0), clamped
  at 1.2 to allow slight overshoot signal without unbounded reward.
- `aligned` (hard bool) → `align_factor` (smooth exp). At 3° misalignment, factor ≈ 0.82 instead
  of 0 — descent reward degrades smoothly instead of cliff-dropping.

Import `CAVITY_DEPTH_USABLE_M` if not already imported in this file.

---

## 2. Sub-task 2 — rebalance weights

In `rj45_insert_env_cfg.py` (or wherever RewardWeights defaults are set), change:

```python
keypoint: float = 0.5    # was 1.0 — it saturates at 1.0 anyway; reduce so depth can dominate
alignment: float = 0.5   # unchanged
depth: float = 4.0       # was 1.0 — now with normalization, gives up to ~4.0 at full insertion
success: float = 10.0    # unchanged (sparse bonus, fine once dense depth guides toward it)
boundary: float = 50.0   # unchanged (desk-strike prevention)
action_l2: float = 0.01  # unchanged
force_excess: float = 0.02  # unchanged
```

**Resulting incentive structure** (verify by hand in the report):
- Hovering at entrance: r_kp(0.5) + r_axis(0.5) + r_depth(0) = **1.0**
- Inserted to 18mm aligned: r_kp(0.5) + r_axis(0.5) + r_depth(4.0 × 0.80 × ~1.0) ≈ **4.2**
- Descent now yields +3.2, not +0.022. Policy has strong incentive to insert.

Do NOT change any other weight. Do NOT touch p_boundary or p_force weights.

---

## 3. Sub-task 3 — unit test the new reward scale

Add/extend `tests/test_control_and_reward.py`:

1. At entrance (depth=0, kp_dist small, aligned): total dense reward ≈ 1.0.
2. At 18mm inserted (depth=0.018, kp_dist small, aligned): r_depth > 3.0, total > 4.0.
3. At 18mm inserted but misaligned 3° (axis_error=3°): r_depth degrades smoothly (>2.0, not 0).
4. Out of cavity bounds (gate=0): all positive terms zero, only penalties.
5. Verify r_depth at full insertion (22mm) is in the expected 3.5-4.5 range.

Run the tests, confirm pass.

---

## 4. Sub-task 4 — SHORT validation training (300 iter, NOT 3000)

**Do NOT launch a long run yet.** Run 300 iter to confirm r_depth actually rises:

```bash
python scripts/11_train_rsl_rl.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --num_envs 64 \
  --max_iterations 300 \
  --headless \
  --seed 42 \
  --experiment_name phase_a_reward_scale_validation \
  env.curriculum_enabled=false
```

Log every 10 iter:
- `r_depth` mean — **THE key metric**. Must show upward trend (was flat ~0.02 before).
- `r_kp`, `r_axis` means
- `success_rate` (train) — any non-zero is a positive sign
- `mean_insertion_depth` across all envs — are plugs going deeper over training?
- `p_boundary` mean — should stay low (policy shouldn't be going out of bounds)

Run a 20-episode deterministic eval at iter 300.

---

## 5. Sub-task 5 — report + verdict

`logs/STAGE_1_PHASE_A_REWARD_SCALE_report.md`:

1. Reward code diff (r_depth normalization + align_factor).
2. Weight changes table (before/after).
3. Hand-computed incentive structure (hover vs inserted).
4. Unit test results.
5. 300-iter validation:
   - r_depth trajectory (the critical plot)
   - mean_insertion_depth trajectory
   - success_rate (train + deterministic eval at iter 300)
6. **Verdict:**
   - **V1_DEPTH_RISING**: r_depth mean climbs over 300 iter AND mean_insertion_depth increases
     AND any deterministic success at iter 300. The scale fix worked. → RECOMMEND full 3000-iter
     run (the 17h run).
   - **V2_DEPTH_FLAT**: r_depth still flat despite the fix. Something else blocks insertion —
     investigate (maybe collision physically prevents entry, maybe obs missing signal). Do NOT
     launch long run.
   - **V3_UNSTABLE**: NaN, divergence, or force explosion from the reward change. Revert and
     investigate.

**Stop after the 300-iter validation. Do not auto-launch the 3000-iter run.** The human reviews
V1/V2/V3 and decides.

---

## 6. Hard rules

- Do NOT change success criterion, controller, actuator, observations, assets, or curriculum.
- Do NOT change PPO hyperparameters.
- Do NOT launch the 3000-iter run in this task — only the 300-iter validation.
- Only touch `rj45_insert_rewards.py` (r_depth formula) and the RewardWeights defaults.
- Keep the honest cavity-bounds gate exactly as-is — this task fixes DENSE reward, not success.
- If the 300-iter validation shows V2 (depth flat), STOP and report — do not try more weight
  tweaks blindly.

Final deliverables:
- Updated `rj45_insert_rewards.py` + RewardWeights defaults
- Updated `tests/test_control_and_reward.py`
- `logs/rsl_rl/phase_a_reward_scale_validation/` (300-iter run)
- `logs/STAGE_1_PHASE_A_REWARD_SCALE_report.md` with V1/V2/V3 verdict
- Git commit
