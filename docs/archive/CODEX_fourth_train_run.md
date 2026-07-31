# Codex Task — Phase-A fourth training run: 3000 iter from scratch, honest reward

> Boundary fix verified: old best checkpoint (model_2500 from third run) scored 0/20 under the
> new cavity-bounds success gate. This confirms the 15-25% "successes" in prior runs were all
> desk-strike false positives. The reward is now honest — policy must actually seat the plug in
> the cavity to earn success.
>
> This is the fourth training run — **from scratch** (not resume), since the prior policies
> learned the wrong task (going around cavity to desk). Under the new gate, they'd have to
> unlearn desk-strike habit, which takes more compute than learning correct behavior from scratch.
>
> **Time budget: ~17-20 hours wall clock training + 30 min setup/report.**

---

## 0. Prerequisites

1. `logs/STAGE_1_PHASE_A_BOUNDARY_FIX_report.md` exists, verdict B1_CONFIRMED_FIXED.
2. Boundary fix committed (8bccb3a).
3. Old `model_2500.pt` scored 0/20 under new gate — verified.
4. Unit tests (11) passed.

If all pass, proceed. If any fail, STOP.

---

## 1. Sub-task 1 — training configuration

**Fresh training, NOT resume**. Prior checkpoints are useless under new reward.

```bash
python scripts/11_train_rsl_rl.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --num_envs 64 \
  --max_iterations 3000 \
  --headless \
  --seed 42 \
  --experiment_name phase_a_fourth_run_honest_gate \
  env.curriculum_enabled=false
```

**Config**:
- num_envs=64 (same as prior)
- max_iterations=3000 (up from 2000; new task is harder, needs more iter)
- Curriculum: STILL C0 (fixed socket). First prove learning under fixed conditions before
  adding jitter.
- Seed 42 (comparable to prior runs)
- Same PPO hyperparameters as prior — do NOT retune

**Checkpoint frequency**: every 100 iter (for eval sampling later).

---

## 2. Sub-task 2 — expanded monitoring

Log every 25 iter. Track these metrics — some are **new** because the reward changed:

**Standard**:
- success_rate, mean_reward, episode_length, mean_max_force, max_qd

**Reward composition** (unchanged terms):
- r_kp, r_axis, r_depth, r_success, p_force, p_action, p_overshoot

**NEW terms** (added by boundary fix):
- `p_boundary` — how often is policy hitting the boundary penalty?
- `mean_p_boundary_when_active` — when it fires, how big?

**Failure mode distinction** (critical for interpretation):
- `terminate_reason` frequency per episode:
  - `success` — good
  - `early_out_of_bounds` — policy going toward desk (BAD but expected early)
  - `timeout` — didn't succeed but didn't fail dramatically either
  - `force_limit` (if configured) — brute force

**Learning phase indicators**:
- Iter when first success occurs (should be later than prior runs — task is harder)
- Iter when success_rate crosses 5% consistently
- Iter when boundary penalty drops (policy learning to stay in bounds)

**Sim2real health**:
- mean_lateral_at_success — should be <1 mm (was 1-2 mm in prior runs, gate was 2 mm)
- mean_depth_at_success — new metric; should be in range [18, 22.38] mm
- mean_max_force at success — should be 10-25 N (real RJ45 range)

---

## 3. Sub-task 3 — deterministic eval at 500-iter intervals

Every 500 iter (iter 500, 1000, 1500, 2000, 2500, 3000), run 20-episode deterministic eval:

- Load current checkpoint
- Deterministic policy (no exploration noise)
- Fresh seeds per episode
- Record: success rate, mean lateral at success, mean depth at success, mean max force,
  termination reason distribution
- **Also record for successes**: was plug provably within cavity bounds? (Should be True for
  100% of successes under new gate — verify.)

Save as `logs/eval_fourth/eval_iter_{N}.json`.

**These are your source of truth**. Training-time success_rate has noise from PPO exploration;
deterministic eval is what a real deployment would see.

---

## 4. Sub-task 4 — early stop / warning conditions

**Hard stops** (abort training immediately):
- NaN/Inf in any loss or reward
- Physics divergence: max |qd| > 20 rad/s OR force > 100 N
- Value loss reboots after iter 500 (sign of hyperparameter mismatch under new reward)

**Progressive stops** (stop training but not a failure — save policy):
- success_rate > 60% (deterministic eval) — task solved
- Reached iter 3000

**Warning conditions** (log, don't stop):
- No success by iter 1000 — task may be harder than expected under new gate
- p_boundary growing at iter 2000 — policy still exploring boundary crossing
- Value loss oscillating > iter 1500 — critic struggling with new reward landscape

**If no success by iter 1500**: pause, human decides whether to:
- Continue (task genuinely hard, PPO needs more time)
- Adjust reward weights (w_depth up? w_success up?)
- Add curriculum from tighter start (C0 is currently at exact pre-insert; make it 0.5mm jitter)

---

## 5. Sub-task 5 — final report

`logs/STAGE_1_PHASE_A_FOURTH_TRAIN_report.md`:

1. **Config used**, wall time, seconds/iter.
2. **First-success milestone**: iter when success_rate first > 5% in deterministic eval.
3. **Curves**: success_rate, mean_reward, p_boundary, r_success, terminate_reason distribution
   over 3000 iter.
4. **Deterministic eval results table** at iter 500/1000/1500/2000/2500/3000.
5. **Verified integrity of successes**: confirm all deterministic-eval successes had plug
   within cavity bounds (should be 100% under new gate; if not, gate has a hole).
6. **Sim2real health at best checkpoint**:
   - mean lateral at success (target: <1 mm)
   - mean depth at success (target: 18-22 mm range)
   - mean max force at success (target: 10-25 N)
   - success rate (deterministic)
7. **Verdict**:
   - **G1_HONEST_LEARNING**: deterministic eval success_rate > 40%, force healthy, lateral
     tight. Policy is Phase A-quality under honest gate. Ready for Phase B (vision) or Phase C
     (deployment prep). This is the outcome we've been working toward for weeks.
   - **G2_LEARNING_BUT_SLOW**: 15-40% success, upward trend. May need more iter or reward
     tweak. Human decides.
   - **G3_PARTIAL_LEARNING**: 5-15% success, plateau. Reward composition needs adjustment.
   - **G4_NOT_LEARNING**: 0-5% success. Under new honest gate, task may need reward reshape
     (w_depth up, curriculum start easier, etc.)
   - **G5_UNSTABLE**: physics divergence.

---

## 6. Hard rules

- Do NOT modify reward, success, controller, actuator, curriculum, observation, or asset code.
- Do NOT tune PPO hyperparameters.
- Do NOT enable curriculum (Phase A first; curriculum is next after this converges).
- Do NOT resume from prior checkpoints — fresh training from scratch.
- Save every 100 iter (checkpoint) — best-checkpoint identification will be critical.
- Deterministic eval at 500-iter intervals is **mandatory**, not optional.
- If training run is interrupted or crashes, do NOT restart with different config — resume from
  last checkpoint using the training script's resume flag (this is a valid mid-run resume,
  different from the "resume from prior policy" prohibition above).

---

## Next task (after this one, based on verdict)

- **G1**: Move to Phase B (add socket pose estimator, replace GT with noisy estimate) or Phase
  C (real-robot F/T calibration + first sim2real trial).
- **G2/G3**: Reward retune task — probably w_depth, w_success rebalance.
- **G4**: Deeper diagnostic — likely curriculum design task (start with 0.5mm jitter and grow,
  IndustReal-style).
- **G5**: Physics investigation.

Final deliverables:
- Full training under `logs/rsl_rl/phase_a_fourth_run_honest_gate/`
- 6 deterministic eval JSON files under `logs/eval_fourth/`
- `logs/STAGE_1_PHASE_A_FOURTH_TRAIN_report.md`
- Best checkpoint identified with metrics
- Git commit (logs and report only, not scene/asset dirty changes)
