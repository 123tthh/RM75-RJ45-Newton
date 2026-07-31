# Codex Task — Phase-A fifth training run: resume from 300-iter validation, extend to 3000 iter

> Reward scale fix validated: r_depth climbed from 0.035 → 3.17 (90× rise), deterministic eval at
> iter 300 = **2/20 = 10% honest success**. This is the first genuine learning signal — the fix
> unblocked PPO. Now commit to the long training that was withheld pending this validation.
>
> This run **resumes from the 300-iter validation checkpoint**, unlike run 4 which restarted
> from scratch. Rationale: run 4 restarted because its predecessor had learned the WRONG task
> (desk-strike). This time the 300-iter policy learned the RIGHT task under honest reward — no
> reason to throw it away.
>
> **Time budget: ~17-20 hours wall clock training + 30 min setup/report.**

---

## 0. Prerequisites

1. `logs/STAGE_1_PHASE_A_REWARD_SCALE_report.md` shows V1_DEPTH_RISING.
2. Checkpoint at iter 300 exists in `logs/rsl_rl/phase_a_reward_scale_validation/`.
3. Reward code changes committed (9d33e62).
4. 26 unit tests pass.
5. Deterministic eval at iter 300 = 2/20 confirmed.

If any fail, STOP.

---

## 1. Sub-task 1 — resume training with new telemetry

```bash
python scripts/11_train_rsl_rl.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --num_envs 64 \
  --max_iterations 3000 \
  --headless \
  --seed 42 \
  --experiment_name phase_a_fifth_run_honest_scaled_reward \
  --resume logs/rsl_rl/phase_a_reward_scale_validation/model_300.pt \
  env.curriculum_enabled=false
```

Config:
- Resume from iter 300 → target 3000 total (so 2700 more iter)
- num_envs=64 (unchanged)
- Curriculum: STILL C0 fixed — first prove convergence under fixed conditions
- Seed 42 (comparable)
- Same PPO hyperparameters
- **Checkpoint every 50 iter** (denser than prior runs — best-checkpoint identification will
  matter because training success oscillates)

---

## 2. Sub-task 2 — add missing telemetry (was flagged as gap in the validation report)

Add to the training-time metric logger, per iter:

**Insertion progress** (was missing in prior runs — the key learning-progress metric):
- `mean_insertion_depth` — mean across all envs, in mm
- `p95_insertion_depth` — best-case depth (top 5% envs)
- `frac_envs_at_depth_5mm` — fraction of envs with insertion_depth > 5mm (any progress)
- `frac_envs_at_depth_15mm` — fraction of envs with insertion_depth > 15mm (near-success)

**Boundary discipline**:
- `frac_envs_out_of_bounds` — how often is policy going out of cavity bounds?
- `mean_p_boundary` — is boundary penalty firing? Should trend DOWN as policy learns discipline.

**Reward composition** (already tracked, keep):
- r_kp, r_axis, r_depth, r_success, p_boundary, p_force, p_action

**Health**:
- max_qd (physical limit 3.9 rad/s)
- max_force per iter
- mean_force at success

---

## 3. Sub-task 3 — deterministic eval every 500 iter

At iter 500, 1000, 1500, 2000, 2500, 3000 (or on early stop): run 20-episode deterministic eval
using the current checkpoint.

**For each eval**, record:
- success rate (X/20)
- mean lateral at success (mm)
- mean depth at success (mm) — should be in [18, 23] mm
- mean max_force at success (N) — should be 10-25 N
- termination reason distribution
- **NEW**: verify all successes had plug within cavity bounds AND depth < 23mm (honest gate integrity check)

Save as `logs/eval_fifth/eval_iter_{N}.json`.

---

## 4. Sub-task 4 — early stop conditions

**Hard stops** (immediate abort):
- NaN/Inf in any loss or reward
- Physics divergence (max |qd| > 20 rad/s or force > 100 N)
- Value loss reboots after iter 500

**Success stop** (task solved, save and stop):
- Deterministic eval success_rate > 70% at any 500-iter checkpoint (task solved cleanly)

**Warning conditions** (log, don't stop):
- Deterministic eval success_rate not improving over 1000 consecutive iter (plateau)
- p_boundary rising after iter 1000 (policy drifting toward desk-strike again — unlikely with
  boundary penalty in place, but flag it)
- Value loss oscillating unpredictably

If plateau at <30% by iter 2000, don't stop — let run finish; human decides next intervention.

---

## 5. Sub-task 5 — final report

`logs/STAGE_1_PHASE_A_FIFTH_TRAIN_report.md`:

1. Config + resume verification (started from model_300.pt, correct).
2. Wall clock, seconds/iter.
3. **Curves**:
   - success_rate over iter (train + deterministic eval overlaid)
   - mean_insertion_depth over iter — should climb
   - frac_envs_at_depth_15mm — the "how many envs are near-success" curve
   - r_depth mean — should keep growing early, then plateau as policy converges
   - p_boundary — should trend down (policy learns bounds)
   - max_force, mean lateral at success
4. **Deterministic eval table** at iter 500 / 1000 / 1500 / 2000 / 2500 / 3000.
5. **Best checkpoint identified**: iter with highest deterministic eval success_rate.
   Its metrics:
   - success_rate (deterministic)
   - mean lateral at success
   - mean depth at success
   - mean max_force at success
   - integrity: all successes within cavity bounds & depth in [18, 23] mm
6. **Verdict**:
   - **G1_CONVERGED**: deterministic eval > 40%, force healthy (<30N), lateral tight (<1mm),
     depth in valid range. **Phase A complete.** Ready for Phase B (vision replacement) or
     Phase C (real-robot deployment prep). This is the outcome we've been working toward for
     weeks.
   - **G2_PARTIAL**: 20-40% success, upward trend but not yet converged. Options:
     extend more, adjust reward, or add gentle curriculum. Human decides.
   - **G3_LOW_PLATEAU**: 5-20% success, learning happening but stuck. Reward composition may
     need another rebalance.
   - **G4_REGRESSION**: <5% success after 3000 iter, despite starting from 10% at iter 300. The
     policy went backwards — something in the extended training broke it.
   - **G5_UNSTABLE**: physics divergence or NaN.

---

## 6. Hard rules

- Do NOT modify reward, success, controller, actuator, curriculum, observation, or asset code.
- Do NOT tune PPO hyperparameters.
- Do NOT enable curriculum jitter (still C0).
- Save every 50 iter — best-checkpoint identification requires dense sampling.
- Deterministic eval at 500-iter intervals is mandatory.
- If training crashes mid-run, resume from the last checkpoint (normal mid-run resume is fine).

---

## Next task (based on verdict)

- **G1**: Move to Phase B (SocketPoseEstimator + Phase B integration) or Phase C (real-robot F/T
  calibration + `movej_canfd` bridge). Human picks which route based on hardware readiness.
- **G2**: Reward tuning task — likely small adjustments (w_success up?), or gentle curriculum
  (0.5mm jitter).
- **G3**: Deeper reward-composition investigation, or curriculum from tighter (0.2mm) start.
- **G4/G5**: Diagnostic session.

Final deliverables:
- Full training under `logs/rsl_rl/phase_a_fifth_run_honest_scaled_reward/`
- 6 deterministic eval JSON files under `logs/eval_fifth/`
- `logs/STAGE_1_PHASE_A_FIFTH_TRAIN_report.md` with G1-G5 verdict
- Best checkpoint identified
- Git commit (report + logs only)
