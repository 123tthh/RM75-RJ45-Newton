# Codex Task — Integrate new 11mm-cavity socket + validate + short train (300) + long train (1200)

> **A1 physical fix confirmed**: human user modified socket in SolidWorks — backstop raised so the
> usable cavity depth becomes **11 mm** (matching real RJ45 mated depth), socket top surface
> position UNCHANGED. This aligns sim's physical cavity depth with real hardware, so the "越深越好"
> over-insertion pathology (through_bottom = 33.3%) can no longer occur — plug physically stops at
> 11mm because of collision, not just because of reward shaping.
>
> This task integrates the new socket, updates dependent constants, validates the geometry chain
> is intact, then runs a short (300 iter) validation followed by the full 1200 iter training.
>
> **Time budget: ~30 min integration + 30 min validation + 300 iter (~1h) + 1200 iter (~7-8h).
> Total ~9-10 hours wall clock.**

---

## 0. Context you must load

- `logs/CURRENT_REWARD_FUNCTION_2026-07-24.md` — current reward composition
- `logs/STAGE_1_PHASE_A_BOUNDARY_FIX_report.md` — cavity boundary fix (uses live USD cavity corners)
- `constants.py` — `CAVITY_DEPTH_USABLE_M = 0.022384615`, cavity corners derived from USD
- `assets/socket/` — old socket model (22.4mm cavity, keep as backup)
- `source/rj45_newton/tasks/rj45_insert/rj45_insert_success.py` — success gate uses depth range
- `source/rj45_newton/tasks/rj45_insert/rj45_insert_env.py` — through_bottom logic uses depth threshold
- `source/rj45_newton/tasks/rj45_insert/rj45_insert_rewards.py` — r_depth uses CAVITY_DEPTH_USABLE_M

**Human user has (or will) place a new SolidWorks-exported STL or URDF for the new socket in
the uploads/ or assets/ directory.** Confirm the path with the user via a note in the report,
or scan common paths (`assets/socket/rj51_socket_urdf/`, `assets/RM75_FIXED_GRIPPER/`).

---

## 1. Sub-task 1 — verify what the human provided

Before touching anything, verify:

1. What files did the human provide? Likely:
   - New STL file for socket collision mesh (or the full URDF folder)
   - Possibly a new USD if they re-exported already
2. Read the new URDF (or STL geometry via `trimesh` or similar):
   - Confirm cavity entrance dimensions unchanged: 15.0 × 13.5 mm (the ±7.5 mm, ±6.75 mm entrance)
   - Confirm cavity depth **is now approximately 11 mm** (backstop 11mm below entrance plane)
   - Confirm socket outer shell dimensions unchanged (visual geometry)

3. **DO NOT proceed if any of these fail**:
   - Cavity entrance dimensions changed (that would break the boundary fix)
   - Cavity depth is not near 11 mm (may need to remake)
   - Socket outer position/orientation changed (that would break pre_insert_pose)

Log verification in `logs/STAGE_1_PHASE_A_11MM_SOCKET_integration_report.md`.

If files not found or verification fails, STOP and ask the user for correct files.

---

## 2. Sub-task 2 — backup old socket, integrate new one

1. **Backup** the current 22.4mm socket:
   ```
   assets/socket/_backup_22mm_cavity/  ← move old socket USD/URDF/STL here
   ```

2. **Import new socket**:
   - If human gave a URDF folder: run URDF-to-USD converter (same pipeline used in Actuator fix
     task), regenerate the socket USD.
   - If human gave only STL: replace collision mesh in existing URDF, re-import.
   - If human gave a USD: place directly.

3. **Update scene** (`assets/scenes/5.usd`):
   - Verify socket reference in the scene points at the new USD
   - Confirm socket world position/orientation is unchanged

4. **Verify runtime**: boot `04_smoke_test_env.py --num_envs 4 --steps 200`. Should pass, no NaN.

---

## 3. Sub-task 3 — update dependent constants

Only **one** constant must change if A1 is done correctly:

```python
# constants.py
# BEFORE:
CAVITY_DEPTH_USABLE_M = 0.022384615    # 22.38mm

# AFTER:
CAVITY_DEPTH_USABLE_M = 0.011           # 11mm — matches real RJ45 mated depth
```

**Verify these consts are UNCHANGED** (A1 preserved them):
- `CAVITY_CORNERS_LOCAL` — cavity entrance corners (position of 4 corners at entrance plane)
- Socket world position in `env_cfg.py`
- `PRE_INSERT_POSE_RAD` — plug 10mm above socket entrance, unchanged
- `PLUG_TARGET_QUAT_W` — orientation, unchanged
- Cavity entrance size (15 × 13.5 mm)

**If Codex thinks any other constant needs updating, STOP and report** — that means A1 wasn't
followed correctly, or there's a dependency I missed.

Update also (dependent on CAVITY_DEPTH_USABLE_M):

```python
# rj45_insert_success.py — success depth range
# BEFORE:
success_depth_min_m = 0.018        # 18mm
success_depth_max_m = 0.023        # 23mm (buffer above 22.38 usable)

# AFTER:
success_depth_min_m = 0.008        # 8mm — real RJ45 mated minimum
success_depth_max_m = 0.011        # 11mm — hard physical limit (matches backstop)
```

```python
# rj45_insert_env.py — through_bottom threshold
# BEFORE:
through_bottom = insertion_depth > 0.023
# AFTER:
# NO LONGER NEEDED — physical backstop at 11mm prevents deeper insertion
# But keep as safety net for any collision edge cases:
through_bottom = insertion_depth > 0.013   # 13mm — 2mm beyond backstop, only if collision fails
```

```python
# rj45_insert_rewards.py — r_depth shape (bell curve centered at mated depth)
# BEFORE (linear ascending to 22mm):
normalized_depth = (insertion_depth / CAVITY_DEPTH_USABLE_M).clamp(max=1.2)
r_depth = weights.depth * normalized_depth * align_factor * gate

# AFTER (Gaussian peak at 9.5mm):
target_depth_m = 0.0095                          # 9.5mm — center of success window
sigma_depth_m  = 0.0015                          # 1.5mm half-width
depth_bell = torch.exp(-((insertion_depth - target_depth_m) ** 2) / (sigma_depth_m ** 2))
r_depth = weights.depth * depth_bell * align_factor * gate
```

**Handcompute the incentive structure** (put in the report):
| Depth | depth_bell | r_depth (w=4) | total dense reward |
|---|---|---|---|
| 0 (hovering) | ~0 | ~0 | r_kp + r_axis ≈ 1.0 |
| 5mm | 0.005 | 0.02 | ~1.0 |
| 8mm | 0.53 | 2.1 | ~3.1 |
| **9.5mm (target)** | **1.0** | **4.0** | **~5.0** ← peak |
| 11mm (backstop) | 0.14 | 0.55 | ~1.55 (descends past peak) |

This teaches policy: "descend to 9.5mm and STAY there".

---

## 4. Sub-task 4 — geometry validation

Before any training, verify the new physics behaves as expected.

Write `scripts/49_validate_new_socket_depth.py`:

1. Boot env, `num_envs=1`, `env.reset()`.
2. Read cavity_corners from live USD (via existing boundary fix pipeline), confirm entrance
   dimensions still 15×13.5 mm.
3. `write_joint_state_to_sim(PRE_INSERT_POSE_RAD)`, read plug pose — should be at socket entrance +10mm.
4. Apply held `[0, 0, -1, 0, 0, 0]` action for 30 steps (scripted −Z descent).
5. Log depth and contact force per step.
6. **Expected**:
   - Plug enters socket, depth increases smoothly to ~11mm
   - Contact force spikes when plug hits backstop at ~11mm
   - Plug **cannot** descend past 11mm (physical stop)
7. Print: max depth reached, force at max depth, whether physical backstop worked.

If max_depth > 12mm without contact force spike → collision mesh doesn't have backstop → new
socket wasn't imported correctly. STOP and investigate.

Run also `07_zero_action_hold.py --warmup_steps 40 --hold_steps 200` → confirm DRIVE_STABLE=True
(nothing else should have changed).

Rerun `10_reward_sanity_probe.py` → E1 clean −Z descent should now hit peak r_depth around 9.5mm,
lateral <2mm, and success WILL fire (unlike before where success needed 18mm).

---

## 5. Sub-task 5 — short training (300 iter validation)

**Do NOT jump to 1200 iter. Validate first.**

```bash
python scripts/11_train_rsl_rl.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --num_envs 64 \
  --max_iterations 300 \
  --headless \
  --seed 42 \
  --experiment_name phase_a_11mm_socket_validation \
  env.curriculum_enabled=false
```

**Fresh from scratch** — old policy trained under 22mm target with linear depth reward, has
wrong habits. Starting fresh under new (bell-shaped, 9.5mm target, physical 11mm backstop) is
faster than unlearning.

Log every 25 iter:
- success_rate (train + deterministic eval at iter 300)
- mean_insertion_depth — should stabilize around 9-10mm (not climb to 22mm anymore)
- p95_insertion_depth — should be ~11mm (backstop-limited)
- through_bottom_rate — should be 0 or near-zero (physical stop prevents it)
- boundary_escape_rate — should drop from 66.7% as policy learns depth control
- r_depth mean — should reach ~2-4 quickly under bell reward

Deterministic eval at iter 300, 20 episodes.

**Verdict**:
- **V1_HEALTHY**: through_bottom ~0%, mean_depth near 9.5mm, deterministic success >5%. New geometry
  works. → PROCEED to 1200 iter.
- **V2_STUCK_SHALLOW**: mean_depth < 6mm, policy doesn't insert deep enough. Bell reward may be too
  narrow (σ too small). Report and stop.
- **V3_NEW_FAILURE**: physics divergence, NaN, or unexpected termination pattern. Investigate.

---

## 6. Sub-task 6 — long training (1200 iter)

**Only if V1_HEALTHY from sub-task 5**:

```bash
python scripts/11_train_rsl_rl.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --num_envs 64 \
  --max_iterations 1200 \
  --headless \
  --seed 42 \
  --experiment_name phase_a_11mm_socket_full \
  --resume logs/rsl_rl/phase_a_11mm_socket_validation/model_300.pt \
  env.curriculum_enabled=false
```

Resume from 300-iter checkpoint (already learning correct behavior, no reason to restart).
Total 1200 iter (i.e. 900 more after resume).

- Checkpoint every 50 iter
- Deterministic eval every 200 iter (iter 500, 700, 900, 1100, 1200)
- Same metrics as sub-task 5

**Verdict for full run**:
- **F1_CONVERGED**: deterministic eval >40% at iter 1200, mean_depth ~9.5mm, force <25N,
  through_bottom <5%. Phase A complete.
- **F2_PARTIAL**: 20-40%, upward trend but not converged. Consider more iter.
- **F3_LOW_PLATEAU**: 5-20%. Reward shape may still need tuning.
- **F4_REGRESSION**: worse than iter 300. Something in extended training broke.
- **F5_UNSTABLE**: physics divergence.

---

## 7. Final report

`logs/STAGE_1_PHASE_A_11MM_SOCKET_report.md`:

1. Files provided by human, integration steps.
2. Geometry verification results (sub-task 4).
3. Constants changed diff.
4. Handcomputed incentive structure table.
5. 300-iter validation curves + verdict.
6. 1200-iter full training curves + deterministic eval table.
7. Final F1-F5 verdict with best checkpoint identified.
8. Sim2real readiness assessment: success rate + mean depth + lateral + force — all in real RJ45
   deployment range?

---

## 8. Hard rules

- Do NOT change controller, actuator, observation code, or PPO hyperparameters.
- Do NOT touch cavity 4 corner extraction (it's from live USD, still correct).
- Do NOT change pre_insert_pose, PLUG_TARGET_QUAT_W, or robot init (A1 preserves them).
- If V2/V3 from sub-task 5 → STOP, don't start 1200 iter run.
- If any physical validation (sub-task 4) fails → STOP, socket wasn't imported correctly.
- Save every 50 iter checkpoints in the 1200 iter run.
- If human's new socket has ANY unexpected properties (dimensions changed, orientation different),
  STOP immediately — don't try to work around.

Final deliverables:
- `scripts/49_validate_new_socket_depth.py`
- `assets/socket/_backup_22mm_cavity/` (backup)
- New socket integrated in `assets/socket/` and `assets/scenes/5.usd`
- Updated `constants.py`, `rj45_insert_success.py`, `rj45_insert_env.py`, `rj45_insert_rewards.py`
- `logs/rsl_rl/phase_a_11mm_socket_validation/` (300 iter)
- `logs/rsl_rl/phase_a_11mm_socket_full/` (1200 iter, if V1)
- `logs/eval_11mm/` (deterministic evals)
- `logs/STAGE_1_PHASE_A_11MM_SOCKET_report.md`
- Git commit
