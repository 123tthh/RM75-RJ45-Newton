# PPO Training Failure Analysis & Fix Recommendations

## Date: 2026-07-30

## Training Run Analyzed
- Run: `latch_event_600iter_seed42`
- Iterations: 600/600 completed
- Success rate: **0%** (never achieved success)

## Critical Issues Identified

### 1. Through-Bottom Problem (38.67% rate)
**Symptoms:**
- 38.67% of episodes terminate by penetrating socket bottom
- Depth progress reward essentially zero (0.0000)
- Episodes terminate very quickly (~6.64 steps mean)

**Root Causes:**
- **Accumulated joint target drift**: `smoke_accumulate_joint_target=true` causes position error accumulation
- Reset at 100-200mm requires ~250-500 steps to reach socket at 0.4mm/step
- But episodes only last ~6 steps → policy never learns approach phase
- Action scale (2mm/step position, 0.4mm/step insertion axis) too large for 8mm cavity

**Proposed Fixes:**
1. **Reduce axial action limit**: Change `max_axial_action_step_m` from 0.0004 (0.4mm) to **0.0002** (0.2mm)
2. **Disable accumulated target initially**: Set `smoke_accumulate_joint_target=false` for pilot
3. **Closer reset for pilot**: Use `reset_distance_above_socket_m=0.035` (35mm pre-insert)
4. **Longer episodes**: Change `episode_length_s` from 8.0 to **15.0** seconds
5. **Stricter through-bottom termination**: Verify depth > 11.23mm triggers immediate termination

### 2. Lateral Boundary Escape (-96.43 penalty)
**Symptoms:**
- Massive lateral boundary penalty (-96.43)
- Policy escapes sideways instead of approaching socket
- Overshoot penalty also very high (-54.48)

**Root Causes:**
- Policy learns that lateral escape avoids through-bottom termination
- Reward structure doesn't sufficiently guide toward socket center
- Action scale (2mm/step) allows large lateral movements

**Proposed Fixes:**
1. **Reduce lateral action scale**: Change `action_position_scale_m` from 0.002 to **0.001** (1mm/step)
2. **Increase lateral boundary termination**: Add hard failure at >50mm lateral error
3. **Stronger centering reward**: Increase weight on lateral position reward
4. **Axial-only early training**: Consider constraining lateral movement for first 20 iterations

### 3. No Latch Events
**Symptoms:**
- Latch deflection seen: max 16.6%, recent 1.76%
- Latch event complete: max 12.6%, recent 0.89%
- Policy never reaches insertion depth

**Root Causes:**
- Episodes terminate before reaching socket (穿底 or lateral escape)
- `latch_event_required_for_success=true` is too strict when policy can't even approach

**Proposed Fixes:**
1. **Relax success criteria for pilot**: Set `latch_event_required_for_success=false`
2. **Reward depth milestones**: Add explicit rewards for 2mm, 4mm, 6mm depth
3. **Verify teacher succeeds**: Run teacher controller with same config first

## Pilot Training Recommendations

### Phase 1: 50-iteration Pilot (Validate Fixes)
```bash
python scripts/11_train_rsl_rl.py \
  --task Newton-RM75-RJ45-Cable-Insert-Direct-v0 \
  --num_envs 8 \
  --max_iterations 50 \
  --seed 42 \
  --device cuda:0 \
  --visualizer none \
  --experiment_name rm75_rj45_ppo_insertion_pilot_fixed \
  --run_name pilot_fixed_50iter_seed42 \
  --logger tensorboard \
  env.stage=insertion \
  env.episode_length_s=15.0 \
  env.reset_distance_above_socket_m=0.035 \
  env.reset_distance_max_above_socket_m=0.050 \
  env.action_position_scale_m=0.001 \
  env.max_axial_action_step_m=0.0002 \
  'env.socket_local_scale=[1.03,1.0,1.0]' \
  env.reset_anchors_path=assets/runtime/rl/reset_anchors_sdf111_arm_side_1mm.json \
  env.plug_density_kg_m3=10000.0 \
  env.sim.physics.num_substeps=12 \
  env.sim.physics.solver_cfg.plug_root_unrelaxed_feedback=true \
  env.smoke_accumulate_joint_target=false \
  env.latch_event_required_for_success=false
```

**Success Criteria for Pilot:**
- Through-bottom rate < 10%
- At least one episode reaches 4mm depth
- Mean episode length > 30 steps
- No lateral escape (lateral boundary penalty > -20)

### Phase 2: Teacher Validation
Before continuing training, verify scripted teacher can succeed:
```bash
python scripts/08_smoke_rl_env.py \
  --num-envs 1 \
  --steps 600 \
  --device cuda:0 \
  --teacher \
  --teacher-mode cartesian_impedance \
  --socket-sdf-collision \
  --socket-scale 1.03 1.0 1.0 \
  --plug-density-kg-m3 10000.0 \
  --num-substeps 12 \
  --plug-root-unrelaxed-feedback \
  --accumulate-joint-target
```

Expected: Teacher achieves insertion with latch event within 400 steps.

### Phase 3: Full Training (Only if Pilot Succeeds)
- 200 iterations with fixed configuration
- Monitor through-bottom rate every 10 iterations
- If through-bottom < 5% by iteration 50, continue to 600
- Add curriculum: gradually increase reset distance from 35mm to 100mm

## Configuration Changes Summary

| Parameter | Current (Failed) | Pilot (Recommended) | Notes |
|-----------|-----------------|---------------------|-------|
| `episode_length_s` | 8.0 | **15.0** | Allow more time to approach |
| `reset_distance_above_socket_m` | 0.1 | **0.035** | Start from pre-insert |
| `reset_distance_max_above_socket_m` | 0.2 | **0.050** | Tighter reset range |
| `action_position_scale_m` | 0.002 | **0.001** | Halve lateral action |
| `max_axial_action_step_m` | 0.0004 | **0.0002** | Halve axial action |
| `smoke_accumulate_joint_target` | true | **false** | Disable accumulation |
| `latch_event_required_for_success` | true | **false** | Relax for pilot |

## Root Cause: Task Too Hard for Random Init

The fundamental issue is that the task as configured is **too difficult**:
- Random reset 100-200mm away requires ~300 steps of precise approach
- But episodes only last ~120-250 steps (8s × 60Hz / decimation)
- With large action scales, random policy immediately穿底 or escapes laterally
- Policy never experiences rewards from being near socket

**Solution:** Start with easier task (close reset, small actions, long episodes), validate, then add curriculum.

## Next Steps

1. ✅ Complete deterministic evaluation of model_100, model_300, model_599
2. ✅ Verify diagnosis with TensorBoard plots
3. ⏳ Run teacher validation to confirm task is solvable
4. ⏳ Run 50-iteration pilot with fixes
5. ⏳ If pilot succeeds, run 200-iteration training
6. ⏳ Add curriculum and scale to 600 iterations

## Additional Recommendations

### Observation Quality
- Cable tension may still be placeholder (noted in handoff)
- Verify wrist wrench accurately reflects socket contact
- Check if plug_to_target_pose is computed correctly

### Reward Tuning
- Current reward highly negative (-151.09 mean)
- Consider normalizing rewards to [-1, 1] range per component
- Add explicit depth milestone bonuses

### Debugging Tools
- Add `--save-video` flag to save failure episodes
- Log plug depth, lateral error, and joint targets every step
- Create debug visualization showing plug trajectory

## References
- Diagnosis plot: `logs/training_diagnosis/diagnosis_2026-07-30_09-20-54_latch_event_600iter_seed42.png`
- Full analysis: `logs/training_diagnosis/analysis_2026-07-30_09-20-54_latch_event_600iter_seed42.json`
- Training log: `logs/PPO插入训练/training_600iter_latch_event.log`
