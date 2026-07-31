# OOB (Out-of-Bounds) Rate Analysis - 2026-07-29

## Problem Statement

The OOB rate increased dramatically during socket-seated finetuning:
- **Baseline (model_299)**: 10.93% OOB, 51.85% success
- **Latest (model_897)**: 32.06% OOB, 13.64% success

This is a 3x increase in boundary violations and ~4x decrease in success rate.

## Key Observations from Training Logs

### Late-stage metrics (iteration 895-896):
```
frac_envs_out_of_bounds: 0.3230 - 0.3352
success_rate: 0.0588
mean_p_boundary: 0.0107 - 0.0116
frac_envs_insertion_lateral_ready: 0.0000  ⚠️ CRITICAL
frac_envs_insertion_descent_blocked: 0.0000
p95_insertion_depth: 10.4968 mm
mean_insertion_depth: 4.64 mm
```

### Critical Finding: `frac_envs_insertion_lateral_ready: 0.0000`

This metric shows **zero environments** are achieving lateral alignment. This suggests:
1. The lateral alignment constraint may not be working as intended
2. OR the policy has learned to avoid the lateral-ready threshold entirely
3. OR the metric is only sampled at reset time (not during episodes)

## Root Cause Hypotheses

### Hypothesis 1: Boundary Penalty Too Weak
Current boundary penalty weight: `50.0`

From `rj45_insert_rewards.py:232-236`:
```python
p_boundary = torch.where(
    (offset_from_bounds > 0.0) & below_entrance,
    weights.boundary * offset_from_bounds,
    torch.zeros_like(offset_from_bounds),
)
```

The penalty is **linear** with offset distance. For a 2mm OOB offset:
- `p_boundary = 50.0 * 0.002 = 0.1`

But the depth reward can be as high as:
- `r_depth = 4.0 * depth_score * align_factor`
- At 9mm depth with good alignment: `r_depth ≈ 4.0 * 1.0 * 1.0 = 4.0`

**The depth reward dominates the boundary penalty by 40x**, allowing the policy to exploit OOB trajectories for depth reward.

### Hypothesis 2: Lateral Constraint Not Enforced During Training
The control constraint in `rj45_insert_control.py` should block descent when:
```python
lateral_ready = torch.linalg.norm(current_components[:, :2], dim=-1) <= lateral_ready_m
```

However, if `frac_envs_insertion_lateral_ready = 0.0`, either:
1. The metric is only computed at episode end (not during the episode)
2. The constraint is being bypassed
3. The policy never attempts to achieve lateral alignment

### Hypothesis 3: Control Constraint Parameters Too Loose
Current parameters:
```python
insertion_lateral_ready_m = 0.0015  # 1.5mm - required for descent
insertion_lateral_target_limit_m = 0.0010  # 1.0mm - target clamping
```

But the boundary escape diagnostic uses:
```python
boundary_escape_center_margin_m = 0.003  # 3mm
```

And the reward gate uses:
```python
reward_center_tolerance_m = 0.002  # 2mm
```

There's **inconsistency**: reward gate (2mm) is wider than lateral ready (1.5mm), possibly allowing reward before lateral alignment is truly achieved.

### Hypothesis 4: Depth Progress Reward Bypasses Lateral Gate
From `rj45_insert_rewards.py:193-199`:
```python
r_depth_progress = (
    weights.depth_progress  # 100.0 - very high!
    * torch.clamp(depth_progress_delta_m, min=0.0)
    * (insertion_depth > 0.0).to(dtype=insertion_depth.dtype)
    * lateral_ready.to(dtype=insertion_depth.dtype)
    * positive_reward_gate
)
```

This reward has weight **100.0**, which is 25x the depth reward weight. If the policy can make tiny depth progress even with lateral misalignment, this massive reward could reinforce OOB diving.

## Proposed Fixes (In Priority Order)

### Fix 1: Increase Boundary Penalty to Quadratic
Change from linear to quadratic penalty to make large violations much more expensive:
```python
p_boundary = torch.where(
    (offset_from_bounds > 0.0) & below_entrance,
    weights.boundary * offset_from_bounds.square(),  # Quadratic instead of linear
    torch.zeros_like(offset_from_bounds),
)
```

With 2mm OOB offset:
- Old: `50.0 * 0.002 = 0.1`
- New: `50.0 * 0.002^2 = 0.0002` (wait, this is worse!)

Actually, we should keep linear but **increase the weight**:
```python
reward_boundary_weight = 200.0  # Increased from 50.0
```

Now 2mm OOB: `200.0 * 0.002 = 0.4`, which is 10% of max depth reward. Still need more.

**Better approach: Exponential penalty**:
```python
normalized_oob = offset_from_bounds / 0.001  # Normalize by 1mm
p_boundary = weights.boundary * (torch.exp(normalized_oob) - 1.0)
```

### Fix 2: Verify Lateral-Ready Metric is Computed During Episodes
The metric `frac_envs_insertion_lateral_ready` should track how often agents achieve lateral alignment during episodes, not just at termination. Need to check the env implementation.

### Fix 3: Reduce Depth Progress Reward Weight
```python
reward_depth_progress_weight = 50.0  # Reduced from 100.0
```

This reduces the incentive to make blind depth progress without proper alignment.

### Fix 4: Make Reward Gate Consistent with Control Constraint
```python
reward_center_tolerance_m = 0.0015  # Match lateral_ready_m
```

This ensures reward gating is stricter and matches the control constraint threshold.

### Fix 5: Add OOB to Terminal Conditions (Controversial)
Currently, OOB is diagnostic-only. We could make it terminal:
```python
boundary_escape_terminates = True  # New flag
```

**Caveat**: The handoff doc explicitly says "Keep insertion attempts alive so boundary penalty can teach recovery." So this should be a last resort.

## Recommended Action Plan

1. **First**: Run the checkpoint comparison to confirm which baseline to use
2. **Then**: Apply Fix 1 (increase boundary penalty weight to 200.0)
3. **Then**: Apply Fix 3 (reduce depth progress weight to 50.0)
4. **Then**: Apply Fix 4 (tighten reward gate to 0.0015m)
5. **Test**: Run short 50-iteration finetune from best checkpoint
6. **If still failing**: Consider exponential boundary penalty or terminal OOB

## Notes

- Do NOT modify the cavity geometry or entrance coordinates
- Do NOT change the cavity axis (world -Z is correct)
- Do NOT make OOB terminal until simpler fixes are exhausted
- The socket floating fix is complete and correct - don't touch it
