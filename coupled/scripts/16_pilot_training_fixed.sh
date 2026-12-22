#!/bin/bash
# Pilot training with fixes for through-bottom and lateral escape issues
# Based on diagnosis from docs/PPO_FAILURE_ANALYSIS_2026-07-30.md

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_ROOT"

PYTHON="/home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/bin/python"

# Key fixes:
# 1. Closer reset: 35-50mm instead of 100-200mm
# 2. Smaller actions: 1mm lateral, 0.2mm axial (was 2mm, 0.4mm)
# 3. Longer episodes: 15s instead of 8s
# 4. Disable accumulated joint target
# 5. Relax latch event requirement for pilot

echo "========================================="
echo "Running Pilot Training (50 iterations)"
echo "========================================="
echo "Fixes applied:"
echo "  - Reset distance: 35-50mm (was 100-200mm)"
echo "  - Lateral action: 1mm/step (was 2mm/step)"
echo "  - Axial action: 0.2mm/step (was 0.4mm/step)"
echo "  - Episode length: 15s (was 8s)"
echo "  - Accumulated target: disabled (was enabled)"
echo "  - Latch event required: false (was true)"
echo "========================================="

$PYTHON scripts/11_train_rsl_rl.py \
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

echo ""
echo "========================================="
echo "Pilot training completed!"
echo "========================================="
echo "Next steps:"
echo "  1. Check logs/rsl_rl/rm75_rj45_ppo_insertion_pilot_fixed/"
echo "  2. Look for:"
echo "     - Through-bottom rate < 10%"
echo "     - Mean episode length > 30 steps"
echo "     - At least some depth progress"
echo "  3. If successful, run full 200-iteration training"
echo "========================================="
