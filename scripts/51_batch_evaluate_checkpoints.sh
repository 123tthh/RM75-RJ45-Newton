#!/bin/bash
# Batch evaluate three checkpoints on socket-seated scene

set -e

source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}
cd /home/gtk/rj45_newton_insertion

OUTPUT_DIR="logs/checkpoint_comparison_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUTPUT_DIR"

echo "Starting checkpoint comparison..."
echo "Output directory: $OUTPUT_DIR"

# Checkpoint paths
MODEL_299="logs/rsl_rl/phase_c_11mm_explicit_xy_then_descend_300/2026-07-28_16-54-34_fresh_seed42_300/model_299.pt"
MODEL_598="logs/rsl_rl/phase_c_11mm_explicit_xy_then_descend_300/2026-07-29_09-29-45_finetune_deep_progress_hold_300/model_598.pt"
MODEL_897="logs/rsl_rl/phase_c_11mm_explicit_xy_then_descend_300/2026-07-29_11-32-52_finetune_socket_seated_300/model_897.pt"

# Evaluate model_299
echo ""
echo "=========================================="
echo "Evaluating model_299.pt (baseline best success)"
echo "=========================================="
/home/gtk/miniconda3/envs/newton312/bin/python scripts/50_compare_checkpoints.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --checkpoint "$MODEL_299" \
  --episodes 100 \
  --seed 42 \
  --output_json "$OUTPUT_DIR/model_299_results.json" \
  --device cuda:0

# Evaluate model_598
echo ""
echo "=========================================="
echo "Evaluating model_598.pt (deep progress/hold tuning)"
echo "=========================================="
/home/gtk/miniconda3/envs/newton312/bin/python scripts/50_compare_checkpoints.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --checkpoint "$MODEL_598" \
  --episodes 100 \
  --seed 42 \
  --output_json "$OUTPUT_DIR/model_598_results.json" \
  --device cuda:0

# Evaluate model_897
echo ""
echo "=========================================="
echo "Evaluating model_897.pt (socket seated tuning)"
echo "=========================================="
/home/gtk/miniconda3/envs/newton312/bin/python scripts/50_compare_checkpoints.py \
  --task Isaac-Rj45-Newton-Insert-Direct-v0 \
  --checkpoint "$MODEL_897" \
  --episodes 100 \
  --seed 42 \
  --output_json "$OUTPUT_DIR/model_897_results.json" \
  --device cuda:0

# Generate comparison summary
echo ""
echo "=========================================="
echo "COMPARISON SUMMARY"
echo "=========================================="
echo ""
echo "model_299.pt (baseline):"
cat "$OUTPUT_DIR/model_299_results.json" | grep -E "success_rate|oob_rate|mean_insertion_depth_m|p95_insertion_depth_m|mean_success_depth_m"
echo ""
echo "model_598.pt (deep tuning):"
cat "$OUTPUT_DIR/model_598_results.json" | grep -E "success_rate|oob_rate|mean_insertion_depth_m|p95_insertion_depth_m|mean_success_depth_m"
echo ""
echo "model_897.pt (socket seated):"
cat "$OUTPUT_DIR/model_897_results.json" | grep -E "success_rate|oob_rate|mean_insertion_depth_m|p95_insertion_depth_m|mean_success_depth_m"
echo ""
echo "Results saved to: $OUTPUT_DIR"
