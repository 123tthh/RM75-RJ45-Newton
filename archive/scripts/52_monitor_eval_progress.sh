#!/bin/bash
# Monitor checkpoint evaluation progress

LOG_FILE=$(ls -t /home/gtk/rj45_newton_insertion/logs/checkpoint_eval_*.log 2>/dev/null | head -1)

if [ -z "$LOG_FILE" ]; then
    echo "No evaluation log found"
    exit 1
fi

echo "Monitoring: $LOG_FILE"
echo ""

# Check for completion markers
if grep -q "COMPARISON SUMMARY" "$LOG_FILE"; then
    echo "✓ Evaluation COMPLETED"
    echo ""
    tail -50 "$LOG_FILE"
else
    # Count completed episodes
    MODEL_299=$(grep -c "Episode.*model_299" "$LOG_FILE" 2>/dev/null || echo 0)
    MODEL_598=$(grep -c "Episode.*model_598" "$LOG_FILE" 2>/dev/null || echo 0)
    MODEL_897=$(grep -c "Episode.*model_897" "$LOG_FILE" 2>/dev/null || echo 0)

    echo "Progress:"
    echo "  model_299.pt: $MODEL_299/100 episodes"
    echo "  model_598.pt: $MODEL_598/100 episodes"
    echo "  model_897.pt: $MODEL_897/100 episodes"
    echo ""

    # Show last few lines
    echo "Recent output:"
    tail -20 "$LOG_FILE"
fi
