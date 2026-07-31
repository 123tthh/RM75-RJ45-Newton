#!/bin/bash
# Monitor training progress for OOB fixes run

LOG_FILE=$(ls -t /home/gtk/rj45_newton_insertion/logs/train_oob_fixes_300_*.log 2>/dev/null | head -1)

if [ -z "$LOG_FILE" ]; then
    echo "No training log found"
    exit 1
fi

echo "Monitoring: $LOG_FILE"
echo ""

# Check for training iterations
LAST_ITER=$(grep "Learning iteration" "$LOG_FILE" | tail -1)

if [ -z "$LAST_ITER" ]; then
    echo "⏳ Training is initializing..."
    echo ""
    echo "Recent output:"
    tail -10 "$LOG_FILE" | grep -v "UserWarning"
else
    echo "✓ Training is running"
    echo ""
    echo "$LAST_ITER"
    echo ""

    # Extract key metrics from last iteration
    echo "Key Metrics (last iteration):"
    tail -200 "$LOG_FILE" | grep -E "success_rate|out_of_bounds|Mean reward|p_boundary|insertion_lateral_ready" | tail -10

    echo ""
    echo "Progress:"
    CURRENT=$(echo "$LAST_ITER" | grep -oP 'iteration \K\d+' | head -1)
    TOTAL=$(echo "$LAST_ITER" | grep -oP 'iteration \d+/\K\d+' | head -1)
    if [ ! -z "$CURRENT" ] && [ ! -z "$TOTAL" ]; then
        PERCENT=$((CURRENT * 100 / TOTAL))
        echo "  $CURRENT / $TOTAL iterations ($PERCENT% complete)"
    fi
fi

echo ""
echo "Log file size: $(du -h "$LOG_FILE" | cut -f1)"
echo "Last updated: $(date -r "$LOG_FILE" '+%Y-%m-%d %H:%M:%S')"
