#!/bin/bash
# V2 Pilot 实时监控

echo "=========================================="
echo "V2 Pilot (35mm + V2 Rewards) 监控"
echo "=========================================="
echo ""
echo "配置:"
echo "  - Reset: 35-50mm (稳定基线)"
echo "  - V2 奖励: 强中心吸引 + 深度耦合"
echo "  - 硬约束: >10mm 立即终止"
echo ""
echo "目标:"
echo "  - Lateral: -82.59 → -10~-20 (4-8x)"
echo "  - Success: 0% → 5-10%"
echo "  - Through-bottom: 保持 0%"
echo ""
echo "=========================================="
echo ""

tail -f logs/pilot_35mm_v2_training.log | while read line; do
    if echo "$line" | grep -q "Learning iteration"; then
        echo "$line"
    elif echo "$line" | grep -qE "(lateral_centering|lateral_penalty|depth_coupled|lateral_constraint|success|through_bottom)"; then
        echo "  $line"
    fi
done
