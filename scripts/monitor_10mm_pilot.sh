#!/bin/bash
# 10mm Reset Pilot 训练监控脚本

echo "=========================================="
echo "10mm Reset Pilot 训练监控"
echo "=========================================="
echo ""
echo "训练配置:"
echo "  Reset 距离: 10-15mm (vs 35-50mm)"
echo "  Episode 长度: 15s"
echo "  动作尺度: 横向 1mm, 轴向 0.2mm"
echo "  目标: 解决横向逃逸问题"
echo ""
echo "成功标准:"
echo "  - Through-bottom < 5%"
echo "  - Lateral boundary > -50"
echo "  - Episode length > 100 步"
echo "  - Success rate > 0%"
echo ""
echo "=========================================="
echo ""

LOG_FILE="logs/pilot_10mm_training.log"

if [ ! -f "$LOG_FILE" ]; then
    echo "⏳ 等待训练日志生成..."
    sleep 3
fi

echo "📊 实时监控关键指标..."
echo ""

# 监控函数
monitor_training() {
    tail -f "$LOG_FILE" | while read line; do
        # 提取关键指标
        if echo "$line" | grep -q "Learning iteration"; then
            echo "$line"
        elif echo "$line" | grep -q "task/lateral_boundary"; then
            echo "  $line"
        elif echo "$line" | grep -q "task/through_bottom"; then
            echo "  $line"
        elif echo "$line" | grep -q "task/success"; then
            echo "  $line"
        elif echo "$line" | grep -q "Mean episode length"; then
            echo "  $line"
        elif echo "$line" | grep -q "Mean reward"; then
            echo "  $line"
        fi
    done
}

# 启动监控
monitor_training

echo ""
echo "=========================================="
echo "训练完成或中断"
echo "=========================================="
