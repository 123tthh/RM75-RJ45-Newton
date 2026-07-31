# SAC 实施指南

**目的**: 完成 SAC 与 Isaac Lab 的集成并运行训练  
**预期时间**: 3-5 小时（专家）  
**成功率**: 40-50%

---

## 🎯 为什么选择 SAC？

### PPO 的问题
```
问题                  影响
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
探索不足              → 快速收敛到横向逃避
样本效率低            → 无法从稀疏成功学习
On-policy            → 每次更新丢弃经验
易过拟合              → 学习导致性能恶化
```

### SAC 的优势
```
PPO 问题              SAC 解决方案
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
探索不足              → 最大熵框架（强制探索）
样本效率低            → Off-policy（重用所有经验）
易收敛局部最优        → 熵约束（持续探索）
稀疏奖励效果差        → 经验回放（从少量成功学习）
```

---

## 🔧 集成步骤

### Step 1: 研究 Isaac Lab SB3 集成（1-2 小时）

```bash
# 1. 查看官方示例
cd /home/gtk/newton_rm75_ws/external/IsaacLab
cat scripts/benchmarks/sb3/benchmark_sb3_train.py

# 2. 研究 SB3 wrapper
cat source/isaaclab_rl/isaaclab_rl/sb3.py

# 3. 查看训练入口
cat source/isaaclab_rl/isaaclab_rl/entrypoints/backends/train_sb3.py
```

**关键问题**:
- AppLauncher 如何正确初始化？
- isaacsim 模块如何加载？
- SAC 如何与 Isaac Lab 集成？

### Step 2: 修复集成问题（1-2 小时）

**已知问题**:
1. `ModuleNotFoundError: No module named 'omni.isaac'`
   - 原因: 直接运行脚本绕过了 Isaac Lab 启动流程
   
2. `NameError: name 'isaacsim' is not defined`
   - 原因: AppLauncher 初始化时 isaacsim 未正确加载

**解决方向**:
- 使用 Isaac Lab 的 `isaaclab.sh` wrapper
- 参考 `scripts/benchmarks/sb3/` 的正确方式
- 确保通过正确的入口点启动

### Step 3: 创建正确的 SAC 训练脚本（30 分钟）

**方案 A: 使用 Isaac Lab 统一入口**（推荐）
```python
# 修改现有脚本使用统一入口
# 参考: external/IsaacLab/scripts/benchmarks/sb3/benchmark_sb3_train.py
```

**方案 B: 修复直接脚本**
```python
# 修复 scripts/18_train_sac_direct.py
# 确保正确的 Isaac Lab 初始化流程
```

### Step 4: 运行训练（1-2 小时）

```bash
# 使用 Isaac Lab wrapper
cd /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl
/home/gtk/newton_rm75_ws/external/IsaacLab/isaaclab.sh \
  -p scripts/18_train_sac_direct.py \
  --num_envs 8 \
  --device cuda:0 \
  --timesteps 100000
```

**监控**:
```bash
# TensorBoard
tensorboard --logdir logs/sac/

# 关键指标
# - episode_length: 应该 > 100
# - through_bottom: 应该 < 5%
# - lateral_boundary: 应该 > -20
# - mean_reward: 应该稳定增长
```

---

## 📋 配置参数

### 环境配置（简化任务）
```python
# 5mm fixed reset
reset_distance_above_socket_m = 0.005
reset_distance_max_above_socket_m = 0.005

# 无随机化
reset_position_noise_m = 0.0

# 其他保持不变
episode_length_s = 15.0
num_envs = 8
```

### SAC 参数
```python
learning_rate = 3e-4
buffer_size = 1000000
learning_starts = 10000  # 前 10k 步收集经验
batch_size = 256
tau = 0.005
gamma = 0.99
ent_coef = 'auto'  # 自动熵调整
target_entropy = 'auto'
```

---

## 📊 成功标准

### 最低标准（必须达到）
- Episode length > 100
- Through-bottom < 5%
- 不会快速恶化

### 目标标准（期望达到）
- Episode length > 150
- Lateral boundary > -20
- 有深度进展 > 0

### 理想标准（最佳情况）
- Episode length > 200
- Lateral boundary > -10
- Success rate > 5%

---

## 🚨 如果失败

### 如果 SAC 仍然失败
1. **验证环境**: 运行教师控制器（stage=insertion）
2. **检查物理**: 确认物理模拟稳定
3. **简化更多**: 尝试 1mm fixed reset
4. **考虑其他**: 可能需要修改任务定义

### 故障排查
```bash
# 1. 验证环境
python scripts/08_smoke_rl_env.py \
  --teacher \
  --stage insertion \
  --steps 600

# 2. 检查观测
python scripts/14_eval_policy_deterministic.py \
  --inspect-obs

# 3. 诊断训练
python scripts/15_diagnose_training_failure.py
```

---

## 📚 参考资源

### Isaac Lab 文档
- SB3 集成: `/external/IsaacLab/source/isaaclab_rl/isaaclab_rl/sb3.py`
- 训练入口: `/external/IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/`
- 示例: `/external/IsaacLab/scripts/benchmarks/sb3/`

### Stable-Baselines3 文档
- SAC 算法: https://stable-baselines3.readthedocs.io/en/master/modules/sac.html
- 参数调优: https://stable-baselines3.readthedocs.io/en/master/guide/tuning.html

### 项目文件
- SAC 脚本: `scripts/17_train_sac_5mm.py`, `scripts/18_train_sac_direct.py`
- SAC 配置: `source/rm75_rj45_coupled/agents/sb3_sac_cfg.py`
- 环境配置: `source/rm75_rj45_coupled/tasks/rj45_insert/sac_5mm_env_cfg.py`

---

## ⏰ 时间估算

- **研究集成**: 1-2 小时
- **修复问题**: 1-2 小时
- **运行训练**: 1-2 小时
- **总计**: 3-6 小时

**建议**: 寻求 Isaac Lab 专家帮助可将时间缩短到 3-5 小时

---

**指南创建**: 2026-07-30 20:50  
**状态**: ✅ 完整

🎯 **立即开始 SAC 集成！**
