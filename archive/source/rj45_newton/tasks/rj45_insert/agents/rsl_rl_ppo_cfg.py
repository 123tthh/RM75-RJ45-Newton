# 本地文档参考：
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_rl/isaaclab_rl.rsl_rl.md
"""RJ45 插入任务使用的主 RSL-RL PPO 超参数配置。"""

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class Rj45InsertPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """定义 rollout 长度、网络结构、保存周期及 PPO 优化器超参数。"""
    # 每个并行环境每轮收集 128 个控制步；第五轮为识别最佳策略，每 50 轮写入 checkpoint。
    num_steps_per_env = 128
    max_iterations = 3000
    save_interval = 50
    experiment_name = "rj45_newton_insert"
    # 策略网络仅消费 40 维可观测输入；价值网络另使用特权观测。
    actor = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0))
    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True)
    # 标准裁剪 PPO：KL 自适应学习率、GAE 和梯度范数限制均在此固定。
    algorithm = RslRlPpoAlgorithmCfg(value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
        entropy_coef=0.005, num_learning_epochs=5, num_mini_batches=4, learning_rate=3.0e-4,
        schedule="adaptive", gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0)
