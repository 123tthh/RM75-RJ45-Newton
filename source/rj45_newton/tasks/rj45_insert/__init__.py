# 本地文档参考：
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/register_rl_env_gym.md
"""将 RJ45 直接强化学习任务注册到 Gymnasium。"""

import gymnasium as gym

# 供训练/评估脚本按任务 ID 查找环境类和 PPO 配置；关闭 Gym 检查以兼容 Isaac Lab 的向量环境接口。
gym.register(
    id="Isaac-Rj45-Newton-Insert-Direct-v0",
    entry_point="rj45_newton.tasks.rj45_insert.rj45_insert_env:Rj45InsertEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "rj45_newton.tasks.rj45_insert.rj45_insert_env_cfg:Rj45InsertEnvCfg",
        "rsl_rl_cfg_entry_point": "rj45_newton.tasks.rj45_insert.agents.rsl_rl_ppo_cfg:Rj45InsertPPORunnerCfg",
        # "rl_games_cfg_entry_point": "rj45_newton.tasks.rj45_insert.agents:rl_games_ppo_cfg.yaml",
    },
)
