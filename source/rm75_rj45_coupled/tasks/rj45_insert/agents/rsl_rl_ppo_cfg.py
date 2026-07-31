# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_rl/isaaclab_rl.rsl_rl.md
# /home/gtk/Downloads/CODEX_RM75_RJ45_MJWARP_VBD_COUPLED_RL_BUILD_v2_VERIFIED.md
# /home/gtk/rj45_newton_insertion/source/rj45_newton/tasks/rj45_insert/agents/rsl_rl_ppo_cfg.py
"""Standard asymmetric RSL-RL PPO configuration for Stage R."""

import os

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class Rj45CableInsertPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    device = os.environ.get("RM75_RSL_RL_DEVICE", "cuda:0")
    obs_groups = {
        "actor": ["policy"],
        "critic": ["critic"],
    }
    num_steps_per_env = 128
    max_iterations = 3000
    save_interval = 100
    experiment_name = "rm75_rj45_coupled_stage_r"
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
