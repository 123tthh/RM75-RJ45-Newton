#!/usr/bin/env python3
"""SAC Training Script - Simplified Task (5mm fixed reset)

Purpose: Validate if SAC can solve the lateral escape problem that PPO failed
Config: 5mm fixed reset, no randomization, perfect alignment
Expected: Better exploration and learning compared to PPO
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime

import gymnasium as gym
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import VecNormalize

# Isaac Lab imports
from omni.isaac.lab.app import AppLauncher

# Parse arguments
parser = argparse.ArgumentParser(description="SAC training for RJ45 insertion")
parser.add_argument("--num_envs", type=int, default=8, help="Number of parallel environments")
parser.add_argument("--device", type=str, default="cuda:0", help="Device")
parser.add_argument("--seed", type=int, default=42, help="Random seed")
parser.add_argument("--total_timesteps", type=int, default=100000, help="Total timesteps")
parser.add_argument("--experiment_name", type=str, default="rm75_rj45_sac_5mm")
parser.add_argument("--run_name", type=str, default=None)
args_cli = parser.parse_args()

# Launch Isaac Sim
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Rest of imports after Isaac Sim launch
from omni.isaac.lab.envs import DirectRLEnv, DirectRLEnvCfg
from omni.isaac.lab_tasks.utils.wrappers.sb3 import Sb3VecEnvWrapper

import rm75_rj45_coupled  # noqa: F401
from rm75_rj45_coupled.tasks.rj45_insert import Rj45CableInsertEnvCfg


def main():
    """Main training function"""

    # Generate run name
    if args_cli.run_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"sac_5mm_fixed_{timestamp}"
    else:
        run_name = args_cli.run_name

    print("\n" + "="*80)
    print("SAC Training - Simplified Task (5mm fixed reset)")
    print("="*80)
    print(f"Experiment: {args_cli.experiment_name}")
    print(f"Run: {run_name}")
    print(f"Num envs: {args_cli.num_envs}")
    print(f"Total timesteps: {args_cli.total_timesteps}")
    print(f"Device: {args_cli.device}")
    print(f"Seed: {args_cli.seed}")
    print("="*80 + "\n")

    # Create environment config with simplified task
    env_cfg = Rj45CableInsertEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device

    # CRITICAL: Simplify the task for SAC validation
    env_cfg.stage = "insertion"
    env_cfg.episode_length_s = 15.0

    # 5mm fixed reset - no randomization
    env_cfg.reset_distance_above_socket_m = 0.005
    env_cfg.reset_distance_max_above_socket_m = 0.005  # Same as min = fixed

    # Disable position randomization
    env_cfg.reset_position_noise_m = 0.0

    # Disable orientation randomization (if exists)
    # env_cfg.reset_orientation_noise_rad = 0.0

    # Keep proven configurations from PPO
    env_cfg.action_position_scale_m = 0.001
    env_cfg.max_axial_action_step_m = 0.0002
    env_cfg.socket_local_scale = [1.03, 1.0, 1.0]
    env_cfg.plug_density_kg_m3 = 10000.0
    env_cfg.sim.physics.num_substeps = 12
    env_cfg.sim.physics.solver_cfg.plug_root_unrelaxed_feedback = True
    env_cfg.smoke_accumulate_joint_target = False
    env_cfg.latch_event_required_for_success = False

    # Create environment
    env = DirectRLEnv(cfg=env_cfg)

    # Wrap for Stable-Baselines3
    env = Sb3VecEnvWrapper(env)

    # Normalize observations and rewards
    env = VecNormalize(
        env,
        training=True,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=0.99,
    )

    # Setup logging directories
    log_dir = f"logs/sac/{args_cli.experiment_name}/{run_name}"
    os.makedirs(log_dir, exist_ok=True)

    # Setup callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=f"{log_dir}/checkpoints",
        name_prefix="sac_model",
    )

    # Create SAC model
    print("\n" + "="*80)
    print("Creating SAC Model")
    print("="*80)

    model = SAC(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        buffer_size=1000000,
        learning_starts=10000,  # Start learning after 10k steps
        batch_size=256,
        tau=0.005,  # Soft update coefficient
        gamma=0.99,  # Discount factor
        train_freq=1,  # Update after every step
        gradient_steps=1,
        ent_coef='auto',  # Automatic entropy tuning
        target_entropy='auto',
        use_sde=False,  # Don't use state-dependent exploration
        verbose=1,
        seed=args_cli.seed,
        device=args_cli.device,
        tensorboard_log=log_dir,
    )

    print("\nSAC Configuration:")
    print(f"  Learning rate: 3e-4")
    print(f"  Buffer size: 1,000,000")
    print(f"  Learning starts: 10,000")
    print(f"  Batch size: 256")
    print(f"  Entropy coef: auto")
    print(f"  Target entropy: auto")
    print("="*80 + "\n")

    # Start training
    print("Starting SAC training...")
    print("Monitor with: tensorboard --logdir logs/sac/\n")

    try:
        model.learn(
            total_timesteps=args_cli.total_timesteps,
            callback=checkpoint_callback,
            log_interval=10,
            tb_log_name=run_name,
        )

        # Save final model
        final_model_path = f"{log_dir}/final_model"
        model.save(final_model_path)
        print(f"\n✅ Training complete! Model saved to {final_model_path}")

        # Save VecNormalize stats
        env.save(f"{log_dir}/vec_normalize.pkl")
        print(f"✅ VecNormalize stats saved to {log_dir}/vec_normalize.pkl")

    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
        model.save(f"{log_dir}/interrupted_model")
        env.save(f"{log_dir}/vec_normalize.pkl")
        print(f"Model saved to {log_dir}/interrupted_model")

    finally:
        env.close()
        simulation_app.close()

    print("\n" + "="*80)
    print("SAC Training Session Complete")
    print("="*80)


if __name__ == "__main__":
    main()
