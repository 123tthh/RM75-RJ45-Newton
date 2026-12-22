#!/usr/bin/env python3
"""Direct SAC training - Simplified approach bypassing Isaac Lab complexities

This script directly creates the environment and trains with SAC
Avoids the Isaac Lab unified entrypoint integration complexity
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime

import torch

def main():
    """Main training function"""

    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timesteps", type=int, default=100000)
    args = parser.parse_args()

    print("="*80)
    print("SAC Training - Direct Approach (5mm fixed reset)")
    print("="*80)
    print(f"Num envs: {args.num_envs}")
    print(f"Device: {args.device}")
    print(f"Seed: {args.seed}")
    print(f"Total timesteps: {args.timesteps}")
    print("="*80 + "\n")

    # Import Isaac Lab after argparse
    from isaaclab.app import AppLauncher
    app_launcher = AppLauncher(
        argparse.Namespace(
            headless=True,
            device=args.device,
            num_envs=args.num_envs,
        )
    )
    simulation_app = app_launcher.app

    # Now import the rest
    from stable_baselines3 import SAC
    from stable_baselines3.common.vec_env import VecNormalize
    from stable_baselines3.common.callbacks import CheckpointCallback

    from isaaclab.envs import DirectRLEnv
    from isaaclab_rl.sb3 import Sb3VecEnvWrapper

    import rm75_rj45_coupled
    from rm75_rj45_coupled.tasks.rj45_insert import Rj45CableInsertEnvCfg

    # Create simplified environment config
    env_cfg = Rj45CableInsertEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device
    env_cfg.seed = args.seed

    # Simplified task config - 5mm fixed reset
    env_cfg.stage = "insertion"
    env_cfg.episode_length_s = 15.0
    env_cfg.reset_distance_above_socket_m = 0.005
    env_cfg.reset_distance_max_above_socket_m = 0.005
    env_cfg.reset_position_noise_m = 0.0
    env_cfg.action_position_scale_m = 0.001
    env_cfg.max_axial_action_step_m = 0.0002
    env_cfg.socket_local_scale = [1.03, 1.0, 1.0]
    env_cfg.plug_density_kg_m3 = 10000.0
    env_cfg.sim.physics.num_substeps = 12
    env_cfg.sim.physics.solver_cfg.plug_root_unrelaxed_feedback = True
    env_cfg.smoke_accumulate_joint_target = False
    env_cfg.latch_event_required_for_success = False
    env_cfg.reset_anchors_path = "assets/runtime/rl/reset_anchors_sdf111_arm_side_1mm.json"

    print("Creating environment...")
    env = DirectRLEnv(cfg=env_cfg)

    print("Wrapping for SB3...")
    env = Sb3VecEnvWrapper(env)

    print("Adding VecNormalize...")
    env = VecNormalize(
        env,
        training=True,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=0.99,
    )

    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f"logs/sac/direct_sac_5mm/{timestamp}"
    os.makedirs(log_dir, exist_ok=True)

    print(f"\nLog directory: {log_dir}")
    print("\nCreating SAC model...")

    # Create SAC model
    model = SAC(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        buffer_size=1000000,
        learning_starts=10000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        ent_coef='auto',
        target_entropy='auto',
        verbose=1,
        seed=args.seed,
        device=args.device,
        tensorboard_log=log_dir,
        policy_kwargs=dict(net_arch=[256, 256]),
    )

    print("\nSAC Model Created!")
    print("Configuration:")
    print("  Policy: MlpPolicy (256, 256)")
    print("  Learning rate: 3e-4")
    print("  Buffer size: 1,000,000")
    print("  Learning starts: 10,000")
    print("  Entropy: auto")
    print("\nStarting training...")
    print(f"Monitor with: tensorboard --logdir {log_dir}\n")

    # Checkpoint callback
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=f"{log_dir}/checkpoints",
        name_prefix="sac_model",
    )

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=checkpoint_callback,
            log_interval=10,
            tb_log_name="sac_5mm_fixed",
        )

        # Save final model
        model.save(f"{log_dir}/final_model")
        env.save(f"{log_dir}/vec_normalize.pkl")

        print(f"\n✅ Training complete!")
        print(f"Model saved to {log_dir}/final_model")

    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted")
        model.save(f"{log_dir}/interrupted_model")
        env.save(f"{log_dir}/vec_normalize.pkl")

    finally:
        env.close()
        simulation_app.close()

    print("\n" + "="*80)
    print("SAC Training Complete")
    print("="*80)


if __name__ == "__main__":
    main()
