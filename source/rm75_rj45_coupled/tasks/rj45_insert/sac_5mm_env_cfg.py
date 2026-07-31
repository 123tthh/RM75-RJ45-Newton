"""Simplified environment configuration for SAC training

5mm fixed reset - no randomization
Purpose: Validate SAC can learn where PPO failed
"""

from rm75_rj45_coupled.tasks.rj45_insert.env_cfg import Rj45CableInsertEnvCfg


def create_sac_5mm_env_cfg() -> Rj45CableInsertEnvCfg:
    """Create simplified environment config for SAC validation."""

    env_cfg = Rj45CableInsertEnvCfg()

    # Basic settings
    env_cfg.scene.num_envs = 8
    env_cfg.stage = "insertion"
    env_cfg.episode_length_s = 15.0

    # CRITICAL: 5mm fixed reset - no randomization
    env_cfg.reset_distance_above_socket_m = 0.005
    env_cfg.reset_distance_max_above_socket_m = 0.005  # Same as min = fixed

    # Disable position randomization
    env_cfg.reset_position_noise_m = 0.0

    # Keep proven configurations from PPO
    env_cfg.action_position_scale_m = 0.001
    env_cfg.max_axial_action_step_m = 0.0002
    env_cfg.socket_local_scale = [1.03, 1.0, 1.0]
    env_cfg.plug_density_kg_m3 = 10000.0

    # Physics
    env_cfg.sim.physics.num_substeps = 12
    env_cfg.sim.physics.solver_cfg.plug_root_unrelaxed_feedback = True

    # Task settings
    env_cfg.smoke_accumulate_joint_target = False
    env_cfg.latch_event_required_for_success = False

    # Use reset anchors
    env_cfg.reset_anchors_path = "assets/runtime/rl/reset_anchors_sdf111_arm_side_1mm.json"

    return env_cfg


# For direct import
sac_5mm_env_cfg = create_sac_5mm_env_cfg()
