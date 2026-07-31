"""SAC Agent Configuration for RM75-RJ45 Insertion Task

This configuration uses Stable-Baselines3 SAC algorithm
Optimized for 5mm fixed reset (simplified task)
"""

from dataclasses import dataclass


@dataclass
class Sb3SacCfg:
    """Configuration for SAC agent using Stable-Baselines3."""

    # Algorithm
    policy: str = "MlpPolicy"

    # Training timesteps
    n_timesteps: int = 100000

    # SAC specific parameters
    learning_rate: float = 3e-4
    buffer_size: int = 1000000
    learning_starts: int = 10000
    batch_size: int = 256
    tau: float = 0.005
    gamma: float = 0.99
    train_freq: int = 1
    gradient_steps: int = 1

    # Entropy
    ent_coef: str = "auto"  # Automatic entropy tuning
    target_entropy: str = "auto"

    # Network architecture
    policy_kwargs: dict = None

    # Seed
    seed: int = 42

    # Logging
    verbose: int = 1

    def __post_init__(self):
        """Set default policy kwargs if not provided."""
        if self.policy_kwargs is None:
            self.policy_kwargs = {
                "net_arch": [256, 256],  # Two hidden layers
            }


# Create default configuration
agent_cfg = Sb3SacCfg()
