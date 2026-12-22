# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/sensors/isaacsim_sensors_physics_effort.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Single-source flange F/T wrench interface."""

import torch


class WrenchEstimator:
    """FTS-only wrench estimator with bias/gravity correction and EMA filtering."""

    def __init__(self, num_envs: int, device: str | torch.device, alpha: float = 0.3):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.bias = torch.zeros((num_envs, 6), device=device)
        self.gravity = torch.zeros((num_envs, 6), device=device)
        self.ema = torch.zeros((num_envs, 6), device=device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.ema.zero_()
        else:
            self.ema[env_ids] = 0.0

    def set_bias(self, bias: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.bias = bias.to(device=self.bias.device, dtype=self.bias.dtype).clone()
        else:
            self.bias[env_ids] = bias.to(device=self.bias.device, dtype=self.bias.dtype)

    def set_gravity_compensation(self, wrench: torch.Tensor) -> None:
        self.gravity = wrench.to(device=self.gravity.device, dtype=self.gravity.dtype).clone()

    def estimate(self, raw_ft: torch.Tensor) -> torch.Tensor:
        corrected = raw_ft - self.bias - self.gravity
        self.ema = self.alpha * corrected + (1.0 - self.alpha) * self.ema
        return self.ema


def bias_correct(raw_wrench: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return raw_wrench - bias


def estimate_bias(samples: torch.Tensor) -> torch.Tensor:
    if samples.ndim < 2:
        raise ValueError("samples must contain a time dimension")
    return samples.mean(dim=0)
