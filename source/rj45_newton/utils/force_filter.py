# Local documentation reference:
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Exponential moving-average force filter."""

import torch


class ExponentialMovingAverage:
    def __init__(self, alpha: float):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.value: torch.Tensor | None = None

    def update(self, sample: torch.Tensor) -> torch.Tensor:
        self.value = sample.clone() if self.value is None else self.alpha * sample + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None
