#!/usr/bin/env python3
# Local documentation reference:
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Phase-B API stub for RGB-D socket-pose estimation/distillation."""

import torch


class SocketPoseEstimator(torch.nn.Module):
    def forward(self, rgb: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Choose supervised pose estimation or DAgger/BC before implementation")


if __name__ == "__main__":
    raise NotImplementedError("Phase-B training is outside the current build scope")
