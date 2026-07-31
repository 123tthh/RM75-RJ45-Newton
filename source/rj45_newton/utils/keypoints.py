# Local documentation reference:
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Keypoint transform helpers."""

import torch


def transform_points(position: torch.Tensor, rotation_matrix: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    return torch.matmul(points, rotation_matrix.transpose(-1, -2)) + position.unsqueeze(-2)
