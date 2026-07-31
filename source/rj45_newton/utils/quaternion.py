# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_newton/isaaclab_newton.assets.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Quaternion convention helpers for Newton articulation data."""

from __future__ import annotations

import torch


def quat_normalize_wxyz(quat: torch.Tensor) -> torch.Tensor:
    """Normalize a wxyz quaternion and keep the scalar component non-negative."""
    quat = quat / torch.clamp(torch.linalg.norm(quat, dim=-1, keepdim=True), min=1.0e-12)
    return torch.where(quat[..., :1] < 0.0, -quat, quat)


def quat_xyzw_to_wxyz(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Convert Newton/IsaacLab articulation quaternions from xyzw to wxyz."""
    if quat_xyzw.shape[-1] != 4:
        raise ValueError(f"Expected quaternion last dimension to be 4, got {tuple(quat_xyzw.shape)}")
    return torch.cat((quat_xyzw[..., 3:4], quat_xyzw[..., 0:3]), dim=-1)


def quat_wxyz_to_xyzw(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Convert project-internal wxyz quaternions to IsaacLab math xyzw."""
    if quat_wxyz.shape[-1] != 4:
        raise ValueError(f"Expected quaternion last dimension to be 4, got {tuple(quat_wxyz.shape)}")
    return torch.cat((quat_wxyz[..., 1:4], quat_wxyz[..., 0:1]), dim=-1)


def quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply two wxyz quaternions."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def quat_inv_wxyz(q: torch.Tensor) -> torch.Tensor:
    """Invert a wxyz quaternion."""
    out = q.clone()
    out[..., 1:] *= -1.0
    return out / torch.clamp((q * q).sum(dim=-1, keepdim=True), min=1.0e-12)


def rotvec_to_quat_wxyz(rotvec: torch.Tensor) -> torch.Tensor:
    """Convert a rotation vector to a wxyz quaternion."""
    angle = torch.linalg.norm(rotvec, dim=-1, keepdim=True)
    half = 0.5 * angle
    axis = rotvec / torch.clamp(angle, min=1.0e-12)
    sin_half = torch.sin(half)
    quat = torch.cat((torch.cos(half), axis * sin_half), dim=-1)
    identity = torch.zeros_like(quat)
    identity[..., 0] = 1.0
    quat = torch.where(angle <= 1.0e-12, identity, quat)
    return quat_normalize_wxyz(quat)


def quat_to_rotvec_wxyz(q0: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
    """Return the world rotation vector that moves wxyz quaternion q0 to q1."""
    delta = quat_mul_wxyz(q1, quat_inv_wxyz(q0))
    delta = delta / torch.clamp(torch.linalg.norm(delta, dim=-1, keepdim=True), min=1.0e-12)
    delta = torch.where(delta[..., :1] < 0.0, -delta, delta)
    xyz = delta[..., 1:]
    sin_half = torch.linalg.norm(xyz, dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(sin_half, torch.clamp(delta[..., :1], min=-1.0, max=1.0))
    axis = xyz / torch.clamp(sin_half, min=1.0e-12)
    return axis * angle


def quat_rotate_wxyz(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate vectors by wxyz quaternions."""
    quat = quat_normalize_wxyz(quat)
    if vector.ndim == 1:
        vector = vector.unsqueeze(0).expand(quat.shape[0], -1)
    w = quat[..., 0:1]
    q_vec = quat[..., 1:4]
    t = 2.0 * torch.cross(q_vec, vector, dim=-1)
    return vector + w * t + torch.cross(q_vec, t, dim=-1)
