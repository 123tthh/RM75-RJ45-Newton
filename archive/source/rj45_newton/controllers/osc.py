# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Batched operational-space impedance control."""

import torch


def damped_pinv(jacobian: torch.Tensor, damping: float = 1e-3) -> torch.Tensor:
    """Compute a damped right pseudo-inverse for batched 6x7 Jacobians."""
    jacobian_t = jacobian.transpose(1, 2)
    eye = torch.eye(jacobian.shape[1], device=jacobian.device, dtype=jacobian.dtype).unsqueeze(0)
    return torch.bmm(jacobian_t, torch.linalg.inv(torch.bmm(jacobian, jacobian_t) + damping * eye))


def osc_torque(
    twist_des: torch.Tensor,
    jacobian: torch.Tensor,
    joint_vel: torch.Tensor,
    kp_pos: float,
    kp_rot: float,
    damping_ratio: float,
    joint_pos: torch.Tensor,
    q_center: torch.Tensor,
    knull: float,
    gravity: torch.Tensor,
) -> torch.Tensor:
    """Map desired world-frame 6-D EE delta/twist to 7-D arm torque.

    The controller follows the project contract:
    ``tau = J.T @ (kp * twist_des - kd * J@qd) + (I - J#J)@knull(qc-q) + gravity``.
    """
    kp = twist_des.new_tensor([kp_pos, kp_pos, kp_pos, kp_rot, kp_rot, kp_rot]).view(1, 6)
    kd = 2.0 * damping_ratio * torch.sqrt(kp)
    ee_vel = torch.bmm(jacobian, joint_vel.unsqueeze(-1)).squeeze(-1)
    wrench = kp * twist_des - kd * ee_vel
    tau_task = torch.bmm(jacobian.transpose(1, 2), wrench.unsqueeze(-1)).squeeze(-1)

    jacobian_pinv = damped_pinv(jacobian)
    eye = torch.eye(jacobian.shape[2], device=jacobian.device, dtype=jacobian.dtype).unsqueeze(0)
    null_projector = eye - torch.bmm(jacobian_pinv, jacobian)
    tau_null_unprojected = knull * (q_center - joint_pos)
    tau_null = torch.bmm(null_projector, tau_null_unprojected.unsqueeze(-1)).squeeze(-1)
    return tau_task + tau_null + gravity


def operational_space_effort(jacobian: torch.Tensor, mass_matrix: torch.Tensor,
                             pose_error: torch.Tensor, ee_velocity: torch.Tensor,
                             kp: torch.Tensor, kd: torch.Tensor, null_effort: torch.Tensor | None = None) -> torch.Tensor:
    """Map a 6-D impedance wrench to joint efforts with optional null effort."""
    del mass_matrix  # reserved for dynamically consistent null-space projection
    wrench = kp * pose_error - kd * ee_velocity
    effort = torch.bmm(jacobian.transpose(1, 2), wrench.unsqueeze(-1)).squeeze(-1)
    return effort if null_effort is None else effort + null_effort
