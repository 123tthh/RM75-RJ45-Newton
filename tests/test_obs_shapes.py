# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
import torch
from rj45_newton.tasks.rj45_insert.rj45_insert_observations import build_actor_observation, build_critic_observation


def test_actor_shape_and_j7_periodicity():
    q = torch.zeros((2, 7))
    pos = torch.zeros((2, 3))
    quat = torch.zeros((2, 4))
    wrench = torch.zeros((2, 6))
    action = torch.zeros((2, 6))
    obs = build_actor_observation(q, pos, quat, wrench, pos, quat, pos, action)
    assert obs.shape == (2, 40)
    q[:, 6] = 2.0 * torch.pi
    wrapped = build_actor_observation(q, pos, quat, wrench, pos, quat, pos, action)
    assert torch.allclose(obs[:, 6:8], wrapped[:, 6:8], atol=1e-6)


def test_actor_preserves_privileged_target_delta_in_last_three_slots():
    q = torch.zeros((2, 7))
    pos = torch.zeros((2, 3))
    quat = torch.zeros((2, 4))
    wrench = torch.zeros((2, 6))
    action = torch.zeros((2, 6))
    target_delta = torch.tensor([[0.1, -0.2, -0.9], [-0.3, 0.4, -0.5]])
    actor = build_actor_observation(
        q,
        pos,
        quat,
        wrench,
        pos,
        quat,
        pos,
        action,
        reserved=target_delta,
    )
    assert torch.allclose(actor[:, -3:], target_delta)


def test_critic_shape():
    actor = torch.zeros((2, 40))
    pos = torch.zeros((2, 3))
    wrench = torch.zeros((2, 6))
    critic = build_critic_observation(actor, pos, pos, wrench)
    assert critic.shape == (2, 65)
