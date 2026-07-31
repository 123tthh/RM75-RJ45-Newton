# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_newton/isaaclab_newton.assets.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
import math

import torch

from rj45_newton.tasks.rj45_insert.constants import INSERTION_AXIS_W, PLUG_TARGET_QUAT_W, PLUG_TIP_AXIS_LOCAL
from rj45_newton.utils.quaternion import quat_rotate_wxyz, quat_xyzw_to_wxyz


def test_quat_xyzw_to_wxyz_identity():
    quat_xyzw = torch.tensor([0.0, 0.0, 0.0, 1.0])
    expected = torch.tensor([1.0, 0.0, 0.0, 0.0])
    assert torch.allclose(quat_xyzw_to_wxyz(quat_xyzw), expected)


def test_quat_xyzw_to_wxyz_90deg_x():
    s = math.sqrt(0.5)
    quat_xyzw = torch.tensor([s, 0.0, 0.0, s])
    expected = torch.tensor([s, s, 0.0, 0.0])
    assert torch.allclose(quat_xyzw_to_wxyz(quat_xyzw), expected)


def test_quat_xyzw_to_wxyz_90deg_y():
    s = math.sqrt(0.5)
    quat_xyzw = torch.tensor([0.0, s, 0.0, s])
    expected = torch.tensor([s, 0.0, s, 0.0])
    assert torch.allclose(quat_xyzw_to_wxyz(quat_xyzw), expected)


def test_quat_xyzw_to_wxyz_90deg_z():
    s = math.sqrt(0.5)
    quat_xyzw = torch.tensor([0.0, 0.0, s, s])
    expected = torch.tensor([s, 0.0, 0.0, s])
    assert torch.allclose(quat_xyzw_to_wxyz(quat_xyzw), expected)


def test_plug_target_quat_maps_tip_axis_to_world_minus_z():
    quat = torch.tensor([PLUG_TARGET_QUAT_W])
    tip_axis = torch.tensor(PLUG_TIP_AXIS_LOCAL)
    expected = torch.tensor([INSERTION_AXIS_W])
    actual = quat_rotate_wxyz(quat, tip_axis)
    cos_axis = torch.sum(actual * expected, dim=-1)
    assert torch.rad2deg(torch.acos(torch.clamp(cos_axis, -1.0, 1.0))).item() < 1.0
