# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/reinforcement-learning/training_guide.md
# /home/gtk/Downloads/CODEX_RM75_RJ45_MJWARP_VBD_COUPLED_RL_BUILD_v2_VERIFIED.md
# /home/gtk/rj45_newton_insertion/source/rj45_newton/tasks/rj45_insert/constants.py
"""Load current-asset IK anchors and sample batched reset joint states."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .curriculum import CurriculumStage


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ANCHORS_PATH = PROJECT_ROOT / "assets/runtime/rl/reset_anchors.json"

STAGE_ANCHOR_NAMES = {
    CurriculumStage.REACH: (
        "reach_100mm",
        "reach_diagonal_150mm",
        "reach_diagonal_200mm",
    ),
    CurriculumStage.PREINSERT: ("preinsert_35mm", "reach_100mm"),
    CurriculumStage.INSERTION: ("preinsert_10mm",),
}


def load_reset_anchors(
    *,
    path: str | Path = DEFAULT_ANCHORS_PATH,
    device: torch.device | str,
) -> dict[str, torch.Tensor]:
    """Load only verified seven-joint anchor records."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not payload.get("passed", False):
        raise RuntimeError(f"Reset-anchor file has not passed validation: {path}")
    anchors = {}
    for name, record in payload["anchors"].items():
        values = torch.tensor(record["joint_position_rad"], dtype=torch.float32, device=device)
        if values.shape != (7,) or not torch.isfinite(values).all() or not record.get("passed", False):
            raise RuntimeError(f"Invalid reset anchor {name!r} in {path}")
        anchors[name] = values
    return anchors


def load_reset_anchor_poses(
    *,
    path: str | Path = DEFAULT_ANCHORS_PATH,
    device: torch.device | str,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Load verified per-anchor plug positions and the common target quaternion."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not payload.get("passed", False):
        raise RuntimeError(f"Reset-anchor file has not passed validation: {path}")
    quaternion = torch.tensor(
        payload["target_plug_quaternion_xyzw"],
        dtype=torch.float32,
        device=device,
    )
    positions: dict[str, torch.Tensor] = {}
    quaternions: dict[str, torch.Tensor] = {}
    for name, record in payload["anchors"].items():
        if not record.get("passed", False):
            raise RuntimeError(f"Reset anchor pose has not passed validation: {name}")
        positions[name] = torch.tensor(
            record["actual_position_w_m"],
            dtype=torch.float32,
            device=device,
        )
        quaternions[name] = quaternion.clone()
    return positions, quaternions


def sample_reset_joint_positions(
    *,
    anchors: dict[str, torch.Tensor],
    num_samples: int,
    stage: CurriculumStage,
    joint_noise_rad: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample verified anchors plus bounded joint noise for online reset IK."""
    if num_samples < 0:
        raise ValueError("num_samples must be non-negative")
    names = STAGE_ANCHOR_NAMES[CurriculumStage(stage)]
    missing = set(names).difference(anchors)
    if missing:
        raise KeyError(f"Missing reset anchors: {sorted(missing)}")
    bank = torch.stack([anchors[name] for name in names], dim=0)
    indices = torch.randint(
        low=0,
        high=len(names),
        size=(num_samples,),
        device=bank.device,
        generator=generator,
    )
    result = bank[indices]
    if joint_noise_rad > 0.0:
        noise = 2.0 * torch.rand(
            result.shape,
            device=result.device,
            generator=generator,
        ) - 1.0
        result = result + joint_noise_rad * noise
    return result
