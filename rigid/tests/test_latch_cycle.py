"""The latch must engage first, then deflect under a commanded press."""

import json
from pathlib import Path

import numpy as np
import torch
from rj45_newton.tasks.rj45_insert.latch_cycle import hinge_step


def test_latch_sequence():
    def run(press, enter):
        angle = torch.zeros(1)
        rate = torch.zeros(1)
        flags = [torch.zeros(1, dtype=torch.bool) for _ in range(3)]
        for i in range(60):
            z = 5.0 if enter and i < 14 else 9.0
            hinge_step(
                torch.tensor([z]),
                torch.tensor([max(i - 16, 0)]),
                angle,
                rate,
                *flags,
                press,
            )
            if i <= 41:
                assert not flags[-1].item()
        return [v.item() for v in flags]

    assert run(True, True) == [True, True, True]
    assert run(False, True) == [True, True, False]
    assert run(True, False) == [False, False, False]


def test_published_trace_and_interlock():
    root = Path(__file__).resolve().parents[2] / "results" / "latch"
    active, blocked = (
        json.loads((root / f"{name}.json").read_text()) for name in ("press", "blocked")
    )
    for k in ("reset_mm", "anchor_delta_m"):
        assert active[k] == blocked[k]
    with np.load(root / "episode049.npz") as data:
        m = data["metrics"]
        i = int(data["index"])
        assert active["episodes"][i][1] == 1 and blocked["episodes"][i][:2] == [1, 0]
        assert blocked["summary"]["cycle"] == 0
        hit = np.flatnonzero(m[:, 3] == 18)
        assert len(hit) == 3
        assert (data["load"][hit, 2] > 0.048).all()
        assert (np.linalg.norm(data["reaction"][hit], axis=1) > 1e-4).all()
        assert (m[hit, 10] > 0).all() and np.ptp(data["mid"][:, 2]) > 0.01
        lock, seat, press, release = (
            np.flatnonzero(m[:, j] > 0)[0] for j in (8, 4, 7, 9)
        )
        assert hit[-1] < lock < seat < press < release < len(m) - 3
        assert m[seat, 13] >= 10 and m[release, 6] > 0.2 and m[release, 7] >= 0.9
        assert (m[-3:, 0] < -2).all() and m[-1, 12] == 1
        np.testing.assert_allclose(m[:, 0], -data["poses"][:, -1, 2] * 1000, atol=0.01)
