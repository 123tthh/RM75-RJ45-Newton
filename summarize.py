"""Check paired initial conditions and summarize the first episode per environment."""

from pathlib import Path
import json
import sys

import numpy as np


def compare(prefix):
    report = {}
    matched = None
    for mode in ("touch", "blind", "feed"):
        folder = Path(f"{prefix}_{mode}")
        run = json.loads((folder / "results.json").read_text())
        steps = np.load(folder / "rollouts.npz")["steps"]
        resets = np.asarray(run["reset_mm"])
        if matched is None:
            matched = resets
        np.testing.assert_array_equal(matched, resets)
        assert np.isfinite(steps).all()
        rows = np.asarray(run["episodes"])
        assert len(rows) == len(resets) == steps.shape[1]
        failed = []
        for idx, row in enumerate(rows):
            trace = steps[: int(row[-1]), idx]
            np.testing.assert_allclose(trace[:, 0], -trace[:, -5], atol=1e-5)
            if row[2]:
                depth = trace[-10:, 0]
                assert np.all((depth > 0.008) & (depth < 0.011))
                assert np.all(trace[-10:, 1] < 0.002)
            else:
                failed.append(idx)
        report[mode] = dict(run["summary"], failed_env_ids=failed)
        report[mode]["max_observed_lateral_reset_mm"] = float(
            np.linalg.norm(resets[:, :2], axis=1).max()
        )
        report[mode]["offset_mm"] = run["args"]["offset_mm"]
        report[mode]["seed"] = run["args"]["seed"]
    return report


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Provide at least one paired evaluation path prefix")
    print(json.dumps({p: compare(p) for p in sys.argv[1:]}, indent=2))
