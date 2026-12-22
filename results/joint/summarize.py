"""Check reset pairing, terminal accounting and report paired gains over feed."""

import json
import sys
from pathlib import Path

import numpy as np


def verify(root):
    reference = json.loads((root / "feed" / "eval.json").read_text())
    feed = np.array(reference["episodes"])[:, 1].astype(bool)
    result = {}
    for path in sorted(root.glob("*/eval.json")):
        d = json.loads(path.read_text())
        for key in ["columns", "reset_mm", "anchor_delta_m"]:
            if reference[key] != d[key]:
                raise ValueError(f"{path}: pairing mismatch for {key}")
        x = np.asarray(d["episodes"])
        assert np.isfinite(x).all() and len(x) == len(feed)
        cols = dict(zip(d["columns"], x.T, strict=True))
        assert (
            sum(cols[name] for name in ["cycle", "overload", "bottom", "timeout"]) == 1
        ).all()
        ok = cols["cycle"].astype(bool)
        assert (cols["insert"][ok] == 1).all()
        assert (cols["end_mm"][ok] < -2).all()
        assert (cols["seated_step"][ok] < cols["clear_step"][ok]).all()
        assert (cols["peak_N"][ok] <= 5).all()
        assert (cols["best_mm"][ok] > 8).all()
        for key in ("insert", "cycle", "overload", "bottom", "timeout"):
            assert d["summary"][key] == cols[key].sum()
        probe = cols["probes"] > 0
        assert d["summary"]["after_probe"] == (probe & ok).sum()
        assert d["summary"]["probed"] == probe.sum()
        row = dict(
            d["summary"],
            n=len(ok),
            gained=int((ok & ~feed).sum()),
            lost=int((~ok & feed).sum()),
            multiple_probe_success=int((ok & (cols["probes"] > 1)).sum()),
        )
        result[path.parent.name] = row
        print(
            path.parent.name,
            *(
                row[k]
                for k in [
                    "insert",
                    "cycle",
                    "probed",
                    "after_probe",
                    "multiple_probe_success",
                    "overload",
                    "bottom",
                    "timeout",
                    "gained",
                    "lost",
                ]
            ),
        )
    (root / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
