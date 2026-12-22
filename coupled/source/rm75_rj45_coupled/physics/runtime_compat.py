# Local references:
# /home/gtk/newton_rm75_ws/external/newton/newton/_src/sim/builder.py
# /home/gtk/newton_rm75_ws/external/newton/newton/_src/utils/import_usd.py
# /home/gtk/newton_rm75_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/cloner/replicate.py
"""Narrow compatibility shims for the mixed Kit/Newton development runtime."""

from __future__ import annotations

import inspect


def ensure_newton_usd_import_compatibility() -> None:
    """Let the new builder call Kit's older parse_usd implementation.

    Isaac Sim extension startup can replace only ``newton._src.utils.import_usd``
    with the bundled implementation while leaving the newer source-tree
    ``ModelBuilder`` active.  The sole observed signature difference is the
    newer ``legacy_margin_gap`` keyword.  It is false in this project, so
    dropping it preserves the modern direct margin/gap mapping.
    """
    from newton._src.utils import import_usd

    parse_usd = import_usd.parse_usd
    if "legacy_margin_gap" in inspect.signature(parse_usd).parameters:
        return
    if getattr(parse_usd, "_rj45_accepts_legacy_margin_gap", False):
        return

    def compatible_parse_usd(*args, legacy_margin_gap: bool = False, **kwargs):
        if legacy_margin_gap:
            raise RuntimeError(
                "The active Kit parse_usd does not support legacy_margin_gap=True"
            )
        return parse_usd(*args, **kwargs)

    compatible_parse_usd._rj45_accepts_legacy_margin_gap = True
    import_usd.parse_usd = compatible_parse_usd
