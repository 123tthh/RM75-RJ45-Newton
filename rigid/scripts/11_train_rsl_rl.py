#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/register_rl_env_gym.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_rl/isaaclab_rl.rsl_rl.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""RSL-RL training wrapper that registers the local RJ45 task before Isaac Lab parses it."""

from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys

import rj45_newton.tasks.rj45_insert  # noqa: F401


DEFAULT_TRAIN_SCRIPT = (
    Path("/home/gtk/tianji_netwon_ws/external/IsaacLab")
    / "scripts"
    / "reinforcement_learning"
    / "rsl_rl"
    / "train.py"
)


def main() -> None:
    train_script = Path(os.environ.get("ISAACLAB_RSL_RL_TRAIN", str(DEFAULT_TRAIN_SCRIPT))).expanduser()
    if not train_script.is_file():
        raise FileNotFoundError(
            f"Isaac Lab RSL-RL train.py not found: {train_script}. "
            "Set ISAACLAB_RSL_RL_TRAIN to the correct path."
        )
    sys.path.insert(0, str(train_script.parent))
    sys.argv = [str(train_script), *sys.argv[1:]]
    runpy.run_path(str(train_script), run_name="__main__")


if __name__ == "__main__":
    main()
