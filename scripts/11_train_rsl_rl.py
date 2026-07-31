#!/usr/bin/env python3
# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/register_rl_env_gym.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/api/lab_rl/isaaclab_rl.rsl_rl.md
# /home/gtk/newton_rm75_ws/external/IsaacLab/scripts/reinforcement_learning/train.py
# /home/gtk/newton_rm75_ws/external/IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/dispatch.py
"""Register the local task, then run Isaac Lab's unified RSL-RL entry point."""

from __future__ import annotations

import os
import sys

from isaaclab_rl.entrypoints import run_train_cli


def _option_value(argv: list[str], option: str) -> str | None:
    for index, argument in enumerate(argv):
        if argument == option and index + 1 < len(argv):
            return argv[index + 1]
        prefix = f"{option}="
        if argument.startswith(prefix):
            return argument[len(prefix) :]
    return None


def main() -> int:
    argv = sys.argv[1:]
    launch_device = _option_value(argv, "--device")
    if launch_device is not None:
        os.environ["RM75_RSL_RL_DEVICE"] = launch_device
    import rm75_rj45_coupled.tasks.rj45_insert  # noqa: F401

    if "--rl_library" not in argv:
        argv = ["--rl_library", "rsl_rl", *argv]
    return run_train_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())
