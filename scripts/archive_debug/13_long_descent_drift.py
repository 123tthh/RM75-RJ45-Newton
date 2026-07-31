#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""TA.4f long -Z descent orientation drift guard."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--steps", type=int, default=120)
parser.add_argument("--max_align_drift_deg", type=float, default=2.0)
parser.add_argument("--gui", action="store_true", help="Open the local Isaac Lab Kit GUI via '--viz kit'.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.gui:
    os.environ["HEADLESS"] = "0"
    os.environ["LIVESTREAM"] = "0"
    args_cli.visualizer = ["kit"]
    args_cli.visualizer_explicit = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import rj45_newton.tasks.rj45_insert  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg


def _finite_obs(obs: dict[str, torch.Tensor]) -> bool:
    return all(torch.isfinite(value).all().item() for value in obs.values())


def main() -> None:
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    env_cfg.reward_diagnostics_enabled = True
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset(seed=42)
    dev = env.unwrapped.device
    rows = []
    action = torch.zeros(env.action_space.shape, device=dev)
    action[:, 2] = -1.0
    for step in range(args_cli.steps):
        obs, reward, _, _, _ = env.step(action)
        if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
            raise RuntimeError(f"Non-finite rollout value at step {step}")
        terms = env.unwrapped._last_reward_terms
        rows.append(
            {
                "step": step,
                "align_deg": float(terms["align_deg"].reshape(-1)[0].detach().cpu().item()),
                "depth": float(terms["insertion_depth"].reshape(-1)[0].detach().cpu().item()),
                "lateral": float(terms["lateral_error"].reshape(-1)[0].detach().cpu().item()),
            }
        )
    align_values = [row["align_deg"] for row in rows]
    drift = max(align_values) - min(align_values)
    ok = drift < args_cli.max_align_drift_deg
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = log_dir / "long_descent_drift_log.csv"
    report_path = log_dir / "long_descent_drift_report.md"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# TA.4f Long Descent Drift",
        "",
        f"- steps: `{args_cli.steps}`",
        f"- align_start_deg: `{align_values[0]:.6f}`",
        f"- align_end_deg: `{align_values[-1]:.6f}`",
        f"- align_drift_deg: `{drift:.6f}`",
        f"- LONG_DESCENT_DRIFT_OK = {ok}",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"LONG_DESCENT_DRIFT_OK = {ok}")
    print(f"[INFO] wrote {report_path}")
    print(f"[INFO] wrote {csv_path}")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
