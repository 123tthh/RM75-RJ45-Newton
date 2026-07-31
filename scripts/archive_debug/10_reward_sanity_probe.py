#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""TA.G3 real-env reward shaping and success gating probe."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--max_steps", type=int, default=1400)
parser.add_argument(
    "--misalign_steps",
    type=int,
    default=10,
    help="Initial lateral/rotation pulse length for E2 only; E1/E3 descend directly along world -Z.",
)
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
from rj45_newton.tasks.rj45_insert.constants import INSERTION_AXIS_W


def _finite_obs(obs: dict[str, torch.Tensor]) -> bool:
    return all(torch.isfinite(value).all().item() for value in obs.values())


def _scalar(terms: dict[str, torch.Tensor], key: str) -> float:
    return float(terms[key].reshape(-1)[0].detach().cpu().item())


def _bool_scalar(terms: dict[str, torch.Tensor], key: str) -> bool:
    return bool(terms[key].reshape(-1)[0].detach().cpu().item())


def _counter(env) -> int:
    return int(env.unwrapped.success_counter.reshape(-1)[0].detach().cpu().item())


def _smooth_end_gt_start(values: list[float], margin: float) -> bool:
    if len(values) < 12:
        return False
    n = max(5, min(20, len(values) // 5))
    start = sum(values[:n]) / n
    end = sum(values[-n:]) / n
    return end > start + margin


def _make_action(env, values: tuple[float, float, float, float, float, float]) -> torch.Tensor:
    return torch.tensor([values], device=env.unwrapped.device, dtype=torch.float32)


def _run_episode(env, name: str, action_schedule: list[tuple[tuple[float, float, float, float, float, float], int]],
                 max_steps: int) -> list[dict[str, float | int | str | bool]]:
    print(f"[G3] start {name}: max_steps={max_steps}, schedule={action_schedule}", flush=True)
    env.reset(seed=42)
    rows = []
    actions = [_make_action(env, values) for values, _ in action_schedule]
    schedule_end = []
    running = 0
    for _, count in action_schedule:
        running += count
        schedule_end.append(running)
    for step in range(max_steps):
        action_idx = next((idx for idx, end_step in enumerate(schedule_end) if step < end_step), len(actions) - 1)
        action = actions[action_idx]
        obs, reward, terminated, truncated, _ = env.step(action)
        if not torch.isfinite(reward).all().item() or not _finite_obs(obs):
            raise RuntimeError(f"Non-finite rollout value in {name} at step {step}")
        terms = getattr(env.unwrapped, "_last_reward_terms", {})
        if not terms:
            raise RuntimeError("reward diagnostics not populated")
        rows.append(
            {
                "episode": name,
                "step": step,
                "phase": action_idx,
                "r_kp": _scalar(terms, "r_kp"),
                "r_axis": _scalar(terms, "r_axis"),
                "r_depth": _scalar(terms, "r_depth"),
                "r_success": _scalar(terms, "r_success"),
                "p_force": _scalar(terms, "p_force"),
                "p_action": _scalar(terms, "p_action"),
                "total": _scalar(terms, "total"),
                "keypoint_distance": _scalar(terms, "keypoint_distance"),
                "depth": _scalar(terms, "insertion_depth"),
                "lateral": _scalar(terms, "lateral_error"),
                "align_deg": _scalar(terms, "align_deg"),
                "success_depth": _scalar(terms, "success_insertion_depth"),
                "success_lateral": _scalar(terms, "success_lateral_error"),
                "success_align_deg": _scalar(terms, "success_align_deg"),
                "ee_speed": _scalar(terms, "ee_speed"),
                "force_norm": _scalar(terms, "force_norm"),
                "success": _bool_scalar(terms, "success"),
                "hold_counter": _counter(env),
                "terminated": bool(terminated.reshape(-1)[0].detach().cpu().item()),
                "truncated": bool(truncated.reshape(-1)[0].detach().cpu().item()),
            }
        )
        if step == 0 or (step + 1) % 100 == 0:
            row = rows[-1]
            print(
                f"[G3] {name} step={step + 1} depth={float(row['success_depth']):.6f}m "
                f"lateral={float(row['success_lateral']):.6f}m "
                f"align={float(row['success_align_deg']):.3f}deg "
                f"force={float(row['force_norm']):.3f}N success={bool(row['success'])}",
                flush=True,
            )
        if rows[-1]["terminated"] or rows[-1]["truncated"]:
            break
    print(f"[G3] end {name}: steps={len(rows)}", flush=True)
    return rows


def _first_success(rows: list[dict[str, float | int | str | bool]]) -> dict[str, float | int | str | bool] | None:
    return next((row for row in rows if bool(row["success"])), None)


def _e1_verdict(rows: list[dict[str, float | int | str | bool]], cfg) -> tuple[bool, list[str]]:
    reasons = []
    r_kp = [float(row["r_kp"]) for row in rows]
    r_depth = [float(row["r_depth"]) for row in rows]
    total = [float(row["total"]) for row in rows]
    kp_ok = _smooth_end_gt_start(r_kp, 0.01)
    depth_ok = _smooth_end_gt_start(r_depth, 0.002)
    total_ok = total[-1] > total[0] + 0.01
    first = _first_success(rows)
    if not kp_ok:
        reasons.append("r_kp did not show a clear increasing trend")
    if not depth_ok:
        reasons.append("r_depth did not show a clear increasing trend")
    if not total_ok:
        reasons.append("total end is not clearly greater than start")
    success_ok = first is not None
    if first is None:
        reasons.append("success never fired")
    else:
        deep = float(first["success_depth"]) > float(cfg.success_depth_m)
        aligned = float(first["success_align_deg"]) < float(torch.rad2deg(torch.tensor(cfg.align_threshold)).item())
        lateral = float(first["success_lateral"]) < float(cfg.success_lateral_m)
        stable = float(first["ee_speed"]) < float(cfg.velocity_tolerance)
        held = int(first["hold_counter"]) >= int(cfg.hold_steps)
        early = any(bool(row["success"]) for row in rows[: max(0, int(first["step"]) - cfg.hold_steps + 1)])
        success_ok = deep and aligned and lateral and stable and held and not early
        if not success_ok:
            reasons.append(
                f"success gating failed: deep={deep}, aligned={aligned}, lateral={lateral}, "
                f"stable={stable}, held={held}, early={early}"
            )
    return kp_ok and depth_ok and total_ok and success_ok, reasons


def _e2_verdict(rows: list[dict[str, float | int | str | bool]]) -> tuple[bool, list[str]]:
    reasons = []
    success_never = not any(bool(row["success"]) for row in rows)
    max_depth_reward = max(float(row["r_depth"]) for row in rows)
    alignment_gated = max_depth_reward < 1.0e-5
    if not success_never:
        reasons.append("success fired during misaligned descent")
    if not alignment_gated:
        reasons.append(f"r_depth was not alignment-gated near zero; max={max_depth_reward:.6f}")
    return success_never and alignment_gated, reasons


def _e3_verdict(rows: list[dict[str, float | int | str | bool]], cfg) -> tuple[bool, bool, list[str]]:
    reasons = []
    max_force = max(float(row["force_norm"]) for row in rows)
    max_p_force = max(float(row["p_force"]) for row in rows)
    contact_nonzero = max_force > 1.0e-3
    penalty_active = max_p_force > 0.0 and max_force > float(cfg.force_limit_n)
    if not contact_nonzero:
        reasons.append("force_norm stayed zero; contact/wrench buffer is not wired yet")
    if not penalty_active:
        reasons.append("p_force stayed zero; expected before TA.5 real wrench/contact wiring")
    return contact_nonzero, penalty_active, reasons


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.reward_diagnostics_enabled = True
    env_step_s = float(env_cfg.sim.dt) * float(env_cfg.decimation)
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), args_cli.max_steps * env_step_s + 1.0)
    env = gym.make(args_cli.task, cfg=env_cfg)

    misalign_steps = max(1, min(args_cli.misalign_steps, args_cli.max_steps - 1))
    misaligned_descent_steps = max(1, args_cli.max_steps - misalign_steps)
    episodes = {
        "E1_clean_approach": [
            ((0.0, 0.0, -1.0, 0.0, 0.0, 0.0), args_cli.max_steps),
        ],
        "E2_misaligned": [
            ((0.25, 0.0, 0.0, 0.0, 0.5, 0.0), misalign_steps),
            ((0.0, 0.0, -1.0, 0.0, 0.0, 0.0), misaligned_descent_steps),
        ],
        "E3_bruteforce": [
            ((0.0, 0.0, -1.0, 0.0, 0.0, 0.0), args_cli.max_steps),
        ],
    }
    all_rows = []
    per_episode = {}
    for name, action in episodes.items():
        rows = _run_episode(env, name, action, args_cli.max_steps)
        per_episode[name] = rows
        all_rows.extend(rows)

    e1_ok, e1_reasons = _e1_verdict(per_episode["E1_clean_approach"], env_cfg)
    e2_ok, e2_reasons = _e2_verdict(per_episode["E2_misaligned"])
    e3_contact, e3_penalty, e3_reasons = _e3_verdict(per_episode["E3_bruteforce"], env_cfg)
    shaping_ok = e1_ok and e2_ok

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = log_dir / "reward_sanity_log.csv"
    report_path = log_dir / "reward_sanity_report.md"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    def summary(name: str) -> dict[str, float | int | str | bool]:
        rows = per_episode[name]
        return rows[-1]

    lines = [
        "# TA.G3 Reward Sanity Probe",
        "",
        f"- task: `{args_cli.task}`",
        f"- max_steps: `{args_cli.max_steps}`",
        f"- insertion_axis_w: `{INSERTION_AXIS_W}`",
        "- E1/E3 trajectory: direct held world `-Z` from the production pre-insert reset",
        f"- E2 initial misalignment pulse steps: `{misalign_steps}`",
        f"- reward_diagnostics_enabled: `{env_cfg.reward_diagnostics_enabled}`",
        f"- REWARD_SHAPING_OK = {shaping_ok}",
        f"- OVERFORCE_CONTACT_NONZERO = {e3_contact}",
        f"- OVERFORCE_PENALTY_ACTIVE = {e3_penalty}",
        "",
        "## Verdicts",
        "",
        f"- E1 clean approach: `{'PASS' if e1_ok else 'FAIL'}`",
        f"- E2 misaligned descent: `{'PASS' if e2_ok else 'FAIL'}`",
        f"- E3 overforce contact observed: `{e3_contact}`",
        f"- E3 force penalty active: `{e3_penalty}`",
        "",
        "## Notes",
        "",
    ]
    notes = {
        "E1": e1_reasons,
        "E2": e2_reasons,
        "E3": e3_reasons,
    }
    for name, reasons in notes.items():
        if reasons:
            for reason in reasons:
                lines.append(f"- {name}: {reason}")
        else:
            lines.append(f"- {name}: no issues detected")
    lines.extend(
        [
            "",
            "## Episode End State",
            "",
            "| episode | steps | end phase | depth m | lateral m | align deg | ee speed | r_kp | r_depth | total | success | hold | max force | max p_force |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        ]
    )
    for name in episodes:
        rows = per_episode[name]
        last = summary(name)
        lines.append(
            f"| {name} | {len(rows)} | {int(last['phase'])} | {float(last['depth']):.6f} | {float(last['lateral']):.6f} | "
            f"{float(last['align_deg']):.3f} | {float(last['ee_speed']):.6f} | "
            f"{float(last['r_kp']):.6f} | {float(last['r_depth']):.6f} | {float(last['total']):.6f} | "
            f"{bool(last['success'])} | {int(last['hold_counter'])} | "
            f"{max(float(row['force_norm']) for row in rows):.6f} | "
            f"{max(float(row['p_force']) for row in rows):.6f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- `REWARD_SHAPING_OK` gates long training.",
            "- `OVERFORCE_PENALTY_ACTIVE` is expected to remain `False` until real force/contact sensing is wired in TA.5.",
            "- This probe uses the real `env.step()` reward path and reads `_last_reward_terms`; it does not recompute reward in the probe.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"REWARD_SHAPING_OK = {shaping_ok}")
    print(f"OVERFORCE_CONTACT_NONZERO = {e3_contact}")
    print(f"OVERFORCE_PENALTY_ACTIVE = {e3_penalty}")
    print(f"[INFO] wrote {report_path}")
    print(f"[INFO] wrote {csv_path}")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
