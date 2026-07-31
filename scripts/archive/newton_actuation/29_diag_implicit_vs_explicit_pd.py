#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_tips.md
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/assets/articulation/articulation.py
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""A/B test explicit effort against implicit position PD after a post-step reset."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--mode", choices=("both", "explicit", "implicit"), default="both")
parser.add_argument("--steps", type=int, default=40)
parser.add_argument("--step-rad", type=float, default=0.5)
parser.add_argument("--result-dir", type=Path, default=Path("logs/workaround_b"))
parser.add_argument("--gui", action="store_true")
parser.add_argument("--step-delay", type=float, default=0.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()


def _child_command(mode: str) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--mode",
        mode,
        "--task",
        args.task,
        "--steps",
        str(args.steps),
        "--step-rad",
        str(args.step_rad),
        "--result-dir",
        str(args.result_dir),
        "--device",
        args.device or "cuda:0",
        "--step-delay",
        str(args.step_delay),
    ]
    if args.gui:
        command.append("--gui")
    return command


def _run_both() -> None:
    args.result_dir.mkdir(parents=True, exist_ok=True)
    for mode in ("explicit", "implicit"):
        print(f"\n=== Launching fresh {mode} process ===", flush=True)
        subprocess.run(_child_command(mode), check=True)

    rows = []
    for mode in ("explicit", "implicit"):
        path = args.result_dir / f"{mode}.json"
        rows.append(json.loads(path.read_text(encoding="utf-8")))

    print("\n| Run | Actuator config | final delta q2 (deg) | peak delta q2 (deg) | Moved? | Done? |")
    print("|---|---|---:|---:|---|---|")
    for row in rows:
        print(
            f"| {row['run']} | {row['actuator_config']} | "
            f"{row['delta_q2_deg']:.9f} | {row['peak_abs_delta_q2_deg']:.9f} | "
            f"{row['moved']} | {row['any_done']} |"
        )
    combined = args.result_dir / "comparison.json"
    combined.write_text(json.dumps({"runs": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"[INFO] wrote {combined}")


def _as_torch(value):
    return value.torch if hasattr(value, "torch") else value


def _run_child() -> None:
    if args.gui:
        os.environ["HEADLESS"] = "0"
        os.environ["LIVESTREAM"] = "0"
        args.visualizer = ["kit"]
        args.visualizer_explicit = True

    app = AppLauncher(args).app
    env = None
    try:
        import gymnasium as gym
        import torch

        import rj45_newton.tasks.rj45_insert  # noqa: F401
        from isaaclab_tasks.utils import parse_env_cfg

        device = args.device or "cuda:0"
        env_cfg = parse_env_cfg(args.task, device=device, num_envs=1)
        arm_cfg = env_cfg.robot.actuators["arm"]
        joint_pattern = arm_cfg.joint_names_expr[0]
        if args.mode == "implicit":
            arm_cfg.stiffness = {joint_pattern: 800.0}
            arm_cfg.damping = {joint_pattern: 80.0}

        env = gym.make(args.task, cfg=env_cfg)
        u = env.unwrapped
        robot = u.robot
        arm_ids = list(u._arm_joint_ids)

        if args.mode == "implicit":
            def _implicit_apply_action() -> None:
                robot.set_joint_position_target_index(
                    target=u._joint_pos_target,
                    joint_ids=arm_ids,
                )

            u._apply_action = _implicit_apply_action

        action = torch.zeros((u.num_envs, u.cfg.action_space), device=u.device)

        # Prime the exact transition that freezes the current project effort path:
        # one policy/physics step, then a state reset.
        env.reset(seed=42)
        ready = _as_torch(robot.data.joint_pos)[:, arm_ids].clone()
        u._joint_pos_target[:] = ready
        if args.mode == "implicit":
            robot.set_joint_position_target_index(target=ready, joint_ids=arm_ids)
        env.step(action)
        env.reset(seed=42)

        q0 = _as_torch(robot.data.joint_pos)[:, arm_ids].clone()
        target = q0.clone()
        target[:, 1] += float(args.step_rad)
        target = torch.minimum(torch.maximum(target, u._q_lo), u._q_hi)
        u._joint_pos_target[:] = target
        if args.mode == "implicit":
            robot.set_joint_position_target_index(target=target, joint_ids=arm_ids)

        trace = []
        any_done = False
        for step in range(1, args.steps + 1):
            u._joint_pos_target[:] = target
            if args.mode == "implicit":
                robot.set_joint_position_target_index(target=target, joint_ids=arm_ids)
            _, reward, terminated, truncated, _ = env.step(action)
            q = _as_torch(robot.data.joint_pos)[:, arm_ids].clone()
            qd = _as_torch(robot.data.joint_vel)[:, arm_ids].clone()
            applied = _as_torch(robot.data.applied_torque)[:, arm_ids].clone()
            position_target = _as_torch(robot.data.joint_pos_target)[:, arm_ids].clone()
            is_terminated = bool(torch.any(terminated).item())
            is_truncated = bool(torch.any(truncated).item())
            done = is_terminated or is_truncated
            any_done = any_done or done
            trace.append(
                {
                    "step": step,
                    "q2_rad": float(q[0, 1]),
                    "qd2_rad_s": float(qd[0, 1]),
                    "applied2_nm": float(applied[0, 1]),
                    "position_target2_rad": float(position_target[0, 1]),
                    "reward": float(reward[0]),
                    "terminated": is_terminated,
                    "truncated": is_truncated,
                    "done": done,
                }
            )
            if args.step_delay > 0.0:
                time.sleep(args.step_delay)

        q1 = _as_torch(robot.data.joint_pos)[:, arm_ids].clone()
        delta_q2_rad = float(q1[0, 1] - q0[0, 1])
        delta_q2_deg = math.degrees(delta_q2_rad)
        peak_abs_delta_q2_deg = max(
            abs(math.degrees(row["q2_rad"] - float(q0[0, 1])))
            for row in trace
        )
        moved = peak_abs_delta_q2_deg > 1.0
        result = {
            "run": "A" if args.mode == "explicit" else "B",
            "mode": args.mode,
            "actuator_config": (
                "stiffness=0, damping=0, explicit effort"
                if args.mode == "explicit"
                else "stiffness=800, damping=80, implicit position"
            ),
            "steps": args.steps,
            "requested_step_rad": args.step_rad,
            "q0_rad": q0[0].detach().cpu().tolist(),
            "target_rad": target[0].detach().cpu().tolist(),
            "q1_rad": q1[0].detach().cpu().tolist(),
            "delta_q2_deg": delta_q2_deg,
            "peak_abs_delta_q2_deg": peak_abs_delta_q2_deg,
            "moved": moved,
            "completed_without_done": not any_done,
            "any_done": any_done,
            "effective_stiffness": _as_torch(robot.data.joint_stiffness)[0, arm_ids].detach().cpu().tolist(),
            "effective_damping": _as_torch(robot.data.joint_damping)[0, arm_ids].detach().cpu().tolist(),
            "trace": trace,
        }
        args.result_dir.mkdir(parents=True, exist_ok=True)
        output = args.result_dir / f"{args.mode}.json"
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            f"[WORKAROUND_B] mode={args.mode} delta_q2={delta_q2_deg:.9f}deg "
            f"peak_delta_q2={peak_abs_delta_q2_deg:.9f}deg moved={moved} any_done={any_done}"
        )
        print(f"[WORKAROUND_B] effective_stiffness={result['effective_stiffness']}")
        print(f"[WORKAROUND_B] effective_damping={result['effective_damping']}")
        print(f"[INFO] wrote {output}")
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    if args.mode == "both":
        _run_both()
    else:
        _run_child()
