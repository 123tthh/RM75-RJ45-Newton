#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/newton_actuators_tutorials/newton_actuators_tips.md
# /home/gtk/tianji_netwon_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/assets/articulation/articulation.py
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Measure ready-pose hold quality with an implicit 800/80 position drive."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--warmup-steps", type=int, default=40)
parser.add_argument("--hold-steps", type=int, default=200)
parser.add_argument("--result", type=Path, default=Path("logs/workaround_b/implicit_hold.json"))
parser.add_argument("--gui", action="store_true")
parser.add_argument("--step-delay", type=float, default=0.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()


def _as_torch(value):
    return value.torch if hasattr(value, "torch") else value


def main() -> None:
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
        arm_cfg.stiffness = {joint_pattern: 800.0}
        arm_cfg.damping = {joint_pattern: 80.0}

        env = gym.make(args.task, cfg=env_cfg)
        u = env.unwrapped
        robot = u.robot
        arm_ids = list(u._arm_joint_ids)

        def _implicit_apply_action() -> None:
            robot.set_joint_position_target_index(
                target=u._joint_pos_target,
                joint_ids=arm_ids,
            )

        u._apply_action = _implicit_apply_action
        action = torch.zeros((u.num_envs, u.cfg.action_space), device=u.device)

        # Match the post-step reset boundary used by script 29.
        env.reset(seed=42)
        ready = _as_torch(robot.data.joint_pos)[:, arm_ids].clone()
        u._joint_pos_target[:] = ready
        robot.set_joint_position_target_index(target=ready, joint_ids=arm_ids)
        env.step(action)
        env.reset(seed=42)

        q_ready = _as_torch(robot.data.joint_pos)[:, arm_ids].clone()
        plug_ready, _ = u._plug_pose_w()
        plug_ready = plug_ready.clone()
        u._joint_pos_target[:] = q_ready
        robot.set_joint_position_target_index(target=q_ready, joint_ids=arm_ids)

        done_steps: list[int] = []
        warmup_trace = []
        for step in range(1, args.warmup_steps + 1):
            u._joint_pos_target[:] = q_ready
            robot.set_joint_position_target_index(target=q_ready, joint_ids=arm_ids)
            _, _, terminated, truncated, _ = env.step(action)
            q = _as_torch(robot.data.joint_pos)[:, arm_ids].clone()
            qd = _as_torch(robot.data.joint_vel)[:, arm_ids].clone()
            plug, _ = u._plug_pose_w()
            done = bool(torch.any(terminated | truncated).item())
            if done:
                done_steps.append(step)
            warmup_trace.append(
                {
                    "step": step,
                    "max_abs_qerr_rad": float(torch.max(torch.abs(q - q_ready))),
                    "max_abs_qd_rad_s": float(torch.max(torch.abs(qd))),
                    "plug_drift_mm": float(torch.linalg.norm(plug - plug_ready) * 1000.0),
                    "done": done,
                }
            )
            if args.step_delay > 0.0:
                time.sleep(args.step_delay)

        q_hold0 = _as_torch(robot.data.joint_pos)[:, arm_ids].clone()
        plug_hold0, _ = u._plug_pose_w()
        plug_hold0 = plug_hold0.clone()
        max_abs_joint_drift = torch.zeros(len(arm_ids), device=u.device)
        max_plug_drift_mm = 0.0
        hold_max_abs_qd = 0.0
        hold_trace = []

        for hold_step in range(1, args.hold_steps + 1):
            total_step = args.warmup_steps + hold_step
            u._joint_pos_target[:] = q_ready
            robot.set_joint_position_target_index(target=q_ready, joint_ids=arm_ids)
            _, _, terminated, truncated, _ = env.step(action)
            q = _as_torch(robot.data.joint_pos)[:, arm_ids].clone()
            qd = _as_torch(robot.data.joint_vel)[:, arm_ids].clone()
            plug, _ = u._plug_pose_w()
            joint_drift = torch.abs(q - q_hold0)[0]
            plug_drift_mm = float(torch.linalg.norm(plug - plug_hold0) * 1000.0)
            max_abs_joint_drift = torch.maximum(max_abs_joint_drift, joint_drift)
            max_plug_drift_mm = max(max_plug_drift_mm, plug_drift_mm)
            hold_max_abs_qd = max(hold_max_abs_qd, float(torch.max(torch.abs(qd))))
            done = bool(torch.any(terminated | truncated).item())
            if done:
                done_steps.append(total_step)
            if hold_step in {1, 40, 80, 120, 160, 200}:
                hold_trace.append(
                    {
                        "hold_step": hold_step,
                        "max_abs_joint_drift_deg": math.degrees(float(torch.max(joint_drift))),
                        "max_abs_qd_rad_s": float(torch.max(torch.abs(qd))),
                        "plug_drift_mm": plug_drift_mm,
                        "done": done,
                    }
                )
            if args.step_delay > 0.0:
                time.sleep(args.step_delay)

        q_final = _as_torch(robot.data.joint_pos)[:, arm_ids].clone()
        qd_final = _as_torch(robot.data.joint_vel)[:, arm_ids].clone()
        max_abs_joint_drift_deg = [math.degrees(float(value)) for value in max_abs_joint_drift]
        final_max_abs_qd = float(torch.max(torch.abs(qd_final)))
        passed = (
            not done_steps
            and max_plug_drift_mm < 1.0
            and final_max_abs_qd < 0.05
            and max(max_abs_joint_drift_deg) < 0.5
        )
        result = {
            "actuator_config": "stiffness=800, damping=80, implicit position",
            "warmup_steps": args.warmup_steps,
            "hold_steps": args.hold_steps,
            "effective_stiffness": _as_torch(robot.data.joint_stiffness)[0, arm_ids].detach().cpu().tolist(),
            "effective_damping": _as_torch(robot.data.joint_damping)[0, arm_ids].detach().cpu().tolist(),
            "q_ready_rad": q_ready[0].detach().cpu().tolist(),
            "q_hold_start_rad": q_hold0[0].detach().cpu().tolist(),
            "q_final_rad": q_final[0].detach().cpu().tolist(),
            "max_abs_joint_drift_deg": max_abs_joint_drift_deg,
            "max_abs_joint_drift_all_deg": max(max_abs_joint_drift_deg),
            "max_plug_drift_mm": max_plug_drift_mm,
            "hold_max_abs_qd_rad_s": hold_max_abs_qd,
            "final_max_abs_qd_rad_s": final_max_abs_qd,
            "done_steps": done_steps,
            "pass": passed,
            "warmup_trace": warmup_trace,
            "hold_checkpoints": hold_trace,
        }
        args.result.parent.mkdir(parents=True, exist_ok=True)
        args.result.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"[IMPLICIT_HOLD] max_plug_drift_mm={max_plug_drift_mm:.9f}")
        print(f"[IMPLICIT_HOLD] max_abs_joint_drift_deg={max_abs_joint_drift_deg}")
        print(f"[IMPLICIT_HOLD] hold_max_abs_qd_rad_s={hold_max_abs_qd:.9f}")
        print(f"[IMPLICIT_HOLD] final_max_abs_qd_rad_s={final_max_abs_qd:.9f}")
        print(f"[IMPLICIT_HOLD] done_steps={done_steps}")
        print(f"IMPLICIT_PD_HOLD_PASS = {passed}")
        print(f"[INFO] wrote {args.result}")
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
