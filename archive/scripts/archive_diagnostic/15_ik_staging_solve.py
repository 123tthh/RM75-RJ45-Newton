#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Solve a 5.usd pre-insert joint pose with the live articulation Jacobian."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--active_joints", type=str, default="2,4,6")
parser.add_argument("--iterations", type=int, default=160)
parser.add_argument("--restarts", type=int, default=1)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--seed_q", type=str, default="")
parser.add_argument("--standoff", type=float, default=0.025)
parser.add_argument("--socket_mouth_offset", type=float, default=0.01275)
parser.add_argument("--tip_offset_local", type=str, default="0.0,0.00099999411,-0.00060000061")
parser.add_argument("--damping", type=float, default=1.0e-3)
parser.add_argument("--max_joint_step_deg", type=float, default=4.0)
parser.add_argument("--rot_weight", type=float, default=0.25)
parser.add_argument("--report", type=Path, default=Path("logs/ik_staging_solve_report.md"))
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
from rj45_newton.tasks.rj45_insert.constants import INSERTION_AXIS_W, PLUG_TARGET_QUAT_W, PLUG_TIP_AXIS_LOCAL
from rj45_newton.utils.quaternion import quat_rotate_wxyz, quat_to_rotvec_wxyz


def _parse_active_joints(text: str) -> list[int]:
    values = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not values or any(value < 1 or value > 7 for value in values):
        raise ValueError("--active_joints must contain joint numbers in 1..7")
    return [value - 1 for value in values]


def _angle_deg(vec_a: torch.Tensor, vec_b: torch.Tensor) -> torch.Tensor:
    a = vec_a / torch.clamp(torch.linalg.norm(vec_a, dim=-1, keepdim=True), min=1.0e-12)
    b = vec_b / torch.clamp(torch.linalg.norm(vec_b, dim=-1, keepdim=True), min=1.0e-12)
    return torch.rad2deg(torch.acos(torch.clamp(torch.sum(a * b, dim=-1), -1.0, 1.0)))


def _write_arm_q(env_unwrapped, q_arm: torch.Tensor) -> None:
    qd_arm = torch.zeros_like(q_arm)
    env_unwrapped.robot.write_joint_state_to_sim_index(
        position=q_arm,
        velocity=qd_arm,
        joint_ids=env_unwrapped._arm_joint_ids,
    )
    env_unwrapped.scene.write_data_to_sim()
    env_unwrapped.sim.forward()
    env_unwrapped.scene.update(0.0)


def _parse_vec3(text: str) -> tuple[float, float, float]:
    parts = [float(part.strip()) for part in text.split(",") if part.strip()]
    if len(parts) != 3:
        raise ValueError(f"Expected three comma-separated values, got {text!r}")
    return parts[0], parts[1], parts[2]


def _parse_q7(text: str, device: str, dtype: torch.dtype) -> torch.Tensor | None:
    if not text.strip():
        return None
    parts = [float(part.strip()) for part in text.replace("(", "").replace(")", "").split(",") if part.strip()]
    if len(parts) != 7:
        raise ValueError(f"Expected seven comma-separated joint values, got {text!r}")
    return torch.tensor(parts, device=device, dtype=dtype).view(1, 7)


def _skew_batch(vec: torch.Tensor) -> torch.Tensor:
    zeros = torch.zeros_like(vec[:, 0])
    return torch.stack(
        (
            zeros,
            -vec[:, 2],
            vec[:, 1],
            vec[:, 2],
            zeros,
            -vec[:, 0],
            -vec[:, 1],
            vec[:, 0],
            zeros,
        ),
        dim=-1,
    ).reshape(vec.shape[0], 3, 3)


def _control_point_pose(plug_pos: torch.Tensor, plug_quat: torch.Tensor, tip_offset_local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    offset_w = quat_rotate_wxyz(plug_quat, tip_offset_local.expand(plug_pos.shape[0], -1))
    return plug_pos + offset_w, offset_w


def _control_point_jacobian(origin_jacobian: torch.Tensor, offset_w: torch.Tensor) -> torch.Tensor:
    jac = origin_jacobian.clone()
    jac[:, 0:3, :] = jac[:, 0:3, :] - torch.bmm(_skew_batch(offset_w), jac[:, 3:6, :])
    return jac


def _damped_delta(jac: torch.Tensor, err: torch.Tensor, damping: float) -> torch.Tensor:
    target_device = jac.device
    if jac.shape[0] != err.shape[0]:
        raise RuntimeError(f"IK Jacobian/task mismatch: jac={tuple(jac.shape)}, err={tuple(err.shape)}")
    if jac.is_cuda:
        jac = jac.detach().cpu().contiguous()
        err = err.detach().cpu().contiguous()
    lhs = jac @ jac.transpose(0, 1)
    eye = torch.eye(lhs.shape[0], device=jac.device, dtype=jac.dtype)
    solved = torch.linalg.solve(lhs + damping * eye, err.unsqueeze(-1)).squeeze(-1)
    return (jac.transpose(0, 1) @ solved).to(target_device)


def main() -> None:
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    active = _parse_active_joints(args_cli.active_joints)
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=1)
    env_cfg.ik_diagnostics_enabled = True
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset(seed=42)
    u = env.unwrapped
    dev = u.device
    q_seed = u.robot.data.joint_pos.torch[:, u._arm_joint_ids].clone()
    q_lo = u._q_lo.clone()
    q_hi = u._q_hi.clone()
    socket_pos = u._socket_pos_w.clone()
    tip_offset_local = torch.tensor(_parse_vec3(args_cli.tip_offset_local), device=dev, dtype=q_seed.dtype).view(1, 3)
    target_pos = socket_pos + torch.tensor(
        (0.0, 0.0, args_cli.socket_mouth_offset + args_cli.standoff), device=dev, dtype=q_seed.dtype
    ).view(1, 3)
    target_quat = torch.tensor([PLUG_TARGET_QUAT_W], device=dev, dtype=q_seed.dtype)
    trace = []
    max_step = math.radians(args_cli.max_joint_step_deg)
    active_t = torch.tensor(active, device=dev, dtype=torch.long)
    candidates = []
    generator = torch.Generator(device=dev)
    generator.manual_seed(int(args_cli.seed))
    restart_count = max(int(args_cli.restarts), 1)
    seeds = [q_seed]
    seed_q_override = _parse_q7(args_cli.seed_q, dev, q_seed.dtype)
    if seed_q_override is not None:
        seeds.insert(0, torch.clamp(seed_q_override, q_lo, q_hi))
    for _ in range(restart_count - 1):
        sample = q_lo + (q_hi - q_lo) * torch.rand(q_seed.shape, generator=generator, device=dev, dtype=q_seed.dtype)
        seeds.append(sample)

    best = None
    best_trace = []
    for restart_id, seed_q in enumerate(seeds):
        q = seed_q.clone()
        restart_trace = []
        for iteration in range(args_cli.iterations):
            _write_arm_q(u, q)
            plug_pos, plug_quat = u._plug_pose_w()
            control_pos, offset_w = _control_point_pose(plug_pos, plug_quat, tip_offset_local)
            pos_err_vec = target_pos - control_pos
            rot_err_vec = quat_to_rotvec_wxyz(plug_quat, target_quat) * float(args_cli.rot_weight)
            err = torch.cat((pos_err_vec[0], rot_err_vec[0]), dim=0)
            jac_full = _control_point_jacobian(u._ee_jacobian(), offset_w)
            jac = jac_full[0][:, active_t].clone().contiguous()
            jac[3:6, :] *= float(args_cli.rot_weight)
            dq_active = _damped_delta(jac, err, float(args_cli.damping))
            step_scale = torch.clamp(max_step / torch.clamp(torch.max(torch.abs(dq_active)), min=1.0e-12), max=1.0)
            dq_active = dq_active * step_scale
            q_next = q.clone()
            q_next[:, active_t] = torch.clamp(q[:, active_t] + dq_active.view(1, -1), q_lo[:, active_t], q_hi[:, active_t])
            q = q_next
            if iteration % 10 == 0 or iteration == args_cli.iterations - 1:
                restart_trace.append(
                    (
                        restart_id,
                        iteration,
                        float(torch.linalg.norm(pos_err_vec[0]).detach().cpu()),
                        float(torch.rad2deg(torch.linalg.norm(rot_err_vec[0] / max(float(args_cli.rot_weight), 1.0e-12))).detach().cpu()),
                        [float(value) for value in q[0].detach().cpu().tolist()],
                    )
                )
        _write_arm_q(u, q)
        plug_pos, plug_quat = u._plug_pose_w()
        control_pos, _offset_w = _control_point_pose(plug_pos, plug_quat, tip_offset_local)
        pos_err = torch.linalg.norm(control_pos - target_pos, dim=-1)
        rot_err_deg = torch.rad2deg(torch.linalg.norm(quat_to_rotvec_wxyz(plug_quat, target_quat), dim=-1))
        score = pos_err + 0.001 * rot_err_deg
        row = (float(score.item()), float(pos_err.item()), float(rot_err_deg.item()), restart_id, q.clone())
        candidates.append(row)
        if best is None or row[0] < best[0]:
            best = row
            best_trace = restart_trace
    if best is None:
        raise RuntimeError("IK produced no candidates")
    q = best[4]
    trace = best_trace

    _write_arm_q(u, q)
    plug_pos, plug_quat = u._plug_pose_w()
    control_pos, offset_w = _control_point_pose(plug_pos, plug_quat, tip_offset_local)
    j = _control_point_jacobian(u._ee_jacobian(), offset_w)
    cond_jjt = torch.linalg.cond((j @ j.transpose(1, 2)).detach().cpu()).to(device=dev)
    tip_axis = quat_rotate_wxyz(plug_quat, torch.tensor(PLUG_TIP_AXIS_LOCAL, device=dev, dtype=torch.float32))
    insertion_axis = torch.tensor(INSERTION_AXIS_W, device=dev, dtype=torch.float32).view(1, 3)
    lateral = torch.linalg.norm((control_pos - socket_pos)[:, 0:2], dim=-1)
    pos_err = torch.linalg.norm(control_pos - target_pos, dim=-1)
    axis_err_deg = _angle_deg(tip_axis, insertion_axis)
    rot_err_deg = torch.rad2deg(torch.linalg.norm(quat_to_rotvec_wxyz(plug_quat, target_quat), dim=-1))
    ok = (
        pos_err.item() < 0.001
        and lateral.item() < 0.001
        and axis_err_deg.item() < 2.0
        and rot_err_deg.item() < 2.0
        and cond_jjt.item() < float(env_cfg.max_cond_jjt)
    )

    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    q_list = [float(value) for value in q[0].detach().cpu().tolist()]
    lines = [
        "# IK Staging Solve",
        "",
        f"- active_joints: `{args_cli.active_joints}`",
        f"- iterations: `{args_cli.iterations}`",
        f"- restarts: `{restart_count}`",
        f"- standoff_m: `{args_cli.standoff}`",
        f"- socket_mouth_offset_m: `{args_cli.socket_mouth_offset}`",
        f"- tip_offset_local: `{args_cli.tip_offset_local}`",
        f"- IK_STAGING_SOLVE_OK = {ok}",
        f"- plug_pos_w: `{plug_pos[0].detach().cpu().tolist()}`",
        f"- control_pos_w: `{control_pos[0].detach().cpu().tolist()}`",
        f"- socket_pos_w: `{socket_pos[0].detach().cpu().tolist()}`",
        f"- target_pos_w: `{target_pos[0].detach().cpu().tolist()}`",
        f"- joint_pos_rad: `{q_list}`",
        f"- pos_err_m: `{pos_err.item():.9f}`",
        f"- lateral_m: `{lateral.item():.9f}`",
        f"- axis_err_deg: `{axis_err_deg.item():.6f}`",
        f"- rot_err_deg: `{rot_err_deg.item():.6f}`",
        f"- cond_jjt: `{cond_jjt.item():.6g}`",
        "",
        "## Candidates",
        "",
        "| restart | score | pos_err_m | rot_err_deg | q_rad |",
        "|---:|---:|---:|---:|---|",
    ]
    for score, candidate_pos_err, candidate_rot_err, restart_id, candidate_q in sorted(candidates, key=lambda item: item[0])[:20]:
        candidate_q_row = [float(value) for value in candidate_q[0].detach().cpu().tolist()]
        lines.append(
            f"| {restart_id} | {score:.9f} | {candidate_pos_err:.9f} | {candidate_rot_err:.6f} | "
            f"({', '.join(f'{value:.6f}' for value in candidate_q_row)}) |"
        )
    lines.extend(
        [
            "",
        "## Trace",
        "",
            "| restart | iter | pos_err_m | rot_err_deg | q_rad |",
            "|---:|---:|---:|---:|---|",
        ]
    )
    for restart_id, iteration, pos_e, rot_e, q_row in trace:
        lines.append(
            f"| {restart_id} | {iteration} | {pos_e:.9f} | {rot_e:.6f} | "
            f"({', '.join(f'{value:.6f}' for value in q_row)}) |"
        )
    args_cli.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"IK_STAGING_SOLVE_OK = {ok}")
    print(f"PRE_INSERT_POSE_RAD = {tuple(q_list)}")
    print(f"[INFO] wrote {args_cli.report}")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
