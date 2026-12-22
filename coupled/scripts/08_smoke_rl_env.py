#!/usr/bin/env python3
# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/5.1.0/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/articulation_controller.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/newton_physics.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/py/api/classisaacsim_1_1physics_1_1newton_1_1tensors_1_1_base_rigid_body_view.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/py/api/classisaacsim_1_1physics_1_1newton_1_1tensors_1_1_base_articulation_view.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/5.1.0/sensors/isaacsim_sensors_physics_contact.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/create_direct_rl_env.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/register_rl_env_gym.md
# /home/gtk/newton_rm75_ws/external/IsaacLab/source/isaaclab/isaaclab/app/sim_launcher.py
# /home/gtk/Downloads/CODEX_RM75_RJ45_CONNECTOR_TO_VBD_REFACTOR.md
"""Reset and step the coupled task with zero or privileged-teacher actions."""

from __future__ import annotations

import argparse
import json
import signal
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_newton.physics import NewtonManager

import rm75_rj45_coupled.tasks.rj45_insert  # noqa: F401
import rm75_rj45_coupled.tasks.rj45_insert.env as rj45_insert_env_module
import rm75_rj45_coupled.tasks.rj45_insert.task_core as rj45_task_core_module
from rm75_rj45_coupled.physics.coupled_cfg import NewtonRj45CoupledManager
from rm75_rj45_coupled.latch_cycle_evidence import (
    artifact_bundle_paths,
    write_latch_cycle_evidence,
)
from rm75_rj45_coupled.tasks.rj45_insert.constants import CAVITY_DEPTH_TOTAL_M
from rm75_rj45_coupled.tasks.rj45_insert.curriculum import privileged_teacher_action
from rm75_rj45_coupled.tasks.rj45_insert.env_cfg import Rj45CableInsertEnvCfg


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num-envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=120)
parser.add_argument(
    "--reset-anchors-path",
    type=Path,
    default=None,
    help="Use a separately generated smoke-only reset-anchor JSON branch.",
)
parser.add_argument("--stage", choices=("reach", "preinsert", "insertion"), default="reach")
parser.add_argument("--teacher", action="store_true")
parser.add_argument(
    "--teacher-target-depth-m",
    type=float,
    default=None,
    help=(
        "Process-local insertion success/teacher target depth override [m]; "
        "must remain below the physical cavity through-bottom depth."
    ),
)
parser.add_argument(
    "--teacher-final-insertion-depth-limit-m",
    type=float,
    default=0.010,
    help=(
        "Maximum mouth-relative physical depth commanded by the scripted teacher "
        "and official PD approach [m]. Defaults to 10 mm for the current "
        "11.2319 mm physical cavity; it is a safety boundary, not success depth."
    ),
)
parser.add_argument(
    "--teacher-accumulate-axial-command",
    action=argparse.BooleanOptionalAction,
    default=False,
    help=(
        "For scripted insertion only, integrate a mouth-relative axial command "
        "after XY/attitude arming. The command-to-actual depth gap acts as an "
        "implicit contact signal through the compliant D6 mount."
    ),
)
parser.add_argument(
    "--teacher-latch-cycle",
    action="store_true",
    help=(
        "Run smoke-only approach -> hold -> withdrawal validation using the "
        "official single-hinge latch. PPO and the normal teacher are unchanged."
    ),
)
parser.add_argument(
    "--teacher-cycle-entry-depth-m",
    type=float,
    default=0.0090,
    help=(
        "Deprecated compatibility option [m].  Latch-cycle approach->hold is "
        "triggered by qualified socket--latch contact, not insertion depth."
    ),
)
parser.add_argument(
    "--teacher-cycle-contact-deflection-force-n",
    type=float,
    default=1.0,
    help=(
        "Minimum direct socket--latch normal load that qualifies a latch "
        "deflection event [N]."
    ),
)
parser.add_argument(
    "--teacher-cycle-contact-deflection-hold-steps",
    type=int,
    default=3,
    help=(
        "Consecutive socket--latch force-and-angle samples required to qualify "
        "the insertion deflection event."
    ),
)
parser.add_argument(
    "--teacher-cycle-contact-release-force-n",
    type=float,
    default=0.5,
    help=(
        "Maximum socket--latch normal load after a qualified deflection that "
        "marks passage of the entry shoulder [N]."
    ),
)
parser.add_argument(
    "--teacher-cycle-contact-release-hold-steps",
    type=int,
    default=3,
    help=(
        "Consecutive unloaded socket--latch samples required after qualified "
        "deflection before starting the rebound dwell."
    ),
)
parser.add_argument(
    "--teacher-cycle-angle-sequence-withdraw-probe",
    action="store_true",
    help=(
        "Diagnostic only: if direct socket--latch telemetry is absent, allow a "
        "sustained deflection followed by >=50% angular rebound at retention "
        "depth to start hold/withdraw. This executes the pull test but never "
        "qualifies direct-contact bending or the overall acceptance result."
    ),
)
parser.add_argument(
    "--teacher-cycle-hold-steps",
    type=int,
    default=180,
    help="Zero-action dwell duration after entering the socket [steps].",
)
parser.add_argument(
    "--teacher-cycle-withdraw-steps",
    type=int,
    default=360,
    help="Commanded withdrawal duration after the latch dwell [steps].",
)
parser.add_argument(
    "--teacher-cycle-withdraw-clearance-m",
    type=float,
    default=0.003,
    help="Withdrawal target above the socket mouth along its outward axis [m].",
)
parser.add_argument(
    "--teacher-cycle-withdraw-max-step-m",
    type=float,
    default=0.00005,
    help=(
        "Maximum socket-axis withdrawal step per environment step [m]. "
        "XY and orientation commands are disabled during withdrawal."
    ),
)
parser.add_argument(
    "--teacher-cycle-withdraw-force-ramp-max-n",
    type=float,
    default=None,
    help=(
        "Enable compliance-based withdrawal force control: linearly ramp the "
        "desired upward gripper force from 0 to this value [N]. The RM75 mount "
        "moves only along the socket axis; force is estimated from D6 elastic "
        "deflection and all Newton reaction channels remain logged."
    ),
)
parser.add_argument(
    "--teacher-cycle-withdraw-force-ramp-start-n",
    type=float,
    default=0.0,
    help=(
        "Initial upward-force target at the first withdrawal step [N]. "
        "Use a nonzero value only after a coarse scan has established a safe "
        "non-release lower bound."
    ),
)
parser.add_argument(
    "--teacher-cycle-withdraw-force-ramp-steps",
    type=int,
    default=None,
    help=(
        "Steps over which the desired upward force reaches its maximum. "
        "Defaults to --teacher-cycle-withdraw-steps."
    ),
)
parser.add_argument(
    "--teacher-cycle-withdraw-force-gain",
    type=float,
    default=0.25,
    help=(
        "Dimensionless proportional gain mapping D6 force error to an outward "
        "mount displacement correction."
    ),
)
parser.add_argument(
    "--teacher-cycle-withdraw-arm-kp-scale",
    type=float,
    default=1.0,
    help=(
        "Arm joint-PD stiffness multiplier used only during the withdrawal "
        "phase of a deterministic latch force probe."
    ),
)
parser.add_argument(
    "--teacher-cycle-progress-every",
    type=int,
    default=0,
    help="Print wall time, phase, target/actual force, angle and depth every N steps.",
)
parser.add_argument(
    "--teacher-cycle-stop-on-mouth-exit",
    action="store_true",
    help="Stop and write evidence immediately after withdrawal depth reaches 0 m.",
)
parser.add_argument(
    "--teacher-cycle-save-latched-snapshot",
    type=Path,
    default=None,
    help="Save the first post-hold/pre-withdraw Newton state to a compressed NPZ.",
)
parser.add_argument(
    "--teacher-cycle-load-latched-snapshot",
    type=Path,
    default=None,
    help="Restore a saved post-hold Newton state and start directly in withdrawal.",
)
parser.add_argument(
    "--teacher-cycle-stop-after-snapshot",
    action="store_true",
    help="Stop immediately after writing the post-hold latched-state snapshot.",
)
parser.add_argument(
    "--teacher-cycle-withdraw-force-step-n",
    type=float,
    default=None,
    help="Use a staircase force target with this increment [N] instead of a ramp.",
)
parser.add_argument(
    "--teacher-cycle-withdraw-force-step-hold-steps",
    type=int,
    default=30,
    help="Number of solved steps held at each staircase force level.",
)
parser.add_argument(
    "--teacher-cycle-deflection-angle-rad",
    type=float,
    default=-0.10,
    help="Required signed latch angle during socket--latch contact [rad].",
)
parser.add_argument(
    "--teacher-cycle-hold-angle-rad",
    type=float,
    default=-0.0142,
    help="Expected relaxed single-hinge latch angle during the dwell [rad].",
)
parser.add_argument(
    "--teacher-cycle-hold-angle-tolerance-rad",
    type=float,
    default=0.01,
    help="Absolute tolerance around --teacher-cycle-hold-angle-rad [rad].",
)
parser.add_argument(
    "--teacher-cycle-max-force-n",
    type=float,
    default=12.0,
    help="Approach force ceiling for the accumulated official-latch smoke cycle [N].",
)
parser.add_argument(
    "--teacher-cycle-official-pd-drive",
    action=argparse.BooleanOptionalAction,
    default=False,
    help=(
        "Compatibility diagnostic only: add the upstream free-plug gizmo's "
        "world-space PD load.  Leave disabled for an RM75 run: the arm mount "
        "and its compliant D6 are then the only plug driver."
    ),
)
parser.add_argument(
    "--teacher-cycle-hold-freeze-pd-target",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "On measured entry, capture the physical plug position as the VBD PD "
        "hold target. This removes residual axial preload during the latch "
        "dwell without making the plug kinematic."
    ),
)
parser.add_argument(
    "--teacher-cycle-pd-enable-depth-m",
    type=float,
    default=-0.001,
    help="Measured depth at which the official VBD PD drive takes over latch loading [m].",
)
parser.add_argument(
    "--teacher-cycle-pd-target-depth-m",
    type=float,
    default=0.0091,
    help="Mouth-relative physical target depth used by the official PD approach drive [m].",
)
parser.add_argument(
    "--teacher-cycle-pd-target-step-m",
    type=float,
    default=0.0001,
    help=(
        "Per-environment-step advance of the official PD target [m]. The target "
        "is retained after a latch arrest, so this is a target ramp, not a force cap."
    ),
)
parser.add_argument(
    "--teacher-cycle-pd-stiffness-n-m",
    type=float,
    default=50.0,
    help="Official RJ45 gizmo translational stiffness [N/m].",
)
parser.add_argument(
    "--teacher-cycle-pd-damping-ns-m",
    type=float,
    default=10.0,
    help="Official RJ45 gizmo translational damping [N*s/m].",
)
parser.add_argument(
    "--teacher-cycle-retention-min-depth-m",
    type=float,
    default=0.008,
    help="Minimum physical insertion depth after reverse PD loading to count as retained [m].",
)
parser.add_argument(
    "--teacher-max-insertion-step-m",
    type=float,
    default=0.0004,
    help="Maximum axial Cartesian step used by the scripted teacher [m].",
)
parser.add_argument(
    "--teacher-max-lateral-step-m",
    type=float,
    default=0.0003,
    help="Maximum free-space lateral Cartesian correction per teacher step [m].",
)
parser.add_argument(
    "--teacher-max-rotation-step-rad",
    type=float,
    default=0.001,
    help="Near-mouth maximum orientation correction per teacher step [rad].",
)
parser.add_argument(
    "--teacher-far-xy-step-m",
    type=float,
    default=0.0015,
    help="XY correction cap when the plug is more than 5 mm above the mouth [m].",
)
parser.add_argument(
    "--teacher-far-rotation-step-rad",
    type=float,
    default=0.005,
    help="Orientation correction cap when the plug is more than 5 mm above the mouth [rad].",
)
parser.add_argument(
    "--teacher-mid-xy-step-m",
    type=float,
    default=0.0005,
    help="XY correction cap from 5 mm to 1 mm above the mouth [m].",
)
parser.add_argument(
    "--teacher-mid-rotation-step-rad",
    type=float,
    default=0.002,
    help="Orientation correction cap from 5 mm to 1 mm above the mouth [rad].",
)
parser.add_argument(
    "--teacher-xy-cavity-half-extent-m",
    type=float,
    default=0.0010,
    help=(
        "Half-width of the conservative world-XY cavity-safe rectangle used "
        "to arm axial teacher motion [m]."
    ),
)
parser.add_argument(
    "--teacher-near-mouth-start-depth-m",
    type=float,
    default=-0.003,
    help=(
        "Depth at which the stricter near-mouth XY/attitude guard begins [m]. "
        "Negative values are above the physical mouth."
    ),
)
parser.add_argument(
    "--teacher-near-mouth-xy-half-extent-m",
    type=float,
    default=0.0004,
    help="Half-width of the stricter actual plug XY gate near the socket mouth [m].",
)
parser.add_argument(
    "--teacher-near-mouth-xy-hold-steps",
    type=int,
    default=12,
    help="Consecutive strict near-mouth XY/attitude-ready steps required before axial motion.",
)
parser.add_argument(
    "--teacher-near-mouth-lateral-step-m",
    type=float,
    default=0.00005,
    help="Maximum lateral Cartesian correction per step in the near-mouth guard [m].",
)
parser.add_argument(
    "--teacher-near-mouth-rotation-step-rad",
    type=float,
    default=0.00025,
    help="Maximum orientation correction per step in the near-mouth guard [rad].",
)
parser.add_argument(
    "--teacher-cavity-bias-toward-robot-m",
    type=float,
    default=0.0,
    help=(
        "Near-mouth world-XY target bias toward the fixed robot base [m]. "
        "Smoke-only; use 0.001 to pre-seat the plug toward the arm-side "
        "socket wall before axial insertion."
    ),
)
parser.add_argument(
    "--teacher-xy-hold-steps",
    type=int,
    default=5,
    help="Consecutive XY-in-cavity and orientation-ready steps before axial motion is armed.",
)
parser.add_argument(
    "--teacher-force-soft-n",
    type=float,
    default=8.0,
    help="Freeze axial advance when measured wrist force reaches this value [N].",
)
parser.add_argument(
    "--teacher-force-retreat-n",
    type=float,
    default=15.0,
    help="Enter the contact retreat state when measured wrist force reaches this value [N].",
)
parser.add_argument(
    "--teacher-force-retreat-step-m",
    type=float,
    default=0.0002,
    help="Per-step +Z retreat distance used by the contact state machine [m].",
)
parser.add_argument(
    "--teacher-force-retreat-steps",
    type=int,
    default=6,
    help="Minimum retreat-state duration before XY realignment may resume.",
)
parser.add_argument(
    "--teacher-geometric-retreat-depth-m",
    type=float,
    default=None,
    help=(
        "Enable geometry-driven retreat at/inside this insertion depth [m]. "
        "When the rectangular XY or attitude gate is then lost, retreat and "
        "realign instead of accepting an out-of-cavity false depth."
    ),
)
parser.add_argument(
    "--teacher-approach-steps",
    type=int,
    default=None,
    help="Teacher-action steps before a zero-action position-hold phase; omit to keep moving.",
)
parser.add_argument(
    "--teacher-contact-retreat-force-n",
    type=float,
    default=None,
    help="Enable sanity-teacher retreat when root contact exceeds this force [N].",
)
parser.add_argument(
    "--teacher-contact-retreat-step-m",
    type=float,
    default=0.0002,
    help="Axial retreat step used after contact disrupts alignment [m].",
)
parser.add_argument(
    "--teacher-contact-approach-depth-m",
    type=float,
    default=None,
    help="Start the reduced-speed contact approach at this insertion depth [m].",
)
parser.add_argument(
    "--teacher-contact-max-insertion-step-m",
    type=float,
    default=0.00005,
    help="Maximum axial step in the reduced-speed contact-approach zone [m].",
)
parser.add_argument(
    "--measurement-start-step",
    type=int,
    default=0,
    help="First step included in G-COUP ratio/cosine metrics (for hold-phase measurement).",
)
parser.add_argument(
    "--trace-load-projection",
    action="store_true",
    help="Include per-step raw VBD mount-wrench to arm-Jacobian load projections in the JSON report.",
)
parser.add_argument(
    "--proxy-relaxation",
    type=float,
    default=None,
    help="Override the fixed robot-to-connector feedback relaxation for a G-COUP probe.",
)
parser.add_argument(
    "--root-raw-feedback",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="Enable the experimental unrelaxed plug-root feedback replacement.",
)
parser.add_argument(
    "--num-substeps",
    type=int,
    default=None,
    help="Override Newton substeps for a G-COUP probe without changing the task default.",
)
parser.add_argument(
    "--trace-teacher",
    action="store_true",
    help="Print and include per-step teacher axial-direction diagnostics in the JSON report.",
)
parser.add_argument(
    "--trace-teacher-state",
    action="store_true",
    help="Include reset-safe teacher state at every step for insertion diagnosis.",
)
parser.add_argument(
    "--line-a-fixed-root-socket-sdf",
    action="store_true",
    help=(
        "Run the isolated A-line diagnostic: restore the TD.3 pre-D6 fixed "
        "plug mount and author SDF cooking on the socket only."
    ),
)
parser.add_argument(
    "--line-c-socket-scale-1p5",
    action="store_true",
    help=(
        "Run the isolated C-line geometry diagnostic: scale the socket mesh "
        "uniformly by 1.5 while re-anchoring its base to the tabletop."
    ),
)
socket_scale_group = parser.add_mutually_exclusive_group()
socket_scale_group.add_argument(
    "--socket-horizontal-scale",
    type=float,
    default=None,
    help=(
        "Smoke-only socket mesh-local X/Z scale; mesh-local Y (insertion "
        "depth) remains exactly 1.0."
    ),
)
socket_scale_group.add_argument(
    "--socket-width-scale",
    type=float,
    default=None,
    help=(
        "Smoke-only socket mesh-local X width scale. Mesh-local Y "
        "(world-Z insertion/depth) and mesh-local Z (latch clearance) "
        "both remain exactly 1.0."
    ),
)
parser.add_argument(
    "--socket-sdf-collision",
    action=argparse.BooleanOptionalAction,
    default=None,
    help=(
        "Select Newton SDF collision for the socket while retaining the current "
        "root-mount topology and selected socket scale. Use "
        "--no-socket-sdf-collision to explicitly select triangle collision."
    ),
)
parser.add_argument(
    "--connector-rigid-contact-hard",
    action=argparse.BooleanOptionalAction,
    default=None,
    help=(
        "Smoke-only override for SolverVBD rigid_contact_hard. The official "
        "RJ45 example uses the soft VBD rigid-contact path."
    ),
)
parser.add_argument(
    "--plug-density-kg-m3",
    type=float,
    default=None,
    help=(
        "Smoke-only plug density override. Use 1e6 to reproduce the official "
        "RJ45 example's plug/latch numerical mass regime."
    ),
)
parser.add_argument(
    "--d6-linear-target-ke",
    type=float,
    default=None,
    help="Smoke-only B-line override for the D6 linear drive stiffness.",
)
parser.add_argument(
    "--d6-linear-limit-mm",
    type=float,
    default=None,
    help="Smoke-only B-line override for the symmetric D6 linear limit in mm.",
)
parser.add_argument(
    "--d6-angular-target-ke",
    type=float,
    default=None,
    help="Smoke-only B-line override for the D6 angular drive stiffness.",
)
parser.add_argument(
    "--report-file",
    type=Path,
    default=None,
    help="Optional JSON path for the final deterministic smoke report.",
)
parser.add_argument(
    "--hold-after-success",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="Keep a successful insertion in place instead of auto-resetting.",
)
add_launcher_args(parser)
parser.set_defaults(headless=True, visualizer=None)
args_cli = parser.parse_args()


def main() -> None:
    final_insertion_depth_limit_m = float(args_cli.teacher_final_insertion_depth_limit_m)
    if args_cli.teacher_max_insertion_step_m <= 0.0:
        raise ValueError("--teacher-max-insertion-step-m must be positive")
    if not 0.0 < final_insertion_depth_limit_m < CAVITY_DEPTH_TOTAL_M:
        raise ValueError(
            "--teacher-final-insertion-depth-limit-m must be in (0, "
            f"CAVITY_DEPTH_TOTAL_M={CAVITY_DEPTH_TOTAL_M:.9f})"
        )
    if args_cli.teacher_target_depth_m is not None and not (
        0.0 < args_cli.teacher_target_depth_m < CAVITY_DEPTH_TOTAL_M
    ):
        raise ValueError(
            "--teacher-target-depth-m must be in (0, CAVITY_DEPTH_TOTAL_M) "
            f"= (0, {CAVITY_DEPTH_TOTAL_M:.9f})"
        )
    if not 0.0 < args_cli.teacher_cycle_entry_depth_m < CAVITY_DEPTH_TOTAL_M:
        raise ValueError(
            "--teacher-cycle-entry-depth-m is deprecated but, when supplied, "
            "must still lie inside the physical cavity"
        )
    if args_cli.teacher_cycle_contact_deflection_force_n <= 0.0:
        raise ValueError("--teacher-cycle-contact-deflection-force-n must be positive")
    if args_cli.teacher_cycle_contact_deflection_hold_steps < 1:
        raise ValueError("--teacher-cycle-contact-deflection-hold-steps must be positive")
    if not 0.0 <= args_cli.teacher_cycle_contact_release_force_n < (
        args_cli.teacher_cycle_contact_deflection_force_n
    ):
        raise ValueError(
            "--teacher-cycle-contact-release-force-n must be non-negative and "
            "smaller than --teacher-cycle-contact-deflection-force-n"
        )
    if args_cli.teacher_cycle_contact_release_hold_steps < 1:
        raise ValueError("--teacher-cycle-contact-release-hold-steps must be positive")
    if args_cli.teacher_cycle_hold_steps < 1 or args_cli.teacher_cycle_withdraw_steps < 1:
        raise ValueError("latch-cycle hold and withdrawal step counts must be positive")
    if args_cli.teacher_cycle_withdraw_clearance_m <= 0.0:
        raise ValueError("--teacher-cycle-withdraw-clearance-m must be positive")
    if args_cli.teacher_cycle_withdraw_max_step_m <= 0.0:
        raise ValueError("--teacher-cycle-withdraw-max-step-m must be positive")
    if (
        args_cli.teacher_cycle_withdraw_force_ramp_max_n is not None
        and args_cli.teacher_cycle_withdraw_force_ramp_max_n <= 0.0
    ):
        raise ValueError("--teacher-cycle-withdraw-force-ramp-max-n must be positive")
    if args_cli.teacher_cycle_withdraw_force_ramp_start_n < 0.0:
        raise ValueError("--teacher-cycle-withdraw-force-ramp-start-n must be non-negative")
    if (
        args_cli.teacher_cycle_withdraw_force_ramp_max_n is not None
        and args_cli.teacher_cycle_withdraw_force_ramp_start_n
        >= args_cli.teacher_cycle_withdraw_force_ramp_max_n
    ):
        raise ValueError(
            "--teacher-cycle-withdraw-force-ramp-start-n must be below the ramp maximum"
        )
    if (
        args_cli.teacher_cycle_withdraw_force_ramp_steps is not None
        and args_cli.teacher_cycle_withdraw_force_ramp_steps < 1
    ):
        raise ValueError("--teacher-cycle-withdraw-force-ramp-steps must be positive")
    if args_cli.teacher_cycle_withdraw_force_gain <= 0.0:
        raise ValueError("--teacher-cycle-withdraw-force-gain must be positive")
    if args_cli.teacher_cycle_withdraw_arm_kp_scale <= 0.0:
        raise ValueError("--teacher-cycle-withdraw-arm-kp-scale must be positive")
    if args_cli.teacher_cycle_progress_every < 0:
        raise ValueError("--teacher-cycle-progress-every must be non-negative")
    if (
        args_cli.teacher_cycle_withdraw_force_step_n is not None
        and args_cli.teacher_cycle_withdraw_force_step_n <= 0.0
    ):
        raise ValueError("--teacher-cycle-withdraw-force-step-n must be positive")
    if args_cli.teacher_cycle_withdraw_force_step_hold_steps < 1:
        raise ValueError(
            "--teacher-cycle-withdraw-force-step-hold-steps must be positive"
        )
    if (
        args_cli.teacher_cycle_withdraw_force_step_n is not None
        and args_cli.teacher_cycle_withdraw_force_ramp_max_n is None
    ):
        raise ValueError(
            "--teacher-cycle-withdraw-force-step-n requires a force maximum"
        )
    if (
        args_cli.teacher_cycle_stop_after_snapshot
        and args_cli.teacher_cycle_save_latched_snapshot is None
    ):
        raise ValueError(
            "--teacher-cycle-stop-after-snapshot requires a snapshot output path"
        )
    if (
        args_cli.teacher_cycle_load_latched_snapshot is not None
        and not args_cli.teacher_cycle_load_latched_snapshot.is_file()
    ):
        raise FileNotFoundError(args_cli.teacher_cycle_load_latched_snapshot)
    if args_cli.teacher_cycle_deflection_angle_rad >= 0.0:
        raise ValueError("--teacher-cycle-deflection-angle-rad must be negative")
    if args_cli.teacher_cycle_hold_angle_tolerance_rad <= 0.0:
        raise ValueError("--teacher-cycle-hold-angle-tolerance-rad must be positive")
    if not 0.0 < args_cli.teacher_cycle_max_force_n < args_cli.teacher_force_retreat_n:
        raise ValueError("--teacher-cycle-max-force-n must be in (0, teacher-force-retreat-n)")
    if args_cli.teacher_cycle_pd_target_depth_m <= 0.0:
        raise ValueError("--teacher-cycle-pd-target-depth-m must be positive")
    if args_cli.teacher_cycle_pd_target_step_m <= 0.0:
        raise ValueError("--teacher-cycle-pd-target-step-m must be positive")
    if args_cli.teacher_cycle_retention_min_depth_m > final_insertion_depth_limit_m:
        raise ValueError(
            "--teacher-cycle-retention-min-depth-m must not exceed "
            "--teacher-final-insertion-depth-limit-m"
        )
    if args_cli.teacher_latch_cycle and not args_cli.teacher:
        raise ValueError("--teacher-latch-cycle requires --teacher")
    if args_cli.teacher_latch_cycle and args_cli.num_envs != 1:
        raise ValueError("--teacher-latch-cycle is intentionally single-environment")
    if min(
        args_cli.teacher_max_lateral_step_m,
        args_cli.teacher_max_rotation_step_rad,
        args_cli.teacher_far_xy_step_m,
        args_cli.teacher_far_rotation_step_rad,
        args_cli.teacher_mid_xy_step_m,
        args_cli.teacher_mid_rotation_step_rad,
    ) <= 0.0:
        raise ValueError("all teacher XY/rotation step caps must be positive")
    if args_cli.teacher_xy_cavity_half_extent_m <= 0.0:
        raise ValueError("--teacher-xy-cavity-half-extent-m must be positive")
    if args_cli.teacher_near_mouth_start_depth_m > 0.0:
        raise ValueError("--teacher-near-mouth-start-depth-m must be at or above the mouth")
    if args_cli.teacher_near_mouth_xy_half_extent_m <= 0.0:
        raise ValueError("--teacher-near-mouth-xy-half-extent-m must be positive")
    if args_cli.teacher_near_mouth_xy_hold_steps < 1:
        raise ValueError("--teacher-near-mouth-xy-hold-steps must be positive")
    if min(
        args_cli.teacher_near_mouth_lateral_step_m,
        args_cli.teacher_near_mouth_rotation_step_rad,
    ) <= 0.0:
        raise ValueError("near-mouth lateral and rotation step caps must be positive")
    if not 0.0 <= args_cli.teacher_cavity_bias_toward_robot_m <= 0.002:
        raise ValueError(
            "--teacher-cavity-bias-toward-robot-m must be in [0, 0.002]"
        )
    if args_cli.teacher_xy_hold_steps < 1:
        raise ValueError("--teacher-xy-hold-steps must be positive")
    if args_cli.teacher_force_soft_n <= 0.0:
        raise ValueError("--teacher-force-soft-n must be positive")
    if args_cli.teacher_force_retreat_n <= args_cli.teacher_force_soft_n:
        raise ValueError("--teacher-force-retreat-n must exceed --teacher-force-soft-n")
    if args_cli.teacher_force_retreat_step_m <= 0.0:
        raise ValueError("--teacher-force-retreat-step-m must be positive")
    if args_cli.teacher_force_retreat_steps < 1:
        raise ValueError("--teacher-force-retreat-steps must be positive")
    if args_cli.teacher_geometric_retreat_depth_m is not None and (
        args_cli.teacher_geometric_retreat_depth_m > 0.0
    ):
        raise ValueError(
            "--teacher-geometric-retreat-depth-m must be at or above the mouth"
        )
    if args_cli.teacher_approach_steps is not None and args_cli.teacher_approach_steps < 0:
        raise ValueError("--teacher-approach-steps must be non-negative")
    if args_cli.teacher_contact_retreat_force_n is not None and (
        args_cli.teacher_contact_retreat_force_n <= 0.0
    ):
        raise ValueError("--teacher-contact-retreat-force-n must be positive")
    if args_cli.teacher_contact_retreat_step_m <= 0.0:
        raise ValueError("--teacher-contact-retreat-step-m must be positive")
    if args_cli.teacher_contact_approach_depth_m is not None and (
        args_cli.teacher_contact_approach_depth_m > 0.0
    ):
        raise ValueError("--teacher-contact-approach-depth-m must be at or above the socket mouth")
    if args_cli.teacher_contact_max_insertion_step_m <= 0.0:
        raise ValueError("--teacher-contact-max-insertion-step-m must be positive")
    if args_cli.measurement_start_step < 0:
        raise ValueError("--measurement-start-step must be non-negative")
    cfg = Rj45CableInsertEnvCfg()
    # DirectRLEnv applies cfg.seed at the beginning of construction, before
    # scene/reset randomization is initialized.  reset(seed=42) below is too
    # late to make the construction path deterministic on its own.
    cfg.seed = 42
    # There are intentionally two incompatible drive topologies:
    #
    # * ``official_pd_drive`` is retained only to replay the upstream
    #   free-plug gizmo experiment.  It applies a world-space spring directly
    #   to the VBD plug and therefore must never be combined with an RM75
    #   position/IK drive when judging arm insertion behaviour.
    # * The normal RM75 latch cycle is mount impedance: the arm advances its
    #   own socket-relative target and the mount--plug D6 stores the resulting
    #   compliance.  A command-minus-actual depth gap is its implicit contact
    #   signal.  No second force source acts on the plug.
    arm_impedance_latch_cycle = (
        args_cli.teacher_latch_cycle
        and not args_cli.teacher_cycle_official_pd_drive
    )
    use_accumulated_arm_command = (
        args_cli.teacher_accumulate_axial_command or arm_impedance_latch_cycle
    )
    # The reduced-speed zone is optional for ordinary smoke runs.  Use an
    # unreachable threshold when omitted so the mount-impedance integrator
    # remains disabled instead of attempting ``float(None)`` during startup.
    persistent_target_approach_depth_m = (
        float(args_cli.teacher_contact_approach_depth_m)
        if args_cli.teacher_contact_approach_depth_m is not None
        else float("inf")
    )
    # Use a persistent arm joint target only for the deterministic
    # mount-impedance latch smoke.  This is the arm-side analogue of the
    # official example's persistent gizmo spring: a blocked plug retains a
    # bounded position error through the mount->plug D6.  PPO keeps its
    # existing resolved-rate target update semantics.
    # The persistent target is armed dynamically only after the free-space
    # mouth guard has settled.  Starting it at reset would wind up several
    # millimetres of joint error before the arm has approached the socket.
    cfg.smoke_accumulate_joint_target = False
    if args_cli.teacher_latch_cycle and args_cli.teacher_cycle_official_pd_drive:
        # This is an explicit *official-parity latch diagnostic*, not the PPO
        # mass model.  The upstream free-D6 example gives both plug and latch
        # a 1e6 kg/m^3 numerical density so its soft VBD SDF contact cannot
        # impart a launch impulse at the mouth.  A physical 5 g plug was
        # verified to tunnel ~40 mm in one 1/60 s step here, so retain the
        # upstream numerical mass for this isolated bend/retention test.
        # Normal PPO construction still uses the physical plastic density.
        cfg.plug_density_kg_m3 = 1.0e6
        # The coupled PD kernel also preserves the official persistent target
        # and unconditional plug/latch gravity cancellation.
        # The reference VBD RJ45 scene uses a soft rigid-contact response.
        # Keep the project's hard-contact setting for PPO, but use the
        # official contact branch for this isolated latch-bend/retention
        # experiment so a lip contact can rotate rather than impulse-launch.
        for entry in cfg.sim.physics.solver_cfg.entries:
            if entry.name == "connector":
                entry.solver_cfg.rigid_contact_hard = False
                break
    if args_cli.teacher_target_depth_m is not None:
        # This smoke-script override is deliberately process-local: the
        # environment target and the TaskCore success predicate import this
        # constant by value, so both modules need the same diagnostic depth.
        # Training constants and PPO configuration remain unchanged.
        target_depth_m = min(
            float(args_cli.teacher_target_depth_m),
            final_insertion_depth_limit_m,
        )
        rj45_insert_env_module.INSERTION_SUCCESS_DEPTH_M = target_depth_m
        rj45_task_core_module.INSERTION_SUCCESS_DEPTH_M = target_depth_m
    effective_cycle_pd_target_depth_m = min(
        float(args_cli.teacher_cycle_pd_target_depth_m),
        final_insertion_depth_limit_m,
    )
    cfg.scene.num_envs = args_cli.num_envs
    cfg.stage = args_cli.stage
    if args_cli.reset_anchors_path is not None:
        cfg.reset_anchors_path = str(args_cli.reset_anchors_path.resolve())
    if args_cli.line_a_fixed_root_socket_sdf:
        cfg.plug_root_joint_mode = "fixed"
        cfg.socket_sdf_collision = True
        # A remains the historical unscaled fixed-root/SDF diagnostic.
        cfg.socket_local_scale = None
        # Newton's cloner rejects SDF-bearing meshes if it later replaces
        # them with convex hulls.  This applies only to the isolated A line.
        cfg.sim.physics.simplify_meshes = False
    if args_cli.line_c_socket_scale_1p5:
        # Current D6 and mesh collision remain unchanged.  The authoring helper
        # updates the mouth reference consistently with the scaled socket.
        cfg.socket_uniform_scale = 1.5
        # C is intentionally the historical *uniform* scale experiment.
        cfg.socket_local_scale = None
    if args_cli.socket_horizontal_scale is not None:
        scale = float(args_cli.socket_horizontal_scale)
        if scale <= 0.0:
            raise ValueError("--socket-horizontal-scale must be positive")
        if args_cli.line_a_fixed_root_socket_sdf or args_cli.line_c_socket_scale_1p5:
            raise ValueError(
                "--socket-horizontal-scale cannot be combined with the A or C geometry diagnostics"
            )
        cfg.socket_uniform_scale = 1.0
        cfg.socket_local_scale = (scale, 1.0, scale)
    if args_cli.socket_width_scale is not None:
        scale = float(args_cli.socket_width_scale)
        if scale <= 0.0:
            raise ValueError("--socket-width-scale must be positive")
        if args_cli.line_a_fixed_root_socket_sdf or args_cli.line_c_socket_scale_1p5:
            raise ValueError(
                "--socket-width-scale cannot be combined with the A or C geometry diagnostics"
            )
        cfg.socket_uniform_scale = 1.0
        cfg.socket_local_scale = (scale, 1.0, 1.0)
    if args_cli.socket_sdf_collision is not None:
        cfg.socket_sdf_collision = bool(args_cli.socket_sdf_collision)
    if args_cli.connector_rigid_contact_hard is not None:
        connector_entry = next(
            entry
            for entry in cfg.sim.physics.solver_cfg.entries
            if entry.name == "connector"
        )
        connector_entry.solver_cfg.rigid_contact_hard = bool(
            args_cli.connector_rigid_contact_hard
        )
    if args_cli.plug_density_kg_m3 is not None:
        if float(args_cli.plug_density_kg_m3) <= 0.0:
            raise ValueError("--plug-density-kg-m3 must be positive")
        cfg.plug_density_kg_m3 = float(args_cli.plug_density_kg_m3)
    if cfg.socket_sdf_collision:
        # SDF data belongs to the triangle mesh and cannot survive Newton's
        # convex-hull simplification during cloning.
        cfg.sim.physics.simplify_meshes = False
    if args_cli.d6_linear_target_ke is not None:
        if args_cli.d6_linear_target_ke <= 0.0:
            raise ValueError("--d6-linear-target-ke must be positive")
        cfg.d6_linear_target_ke = float(args_cli.d6_linear_target_ke)
    if args_cli.d6_linear_limit_mm is not None:
        if args_cli.d6_linear_limit_mm <= 0.0:
            raise ValueError("--d6-linear-limit-mm must be positive")
        cfg.d6_linear_limit_m = float(args_cli.d6_linear_limit_mm) * 1.0e-3
    if args_cli.d6_angular_target_ke is not None:
        if args_cli.d6_angular_target_ke <= 0.0:
            raise ValueError("--d6-angular-target-ke must be positive")
        cfg.d6_angular_target_ke = float(args_cli.d6_angular_target_ke)
    # A diagnostic rollout must not silently reset at the training episode limit
    # before its requested hold/settling window has been measured.
    cfg.episode_length_s = max(
        float(cfg.episode_length_s),
        (int(args_cli.steps) + 1) * float(cfg.sim.dt),
    )
    if args_cli.proxy_relaxation is not None:
        if not 0.0 < args_cli.proxy_relaxation <= 1.0:
            raise ValueError("--proxy-relaxation must be in (0, 1]")
        cfg.sim.physics.solver_cfg.proxies[0].proxy_relaxation = float(
            args_cli.proxy_relaxation
        )
        cfg.proxy_relaxation = float(args_cli.proxy_relaxation)
    if args_cli.root_raw_feedback is not None:
        cfg.sim.physics.solver_cfg.plug_root_unrelaxed_feedback = bool(
            args_cli.root_raw_feedback
        )
    if args_cli.num_substeps is not None:
        if args_cli.num_substeps < 1:
            raise ValueError("--num-substeps must be positive")
        cfg.sim.physics.num_substeps = int(args_cli.num_substeps)
    cfg.hold_after_success = (
        args_cli.visualizer is not None
        if args_cli.hold_after_success is None
        else args_cli.hold_after_success
    )
    if args_cli.teacher_latch_cycle:
        # Keep success non-terminal while allowing phase 2 to issue a real
        # withdrawal command.  This is a smoke-only cfg path, never PPO.
        cfg.hold_after_success = True
        cfg.allow_post_success_smoke_action = True
    if args_cli.device is not None:
        cfg.sim.device = args_cli.device

    with launch_simulation(cfg, args_cli):
        env = gym.make("Newton-RM75-RJ45-Cable-Insert-Direct-v0", cfg=cfg)
        # Do not let an interactive inspection discard its diagnostic data.
        # SIGINT is converted into a cooperative stop so the report below is
        # still serialized; closing Newton Viewer is detected from the
        # SimulationContext visualizer list for the same reason.
        stop_request: dict[str, str | None] = {"reason": None}
        previous_sigint_handler = signal.getsignal(signal.SIGINT)

        def _request_smoke_stop(_signum, _frame) -> None:
            stop_request["reason"] = "keyboard_interrupt"

        signal.signal(signal.SIGINT, _request_smoke_stop)
        try:
            observations, _ = env.reset(seed=42)
            unwrapped = env.unwrapped
            initial_state = unwrapped._last_task_state
            initial_position_error = initial_state.clean_plug_to_target_pose[:, :3].clone()
            initial_rotation_error = initial_state.clean_plug_to_target_pose[:, 3:].clone()
            initial_plug_position, initial_plug_quaternion, _ = unwrapped._plug_pose_and_twist()
            initial_mount_position = unwrapped.robot.data.body_pos_w.torch[
                :, unwrapped._mount_body_id
            ].clone()
            initial_mount_quaternion = unwrapped.robot.data.body_quat_w.torch[
                :, unwrapped._mount_body_id
            ].clone()
            maxima = {
                "joint_speed_rad_s": 0.0,
                "gripper_position_error_rad": 0.0,
                "gripper_speed_rad_s": 0.0,
                "cable_tension_n": 0.0,
                "cable_curvature_rad_m": 0.0,
                "wrist_force_n": 0.0,
                "raw_vbd_force_n": 0.0,
                "raw_feedback_joint_load_nm": 0.0,
                "projected_plus_raw_arm_effort_nm": 0.0,
                "projected_minus_raw_arm_effort_nm": 0.0,
                "projected_worst_arm_effort_utilization": 0.0,
                "latch_angle_abs_rad": 0.0,
            }
            gcoup_samples = 0
            gcoup_min_cosine = 1.0
            gcoup_min_ratio = float("inf")
            gcoup_max_ratio = 0.0
            termination_counts: dict[str, int] = {}
            termination_trace: list[dict[str, object]] = []
            teacher_trace: list[dict[str, object]] = []
            teacher_state_trace: list[dict[str, object]] = []
            first_depth_6mm_state: list[dict[str, object] | None] = [
                None for _ in range(unwrapped.num_envs)
            ]
            load_projection_trace: list[dict[str, object]] = []
            measurement_steps = 0
            completed = 0
            # Scripted insertion is deliberately staged: only after the plug
            # reference is held inside the socket's conservative *world XY*
            # cavity rectangle may the teacher request a -Z axial step.
            # This is a Viewer/sanity policy guard, not PPO task logic.
            xy_cavity_hold = torch.zeros(
                (unwrapped.num_envs, 1), dtype=torch.int64, device=unwrapped.device
            )
            # This counter deliberately starts only after the plug enters the
            # final 3 mm guard.  A long stable approach above the mouth must
            # not satisfy the stricter lip-contact settle requirement.
            near_mouth_xy_hold = torch.zeros_like(xy_cavity_hold)
            # 0: align XY/attitude, 1: advance along -Z, 2: retreat along +Z.
            teacher_contact_phase = torch.zeros(
                (unwrapped.num_envs, 1), dtype=torch.int64, device=unwrapped.device
            )
            retreat_steps_remaining = torch.zeros_like(teacher_contact_phase)
            # Command-side depth is intentionally independent of instantaneous
            # plug depth.  When enabled below, its gap to the measured depth is
            # the compliance-integral signal that lets a scripted teacher keep
            # loading a latch instead of forgetting an unachieved 0.05-mm step.
            commanded_insertion_depth = initial_state.insertion_depth.unsqueeze(-1).clone()
            # Per-environment latch of the point where mount-impedance loading
            # starts.  Before this point the arm uses its normal resolved-rate
            # free-space controller; after it, the joint target is persistent
            # so a latch can create a bounded position error through D6.
            smoke_joint_target_persistent = torch.zeros(
                (unwrapped.num_envs, 1), dtype=torch.bool, device=unwrapped.device
            )
            # 0 approach, 1 dwell for PD rebound, 2 withdrawal/re-engagement,
            # 3 complete.  This state exists only for the deterministic
            # single-environment smoke validation, never PPO.
            latch_cycle_phase = torch.zeros(
                (unwrapped.num_envs, 1), dtype=torch.int64, device=unwrapped.device
            )
            latch_cycle_phase_steps = torch.zeros_like(latch_cycle_phase)
            latch_cycle_trace: list[dict[str, object]] = []
            latch_cycle_contact_angle_min_rad: float | None = None
            latch_cycle_contact_angle_max_rad: float | None = None
            latch_cycle_approach_contact_angle_min_rad: float | None = None
            latch_cycle_contact_steps = 0
            latch_cycle_withdraw_reengagement_steps = 0
            latch_cycle_hold_final_angle_rad: float | None = None
            latch_cycle_max_depth_m = float(initial_state.insertion_depth[0].item())
            latch_cycle_final_depth_m = float(initial_state.insertion_depth[0].item())
            # A latch cycle is not allowed to enter its dwell merely because
            # the plug reaches a nominal CAD depth.  The physical event is:
            # socket--latch load crosses the qualified threshold while the
            # hinge is deflected, then unloads as the shoulder is passed.
            # Keep both counters per environment so the state machine is
            # robust to a single solver-frame contact flicker.
            latch_cycle_contact_deflection_steps = torch.zeros_like(latch_cycle_phase)
            latch_cycle_contact_release_steps = torch.zeros_like(latch_cycle_phase)
            latch_cycle_deflection_seen = torch.zeros_like(
                latch_cycle_phase, dtype=torch.bool
            )
            # Angle-only observations never qualify direct socket--latch
            # contact.  With the explicit diagnostic CLI they may advance a
            # separate pull probe after a sustained deflection-and-rebound
            # sequence, but the overall physical acceptance remains false
            # unless the direct pair telemetry also passes.
            latch_cycle_angle_fallback_seen = torch.zeros_like(
                latch_cycle_phase, dtype=torch.bool
            )
            latch_cycle_angle_deflection_steps = torch.zeros_like(latch_cycle_phase)
            latch_cycle_angle_release_steps = torch.zeros_like(latch_cycle_phase)
            latch_cycle_angle_deflection_seen = torch.zeros_like(
                latch_cycle_phase, dtype=torch.bool
            )
            latch_cycle_angle_release_seen = torch.zeros_like(
                latch_cycle_phase, dtype=torch.bool
            )
            latch_cycle_angle_probe_triggered = torch.zeros_like(
                latch_cycle_phase, dtype=torch.bool
            )
            latch_cycle_release_seen = torch.zeros_like(
                latch_cycle_phase, dtype=torch.bool
            )
            # The official viewer advances a spring *target* gradually, then
            # leaves that target in place while contact arrests the plug.  Keep
            # the same command-side state here; deriving it from measured plug
            # position every frame would erase the very force accumulation we
            # need to bend the one-hinge latch.
            official_pd_approach_origin_w = initial_plug_position.clone()
            official_pd_approach_travel_m = torch.zeros(
                (unwrapped.num_envs, 1), dtype=torch.float32, device=unwrapped.device
            )
            official_pd_approach_initialized = torch.zeros(
                (unwrapped.num_envs, 1), dtype=torch.bool, device=unwrapped.device
            )
            # Captured only after *measured* entry.  Holding this physical
            # point cancels the residual approach spring compression while
            # keeping the plug dynamic, so latch rebound/retention remains a
            # VBD contact-and-joint result rather than a kinematic freeze.
            official_pd_hold_target_w = initial_plug_position.clone()
            official_pd_hold_target_initialized = torch.zeros_like(
                official_pd_approach_initialized
            )
            official_pd_withdraw_origin_w = initial_plug_position.clone()
            official_pd_withdraw_travel_m = torch.zeros_like(official_pd_approach_travel_m)
            official_pd_withdraw_initialized = torch.zeros_like(official_pd_approach_initialized)
            withdrawal_force_target_n = torch.zeros_like(official_pd_approach_travel_m)
            withdrawal_d6_pull_estimate_n = torch.zeros_like(
                official_pd_approach_travel_m
            )
            # Once the requested axial withdrawal distance is reached, keep
            # the dynamic plug at its measured final pose.  Without this
            # fourth capture the generic insertion teacher resumes after
            # phase 2 and can drive a completed latch test far away from the
            # socket, which looks like a withdrawal instability in Viewer.
            official_pd_complete_target_w = initial_plug_position.clone()
            official_pd_complete_target_initialized = torch.zeros_like(
                official_pd_approach_initialized
            )
            requested_visualizers = getattr(args_cli, "visualizer", ())
            if isinstance(requested_visualizers, str):
                requested_visualizers = requested_visualizers.split(",")
            elif requested_visualizers is None:
                requested_visualizers = ()
            newton_viewer_requested = "newton" in {
                str(value).strip().lower() for value in requested_visualizers if str(value).strip()
            }
            newton_viewer_was_active = False
            completed_steps = 0
            early_stop_reason: str | None = None
            latched_snapshot_saved = False

            def _save_latched_snapshot(snapshot_path: Path) -> None:
                snapshot_path.parent.mkdir(parents=True, exist_ok=True)
                newton_state = NewtonManager.get_state_0()
                np.savez_compressed(
                    snapshot_path,
                    schema_version=np.asarray([2], dtype=np.int64),
                    body_q=newton_state.body_q.numpy(),
                    body_qd=newton_state.body_qd.numpy(),
                    joint_q=newton_state.joint_q.numpy(),
                    joint_qd=newton_state.joint_qd.numpy(),
                    robot_joint_position=unwrapped.robot.data.joint_pos.torch
                    .detach()
                    .cpu()
                    .numpy(),
                    robot_joint_velocity=unwrapped.robot.data.joint_vel.torch
                    .detach()
                    .cpu()
                    .numpy(),
                    arm_joint_target=unwrapped._joint_target.detach().cpu().numpy(),
                    actions=unwrapped.actions.detach().cpu().numpy(),
                    previous_actions=unwrapped.previous_actions.detach().cpu().numpy(),
                    ema_actions=unwrapped._ema_actions.detach().cpu().numpy(),
                    insertion_depth_m=np.asarray(
                        [float(unwrapped._last_task_state.insertion_depth[0].item())],
                        dtype=np.float64,
                    ),
                    latch_angle_rad=np.asarray(
                        [float(unwrapped._last_task_state.latch_angle[0, 0].item())],
                        dtype=np.float64,
                    ),
                )

            def _restore_latched_snapshot(snapshot_path: Path) -> None:
                with np.load(snapshot_path, allow_pickle=False) as snapshot:
                    if int(snapshot["schema_version"][0]) != 2:
                        raise ValueError(
                            f"Unsupported latched snapshot schema: {snapshot_path}"
                        )
                    body_q = snapshot["body_q"].copy()
                    body_qd = snapshot["body_qd"].copy()
                    joint_q = snapshot["joint_q"].copy()
                    joint_qd = snapshot["joint_qd"].copy()
                    robot_joint_position = torch.as_tensor(
                        snapshot["robot_joint_position"],
                        dtype=unwrapped.robot.data.joint_pos.torch.dtype,
                        device=unwrapped.device,
                    )
                    robot_joint_velocity = torch.as_tensor(
                        snapshot["robot_joint_velocity"],
                        dtype=unwrapped.robot.data.joint_vel.torch.dtype,
                        device=unwrapped.device,
                    )
                    unwrapped.robot.write_joint_position_to_sim_index(
                        position=robot_joint_position
                    )
                    unwrapped.robot.write_joint_velocity_to_sim_index(
                        velocity=robot_joint_velocity
                    )
                    # Isaac Lab joint-state writes deliberately invalidate FK.
                    # Consume that reset/FK boundary *before* installing the
                    # complete connector snapshot; otherwise the first physics
                    # step recomputes body transforms from the freshly reset
                    # model and overwrites the inserted plug/latch poses.
                    NewtonManager.forward()
                    state_0 = NewtonManager.get_state_0()
                    state_0.body_q.assign(body_q)
                    state_0.body_qd.assign(body_qd)
                    state_0.joint_q.assign(joint_q)
                    state_0.joint_qd.assign(joint_qd)
                    state_0.clear_forces()
                    # The RJ45 manager additionally synchronizes the nested
                    # SolverMuJoCo(update_data_interval=0) qpos/qvel buffers.
                    # Calling only SolverCoupled.reset() leaves those buffers
                    # at the USD reset pose and makes the first step jump.
                    NewtonManager._world_reset_mask.fill_(True)
                    NewtonRj45CoupledManager._reset_solver_internals(
                        NewtonManager._world_reset_mask
                    )
                    NewtonManager._world_reset_mask.zero_()
                    NewtonManager._fk_reset_mask.zero_()
                    NewtonManager.get_state_1().assign(state_0)
                    unwrapped._joint_target.copy_(
                        torch.as_tensor(
                            snapshot["arm_joint_target"],
                            dtype=unwrapped._joint_target.dtype,
                            device=unwrapped.device,
                        )
                    )
                    unwrapped.actions.copy_(
                        torch.as_tensor(
                            snapshot["actions"],
                            dtype=unwrapped.actions.dtype,
                            device=unwrapped.device,
                        )
                    )
                    unwrapped.previous_actions.copy_(
                        torch.as_tensor(
                            snapshot["previous_actions"],
                            dtype=unwrapped.previous_actions.dtype,
                            device=unwrapped.device,
                        )
                    )
                    unwrapped._ema_actions.copy_(
                        torch.as_tensor(
                            snapshot["ema_actions"],
                            dtype=unwrapped._ema_actions.dtype,
                            device=unwrapped.device,
                        )
                    )
                unwrapped.scene.update(dt=0.0)
                unwrapped._last_task_state = unwrapped._build_task_state()

            if args_cli.teacher_cycle_load_latched_snapshot is not None:
                _restore_latched_snapshot(
                    args_cli.teacher_cycle_load_latched_snapshot.resolve()
                )
                initial_state = unwrapped._last_task_state
                initial_plug_position, initial_plug_quaternion, _ = (
                    unwrapped._plug_pose_and_twist()
                )
                initial_mount_position = unwrapped.robot.data.body_pos_w.torch[
                    :, unwrapped._mount_body_id
                ].clone()
                initial_mount_quaternion = unwrapped.robot.data.body_quat_w.torch[
                    :, unwrapped._mount_body_id
                ].clone()
                commanded_insertion_depth = (
                    initial_state.insertion_depth.unsqueeze(-1).clone()
                )
                smoke_joint_target_persistent.fill_(True)
                unwrapped.set_smoke_accumulate_joint_target(True)
                latch_cycle_phase.fill_(2)
                latch_cycle_phase_steps.zero_()
                latch_cycle_deflection_seen.fill_(True)
                latch_cycle_release_seen.fill_(True)
                latch_cycle_max_depth_m = float(
                    initial_state.insertion_depth[0].item()
                )
                latch_cycle_final_depth_m = latch_cycle_max_depth_m
                official_pd_approach_origin_w = initial_plug_position.clone()
                official_pd_hold_target_w = initial_plug_position.clone()
                official_pd_withdraw_origin_w = initial_plug_position.clone()
                official_pd_complete_target_w = initial_plug_position.clone()
                print(
                    "[latch-snapshot] restored "
                    f"{args_cli.teacher_cycle_load_latched_snapshot} "
                    f"depth={1000.0 * latch_cycle_final_depth_m:.3f}mm "
                    f"angle={initial_state.latch_angle[0, 0].item():.5f}rad",
                    flush=True,
                )
            rollout_wall_start_s = time.perf_counter()
            for step_index in range(args_cli.steps):
                if stop_request["reason"] is not None:
                    early_stop_reason = stop_request["reason"]
                    break
                if newton_viewer_requested:
                    newton_visualizers = [
                        visualizer
                        for visualizer in unwrapped.sim.visualizers
                        if type(visualizer).__name__ == "NewtonVisualizer"
                    ]
                    if newton_visualizers:
                        newton_viewer_was_active = True
                        viewer_running = any(
                            visualizer.is_running()
                            and not visualizer.is_closed
                            for visualizer in newton_visualizers
                        )
                        if not viewer_running:
                            early_stop_reason = "newton_viewer_closed"
                            break
                    elif newton_viewer_was_active:
                        # SimulationContext removes a closed visualizer after
                        # render(); retain the prior observation to distinguish
                        # this from a headless run where it was never present.
                        early_stop_reason = "newton_viewer_closed"
                        break
                insertion_axis = -unwrapped._socket_axis_w
                if args_cli.teacher:
                    state = unwrapped._last_task_state
                    plug_position, _, _ = unwrapped._plug_pose_and_twist()
                    # The upright socket's arm-side wall is the limiting lip
                    # for the 1.11x geometry.  Bias only the *lateral* staging
                    # target toward the fixed robot base; depth semantics stay
                    # anchored at the physical socket mouth.
                    robot_base_xy = unwrapped.robot.data.body_pos_w.torch[:, 0, :2]
                    toward_robot_xy = robot_base_xy - unwrapped._socket_mouth_w[:, :2]
                    toward_robot_xy = toward_robot_xy / torch.clamp(
                        torch.linalg.norm(toward_robot_xy, dim=-1, keepdim=True),
                        min=1.0e-9,
                    )
                    cavity_bias_xy = (
                        float(args_cli.teacher_cavity_bias_toward_robot_m) * toward_robot_xy
                    )
                    cavity_target_xy = unwrapped._socket_mouth_w[:, :2] + cavity_bias_xy
                    xy_delta = plug_position[:, :2] - cavity_target_xy
                    # A command-side lateral cap alone cannot prevent a
                    # compliant plug/arm from arriving at the lip with a
                    # residual cross-axis velocity.  In the final 3 mm,
                    # gate axial motion from the *measured* plug projection
                    # using a narrower rectangle and a longer settle window.
                    # Outside that window the teacher may correct XY and
                    # attitude, but it cannot add an insertion command.
                    near_mouth_guard = state.insertion_depth.unsqueeze(-1) >= float(
                        args_cli.teacher_near_mouth_start_depth_m
                    )
                    active_xy_cavity_half_extent_m = torch.where(
                        near_mouth_guard,
                        torch.full_like(
                            state.insertion_depth.unsqueeze(-1),
                            float(args_cli.teacher_near_mouth_xy_half_extent_m),
                        ),
                        torch.full_like(
                            state.insertion_depth.unsqueeze(-1),
                            float(args_cli.teacher_xy_cavity_half_extent_m),
                        ),
                    )
                    xy_projection_in_cavity = torch.all(
                        torch.abs(xy_delta) <= active_xy_cavity_half_extent_m,
                        dim=-1,
                        keepdim=True,
                    )
                    rotation_ready_for_xy = torch.linalg.norm(
                        state.clean_plug_to_target_pose[:, 3:], dim=-1, keepdim=True
                    ) < 0.04
                    measured_wrist_force = torch.linalg.norm(
                        state.wrist_wrench[:, :3], dim=-1, keepdim=True
                    )
                    raw_feedback_for_force_control = unwrapped._raw_proxy_feedback()
                    raw_mount_wrench_for_force_control = raw_feedback_for_force_control[
                        unwrapped._mount_global_body_ids
                    ]
                    gripper_axial_force_for_control_n = -torch.sum(
                        raw_mount_wrench_for_force_control[:, :3] * insertion_axis,
                        dim=-1,
                        keepdim=True,
                    )
                    withdrawal_gripper_pull_feedback_n = torch.clamp(
                        -gripper_axial_force_for_control_n,
                        min=0.0,
                    )
                    below_final_depth_limit = state.insertion_depth.unsqueeze(-1) < (
                        final_insertion_depth_limit_m
                    )
                    xy_cavity_hold = torch.where(
                        xy_projection_in_cavity & rotation_ready_for_xy,
                        xy_cavity_hold + 1,
                        torch.zeros_like(xy_cavity_hold),
                    )
                    near_mouth_xy_hold = torch.where(
                        near_mouth_guard & xy_projection_in_cavity & rotation_ready_for_xy,
                        near_mouth_xy_hold + 1,
                        torch.zeros_like(near_mouth_xy_hold),
                    )
                    active_xy_hold_steps = torch.where(
                        near_mouth_guard,
                        torch.full_like(
                            xy_cavity_hold,
                            int(args_cli.teacher_near_mouth_xy_hold_steps),
                        ),
                        torch.full_like(
                            xy_cavity_hold,
                            int(args_cli.teacher_xy_hold_steps),
                        ),
                    )
                    axial_motion_armed = torch.where(
                        near_mouth_guard,
                        near_mouth_xy_hold >= active_xy_hold_steps,
                        xy_cavity_hold >= active_xy_hold_steps,
                    )
                    if args_cli.teacher_latch_cycle:
                        # The official RJ45 example does not switch state at
                        # an absolute plug depth: its latch is first loaded by
                        # the socket shoulder, deflects, and then unloads once
                        # it passes that shoulder.  Mirror those physical
                        # events here using the direct VBD socket--latch pair,
                        # rather than inferring contact from plug depth or the
                        # root wrench.  The contact buffer reflects the prior
                        # solved step, which is the state used for this step's
                        # control decision.
                        latch_contact_for_phase = unwrapped.socket_latch_contact_summary()
                        latch_contact_count_for_phase = latch_contact_for_phase["count"]
                        latch_contact_normal_for_phase = latch_contact_for_phase["normal_n"]
                        direct_latch_deflection_sample = (
                            (latch_cycle_phase == 0)
                            & (latch_contact_count_for_phase > 0.0)
                            & (
                                latch_contact_normal_for_phase
                                >= float(args_cli.teacher_cycle_contact_deflection_force_n)
                            )
                            & (
                                state.latch_angle
                                <= float(args_cli.teacher_cycle_deflection_angle_rad)
                            )
                        )
                        # Keep a negative-angle-without-contact observation as
                        # a diagnostic only.  It must never advance the
                        # physical latch state machine: cable/D6 motion or a
                        # transient numerical rotation can otherwise fabricate
                        # a latch event and authorize withdrawal with zero
                        # socket--latch contacts.
                        angle_deflection_fallback_sample = (
                            (latch_cycle_phase == 0)
                            & (latch_contact_count_for_phase <= 0.0)
                            & (
                                state.latch_angle
                                <= 0.5 * float(args_cli.teacher_cycle_deflection_angle_rad)
                            )
                        )
                        latch_deflection_sample = direct_latch_deflection_sample
                        latch_cycle_contact_deflection_steps = torch.where(
                            latch_deflection_sample,
                            latch_cycle_contact_deflection_steps + 1,
                            torch.zeros_like(latch_cycle_contact_deflection_steps),
                        )
                        latch_cycle_deflection_seen = latch_cycle_deflection_seen | (
                            latch_cycle_contact_deflection_steps
                            >= int(args_cli.teacher_cycle_contact_deflection_hold_steps)
                        )
                        latch_cycle_angle_fallback_seen = (
                            latch_cycle_angle_fallback_seen | angle_deflection_fallback_sample
                        )
                        angle_sequence_deflection_sample = (
                            (latch_cycle_phase == 0)
                            & (latch_contact_count_for_phase <= 0.0)
                            & (
                                state.latch_angle
                                <= float(args_cli.teacher_cycle_deflection_angle_rad)
                            )
                        )
                        latch_cycle_angle_deflection_steps = torch.where(
                            angle_sequence_deflection_sample,
                            latch_cycle_angle_deflection_steps + 1,
                            torch.zeros_like(latch_cycle_angle_deflection_steps),
                        )
                        latch_cycle_angle_deflection_seen = (
                            latch_cycle_angle_deflection_seen
                            | (
                                latch_cycle_angle_deflection_steps
                                >= int(args_cli.teacher_cycle_contact_deflection_hold_steps)
                            )
                        )
                        angle_sequence_release_sample = (
                            (latch_cycle_phase == 0)
                            & latch_cycle_angle_deflection_seen
                            & (
                                state.latch_angle
                                >= 0.5 * float(args_cli.teacher_cycle_deflection_angle_rad)
                            )
                        )
                        latch_cycle_angle_release_steps = torch.where(
                            angle_sequence_release_sample,
                            latch_cycle_angle_release_steps + 1,
                            torch.zeros_like(latch_cycle_angle_release_steps),
                        )
                        latch_cycle_angle_release_seen = (
                            latch_cycle_angle_release_seen
                            | (
                                latch_cycle_angle_release_steps
                                >= int(args_cli.teacher_cycle_contact_release_hold_steps)
                            )
                        )
                        latch_release_sample = (
                            (latch_cycle_phase == 0)
                            & latch_cycle_deflection_seen
                            & (
                                (latch_contact_count_for_phase <= 0.0)
                                | (
                                    latch_contact_normal_for_phase
                                    <= float(args_cli.teacher_cycle_contact_release_force_n)
                                )
                            )
                        )
                        latch_cycle_contact_release_steps = torch.where(
                            latch_release_sample,
                            latch_cycle_contact_release_steps + 1,
                            torch.zeros_like(latch_cycle_contact_release_steps),
                        )
                        latch_cycle_release_seen = latch_cycle_release_seen | (
                            latch_cycle_contact_release_steps
                            >= int(args_cli.teacher_cycle_contact_release_hold_steps)
                        )
                        # The default state transition requires the physical
                        # contact -> deflection -> release sequence.  The
                        # explicit diagnostic mode may separately trigger a
                        # withdrawal attempt from a sustained angle sequence;
                        # that trigger is recorded and never changes the
                        # direct-contact or overall acceptance criteria.
                        direct_reached_entry = (
                            (latch_cycle_phase == 0)
                            & latch_cycle_deflection_seen
                            & latch_cycle_release_seen
                            & (
                                state.insertion_depth.unsqueeze(-1)
                                >= float(args_cli.teacher_cycle_retention_min_depth_m)
                            )
                        )
                        angle_probe_reached_entry = (
                            bool(args_cli.teacher_cycle_angle_sequence_withdraw_probe)
                            & (latch_cycle_phase == 0)
                            & latch_cycle_angle_deflection_seen
                            & latch_cycle_angle_release_seen
                            & (
                                state.insertion_depth.unsqueeze(-1)
                                >= float(args_cli.teacher_cycle_retention_min_depth_m)
                            )
                        )
                        latch_cycle_angle_probe_triggered = (
                            latch_cycle_angle_probe_triggered | angle_probe_reached_entry
                        )
                        reached_entry = direct_reached_entry | angle_probe_reached_entry
                        capture_hold_target = reached_entry & bool(
                            args_cli.teacher_cycle_hold_freeze_pd_target
                        )
                        capture_hold_envs = capture_hold_target.squeeze(-1)
                        if torch.any(capture_hold_envs):
                            # Freeze the RM75 impedance target at the measured
                            # configuration too.  A zero Cartesian action is
                            # insufficient because the persistent joint
                            # target and action EMA still contain the entry
                            # load; retaining them pushes the plug through the
                            # socket during the rebound dwell.
                            unwrapped._joint_target[capture_hold_envs] = (
                                unwrapped.robot.data.joint_pos.torch[capture_hold_envs][
                                    :, unwrapped._arm_joint_ids
                                ]
                            )
                            unwrapped.actions[capture_hold_envs] = 0.0
                            unwrapped.previous_actions[capture_hold_envs] = 0.0
                            unwrapped._ema_actions[capture_hold_envs] = 0.0
                        official_pd_hold_target_w = torch.where(
                            capture_hold_target.expand_as(plug_position),
                            plug_position,
                            official_pd_hold_target_w,
                        )
                        official_pd_hold_target_initialized = (
                            official_pd_hold_target_initialized | capture_hold_target
                        )
                        latch_cycle_phase = torch.where(
                            reached_entry,
                            torch.ones_like(latch_cycle_phase),
                            latch_cycle_phase,
                        )
                        latch_cycle_phase_steps = torch.where(
                            reached_entry,
                            torch.zeros_like(latch_cycle_phase_steps),
                            latch_cycle_phase_steps,
                        )
                        hold_complete = (
                            (latch_cycle_phase == 1)
                            & (latch_cycle_phase_steps >= int(args_cli.teacher_cycle_hold_steps))
                        )
                        latch_cycle_phase = torch.where(
                            hold_complete,
                            torch.full_like(latch_cycle_phase, 2),
                            latch_cycle_phase,
                        )
                        latch_cycle_phase_steps = torch.where(
                            hold_complete,
                            torch.zeros_like(latch_cycle_phase_steps),
                            latch_cycle_phase_steps,
                        )
                        withdrawal_complete = (
                            (latch_cycle_phase == 2)
                            & (latch_cycle_phase_steps >= int(args_cli.teacher_cycle_withdraw_steps))
                        )
                        official_pd_complete_target_w = torch.where(
                            withdrawal_complete.expand_as(plug_position),
                            plug_position,
                            official_pd_complete_target_w,
                        )
                        official_pd_complete_target_initialized = (
                            official_pd_complete_target_initialized | withdrawal_complete
                        )
                        latch_cycle_phase = torch.where(
                            withdrawal_complete,
                            torch.full_like(latch_cycle_phase, 3),
                            latch_cycle_phase,
                        )
                        latch_cycle_phase_steps = torch.where(
                            withdrawal_complete,
                            torch.zeros_like(latch_cycle_phase_steps),
                            latch_cycle_phase_steps,
                        )
                    cycle_approach = (
                        torch.ones_like(latch_cycle_phase, dtype=torch.bool)
                        if not args_cli.teacher_latch_cycle
                        else latch_cycle_phase == 0
                    )
                    cycle_withdrawal = (
                        latch_cycle_phase == 2
                        if args_cli.teacher_latch_cycle
                        else torch.zeros_like(latch_cycle_phase, dtype=torch.bool)
                    )
                    cycle_hold = (
                        latch_cycle_phase == 1
                        if args_cli.teacher_latch_cycle
                        else torch.zeros_like(latch_cycle_phase, dtype=torch.bool)
                    )
                    cycle_complete = (
                        latch_cycle_phase == 3
                        if args_cli.teacher_latch_cycle
                        else torch.zeros_like(latch_cycle_phase, dtype=torch.bool)
                    )
                    if (
                        args_cli.teacher_cycle_save_latched_snapshot is not None
                        and not latched_snapshot_saved
                        and bool(torch.any(cycle_withdrawal).item())
                        and int(latch_cycle_phase_steps[0, 0].item()) == 0
                    ):
                        _save_latched_snapshot(
                            args_cli.teacher_cycle_save_latched_snapshot.resolve()
                        )
                        latched_snapshot_saved = True
                        print(
                            "[latch-snapshot] saved "
                            f"{args_cli.teacher_cycle_save_latched_snapshot}",
                            flush=True,
                        )
                        if args_cli.teacher_cycle_stop_after_snapshot:
                            stop_request["reason"] = "latched_snapshot_saved"
                    if (
                        args_cli.teacher_latch_cycle
                        and args_cli.teacher_cycle_withdraw_force_ramp_max_n is not None
                    ):
                        ramp_steps = int(
                            args_cli.teacher_cycle_withdraw_force_ramp_steps
                            or args_cli.teacher_cycle_withdraw_steps
                        )
                        if args_cli.teacher_cycle_withdraw_force_step_n is not None:
                            force_level = torch.div(
                                latch_cycle_phase_steps,
                                int(
                                    args_cli.teacher_cycle_withdraw_force_step_hold_steps
                                ),
                                rounding_mode="floor",
                            ).float()
                            force_target = torch.clamp(
                                float(
                                    args_cli.teacher_cycle_withdraw_force_ramp_start_n
                                )
                                + float(
                                    args_cli.teacher_cycle_withdraw_force_step_n
                                )
                                * force_level,
                                max=float(
                                    args_cli.teacher_cycle_withdraw_force_ramp_max_n
                                ),
                            )
                        else:
                            ramp_fraction = torch.clamp(
                                latch_cycle_phase_steps.float() / float(ramp_steps),
                                min=0.0,
                                max=1.0,
                            )
                            force_target = float(
                                args_cli.teacher_cycle_withdraw_force_ramp_start_n
                            ) + (
                                float(
                                    args_cli.teacher_cycle_withdraw_force_ramp_max_n
                                )
                                - float(
                                    args_cli.teacher_cycle_withdraw_force_ramp_start_n
                                )
                            ) * ramp_fraction
                        withdrawal_force_target_n = torch.where(
                            cycle_withdrawal,
                            force_target,
                            withdrawal_force_target_n,
                        )
                        mount_position_for_force = (
                            unwrapped.robot.data.body_pos_w.torch[
                                :, unwrapped._mount_body_id
                            ]
                        )
                        initial_axis_separation = torch.sum(
                            (initial_plug_position - initial_mount_position)
                            * insertion_axis,
                            dim=-1,
                            keepdim=True,
                        )
                        current_axis_separation = torch.sum(
                            (plug_position - mount_position_for_force) * insertion_axis,
                            dim=-1,
                            keepdim=True,
                        )
                        withdrawal_d6_pull_estimate_n = torch.clamp(
                            float(cfg.d6_linear_target_ke)
                            * (current_axis_separation - initial_axis_separation),
                            min=0.0,
                        )
                    # This is the official example's missing ingredient in
                    # the arm task: a slowly advanced target keeps acting
                    # through VBD when the latch shoulder arrests the plug.
                    # The target is retained during the dwell, exactly as the
                    # official scripted gizmo does; the passive 0.15 / 0.03
                    # hinge is then free to rebound after it passes the lip.
                    # The strict lip guard may de-arm for one or two frames
                    # when a compliant D6 plug is perturbed by contact.  It
                    # must gate *starting* the official PD drive, but cannot
                    # gate every subsequent PD frame: the official gizmo
                    # retains its spring target through that perturbation and
                    # is precisely what prevents a partially inserted plug
                    # from losing its load and springing back out.  Once
                    # started, retain the PD until its depth boundary, a
                    # state-phase transition, or an explicit retreat.
                    pd_approach_start = (
                        cycle_approach
                        & axial_motion_armed
                        & below_final_depth_limit
                        & (
                            state.insertion_depth.unsqueeze(-1)
                            >= float(args_cli.teacher_cycle_pd_enable_depth_m)
                        )
                    )
                    approach_begin = pd_approach_start & ~official_pd_approach_initialized
                    official_pd_approach_origin_w = torch.where(
                        approach_begin.expand_as(plug_position),
                        plug_position,
                        official_pd_approach_origin_w,
                    )
                    official_pd_approach_initialized = (
                        official_pd_approach_initialized | approach_begin | cycle_hold
                    )
                    pd_approach_active = (
                        cycle_approach
                        & below_final_depth_limit
                        & official_pd_approach_initialized
                        & (teacher_contact_phase != 2)
                    )
                    official_pd_approach_goal_w = (
                        unwrapped._socket_mouth_w
                        + effective_cycle_pd_target_depth_m * insertion_axis
                    )
                    approach_goal_travel_m = torch.clamp(
                        torch.sum(
                            (official_pd_approach_goal_w - official_pd_approach_origin_w)
                            * insertion_axis,
                            dim=-1,
                            keepdim=True,
                        ),
                        min=0.0,
                    )
                    official_pd_approach_travel_m = torch.where(
                        pd_approach_active,
                        torch.minimum(
                            official_pd_approach_travel_m
                            + float(args_cli.teacher_cycle_pd_target_step_m),
                            approach_goal_travel_m,
                        ),
                        official_pd_approach_travel_m,
                    )
                    official_pd_approach_target_w = (
                        official_pd_approach_origin_w
                        + official_pd_approach_travel_m * insertion_axis
                    )
                    # Do not add an angle-driven second controller here.  In
                    # the RM75 topology the arm/mount D6 is the sole driver;
                    # in the upstream parity topology the persistent gizmo
                    # target is deliberately left untouched.  In either case
                    # the latch angle is an observation of contact physics,
                    # never a kinematic target.
                    withdraw_begin = cycle_withdrawal & ~official_pd_withdraw_initialized
                    official_pd_withdraw_origin_w = torch.where(
                        withdraw_begin.expand_as(plug_position),
                        plug_position,
                        official_pd_withdraw_origin_w,
                    )
                    official_pd_withdraw_initialized = (
                        official_pd_withdraw_initialized | cycle_withdrawal
                    )
                    official_pd_withdraw_travel_m = torch.where(
                        cycle_withdrawal,
                        torch.minimum(
                            official_pd_withdraw_travel_m
                            + float(args_cli.teacher_cycle_pd_target_step_m),
                            torch.full_like(
                                official_pd_withdraw_travel_m,
                                float(args_cli.teacher_cycle_withdraw_clearance_m),
                            ),
                        ),
                        official_pd_withdraw_travel_m,
                    )
                    official_pd_withdraw_target_w = (
                        official_pd_withdraw_origin_w
                        - official_pd_withdraw_travel_m * insertion_axis
                    )
                    official_pd_active = (
                        (
                            pd_approach_active
                            | cycle_hold
                            | cycle_withdrawal
                            | (cycle_complete & official_pd_complete_target_initialized)
                        )
                        if (
                            args_cli.teacher_latch_cycle
                            and args_cli.teacher_cycle_official_pd_drive
                        )
                        else torch.zeros_like(cycle_approach)
                    )
                    official_pd_target_w = torch.where(
                        cycle_withdrawal.expand_as(official_pd_approach_target_w),
                        official_pd_withdraw_target_w,
                        torch.where(
                            (
                                cycle_complete & official_pd_complete_target_initialized
                            ).expand_as(official_pd_approach_target_w),
                            official_pd_complete_target_w,
                            torch.where(
                                (
                                    cycle_hold
                                    & official_pd_hold_target_initialized
                                    & bool(args_cli.teacher_cycle_hold_freeze_pd_target)
                                ).expand_as(official_pd_approach_target_w),
                                official_pd_hold_target_w,
                                official_pd_approach_target_w,
                            ),
                        ),
                    )
                    # A force event is handled as a state transition, never as
                    # an additional downwards command.  The plug first retreats
                    # to unload the lip, then must satisfy the full XY/attitude
                    # gate again before another axial attempt.
                    force_retreat = measured_wrist_force >= float(args_cli.teacher_force_retreat_n)
                    geometry_retreat = torch.zeros_like(force_retreat)
                    if args_cli.teacher_geometric_retreat_depth_m is not None:
                        geometry_retreat = (
                            state.insertion_depth.unsqueeze(-1)
                            >= float(args_cli.teacher_geometric_retreat_depth_m)
                        ) & ~(xy_projection_in_cavity & rotation_ready_for_xy)
                    retreat_trigger = force_retreat | geometry_retreat
                    teacher_contact_phase = torch.where(
                        retreat_trigger,
                        torch.full_like(teacher_contact_phase, 2),
                        teacher_contact_phase,
                    )
                    retreat_steps_remaining = torch.where(
                        retreat_trigger,
                        torch.full_like(
                            retreat_steps_remaining,
                            int(args_cli.teacher_force_retreat_steps),
                        ),
                        retreat_steps_remaining,
                    )
                    in_retreat = teacher_contact_phase == 2
                    retreat_steps_remaining = torch.where(
                        in_retreat,
                        torch.clamp(retreat_steps_remaining - 1, min=0),
                        retreat_steps_remaining,
                    )
                    retreat_complete = (
                        in_retreat
                        & (retreat_steps_remaining == 0)
                        & (measured_wrist_force < float(args_cli.teacher_force_soft_n))
                    )
                    teacher_contact_phase = torch.where(
                        retreat_complete,
                        torch.zeros_like(teacher_contact_phase),
                        teacher_contact_phase,
                    )
                    xy_cavity_hold = torch.where(
                        in_retreat,
                        torch.zeros_like(xy_cavity_hold),
                        xy_cavity_hold,
                    )
                    near_mouth_xy_hold = torch.where(
                        in_retreat,
                        torch.zeros_like(near_mouth_xy_hold),
                        near_mouth_xy_hold,
                    )
                    teacher_contact_phase = torch.where(
                        (teacher_contact_phase != 2) & ~axial_motion_armed,
                        torch.zeros_like(teacher_contact_phase),
                        teacher_contact_phase,
                    )
                    advance_ready = axial_motion_armed & (teacher_contact_phase != 2)
                    teacher_contact_phase = torch.where(
                        advance_ready,
                        torch.ones_like(teacher_contact_phase),
                        teacher_contact_phase,
                    )
                    # Do not integrate a position target during free-space
                    # travel: that would wind up the several-mm preinsert
                    # error before the arm has settled.  Arm-side impedance
                    # begins only after the mouth guard is armed and the plug
                    # has actually reached the final 1-mm approach zone.
                    persistent_target_start = (
                        arm_impedance_latch_cycle
                        & cycle_approach
                        & axial_motion_armed
                        & (teacher_contact_phase == 1)
                        & (
                            state.insertion_depth.unsqueeze(-1)
                            >= persistent_target_approach_depth_m
                        )
                    )
                    persistent_target_begin = (
                        persistent_target_start & ~smoke_joint_target_persistent
                    )
                    commanded_insertion_depth = torch.where(
                        persistent_target_begin,
                        state.insertion_depth.unsqueeze(-1),
                        commanded_insertion_depth,
                    )
                    smoke_joint_target_persistent = (
                        smoke_joint_target_persistent | persistent_target_start
                    )
                    # The smoke task is intentionally single-environment.
                    # Keep the runtime toggle scalar until a vectorized
                    # Cartesian-target controller is introduced for PPO.
                    unwrapped.set_smoke_accumulate_joint_target(
                        bool(torch.all(smoke_joint_target_persistent).item())
                    )
                    # Use fast free-space alignment only while the plug is
                    # well above the mouth.  The final millimetre and the
                    # entire inserted region retain the conservative limits.
                    distance_above_mouth = -state.insertion_depth.unsqueeze(-1)
                    far_alignment = distance_above_mouth > 0.005
                    mid_alignment = (distance_above_mouth > 0.001) & ~far_alignment
                    active_lateral_step_m = torch.where(
                        far_alignment,
                        torch.full_like(distance_above_mouth, args_cli.teacher_far_xy_step_m),
                        torch.where(
                            mid_alignment,
                            torch.full_like(distance_above_mouth, args_cli.teacher_mid_xy_step_m),
                            torch.full_like(
                                distance_above_mouth,
                                args_cli.teacher_max_lateral_step_m,
                            ),
                        ),
                    )
                    active_rotation_step_rad = torch.where(
                        far_alignment,
                        torch.full_like(
                            distance_above_mouth, args_cli.teacher_far_rotation_step_rad
                        ),
                        torch.where(
                            mid_alignment,
                            torch.full_like(
                                distance_above_mouth, args_cli.teacher_mid_rotation_step_rad
                            ),
                            torch.full_like(
                                distance_above_mouth,
                                args_cli.teacher_max_rotation_step_rad,
                            ),
                        ),
                    )
                    # Once the plug is within 3 mm of the mouth, never let a
                    # large XY or attitude correction excite the wrist while
                    # an edge can be contacted.  This is intentionally based
                    # on physical depth, not the teacher target, so it also
                    # protects a stalled compliant D6 mount.
                    active_lateral_step_m = torch.where(
                        near_mouth_guard,
                        torch.full_like(
                            active_lateral_step_m,
                            float(args_cli.teacher_near_mouth_lateral_step_m),
                        ),
                        active_lateral_step_m,
                    )
                    active_rotation_step_rad = torch.where(
                        near_mouth_guard,
                        torch.full_like(
                            active_rotation_step_rad,
                            float(args_cli.teacher_near_mouth_rotation_step_rad),
                        ),
                        active_rotation_step_rad,
                    )
                    # Optional compliant-contact integral for the scripted
                    # teacher.  The physical plug may stop at a latch while
                    # the command keeps advancing toward the same bounded
                    # socket-relative target; D6 deflection then represents
                    # the accumulated load.  A hard force retreat immediately
                    # discards that stored compression before it re-arms.
                    target_position_w = unwrapped._target_position_w()
                    target_insertion_depth = torch.sum(
                        (target_position_w - unwrapped._socket_mouth_w) * insertion_axis,
                        dim=-1,
                        keepdim=True,
                    )
                    contact_step_m = torch.full_like(
                        state.insertion_depth.unsqueeze(-1),
                        float(args_cli.teacher_max_insertion_step_m),
                    )
                    if args_cli.teacher_contact_approach_depth_m is not None:
                        contact_step_m = torch.where(
                            state.insertion_depth.unsqueeze(-1)
                            >= float(args_cli.teacher_contact_approach_depth_m),
                            torch.full_like(
                                contact_step_m,
                                float(args_cli.teacher_contact_max_insertion_step_m),
                            ),
                            contact_step_m,
                        )
                    effective_force_soft_n = (
                        float(args_cli.teacher_cycle_max_force_n)
                        if args_cli.teacher_latch_cycle
                        else float(args_cli.teacher_force_soft_n)
                    )
                    if use_accumulated_arm_command:
                        commanded_insertion_depth = torch.where(
                            retreat_trigger,
                            torch.minimum(
                                commanded_insertion_depth,
                                state.insertion_depth.unsqueeze(-1),
                            ),
                            commanded_insertion_depth,
                        )
                        accumulate_mask = (
                            smoke_joint_target_persistent
                            & (teacher_contact_phase == 1)
                            & (measured_wrist_force < effective_force_soft_n)
                            & cycle_approach
                        )
                        commanded_insertion_depth = torch.where(
                            accumulate_mask,
                            torch.minimum(
                                commanded_insertion_depth + contact_step_m,
                                target_insertion_depth,
                            ),
                            commanded_insertion_depth,
                        )
                    if args_cli.trace_teacher:
                        normalized_axis = insertion_axis / torch.clamp(
                            torch.linalg.norm(insertion_axis, dim=-1, keepdim=True), min=1.0e-9
                        )
                        clean_position_error = state.clean_plug_to_target_pose[:, :3]
                        axial_error = torch.sum(clean_position_error * normalized_axis, dim=-1, keepdim=True)
                        lateral_error = clean_position_error - axial_error * normalized_axis
                        lateral_ready = torch.linalg.norm(lateral_error, dim=-1, keepdim=True) < 0.0015
                        rotation_ready = torch.linalg.norm(
                            state.clean_plug_to_target_pose[:, 3:], dim=-1, keepdim=True
                        ) < 0.04
                        requested_axial_step = torch.clamp(
                            axial_error,
                            -float(args_cli.teacher_max_insertion_step_m),
                            float(args_cli.teacher_max_insertion_step_m),
                        )
                        gated_axial_step = torch.where(
                            (lateral_ready & rotation_ready) | (axial_error < 0.0),
                            requested_axial_step,
                            torch.zeros_like(requested_axial_step),
                        )
                        target_position = unwrapped._target_position_w()
                        trace = {
                            "step": step_index,
                            "axial_error_m": float(axial_error[0, 0].item()),
                            "gated_axial_step_m": float(gated_axial_step[0, 0].item()),
                            "plug_z_m": float(plug_position[0, 2].item()),
                            "target_z_m": float(target_position[0, 2].item()),
                            "insertion_axis_w": insertion_axis[0].detach().cpu().tolist(),
                            "lateral_ready": bool(lateral_ready[0, 0].item()),
                            "rotation_ready": bool(rotation_ready[0, 0].item()),
                            "xy_projection_in_cavity": bool(
                                xy_projection_in_cavity[0, 0].item()
                            ),
                            "plug_xy_m": plug_position[0, :2].detach().cpu().tolist(),
                            "cavity_target_xy_m": cavity_target_xy[0].detach().cpu().tolist(),
                            "plug_minus_cavity_xy_m": xy_delta[0].detach().cpu().tolist(),
                            "plug_minus_cavity_xy_max_abs_m": float(
                                torch.max(torch.abs(xy_delta[0])).item()
                            ),
                            "cavity_bias_toward_robot_xy_m": cavity_bias_xy[0]
                            .detach()
                            .cpu()
                            .tolist(),
                            "xy_cavity_hold_steps": int(xy_cavity_hold[0, 0].item()),
                            "near_mouth_xy_hold_steps": int(
                                near_mouth_xy_hold[0, 0].item()
                            ),
                            "required_xy_hold_steps": int(
                                active_xy_hold_steps[0, 0].item()
                            ),
                            "near_mouth_guard": bool(near_mouth_guard[0, 0].item()),
                            "active_xy_cavity_half_extent_m": float(
                                active_xy_cavity_half_extent_m[0, 0].item()
                            ),
                            "axial_motion_armed": bool(axial_motion_armed[0, 0].item()),
                            "teacher_contact_phase": int(teacher_contact_phase[0, 0].item()),
                            "latch_cycle_phase": (
                                ("approach", "hold", "withdraw", "complete")[
                                    int(latch_cycle_phase[0, 0].item())
                                ]
                                if args_cli.teacher_latch_cycle
                                else None
                            ),
                            "official_pd_active": bool(official_pd_active[0, 0].item()),
                            "official_pd_target_w_m": official_pd_target_w[0]
                            .detach()
                            .cpu()
                            .tolist(),
                            "official_pd_approach_target_travel_m": float(
                                official_pd_approach_travel_m[0, 0].item()
                            ),
                            "official_pd_withdraw_target_travel_m": float(
                                official_pd_withdraw_travel_m[0, 0].item()
                            ),
                            "measured_wrist_force_n": float(measured_wrist_force[0, 0].item()),
                            "geometry_retreat_trigger": bool(geometry_retreat[0, 0].item()),
                            "alignment_zone": (
                                "far"
                                if bool(far_alignment[0, 0].item())
                                else "mid"
                                if bool(mid_alignment[0, 0].item())
                                else "near"
                            ),
                            "active_lateral_step_m": float(
                                active_lateral_step_m[0, 0].item()
                            ),
                            "active_rotation_step_rad": float(
                                active_rotation_step_rad[0, 0].item()
                            ),
                            "commanded_insertion_depth_m": float(
                                commanded_insertion_depth[0, 0].item()
                            ),
                            "command_minus_actual_depth_m": float(
                                (
                                    commanded_insertion_depth[0, 0]
                                    - state.insertion_depth[0]
                                ).item()
                            ),
                            "hold_phase": bool(
                                args_cli.teacher_approach_steps is not None
                                and step_index >= args_cli.teacher_approach_steps
                            ),
                        }
                        teacher_trace.append(trace)
                        print(json.dumps({"teacher_trace": trace}, sort_keys=True), flush=True)
                    in_hold_phase = (
                        args_cli.teacher_approach_steps is not None
                        and step_index >= args_cli.teacher_approach_steps
                    ) | (
                        args_cli.teacher_latch_cycle
                        and bool(torch.any((latch_cycle_phase == 1) | (latch_cycle_phase == 3)).item())
                    )
                    if in_hold_phase:
                        action = torch.zeros((unwrapped.num_envs, 6), device=unwrapped.device)
                    else:
                        teacher_position_error = state.clean_plug_to_target_pose[:, :3]
                        # ``clean_plug_to_target_pose`` is target-minus-plug
                        # in world coordinates.  Add the same arm-side cavity
                        # offset used by the rectangular gate so alignment and
                        # axial arming cannot disagree about the intended XY.
                        teacher_position_error = teacher_position_error.clone()
                        teacher_position_error[:, :2] += cavity_bias_xy
                        if args_cli.teacher_latch_cycle:
                            # Withdrawal is a distinct target, not a negated
                            # insertion action.  This preserves the exact
                            # socket-frame axis while asking the latch to
                            # re-engage mechanically.
                            withdrawal_target_w = (
                                unwrapped._socket_mouth_w
                                - float(args_cli.teacher_cycle_withdraw_clearance_m)
                                * insertion_axis
                            )
                            withdrawal_error = withdrawal_target_w - plug_position
                            if args_cli.teacher_latch_cycle:
                                teacher_position_error = torch.where(
                                    cycle_withdrawal.expand_as(teacher_position_error),
                                    withdrawal_error,
                                    teacher_position_error,
                                )
                        if use_accumulated_arm_command:
                            clean_axial_error = torch.sum(
                                teacher_position_error * insertion_axis,
                                dim=-1,
                                keepdim=True,
                            )
                            clean_lateral_error = (
                                teacher_position_error - clean_axial_error * insertion_axis
                            )
                            commanded_target_w = (
                                unwrapped._socket_mouth_w
                                + commanded_insertion_depth * insertion_axis
                            )
                            commanded_axial_error = torch.sum(
                                (commanded_target_w - plug_position) * insertion_axis,
                                dim=-1,
                                keepdim=True,
                            )
                            accumulated_teacher_position_error = (
                                clean_lateral_error + commanded_axial_error * insertion_axis
                            )
                            # Keep the free-space resolved-rate target until
                            # the mouth guard has armed persistent mount
                            # impedance.  Replacing it earlier is exactly the
                            # initial target wind-up that causes a launch.
                            teacher_position_error = torch.where(
                                smoke_joint_target_persistent.expand_as(
                                    teacher_position_error
                                ),
                                accumulated_teacher_position_error,
                                teacher_position_error,
                            )
                            teacher_position_error = torch.where(
                                cycle_withdrawal.expand_as(teacher_position_error),
                                withdrawal_error,
                                teacher_position_error,
                            )
                        action = privileged_teacher_action(
                            clean_position_error=teacher_position_error,
                            clean_rotation_error=state.clean_plug_to_target_pose[:, 3:],
                            insertion_axis=insertion_axis,
                            position_action_scale_m=float(cfg.action_position_scale_m),
                            rotation_action_scale_rad=float(cfg.action_rotation_scale_rad),
                            max_insertion_step_m=float(args_cli.teacher_max_insertion_step_m),
                        )
                        # The free-space limits are depth scheduled: 1.5 mm / 5 mrad
                        # beyond 5 mm, 0.5 mm / 2 mrad from 5 mm to 1 mm, then the
                        # existing 0.3 mm / 1 mrad lip-safe values.  This is
                        # smoke/Viewer-only and does not alter PPO controls.
                        normalized_axis = insertion_axis / torch.clamp(
                            torch.linalg.norm(insertion_axis, dim=-1, keepdim=True), min=1.0e-9
                        )
                        position_delta = action[:, :3] * float(cfg.action_position_scale_m)
                        current_axial_step = torch.sum(
                            position_delta * normalized_axis, dim=-1, keepdim=True
                        )
                        lateral_delta = position_delta - current_axial_step * normalized_axis
                        lateral_norm = torch.linalg.norm(lateral_delta, dim=-1, keepdim=True)
                        lateral_scale = torch.clamp(
                            active_lateral_step_m / torch.clamp(lateral_norm, min=1.0e-9),
                            max=1.0,
                        )
                        position_delta = lateral_scale * lateral_delta + current_axial_step * normalized_axis
                        rotation_delta = action[:, 3:] * float(cfg.action_rotation_scale_rad)
                        rotation_norm = torch.linalg.norm(rotation_delta, dim=-1, keepdim=True)
                        rotation_scale = torch.clamp(
                            active_rotation_step_rad
                            / torch.clamp(rotation_norm, min=1.0e-9),
                            max=1.0,
                        )
                        action[:, 3:] = rotation_scale * rotation_delta / float(
                            cfg.action_rotation_scale_rad
                        )
                        # Retention validation must pull *only* along the
                        # socket outward axis.  Allowing the generic teacher
                        # to re-centre XY or attitude while the latch is
                        # engaged creates a transverse lever and can make a
                        # physical retention test look like a withdrawal
                        # oscillation.  The 3 mm target is intentionally
                        # reached slowly; any resistance is then attributable
                        # to the latch/socket rather than a lateral scrape.
                        withdrawal_axial_step = torch.clamp(
                            current_axial_step,
                            min=-float(args_cli.teacher_cycle_withdraw_max_step_m),
                            max=float(args_cli.teacher_cycle_withdraw_max_step_m),
                        )
                        if (
                            args_cli.teacher_cycle_withdraw_force_ramp_max_n
                            is not None
                        ):
                            withdrawal_force_error_n = (
                                withdrawal_force_target_n
                                - withdrawal_gripper_pull_feedback_n
                            )
                            force_control_axial_step = (
                                -float(args_cli.teacher_cycle_withdraw_force_gain)
                                * withdrawal_force_error_n
                                / float(cfg.d6_linear_target_ke)
                            )
                            withdrawal_axial_step = torch.clamp(
                                force_control_axial_step,
                                min=-float(
                                    args_cli.teacher_cycle_withdraw_max_step_m
                                ),
                                max=float(
                                    args_cli.teacher_cycle_withdraw_max_step_m
                                ),
                            )
                        position_delta = torch.where(
                            cycle_withdrawal.expand_as(position_delta),
                            withdrawal_axial_step * normalized_axis,
                            position_delta,
                        )
                        current_axial_step = torch.where(
                            cycle_withdrawal,
                            withdrawal_axial_step,
                            current_axial_step,
                        )
                        action[:, 3:] = torch.where(
                            cycle_withdrawal.expand_as(action[:, 3:]),
                            torch.zeros_like(action[:, 3:]),
                            action[:, 3:],
                        )
                        if args_cli.teacher_contact_approach_depth_m is not None:
                            contact_approach = state.insertion_depth.unsqueeze(-1) >= float(
                                args_cli.teacher_contact_approach_depth_m
                            )
                            contact_approach = contact_approach & ~cycle_withdrawal
                            slowed_axial_step = torch.clamp(
                                current_axial_step,
                                -float(args_cli.teacher_contact_max_insertion_step_m),
                                float(args_cli.teacher_contact_max_insertion_step_m),
                            )
                            position_delta = position_delta + (
                                torch.where(
                                    contact_approach, slowed_axial_step, current_axial_step
                                )
                                - current_axial_step
                            ) * normalized_axis
                            current_axial_step = torch.where(
                                contact_approach, slowed_axial_step, current_axial_step
                            )
                        # The generic teacher's radial gate is necessary but
                        # insufficient for an upright rectangular RJ45 cavity:
                        # a point can pass a circular gate while a plug corner
                        # is still outside the mouth.  Suppress all axial
                        # progress until a world-XY rectangular projection has
                        # remained in its safe region for the requested hold.
                        axial_advance = torch.where(
                            (teacher_contact_phase == 1)
                            & (measured_wrist_force < effective_force_soft_n)
                            & cycle_approach
                            & below_final_depth_limit,
                            current_axial_step,
                            torch.zeros_like(current_axial_step),
                        )
                        axial_advance = torch.where(
                            cycle_withdrawal,
                            current_axial_step,
                            axial_advance,
                        )
                        gated_xy_axial_step = torch.where(
                            (teacher_contact_phase == 2) & ~cycle_withdrawal,
                            torch.full_like(
                                current_axial_step,
                                -float(args_cli.teacher_force_retreat_step_m),
                            ),
                            axial_advance,
                        )
                        position_delta = position_delta + (
                            gated_xy_axial_step - current_axial_step
                        ) * normalized_axis
                        current_axial_step = gated_xy_axial_step
                        if (
                            args_cli.teacher_contact_retreat_force_n is not None
                            and not args_cli.teacher_latch_cycle
                        ):
                            clean_position_error = state.clean_plug_to_target_pose[:, :3]
                            axial_error = torch.sum(
                                clean_position_error * normalized_axis, dim=-1, keepdim=True
                            )
                            lateral_error = clean_position_error - axial_error * normalized_axis
                            lateral_ready = (
                                torch.linalg.norm(lateral_error, dim=-1, keepdim=True) < 0.0015
                            )
                            rotation_ready = torch.linalg.norm(
                                state.clean_plug_to_target_pose[:, 3:], dim=-1, keepdim=True
                            ) < 0.04
                            previous_feedback = unwrapped._raw_proxy_feedback()
                            previous_wrist_wrench = unwrapped._wrist_frame_wrench(previous_feedback)
                            in_contact = torch.linalg.norm(
                                previous_wrist_wrench[:, :3], dim=-1, keepdim=True
                            ) >= float(args_cli.teacher_contact_retreat_force_n)
                            retreat_mask = in_contact & ~(lateral_ready & rotation_ready)
                            retreat_axial_step = torch.full_like(
                                current_axial_step,
                                -float(args_cli.teacher_contact_retreat_step_m),
                            )
                            position_delta = position_delta + (
                                torch.where(
                                    retreat_mask, retreat_axial_step, current_axial_step
                                )
                                - current_axial_step
                            ) * normalized_axis
                        action[:, :3] = position_delta / float(cfg.action_position_scale_m)
                    if cfg.hold_after_success and not args_cli.teacher_latch_cycle:
                        action[unwrapped._success_latched] = 0.0
                else:
                    action = torch.zeros((unwrapped.num_envs, 6), device=unwrapped.device)
                    official_pd_active = torch.zeros(
                        (unwrapped.num_envs, 1), dtype=torch.bool, device=unwrapped.device
                    )
                    official_pd_target_w = torch.zeros(
                        (unwrapped.num_envs, 3), dtype=torch.float32, device=unwrapped.device
                    )
                NewtonRj45CoupledManager.set_official_latch_pd_drive(
                    official_pd_target_w,
                    official_pd_active,
                    stiffness=float(args_cli.teacher_cycle_pd_stiffness_n_m),
                    damping=float(args_cli.teacher_cycle_pd_damping_ns_m),
                )
                unwrapped.set_smoke_arm_kp_scale(
                    float(args_cli.teacher_cycle_withdraw_arm_kp_scale)
                    if (
                        args_cli.teacher_latch_cycle
                        and bool(torch.any(cycle_withdrawal).item())
                    )
                    else 1.0
                )
                commanded_mount_axial_step_m = torch.sum(
                    action[:, :3]
                    * float(cfg.action_position_scale_m)
                    * insertion_axis,
                    dim=-1,
                )
                observations, _, terminated, truncated, _ = env.step(action)
                if args_cli.teacher_latch_cycle:
                    state_after_step = unwrapped._last_task_state
                    latch_contact = unwrapped.socket_latch_contact_summary()
                    raw_feedback_after_step = unwrapped._raw_proxy_feedback()
                    raw_mount_wrench_w = raw_feedback_after_step[
                        unwrapped._mount_global_body_ids
                    ]
                    unclamped_feedback_after_step = (
                        unwrapped._unclamped_root_contact_feedback()
                    )
                    unclamped_mount_wrench_w = unclamped_feedback_after_step[
                        unwrapped._mount_global_body_ids
                    ]
                    plug_position_after_step, _, _ = unwrapped._plug_pose_and_twist()
                    mount_position_after_step = unwrapped.robot.data.body_pos_w.torch[
                        :, unwrapped._mount_body_id
                    ]
                    # Sign convention: positive is the gripper pushing the
                    # connector into the socket, negative is the gripper
                    # pulling it out.  Newton feedback is the connector force
                    # on the robot, hence the leading minus sign.
                    gripper_axial_force_n = -torch.sum(
                        raw_mount_wrench_w[:, :3] * insertion_axis,
                        dim=-1,
                    )
                    unclamped_contact_axial_force_n = -torch.sum(
                        unclamped_mount_wrench_w[:, :3] * insertion_axis,
                        dim=-1,
                    )
                    initial_mount_to_plug_axis_m = torch.sum(
                        (initial_plug_position - initial_mount_position) * insertion_axis,
                        dim=-1,
                    )
                    current_mount_to_plug_axis_m = torch.sum(
                        (plug_position_after_step - mount_position_after_step)
                        * insertion_axis,
                        dim=-1,
                    )
                    d6_axial_deflection_m = (
                        current_mount_to_plug_axis_m - initial_mount_to_plug_axis_m
                    )
                    mount_axial_displacement_from_initial_m = torch.sum(
                        (mount_position_after_step - initial_mount_position)
                        * insertion_axis,
                        dim=-1,
                    )
                    plug_axial_displacement_from_initial_m = torch.sum(
                        (plug_position_after_step - initial_plug_position)
                        * insertion_axis,
                        dim=-1,
                    )
                    # Quasi-static elastic estimate only.  It intentionally
                    # excludes damping and hard-limit impulses, which remain
                    # observable in the Newton feedback channels above.
                    d6_elastic_axial_force_estimate_n = (
                        -float(cfg.d6_linear_target_ke) * d6_axial_deflection_m
                    )
                    phase_id = int(latch_cycle_phase[0, 0].item())
                    latch_angle = float(state_after_step.latch_angle[0, 0].item())
                    latch_contact_count = int(latch_contact["count"][0, 0].item())
                    latch_contact_normal_n = float(latch_contact["normal_n"][0, 0].item())
                    latch_contact_tangent_n = float(latch_contact["tangent_n"][0, 0].item())
                    if latch_contact_count > 0:
                        latch_cycle_contact_steps += 1
                        latch_cycle_contact_angle_min_rad = (
                            latch_angle
                            if latch_cycle_contact_angle_min_rad is None
                            else min(latch_cycle_contact_angle_min_rad, latch_angle)
                        )
                        latch_cycle_contact_angle_max_rad = (
                            latch_angle
                            if latch_cycle_contact_angle_max_rad is None
                            else max(latch_cycle_contact_angle_max_rad, latch_angle)
                        )
                        if phase_id == 0:
                            latch_cycle_approach_contact_angle_min_rad = (
                                latch_angle
                                if latch_cycle_approach_contact_angle_min_rad is None
                                else min(latch_cycle_approach_contact_angle_min_rad, latch_angle)
                            )
                        if phase_id == 2:
                            latch_cycle_withdraw_reengagement_steps += 1
                    if phase_id == 1:
                        latch_cycle_hold_final_angle_rad = latch_angle
                    latch_cycle_trace.append(
                        {
                            "step": step_index,
                            "wall_time_s": time.perf_counter() - rollout_wall_start_s,
                            "phase": ("approach", "hold", "withdraw", "complete")[phase_id],
                            "phase_step": int(latch_cycle_phase_steps[0, 0].item()),
                            "insertion_depth_m": float(state_after_step.insertion_depth[0].item()),
                            "final_insertion_depth_limit_m": final_insertion_depth_limit_m,
                            "latch_angle_rad": latch_angle,
                            "socket_latch_contact_count": latch_contact_count,
                            "socket_latch_normal_n": latch_contact_normal_n,
                            "socket_latch_tangent_n": latch_contact_tangent_n,
                            "gripper_axial_force_n": float(
                                gripper_axial_force_n[0].item()
                            ),
                            "gripper_push_force_n": float(
                                torch.clamp(gripper_axial_force_n[0], min=0.0).item()
                            ),
                            "gripper_pull_force_n": float(
                                torch.clamp(-gripper_axial_force_n[0], min=0.0).item()
                            ),
                            "unclamped_contact_axial_force_n": float(
                                unclamped_contact_axial_force_n[0].item()
                            ),
                            "unclamped_contact_push_force_n": float(
                                torch.clamp(
                                    unclamped_contact_axial_force_n[0], min=0.0
                                ).item()
                            ),
                            "unclamped_contact_pull_force_n": float(
                                torch.clamp(
                                    -unclamped_contact_axial_force_n[0], min=0.0
                                ).item()
                            ),
                            "d6_axial_deflection_m": float(
                                d6_axial_deflection_m[0].item()
                            ),
                            "d6_elastic_axial_force_estimate_n": float(
                                d6_elastic_axial_force_estimate_n[0].item()
                            ),
                            "withdrawal_force_target_n": float(
                                withdrawal_force_target_n[0, 0].item()
                            ),
                            "withdrawal_d6_pull_estimate_n": float(
                                withdrawal_d6_pull_estimate_n[0, 0].item()
                            ),
                            "withdrawal_gripper_pull_feedback_n": float(
                                withdrawal_gripper_pull_feedback_n[0, 0].item()
                            ),
                            "commanded_mount_axial_step_m": float(
                                commanded_mount_axial_step_m[0].item()
                            ),
                            "mount_axial_displacement_from_initial_m": float(
                                mount_axial_displacement_from_initial_m[0].item()
                            ),
                            "plug_axial_displacement_from_initial_m": float(
                                plug_axial_displacement_from_initial_m[0].item()
                            ),
                            "arm_joint_error_max_abs_rad": float(
                                torch.amax(
                                    torch.abs(unwrapped._last_joint_error[0])
                                ).item()
                            ),
                            "contact_deflection_seen": bool(
                                latch_cycle_deflection_seen[0, 0].item()
                            ),
                            "angle_deflection_fallback_seen": bool(
                                latch_cycle_angle_fallback_seen[0, 0].item()
                            ),
                            "angle_sequence_deflection_seen": bool(
                                latch_cycle_angle_deflection_seen[0, 0].item()
                            ),
                            "angle_sequence_release_seen": bool(
                                latch_cycle_angle_release_seen[0, 0].item()
                            ),
                            "angle_sequence_withdraw_probe_triggered": bool(
                                latch_cycle_angle_probe_triggered[0, 0].item()
                            ),
                            "contact_deflection_hold_steps": int(
                                latch_cycle_contact_deflection_steps[0, 0].item()
                            ),
                            "contact_release_seen": bool(
                                latch_cycle_release_seen[0, 0].item()
                            ),
                            "contact_release_hold_steps": int(
                                latch_cycle_contact_release_steps[0, 0].item()
                            ),
                            "official_pd_active": bool(official_pd_active[0, 0].item()),
                            "official_pd_approach_target_travel_m": float(
                                official_pd_approach_travel_m[0, 0].item()
                            ),
                            "official_pd_withdraw_target_travel_m": float(
                                official_pd_withdraw_travel_m[0, 0].item()
                            ),
                            "official_pd_hold_target_captured": bool(
                                official_pd_hold_target_initialized[0, 0].item()
                            ),
                            "official_pd_target_minus_plug_m": float(
                                torch.linalg.norm(
                                    official_pd_target_w[0] - plug_position[0]
                                ).item()
                            ),
                            "withdrawal_socket_axis_only": bool(
                                cycle_withdrawal[0, 0].item()
                            ),
                        }
                    )
                    if (
                        args_cli.teacher_cycle_progress_every > 0
                        and step_index % args_cli.teacher_cycle_progress_every == 0
                    ):
                        print(
                            "[latch-progress] "
                            f"wall={latch_cycle_trace[-1]['wall_time_s']:.1f}s "
                            f"step={step_index} "
                            f"phase={latch_cycle_trace[-1]['phase']} "
                            f"target_pull={withdrawal_force_target_n[0, 0].item():.2f}N "
                            f"actual_pull={torch.clamp(-gripper_axial_force_n[0], min=0.0).item():.2f}N "
                            f"angle={latch_angle:.5f}rad "
                            f"depth={1000.0 * state_after_step.insertion_depth[0].item():.3f}mm",
                            flush=True,
                        )
                    latch_cycle_max_depth_m = max(
                        latch_cycle_max_depth_m,
                        float(state_after_step.insertion_depth[0].item()),
                    )
                    latch_cycle_final_depth_m = float(state_after_step.insertion_depth[0].item())
                    active_cycle_phase = (latch_cycle_phase == 1) | (latch_cycle_phase == 2)
                    latch_cycle_phase_steps = torch.where(
                        active_cycle_phase,
                        latch_cycle_phase_steps + 1,
                        latch_cycle_phase_steps,
                    )
                reset_mask = (terminated | truncated).unsqueeze(-1)
                xy_cavity_hold = torch.where(
                    reset_mask, torch.zeros_like(xy_cavity_hold), xy_cavity_hold
                )
                near_mouth_xy_hold = torch.where(
                    reset_mask, torch.zeros_like(near_mouth_xy_hold), near_mouth_xy_hold
                )
                teacher_contact_phase = torch.where(
                    reset_mask, torch.zeros_like(teacher_contact_phase), teacher_contact_phase
                )
                retreat_steps_remaining = torch.where(
                    reset_mask, torch.zeros_like(retreat_steps_remaining), retreat_steps_remaining
                )
                smoke_joint_target_persistent = torch.where(
                    reset_mask,
                    torch.zeros_like(smoke_joint_target_persistent),
                    smoke_joint_target_persistent,
                )
                state = unwrapped._last_task_state
                commanded_insertion_depth = torch.where(
                    reset_mask,
                    state.insertion_depth.unsqueeze(-1),
                    commanded_insertion_depth,
                )
                transition_diagnostics = unwrapped.transition_diagnostics()
                if args_cli.teacher_latch_cycle and torch.any(terminated | truncated):
                    # DirectRLEnv auto-resets inside env.step().  Preserve the
                    # pre-reset terminal depth for retention acceptance
                    # instead of reporting the new episode's reset pose.
                    latch_cycle_final_depth_m = float(
                        transition_diagnostics["insertion_depth_m"][0].item()
                    )
                    latch_cycle_max_depth_m = max(
                        latch_cycle_max_depth_m,
                        latch_cycle_final_depth_m,
                    )
                # 6 mm is an intermediate physical checkpoint only.  Store
                # the first post-step state; task success remains 8 mm.
                plug_speed_now = torch.linalg.norm(state.plug_twist[:, :3], dim=-1)
                wrist_force_now = torch.linalg.norm(state.wrist_wrench[:, :3], dim=-1)
                for env_id in range(unwrapped.num_envs):
                    if (
                        first_depth_6mm_state[env_id] is None
                        and state.insertion_depth[env_id].item() >= 0.006
                    ):
                        plug_now, plug_quat_now, _ = unwrapped._plug_pose_and_twist()
                        first_depth_6mm_state[env_id] = {
                            "step": step_index,
                            "insertion_depth_m": float(state.insertion_depth[env_id].item()),
                            "plug_position_w_m": plug_now[env_id].detach().cpu().tolist(),
                            "plug_quaternion_xyzw": plug_quat_now[env_id].detach().cpu().tolist(),
                            "lateral_error_m": float(state.lateral_error[env_id].item()),
                            "axis_error_rad": float(state.axis_error[env_id].item()),
                            "plug_speed_m_s": float(plug_speed_now[env_id].item()),
                            "wrist_force_n": float(wrist_force_now[env_id].item()),
                        }
                for name, value in unwrapped._last_metrics.items():
                    if isinstance(value, torch.Tensor) and value.dtype == torch.bool:
                        termination_counts[name] = termination_counts.get(name, 0) + int(
                            torch.count_nonzero(value).item()
                        )
                termination_counts["timeout"] = termination_counts.get("timeout", 0) + int(
                    torch.count_nonzero(truncated).item()
                )
                maxima["joint_speed_rad_s"] = max(
                    maxima["joint_speed_rad_s"],
                    float(torch.amax(torch.abs(state.joint_vel)).item()),
                )
                gripper_q = unwrapped.robot.data.joint_pos.torch[
                    :, unwrapped._gripper_joint_ids
                ]
                gripper_qd = unwrapped.robot.data.joint_vel.torch[
                    :, unwrapped._gripper_joint_ids
                ]
                # The plug contact determines the final non-zero grasp angle;
                # record opening excursion from the authored 0.19-rad grasp.
                opening = torch.amax(torch.abs(gripper_q), dim=-1)
                maxima["gripper_position_error_rad"] = max(
                    maxima["gripper_position_error_rad"],
                    float(torch.amax(torch.relu(opening - 0.19)).item()),
                )
                maxima["gripper_speed_rad_s"] = max(
                    maxima["gripper_speed_rad_s"],
                    float(torch.amax(torch.abs(gripper_qd)).item()),
                )
                maxima["cable_tension_n"] = max(
                    maxima["cable_tension_n"],
                    float(torch.amax(state.cable_root_tension).item()),
                )
                maxima["cable_curvature_rad_m"] = max(
                    maxima["cable_curvature_rad_m"],
                    float(torch.amax(state.cable_max_curvature).item()),
                )
                raw_global_wrenches = unwrapped._raw_proxy_feedback()
                raw_wrench = unwrapped._wrist_frame_wrench(raw_global_wrenches)
                raw_mount_wrench_w = raw_global_wrenches[unwrapped._mount_global_body_ids]
                wrist_force = state.wrist_wrench[:, :3]
                raw_force = raw_wrench[:, :3]
                wrist_norm = torch.linalg.norm(wrist_force, dim=-1)
                raw_norm = torch.linalg.norm(raw_force, dim=-1)
                maxima["wrist_force_n"] = max(
                    maxima["wrist_force_n"],
                    float(torch.amax(wrist_norm).item()),
                )
                maxima["raw_vbd_force_n"] = max(
                    maxima["raw_vbd_force_n"],
                    float(torch.amax(raw_norm).item()),
                )
                maxima["latch_angle_abs_rad"] = max(
                    maxima["latch_angle_abs_rad"],
                    float(torch.amax(torch.abs(state.latch_angle)).item()),
                )
                if args_cli.trace_teacher_state:
                    insertion_axis = -unwrapped._socket_axis_w
                    normalized_axis = insertion_axis / torch.clamp(
                        torch.linalg.norm(insertion_axis, dim=-1, keepdim=True), min=1.0e-9
                    )
                    clean_position_error = state.clean_plug_to_target_pose[:, :3]
                    axial_error = torch.sum(
                        clean_position_error * normalized_axis, dim=-1, keepdim=True
                    )
                    lateral_error = clean_position_error - axial_error * normalized_axis
                    lateral_ready = torch.linalg.norm(lateral_error, dim=-1, keepdim=True) < 0.0015
                    rotation_ready = torch.linalg.norm(
                        state.clean_plug_to_target_pose[:, 3:], dim=-1, keepdim=True
                    ) < 0.04
                    requested_axial_step = torch.clamp(
                        axial_error,
                        -float(args_cli.teacher_max_insertion_step_m),
                        float(args_cli.teacher_max_insertion_step_m),
                    )
                    gated_axial_step = torch.where(
                        (lateral_ready & rotation_ready) | (axial_error < 0.0),
                        requested_axial_step,
                        torch.zeros_like(requested_axial_step),
                    )
                    plug_position_trace, _, _ = unwrapped._plug_pose_and_twist()
                    mount_position_trace = unwrapped.robot.data.body_pos_w.torch[
                        :, unwrapped._mount_body_id
                    ]
                    d6_relative_displacement_w = plug_position_trace - mount_position_trace
                    teacher_state_trace.append(
                        {
                            "step": step_index,
                            # Required motion-chain diagnosis: command-side
                            # mount motion, actual plug motion, compliant D6
                            # deformation, and the per-step IK residual.
                            "mount_position_w_m": mount_position_trace[0].detach().cpu().tolist(),
                            "mount_z_m": float(mount_position_trace[0, 2].item()),
                            "plug_position_w_m": plug_position_trace[0].detach().cpu().tolist(),
                            "plug_z_m": float(plug_position_trace[0, 2].item()),
                            "d6_relative_displacement_w_m": d6_relative_displacement_w[0]
                            .detach()
                            .cpu()
                            .tolist(),
                            "d6_relative_displacement_norm_m": float(
                                torch.linalg.norm(d6_relative_displacement_w[0]).item()
                            ),
                            "ik_delta_q_max_rad": float(
                                torch.amax(torch.abs(unwrapped._last_joint_error[0])).item()
                            ),
                            "insertion_depth_m": float(state.insertion_depth[0].item()),
                            "commanded_insertion_depth_m": float(
                                commanded_insertion_depth[0, 0].item()
                            ),
                            "command_minus_actual_depth_m": float(
                                (
                                    commanded_insertion_depth[0, 0]
                                    - state.insertion_depth[0]
                                ).item()
                            ),
                            "teacher_accumulate_axial_command": bool(
                                use_accumulated_arm_command
                            ),
                            "smoke_joint_target_persistent": bool(
                                smoke_joint_target_persistent[0, 0].item()
                            ),
                            "latch_cycle_drive_mode": (
                                "official_world_pd"
                                if args_cli.teacher_cycle_official_pd_drive
                                else "rm75_mount_impedance"
                                if args_cli.teacher_latch_cycle
                                else None
                            ),
                            "axial_error_m": float(axial_error[0, 0].item()),
                            "lateral_error_m": float(
                                torch.linalg.norm(lateral_error[0]).item()
                            ),
                            "rotation_error_rad": float(
                                torch.linalg.norm(
                                    state.clean_plug_to_target_pose[0, 3:]
                                ).item()
                            ),
                            "gated_axial_step_m": float(gated_axial_step[0, 0].item()),
                            "raw_vbd_force_n": float(raw_norm[0].item()),
                            "wrist_force_n": float(wrist_norm[0].item()),
                            "attachment_body_quaternion_xyzw": unwrapped.robot.data.body_quat_w.torch[
                                0, unwrapped._mount_body_id
                            ]
                            .detach()
                            .cpu()
                            .tolist(),
                            "lateral_ready": bool(lateral_ready[0, 0].item()),
                            "rotation_ready": bool(rotation_ready[0, 0].item()),
                            "contact_retreat_active": bool(
                                args_cli.teacher_contact_retreat_force_n is not None
                                and raw_norm[0].item()
                                >= float(args_cli.teacher_contact_retreat_force_n)
                                and not (lateral_ready[0, 0].item() and rotation_ready[0, 0].item())
                            ),
                            "contact_approach_active": bool(
                                args_cli.teacher_contact_approach_depth_m is not None
                                and state.insertion_depth[0].item()
                                >= float(args_cli.teacher_contact_approach_depth_m)
                            ),
                        }
                    )
                measure = step_index >= args_cli.measurement_start_step
                if measure:
                    com_jacobians = unwrapped.robot.data.body_com_jacobian_w.torch
                    body_row_offset = len(unwrapped.robot.body_names) - com_jacobians.shape[1]
                    mount_row = unwrapped._mount_body_id - body_row_offset
                    mount_jacobian = com_jacobians[
                        :, mount_row, :, :
                    ][:, :, unwrapped._arm_jacobian_column_ids]
                    raw_joint_load = torch.bmm(
                        mount_jacobian.transpose(1, 2), raw_mount_wrench_w.unsqueeze(-1)
                    ).squeeze(-1)
                    effort_plus_raw = unwrapped._last_arm_effort + raw_joint_load
                    effort_minus_raw = unwrapped._last_arm_effort - raw_joint_load
                    worst_utilization = torch.maximum(
                        torch.abs(effort_plus_raw), torch.abs(effort_minus_raw)
                    ) / torch.clamp(unwrapped._arm_effort_limit, min=1.0e-9)
                    maxima["raw_feedback_joint_load_nm"] = max(
                        maxima["raw_feedback_joint_load_nm"],
                        float(torch.amax(torch.abs(raw_joint_load)).item()),
                    )
                    maxima["projected_plus_raw_arm_effort_nm"] = max(
                        maxima["projected_plus_raw_arm_effort_nm"],
                        float(torch.amax(torch.abs(effort_plus_raw)).item()),
                    )
                    maxima["projected_minus_raw_arm_effort_nm"] = max(
                        maxima["projected_minus_raw_arm_effort_nm"],
                        float(torch.amax(torch.abs(effort_minus_raw)).item()),
                    )
                    maxima["projected_worst_arm_effort_utilization"] = max(
                        maxima["projected_worst_arm_effort_utilization"],
                        float(torch.amax(worst_utilization).item()),
                    )
                    if args_cli.trace_load_projection:
                        load_projection_trace.append(
                            {
                                "step": step_index,
                                "raw_mount_wrench_world": raw_mount_wrench_w[0].detach().cpu().tolist(),
                                "raw_joint_load_nm": raw_joint_load[0].detach().cpu().tolist(),
                                "arm_effort_nm": unwrapped._last_arm_effort[0].detach().cpu().tolist(),
                                "effort_plus_raw_nm": effort_plus_raw[0].detach().cpu().tolist(),
                                "effort_minus_raw_nm": effort_minus_raw[0].detach().cpu().tolist(),
                                "worst_utilization": worst_utilization[0].detach().cpu().tolist(),
                            }
                        )
                valid_force = (raw_norm > 0.1) & measure
                if torch.any(valid_force):
                    cosine = torch.sum(wrist_force * raw_force, dim=-1) / torch.clamp(
                        wrist_norm * raw_norm,
                        min=1.0e-9,
                    )
                    ratio = wrist_norm / torch.clamp(raw_norm, min=1.0e-9)
                    gcoup_samples += int(torch.count_nonzero(valid_force).item())
                    gcoup_min_cosine = min(
                        gcoup_min_cosine,
                        float(torch.amin(cosine[valid_force]).item()),
                    )
                    gcoup_min_ratio = min(
                        gcoup_min_ratio,
                        float(torch.amin(ratio[valid_force]).item()),
                    )
                    gcoup_max_ratio = max(
                        gcoup_max_ratio,
                        float(torch.amax(ratio[valid_force]).item()),
                    )
                    measurement_steps += 1
                if torch.any(terminated | truncated):
                    failure_mask = terminated | truncated
                    transition_failure_masks = transition_diagnostics["failure_masks"]
                    assert isinstance(transition_failure_masks, dict)
                    for env_id in torch.nonzero(failure_mask, as_tuple=False).squeeze(-1).tolist():
                        termination_trace.append(
                            {
                                "step": step_index,
                                "env_id": int(env_id),
                                "sampling": "pre_reset_transition",
                                "raw_root_wrench_world": transition_diagnostics[
                                    "raw_root_wrench_world"
                                ][env_id]
                                .detach()
                                .cpu()
                                .tolist(),
                                "unclamped_root_wrench_world": transition_diagnostics[
                                    "unclamped_root_wrench_world"
                                ][env_id]
                                .detach()
                                .cpu()
                                .tolist(),
                                "raw_root_force_n": float(
                                    transition_diagnostics["raw_root_force_n"][env_id].item()
                                ),
                                "raw_root_force_world_n": float(
                                    transition_diagnostics["raw_root_force_world_n"][env_id].item()
                                ),
                                "raw_root_torque_world_nm": float(
                                    transition_diagnostics["raw_root_torque_world_nm"][env_id].item()
                                ),
                                "unclamped_root_force_world_n": float(
                                    transition_diagnostics["unclamped_root_force_world_n"][env_id].item()
                                ),
                                "unclamped_root_torque_world_nm": float(
                                    transition_diagnostics["unclamped_root_torque_world_nm"][env_id].item()
                                ),
                                "wrist_force_n": float(
                                    transition_diagnostics["wrist_force_n"][env_id].item()
                                ),
                                "wrist_torque_nm": float(
                                    transition_diagnostics["wrist_torque_nm"][env_id].item()
                                ),
                                "insertion_depth_m": float(
                                    transition_diagnostics["insertion_depth_m"][env_id].item()
                                ),
                                "plug_speed_m_s": float(
                                    transition_diagnostics["plug_speed_m_s"][env_id].item()
                                ),
                                "connector_contact_counts": transition_diagnostics[
                                    "cable_contact_counts"
                                ][env_id]
                                .detach()
                                .cpu()
                                .tolist(),
                                "attachment_body_quaternion_xyzw": transition_diagnostics[
                                    "attachment_body_quaternion_xyzw"
                                ][env_id]
                                .detach()
                                .cpu()
                                .tolist(),
                                "failure_masks": {
                                    name: bool(value[env_id].item())
                                    for name, value in transition_failure_masks.items()
                                },
                            }
                        )
                completed += int(torch.count_nonzero(terminated | truncated).item())
                completed_steps = step_index + 1
                if (
                    args_cli.teacher_latch_cycle
                    and args_cli.teacher_cycle_stop_on_mouth_exit
                    and latch_cycle_trace
                    and latch_cycle_trace[-1]["phase"] == "withdraw"
                    and float(latch_cycle_trace[-1]["insertion_depth_m"]) <= 0.0
                ):
                    early_stop_reason = "latch_cycle_mouth_exit"
                    break
                # A latch-cycle probe owns a persistent VBD PD target.  DirectRLEnv
                # resets terminated environments inside ``step``; continuing to
                # apply that pre-reset target to a new episode turns one physical
                # failure into repeated, non-physical blow-throughs/NaNs.  Preserve
                # the transition trace above, then stop this single-episode probe.
                if args_cli.teacher_latch_cycle and torch.any(terminated | truncated):
                    early_stop_reason = "latch_cycle_environment_terminated"
                    break
                if not torch.isfinite(observations["policy"]).all():
                    raise RuntimeError("Non-finite actor observation")
                if not torch.isfinite(observations["critic"]).all():
                    raise RuntimeError("Non-finite critic observation")

            state = unwrapped._last_task_state
            plug_pos, plug_quat, _ = unwrapped._plug_pose_and_twist()
            socket_sdf_shape_labels: list[str] = []
            model = NewtonManager.get_model()
            model_body_masses = model.body_mass.numpy()
            official_pd_body_masses_kg = {
                str(label): float(model_body_masses[body_id])
                for body_id, label in enumerate(model.body_label)
                if "rj45_plug_env_" in str(label) or "rj45_latch_env_" in str(label)
            }
            if getattr(model, "_shape_sdf_index", None) is not None:
                sdf_indices = model._shape_sdf_index.numpy()
                socket_sdf_shape_labels = [
                    str(label)
                    for shape_id, label in enumerate(model.shape_label)
                    if "socket" in str(label).lower() and int(sdf_indices[shape_id]) >= 0
                ]

            def _rj45_contact_pair_diagnostics(model_like) -> dict[str, object]:
                """Summarize whether the actual collision model retains RJ45 pairs."""
                labels = [str(label) for label in model_like.shape_label]
                pairs_array = getattr(model_like, "shape_contact_pairs", None)
                pairs = [] if pairs_array is None else pairs_array.numpy().tolist()
                target_pairs: list[dict[str, object]] = []
                socket_pair_count = 0
                socket_plug_pair_count = 0
                socket_latch_pair_count = 0
                for shape0_raw, shape1_raw in pairs:
                    shape0 = int(shape0_raw)
                    shape1 = int(shape1_raw)
                    if shape0 < 0 or shape1 < 0 or shape0 >= len(labels) or shape1 >= len(labels):
                        continue
                    label0 = labels[shape0]
                    label1 = labels[shape1]
                    lower0 = label0.lower()
                    lower1 = label1.lower()
                    is_socket0 = "socket" in lower0
                    is_socket1 = "socket" in lower1
                    if not (is_socket0 or is_socket1):
                        continue
                    socket_pair_count += 1
                    other = lower1 if is_socket0 else lower0
                    is_plug = "rj45_plug_shape" in other
                    is_latch = "rj45_latch_shape" in other
                    socket_plug_pair_count += int(is_plug)
                    socket_latch_pair_count += int(is_latch)
                    if is_plug or is_latch:
                        target_pairs.append(
                            {
                                "shape_ids": [shape0, shape1],
                                "shape_labels": [label0, label1],
                            }
                        )
                return {
                    "shape_count": int(model_like.shape_count),
                    "shape_contact_pair_count": len(pairs),
                    "socket_pair_count": socket_pair_count,
                    "socket_plug_pair_count": socket_plug_pair_count,
                    "socket_latch_pair_count": socket_latch_pair_count,
                    "target_pairs": target_pairs,
                }

            contact_pair_diagnostics = {
                "parent_model": _rj45_contact_pair_diagnostics(model),
            }
            coupled_entries = getattr(NewtonManager._solver, "_entries", {})
            connector_entry = coupled_entries.get("connector")
            if connector_entry is not None:
                contact_pair_diagnostics["connector_entry_view"] = (
                    _rj45_contact_pair_diagnostics(connector_entry.view)
                )
            proxy_collision_configs = getattr(
                NewtonManager._solver, "_proxy_collision_configs", {}
            )
            proxy_collision = proxy_collision_configs.get(("robot", "connector"))
            if proxy_collision is not None and proxy_collision.pipeline is not None:
                contact_pair_diagnostics["robot_to_connector_pipeline"] = (
                    _rj45_contact_pair_diagnostics(proxy_collision.pipeline.model)
                )
            latch_cycle_acceptance: dict[str, object] | None = None
            latch_rotation_summary: dict[str, dict[str, float | int | None]] | None = None
            if args_cli.teacher_latch_cycle:
                def _phase_rotation_summary(phase: str | None) -> dict[str, float | int | None]:
                    angles = [
                        float(sample["latch_angle_rad"])
                        for sample in latch_cycle_trace
                        if phase is None or sample["phase"] == phase
                    ]
                    if not angles:
                        return {
                            "samples": 0,
                            "min_rad": None,
                            "max_rad": None,
                            "max_abs_rad": None,
                            "final_rad": None,
                        }
                    return {
                        "samples": len(angles),
                        "min_rad": min(angles),
                        "max_rad": max(angles),
                        "max_abs_rad": max(abs(angle) for angle in angles),
                        "final_rad": angles[-1],
                    }

                latch_rotation_summary = {
                    "all": _phase_rotation_summary(None),
                    "approach": _phase_rotation_summary("approach"),
                    "hold": _phase_rotation_summary("hold"),
                    "withdraw": _phase_rotation_summary("withdraw"),
                    "complete": _phase_rotation_summary("complete"),
                }
                deflection_pass = (
                    latch_cycle_approach_contact_angle_min_rad is not None
                    and latch_cycle_approach_contact_angle_min_rad
                    <= float(args_cli.teacher_cycle_deflection_angle_rad)
                )
                hold_target_pass = (
                    latch_cycle_hold_final_angle_rad is not None
                    and abs(
                        latch_cycle_hold_final_angle_rad
                        - float(args_cli.teacher_cycle_hold_angle_rad)
                    )
                    <= float(args_cli.teacher_cycle_hold_angle_tolerance_rad)
                )
                hold_rebound_pass = (
                    latch_cycle_hold_final_angle_rad is not None
                    and latch_cycle_approach_contact_angle_min_rad is not None
                    and abs(latch_cycle_hold_final_angle_rad)
                    <= 0.5 * abs(latch_cycle_approach_contact_angle_min_rad)
                )
                # Exact official-angle parity is useful when geometry is
                # identical.  A migrated coupled scene may retain a small
                # preload; a >50% rebound followed by direct withdrawal
                # re-engagement is the geometry-independent physical test.
                hold_relaxation_pass = hold_target_pass or hold_rebound_pass
                reengagement_pass = latch_cycle_withdraw_reengagement_steps > 0
                contact_deflection_pass = bool(
                    torch.all(latch_cycle_deflection_seen).item()
                )
                contact_release_pass = bool(torch.all(latch_cycle_release_seen).item())
                # This is deliberately a safety/retention depth gate, not
                # the trigger for latch contact or the rebound dwell.
                deep_entry_pass = latch_cycle_max_depth_m >= float(
                    args_cli.teacher_cycle_retention_min_depth_m
                )
                retention_pass = latch_cycle_final_depth_m >= float(
                    args_cli.teacher_cycle_retention_min_depth_m
                )
                final_depth_boundary_pass = latch_cycle_max_depth_m <= (
                    final_insertion_depth_limit_m + 0.00025
                )
                latch_cycle_acceptance = {
                    "completed": bool(torch.all(latch_cycle_phase == 3).item()),
                    "socket_latch_contact_steps": latch_cycle_contact_steps,
                    "contact_angle_min_rad": latch_cycle_contact_angle_min_rad,
                    "contact_angle_max_rad": latch_cycle_contact_angle_max_rad,
                    "approach_contact_angle_min_rad": latch_cycle_approach_contact_angle_min_rad,
                    "hold_final_angle_rad": latch_cycle_hold_final_angle_rad,
                    "withdraw_reengagement_steps": latch_cycle_withdraw_reengagement_steps,
                    "max_depth_m": latch_cycle_max_depth_m,
                    "final_depth_after_withdraw_m": latch_cycle_final_depth_m,
                    "final_insertion_depth_limit_m": final_insertion_depth_limit_m,
                    "final_depth_boundary_pass": final_depth_boundary_pass,
                    "contact_deflection_pass": contact_deflection_pass,
                    "angle_deflection_fallback_used": False,
                    "angle_deflection_without_contact_observed": bool(
                        torch.any(latch_cycle_angle_fallback_seen).item()
                    ),
                    "angle_deflection_fallback_controls_phase": False,
                    "angle_sequence_withdraw_probe_enabled": bool(
                        args_cli.teacher_cycle_angle_sequence_withdraw_probe
                    ),
                    "angle_sequence_withdraw_probe_triggered": bool(
                        torch.any(latch_cycle_angle_probe_triggered).item()
                    ),
                    "contact_release_pass": contact_release_pass,
                    "deflection_pass": deflection_pass,
                    "deep_entry_pass": deep_entry_pass,
                    "hold_target_pass": hold_target_pass,
                    "hold_rebound_pass": hold_rebound_pass,
                    "hold_relaxation_pass": hold_relaxation_pass,
                    "withdraw_reengagement_pass": reengagement_pass,
                    "retention_pass": retention_pass,
                    "pass": bool(
                        torch.all(latch_cycle_phase == 3).item()
                        and contact_deflection_pass
                        and contact_release_pass
                        and deflection_pass
                        and deep_entry_pass
                        and hold_relaxation_pass
                        and reengagement_pass
                        and retention_pass
                        and final_depth_boundary_pass
                    ),
                }
            report = {
                "num_envs": unwrapped.num_envs,
                "seed": cfg.seed,
                "control_dt_s": float(cfg.sim.dt),
                "steps": args_cli.steps,
                "completed_steps": completed_steps,
                "early_stop_reason": early_stop_reason,
                "stage": args_cli.stage,
                "reset_anchors_path": cfg.reset_anchors_path,
                "teacher": args_cli.teacher,
                "teacher_max_insertion_step_m": float(args_cli.teacher_max_insertion_step_m),
                "teacher_target_depth_m": (
                    None
                    if args_cli.teacher_target_depth_m is None
                    else min(
                        float(args_cli.teacher_target_depth_m),
                        final_insertion_depth_limit_m,
                    )
                ),
                "teacher_final_insertion_depth_limit_m": final_insertion_depth_limit_m,
                "teacher_accumulate_axial_command": bool(use_accumulated_arm_command),
                "teacher_latch_cycle_drive_mode": (
                    "official_world_pd"
                    if args_cli.teacher_cycle_official_pd_drive
                    else "rm75_mount_impedance"
                    if args_cli.teacher_latch_cycle
                    else None
                ),
                "teacher_cavity_bias_toward_robot_m": float(
                    args_cli.teacher_cavity_bias_toward_robot_m
                ),
                "teacher_near_mouth_guard": {
                    "start_depth_m": float(args_cli.teacher_near_mouth_start_depth_m),
                    "xy_half_extent_m": float(args_cli.teacher_near_mouth_xy_half_extent_m),
                    "xy_hold_steps": int(args_cli.teacher_near_mouth_xy_hold_steps),
                    "lateral_step_m": float(args_cli.teacher_near_mouth_lateral_step_m),
                    "rotation_step_rad": float(args_cli.teacher_near_mouth_rotation_step_rad),
                },
                "teacher_geometric_retreat_depth_m": args_cli.teacher_geometric_retreat_depth_m,
                "teacher_approach_steps": args_cli.teacher_approach_steps,
                "measurement_start_step": int(args_cli.measurement_start_step),
                "measurement_force_steps": measurement_steps,
                "proxy_relaxation": float(
                    cfg.sim.physics.solver_cfg.proxies[0].proxy_relaxation
                ),
                "plug_root_unrelaxed_feedback": bool(
                    cfg.sim.physics.solver_cfg.plug_root_unrelaxed_feedback
                ),
                "plug_root_joint_mode": str(cfg.plug_root_joint_mode),
                "latch_model": "official_rigid_pd_single_hinge",
                "plug_density_kg_m3": float(cfg.plug_density_kg_m3),
                "connector_rigid_contact_hard": bool(
                    next(
                        entry.solver_cfg.rigid_contact_hard
                        for entry in cfg.sim.physics.solver_cfg.entries
                        if entry.name == "connector"
                    )
                ),
                "official_pd_body_masses_kg": official_pd_body_masses_kg,
                "socket_sdf_collision": bool(cfg.socket_sdf_collision),
                "socket_vbd_collision": bool(cfg.socket_vbd_collision),
                "socket_uniform_scale": float(cfg.socket_uniform_scale),
                "socket_local_scale": (
                    list(cfg.socket_local_scale)
                    if cfg.socket_local_scale is not None
                    else None
                ),
                "socket_mouth_position_w_m": unwrapped._socket_mouth_w[0]
                .detach()
                .cpu()
                .tolist(),
                "d6_linear_target_ke": float(cfg.d6_linear_target_ke),
                "d6_linear_limit_m": float(cfg.d6_linear_limit_m),
                "d6_angular_target_ke": float(cfg.d6_angular_target_ke),
                "socket_sdf_shape_labels": socket_sdf_shape_labels,
                "contact_pair_diagnostics": contact_pair_diagnostics,
                "simplify_meshes": bool(cfg.sim.physics.simplify_meshes),
                "num_substeps": int(cfg.sim.physics.num_substeps),
                "hold_after_success": bool(cfg.hold_after_success),
                "allow_post_success_smoke_action": bool(cfg.allow_post_success_smoke_action),
                "smoke_joint_target_integration_after_mouth_guard": bool(
                    arm_impedance_latch_cycle
                ),
                "teacher_latch_cycle": bool(args_cli.teacher_latch_cycle),
                "teacher_latch_cycle_config": (
                    {
                        "deprecated_entry_depth_m": float(args_cli.teacher_cycle_entry_depth_m),
                        "contact_deflection_force_n": float(
                            args_cli.teacher_cycle_contact_deflection_force_n
                        ),
                        "contact_deflection_hold_steps": int(
                            args_cli.teacher_cycle_contact_deflection_hold_steps
                        ),
                        "contact_release_force_n": float(
                            args_cli.teacher_cycle_contact_release_force_n
                        ),
                        "contact_release_hold_steps": int(
                            args_cli.teacher_cycle_contact_release_hold_steps
                        ),
                        "angle_sequence_withdraw_probe": bool(
                            args_cli.teacher_cycle_angle_sequence_withdraw_probe
                        ),
                        "hold_steps": int(args_cli.teacher_cycle_hold_steps),
                        "withdraw_steps": int(args_cli.teacher_cycle_withdraw_steps),
                        "withdraw_clearance_m": float(args_cli.teacher_cycle_withdraw_clearance_m),
                        "withdraw_max_step_m": float(args_cli.teacher_cycle_withdraw_max_step_m),
                        "withdraw_force_ramp_max_n": (
                            None
                            if args_cli.teacher_cycle_withdraw_force_ramp_max_n
                            is None
                            else float(
                                args_cli.teacher_cycle_withdraw_force_ramp_max_n
                            )
                        ),
                        "withdraw_force_ramp_start_n": float(
                            args_cli.teacher_cycle_withdraw_force_ramp_start_n
                        ),
                        "withdraw_force_feedback_field": "gripper_axial_force_n",
                        "withdraw_force_step_n": (
                            None
                            if args_cli.teacher_cycle_withdraw_force_step_n is None
                            else float(
                                args_cli.teacher_cycle_withdraw_force_step_n
                            )
                        ),
                        "withdraw_force_step_hold_steps": int(
                            args_cli.teacher_cycle_withdraw_force_step_hold_steps
                        ),
                        "withdraw_arm_kp_scale": float(
                            args_cli.teacher_cycle_withdraw_arm_kp_scale
                        ),
                        "progress_every": int(args_cli.teacher_cycle_progress_every),
                        "stop_on_mouth_exit": bool(
                            args_cli.teacher_cycle_stop_on_mouth_exit
                        ),
                        "withdraw_force_ramp_steps": int(
                            args_cli.teacher_cycle_withdraw_force_ramp_steps
                            or args_cli.teacher_cycle_withdraw_steps
                        ),
                        "withdraw_force_gain": float(
                            args_cli.teacher_cycle_withdraw_force_gain
                        ),
                        "deflection_angle_rad": float(args_cli.teacher_cycle_deflection_angle_rad),
                        "hold_angle_rad": float(args_cli.teacher_cycle_hold_angle_rad),
                        "hold_angle_tolerance_rad": float(args_cli.teacher_cycle_hold_angle_tolerance_rad),
                        "official_pd_drive": bool(args_cli.teacher_cycle_official_pd_drive),
                        "arm_joint_target_integration_after_mouth_guard": bool(
                            arm_impedance_latch_cycle
                        ),
                        "hold_freeze_pd_target": bool(
                            args_cli.teacher_cycle_hold_freeze_pd_target
                        ),
                        "official_pd_enable_depth_m": float(args_cli.teacher_cycle_pd_enable_depth_m),
                        "requested_official_pd_target_depth_m": float(
                            args_cli.teacher_cycle_pd_target_depth_m
                        ),
                        "effective_official_pd_target_depth_m": effective_cycle_pd_target_depth_m,
                        "official_pd_stiffness_n_m": float(args_cli.teacher_cycle_pd_stiffness_n_m),
                        "official_pd_damping_ns_m": float(args_cli.teacher_cycle_pd_damping_ns_m),
                        "retention_min_depth_m": float(args_cli.teacher_cycle_retention_min_depth_m),
                        "latched_snapshot_saved": bool(latched_snapshot_saved),
                        "latched_snapshot_save_path": (
                            None
                            if args_cli.teacher_cycle_save_latched_snapshot is None
                            else str(
                                args_cli.teacher_cycle_save_latched_snapshot.resolve()
                            )
                        ),
                        "latched_snapshot_load_path": (
                            None
                            if args_cli.teacher_cycle_load_latched_snapshot is None
                            else str(
                                args_cli.teacher_cycle_load_latched_snapshot.resolve()
                            )
                        ),
                    }
                    if args_cli.teacher_latch_cycle
                    else None
                ),
                "teacher_latch_cycle_acceptance": latch_cycle_acceptance,
                "latch_rotation_summary": latch_rotation_summary,
                "success_latched": int(torch.count_nonzero(unwrapped._success_latched).item()),
                "actor_shape": list(observations["policy"].shape),
                "critic_shape": list(observations["critic"].shape),
                "completed_episodes": completed,
                "termination_counts": termination_counts,
                "termination_trace": termination_trace,
                "teacher_state_trace": teacher_state_trace,
                "latch_cycle_trace": latch_cycle_trace,
                "first_depth_6mm_state": first_depth_6mm_state,
                "mean_target_distance_m": float(state.keypoint_distance.mean().item()),
                "mean_insertion_depth_m": float(state.insertion_depth.mean().item()),
                "initial_position_error_w_m": initial_position_error[0].detach().cpu().tolist(),
                "initial_plug_position_w_m": initial_plug_position[0].detach().cpu().tolist(),
                "initial_plug_quaternion_xyzw": initial_plug_quaternion[0].detach().cpu().tolist(),
                "initial_attachment_body_position_w_m": initial_mount_position[0].detach().cpu().tolist(),
                "initial_attachment_body_quaternion_xyzw": initial_mount_quaternion[0]
                .detach()
                .cpu()
                .tolist(),
                "final_position_error_w_m": (
                    state.clean_plug_to_target_pose[0, :3].detach().cpu().tolist()
                ),
                "initial_rotation_error_w_rad": initial_rotation_error[0].detach().cpu().tolist(),
                "final_rotation_error_w_rad": (
                    state.clean_plug_to_target_pose[0, 3:].detach().cpu().tolist()
                ),
                "max_abs_joint_error_rad": float(
                    torch.amax(torch.abs(unwrapped._last_joint_error)).item()
                ),
                "max_abs_gravity_effort_nm": float(
                    torch.amax(torch.abs(unwrapped._last_gravity_effort)).item()
                ),
                "max_abs_arm_effort_nm": float(
                    torch.amax(torch.abs(unwrapped._last_arm_effort)).item()
                ),
                "gripper_leader_effort_nm": float(
                    unwrapped._last_gripper_effort[0, 0].item()
                ),
                "arm_joint_position_rad": state.joint_pos[0].detach().cpu().tolist(),
                "arm_joint_velocity_rad_s": state.joint_vel[0].detach().cpu().tolist(),
                "gripper_joint_names": [
                    unwrapped.robot.joint_names[joint_id]
                    for joint_id in unwrapped._gripper_joint_ids
                ],
                "gripper_joint_position_rad": (
                    unwrapped.robot.data.joint_pos.torch[0, unwrapped._gripper_joint_ids]
                    .detach()
                    .cpu()
                    .tolist()
                ),
                "gripper_joint_velocity_rad_s": (
                    unwrapped.robot.data.joint_vel.torch[0, unwrapped._gripper_joint_ids]
                    .detach()
                    .cpu()
                    .tolist()
                ),
                "attachment_body_position_w_m": (
                    unwrapped.robot.data.body_pos_w.torch[0, unwrapped._mount_body_id]
                    .detach()
                    .cpu()
                    .tolist()
                ),
                "attachment_body_quaternion_xyzw": (
                    unwrapped.robot.data.body_quat_w.torch[0, unwrapped._mount_body_id]
                    .detach()
                    .cpu()
                    .tolist()
                ),
                "plug_position_w_m": plug_pos[0].detach().cpu().tolist(),
                "plug_quaternion_xyzw": plug_quat[0].detach().cpu().tolist(),
                "latch_angle_rad": float(state.latch_angle[0, 0].item()),
                "gcoup_force_samples": gcoup_samples,
                "gcoup_min_force_cosine": gcoup_min_cosine if gcoup_samples else None,
                "gcoup_min_force_ratio": gcoup_min_ratio if gcoup_samples else None,
                "gcoup_max_force_ratio": gcoup_max_ratio if gcoup_samples else None,
                "last_task_log": {
                    name: float(value.item())
                    for name, value in unwrapped.extras.get("log", {}).items()
                },
                "teacher_trace": teacher_trace,
                "load_projection_trace": load_projection_trace,
                **maxima,
            }
            serialized_report = json.dumps(report, indent=2, sort_keys=True)
            if args_cli.report_file is not None:
                report_path = args_cli.report_file.expanduser()
                report_path.parent.mkdir(parents=True, exist_ok=True)
                if args_cli.teacher_latch_cycle:
                    bundle = artifact_bundle_paths(report_path)
                    report["latch_evidence_artifacts"] = {
                        name: str(path) for name, path in bundle.items()
                    }
                    serialized_report = json.dumps(report, indent=2, sort_keys=True)
                report_path.write_text(f"{serialized_report}\n", encoding="utf-8")
                if args_cli.teacher_latch_cycle and latch_cycle_trace:
                    markdown_path, image_path = write_latch_cycle_evidence(
                        report,
                        report_path,
                    )
                    print(
                        f"[smoke] latch evidence written to {markdown_path} and {image_path}",
                        flush=True,
                    )
                if early_stop_reason is not None:
                    print(
                        f"[smoke] stopped early ({early_stop_reason}); "
                        f"partial JSON saved to {report_path}",
                        flush=True,
                    )
            stdout_report = report
            if load_projection_trace or (
                args_cli.report_file is not None and len(latch_cycle_trace) > 1000
            ):
                stdout_report = dict(report)
                if load_projection_trace:
                    stdout_report["load_projection_trace"] = (
                        f"{len(load_projection_trace)} records written to {args_cli.report_file}"
                    )
                if len(latch_cycle_trace) > 1000:
                    stdout_report["latch_cycle_trace"] = (
                        f"{len(latch_cycle_trace)} records written to {args_cli.report_file}"
                    )
            print(json.dumps(stdout_report, indent=2, sort_keys=True), flush=True)
        finally:
            try:
                env.close()
            finally:
                signal.signal(signal.SIGINT, previous_sigint_handler)


if __name__ == "__main__":
    main()
