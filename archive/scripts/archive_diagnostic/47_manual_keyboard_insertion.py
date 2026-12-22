#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/gui/reference_keyboard_shortcuts.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/register_rl_env_gym.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Drive the RJ45 plug through the production 6D controller from a pygame control window."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Rj45-Newton-Insert-Direct-v0")
parser.add_argument("--gui", action="store_true", help="Required: open the local Isaac Lab Kit GUI.")
parser.add_argument("--hud-interval", type=int, default=10, help="Print the HUD every N environment steps.")
parser.add_argument(
    "--action-magnitude",
    type=float,
    default=1.0,
    help="Magnitude applied to each active action axis; default is the required full-strength 1.0.",
)
parser.add_argument(
    "--snapshot-output",
    type=Path,
    default=Path("logs/manual_probe_snapshots.jsonl"),
    help="Append-only JSONL snapshot path.",
)
parser.add_argument(
    "--max-steps",
    type=int,
    default=0,
    help="Optional automated smoke-test limit; 0 keeps the human session open until X/window close.",
)
parser.add_argument(
    "--probe-episode-length-s",
    type=float,
    default=600.0,
    help="Runtime-only manual-probe horizon; production source config remains unchanged.",
)
parser.add_argument(
    "--pygame-python",
    type=Path,
    default=Path("/usr/bin/python3"),
    help="System Python containing pygame; kept separate from the Isaac Python 3.12 process.",
)
parser.add_argument(
    "--pygame-helper",
    type=Path,
    default=Path(__file__).resolve().with_name("47_pygame_keyboard_window.py"),
    help="Path to the small pygame keyboard-focus window.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

if not args.gui:
    parser.error("This collision/insertion probe requires the visible Isaac Lab GUI; add --gui.")
if args.hud_interval < 1:
    parser.error("--hud-interval must be at least 1.")
if not 0.0 < args.action_magnitude <= 1.0:
    parser.error("--action-magnitude must be in (0, 1].")
if args.max_steps < 0:
    parser.error("--max-steps must be non-negative.")
if args.probe_episode_length_s <= 0.0:
    parser.error("--probe-episode-length-s must be positive.")
if not args.pygame_python.is_file() or not os.access(args.pygame_python, os.X_OK):
    parser.error(f"--pygame-python is not executable: {args.pygame_python}")
if not args.pygame_helper.is_file():
    parser.error(f"--pygame-helper is missing: {args.pygame_helper}")

os.environ["HEADLESS"] = "0"
os.environ["LIVESTREAM"] = "0"
args.visualizer = ["kit"]
args.visualizer_explicit = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# Omniverse/Isaac imports must follow application creation.
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

import rj45_newton.tasks.rj45_insert  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rj45_newton.tasks.rj45_insert.constants import CAVITY_DEPTH_USABLE_M  # noqa: E402
from rj45_newton.tasks.rj45_insert.rj45_insert_rewards import compute_reward_terms  # noqa: E402
from rj45_newton.utils.quaternion import quat_rotate_wxyz  # noqa: E402


ACTION_BY_KEY = {
    "UP": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "DOWN": (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "LEFT": (0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    "RIGHT": (0.0, -1.0, 0.0, 0.0, 0.0, 0.0),
    "PAGEUP": (0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    "PAGEDOWN": (0.0, 0.0, -1.0, 0.0, 0.0, 0.0),
    "1": (0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    "2": (0.0, 0.0, 0.0, -1.0, 0.0, 0.0),
    "3": (0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    "4": (0.0, 0.0, 0.0, 0.0, -1.0, 0.0),
    "5": (0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
    "6": (0.0, 0.0, 0.0, 0.0, 0.0, -1.0),
}


class PygameKeyboardState:
    """Receive held keys and edge-triggered commands from the pygame helper process."""

    _PROTOCOL_PREFIX = "RJ45_INPUT "
    _VALID_KEYS = frozenset((*ACTION_BY_KEY, "SPACE"))

    def __init__(self, python_executable: Path, helper: Path) -> None:
        child_env = os.environ.copy()
        child_env["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
        for variable in ("PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH"):
            child_env.pop(variable, None)
        self._process = subprocess.Popen(
            [str(python_executable), str(helper)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=child_env,
            bufsize=0,
        )
        if self._process.stdout is None:
            raise RuntimeError("Unable to open the pygame control-window output pipe.")
        os.set_blocking(self._process.stdout.fileno(), False)
        self._line_buffer = ""
        self._pressed: set[str] = set()
        self._reset_requested = False
        self._snapshot_requests = 0
        self._exit_requested = False
        self._ready = False

    def close(self) -> None:
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=2.0)

    def update(self) -> None:
        while True:
            try:
                chunk = os.read(self._process.stdout.fileno(), 65536)
            except BlockingIOError:
                break
            if not chunk:
                break
            self._line_buffer += chunk.decode("utf-8", errors="replace")
        while "\n" in self._line_buffer:
            line, self._line_buffer = self._line_buffer.split("\n", 1)
            self._handle_line(line.strip())
        return_code = self._process.poll()
        if return_code is not None and not self._exit_requested:
            remainder = self._line_buffer.strip()
            if remainder:
                self._handle_line(remainder)
                self._line_buffer = ""
            raise RuntimeError(f"Pygame keyboard window exited unexpectedly with code {return_code}.")

    def _handle_line(self, line: str) -> None:
        if not line:
            return
        if not line.startswith(self._PROTOCOL_PREFIX):
            print(f"[PYGAME] {line}", flush=True)
            return
        try:
            message = json.loads(line[len(self._PROTOCOL_PREFIX) :])
        except json.JSONDecodeError as error:
            raise RuntimeError(f"Malformed pygame keyboard message: {line!r}") from error
        message_type = message.get("type")
        if message_type == "ready":
            self._ready = True
            print(f"[PYGAME] Control window ready (pygame {message.get('pygame_version', '?')}).", flush=True)
        elif message_type == "state":
            pressed = set(message.get("pressed", []))
            unknown = pressed - self._VALID_KEYS
            if unknown:
                raise RuntimeError(f"Pygame keyboard window sent unknown keys: {sorted(unknown)}")
            if pressed != self._pressed:
                held = " ".join(sorted(pressed)) if pressed else "none"
                print(f"[INPUT] held={held}", flush=True)
            self._pressed = pressed
        elif message_type == "command":
            command = message.get("command")
            if command == "reset":
                self._reset_requested = True
            elif command == "snapshot":
                self._snapshot_requests += 1
            elif command == "exit":
                self._exit_requested = True
                self._pressed.clear()
            else:
                raise RuntimeError(f"Pygame keyboard window sent an unknown command: {command!r}")
        elif message_type == "error":
            raise RuntimeError(f"Pygame keyboard window error: {message.get('message')}")
        else:
            raise RuntimeError(f"Pygame keyboard window sent an unknown message type: {message_type!r}")

    def action(self, *, device: str, dtype: torch.dtype, magnitude: float) -> torch.Tensor:
        action = torch.zeros((1, 6), device=device, dtype=dtype)
        if "SPACE" in self._pressed:
            return action
        for key in self._pressed:
            values = ACTION_BY_KEY.get(key)
            if values is not None:
                action[0] += torch.tensor(values, device=device, dtype=dtype)
        return torch.clamp(action * magnitude, -1.0, 1.0)

    def consume_reset(self) -> bool:
        requested = self._reset_requested
        self._reset_requested = False
        return requested

    def consume_snapshot(self) -> bool:
        if self._snapshot_requests == 0:
            return False
        self._snapshot_requests -= 1
        return True

    @property
    def exit_requested(self) -> bool:
        return self._exit_requested

    @property
    def ready(self) -> bool:
        return self._ready


def _list(value: torch.Tensor) -> list[float]:
    return [float(item) for item in value.detach().cpu().tolist()]


def _scalar(value: torch.Tensor) -> float:
    return float(value.detach().cpu().item())


def _socket_root_pose(u) -> tuple[list[float], list[float]]:
    prim_path = "/World/envs/env_0/socket"
    prim = u.scene.stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Socket prim is unavailable: {prim_path}")
    transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    translation = transform.ExtractTranslation()
    rotation = transform.ExtractRotationQuat()
    imaginary = rotation.GetImaginary()
    quat_wxyz = [
        float(rotation.GetReal()),
        float(imaginary[0]),
        float(imaginary[1]),
        float(imaginary[2]),
    ]
    if quat_wxyz[0] < 0.0:
        quat_wxyz = [-component for component in quat_wxyz]
    return [float(translation[0]), float(translation[1]), float(translation[2])], quat_wxyz


def _collect_snapshot(
    u,
    *,
    step: int,
    snapshot_index: int,
    last_reward: float,
    last_terminated: bool,
    last_truncated: bool,
    terminal_success_event: dict[str, object],
) -> dict[str, object]:
    u._update_wrench_buffers()
    plug_pos_batch, plug_quat_batch = u._plug_pose_w()
    task_terms = u._compute_task_terms(plug_pos_batch, plug_quat_batch)
    cavity_terms = u._compute_cavity_terms(plug_pos_batch, plug_quat_batch)
    keypoint_distances = u._compute_keypoint_distances(plug_pos_batch, plug_quat_batch)[0]
    plug_pos = plug_pos_batch[0]
    plug_quat = plug_quat_batch[0]
    socket_target_pos = u._socket_pos_w[0]
    socket_target_quat = u._socket_quat_w[0]
    plug_tip_axis = quat_rotate_wxyz(plug_quat_batch, u._plug_local_axis)[0]
    socket_root_pos, socket_root_quat = _socket_root_pose(u)

    latch_pressed = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    reward_terms = compute_reward_terms(
        keypoint_distance=task_terms["keypoint_distance"],
        axis_error=task_terms["align_deg"],
        insertion_depth=task_terms["insertion_depth"],
        latch_pressed=latch_pressed,
        success=u._last_success,
        action=u.actions,
        force_norm=u._contact_force_norm,
        align_threshold=math.degrees(u.cfg.align_threshold),
        force_limit=u.cfg.force_limit_n,
    )

    plug_minus_target = plug_pos - socket_target_pos
    plug_minus_root = plug_pos - torch.tensor(socket_root_pos, device=u.device, dtype=plug_pos.dtype)
    reward_depth = _scalar(task_terms["insertion_depth"][0])
    depth = _scalar(cavity_terms["insertion_depth"][0])
    lateral = _scalar(cavity_terms["lateral_error"][0])
    align_rad = _scalar(cavity_terms["align_rad"][0])
    align_deg = _scalar(cavity_terms["align_deg"][0])
    ee_velocity = u.robot.data.body_link_vel_w.torch[0, u._plug_body_id, 0:3]
    ee_speed = _scalar(cavity_terms["ee_speed"][0])
    force_w = u._contact_force_w[0]
    force_norm = _scalar(u._contact_force_norm[0])
    aligned_ok = align_rad < float(u.cfg.align_threshold)
    lateral_ok = lateral < float(u.cfg.success_lateral_m)
    depth_ok = depth > float(u.cfg.success_depth_m)
    velocity_ok = ee_speed < float(u.cfg.velocity_tolerance)
    instant_success = depth_ok and lateral_ok and aligned_ok and velocity_ok
    keypoint_distance = _scalar(task_terms["keypoint_distance"][0])

    current_success = bool(u._last_success[0].item())
    latched_terminal_success = bool(terminal_success_event.get("success", False))

    return {
        "schema_version": 2,
        "captured_at": datetime.now().astimezone().isoformat(),
        "snapshot_index": snapshot_index,
        "time_step": int(step),
        "plug_pose_world": {
            "position_m": _list(plug_pos),
            "quaternion_wxyz": _list(plug_quat),
            "tip_axis_world": _list(plug_tip_axis),
            "axis_angle_to_world_neg_z_deg": align_deg,
            "linear_velocity_world_m_s": _list(ee_velocity),
            "linear_speed_m_s": ee_speed,
        },
        "socket_pose_world": {
            "usd_root_prim": "/World/envs/env_0/socket",
            "root_position_m": socket_root_pos,
            "root_quaternion_wxyz": socket_root_quat,
            "reward_target_position_m": _list(socket_target_pos),
            "reward_target_quaternion_wxyz": _list(socket_target_quat),
            "reward_target_note": "keyed mouth center plus configured socket-frame target offset",
            "cavity_entrance_center_m": _list(u._cavity_entrance_center_w[0]),
            "cavity_axis_world": _list(u._cavity_axis_w[0]),
            "cavity_entrance_corners_m": [_list(corner) for corner in u._cavity_corners_w[0]],
        },
        "deltas": {
            "plug_minus_socket_reward_target_m": _list(plug_minus_target),
            "plug_minus_socket_root_m": _list(plug_minus_root),
            "lateral_to_reward_target_mm": lateral * 1000.0,
            "depth_z_mm": _scalar(plug_minus_target[2]) * 1000.0,
            "depth_z_sign_note": "plug_z-target_z: positive above, negative inside",
            "insertion_depth_mm": depth * 1000.0,
            "insertion_depth_sign_note": "cavity convention: negative above, positive inside",
            "lateral_to_cavity_centerline_mm": lateral * 1000.0,
        },
        "reward_inputs": {
            "keypoint_distance_m": keypoint_distance,
            "keypoint_distances_m": _list(keypoint_distances),
            "axis_error_deg": align_deg,
            "insertion_depth_m": reward_depth,
            "latch_pressed": False,
            "success_input": current_success,
            "action": _list(u.actions[0]),
            "force_norm_n": force_norm,
            "align_threshold_deg": math.degrees(float(u.cfg.align_threshold)),
            "force_limit_n": float(u.cfg.force_limit_n),
        },
        "reward_terms": {
            "r_kp": _scalar(reward_terms["r_kp"][0]),
            "r_axis": _scalar(reward_terms["r_axis"][0]),
            "r_depth": _scalar(reward_terms["r_depth"][0]),
            "r_latch": _scalar(reward_terms["r_latch"][0]),
            "r_success": _scalar(reward_terms["r_success"][0]),
            "p_force": _scalar(reward_terms["p_force"][0]),
            "p_action": _scalar(reward_terms["p_action"][0]),
            "p_overshoot": None,
            "total_reward_recomputed": _scalar(reward_terms["total"][0]),
            "last_step_returned_reward": float(last_reward),
            "note": "Recomputed by the production compute_reward_terms function; no overshoot term exists.",
        },
        "reward_masks": {
            "aligned_mask": aligned_ok,
            "depth_mask": depth > 0.0 and aligned_ok,
        },
        "success_criterion": {
            "depth_threshold_m": float(u.cfg.success_depth_m),
            "cavity_depth_usable_m": CAVITY_DEPTH_USABLE_M,
            "lateral_threshold_m": float(u.cfg.success_lateral_m),
            "align_threshold_rad": float(u.cfg.align_threshold),
            "velocity_tolerance_m_s": float(u.cfg.velocity_tolerance),
            "required_hold_steps": int(u.cfg.hold_steps),
            "depth_ok": depth_ok,
            "lateral_ok": lateral_ok,
            "aligned_ok": aligned_ok,
            "velocity_ok": velocity_ok,
            "instant_success": instant_success,
            "hold_counter": int(u.success_counter[0].detach().cpu().item()),
            "success": current_success or latched_terminal_success,
            "current_state_success": current_success,
            "latched_terminal_success": latched_terminal_success,
            "last_step_terminated": bool(last_terminated),
            "last_step_truncated": bool(last_truncated),
        },
        "terminal_success_event": terminal_success_event.copy(),
        "contact": {
            "source": u._contact_source,
            "plug_contact_force_world_n": _list(force_w),
            "magnitude_n": force_norm,
        },
    }


def _print_hud(snapshot: dict[str, object]) -> None:
    plug = snapshot["plug_pose_world"]
    socket = snapshot["socket_pose_world"]
    delta = snapshot["deltas"]
    contact = snapshot["contact"]
    criterion = snapshot["success_criterion"]
    print(
        "[HUD] "
        f"step={snapshot['time_step']} "
        f"plug={tuple(round(v, 6) for v in plug['position_m'])} "
        f"socket_root={tuple(round(v, 6) for v in socket['root_position_m'])} "
        f"socket_target={tuple(round(v, 6) for v in socket['reward_target_position_m'])} "
        f"delta_target_mm={tuple(round(1000.0 * v, 3) for v in delta['plug_minus_socket_reward_target_m'])} "
        f"tip_axis={tuple(round(v, 5) for v in plug['tip_axis_world'])} "
        f"axis={plug['axis_angle_to_world_neg_z_deg']:.3f}deg "
        f"force={contact['magnitude_n']:.3f}N "
        f"success={criterion['success']}",
        flush=True,
    )


def _print_and_save_snapshot(snapshot: dict[str, object], output_path: Path) -> None:
    print("\n=== PROBE SNAPSHOT ===", flush=True)
    print(json.dumps(snapshot, ensure_ascii=False, indent=2), flush=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"=== SNAPSHOT APPENDED: {output_path} ===\n", flush=True)


def _print_controls(u) -> None:
    print("\n[MANUAL PROBE] Keep keyboard focus in the small 'RJ45 Keyboard Control' window.", flush=True)
    print("[MANUAL PROBE] Isaac Lab remains visible for observation; do not type controls in its viewport.", flush=True)
    print("[MANUAL PROBE] Up/Down: world +X/-X | Left/Right: world +Y/-Y", flush=True)
    print("[MANUAL PROBE] PageUp: up +Z | PageDown: down -Z (insertion); use short taps", flush=True)
    print("[MANUAL PROBE] 1/2: world +Rx/-Rx | 3/4: +Ry/-Ry | 5/6: +Rz/-Rz", flush=True)
    print("[MANUAL PROBE] Space: zero action hold | Backspace: reset | Enter: snapshot | Esc: exit", flush=True)
    print(
        f"[MANUAL PROBE] action magnitude={args.action_magnitude:.3f}; "
        f"production scales={u.cfg.action_position_scale:.6f}m, {u.cfg.action_rotation_scale:.6f}rad per action",
        flush=True,
    )


def main() -> None:
    device = args.device or "cuda:0"
    env_cfg = parse_env_cfg(args.task, device=device, num_envs=1)
    # The production eight-second horizon is too short for deliberate human input.
    # Extend only this in-memory probe instance; no production cfg source is edited.
    env_cfg.episode_length_s = float(args.probe_episode_length_s)
    env = gym.make(args.task, cfg=env_cfg)
    keyboard = None
    try:
        env.reset(seed=42)
        u = env.unwrapped
        if u.num_envs != 1 or int(u.cfg.action_space) != 6:
            raise RuntimeError(f"Expected one environment with 6D actions; got {u.num_envs}, {u.cfg.action_space}.")
        keyboard = PygameKeyboardState(args.pygame_python, args.pygame_helper)
        _print_controls(u)

        # DirectRLEnv resets a successful environment inside env.step(), before
        # the caller can inspect the seated pose.  This manual-only wrapper
        # latches the true production success state immediately after
        # _get_dones() and before Isaac Lab performs that automatic reset.
        terminal_success_event: dict[str, object] = {}
        production_get_dones = u._get_dones

        def _get_dones_with_terminal_latch():
            terminated, truncated = production_get_dones()
            if bool(u._last_success[0].item()):
                terminal_plug_pos, terminal_plug_quat = u._plug_pose_w()
                terminal_terms = u._compute_cavity_terms(terminal_plug_pos, terminal_plug_quat)
                terminal_success_event.clear()
                terminal_success_event.update(
                    {
                        "success": True,
                        "common_step": int(u.common_step_counter),
                        "plug_position_m": _list(terminal_plug_pos[0]),
                        "plug_quaternion_wxyz": _list(terminal_plug_quat[0]),
                        "depth_along_cavity_axis_m": _scalar(terminal_terms["insertion_depth"][0]),
                        "lateral_off_axis_m": _scalar(terminal_terms["lateral_error"][0]),
                        "align_deg": _scalar(terminal_terms["align_deg"][0]),
                        "ee_speed_m_s": _scalar(terminal_terms["ee_speed"][0]),
                        "hold_counter": int(u.success_counter[0].detach().cpu().item()),
                        "force_norm_n": _scalar(u._contact_force_norm[0]),
                        "keypoint_distances_m": _list(
                            u._compute_keypoint_distances(terminal_plug_pos, terminal_plug_quat)[0]
                        ),
                        "note": "Latched after production _get_dones and before DirectRLEnv auto-reset.",
                    }
                )
            return terminated, truncated

        u._get_dones = _get_dones_with_terminal_latch

        step = 0
        snapshot_index = 0
        last_reward = 0.0
        last_terminated = False
        last_truncated = False
        while simulation_app.is_running() and not keyboard.exit_requested:
            keyboard.update()
            if keyboard.exit_requested:
                break
            if keyboard.consume_reset():
                env.reset()
                terminal_success_event.clear()
                last_reward = 0.0
                last_terminated = False
                last_truncated = False
                print("[MANUAL PROBE] Reset to PRE_INSERT_POSE_RAD.", flush=True)

            action = keyboard.action(
                device=u.device,
                dtype=u.actions.dtype,
                magnitude=float(args.action_magnitude),
            )
            _, reward, terminated, truncated, _ = env.step(action)
            step += 1
            last_reward = _scalar(reward[0])
            last_terminated = bool(terminated[0].item())
            last_truncated = bool(truncated[0].item())

            if step % int(args.hud_interval) == 0:
                hud = _collect_snapshot(
                    u,
                    step=step,
                    snapshot_index=snapshot_index,
                    last_reward=last_reward,
                    last_terminated=last_terminated,
                    last_truncated=last_truncated,
                    terminal_success_event=terminal_success_event,
                )
                _print_hud(hud)

            while keyboard.consume_snapshot():
                snapshot_index += 1
                snapshot = _collect_snapshot(
                    u,
                    step=step,
                    snapshot_index=snapshot_index,
                    last_reward=last_reward,
                    last_terminated=last_terminated,
                    last_truncated=last_truncated,
                    terminal_success_event=terminal_success_event,
                )
                _print_and_save_snapshot(snapshot, args.snapshot_output)

            if last_terminated:
                if terminal_success_event.get("success", False):
                    print(
                        "[MANUAL PROBE] PRODUCTION SUCCESS captured before auto-reset; press P/Enter to save it.",
                        flush=True,
                    )
                else:
                    print("[MANUAL PROBE] Environment terminated by over-force and auto-reset.", flush=True)
            if last_truncated:
                print("[MANUAL PROBE] Episode timed out and auto-reset; press R before the next attempt.", flush=True)
            if args.max_steps and step >= int(args.max_steps):
                print(f"[MANUAL PROBE] Reached --max-steps={args.max_steps}; exiting smoke run.", flush=True)
                break
    finally:
        if keyboard is not None:
            keyboard.close()
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
