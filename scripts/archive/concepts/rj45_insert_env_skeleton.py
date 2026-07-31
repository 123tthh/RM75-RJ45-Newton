#!/usr/bin/env python3
# ruff: noqa
"""Stage A state-based RL environment skeleton for RJ45 insertion (RM75-6F, Newton/MJWarp).

This is a SKELETON to iterate on, built from PLAN_B section 3. It encodes the
architecture (asymmetric actor-critic, task-space OSC + null-space, keypoint reward,
curriculum) and the hard-won Phase-0 lessons. Blanks that need your asset / Isaac Lab
version specifics are marked `# TODO(asset)` / `# TODO(newton)`.

===================================================================================
THREE LESSONS BAKED IN (from Phase-0 debugging)
===================================================================================
LESSON 1 — "arm moves too fast": actions are small (mm/deg per step), OSC adds
    critical damping, actions are EMA-smoothed, and joint velocity is clamped.
    See ActionCfg + _apply_osc(). Tune `action_scale`, `osc_damping`, `action_ema`.

LESSON 2 — insertion is along WORLD -Z (socket mouth faces +Z / up). The plug tip
    and the arm's last joint travel -Z to seat. See INSERTION_AXIS_W.

LESSON 3 — the insertion direction is anchored in the WORLD frame, NOT derived from
    the socket prim's authored rotation. Reason: re-placing / nudging the socket in
    the GUI can flip its authored quaternion, which previously flipped a socket-local
    mouth axis and reversed the insertion direction. World -Z is invariant to where
    the socket is moved. The socket is used ONLY for its POSITION here.
    If you ever mount the socket non-vertically, change INSERTION_AXIS_W explicitly
    and keep it world-anchored; do not read it back from socket_rot.
===================================================================================
"""

from __future__ import annotations

import math
import torch

# --- Isaac Lab imports (DirectRLEnv API). Adjust to your isaaclab version. ---
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass


# =====================================================================================
# World-anchored geometry constants (LESSON 2 & 3)
# =====================================================================================
# Direction the plug travels to seat into the socket, in WORLD frame. Do NOT recompute
# this from socket_rot — that is exactly what made the direction flip on socket moves.
INSERTION_AXIS_W = (0.0, 0.0, -1.0)          # world -Z (down, into an upward-facing mouth)
MOUTH_AXIS_W = (0.0, 0.0, 1.0)               # world +Z (out of the mouth)

ARM_JOINT_NAMES = tuple(f"joint_{i}" for i in range(1, 8))
J7_INDEX = 6                                 # J7 is near-continuous (+-360): encode as sin/cos


# =====================================================================================
# Config
# =====================================================================================
@configclass
class Rj45SceneCfg(InteractiveSceneCfg):
    """Scene: RM75-6F (plug welded via fixed joint) + fixed socket. Newton/MJWarp."""

    # TODO(asset): point usd_path at the combined RM75-6F + EG2-4C2 + rj45_plug asset.
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/RM75",
        spawn=sim_utils.UsdFileCfg(
            usd_path="/home/gtk/rj45_newton_insertion/assets/robot/rm75_6f/rm75_6f.usd",
            activate_contact_sensors=True,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            # Non-singular seed pose (cond(J) ~ 16). RL reset perturbs around this.
            joint_pos={
                "joint_1": 0.0, "joint_2": 0.9, "joint_3": 0.0, "joint_4": -1.4,
                "joint_5": 0.0, "joint_6": 0.6, "joint_7": 0.0,
            },
        ),
        # LESSON 1 — high damping / moderate stiffness so the servo does not overshoot
        # or whip. These are the Newton MjcActuator equivalents; if you switch to OSC
        # torque control (recommended, see _apply_osc), these become the fallback/limit
        # drive, not the primary controller.
        actuators={
            "arm": sim_utils.ActuatorBaseCfg  # placeholder type; use ImplicitActuatorCfg in isaaclab
            if False else __import__("isaaclab.actuators", fromlist=["ImplicitActuatorCfg"]).ImplicitActuatorCfg(
                joint_names_expr=["joint_[1-7]"],
                stiffness=800.0,     # TODO(tune): moderate stiffness
                damping=80.0,        # TODO(tune): high damping (LESSON 1: kill fast motion)
                effort_limit=60.0,   # match datasheet per-joint (J1/2 60, J3/4 30, J5/6/7 10)
                velocity_limit=1.5,  # rad/s cap (LESSON 1)
            ),
            # Gripper is locked in Phase A (plug already welded); keep it stiff.
            "gripper": __import__("isaaclab.actuators", fromlist=["ImplicitActuatorCfg"]).ImplicitActuatorCfg(
                joint_names_expr=["EG2_4C2_.*"],
                stiffness=400.0,
                damping=40.0,
            ),
        },
    )

    # Socket is fixed (kinematic). POSITION is used; orientation is NOT trusted for the
    # insertion axis (LESSON 3).
    socket: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/socket",
        spawn=sim_utils.UsdFileCfg(
            usd_path="/home/gtk/rj45_newton_insertion/assets/socket/socket.usd",  # TODO(asset)
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, -0.5, 0.783)),  # y moved to -0.5
    )


@configclass
class Rj45InsertEnvCfg(DirectRLEnvCfg):
    # --- run/sim ---
    decimation: int = 2
    episode_length_s: float = 8.0
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 120.0,
        # TODO(newton): select the Newton/MJWarp physics backend here per your Isaac Lab
        # Arena config. The nconmax / contact-overflow warning from Phase 0 lives at the
        # sim/contact level — raise nconmax and simplify the plug/socket collision mesh,
        # do NOT try to fix it in the controller or reward.
        render_interval=2,
    )
    scene: Rj45SceneCfg = Rj45SceneCfg(num_envs=16, env_spacing=2.0)  # start at 16 for debug

    # --- action / observation spaces ---
    # action: 6-DOF EE delta (dx,dy,dz, droll,dpitch,dyaw) in world/task frame.
    action_space: int = 6
    # actor obs = 40 (proprio w/ J7 sin/cos -> 8, EE pose 7, wrench 6, socket pose+noise 7,
    #              rel plug->socket 3, prev action 6, misc 3). Adjust to your exact layout.
    observation_space: int = 40
    # critic obs = 65 (actor 40 + privileged: true socket pose 7, true wrench 6, contact 1,
    #                  keypoint dists, curriculum level, etc). asymmetric AC.
    state_space: int = 65

    # --- controller / LESSON 1 damping ---
    action_scale_pos: float = 0.005      # m per step  (small!)
    action_scale_rot: float = 0.030      # rad per step (~1.7 deg)
    action_ema: float = 0.3              # EMA smoothing of actions (0=frozen, 1=raw). Damps jerk.
    osc_stiffness_pos: float = 800.0     # task-space impedance
    osc_stiffness_rot: float = 60.0
    osc_damping_ratio: float = 1.0       # 1.0 = critical damping (LESSON 1)
    null_space_gain: float = 5.0         # pull redundancy toward q_center (J7 center=0)

    # --- reward scales (PLAN_B 3) ---
    rew_keypoint: float = 1.0            # dense keypoint distance (main signal)
    rew_axis_align: float = 0.5          # exp(-k*angle) toward -Z
    rew_depth: float = 1.0               # insertion depth, gated by alignment mask
    rew_success: float = 10.0
    pen_action_l2: float = 0.01
    pen_overforce: float = 0.02          # force threshold 30 N
    force_threshold: float = 30.0        # N
    torque_threshold: float = 3.0        # N*m

    # --- success v1: deep & aligned & stable & hold ---
    success_depth_m: float = 0.008       # seated depth along -Z
    success_lateral_m: float = 0.002     # lateral tolerance
    success_align_deg: float = 5.0
    success_hold_steps: int = 15

    # --- curriculum: socket-relative randomization 0 -> +-5mm ---
    # Implemented as randomizing the ROBOT initial pose (== random relative pose), which
    # resets faster/more stably than moving the socket (IndustReal trick, PLAN_B 2.3).
    curriculum_levels_m: tuple = (0.000, 0.001, 0.002, 0.003, 0.004, 0.005)
    curriculum_promote_success_rate: float = 0.6

    # --- observation noise so the actor never sees perfect GT (PLAN_B 2.3) ---
    # sized to future camera precision (D435 ~ +-2mm @ 0.5m, ~ +-1deg)
    socket_pos_noise_m: float = 0.002
    socket_rot_noise_deg: float = 1.0

    # --- wrench estimate (single-source wrist FTS + EMA) ---
    wrench_ema: float = 0.3


# =====================================================================================
# Environment
# =====================================================================================
class Rj45InsertEnv(DirectRLEnv):
    cfg: Rj45InsertEnvCfg

    def __init__(self, cfg: Rj45InsertEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        dev = self.device

        self._insertion_axis_w = torch.tensor(INSERTION_AXIS_W, device=dev).view(1, 3)  # (1,3) world -Z
        self._prev_action = torch.zeros(self.num_envs, self.cfg.action_space, device=dev)
        self._ema_action = torch.zeros_like(self._prev_action)
        self._wrench_ema = torch.zeros(self.num_envs, 6, device=dev)
        self._hold_counter = torch.zeros(self.num_envs, device=dev, dtype=torch.long)
        self._curr_level = torch.zeros(self.num_envs, device=dev, dtype=torch.long)

        # cache arm joint indices
        self._arm_ids, _ = self._robot.find_joints([f"joint_{i}" for i in range(1, 8)])
        self._q_center = torch.zeros(self.num_envs, 7, device=dev)  # null-space target (J7 center=0)

    # ---------------------------------------------------------------- scene
    def _setup_scene(self):
        self._robot = Articulation(self.cfg.scene.robot)
        self._socket = RigidObject(self.cfg.scene.socket)
        self.scene.articulations["robot"] = self._robot
        self.scene.rigid_objects["socket"] = self._socket
        # TODO(asset): if you add a wrist F/T sensor prim, register a ContactSensor /
        # ForceSensor here and read it in _read_wrench().
        self.scene.clone_environments(copy_from_source=False)

    # ---------------------------------------------------------------- action
    def _pre_physics_step(self, action: torch.Tensor):
        action = torch.clamp(action, -1.0, 1.0)
        # LESSON 1: EMA-smooth the raw policy action to damp jerky/fast commands.
        self._ema_action = self.cfg.action_ema * action + (1.0 - self.cfg.action_ema) * self._ema_action
        self._processed_action = self._ema_action
        self._prev_action = action

    def _apply_action(self):
        a = self._processed_action
        # scale to a small task-space delta twist (LESSON 1: small per-step)
        dpos = a[:, 0:3] * self.cfg.action_scale_pos
        drot = a[:, 3:6] * self.cfg.action_scale_rot
        target_twist = torch.cat([dpos, drot], dim=-1)              # (N,6) desired EE delta this step
        tau = self._apply_osc(target_twist)                         # (N,7) joint torques
        # TODO(newton): apply computed torques. On Newton/MJWarp confirm the actuator
        # supports effort/torque mode; otherwise fall back to a position target =
        # q + J_pinv @ target_twist and rely on the damped drive above.
        self._robot.set_joint_effort_target(tau, joint_ids=self._arm_ids)

    def _apply_osc(self, target_twist: torch.Tensor) -> torch.Tensor:
        """Task-space operational-space impedance with null-space + gravity comp.

        LESSON 1: critical damping (osc_damping_ratio=1) prevents the whip/overspeed.
        Redundancy (7-DOF for 6-DOF task) resolved by pulling q toward q_center.
        This is a SKELETON: fill J, M, gravity from the articulation view.
        """
        N, dev = self.num_envs, self.device
        # --- kinematics/dynamics from the articulation (TODO(newton): exact getters) ---
        J = self._compute_ee_jacobian()          # (N,6,7) world twist Jacobian of the PLUG frame
        q = self._robot.data.joint_pos[:, self._arm_ids]     # (N,7)
        qd = self._robot.data.joint_vel[:, self._arm_ids]    # (N,7)
        ee_vel = torch.bmm(J, qd.unsqueeze(-1)).squeeze(-1)  # (N,6) current EE twist

        # impedance gains
        kp = torch.tensor(
            [self.cfg.osc_stiffness_pos] * 3 + [self.cfg.osc_stiffness_rot] * 3, device=dev
        ).view(1, 6)
        kd = 2.0 * self.cfg.osc_damping_ratio * torch.sqrt(kp)     # critical damping (LESSON 1)

        # desired wrench: pull toward the commanded delta, damp current velocity
        wrench = kp * target_twist - kd * ee_vel                   # (N,6)

        # map to joint torques: tau = J^T wrench  (+ null-space + gravity comp)
        tau_task = torch.bmm(J.transpose(1, 2), wrench.unsqueeze(-1)).squeeze(-1)  # (N,7)

        # null-space posture: q_null = Knull*(q_center - q), projected by (I - J^# J)
        Jpinv = self._damped_pinv(J)                              # (N,7,6)
        null_proj = torch.eye(7, device=dev).unsqueeze(0) - torch.bmm(Jpinv, J)   # (N,7,7)
        q_null = self.cfg.null_space_gain * (self._q_center - q)  # (N,7)
        tau_null = torch.bmm(null_proj, q_null.unsqueeze(-1)).squeeze(-1)

        tau_gravity = self._compute_gravity_comp()                # (N,7) TODO(newton)
        return tau_task + tau_null + tau_gravity

    # ---------------------------------------------------------------- observations
    def _get_observations(self) -> dict:
        # --- proprio (LESSON: J7 sin/cos so policy doesn't break at +-180) ---
        q = self._robot.data.joint_pos[:, self._arm_ids]          # (N,7)
        q_enc = self._encode_joints(q)                            # (N,8): j1..j6, sin(j7), cos(j7)
        ee_pos, ee_quat = self._plug_pose_w()                     # (N,3),(N,4)
        wrench = self._read_wrench()                              # (N,6) EMA-filtered wrist FTS

        socket_pos_gt = self._socket.data.root_pos_w - self.scene.env_origins
        # actor sees socket pose + noise (so vision swap-in in Phase B is ~zero-adapt)
        socket_pos_obs = socket_pos_gt + torch.randn_like(socket_pos_gt) * self.cfg.socket_pos_noise_m
        socket_rot_obs = self._noisy_socket_quat()

        rel = socket_pos_obs - (ee_pos)                           # plug->socket, actor (noisy)
        actor_obs = torch.cat(
            [q_enc, ee_pos, ee_quat, wrench, socket_pos_obs, socket_rot_obs, rel, self._prev_action],
            dim=-1,
        )  # -> pad/trim to cfg.observation_space

        # critic sees privileged, noise-free GT + contact + keypoint dists (asymmetric AC)
        rel_gt = socket_pos_gt - ee_pos
        kp_dist = self._keypoint_distance(ee_pos, ee_quat, socket_pos_gt)   # (N,K)
        critic_obs = torch.cat(
            [actor_obs, socket_pos_gt, rel_gt, kp_dist, self._curr_level.float().unsqueeze(-1)],
            dim=-1,
        )
        return {"policy": actor_obs, "critic": critic_obs}

    # ---------------------------------------------------------------- reward
    def _get_rewards(self) -> torch.Tensor:
        ee_pos, ee_quat = self._plug_pose_w()
        socket_pos = self._socket.data.root_pos_w - self.scene.env_origins
        wrench = self._read_wrench()

        # keypoint distance (dense main signal)
        kp = self._keypoint_distance(ee_pos, ee_quat, socket_pos)      # (N,K)
        r_kp = self.cfg.rew_keypoint * torch.exp(-5.0 * kp.mean(dim=-1))

        # axis alignment: plug tip axis vs world -Z insertion axis
        tip_w = self._plug_tip_axis_w(ee_quat)                        # (N,3)
        cos_align = (tip_w * self._insertion_axis_w).sum(-1)         # want -> 1
        align_deg = torch.rad2deg(torch.acos(cos_align.clamp(-1, 1)))
        r_axis = self.cfg.rew_axis_align * torch.exp(-align_deg / 15.0)
        aligned_mask = (align_deg < self.cfg.success_align_deg).float()

        # insertion depth along -Z, gated by alignment (don't reward depth while cocked)
        depth = self._insertion_depth(ee_pos, socket_pos)            # (N,) meters seated along -Z
        r_depth = self.cfg.rew_depth * aligned_mask * depth.clamp(min=0.0)

        # penalties
        f = torch.linalg.norm(wrench[:, 0:3], dim=-1)
        p_force = self.cfg.pen_overforce * (f > self.cfg.force_threshold).float() * (f - self.cfg.force_threshold).clamp(min=0)
        p_action = self.cfg.pen_action_l2 * (self._prev_action ** 2).sum(-1)

        success = self._success_mask(ee_pos, socket_pos, align_deg, depth)
        r_success = self.cfg.rew_success * success.float()

        return r_kp + r_axis + r_depth + r_success - p_force - p_action

    # ---------------------------------------------------------------- dones
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        ee_pos, ee_quat = self._plug_pose_w()
        socket_pos = self._socket.data.root_pos_w - self.scene.env_origins
        tip_w = self._plug_tip_axis_w(ee_quat)
        align_deg = torch.rad2deg(torch.acos((tip_w * self._insertion_axis_w).sum(-1).clamp(-1, 1)))
        depth = self._insertion_depth(ee_pos, socket_pos)

        success = self._success_mask(ee_pos, socket_pos, align_deg, depth)
        # hold: success must persist success_hold_steps (stable seated)
        self._hold_counter = torch.where(success, self._hold_counter + 1, torch.zeros_like(self._hold_counter))
        seated = self._hold_counter >= self.cfg.success_hold_steps

        f = torch.linalg.norm(self._read_wrench()[:, 0:3], dim=-1)
        over_force = f > (2.0 * self.cfg.force_threshold)            # hard safety
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        terminated = seated | over_force
        return terminated, timeout

    # ---------------------------------------------------------------- reset
    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        super()._reset_idx(env_ids)

        # curriculum: randomize ROBOT init pose within +-level (== random relative pose).
        # socket stays fixed -> faster, more stable resets (IndustReal / PLAN_B 2.3).
        level_m = torch.tensor(self.cfg.curriculum_levels_m, device=self.device)[self._curr_level[env_ids]]
        default_q = self._robot.data.default_joint_pos[env_ids]
        # TODO(asset): convert a +-level_m Cartesian jitter into a joint jitter via IK, or
        # apply a small joint-space jitter that maps to ~level_m at the plug. Placeholder:
        jitter = (torch.rand_like(default_q) - 0.5) * (level_m.unsqueeze(-1) * 2.0)
        q = default_q + jitter
        self._robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)

        self._ema_action[env_ids] = 0.0
        self._prev_action[env_ids] = 0.0
        self._wrench_ema[env_ids] = 0.0
        self._hold_counter[env_ids] = 0

    # ================================================================ helpers (fill in)
    def _encode_joints(self, q):
        j = q[:, :6]
        j7 = q[:, 6:7]
        return torch.cat([j, torch.sin(j7), torch.cos(j7)], dim=-1)      # (N,8)

    def _plug_pose_w(self):
        # TODO(asset): return the PLUG frame world pose (pos (N,3), quat (N,4)).
        # Use the rj45_plug body pose from the articulation (fixed child of link_7/EG2_4C2).
        raise NotImplementedError

    def _plug_tip_axis_w(self, ee_quat):
        # plug physical insertion/tip axis in world. TODO(asset): pick the plug-local axis
        # that is the tip (Phase-0 coord read: confirm which local axis); rotate by ee_quat.
        raise NotImplementedError

    def _compute_ee_jacobian(self):
        # (N,6,7) world-twist Jacobian of the plug frame. On Newton the runtime Jacobian is
        # unavailable (6.0.1); use the analytic geometric Jacobian (z_i x (p_ee-p_i); z_i)
        # ported from 06_ee_delta_check1.analytic_plug_jacobian, batched over envs.
        raise NotImplementedError

    def _compute_gravity_comp(self):
        # (N,7) gravity-compensation torque. CRITICAL for LESSON 1: without it, joint_2/4
        # sag and the servo has steady-state creep (the 27.8-deg ready-pose miss in Phase 0).
        raise NotImplementedError

    def _read_wrench(self):
        # single-source wrist FTS + EMA (PLAN_B 3). RM75-6F has no joint torque sensors.
        raw = torch.zeros(self.num_envs, 6, device=self.device)          # TODO(asset)
        self._wrench_ema = self.cfg.wrench_ema * raw + (1 - self.cfg.wrench_ema) * self._wrench_ema
        return self._wrench_ema

    def _noisy_socket_quat(self):
        q = self._socket.data.root_quat_w
        # TODO: add small-angle rot noise ~ socket_rot_noise_deg. Placeholder passthrough.
        return q

    def _keypoint_distance(self, ee_pos, ee_quat, socket_pos):
        # K keypoints on plug vs their target on the socket, targets offset along world -Z.
        # TODO(asset): define plug keypoints + socket targets; return (N,K).
        raise NotImplementedError

    def _insertion_depth(self, ee_pos, socket_pos):
        # seated depth measured along +MOUTH (world +Z is out; depth = how far below the
        # mouth plane the plug tip is) = dot(socket_pos - plug_tip, MOUTH_AXIS_W).
        mouth = torch.tensor(MOUTH_AXIS_W, device=self.device).view(1, 3)
        return ((socket_pos - ee_pos) * mouth).sum(-1)

    def _success_mask(self, ee_pos, socket_pos, align_deg, depth):
        lateral = torch.linalg.norm((socket_pos - ee_pos)[:, :2], dim=-1)   # x,y lateral (mouth is +Z)
        return (
            (depth > self.cfg.success_depth_m)
            & (lateral < self.cfg.success_lateral_m)
            & (align_deg < self.cfg.success_align_deg)
        )

    def _damped_pinv(self, J, lam: float = 1e-3):
        Jt = J.transpose(1, 2)
        m = J.shape[1]
        eye = torch.eye(m, device=J.device).unsqueeze(0)
        return torch.bmm(Jt, torch.linalg.inv(torch.bmm(J, Jt) + lam * eye))
