"""RJ45 insertion and extraction driven by simulated joint reaction torques."""

import torch
import warp as wp
from isaaclab_newton.physics import NewtonManager

from .rj45_insert_env import Rj45InsertEnv
from .touch_env import TouchEnv, touch_config


def cycle_config(cfg, n, seed):
    cfg = touch_config(cfg, n, seed)
    cfg.observation_space = 30
    cfg.state_space = 35
    cfg.episode_length_s = 5.5
    return cfg


def estimate(j, tau):
    # Damped least squares, w = (JJ' + eps I)^-1 J tau.
    return torch.linalg.solve(
        j @ j.mT + 1e-7 * torch.eye(6, device=j.device), j @ tau.unsqueeze(-1)
    ).squeeze(-1)


def tension(r, v):
    length = r.norm(dim=-1, keepdim=True).clamp_min(1e-7)
    direction = r / length
    return (
        direction
        * (5 * (length - 0.10) + 0.09 * (v * direction).sum(-1, keepdim=True)).clamp(
            0, 0.25
        )
        * (length > 0.10)
    )


class JointCycle(TouchEnv):
    use_plug_sensor = False
    compensate = False
    moment_gain = 0.0
    direct_mask = None
    admittance_mask = None
    columns = (
        "insert",
        "cycle",
        "overload",
        "bottom",
        "timeout",
        "probes",
        "peak_N",
        "peak_cable_N",
        "peak_tau_Nm",
        "best_mm",
        "end_mm",
        "steps",
        "seated_step",
        "clear_step",
    )

    def __init__(
        self, cfg, offset_mm=1.2, mode="impedance", cable=1.0, mask=False, residual=True
    ):
        super().__init__(cfg, offset_mm)
        solver = NewtonManager._solver
        self.reaction = wp.to_torch(solver.mjw_data.qfrc_constraint)
        assert self.reaction.shape == (self.num_envs, 7)
        assert all(
            solver.mj_model.joint(i).name.endswith(f"joint_{i + 1}") for i in range(7)
        )
        self.mode, self.cable, self.mask, self.residual = mode, cable, mask, residual
        self.buffers = {}
        for key in (
            "phase",
            "probes",
            "dwell",
            "peak_tau",
            "peak_cable",
            "peak",
            "clear",
            "seated",
            "withdraw",
            "advance",
        ):
            self.buffers[key] = torch.zeros_like(self.best)
        for key in ("mid", "midvel", "anchor", "adm", "admvel", "tail_prev"):
            self.buffers[key] = torch.zeros_like(self.command)
        for key, n in [
            ("bias", 6),
            ("load", 6),
            ("event", 6),
            ("tau", 7),
            ("pull", 7),
            ("drag", 7),
        ]:
            self.buffers[key] = torch.zeros(self.num_envs, n, device=self.device)
        self.__dict__.update(self.buffers)
        self.dir = torch.zeros_like(self.command)
        self.attachment = torch.tensor([0.0, 0.0, 0.025], device=self.device).expand_as(
            self.command
        )
        self.gravity = torch.tensor([0.0, 0.0, -9.81], device=self.device)
        self._joint_kp_runtime_scale = 0.8 if mode == "impedance" else 1.0
        self._joint_kd_runtime_scale = self._joint_kp_runtime_scale**0.5

    def _reset_idx(self, ids):
        if ids is None:
            ids = self.robot._ALL_INDICES
        super()._reset_idx(ids)
        for buf in self.buffers.values():
            buf[ids] = 0
        angle, span = torch.rand(2, len(ids), device=self.device)
        angle = angle * 6.2831853
        self.dir[ids] = torch.stack((angle.cos(), angle.sin(), angle * 0), 1) * (
            0.194 + 0.012 * span[:, None]
        )

    def _apply_action(self):
        super()._apply_action()
        motor = self._last_arm_effort
        if self.compensate:
            motor = (motor - self.drag).clamp(-self._effort_limit, self._effort_limit)
            self.robot.set_joint_effort_target_index(
                target=motor, joint_ids=self._arm_joint_ids
            )
        if not self.cable:
            return
        # Two compliant spans with a free 2 g node and fixed far end, integrated
        # at the 240 Hz arm-control substeps. Attachment is nominally upright.
        dt = self.cfg.sim.dt
        tail = self._plug_pose_w()[0] + self.attachment
        v = (tail - self.tail_prev) / dt
        self.tail_prev.copy_(tail)
        force = tension(self.mid - tail, self.midvel - v)
        far = tension(self.anchor - self.mid, -self.midvel)
        self.midvel.add_(dt * ((far - force) / 0.002 + self.gravity - 3 * self.midvel))
        self.mid.add_(dt * self.midvel)
        force = force * self.cable
        if hasattr(self,"tension"):
            self.tension.copy_(force.norm(dim=1))
        self.peak_cable.copy_(torch.maximum(self.peak_cable, force.norm(dim=1)))
        wrench = torch.cat((force, torch.linalg.cross(self.attachment, force)), 1)
        self.pull.copy_((self._ee_jacobian().mT @ wrench.unsqueeze(-1)).squeeze(-1))
        effort = (motor + self.pull).clamp(-self._effort_limit, self._effort_limit)
        self.pull.copy_(effort - motor)
        self.robot.set_joint_effort_target_index(
            target=effort, joint_ids=self._arm_joint_ids
        )

    def _update_wrench_buffers(self):
        # Only generalized forces. No sensor forces, contact point or pad data.
        self.tau.copy_(self.reaction + self.pull)
        wrench = estimate(self._ee_jacobian(), self.tau)
        self._contact_force_norm.copy_(wrench[:, :3].norm(dim=1))
        self.peak.copy_(torch.maximum(self.peak, self._contact_force_norm))
        self.peak_tau.copy_(torch.maximum(self.peak_tau, self.tau.abs().amax(1)))
        self.bias.lerp_(wrench, 0.25 * (self.episode_length_buf < 12).float()[:, None])
        self.load.copy_(wrench - self.bias)
        if self.compensate and not self.mask:
            # Track low, slowly varying joint loads; freeze during impacts.
            quiet = (wrench[:, 2].abs() < 0.028) & (self._contact_force_norm < 0.09)
            self.drag.lerp_(self.tau.clamp(-0.04, 0.04), 0.32 * quiet.float()[:, None])
        if self.moment_gain:
            # Follow slowly changing external loads only during free approach.
            quiet = (
                (self.load[:, 2].abs() < 0.025) & (self.phase == 0) & (self.dwell == 0)
            )
            self.bias.lerp_(wrench, 0.22 * quiet[:, None])
        if self.mask:
            self.load.zero_()
            self.tau.zero_()

    def _pre_physics_step(self, actions):
        self.command.copy_(actions.clamp(-1, 1))
        pos, quat = self._plug_pose_w()
        first = self.episode_length_buf == 0
        self._pose_target_quat[first] = quat[first]
        reset = first | (self.phase == 18) | (self.dwell == 1)
        self._pose_target_pos[reset] = pos[reset]
        self._ema_actions[reset] = 0
        move = torch.zeros_like(self.actions)
        probing = self.phase > 0
        search = probing & (self.phase <= 14)
        pulling = self.dwell >= 18
        if hasattr(self,"released"):
            pulling &= self.released
        if self.residual:
            move[:, :2] = 0.42 * self.command[:, :2] * search[:, None]
            if self.moment_gain:
                # A push upward on the +X edge gives a negative My. Retreat
                # from that edge during unloading, then let the policy refine.
                direction = torch.stack((self.event[:, 4], -self.event[:, 3]), 1)
                correction = direction / self.event[:, 2:3].clamp_min(0.048)
                move[:, :2] += (
                    self.moment_gain
                    * (correction * 100).clamp(-0.8, 0.8)
                    * search[:, None]
                )
            z = torch.where(
                self.phase > 12,
                0.68,
                torch.where(probing, 0.0, -0.57 + 0.32 * self.command[:, 2]),
            )
            z = torch.where(self.dwell > 0, 0.0, z)
            move[:, 2] = torch.where(pulling, 0.72 + 0.26 * self.command[:, 2], z)
            move[:, :2] += pulling[:, None] * 0.012 * self.command[:, :2]
        else:
            move[:, :3] = self.command
        if self.direct_mask is not None:
            move[:, :3] = torch.where(self.direct_mask, self.command, move[:, :3])
        if self.mode == "admittance" or self.admittance_mask is not None:
            # M x'' + D x' + K x = F, semi-implicit integration. Apply increments.
            dt = self.step_dt
            self.admvel.add_(
                dt * (self.load[:, :3] - 22 * self.admvel - 500 * self.adm) / 0.6
            ).clamp_(-0.006, 0.006)
            new = (self.adm + dt * self.admvel).clamp(-0.0004, 0.0004)
            if self.admittance_mask is not None:
                new = new * self.admittance_mask
            move[:, :3] += (new - self.adm) / self.cfg.action_position_scale
            self.adm.copy_(new)
        self.phase.sub_(1).clamp_min_(0)
        Rj45InsertEnv._pre_physics_step(self, move)

    def _get_dones(self):
        _, timeout = super()._get_dones()
        return self._finish_cycle(timeout)

    def _finish_cycle(self, timeout):
        down = self.origin[:, 2] - self._plug_pose_w()[0][:, 2]
        # Proprioceptive stroke drives the dwell and withdrawal, never success GT.
        self.dwell.add_(((down > 0.01125) | (self.dwell > 0)).float())
        hit = (
            (self.load[:, 2] > 0.048)
            & (down < 0.004)
            & (self.phase == 0)
            & (self.dwell == 0)
        )
        self.event[hit] = self.load[hit]
        self.phase[hit] = 18
        self.probes.add_(hit.float())
        fail = self._last_over_force | self._last_through_bottom
        seated = self._last_success & ~fail
        self.advance.copy_((seated & (self.seated == 0)).float())
        self.seated.copy_(
            torch.where(self.advance > 0, self.episode_length_buf, self.seated)
        )
        free = (self.seated > 0) & (self._last_insertion_depth < -0.002) & ~fail
        self.clear.copy_(torch.where(free, self.clear + 1, 0.0))
        self._last_success.copy_(self.clear >= 3)
        self._last_timeout.copy_(timeout & ~fail & ~self._last_success)
        return fail | self._last_success, self._last_timeout

    def _get_rewards(self):
        depth = self._last_insertion_depth
        lat = self._last_lateral_error * 1000
        progress = torch.where(
            self._last_in_bounds_xy, (depth.clamp(max=0.009) - self.best).relu(), 0.0
        )
        self.best.add_(progress)
        out = torch.where(
            self.seated > 0,
            ((0.009 - depth).clamp(max=0.011) - self.withdraw).relu(),
            0.0,
        )
        self.withdraw.add_(out)
        return (
            1500 * progress
            + 750 * out
            + 14 * self.advance
            + 20 * self._last_success
            - 0.012
            - 0.02 * lat.clamp(max=5) * (self.seated == 0)
            - 0.003 * self.command.square().sum(1)
            - 0.05 * (self._contact_force_norm - 0.5).relu().square().clamp(max=25)
            - 12 * (self._last_over_force | self._last_through_bottom)
        )

    def _get_observations(self):
        pos, quat = self._plug_pose_w()
        first = self.episode_length_buf == 0
        self.origin[first] = pos[first]
        self.prev_pos[first] = pos[first]
        self.tail_prev[first] = pos[first] + self.attachment[first]
        self.mid[first] = self.tail_prev[first] + 0.5 * self.dir[first]
        self.anchor[first] = self.tail_prev[first] + self.dir[first]
        gain = pos.new_tensor([5.0, 5.0, 5.0, 800.0, 800.0, 800.0])
        actor = torch.cat(
            (
                (pos - self.origin) * 200.0,
                (pos - self.prev_pos) * 3000.0,
                self.command,
                self.tau * 20,
                self.load * gain,
                self.event * gain,
                self.phase[:, None] / 18,
                self.dwell[:, None].clamp(max=18) / 18,
            ),
            1,
        ).clamp(-5, 5)
        self.prev_pos.copy_(pos)
        terms = self._compute_cavity_terms(pos, quat)
        critic = torch.cat(
            (
                actor,
                terms["lateral_components"] * 1000,
                terms["insertion_depth"][:, None] * 200,
                terms["align_rad"][:, None],
                (self.seated > 0).float()[:, None],
            ),
            1,
        )
        return {"policy": actor, "critic": critic}

    def _log_completed_episode_metrics(self, ids):
        ids = ids[self.episode_length_buf[ids] > 0]
        if not len(ids):
            return
        rows = torch.stack(
            (
                self.seated > 0,
                self._last_success,
                self._last_over_force,
                self._last_through_bottom,
                self._last_timeout,
                self.probes,
                self.peak,
                self.peak_cable,
                self.peak_tau,
                self.best * 1000,
                self._last_insertion_depth * 1000,
                self.episode_length_buf,
                self.seated,
                self.episode_length_buf * self._last_success,
            ),
            1,
        )
        self.results.extend(rows[ids].cpu().tolist())
        self.episode_ids.extend(ids.cpu().tolist())
