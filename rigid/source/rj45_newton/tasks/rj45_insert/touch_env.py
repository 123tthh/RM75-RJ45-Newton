"""Force-guided insertion. No socket coordinates enter the policy or controller."""

import torch

from .rj45_insert_env import Rj45InsertEnv


def touch_config(cfg, n, seed):
    cfg.seed = seed
    cfg.scene.num_envs = n
    cfg.sim.physics.use_cuda_graph = True
    cfg.action_space = 3
    cfg.observation_space = 18
    cfg.state_space = 23
    cfg.insertion_lateral_constraint_enabled = False
    cfg.action_position_scale = 0.00032
    cfg.action_rotation_scale = 0.0
    cfg.leash_pos_m = 0.0013
    cfg.action_ema = 0.45
    cfg.episode_length_s = 3.2
    cfg.force_limit_n = 2.5  # Parent stops at twice this value.
    return cfg


class TouchEnv(Rj45InsertEnv):
    def __init__(self, cfg, offset_mm=1.2, blind=False):
        super().__init__(cfg)
        self.offset_mm = offset_mm
        self.blind = blind
        self.command = torch.zeros(self.num_envs, 3, device=self.device)
        self.origin = torch.zeros_like(self.command)
        self.prev_pos = torch.zeros_like(self.command)
        self.last_force = torch.zeros_like(self.command)
        self.seen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.lip = self.seen.clone()
        self.best = torch.zeros_like(self._last_insertion_depth)
        self.max_force = torch.zeros_like(self.best)
        self.results = []
        self.episode_ids = []
        self.initial_map = None
        self.trace = None

    def calibrate(self):
        # A fixed linearization at the nominal arm pose, used for reset only.
        super().reset()
        self.initial_map = torch.linalg.pinv(self._ee_jacobian()[0])[:, :3].clone()
        if not torch.isfinite(self.initial_map).all() or self.initial_map.norm() < 1:
            raise RuntimeError("Missing arm Jacobian for randomized reset")

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        if self.initial_map is not None:
            delta = torch.rand(len(env_ids), 3, device=self.device) * 2 - 1
            delta[:, :2] *= self.offset_mm * 0.001
            delta[:, 1] -= 0.0006
            delta[:, 2] = -0.0075 + 0.00035 * delta[:, 2]
            q = self.robot.data.default_joint_pos.torch[env_ids].clone()
            q[:, self._arm_joint_ids] += delta @ self.initial_map.T
            self.robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
            self._joint_pos_target[env_ids] = q[:, self._arm_joint_ids]
        for buf in (
            self.command,
            self.actions,
            self.last_force,
            self.best,
            self.max_force,
            self.seen,
            self.lip,
        ):
            buf[env_ids] = 0

    def _log_completed_episode_metrics(self, env_ids):
        # Record one row per completed episode, before automatic reset.
        ids = env_ids[self.episode_length_buf[env_ids] > 0]
        if not len(ids):
            return
        success = self._last_success[ids]
        rows = torch.stack(
            (
                self.seen[ids],
                self.lip[ids],
                success,
                self._last_over_force[ids],
                self._last_through_bottom[ids],
                self._last_timeout[ids],
                self.max_force[ids],
                self.best[ids] * 1000,
                self.episode_length_buf[ids],
            ),
            1,
        )
        self.results.extend(rows.cpu().tolist())
        self.episode_ids.extend(ids.cpu().tolist())
        self.extras["log"] = {
            "Touch/success": success.float(),
            "Touch/contact": self.seen[ids].float(),
            "Touch/lip": self.lip[ids].float(),
            "Touch/peak_N": self.max_force[ids],
        }

    def _pre_physics_step(self, actions):
        self.command.copy_(actions.clamp(-1.0, 1.0))
        move = torch.zeros_like(self.actions)
        move[:, :2] = 0.60 * self.command[:, :2]
        # Downward feed with a learned signed residual, including retraction.
        move[:, 2] = (0.85 * self.command[:, 2] - 0.50).clamp(-0.85, 0.35)
        first = self.episode_length_buf == 0
        pos, quat = self._plug_pose_w()
        self._pose_target_pos[first] = pos[first]
        self._pose_target_quat[first] = quat[first]
        self.last_force.copy_(self._wrench_ema[:, :3])
        super()._pre_physics_step(move)

    def _solve_task_space_delta(self, jacobian, dpos, drot):
        # Solve the full pose on GPU so translation also preserves tool orientation.
        j = jacobian
        rhs = torch.cat((dpos, drot), dim=1).unsqueeze(-1)
        system = j @ j.mT + 0.0001 * torch.eye(6, device=j.device)
        dq = (j.mT @ torch.linalg.solve(system, rhs)).squeeze(-1)
        return dq, dq, torch.zeros_like(dq)

    def _get_dones(self):
        done, timeout = super()._get_dones()
        self._last_success &= self._contact_force_norm <= 2.0 * self.cfg.force_limit_n
        self._last_over_force[:] = (
            self._contact_force_norm > 2.0 * self.cfg.force_limit_n
        )
        return done, timeout

    def _get_observations(self):
        pos, quat = self._plug_pose_w()
        first = self.episode_length_buf == 0
        self.origin[first] = pos[first]
        self.prev_pos[first] = pos[first]
        delta = (pos - self.origin) * 1000.0
        velocity = (pos - self.prev_pos) * 1000.0
        self.prev_pos.copy_(pos)
        touch = torch.cat(
            (self._wrench_ema[:, :3], self._wrench_ema[:, 3:] * 10.0, self.last_force),
            1,
        )
        if self.blind:
            touch = torch.zeros_like(touch)
        actor = torch.cat((delta, velocity, self.command, touch), 1)
        terms = self._compute_cavity_terms(pos, quat)
        critic = torch.cat(
            (
                actor,
                terms["lateral_components"] * 1000.0,
                terms["insertion_depth"][:, None] * 1000.0,
                terms["align_rad"][:, None],
                self._contact_force_norm[:, None],
            ),
            1,
        )
        return {"policy": actor, "critic": critic}

    def _get_rewards(self):
        depth, lateral = self._last_insertion_depth, self._last_lateral_error
        force = self._contact_force_norm
        self.max_force.copy_(torch.maximum(self.max_force, force))
        contact = force > 0.05
        lip = contact & (depth.abs() < 0.0015)
        first_touch = lip & ~self.seen & (force < 1.0)
        self.seen |= contact
        self.lip |= lip
        # Only pay for new in-bounds depth, never for repeated impacts or cycling.
        valid = self._last_in_bounds_xy & (depth < 0.011)
        progress = torch.where(valid, (depth.clamp(max=0.009) - self.best).relu(), 0.0)
        self.best.add_(progress)
        center = torch.exp(-(lateral / 0.0015).square())
        reward = (
            first_touch.float() * 0.25
            + 1500.0 * progress
            + 0.025 * center
            - 0.01
            - 0.005 * self.command.square().sum(1)
            - 0.04 * (force - 0.5).relu().square().clamp(max=25)
            - 0.015 * (lateral * 1000.0).clamp(max=6.0)
            + 25.0 * self._last_success
            - 10.0 * (self._last_over_force | self._last_through_bottom)
        )
        if self.trace is not None:
            poses = torch.cat(
                (
                    self.robot.data.body_link_pos_w.torch
                    - self._cavity_entrance_center_w[:, None],
                    self.robot.data.body_link_quat_w.torch,
                ),
                -1,
            ).flatten(1)
            self.trace.append(
                torch.cat(
                    (
                        depth[:, None],
                        lateral[:, None],
                        force[:, None],
                        self.command,
                        poses,
                    ),
                    1,
                ).clone()
            )
        return reward


class ProbeEnv(TouchEnv):
    """A timed unload reflex plus PPO lateral search from virtual tip pressure."""

    def __init__(self, cfg, offset_mm=1.2, blind=False):
        super().__init__(cfg, offset_mm, blind)
        import warp as wp
        from isaaclab_newton.physics import NewtonManager

        self.contacts = NewtonManager.get_contacts()
        model = NewtonManager.get_model()
        self.sensor_world = wp.to_torch(model.shape_world).long().clone()
        mask = torch.tensor(
            [str(x).endswith("/insert_collider") for x in model.shape_label],
            device=self.device,
        )
        self.sensor_world[~mask] = -1
        if mask.sum() != self.num_envs:
            raise RuntimeError(
                f"Expected one contact sensor per plug, got {mask.sum()}"
            )
        self.phase = torch.zeros_like(self.best)
        self.pressure = torch.zeros_like(self.command)
        self.pad_count = torch.zeros_like(self.best)
        self.contact_idx = torch.arange(
            self.contacts.rigid_contact_max, device=self.device
        )

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self.pressure[env_ids] = 0.0
        self.phase[env_ids] = 0.0

    def _pressure(self):
        """Force-weighted signed load imbalance across the two local tip axes."""
        import warp as wp

        c = self.contacts
        active = self.contact_idx < wp.to_torch(c.rigid_contact_count)[0]
        w0 = self.sensor_world[
            wp.to_torch(c.rigid_contact_shape0)
            .long()
            .clamp(0, len(self.sensor_world) - 1)
        ]
        w1 = self.sensor_world[
            wp.to_torch(c.rigid_contact_shape1)
            .long()
            .clamp(0, len(self.sensor_world) - 1)
        ]
        ids = torch.maximum(w0, w1)
        p = torch.where(
            (w0 >= 0)[:, None],
            wp.to_torch(c.rigid_contact_point0),
            wp.to_torch(c.rigid_contact_point1),
        )
        f = wp.to_torch(c.force)[:, :3].norm(dim=1)
        valid = active & (ids >= 0) & (f > 0.0)
        signals = torch.stack(
            (p[:, 0].sign(), (p[:, 2] + 0.00065).sign(), torch.ones_like(f)), 1
        )
        loads = torch.zeros_like(self.pressure)
        loads.index_add_(
            0, ids.clamp_min(0), torch.where(valid[:, None], signals * f[:, None], 0.0)
        )
        loads[:, :2] /= loads[:, 2:].clamp_min(0.01)
        return loads

    def _get_dones(self):
        done, timeout = super()._get_dones()
        loads = self._pressure()
        displacement = self.origin[:, 2] - self._plug_pose_w()[0][:, 2]
        hit = (
            (self._contact_force_norm > 0.05)
            & (displacement < 0.004)
            & (self.phase <= 0.0)
        )
        self.pressure[hit] = loads[hit]
        self.pad_count += (hit & (loads[:, 2] > 0.0)).float()
        self.phase[hit] = 18.0
        return done, timeout

    def _get_observations(self):
        obs = super()._get_observations()
        for values in obs.values():
            values[:, 12:15] = 0.0 if self.blind else self.pressure
            values[:, 17] = self.phase / 18.0
        return obs

    def _pre_physics_step(self, actions):
        self.command.copy_(actions.clamp(-1.0, 1.0))
        pos, quat = self._plug_pose_w()
        first = self.episode_length_buf == 0
        hit = self.phase == 18.0
        self._pose_target_pos[first | hit] = pos[first | hit]
        self._pose_target_quat[first] = quat[first]
        self._ema_actions[hit] = 0.0
        self.last_force.copy_(self._wrench_ema[:, :3])
        move = torch.zeros_like(self.actions)
        # A contact-triggered lift removes preload. PPO chooses the direction
        # and magnitude of lateral search and modulates subsequent descent.
        move[:, :2] = (0.42 * self.command[:, :2]) * (
            (self.phase > 0.0) & (self.phase <= 14.0)
        )[:, None]
        move[:, 2] = torch.where(
            self.phase > 12.0,
            0.68,
            torch.where(self.phase > 0.0, 0.0, -0.57 + 0.35 * self.command[:, 2]),
        )
        self.phase.sub_(1.0).clamp_min_(0.0)
        Rj45InsertEnv._pre_physics_step(self, move)
