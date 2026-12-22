"""Reduced latch and independent release plunger for the fixed-grip policy.

The clip is a damped hinge driven by a depth cam and a displacement-controlled
plunger. This is a controller interlock, not a VBD stress/retention simulation.
"""

import torch

from .joint_cycle import JointCycle


def hinge_step(depth_mm, dwell, angle, rate, deflected, engaged, released, press=True):
    # Positive flex = rotation around plug +X (the coupled task uses -X).
    # The socket cams the clip in, then the clip springs into a detent.
    cam = (
        0.23
        * ((depth_mm - 2.5) / 2.0).clamp(0, 1)
        * ((8.0 - depth_mm) / 0.6).clamp(0, 1)
    )
    travel = (
        ((dwell - 25) / 12).clamp(0, 1)
        * ((depth_mm + 1) / 2).clamp(0, 1)
        * float(press)
    )
    target = torch.maximum(cam, 0.25 * travel)
    # Unit-inertia effective second order system, 240 Hz integration.
    for _ in range(4):
        rate.add_((75**2 * (target - angle) - 2 * 0.88 * 75 * rate) / 240.0)
        angle.add_(rate / 240.0)
    deflected |= (angle > 0.10) & (depth_mm < 8) & (dwell == 0)
    engaged |= deflected & (depth_mm >= 8) & (angle < 0.05) & (travel == 0)
    released |= engaged & (angle > 0.20) & (travel >= 0.9) & (depth_mm >= 8)
    return travel


class LatchCycle(JointCycle):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.press_enabled = True
        for key in ("angle", "rate", "travel", "tension"):
            self.buffers[key] = torch.zeros_like(self.best)
        for key in ("deflected", "engaged", "released"):
            self.buffers[key] = torch.zeros_like(self.seen)
        self.__dict__.update(self.buffers)

    def _get_dones(self):
        fail, timeout = super()._get_dones()
        depth = self._last_insertion_depth * 1000
        self.travel.copy_(
            hinge_step(
                depth,
                self.dwell,
                self.angle,
                self.rate,
                self.deflected,
                self.engaged,
                self.released,
                self.press_enabled,
            )
        )
        # Do not count a passive escape as successful extraction.
        self._last_success &= self.released
        self._last_timeout |= (
            fail
            & ~self._last_success
            & ~self._last_over_force
            & ~self._last_through_bottom
        )
        if self.trace is not None:
            origin = self._cavity_entrance_center_w
            poses = torch.cat(
                (
                    self.robot.data.body_link_pos_w.torch - origin[:, None],
                    self.robot.data.body_link_quat_w.torch,
                ),
                -1,
            )
            metrics = torch.stack(
                (
                    depth,
                    self._last_lateral_error * 1000,
                    self.probes,
                    self.phase,
                    self.seated,
                    self.dwell,
                    self.angle,
                    self.travel,
                    self.engaged,
                    self.released,
                    self.tension,
                    self._contact_force_norm,
                    self._last_success,
                    self.success_counter,
                    self._last_in_bounds_xy,
                ),
                1,
            )
            self.trace.append(
                {
                    "metrics": metrics,
                    "poses": poses,
                    "mid": self.mid - origin,
                    "anchor": self.anchor - origin,
                    "tau": self.tau.clone(),
                    "reaction": self.reaction.clone(),
                    "load": self.load.clone(),
                    "action": self.command.clone(),
                }
            )
        return fail, timeout
