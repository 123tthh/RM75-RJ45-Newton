# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/visualization.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/mjwarp-solver.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/import_urdf.md

"""Visual inspection of the Gate G4 RM75 model and MJWarp joint jog."""

from __future__ import annotations

import math

import newton
import newton.examples
import warp as wp
from newton.solvers import SolverMuJoCo
from rm75_rj45_coupled.assets.robot_loader import (
    add_runtime_robot,
    configure_position_pd,
    resolve_rm75_indices,
)


SUBSTEPS = 6
SIM_DT = 1.0 / 360.0
PHASE_FRAMES = 120
DELTA_RAD = math.radians(2.0)


class Example:
    """Slowly jog one RM75 joint at a time for interactive inspection."""

    def __init__(self, viewer, args) -> None:
        self.viewer = viewer
        self.frame_dt = SUBSTEPS * SIM_DT
        self.sim_time = 0.0
        self.frame_index = 0

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        builder.add_ground_plane()
        add_runtime_robot(builder, "assets/runtime/robot/rm75_gripper_no_plug.urdf")
        self.model = builder.finalize(args.device or "cuda:0")
        self.indices = resolve_rm75_indices(self.model)
        configure_position_pd(self.model, self.indices)

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.zero_target = self.state_0.joint_q.numpy().copy()
        self.target = self.zero_target.copy()
        self.control.joint_target_q.assign(self.target)
        self.control.joint_target_qd.zero_()
        self.solver = SolverMuJoCo(
            self.model,
            disable_contacts=True,
            iterations=50,
            ls_iterations=20,
            update_data_interval=0,
        )

        self.viewer.set_model(self.model)
        self.viewer.set_camera(pos=wp.vec3(1.8, -1.8, 1.4), pitch=-18.0, yaw=135.0)
        self.viewer.camera.look_at((0.0, 0.0, 0.55))
        self.viewer.camera_speed = 0.5

    def step(self) -> None:
        phase = (self.frame_index // PHASE_FRAMES) % (len(self.indices.arm_q_indices) * 4)
        joint_number = phase // 4
        waypoint = (DELTA_RAD, 0.0, -DELTA_RAD, 0.0)[phase % 4]
        self.target[:] = self.zero_target
        self.target[self.indices.arm_q_indices[joint_number]] += waypoint
        self.control.joint_target_q.assign(self.target)

        for _ in range(SUBSTEPS):
            self.solver.step(self.state_0, self.state_1, self.control, None, SIM_DT)
            self.state_0, self.state_1 = self.state_1, self.state_0
        self.frame_index += 1
        self.sim_time += self.frame_dt

    def render(self) -> None:
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    def gui(self, ui) -> None:
        phase = (self.frame_index // PHASE_FRAMES) % (len(self.indices.arm_q_indices) * 4)
        ui.text(f"RM75 joint jog: J{phase // 4 + 1}")
        ui.text(("target +2 deg", "return zero", "target -2 deg", "return zero")[phase % 4])
        ui.text("Physics: Newton SolverMuJoCo / MJWarp")
        ui.text("Contacts: disabled for Gate G4")


if __name__ == "__main__":
    viewer, cli_args = newton.examples.init()
    newton.examples.run(Example(viewer, cli_args), cli_args)
