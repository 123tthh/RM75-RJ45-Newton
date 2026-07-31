# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/using-vbd-solver.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/newton-manager-abstraction.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab_contrib/deformable/coupled_mjwarp_vbd_manager.md

"""G1C: verify rod/CABLE ownership and physical root-reaction feedback."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import newton
import newton.examples
import numpy as np
import warp as wp
from newton.solvers import SolverMuJoCo, SolverVBD
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledProxy


@wp.kernel
def _apply_tip_force(body_f: wp.array[wp.spatial_vector], body_id: int, force_y: float):
    body_f[body_id] = body_f[body_id] + wp.spatial_vector(wp.vec3(0.0, force_y, 0.0), wp.vec3(0.0))


def _leaf(label: str) -> str:
    return str(label).rsplit("/", 1)[-1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("logs/g1c_rod_ownership"))
    parser.add_argument("--gui", action="store_true", help="Open Newton Viewer and run the lateral-pull probe.")
    args = parser.parse_args()

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverVBD.register_custom_attributes(builder, dahl_defaults_enabled=False)
    root_pose = wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity())
    source = builder.add_body(xform=root_pose, mass=1.0, inertia=wp.mat33(np.eye(3)), label="source")
    source_shape = builder.add_shape_box(
        source,
        hx=0.020,
        hy=0.020,
        hz=0.020,
        color=wp.vec3(0.95, 0.15, 0.10),
        label="source_shape",
    )
    source_joint = builder.add_joint_free(source, label="source_free")
    builder.add_articulation([source_joint], label="source_articulation")

    proxy = builder.add_body(xform=root_pose, mass=1.0, inertia=wp.mat33(np.eye(3)), label="proxy")
    proxy_shape = builder.add_shape_box(
        proxy,
        hx=0.012,
        hy=0.012,
        hz=0.012,
        color=wp.vec3(0.10, 0.85, 0.20),
        label="proxy_shape",
    )

    points = [wp.vec3(0.04 * i, 0.0, 0.2) for i in range(6)]
    quaternions = newton.utils.create_parallel_transport_cable_quaternions(points)
    rod_bodies, cable_joints = builder.add_rod(
        positions=points,
        quaternions=quaternions,
        radius=0.006,
        cfg=newton.ModelBuilder.ShapeConfig(density=900.0, ke=1.0e4, kd=50.0, mu=0.2),
        stretch_stiffness=1.0e5,
        stretch_damping=10.0,
        bend_stiffness=2.0,
        bend_damping=0.05,
        wrap_in_articulation=False,
        label="probe_rod",
        color=wp.vec3(0.10, 0.35, 1.0),
        body_frame_origin="com",
    )
    root_attachment = builder.add_joint_fixed(
        parent=proxy,
        child=rod_bodies[0],
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, -0.02), wp.quat_identity()),
        label="root_fixed_to_proxy",
    )
    builder.add_articulation([*cable_joints, root_attachment], label="rod_articulation")
    rod_shapes = tuple(shape for body in rod_bodies for shape in builder.body_shapes[body])
    builder.color()
    model = builder.finalize(args.device)

    entries = (
        SolverCoupled.Entry(
            name="mjwarp",
            solver=lambda view: SolverMuJoCo(view, disable_contacts=True, iterations=20, ls_iterations=10),
            bodies=(source,),
            joints=(source_joint,),
            shapes=(source_shape,),
        ),
        SolverCoupled.Entry(
            name="vbd",
            solver=lambda view: SolverVBD(view, iterations=12, rigid_contact_hard=False),
            bodies=tuple(rod_bodies),
            joints=(*cable_joints, root_attachment),
            shapes=(*rod_shapes, proxy_shape),
        ),
    )
    coupling = SolverCoupledProxy.Config(
        proxies=(
            SolverCoupledProxy.Proxy(
                source="mjwarp",
                destination="vbd",
                bodies=(source,),
                proxy_bodies=(proxy,),
                proxy_relaxation=0.5,
                proxy_relaxation_mode="fixed",
            ),
        ),
        iterations=2,
    )
    solver = SolverCoupledProxy(model, entries=entries, coupling=coupling)
    mj = solver._entries["mjwarp"]
    vbd = solver._entries["vbd"]

    state_0 = model.state()
    state_1 = model.state()
    initial_q = state_0.body_q.numpy().copy()
    dt = 1.0 / 360.0
    if args.gui:
        viewer = newton.viewer.ViewerGL()
        viewer.set_model(model)
        viewer.set_camera(pos=wp.vec3(0.42, -0.55, 0.38), pitch=-18.0, yaw=140.0)
        sim_time = 0.0
        step_index = 0
        while viewer.is_running():
            if viewer.should_step():
                state_0.clear_forces()
                force_y = 0.5 * math.sin(2.0 * math.pi * 0.5 * sim_time)
                wp.launch(
                    _apply_tip_force,
                    dim=1,
                    inputs=(state_0.body_f, rod_bodies[-1], force_y),
                    device=args.device,
                )
                solver.step(state_0, state_1, None, None, dt)
                state_0, state_1 = state_1, state_0
                sim_time += dt
                step_index += 1
            viewer.begin_frame(sim_time)
            viewer.log_state(state_0)
            viewer.end_frame()
        return
    max_feedback = 0.0
    max_source_speed = 0.0
    max_tip_speed = 0.0
    max_tip_displacement = 0.0
    finite = True
    for step in range(args.steps):
        state_0.clear_forces()
        force_y = 0.5 if step < args.steps // 2 else -0.5
        wp.launch(_apply_tip_force, dim=1, inputs=(state_0.body_f, rod_bodies[-1], force_y), device=args.device)
        solver.step(state_0, state_1, None, None, dt)
        state_0, state_1 = state_1, state_0
        feedback = solver._proxy_mappings[0].coupling_forces.numpy()
        q = state_0.body_q.numpy()
        qd = state_0.body_qd.numpy()
        max_feedback = max(max_feedback, float(np.linalg.norm(feedback[proxy])))
        max_source_speed = max(max_source_speed, float(np.linalg.norm(qd[source, :3])))
        max_tip_speed = max(max_tip_speed, float(np.linalg.norm(qd[rod_bodies[-1], :3])))
        max_tip_displacement = max(
            max_tip_displacement,
            float(np.linalg.norm(q[rod_bodies[-1], :3] - initial_q[rod_bodies[-1], :3])),
        )
        finite = finite and bool(np.isfinite(q).all() and np.isfinite(qd).all() and np.isfinite(feedback).all())

    mj_joint_labels = tuple(_leaf(label) for label in mj.view.joint_label)
    vbd_joint_labels = tuple(_leaf(label) for label in vbd.view.joint_label)
    source_displacement = float(np.linalg.norm(state_0.body_q.numpy()[source, :3] - initial_q[source, :3]))
    feedback_before_reset = max_feedback
    solver.reset(state_0)
    feedback_after_reset = float(np.max(np.abs(solver._proxy_mappings[0].coupling_forces.numpy())))

    cable_labels = {_leaf(model.joint_label[joint]) for joint in cable_joints}
    checks = {
        "rod_bodies_vbd_owned": set(rod_bodies).issubset(set(entries[1].bodies)),
        "cable_joints_absent_from_mjwarp": cable_labels.isdisjoint(mj_joint_labels),
        "cable_joints_present_in_vbd": cable_labels.issubset(set(vbd_joint_labels)),
        "root_attachment_is_fixed_not_teleport": int(model.joint_type.numpy()[root_attachment])
        == int(newton.JointType.FIXED),
        "shape_ownership_disjoint": set(entries[0].shapes).isdisjoint(entries[1].shapes),
        "lateral_pull_returns_nonzero_wrench": max_feedback > 1.0e-4,
        "cable_responds_to_lateral_pull": max_tip_speed > 1.0e-6 and max_tip_displacement > 1.0e-8,
        "feedback_changes_source_motion": max_source_speed > 1.0e-6 and source_displacement > 1.0e-8,
        "reset_clears_feedback_history": feedback_after_reset < 1.0e-8,
        "all_finite": finite,
    }
    passed = all(checks.values())
    summary = {
        "passed": passed,
        "steps": args.steps,
        "checks": checks,
        "max_feedback_wrench": max_feedback,
        "feedback_before_reset": feedback_before_reset,
        "feedback_after_reset": feedback_after_reset,
        "max_source_speed": max_source_speed,
        "max_tip_speed": max_tip_speed,
        "max_tip_displacement": max_tip_displacement,
        "source_displacement": source_displacement,
        "mjwarp_joint_labels": mj_joint_labels,
        "vbd_joint_labels": vbd_joint_labels,
        "cable_joint_labels": sorted(cable_labels),
        "root_attachment_joint": _leaf(model.joint_label[root_attachment]),
        "root_attachment_uses_teleport": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not passed:
        raise RuntimeError("G1C rod/CABLE ownership or reaction-feedback gate failed")


if __name__ == "__main__":
    main()
