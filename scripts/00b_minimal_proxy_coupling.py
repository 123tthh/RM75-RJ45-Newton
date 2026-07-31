# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/newton-manager-abstraction.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab_contrib/deformable/coupled_mjwarp_vbd_manager.md

"""G1B: exercise real MJWarp/VBD proxy feedback and a feedback-off control."""

from __future__ import annotations

import argparse
import json
import types
from dataclasses import asdict, dataclass
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverMuJoCo, SolverVBD
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledProxy


@dataclass(frozen=True)
class Trial:
    relaxation_mode: str
    relaxation: float
    finite: bool
    max_feedback_wrench: float
    final_speed: float
    max_speed: float
    proxy_pose_error: float


def _build_solver(device: str, relaxation: float, relaxation_mode: str):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverVBD.register_custom_attributes(builder, dahl_defaults_enabled=False)

    pose = wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity())
    source = builder.add_body(xform=pose, mass=1.0, inertia=wp.mat33(np.eye(3)), label="source")
    source_shape = builder.add_shape_box(source, hx=0.025, hy=0.025, hz=0.025, label="source_shape")
    source_joint = builder.add_joint_free(source, label="source_free")
    builder.add_articulation([source_joint], label="source_articulation")

    proxy = builder.add_body(xform=pose, mass=1.0, inertia=wp.mat33(np.eye(3)), label="proxy")
    proxy_shape = builder.add_shape_box(
        proxy,
        hx=0.025,
        hy=0.025,
        hz=0.025,
        cfg=newton.ModelBuilder.ShapeConfig(ke=2.0e4, kd=100.0, mu=0.0, gap=0.002),
        label="proxy_shape",
    )
    # VBD intentionally does not harvest proxy-vs-static contact. Its official
    # kernel requires exactly one proxy and one dynamic, non-proxy body.
    obstacle = builder.add_body(
        xform=wp.transform(wp.vec3(0.04, 0.0, 0.2), wp.quat_identity()),
        mass=1.0,
        inertia=wp.mat33(np.eye(3)),
        label="vbd_dynamic_obstacle",
    )
    obstacle_shape = builder.add_shape_box(
        obstacle,
        hx=0.025,
        hy=0.025,
        hz=0.025,
        cfg=newton.ModelBuilder.ShapeConfig(ke=2.0e4, kd=100.0, mu=0.0, gap=0.002),
        label="vbd_dynamic_obstacle_shape",
    )
    builder.color()
    model = builder.finalize(device)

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
            solver=lambda view: SolverVBD(view, iterations=8, rigid_contact_hard=False),
            bodies=(obstacle,),
            shapes=(proxy_shape, obstacle_shape),
        ),
    )
    coupling = SolverCoupledProxy.Config(
        proxies=(
            SolverCoupledProxy.Proxy(
                source="mjwarp",
                destination="vbd",
                bodies=(source,),
                proxy_bodies=(proxy,),
                proxy_relaxation=relaxation,
                proxy_relaxation_mode=relaxation_mode,
                collision_pipeline=lambda view: newton.CollisionPipeline(view, rigid_contact_max=64),
                collide_interval=1,
            ),
        ),
        # One pass preserves the harvested wrench for the next outer step.
        # Aitken needs repeated inner passes to exercise its update.
        iterations=3 if relaxation_mode == "aitken" else 1,
    )
    solver = SolverCoupledProxy(model, entries=entries, coupling=coupling)
    harvest_trace: list[float] = []
    vbd_solver = solver._entries["vbd"].solver
    original_harvest = vbd_solver.coupling_harvest_proxy_wrenches

    def traced_harvest(self, body_local_to_proxy_global, out_body_f, **kwargs):
        original_harvest(body_local_to_proxy_global, out_body_f, **kwargs)
        harvest_trace.append(float(np.max(np.linalg.norm(out_body_f.numpy(), axis=1))))

    vbd_solver.coupling_harvest_proxy_wrenches = types.MethodType(traced_harvest, vbd_solver)
    return model, solver, source, proxy, harvest_trace


def run_trial(device: str, steps: int, relaxation: float, relaxation_mode: str) -> Trial:
    model, solver, source, proxy, harvest_trace = _build_solver(device, relaxation, relaxation_mode)
    state_0 = model.state()
    state_1 = model.state()
    dt = 1.0 / 240.0
    max_wrench = 0.0
    max_speed = 0.0
    pose_error = 0.0
    finite = True
    for _ in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, None, None, dt)
        state_0, state_1 = state_1, state_0
        q = state_0.body_q.numpy()
        qd = state_0.body_qd.numpy()
        feedback = solver._proxy_mappings[0].coupling_forces.numpy()
        dst = solver._entries["vbd"]
        proxy_local = int(dst.body_global_to_local.numpy()[proxy])
        synced_proxy_q = dst.state_0.body_q.numpy()[proxy_local]
        max_wrench = max(max_wrench, float(np.linalg.norm(feedback[source])))
        if harvest_trace:
            max_wrench = max(max_wrench, harvest_trace[-1])
        max_speed = max(max_speed, float(np.linalg.norm(qd[source, :3])))
        pose_error = max(pose_error, float(np.linalg.norm(q[source, :3] - synced_proxy_q[:3])))
        finite = finite and bool(np.isfinite(q).all() and np.isfinite(qd).all() and np.isfinite(feedback).all())
    return Trial(
        relaxation_mode=relaxation_mode,
        relaxation=relaxation,
        finite=finite,
        max_feedback_wrench=max_wrench,
        final_speed=float(np.linalg.norm(state_0.body_qd.numpy()[source, :3])),
        max_speed=max_speed,
        proxy_pose_error=pose_error,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--output", type=Path, default=Path("logs/g1b_minimal_proxy"))
    args = parser.parse_args()

    fixed = run_trial(args.device, args.steps, 1.0, "fixed")
    disabled = run_trial(args.device, args.steps, 0.0, "fixed")
    aitken = run_trial(args.device, min(args.steps, 50), 0.5, "aitken")
    speed_delta = fixed.max_speed - disabled.max_speed
    passed = bool(
        fixed.finite
        and disabled.finite
        and aitken.finite
        and fixed.max_feedback_wrench > 1.0e-4
        and fixed.max_speed > 1.0e-5
        and disabled.max_speed < 1.0e-7
        and speed_delta > 1.0e-5
    )
    summary = {
        "passed": passed,
        "steps": args.steps,
        "fixed": asdict(fixed),
        "feedback_disabled": asdict(disabled),
        "aitken_initialization": asdict(aitken),
        "max_speed_difference": speed_delta,
        "checks": {
            "real_solvers": ["SolverMuJoCo", "SolverVBD"],
            "source_state_synced_to_proxy": fixed.proxy_pose_error < 5.0e-2,
            "nonzero_feedback": fixed.max_feedback_wrench > 1.0e-4,
            "feedback_changes_source_velocity": speed_delta > 1.0e-5,
            "fixed_and_aitken_finite": fixed.finite and aitken.finite,
            "no_nan_500_steps": fixed.finite and disabled.finite,
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not passed:
        raise RuntimeError("G1B minimal proxy coupling failed")


if __name__ == "__main__":
    main()
