# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/using-vbd-solver.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/newton-manager-abstraction.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab_contrib/deformable/coupled_mjwarp_vbd_manager.md

"""Contract tests for APIs required by the custom rod-cable coupler."""

from __future__ import annotations

import inspect

import newton
from newton import Contacts
from newton.solvers import SolverMuJoCo, SolverVBD
from newton.solvers.experimental.coupled import (
    CouplingInterface,
    ModelView,
    SolverCoupled,
    SolverCoupledADMM,
    SolverCoupledProxy,
)


def test_required_symbols_exist() -> None:
    required_builder_symbols = (
        "add_urdf",
        "add_joint_fixed",
        "add_joint_revolute",
        "add_joint_d6",
        "add_joint_cable",
        "add_rod",
        "replicate",
        "finalize",
    )
    for symbol in required_builder_symbols:
        assert callable(getattr(newton.ModelBuilder, symbol))
    assert callable(newton.CollisionPipeline)
    assert SolverCoupledADMM is not None
    assert ModelView is not None


def test_solver_coupling_interfaces() -> None:
    assert issubclass(SolverMuJoCo, CouplingInterface)
    assert issubclass(SolverVBD, CouplingInterface)
    assert issubclass(SolverCoupledProxy, SolverCoupled)


def test_proxy_api_has_required_fields() -> None:
    proxy_params = inspect.signature(SolverCoupledProxy.Proxy).parameters
    assert {
        "source",
        "destination",
        "bodies",
        "proxy_bodies",
        "mass_scale",
        "mode",
        "proxy_relaxation",
        "proxy_relaxation_mode",
        "proxy_relaxation_min",
        "proxy_relaxation_max",
        "collision_pipeline",
        "collide_interval",
    }.issubset(proxy_params)
    assert {"proxies", "iterations"}.issubset(inspect.signature(SolverCoupledProxy.Config).parameters)


def test_proxy_has_two_entry_guard_and_body_wrench_harvest() -> None:
    assert "supports at most two solver entries" in inspect.getsource(SolverCoupledProxy.__init__)
    assert SolverVBD.coupling_harvest_proxy_wrenches.__qualname__.startswith("SolverVBD.")
    assert callable(SolverMuJoCo.coupling_harvest_proxy_wrenches)


def test_fixed_relaxation_buffers_support_root_only_raw_feedback_replacement() -> None:
    """Guard the narrow architecture assumption used by the custom manager."""
    source = inspect.getsource(SolverCoupledProxy)
    assert "coupling_forces_previous" in source
    assert "blend_proxy_forces_kernel" in source


def test_contacts_expose_per_contact_rigid_force_for_socket_only_harvest() -> None:
    assert "rigid_contact_force" in inspect.getsource(Contacts)


def test_model_view_and_coupled_solver_support_ownership_isolation() -> None:
    view_source = inspect.getsource(ModelView)
    coupled_source = inspect.getsource(SolverCoupled)
    assert "def disable_body_dynamics" in view_source
    assert "def disable_joints" in view_source
    assert "view.disable_body_dynamics" in coupled_source
    assert "view.disable_joints" in coupled_source


def test_cable_builder_signatures_are_installed_contract() -> None:
    add_cable = inspect.signature(newton.ModelBuilder.add_joint_cable).parameters
    add_rod = inspect.signature(newton.ModelBuilder.add_rod).parameters
    assert {"parent", "child", "bend_stiffness", "bend_damping", "enabled", "label"}.issubset(add_cable)
    assert {
        "positions",
        "quaternions",
        "radius",
        "stretch_stiffness",
        "bend_stiffness",
        "wrap_in_articulation",
        "body_frame_origin",
    }.issubset(add_rod)
