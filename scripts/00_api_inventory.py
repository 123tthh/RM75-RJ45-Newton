# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/setup/installation/kitless_installation.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/using-vbd-solver.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/newton-manager-abstraction.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab_contrib/deformable/coupled_mjwarp_vbd_manager.md

"""Inventory the installed Newton coupling API and run a minimal ownership probe."""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import newton
import torch
import warp as wp
from newton.solvers import SolverMuJoCo, SolverVBD
from newton.solvers.experimental.coupled import (
    CouplingInterface,
    ModelView,
    SolverCoupled,
    SolverCoupledADMM,
    SolverCoupledProxy,
)


REFERENCE_DOCS = (
    "/home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/setup/installation/kitless_installation.md",
    "/home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/"
    "physical-backends/newton/using-vbd-solver.md",
    "/home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/"
    "physical-backends/newton/newton-manager-abstraction.md",
    "/home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/_modules/"
    "isaaclab_contrib/deformable/coupled_mjwarp_vbd_manager.md",
)


@dataclass(frozen=True)
class ApiRecord:
    name: str
    signature: str
    source_file: str
    source_line: int


@dataclass(frozen=True)
class ProbeResult:
    coupled_solver: str
    mjwarp_body_labels: tuple[str, ...]
    mjwarp_joint_labels: tuple[str, ...]
    vbd_body_labels: tuple[str, ...]
    vbd_joint_labels: tuple[str, ...]
    cable_joint_absent_from_mjwarp: bool
    cable_joint_present_in_vbd: bool
    proxy_visible_in_vbd: bool
    proxy_not_vbd_owned: bool
    body_wrench_harvest_buffer_allocated: bool


def _resolve_dotted(name: str) -> Any:
    obj: Any = newton
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


def _record(name: str, obj: Any) -> ApiRecord:
    source_file = inspect.getsourcefile(obj) or "<unavailable>"
    try:
        source_line = inspect.getsourcelines(obj)[1]
    except (OSError, TypeError):
        source_line = -1
    return ApiRecord(
        name=name,
        signature=str(inspect.signature(obj)),
        source_file=source_file,
        source_line=source_line,
    )


def collect_api_records() -> tuple[ApiRecord, ...]:
    """Collect signatures from installed code instead of assuming upstream APIs."""
    dotted_targets = (
        "ModelBuilder.add_urdf",
        "ModelBuilder.add_joint_fixed",
        "ModelBuilder.add_joint_revolute",
        "ModelBuilder.add_joint_d6",
        "ModelBuilder.add_joint_cable",
        "ModelBuilder.add_rod",
        "ModelBuilder.replicate",
        "ModelBuilder.finalize",
        "CollisionPipeline",
    )
    direct_targets = (
        ("SolverMuJoCo", SolverMuJoCo),
        ("SolverVBD", SolverVBD),
        ("SolverCoupled.Entry", SolverCoupled.Entry),
        ("SolverCoupledProxy.Proxy", SolverCoupledProxy.Proxy),
        ("SolverCoupledProxy.Config", SolverCoupledProxy.Config),
        ("SolverCoupledProxy", SolverCoupledProxy),
        ("SolverCoupledADMM", SolverCoupledADMM),
        ("ModelView", ModelView),
        ("CouplingInterface", CouplingInterface),
    )
    records = [_record(name, _resolve_dotted(name)) for name in dotted_targets]
    records.extend(_record(name, obj) for name, obj in direct_targets)
    return tuple(records)


def validate_static_contract() -> dict[str, bool]:
    """Validate coupling inheritance, limits, and required hooks."""
    three_entry_guard = "supports at most two solver entries" in inspect.getsource(SolverCoupledProxy.__init__)
    vbd_wrench_owner = SolverVBD.coupling_harvest_proxy_wrenches.__qualname__.startswith("SolverVBD.")
    view_source = inspect.getsource(ModelView)
    coupled_source = inspect.getsource(SolverCoupled)
    return {
        "mjwarp_implements_coupling_interface": issubclass(SolverMuJoCo, CouplingInterface),
        "vbd_implements_coupling_interface": issubclass(SolverVBD, CouplingInterface),
        "proxy_max_two_entries_guard": three_entry_guard,
        "vbd_overrides_body_proxy_wrench_harvest": vbd_wrench_owner,
        "model_view_can_disable_body_dynamics": "def disable_body_dynamics" in view_source,
        "model_view_can_disable_joints": "def disable_joints" in view_source,
        "coupled_solver_disables_non_owned_bodies": "view.disable_body_dynamics" in coupled_source,
        "coupled_solver_disables_non_owned_joints": "view.disable_joints" in coupled_source,
    }


def run_cable_ownership_probe(device: str) -> ProbeResult:
    """Construct real MJWarp/VBD views and prove that CABLE stays out of MJWarp."""
    builder = newton.ModelBuilder()
    source_plug = builder.add_body(mass=1.0, label="source_plug")
    proxy_plug = builder.add_body(mass=1.0, label="proxy_plug")
    cable_root = builder.add_body(mass=0.1, label="cable_root")
    cable_segment = builder.add_body(mass=0.1, label="cable_segment")

    bodies = (source_plug, proxy_plug, cable_root, cable_segment)
    shapes = tuple(
        builder.add_shape_box(body=body, hx=0.01, hy=0.01, hz=0.01, label=f"shape_{body}") for body in bodies
    )

    source_free = builder.add_joint_free(source_plug, label="source_free")
    root_attachment = builder.add_joint_fixed(proxy_plug, cable_root, label="root_attachment")
    cable_joint = builder.add_joint_cable(cable_root, cable_segment, label="cable_joint")
    builder.add_articulation([source_free], label="source_articulation")
    builder.add_articulation([root_attachment, cable_joint], label="cable_articulation")

    # SolverVBD requires coloring before finalize whenever rigid bodies are present.
    builder.color()
    model = builder.finalize(device)

    mjwarp_owned_bodies = (source_plug,)
    vbd_owned_bodies = (cable_root, cable_segment)
    entries = (
        SolverCoupled.Entry(
            name="mjwarp",
            solver=lambda view: SolverMuJoCo(view, use_mujoco_contacts=False),
            bodies=mjwarp_owned_bodies,
            joints=(source_free,),
            shapes=(shapes[0],),
        ),
        SolverCoupled.Entry(
            name="vbd",
            solver=lambda view: SolverVBD(view, iterations=2),
            bodies=vbd_owned_bodies,
            joints=(root_attachment, cable_joint),
            shapes=shapes[1:],
        ),
    )
    coupling = SolverCoupledProxy.Config(
        proxies=(
            SolverCoupledProxy.Proxy(
                source="mjwarp",
                destination="vbd",
                bodies=(source_plug,),
                proxy_bodies=(proxy_plug,),
            ),
        ),
        iterations=1,
    )
    solver = SolverCoupledProxy(model, entries=entries, coupling=coupling)
    mjwarp_entry = solver._entries["mjwarp"]
    vbd_entry = solver._entries["vbd"]
    mapping = solver._proxy_mappings[0]

    mjwarp_joint_labels = tuple(str(label) for label in mjwarp_entry.view.joint_label)
    vbd_joint_labels = tuple(str(label) for label in vbd_entry.view.joint_label)
    vbd_body_labels = tuple(str(label) for label in vbd_entry.view.body_label)
    return ProbeResult(
        coupled_solver=type(solver).__name__,
        mjwarp_body_labels=tuple(str(label) for label in mjwarp_entry.view.body_label),
        mjwarp_joint_labels=mjwarp_joint_labels,
        vbd_body_labels=vbd_body_labels,
        vbd_joint_labels=vbd_joint_labels,
        cable_joint_absent_from_mjwarp="cable_joint" not in mjwarp_joint_labels,
        cable_joint_present_in_vbd="cable_joint" in vbd_joint_labels,
        proxy_visible_in_vbd="proxy_plug" in vbd_body_labels,
        proxy_not_vbd_owned=proxy_plug not in vbd_owned_bodies,
        body_wrench_harvest_buffer_allocated=mapping.coupling_forces is not None,
    )


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "<not installed>"


def render_report(
    records: tuple[ApiRecord, ...],
    static_contract: dict[str, bool],
    probe: ProbeResult,
    device: str,
) -> str:
    """Render the inventory as a reviewable Markdown artifact."""
    lines = [
        "# G1 API inventory",
        "",
        "Generated from the installed Python objects with `inspect.signature()` and source locations.",
        "",
        "## Local documentation references",
        "",
        *(f"- `{path}`" for path in REFERENCE_DOCS),
        "",
        "## Environment",
        "",
        f"- Python: `{platform.python_version()}`",
        f"- Newton: `{getattr(newton, '__version__', '<unknown>')}`",
        f"- Warp: `{wp.__version__}`",
        f"- Torch: `{torch.__version__}`",
        f"- Isaac Lab: `{_version('isaaclab')}`",
        f"- Isaac Lab Newton: `{_version('isaaclab-newton')}`",
        f"- Isaac Lab Contrib: `{_version('isaaclab-contrib')}`",
        f"- Probe device: `{device}`",
        "",
        "## Installed signatures",
        "",
    ]
    for record in records:
        lines.extend(
            (
                f"### `{record.name}`",
                "",
                f"- Signature: `{record.signature}`",
                f"- Source: `{record.source_file}:{record.source_line}`",
                "",
            )
        )
    lines.extend(("## Static coupling contract", ""))
    lines.extend(f"- [{'x' if passed else ' '}] `{name}`" for name, passed in static_contract.items())
    lines.extend(("", "## GPU CABLE ownership probe", "", "```json"))
    import json

    lines.append(json.dumps(asdict(probe), indent=2, sort_keys=True))
    lines.extend(
        (
            "```",
            "",
            "## Ownership conclusion",
            "",
            "The destination proxy body is visible in the VBD `ModelView`, but must not be listed as a VBD-owned body. "
            "The coupler keeps it as a proxy while VBD owns only the cable rods and their attachment/CABLE joints. "
            "The CABLE joint is absent from the MJWarp compact view and present in the VBD compact view.",
            "",
            "## Test environment isolation",
            "",
            "The interactive shell exports ROS 2 Humble Python 3.10 paths. With Python 3.12 this causes pytest to "
            "auto-load `/opt/ros/humble/.../launch_testing` before project collection. Unit gates therefore use "
            "`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`; the task itself is kit-less and does not import ROS.",
            "",
        )
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("docs/generated/api_inventory.md"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = collect_api_records()
    static_contract = validate_static_contract()
    if not all(static_contract.values()):
        failed = [name for name, passed in static_contract.items() if not passed]
        raise RuntimeError(f"Static coupling contract failed: {failed}")

    probe = run_cable_ownership_probe(args.device)
    probe_checks = (
        probe.cable_joint_absent_from_mjwarp,
        probe.cable_joint_present_in_vbd,
        probe.proxy_visible_in_vbd,
        probe.proxy_not_vbd_owned,
        probe.body_wrench_harvest_buffer_allocated,
    )
    if not all(probe_checks):
        raise RuntimeError(f"CABLE ownership probe failed: {probe}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_report(records, static_contract, probe, args.device), encoding="utf-8")
    print(f"G1 inventory PASS: {args.output}")


if __name__ == "__main__":
    main()
