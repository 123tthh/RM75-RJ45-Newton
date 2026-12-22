#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/installation.md
"""T0.1: verify the pre-installed Isaac Lab Newton runtime."""

from __future__ import annotations

import importlib
from importlib import metadata
from types import ModuleType


def _version(module: ModuleType, distribution: str | None = None) -> str:
    """Return the best version string exposed by an imported package."""
    value = getattr(module, "__version__", None)
    if value is not None:
        return str(value)
    if distribution is not None:
        try:
            return metadata.version(distribution)
        except metadata.PackageNotFoundError:
            pass
    return "unknown (import succeeded)"


def main() -> None:
    """Import required packages and report CUDA/runtime versions."""
    torch = importlib.import_module("torch")
    packages = (
        ("newton", "newton"),
        ("warp", "warp-lang"),
        ("isaaclab", "isaaclab"),
        ("isaaclab_newton", "isaaclab-newton"),
        ("rsl_rl", "rsl-rl"),
    )

    print(f"torch: {_version(torch, 'torch')}")
    print(f"torch.cuda.is_available: {torch.cuda.is_available()}")
    assert torch.cuda.is_available(), "CUDA is required by the Newton training runtime"
    print(f"GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}")

    for module_name, distribution_name in packages:
        module = importlib.import_module(module_name)
        print(f"{module_name}: {_version(module, distribution_name)}")


if __name__ == "__main__":
    main()
