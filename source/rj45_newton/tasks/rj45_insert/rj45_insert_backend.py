# 本地文档参考：
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/overview/core-concepts/physical-backends/newton/newton-manager-abstraction.md
"""Newton、Warp 与 MJWarp 专用 API 的唯一导入边界。"""

from __future__ import annotations

from typing import Any


def load_backend_modules() -> tuple[Any, Any, Any]:
    """在 Isaac 运行时完成初始化后，延迟加载物理后端模块。"""
    import newton
    import warp
    from newton.solvers import SolverMuJoCo

    return newton, warp, SolverMuJoCo


def make_newton_physics_cfg() -> Any:
    """构造 Isaac Lab 的 MJWarp/Newton 物理管理器配置，避免导入泄漏到模块加载阶段。"""
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    return NewtonCfg(num_substeps=4, use_cuda_graph=False, solver_cfg=MJWarpSolverCfg())
