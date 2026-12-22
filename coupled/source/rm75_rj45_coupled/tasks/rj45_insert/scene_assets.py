# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/open_usd.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/physics_static_collision.md
# /home/gtk/newton_rm75_ws/external/IsaacLab/source/isaaclab_newton/test/cloner/test_collision_approximation.py
# /home/gtk/newton_rm75_ws/external/IsaacLab/source/isaaclab_newton/isaaclab_newton/sim/schemas/schemas_cfg.py
"""Author the verified upright socket and colliding worktable into env_0."""

from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.sim import schemas as sim_schemas
from isaaclab_newton.sim.schemas import NewtonSDFCollisionPropertiesCfg

from pxr import Gf, Usd, UsdGeom, UsdPhysics


TABLE_TOP_CENTER_M = (0.0, -0.35, 0.737)
TABLE_TOP_SIZE_M = (1.8, 1.2, 0.05)
TABLE_BASE_CENTER_M = (0.0, -0.35, 0.35)
TABLE_BASE_SIZE_M = (1.5, 0.9, 0.70)
TABLE_SURFACE_Z_M = 0.762

SOCKET_POSITION_M = (-0.0089489848066789, -0.5000909279557826, 0.7747499998)
SOCKET_QUAT_XYZW = (0.0, -0.7071067811865476, 0.7071067811865475, 0.0)
SOCKET_MOUTH_POSITION_M = (-0.0089489848066789, -0.5000909279557826, 0.7874999996)
SOCKET_OUTWARD_AXIS = (0.0, 0.0, 1.0)
SOCKET_UNIFORM_SCALE_DEFAULT = 1.0


def socket_pose_for_uniform_scale(
    uniform_scale: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return socket-root and mouth positions with its base fixed to the table.

    The verified socket is upright: its base rests on ``TABLE_SURFACE_Z_M`` and
    its mouth lies on world +Z.  Uniform USD scaling about its root would lift
    the base, so this C-line helper re-anchors the root to preserve the base
    contact plane and moves the mouth/reference by the same scale.
    """
    scale = float(uniform_scale)
    if scale <= 0.0:
        raise ValueError(f"socket uniform scale must be positive, got {uniform_scale!r}")

    def _scaled_z(z: float) -> float:
        return TABLE_SURFACE_Z_M + scale * (z - TABLE_SURFACE_Z_M)

    return (
        (SOCKET_POSITION_M[0], SOCKET_POSITION_M[1], _scaled_z(SOCKET_POSITION_M[2])),
        (
            SOCKET_MOUTH_POSITION_M[0],
            SOCKET_MOUTH_POSITION_M[1],
            _scaled_z(SOCKET_MOUTH_POSITION_M[2]),
        ),
    )


def _read_obj(path: Path) -> tuple[list[tuple[float, float, float]], list[int], list[int]]:
    points: list[tuple[float, float, float]] = []
    face_counts: list[int] = []
    face_indices: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            points.append(tuple(float(value) for value in fields[1:4]))
        elif fields[0] == "f":
            polygon = [int(value.split("/", 1)[0]) - 1 for value in fields[1:]]
            if len(polygon) < 3:
                raise RuntimeError(f"OBJ face has fewer than three vertices: {line}")
            for index in range(1, len(polygon) - 1):
                face_counts.append(3)
                face_indices.extend((polygon[0], polygon[index], polygon[index + 1]))
    if not points or not face_counts:
        raise RuntimeError(f"OBJ contains no renderable mesh: {path}")
    return points, face_counts, face_indices


def author_static_obj(
    *,
    stage: Usd.Stage,
    prim_path: str,
    obj_path: Path,
    translation: tuple[float, float, float],
    quaternion_xyzw: tuple[float, float, float, float],
    color: tuple[float, float, float],
    newton_sdf: bool = False,
    collision_enabled: bool = True,
    uniform_scale: float = SOCKET_UNIFORM_SCALE_DEFAULT,
    local_scale: tuple[float, float, float] | None = None,
) -> None:
    """Create one visible, static, triangle-mesh collider from an OBJ."""
    points, face_counts, face_indices = _read_obj(obj_path)
    root = UsdGeom.Xform.Define(stage, prim_path)
    root_xform = UsdGeom.Xformable(root.GetPrim())
    root_xform.AddTranslateOp().Set(Gf.Vec3d(*translation))
    x, y, z, w = quaternion_xyzw
    root_xform.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
    if local_scale is not None:
        sx, sy, sz = (float(value) for value in local_scale)
        if not (sx > 0.0 and sy > 0.0 and sz > 0.0):
            raise ValueError(f"local_scale must be all positive, got {local_scale!r}")
        if uniform_scale != SOCKET_UNIFORM_SCALE_DEFAULT:
            raise ValueError("Pass exactly one of uniform_scale or local_scale")
        # Preserve Translate -> Orient -> Scale order: scale is innermost and
        # therefore acts in the mesh-local frame, before the upright rotation.
        root_xform.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
    else:
        scale = float(uniform_scale)
        if scale <= 0.0:
            raise ValueError(f"uniform_scale must be positive, got {uniform_scale!r}")
        root_xform.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))

    mesh = UsdGeom.Mesh.Define(stage, f"{prim_path}/geometry")
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(face_counts)
    mesh.CreateFaceVertexIndicesAttr(face_indices)
    mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    mesh.CreateDoubleSidedAttr(True)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(bool(collision_enabled))
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr().Set("none")
    if newton_sdf and collision_enabled:
        # Match the official RJ45 contact example's mesh SDF recipe.  This is
        # collision cooking only, not hydroelastic contact and not a geometry
        # scale/clearance edit.
        sim_schemas.define_collision_properties(
            f"{prim_path}/geometry",
            NewtonSDFCollisionPropertiesCfg(
                collision_enabled=True,
                # RJ45 clearance is millimetre-scale.  Raise the official
                # socket SDF cooking cap from 128 to 256 so the local signed
                # distance field resolves the lip/interior at roughly half
                # the prior voxel width without changing mesh geometry.
                sdf_max_resolution=256,
                sdf_narrow_band_inner=-0.004,
                sdf_narrow_band_outer=0.004,
                sdf_padding=0.002,
            ),
            stage=stage,
        )


def spawn_fixture_scene(
    *,
    stage: Usd.Stage,
    socket_obj: Path,
    socket_sdf_collision: bool = False,
    socket_stage_collision: bool = True,
    socket_uniform_scale: float = SOCKET_UNIFORM_SCALE_DEFAULT,
    socket_local_scale: tuple[float, float, float] | None = None,
) -> None:
    """Spawn table and socket under env_0 so the cloner reproduces both."""
    collision = sim_utils.CollisionPropertiesCfg(collision_enabled=True)
    top_cfg = sim_utils.CuboidCfg(
        size=TABLE_TOP_SIZE_M,
        collision_props=collision,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.42, 0.26, 0.14)),
    )
    top_cfg.func(
        "/World/envs/env_0/TableTop",
        top_cfg,
        translation=TABLE_TOP_CENTER_M,
    )
    base_cfg = sim_utils.CuboidCfg(
        size=TABLE_BASE_SIZE_M,
        collision_props=collision,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.92, 0.88)),
    )
    base_cfg.func(
        "/World/envs/env_0/TableBase",
        base_cfg,
        translation=TABLE_BASE_CENTER_M,
    )
    if socket_local_scale is None:
        socket_position, _ = socket_pose_for_uniform_scale(socket_uniform_scale)
        effective_uniform_scale = socket_uniform_scale
    else:
        # mesh-local Y is the insertion/depth axis and stays exactly 1.0 for
        # the anisotropic task.  Thus both the tabletop base and mouth Z stay
        # at their established geometry anchors without compensation.
        socket_position = SOCKET_POSITION_M
        effective_uniform_scale = SOCKET_UNIFORM_SCALE_DEFAULT
    author_static_obj(
        stage=stage,
        prim_path="/World/envs/env_0/Socket",
        obj_path=socket_obj,
        translation=socket_position,
        quaternion_xyzw=SOCKET_QUAT_XYZW,
        color=(0.20, 0.80, 0.35),
        newton_sdf=socket_sdf_collision,
        collision_enabled=socket_stage_collision,
        uniform_scale=effective_uniform_scale,
        local_scale=socket_local_scale,
    )
