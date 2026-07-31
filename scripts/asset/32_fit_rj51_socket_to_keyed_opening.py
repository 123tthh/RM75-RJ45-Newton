# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/physics_static_collision.md
"""Fit the rj51 socket in scene 5 to the measured RJ45 keyed opening."""

from __future__ import annotations

from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = PROJECT_ROOT / "assets/scenes/5.usd"
SOCKET_PRIM_PATH = "/World/socket"
LEGACY_SOCKET_PRIM_PATH = "/World/Socket"

# The imported mesh coordinates are numerically millimetres despite the asset
# declaring metersPerUnit=1. Match the previous socket's measured inner lip.
SOURCE_OPENING_WIDTH_MM = 13.0
SOURCE_OPENING_HEIGHT_MM = 9.8
PLUG_MAX_WIDTH_MM = 14.1799897
PLUG_MAX_HEIGHT_MM = 10.49999846
# The measured physical cavity is approximately 13 x 14 mm. The current plug
# is 14.18 x 10.50 mm, so 15.0 x 13.5 mm stays close to the measured envelope
# while providing 0.41 mm lateral clearance per side for controlled insertion.
TARGET_OPENING_WIDTH_MM = 15.0
TARGET_OPENING_HEIGHT_MM = 13.5
SOURCE_OPENING_CENTER = Gf.Vec3d(7.65000027, 0.0, 10.7024989)
SOURCE_VISUAL_OFFSET = Gf.Vec3d(-1.5867984368257382, -5.568831136038028, 2.5103118803918414)
VISUAL_OPENING_CENTER = SOURCE_OPENING_CENTER + SOURCE_VISUAL_OFFSET
SOURCE_OUTER_MIN = Gf.Vec3d(0.0, 0.0, 0.0024996697902679443) + SOURCE_VISUAL_OFFSET
SOURCE_OUTER_MAX = Gf.Vec3d(15.300000190734863, 19.899999618530273, 16.10249900817871) + SOURCE_VISUAL_OFFSET
SOURCE_CAVITY_MIN = Gf.Vec3d(1.1499998569488525, 0.0, 5.802499294281006) + SOURCE_VISUAL_OFFSET
SOURCE_CAVITY_MAX = Gf.Vec3d(14.15000057220459, 19.899999618530273, 15.602499008178711) + SOURCE_VISUAL_OFFSET
PROCEDURAL_SOCKET_PATH = f"{SOCKET_PRIM_PATH}/base_link/procedural_socket"
OLD_VISUAL_PATH = f"{SOCKET_PRIM_PATH}/base_link/visuals"
OLD_COLLISION_PATH = f"{SOCKET_PRIM_PATH}/base_link/collisions"
SUPPORT_PATH = "/World/Cube"


def _define_box(stage: Usd.Stage, name: str, minimum: Gf.Vec3d, maximum: Gf.Vec3d) -> None:
    center = (minimum + maximum) * 0.5
    size = maximum - minimum
    cube = UsdGeom.Cube.Define(stage, f"{PROCEDURAL_SOCKET_PATH}/{name}")
    cube.GetSizeAttr().Set(1.0)
    cube.CreateDisplayColorAttr([Gf.Vec3f(0.52, 0.56, 0.60)])
    xform = UsdGeom.Xformable(cube.GetPrim())
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(center)
    xform.AddScaleOp().Set(size)
    collision_api = UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    collision_api.CreateCollisionEnabledAttr(True)


def _author_procedural_socket(stage: Usd.Stage) -> None:
    if stage.GetPrimAtPath(PROCEDURAL_SOCKET_PATH).IsValid():
        stage.RemovePrim(PROCEDURAL_SOCKET_PATH)
    UsdGeom.Xform.Define(stage, PROCEDURAL_SOCKET_PATH)

    outer_min, outer_max = SOURCE_OUTER_MIN, SOURCE_OUTER_MAX
    cavity_min, cavity_max = SOURCE_CAVITY_MIN, SOURCE_CAVITY_MAX
    _define_box(
        stage,
        "wall_x_min",
        outer_min,
        Gf.Vec3d(cavity_min[0], outer_max[1], outer_max[2]),
    )
    _define_box(
        stage,
        "wall_x_max",
        Gf.Vec3d(cavity_max[0], outer_min[1], outer_min[2]),
        outer_max,
    )
    _define_box(
        stage,
        "wall_z_min",
        Gf.Vec3d(cavity_min[0], outer_min[1], outer_min[2]),
        Gf.Vec3d(cavity_max[0], outer_max[1], cavity_min[2]),
    )
    _define_box(
        stage,
        "wall_z_max",
        Gf.Vec3d(cavity_min[0], outer_min[1], cavity_max[2]),
        Gf.Vec3d(cavity_max[0], outer_max[1], outer_max[2]),
    )
    _define_box(
        stage,
        "backstop",
        Gf.Vec3d(cavity_min[0], outer_max[1] - 0.5, cavity_min[2]),
        Gf.Vec3d(cavity_max[0], outer_max[1], cavity_max[2]),
    )

    old_visual = stage.GetPrimAtPath(OLD_VISUAL_PATH)
    if old_visual.IsValid():
        UsdGeom.Imageable(old_visual).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    old_collision = stage.GetPrimAtPath(OLD_COLLISION_PATH)
    if old_collision.IsValid():
        UsdGeom.Imageable(old_collision).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        for child in Usd.PrimRange(old_collision, Usd.TraverseInstanceProxies()):
            if child.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr(False)


def main() -> None:
    stage = Usd.Stage.Open(str(SCENE_PATH), load=Usd.Stage.LoadAll)
    if stage is None:
        raise RuntimeError(f"Unable to open scene: {SCENE_PATH}")

    prim = stage.GetPrimAtPath(SOCKET_PRIM_PATH)
    if not prim.IsValid() and stage.GetPrimAtPath(LEGACY_SOCKET_PRIM_PATH).IsValid():
        edit = Sdf.BatchNamespaceEdit()
        edit.Add(Sdf.Path(LEGACY_SOCKET_PRIM_PATH), Sdf.Path(SOCKET_PRIM_PATH))
        if not stage.GetRootLayer().Apply(edit):
            raise RuntimeError(f"Unable to rename {LEGACY_SOCKET_PRIM_PATH} to {SOCKET_PRIM_PATH}")
        prim = stage.GetPrimAtPath(SOCKET_PRIM_PATH)
    if not prim.IsValid():
        raise RuntimeError(f"Socket prim not found: {SOCKET_PRIM_PATH}")

    translate_attr = prim.GetAttribute("xformOp:translate")
    rotate_attr = prim.GetAttribute("xformOp:rotateZYX")
    scale_attr = prim.GetAttribute("xformOp:scale")
    if not all((translate_attr.IsValid(), rotate_attr.IsValid(), scale_attr.IsValid())):
        raise RuntimeError(f"Expected translate/rotateZYX/scale ops on {SOCKET_PRIM_PATH}")

    rotation = rotate_attr.Get()
    if rotation is None or any(abs(float(a) - b) > 1.0e-6 for a, b in zip(rotation, (-90.0, 0.0, 0.0))):
        raise RuntimeError(f"Unexpected socket rotation; refusing to change direction: {rotation}")

    old_transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    old_visual_mouth_world = old_transform.Transform(VISUAL_OPENING_CENTER)
    support = stage.GetPrimAtPath(SUPPORT_PATH)
    if not support.IsValid():
        raise RuntimeError(f"Support prim not found: {SUPPORT_PATH}")
    bounds = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
    ).ComputeWorldBound(support).ComputeAlignedRange()
    support_top_z = float(bounds.GetMax()[2])

    scale_x = TARGET_OPENING_WIDTH_MM / SOURCE_OPENING_WIDTH_MM / 1000.0
    scale_y = scale_x
    scale_z = TARGET_OPENING_HEIGHT_MM / SOURCE_OPENING_HEIGHT_MM / 1000.0
    scale = Gf.Vec3d(scale_x, scale_y, scale_z)

    # Preserve the current visual mouth X/Y. Seat the shell's deepest point on
    # the Cube so the opening height follows from its scaled physical depth.
    translate = Gf.Vec3d(
        float(old_visual_mouth_world[0]) - scale_x * VISUAL_OPENING_CENTER[0],
        float(old_visual_mouth_world[1]) - scale_z * VISUAL_OPENING_CENTER[2],
        support_top_z + scale_y * SOURCE_OUTER_MAX[1],
    )

    print(f"scene={SCENE_PATH}")
    print(f"prim={SOCKET_PRIM_PATH}")
    print(f"old_translate={translate_attr.Get()}")
    print(f"old_rotation={rotation}")
    print(f"old_scale={scale_attr.Get()}")

    stage.SetEditTarget(stage.GetRootLayer())
    translate_attr.Set(translate)
    scale_attr.Set(scale)
    _author_procedural_socket(stage)
    stage.GetRootLayer().Save()

    print(f"new_translate={translate}")
    print(f"new_rotation={rotation}")
    print(f"new_scale={scale}")
    print(
        "fitted_opening_mm="
        f"({SOURCE_OPENING_WIDTH_MM * scale_x * 1000.0:.6f}, "
        f"{SOURCE_OPENING_HEIGHT_MM * scale_z * 1000.0:.6f})"
    )
    new_transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    print(f"visual_opening_center_local={VISUAL_OPENING_CENTER}")
    print(f"visual_opening_center_world={new_transform.Transform(VISUAL_OPENING_CENTER)}")
    print(f"support_top_z={support_top_z:.9f}")
    print("collision_shell=5 aligned static boxes; legacy visual hidden; legacy triangle collision disabled")


if __name__ == "__main__":
    main()
