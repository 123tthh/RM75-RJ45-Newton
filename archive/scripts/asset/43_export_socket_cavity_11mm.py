# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/manual_standalone_python.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/physics_static_collision.md
"""Export a copied RJ51 socket USD whose procedural cavity collision depth is 11 mm.

The current training scene keeps the active procedural socket collision boxes in
``assets/scenes/5.usd`` under ``/World/socket/base_link/procedural_socket``.
This script creates a separate asset layer and does not edit the production
scene or the original socket asset.
"""

from __future__ import annotations

from pathlib import Path
import shutil

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCENE_PATH = PROJECT_ROOT / "assets/scenes/5.usd"
OUTPUT_DIR = PROJECT_ROOT / "assets/socket/rj51_socket_usda/rj51_socket_cavity_11mm"
OUTPUT_PATH = OUTPUT_DIR / "rj51_socket_cavity_11mm.usda"
OUTPUT_SCENE_PATH = PROJECT_ROOT / "assets/scenes/5_socket_11mm.usd"
SOURCE_SOCKET_PAYLOAD = "../rj51_socket/rj51_socket.usda"
SCENE_SOCKET_PAYLOAD = "../socket/rj51_socket_usda/rj51_socket_cavity_11mm/rj51_socket_cavity_11mm.usda"

SOURCE_SOCKET_PRIM = "/World/socket"
SOURCE_PROCEDURAL_PATH = f"{SOURCE_SOCKET_PRIM}/base_link/procedural_socket"
OUTPUT_ROOT = "/rj51_socket_cavity_11mm"
OUTPUT_PROCEDURAL_PATH = f"{OUTPUT_ROOT}/base_link/procedural_socket"

# The scene scales the socket's local millimetre-like Y coordinate by this value.
# 11 mm world depth is therefore 11 / scale_y local units.
TARGET_TOTAL_CAVITY_DEPTH_M = 0.011
BOX_NAMES = ("wall_x_min", "wall_x_max", "wall_z_min", "wall_z_max", "backstop")


def _xform_values(prim: Usd.Prim) -> dict[str, Gf.Vec3d]:
    values: dict[str, Gf.Vec3d] = {}
    for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
        if op.GetOpName() == "xformOp:translate":
            values["translate"] = Gf.Vec3d(op.Get())
        elif op.GetOpName() == "xformOp:scale":
            values["scale"] = Gf.Vec3d(op.Get())
    missing = {"translate", "scale"} - set(values)
    if missing:
        raise RuntimeError(f"Missing xform ops on {prim.GetPath()}: {sorted(missing)}")
    return values


def _read_source_boxes(stage: Usd.Stage) -> dict[str, dict[str, Gf.Vec3d]]:
    boxes: dict[str, dict[str, Gf.Vec3d]] = {}
    for name in BOX_NAMES:
        path = f"{SOURCE_PROCEDURAL_PATH}/{name}"
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError(f"Source procedural socket box not found: {path}")
        boxes[name] = _xform_values(prim)
    return boxes


def _cavity_bounds_from_boxes(boxes: dict[str, dict[str, Gf.Vec3d]]) -> tuple[float, float, float, float, float]:
    wall_x_min = boxes["wall_x_min"]
    wall_x_max = boxes["wall_x_max"]
    wall_z_min = boxes["wall_z_min"]
    wall_z_max = boxes["wall_z_max"]
    cavity_min_x = float(wall_x_min["translate"][0] + 0.5 * wall_x_min["scale"][0])
    cavity_max_x = float(wall_x_max["translate"][0] - 0.5 * wall_x_max["scale"][0])
    cavity_min_z = float(wall_z_min["translate"][2] + 0.5 * wall_z_min["scale"][2])
    cavity_max_z = float(wall_z_max["translate"][2] - 0.5 * wall_z_max["scale"][2])
    mouth_y = min(float(box["translate"][1] - 0.5 * box["scale"][1]) for box in boxes.values())
    return cavity_min_x, cavity_max_x, cavity_min_z, cavity_max_z, mouth_y


def _define_box(stage: Usd.Stage, name: str, minimum: Gf.Vec3d, maximum: Gf.Vec3d) -> None:
    center = (minimum + maximum) * 0.5
    size = maximum - minimum
    cube = UsdGeom.Cube.Define(stage, f"{OUTPUT_PROCEDURAL_PATH}/{name}")
    cube.GetSizeAttr().Set(1.0)
    cube.CreateDisplayColorAttr([Gf.Vec3f(0.52, 0.56, 0.60)])
    xform = UsdGeom.Xformable(cube.GetPrim())
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(center)
    xform.AddScaleOp().Set(size)
    collision_api = UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    collision_api.CreateCollisionEnabledAttr(True)


def _author_socket_asset(source_stage: Usd.Stage) -> None:
    socket_prim = source_stage.GetPrimAtPath(SOURCE_SOCKET_PRIM)
    if not socket_prim.IsValid():
        raise RuntimeError(f"Source socket prim not found: {SOURCE_SOCKET_PRIM}")
    socket_scale = Gf.Vec3d(socket_prim.GetAttribute("xformOp:scale").Get())
    if abs(float(socket_scale[1])) < 1.0e-12:
        raise RuntimeError(f"Invalid socket scale on source scene: {socket_scale}")

    source_boxes = _read_source_boxes(source_stage)
    cavity_min_x, cavity_max_x, cavity_min_z, cavity_max_z, mouth_y = _cavity_bounds_from_boxes(source_boxes)
    target_depth_local = TARGET_TOTAL_CAVITY_DEPTH_M / float(socket_scale[1])
    target_back_y = mouth_y + target_depth_local
    backstop_thickness = float(source_boxes["backstop"]["scale"][1])
    outer_min_y = mouth_y
    outer_max_y = target_back_y
    backstop_min_y = target_back_y - backstop_thickness

    outer_min_x = float(source_boxes["wall_x_min"]["translate"][0] - 0.5 * source_boxes["wall_x_min"]["scale"][0])
    outer_max_x = float(source_boxes["wall_x_max"]["translate"][0] + 0.5 * source_boxes["wall_x_max"]["scale"][0])
    outer_min_z = float(source_boxes["wall_z_min"]["translate"][2] - 0.5 * source_boxes["wall_z_min"]["scale"][2])
    outer_max_z = float(source_boxes["wall_z_max"]["translate"][2] + 0.5 * source_boxes["wall_z_max"]["scale"][2])

    stage = Usd.Stage.CreateNew(str(OUTPUT_PATH))
    stage.SetMetadata("defaultPrim", "rj51_socket_cavity_11mm")
    stage.SetMetadata("metersPerUnit", 1.0)
    stage.SetMetadata("upAxis", "Z")

    root = UsdGeom.Xform.Define(stage, OUTPUT_ROOT)
    root.GetPrim().GetPayloads().AddPayload(SOURCE_SOCKET_PAYLOAD)

    for child in ("visuals", "collisions"):
        prim = stage.OverridePrim(f"{OUTPUT_ROOT}/base_link/{child}")
        UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    old_collision_child = stage.OverridePrim(f"{OUTPUT_ROOT}/base_link/collisions/collision_0/child_0")
    UsdPhysics.CollisionAPI.Apply(old_collision_child).CreateCollisionEnabledAttr(False)

    UsdGeom.Xform.Define(stage, OUTPUT_PROCEDURAL_PATH)
    _define_box(stage, "wall_x_min", Gf.Vec3d(outer_min_x, outer_min_y, outer_min_z), Gf.Vec3d(cavity_min_x, outer_max_y, outer_max_z))
    _define_box(stage, "wall_x_max", Gf.Vec3d(cavity_max_x, outer_min_y, outer_min_z), Gf.Vec3d(outer_max_x, outer_max_y, outer_max_z))
    _define_box(stage, "wall_z_min", Gf.Vec3d(cavity_min_x, outer_min_y, outer_min_z), Gf.Vec3d(cavity_max_x, outer_max_y, cavity_min_z))
    _define_box(stage, "wall_z_max", Gf.Vec3d(cavity_min_x, outer_min_y, cavity_max_z), Gf.Vec3d(cavity_max_x, outer_max_y, outer_max_z))
    _define_box(stage, "backstop", Gf.Vec3d(cavity_min_x, backstop_min_y, cavity_min_z), Gf.Vec3d(cavity_max_x, target_back_y, cavity_max_z))

    stage.GetRootLayer().Save()
    print(f"output={OUTPUT_PATH}")
    print(f"source_scene={SCENE_PATH}")
    print(f"source_socket_scale={socket_scale}")
    print(f"target_depth_world_m={TARGET_TOTAL_CAVITY_DEPTH_M:.9f}")
    print(f"target_depth_local={target_depth_local:.9f}")
    print(f"mouth_y_local={mouth_y:.9f}")
    print(f"backstop_outer_y_local={target_back_y:.9f}")


def _author_scene_copy() -> None:
    shutil.copy2(SCENE_PATH, OUTPUT_SCENE_PATH)
    copied_stage = Usd.Stage.Open(str(OUTPUT_SCENE_PATH), load=Usd.Stage.LoadNone)
    if copied_stage is None:
        raise RuntimeError(f"Unable to open exported scene copy: {OUTPUT_SCENE_PATH}")
    socket_prim = copied_stage.GetPrimAtPath(SOURCE_SOCKET_PRIM)
    if not socket_prim.IsValid():
        raise RuntimeError(f"Socket prim missing from scene copy: {SOURCE_SOCKET_PRIM}")
    payloads = socket_prim.GetPayloads()
    payloads.ClearPayloads()
    payloads.AddPayload(SCENE_SOCKET_PAYLOAD)
    copied_stage.RemovePrim(f"{SOURCE_SOCKET_PRIM}/base_link/procedural_socket")
    copied_stage.GetRootLayer().Save()
    print(f"scene_output={OUTPUT_SCENE_PATH}")
    print(f"scene_socket_payload={SCENE_SOCKET_PAYLOAD}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    source_stage = Usd.Stage.Open(str(SCENE_PATH), load=Usd.Stage.LoadAll)
    if source_stage is None:
        raise RuntimeError(f"Unable to open source scene: {SCENE_PATH}")
    _author_socket_asset(source_stage)
    _author_scene_copy()


if __name__ == "__main__":
    main()
