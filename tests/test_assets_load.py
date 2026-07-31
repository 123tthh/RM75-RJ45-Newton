# Local documentation reference:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/import_urdf.md
from pathlib import Path


def test_active_assets_exist():
    root = Path(__file__).parents[1]
    assert (root / "assets/scenes/5.usd").is_file()
    assert (root / "assets/scenes/RM75_fixed_gripper.usd").is_file()
    assert (root / "assets/RM75_FIXED_GRIPPER/RM75_fixed_gripper.usd").is_file()
    assert (
        root
        / "assets/RM75_FIXED_GRIPPER"
        / "EG2_4C2_rigid_RM75_6F_EG2_4C2_rj45_plug_rj45_plug_3"
        / "payloads/base.usda"
    ).is_file()
    assert (
        root
        / "assets/RM75_FIXED_GRIPPER"
        / "EG2_4C2_rigid_RM75_6F_EG2_4C2_rj45_plug_rj45_plug.urdf"
    ).is_file()
    assert (
        root / "assets/socket/rj51_socket_usda/rj51_socket/rj51_socket.usda"
    ).is_file()


def test_runtime_code_does_not_reference_asset_archive():
    root = Path(__file__).parents[1]
    checked_roots = (root / "source", root / "configs")
    offenders = []
    for checked_root in checked_roots:
        for path in checked_root.rglob("*"):
            if path.suffix not in {".py", ".yaml", ".yml"}:
                continue
            if "assets/archive/" in path.read_text(encoding="utf-8"):
                offenders.append(str(path.relative_to(root)))
    assert offenders == []
