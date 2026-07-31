# 参考本地文档:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/intro_to_usd.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/development_tools/omniverse_script_editor.md
"""
Isaac Sim 6.0.1 Script Editor 脚本 - 全景完整版
导出当前 Stage 的完整结构 + 核心环境物理状态

"""

import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf
import os
import datetime

# ============================================================
# 配置
# ============================================================
OUTPUT_PATH = "/home/gtk/rj45_newton_insertion/logs/scene_structure.md"
ROBOT_ROOT = "/World/RM75_fixed_gripper"
MAX_DEPTH = 12

# 目标采集组件白名单 (新增)
TARGET_ENV_GROUPS = ["Pallet", "ConveyorGroup", "Back_ConveyorGroup"]

# ============================================================
# 工具函数
# ============================================================
stage = omni.usd.get_context().get_stage()

def safe_has_api(prim, api_name_str):
    try:
        applied = prim.GetAppliedSchemas()
        for schema in applied:
            if api_name_str in schema:
                return True
    except Exception:
        pass
    return False

def get_prim_type_label(prim):
    labels = []
    type_name = prim.GetTypeName()
    if type_name:
        labels.append(type_name)
    if safe_has_api(prim, "PhysicsArticulationRootAPI"):
        labels.append("ArticulationRoot")
    if safe_has_api(prim, "PhysicsRigidBodyAPI"):
        labels.append("RigidBody")
    if safe_has_api(prim, "PhysicsCollisionAPI"):
        labels.append("Collision")
    if safe_has_api(prim, "PhysicsDriveAPI"):
        labels.append("Drive")
    return ", ".join(labels) if labels else "Xform"

def is_joint_prim(prim):
    joint_types = [
        "PhysicsRevoluteJoint", "PhysicsPrismaticJoint",
        "PhysicsFixedJoint", "PhysicsSphericalJoint",
        "PhysicsJoint", "PhysicsD6Joint",
    ]
    return type_name in joint_types if (type_name := prim.GetTypeName()) else False

def is_collision_prim(prim):
    return safe_has_api(prim, "PhysicsCollisionAPI")

def traverse_prim(prim, depth, lines, stats):
    if depth > MAX_DEPTH:
        return
    type_label = get_prim_type_label(prim)
    indent = "  " * depth
    name = prim.GetName()
    type_name = prim.GetTypeName()

    stats["total"] += 1
    if type_name:
        stats["types"][type_name] = stats["types"].get(type_name, 0) + 1

    icon = ""
    if safe_has_api(prim, "PhysicsArticulationRootAPI"): icon = " 🤖"
    elif type_name == "Camera": icon = " 📷"
    elif is_joint_prim(prim): icon = " 🔗"
    elif is_collision_prim(prim): icon = " 💥"

    lines.append(f"{indent}- {name} `[{type_label}]`{icon}")
    for child in prim.GetChildren():
        traverse_prim(child, depth + 1, lines, stats)

# ============================================================
# 主逻辑
# ============================================================
lines = []
lines.append("# Isaac Sim Stage 结构导出 (含物理诊断)")
lines.append(f"> 生成时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
lines.append(f"> Stage: {stage.GetRootLayer().identifier}")
lines.append("")

# ---- 1. Stage 基本信息 ----
lines.append("## 1. Stage 基本信息\n")
root = stage.GetPseudoRoot()
top_prims = list(root.GetChildren())
lines.append("| 项目 | 值 |")
lines.append("|------|----|")
lines.append(f"| 顶层 Prim 数 | {len(top_prims)} |")
lines.append(f"| 顶层 Prim 列表 | {', '.join([p.GetName() for p in top_prims])} |")
lines.append(f"| Meters Per Unit | {UsdGeom.GetStageMetersPerUnit(stage)} |")
lines.append(f"| Up Axis | {UsdGeom.GetStageUpAxis(stage)} |")
lines.append("")

# ---- 2. 核心环境资产物理状态 (新增) ----
lines.append("## 2. 核心环境资产物理状态 (Pallet & Conveyor)")
lines.append("> 警告: 如果以下组件缺少 Collision 或 RigidBody，将直接导致物理穿模。\n")

env_found = False
for prim in stage.Traverse():
    if prim.GetName() in TARGET_ENV_GROUPS:
        env_found = True
        lines.append(f"### 组件组: `{prim.GetName()}` (路径: {prim.GetPath()})")
        lines.append("| 子组件名称 | 类型 | 碰撞 (Collision) | 刚体 (RigidBody) | 驱动 (Drive/Velocity) |")
        lines.append("|------------|------|------------------|----------------|-----------------------|")
        
        for child in prim.GetChildren():
            c_name = child.GetName()
            c_type = child.GetTypeName() or "Xform"
            has_col = "✅" if safe_has_api(child, "PhysicsCollisionAPI") else "❌"
            has_rb = "✅" if safe_has_api(child, "PhysicsRigidBodyAPI") else "❌"
            
            has_drive = "❌"
            if safe_has_api(child, "PhysicsDriveAPI") or safe_has_api(child, "SurfaceVelocityAPI") or safe_has_api(child, "PhysicsArticulationRootAPI"):
                has_drive = "✅"
                
            lines.append(f"| `{c_name}` | {c_type} | {has_col} | {has_rb} | {has_drive} |")
        lines.append("")

if not env_found:
    lines.append("⚠️ 未在 Stage 中找到名称匹配 Pallet, ConveyorGroup 或 Back_ConveyorGroup 的组件。\n")

# ---- 3. Robot 层级结构 ----
lines.append("## 3. Robot 层级结构\n")
robot_prim = stage.GetPrimAtPath(ROBOT_ROOT)
if robot_prim.IsValid():
    stats = {"total": 0, "types": {}}
    tree_lines = []
    traverse_prim(robot_prim, 0, tree_lines, stats)
    lines.extend(tree_lines)
    lines.append(f"\n**Robot 子 Prim 总数: {stats['total']}**\n")
else:
    lines.append(f"⚠️ Robot prim `{ROBOT_ROOT}` 未找到!\n")

# ---- 4. 关节清单 ----
lines.append("## 4. 关节 (Joints) 清单\n")
lines.append("| 关节路径 | 类型 | Body0 | Body1 |")
lines.append("|---------|------|-------|-------|")

joint_count = 0
for prim in stage.Traverse():
    if is_joint_prim(prim):
        joint_count += 1
        path = str(prim.GetPath())
        type_name = prim.GetTypeName()
        body0_attr = prim.GetAttribute("physics:body0")
        body1_attr = prim.GetAttribute("physics:body1")
        body0 = str(body0_attr.Get()) if body0_attr and body0_attr.Get() else "N/A"
        body1 = str(body1_attr.Get()) if body1_attr and body1_attr.Get() else "N/A"
        short_path = path.replace("/World/Robot/", "Robot/")
        short_b0 = body0.replace("/World/Robot/", "") if body0 != "N/A" else "N/A"
        short_b1 = body1.replace("/World/Robot/", "") if body1 != "N/A" else "N/A"
        lines.append(f"| `{short_path}` | {type_name} | {short_b0} | {short_b1} |")

lines.append(f"\n**关节总数: {joint_count}**\n")

# ---- 5. 可驱动关节 (Drive) ----
lines.append("## 5. 可驱动关节 (Drive)\n")
lines.append("| 关节名 | 方向 | Stiffness | Damping | Max Force |")
lines.append("|--------|------|-----------|---------|-----------|")

drive_count = 0
for prim in stage.Traverse():
    for drive_type in ["angular", "linear"]:
        possible_prefixes = [f"drive:{drive_type}:physics", f"drive:{drive_type}", f"physxJoint:{drive_type}"]
        for prefix in possible_prefixes:
            stiff_attr = prim.GetAttribute(f"{prefix}:stiffness")
            if stiff_attr and stiff_attr.Get() is not None:
                damp_attr = prim.GetAttribute(f"{prefix}:damping")
                maxf_attr = prim.GetAttribute(f"{prefix}:maxForce")
                name = prim.GetName()
                stiff = stiff_attr.Get()
                damp = damp_attr.Get() if damp_attr and damp_attr.Get() is not None else "N/A"
                maxf = maxf_attr.Get() if maxf_attr and maxf_attr.Get() is not None else "N/A"
                lines.append(f"| `{name}` | {drive_type} | {stiff} | {damp} | {maxf} |")
                drive_count += 1
                break

lines.append(f"\n**可驱动关节数: {drive_count}**\n")

# ---- 6. Camera Prims ----
lines.append("## 6. 相机 (Camera) 清单\n")
lines.append("| 路径 | 焦距 (mm) | H_Aperture | V_Aperture | Clip Near | Clip Far |")
lines.append("|------|----------|------------|------------|-----------|----------|")

for prim in stage.Traverse():
    if prim.GetTypeName() == "Camera":
        path = str(prim.GetPath())
        short_path = path.replace("/World/Robot/", "Robot/")
        fl = prim.GetAttribute("focalLength")
        ha = prim.GetAttribute("horizontalAperture")
        va = prim.GetAttribute("verticalAperture")
        clip = prim.GetAttribute("clippingRange")
        fl_val = f"{fl.Get():.2f}" if fl and fl.Get() else "N/A"
        ha_val = f"{ha.Get():.2f}" if ha and ha.Get() else "N/A"
        va_val = f"{va.Get():.2f}" if va and va.Get() else "N/A"
        if clip and clip.Get():
            clip_val = clip.Get()
            clip_near = f"{clip_val[0]:.2f}"
            clip_far = f"{clip_val[1]:.1f}"
        else:
            clip_near, clip_far = "N/A", "N/A"
        lines.append(f"| `{short_path}` | {fl_val} | {ha_val} | {va_val} | {clip_near} | {clip_far} |")
lines.append("")

# ---- 7. Collision 统计 ----
lines.append("## 7. 碰撞体 (Collision) 统计\n")
collision_count = 0
collision_types = {}
for prim in stage.Traverse():
    if is_collision_prim(prim):
        collision_count += 1
        geom_type = prim.GetTypeName()
        collision_types[geom_type] = collision_types.get(geom_type, 0) + 1

lines.append("| 碰撞体类型 | 数量 |")
lines.append("|-----------|------|")
for ct, count in sorted(collision_types.items()):
    lines.append(f"| {ct} | {count} |")
lines.append(f"| **总计** | **{collision_count}** |\n")

# ---- 8. Action Graphs ----
lines.append("## 8. Action Graphs\n")
found_graphs = False
for prim in stage.Traverse():
    type_name = prim.GetTypeName()
    name_lower = prim.GetName().lower()
    if type_name == "OmniGraph" or "actiongraph" in name_lower or "action_graph" in name_lower:
        found_graphs = True
        graph_path = str(prim.GetPath())
        lines.append(f"### {prim.GetName()}\n")
        lines.append(f"路径: `{graph_path}`\n")
        lines.append("| 节点名 | 类型 |")
        lines.append("|--------|------|")
        for child in prim.GetChildren():
            node_type = child.GetTypeName()
            og_type_attr = child.GetAttribute("node:type")
            if og_type_attr and og_type_attr.Get():
                node_type = str(og_type_attr.Get())
            lines.append(f"| `{child.GetName()}` | {node_type} |")
        lines.append("")

if not found_graphs:
    lines.append("搜索包含 'graph' 的 prim:\n")
    for prim in stage.Traverse():
        if "graph" in prim.GetName().lower():
            lines.append(f"- `{prim.GetPath()}` [{prim.GetTypeName()}]")
            for child in prim.GetChildren():
                lines.append(f"  - `{child.GetName()}` [{child.GetTypeName()}]")
    lines.append("")

# ---- 9. Physics Scene ----
lines.append("## 9. Physics Scene 配置\n")
found_physics = False
for prim in stage.Traverse():
    if prim.GetTypeName() == "PhysicsScene":
        found_physics = True
        lines.append(f"路径: `{prim.GetPath()}`\n")
        lines.append("| 属性 | 值 |")
        lines.append("|------|----|")
        for attr in prim.GetAttributes():
            val = attr.Get()
            if val is not None:
                lines.append(f"| {attr.GetName()} | {val} |")
        lines.append("")

if not found_physics:
    lines.append("⚠️ 未找到 PhysicsScene prim\n")

# ---- 10. 全局 Prim 类型统计 ----
lines.append("## 10. 全局 Prim 类型统计\n")
global_types = {}
total = 0
for prim in stage.Traverse():
    total += 1
    t = prim.GetTypeName() or "Xform (untyped)"
    global_types[t] = global_types.get(t, 0) + 1

lines.append("| 类型 | 数量 |")
lines.append("|------|------|")
for t, count in sorted(global_types.items(), key=lambda x: -x[1]):
    lines.append(f"| {t} | {count} |")
lines.append(f"| **总计** | **{total}** |")

# ============================================================
# 写入
# ============================================================
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"✅ Scene structure exported to: {OUTPUT_PATH}")
print(f"   [Assert] Target Environments Scanned: {env_found}")
print(f"   Total prims: {total}")
print(f"   Joints: {joint_count}")
print(f"   Collisions: {collision_count}")
