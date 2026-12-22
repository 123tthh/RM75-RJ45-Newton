# 参考本地文档：
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/intro_to_usd.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_setup/joint_inspector.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_setup/asset_transformer_rules.md

import os

import omni.usd
from pxr import UsdPhysics


OUT_FILE = os.path.expanduser("/home/gtk/rj45_newton_insertion/logs/stage_asset.md")


def relationship_targets(prim, relationship_name):
    """返回关系目标路径；未设置关系时返回 '-'。"""
    relationship = prim.GetRelationship(relationship_name)
    if not relationship:
        return "-"

    targets = relationship.GetTargets()
    return ", ".join(str(target) for target in targets) if targets else "-"


def tree_line(prim):
    """生成只含层级、名称、路径和 Prim 类型的一行。"""
    path = prim.GetPath()
    depth = max(path.pathElementCount - 1, 0)
    indent = "  " * depth
    prim_type = prim.GetTypeName() or "Typeless"
    return f"{indent}- `{prim.GetName()}` — `{path}` ({prim_type})\n"


stage = omni.usd.get_context().get_stage()
if stage is None:
    raise RuntimeError("当前没有打开的 USD Stage")

prims = list(stage.Traverse())
joints = [prim for prim in prims if prim.IsA(UsdPhysics.Joint)]

lines = [
    "# Isaac Sim Stage 概览\n\n",
    f"- Source Stage: `{stage.GetRootLayer().identifier}`\n",
    f"- Prim 数量: {len(prims)}\n",
    f"- 关节数量: {len(joints)}\n\n",
    "## 物品树\n\n",
]
lines.extend(tree_line(prim) for prim in prims)

lines.extend(
    [
        "\n## 关节\n\n",
        "| 关节路径 | 关节类型 | Body 0 | Body 1 |\n",
        "| --- | --- | --- | --- |\n",
    ]
)

for joint_prim in joints:
    lines.append(
        "| `{path}` | `{joint_type}` | `{body0}` | `{body1}` |\n".format(
            path=joint_prim.GetPath(),
            joint_type=joint_prim.GetTypeName() or "PhysicsJoint",
            body0=relationship_targets(joint_prim, "physics:body0"),
            body1=relationship_targets(joint_prim, "physics:body1"),
        )
    )

if not joints:
    lines.append("| - | - | - | - |\n")

os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
with open(OUT_FILE, "w", encoding="utf-8") as output:
    output.writelines(lines)

print(f"[OK] Stage overview exported to: {OUT_FILE}")
