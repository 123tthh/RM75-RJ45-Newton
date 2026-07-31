from pxr import Usd, Sdf


raise RuntimeError(
    "Obsolete script disabled: old numbered scenes were removed. "
    "Use assets/scenes/5.usd with /World/RM75_fixed_gripper instead."
)

src = "/home/gtk/rj45_newton_insertion/assets/scenes/5.usd"

stage = Usd.Stage.Open(src)

edit = Sdf.BatchNamespaceEdit()


physics = "/World/RM75_fixed_gripper/Physics"


for i in range(1,8):

    old = (
        physics +
        "/RM75_6F_EG2_4C2_rj45_plug_"
        "RM75_6F_EG2_4C2_rj45_plug_"
        f"joint_{i}"
    )

    new = physics + f"/joint_{i}"

    edit.Add(
        Sdf.Path(old),
        Sdf.Path(new)
    )


for i in range(1,8):

    old = (
        physics +
        "/RM75_6F_EG2_4C2_rj45_plug_"
        "RM75_6F_EG2_4C2_rj45_plug_"
        f"joint_{i}_actuator"
    )

    new = physics + f"/joint_{i}_actuator"

    edit.Add(
        Sdf.Path(old),
        Sdf.Path(new)
    )


layer = stage.GetRootLayer()

layer.Apply(edit)

layer.Save()

print("done")
