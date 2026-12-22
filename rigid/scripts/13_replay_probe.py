"""Render paired first episodes from saved Newton rollouts at quarter speed."""

import argparse
import json
import os
import subprocess
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Usd, UsdGeom

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def world():
    stage = Usd.Stage.Open(str(ASSETS / "scenes/5_socket_11mm.usd"))
    boxes = {}
    for prim in stage.Traverse():
        if "procedural_socket/" in str(prim.GetPath()) and prim.IsA(UsdGeom.Cube):
            x = np.array(
                UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()
                )
            )
            boxes[prim.GetName()] = (x[3, :3], np.abs(x[:3, :3]).sum(0) / 2)
    center, _half = boxes["backstop"]
    mouth = center.copy()
    mouth[2] = sum(x[2] for x in boxes["wall_x_min"])
    geom = []

    def fmt(x):
        return " ".join(map(str, x))

    for k, (pos, size) in boxes.items():
        color = ".18 .26 .38" if "support" in k else ".36 .47 .6"
        geom.append(
            f'<geom type="box" pos="{fmt(pos - mouth)}" size="{fmt(size)}" rgba="{color} 1"/>'
        )
    assets = []
    urdf = next((ASSETS / "RM75_FIXED_GRIPPER").glob("*.urdf"))
    for name in ("4C2_rigid_body", "rj45_plug"):
        body = []
        color = ".18 .26 .34" if name.startswith("4") else ".99 .52 .1"
        for v in ET.parse(urdf).findall(f"link[@name='{name}']/visual"):
            path = urdf.parent / v.find("geometry/mesh").get("filename")
            origin = v.find("origin")
            idx = len(assets)
            assets.append(f'<mesh file="{path}" name="m{idx}" inertia="shell"/>')
            body.append(
                f'<geom type="mesh" mesh="m{idx}" pos="{origin.get("xyz")}" euler="{origin.get("rpy")}" rgba="{color} 1"/>'
            )
        geom.append(f'<body mocap="true">{"".join(body)}</body>')
    xml = f"""<mujoco><compiler angle="radian" eulerseq="XYZ"/>
      <visual><global offwidth="960" offheight="800" fovy="35"/>
      <map znear=".0001" zfar="10"/><quality shadowsize="2048" offsamples="4"/>
      <headlight ambient=".49 .49 .51" diffuse=".54 .54 .57" specular=".2 .2 .2"/></visual>
      <asset>{"".join(assets)}<texture type="skybox" builtin="gradient" rgb1=".13 .19 .26" rgb2=".5 .59 .67" width="256" height="256"/></asset>
      <worldbody><light pos="-.14 -.12 .3" dir=".45 .45 -1" diffuse=".63 .63 .6"/>
      <geom type="box" pos="0 0 -.028" size=".3 .3 .005" rgba=".37 .46 .54 1"/>
      {"".join(geom)}</worldbody></mujoco>"""
    return mj.MjModel.from_xml_string(xml)


@lru_cache
def font(size):
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", size, index=2
    )


def read(prefix, mode, idx):
    path = Path(f"{prefix}_{mode}")
    metrics = json.loads((path / "results.json").read_text())
    row = metrics["episodes"][idx]
    data = np.load(path / "rollouts.npz")
    assert list(data["bodies"][-2:]) == ["tn__4C2_rigid_body_", "rj45_plug"]
    return data["steps"][: int(row[-1]), idx], row, np.array(metrics["reset_mm"][idx])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prefix")
    p.add_argument("index", type=int)
    p.add_argument("--out", type=Path, required=True)
    opt = p.parse_args()
    trials = [read(opt.prefix, mode, opt.index) for mode in ("touch", "blind")]
    assert np.allclose(trials[0][2], trials[1][2], atol=1e-5)
    model = world()
    d = mj.MjData(model)
    cam = mj.MjvCamera()
    cam.lookat[:] = [0, 0, 0.003]
    cam.distance = 0.076
    cam.elevation = -14
    cam.azimuth = 76
    n = max(len(x[0]) for x in trials)
    peak = max(max(x[0][:, 2]) for x in trials)
    enc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1920x1080",
            "-r",
            "15",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(opt.out),
        ],
        stdin=subprocess.PIPE,
    )
    with mj.Renderer(model, height=622, width=930) as renderer:
        for i in range(n):
            img = Image.new("RGB", (1920, 1080), "#101c2c")
            draw = ImageDraw.Draw(img)

            def label(x, y, txt, size=30, color="#eaf2fa", draw=draw):
                draw.text((x, y), txt, font=font(size), fill=color, anchor="lm")

            label(24, 48, "RM75    /    RJ45 试触插入", 40)
            label(
                1070,
                48,
                f"NEWTON    ·    PPO    /    同起点对照    /    样本 {opt.index:03d}    /    0.25×",
                29,
                "#b4c9dd",
            )
            for j, (steps, row, _) in enumerate(trials):
                x = 24 + j * 942
                t = min(i, len(steps) - 1)
                a = steps[t]
                poses = a[-14:].reshape(2, 7)
                d.mocap_pos[:] = poses[:, :3]
                d.mocap_quat[:] = poses[:, [6, 3, 4, 5]]
                mj.mj_forward(model, d)
                renderer.update_scene(d, camera=cam)
                img.paste(Image.fromarray(renderer.render()), (x, 154))
                accent = ("#62e3d1", "#ffd089")[j]
                label(x, 115, ("策略可见触觉", "策略触觉输入置零")[j], 34, accent)
                status = "插入成功" if row[2] else ("超时" if row[5] else "终止")
                if t == len(steps) - 1:
                    label(x + 520, 115, status + "   ·   末帧保持", 27, accent)
                else:
                    label(x + 665, 115, f"仿真时间   {(t + 1) / 60:.2f} s", 26)
                label(x, 824, f"插入深度   {a[0] * 1000:5.2f} mm", 29)
                label(x + 451, 824, f"横向误差   {a[1] * 1000:.2f} mm", 29)
                label(x, 906, f"接触力   {a[2]:.2f} N", 28, accent)
                draw.line((x, 1020, x + 928, 1020), fill="#40566a", width=2)
                points = [
                    (x + int(k * 928 / (n - 1)), 1020 - int(v * 130 / peak))
                    for k, v in enumerate(steps[: t + 1, 2])
                ]
                if len(points) > 1:
                    draw.line(points, fill=accent, width=3)
                label(x, 1051, "0 s", 20)
                label(x + 849, 1051, f"{n / 60:.2f} s", 20)
            if i in (0, n // 2, n - 1):
                img.resize((960, 540)).save(opt.out.with_name(f"probe_frame_{i}.png"))
            enc.stdin.write(img.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    main()
