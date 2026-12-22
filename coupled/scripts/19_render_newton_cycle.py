"""RM75 scripted kinematics. Newton computes every body pose, MuJoCo only renders."""

import csv
import json
import os
import runpy
import subprocess
import sys
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "assets/runtime"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
ik = runpy.run_path(str(ROOT / "scripts/07_build_reset_anchors.py"))
urdf = A / "robot/rm75_gripper_no_plug.urdf"
mouth = np.array(ik["SOCKET_MOUTH_W_M"])
socket = mouth - [0, 0, 0.01275]
rot = R.from_quat([0, -1, 1, 0])
fps = 30
N = 300


def trajectory():
    fk = ik["CurrentAssetFk"](urdf, "cuda:0")
    anchors = json.loads((A / "rl/reset_anchors.json").read_text())
    q = np.array(anchors["current_asset_preinsert_10mm"]["joint_position_rad"])
    limits = np.deg2rad(ik["ARM_JOINT_LIMITS_DEG"])

    def ramp(t, a, b):
        x = np.clip((t - a) / (b - a), 0, 1)
        return x * x * (3 - 2 * x)

    for i in range(N):
        t = i / fps
        far = 1 - ramp(t, 0.3, 2.8) + ramp(t, 7.45, 9.65)
        depth = -0.018 - 0.094 * far + 0.027035 * (ramp(t, 2.8, 4.85) - ramp(t, 5.85, 7.45))
        goal = mouth + [0.045 * far, -0.000804 - 0.038 * far, -depth]
        for _ in range(35):
            plug = fk.plug_pose(q)
            err = np.r_[goal - plug[:3], ik["rotation_error"](plug[3:], rot.as_quat())]
            if np.linalg.norm(err) < 2e-6:
                break
            j = fk.jacobian(q, epsilon=0.0004)
            q += np.clip(np.linalg.lstsq(j, err, rcond=None)[0], -0.05, 0.05)
        else:
            raise ValueError(f"IK residual at {i}: {err}")
        assert np.all((q > limits[:, 0]) & (q < limits[:, 1]))
        # Scripted hinge for visualization only, no contact/force inference.
        bend = 0.18 * (ramp(t, 3.9, 4.4) - ramp(t, 4.55, 4.82) + ramp(t, 5.55, 5.85) - ramp(t, 6.52, 6.95))
        yield i, q.copy(), fk.model.body_q.numpy().copy(), plug, bend


def build():
    assets, bodies = [], []

    def add(path, color, xyz="0 0 0", rpy="0 0 0"):
        k = len(assets)
        assets.append(f'<mesh name="m{k}" file="{path}" inertia="shell"/>')
        bodies.append(
            f'<body mocap="true"><geom type="mesh" mesh="m{k}" pos="{xyz}" euler="{rpy}" rgba="{color} 1"/></body>'
        )

    for k, v in enumerate(ET.parse(urdf).findall("link/visual")):
        color = [".14 .23 .33", ".78 .84 .9"][k % 2] if k < 8 else ".19 .27 .36"
        add(
            urdf.parent / v.find("geometry/mesh").get("filename"),
            color,
            v.find("origin").get("xyz"),
            v.find("origin").get("rpy"),
        )
    add(A / "rj45/socket.obj", ".29 .39 .51")
    add(A / "rj45/plug.obj", ".98 .52 .09")
    add(A / "rj45/latch.obj", "1 .76 .35")
    for _ in range(55):
        bodies.append('<body mocap="true"><geom type="capsule" size=".0032 .003" rgba=".04 .53 .85 1"/></body>')
    xml = f"""<mujoco><compiler angle="radian" eulerseq="XYZ"/>
      <visual><global offwidth="960" offheight="960" fovy="37"/>
      <map znear=".0001" zfar="10"/><quality shadowsize="4096" offsamples="4"/>
      <headlight ambient=".43 .43 .46" diffuse=".55 .55 .55" specular=".25 .25 .25"/></visual>
      <asset>{"".join(assets)}
      <texture type="skybox" builtin="gradient" rgb1=".11 .16 .24" rgb2=".49 .59 .7" width="256" height="256"/>
      <texture name="grid" type="2d" builtin="checker" rgb1=".41 .48 .55" rgb2=".44 .51 .58" width="256" height="256"/>
      <material name="table" texture="grid" texrepeat="12 8" specular=".1"/></asset>
      <worldbody><light pos="-.45 -.85 2.1" dir=".3 .35 -1" diffuse=".65 .65 .63" cutoff="36"/>
      <geom type="box" pos="0 -.35 .737" size=".9 .6 .025" material="table"/>
      {"".join(bodies)}</worldbody></mujoco>"""
    return mj.MjModel.from_xml_string(xml)


def pose(data, bodies, plug, bend):
    data.mocap_pos[:15] = bodies[:15, :3]
    data.mocap_quat[:15] = bodies[:15, [6, 3, 4, 5]]
    r = R.from_quat(plug[3:])
    data.mocap_pos[15:18] = [socket, plug[:3], plug[:3] + r.apply([0, -0.00279724, 0.00402787])]
    data.mocap_quat[15:18] = [x.as_quat(scalar_first=True) for x in (rot, r, r * R.from_rotvec([bend, 0, 0]))]
    # Stylized cable with a fixed segment length and a bend beside the gripper.
    theta = np.minimum(np.arange(55) * 0.16, 2.95)
    theta = np.minimum(theta, np.clip((plug[2] - 0.765) * 4 + 2.04, 2.05, 2.6))
    vec = np.stack([np.zeros(55), -np.sin(theta), np.cos(theta)], axis=1)
    p = plug[:3] + r.apply([0, -0.041, -0.00065])
    for k, v in enumerate(vec):
        if v[2] < 0:
            dz = v[2] * min(1.0, max(0.0, (p[2] - 0.7653) / 0.026))
            v = np.array([0.0, -np.sqrt(1.0 - dz * dz), dz])
        data.mocap_pos[18 + k] = p + 0.003 * v
        mj.mju_quatZ2Vec(data.mocap_quat[18 + k], v)
        p = p + 0.006 * v


@lru_cache
def font(size):
    return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", size, index=2)


def frame(renderer, data, i, plug):
    img = Image.new("RGB", (1920, 1080), "#101c2c")
    d = ImageDraw.Draw(img)

    def label(x, y, txt, size, color="#f1f6fd"):
        d.text((x, y), txt, font=font(size), fill=color, anchor="lm")

    z = plug[2] - mouth[2]
    for view in range(2):
        cam = mj.MjvCamera()
        cam.lookat[:] = (
            [0, -0.33, 1.027]
            if not view
            else mouth + [max(0, z - 0.018) * 0.21, -max(0, z - 0.018) * 0.18, 0.011 + max(0, z) * 0.49]
        )
        cam.distance = 1.14 if not view else 0.137 + max(0, z) * 1.7
        cam.elevation = -17 if not view else -14
        cam.azimuth = 152 if not view else 67
        renderer.update_scene(data, camera=cam)
        img.paste(Image.fromarray(renderer.render()), (24 + 940 * view, 100))
    label(29, 47, "RM75    /    RJ45 网口插拔", 40)
    label(1180, 49, "NEWTON    ·    运动学演示    /    脚本控制", 28, "#a5c6dd")
    d.rectangle((0, 926, 1920, 1080), fill="#101c2c")
    phase = ["接近与对准", "插入", "保持", "拔出", "撤回"][sum(i / fps >= a for a in (2.8, 4.85, 5.85, 7.45))]
    label(32, 994, phase, 38, "#5cdfcf")
    label(340, 994, "全臂视角    /    EG2-4C2", 27)
    label(975, 994, "网口特写", 28)
    label(1250, 994, ("距端口" if z > 0 else "插入深度") + f"    {abs(z) * 1000:.2f} mm", 32, "#ffcb78")
    label(1720, 994, f"{i / fps:05.2f} s", 29)
    d.rectangle((24, 1050, 24 + 1872 * (i + 1) / N, 1056), fill="#5cdfcf")
    return img


def main():
    model = build()
    data = mj.MjData(model)
    preview = "--preview" in sys.argv
    with mj.Renderer(model, height=826, width=932) as renderer, (OUT / "cycle.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "t_s", "depth_mm", "x_m", "y_m", "z_m", *[f"q{i + 1}" for i in range(7)]])
        if not preview:
            enc = subprocess.Popen(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "1920x1080",
                    "-r",
                    str(fps),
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
                    str(OUT / "RM75_RJ45_Newton.mp4"),
                ],
                stdin=subprocess.PIPE,
            )
        for i, q, bodies, plug, bend in trajectory():
            writer.writerow([i, i / fps, (mouth[2] - plug[2]) * 1000, *plug[:3], *q])
            if preview and i not in (0, 95, 154, 201, 299):
                continue
            pose(data, bodies, plug, bend)
            mj.mj_forward(model, data)
            img = frame(renderer, data, i, plug)
            if i in (0, 95, 154, 201, 299):
                img.resize((960, 540)).save(OUT / f"view{i}.png")
            if not preview:
                enc.stdin.write(img.tobytes())
        if not preview:
            enc.stdin.close()
            assert enc.wait() == 0


if __name__ == "__main__":
    main()
