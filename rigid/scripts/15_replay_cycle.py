"""Render recorded Newton states. MuJoCo provides only the offscreen rasterizer."""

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
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "rigid/assets"


def select(folder, index, dest):
    d = np.load(folder / "cycle.npz")
    metrics = json.loads((folder / "eval.json").read_text())
    row = metrics["episodes"][index]
    assert row[1] and row[5] >= 2
    data = {key: d[key][: int(row[11]), index] for key in d.files if key != "bodies"}
    assert all(np.isfinite(x).all() for x in data.values())
    m = data["metrics"]
    hit = np.where(m[:, 3] == 18)[0]
    seated = int(row[12]) - 1
    locked = np.where(m[:, 8] > 0)[0][0]
    press = np.where(m[:, 7] > 0)[0][0]
    release = np.where(m[:, 9] > 0)[0][0]
    assert (
        len(hit) == row[5] and hit[-1] < locked < seated < press < release < len(m) - 3
    )
    assert np.all(m[-3:, 0] < -2) and m[-1, 12] == 1
    assert (m[seated - 9 : seated + 1, 14] > 0).all() and m[seated, 13] >= 10
    assert np.allclose(m[:, 0], -data["poses"][:, -1, 2] * 1000, atol=0.01)
    assert np.all(m[hit, 10] > 0) and np.all(data["load"][hit, 2] > 0.048)
    assert np.all(np.linalg.norm(data["reaction"][hit], axis=1) > 1e-4)
    assert np.all(np.diff(m[:, 2]) >= 0)
    print(
        "probe, lock, seat, press, release, end (1-based)",
        hit + 1,
        locked + 1,
        seated + 1,
        press + 1,
        release + 1,
        len(m),
    )
    np.savez_compressed(
        dest,
        **data,
        bodies=d["bodies"],
        index=index,
        seed=json.loads((folder / "config.json").read_text())["eval_seed"],
    )


def fmt(x):
    return " ".join(str(v) for v in x)


def scene(names):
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
    center = boxes["backstop"][0].copy()
    center[2] = sum(x[2] for x in boxes["wall_x_min"])
    assets = []
    parts = []

    def box(p, s, c):
        return f'<geom type="box" pos="{fmt(p)}" size="{fmt(s)}" rgba="{c} 1"/>'

    for k, (pos, size) in boxes.items():
        color = ".10 .17 .26" if "support" in k else ".41 .54 .66"
        parts.append(box(pos - center, size, color))
    # A dark mount below the training socket. One small rail to retain the fixed anchor.
    parts.append(box([0, -0.004, -0.0278], [0.024, 0.023, 0.0051], ".13 .19 .26"))
    for x in (-0.018, 0.018):
        for y in (-0.02, 0.011):
            parts.append(
                f'<geom type="cylinder" pos="{x} {y} -.0225" size=".0017 .0006" rgba=".62 .7 .77 1"/>'
            )

    def add(body):
        parts.append(f'<body mocap="true">{body}</body>')

    def mesh(path, color, pos="0 0 0", rpy="0 0 0"):
        name = f"m{len(assets)}"
        assets.append(f'<mesh name="{name}" file="{path}" inertia="shell"/>')
        return f'<geom type="mesh" mesh="{name}" pos="{pos}" euler="{rpy}" rgba="{color} 1"/>'

    urdf = next((ASSETS / "RM75_FIXED_GRIPPER").glob("*.urdf"))
    robot = ET.parse(urdf)
    for k, name in enumerate(names):
        if k == 8:
            name = "4C2_rigid_body"
        color = (
            (".14 .205 .3" if k % 2 == 0 else ".8 .85 .91")
            if k < 8
            else (".18 .24 .32" if k == 8 else ".98 .63 .17")
        )
        body = []
        for v in robot.findall(f"link[@name='{name}']/visual"):
            o = v.find("origin")
            body.append(
                mesh(
                    urdf.parent / v.find("geometry/mesh").get("filename"),
                    color,
                    o.get("xyz"),
                    o.get("rpy"),
                )
            )
        assert body, name
        add("".join(body))
    add(mesh(ROOT / "coupled/assets/runtime/rj45/latch.obj", "1 .24 .045"))
    # Visual representation of a separate clip-release tool on the fixed gripper.
    add(box([0, 0, 0], [0.0024, 0.004, 0.0011], ".12 .75 .63"))
    pads = "".join(
        box([sign * 0.021, 0, 0.030], [0.015, 0.007, 0.005], ".13 .20 .28")
        + box([sign * 0.0078, 0, 0.030], [0.002, 0.006, 0.0052], ".35 .48 .57")
        for sign in (-1, 1)
    )
    add(
        pads
        + box([0, 0.016, 0.024], [0.003, 0.002, 0.010], ".17 .28 .36")
        + box([0, 0.010, 0.033], [0.003, 0.006, 0.001], ".17 .28 .36")
    )
    # Segmented capsules approximate the two recorded variable-length spans.
    for _ in range(2 * 24):
        add('<geom type="capsule" size=".0021 .0024" rgba=".02 .63 .9 1"/>')
    add('<geom type="cylinder" size=".008 .030" pos="0 0 -.029" rgba=".16 .26 .35 1"/>')
    xml = f"""<mujoco><compiler angle="radian" eulerseq="XYZ"/>
    <visual><global offwidth="1080" offheight="1080" fovy="33"/>
    <map znear=".0001" zfar="10"/><quality shadowsize="2048" offsamples="4"/>
    <headlight ambient=".46 .46 .51" diffuse=".55 .56 .57" specular=".17 .17 .17"/></visual>
    <asset>{"".join(assets)}
    <texture type="skybox" builtin="gradient" rgb1=".08 .13 .2" rgb2=".33 .46 .58" width="256" height="256"/>
    <texture name="checks" type="2d" builtin="checker" rgb1=".28 .37 .45" rgb2=".305 .39 .47" width="128" height="128"/>
    <material name="bench" texture="checks" texrepeat="18 18" specular=".12"/></asset>
    <worldbody><light castshadow="false" pos=".34 .62 1.6" dir="-.25 -.25 -1" diffuse=".63 .62 .60" cutoff="45"/>
    <geom type="box" pos="0 .1 -.058" size=".9 .8 .025" material="bench"/>
    {"".join(parts)}</worldbody></mujoco>"""
    return mj.MjModel.from_xml_string(xml)


def set_frame(d, t):
    b = t["poses"]
    d.mocap_pos[:10] = b[:, :3]
    d.mocap_quat[:10] = b[:, [6, 3, 4, 5]]
    plug = b[-1, :3]
    r = R.from_quat(b[-1, 3:])
    angle, stroke = t["metrics"][6:8]
    d.mocap_pos[10] = plug + r.apply([0, -0.00279724, 0.00402787])
    d.mocap_quat[10] = (r * R.from_rotvec([angle, 0, 0])).as_quat(scalar_first=True)
    d.mocap_pos[11] = plug + [0, 0.0132 - 0.0033 * stroke, 0.0153]
    d.mocap_pos[12] = plug
    cable = [plug + [0, 0, 0.025], t["mid"], t["anchor"]]
    for j in range(2):
        v = cable[j + 1] - cable[j]
        q = np.empty(4)
        mj.mju_quatZ2Vec(q, v / np.linalg.norm(v))
        sl = slice(13 + 24 * j, 13 + 24 * (j + 1))
        d.mocap_pos[sl] = cable[j] + v * (np.arange(24)[:, None] + 0.5) / 24
        d.mocap_quat[sl] = q
    d.mocap_pos[-1] = t["anchor"]
    mj.mj_forward(d.model, d)


def view(renderer, d, look, distance, elevation, azimuth):
    cam = mj.MjvCamera()
    cam.lookat[:] = look
    cam.distance = distance
    cam.elevation = elevation
    cam.azimuth = azimuth
    renderer.update_scene(d, camera=cam)
    return Image.fromarray(renderer.render())


def frame(t, i):
    return {k: t[k][i] for k in ["poses", "metrics", "mid", "anchor"]}


@lru_cache
def font(size, bold=False):
    name = "Bold" if bold else "Medium"
    return ImageFont.truetype(
        f"/usr/share/fonts/opentype/noto/NotoSansCJK-{name}.ttc", size, index=2
    )


def status(t, i):
    m = t["metrics"]
    depth, _, count, phase, seat, _dwell, _flex, press, lock, unlocked = m[i, :10]
    k = int(count)
    if i == len(m) - 1:
        return "已完全拔出", f"本回合完成   /   共试触 {k} 次"
    if unlocked:
        if depth > 1:
            return "已解锁 · 回拔", "保持按压，沿插入轴反向退出"
        return "离开网口", "松开压头，卡扣回弹"
    if press > 0:
        return "按压解锁", "辅助压头下压，等待卡扣脱开"
    if seat > 0:
        return "插入到位", "保持稳定，准备按压卡扣"
    if lock:
        return "卡扣锁止", "卡扣回弹，等待连续 10 步稳定"
    if i > np.where(m[:, 3] == 18)[0][-1] and depth > 0.8:
        return "沿轴插入", "水晶头进入网口，卡扣受压"
    if phase > 0:
        return f"第 {k} 次试触", (
            "检测到碰撞，抬升卸力" if phase > 12 else "策略调整横向位置"
        )
    return (
        ("再次下探", "依据关节力矩反馈修正位置")
        if k
        else ("接近网口", "网线牵引补偿已开启")
    )


def compose(t, i, d, main, wide):
    clock = i
    i = max(i, 0)
    m = t["metrics"]
    a = m[i]
    set_frame(d, frame(t, i))
    im = Image.new("RGB", (1080, 1920), "#091625")
    pen = ImageDraw.Draw(im)
    white = "#f3f8fe"
    muted = "#a4bdd0"
    teal = "#4fe2c0"
    gold = "#ffbd52"
    cyan = "#5ccdfa"

    def txt(x, y, s, size=32, c=white, b=False, right=False):
        pen.text((x, y), s, font=font(size, b), fill=c, anchor="rm" if right else "lm")

    def line(x, y, x2, y2, color="#2a4155", w=2):
        pen.line((x, y, x2, y2), fill=color, width=w)

    n = len(m)
    lock = int(np.argmax(m[:, 8]))
    release = int(np.argmax(m[:, 9]))
    close = lock - 10 <= i <= release + 16
    title, subtitle = status(t, i)
    txt(38, 46, "NEWTON   /   RM75     +     RJ45", 28, teal, True)
    txt(1040, 46, "Transformer-PPO", 30, muted, True, True)
    txt(38, 126, "网线干扰下的主动试触与插拔", 53, white, True)

    # Smooth dolly to a side view for the release. All bodies stay on their recorded poses.
    def ease(x):
        x = np.clip(x, 0, 1)
        return x * x * (3 - 2 * x)

    k = ease((i - lock + 33) / 27) - ease((i - release - 13) / 44)
    zoom = 1 - ease((clock + 30) / 50)
    dist = 0.072 * pow(1.27 / 0.072, zoom) - 0.025 * k
    fraction = max(0, (dist - 0.072) / (1.27 - 0.072))
    im.paste(
        view(
            main,
            d,
            [0, 0.1 * fraction, 0.007 - 0.003 * k + 0.182 * fraction],
            dist,
            -14 + 9 * k,
            -44 + 22 * k,
        ),
        (0, 188),
    )
    pen.rounded_rectangle((32, 217, 420, 282), radius=13, fill="#10243a")
    txt(
        57,
        247,
        "RM75    /    预插入位"
        if clock < 7
        else ("末端特写    /    " + ("卡扣侧视" if close else "网口侧视")),
        31,
    )
    speed = "0.125×" if close else "0.25×"
    txt(
        1042,
        246,
        "初始位姿" if clock < 0 else ("回合结束" if i == n - 1 else speed + "    慢放"),
        31,
        white,
        True,
        True,
    )
    line(0, 997, int((i + 1) / n * 1080), 997, teal, 6)
    txt(35, 1054, title, 47, teal, True)
    txt(1043, 1057, subtitle, 32, white, False, True)
    im.paste(view(wide, d, [0, 0.095, 0.189], 1.17, -15, 147), (28, 1121))
    pen.rounded_rectangle((42, 1134, 254, 1184), radius=9, fill="#0e2033")
    txt(58, 1157, "七轴机械臂", 29)
    txt(590, 1156, "试触次数", 30, muted)
    txt(1034, 1155, str(int(a[2])), 41, gold, True, True)
    for j, (key, val, color) in enumerate(
        [
            ("插入深度", f"{a[0]:.2f} mm", white),
            ("网线张力", f"{1000 * a[10]:.1f} mN", cyan),
            ("卡扣偏转", f"{np.degrees(a[6]):.1f}°", gold),
            ("压头行程", f"{100 * a[7]:.0f} %", teal),
        ]
    ):
        y = 1243 + j * 88
        line(590, y - 42, 1036, y - 42)
        txt(590, y, key, 30, muted)
        txt(1037, y, val, 37, color, True, True)
    line(33, 1588, 1045, 1588)
    txt(38, 1632, "关节反算负载", 31, white, True)
    txt(283, 1632, f"{a[11]:.2f} N", 32, teal, True)
    txt(
        1042,
        1632,
        f"仿真时间   {(i + 1) / 60:.2f} / {n / 60:.2f} s",
        30,
        muted,
        False,
        True,
    )
    xs = np.linspace(40, 1040, n)
    ys = 1809 - 121 * m[:, 11] / max(1, m[:, 11].max())
    for y in [1688, 1748, 1809]:
        line(40, y, 1040, y)
    for ix, h in enumerate(np.where(m[:, 3] == 18)[0]):
        if h <= i:
            line(xs[h], 1682, xs[h], 1810, "#8f703e", 2)
            txt(xs[h] + 7, 1690, str(ix + 1), 26, gold, True)
    if i:
        pen.line(list(zip(xs[: i + 1], ys[: i + 1], strict=True)), fill=teal, width=4)
    x, y = xs[i], ys[i]
    pen.ellipse((x - 7, y - 7, x + 7, y + 7), fill=white)
    txt(38, 1862, "仿真回放   ·   简化线缆与卡扣   ·   辅助压头控制解锁", 28, muted)
    txt(1040, 1862, f"#{int(t['index']):03d}", 29, white, False, True)
    return im


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "input", type=Path, help="An exported .npz episode or --record output directory"
    )
    p.add_argument("--index", type=int, default=49)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--preview", action="store_true")
    opt = p.parse_args()
    opt.out.parent.mkdir(exist_ok=True, parents=True)
    src = opt.input
    if src.is_dir():
        src = opt.out.with_suffix(".npz")
        select(opt.input, opt.index, src)
    t = dict(np.load(src))
    m = t["metrics"]
    model = scene(t["bodies"])
    d = mj.MjData(model)
    lock = int(np.argmax(m[:, 8]))
    release = int(np.argmax(m[:, 9]))
    with (
        mj.Renderer(model, height=810, width=1080) as a,
        mj.Renderer(model, height=440, width=520) as b,
    ):
        if opt.preview:
            pic = Image.new("RGB", (1440, 1280))
            for j, i in enumerate([0, np.argmax(m[:, 3]), lock + 2, release + 3]):
                pic.paste(compose(t, i, d, a, b).resize((360, 640)), (360 * j, 0))
            for j, i in enumerate(
                [np.argmax(m[:, 3]) + 8, lock - 28, release - 2, len(m) - 1]
            ):
                pic.paste(compose(t, i, d, a, b).resize((360, 640)), (360 * j, 640))
            pic.save(opt.out)
            return
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1080x1920",
            "-r",
            "30",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "8",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-metadata",
            "title=RM75 | Transformer-PPO | RJ45",
            str(opt.out),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            for i in range(-44, len(m)):
                data = compose(t, i, d, a, b).tobytes()
                repeats = 4 if lock - 10 <= i <= release + 16 else 2
                if i < 0:
                    repeats = 1
                if i == len(m) - 1:
                    repeats += 45
                for _ in range(repeats):
                    enc.stdin.write(data)
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    main()
