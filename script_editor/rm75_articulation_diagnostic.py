# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/importer_exporter/ext_isaacsim_asset_importer_urdf.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/sensors/isaacsim_sensors_physics_joint_state.md
"""Read-only Isaac Sim 6.0.1 diagnostic for the combined RM75 asset.

Run from Script Editor. The report is written to REPORT_PATH.
"""

from __future__ import annotations

import math
from pathlib import Path
import traceback

import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics


PROJECT_ROOT = Path("/home/gtk/rj45_newton_insertion")
EXPECTED_SCENE_PATH = PROJECT_ROOT / "assets/scenes/5.usd"
REPORT_DIR = PROJECT_ROOT / "logs"
ROBOT_ROOT_PATH = "/World/RM75_fixed_gripper"
REPORT_PATH = REPORT_DIR / "rm75_articulation_diagnostic_report.md"
SCENE_PRIMS = {
    "physics_scene": "/World/PhysicsScene",
    "ground_plane": "/World/GroundPlane",
    "socket": "/World/socket",
    "cube": "/World/Cube",
    "robot": ROBOT_ROOT_PATH,
    "table": "/World/EastRural_Table",
    "environment": "/Environment",
}
ARM_JOINTS = tuple(f"joint_{i}" for i in range(1, 8))
GRIPPER_WORDS = ("eg2_4c2", "gripper", "finger")
RAD_TO_DEG = 57.29577951308232
GRIPPER_LIMITS_DEG = {
    "EG2_4C2_4C2_Joint1": (0.0, 0.82 * RAD_TO_DEG),
    "EG2_4C2_4C2_Joint2": (0.0, 0.82 * RAD_TO_DEG),
    "EG2_4C2_4C2_Joint3": (-0.82 * RAD_TO_DEG, 0.0),
    "EG2_4C2_4C2_Joint4": (-0.82 * RAD_TO_DEG, 0.0),
    "EG2_4C2_4C2_Joint5": (0.0, 0.82 * RAD_TO_DEG),
    "EG2_4C2_4C2_Joint6": (0.0, 0.82 * RAD_TO_DEG),
}
GRIPPER_MASTER = "EG2_4C2_4C2_Joint1"
DISABLED_FOLLOWER_FORCE_EPS = 1.0e-9
MASS_EPS = 1.0e-8
INERTIA_EPS = 1.0e-12


class Report:
    def __init__(self):
        self.lines = []
        self.bad = 0
        self.warn = 0

    def heading(self, title):
        self.lines += ["", f"## {title}", ""]
        print("\n" + "=" * 80 + "\n" + title + "\n" + "=" * 80)

    def text(self, value):
        self.lines.append(value)
        print(value)

    def status(self, level, value):
        self.bad += level == "BAD"
        self.warn += level == "WARN"
        self.lines.append(f"- **{level}** — {value}")
        print(f"[{level:4}] {value}")

    def table(self, headers, rows):
        self.lines.append("| " + " | ".join(headers) + " |")
        self.lines.append("| " + " | ".join("---" for _ in headers) + " |")
        for row in rows:
            values = [str(x).replace("|", "\\|").replace("\n", " ") for x in row]
            self.lines.append("| " + " | ".join(values) + " |")
        self.lines.append("")

    def write(self):
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        prefix = [
            "# RM75 articulation diagnostic report",
            "",
            "> Isaac Sim 6.0.1 Script Editor; read-only inspection.",
        ]
        REPORT_PATH.write_text("\n".join(prefix + self.lines) + "\n", encoding="utf-8")
        print(f"\nReport written: {REPORT_PATH}")


def authored(prim, name):
    attribute = prim.GetAttribute(name)
    if not attribute or not attribute.HasAuthoredValueOpinion():
        return None
    try:
        return attribute.Get()
    except Exception:
        return None


def authored_list(prim, name):
    value = authored(prim, name)
    return list(value or [])


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    try:
        if not isinstance(value, (str, bytes)):
            return "[" + ", ".join(fmt(x) for x in value) + "]"
    except TypeError:
        pass
    return str(value)


def finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def force_range_is_legal(force_min, force_max):
    if force_min is None or force_max is None:
        return False
    try:
        return float(force_min) < float(force_max)
    except Exception:
        return False


def kind(prim):
    for schema, name in (
        (UsdPhysics.RevoluteJoint, "revolute"),
        (UsdPhysics.PrismaticJoint, "prismatic"),
        (UsdPhysics.SphericalJoint, "spherical"),
        (UsdPhysics.FixedJoint, "fixed"),
        (UsdPhysics.Joint, "joint"),
    ):
        if prim.IsA(schema):
            return name
    return None


def targets(prim, relation_name):
    relation = prim.GetRelationship(relation_name)
    return [str(x) for x in relation.GetTargets()] if relation else []


def bodies(prim):
    joint = UsdPhysics.Joint(prim)
    try:
        return (
            [str(x) for x in joint.GetBody0Rel().GetTargets()],
            [str(x) for x in joint.GetBody1Rel().GetTargets()],
        )
    except Exception:
        return [], []


def gripper(prim):
    path = str(prim.GetPath()).lower()
    return any(word in path for word in GRIPPER_WORDS)


def scene_prim_rows(stage):
    rows = []
    for label, path in SCENE_PRIMS.items():
        prim = stage.GetPrimAtPath(path)
        rows.append((label, path, prim.IsValid() if prim else False, prim.GetTypeName() if prim and prim.IsValid() else "—"))
    return rows


def drive(prim, instance="angular"):
    prefix = f"drive:{instance}:physics:"
    data = {
        key: authored(prim, prefix + attribute)
        for key, attribute in (
            ("k", "stiffness"),
            ("d", "damping"),
            ("f", "maxForce"),
            ("q", "targetPosition"),
            ("qd", "targetVelocity"),
            ("type", "type"),
        )
    }
    return data if any(value is not None for value in data.values()) else None


def runtime(report):
    report.heading("8. Runtime JointStateSensor")
    try:
        from isaacsim.sensors.experimental.physics import JointStateSensor

        reading = JointStateSensor(path=ROBOT_ROOT_PATH, enabled=True).get_sensor_reading()
        if not reading.is_valid:
            report.status("WARN", "Sensor invalid. Press Play and run again.")
            return
        rows = [
            (
                name,
                "revolute" if int(dof_type) == 0 else "prismatic",
                f"{float(position):.7g}",
                f"{float(velocity):.7g}",
                f"{float(effort):.7g}",
            )
            for name, position, velocity, effort, dof_type in zip(
                reading.dof_names,
                reading.positions,
                reading.velocities,
                reading.efforts,
                reading.dof_types,
            )
        ]
        report.table(("DOF", "type", "position", "velocity", "effort"), rows)
        report.status("OK", f"Runtime DOFs: {len(rows)}.")
    except Exception as error:
        report.status("WARN", f"Runtime sensor unavailable: {error}")


def run():
    report = Report()
    try:
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("No stage is open.")
        root = stage.GetPrimAtPath(ROBOT_ROOT_PATH)
        if not root or not root.IsValid():
            raise RuntimeError(f"Invalid ROBOT_ROOT_PATH: {ROBOT_ROOT_PATH}")
        # Asset Transformer makes collision meshes instanceable. A plain
        # PrimRange omits their instance proxies and falsely reports zero
        # collisions, so traverse the composed stage including proxies.
        prefix = ROBOT_ROOT_PATH + "/"
        prims = [
            prim
            for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
            if str(prim.GetPath()) == ROBOT_ROOT_PATH
            or str(prim.GetPath()).startswith(prefix)
        ]
        roots = [p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        joints = [(p, kind(p)) for p in prims if kind(p)]
        bodies_ = [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        collisions = [p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)]
        masses = [p for p in prims if p.HasAPI(UsdPhysics.MassAPI)]
        meshes = [p for p in prims if p.IsA(UsdGeom.Mesh)]

        report.heading("0. Stage")
        report.text(f"- Layer: {stage.GetRootLayer().identifier}")
        report.text(f"- Expected scene path: {EXPECTED_SCENE_PATH}")
        report.text(f"- Robot: {ROBOT_ROOT_PATH}")
        if EXPECTED_SCENE_PATH.as_posix() not in stage.GetRootLayer().identifier:
            report.status("WARN", "Current open stage is not `/home/gtk/rj45_newton_insertion/assets/scenes/5.usd`.")
        report.table(("label", "path", "exists", "type"), scene_prim_rows(stage))
        variant = root.GetVariantSets().GetVariantSet("Physics").GetVariantSelection()
        report.text(f"- Physics variant on root: {variant or 'not selected here'}")
        if variant and variant != "mujoco":
            report.status("WARN", f"Selected Physics variant is {variant}, not mujoco.")

        report.heading("1. Topology")
        fixed = {p.GetName() for p, t in joints if t == "fixed"}
        report.table(
            ("item", "count"),
            [
                ("ArticulationRootAPI", len(roots)),
                ("joints", len(joints)),
                ("fixed joints", len(fixed)),
                ("RigidBodyAPI", len(bodies_)),
                ("CollisionAPI", len(collisions)),
                ("Mesh", len(meshes)),
                ("MassAPI", len(masses)),
            ],
        )
        report.status("OK" if roots else "BAD", f"Articulation roots: {[str(p.GetPath()) for p in roots]}")
        for required in ("root_joint", "Arm_to_gripper", "gripper_to_plug"):
            report.status("OK" if required in fixed else "BAD", f"{required}: {'present' if required in fixed else 'missing'}")

        report.heading("2. Joints, drives, and Newton mimic")
        rows = []
        arm_found = set()
        gripper_active = []
        missing_drive = []
        for prim, joint_kind in joints:
            name = prim.GetName()
            arm_found.add(name) if name in ARM_JOINTS else None
            if joint_kind in ("revolute", "prismatic", "spherical") and gripper(prim):
                gripper_active.append(name)
            data = drive(prim, "linear" if joint_kind == "prismatic" else "angular")
            if joint_kind in ("revolute", "prismatic", "spherical") and data is None:
                missing_drive.append(name)
            body0, body1 = bodies(prim)
            rows.append(
                (
                    name,
                    joint_kind,
                    fmt(authored(prim, "physics:lowerLimit")),
                    fmt(authored(prim, "physics:upperLimit")),
                    fmt(data["k"] if data else None),
                    fmt(data["d"] if data else None),
                    fmt(data["f"] if data else None),
                    ", ".join(targets(prim, "newton:mimicJoint")) or "—",
                    f"{body0} → {body1}",
                )
            )
        report.table(("joint", "type", "lower", "upper", "K", "D", "maxF", "mimic", "bodies"), rows)
        missing_arm = sorted(set(ARM_JOINTS) - arm_found)
        report.status("OK" if not missing_arm else "BAD", "Seven arm joints found." if not missing_arm else f"Missing: {missing_arm}")
        report.status("OK" if not missing_drive else "BAD", f"Active joints without authored drive: {missing_drive}")
        report.status("WARN", "USD K/D are asset values; Isaac Lab actuator configuration can override runtime gains.")

        report.heading("3. Mujoco actuators")
        actuator_rows = []
        for prim in prims:
            target = targets(prim, "mjc:target")
            if target:
                actuator_rows.append(
                    (
                        str(prim.GetPath()),
                        ", ".join(target),
                        fmt(authored(prim, "mjc:forceRange:min")),
                        fmt(authored(prim, "mjc:forceRange:max")),
                        fmt(authored(prim, "mjc:gainPrm")),
                        fmt(authored(prim, "mjc:biasPrm")),
                    )
                )
        report.table(("actuator", "target", "force min", "force max", "gainPrm", "biasPrm"), actuator_rows)
        report.status("OK" if actuator_rows else "BAD", f"Mujoco actuators: {len(actuator_rows)}.")
        no_gain = sum(row[4] == "—" or row[5] == "—" for row in actuator_rows)
        if no_gain:
            report.status("WARN", f"Mujoco actuators missing gainPrm/biasPrm: {no_gain}.")

        report.heading("4. Gripper")
        mimic_count = sum(bool(targets(p, "newton:mimicJoint")) for p, _ in joints)
        illegal_limits = []
        for prim, joint_kind in joints:
            name = prim.GetName()
            if joint_kind != "revolute" or name not in GRIPPER_LIMITS_DEG:
                continue
            lower = authored(prim, "physics:lowerLimit")
            upper = authored(prim, "physics:upperLimit")
            expected_lower, expected_upper = GRIPPER_LIMITS_DEG[name]
            if lower is None or upper is None or not lower < upper:
                illegal_limits.append(f"{name}: {fmt(lower)} .. {fmt(upper)}")
            elif abs(float(lower) - expected_lower) > 1.0e-3 or abs(float(upper) - expected_upper) > 1.0e-3:
                illegal_limits.append(
                    f"{name}: {fmt(lower)} .. {fmt(upper)} expected {expected_lower:.6g} .. {expected_upper:.6g}"
                )
        master_actuators_bad = []
        follower_actuators_bad = []
        for prim in prims:
            if not targets(prim, "mjc:target"):
                continue
            path = str(prim.GetPath())
            if GRIPPER_MASTER in path:
                force_min = authored(prim, "mjc:forceRange:min")
                force_max = authored(prim, "mjc:forceRange:max")
                if not force_range_is_legal(force_min, force_max):
                    master_actuators_bad.append(f"{path}: {fmt(force_min)} .. {fmt(force_max)}")
                continue
            follower_names = [joint for joint in GRIPPER_LIMITS_DEG if joint != GRIPPER_MASTER]
            if not any(joint in path for joint in follower_names):
                continue
            force_min = authored(prim, "mjc:forceRange:min")
            force_max = authored(prim, "mjc:forceRange:max")
            gain = authored_list(prim, "mjc:gainPrm")
            bias = authored_list(prim, "mjc:biasPrm")
            zero_gain_bias = all(abs(float(value)) <= 1.0e-12 for value in gain + bias)
            legal_tiny_range = (
                force_min is not None
                and force_max is not None
                and float(force_min) < float(force_max)
                and abs(float(force_min)) <= DISABLED_FOLLOWER_FORCE_EPS
                and abs(float(force_max)) <= DISABLED_FOLLOWER_FORCE_EPS
            )
            if not (zero_gain_bias and legal_tiny_range):
                follower_actuators_bad.append(path)
        report.status("OK" if not illegal_limits else "BAD", f"Illegal gripper limits: {illegal_limits}")
        report.status(
            "OK" if not master_actuators_bad else "BAD",
            f"Joint1 master actuator illegal force ranges: {master_actuators_bad}",
        )
        report.status(
            "OK" if not follower_actuators_bad else "WARN",
            f"Follower gripper actuators not safely disabled: {follower_actuators_bad}",
        )
        report.status("OK" if mimic_count == 5 else "WARN", f"Newton mimic relationships: {mimic_count}; expected 5.")
        report.text(
            "Phase A keeps legal gripper ranges; Joint1 remains the only master actuator with min < max, "
            "and Joint2~Joint6 use zero gain/bias plus legal near-zero force ranges."
        )

        report.heading("5. Mass and inertia")
        rows = []
        invalid = 0
        for prim in masses:
            api = UsdPhysics.MassAPI(prim)
            mass = api.GetMassAttr().Get()
            inertia = api.GetDiagonalInertiaAttr().Get()
            center = api.GetCenterOfMassAttr().Get()
            issues = []
            if not finite(mass) or float(mass) < MASS_EPS:
                issues.append("bad mass")
            try:
                values = [float(inertia[i]) for i in range(3)]
                if any(not math.isfinite(x) or x < INERTIA_EPS for x in values):
                    issues.append("bad inertia")
            except Exception:
                issues.append("missing/unreadable inertia")
            invalid += bool(issues)
            rows.append((str(prim.GetPath()), fmt(mass), fmt(inertia), fmt(center), ", ".join(issues) or "OK"))
        report.table(("body", "mass", "inertia", "COM", "diagnosis"), rows)
        report.status("OK" if masses and not invalid else "BAD", f"Mass bodies={len(masses)}, invalid={invalid}.")

        report.heading("6. Collision")
        categories = {"arm": [], "gripper": [], "plug": []}
        for prim in collisions:
            path = str(prim.GetPath())
            category = "plug" if "rj45_plug" in path.lower() else "gripper" if gripper(prim) else "arm"
            categories[category].append(path)
        report.table(("category", "count"), [(name, len(paths)) for name, paths in categories.items()])
        report.status("OK" if categories["plug"] else "BAD", f"Plug collision prims: {len(categories['plug'])}.")

        report.heading("7. Self collision")
        self_collision = []
        for prim in roots:
            for attribute in prim.GetAttributes():
                name = attribute.GetName()
                if "self" in name.lower() and "collision" in name.lower():
                    self_collision.append((str(prim.GetPath()), name, attribute.Get()))
        report.table(("prim", "attribute", "value"), self_collision)
        if not self_collision:
            report.status("WARN", "No self-collision attribute found.")
        elif any(bool(value) for _, _, value in self_collision):
            report.status("WARN", "Self collision is enabled; inspect gripper overlap/chatter.")
        else:
            report.status("OK", "Self collision is disabled.")

        runtime(report)
        report.heading("9. Summary")
        report.status("BAD" if report.bad else "OK", f"Blocking findings: {report.bad}.")
        report.text(f"- Warnings: {report.warn}")
        report.text("- Validate robot-only stability before adding table/socket contact.")
    except Exception as error:
        report.heading("Fatal error")
        report.status("BAD", f"{type(error).__name__}: {error}")
        report.text("    " + traceback.format_exc().replace("\\n", "\\n    "))
        raise
    finally:
        report.write()


run()
