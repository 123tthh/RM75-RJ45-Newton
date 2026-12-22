#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.ros.org/en/rolling/Tutorials/Beginner-Client-Libraries/Writing-A-Simple-Py-Publisher-And-Subscriber.md
# /home/gtk/rj45_newton_insertion/ros2_control/INTERFACES.md
"""Safely verify a small seven-joint RM75 MOVEJ command and state feedback."""

from __future__ import annotations

import argparse
import math
import time

import rclpy
from rclpy.node import Node
from rm_ros_interfaces.msg import Movej
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool


JOINT_NAMES = tuple(f"joint{index}" for index in range(1, 8))
LIMIT_DEG = (178.0, 130.0, 178.0, 135.0, 178.0, 128.0, 360.0)
MAX_DELTA_DEG = 5.0
MAX_SPEED_PERCENT = 20


class SafeMoveJTest(Node):
    def __init__(self) -> None:
        super().__init__("rm75_safe_movej_test")
        self.position: list[float] | None = None
        self.result: bool | None = None
        self.create_subscription(JointState, "/joint_states", self._on_state, 10)
        self.create_subscription(Bool, "/rm_driver/movej_result", self._on_result, 10)
        self.publisher = self.create_publisher(Movej, "/rm_driver/movej_cmd", 10)

    def _on_state(self, message: JointState) -> None:
        index = {name: offset for offset, name in enumerate(message.name)}
        if all(name in index for name in JOINT_NAMES):
            values = [float(message.position[index[name]]) for name in JOINT_NAMES]
            if all(math.isfinite(value) for value in values):
                self.position = values

    def _on_result(self, message: Bool) -> None:
        self.result = bool(message.data)


def _spin_until(node: SafeMoveJTest, predicate, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        if predicate():
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delta-deg", type=float, nargs=7, required=True)
    parser.add_argument("--speed", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--tolerance-deg", type=float, default=1.0)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if any(abs(value) > MAX_DELTA_DEG for value in args.delta_deg):
        parser.error(f"every --delta-deg value must be within ±{MAX_DELTA_DEG} degrees")
    if not 1 <= args.speed <= MAX_SPEED_PERCENT:
        parser.error(f"--speed must be in [1, {MAX_SPEED_PERCENT}]")
    if args.timeout <= 0 or args.tolerance_deg <= 0:
        parser.error("--timeout and --tolerance-deg must be positive")

    rclpy.init()
    node = SafeMoveJTest()
    try:
        if not _spin_until(node, lambda: node.position is not None, 5.0):
            raise SystemExit("No valid seven-joint /joint_states message within 5 seconds")
        assert node.position is not None
        target = [current + math.radians(delta) for current, delta in zip(node.position, args.delta_deg)]
        violations = [
            f"joint{index}: {math.degrees(value):.3f}° outside ±{limit}°"
            for index, (value, limit) in enumerate(zip(target, LIMIT_DEG), start=1)
            if abs(math.degrees(value)) > limit
        ]
        if violations:
            raise SystemExit("Target violates RM75 limits:\n- " + "\n- ".join(violations))

        print("current_deg=" + ",".join(f"{math.degrees(value):.4f}" for value in node.position))
        print("target_deg=" + ",".join(f"{math.degrees(value):.4f}" for value in target))
        print(f"speed_percent={args.speed}")
        if not args.execute:
            print("DRY_RUN: no command published; add --execute after completing SAFETY.md")
            return
        if node.publisher.get_subscription_count() < 1:
            raise SystemExit("No rm_driver subscriber on /rm_driver/movej_cmd")

        command = Movej()
        command.joint = target
        command.speed = args.speed
        command.block = True
        command.trajectory_connect = 0
        command.dof = 7
        node.result = None
        node.publisher.publish(command)
        if not _spin_until(node, lambda: node.result is not None, args.timeout):
            raise SystemExit("Timed out waiting for /rm_driver/movej_result")
        if node.result is not True:
            raise SystemExit("rm_driver rejected MOVEJ command")

        tolerance = math.radians(args.tolerance_deg)
        if not _spin_until(
            node,
            lambda: node.position is not None
            and max(abs(actual - desired) for actual, desired in zip(node.position, target)) <= tolerance,
            5.0,
        ):
            actual = node.position or [math.nan] * 7
            errors = [math.degrees(actual_value - target_value) for actual_value, target_value in zip(actual, target)]
            raise SystemExit(f"MOVEJ returned success but feedback did not reach tolerance; error_deg={errors}")
        print("RM75_MOVEJ_AND_FEEDBACK=PASS")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

