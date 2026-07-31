#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/ros2_tutorials/tutorial_ros2_manipulation.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/py/source/extensions/isaacsim.ros2.nodes/docs/ogn/OgnROS2SubscribeJointState.md
"""Validate seven-joint motion and feedback through Isaac Sim's ROS 2 bridge."""

from __future__ import annotations

import argparse
import math
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState


JOINT_NAMES = tuple(f"joint_{index}" for index in range(1, 8))
LIMIT_DEG = (178.0, 130.0, 178.0, 135.0, 178.0, 128.0, 360.0)
MAX_DELTA_DEG = 5.0


class IsaacJointTest(Node):
    def __init__(self) -> None:
        super().__init__("rm75_isaac_sim_joint_test")
        self.position: list[float] | None = None
        self.create_subscription(JointState, "/joint_states", self._on_state, 10)
        self.publisher = self.create_publisher(JointState, "/joint_command", 10)

    def _on_state(self, message: JointState) -> None:
        index = {name: offset for offset, name in enumerate(message.name)}
        if all(name in index for name in JOINT_NAMES):
            values = [float(message.position[index[name]]) for name in JOINT_NAMES]
            if all(math.isfinite(value) for value in values):
                self.position = values


def _spin_until(node: IsaacJointTest, predicate, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
        if predicate():
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delta-deg", type=float, nargs=7, required=True)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--tolerance-deg", type=float, default=1.0)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if any(abs(value) > MAX_DELTA_DEG for value in args.delta_deg):
        parser.error(f"every --delta-deg value must be within ±{MAX_DELTA_DEG} degrees")
    if args.timeout <= 0 or args.tolerance_deg <= 0:
        parser.error("--timeout and --tolerance-deg must be positive")

    rclpy.init()
    node = IsaacJointTest()
    try:
        if not _spin_until(node, lambda: node.position is not None, 5.0):
            raise SystemExit(
                "No joint_1..joint_7 feedback. Press Play and verify the Isaac Sim ROS 2 Action Graph."
            )
        assert node.position is not None
        target = [current + math.radians(delta) for current, delta in zip(node.position, args.delta_deg)]
        violations = [
            f"joint_{index}: {math.degrees(value):.3f}° outside ±{limit}°"
            for index, (value, limit) in enumerate(zip(target, LIMIT_DEG), start=1)
            if abs(math.degrees(value)) > limit
        ]
        if violations:
            raise SystemExit("Target violates RM75 limits:\n- " + "\n- ".join(violations))

        print("current_deg=" + ",".join(f"{math.degrees(value):.4f}" for value in node.position))
        print("target_deg=" + ",".join(f"{math.degrees(value):.4f}" for value in target))
        if not args.execute:
            print("DRY_RUN: no /joint_command published; add --execute to move the simulated arm")
            return
        if node.publisher.get_subscription_count() < 1:
            raise SystemExit("Isaac Sim has no subscriber on /joint_command")

        command = JointState()
        command.name = list(JOINT_NAMES)
        command.position = target
        publish_deadline = time.monotonic() + 1.0
        while time.monotonic() < publish_deadline:
            command.header.stamp = node.get_clock().now().to_msg()
            node.publisher.publish(command)
            rclpy.spin_once(node, timeout_sec=0.05)

        tolerance = math.radians(args.tolerance_deg)
        reached = _spin_until(
            node,
            lambda: node.position is not None
            and max(abs(actual - desired) for actual, desired in zip(node.position, target)) <= tolerance,
            args.timeout,
        )
        if not reached:
            actual = node.position or [math.nan] * 7
            error_deg = [
                math.degrees(actual_value - target_value)
                for actual_value, target_value in zip(actual, target)
            ]
            raise SystemExit(f"Simulation feedback did not reach target; error_deg={error_deg}")
        print("RM75_ISAAC_SIM_JOINT_CONTROL=PASS")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

