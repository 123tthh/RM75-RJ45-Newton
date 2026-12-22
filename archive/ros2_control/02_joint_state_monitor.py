#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.ros.org/en/rolling/Tutorials/Beginner-Client-Libraries/Writing-A-Simple-Py-Publisher-And-Subscriber.md
# /home/gtk/ai_docs/docs.ros.org/en/rolling/p/joint_state_broadcaster/generated/classjoint__state__broadcaster_1_1JointStateBroadcaster.md
# /home/gtk/rj45_newton_insertion/ros2_control/INTERFACES.md
"""Validate and optionally record RM75 seven-joint state messages."""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState


DEFAULT_JOINTS = tuple(f"joint{index}" for index in range(1, 8))


class JointStateMonitor(Node):
    def __init__(self, expected_names: tuple[str, ...]) -> None:
        super().__init__("rm75_joint_state_monitor")
        self.expected_names = expected_names
        self.samples: list[tuple[float, list[float], list[float]]] = []
        self.create_subscription(JointState, "/joint_states", self._on_state, 10)

    def _on_state(self, message: JointState) -> None:
        index = {name: offset for offset, name in enumerate(message.name)}
        missing = [name for name in self.expected_names if name not in index]
        if missing:
            self.get_logger().error(f"Missing RM75 joints: {missing}; received={list(message.name)}")
            return
        position = [float(message.position[index[name]]) for name in self.expected_names]
        if not all(math.isfinite(value) for value in position):
            self.get_logger().error(f"Non-finite joint position: {position}")
            return
        velocity = [
            float(message.velocity[index[name]]) if len(message.velocity) > index[name] else math.nan
            for name in self.expected_names
        ]
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1.0e-9
        self.samples.append((stamp, position, velocity))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--joint-names", nargs=7, default=DEFAULT_JOINTS)
    args = parser.parse_args()
    if args.samples <= 0 or args.timeout <= 0:
        parser.error("--samples and --timeout must be positive")

    rclpy.init()
    node = JointStateMonitor(tuple(args.joint_names))
    try:
        deadline = time.monotonic() + args.timeout
        while len(node.samples) < args.samples and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        if len(node.samples) < args.samples:
            raise SystemExit(f"Timeout: received {len(node.samples)}/{args.samples} valid samples")

        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            with args.csv.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    ["stamp_s"]
                    + [f"{name}_position_rad" for name in node.expected_names]
                    + [f"{name}_velocity_rad_s" for name in node.expected_names]
                )
                for stamp, position, velocity in node.samples:
                    writer.writerow([stamp, *position, *velocity])

        first_stamp = node.samples[0][0]
        last_stamp = node.samples[-1][0]
        duration = last_stamp - first_stamp
        rate = (len(node.samples) - 1) / duration if duration > 0 else math.nan
        latest_deg = [math.degrees(value) for value in node.samples[-1][1]]
        print(f"samples={len(node.samples)} duration_s={duration:.6f} estimated_hz={rate:.2f}")
        print("latest_joint_deg=" + ",".join(f"{value:.4f}" for value in latest_deg))
        print("RM75_JOINT_STATE=PASS")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

