#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.ros.org/en/rolling/Tutorials/Beginner-Client-Libraries/Writing-A-Simple-Py-Publisher-And-Subscriber.md
# /home/gtk/rj45_newton_insertion/ros2_control/INTERFACES.md
"""Read-only ROS graph check for the RM75 driver topics used by this project."""

from __future__ import annotations

import argparse
import time

import rclpy
from rclpy.node import Node


REQUIRED_TOPICS = {
    "/joint_states": "sensor_msgs/msg/JointState",
    "/rm_driver/movej_cmd": "rm_ros_interfaces/msg/Movej",
    "/rm_driver/movej_result": "std_msgs/msg/Bool",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args()

    rclpy.init()
    node = Node("rm75_topic_probe")
    try:
        deadline = time.monotonic() + args.timeout
        discovered: dict[str, list[str]] = {}
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.2)
            discovered = dict(node.get_topic_names_and_types())
            if all(name in discovered for name in REQUIRED_TOPICS):
                break

        failures: list[str] = []
        for name, expected_type in REQUIRED_TOPICS.items():
            actual = discovered.get(name, [])
            ok = expected_type in actual
            print(f"{'PASS' if ok else 'FAIL'} {name}: {actual or 'missing'}")
            if not ok:
                failures.append(f"{name}: expected {expected_type}, got {actual or 'missing'}")
        if failures:
            raise SystemExit("RM75 topic probe failed:\n- " + "\n- ".join(failures))
        print("RM75_TOPIC_PROBE=PASS")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

