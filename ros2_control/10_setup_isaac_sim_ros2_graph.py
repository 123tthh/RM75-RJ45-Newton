#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/ros2_tutorials/tutorial_ros2_manipulation.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/py/source/extensions/isaacsim.ros2.nodes/docs/ogn/OgnROS2SubscribeJointState.md
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/py/source/extensions/isaacsim.ros2.nodes/docs/ogn/OgnROS2PublishJointState.md
"""Create the Isaac Sim 6.0.1 ROS 2 joint-state Action Graph.

Run this file from Isaac Sim's Script Editor after the combined RM75 asset is
present on the stage. Set ROBOT_PATH to the prim carrying the articulation.
"""

from __future__ import annotations

import omni.graph.core as og


ROBOT_PATH = "/World/RM75_6F"
GRAPH_PATH = "/RM75_ROS2_JointGraph"


def configure_joint_state_graph(robot_path: str = ROBOT_PATH, graph_path: str = GRAPH_PATH) -> None:
    """Create /joint_states publisher and /joint_command subscriber graph."""
    og.Controller.edit(
        {"graph_path": graph_path, "evaluator_name": "execution"},
        {
            og.Controller.Keys.CREATE_NODES: [
                ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                ("PublishJointState", "isaacsim.ros2.bridge.ROS2PublishJointState"),
                ("SubscribeJointState", "isaacsim.ros2.bridge.ROS2SubscribeJointState"),
                ("ArticulationController", "isaacsim.core.nodes.IsaacArticulationController"),
            ],
            og.Controller.Keys.CONNECT: [
                ("OnPlaybackTick.outputs:tick", "PublishJointState.inputs:execIn"),
                ("OnPlaybackTick.outputs:tick", "SubscribeJointState.inputs:execIn"),
                ("SubscribeJointState.outputs:execOut", "ArticulationController.inputs:execIn"),
                ("ReadSimTime.outputs:simulationTime", "PublishJointState.inputs:timeStamp"),
                ("SubscribeJointState.outputs:jointNames", "ArticulationController.inputs:jointNames"),
                (
                    "SubscribeJointState.outputs:positionCommand",
                    "ArticulationController.inputs:positionCommand",
                ),
                (
                    "SubscribeJointState.outputs:velocityCommand",
                    "ArticulationController.inputs:velocityCommand",
                ),
                (
                    "SubscribeJointState.outputs:effortCommand",
                    "ArticulationController.inputs:effortCommand",
                ),
            ],
            og.Controller.Keys.SET_VALUES: [
                ("PublishJointState.inputs:targetPrim", robot_path),
                ("PublishJointState.inputs:topicName", "joint_states"),
                ("SubscribeJointState.inputs:topicName", "joint_command"),
                ("ArticulationController.inputs:robotPath", robot_path),
            ],
        },
    )
    print(f"Created {graph_path} for {robot_path}")


configure_joint_state_graph()

