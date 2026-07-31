# Verified rm_driver interfaces

This file describes the **physical RealMan driver**. Isaac Sim 6.0.1 uses
`/joint_command` with `sensor_msgs/msg/JointState`; see
[`ISAAC_SIM_6_0_1.md`](ISAAC_SIM_6_0_1.md).

The following interfaces come from the official RealMan
`ros2_rm_robot` Humble branch, not inferred API names.

| Purpose | Topic | Type | Relevant fields |
|---|---|---|---|
| Joint feedback | `/joint_states` | `sensor_msgs/msg/JointState` | `name[]`, `position[]`, `velocity[]`, `effort[]` |
| Joint-space command | `/rm_driver/movej_cmd` | `rm_ros_interfaces/msg/Movej` | `joint[]`, `speed`, `block`, `trajectory_connect`, `dof` |
| MOVEJ result | `/rm_driver/movej_result` | `std_msgs/msg/Bool` | `data` |

For RM75, `Movej.joint` contains seven target angles in radians and
`Movej.dof` must be 7. The driver publishes joint positions in radians on
`/joint_states`; its documentation currently marks velocity and effort as
unused.

Additional useful read-only topics documented by the driver include:

- `/rm_driver/udp_joint_error_code`
- `/rm_driver/udp_arm_err`
- `/rm_driver/udp_sys_err`
- `/rm_driver/udp_arm_current_status`
- `/rm_driver/udp_joint_current`
- `/rm_driver/udp_six_zero_force`

Primary references:

- <https://github.com/RealManRobot/ros2_rm_robot/tree/humble/rm_driver>
- <https://github.com/RealManRobot/ros2_rm_robot/blob/humble/rm_driver/doc/RealMan%20Robotic%20Arm%20rm_driver%20Topic%20Detailed%20Description%20%28ROS2%29.md>
- Local ROS 2 API reference:
  `/home/gtk/ai_docs/docs.ros.org/en/rolling/Tutorials/Beginner-Client-Libraries/Writing-A-Simple-Py-Publisher-And-Subscriber.md`
