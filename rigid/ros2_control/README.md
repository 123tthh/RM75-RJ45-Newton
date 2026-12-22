# RM75 ROS 2 verification

The current simulator is **Isaac Sim 6.0.1**. Start with
[`ISAAC_SIM_6_0_1.md`](ISAAC_SIM_6_0_1.md), which uses the native
`/joint_states` and `/joint_command` bridge.

Scripts `01`–`03` are retained separately for physical RM75 validation
against RealMan's `humble/rm_driver`. They do not control Isaac Sim and do
not control the six EG2-4C2 URDF joints.

Reference implementation:
<https://github.com/RealManRobot/ros2_rm_robot/tree/humble/rm_driver>

## Physical rm_driver prerequisites

- ROS 2 Humble environment containing `rm_driver` and `rm_ros_interfaces`.
- RM75 controller reachable from the driver host.
- Driver configuration uses `arm_type: RM_75`, `arm_dof: 7`, and joint names
  `joint1` through `joint7`.
- No other node is commanding the arm.

Start the official driver in terminal 1:

```bash
source /opt/ros/humble/setup.bash
source /path/to/ros2_rm_robot/install/setup.bash
ros2 launch rm_driver rm_75_driver.launch.py
```

In terminal 2:

```bash
source /opt/ros/humble/setup.bash
source /path/to/ros2_rm_robot/install/setup.bash
cd ~/rj45_newton_insertion
```

## Physical rm_driver verification sequence

1. Read-only topic/type discovery:

   ```bash
   python3 ros2_control/01_topic_probe.py
   ```

2. Read and validate 100 seven-joint samples:

   ```bash
   python3 ros2_control/02_joint_state_monitor.py \
     --samples 100 --timeout 10 \
     --csv logs/rm75_joint_states.csv
   ```

3. Dry-run a 1° J1 motion:

   ```bash
   python3 ros2_control/03_safe_movej_test.py \
     --delta-deg 1 0 0 0 0 0 0
   ```

4. After completing [SAFETY.md](SAFETY.md), execute it:

   ```bash
   python3 ros2_control/03_safe_movej_test.py \
     --delta-deg 1 0 0 0 0 0 0 \
     --speed 10 --execute
   ```

A successful hardware test ends with:

```text
RM75_TOPIC_PROBE=PASS
RM75_JOINT_STATE=PASS
RM75_MOVEJ_AND_FEEDBACK=PASS
```

The official driver branch targets ROS 2 Humble. The scripts only use stable
`rclpy` publisher/subscriber APIs and can be syntax-checked under Rolling, but
hardware validation should use the same Humble environment as `rm_driver`.
