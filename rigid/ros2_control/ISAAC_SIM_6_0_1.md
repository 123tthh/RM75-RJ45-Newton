# Isaac Sim 6.0.1 ROS 2 joint verification

The active simulator is Isaac Sim 6.0.1 with the project's Newton/MJWarp
robot asset. RealMan's `rm_description` documentation is useful for model,
TF, and joint naming, while `rm_example` and `rm_driver` commands target
the physical controller or RealMan's Gazebo/MoveIt stack. Do not send
`/rm_driver/movej_cmd` to Isaac Sim unless a custom adapter node is running.

Isaac Sim's documented native bridge uses:

| Direction | Topic | Type |
|---|---|---|
| Isaac Sim → ROS 2 | `/joint_states` | `sensor_msgs/msg/JointState` |
| ROS 2 → Isaac Sim | `/joint_command` | `sensor_msgs/msg/JointState` |

The project USD uses `joint_1` through `joint_7`. RealMan's ROS packages
normally expose `joint1` through `joint7`; that naming difference is
intentional and the simulator scripts use the USD names.

## Configure the Action Graph

1. Start Isaac Sim 6.0.1 with the ROS 2 bridge enabled and the appropriate ROS
   environment sourced.
2. Load the combined RM75 USD and identify the articulation prim path.
3. Open **Window → Script Editor**.
4. Open `10_setup_isaac_sim_ros2_graph.py`.
5. Set `ROBOT_PATH` to the articulation prim, for example
   `/World/RM75_6F`.
6. Run it once, then press **Play**.

The graph contains:

- On Playback Tick
- Isaac Read Simulation Time
- ROS2 Publish Joint State
- ROS2 Subscribe Joint State
- Articulation Controller

## Verify feedback

```bash
source /opt/ros/humble/setup.bash
cd ~/rj45_newton_insertion
python3 ros2_control/02_joint_state_monitor.py \
  --joint-names joint_1 joint_2 joint_3 joint_4 joint_5 joint_6 joint_7 \
  --samples 100 --timeout 10
```

## Verify simulated movement

Dry-run:

```bash
python3 ros2_control/11_isaac_sim_joint_test.py \
  --delta-deg 1 0 0 0 0 0 0
```

Execute in simulation:

```bash
python3 ros2_control/11_isaac_sim_joint_test.py \
  --delta-deg 1 0 0 0 0 0 0 --execute
```

Expected final result:

```text
RM75_ISAAC_SIM_JOINT_CONTROL=PASS
```

This verifies ROS transport, seven-joint command routing, articulation
movement, and feedback. It does not validate the physical RM75 controller.

References:

- RealMan `rm_description`:
  <https://develop.realman-robotics.com/robot/ros2/description/>
- RealMan `rm_example`:
  <https://develop.realman-robotics.com/robot/ros2/example/>
- Isaac Sim 6.0.1 local documentation:
  `/home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/ros2_tutorials/tutorial_ros2_manipulation.md`

