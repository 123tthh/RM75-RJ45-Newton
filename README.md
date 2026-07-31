# RJ45 Newton Insertion

Newton/MJWarp-only Isaac Lab direct-RL scaffold for RM75-6F RJ45
insertion. The selected robot asset includes the EG2-4C2 gripper and an RJ45
plug connected through fixed joints.

See `docs/run_commands.md`. Do not install packages after entering the Isaac runtime.

Project background, active asset requirements, coordinate conventions, and
current acceptance gates are documented in
[`docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md`](docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md).

The authoritative directory and asset map is
[`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md). Runtime code must use
the paths marked **active** there; historical imports live under
`assets/archive/` and must not be referenced by environments or training jobs.
Documentation is ordered by workflow and date in
[`docs/INDEX.md`](docs/INDEX.md); start there instead of selecting a task file
by filename similarity.

Isaac Sim 6.0.1 ROS 2 joint control and separate physical-RM75 checks are
documented in [`ros2_control/README.md`](ros2_control/README.md). This is not
a `controller_manager` hardware-interface implementation.
