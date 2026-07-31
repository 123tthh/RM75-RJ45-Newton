# Hardware motion safety checklist

Complete every item before adding `--execute`:

- [ ] RM75 emergency-stop button is reachable and tested.
- [ ] Robot workspace is clear of people, cables, fixtures, and singular poses.
- [ ] Payload and tool configuration match the installed EG2-4C2 and RJ45 plug.
- [ ] Driver reports RM75 with 7 DOF and no arm/system/joint errors.
- [ ] `01_topic_probe.py` passes.
- [ ] `02_joint_state_monitor.py` receives finite values for `joint1..joint7`.
- [ ] No MoveIt, teach pendant program, or other node is publishing motion commands.
- [ ] The dry-run target is visually reviewed against current joint positions.
- [ ] Initial test uses one joint, at most 1°, and speed no greater than 10%.

The movement script enforces:

- exactly seven joint increments;
- maximum absolute increment of 5° per joint;
- RM75 joint-limit checks;
- speed range 1–20%;
- explicit `--execute`;
- active driver subscriber detection;
- `movej_result == true`;
- final `/joint_states` feedback tolerance.

It cannot detect obstacles or guarantee collision avoidance. The operator
remains responsible for hardware safety and emergency stop.

