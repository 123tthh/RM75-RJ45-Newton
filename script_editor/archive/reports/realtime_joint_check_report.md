# RM75 realtime joint check

> Isaac Sim 6.0.1 Script Editor; read-only joint state and actuator validation.


## Stage

- Stage root layer: file:/home/gtk/rj45_newton_insertion/assets/scenes/2.usd
- Robot root: /World/RM75
- Auto play: True

## USD / MuJoCo actuator check

| joint | joint prim | lower | upper | actuator type | force min | force max | gainPrm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| joint_1 | OK | -177.961 | 177.961 | MjcActuator | -60 | 60 | [800.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| joint_2 | OK | -129.998 | 129.998 | MjcActuator | -60 | 60 | [800.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| joint_3 | OK | -177.961 | 177.961 | MjcActuator | -30 | 30 | [500.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| joint_4 | OK | -134.989 | 134.989 | MjcActuator | -30 | 30 | [400.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| joint_5 | OK | -177.961 | 177.961 | MjcActuator | -10 | 10 | [250.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| joint_6 | OK | -127.999 | 127.999 | MjcActuator | -10 | 10 | [200.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| joint_7 | OK | -359.818 | 359.818 | MjcActuator | -10 | 10 | [150.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| EG2_4C2_4C2_Joint1 | OK | 0 | 0 | MjcActuator | 0 | 0 | [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| EG2_4C2_4C2_Joint2 | OK | 0 | 0 | MjcActuator | 0 | 0 | [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| EG2_4C2_4C2_Joint3 | OK | 0 | 0 | MjcActuator | 0 | 0 | [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| EG2_4C2_4C2_Joint4 | OK | 0 | 0 | MjcActuator | 0 | 0 | [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| EG2_4C2_4C2_Joint5 | OK | 0 | 0 | MjcActuator | 0 | 0 | [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| EG2_4C2_4C2_Joint6 | OK | 0 | 0 | MjcActuator | 0 | 0 | [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |

- Arm actuators with missing/short `mjc:gainPrm` or `mjc:biasPrm`: []
- Unlocked gripper joints: []
- Gripper actuators with non-zero force range: []

## Articulation root check

- Articulation roots: ['/World/RM75/Geometry']
- /World/RM75/Geometry newton:selfCollisionEnabled = 0

## Realtime Articulation DOF state

- Wrapped articulation path: /World/RM75/Geometry
- DOF count: 0
- DOF names: []
- DOF paths: [[]]
- Link count: 16

## Realtime read failed

- Error: AssertionError: Instance's physics tensor entity is not valid. Play the simulation/timeline to re-initialize it
- If the stage is valid, press Play and run again.
- Tensor-backed articulation state is only valid after the simulation has started.
