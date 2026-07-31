# RM75 Newton actuator patch report

- Stage path: `/home/gtk/rj45_newton_insertion/assets/scenes/2.usd`
- Robot path: `/World/RM75`
- Mode: `conservative`
- Soft insertion: `False`
- Apply: `True`
- Save: `True`
- Note: Isaac Sim 6.0.1 uses `mjc:*` MuJoCo schema attributes; this script does not create `mujoco:*` custom aliases.

## Official RM75 source file

- Source path: `/home/gtk/rj45_newton_insertion/script_editor/本体参数：RM75系列参数及D-H模型 _ 睿尔曼智能科技_files/本体参数：RM75系列参数及D-H模型 _ 睿尔曼智能科技.html`
| official text check | found |
| --- | --- |
| J1 ±178 | True |
| J2 ±130 | True |
| J3 ±178 | True |
| J4 ±135 | True |
| J5 ±178 | True |
| J6 ±128 | True |
| J7 ±360 | True |
| RM75-6F payload chart present | True |


## Articulation and variant checks

- Articulation roots: `['/World/RM75/Geometry']`
- Physics variant options on robot: `['mujoco', 'none', 'physics', 'physx']`
- Physics variant old selection: `physx`
- Physics variant new selection: `mujoco`

## Official RM75-6F reference

- DOF: 7
- Payload: 5 kg
| joint | official limit deg | official max speed deg/s |
| --- | --- | --- |
| joint_1 | ±178 | 180 |
| joint_2 | ±130 | 180 |
| joint_3 | ±178 | 225 |
| joint_4 | ±135 | 225 |
| joint_5 | ±178 | 225 |
| joint_6 | ±128 | 225 |
| joint_7 | ±360 | 225 |


## Arm joint / actuator validation

| joint | lower deg | upper deg | old force min | old force max | new force min | new force max | force action | attribute actions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| joint_1 | -177.961 | 177.961 | -60 | 60 | -60 | 60 | preserve legal imported range | {} |
| joint_2 | -129.998 | 129.998 | -60 | 60 | -60 | 60 | preserve legal imported range | {} |
| joint_3 | -177.961 | 177.961 | -30 | 30 | -30 | 30 | preserve legal imported range | {} |
| joint_4 | -134.989 | 134.989 | -30 | 30 | -30 | 30 | preserve legal imported range | {} |
| joint_5 | -177.961 | 177.961 | -10 | 10 | -10 | 10 | preserve legal imported range | {} |
| joint_6 | -127.999 | 127.999 | -10 | 10 | -10 | 10 | preserve legal imported range | {} |
| joint_7 | -359.818 | 359.818 | -10 | 10 | -10 | 10 | preserve legal imported range | {} |


## Arm actuator Kp/Kd calculation

| joint | source | J_eff | tau_max | e_allow | Kp_dyn | Kp_max | final Kp | final Kd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| joint_1 | conservative | — | 60 | 0.12 | — | 350 | 300 | 24 |
| joint_2 | conservative | — | 60 | 0.1 | — | 420 | 360 | 28.8 |
| joint_3 | conservative | — | 30 | 0.1 | — | 210 | 180 | 14.4 |
| joint_4 | conservative | — | 30 | 0.1 | — | 210 | 180 | 14.4 |
| joint_5 | conservative | — | 10 | 0.1 | — | 70 | 60 | 4.8 |
| joint_6 | conservative | — | 10 | 0.1 | — | 70 | 60 | 4.8 |
| joint_7 | conservative | — | 10 | 0.1 | — | 70 | 60 | 4.8 |


## Write arm `mjc:gainPrm` / `mjc:biasPrm`

| joint | Kp | Kd | attribute actions |
| --- | --- | --- | --- |
| joint_1 | 300 | 24 | {'mjc:gainType': 'set', 'mjc:biasType': 'set', 'mjc:gainPrm': 'set', 'mjc:biasPrm': 'set'} |
| joint_2 | 360 | 28.8 | {'mjc:gainType': 'set', 'mjc:biasType': 'set', 'mjc:gainPrm': 'set', 'mjc:biasPrm': 'set'} |
| joint_3 | 180 | 14.4 | {'mjc:gainType': 'set', 'mjc:biasType': 'set', 'mjc:gainPrm': 'set', 'mjc:biasPrm': 'set'} |
| joint_4 | 180 | 14.4 | {'mjc:gainType': 'set', 'mjc:biasType': 'set', 'mjc:gainPrm': 'set', 'mjc:biasPrm': 'set'} |
| joint_5 | 60 | 4.8 | {'mjc:gainType': 'set', 'mjc:biasType': 'set', 'mjc:gainPrm': 'set', 'mjc:biasPrm': 'set'} |
| joint_6 | 60 | 4.8 | {'mjc:gainType': 'set', 'mjc:biasType': 'set', 'mjc:gainPrm': 'set', 'mjc:biasPrm': 'set'} |
| joint_7 | 60 | 4.8 | {'mjc:gainType': 'set', 'mjc:biasType': 'set', 'mjc:gainPrm': 'set', 'mjc:biasPrm': 'set'} |


## Gripper joint limit repair

| joint | old lower | old upper | new lower | new upper | source |
| --- | --- | --- | --- | --- | --- |
| EG2_4C2_4C2_Joint1 | 0 | 46.9825 | 0 | 46.9825 | current USD |
| EG2_4C2_4C2_Joint2 | 0 | 46.9825 | 0 | 46.9825 | current USD |
| EG2_4C2_4C2_Joint3 | -46.9825 | 0 | -46.9825 | 0 | current USD |
| EG2_4C2_4C2_Joint4 | -46.9825 | 0 | -46.9825 | 0 | current USD |
| EG2_4C2_4C2_Joint5 | 0 | 46.9825 | 0 | 46.9825 | current USD |
| EG2_4C2_4C2_Joint6 | 0 | 46.9825 | 0 | 46.9825 | current USD |


## Gripper actuator Phase-A handling

| joint | mode | old force min | old force max | new force range | attribute actions |
| --- | --- | --- | --- | --- | --- |
| EG2_4C2_4C2_Joint1 | master weak hold | -1 | 1 | preserve legal range | {'mjc:gainType': 'set', 'mjc:biasType': 'set', 'mjc:gainPrm': 'set', 'mjc:biasPrm': 'set'} |
| EG2_4C2_4C2_Joint2 | follower disabled | -1e-09 | 1e-09 | -1e-09 .. 1e-09 | {'mjc:gainType': 'set', 'mjc:biasType': 'set', 'mjc:gainPrm': 'set', 'mjc:biasPrm': 'set', 'mjc:forceRange:min': 'set', 'mjc:forceRange:max': 'set'} |
| EG2_4C2_4C2_Joint3 | follower disabled | -1e-09 | 1e-09 | -1e-09 .. 1e-09 | {'mjc:gainType': 'set', 'mjc:biasType': 'set', 'mjc:gainPrm': 'set', 'mjc:biasPrm': 'set', 'mjc:forceRange:min': 'set', 'mjc:forceRange:max': 'set'} |
| EG2_4C2_4C2_Joint4 | follower disabled | -1e-09 | 1e-09 | -1e-09 .. 1e-09 | {'mjc:gainType': 'set', 'mjc:biasType': 'set', 'mjc:gainPrm': 'set', 'mjc:biasPrm': 'set', 'mjc:forceRange:min': 'set', 'mjc:forceRange:max': 'set'} |
| EG2_4C2_4C2_Joint5 | follower disabled | -1e-09 | 1e-09 | -1e-09 .. 1e-09 | {'mjc:gainType': 'set', 'mjc:biasType': 'set', 'mjc:gainPrm': 'set', 'mjc:biasPrm': 'set', 'mjc:forceRange:min': 'set', 'mjc:forceRange:max': 'set'} |
| EG2_4C2_4C2_Joint6 | follower disabled | -1e-09 | 1e-09 | -1e-09 .. 1e-09 | {'mjc:gainType': 'set', 'mjc:biasType': 'set', 'mjc:gainPrm': 'set', 'mjc:biasPrm': 'set', 'mjc:forceRange:min': 'set', 'mjc:forceRange:max': 'set'} |


Newton rejects equal actuator force ranges. Therefore follower gripper actuators use zero gain/bias plus a legal near-zero force range instead of exact `0 .. 0`; the Joint1 master actuator is also repaired to a legal force range if a previous patch left it at `0 .. 0`.

## Non-goals preserved

- Did not modify link hierarchy.
- Did not modify fixed joint topology, root_joint, or gripper_to_plug.
- Did not modify collision or visual meshes.
- Did not modify arm joint limits.
- Did not modify inertial values; inertia warnings should be handled separately if needed.
- If `Number of Newton contacts exceeded MJWarp limit` appears later, handle it separately: increase nconmax, simplify collision mesh, and check initial penetration.

## Save

- Backup created: `/home/gtk/rj45_newton_insertion/assets/scenes/2.usd.bak_20260709_103847`
- Root layer saved.

## Summary

- Fatal count: 0
- Warning count: 0
