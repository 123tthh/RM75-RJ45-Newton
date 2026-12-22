# Isaac Sim 6.0.1 Newton camera scene

`rj45_training_scene_newton.usd` is a flattened, single-environment snapshot of
the current `Isaac-Rj45-Newton-Insert-Direct-v0` training scene. It contains the
table, support block, socket, RM75 articulation, rigid gripper, RJ45 plug,
collisions, seven revolute joints, and seven Newton/MuJoCo actuators.

The production scene and robot assets are not modified. The snapshot bakes the
training reset pose (`PRE_INSERT_POSE_RAD`) so the robot opens in the current
bent pre-insert configuration.

Open it with the Newton application:

```bash
/home/gtk/isaacsim-6.0.1/isaac-sim.newton.sh \
  /home/gtk/rj45_newton_insertion/exports/isaac_sim_camera_scene/rj45_training_scene_newton.usd
```

In the Stage search field, search for `CameraMount`. It is an identity Xform
directly under the physical `link_7` body, so a Camera prim parented below it
will follow the wrist. Adjust the child camera's local translation and rotation
without changing the training robot asset.

`rj45_training_scene_newton.json` records the exact mount prim path, reset joint
angles, baked body poses, validation counts, and launch command.

Regenerate the snapshot after scene/reset changes with:

```bash
source /home/gtk/tianji_netwon_ws/scripts/enter_isaaclab_newton_runtime.sh
export PYTHONPATH=/home/gtk/rj45_newton_insertion/source:${PYTHONPATH}
/home/gtk/miniconda3/envs/newton312/bin/python \
  scripts/asset/42_export_newton_camera_scene.py --device cuda:0 --headless
```
