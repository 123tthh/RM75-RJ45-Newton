# Asset sources

All runtime assets consumed by the project are stored below the repository's
`assets/` directory. External repositories are provenance/import sources only.

## RM75-6F + EG2-4C2 + RJ45 plug

- Selected URDF: `assets/RM75_FIXED_GRIPPER/EG2_4C2_rigid_RM75_6F_EG2_4C2_rj45_plug_rj45_plug.urdf`
- Selected meshes: `assets/RM75_FIXED_GRIPPER/meshes/`
- Generated entry asset: `assets/RM75_FIXED_GRIPPER/RM75_fixed_gripper.usd`
- Active imported payload: `assets/RM75_FIXED_GRIPPER/EG2_4C2_rigid_RM75_6F_EG2_4C2_rj45_plug_rj45_plug_3/`
- Arm joints: `joint_1` through `joint_7`
- Gripper: fixed EG2-4C2 rigid assembly
- Arm-to-gripper joint: `Arm_to_gripper` (fixed)
- Gripper-to-plug joint: `gripper_to_plug` (fixed)
- End-effector body: `rj45_plug`

The selected URDF and every referenced mesh are repository-local; importing
does not require the external `rm_models` repository.

## Socket

- CAD source: `assets/socket/socket.STEP`
- Mesh source: `assets/socket/rj51_socket.STL`
- URDF import source: `assets/socket/rj51_socket_urdf/`
- Active generated asset: `assets/socket/rj51_socket_usda/rj51_socket/rj51_socket.usda`

## Historical inputs

Superseded robot, gripper, plug and socket inputs are retained below
`assets/archive/legacy_assets/`. Import iterations and collision experiments
are below `assets/archive/rm75_import_history/`. Runtime code must not reference
either archive tree; see `assets/README.md` for the complete active chain.
