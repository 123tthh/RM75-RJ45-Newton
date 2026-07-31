# Asset Layout

This directory has one active scene and one active robot chain. Do not select an
asset by filename similarity; use the paths below.

## Active runtime assets

- Scene: `scenes/5.usd`
- Scene robot wrapper: `scenes/RM75_fixed_gripper.usd`
- Robot wrapper: `RM75_FIXED_GRIPPER/RM75_fixed_gripper.usd`
- Robot payload: `RM75_FIXED_GRIPPER/EG2_4C2_rigid_RM75_6F_EG2_4C2_rj45_plug_rj45_plug_3/`
- Socket: `socket/rj51_socket_usda/rj51_socket/rj51_socket.usda`
- Table layer: `scenes/EastRural_Table_local.usda`

The `_3` suffix is produced by the Isaac Sim importer. It is the only imported
robot payload left in the runtime directory and includes the fixed gripper and
plug. Renaming it would require rewriting authored USD references.

## Source assets

- Fixed-plug robot source: `RM75_FIXED_GRIPPER/EG2_4C2_rigid_RM75_6F_EG2_4C2_rj45_plug_rj45_plug.urdf`
- Robot and plug source meshes: `RM75_FIXED_GRIPPER/meshes/`
- Socket source mesh: `socket/rj51_socket.STL`
- Socket CAD source: `socket/socket.STEP`
- Socket URDF import source: `socket/rj51_socket_urdf/`

Source assets are retained for reproducible import and collision rebuilding but
are not loaded directly by the environment.

The robot payload is currently restored to its imported visual/articulation
composition. Experimental plug collision layers are archived and must not be
attached to the payload until the complete robot has passed GUI visual checks.

## Archived assets

All superseded imports, debug converter output and old scene packages are under
`archive/`. Nothing below that directory may be referenced by runtime code.
