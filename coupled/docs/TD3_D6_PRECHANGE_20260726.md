# TD.3 D6 compliant-mount pre-change baseline

Recorded: 2026-07-26 (Asia/Shanghai)

This repository already had unrelated tracked, modified, deleted, and
untracked files.  This record is deliberately a file-level baseline rather
than a Git commit, so a later rollback can reverse only the TD.3 change.

## Repository baseline

- Git `HEAD`: `bc570f1dfdb0a864759ed4ad3b45b75bca8ccc4b`
- Target change: replace only `mount_body -> plug_body`
  `rj45_plug_root_fixed` from a fixed joint to a compliant D6 joint.
- Existing TD.1, TD.2, and TD.4 topology is preserved: independent plug and
  latch VBD bodies, plug-latch revolute joint, and cable root parented to the
  plug body.

## Pre-change file hashes

| File | SHA-256 |
| --- | --- |
| `source/rm75_rj45_coupled/physics/rod_scene_hook.py` | `78a4944a83aa894a15567159a42f7e748327d13d504a44933dd42814c18cc77c` |
| `source/rm75_rj45_coupled/physics/coupled_cfg.py` | `3183ca5726d4a1359b1598eba35fbe04e64f2bef38005f61930d7ef93581e077` |
| `source/rm75_rj45_coupled/tasks/rj45_insert/env_cfg.py` | `ae8ea0da4c16375db97f6cec95b3bafe5db9dcd19f5e2b0bd2b52c5d1243a118` |
| `scripts/08_smoke_rl_env.py` | `738426c518d82dbf3f3a9afd8cdb1f6dd936ed38f3f1d75f8025f0a06efc3eee` |
| `tests/test_task_contracts.py` | `1a172fac9fa2f6c268ccc66842a8bab465fa3e41bf6f202998733f6a52c7ac1c` |

## Exact pre-change root joint

```python
plug_root_joint = builder.add_joint_fixed(
    parent=mount_body,
    child=plug_body,
    parent_xform=wp.transform(*body_to_plug),
    child_xform=wp.transform_identity(),
    label="rj45_plug_root_fixed",
    collision_filter_parent=True,
)
```

## Verified installed API

Checked in the project Isaac Lab environment before the TD.3 edit:

```text
ModelBuilder.add_joint_d6(parent, child, *, linear_axes, angular_axes,
label, parent_xform, child_xform, collision_filter_parent, enabled,
custom_attributes, **kwargs)

ModelBuilder.JointDofConfig(*, axis, limit_lower, limit_upper, limit_ke,
limit_kd, target_pos, target_vel, target_ke, target_kd, damping, ...)
```

The implementation must therefore use `JointDofConfig`, `target_ke`,
`target_kd`, and the documented D6 `linear_axes`/`angular_axes` arguments.

## Rollback procedure

Restore the exact fixed-joint block above, then remove only TD.3's D6
self-check from `coupled_cfg.py`; retain all unrelated workspace changes.
