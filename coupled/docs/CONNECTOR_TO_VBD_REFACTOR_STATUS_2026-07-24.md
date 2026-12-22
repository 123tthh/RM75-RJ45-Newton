# Connector-to-VBD refactor status — 2026-07-24

Source contract:
`/home/gtk/Downloads/CODEX_RM75_RJ45_CONNECTOR_TO_VBD_REFACTOR.md`

## Implemented

- Plug is an independent VBD body.
- Latch is an independent VBD body with a plug-local `-X` revolute joint.
- Latch limits are `[-0.2, 0.3]` rad; spring target/stiffness/damping are
  `0.12 rad`, `0.15 N·m/rad`, and `0.03 N·m·s/rad`.
- The only permitted cross-entry joint is
  `rj45_plug_root_fixed` from the MJWarp gripper mount proxy to the VBD plug.
- `rj45_cable_root_fixed` is now an intra-VBD plug-to-rod joint.
- Plug, latch, rigid strain relief, and flexible rod are selected by the
  `connector` VBD entry; static socket shapes remain visible to that entry.
- Connector friction/gap are `0.3` and `0.8 mm`.
- Plug-root feedback limits are `60 N` and `6 N·m`.
- Actor observation remains 40-D. Critic observation is now 66-D with one
  privileged latch-angle value.
- Wrist wrench is sourced from plug-root proxy feedback and rotated into the
  gripper/wrist frame.
- The smoke tool reconstructs unrelaxed VBD harvest from fixed-relaxation
  buffers and reports G-COUP direction and magnitude metrics.

## Verification

- Ruff: passed.
- CPU contract/unit suite: `27 passed`.
- Stable configuration: `proxy_relaxation=0.001`, `num_substeps=6`.
- One-environment 20-step GPU smoke: passed; 40-D actor, 66-D critic, no
  non-finite termination.
- 450-step topology/latch smoke at the stable configuration: no NaN;
  latch reached `0.119 rad`.

## G-COUP result: blocked

The load-bearing two-way coupling gate did not pass:

| Configuration | Result |
|---|---|
| relaxation `0.001`, 6 substeps | Stable, but raw VBD force reached `72.7 N` while wrist feedback reached only `0.24 N`; force ratio `0.003–0.014`; minimum cosine `0.889`. |
| relaxation `0.01`, 6 substeps | Ratio remained `0.004–0.126`; arm velocity spiked to `67.6 rad/s`; two over-torque terminations. |
| relaxation `0.05`, 6 substeps | Plug drifted about `16 cm` laterally in 30 steps; minimum cosine became negative. |
| relaxation `0.05`, 12 substeps | Ratio occasionally reached `0.915`, but minimum cosine remained negative and two over-torque terminations occurred. |

The working tree was restored to the stable `0.001 / 6-substep` configuration.
The installed `SolverCoupledProxy` exposes only `lagged` and `staggered`
transfer modes; there is no stronger iterative/simultaneous proxy mode to
select in this version. `lagged` adds delay and is not a stronger alternative
to the already-tested `staggered` path.
Per the contract, PPO must not be run until a stronger/stable bidirectional
coupling mode passes:

- `cos(F_vbd, F_ft) > 0.9`;
- `|F_ft| / |F_vbd|` in `[0.7, 1.3]`;
- stable deep insertion and withdrawal unloading.
