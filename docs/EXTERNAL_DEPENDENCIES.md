# External dependencies

This repository intentionally does not vendor the sibling `external/` tree from
the workspace. It contains independent upstream repositories and their runtime
environments, which should be installed or cloned separately.

| Workspace-relative path | Role | Version/control policy |
| --- | --- | --- |
| `../external/IsaacLab` | Isaac Lab task framework and the `env_isaaclab` runtime used by this project | External dependency; not committed here |
| `../external/newton` | Newton physics source and tooling | External dependency; not committed here |

For the original workspace layout, the project root is
`/home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl` and the dependencies are
under `/home/gtk/newton_rm75_ws/external/`. Clone or otherwise provision these
dependencies before running the scripts in this repository.
