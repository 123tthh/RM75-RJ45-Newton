# Force socket frame alignment report

## Config

- Stage root layer: `file:/home/gtk/rj45_newton_insertion/assets/scenes/2.usd`
- Parent frame: `/World/socket`
- Child mesh/frame: `/World/socket/Socket`
- APPLY: `True`
- SAVE_STAGE: `True`
- ALIGN_DIRECTION: `parent_to_child`

## Meaning of ALIGN_DIRECTION

- `parent_to_child`: keep visible socket mesh in place; move `/World/socket` frame onto `/World/socket/Socket`.
- `child_to_parent`: keep `/World/socket` fixed; move `/World/socket/Socket` mesh/frame onto it.

## Before

- Parent world xyz: `(0.023552864661862682, 0.504761523397394, 0.782881107211679)`
- Child world xyz: `(0.023552864661862682, 0.504761523397394, 0.782881107211679)`
- Position error parent-child: `0` m

### Axis difference

| Axis | dot | angle deg |
| --- | ---: | ---: |
| X | 1.000000000000 | 0.000000000 |
| Y | 1.000000000000 | 0.000000000 |
| Z | 1.000000000000 | 0.000000000 |

### Parent world matrix

```text
[
  [ 1,  0,  0,  0]
  [ 0, -3.422854178e-08, -1,  0]
  [ 0,  1, -3.422854178e-08,  0]
  [ 0.02355286466,  0.5047615234,  0.7828811072,  1]
]
```

### Child world matrix

```text
[
  [ 1,  0,  0,  0]
  [ 0, -3.422854178e-08, -1,  0]
  [ 0,  1, -3.422854178e-08,  0]
  [ 0.02355286466,  0.5047615234,  0.7828811072,  1]
]
```

### Parent local matrix

```text
[
  [ 1,  0,  0,  0]
  [ 0, -3.422854178e-08, -1,  0]
  [ 0,  1, -3.422854178e-08,  0]
  [ 0.02355286466,  0.5047615234,  0.7828811072,  1]
]
```

### Child local matrix

```text
[
  [ 1,  0,  0,  0]
  [ 0,  1,  0,  0]
  [ 0,  0,  1,  0]
  [ 0,  0,  0,  1]
]
```

## Action

- Moved parent /World/socket frame onto current child mesh frame; child local set to identity.
- Backup: `/home/gtk/rj45_newton_insertion/assets/scenes/2.usd.bak_20260709_160716`

## After

- Parent world xyz: `(0.023552864661862682, 0.504761523397394, 0.782881107211679)`
- Child world xyz: `(0.023552864661862682, 0.504761523397394, 0.782881107211679)`
- Position error parent-child: `0` m

### Axis difference

| Axis | dot | angle deg |
| --- | ---: | ---: |
| X | 1.000000000000 | 0.000000000 |
| Y | 1.000000000000 | 0.000000000 |
| Z | 1.000000000000 | 0.000000000 |

### Parent world matrix

```text
[
  [ 1,  0,  0,  0]
  [ 0, -3.422854178e-08, -1,  0]
  [ 0,  1, -3.422854178e-08,  0]
  [ 0.02355286466,  0.5047615234,  0.7828811072,  1]
]
```

### Child world matrix

```text
[
  [ 1,  0,  0,  0]
  [ 0, -3.422854178e-08, -1,  0]
  [ 0,  1, -3.422854178e-08,  0]
  [ 0.02355286466,  0.5047615234,  0.7828811072,  1]
]
```

### Parent local matrix

```text
[
  [ 1,  0,  0,  0]
  [ 0, -3.422854178e-08, -1,  0]
  [ 0,  1, -3.422854178e-08,  0]
  [ 0.02355286466,  0.5047615234,  0.7828811072,  1]
]
```

### Child local matrix

```text
[
  [ 1,  0,  0,  0]
  [ 0,  1,  0,  0]
  [ 0,  0,  1,  0]
  [ 0,  0,  0,  1]
]
```

## Verification

- Position tolerance: `1e-09` m
- Angle tolerance: `1e-06` deg
- Final position error: `0` m
- Final max axis angle error: `0` deg
- Result: `PASS`

- Stage saved.
