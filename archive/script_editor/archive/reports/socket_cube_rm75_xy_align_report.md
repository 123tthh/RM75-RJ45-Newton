# Socket/Cube XY alignment to RM75 report

## Config

- Stage root layer: `file:/home/gtk/rj45_newton_insertion/assets/scenes/2.usd`
- APPLY: `True`
- SAVE_STAGE: `True`
- RM75_PATH: `/World/RM75`
- SOCKET_PATH: `/World/socket`
- CUBE_PATH: `/World/Cube`
- ALIGN_X_TO_RM75: `True`
- Y_OFFSET_FROM_RM75_M: `-0.3`
- PRESERVE_Z: `True`

## Before

- RM75 xyz: `(0.0, 0.0, 0.7625439740898988)`
- socket xyz: `(0.023552864661862682, 0.504761523397394, 0.782881107211679)`
- Cube xyz: `(0.02, 0.5, 0.765)`
- socket Δx from RM75: `0.0235528647` m
- socket Δy from RM75: `0.504761523` m
- Cube Δx from RM75: `0.02` m
- Cube Δy from RM75: `0.5` m
- socket/Cube XY distance: `0.00594095551` m

### socket world matrix

```text
[
  [ 1,  0,  0,  0]
  [ 0, -3.422854178e-08, -1,  0]
  [ 0,  1, -3.422854178e-08,  0]
  [ 0.02355286466,  0.5047615234,  0.7828811072,  1]
]
```

### Cube world matrix

```text
[
  [ 0.05,  0,  0,  0]
  [ 0,  0.05,  0,  0]
  [ 0,  0,  0.01,  0]
  [ 0.02,  0.5,  0.765,  1]
]
```

## Action

- Target X: `0.0`
- Target Y: `-0.3`
- /World/Cube forced active: `True`
- Backup: `/home/gtk/rj45_newton_insertion/assets/scenes/2.usd.bak_20260709_161948`

## After

- RM75 xyz: `(0.0, 0.0, 0.7625439740898988)`
- socket xyz: `(0.0, -0.3, 0.782881107211679)`
- Cube xyz: `(0.0, -0.3, 0.765)`
- socket Δx from RM75: `0` m
- socket Δy from RM75: `-0.3` m
- Cube Δx from RM75: `0` m
- Cube Δy from RM75: `-0.3` m
- socket/Cube XY distance: `0` m

### socket world matrix

```text
[
  [ 1,  0,  0,  0]
  [ 0, -3.422854178e-08, -1,  0]
  [ 0,  1, -3.422854178e-08,  0]
  [ 0, -0.3,  0.7828811072,  1]
]
```

### Cube world matrix

```text
[
  [ 0.05,  0,  0,  0]
  [ 0,  0.05,  0,  0]
  [ 0,  0,  0.01,  0]
  [ 0, -0.3,  0.765,  1]
]
```

## Verification

- socket target reached: `True`
- Cube target reached: `True`
- Cube active: `True`
- Result: `PASS`

- Stage saved.
