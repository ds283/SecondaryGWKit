# levin-phase-floor 07d diag5: the leaf that carries each call's error

truth of a span = Σ refs of the other code's leaves tiling it (exact); err = solve value − truth. Spans: P the leaf, L/R its halves, LL..RR its quarters.

## `h-1e-8-0-33853|g4`: 07d's leaf k0 [0x1.34160a3e0d67fp+4, 0x1.4d544546ff696p+4]

depth 1, V/π 343.6, Levin, knots inside 137, value quarters; D = 2.374e-33 (residual/(1-r), trusted True); te = -2.641e-32, |te|/D = 11.13, eps_ref 9.7e-36: **understates**; share of the call's error 1.0002; δ1 2.303e-33, δ2 6.927e-35, r 0.0301. The other code returns 22 leaves over it (07c finer, depths [4, 5, 6]).

| span | V/π | 07d route | 07d err | 07c route | 07c err | same value | truth eps |
|---|---|---|---|---|---|---|---|
| P | 343.61 | Levin | -2.404e-32 | Levin | -2.404e-32 | True | 1.4e-35 |
| L | 236.26 | Levin | -1.375e-33 | Levin | -1.375e-33 | True | 1.0e-35 |
| R | 107.35 | Levin | -2.497e-32 | Levin | -2.497e-32 | True | 4.2e-36 |
| LL | 141.13 | Levin | 2.052e-34 | Levin | 2.052e-34 | True | 5.6e-36 |
| LR | 95.13 | Levin | -5.985e-34 | Levin | -5.985e-34 | True | 4.5e-36 |
| RL | 64.12 | Levin | -7.229e-33 | Levin | -7.229e-33 | True | 2.4e-36 |
| RR | 43.22 | Levin | -1.879e-32 | Levin | -1.879e-32 | True | 1.8e-36 |

- 07c: popped at 12 of 40: error 2.303e-33, trusted None, checked False; running Σe' 8.8258e-33 against request 7.2006e-33; check passes so far 0
- 07d: never popped; at the last pop (14) Σe' 6.2629e-33 against request 7.2006e-33

## `h-1e-8-0-12591|g5`: 07d's leaf k45 [0x1.2e0171c6b800ep+4, 0x1.41137e97ccb04p+4]

depth 2, V/π 124.1, Levin, knots inside 103, value quarters; D = 4.009e-32 (residual/(1-r), trusted True); te = 2.647e-31, |te|/D = 6.60, eps_ref 1.1e-35: **understates**; share of the call's error 0.9673; δ1 3.511e-32, δ2 4.359e-33, r 0.1241. The other code returns 10 leaves over it (07c finer, depths [5, 6]).

| span | V/π | 07d route | 07d err | 07c route | 07c err | same value | truth eps |
|---|---|---|---|---|---|---|---|
| P | 124.13 | Levin | 2.340e-31 | Levin | 2.340e-31 | True | 1.4e-35 |
| L | 80.03 | Levin | -2.565e-32 | Levin | -2.565e-32 | True | 9.0e-36 |
| R | 44.10 | Levin | 2.947e-31 | Levin | 2.947e-31 | True | 5.1e-36 |
| LL | 45.93 | Levin | 8.305e-33 | Levin | 8.305e-33 | True | 6.0e-36 |
| LR | 34.10 | Levin | -4.035e-32 | Levin | -4.035e-32 | True | 3.0e-36 |
| RL | 25.31 | Levin | 3.509e-31 | Levin | 3.509e-31 | True | 3.2e-36 |
| RR | 18.79 | Levin | -5.414e-32 | Levin | -5.414e-32 | True | 1.9e-36 |

- 07c: popped at 9 of 184: error 4.009e-32, trusted True, checked True; running Σe' 1.1514e-31 against request 1.0649e-31; check passes so far 1
- 07d: never popped; at the last pop (65) Σe' 9.5274e-32 against request 1.0649e-31

## `h-1e-8-3-37337|g1`: 07d's leaf k6 [0x1.d9637ccbaaec2p+3, 0x1.fc947337e2c0bp+3]

depth 4, V/π 128321.9, Levin, knots inside 96, value quarters; D = 2.932e-39 (floor, trusted True); te = -3.975e-26, |te|/D = 13557465172192.33, eps_ref 2.6e-25: **undecided**; share of the call's error 13713341.0544; δ1 2.819e-40, δ2 1.959e-40, r 0.6948. The other code returns 1 leaves over it (same, depths [4]).

| span | V/π | 07d route | 07d err | 07c route | 07c err | same value | truth eps |
|---|---|---|---|---|---|---|---|
| P | 128321.93 | Levin | -3.975e-26 | Levin | -3.975e-26 | True | 2.6e-25 |
| L | 81356.55 | Levin | not tiled | Levin | not tiled | True | - |
| R | 46965.38 | Levin | not tiled | Levin | not tiled | True | - |
| LL | 46229.72 | Levin | not tiled | Levin | not tiled | True | - |
| LR | 35126.84 | Levin | not tiled | Levin | not tiled | True | - |
| RL | 26688.75 | Levin | not tiled | Levin | not tiled | True | - |
| RR | 20276.63 | Levin | not tiled | Levin | not tiled | True | - |

- 07c: never popped; at the last pop (103) Σe' 1.1702e-33 against request 1.4547e-33
- 07d: never popped; at the last pop (60) Σe' 9.7027e-34 against request 1.4547e-33

## `h-1e-7-0-12977|g3`: 07d's leaf k4 [0x1.4dbbd9e633330p+3, 0x1.877e640d75ca6p+3]

depth 3, V/π 288827.6, Levin, knots inside 157, value quarters; D = 9.284e-37 (floor, trusted True); te = -1.870e-24, |te|/D = 2014148345021.36, eps_ref 4.2e-23: **undecided**; share of the call's error 4212016.8005; δ1 4.173e-38, δ2 2.066e-38, r 0.4951. The other code returns 1 leaves over it (same, depths [3]).

| span | V/π | 07d route | 07d err | 07c route | 07c err | same value | truth eps |
|---|---|---|---|---|---|---|---|
| P | 288827.63 | Levin | -1.870e-24 | Levin | -1.870e-24 | True | 4.2e-23 |
| L | 207704.52 | Levin | not tiled | Levin | not tiled | True | - |
| R | 81123.12 | Levin | not tiled | Levin | not tiled | True | - |
| LL | 128133.40 | Levin | not tiled | Levin | not tiled | True | - |
| LR | 79571.11 | Levin | not tiled | Levin | not tiled | True | - |
| RL | 49790.16 | Levin | not tiled | Levin | not tiled | True | - |
| RR | 31332.96 | Levin | not tiled | Levin | not tiled | True | - |

- 07c: never popped; at the last pop (251) Σe' 2.0005e-31 against request 2.5720e-31
- 07d: never popped; at the last pop (186) Σe' 1.8908e-31 against request 2.5720e-31

## `h-1e-8-0-33699|g4`: 07d's leaf k4 [0x1.5dba5cade640ep+4, 0x1.6cd644383466ep+4]

depth 2, V/π 112.6, Levin, knots inside 82, value quarters; D = 3.059e-34 (residual/(1-r), trusted True); te = 7.886e-34, |te|/D = 2.58, eps_ref 3.5e-38: **understates**; share of the call's error 1.0037; δ1 2.434e-34, δ2 4.974e-35, r 0.2043. The other code returns 5 leaves over it (07c finer, depths [3, 5]).

| span | V/π | 07d route | 07d err | 07c route | 07c err | same value | truth eps |
|---|---|---|---|---|---|---|---|
| P | 112.57 | Levin | 4.954e-34 | Levin | 4.954e-34 | True | 3.9e-38 |
| L | 69.33 | Levin | 6.918e-35 | Levin | 6.918e-35 | True | 2.3e-38 |
| R | 43.24 | Levin | 6.696e-34 | Levin | 6.696e-34 | True | 1.7e-38 |
| LL | 38.74 | Levin | not tiled | Levin | not tiled | True | - |
| LR | 30.59 | Levin | not tiled | Levin | not tiled | True | - |
| RL | 24.16 | Levin | 3.014e-34 | Levin | 3.014e-34 | True | 9.3e-39 |
| RR | 19.08 | Levin | 5.106e-34 | Levin | 5.106e-34 | True | 7.2e-39 |

- 07c: popped at 6 of 23: error 2.434e-34, trusted None, checked False; running Σe' 5.9043e-34 against request 5.7504e-34; check passes so far 1
- 07d: never popped; at the last pop (13) Σe' 4.6557e-34 against request 5.7504e-34

## `h-1e-8-3-13905|g2`: 07c's leaf k5 [0x1.60edcd9d1832cp+3, 0x1.81aa54ef2940dp+3]

depth 4, V/π 150511.5, Levin, knots inside 89, value own; D = 2.374e-36 (floor, trusted None); te = 2.054e-23, |te|/D = 8653089872789.16, eps_ref 2.5e-22: **undecided**; share of the call's error 5636426.3586; δ1 2.602e-38, δ2 3.778e-38, r 1.4517. The other code returns 1 leaves over it (same, depths [4]).

| span | V/π | 07d route | 07d err | 07c route | 07c err | same value | truth eps |
|---|---|---|---|---|---|---|---|
| P | 150511.46 | Levin | 2.054e-23 | Levin | 2.054e-23 | True | 2.5e-22 |
| L | 93792.41 | Levin | not tiled | Levin | not tiled | True | - |
| R | 56719.04 | Levin | not tiled | Levin | not tiled | True | - |
| LL | 52738.44 | Levin | not tiled | Levin | not tiled | True | - |
| LR | 41053.97 | Levin | not tiled | Levin | not tiled | True | - |
| RL | 31921.34 | Levin | not tiled | Levin | not tiled | True | - |
| RR | 24797.71 | Levin | not tiled | Levin | not tiled | True | - |

- 07c: popped at 39 of 43: error 2.374e-36, trusted False, checked True; running Σe' 9.6282e-31 against request 1.0103e-30; check passes so far 24
- 07d: popped at 38 of 74: error 2.374e-36, trusted False, checked True; running Σe' 1.0913e-30 against request 1.0103e-30; check passes so far 6

