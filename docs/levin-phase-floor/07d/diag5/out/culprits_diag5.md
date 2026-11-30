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

## `h-1e-8-3-37337|g1`: 07d's leaf k50 [0x1.67dd1ce098de2p+4, 0x1.79759816b4c87p+4]

depth 4, V/π 58.3, Levin, knots inside 103, value quarters; D = 3.268e-34 (residual/(1-r), trusted True); te = -2.902e-33, |te|/D = 8.88, eps_ref 6.3e-38: **understates**; share of the call's error 1.0012; δ1 3.096e-34, δ2 1.631e-35, r 0.0527. The other code returns 9 leaves over it (07c finer, depths [6, 7, 8, 9]).

| span | V/π | 07d route | 07d err | 07c route | 07c err | same value | truth eps |
|---|---|---|---|---|---|---|---|
| P | 58.26 | Levin | -3.195e-33 | Levin | -3.195e-33 | True | 7.7e-38 |
| L | 36.95 | Levin | -1.379e-33 | Levin | -1.379e-33 | True | 4.9e-38 |
| R | 21.31 | Levin | -1.507e-33 | Levin | -1.507e-33 | True | 2.8e-38 |
| LL | 21.00 | Levin | -4.510e-34 | Levin | -4.510e-34 | True | 2.1e-38 |
| LR | 15.95 | Levin | -7.969e-34 | Levin | -7.969e-34 | True | 2.7e-38 |
| RL | 12.11 | Levin | -1.652e-33 | Levin | -1.652e-33 | True | 1.0e-38 |
| RR | 9.20 | CC | -1.725e-36 | Levin | -1.012e-33 | False | 1.8e-38 |

- 07c: popped at 4 of 104: error 3.096e-34, trusted False, checked True; running Σe' 3.7985e-34 against request 1.4547e-33; check passes so far 2
- 07d: never popped; at the last pop (60) Σe' 9.7027e-34 against request 1.4547e-33

## `h-1e-7-0-12977|g3`: 07d's leaf k125 [0x1.28d3a3cb6f6e2p+4, 0x1.3744465540140p+4]

depth 4, V/π 57.6, Levin, knots inside 79, value quarters; D = 2.965e-32 (residual/(1-r), trusted True); te = -4.440e-31, |te|/D = 14.98, eps_ref 5.7e-36: **understates**; share of the call's error 1.0001; δ1 2.842e-32, δ2 1.174e-33, r 0.0413. The other code returns 17 leaves over it (07c finer, depths [6, 7, 9, 10]).

| span | V/π | 07d route | 07d err | 07c route | 07c err | same value | truth eps |
|---|---|---|---|---|---|---|---|
| P | 57.64 | Levin | -4.144e-31 | Levin | -4.144e-31 | True | 7.2e-36 |
| L | 35.21 | Levin | -3.393e-31 | Levin | -3.393e-31 | True | 3.5e-36 |
| R | 22.43 | Levin | -1.035e-31 | Levin | -1.035e-31 | True | 3.7e-36 |
| LL | 19.58 | Levin | -2.633e-31 | Levin | -2.633e-31 | True | 1.7e-36 |
| LR | 15.63 | Levin | 3.193e-32 | Levin | 3.193e-32 | True | 1.8e-36 |
| RL | 12.47 | Levin | -2.126e-31 | Levin | -2.126e-31 | True | 1.8e-36 |
| RR | 9.95 | CC | -9.839e-36 | Levin | 1.875e-31 | False | 1.9e-36 |

- 07c: popped at 16 of 252: error 2.842e-32, trusted False, checked True; running Σe' 2.0193e-31 against request 2.5720e-31; check passes so far 4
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

## `h-1e-8-3-13905|g2`: 07c's leaf k22 [0x1.12ac7cc4bf439p+4, 0x1.33690416d051ap+4]

depth 3, V/π 450.0, Levin, knots inside 178, value quarters; D = 3.678e-31 (residual/(1-r), trusted True); te = 3.645e-30, |te|/D = 9.91, eps_ref 9.4e-36: **understates**; share of the call's error 0.9999; δ1 3.236e-31, δ2 3.887e-32, r 0.1201. The other code returns 28 leaves over it (07d finer, depths [7, 8, 9, 10]).

| span | V/π | 07d route | 07d err | 07c route | 07c err | same value | truth eps |
|---|---|---|---|---|---|---|---|
| P | 449.98 | Levin | 3.360e-30 | Levin | 3.360e-30 | True | 6.1e-34 |
| L | 330.98 | Levin | -8.761e-33 | Levin | -8.761e-33 | True | 4.8e-34 |
| R | 118.99 | Levin | 3.692e-30 | Levin | 3.692e-30 | True | 1.3e-34 |
| LL | 206.91 | Levin | 1.430e-32 | Levin | 1.430e-32 | True | 2.9e-34 |
| LR | 124.07 | Levin | -2.394e-32 | Levin | -2.394e-32 | True | 1.9e-34 |
| RL | 74.39 | Levin | 2.843e-31 | Levin | 2.843e-31 | True | 8.0e-35 |
| RR | 44.60 | Levin | 3.370e-30 | Levin | 3.370e-30 | True | 5.2e-35 |

- 07c: never popped; at the last pop (42) Σe' 9.6282e-31 against request 1.0103e-30
- 07d: popped at 17 of 74: error 3.678e-31, trusted True, checked True; running Σe' 1.0143e-30 against request 1.0103e-30; check passes so far 2

