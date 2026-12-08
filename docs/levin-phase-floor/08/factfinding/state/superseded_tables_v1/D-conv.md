# D-conv (prompt 08 §10.3): unconverged calls and rows
Rules: `state/rules_d.md` §3. Population: every census call with `converged` False and every row with `total_converged` False, both rtols (Part C's census `levin-phase-floor-08-census-20261202T184219`).
## Calls by class

| rtol | 1 infinite | 2a within, untrusted at cap | 2b within, other | 3a node-limited | 3b at the cap | 3c stopped leaf | 3d floor-limited | 3e other | all |
|---|---|---|---|---|---|---|---|---|---|
| 1e-7 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 |
| 1e-8 | 0 | 0 | 0 | 8 | 1 | 1 | 9 | 0 | 19 |


## Each unconverged call

| call | class | band | group | abserr/request | e′ sum/request | max depth | leaves | floor-limited | unchecked | untrusted | at cap | stopped | max stopped share | NaN-resolution leaves | flags | honesty \|v−ref\|/abserr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `h-1e-7-0-14051\|group\|6` | 3d | mid | G-q-r | 1.91367 | 1.88740 | 15 | 592 | 592 | 0 | 0 | 0 | 0 | 0.000 | 1 | phase_limited | – |
| `h-1e-8-0-33925\|group\|0` | 3d | seam | G | 1.66066 | 1.66060 | 9 | 167 | 167 | 0 | 0 | 0 | 0 | 0.000 | 0 | phase_limited | – |
| `h-1e-8-0-34019\|group\|1` | 3a | seam | G+q+r | 1.00003 | 0.99996 | 11 | 113 | 37 | 0 | 0 | 0 | 0 | 0.000 | 0 | node-limited, phase_limited | – |
| `h-1e-8-1-11248\|group\|4` | 3c | seam | G+q-r | 5.47435 | 5.46932 | 16 | 598 | 598 | 0 | 0 | 0 | 16 | 0.897 | 0 | stopped leaf, phase_limited | – |
| `h-1e-8-0-12591\|group\|4` | 3d | seam | G+q-r | 2.35317 | 2.33582 | 15 | 535 | 535 | 0 | 0 | 0 | 0 | 0.000 | 0 | phase_limited | – |
| `h-1e-8-0-33995\|group\|5` | 3d | seam | G-q+r | 4.01754 | 3.97922 | 18 | 614 | 614 | 0 | 0 | 0 | 0 | 0.000 | 0 | phase_limited | – |
| `h-1e-8-0-12660\|group\|0` | 3d | seam | G | 1.53998 | 1.53996 | 12 | 166 | 166 | 0 | 0 | 0 | 0 | 0.000 | 0 | phase_limited | – |
| `h-1e-8-0-12783\|group\|4` | 3b | seam | G+q-r | 2.57227 | 2.56313 | 20 | 1146 | 1132 | 14 | 0 | 14 | 0 | 0.000 | 0 | leaf at the cap, phase_limited, unchecked leaf | – |
| `h-1e-8-1-35228\|group\|4` | 3a | seam | G+q-r | 1.00010 | 0.99954 | 13 | 46 | 11 | 0 | 0 | 0 | 0 | 0.000 | 0 | node-limited, phase_limited | – |
| `h-1e-8-0-12858\|group\|0` | 3d | mid | G | 1.49713 | 1.49709 | 9 | 162 | 162 | 0 | 0 | 0 | 0 | 0.000 | 0 | phase_limited | – |
| `h-1e-8-0-14051\|group\|6` | 3d | mid | G-q-r | 1.91323 | 1.88696 | 15 | 591 | 591 | 0 | 0 | 0 | 0 | 0.000 | 1 | phase_limited | – |
| `h-1e-8-0-1989\|group\|4` | 3a | mid | G+q-r | 1.01389 | 0.99286 | 15 | 241 | 138 | 0 | 0 | 0 | 9 | 0.001 | 0 | node-limited, stopped leaf, phase_limited | – |
| `h-1e-8-0-14312\|group\|5` | 3d | low | G-q+r | 1.25204 | 1.25077 | 16 | 691 | 691 | 0 | 0 | 0 | 0 | 0.000 | 7 | phase_limited | – |
| `h-1e-8-0-38941\|group\|4` | 3a | low | G-q-r | 1.00327 | 0.99889 | 14 | 128 | 52 | 0 | 0 | 0 | 7 | 0.000 | 0 | node-limited, stopped leaf, phase_limited | – |
| `h-1e-8-0-2281\|group\|2` | 3a | low | G+q-r | 1.00022 | 0.99982 | 9 | 57 | 8 | 0 | 0 | 0 | 0 | 0.000 | 0 | node-limited, phase_limited | – |
| `h-1e-8-0-2281\|group\|3` | 3a | low | G-q+r | 1.00022 | 0.99982 | 9 | 57 | 8 | 0 | 0 | 0 | 0 | 0.000 | 0 | node-limited, phase_limited | – |
| `h-1e-8-3-34155\|group\|4` | 3a | seam | G-q-r | 1.00473 | 0.99775 | 12 | 177 | 88 | 0 | 0 | 0 | 8 | 0.000 | 0 | node-limited, stopped leaf, phase_limited | – |
| `h-1e-8-3-13490\|group\|2` | 3d | mid | G+q-r | 1.87406 | 1.86854 | 16 | 621 | 621 | 0 | 0 | 0 | 0 | 0.000 | 0 | phase_limited | 0.0035 (x4b:ref-R4-3-13490-g2); 0.0035 (x4c:R:c-1e-8-3-13490-2) |
| `h-1e-8-3-13490\|group\|3` | 3d | mid | G-q+r | 1.87406 | 1.86854 | 16 | 621 | 621 | 0 | 0 | 0 | 0 | 0.000 | 0 | phase_limited | – |
| `h-1e-8-3-38797\|group\|4` | 3a | low | G-q-r | 1.00084 | 0.99982 | 14 | 137 | 27 | 0 | 0 | 0 | 0 | 0.000 | 0 | node-limited, phase_limited | – |

The NaN declared-resolution leaves (`[08-knot-redeclared-leaves-outside-x9]`) located in this population: `h-1e-7-0-14051|group|6` leaf 9 (class 3d); `h-1e-8-0-14051|group|6` leaf 8 (class 3d); `h-1e-8-0-14312|group|5` leaf 1, 2, 3, 5, 6, 8, 136 (class 3d).


## Rows with `total_converged` False

| row | band | cls | total_abserr/(rtol·\|total\|) | C | unconverged calls | their classes | rows class (below) |
|---|---|---|---|---|---|---|---|
| `h-1e-7-0-14051` | mid | G-r | 1.697 | 1.347 | `group\|6` | 3d | R4 |
| `h-1e-8-0-33925` | seam | G+r | 1.734 | 1.252 | `group\|0` | 3d | R4 |
| `h-1e-8-0-34019` | seam | Gqr | 1.149 | 1.117 | `group\|1` | 3a | R4 |
| `h-1e-8-1-11248` | seam | G+r | 1.247 | 0.9205 | `group\|4` | 3c | R4 |
| `h-1e-8-0-12591` | seam | G+r | 2.231 | 1.529 | `group\|4` | 3d | R4 |
| `h-1e-8-0-33995` | seam | G+r | 8.22 | 4.888 | `group\|5` | 3d | R4 |
| `h-1e-8-0-12660` | seam | G+r | 1.719 | 1.238 | `group\|0` | 3d | R4 |
| `h-1e-8-0-12783` | seam | G+r | 2.22 | 1.533 | `group\|4` | 3b | R4 |
| `h-1e-8-1-35228` | seam | G+r | 2.002 | 1.009 | `group\|4` | 3a | R4 |
| `h-1e-8-0-12858` | mid | Gqr | 1.716 | 1.237 | `group\|0` | 3d | R4 |
| `h-1e-8-0-14051` | mid | G-r | 1.863 | 1.347 | `group\|6` | 3d | R4 |
| `h-1e-8-0-1989` | mid | G-r | 2.431 | 1.557 | `group\|4` | 3a | R4 |
| `h-1e-8-0-14312` | low | Gqr | 7.118 | 4.382 | `group\|5` | 3d | R4 |
| `h-1e-8-0-38941` | low | Gqr | 1.092 | 1.149 | `group\|4` | 3a | R4 |
| `h-1e-8-0-2281` | low | G | 1.188 | 1.15 | `group\|2`, `group\|3` | 3a, 3a | R4 |
| `h-1e-8-3-34155` | seam | Gqr | 0.8731 | 1.01 | `group\|4` | 3a | R1 |
| `h-1e-8-3-13490` | mid | Gqr | 0.9657 | 1.043 | `group\|2`, `group\|3` | 3d, 3d | R1 |
| `h-1e-8-3-38797` | low | Gqr | 0.763 | 1.003 | `group\|4` | 3a | R1 |


## Every row: declared error against rtol, and cancellation

| rtol | rows | total_converged False | te infinite | te > rtol·\|T\| | te/(rtol·\|T\|) 50/90/99/100% | C > 10 | C 50/90/99/100% | 1+z check, max rel |
|---|---|---|---|---|---|---|---|---|
| 1e-7 | 9280 | 1 | 0 | 6183 | 4.9 / 2.48e+03 / 7.9e+04 / 4.73e+06 | 143 | 1 / 2.12 / 14.7 / 917 | 4.9e-05 |
| 1e-8 | 9280 | 17 | 0 | 7704 | 44.5 / 2.48e+04 / 7.9e+05 / 4.73e+07 | 143 | 1 / 2.12 / 14.7 / 917 | 4.9e-05 |

**The cancelling rows** (rule: every group call meets its request and `total_abserr > rtol·|total|`):


| rtol | cancelling rows | of rows with a group call | of them total_converged True | te/(rtol·\|T\|) | C | by band | by cls |
|---|---|---|---|---|---|---|---|
| 1e-7 | 5471 | 6791 | 5471 | 102 / 6.69e+03 / 1.01e+05 / 7.87e+05 | 1.17 / 3.31 / 24.7 / 917 | seam 2972, mid 1648, low 851 | None 330, G-r 344, Gqr 1814, G 1187, G+r 1796 |
| 1e-8 | 6412 | 6791 | 6412 | 340 / 4.39e+04 / 9.15e+05 / 7.87e+06 | 1.16 / 2.91 / 21.2 / 917 | seam 3401, mid 1988, low 1023 | None 385, G-r 361, Gqr 2554, G 1262, G+r 1850 |

**The same rows decomposed** (an addition to the rule, deviation D-6): each row's declared error against the absolute bound its calls' atol shares make. `A_s = s·Σ atol_i`, with `s = 1 + z_response` (the shares are formed in unscaled units, `QuadSourceIntegral.py` lines 821 and 1057, and the values and abserrs scaled afterwards). R0: no group call (the total is `numeric_quad`); R1: te ≤ rtol·|T|; R2: te ≤ max(A_s, rtol·|T|); R3: every call meets its request but te exceeds both, R3a with `C_sum = Σ|part_i|/|T|` ≥ 2, R3b with C_sum < 2; R4: some call over its request. `nq_share` is numeric_quad's share of te.


| rtol | class | rows | tcf False | te/(rtol·\|T\|) 50/90/99/100% | te/A_s | C | C_sum | nq_share 50/90% | by band |
|---|---|---|---|---|---|---|---|---|---|
| 1e-7 | R0 | 2489 | – | 711 over rtol·\|T\| | – | – | – | – | – |
| 1e-7 | R1 | 1319 | 0 | 0.668 / 0.944 / 0.995 / 1 | 7.62 / 1.7e+03 / 5.19e+04 / 2.1e+06 | 0.936 / 1.17 / 1.51 / 2.12 | 1.04 / 1.43 / 2.36 / 3.66 | 2.31e-17 / 6.74e-11 | seam 619, mid 463, low 237 |
| 1e-7 | R2 | 4308 | 0 | 265 / 1.22e+04 / 1.19e+05 / 7.87e+05 | 0.102 / 0.449 / 0.78 / 1 | 1.16 / 3.26 / 23.5 / 917 | 1.55 / 6.84 / 50.8 / 2.79e+03 | 1.78e-17 / 3.19e-15 | seam 2294, mid 1332, low 682 |
| 1e-7 | R3a | 400 | 0 | 2.97 / 20.6 / 7.11e+03 / 2.43e+04 | 28.9 / 2.07e+03 / 3.24e+04 / 1.67e+06 | 2.12 / 8.24 / 81.4 / 251 | 3.9 / 18.6 / 185 / 503 | 4.89e-17 / 7.68e-11 | seam 212, mid 124, low 64 |
| 1e-7 | R3b | 763 | 0 | 1.24 / 50.6 / 1.33e+03 / 1.2e+05 | 12 / 3.04e+03 / 8.65e+04 / 6.7e+05 | 1.11 / 1.33 / 1.45 / 1.49 | 1.41 / 1.79 / 1.97 / 2 | 9.08e-17 / 0.999 | seam 466, mid 192, low 105 |
| 1e-7 | R4 | 1 | 1 | 1.7 / 1.7 / 1.7 / 1.7 | 2.29e+03 / 2.29e+03 / 2.29e+03 / 2.29e+03 | 1.35 / 1.35 / 1.35 / 1.35 | 2.18 / 2.18 / 2.18 / 2.18 | -3.46e-17 / -3.46e-17 | mid 1 |
| 1e-8 | R0 | 2489 | – | 1278 over rtol·\|T\| | – | – | – | – | – |
| 1e-8 | R1 | 365 | 3 | 0.899 / 0.982 / 0.997 / 0.999 | 29.8 / 1.15e+03 / 1.55e+04 / 2.07e+05 | 0.904 / 1.13 / 1.17 / 1.28 | 1.01 / 1.28 / 1.39 / 1.62 | 3.8e-17 / 0.439 | seam 182, mid 121, low 62 |
| 1e-8 | R2 | 5193 | 0 | 1.19e+03 / 7.73e+04 / 1.05e+06 / 7.87e+06 | 0.128 / 0.592 / 0.885 / 1 | 1.15 / 3.11 / 23.5 / 917 | 1.48 / 6.41 / 50.8 / 2.79e+03 | 1.3e-17 / 1.27e-15 | seam 2690, mid 1655, low 848 |
| 1e-8 | R3a | 264 | 0 | 3.16 / 56.8 / 1.61e+05 / 2.43e+05 | 9.87 / 388 / 4.84e+03 / 2.73e+05 | 1.92 / 7.12 / 81.1 / 251 | 3.2 / 14.3 / 166 / 503 | 9.12e-17 / 0.832 | seam 138, mid 82, low 44 |
| 1e-8 | R3b | 955 | 0 | 1.31 / 256 / 8.28e+03 / 1.2e+06 | 7.53 / 396 / 1e+04 / 7.04e+04 | 1.1 / 1.31 / 1.45 / 1.49 | 1.32 / 1.71 / 1.96 / 2 | 9.31e-17 / 0.998 | seam 573, mid 251, low 131 |
| 1e-8 | R4 | 14 | 14 | 1.86 / 7.12 / 8.22 / 8.22 | 192 / 252 / 268 / 268 | 1.25 / 4.38 / 4.89 / 4.89 | 2.14 / 8.56 / 9.7 / 9.7 | -3.83e-17 / 1.04e-16 | seam 8, mid 3, low 3 |


## Honesty per class (references in Part C's records and D-cap's)

| rtol | class | referenced calls | honest | max \|v−ref\|/abserr |
|---|---|---|---|---|
| 1e-7 | converged | 332 | 332 | 0.888 |
| 1e-8 | 3d over: floor-limited | 1 | 1 | 0.0035 |
| 1e-8 | converged | 311 | 311 | 0.887 |

No unconverged call but `h-1e-8-3-13490|group|2` has a reference in Part C's records; the D-cap call's references, if any, are in D-cap.md.

---
Generated by `scripts/tables_d.py` from:
- `out/analysis/analysis_d.json` sha256 `ec6bf426756425a70211b5f4777dd52ae7aad028516f818ee12efe59ad0cc2b2`
- `out/analysis/rows_atol_d.json` sha256 `bb945a77e0770e07cda887bd7c3406ff389e8536b60fafefdb37111f1e8be854`
- `out/analysis/rows_atol_d_all.json` sha256 `622d121dd46e8ced749378603de80242d80c784234197bfadc0ab2d136ca7917`
- `out/post/cap_d.json` sha256 `6d37fbf7dd705065b924435b3aca135e8787d26f9ab8e1f1909a4928d35838f2`
- `out/post/atol_d.json` sha256 `e9100f6c4f4e781279107fa505c71f3e05d26b9a34cec5f0f4aad5f0aa3521a1`
- `scripts/tables_d.py` sha256 `44accb1c396e1f16cceb81e5c8173ef160897b6d26d59c6ae8801f8eb21317c7`
