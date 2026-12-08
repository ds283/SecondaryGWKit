# D-rtol (prompt 08 §10.4): what 1e-7 gives up against 1e-8
Rules: `state/rules_d.md` §4. `d = |T(1e-7) − T(1e-8)|`, `e7 = total_abserr(1e-7)`.


## Rows
9,280 rows at both rtols; d = 0 on 5,083; e7 = 0 on 0.


| rows | n | d/e7 50/90/99/100% | d/e7 > 1 | d/(1e-7·\|T8\|) 50/90/99/100% | d/(1e-7·\|T8\|) > 1 |
|---|---|---|---|---|---|
| all | 9280 | 0 / 7.75e-05 / 0.278 / 26.3 | 49 | 0 / 8.82e-05 / 0.206 / 21.3 | 36 |
| band low | 1088 | 6.83e-09 / 0.00011 / 0.0063 / 0.0226 | 0 | – | 0 |
| band mid | 2112 | 3.46e-09 / 0.000102 / 0.00514 / 0.0229 | 0 | – | 0 |
| band seam | 6080 | 0 / 6.12e-05 / 0.67 / 26.3 | 49 | – | 36 |
| cls G | 1285 | 4.18e-13 / 1.47e-05 / 0.000944 / 0.0226 | 0 | – | 0 |
| cls G+r | 1860 | 1.6e-12 / 4.12e-05 / 0.000306 / 0.0093 | 0 | – | 0 |
| cls G-r | 364 | 6.92e-09 / 6.03e-05 / 0.000318 / 0.00772 | 0 | – | 0 |
| cls Gqr | 2859 | 1.93e-08 / 0.000135 / 0.00631 / 0.0229 | 0 | – | 0 |
| cls None | 2912 | 0 / 0 / 1.95 / 26.3 | 49 | – | 36 |
| conv7=False\|conv8=False | 1 | 7.64e-06 / 7.64e-06 / 7.64e-06 / 7.64e-06 | 0 | – | – |
| conv7=True\|conv8=False | 16 | 4.02e-05 / 0.00168 / 0.00229 / 0.00229 | 0 | – | – |
| conv7=True\|conv8=True | 9263 | 0 / 7.67e-05 / 0.278 / 26.3 | 49 | – | – |


### The rows with d/e7 > 1

Each with its rows class at 1e-7 (D-conv.md's decomposition).


| row | band | cls | d/e7 | d/(1e-7·\|T8\|) | e7/(1e-7·\|T7\|) | conv7 | conv8 | C7 | rows class 1e-7 | group calls |
|---|---|---|---|---|---|---|---|---|---|---|
| `0-33599` | seam | None | 26.35 | 21.33 | 0.8094 | yes | yes | 1 | R0 | 0 |
| `2-33322` | seam | None | 17.39 | 8.169 | 0.4699 | yes | yes | 1 | R0 | 0 |
| `1-10828` | seam | None | 13.48 | 4.237 | 0.3142 | yes | yes | 1 | R0 | 0 |
| `1-10791` | seam | None | 11.58 | 9.546 | 0.8241 | yes | yes | 1 | R0 | 0 |
| `1-20618` | seam | None | 7.497 | 4.223 | 0.5634 | yes | yes | 1 | R0 | 0 |
| `0-33555` | seam | None | 6.493 | 5.816 | 0.8956 | yes | yes | 1 | R0 | 0 |
| `0-33610` | seam | None | 5.838 | 2.616 | 0.4481 | yes | yes | 0.5419 | R1 | 2 |
| `1-10896` | seam | None | 5.706 | 5.319 | 0.9322 | yes | yes | 1 | R0 | 0 |
| `3-622` | seam | None | 5.51 | 3.64 | 0.6605 | yes | yes | 0.9986 | R1 | 2 |
| `1-20489` | seam | None | 5.509 | 0.785 | 0.1425 | yes | yes | 1 | R0 | 0 |
| `0-33564` | seam | None | 5.313 | 3.238 | 0.6094 | yes | yes | 0.5644 | R1 | 2 |
| `0-10724` | seam | None | 4.206 | 6.798 | 1.616 | yes | yes | 1.43 | R3b | 2 |
| `3-808` | seam | None | 4.072 | 3.822 | 0.9387 | yes | yes | 1 | R0 | 0 |
| `0-33681` | seam | None | 4.016 | 3.398 | 0.8459 | yes | yes | 0.8513 | R1 | 2 |
| `0-10639` | seam | None | 3.913 | 3.912 | 1 | yes | yes | 1 | R0 | 0 |
| `0-33511` | seam | None | 3.1 | 3.279 | 1.058 | yes | yes | 1.159 | R3b | 2 |
| `0-10723` | seam | None | 2.951 | 3.543 | 1.2 | yes | yes | 1.301 | R3b | 2 |
| `0-10677` | seam | None | 2.665 | 2.458 | 0.9224 | yes | yes | 0.9959 | R1 | 2 |
| `1-10974` | seam | None | 2.476 | 1.75 | 0.7068 | yes | yes | 1 | R0 | 0 |
| `1-20499` | seam | None | 2.388 | 0.4054 | 0.1698 | yes | yes | 1 | R0 | 0 |
| `1-10800` | seam | None | 2.322 | 0.8888 | 0.3828 | yes | yes | 1 | R0 | 0 |
| `0-33641` | seam | None | 2.177 | 2.062 | 0.947 | yes | yes | 1.091 | R1 | 2 |
| `3-901` | seam | None | 2.152 | 1.728 | 0.8031 | yes | yes | 0.9288 | R1 | 2 |
| `3-860` | seam | None | 2.134 | 2.639 | 1.236 | yes | yes | 1.648 | R3a | 2 |
| `3-759` | seam | None | 2.039 | 1.355 | 0.6648 | yes | yes | 0.7083 | R1 | 2 |
| `3-763` | seam | None | 2.019 | 1.592 | 0.7886 | yes | yes | 0.9811 | R1 | 2 |
| `0-33625` | seam | None | 1.994 | 2.13 | 1.068 | yes | yes | 1.179 | R3b | 2 |
| `1-10797` | seam | None | 1.992 | 1.78 | 0.8932 | yes | yes | 1 | R0 | 0 |
| `2-33440` | seam | None | 1.991 | 0.5476 | 0.2751 | yes | yes | 1 | R0 | 0 |
| `3-875` | seam | None | 1.946 | 1.551 | 0.7971 | yes | yes | 0.859 | R1 | 2 |
| `2-21469` | seam | None | 1.839 | 0.5493 | 0.2987 | yes | yes | 1 | R0 | 0 |
| `3-882` | seam | None | 1.773 | 1.058 | 0.5965 | yes | yes | 0.5773 | R1 | 2 |
| `3-629` | seam | None | 1.741 | 0.3004 | 0.1726 | yes | yes | 1 | R0 | 0 |
| `3-777` | seam | None | 1.74 | 1.572 | 0.9036 | yes | yes | 0.9359 | R1 | 2 |
| `1-20513` | seam | None | 1.707 | 0.4268 | 0.25 | yes | yes | 1 | R0 | 0 |
| `3-983` | seam | None | 1.701 | 3.151 | 1.853 | yes | yes | 2.091 | R3a | 2 |
| `0-33549` | seam | None | 1.499 | 0.2907 | 0.1939 | yes | yes | 1 | R0 | 0 |
| `3-877` | seam | None | 1.47 | 2.125 | 1.446 | yes | yes | 1.321 | R3b | 2 |
| `3-829` | seam | None | 1.461 | 2.443 | 1.672 | yes | yes | 1.519 | R3a | 2 |
| `3-852` | seam | None | 1.454 | 1.084 | 0.7455 | yes | yes | 0.5365 | R1 | 2 |
| `1-20500` | seam | None | 1.38 | 0.1401 | 0.1015 | yes | yes | 1 | R0 | 0 |
| `1-20597` | seam | None | 1.292 | 0.2317 | 0.1794 | yes | yes | 1 | R0 | 0 |
| `3-511` | seam | None | 1.189 | 0.1735 | 0.1459 | yes | yes | 1 | R0 | 0 |
| `0-33646` | seam | None | 1.169 | 1.294 | 1.107 | yes | yes | 1.092 | R3b | 2 |
| `0-10675` | seam | None | 1.163 | 1.753 | 1.507 | yes | yes | 3.313 | R3a | 2 |
| `3-814` | seam | None | 1.095 | 0.8231 | 0.7516 | yes | yes | 1 | R0 | 0 |
| `3-461` | seam | None | 1.079 | 0.4691 | 0.4347 | yes | yes | 1 | R0 | 0 |
| `0-10592` | seam | None | 1.032 | 0.8191 | 0.7935 | yes | yes | 1 | R0 | 0 |
| `1-20472` | seam | None | 1.003 | 0.8575 | 0.8548 | yes | yes | 1 | R0 | 0 |

By rows class: R0 26, R1 13, R3a 4, R3b 6.


## Referenced calls at both rtols


| calls | honest 1e-7 | honest 1e-8 | ratio 1e-7 50/90/99/100% | ratio 1e-8 50/90/99/100% | ratio7 > ratio8 | true err 1e-7 / 1e-8 50/90/99/100% |
|---|---|---|---|---|---|---|
| 312 | 312 | 312 | 0.000893 / 0.0507 / 0.423 / 0.888 | 0.000883 / 0.0261 / 0.349 / 0.887 | 111 | 1 / 13.4 / 333 / 1.35e+03 |


## Cost


| rtol | units | regions | group regions | census unit wall s | group call s | analytic call s |
|---|---|---|---|---|---|---|
| 1e-7 | 9280 | 2477302 | 1462221 | 222,766 | 196,047 | 25,041 |
| 1e-8 | 9280 | 2534784 | 1525910 | 224,499 | 197,860 | 24,931 |
| 1e-7/1e-8 | – | 0.9773 | 0.9583 | 0.9923 | 0.9908 | 1.0044 |


## Rows where e7 > 1e-7·|T(1e-7)|

6,183 of 9,280 rows; cancelling (D-conv's rule) 5,471; total_converged True 6,182; by band seam 3683, mid 1649, low 851; te/(rtol·|T|) 84.5 / 5.91e+03 / 1.09e+05 / 4.73e+06; C 1.14 / 2.99 / 22.3 / 917. By rows class at 1e-7 (D-conv.md): R0 711, R2 4308, R3a 400, R3b 763, R4 1. The unit list is in `out/analysis/analysis_d.json` (`d_rtol_rows_e7_over_rtol.units`).

---
Generated by `scripts/tables_d.py` from:
- `out/analysis/analysis_d.json` sha256 `ec6bf426756425a70211b5f4777dd52ae7aad028516f818ee12efe59ad0cc2b2`
- `out/analysis/rows_atol_d.json` sha256 `bb945a77e0770e07cda887bd7c3406ff389e8536b60fafefdb37111f1e8be854`
- `out/analysis/rows_atol_d_all.json` sha256 `622d121dd46e8ced749378603de80242d80c784234197bfadc0ab2d136ca7917`
- `out/post/cap_d.json` sha256 `6d37fbf7dd705065b924435b3aca135e8787d26f9ab8e1f1909a4928d35838f2`
- `out/post/atol_d.json` sha256 `e9100f6c4f4e781279107fa505c71f3e05d26b9a34cec5f0f4aad5f0aa3521a1`
- `scripts/tables_d.py` sha256 `44accb1c396e1f16cceb81e5c8173ef160897b6d26d59c6ae8801f8eb21317c7`
