# levin-phase-floor 08 Part C, sine-component leaves: the projection (before any leaf is solved)

Per-leaf main step: Part A's `wall_s - orders_wall_s` (an over-estimate: it holds knot groups, the mid split, CC_93/185) on its analytic leaves of the same knot and V/pi band (f[0], v4 split at knots); Part A's `unread|a` (f[1], v4 not split) beside it. ref48 on every drawn leaf at 2,048 panels a piece. Captures: at most 16 jobs x 95 s.

| stratum | population | proxy n | main mean / median / max s | unread mean s | ref48 evals/s | Part A decided share | 48 draws: leaf s (ref48 s) | decided reading: draws, leaf s |
|---|---|---|---|---|---|---|---|---|
| 1-4|10-20 | 1,000 | 48 | 3.1 / 2.9 / 6 | 2.1 | 1.51e+04 | 1.000 | 2,496 (2,346) | 40, 2,061 |
| 1-4|20-60 | 426 | 48 | 3.6 / 2.7 / 45 | 1.8 | 1.49e+04 | 0.917 | 2,532 (2,359) | 44, 2,334 |
| 1-4|60-1e3 | 7,018 | 144 | 1.3 / 1.3 / 3 | 1.5 | 9.89e+03 | 0.035 | 3,090 (3,027) | 1,152, 71,890 |
| 5-19|10-20 | 1,310 | 48 | 4.5 / 4.1 / 8 | 2.1 | 1.51e+04 | 1.000 | 4,954 (4,737) | 40, 4,098 |
| 5-19|20-60 | 1,961 | 48 | 4.5 / 4.4 / 8 | 1.8 | 1.49e+04 | 1.000 | 4,679 (4,465) | 40, 3,895 |
| 5-19|60-1e3 | 2,186 | 144 | 2.3 / 2.2 / 5 | 1.5 | 9.89e+03 | 0.076 | 5,764 (5,653) | 524, 63,636 |

**central_48:** one process 6.95 h; six processes 1.16 h (captures included).

**decided_reading:** one process 41.51 h; six processes 6.92 h (captures included).
