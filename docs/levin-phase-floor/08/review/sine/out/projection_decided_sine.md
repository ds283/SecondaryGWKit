# levin-phase-floor 08 Part C, the f[1] leaves: the projection under "settled and decided" (before the run)

ref48 on every drawn leaf at 2,048 panels a piece, at the slower of Part A's rate and the smoke leaf's (6,283 evaluations/s). Captures 3,584 s summed (2,064 units, 16 jobs); checks 2,238 s summed (2 x the census's solve wall of the 2,353 calls).

| stratum | population | Part A decided share | rate evals/s | (E) draws | (E) leaf s | (W) draws | (W) leaf s |
|---|---|---|---|---|---|---|---|
| 1-4|10-20 | 1,000 | 1.000 | 6,283 | 48 | 5,790 | 400 | 46,071 |
| 1-4|20-60 | 426 | 0.917 | 6,283 | 48 | 5,786 | 400 | 48,700 |
| 1-4|60-1e3 | 7,018 | 0.035 | 6,283 | 144 | 14,346 | 400 | 39,629 |
| 5-19|10-20 | 1,310 | 1.000 | 6,283 | 48 | 11,607 | 400 | 97,088 |
| 5-19|20-60 | 1,961 | 1.000 | 6,283 | 48 | 10,837 | 400 | 92,409 |
| 5-19|60-1e3 | 2,186 | 0.076 | 6,283 | 144 | 27,629 | 400 | 76,160 |

**(E) expected:** 81,817 s summed; **six processes 3.79 h**; one process 22.73 h.

**(W) worst the rule allows:** 405,879 s summed; **six processes 18.79 h**; one process 112.74 h.
