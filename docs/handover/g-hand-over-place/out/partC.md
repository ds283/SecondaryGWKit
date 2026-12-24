# Part C, from `handover-29-g-fixture-20261223T052227`

Cells not ok: 0 []. Normalisation {'recomputed': 528, 'checked_bit_for_bit': 1261}.


# WHOLE-PHASE rows (C-d, Q7 and Q8 are read here; seeds exact, no numerical side)


## b = 0, N_T = 1.5

E' the same to the last bit at every N_G on 16 of 16 rungs.

**N_G's effect on N_{E'+G}, rung by rung** (largest difference between two depths, beside the sum of their errors; an effect is a pair whose difference exceeds its own sum)

| rung | largest difference | sum of errors | /S_N | pairs beyond their errors |
|---|---|---|---|---|
| together 980 | 3.18e-13 (1.5, 3.5) | 6.47e-12 | 2.8e-13 | 0 |
| together 10000 | 1.07e-14 (2, 3.5) | 2.25e-12 | 9.5e-15 | 0 |
| together 100000 | 1.80e-14 (1.5, 3.5) | 2.25e-12 | 1.6e-14 | 0 |
| together 1e+06 | 1.20e-14 (1.25, 2) | 2.25e-12 | 1.1e-14 | 0 |
| together 1e+07 | 7.44e-14 (2.5, 3.5) | 3.23e-12 | 6.6e-14 | 0 |
| together 1e+08 | 2.26e-14 (-0.5, 2.5) | 2.25e-12 | 2.0e-14 | 0 |
| T-first 980 | 1.99e-13 (1, 3.5) | 2.25e-12 | 1.8e-13 | 0 |
| T-first 10000 | 3.22e-14 (2, 2.5) | 2.25e-12 | 2.9e-14 | 0 |
| T-first 100000 | 3.20e-14 (2, 2.5) | 2.25e-12 | 2.8e-14 | 0 |
| T-first 1e+06 | 8.77e-14 (1, 3.5) | 2.25e-12 | 7.8e-14 | 0 |
| T-first 1e+07 | 4.00e-14 (2, 2.5) | 2.25e-12 | 3.6e-14 | 0 |
| q-smooth 980 | 3.53e-14 (2, 2.5) | 5.34e-12 | 3.1e-14 | 0 |
| q-smooth 10000 | 1.05e-13 (1.25, 3.5) | 1.63e-11 | 9.3e-14 | 0 |
| q-smooth 100000 | 4.62e-14 (2, 3.5) | 8.96e-12 | 4.1e-14 | 0 |
| q-smooth 1e+06 | 1.50e-13 (1.25, 3.5) | 2.11e-11 | 1.3e-13 | 0 |
| q-smooth 1e+07 | 6.37e-14 (2, 3.5) | 1.75e-11 | 5.7e-14 | 0 |

Rungs with an effect: 0 of 16 []

**N_G's effect on N_R, rung by rung** (largest difference between two depths, beside the sum of their errors; an effect is a pair whose difference exceeds its own sum)

| rung | largest difference | sum of errors | /S_N | pairs beyond their errors |
|---|---|---|---|---|
| together 980 | 1.92e-13 (2.5, 3.5) | 1.39e-09 | 1.7e-13 | 0 |
| together 10000 | 6.22e-15 (2, 3.5) | 4.63e-11 | 5.5e-15 | 0 |
| together 100000 | 1.51e-14 (1.5, 3.5) | 7.95e-11 | 1.3e-14 | 0 |
| together 1e+06 | 6.88e-15 (1.25, 3.5) | 5.15e-11 | 6.1e-15 | 0 |
| together 1e+07 | 7.51e-14 (1.75, 3.5) | 3.43e-10 | 6.7e-14 | 0 |
| together 1e+08 | 1.27e-14 (3, 3.5) | 8.13e-11 | 1.1e-14 | 0 |
| T-first 980 | 1.90e-13 (1, 3.5) | 3.57e-10 | 1.7e-13 | 0 |
| T-first 10000 | 3.24e-14 (2, 2.5) | 2.00e-11 | 2.9e-14 | 0 |
| T-first 100000 | 3.29e-14 (2, 2.5) | 2.91e-11 | 2.9e-14 | 0 |
| T-first 1e+06 | 6.35e-14 (1, 3.5) | 8.24e-11 | 5.6e-14 | 0 |
| T-first 1e+07 | 4.22e-14 (2, 2.5) | 1.54e-11 | 3.8e-14 | 0 |
| q-smooth 980 | 4.20e-14 (2, 2.5) | 7.68e-10 | 3.7e-14 | 0 |
| q-smooth 10000 | 6.46e-14 (2.5, 3.5) | 2.97e-09 | 5.7e-14 | 0 |
| q-smooth 100000 | 5.68e-14 (2, 3) | 1.65e-09 | 5.1e-14 | 0 |
| q-smooth 1e+06 | 5.17e-14 (2.5, 3) | 4.43e-09 | 4.6e-14 | 0 |
| q-smooth 1e+07 | 7.57e-14 (2, 3.5) | 3.12e-09 | 6.7e-14 | 0 |

Rungs with an effect: 0 of 16 []

| N_G | median \|A_G\|/S_N | largest (rung) | median \|D\|/S_N | largest (rung) | rungs with \|A_G\| within its error | G bounds D at | A_G above T's largest term at |
|---|---|---|---|---|---|---|---|
| -0.5 | 4.21e-11 | 3.02e-08 (together 1e+08) | 2.00e-08 | 3.10e-07 (q-smooth 10000) | 6 | 2 | [('together', 10000000.0), ('together', 100000000.0)] |
| 0 | 4.21e-11 | 3.02e-08 (together 1e+08) | 2.00e-08 | 3.10e-07 (q-smooth 10000) | 6 | 2 | [('together', 10000000.0), ('together', 100000000.0)] |
| 0.5 | 4.21e-11 | 3.02e-08 (together 1e+08) | 2.00e-08 | 3.10e-07 (q-smooth 10000) | 6 | 2 | [('together', 10000000.0), ('together', 100000000.0)] |
| 1 | 4.21e-11 | 3.02e-08 (together 1e+08) | 2.00e-08 | 3.10e-07 (q-smooth 10000) | 6 | 2 | [('together', 10000000.0), ('together', 100000000.0)] |
| 1.25 | 4.21e-11 | 3.02e-08 (together 1e+08) | 2.00e-08 | 3.10e-07 (q-smooth 10000) | 6 | 2 | [('together', 10000000.0), ('together', 100000000.0)] |
| 1.5 | 4.21e-11 | 3.02e-08 (together 1e+08) | 2.00e-08 | 3.10e-07 (q-smooth 10000) | 6 | 2 | [('together', 10000000.0), ('together', 100000000.0)] |
| 1.75 | 4.21e-11 | 3.02e-08 (together 1e+08) | 2.00e-08 | 3.10e-07 (q-smooth 10000) | 6 | 2 | [('together', 10000000.0), ('together', 100000000.0)] |
| 2 | 4.21e-11 | 3.02e-08 (together 1e+08) | 2.00e-08 | 3.10e-07 (q-smooth 10000) | 6 | 2 | [('together', 10000000.0), ('together', 100000000.0)] |
| 2.5 | 4.21e-11 | 3.02e-08 (together 1e+08) | 2.00e-08 | 3.10e-07 (q-smooth 10000) | 6 | 2 | [('together', 10000000.0), ('together', 100000000.0)] |
| 3 | 4.21e-11 | 3.02e-08 (together 1e+08) | 2.00e-08 | 3.10e-07 (q-smooth 10000) | 6 | 2 | [('together', 10000000.0), ('together', 100000000.0)] |
| 3.5 | 4.21e-11 | 3.02e-08 (together 1e+08) | 2.00e-08 | 3.10e-07 (q-smooth 10000) | 6 | 2 | [('together', 10000000.0), ('together', 100000000.0)] |

**C-d, median: the fixture does not discriminate** (the represented side alone, seeded exactly)

**C-d, largest: the fixture does not discriminate** (the represented side alone, seeded exactly)

**Each term, N_G = 1.5** (A_i/S_N; T's terms computed once)

| rung | f | Tnum | Tphase | Tamp | G | B_G | D | sum A_i - D | additive |
|---|---|---|---|---|---|---|---|---|---|
| together 980 | +0.0e+00 | -7.5e-08 | +3.4e-10 | +2.9e-09 | -6.5e-12 | -6.3e-12 | -7.2e-08 | -1.2e-13 | yes |
| together 10000 | +0.0e+00 | +1.6e-09 | +3.0e-11 | +2.3e-10 | +1.0e-12 | +1.0e-12 | +1.9e-09 | -2.8e-15 | yes |
| together 100000 | +0.0e+00 | -3.8e-09 | +5.1e-11 | +4.1e-10 | -3.5e-11 | -3.5e-11 | -3.4e-09 | +5.9e-15 | yes |
| together 1e+06 | +0.0e+00 | +1.3e-09 | +3.1e-11 | +2.4e-10 | +5.0e-11 | +5.0e-11 | +1.6e-09 | +8.5e-15 | yes |
| together 1e+07 | +0.0e+00 | +2.3e-08 | -5.5e-11 | -4.9e-10 | +2.5e-08 | +2.5e-08 | +4.7e-08 | -9.6e-14 | yes |
| together 1e+08 | +0.0e+00 | +6.4e-09 | +1.0e-11 | +6.4e-11 | +3.0e-08 | +3.0e-08 | +3.7e-08 | -7.8e-14 | yes |
| T-first 980 | +0.0e+00 | +3.4e-09 | -1.0e-10 | -4.6e-10 | -3.6e-13 | -3.6e-13 | +2.9e-09 | +1.9e-14 | yes |
| T-first 10000 | +0.0e+00 | -8.5e-10 | +9.6e-12 | +6.3e-11 | -7.4e-14 | -7.3e-14 | -7.8e-10 | +2.8e-15 | yes |
| T-first 100000 | +0.0e+00 | -8.1e-10 | +8.5e-12 | +5.8e-11 | -8.5e-13 | -8.5e-13 | -7.5e-10 | -1.0e-14 | yes |
| T-first 1e+06 | +0.0e+00 | +6.7e-10 | -3.1e-11 | -1.3e-10 | -1.6e-10 | -1.6e-10 | +3.5e-10 | -1.1e-14 | yes |
| T-first 1e+07 | +0.0e+00 | -1.3e-09 | +2.2e-11 | +1.2e-10 | +2.8e-10 | +2.8e-10 | -8.8e-10 | +1.3e-14 | yes |
| q-smooth 980 | +0.0e+00 | -1.7e-08 | -1.1e-07 | +5.4e-10 | -4.7e-13 | -8.4e-13 | -1.3e-07 | +2.6e-12 | yes |
| q-smooth 10000 | +0.0e+00 | -1.2e-07 | -1.9e-07 | -2.0e-09 | -9.3e-12 | -1.3e-11 | -3.1e-07 | +1.1e-11 | yes |
| q-smooth 100000 | +0.0e+00 | +1.2e-07 | +5.8e-12 | +3.8e-09 | +6.1e-11 | +6.2e-11 | +1.2e-07 | -3.1e-12 | yes |
| q-smooth 1e+06 | +0.0e+00 | -1.1e-07 | -1.8e-07 | -2.0e-09 | -1.3e-09 | -1.3e-09 | -2.9e-07 | -1.0e-11 | yes |
| q-smooth 1e+07 | +0.0e+00 | +1.5e-07 | +2.7e-08 | +4.9e-09 | +9.9e-09 | +9.9e-09 | +2.0e-07 | -1.3e-12 | yes |

Distinct totals over N_G at `together` 980 of the objects that hold G exact: {'Ep+f': 1, 'Ep+Tnum': 1, 'Ep+Tphase': 1, 'Ep+Tamp': 1, 'R-G': 1}

**Independence** (section 3.3)

- together 980: A_G over N_T, worst against its error 7.3e-13 / 1.3e-11 at (1.0, 1.5, 2.5) (6.5e-13 of S_N); T's terms over N_G 0.0e+00; N_R's cross difference 2.4e-14 / 2.5e-09 at (1.0, 1.5, 0.5, 1.5); not additive at none of 9
- T-first 980: A_G over N_T, worst against its error 9.5e-15 / 4.7e-12 at (1.0, 2.25, 2.5) (8.5e-15 of S_N); T's terms over N_G 0.0e+00; N_R's cross difference 6.4e-15 / 1.1e-09 at (1.5, 2.25, 0.5, 2.5); not additive at none of 9
- q-smooth 980: A_G over N_T, worst against its error 4.4e-13 / 1.2e-11 at (1.0, 1.5, 0.5) (3.9e-13 of S_N); T's terms over N_G 0.0e+00; N_R's cross difference 6.9e-15 / 1.3e-09 at (1.5, 2.25, 1.5, 2.5); not additive at none of 9
- together 1e+08: A_G over N_T, worst against its error 4.6e-14 / 4.5e-12 at (1.0, 1.5, 2.5) (4.1e-14 of S_N); T's terms over N_G 0.0e+00; N_R's cross difference 2.9e-15 / 1.9e-10 at (1.0, 1.5, 0.5, 1.5); not additive at none of 9

## b = 0.2, N_T = 1.5

E' the same to the last bit at every N_G on 16 of 16 rungs.

**N_G's effect on N_{E'+G}, rung by rung** (largest difference between two depths, beside the sum of their errors; an effect is a pair whose difference exceeds its own sum)

| rung | largest difference | sum of errors | /S_N | pairs beyond their errors |
|---|---|---|---|---|
| together 980 | 6.91e-14 (1.25, 3) | 1.58e-11 | 5.8e-14 | 0 |
| together 10000 | 7.17e-14 (1.25, 3.5) | 1.59e-11 | 6.0e-14 | 0 |
| together 100000 | 7.08e-14 (1.25, 3.5) | 1.75e-11 | 5.9e-14 | 0 |
| together 1e+06 | 8.64e-14 (1, 3) | 1.74e-11 | 7.2e-14 | 0 |
| together 1e+07 | 6.42e-14 (1.25, 3) | 1.71e-11 | 5.4e-14 | 0 |
| together 1e+08 | 5.66e-14 (1.25, 3) | 1.82e-11 | 4.7e-14 | 0 |
| T-first 980 | 3.28e-13 (1.75, 2.5) | 3.20e-11 | 2.7e-13 | 0 |
| T-first 10000 | 3.62e-14 (2.5, 3.5) | 7.13e-12 | 3.0e-14 | 0 |
| T-first 100000 | 1.07e-13 (1.75, 2.5) | 9.79e-12 | 9.0e-14 | 0 |
| T-first 1e+06 | 4.33e-14 (1.75, 2.5) | 7.29e-12 | 3.6e-14 | 0 |
| T-first 1e+07 | 3.82e-14 (2.5, 3) | 7.42e-12 | 3.2e-14 | 0 |
| q-smooth 980 | 1.57e-13 (1.25, 2) | 7.57e-11 | 1.5e-13 | 0 |
| q-smooth 10000 | 1.98e-13 (2, 3.5) | 9.06e-11 | 1.7e-13 | 0 |
| q-smooth 100000 | 1.12e-12 (2, 3.5) | 3.31e-10 | 9.4e-13 | 0 |
| q-smooth 1e+06 | 1.24e-12 (2, 3.5) | 4.77e-10 | 1.0e-12 | 0 |
| q-smooth 1e+07 | 4.32e-13 (2, 3.5) | 1.24e-10 | 3.6e-13 | 0 |

Rungs with an effect: 0 of 16 []

**N_G's effect on N_R, rung by rung** (largest difference between two depths, beside the sum of their errors; an effect is a pair whose difference exceeds its own sum)

| rung | largest difference | sum of errors | /S_N | pairs beyond their errors |
|---|---|---|---|---|
| together 980 | 7.42e-14 (1.25, 3) | 7.78e-11 | 6.2e-14 | 0 |
| together 10000 | 5.73e-14 (1.25, 3) | 6.57e-11 | 4.8e-14 | 0 |
| together 100000 | 6.17e-14 (1.25, 3) | 8.45e-11 | 5.2e-14 | 0 |
| together 1e+06 | 8.35e-14 (1, 3) | 9.38e-11 | 7.0e-14 | 0 |
| together 1e+07 | 6.42e-14 (1.25, 3) | 9.28e-11 | 5.4e-14 | 0 |
| together 1e+08 | 6.17e-14 (1.25, 3) | 5.93e-11 | 5.2e-14 | 0 |
| T-first 980 | 3.30e-13 (1.75, 2.5) | 5.04e-11 | 2.7e-13 | 0 |
| T-first 10000 | 4.00e-14 (2.5, 3.5) | 1.99e-11 | 3.3e-14 | 0 |
| T-first 100000 | 1.03e-13 (1.75, 2.5) | 2.04e-11 | 8.6e-14 | 0 |
| T-first 1e+06 | 4.42e-14 (1.75, 2.5) | 2.99e-11 | 3.7e-14 | 0 |
| T-first 1e+07 | 3.71e-14 (2.5, 3) | 3.02e-11 | 3.1e-14 | 0 |
| q-smooth 980 | 1.57e-13 (1.25, 2) | 7.87e-10 | 1.5e-13 | 0 |
| q-smooth 10000 | 1.91e-13 (2, 3.5) | 1.39e-09 | 1.6e-13 | 0 |
| q-smooth 100000 | 1.14e-12 (2, 3.5) | 5.78e-09 | 9.5e-13 | 0 |
| q-smooth 1e+06 | 1.22e-12 (2, 3.5) | 1.38e-08 | 1.0e-12 | 0 |
| q-smooth 1e+07 | 4.35e-13 (2, 3.5) | 3.05e-09 | 3.6e-13 | 0 |

Rungs with an effect: 0 of 16 []

| N_G | median \|A_G\|/S_N | largest (rung) | median \|D\|/S_N | largest (rung) | rungs with \|A_G\| within its error | G bounds D at | A_G above T's largest term at |
|---|---|---|---|---|---|---|---|
| -0.5 | 5.25e-12 | 5.21e-09 (together 1e+08) | 2.59e-09 | 1.03e-06 (q-smooth 100000) | 9 | 1 | [('together', 100000000.0)] |
| 0 | 5.24e-12 | 5.21e-09 (together 1e+08) | 2.59e-09 | 1.03e-06 (q-smooth 100000) | 9 | 1 | [('together', 100000000.0)] |
| 0.5 | 5.24e-12 | 5.21e-09 (together 1e+08) | 2.59e-09 | 1.03e-06 (q-smooth 100000) | 9 | 1 | [('together', 100000000.0)] |
| 1 | 5.23e-12 | 5.21e-09 (together 1e+08) | 2.59e-09 | 1.03e-06 (q-smooth 100000) | 9 | 1 | [('together', 100000000.0)] |
| 1.25 | 5.24e-12 | 5.21e-09 (together 1e+08) | 2.59e-09 | 1.03e-06 (q-smooth 100000) | 9 | 1 | [('together', 100000000.0)] |
| 1.5 | 5.29e-12 | 5.21e-09 (together 1e+08) | 2.59e-09 | 1.03e-06 (q-smooth 100000) | 9 | 1 | [('together', 100000000.0)] |
| 1.75 | 5.21e-12 | 5.21e-09 (together 1e+08) | 2.59e-09 | 1.03e-06 (q-smooth 100000) | 9 | 1 | [('together', 100000000.0)] |
| 2 | 5.28e-12 | 5.21e-09 (together 1e+08) | 2.59e-09 | 1.03e-06 (q-smooth 100000) | 9 | 1 | [('together', 100000000.0)] |
| 2.5 | 5.35e-12 | 5.21e-09 (together 1e+08) | 2.59e-09 | 1.03e-06 (q-smooth 100000) | 9 | 1 | [('together', 100000000.0)] |
| 3 | 5.32e-12 | 5.21e-09 (together 1e+08) | 2.59e-09 | 1.03e-06 (q-smooth 100000) | 9 | 1 | [('together', 100000000.0)] |
| 3.5 | 5.31e-12 | 5.21e-09 (together 1e+08) | 2.59e-09 | 1.03e-06 (q-smooth 100000) | 9 | 1 | [('together', 100000000.0)] |

**C-d, median: the fixture does not discriminate** (the represented side alone, seeded exactly)

**C-d, largest: the fixture does not discriminate** (the represented side alone, seeded exactly)

**Each term, N_G = 1.5** (A_i/S_N; T's terms computed once)

| rung | f | Tnum | Tphase | Tamp | G | B_G | D | sum A_i - D | additive |
|---|---|---|---|---|---|---|---|---|---|
| together 980 | +0.0e+00 | +1.6e-09 | +2.6e-11 | +5.5e-11 | +2.6e-13 | +2.3e-13 | +1.6e-09 | +4.5e-14 | yes |
| together 10000 | +0.0e+00 | +2.2e-09 | +3.0e-11 | +2.3e-11 | +1.3e-12 | +1.3e-12 | +2.3e-09 | -1.2e-14 | yes |
| together 100000 | +0.0e+00 | +2.8e-09 | +3.4e-11 | -6.2e-12 | +2.1e-11 | +2.1e-11 | +2.9e-09 | -3.8e-14 | yes |
| together 1e+06 | +0.0e+00 | +6.0e-10 | +2.1e-11 | +1.0e-10 | -9.4e-11 | -9.5e-11 | +6.2e-10 | +5.0e-13 | yes |
| together 1e+07 | +0.0e+00 | +2.2e-09 | +3.0e-11 | +2.4e-11 | +6.6e-10 | +6.6e-10 | +2.9e-09 | +1.7e-14 | yes |
| together 1e+08 | +0.0e+00 | +2.7e-09 | +3.3e-11 | -1.4e-12 | +5.2e-09 | +5.2e-09 | +8.0e-09 | +5.6e-15 | yes |
| T-first 980 | +0.0e+00 | +1.3e-10 | +2.6e-11 | +1.1e-10 | -4.8e-12 | -4.8e-12 | +2.6e-10 | +1.5e-14 | yes |
| T-first 10000 | +0.0e+00 | +1.5e-11 | +1.3e-11 | +4.7e-11 | -3.1e-12 | -3.1e-12 | +7.3e-11 | +1.9e-16 | yes |
| T-first 100000 | +0.0e+00 | +4.1e-11 | +1.6e-11 | +6.2e-11 | -6.9e-13 | -6.8e-13 | +1.2e-10 | -8.6e-15 | yes |
| T-first 1e+06 | +0.0e+00 | +2.0e-11 | +1.4e-11 | +5.0e-11 | +3.0e-12 | +3.0e-12 | +8.7e-11 | -1.6e-14 | yes |
| T-first 1e+07 | +0.0e+00 | +1.5e-11 | +1.3e-11 | +4.7e-11 | -5.8e-12 | -5.8e-12 | +7.0e-11 | +3.0e-15 | yes |
| q-smooth 980 | +0.0e+00 | +2.2e-07 | +3.6e-07 | -2.6e-09 | -3.4e-13 | -1.9e-12 | +5.8e-07 | +2.4e-12 | yes |
| q-smooth 10000 | +0.0e+00 | +1.8e-07 | +3.6e-07 | -1.6e-09 | -1.7e-12 | -3.9e-12 | +5.3e-07 | +2.9e-12 | yes |
| q-smooth 100000 | +0.0e+00 | -2.1e-08 | +1.0e-06 | +9.0e-09 | -1.2e-10 | -1.4e-10 | +1.0e-06 | +6.4e-12 | yes |
| q-smooth 1e+06 | +0.0e+00 | +5.4e-07 | -8.6e-07 | -2.1e-08 | +1.1e-09 | +1.1e-09 | -3.4e-07 | +3.4e-11 | yes |
| q-smooth 1e+07 | +0.0e+00 | +1.2e-07 | +5.6e-07 | +1.9e-09 | -5.0e-10 | -5.1e-10 | +6.8e-07 | +3.4e-11 | yes |

Distinct totals over N_G at `together` 980 of the objects that hold G exact: {'Ep+f': 1, 'Ep+Tnum': 1, 'Ep+Tphase': 1, 'Ep+Tamp': 1, 'R-G': 1}

**Independence** (section 3.3)

- together 980: A_G over N_T, worst against its error 2.5e-13 / 1.7e-11 at (1.5, 2.25, 1.5) (2.1e-13 of S_N); T's terms over N_G 0.0e+00; N_R's cross difference 2.2e-15 / 1.5e-10 at (1.5, 2.25, 0.5, 1.5); not additive at none of 9
- T-first 980: A_G over N_T, worst against its error 4.7e-14 / 4.2e-11 at (1.0, 1.5, 1.5) (3.8e-14 of S_N); T's terms over N_G 0.0e+00; N_R's cross difference 1.3e-14 / 9.8e-11 at (1.5, 2.25, 1.5, 2.5); not additive at none of 9
- q-smooth 980: A_G over N_T, worst against its error 3.9e-12 / 1.0e-10 at (1.0, 1.5, 0.5) (3.8e-12 of S_N); T's terms over N_G 0.0e+00; N_R's cross difference 6.2e-15 / 1.6e-09 at (1.0, 2.25, 1.5, 2.5); not additive at none of 9
- together 1e+08: A_G over N_T, worst against its error 3.1e-14 / 2.0e-11 at (1.5, 2.25, 2.5) (2.6e-14 of S_N); T's terms over N_G 0.0e+00; N_R's cross difference 5.1e-15 / 2.4e-10 at (1.0, 2.25, 1.5, 2.5); not additive at none of 9

# AS-BUILT rows (N_G is not a hand-over depth)


## b = 0, N_T = 1.5

E' the same to the last bit at every N_G on 16 of 16 rungs.
Distinct calculations over the 11 N_G, by (total, error): together 980: E'+G 2, R 2; together 10000: E'+G 2, R 2; together 100000: E'+G 2, R 2; together 1e+06: E'+G 2, R 2; together 1e+07: E'+G 2, R 2; together 1e+08: E'+G 2, R 2; T-first 980: E'+G 7, R 7; T-first 10000: E'+G 7, R 7; T-first 100000: E'+G 7, R 7; T-first 1e+06: E'+G 7, R 7; T-first 1e+07: E'+G 7, R 7; q-smooth 980: E'+G 7, R 7; q-smooth 10000: E'+G 7, R 7; q-smooth 100000: E'+G 7, R 7; q-smooth 1e+06: E'+G 7, R 7; q-smooth 1e+07: E'+G 7, R 7

**N_G's effect on N_{E'+G}, rung by rung** (largest difference between two depths, beside the sum of their errors; an effect is a pair whose difference exceeds its own sum)

| rung | largest difference | sum of errors | /S_N | pairs beyond their errors |
|---|---|---|---|---|
| together 980 | 7.77e-15 (3, 3.5) | 8.74e-11 | 6.9e-15 | 0 |
| together 10000 | 3.55e-15 (3, 3.5) | 2.25e-12 | 3.2e-15 | 0 |
| together 100000 | 2.22e-16 (3, 3.5) | 6.84e-12 | 2.0e-16 | 0 |
| together 1e+06 | 4.44e-16 (3, 3.5) | 2.25e-12 | 3.9e-16 | 0 |
| together 1e+07 | 2.44e-15 (3, 3.5) | 2.32e-11 | 2.2e-15 | 0 |
| together 1e+08 | 8.88e-16 (3, 3.5) | 4.64e-12 | 7.9e-16 | 0 |
| T-first 980 | 2.53e-14 (2, 3) | 4.94e-12 | 2.3e-14 | 0 |
| T-first 10000 | 5.33e-15 (2, 3.5) | 2.25e-12 | 4.7e-15 | 0 |
| T-first 100000 | 3.55e-15 (2, 2.5) | 2.25e-12 | 3.2e-15 | 0 |
| T-first 1e+06 | 4.00e-15 (2.5, 3) | 2.25e-12 | 3.6e-15 | 0 |
| T-first 1e+07 | 3.33e-15 (2, 3.5) | 2.25e-12 | 3.0e-15 | 0 |
| q-smooth 980 | 5.31e-14 (1.25, 3.5) | 1.17e-11 | 4.7e-14 | 0 |
| q-smooth 10000 | 5.28e-14 (2, 3) | 2.34e-11 | 4.7e-14 | 0 |
| q-smooth 100000 | 6.15e-14 (1.5, 3) | 8.74e-12 | 5.5e-14 | 0 |
| q-smooth 1e+06 | 7.68e-14 (3, 3.5) | 2.23e-11 | 6.8e-14 | 0 |
| q-smooth 1e+07 | 6.73e-14 (1.5, 3) | 1.74e-11 | 6.0e-14 | 0 |

Rungs with an effect: 0 of 16 []

**N_G's effect on N_R, rung by rung** (largest difference between two depths, beside the sum of their errors; an effect is a pair whose difference exceeds its own sum)

| rung | largest difference | sum of errors | /S_N | pairs beyond their errors |
|---|---|---|---|---|
| together 980 | 0.00e+00 (3, 3.5) | 4.07e-10 | 0.0e+00 | 0 |
| together 10000 | 0.00e+00 (2.5, 3) | 3.64e-11 | 0.0e+00 | 0 |
| together 100000 | 2.22e-16 (3, 3.5) | 4.90e-11 | 2.0e-16 | 0 |
| together 1e+06 | 2.22e-16 (3, 3.5) | 4.43e-11 | 2.0e-16 | 0 |
| together 1e+07 | 0.00e+00 (2.5, 3) | 2.15e-10 | 0.0e+00 | 0 |
| together 1e+08 | 0.00e+00 (3, 3.5) | 7.86e-11 | 0.0e+00 | 0 |
| T-first 980 | 4.88e-15 (1.75, 3.5) | 1.37e-10 | 4.3e-15 | 0 |
| T-first 10000 | 4.66e-15 (2, 3.5) | 8.89e-12 | 4.1e-15 | 0 |
| T-first 100000 | 2.66e-15 (2, 2.5) | 3.05e-11 | 2.4e-15 | 0 |
| T-first 1e+06 | 2.44e-15 (2.5, 3) | 1.08e-10 | 2.2e-15 | 0 |
| T-first 1e+07 | 3.11e-15 (2, 2.5) | 1.32e-11 | 2.8e-15 | 0 |
| q-smooth 980 | 1.82e-14 (2, 3.5) | 7.70e-10 | 1.6e-14 | 0 |
| q-smooth 10000 | 5.62e-14 (1.5, 3.5) | 2.97e-09 | 5.0e-14 | 0 |
| q-smooth 100000 | 4.20e-14 (2.5, 3.5) | 1.64e-09 | 3.7e-14 | 0 |
| q-smooth 1e+06 | 3.51e-14 (2, 3.5) | 4.43e-09 | 3.1e-14 | 0 |
| q-smooth 1e+07 | 2.55e-14 (1.5, 3) | 3.15e-09 | 2.3e-14 | 0 |

Rungs with an effect: 0 of 16 []

| N_G | median \|A_G\|/S_N | largest (rung) | median \|D\|/S_N | largest (rung) | rungs with \|A_G\| within its error | G bounds D at | A_G above T's largest term at |
|---|---|---|---|---|---|---|---|
| -0.5 | 9.00e-12 | 6.79e-09 (q-smooth 1e+07) | 1.52e-08 | 1.67e-07 (q-smooth 1e+07) | 8 | 0 | [] |
| 0 | 9.00e-12 | 6.79e-09 (q-smooth 1e+07) | 1.52e-08 | 1.67e-07 (q-smooth 1e+07) | 8 | 0 | [] |
| 0.5 | 9.00e-12 | 6.79e-09 (q-smooth 1e+07) | 1.52e-08 | 1.67e-07 (q-smooth 1e+07) | 8 | 0 | [] |
| 1 | 9.00e-12 | 6.79e-09 (q-smooth 1e+07) | 1.52e-08 | 1.67e-07 (q-smooth 1e+07) | 8 | 0 | [] |
| 1.25 | 9.00e-12 | 6.79e-09 (q-smooth 1e+07) | 1.52e-08 | 1.67e-07 (q-smooth 1e+07) | 8 | 0 | [] |
| 1.5 | 9.00e-12 | 6.79e-09 (q-smooth 1e+07) | 1.52e-08 | 1.67e-07 (q-smooth 1e+07) | 8 | 0 | [] |
| 1.75 | 9.00e-12 | 6.79e-09 (q-smooth 1e+07) | 1.52e-08 | 1.67e-07 (q-smooth 1e+07) | 8 | 0 | [] |
| 2 | 9.00e-12 | 6.79e-09 (q-smooth 1e+07) | 1.52e-08 | 1.67e-07 (q-smooth 1e+07) | 8 | 0 | [] |
| 2.5 | 9.00e-12 | 6.79e-09 (q-smooth 1e+07) | 1.52e-08 | 1.67e-07 (q-smooth 1e+07) | 8 | 0 | [] |
| 3 | 9.00e-12 | 6.79e-09 (q-smooth 1e+07) | 1.52e-08 | 1.67e-07 (q-smooth 1e+07) | 8 | 0 | [] |
| 3.5 | 9.00e-12 | 6.79e-09 (q-smooth 1e+07) | 1.52e-08 | 1.67e-07 (q-smooth 1e+07) | 8 | 0 | [] |

**Each term, N_G = 1.5** (A_i/S_N; T's terms computed once)

| rung | f | Tnum | Tphase | Tamp | G | B_G | D | sum A_i - D | additive |
|---|---|---|---|---|---|---|---|---|---|
| together 980 | -9.3e-08 | -6.2e-08 | +3.4e-10 | +2.9e-09 | +1.8e-14 | +8.4e-14 | -1.5e-07 | -2.6e-13 | yes |
| together 10000 | +6.3e-09 | +4.9e-09 | +3.0e-11 | +2.3e-10 | -5.3e-13 | -5.5e-13 | +1.1e-08 | +1.5e-13 | yes |
| together 100000 | -7.6e-10 | +8.8e-11 | +5.1e-11 | +4.1e-10 | -3.6e-12 | -3.5e-12 | -2.1e-10 | -4.7e-14 | yes |
| together 1e+06 | +5.8e-09 | +4.6e-09 | +3.1e-11 | +2.4e-10 | -3.8e-11 | -3.8e-11 | +1.1e-08 | +1.7e-14 | yes |
| together 1e+07 | +3.4e-08 | +2.3e-08 | -5.5e-11 | -4.9e-10 | -7.0e-10 | -7.0e-10 | +5.6e-08 | +2.9e-13 | yes |
| together 1e+08 | +1.2e-08 | +9.0e-09 | +1.0e-11 | +6.4e-11 | -2.4e-09 | -2.4e-09 | +1.9e-08 | -1.2e-13 | yes |
| T-first 980 | +2.2e-09 | +4.9e-09 | -1.0e-10 | -4.6e-10 | +3.3e-14 | +5.5e-15 | +6.5e-09 | +4.5e-14 | yes |
| T-first 10000 | -2.6e-11 | -1.1e-09 | +9.6e-12 | +6.3e-11 | +1.1e-13 | +1.1e-13 | -1.0e-09 | +2.0e-16 | yes |
| T-first 100000 | -3.3e-12 | -1.0e-09 | +8.5e-12 | +5.8e-11 | +6.6e-13 | +6.4e-13 | -9.6e-10 | +3.0e-14 | yes |
| T-first 1e+06 | +7.8e-10 | +1.0e-09 | -3.1e-11 | -1.3e-10 | +1.4e-11 | +1.4e-11 | +1.7e-09 | -2.4e-15 | yes |
| T-first 1e+07 | -2.6e-10 | -1.7e-09 | +2.2e-11 | +1.2e-10 | +5.1e-11 | +5.1e-11 | -1.8e-09 | +7.1e-14 | yes |
| q-smooth 980 | +5.9e-09 | -3.3e-08 | -1.1e-07 | +5.4e-10 | -2.8e-13 | -6.3e-13 | -1.4e-07 | +2.6e-12 | yes |
| q-smooth 10000 | -3.5e-09 | +7.8e-08 | -1.9e-07 | -2.0e-09 | +4.8e-13 | -3.6e-12 | -1.2e-07 | +1.2e-11 | yes |
| q-smooth 100000 | +1.8e-08 | -1.8e-07 | +5.8e-12 | +3.8e-09 | -6.0e-11 | -6.0e-11 | -1.5e-07 | -2.5e-12 | yes |
| q-smooth 1e+06 | -2.5e-09 | +6.6e-08 | -1.8e-07 | -2.0e-09 | -2.3e-10 | -2.4e-10 | -1.2e-07 | -8.2e-12 | yes |
| q-smooth 1e+07 | +2.1e-08 | -2.1e-07 | +2.7e-08 | +4.9e-09 | -6.8e-09 | -6.8e-09 | -1.7e-07 | +9.8e-13 | yes |

Distinct totals over N_G at `together` 980 of the objects that hold G exact: {'Ep+f': 1, 'Ep+Tnum': 1, 'Ep+Tphase': 1, 'Ep+Tamp': 1, 'R-G': 1}

**Independence** (section 3.3)

- together 980: A_G over N_T, worst against its error 7.0e-14 / 1.3e-10 at (1.5, 2.25, 2.5) (6.3e-14 of S_N); T's terms over N_G 0.0e+00; N_R's cross difference 0.0e+00 / 1.3e-09 at (1.5, 2.25, 1.5, 2.5); not additive at none of 9
- T-first 980: A_G over N_T, worst against its error 2.5e-14 / 8.0e-12 at (1.0, 1.5, 1.5) (2.2e-14 of S_N); T's terms over N_G 0.0e+00; N_R's cross difference 8.9e-16 / 2.8e-10 at (1.5, 2.25, 0.5, 2.5); not additive at none of 9
- q-smooth 980: A_G over N_T, worst against its error 1.9e-13 / 1.9e-11 at (1.0, 2.25, 2.5) (1.7e-13 of S_N); T's terms over N_G 0.0e+00; N_R's cross difference 3.1e-15 / 1.3e-09 at (1.5, 2.25, 0.5, 2.5); not additive at none of 9
- together 1e+08: A_G over N_T, worst against its error 5.8e-14 / 9.0e-12 at (1.5, 2.25, 2.5) (5.1e-14 of S_N); T's terms over N_G 0.0e+00; N_R's cross difference 0.0e+00 / 2.4e-10 at (1.5, 2.25, 1.5, 2.5); not additive at none of 9

## b = 0.2, N_T = 1.5

E' the same to the last bit at every N_G on 16 of 16 rungs.
Distinct calculations over the 11 N_G, by (total, error): together 980: E'+G 2, R 2; together 10000: E'+G 2, R 2; together 100000: E'+G 2, R 2; together 1e+06: E'+G 2, R 2; together 1e+07: E'+G 2, R 2; together 1e+08: E'+G 2, R 2; T-first 980: E'+G 8, R 8; T-first 10000: E'+G 8, R 8; T-first 100000: E'+G 8, R 8; T-first 1e+06: E'+G 8, R 8; T-first 1e+07: E'+G 8, R 8; q-smooth 980: E'+G 8, R 8; q-smooth 10000: E'+G 8, R 8; q-smooth 100000: E'+G 8, R 8; q-smooth 1e+06: E'+G 8, R 8; q-smooth 1e+07: E'+G 8, R 8

**N_G's effect on N_{E'+G}, rung by rung** (largest difference between two depths, beside the sum of their errors; an effect is a pair whose difference exceeds its own sum)

| rung | largest difference | sum of errors | /S_N | pairs beyond their errors |
|---|---|---|---|---|
| together 980 | 1.24e-13 (3, 3.5) | 2.39e-12 | 1.0e-13 | 0 |
| together 10000 | 0.00e+00 (3, 3.5) | 2.39e-12 | 0.0e+00 | 0 |
| together 100000 | 0.00e+00 (3, 3.5) | 2.39e-12 | 0.0e+00 | 0 |
| together 1e+06 | 1.11e-15 (3, 3.5) | 2.93e-12 | 9.3e-16 | 0 |
| together 1e+07 | 2.22e-16 (3, 3.5) | 2.40e-12 | 1.9e-16 | 0 |
| together 1e+08 | 2.22e-16 (3, 3.5) | 3.16e-12 | 1.9e-16 | 0 |
| T-first 980 | 5.80e-14 (1, 3.5) | 6.71e-12 | 4.7e-14 | 0 |
| T-first 10000 | 6.66e-15 (2.5, 3.5) | 2.39e-12 | 5.6e-15 | 0 |
| T-first 100000 | 1.53e-14 (1.25, 2.5) | 2.39e-12 | 1.3e-14 | 0 |
| T-first 1e+06 | 6.88e-15 (1, 2.5) | 2.39e-12 | 5.8e-15 | 0 |
| T-first 1e+07 | 6.00e-15 (2.5, 3.5) | 2.58e-12 | 5.0e-15 | 0 |
| q-smooth 980 | 1.91e-13 (2, 3) | 5.26e-11 | 1.8e-13 | 0 |
| q-smooth 10000 | 2.55e-13 (2, 3.5) | 5.93e-11 | 2.1e-13 | 0 |
| q-smooth 100000 | 1.23e-12 (2, 3.5) | 2.76e-10 | 1.0e-12 | 0 |
| q-smooth 1e+06 | 1.83e-12 (2, 3.5) | 4.58e-10 | 1.5e-12 | 0 |
| q-smooth 1e+07 | 5.87e-13 (2, 3.5) | 1.39e-10 | 4.9e-13 | 0 |

Rungs with an effect: 0 of 16 []

**N_G's effect on N_R, rung by rung** (largest difference between two depths, beside the sum of their errors; an effect is a pair whose difference exceeds its own sum)

| rung | largest difference | sum of errors | /S_N | pairs beyond their errors |
|---|---|---|---|---|
| together 980 | 1.33e-15 (3, 3.5) | 4.19e-11 | 1.1e-15 | 0 |
| together 10000 | 4.44e-16 (3, 3.5) | 4.26e-11 | 3.7e-16 | 0 |
| together 100000 | 6.66e-16 (3, 3.5) | 3.13e-11 | 5.6e-16 | 0 |
| together 1e+06 | 1.11e-15 (3, 3.5) | 4.90e-11 | 9.3e-16 | 0 |
| together 1e+07 | 4.44e-16 (3, 3.5) | 2.52e-11 | 3.7e-16 | 0 |
| together 1e+08 | 4.44e-16 (3, 3.5) | 3.88e-11 | 3.7e-16 | 0 |
| T-first 980 | 5.75e-14 (1, 3) | 4.62e-11 | 4.7e-14 | 0 |
| T-first 10000 | 6.88e-15 (2.5, 3.5) | 5.98e-12 | 5.8e-15 | 0 |
| T-first 100000 | 1.53e-14 (1, 2.5) | 1.53e-11 | 1.3e-14 | 0 |
| T-first 1e+06 | 6.88e-15 (1, 2.5) | 9.83e-12 | 5.8e-15 | 0 |
| T-first 1e+07 | 6.22e-15 (2.5, 3.5) | 1.80e-11 | 5.2e-15 | 0 |
| q-smooth 980 | 1.91e-13 (2, 3) | 7.76e-10 | 1.8e-13 | 0 |
| q-smooth 10000 | 2.57e-13 (2, 3.5) | 1.39e-09 | 2.1e-13 | 0 |
| q-smooth 100000 | 1.26e-12 (2, 3.5) | 5.77e-09 | 1.1e-12 | 0 |
| q-smooth 1e+06 | 1.81e-12 (2, 3.5) | 1.38e-08 | 1.5e-12 | 0 |
| q-smooth 1e+07 | 5.80e-13 (2, 3.5) | 3.05e-09 | 4.9e-13 | 0 |

Rungs with an effect: 0 of 16 []

| N_G | median \|A_G\|/S_N | largest (rung) | median \|D\|/S_N | largest (rung) | rungs with \|A_G\| within its error | G bounds D at | A_G above T's largest term at |
|---|---|---|---|---|---|---|---|
| -0.5 | 1.66e-11 | 1.80e-09 (together 1e+08) | 3.49e-09 | 1.13e-06 (q-smooth 100000) | 8 | 0 | [] |
| 0 | 1.66e-11 | 1.80e-09 (together 1e+08) | 3.49e-09 | 1.13e-06 (q-smooth 100000) | 8 | 0 | [] |
| 0.5 | 1.66e-11 | 1.80e-09 (together 1e+08) | 3.49e-09 | 1.13e-06 (q-smooth 100000) | 8 | 0 | [] |
| 1 | 1.66e-11 | 1.80e-09 (together 1e+08) | 3.49e-09 | 1.13e-06 (q-smooth 100000) | 8 | 0 | [] |
| 1.25 | 1.66e-11 | 1.80e-09 (together 1e+08) | 3.49e-09 | 1.13e-06 (q-smooth 100000) | 8 | 0 | [] |
| 1.5 | 1.66e-11 | 1.80e-09 (together 1e+08) | 3.49e-09 | 1.13e-06 (q-smooth 100000) | 8 | 0 | [] |
| 1.75 | 1.66e-11 | 1.80e-09 (together 1e+08) | 3.49e-09 | 1.13e-06 (q-smooth 100000) | 8 | 0 | [] |
| 2 | 1.66e-11 | 1.80e-09 (together 1e+08) | 3.49e-09 | 1.13e-06 (q-smooth 100000) | 9 | 0 | [] |
| 2.5 | 1.66e-11 | 1.80e-09 (together 1e+08) | 3.49e-09 | 1.13e-06 (q-smooth 100000) | 8 | 0 | [] |
| 3 | 1.67e-11 | 1.80e-09 (together 1e+08) | 3.49e-09 | 1.13e-06 (q-smooth 100000) | 8 | 0 | [] |
| 3.5 | 1.67e-11 | 1.80e-09 (together 1e+08) | 3.49e-09 | 1.13e-06 (q-smooth 100000) | 8 | 0 | [] |

**Each term, N_G = 1.5** (A_i/S_N; T's terms computed once)

| rung | f | Tnum | Tphase | Tamp | G | B_G | D | sum A_i - D | additive |
|---|---|---|---|---|---|---|---|---|---|
| together 980 | +3.4e-09 | +6.8e-10 | +2.6e-11 | +5.5e-11 | +3.3e-13 | +3.3e-13 | +4.1e-09 | +2.1e-14 | yes |
| together 10000 | +3.2e-09 | +4.4e-10 | +3.0e-11 | +2.3e-11 | -3.8e-13 | -3.7e-13 | +3.7e-09 | -2.6e-14 | yes |
| together 100000 | +3.0e-09 | +2.2e-10 | +3.4e-11 | -4.6e-12 | -1.0e-11 | -1.0e-11 | +3.2e-09 | +1.6e-12 | yes |
| together 1e+06 | +3.7e-09 | +1.0e-09 | +2.1e-11 | +1.0e-10 | +2.9e-11 | +2.9e-11 | +4.8e-09 | +1.1e-13 | yes |
| together 1e+07 | +3.2e-09 | +4.4e-10 | +3.1e-11 | +2.5e-11 | -3.7e-10 | -3.7e-10 | +3.3e-09 | +1.5e-12 | yes |
| together 1e+08 | +3.0e-09 | +2.5e-10 | +3.3e-11 | -1.4e-12 | -1.8e-09 | -1.8e-09 | +1.5e-09 | +2.8e-14 | yes |
| T-first 980 | +5.7e-11 | -1.9e-10 | +2.6e-11 | +1.1e-10 | +1.4e-12 | +1.4e-12 | -6.7e-13 | +3.4e-14 | yes |
| T-first 10000 | +5.5e-10 | -1.8e-10 | +1.3e-11 | +4.7e-11 | +3.0e-13 | +3.0e-13 | +4.3e-10 | +7.4e-16 | yes |
| T-first 100000 | +4.4e-10 | -1.8e-10 | +1.6e-11 | +6.2e-11 | +9.0e-13 | +9.1e-13 | +3.4e-10 | -6.9e-15 | yes |
| T-first 1e+06 | +5.3e-10 | -1.8e-10 | +1.4e-11 | +5.0e-11 | -1.9e-13 | -1.9e-13 | +4.1e-10 | -3.9e-15 | yes |
| T-first 1e+07 | +5.5e-10 | -1.8e-10 | +1.3e-11 | +4.7e-11 | -1.3e-11 | -1.3e-11 | +4.2e-10 | -3.5e-14 | yes |
| q-smooth 980 | +3.0e-09 | +1.2e-08 | +3.6e-07 | -2.6e-09 | -2.0e-11 | -1.1e-11 | +3.7e-07 | -9.1e-12 | yes |
| q-smooth 10000 | +2.5e-09 | +1.5e-08 | +3.6e-07 | -1.6e-09 | -2.9e-11 | -2.1e-11 | +3.7e-07 | -6.7e-12 | yes |
| q-smooth 100000 | +1.2e-09 | +7.4e-08 | +1.0e-06 | +9.0e-09 | +2.2e-11 | +2.1e-11 | +1.1e-06 | -1.2e-11 | yes |
| q-smooth 1e+06 | +5.1e-09 | -9.1e-08 | -8.6e-07 | -2.1e-08 | -1.3e-09 | -1.4e-09 | -9.7e-07 | +4.0e-11 | yes |
| q-smooth 1e+07 | +2.1e-09 | +3.2e-08 | +5.6e-07 | +1.9e-09 | -4.0e-10 | -4.1e-10 | +6.0e-07 | +2.3e-11 | yes |

Distinct totals over N_G at `together` 980 of the objects that hold G exact: {'Ep+f': 1, 'Ep+Tnum': 1, 'Ep+Tphase': 1, 'Ep+Tamp': 1, 'R-G': 1}

**Independence** (section 3.3)

- together 980: A_G over N_T, worst against its error 6.7e-15 / 4.8e-12 at (1.0, 2.25, 2.5) (5.6e-15 of S_N); T's terms over N_G 0.0e+00; N_R's cross difference 0.0e+00 / 6.1e-11 at (1.5, 2.25, 1.5, 2.5); not additive at none of 9
- T-first 980: A_G over N_T, worst against its error 6.7e-16 / 9.2e-12 at (1.5, 2.25, 2.5) (5.4e-16 of S_N); T's terms over N_G 0.0e+00; N_R's cross difference 6.7e-16 / 6.6e-11 at (1.5, 2.25, 0.5, 1.5); not additive at none of 9
- q-smooth 980: A_G over N_T, worst against its error 1.5e-11 / 7.8e-11 at (1.0, 2.25, 2.5) (1.5e-11 of S_N); T's terms over N_G 0.0e+00; N_R's cross difference 4.4e-15 / 1.6e-09 at (1.0, 2.25, 1.5, 2.5); not additive at none of 9
- together 1e+08: A_G over N_T, worst against its error 7.3e-15 / 5.5e-12 at (1.5, 2.25, 2.5) (6.1e-15 of S_N); T's terms over N_G 0.0e+00; N_R's cross difference 0.0e+00 / 1.0e-10 at (1.5, 2.25, 1.5, 2.5); not additive at none of 9

# The same integral on the two rows (expectation 9)

| b | object | worst difference / sum of errors over the rungs | rung |
|---|---|---|---|
| 0 | Ep | 1.26e-02 | together 1e+08 |
| 0 | Ep+f | 4.05e+03 | together 1e+08 |
| 0 | Ep+Tnum | 1.57e+03 | together 10000 |
| 0 | Ep+Tphase | 2.68e-03 | together 100000 |
| 0 | Ep+Tamp | 8.84e-04 | together 10000 |
| 0 | R-G | 2.68e+02 | together 10000 |
| 0.2 | Ep | 8.92e-03 | together 1e+08 |
| 0.2 | Ep+f | 1.68e+03 | together 980 |
| 0.2 | Ep+Tnum | 5.73e+02 | q-smooth 980 |
| 0.2 | Ep+Tphase | 6.23e-03 | together 1e+07 |
| 0.2 | Ep+Tamp | 2.58e-02 | together 100000 |
| 0.2 | R-G | 2.19e+02 | q-smooth 980 |

# Small x_resp (section 3.2): the only end-to-end evidence on the numerical side

| b | shape | x_resp | N_r | radians in the deepest interval | the numerical row's own worst error | (numerical - E')/S_N | its error | phase rows: (N_G) - E', /S_N |
|---|---|---|---|---|---|---|---|---|
| 0 | T-first | 3 | -0.84 | 0.01 | 4.7e-08 | +1.30e-08 | 2.6e-11 | none possible |
| 0 | T-first | 10 | 0.37 | 0.03 | 1.2e-07 | +5.77e-09 | 3.6e-12 | -0.5: -1.1e-09, 0: -1.1e-09 |
| 0 | T-first | 30 | 1.47 | 0.10 | 4.9e-07 | +7.78e-09 | 3.8e-12 | -0.5: -7.7e-10, 0: -7.7e-10, 0.5: -7.7e-10, 1: -7.7e-10, 1.25: -7.7e-10 |
| 0 | T-first | 100 | 2.67 | 0.33 | 5.8e-05 | +5.31e-08 | 3.0e-12 | -0.5: -8.8e-10, 0: -8.8e-10, 0.5: -8.8e-10, 1: -8.8e-10, 1.25: -8.8e-10, 1.5: -8.8e-10, 1.75: -8.8e-10, 2: -8.8e-10, 2.5: -8.8e-10 |
| 0 | together | 3 | 1.56 | 0.11 | 6.9e-07 | +2.84e-08 | 5.7e-11 | -0.5: +3.1e-09, 0: +3.1e-09, 0.5: +3.1e-09, 1: +3.1e-09, 1.25: +3.1e-09, 1.5: +3.1e-09 |
| 0 | together | 10 | 2.76 | 0.36 | 1.0e-04 | +5.07e-06 | 2.8e-12 | -0.5: +3.8e-09, 0: +3.8e-09, 0.5: +3.8e-09, 1: +3.8e-09, 1.25: +3.8e-09, 1.5: +3.8e-09, 1.75: +3.8e-09, 2: +3.8e-09, 2.5: +3.8e-09 |
| 0 | together | 30 | 3.86 | 1.08 | 3.0e-02 | -3.38e-04 | 2.4e-11 | -0.5: +1.1e-08, 0: +1.1e-08, 0.5: +1.1e-08, 1: +1.1e-08, 1.25: +1.1e-08, 1.5: +1.1e-08, 1.75: +1.1e-08, 2: +1.1e-08, 2.5: +1.1e-08, 3: +1.1e-08, 3.5: +1.1e-08 |
| 0 | together | 100 | 5.07 | 3.61 | 2.0e+00 | -5.88e-02 | 1.1e-11 | -0.5: -2.1e-09, 0: -2.1e-09, 0.5: -2.1e-09, 1: -2.1e-09, 1.25: -2.1e-09, 1.5: -2.1e-09, 1.75: -2.1e-09, 2: -2.1e-09, 2.5: -2.1e-09, 3: -2.1e-09, 3.5: -2.1e-09 |
| 0.2 | T-first | 3 | -0.82 | 0.01 | 4.4e-08 | +1.22e-08 | 4.9e-12 | none possible |
| 0.2 | T-first | 10 | 0.39 | 0.03 | 1.0e-07 | +6.99e-09 | 2.1e-12 | -0.5: +7.7e-11, 0: +7.7e-11 |
| 0.2 | T-first | 30 | 1.49 | 0.10 | 7.9e-07 | +6.71e-09 | 2.2e-12 | -0.5: +8.3e-11, 0: +8.3e-11, 0.5: +8.3e-11, 1: +8.3e-11, 1.25: +8.3e-11 |
| 0.2 | T-first | 100 | 2.69 | 0.34 | 6.0e-05 | +2.47e-07 | 3.4e-12 | -0.5: +6.5e-11, 0: +6.5e-11, 0.5: +6.5e-11, 1: +6.5e-11, 1.25: +6.5e-11, 1.5: +6.5e-11, 1.75: +6.5e-11, 2: +6.5e-11, 2.5: +6.5e-11 |
| 0.2 | together | 3 | 1.58 | 0.11 | 1.1e-06 | +9.29e-08 | 1.5e-11 | -0.5: +7.0e-09, 0: +7.0e-09, 0.5: +7.0e-09, 1: +7.0e-09, 1.25: +7.0e-09, 1.5: +7.0e-09 |
| 0.2 | together | 10 | 2.79 | 0.37 | 1.1e-04 | -4.26e-06 | 3.1e-12 | -0.5: -2.0e-09, 0: -2.0e-09, 0.5: -2.0e-09, 1: -2.0e-09, 1.25: -2.0e-09, 1.5: -2.0e-09, 1.75: -2.0e-09, 2: -2.0e-09, 2.5: -2.0e-09 |
| 0.2 | together | 30 | 3.88 | 1.11 | 3.4e-02 | +6.73e-05 | 4.0e-12 | -0.5: +1.6e-09, 0: +1.6e-09, 0.5: +1.6e-09, 1: +1.6e-09, 1.25: +1.6e-09, 1.5: +1.6e-09, 1.75: +1.6e-09, 2: +1.6e-09, 2.5: +1.6e-09, 3: +1.6e-09, 3.5: +1.6e-09 |
| 0.2 | together | 100 | 5.09 | 3.70 | 2.1e+00 | -3.89e-02 | 5.7e-11 | -0.5: +5.3e-09, 0: +5.3e-09, 0.5: +5.3e-09, 1: +5.3e-09, 1.25: +5.3e-09, 1.5: +5.3e-09, 1.75: +5.3e-09, 2: +5.3e-09, 2.5: +5.3e-09, 3: +5.3e-09, 3.5: +5.3e-09 |

# Reads of the exact Bessel phase, over every cell: smallest x (reads corrected)

mixed nu 0.500: 4 (0); mixed nu 0.700: 4 (0); mixed nu 1.500: 1.606 (0); mixed nu 1.700: 1.567 (0); numeric nu 0.500: 0.433 (0); numeric nu 0.700: 0.5303 (0); numeric nu 1.500: 2.648 (0); numeric nu 1.700: 2.584 (0); phase nu 0.500: 0.0005615 (0); phase nu 0.700: 0.0006738 (11288253); phase nu 1.500: 1.606 (0); phase nu 1.700: 1.567 (0)

# The control at (1.5, 3.5), as built: 106 of 106 cells equal 28a's checkpoint by float.hex
