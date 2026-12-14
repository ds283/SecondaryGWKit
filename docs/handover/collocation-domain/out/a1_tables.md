# a1_tables.md
# script a1_start_depth.py sha256 a7fcd7cfe5a118a3640536e9a15dc0997bb2fe2bcd3b2ec564af72ec5e76ce2d
# imports cd_common.py sha256 fad86c3992abcade0c125effdf98ed8b4897cfec74ea8c5012b536fdfe589981
# imports p2_backgrounds.py sha256 03a0ecc09ea09371b95c00df0c74fa4013dc210fea7abdeab1555b3340e44025
# imports kc_solver.py sha256 e443c9256bb96ffe7649cad643f149f15de2d22472c6dc99bffbca6bb008aabd
# imports ep_common.py sha256 ea27df8dd8b6545045485e7db926570dfe70c27d35bed55f5dc21527e7a74599
# imports s04_Kc.py sha256 50b47e30e7e07335f79b236563dba3a21cad1d72e0b50909d734be404e165a05
# python 3.13.16 numpy 2.2.4 scipy 1.16.3 mpmath 1.3.0

# Addendum 1: the start depth

Written by `a1_start_depth.py`; per-cell lines in `a1_start_depth.txt`. A cell is (model, $k$, sector, start);
each is solved at four settings (degree 24 or 32, tolerance 1e-10 or 1e-11). A cell *fails* at a setting if any
interval is not accepted. Self-convergence is the largest $|\Delta R|$ at $z = 0.1$, $R$ anchored at the start,
between settings that solved; a cell needs at least two.

## Failures and self-convergence, by start

| model | sector | start | $k$ failing at 24:1e-10 | at 24:1e-11 | at any setting | failures outside the top segment | cells with an accepted interval of cond $> 10^6$ | worst accepted cond | worst self-convergence at $z = 0.1$ (rad) | its $k$ |
|---|---|---|---|---|---|---|---|---|---|---|
| LambdaCDM | T | e3 | 0 | 0 | 0 | 0 | 0 | 1e+03 | 1.2e-15 | 2.164e+08 |
| LambdaCDM | T | e4 | 0 | 0 | 0 | 0 | 0 | 9e+01 | 7.1e-16 | 2.164e+08 |
| LambdaCDM | T | e5 | 0 | 0 | 0 | 0 | 0 | 8e+00 | 4.6e-16 | 1.561e+08 |
| LambdaCDM | T | e6 | 0 | 0 | 0 | 0 | 0 | 1e+00 | 4.1e-16 | 1.366e+06 |
| LambdaCDM | T | e7 | 0 | 0 | 0 | 0 | 0 | 1e+00 | 1.4e-16 | 1.160e+06 |
| LambdaCDM | G | e3 | 0 | 0 | 0 | 0 | 0 | 4e+02 | 1.5e-15 | 1.561e+08 |
| LambdaCDM | G | e4 | 0 | 0 | 0 | 0 | 0 | 2e+01 | 9.7e-16 | 5.943e+06 |
| LambdaCDM | G | e5 | 0 | 0 | 0 | 0 | 0 | 3e+00 | 5.9e-16 | 8.366e+05 |
| LambdaCDM | G | e6 | 0 | 0 | 0 | 0 | 0 | 1e+00 | 2.6e-16 | 6.998e+06 |
| LambdaCDM | G | e7 | 0 | 0 | 0 | 0 | 0 | 1e+00 | 1.0e-16 | 9.558e+07 |
| QCD | T | e3 | 12 | 15 | 18 | 2 | 12 | 7e+10 | 4.9e-06 | 2.164e+08 |
| QCD | T | e4 | 2 | 8 | 9 | 0 | 8 | 8e+10 | 3.5e-04 | 1.126e+08 |
| QCD | T | e5 | 1 | 1 | 2 | 0 | 2 | 2e+10 | 2.8e-11 | 4.287e+06 |
| QCD | T | e6 | 1 | 1 | 1 | 0 | 0 | 6e+02 | 5.0e-12 | 1.160e+06 |
| QCD | T | e7 | 1 | 1 | 1 | 0 | 0 | 6e+01 | 1.3e-12 | 8.241e+06 |
| QCD | G | e3 | 6 | 9 | 10 | 0 | 9 | 2e+11 | 1.9e-05 | 9.558e+07 |
| QCD | G | e4 | 1 | 3 | 3 | 0 | 4 | 3e+10 | 5.5e-07 | 1.608e+06 |
| QCD | G | e5 | 0 | 0 | 1 | 0 | 2 | 3e+12 | 5.6e-08 | 2.548e+08 |
| QCD | G | e6 | 0 | 0 | 0 | 0 | 1 | 3e+12 | 1.2e-07 | 9.703e+06 |
| QCD | G | e7 | 0 | 0 | 1 | 0 | 1 | 4e+11 | 1.5e-12 | 1.000e+05 |

## The top segment's span against failure (all starts pooled)

The span is $2(x_{\rm bp} - x_{\rm top})$, the first break point below the start. Cells with no break point below
the start have no top-segment limit and are counted separately. Each entry: cells failing at the setting / cells.

| model | sector | span (rad) | 24:1e-10 | 24:1e-11 | 32:1e-10 | 32:1e-11 | worst self-convergence at $z = 0.1$ among cells solved at two or more settings |
|---|---|---|---|---|---|---|---|
| LambdaCDM | T | no break point below | 0/250 | 0/250 | 0/250 | 0/250 | 1.2e-15 |
| LambdaCDM | G | no break point below | 0/250 | 0/250 | 0/250 | 0/250 | 1.5e-15 |
| QCD | T | no break point below | 0/1 | 0/1 | 0/1 | 0/1 | 1.3e-13 |
| QCD | T | [0, 10) | 8/8 | 8/8 | 8/8 | 8/8 | — |
| QCD | T | [10, 20) | 3/6 | 4/6 | 6/6 | 6/6 | 5.5e-11 |
| QCD | T | [20, 30) | 2/4 | 3/4 | 2/4 | 4/4 | 3.5e-04 |
| QCD | T | [30, 50) | 2/8 | 3/8 | 2/8 | 3/8 | 2.2e-06 |
| QCD | T | [50, 75) | 1/7 | 3/7 | 1/7 | 3/7 | 1.0e-04 |
| QCD | T | [75, 100) | 1/7 | 2/7 | 0/7 | 3/7 | 6.7e-06 |
| QCD | T | [100, 150) | 0/8 | 2/8 | 0/8 | 2/8 | 4.9e-06 |
| QCD | T | [150, 300) | 0/15 | 0/15 | 0/15 | 0/15 | 5.4e-10 |
| QCD | T | [300, inf) | 0/186 | 1/186 | 0/186 | 0/186 | 1.4e-10 |
| QCD | G | no break point below | 0/1 | 0/1 | 0/1 | 0/1 | 1.5e-12 |
| QCD | G | [0, 10) | 3/3 | 3/3 | 3/3 | 3/3 | — |
| QCD | G | [10, 20) | 2/5 | 3/5 | 5/5 | 5/5 | 1.5e-12 |
| QCD | G | [20, 30) | 1/5 | 1/5 | 0/5 | 1/5 | 1.9e-05 |
| QCD | G | [30, 50) | 1/4 | 2/4 | 1/4 | 2/4 | 3.4e-08 |
| QCD | G | [50, 75) | 0/6 | 2/6 | 0/6 | 2/6 | 1.6e-05 |
| QCD | G | [75, 100) | 0/5 | 0/5 | 0/5 | 1/5 | 1.9e-05 |
| QCD | G | [100, 150) | 0/7 | 1/7 | 0/7 | 0/7 | 4.6e-09 |
| QCD | G | [150, 300) | 0/14 | 0/14 | 0/14 | 0/14 | 4.4e-10 |
| QCD | G | [300, inf) | 0/200 | 0/200 | 0/200 | 0/200 | 1.1e-10 |

## A per-$k$ domain rule, applied to these cells

The rule: a $k$ whose top segment spans less than a threshold is set aside (in production its start would move
below that break point). The table counts the $k$ set aside and reads the rest. **The $k$ set aside are not
solved from below their break point here;** this reads only the cells already above.

| model | sector | start | threshold (rad) | $k$ set aside | of the rest: failing at any setting | worst self-convergence at $z = 0.1$ (rad) | worst accepted cond |
|---|---|---|---|---|---|---|---|
| LambdaCDM | T | e3 | 100 | 0 | 0 | 1.2e-15 | 1e+03 |
| LambdaCDM | T | e3 | 150 | 0 | 0 | 1.2e-15 | 1e+03 |
| LambdaCDM | T | e4 | 100 | 0 | 0 | 7.1e-16 | 9e+01 |
| LambdaCDM | T | e4 | 150 | 0 | 0 | 7.1e-16 | 9e+01 |
| LambdaCDM | T | e5 | 100 | 0 | 0 | 4.6e-16 | 8e+00 |
| LambdaCDM | T | e5 | 150 | 0 | 0 | 4.6e-16 | 8e+00 |
| LambdaCDM | T | e6 | 100 | 0 | 0 | 4.1e-16 | 1e+00 |
| LambdaCDM | T | e6 | 150 | 0 | 0 | 4.1e-16 | 1e+00 |
| LambdaCDM | T | e7 | 100 | 0 | 0 | 1.4e-16 | 1e+00 |
| LambdaCDM | T | e7 | 150 | 0 | 0 | 1.4e-16 | 1e+00 |
| LambdaCDM | G | e3 | 100 | 0 | 0 | 1.5e-15 | 4e+02 |
| LambdaCDM | G | e3 | 150 | 0 | 0 | 1.5e-15 | 4e+02 |
| LambdaCDM | G | e4 | 100 | 0 | 0 | 9.7e-16 | 2e+01 |
| LambdaCDM | G | e4 | 150 | 0 | 0 | 9.7e-16 | 2e+01 |
| LambdaCDM | G | e5 | 100 | 0 | 0 | 5.9e-16 | 3e+00 |
| LambdaCDM | G | e5 | 150 | 0 | 0 | 5.9e-16 | 3e+00 |
| LambdaCDM | G | e6 | 100 | 0 | 0 | 2.6e-16 | 1e+00 |
| LambdaCDM | G | e6 | 150 | 0 | 0 | 2.6e-16 | 1e+00 |
| LambdaCDM | G | e7 | 100 | 0 | 0 | 1.0e-16 | 1e+00 |
| LambdaCDM | G | e7 | 150 | 0 | 0 | 1.0e-16 | 1e+00 |
| QCD | T | e3 | 100 | 20 | 3 | 4.9e-06 | 1e+10 |
| QCD | T | e3 | 150 | 24 | 1 | 5.4e-10 | 1e+07 |
| QCD | T | e4 | 100 | 12 | 1 | 4.2e-10 | 1e+09 |
| QCD | T | e4 | 150 | 15 | 0 | 1.9e-10 | 1e+04 |
| QCD | T | e5 | 100 | 5 | 0 | 1.7e-11 | 5e+02 |
| QCD | T | e5 | 150 | 6 | 0 | 1.7e-11 | 2e+02 |
| QCD | T | e6 | 100 | 2 | 0 | 5.0e-12 | 1e+02 |
| QCD | T | e6 | 150 | 2 | 0 | 5.0e-12 | 1e+02 |
| QCD | T | e7 | 100 | 1 | 0 | 1.3e-12 | 6e+01 |
| QCD | T | e7 | 150 | 1 | 0 | 1.3e-12 | 6e+01 |
| QCD | G | e3 | 100 | 15 | 1 | 4.6e-09 | 2e+09 |
| QCD | G | e3 | 150 | 18 | 0 | 4.4e-10 | 5e+05 |
| QCD | G | e4 | 100 | 7 | 0 | 3.4e-10 | 1e+06 |
| QCD | G | e4 | 150 | 10 | 0 | 1.7e-10 | 5e+05 |
| QCD | G | e5 | 100 | 4 | 0 | 8.6e-12 | 3e+02 |
| QCD | G | e5 | 150 | 5 | 0 | 8.6e-12 | 1e+02 |
| QCD | G | e6 | 100 | 1 | 0 | 3.4e-12 | 1e+02 |
| QCD | G | e6 | 150 | 1 | 0 | 3.4e-12 | 1e+02 |
| QCD | G | e7 | 100 | 1 | 0 | 1.5e-12 | 1e+01 |
| QCD | G | e7 | 150 | 1 | 0 | 1.5e-12 | 1e+01 |
