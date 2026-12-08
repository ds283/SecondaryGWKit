# levin-phase-floor 08, the census's stop check: calls newly unconverged against 07d's census

<!-- levin-phase-floor 08: the census's stop check, descriptive (X1's counts, converged against 07d, the newly unconverged calls, cost) -->
<!-- written 2026-12-04T09:43:56Z on mps026298.phys.susx.ac.uk -->
<!-- script stop3_08.py sha256 f6bc6ae54b87cd5ad851a4b761622b1a74f96d6fbaec6fd0faf858c3b77899f9 -->
<!-- tree h: /Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43 HEAD 2fe8c438e754b73642c482762c6b0c369f0c2a59 (status --short: empty) -->
<!-- main checkout: /Users/ds283/Documents/Code/SecondaryGWKit HEAD 28ebaf0743e0555fb2c4512ce714884005a60eff (status --short: empty) -->
<!-- input out/stop3/compare_census_calls.calls.jsonl sha256 f5d4a29b3ad467f3ce52463865a7ab9cff6db9f72a74c1e801f88f689d3dd09a -->
<!-- input /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/census/out/census_projection.json sha256 9867dcc38d51ae71d2c8cb634fe285553361451a07f883a05f0fc029394f3179 -->

7 calls, by rtol and kind: {'1e-8|group': 7}; by the carrying stopped leaf: {'no stopped leaf': 5, 'Levin trusted': 2}. Share = the stopped leaf's e' as returned over the call's abserr.

| call (unit, kind, index) | label | abserr / request | knot checks / values / solves / supplied | stops / stopped leaves / counted | regions 08 / 07d | depth 08 / 07d | abserr / 07d's | past the sum | carrying stopped leaf: route, trust before, depth, r, share | its declared resolution, delta1, residual |
|---|---|---|---|---|---|---|---|---|---|---|
| h-1e-8-0-2281 group #2 | G+q-r | 1 | 33/27/1345/True | 0/0/2 | 57 / 57 | 9 / 9 | 1.097 | False | no stopped leaf |  |
| h-1e-8-0-2281 group #3 | G-q+r | 1 | 33/27/1345/True | 0/0/2 | 57 / 57 | 9 / 9 | 1.097 | False | no stopped leaf |  |
| h-1e-8-0-34019 group #1 | G+q+r | 1 | 34/24/408/True | 0/0/0 | 113 / 113 | 11 / 11 | 1.002 | False | no stopped leaf |  |
| h-1e-8-0-38941 group #4 | G-q-r | 1.003 | 49/30/1129/True | 1/7/7 | 128 / 128 | 14 / 14 | 1.035 | False | Levin, trusted, depth 4, r 0.424, share 6.68e-05 | 8.18e-40, 4.67e-40, 4.67e-40 |
| h-1e-8-1-35228 group #4 | G+q-r | 1 | 28/19/532/True | 0/0/3 | 46 / 46 | 13 / 13 | 1.021 | False | no stopped leaf |  |
| h-1e-8-3-34155 group #4 | G-q-r | 1.005 | 44/26/485/True | 1/8/6 | 177 / 177 | 12 / 12 | 1.027 | False | Levin, trusted, depth 8, r 0.157, share 8.86e-05 | 5.54e-37, 3.81e-38, 3.81e-38 |
| h-1e-8-3-38797 group #4 | G-q-r | 1.001 | 53/26/1506/True | 0/0/2 | 137 / 138 | 14 / 14 | 1.02 | False | no stopped leaf |  |
