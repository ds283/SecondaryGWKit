# levin-phase-floor 07d, the census's stop check: calls newly unconverged against 07c's census

<!-- levin-phase-floor 07d: the census's stop check, descriptive (Z1's counts, converged against 07c, the newly unconverged calls, cost) -->
<!-- written 2026-11-26T11:58:38Z on mps026298.phys.susx.ac.uk -->
<!-- script stop3_07d.py sha256 311c560a5ea02ac1f009d0ce5dc32989cbac1986b2c45228234c8077514fbd7c -->
<!-- tree h: /Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7 HEAD 80804e750add041405155ffda31b1d5bb7fa4346 (status --short: empty) -->
<!-- main checkout: /Users/ds283/Documents/Code/SecondaryGWKit HEAD 28ebaf0743e0555fb2c4512ce714884005a60eff (status --short: empty) -->
<!-- input out/stop3/compare_census_calls.calls.jsonl sha256 097f7183845d7d9984d04582d147ecded9b859ca8ecf845cdbd561e0168be350 -->
<!-- input /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/census/out/census_projection.json sha256 1a3ad8d701ec0227d407d51321a3c48d77ed7c0ab285a95e78af37c853d9362d -->

10 calls, by rtol and kind: {'1e-7|group': 1, '1e-8|group': 9}; by the carrying stopped leaf: {'no stopped leaf': 9, 'Clenshaw-Curtis trusted': 1}. Share = the stopped leaf's e' as returned over the call's abserr.

| call (unit, kind, index) | label | abserr / request | CC solves / route changes / noise set / resampled | stops / stopped leaves / counted | regions 07d / 07c | depth 07d / 07c | abserr / 07c's | past the sum | carrying stopped leaf: route, trust before, depth, r, share | its declared resolution, delta1, residual |
|---|---|---|---|---|---|---|---|---|---|---|
| h-1e-7-0-14051 group #6 | G-q-r | 1.914 | 1928/216/1668/0 | 0/0/5 | 592 / 371 | 15 / 15 | 1.917 | False | no stopped leaf |  |
| h-1e-8-0-12660 group #0 | G | 1.54 | 753/1/433/0 | 0/0/0 | 166 / 78 | 12 / 7 | 1.578 | False | no stopped leaf |  |
| h-1e-8-0-12720 group #4 | G+q-r | 1.001 | 582/72/479/0 | 0/0/2 | 103 / 167 | 12 / 14 | 1.01 | False | no stopped leaf |  |
| h-1e-8-0-12858 group #0 | G | 1.497 | 737/1/430/0 | 0/0/0 | 162 / 79 | 9 / 7 | 1.583 | False | no stopped leaf |  |
| h-1e-8-0-14051 group #6 | G-q-r | 1.913 | 1928/216/1668/0 | 0/0/5 | 591 / 371 | 15 / 15 | 1.916 | False | no stopped leaf |  |
| h-1e-8-0-14312 group #5 | G-q+r | 1.256 | 3483/267/2896/0 | 0/0/5 | 688 / 293 | 16 / 17 | 1.257 | False | no stopped leaf |  |
| h-1e-8-0-33925 group #0 | G | 1.661 | 757/1/433/0 | 0/0/0 | 167 / 79 | 9 / 7 | 1.764 | False | no stopped leaf |  |
| h-1e-8-1-10926 group #6 | G-q-r | 1 | 162/28/159/0 | 0/0/0 | 26 / 42 | 5 / 10 | 1.163 | False | no stopped leaf |  |
| h-1e-8-1-11248 group #4 | G+q-r | 5.461 | 1891/222/1618/0 | 1/21/6 | 576 / 109 | 16 / 13 | 5.907 | False | Clenshaw-Curtis, trusted, depth 9, r 1, share 0.899 | 2.28e-33, 1.86e-37, 5.97e-37 |
| h-1e-8-3-38017 group #4 | G-q-r | 1 | 370/51/337/0 | 0/0/2 | 83 / 94 | 12 / 13 | 1.024 | False | no stopped leaf |  |
