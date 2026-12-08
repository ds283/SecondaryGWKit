# D-atol (prompt 08 §10.2): does the length-share atol branch ever decide?

Rules: `state/rules_d.md` §2.


## 1. The code reading (tree 5034f45b, code 51ed6f69)

- The per-region acceptance test with a length-share `local_atol` (prompts 05 to 06c) is gone: `AdaptiveLevin/levin_quadrature.py` docstrings at lines 4662–4664 and 6788–6793 record its removal; `relerr` is diagnostic only (lines 5130, 5171, 6609).
- What is left is one request per call, `max(atol, rtol·|V|)`, formed at four sites in `_adaptive_levin`: the split clause (5702; its second test at 5733), the running stop and its e′ test (5839–5841), the check pass and the node-limited test (5845, 5846, 5858), and the final budget (6131: `converged = budget_met and num_untrusted == 0 and num_guard_at_depth_max_returned == 0`).
- Each call's `atol` is a share formed in `ComputeTargets/QuadSourceIntegral.py`: by log-length (`atol*log_width/total_log_width`, line 821) and by group (`atol/len(groups)`, line 1057); `rtol` is passed unchanged. Values and abserrs are scaled by `1 + z_response` after the call, so the share is in unscaled units (the effective absolute bound on a row is (1+z)·Σ atol_i; D-conv.md).

## 2. Record level, every census call


| rtol | kind | calls | atol the larger term | abserr ≤ rtol·\|v\| | atol decides convergence | of them converged | over request | atol/(rtol·\|v\|) 0/50/90/100% |
|---|---|---|---|---|---|---|---|---|
| 1e-7 | analytic | 107416 | 0 | 107416 | 0 | 0 | 0 | 1.88e-18 / 1.34e-13 / 1.62e-11 / 6.14e-08 |
| 1e-7 | group | 37325 | 28430 | 24144 | 13180 | 13180 | 1 | 2.98e-07 / 233 / 4.89e+05 / 4.35e+09 |
| 1e-8 | analytic | 107416 | 0 | 107416 | 0 | 0 | 0 | 1.88e-17 / 1.34e-12 / 1.62e-10 / 6.14e-07 |
| 1e-8 | group | 37325 | 31551 | 11354 | 25952 | 25952 | 19 | 2.98e-06 / 2.33e+03 / 4.89e+06 / 4.35e+10 |

Referenced calls where atol decides: {"n": 210, "n_honest": 210, "max_ratio": 0.11627446160543271, "dishonest": []}.

By band and group (`decides convergence`, group calls): see `out/analysis/analysis_d.json` `d_atol_records.decides_by_band_group`.


## 3. Mid-loop: the instrumented replay (`d-atol`, 100 units)

Calls instrumented: 2,112; instrument failures: 0; every unit equals the census (`out/compare_d-atol.json`). Final-budget comparison differs iff record level decides: 2,112 of 2,112.


| rtol | kind | calls | (a) atol never the larger term | (b) larger, decides nothing | (c) atol decides a comparison | of (c), record level also decides |
|---|---|---|---|---|---|---|
| 1e-7 | analytic | 776 | 776 | 0 | 0 | 0 |
| 1e-7 | group | 289 | 89 | 72 | 128 | 93 |
| 1e-8 | analytic | 768 | 768 | 0 | 0 | 0 |
| 1e-8 | group | 279 | 56 | 6 | 217 | 187 |

In full, with where the deciding comparison falls (calls where only the final budget differs: 0):

| rtol | kind | class | where | record-level decides | calls |
|---|---|---|---|---|---|
| 1e-7 | analytic | a never the larger term | - | record_level=False | 776 |
| 1e-7 | group | a never the larger term | - | record_level=False | 89 |
| 1e-7 | group | b larger, decides nothing | - | record_level=False | 72 |
| 1e-7 | group | c decides a comparison | a comparison before the end | record_level=False | 35 |
| 1e-7 | group | c decides a comparison | a comparison before the end | record_level=True | 93 |
| 1e-8 | analytic | a never the larger term | - | record_level=False | 768 |
| 1e-8 | group | a never the larger term | - | record_level=False | 56 |
| 1e-8 | group | b larger, decides nothing | - | record_level=False | 6 |
| 1e-8 | group | c decides a comparison | a comparison before the end | record_level=False | 30 |
| 1e-8 | group | c decides a comparison | a comparison before the end | record_level=True | 187 |

Per site (sums over the calls' passes):


| rtol | kind | site | count | n |
|---|---|---|---|---|
| 1e-7 | analytic | check | n | 16891 |
| 1e-7 | analytic | final | n | 776 |
| 1e-7 | analytic | running | n | 17505 |
| 1e-7 | analytic | split | n | 8687 |
| 1e-7 | group | check | differs_eprime | 4877 |
| 1e-7 | group | check | differs_node | 4877 |
| 1e-7 | group | check | n | 25158 |
| 1e-7 | group | check | n_atol_larger | 17979 |
| 1e-7 | group | final | differs_budget | 93 |
| 1e-7 | group | final | n | 289 |
| 1e-7 | group | final | n_atol_larger | 200 |
| 1e-7 | group | running | differs_eprime | 4877 |
| 1e-7 | group | running | differs_stop | 4877 |
| 1e-7 | group | running | n | 26225 |
| 1e-7 | group | running | n_atol_larger | 18358 |
| 1e-7 | group | split | differs_first | 494 |
| 1e-7 | group | split | n | 3001 |
| 1e-7 | group | split | n_atol_larger | 2021 |
| 1e-8 | analytic | check | n | 17626 |
| 1e-8 | analytic | final | n | 768 |
| 1e-8 | analytic | running | n | 18701 |
| 1e-8 | analytic | split | n | 9942 |
| 1e-8 | group | check | differs_eprime | 15460 |
| 1e-8 | group | check | differs_node | 15460 |
| 1e-8 | group | check | n | 22690 |
| 1e-8 | group | check | n_atol_larger | 17801 |
| 1e-8 | group | final | differs_budget | 187 |
| 1e-8 | group | final | n | 279 |
| 1e-8 | group | final | n_atol_larger | 223 |
| 1e-8 | group | running | differs_eprime | 15460 |
| 1e-8 | group | running | differs_stop | 15460 |
| 1e-8 | group | running | n | 24026 |
| 1e-8 | group | running | n_atol_larger | 18099 |
| 1e-8 | group | split | differs_first | 1465 |
| 1e-8 | group | split | n | 2597 |
| 1e-8 | group | split | n_atol_larger | 1802 |

---
Generated by `scripts/tables_d.py` from:
- `out/analysis/analysis_d.json` sha256 `ec6bf426756425a70211b5f4777dd52ae7aad028516f818ee12efe59ad0cc2b2`
- `out/analysis/rows_atol_d.json` sha256 `bb945a77e0770e07cda887bd7c3406ff389e8536b60fafefdb37111f1e8be854`
- `out/analysis/rows_atol_d_all.json` sha256 `622d121dd46e8ced749378603de80242d80c784234197bfadc0ab2d136ca7917`
- `out/post/cap_d.json` sha256 `6d37fbf7dd705065b924435b3aca135e8787d26f9ab8e1f1909a4928d35838f2`
- `out/post/atol_d.json` sha256 `e9100f6c4f4e781279107fa505c71f3e05d26b9a34cec5f0f4aad5f0aa3521a1`
- `scripts/tables_d.py` sha256 `44accb1c396e1f16cceb81e5c8173ef160897b6d26d59c6ae8801f8eb21317c7`
