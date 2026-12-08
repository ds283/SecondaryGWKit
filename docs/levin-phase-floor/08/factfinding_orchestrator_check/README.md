# 08 Part D — the laptop orchestrator's checks (note §D.2) and copy-back

Run on 2026-12-08, read-only on the Mac Studio except the re-runs, which the user allowed (*"Yes, run the re-runs, then
copy back and write G3"*) and which wrote only `var/levin-phase-floor-08/factfinding_orchestrator_check/` there. Each
`ck_*.py` ran from stdin on the Mac Studio; its `.out` is what it printed. The scripts are as they ran (`black` list).

| check (note §D.2) | file | result |
|---|---|---|
| 1. scope | (commands in the session) | nothing written outside `factfinding/` and the five `d-*` run directories since Part D started (21:37:48Z); the worktree untouched; the census checkpoint `8817b441…` unchanged; the agent's protected listings before and after equal (204,625 files) |
| 2. D-cap, the population | `ck_recount.py` → `ck_recount.out` | one call with a leaf at `depth_max`, `h-1e-8-0-12783\|group\|4`, read from the census checkpoint |
| 2. D-cap, the agent's records | `ck_cap.py` → `ck_cap.out`, `ck_knots.py` | the agent's cap-20 record equals the census but for timing keys (`knots_08`'s nested `reader_s` the one difference); its caps 22–28 as reported |
| 2. D-cap, re-run | `reruns/` (the worker's outputs, its two region pickles kept on the Mac Studio, SHA-256 `7885bc6a…`, `f1117d59…`), `ck_rerun.py` → `ck_rerun.out` | the cap unit re-run at cap 20 and cap 28 by Part D's harness (`scripts/h/run_units_d.py`) in the worktree at `5034f45b`: at cap 20 all 23 calls equal the census key for key, timing skipped; at cap 28 all 23 equal the agent's `d-cap28`; the cap call unconverged at 2.572 of its request, depth 22, no leaf at the cap |
| 3. D-atol | `ck_recount.out` (`atol`) and the module | the code reading matches `AdaptiveLevin/levin_quadrature.py` (no per-region `local_atol`; `max(atol, rtol·\|V\|)` at lines 5702, 5839, 5845, 6131) and `QuadSourceIntegral.py` 821, 1057; all eight record-level counts at both rtols equal the agent's |
| 4. D-conv | `ck_recount.out` (`unconverged`, `rows`) | the 20 unconverged calls; rows with `total_converged` false 1 and 17; rows with `total_abserr > rtol·\|total\|` 6,183 and 7,704; the classes, by the agent's rule fixed before the run, 1 / 8, 1, 1, 9; five calls classed by hand from their fields, as the table classes them |
| 5. D-rtol | `ck_recount.out` (`rtol_rows`, `rtol_sample`), `ck_rtol.py` → `ck_rtol.out`, `sample_rows.json`, `agent_rows.json` | median 0, p99 0.278, max 26.35, 49 rows over 1; 20 rows drawn with seed 20261209, each \|T7 − T8\|/e7 recomputed exactly equal to the agent's; 213 referenced pairs with explicit references re-scored from the checkpoint, all honest at both rtols (the other 99 of the agent's 312 hold Part C's ratios only) |

**The copy-back** (`../laptop_rechecks/partD/`): every file of `factfinding/` and the five `d-*` run directories hashed on
the Mac Studio (574 files) and classified against the agent's `KEPT_ON_MAC_STUDIO.txt` (42 files, 840.9 MB): 179 records
copied into `../factfinding/`, 25 run files into the laptop's `var/runs/`, all equal after the copy and after placing;
328 files git already held, listed.
