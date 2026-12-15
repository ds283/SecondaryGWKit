# Log 21 — The exact-phase adapter

**Prompt:** prompts/handover/21-the-exact-phase-adapter.md, read at the dispatch SHA `ded999fe9`.
**Commit:** none (dispatch rule). The orchestrator commits after review.
**Model:** Claude Opus 5.5, in a Claude Code session on the laptop, as a dispatched sub-agent.
- **The worktree.** `../SecondaryGWKit-handover-21`, on `handover-21-adapter` at
  `ded999fe9799fcb7afee7a953f4d0b39124558ee`. `HEAD` was the same at the start and at the end.
- **The context** was compacted once, after `rules.md`, the module and `ea_common.py` were written and before any
  script read the JSON. Nothing was lost from the records.

**Date:** 2026-12-15, about 13:00–14:35 UTC.
**Result:** COMPLETE WITH DEVIATIONS. No stop condition arose.
- **The record.** [`docs/handover/EXACT-PHASE-ADAPTER.md`](../../../docs/handover/EXACT-PHASE-ADAPTER.md) answers
  Q1–Q8 in its §1.
- **What was not acted on** is in
  [`docs/handover/exact-phase-adapter/issues.md`](../../../docs/handover/exact-phase-adapter/issues.md).
- **Not touched:** `IMPLEMENTATION_STATE.md`, `docs/OPEN_ISSUES.md`, the orchestrator README, `Collocation/`, the
  harness copies, the main checkout, and `../SecondaryGWKit-handover-14`.

## Recorded before any script read prompt 19's numbers

**`docs/handover/exact-phase-adapter/state/rules.md`**, written 2026-12-15 13:35:06 UTC:
- **mtime** epoch 1797341706;
- **SHA-256** `73883abdf2b943b73ebc82b2367e1b294223bcb17c60a718bf1623a079a41014`, unchanged since.

**Its order against the reads.** The scripts were created after it (birth times: `decomposition.py` 13:40:52,
`ea_common.py` 13:41:18, `test_thresholds.py` 13:49:08, `production_comparison.py` 13:51:09, `cost.py` 13:52:26). The
first process to open `p3_option_d_shard*of5.json` was the decomposition's first trial run, after 13:41. The one
earlier scratch script (`explore1.py`, 13:38) timed `model_bundle`, `k_facts` and `numeric_run` and read no JSON.

**Two slips in it, not edited** (it is not edited after the first read):
- it names the settings `24:1e-11` and `32:1e-10`; the JSON's keys are `24:1e-11:1e-11` and `32:1e-10:1e-10`, the
  same settings (deviation 10);
- §5 lists what is reported; the record adds a comparison with prompt 19's own per-cell figures (deviation 9).

## Timeline (UTC)

- **About 13:00–13:35: dispatch, reading and `rules.md`.** The Gate re-checked; the prompt, its §1 list and the
  harness read; `rules.md` written at 13:35:06.
- **13:35–13:41: the module** `ComputeTargets/exact_phase.py`, and `ea_common.py`. (Context compacted here.)
- **About 13:41–13:50: the decomposition, on trial into the scratch directory.** Four trial runs on C2 failed in
  the scripts or at the model's label (deviations 10–12); the fifth, on QCD $T$'s three cells, was bit for bit, and
  then all ten.
- **13:45–13:57: the tests and the other scripts.** `exact_phase_standin.py`, `test_exact_phase.py`,
  `test_thresholds.py`, `production_comparison.py`, `cost.py`; trial runs into scratch; the footprint measured; the
  cap's comment written.
- **13:57–14:07: the runs of record**, the module final (SHA-256 `4039f640…`). The decomposition and the production
  comparison's five shards ran together; then the cost's five shards alone, then its extras alone, then the summaries
  and `test_thresholds.py`. Two re-runs (deviation 13).
- **14:07–14:09: the mutations of record**, in a scratch copy of the tree, deleted afterwards.
- **14:09: the after suites.** `ComputeTargets` in the background; the other seven one after another.
- **14:10–14:35:** the record, `issues.md`, this log, and the last suite result.

## What shipped

Nothing is committed. `git status --short` at the end:

```
?? ComputeTargets/exact_phase.py
?? ComputeTargets/tests/exact_phase_standin.py
?? ComputeTargets/tests/test_exact_phase.py
?? docs/handover/EXACT-PHASE-ADAPTER.md
?? docs/handover/exact-phase-adapter/
?? prompts/handover/logs/21-the-exact-phase-adapter.md
```

**Code and scripts** (black-clean). SHA-256 at the end:

| file | SHA-256 |
|---|---|
| `ComputeTargets/exact_phase.py` | `4039f64098b1058d68a32469f6387b0211e4a85c89cb6a6998bf328be214aff8` |
| `ComputeTargets/tests/test_exact_phase.py` | `7074711613d62a2d2f79e63d3b1a94bc329d19e828ebb563ff7f4494e6e7f42f` |
| `ComputeTargets/tests/exact_phase_standin.py` | `6ff5a0f77560070ebc41a94f234d04597e50c14edc10b515c0075c65563e35ef` |
| `docs/handover/exact-phase-adapter/scripts/ea_common.py` | `ca69acdd4bc0974e882ee0ab1eb7fb3223c750f7098bc2adb495e7a7188ed336` |
| `docs/handover/exact-phase-adapter/scripts/decomposition.py` | `752533227767165bcd60a93ac9f282d599a7620977df1468b46ab008be604501` |
| `docs/handover/exact-phase-adapter/scripts/production_comparison.py` | `8acf94b2167cf03bd002200172c7c1ee472acd5debe379e0ae41d70974afa7ea` |
| `docs/handover/exact-phase-adapter/scripts/cost.py` | `95dd4d3853111bd967f55fbcc6c1e24be79d6347f03eb5078c7d5ee2b5a17a8c` |
| `docs/handover/exact-phase-adapter/scripts/test_thresholds.py` | `c94cf665312c3c404b8d3b6dc73b28bf694094eb23613501a1bb4efb230e0c9a` |
| `docs/handover/exact-phase-adapter/state/rules.md` | `73883abdf2b943b73ebc82b2367e1b294223bcb17c60a718bf1623a079a41014` |

Every one of the 15 outputs under `out/` names its own script's SHA-256 above, `ea_common.py`'s and
`exact_phase.py`'s, `git HEAD ded999fe9…` with `tree dirty: True`, each harness copy's and `Collocation/`'s. The
`Collocation/` SHA-256s are log 20's.

**Also:** `docs/handover/EXACT-PHASE-ADAPTER.md`, `issues.md`, and this log.

## The Gate

- **The checkout.** `git status --short` was empty at dispatch, and `HEAD` the dispatch SHA.
- **The registry.** `./venv/bin/python -m runregistrykit list`, run read-only in the main checkout: 131 runs, 129
  finished, 2 unknown, none running or stale.
- **`ComputeTargets/exact_phase.py` did not exist.** `grep -rn "exact_phase" --include='*.py' .` outside `docs/` and
  `prompts/` found only `ComputeTargets/tests/test_phase_groups.py:1257,1385-1387`, a stand-in method
  `with_exact_phase`: a substring match, not the module.
- **The JSON.** 600 cells, 200 at $n = 5$ (50 per model and sector), every one with both settings
  `24:1e-11:1e-11` and `32:1e-10:1e-10`. Checked after `rules.md` was written.
- **The live control** of §2.8: 10 of 10 cells equal the JSON in every field (below).
- **The eight roots at the dispatch SHA,** the orchestrator's counts in this worktree (re-checked in the scratch
  directory's `suites-before/`):

| root | tests |
|---|---|
| `AdaptiveLevin` | 171 OK |
| `Collocation` | 26 OK |
| `ComputeTargets` | 795, 1 failure: the known flake `test_tk_wkb_phase.TestCost.test_wall_time_per_object` |
| `CosmologyModels` | 39 OK |
| `LiouvilleGreen` | 156 OK (1 skipped) |
| `ObjectFactories` | 285 OK |
| `RunDrivers` | 127 OK (1 skipped) |
| `tools` | 64 OK |

## Deviations from the prompt

1. **What `side` means at a standoff edge.** `IMPLEMENTATION CHOICE`. $u-\sigma$ belongs to the piece below and
   $u+\sigma$ to the piece above. `side=None` is therefore never ambiguous there; asking for the other side raises
   `ValueError`, naming the $t$ to read instead. At a $K_c$ join `None` means `"lo"`, the harness's default.
2. **On a moved junction, $u_b - 2\sigma$ is not a $K$ stop.** `STRUCTURALLY REQUIRED`. It lies below
   $t_j = u_b - \sigma$, in $K_c$'s part, and is read from $K_c$.
3. **The refusal names the model by the caller's `store_id` only.** `STRUCTURALLY REQUIRED`. A `BackgroundModel`'s own
   `store_id` raises until the datastore has set it (found by the first decomposition trial, deviation 11). Without
   an id the note says "of type X (no store id given)".
4. **`build_exact_phase` takes `stops=`,** for the decomposition only. `IMPLEMENTATION CHOICE`. It replaces the stop set
   with the given stops, united with $t_j$ and $t_{\rm top}$; nothing in production passes it, and
   `cached_exact_phase` does not expose it, nor `refuse`.
5. **The live control uses the `prod` and `tight` numerical runs only.** `IMPLEMENTATION CHOICE`, fixed in
   `rules.md` §3. The `tightest` level and production's $\rho$ enter no reading compared.
6. **The production comparison takes `stop`, `num_stop` and `num_stop_tight` from the JSON's $z$**, $G$'s `stop` too.
   `IMPLEMENTATION CHOICE`, fixed in `rules.md` §4: rebuilding $G$'s stop needs `k_facts`, which runs the numerical
   $T$. Every point's $t$ equals `log1p` of the JSON's $z$ (0 ulps).
7. **The R2 figure's source.** `IMPLEMENTATION CHOICE`, to match the source. The prompt attributes "wrong in one where
   every interval was accepted" to HYBRID-BREAKPOINTS §5.3; that cell is in §5.1. The comment cites §5.1
   (`issues.md` item 3).
8. **The junction-depth comment carries $G$'s figure as well.** `IMPLEMENTATION CHOICE`. The prompt gives "up to
   $2.16\times10^{-4}$ rad" ($T$). The comment adds $G$'s $6.89\times10^{-5}$, and the sums that show $T$'s difference
   absorbed ($4.8\times10^{-8}$) and $G$'s not ($1.03\times10^{-4}$), all HYBRID-BREAKPOINTS §7.2.
9. **The cost record adds two comparisons** `rules.md` §5 does not list. `IMPLEMENTATION CHOICE`.
   - **`q_rest` calls alone**, the nearer unit to prompt 19's $Q$ evaluations.
   - **The adapter against prompt 19's own per-cell figures** ($Q$ evaluations, wall, $K$ steps with and without its
     reading stops). These explain why the wall ratios are above prompt 19's (`issues.md` item 1).
10. **`rules.md` names the settings by a shorter key.** `UNINTENDED DRIFT`, in naming only. It writes `24:1e-11` and
    `32:1e-10`; the JSON's keys carry the $K$ tolerance too. The scripts use the JSON's keys; the settings are the
    same.
11. **A decomposition trial raised in the adapter**, at `_model_label` reading `model.store_id`.
    `UNINTENDED DRIFT`, found and fixed before any run of record (deviation 3).
12. **The other trial failures were in the scripts, not the adapter.** `IMPLEMENTATION CHOICE` as to the fixes.
    - **The first** looked the setting up by `rules.md`'s short key (deviation 10).
    - **The second** compared types as well as `float.hex`, so the harness's `np.float64` failed against the JSON's
      `float` of the same value. It now compares `float.hex`, and booleans as booleans.
    - **The fourth** compared the adapter's `states`, which hold $t_j$'s $K_c$ state too, with the harness's $K$
      states. It now compares $K$'s own states.
    With these fixed, QCD $T$'s three cells were bit for bit, and then all ten. No fix touched the adapter's
    arithmetic.
13. **Two re-runs of record.** `IMPLEMENTATION CHOICE`.
    - **The production comparison's shards**, after its summary counted $K_c$ readings as short integrations. A
      `from` field (`K_c`, `K stop`, `short integration`) was added and the shards re-run. The structural and
      bar results were the same: 200 of 200, none over.
    - **The cost's shards**, after the summary gained deviation 9's comparisons, so that every output names the final
      script. Timing noise only: for example LambdaCDM $T$'s median wall ratio 3.11 at first, 2.86 in the record.
14. **The test stand-in attaches absolute constants to its tables.** `STRUCTURALLY REQUIRED`. `ep_common.ConstWModel`'s
    `tau` and `cs_tau` tables start at zero; the junction rule needs absolute $x$. `exact_phase_standin.ConstWModel`
    shifts each by its closed form at the grid's top node (`CumulativeTable.shifted`, as `compute_background` attaches
    `tau_init`). $x(z_{e5})$ then equals the closed form to 1 ulp.
15. **The coefficient tests use a second stand-in** with varying $w$ and $\epsilon$. `IMPLEMENTATION CHOICE`. At
    constant $w$ the $w'$ term of $(\ln\alpha_{\rm lead})'$ and the variation of `friction` would go untested.
16. **`RADAU_FAILED` is reached by a `q_rest` that is NaN above a $t$ in $K$'s band.** `IMPLEMENTATION CHOICE`, a
    stand-in built to fail as the prompt allows, simpler here than `Blowup`.

## Verification performed

**The D8 comments: every figure against its source.**

| figure in the comment | source | check |
|---|---|---|
| 18 of 50 $T$ $k$ fail at some setting from $e^3$; 2 still fail from $e^5$ | COLLOCATION-DOMAIN.md §10.1 | ✓ |
| a top segment under 10 rad failed at every setting; from 150 rad, 1 of 415 cells failed | COLLOCATION-DOMAIN.md §10.2 | ✓ |
| the 150-rad rule; 6 $T$ and 5 $G$ of QCD's 50 $k$ moved at $n = 5$ | HYBRID-PHASE.md §1, §4 | ✓; the JSON agrees (11 moved) |
| R1's ripple 1.4–5.8e-4 | HYBRID-BREAKPOINTS.md §5.4 (1.38–5.82e-4) | ✓ |
| the consumers alias up to 2.4e-4 of the envelope | HYBRID-BREAKPOINTS.md §1 (Q6), §8 (2.40e-4, $dT/dz$ on QCD) | ✓ |
| R2 available in 12 of 163 | HYBRID-BREAKPOINTS.md §5.3 | ✓ |
| R2 wrong where every interval was accepted: $T$, $k = 2.5478\times10^8$, 423× | HYBRID-BREAKPOINTS.md §5.1 | ✓ (deviation 7) |
| $R$ across depths: up to 2.16e-4 rad ($T$), 6.89e-5 ($G$) | HYBRID-BREAKPOINTS.md §7.2 (and §1) | ✓ |
| $T$ absorbed to 4.8e-8 rad; $G$'s sum 1.03e-4 | HYBRID-BREAKPOINTS.md §7.2 | ✓ |
| the bars' basis: $\alpha$ 2.9e-10, $R$ 1.29e-10 ($T$); 3.8e-10, 1.41e-10 ($G$) | HYBRID-BREAKPOINTS.md §7.2 (in `rules.md`) | ✓ |
| 0.226 MB per cache entry | `out/cost_extras.txt` | ✓ |

The slugs are the board's in full: `[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]`,
`[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`,
`[19-the-phase-differs-across-junction-depths-where-a-break-point-changes-side]`. The basis comments also cite
`[20-a-null-point-shifts-ks-states-above-it-by-the-standoff]` (the test's null-point threshold).

**The basis of `Y_GUESS_*`:** prompt 16's `docs/handover/exact-phase/terms.md` §1 ($y_0 = -\ln 2$ where
$Q_z \le A/4$); prompt 17 copied it with no other basis. **`DECADES_SLACK`:** no basis recorded (`issues.md` item 2).

**No literal point or standoff.** Every float literal in `exact_phase.py` is a §2.1 setting, a named constant with its
basis, or an exact coefficient of the equations (1, 2, 3, 1/2, 1/4, 3/2, and 2 in the span's definition). Points come
only from `_cosmology_break_points`; the standoff only from `BREAK_POINT_STANDOFF`.

**Q1, the decomposition** (`out/decomposition.txt`). The sample, all at $n = 5$; **moved** junctions in bold:

| # | cell | why | live control | adapter (harness operators and stops) |
|---|---|---|---|---|
| 1 | **QCD $T$ 3.6405e6** | C1; the smallest moved $T$ | 100/100 | bit for bit |
| 2 | QCD $T$ 2.1637e8 | C2 | 110/110 | bit for bit |
| 3 | **QCD $G$ 3.6405e6** | $G$ at C1's $k$; the smallest moved $G$ | 100/100 | bit for bit |
| 4 | QCD $G$ 2.1637e8 | $G$ at C2's $k$ | 110/110 | bit for bit |
| 5–8 | LambdaCDM $T$, $G$ at 3.6405e6 and 2.1637e8 | | 80/80 each | bit for bit |
| 9 | **QCD $T$ 3e8** | the largest moved $T$ | 110/110 | bit for bit |
| 10 | **QCD $G$ 3e8** | the largest moved $G$ | 110/110 | bit for bit |

768 of 768 reading fields identical, and every $K$ state (78–167 a cell), junction, segment list, interval list,
attempt count, step count and crossing. No difference needed investigating.

**Q2–Q4, the production comparison** (`out/production_comparison_summary.txt`). 200 cells; structural facts
identical in 200; 1,832 readings, none over its bar. Worst per model and sector, against the bars of $10^{-9}$:

| | $\alpha$ | $p$ | $R$ (rad) | $d\ln M/dz$ |
|---|---|---|---|---|
| LambdaCDM $T$ | 8.8e-14 | 1.3e-12 | 6.2e-14 | 5.4e-13 |
| LambdaCDM $G$ | 3.8e-13 | 2.7e-12 | 3.0e-13 | 2.5e-12 |
| QCD $T$ | 5.6e-13 | 7.4e-12 | 4.0e-13 | 1.8e-12 |
| QCD $G$ | 8.0e-12 | 1.25e-10 | 4.2e-12 | 6.2e-11 |

Cells and points, and each cell's self-convergence, are in the record's §4.

**The test thresholds** (`out/test_thresholds.txt`). Every end-to-end threshold is above its worst error by 13.9× or
more and at least 15.6× `scipy.special`'s own error against the 40-digit reference at the same points. Against the
40-digit reference the adapter is off by at most 2.5e-16 / 3.4e-16 ($y$ / $R$) below the junction and
2.3e-14 / 3.9e-14 above. The null-point threshold, 1e-11, is 6.0× the measured 1.67e-12.

**The new tests:** 26, in 3.7 s, no Ray, no store.

**Each test seen to fail on a mutation.** Each mutation was applied to `ComputeTargets/exact_phase.py` in a scratch
copy of the tree (outside the repository and `var/`, deleted afterwards), and the module's tests run there. The run
of record is against the final module.

| mutation | tests that failed |
|---|---|
| M1 `alpha_lead` off by 1e-14 relative | `test_alpha_lead_squared_is_s2_A` (FAIL) |
| M2 `q_rest` subtracts 1/2, not 1/4 | `test_q_rest_is_s2_C_minus_a_quarter`, `TestEndToEnd.test_T`, `test_G` (FAIL) |
| M3 `dln_alpha_lead` drops the 2 in $s\,w'/(2w)$ | `test_dln_alpha_lead_is_the_slope_of_ln_alpha_lead` (FAIL) |
| M4 `friction` ($T$) drops the −1 | `test_friction_is_the_numerical_rhs_coefficient` (FAIL) |
| M5 $K$ starts from $K_c$'s $R$ at $t_j$ plus 1e-11 | `TestEndToEnd.test_T`, `test_G`, `test_a_point_spanning_less_…` (FAIL) |
| M6 the junction rule at 1000 rad, not `JUNCTION_SPAN` | `test_a_point_spanning_more_than_150_rad_…`, `test_changing_the_declaration_…` (FAIL) |
| M7 the moved junction's crossing removed (no `restart_across`) | `test_a_point_spanning_less_moves_it_and_the_adapter_crosses_it` (FAIL) |
| M8 the standoff 1e3 × `BREAK_POINT_STANDOFF` | `test_readings_agree_with_and_without_the_points` (FAIL) |
| M9 the $\pm2\sigma$ side stops omitted | `test_the_stop_set_holds_the_side_samples`, `test_changing_the_declaration_…` (FAIL) |
| M10 $u-\sigma$ readable from the side above | `test_side_at_the_standoff_edges` (FAIL) |
| M11 no refusal of a read inside a gap | `test_a_read_inside_the_gap_raises` (FAIL) |
| M12 the declaration ignored (`_cosmology_break_points(None, …)`) | `test_changing_the_declaration_…`, `test_readings_agree_…` (FAIL); 4 junction and null-point tests (ERROR) |
| M13 a literal point when the cosmology declares none | `test_a_cosmology_that_declares_nothing_gives_no_points`, `TestEndToEnd` ×2 (FAIL) |
| M14 short integrations stored, and started from the nearest state below | `test_readings_do_not_depend_on_the_order`, `test_a_short_integration_does_not_join_the_stop_set` (FAIL) |
| M15 short integrations stored (started from the stop below) | `test_a_short_integration_does_not_join_the_stop_set` (FAIL) |
| M16 the cache never stores | all 5 `TestCache` tests (ERROR: `KeyError` at `move_to_end`) |
| M17 the key omits the settings | `test_store_id_k_sector_and_setting_each_miss` (FAIL) |
| M26 the key omits the store id | `test_store_id_k_sector_and_setting_each_miss`, `test_the_cap_evicts_the_least_recently_used` (FAIL) |
| M18 the weak-reference guard serves any object | `test_the_weakref_guard_refuses_another_object_with_the_same_id` (FAIL) |
| M19 a hit does not refresh recency | `test_the_cap_evicts_the_least_recently_used` (FAIL) |
| M20 the cache builds on every other grid node | `test_a_cached_phase_reads_as_a_fresh_build` (FAIL) |
| M21 $K_c$'s refusal not noted | `test_max_depth`, `test_strict_test` (FAIL) |
| M22 $K_c$ does not refuse (a failed solve cached) | `test_max_depth`, `test_strict_test` (FAIL) |
| M23 $K$ does not refuse (a failed solve cached) | `test_radau_failed`, `test_step_cap` (FAIL) |
| M24 $K$'s refusal not noted | `test_radau_failed`, `test_step_cap` (FAIL) |
| M25 no domain check | `test_reads_outside_the_domain_raise` (FAIL) |

All 26 tests fail on at least one mutation. One test was strengthened after the first mutation round: the
scheduling test now reads two off-stop points in the same stop interval, without which M14 would not have changed a
value.

**The suites after:**

| root | tests |
|---|---|
| `AdaptiveLevin` | 171 OK |
| `Collocation` | 26 OK |
| `ComputeTargets` | 821 OK (795 + the 26 new; 1,380 s; the known flake passed this time) |
| `CosmologyModels` | 39 OK |
| `LiouvilleGreen` | 156 OK (1 skipped) |
| `ObjectFactories` | 285 OK |
| `RunDrivers` | 127 OK (1 skipped) |
| `tools` | 64 OK |

**`black --check`** is clean on the three code files and the five scripts.

**Acceptance item 8.** `grep -rn "exact_phase" --include='*.py' .` outside `docs/`, `prompts/` and
`ComputeTargets/tests/` finds only `ComputeTargets/exact_phase.py`.

**Acceptance item 10.** `git diff --stat ded999fe9 -- Collocation docs/handover/hybrid-breakpoints` is empty. No
`__pycache__` is under `docs/handover/`.

**No Ray, no store, no lock.** Nothing was written outside the worktree except the scratch directory.

## The review: commands to re-run

```bash
# one decomposition cell (a moved junction; printed, not written)
PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase-adapter/scripts/decomposition.py --model QCD --k 3.0e8 --sector G
# the whole decomposition (rewrites out/decomposition.{json,txt}; about 80 s)
PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase-adapter/scripts/decomposition.py
# one production shard into a scratch directory (about 30 s), then compare its reading columns with out/
PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase-adapter/scripts/production_comparison.py --shard 0 --nshards 5 --out <scratch>
# the tests
PYTHONPATH=. ./venv/bin/python -m unittest ComputeTargets.tests.test_exact_phase
```

**What the re-runs give.** The decomposition and the production comparison are deterministic apart from the build
wall column and the provenance header. The cost's walls are not.

## Observations not acted on

In `docs/handover/exact-phase-adapter/issues.md`:
1. The fixed stop set makes the adapter cost more than prompt 19's run: 4.1× the residual table over the 200 cells.
2. `DECADES_SLACK` has no recorded basis.
3. Prompt 21 §2.7 cites §5.3 for a figure in §5.1.
4. The closest reading to its bar is $p$ at QCD $G$, 8× below it, at the solution's own resolution.

## State handed to the next prompt

**Prompt 22** builds $T_k$'s WKB object on `cached_exact_phase` and `ExactPhase.read`/`read_t`, with
`exact_phase_settings()` in its key. Nothing in production calls the adapter yet. The record's §6 lists what it
inherits.
