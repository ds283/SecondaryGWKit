# levin-phase-floor 09 Part A: the rules, fixed before any draw or run (prompt 09 sections 2.1-2.5)

Written 2026-12-09 on the Mac Studio, before any sample draw, any Part A run, and any A-rec, B-rec or C-ref reading.
Every definition below is the prompt's where it gives one; where it does not, the choice is marked **choice** and is
logged as a deviation. Nothing here recommends anything.

## 0. Inputs (read only)

- 08's census: `var/runs/levin-phase-floor-08-census-20261202T184219`, checkpoint `8817b441…`; its 150 files equal
  `docs/levin-phase-floor/08/census/out/census_run_files.sha256` (Part 0's gate, `copy_records/out/00_gate_census_rundir.txt`).
- Part D's index `var/levin-phase-floor-08/factfinding/state/index/` (`calls.jsonl`, `rows.jsonl`, `leaves.json`, equal to
  Part D's `KEPT_ON_MAC_STUDIO.txt`), its `out/analysis/rows_atol_d_all.json` (the rows classes R0-R4, `C_sum`, `s`),
  `out/analysis/rtol_pairs_d.json` (D-rtol's d/e7) and `state/refs_d.json` (the census calls' references, refs7/refs8
  and Part C's x4 sources). `state/rows.json` (aa523d28…) copied into this records' `state/`.
- The census pickles' `result_full` (`numeric_quad_subintervals`, `partition`), each record SHA-checked.
- The store: 09's certified copy `var/levin-phase-floor-09/a3v2_copy/` (Part 0), read only.

## 1. Units, scale and bands

- A unit is (rtol, row), named `h-<rtol>-<shard>-<serial>` as the census names it. rtol 1e-7 and 1e-8.
- `s = 1.0 + float(z_response)`, the row's `z_response` from rows.json; production forms its scale as
  `1.0 + get_z(z_response)`. Every replayed call's `s` is recorded (worker `v09`) and checked equal by hex.
- **Bands (choice).** The prompt's "z_response band" is not defined. Seven bands by `s`: B1 `s < 1e1`, B2 `1e1 <= s < 1e3`,
  B3 `1e3 <= s < 1e5`, B4 `1e5 <= s < 1e8`, B5 `1e8 <= s < 1e10`, B6 `1e10 <= s < 1e12`, B7 `s >= 1e12`. B1 is the
  census's `low`, B2+B3 its `mid`, B4-B7 its `seam`; every table also gives the census band. **The top band is B7.**
- Kinds: `group` (a phase-group Levin call), `analytic` (a Levin call of the analytic route), `numeric_quad` (one
  `numeric_quad_integral` sub-interval, one scipy `quad` call).

## 2. A-rec (section 2.1), every unit, no replay

Per call, in the call's own (unscaled) units: `v`, `e` its recorded value and abserr (group and analytic: Part D's
`calls.jsonl`; numeric_quad: the F2 replay's unscaled `simple_quadrature` value and abserr, which section 4 requires to
equal the census's scaled record bit for bit once scaled), `a_i` its atol share as passed (group: the record's `atol`;
numeric_quad: the F2 replay's recorded `atol`; analytic: the row's atol, not a share), `r` its rtol. Exact rationals
(`fractions.Fraction`) throughout.

- **(a) as now:** `req_a = max(a_i, r |v|)`. The row's absolute request in stored units is `A_row(a) = s * sum_i a_i`
  over its group and numeric_quad calls (= `s * atol`, the shares summing to the row's atol). Tabulated by band against
  `te = total_abserr` and `r |T|`: te <= r|T|; r|T| < te <= A_row(a); te > max(A_row(a), r|T|).
- **(b) shares in stored units:** `req_b = max(a_i / s, r |v|)` for group and numeric_quad calls. `A_row(b) = sum_i a_i`.
- **(c) no absolute share on group calls:** `req_c = r |v|` for a group call (`a_i` only where `v == 0`, the guard);
  numeric_quad unchanged (`req_a`), as the prompt names group calls only. `A_row(c) = s * sum_{numeric_quad} a_i`.
  **(c', choice, record level only):** (c) with numeric_quad's share removed too, tabulated beside (c) so that the
  reading of "group calls" does not decide the table.
- Analytic calls are not shares: unchanged under every candidate. (Part D: atol is never their larger term.)
- Per call and candidate X: **request changes** iff `req_X != req_a`; **meets** iff `e <= req_X`; a call whose
  request changes and which does not meet is one X **would refine further**. A unit is **moved** by X iff any of its
  calls' requests changes, and **would refine** iff any call would refine. Counted by rtol, band and kind.

## 3. A-run (section 2.2)

- **The sample**, drawn with the seed in `state/seed_arun_09.txt` (written before the draw), from A-rec's per-unit
  flags: strata (rtol, band, moved_b, moved_c); from each stratum `min(4, n)` units by `random.Random(seed).sample`
  over the stratum's units in census order, strata taken in sorted order. Added: every unit of Part D's class R2 in B7,
  up to 40 per rtol (if more, drawn with the same generator, continued); and every unit of a cancelling row (Part D's
  class R3a: 400 at 1e-7, 264 at 1e-8). The union is saved (`state/sample_arun_09.json`) before any run.
- **The runs** (registered, detached; at most 5 workers, section 7): first the whole sample at 08's settings (no
  variant), compared with the census by `compare_09.py` (Part D's compare: status, result but compute_time, every call
  summary but timing keys, every returned leaf array by dtype, shape and bytes, chase_07c). **Every unit must be equal,
  or the run stops** (prompt section 6). Then the sample under (b), then under (c) (worker spec `atol_variant_09`).
- **Per call:** value, abserr, converged, num_regions, max_depth and `elapsed` against the baseline (08's settings);
  **per row:** total, total_abserr and the F-flags of section 4. Cost: the sum of call `elapsed` and the unit `wall_s`
  against the baseline's; units over the census's 300 s budget are reported as such.
- **References:** every replayed call with an entry in Part D's `refs_d.json` that carries a reference value is scored
  `|v - ref| / abserr` at baseline, (b) and (c) (honest iff <= 1); ratio-only entries are reported for the baseline only.

## 4. B-rec (section 2.3)

On every unit of the census, and on A-run's units under each candidate:
- **F1** the AND of the group calls' `converged` (the stored `total_converged`; True where there is no group call).
- **F2** F1 and every numeric_quad sub-interval's quad returned with no message (ier = 0), from the F2 replay: every unit
  with a numeric_quad sub-interval at both rtols (the census pickles say which), `quad` called with `full_output=1`.
  **Every F2 replay must equal the census's numeric_quad sub-intervals and the row's numeric_quad by hex, or the run
  stops** (prompt section 6). A message other than "the maximum number of subdivisions" (ier 1) is reported by its text.
- **F3** `te <= max(A_row(X), r |T|)` for X = a, b, c (section 2's A_row), in stored units.
- **F4** F1 and F2 and F3(X), per X.
- **F5** whether the analytic flag (the census record's `analytic_06h.h.converged`, the row's
  `metadata["analytic"]["converged"]`) differs from F1: rows where F1 ∧ analytic differs from F1.
- Counted false by rtol, band and Part D's rows class (R0-R4). **Honesty on referenced rows:** a row is referenced iff
  every group call of the unit has a reference value (section 3) and its numeric_quad part is zero or has a C-ref
  reference (section 5); then `T_ref = s * sum ref_i + numeric_quad reference (scaled)`, honest iff
  `|T - T_ref| <= te`. Reported per flag: rows marked true and honest, true and not honest.
- **The cancelling rows** (R3a): `F_need = te / (r |T|)` and `C_sum` per row, tabulated. **The remedy replay** (rtol of
  every group and numeric_quad call divided by a per-row divisor; worker `rtol_div_09`): **its divisor is not settled by
  the prompt; it waits for the laptop session's answer** (proposed `C_sum`; alternatives `F_need`, or the larger). It runs
  last, at 08's atol (a), after its cost is projected and reported.

## 5. C-ref (section 2.4)

- **The rows:** D-rtol's 49 rows with d/e7 > 1 (`rtol_pairs_d.json`), and a control of 49 seam rows that do not move
  (**choice:** d = 0 exactly, the literal reading), with a numeric_quad sub-interval, stratified as the 49 are: 26 with no
  group call (R0) and 23 with one; drawn with the seed in `state/seed_cref_09.txt`, written before the draw, by
  `random.Random(seed).sample` over each stratum's rows in rows.json order. Saved before any solve.
- **The reference,** in the 1e-7 unit's replay, after production's call, on the same integrand object the row's quad
  was given: R1 = scipy `quad(f, a, b, epsabs=0, epsrel=1e-13, limit=10000, full_output=1)`; R2 = composite
  Gauss-Legendre, 32 nodes per panel, 2^j panels, j = 4..15, stopped as `nq_replay_09.py` states; reference value R1's,
  error `E_ref = max(R1 error, |R1 - R2|, R2's |I_j - I_{j-1}|)`. The 1e-8 unit's integrand is shown to be the same by its
  nine-point fingerprint (hex) and its (a, b).
- **Usable** for scoring a stored value iff `|R1 - R2| <= e` (that rtol's declared error, unscaled); otherwise reported,
  not used. More than three rows unusable is a stop (prompt section 6, "more than a few").
- **Scored:** `|v - ref| / e` at 1e-7 and at 1e-8 (honest iff <= 1), which of the two values is nearer `ref`, and
  whether quad reached its limit (ier 1) at production settings, per sub-interval and per row.

## 6. Stops (prompt section 6, Part A)

A baseline replay not equal to the census; a projection beyond 24 h before running; an F2 replay not equal to the
census; more than three C-ref rows whose two rules disagree beyond the declared error judged. Each is reported, not
worked around.

## 7. Workers

At most 5 worker processes at once (the dispatch brief: at most six, fewer if the load leaves fewer than six cores free;
at 19:55Z the 1-minute load was 3.5–4.5 on 10 cores, other projects' sessions live).
