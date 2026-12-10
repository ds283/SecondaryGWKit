# levin-phase-floor 09, Part A — the measurement, on the Mac Studio (a planned stop at G4)

- **Subject:** prompt 09 §2:
  - Q-A: the row's absolute bound, by candidate (a), (b) and (c), at record level (A-rec) and by replay (A-run);
  - Q-B: the row-level flag, F1–F5 (B-rec), and the cancelling rows' remedy;
  - Q-C: references for `numeric_quad` (C-ref).

  Ray-free, no lock, on the Mac Studio (mps026298), reading 09's certified copy of A3 v2 (Part 0) and 08's census
  only.
- **Commit:** none here; the records are copied back and committed on the laptop.
  - Tree: worktree `SecondaryGWKit-lpf09-9380f80`, detached at `9380f808` (code 08c's `659558a6`), status empty
    throughout.
  - Main checkout: `handover-remedial` at `48b93a2c`, not moved.
- **Result:** §2.5's four tables are complete (`out/tables_09.md`). Every replay at 08's settings equals 08's census:
  - the F2 replay, 6,960 of 6,960 units by hex;
  - the A-run's baseline, 858 of 858 units.

  No stop condition was met. Three C-ref rows are unusable, which is the limit, not over it.

  The cancelling rows' remedy ran at the divisor the user chose (C_sum). The prompt's premise that C_sum bounds the
  factor needed is false on 26 rows at 1e-7 and 38 at 1e-8 (`issues.md` A-2). Of those, 0 and 1 meet rtol·|total|
  after the remedy. Of the rows C_sum does bound, 263 of 374 (1e-7) and 156 of 226 (1e-8) meet; on the rest te fell
  by less than C_sum (`issues.md` A-6). 20 rows' totals stop converging, and 18 of those meet anyway.

  Part A recommends nothing; G4 is the orchestrator's.

## What shipped

All under `var/levin-phase-floor-09/measurement/`:

- **`state/`:**
  - `rules_09.md`, the rules, fixed before any draw, run or reading;
  - the two seeds;
  - the saved selections: `selection_cref_09.json`, `units_nq_09.json`, `sample_arun_09.json`,
    `units_remedy_09.json` and `remedy_div_09.json`;
  - `remedy_decision_09.txt`, the user's words, as relayed;
  - `census_scan_09.jsonl`, one read-only pass over the census;
  - `rows.json`, copied from Part D;
  - each registered run's plan, purpose and scope.
- **`scripts/`, new in 09:**
  - selection: `select_nq_09.py`, `select_arun_09.py`, `select_remedy_09.py`;
  - replay: `nq_replay_09.py`, the F2 replay with `full_output` and C-ref's references;
  - analysis: `arec_09.py`, `cref_09.py`, `brec_09.py`, `arun_09.py`, `remedy_09.py`, `remedy_detail_09.py`;
  - running: `plan_09.py`, `project_remedy_09.py`;
  - output and provenance: `tables_09.py`, `prov_09.py`.

  `compare_09.py` is Part D's `compare_d.py`, changed in its imports only.
- **`scripts/h/`:** Part D's harness, copied. Six files are changed where marked "prompt 09" (diffs in
  `out/harness_diffs/`):
  - `worker.py` gains three pass-throughs:
    - (b) or (c) on the atol share;
    - rtol divided by a per-unit divisor, for the remedy;
    - `quad` with `full_output`, its value and error returned unchanged.

    With no 09 key set, they change nothing.
  - `run_units_d.py` passes `--atol-variant-09` and `--rtol-div-09` through to the worker.
  - `launch_d.py`, `run_d.py`, `prov.py` and `refs_common.py` change in their paths, prompt number and copy
    directory only.
- **`out/`:**
  - `cmd/`, every command's output, numbered;
  - `runs/` (a-nq, a-run-base, a-run-b, a-run-c, a-remedy);
  - `analysis/` (A-rec, C-ref, B-rec, A-run, the remedy, the projection);
  - `smoke/`;
  - `harness_diffs/`;
  - `tables_09.md`, §2.5's tables.
- **Registered runs:**
  - `levin-phase-floor-09-a-nq-20261209T200514`, done;
  - `levin-phase-floor-09-a-run-20261209T201343`, done;
  - `levin-phase-floor-09-a-remedy-20261210T043616`, done.

## Predictions and verdicts

The prompt fixes the tables, not predictions. Its scored rules:

| Rule (prompt §2, §6) | Scored on | Verdict |
|---|---|---|
| Every replay at 08's settings equals 08's census bit for bit before any variant runs | F2: `out/cmd/a-nq/nq_replay_09.txt` (6,960 of 6,960); A-run baseline: `out/compare_a-run-base.json` (858 of 858), with `stop_on_fail` ahead of (b) and (c) | **holds** |
| The F2 replay with `full_output` equals 08's value and abserr | as above, every sub-interval and the row's `numeric_quad`, by hex | **holds** |
| Projections first; none beyond 24 h without reporting | Part A's total was reported to the laptop session before the runs: about 12.5 h nominal, at most 21 h pessimistic. Per run: a-nq 1,200 s projected (438 s actual); A-run 32,800 s (29,946 s); the remedy 9,686 s (10,254 s). The remedy was reported from the census timings as 3.3 h nominal / 6.6 h pessimistic. Before launch it was refined from the A-run base to 9,686 s / 19,372 s (2.7 h / 5.4 h), lower, so not re-sent | **holds** |
| C-ref: no more than a few rows whose two rules disagree beyond the declared error | 3 rows (`rules_09.md` §5: more than three is a stop) | **holds, at the limit** |
| Seeds written before each draw; selections saved before any solve | `state/seed_*.txt` and the selections, 0444, times in `out/cmd/` | **holds** |
| §2.5's four tables | `out/tables_09.md` | **complete** |

## Deviations from the prompt

1. **The bands.** `IMPLEMENTATION CHOICE`. The prompt's "z_response band" is not defined. Seven bands by s =
   1 + z_response, B1–B7 (`rules_09.md` §1), each mapped onto the census's low/mid/seam.
2. **(c) applied to group calls only, as the prompt says; (c′) added.** `IMPLEMENTATION CHOICE`. (c′) is the same
   with `numeric_quad`'s share removed too. It is tabulated beside (c) at record level, so that the reading of "group
   calls" does not decide table 1. It was not replayed.
3. **(c)'s guard in the replay is `sys.float_info.min`.** `IMPLEMENTATION CHOICE`. At record level the guard is the
   call's own share where v = 0. The request is the same whenever v ≠ 0. No replayed group call returned v = 0.
4. **The C-ref control: d = 0 exactly, stratified 26 R0 / 23 with a group call.** `IMPLEMENTATION CHOICE`. This is
   the literal reading of "rows that do not move", with the movers' split.
5. **"More than a few" unusable C-ref rows read as more than three.** `IMPLEMENTATION CHOICE`, fixed in
   `rules_09.md` §5 before the run and given in the dispatch brief.
6. **A referenced call's reference is the first entry carrying a value in `refs_d.json`.** `IMPLEMENTATION CHOICE`.
   Where a call has several, all are listed in `arun_09.json`. 20 of the 46 referenced calls in the sample have
   more than one source, and every one's sources agree exactly.
7. **A referenced row** is one where every group call has a value reference and `numeric_quad` is absent or a usable
   C-ref row. `IMPLEMENTATION CHOICE`; the prompt does not define it.

   So every referenced census row is an R0 C-ref row. No row with a group call has references for all its calls.
8. **F3 in the A-run under each run's own A_row** (the atol shares as passed). `IMPLEMENTATION CHOICE`. This scores
   each candidate by its own bound.
9. **The F2 replay covers the 6,960 units with a `numeric_quad` sub-interval, not all 18,560.**
   `STRUCTURALLY REQUIRED`: a row without one has no `quad` call to replay; F2 = F1 there.
10. **The remedy's divisor is C_sum.** `STRUCTURALLY REQUIRED`, decided by the user: *"Yes, go with C_sum and the
    separate table"* (`state/remedy_decision_09.txt`).

    The prompt asks for a replay "at that tighter rtol", the factor F_need, which C_sum is said to bound. On 64
    rows it does not, and F_need reaches 2.4×10⁵, so the factor to use was not settled by the prompt. The rows
    with F_need > C_sum are tabulated apart (table 3.5).
11. **The cost factors 1.5× (nominal) and 3× (pessimistic)** on the measured baseline for the remedy's projection.
    `IMPLEMENTATION CHOICE`. The A-run showed per-unit cost barely moves between 1e-7 and 1e-8.
12. **Five workers.** `IMPLEMENTATION CHOICE`, within the brief's six (`rules_09.md` §7).
13. **`arun_09.py` first run from the records directory, not the worktree.** `UNINTENDED DRIFT`. It was re-run from
    the worktree and its output overwritten. Only the header's `script` path differed, relative against absolute;
    the calls file is byte-equal (`verification.md` §5).
14. **`remedy_detail_09.py` and tables 3.4′–3.4‴, added after the remedy ran.** `IMPLEMENTATION CHOICE`. The
    remedy left 181 rows with F_need ≤ C_sum failing and 20 totals unconverged, which `remedy_09.py`'s tallies
    count but do not explain. The new script reads `remedy_09.json` and the base replay only. It adds per-band
    counts, how far te fell against 1/C_sum, and the convergence before and after. `tables_09.py` gained the three
    tables and was re-run; the change inserts them and changes nothing else but a line of its docstring.

## Verification performed

See `verification.md`:

- the gates before any run;
- the smoke tests;
- the F2 replay equal to the census;
- the A-run baseline equal to the census, as a stage gate ahead of the variants;
- A-rec and B-rec counts against the prompt's and Part D's numbers;
- (c)'s refine count reconciled with D-atol's;
- the remedy's divisor checked equal to C_sum;
- the copy re-hashed after Part A.

## Observations not acted on

- **The analytic flag.** F5 (F1 and the analytic flag) differs from F1 on 1,205 rows at 1e-7 and 1,212 at 1e-8
  (table 3): rows where every group call converged and the analytic route did not. Today's `total_converged` does
  not see them. Counted, as the prompt asks; nothing else.
- **R0 rows are F1-true by default** (2,489 per rtol). Every referenced row that is not honest is one of them
  (`issues.md` A-1).
- **Analytic calls.** No candidate changes an analytic call's request, and no analytic call changed in the A-run:
  107,416 calls at record level per rtol; 7,232 and 5,000 replayed.
- **Cost (table 2.5):** (b) is cheaper than the baseline in B1–B4 (group elapsed 0.76–0.96×); (c) is dearer in
  every band (1.01–2.14×).

  The A-run baseline took 1.56× its projection: 10,168 s against 6,500 s, with 5 workers. The census's per-unit
  timings under-predict a 5-worker run on this host.

## State handed on

- §2.5's tables (`out/tables_09.md`), `issues.md` (A-1 to A-6) and these records, for G4.
- The copy at `var/levin-phase-floor-09/a3v2_copy/`, re-hashed after Part A, **not retired**.
- No Ray process; no lock taken; nothing written to A3 v2, 06's copy directory, the worktree or the main checkout
  outside `var/levin-phase-floor-09/` and the three run directories.
- `KEPT_ON_MAC_STUDIO.txt` (pickles, files over 2 MB, and every file of the three run directories, kept) and
  `SHA256SUMS_copyback.txt` (every other records file, to copy back), written last by `scripts/kept_09.py`, on the
  Mac Studio, before copy-back (prompt §7).
