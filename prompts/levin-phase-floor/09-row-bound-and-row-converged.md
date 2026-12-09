# Prompt 09 — what a row requests, and what a row's `total_converged` says

**Campaign:** [`README.md`](README.md) · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-09, on the user's decisions:
- **At G3, 2026-12-08** (the board's Decisions, **G3**; §2.4): Q4 (iv) opened
  `[08D-atol-share-is-formed-in-unscaled-units]`, *to decide what absolute bound a row requests*. Q4 (v) put a
  row-level `total_converged` after it. Q5 opened `[08D-numeric-quad-moves-beyond-its-declared-error-between-rtols]`,
  with *references for its 49 rows next*. The user: *"I accept yout recommendations for the G3 questions"*.
- **After 08c, 2026-12-09:** asked whether the campaign was closed, the user put this work before the triage of
  the board's open issues (*"Presumably we should do 08+ before the triage table"*), and asked for it to be
  written (*"Yes, please check the records and then write prompt 09"*).

**Why it is on `handover`'s path.** The answer fixes what every `QuadSourceIntegral` row of the next production
build requests, and what its stored `total_converged` means. `handover` runs that build. None of the board's other
open issues does either.

**Where it runs:** in four parts.
- **Part 0, §1, A3 v2's scratch copy rebuilt:** on the Mac Studio, **only on the user's word**. Part A's replays
  and references need A3 v2's rows. No tree after 06 can open A3 v2 itself, and the copy that every census since
  06 read was retired on 2026-12-09.
- **Part A, §2, the measurement:** on the Mac Studio, Ray-free, with no lock, in a worktree at the dispatch SHA,
  whose code is 08c's (`659558a6`; 08's computation, 08a–08c changing only text). Most of it reads 08's census
  records. The rest replays a sample of census units, and takes references for `numeric_quad`. **It ends at gate
  G4**, where the user chooses the row's absolute bound and the row-level definition of `total_converged` with the
  tables in front of them. The orchestrator writes the choice into §3 and §8 as an amendment.
- **Part B, §3, the code:** on the laptop, by a fresh-context subagent, in the main checkout at `HEAD`. One commit.
- **Part C, §4:** on the Mac Studio, after the code commit is pushed. **Always a rehearsal pair**, R35 against 08's
  R34 (`CLAUDE.md` rule 7). **A census only if G4's choice changes any call's request**, so that the values move;
  a choice that adds only a row-level flag moves no value, and the rehearsal pair certifies it.

**Closes, in its records commit, on the user's word:**
- `[08D-atol-share-is-formed-in-unscaled-units]`, when the bound is chosen and the code and comments state it;
- `[08D-total-converged-does-not-speak-for-numeric-quad]` and
  `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`, when the row-level definition is chosen and
  landed, whether it then speaks for `numeric_quad` and for cancellation, or states that it does not;
- `[08D-numeric-quad-moves-beyond-its-declared-error-between-rtols]`, when the 49 rows are referenced, closed or
  narrowed by what the references show.

**Recommended model:** **Opus**, for every agent.

**Read first:**
1. **The board:** §2.4 (Gate G3) and the Decisions row **G3**; the four §3 entries above, with every narrowing.
2. **08's Part D records,** `docs/levin-phase-floor/08/factfinding/`: `log.md`; `out/tables/D-atol.md`, `D-conv.md`
   and `D-rtol.md`; the scripts `rows_atol_d.py` (its R0–R4 row classes and $C_{\rm sum}$), `index_d.py` (the
   census index's fields), and the d-atol replay harness under `scripts/h/`. **What the census records hold
   decides what Part A can do without a replay.**
3. **08's census records,** `docs/levin-phase-floor/08/census/` and `KEPT_ON_MAC_STUDIO.md`, for the harness and
   for what was kept on the Mac Studio.
4. **The code:**
   - `ComputeTargets/QuadSourceIntegral.py`: how `atol_sub` and `atol_group` are formed and scaled;
     `phase_group_Levin_integral`; `numeric_quad_integral`; how `total`, `total_abserr` and `total_converged` are
     formed; and `total_converged`'s docstring (08a–08c);
   - `Quadrature/simple_quadrature.py`: what scipy's `quad` is asked for, and what it returns to the row;
   - `config/defaults.py`: `DEFAULT_QUADRATURE_ATOL` and `DEFAULT_QUADRATURE_RTOL`, with their comments.
5. **06's copy:** `docs/levin-phase-floor/06/wider/scripts/make_copy.py`, `certify_copy.py` and
   `fingerprint_copy.py`; `docs/levin-phase-floor/08/a3v2_copy_retired/`, whose `01_sha256_before.txt` lists the
   copy's five files by SHA-256.

**Gate (Part 0 and Part A):**
- This prompt's commit is on `origin/handover-remedial`.
- **The laptop:** the main checkout is clean. `runregistrykit list` shows nothing `running` or stale on either
  machine.
- **The code is 08c's:** `git diff --stat 659558a6 <dispatch SHA> -- AdaptiveLevin ComputeTargets LiouvilleGreen
  Quadrature config tools` is empty.
- **On the Mac Studio:**
  - A3 v2 in `var/datastores/` matches its manifest's fingerprint `0e32f24a…`;
  - 08's census run directory `levin-phase-floor-08-census-20261202T184219` and Part D's index
    (`var/levin-phase-floor-08/factfinding/state/index/`) match their SHA-256 in `census/KEPT_ON_MAC_STUDIO.txt` and
    `factfinding/KEPT_ON_MAC_STUDIO.txt`;
  - **the user has said the Mac Studio is free** of other projects' long runs.

---

## 0. What this prompt is

### 0.1 The three questions

- **Q-A, the row's absolute bound.** Each Levin call's `atol` is a share of the row's:
  - by log-width across sub-intervals, `numeric_quad`'s included;
  - then equally across the sub-interval's phase groups.

  The share is formed before value and error are scaled by $1+z_{\rm response}$. So in stored units the row's
  absolute request is $(1+z)\sum_i {\rm atol}_i \le (1+z)\,{\rm atol}$. On 08's census, $1+z$ runs from about 1 to
  about $4\times10^{12}$. The question is what absolute bound a row should request, and in which units.
- **Q-B, a row-level `total_converged`.** Today it is the AND of the phase-group Levin calls' own flags (08a–08c).
  It says nothing about `numeric_quad`, about the row's total against `rtol`, or about the analytic calls, whose flag
  is in `metadata["analytic"]["converged"]`. The question is what a row-level flag should test, once Q-A is decided.
- **Q-C, `numeric_quad`'s 49 rows.** Between `1e-7` and `1e-8`, 49 seam rows move by up to 26.3× 1e-7's declared
  error, and the move is `numeric_quad`'s. No reference has been taken for `numeric_quad`. The question is which
  value is nearer the truth, and whether `numeric_quad`'s declared error can be trusted at these rows.

### 0.2 What is known

- **The basis of `atol = 1e-32` was unscaled from the start.** `config/defaults.py` says 1e-32 replaced 1e-25
  because, at 1e-25, about 58 % of production rows had $|{\rm total}|/(1+z_{\rm response})$ below the floor. That
  is, `atol` was chosen against the unscaled integral.
- **The same comment says `rtol` binds and `atol` does not.** 08's D-atol contradicts this for group calls:
  `atol` is the larger term on 28,430 of 37,325 group calls at `1e-7`, and decides convergence on 13,180 (25,952 at
  `1e-8`). It never decides on an analytic call. The 210 referenced calls where `atol` decides are honest.
- **D-conv:**
  - `total_abserr > rtol·|total|` on 6,183 rows at `1e-7` and 7,704 at `1e-8`, of 9,280;
  - of those, 4,308 and 5,193 are within the scaled `atol` bound;
  - 400 and 264 are rows whose parts cancel ($C_{\rm sum} \ge 2$) with every call within its request;
  - the rest are mostly `numeric_quad`'s error.

  2,489 rows per rtol have no group call, so `total_converged` holds for them by default.
- **`numeric_quad`** is scipy's `quad` with `limit=100` and no `full_output`. It returns a value and an error
  estimate, and no flag. Whether `quad` reached its limit is shown only as a warning, and the row does not record
  it.

### 0.3 What it does not do

- It does not change the Levin driver, `rtol` (G3 Q5 kept `1e-7`), the depth cap, or the analytic route's
  tolerances.
- It does not re-open G3's answers. Q-A and Q-B are what G3 deferred, and Q-C is what G3 asked for next.
- It does not judge the ingredients' error (`[09-abserr-is-a-quadrature-bound]`). References here are references
  for the quadrature of the same integrand.
- **Part A recommends nothing in its own records.** The orchestrator writes G4, with the evidence and a
  recommendation apart, as G3's §2.4 was.

## 1. Part 0 — A3 v2's scratch copy, rebuilt (on the user's word)

**Only on the user's word, given for this step.** Rebuild the copy with 06's `make_copy.py`, run as a record: copied
to Part 0's records and not edited, or changed only in its paths, each change marked. It goes from A3 v2 in
`var/datastores/` into `var/levin-phase-floor-09/a3v2_copy/`, not into 06's directory, whose sidecar is the retired
record.

It is certified in this order, and the first check that holds is the certificate:
1. **Byte for byte:** the five files' SHA-256 equal `docs/levin-phase-floor/08/a3v2_copy_retired/01_sha256_before.txt`.
2. **If not:** 06's `certify_copy.py` passes, and `fingerprint_copy.py` gives `0e32f24a…`. The log records why the
   bytes differ, for example SQLite's version stamp.

If neither holds, stop. The copy gets a sidecar (`store create`), so that it can be retired later through
`store retire`. **It is not retired by this prompt.** Its retirement is the user's, after Part C, or after
`handover`'s next build if that needs it.

## 2. Part A — the measurement, on the Mac Studio, a planned stop

Ray-free, no lock. Records go under `var/levin-phase-floor-09/measurement/`, and are copied back on the laptop as
08's were. **Every replay must equal 08's census record bit for bit** at the code's own settings before any variant
is run; one that does not is a stop.

### 2.1 Q-A at record level (A-rec), no replay

From 08's census records, for every row at both rtols, the candidates' consequences, where the records decide them:
- **(a) As now:** the row's absolute request is ${\rm atol}$ in unscaled units, $(1+z)\,{\rm atol}$ stored. Tabulate
  the row bound this implies against `total_abserr` and `rtol·|total|`, by $z_{\rm response}$ band. This is
  D-conv's R2, re-cut by band.
- **(b) Shares in stored units:** each call's share divided by $1+z_{\rm response}$, so that the row's absolute
  request is ${\rm atol}$ stored. For each call, whether its request changes, and whether its recorded `abserr`
  already meets the new request. Calls that do not meet it are the ones (b) would refine further. Count them, by
  band and kind.
- **(c) No absolute share on group calls**, `rtol` alone against each call's own value, with `atol` kept only as a
  guard against a zero value. The same counts as (b).

The question it answers: how many calls and rows each candidate moves, and where.

### 2.2 Q-A by replay (A-run), on a sample

For candidates (b) and (c), re-run a stratified sample of census units with the candidate as a harness variant:
- **The sample:** by $z_{\rm response}$ band and by whether (b) or (c) changes a call's request, drawn with a seed
  written first. Include every unit of D-conv's R2 class in the top band up to a cap, and the cancelling rows'
  units. Project the cost first; beyond 24 hours, report the projection before running.
- **Per call:** value, `abserr`, `converged`, regions, maximum depth and wall time, against 08's.
- **Per row:** `total`, `total_abserr`, and the row-level candidates of §2.3.
- **References:** where 07d's refs7 or 08's refs8 hold a reference for a replayed call, score the variant against it.

The question it answers: what each candidate costs, what it buys against references, and whether any call it
tightens fails to converge.

### 2.3 Q-B, the row-level flag (B-rec), from the records and A-run

Candidates, each evaluated on every row of 08's census, and on A-run's rows under each Q-A candidate:
- **F1, as now:** the AND of the group calls' flags.
- **F2:** F1, and `numeric_quad` reached its tolerance. scipy's flag is not recorded, so this needs `numeric_quad`
  replayed with `full_output`. That is cheap: replay it on every row, at both rtols, with cost projected first. It
  must equal 08's recorded value and `abserr` bit for bit.
- **F3, a row test:** $\texttt{total\_abserr} \le \max(A_{\rm row}, {\rm rtol}\,|{\rm total}|)$, with $A_{\rm row}$ the
  bound under each Q-A candidate.
- **F4:** F1 ∧ F2 ∧ F3.
- **F5:** whether the analytic calls' flag belongs in it; count the rows where it would differ.

For each candidate: how many rows it marks false, by $z_{\rm response}$ band and by D-conv class; and, on rows
with references, whether a row it marks true is honest.

**The cancelling rows** (400 and 264): for each, the factor by which the calls' `rtol` would have to tighten for
the row to meet `rtol·|total|` ($C_{\rm sum}$ bounds it). Replay those rows' units at that tighter `rtol`, as a
candidate remedy, with cost projected first; report what it costs and whether the rows then meet their test.

### 2.4 Q-C, references for `numeric_quad` (C-ref)

For the 49 rows of D-rtol, and a control of 49 seam rows that do not move, drawn with a seed written first:
- re-integrate each `numeric_quad` sub-interval's own integrand, the same spline the row used, to a reference;
- use scipy's `quad` at far tighter tolerances and a much higher `limit`, and confirm with an independent rule
  whose agreement sets the reference's own error. A reference whose two rules disagree beyond the declared error
  being judged is reported, not used;
- score the stored values at `1e-7` and at `1e-8` against the reference, each against its declared error, and
  record whether `quad` reached its limit at production settings.

The question it answers: which rtol's value is nearer the truth, and whether `numeric_quad`'s declared error covers
its error at these rows.

### 2.5 The tables, fixed before the run

1. A-rec: candidates (a)–(c), calls and rows moved, by band and kind.
2. A-run: the sample, per candidate; cost; outcomes; references.
3. B-rec: F1–F5 per row, by band and class; honesty on referenced rows; the cancelling rows' remedy and its cost.
4. C-ref: the 49 rows and the control, scored at both rtols; `quad`'s limit.

### 2.6 Stop and report

Report to the orchestrator with the tables, every deviation classified, and an `issues.md`. **Part A ends at G4.**
The orchestrator writes G4 on the board, as §2.5 of the board, with the evidence and its recommendation apart.

## 3. Part B — the code, after G4

Written at G4 into this section and §8, as an amendment committed and pushed before Part B. Whatever G4 chooses,
Part B also:
- corrects `DEFAULT_QUADRATURE_ATOL`'s comment so that it states the bound a row requests, in which units, and
  where `atol` binds, from Part A's measurement;
- brings `total_converged`'s docstring (08a–08c) and the persisted-columns comment into line with the chosen
  definition;
- if a new stored column is chosen (for example a `numeric_quad` flag), adds it in the factory and the readers.
  A schema change is free; nothing is backfilled.

**The rules of 08b and 08c's prompts apply to Part B's text.** §1 says what each text must conclude. A detail of
this prompt's that the code contradicts, where correcting it does not change the conclusion, is written as the
code has it and logged as `IMPLEMENTATION CHOICE`. A contradiction of substance is a stop.

## 4. Part C — on the Mac Studio, after the code commit is pushed

- **Rehearsal R35, against R34,** as 08 §5, under the lock: records under `var/levin-phase-floor-09/rehearsal/`;
  slug `r35-09`, `--prompt 09`, `--job-name levin-phase-floor-09`. R34 is
  `var/datastores/levin-phase-floor-08-r34*`, kept. Compared by physical identity with `tools/store_value_diff.py`:
  every value outside the classes G4's choice touches is bit-identical, and the differences in those classes are
  tabulated (`CLAUDE.md` rule 7).
- **A census, only if G4's choice changes any call's request:** 08's harness on the rebuilt copy, with 08's census
  as the "before". Predictions are fixed at G4 in §8: nothing else moves, the chosen definition's counts match
  Part A's, and every referenced call stays honest or unconverged.

## 5. Acceptance

- **Part 0:** the copy is certified by §1's first or second check.
- **Part A:** §2.5's tables complete; every replay at 08's settings equals 08's census record; G4 written up.
- **Part B:** §3 as amended; tests pass and breakages are caught; the seven roots rise only by the tests added.
- **Part C:** R35 against R34 as §4 states; the census's predictions, if it runs.

## 6. Stop conditions — stop and ask

- **Part 0:** the user has not given the word; neither certificate holds.
- **Part A:**
  - a replay at 08's settings that does not equal 08's census record;
  - a projection beyond 24 hours, before running;
  - a `numeric_quad` replay with `full_output` that does not equal 08's recorded value and `abserr`;
  - a C-ref reference whose two rules cannot agree within the declared error being judged, on more than a few rows
    (report them).
- **Part B:** an acceptance test that cannot pass without a change outside §3 as amended; a contradiction of
  substance between §3 and the code.
- **Part C:** S0′ failing; a value outside the touched classes that differs between R34 and R35; a lock held; the
  census's "nothing else moves" failing, before anything else is scored.

## 7. Records

- **Part 0 and Part A:** under `var/levin-phase-floor-09/` on the Mac Studio, copied back to
  `docs/levin-phase-floor/09/` on the laptop, with every file checked by SHA-256 against a list made on the Mac
  Studio first. A `KEPT_ON_MAC_STUDIO` list records what stays.
- **Each part's log** in README §5.1's form: `logs/09-row-bound-and-row-converged.md`, with a section per part.
- **The board:** G4 as §2.5 and a Decisions row; 09's row in §1; §3 and §4 as the issues move, with
  `docs/OPEN_ISSUES.md` in the same commit.
- **One commit per part's records,** and one for the code (Part B).

## 8. Amendments

None yet. G4's choice is written here, with Part B's text and Part C's predictions.
