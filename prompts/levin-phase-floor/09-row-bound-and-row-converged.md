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

**Amended:** 2026-12-10, at G4, on the user's answer (§8).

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

**G4 was answered on 2026-12-10. Part B is §8.2, which this section's rules govern.**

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

### 8.1 At G4, 2026-12-10: the user's answer

The orchestrator wrote G4 up as the board's §2.5, with the evidence of Part A and a recommendation apart. The user
accepted the recommendation as given: *"Yes, I accept all those recommendations."* So:

- **Q-A: (a).** A row's absolute bound stays what it is. Each call's `atol` is a share of `DEFAULT_QUADRATURE_ATOL`
  formed in the integral's unscaled units, so a row's stored bound is $A_{\rm row} = (1+z_{\rm response})\sum_i
  {\rm atol}_i$, over the phase-group Levin calls and the `numeric_quad` sub-intervals. **No call's request changes.**
  What changes is that the code and its comments state the bound, and stop saying that `rtol` binds.
- **Q-B: (c).** `total_converged` stays F1, as 08a–08c documented it. Two new stored columns carry the rest:
  `numeric_quad_converged`, from scipy's own report, and `total_within_request`, the row's total against
  $\max({\rm rtol}\,|{\rm total}|, A_{\rm row})$ (Part A's F2 without F1, and F3 (a)). The analytic route's flag (F5)
  enters none of them, and its documentation is corrected.
- **The cancelling rows: (a), report.** `total_within_request` marks them. Nothing is re-requested.
- **Q-C: (a), record.** `numeric_quad`'s declared error understates its error at the seam, by up to about 18× at
  `1e-7`, with a real error of at most about $10^{-6}$ of its value, which `quad` does not report. It is recorded as a
  new issue for a later campaign, off `handover`'s path. 09 does not fix it.
- **Part C** is R35 against R34 only. Nothing moves a computed value, so **there is no census**.

### 8.2 Part B, as amended

Part B runs on the laptop, by a fresh-context Opus subagent, in the main checkout at `HEAD`, Ray-free. It makes one
commit. §3's general rules stand, and this section is what §3 left to G4. **No computed value may change.** Every
row's `total`, `total_abserr`, `total_converged`, `numeric_quad`, `WKB_Levin`, `analytic_rad` and every existing
metadata entry must come out bit-identical to what 08's code gives. Part C certifies this.

1. **`numeric_quad`'s report** (`Quadrature/simple_quadrature.py`, `_quadrature_quad_impl`).
   - Call `quad` with `full_output=1` and keep, per integrand, whether it returned a message (`ier` > 0) and the
     message's text.
   - Return them in the result dict beside `"value"` and `"abserr"`, under keys of the agent's choosing, and
     document them.
   - Value and error must not change. Part A's F2 replay re-ran `quad` with `full_output` on all 6,960 census
     units that call it, and every value and `abserr` equalled the census.
   - With `full_output` set, scipy returns its warning instead of emitting it. Emit it as before, as an
     `IntegrationWarning` with the same text, so that nothing that reads warnings today loses it.
   - The `solve_ivp` method and `_three_bessel_quad`'s use of this function change in nothing else.
2. **The two columns** (`ComputeTargets/QuadSourceIntegral.py`, `evaluate_QuadSource_integral`, and
   `ObjectFactories/QuadSourceIntegral.py`).
   - **`numeric_quad_converged`** is True iff no `numeric_quad` sub-interval's `quad` returned a message. A row with
     no `numeric_quad` sub-interval is True by construction, as `total_converged` is for a row with no Levin
     sub-interval, and its docstring says so. Each sub-interval's record in `metadata["numeric_quad"]["subintervals"]`
     gains the message, or `None`.
   - **`total_within_request`** is `total_abserr <= max(rtol * abs(total), A_row)`. Here $A_{\rm row}$ is
     $(1+z_{\rm response})$ times the sum of the `atol` shares actually passed to the phase-group Levin calls and to
     `numeric_quad_integral` (the analytic route's are not in it, because the analytic route is not in `total`).
     - $A_{\rm row}$ is recorded in the row's metadata, under a key of the agent's choosing.
     - It is summed from the shares as passed, not taken to be $(1+z)\,{\rm atol}$.
     - It is the definition of Part A's F3 (a) (`docs/levin-phase-floor/09/measurement/scripts/arec_09.py`,
       `A["a"]` and `F3_a`), which Part A evaluated in exact rational arithmetic. The code evaluates it in
       floating point.
   - Both are stored columns (`sqla.Boolean`, nullable as `total_converged` is), written and read wherever the
     factory writes and reads `total_converged`, with a property on `QuadSourceIntegral` each. A schema change is
     free; nothing is backfilled; no reader of an old store is taught to do without them.
3. **The text.** Each states the conclusion that follows, as the code has it.
   - **`DEFAULT_QUADRATURE_ATOL`'s comment** (`config/defaults.py`).
     - It states that `1e-32` bounds the integral in its unscaled units, the scale it was chosen on.
     - It states that each call's request is a share of it, by log-width across sub-intervals and equally across
       a sub-interval's phase groups, formed before the $1+z_{\rm response}$ scaling.
     - It states that a row's stored absolute bound is therefore $(1+z_{\rm response})\sum_i{\rm atol}_i$, and that
       `total_within_request` tests the row against it.
     - On where `atol` binds, it cites 08's D-atol: the larger term on 28,430 of 37,325 group calls at `1e-7`,
       deciding convergence on 13,180 at `1e-7` and 25,952 at `1e-8`, and never on an analytic call.
     - The sentence in the `rtol` comment above it, *"At atol = 1e-32 rtol is the binding half of the pair"*, is
       corrected to agree. The `rtol` history around it stays.
   - **`docs/TOLERANCE-PROVENANCE.md`** gains a dated paragraph under `DEFAULT_QUADRATURE_ATOL`, in the form of
     the paragraphs already there. It says that the comment now states the row bound, and that standing note 26's
     *"`rtol` is the binding half"* does not hold for group calls at this code (08's D-atol, 09's G4). The earlier
     paragraphs are left as written.
   - **`total_converged`'s docstring:**
     - It keeps what it says F1 is.
     - It states the row bound, in place of *"What absolute bound a row should request is open"*.
     - It points to `numeric_quad_converged` and `total_within_request` for what F1 does not speak for, in place of
       the three issue names. None of those issues is open once 09 lands, and the open
       `[09-abserr-is-a-quadrature-bound]` stays named where it is named today.
     - **The analytic paragraph is corrected.** `metadata["analytic"]["converged"]` is the AND of
       `_three_bessel_quad`'s own test ($|{\rm abserr}| \le \max({\rm atol}, {\rm rtol}|{\rm value}|)$ on the J
       and Y parts) and the analytic Levin calls' flags, over whichever of the two paths a row takes. On 08's
       census it differs from `total_converged` on 1,205 rows at `1e-7` and 1,212 at `1e-8`, by the quad test,
       not the Levin calls (09 Part A, table 3). It is not in `total` and not in any of the three flags.
   - **The comments that describe the shares and the persisted columns:**
     - the block at `QuadSourceIntegral.py`'s `atol_sub` and the block at the result dict each gain the two
       columns;
     - `total_abserr`'s docstring sentence on `total_converged`, `phase_group_Levin_integral`'s `:return:`, and
       `numeric_quad_integral`'s docstring are brought into line with them.
4. **Tests,** in `Quadrature/`'s callers' roots as the code lives (`ComputeTargets/tests`, `ObjectFactories/tests`),
   with no Ray and no store but `StoreFixtures/`. Each runs on a stand-in.
   - `_quadrature_quad_impl` returns the same value and `abserr` with and without the report. It reports a message
     on an integrand that exhausts `limit=100`, and still emits the warning; it reports none on a smooth one.
   - `numeric_quad_converged` is False when one sub-interval reports, and True with none or with no `numeric_quad`
     sub-interval.
   - `total_within_request` is decided by $A_{\rm row}$ on one case and by ${\rm rtol}|{\rm total}|$ on another,
     with the shares summed as passed and scaled once by $1+z_{\rm response}$.
   - The factory writes and reads both columns.

   **Breakages, each caught by a test, each reverted:** (i) the shares not scaled by $1+z_{\rm response}$;
   (ii) $(1+z)\,{\rm atol}$ in place of the shares' sum; (iii) a `quad` message ignored; (iv) `<` for `<=`, on
   a case at the boundary; (v) a column not read back by the factory. The seven roots rise only by the tests added.
5. **Certifying "no value moves" on the laptop,** before Part C:
   - an AST comparison of `ComputeTargets/QuadSourceIntegral.py` and `Quadrature/simple_quadrature.py` at `HEAD`
     and after, with docstrings removed, listing every node that differs; each must be a part of items 1 and 2;
   - and a run of `evaluate_QuadSource_integral` on the stand-ins of the existing QSI tests, before and after,
     showing every existing output equal by `float.hex`.

   Records go under `docs/levin-phase-floor/09/code/`, as 08a's did.

**Stops in Part B** (in addition to §6): a test or a stand-in on which a value or `abserr` changes; a `quad`
whose value or error differs with `full_output`; a place that writes `total_converged` where the two columns cannot
be written beside it without changing a value.

### 8.3 Part C, as amended

**R35 against R34 only.** It runs under the lock on the Mac Studio, after Part B's commit is pushed, by an addendum
to the orchestrator note, as §4 states. **No census.**

**The predictions, fixed here:**
- **(P1)** S0′ holds.
- **(P2)** `tools/store_value_diff.py` finds every value in every table outside `QuadSourceIntegral` bit-identical.
- **(P3)** In `QuadSourceIntegral`, every column that R34 has is bit-identical in R35, metadata included except for
  the keys item 2 adds.
- **(P4)** The only differences are the two new columns and the new metadata keys. Each new column equals its
  definition recomputed in exact rational arithmetic from R35's own stored values. A disagreement is listed with
  its distance from the boundary in ulps.
- **(P5)** `total_converged` stays 864 of 864, as at R34.

R35's counts of `numeric_quad_converged` and `total_within_request` False are tabulated by response band beside
Part A's census figures. They are a record, not a prediction: R35 holds 864 rows, not the census's 9,280.

If `tools/store_value_diff.py` cannot compare a column that one store lacks, Part C reports how it handled the new
columns. This is a records question, not a stop.

**Stops in Part C** (in addition to §6): P1, P2 or P3 failing; a P4 disagreement more than a few ulps from the
boundary.

### 8.4 The issues, ruled at G4

**In the G4 records commit:**
- **Closed:** `[08D-numeric-quad-moves-beyond-its-declared-error-between-rtols]`, on Part A's references: the `1e-8`
  value is nearer on 43 of 46 usable rows, and the understatement is not confined to the rows that move.
- **Opened:** `[09A-numeric-quad-declared-error-understates-at-the-seam]` (Part A's A-1), not assigned, off
  `handover`'s path.
- **Not opened:**
  - A-2 and A-6 record why the remedy is not taken;
  - A-3 (three unusable references) and A-5 (tighter requests unconverge calls) stay in §2.5;
  - A-4 (`quad`'s messages are not recorded) is folded into `numeric_quad_converged`.

**Closed in Part C's records commit, once R35 certifies Part B:**
- `[08D-atol-share-is-formed-in-unscaled-units]`, the bound stated;
- `[08D-total-converged-does-not-speak-for-numeric-quad]`, the column landed;
- `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`, the row test landed.

### 8.5 At Part C's dispatch, 2026-12-12: S0′ and P3–P4 made exact

Written by the orchestrator when Part C was dispatched, on the user's word: *"Yes, push it and dispatch Part C."* It
changes no prediction's conclusion. It says how three of them are checked, where §8.3's wording could not be
checked as it stands.

- **S0′.** R34 was built at `2fe8c438`, whose code is `51ed6f69`'s. Part B's parent is `0f4f04df`.
  - `git diff --stat 2fe8c438 0f4f04df -- . ':!docs' ':!prompts'` lists `AdaptiveLevin/levin_quadrature.py`,
    `ComputeTargets/QuadSourceIntegral.py`, `ComputeTargets/phase_groups.py`,
    `ComputeTargets/tests/test_phase_groups.py` and `CLAUDE.md`. These are 08a–08c's text changes.
  - **So S0′ is the AST form of that diff.** With docstrings removed:
    - three of the four Python files are equal;
    - `levin_quadrature.py` is equal once string constants are masked, and the strings that differ are arguments
      of `ValueError` and `_logger.warning` calls only.

    The orchestrator checked this on the laptop. Part C re-checks it and records it.
- **P3, the volatile kinds.** "Bit-identical" excludes the four volatile kinds that 08's rehearsal classified: timing,
  the job-name label, `rho_reuse` and `parents_digest`. Inside `QuadSourceIntegral` that includes the timing
  entries in a row's metadata. Every other column and metadata entry R34 has is bit-identical in R35.
- **P4, `A_row`.** The stored values cannot rebuild a row's shares, because the sub-intervals' log-widths are not
  stored. Part B's observation 1 found this. So P4 is checked in three parts:
  - **(a)** `total_within_request` equals `total_abserr <= max(rtol * |total|, metadata["A_row"])`. This is
    evaluated in exact rational arithmetic from R35's stored `total`, `total_abserr`, the row's `rtol` and the stored
    `A_row`. It must agree on every row.
  - **(b)** `numeric_quad_converged` equals the AND of `quad_message is None` over the row's
    `metadata["numeric_quad"]["subintervals"]`, and is True with none. It must agree on every row.
  - **(c)** `metadata["A_row"]` lies within a few ulps of $(1+z_{\rm response})\times$`DEFAULT_QUADRATURE_ATOL`,
    because the shares sum to `atol` up to rounding. Each row's distance in ulps is tabulated. A row more than 16
    ulps away is listed, and explained or reported.
- **S1–S4 are not re-scored.** P3's bit-identity with R34 carries R34's verdicts.
- **The readers** run on R35 as they ran on R34. They exit 0 and leave the store unchanged, because R35's schema
  has two new columns.
