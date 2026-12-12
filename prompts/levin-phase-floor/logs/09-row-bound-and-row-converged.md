# Log — prompt 09, what a row requests, and what a row's `total_converged` says

Prompt [`09-row-bound-and-row-converged.md`](../09-row-bound-and-row-converged.md); orchestrator note
[`orchestrator/prompt-09.md`](../orchestrator/prompt-09.md). One section per part (prompt §7). Parts 0 and A ran on the
Mac Studio; their own logs, in README §5.1's form, are copied back under `docs/levin-phase-floor/09/` and are the record.
This file points at them and records the orchestrator's part.

## Part 0 and Part A: the Mac Studio record (appended by the orchestrator, 2026-12-10)

- **Dispatch:** 2026-12-09 at 19:20Z, one measuring session in the worktree `SecondaryGWKit-lpf09-9380f80`, detached at
  `9380f808` (code 08c's `659558a6`), on the user's words *"Yes, kill them, push, and dispatch with Part 0"*. Before
  dispatch, on the user's word, the orchestrator ended 11 orphaned processes of another project (KYLoopTransport, a
  multiprocessing pool whose parent had died on 2026-12-07) that held one core.
- **Part 0's log:** `docs/levin-phase-floor/09/copy_records/log.md`. The copy was certified by prompt §1's second check,
  because SQLite's version stamp differs; 3 deviations.
- **Part A's log:** `docs/levin-phase-floor/09/measurement/log.md`. 14 deviations, each classified: 2
  `STRUCTURALLY REQUIRED` (9, the F2 replay's population; 10, the remedy's divisor, the user's choice), 1
  `UNINTENDED DRIFT` (13, a script first run from the records directory, re-run from the worktree with equal output),
  the rest `IMPLEMENTATION CHOICE`.
- **The one question relayed:** the remedy's divisor, because prompt §2.3's "$C_{\rm sum}$ bounds it" was false on some
  rows. The orchestrator recommended $C_{\rm sum}$, with the rows where it fails tabulated apart. The user: *"Yes, go
  with C_sum and the separate table"*. The premise's failure is the orchestrator's error in writing §2.3, recorded as
  Part A's A-2.
- **Runs:** `levin-phase-floor-09-a-nq-20261209T200514` (438 s), `-a-run-20261209T201343` (29,946 s),
  `-a-remedy-20261210T043616` (10,254 s), all finished with exit 0. Their run files are copied to the laptop's
  `var/runs/` and listed with SHA-256 in `docs/levin-phase-floor/09/laptop_rechecks/run_files.sha256`. The remedy's last
  ~17 minutes overlapped another project's job, so its cost is slightly inflated.
- **The review (note §A.3):** `docs/levin-phase-floor/09/orchestrator_check/README.md`. Every read-only recount and every
  re-run agrees with Part A's records. It found three things the agent's report did not:
  - F5's difference from F1 comes from `_three_bessel_quad`'s test, not from the analytic route's Levin calls;
  - a third reference rule flips one control row's verdict (`3-186`) within the reference's own error;
  - 22 scored C-ref values lie within their reference's error of the threshold.

  The re-runs wrote only `var/levin-phase-floor-09/orchestrator_check/` on the Mac Studio, on the user's word: *"Yes, you
  can run them, although another Claude process is running jobs on the Mac Studio."*
- **The copy-back:**
  - 670 files listed by the agent were copied and each checked by SHA-256;
  - 343 are placed under `docs/levin-phase-floor/09/` (`laptop_rechecks/copy_back.sha256`);
  - 327 that git already held byte for byte are listed in `laptop_rechecks/DUPLICATES_IN_GIT.txt`, not duplicated;
  - the scripts are records, left unformatted and added to `CLAUDE.md`'s list.
- **Gate G4** is written up as the board's §2.5. **Kept on the Mac Studio:** the rebuilt copy, live and registered, and the
  files in each record directory's `KEPT_ON_MAC_STUDIO.txt`.

## State handed on (Parts 0 and A)

- G4 awaits the user. Prompt §3 and §8 are written from the answer and pushed before Part B.
- The copy at `var/levin-phase-floor-09/a3v2_copy/` on the Mac Studio is not retired. Retiring it is the user's call
  (prompt §1).
- The worktree `SecondaryGWKit-lpf09-9380f80` remains on the Mac Studio until Part C's dispatch.

## G4: the user's answer (appended by the orchestrator, 2026-12-10)

- **The answer.** On the write-up in the board's §2.5, the user: *"Yes, I accept all those recommendations."* So:
  - Q-A (a): the bound is kept and stated;
  - Q-B (c): two new columns beside `total_converged`;
  - the cancelling rows (a): reported, not re-requested;
  - Q-C (a): the understatement recorded as an issue;
  - Part C: R35 only.

  `a9665611` was pushed on the same word.
- **Written into the prompt** as §8 (§8.1 the answer, §8.2 Part B, §8.3 Part C's predictions P1–P5, §8.4 the
  issues), with a line at the head of §3 pointing to §8.2. Two details of §8.2 are the orchestrator's, written from
  the code and from Part A's scripts, not from the write-up:
  - a row with no `numeric_quad` sub-interval has `numeric_quad_converged` True by construction, as F2's `nq_ok` did;
  - $A_{\rm row}$ is summed from the shares as passed, as `arec_09.py` sums them.
- **Issues** (board §3/§4 and `docs/OPEN_ISSUES.md`, same commit):
  - closed: `[08D-numeric-quad-moves-beyond-its-declared-error-between-rtols]`;
  - opened: `[09A-numeric-quad-declared-error-understates-at-the-seam]`, not assigned;
  - ruled, to close in Part C's records commit: `[08D-atol-share-is-formed-in-unscaled-units]`,
    `[08D-total-converged-does-not-speak-for-numeric-quad]` and
    `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`.

  The index stays at 147.

## State handed on (G4)

- Part B (prompt §8.2) is next, on the laptop, once this commit is pushed.
- Part C (§8.3) follows Part B's push, under the lock on the Mac Studio.
- The rebuilt copy and the Mac Studio worktree stand as above.

## Part B: the code (prompt §3 and §8.2), on the laptop, 2026-12-12

**Subject:** prompt 09 §8.2 items 1–5 under §3's rules, on the laptop, in the main checkout
`/Users/ds283/Documents/Code/SecondaryGWKit`, branch `handover-remedial`, by a fresh-context subagent, Ray-free.
- **Dispatch SHA:** `0f4f04df32ed0c62cd3513bd6ad86eb75fe354ee` (`0f4f04df`), the tree clean. Dispatch blobs:
  `ComputeTargets/QuadSourceIntegral.py` `2dcbd42e…`, `Quadrature/simple_quadrature.py` `3f6f79f7…`.
- **Gate:** `git status --short` empty; `runregistrykit list` at the start, 130 runs, 128 finished, 2 `unknown`
  (pre-registry), nothing `running` or stale. No Ray was started and no store was opened. One run was registered,
  `levin-phase-floor-09-b-standin-after-20261212T183137` (`done`, exit 0), the "after" run of item 5's stand-ins.

**Commit:** the one commit of this section, on `0f4f04df`. Not pushed.

**Result:** items 1–5 done. `numeric_quad`'s `quad` is called with `full_output=1` and its message kept;
`numeric_quad_converged` and `total_within_request` are computed, stored, read back and exposed as properties, with
`metadata["A_row"]`; the text in `config/defaults.py`, `docs/TOLERANCE-PROVENANCE.md` and
`ComputeTargets/QuadSourceIntegral.py` states the row bound. **No computed value moved:** the 99 stand-ins' outputs
are equal by `float.hex` on all 30,716 paths they held before, and the AST comparison lists only the nodes of items 1
and 2. The five breakages, and a sixth, are each caught and reverted. The roots rise by the 16 tests added. No issue
moved; `docs/OPEN_ISSUES.md` untouched (§8.4: Part C's records commit closes the ruled issues).

### What shipped

Line numbers are at the commit.

- **`Quadrature/simple_quadrature.py`** (item 1). `_quadrature_quad_impl` (line 76) calls
  `quad(..., limit=100, full_output=1)` (line 112) and keeps, per integrand, `"quad_message"` (the text, or `None`)
  and `"quad_message_returned"` (`True` iff a message, i.e. `ier` > 0), returned beside `"value"` and `"abserr"`, a
  list per integrand or the bare entry for one integrand, as `"value"` is. A message is emitted as an
  `IntegrationWarning` with the same text (`warnings.warn(message, IntegrationWarning, stacklevel=1)`; scipy's own
  `stacklevel=2` pointed at the same function). The function gains a docstring saying all this. `solve_ivp` and
  `_three_bessel_quad` are unchanged: the latter receives the two keys and reads neither.
- **`ComputeTargets/QuadSourceIntegral.py`** (items 2 and 3):
  - `evaluate_QuadSource_integral`: `numeric_quad_converged` starts `True` and is ANDed with
    `not payload["quad_message_returned"]` per `numeric_quad` sub-interval; each sub-interval record in
    `metadata["numeric_quad"]["subintervals"]` gains `"quad_message"`. `atol_shares` collects every share as passed:
    `atol_sub` to `numeric_quad_integral`, and the list `phase_group_Levin_integral` now returns. After the loop
    (line 940): `A_row = (1.0 + z_resp) * fsum(atol_shares)` and
    `total_within_request = total_abserr <= max(rtol * abs(numeric_quad + WKB_Levin), A_row)`. The result gains
    `"numeric_quad_converged"` and `"total_within_request"`, and `metadata["A_row"]`.
  - `phase_group_Levin_integral`: `atol_shares`, the `atol_group` passed to each call, appended beside the call and
    returned.
  - `QuadSourceIntegral`: `_numeric_quad_converged` and `_total_within_request`, `None` for an object to be computed
    and read from the payload (`payload[...]`, strictly) by the constructor and by `store()`; the properties
    `numeric_quad_converged` (line 2135) and `total_within_request` (line 2156), each with a docstring.
  - **Text:** the `atol_sub` comment block states $A_{\rm row}$ and the two columns, and drops the issue name; the
    persisted-columns block gains the two columns; `total_converged`'s docstring keeps F1, states the row bound in
    place of "What absolute bound a row should request is open", points to the two columns in place of
    `[08D-atol-share-is-formed-in-unscaled-units]`, `[08D-total-converged-does-not-speak-for-numeric-quad]` and
    `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]` (`[09-abserr-is-a-quadrature-bound]` stays),
    and its analytic paragraph is corrected (below); `total_abserr`'s docstring sentence, `phase_group_Levin_integral`'s
    `:return:` and `numeric_quad_integral`'s docstring are brought into line.
- **`ObjectFactories/QuadSourceIntegral.py`** (item 2): the columns `numeric_quad_converged` and
  `total_within_request`, `sqla.Boolean`, nullable, beside `total_converged` with a comment; selected and read by
  `build()` and `read_batch()`, written by `store()`.
- **`config/defaults.py`** (item 3): `DEFAULT_QUADRATURE_ATOL`'s comment keeps the 1e-25 → 1e-32 history and gains
  what it bounds (the unscaled integral, the shares by log-width then by group before the $1+z_{\rm response}$ scaling,
  $A_{\rm row} = (1+z_{\rm response})\sum_i{\rm atol}_i$, `total_within_request`) and where it binds (D-atol: 28,430
  of 37,325 group calls at `1e-7`, deciding on 13,180 at `1e-7` and 25,952 at `1e-8`, never on an analytic call). Its
  "the roles are reversed … rtol decides when the quadrature stops" is replaced by a sentence saying that reading holds
  for the analytic calls and not the group calls; the ×274 and log 12's non-transfer and "not inert" stay. The `rtol`
  comment's "At atol = 1e-32 rtol is the binding half of the pair" is replaced to agree; the `rtol` history stays.
- **`docs/TOLERANCE-PROVENANCE.md`** (item 3): a dated subsection, "Update 2026-12-12", at the end of the
  `DEFAULT_QUADRATURE_ATOL` entry, in the form of the 2026-10-02 update under `DEFAULT_QUADRATURE_RTOL`. The earlier
  paragraphs are as written.
- **Tests** (item 4):
  - `ComputeTargets/tests/test_quadsource_row_flags.py` (new, 11 tests). `TestQuadReport` (4): value and `abserr`
    equal by `float.hex` to `quad` without `full_output`, on an oscillatory, a smooth and a reversed range; an
    integrand that exhausts `limit=100` reported with scipy's own text and warned once; a smooth one not reported
    and not warned; two integrands reported each. `TestNumericQuadConverged` (3) and `TestTotalWithinRequest` (4)
    run `evaluate_QuadSource_integral` on a stand-in row whose partition is given: `build_partition`,
    `_check_bessel_order`, `analytic_integral`, `build_phase_groups`, `_phase_group_knots` and
    `adaptive_levin_sincos` (a recorder of each call's `atol`) are replaced in the module's namespace;
    `phase_group_Levin_integral` and `numeric_quad_integral` are production's, the latter integrating a stand-in
    Green's function with scipy's `quad`. False with one reporting sub-interval (and the warning emitted, and
    `total_converged` still True); True with none and with no `numeric_quad` sub-interval. $A_{\rm row}$ equal by
    `float.hex` to $(1+z)$ × `fsum` of the shares recorded as passed, on a partition of two quad and two Levin
    sub-intervals; a case decided by $A_{\rm row}$ (with `total_abserr` far above the unscaled sum), cases decided by
    ${\rm rtol}|{\rm total}|$ (either sign of `total`), and a case at the boundary to the last bit, on a partition
    (log widths 0.54 and 1.47, 4 and 7 groups) where the shares' sum is one ulp above `atol`, so that
    $(1+z)\,{\rm atol} \ne A_{\rm row}$ (asserted, as the test's own precondition); one ulp above, False.
  - `ObjectFactories/tests/test_quadsource_row_flag_columns.py` (new, 5 tests), on `test_quadsource_integral_parent_key`'s
    in-memory store: the declarations; `store()` writes both; `build()` and `read_batch()` read both, on two rows
    whose flags differ column by column; a row holding neither reads back `None`.
  - The four existing tests that construct a `QuadSourceIntegral` payload by hand gain the two keys (deviation 2).
- **Records,** `docs/levin-phase-floor/09/code/` (SHA-256):
  - `scripts/ast_diff.py` `7b327f1b…`, `scripts/standin_hex.py` `006aa973…`, `scripts/launch_standin.py` `bb3d62fe…`,
    `scripts/breakages.py` `f547c50e…`; all four `black`-formatted, so none is added to `CLAUDE.md`'s list;
  - `out/ast_diff.out` `e6a7a95d…`; `out/standin_before.json` `a0a4d65b…` and `.log` `d99e7dd2…`;
    `out/standin_after.json` `1b56efd2…`, `.log` `d31c45bc…`, `.stderr` `5b092c44…` and `_manifest.json` `63c524e2…`
    (copied from the run directory); `out/standin_compare.out` `7568f44b…`;
  - `out/breakages/` (`summary.out` `a9faec73…` and one `breakage_<label>.out` per breakage); `out/roots_before.txt`
    `5dd28eac…` and `out/roots_after.txt` `a5f3ba65…`.

### Predictions and verdicts

Part B has none of its own: it moves no computed value. Its acceptance is item 5's certification, the breakages and
the roots, under Verification. Part C's P1–P5 (§8.3) are Part C's.

### Deviations from the prompt

1. **`fsum` for the shares' sum.** §8.2 item 2 says only that the code evaluates $A_{\rm row}$ in floating point. The
   shares are summed with `math.fsum`, correctly rounded, so that $A_{\rm row}$ is within an ulp or so of the exact
   rational definition Part A evaluated and Part C's P4 recomputes, whatever the number and order of the shares.
   A running `+=` (or Python 3.13's compensated `sum`) would differ only in the last bits. `IMPLEMENTATION CHOICE`.
2. **Four existing tests gain the two keys.** The constructor and `store()` read the two keys as they read
   `total_converged`, `payload[...]`, so a payload without them raises (§8.2 item 2: "no reader of an old store is
   taught to do without them"). Four tests build a payload by hand and so needed them:
   `ComputeTargets/tests/test_quadsource_integral.py` (`TestPersistedSchema.test_object_round_trips_the_new_fields`,
   `True`), `ComputeTargets/tests/test_quadsource_integral_parent_main.py` (`test_store_does_not_replace_them`,
   `None`), and the `store_row` helpers of `ObjectFactories/tests/test_quadsource_integral_parent_key.py` and
   `test_quadsource_policy_key.py` (`None`, as their `total_converged`). No assertion changed. `STRUCTURALLY
   REQUIRED`.
3. **`phase_group_Levin_integral` returns `"atol_shares"`.** "Summed from the shares as passed" (item 2) needs the
   per-call `atol` the Levin calls received; only `phase_group_Levin_integral` knows the number of groups. It
   returns the list of `atol_group` values it passed. Not stored in the metadata: §8.2 asks only for $A_{\rm row}$
   there. `IMPLEMENTATION CHOICE`.
4. **The keys' names.** `"quad_message"` and `"quad_message_returned"` in the result dicts of
   `_quadrature_quad_impl` and `numeric_quad_integral`; `"quad_message"` in each `numeric_quad` sub-interval record;
   `metadata["A_row"]`. §8.2 leaves them to the agent. `IMPLEMENTATION CHOICE`.
5. **The warning's stack level.** scipy emits with `stacklevel=2`, attributing the warning to the line in
   `_quadrature_quad_impl` that called `quad`; the code emits with `stacklevel=1`, attributing it to the `warn` line
   in the same function and module. Category and text are the same, and a filter by module or category sees it as
   before; a filter by line number would see another line. `IMPLEMENTATION CHOICE`.
6. **The `atol_sub` comment loses its issue name.** §8.2 item 3 asks that the block gain the two columns. Its last
   clause named `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`, which closes once 09 lands
   (§8.4), as `total_converged`'s docstring's three names are replaced; the clause now says what the two columns
   record. `IMPLEMENTATION CHOICE`.
7. **The analytic paragraph says "for each Bessel order, whichever of the two paths it takes".**
   §8.2 says "over whichever of the two paths a row takes". The code chooses per Bessel order, and an order can take
   both, `quad` below `eta_cut` and Levin above (`_three_bessel_integrals`, lines 1165–1293); the docstring says so.
   Same conclusion. `IMPLEMENTATION CHOICE`.
8. **The `rtol` comment's sentence is replaced, not amended**, by "At atol = 1e-32 neither half binds everywhere:
   rtol decides on the analytic calls, and atol's share is the larger term on most phase-group Levin calls", pointing
   to the `atol` comment for the counts and to `TOLERANCE-PROVENANCE.md` for the history. `IMPLEMENTATION CHOICE`.
9. **A sixth breakage**, (iii′): the message dropped inside `_quadrature_quad_impl` (`message = None`), beside (iii),
   the message ignored by the row. Caught by three tests. `IMPLEMENTATION CHOICE`.
10. **The "before" stand-in run was not registered.** Item 5's run on the dispatch SHA was started in the foreground
    shell's background, expected to take minutes, and took 10,722 s: the laptop's load average was 23–62 from other
    processes at the time. README §5 rule 7 asks that a run that may exceed about ten minutes be registered and
    detached. The "after" run was registered (`levin-phase-floor-09-b-standin-after-20261212T183137`, launched by
    `scripts/launch_standin.py`; 1,194 s). The "before" output is deterministic and its header records the SHA, the
    two blobs and the script's SHA-256, so nothing it certifies depends on the registry. `UNINTENDED DRIFT`.

### Verification performed

**The AST comparison** (`scripts/ast_diff.py --base 0f4f04df`, `out/ast_diff.out`), docstrings removed. Both files
UNEQUAL, as they must be; every differing node:
- `QuadSourceIntegral.py`: `fsum` imported; in `evaluate_QuadSource_integral`, `numeric_quad_converged: bool = True`,
  `atol_shares: List[float] = []`, `atol_shares.append(atol_sub)`, the AND with `quad_message_returned`, the record's
  `'quad_message'` entry, `atol_shares.extend(payload['atol_shares'])`, the two lines `A_row = …` and
  `total_within_request = …`, and the result's entries `'numeric_quad_converged'`, `'total_within_request'` and
  `['metadata']['A_row']`; in `phase_group_Levin_integral`, `atol_shares = []`, `atol_shares.append(atol_group)` and
  the entry `'atol_shares'`; in `QuadSourceIntegral`, the two properties (scopes added) and the two attributes in
  `__init__` (both branches) and `store()`. Docstrings changed: `numeric_quad_converged` and `total_within_request`
  (added), `total_abserr`, `total_converged`, `numeric_quad_integral`, `phase_group_Levin_integral`.
- `simple_quadrature.py`: `import warnings`; `IntegrationWarning` imported; in `_quadrature_quad_impl`,
  `messages = []`, the `quad` call with `full_output=1` and the unpacking of its result, the `warn`,
  `messages.append`, `message_returned`, the two lines in the one-integrand branch, and the result's two entries.
  Docstring added: `_quadrature_quad_impl`.

Each is part of item 1 or item 2. No line that forms `total`, `total_abserr`, `total_converged`, a value, an `abserr`,
a request or a tolerance differs, beyond the `quad` call, whose value and `abserr` the next check certifies.

**"No value moves"** (`scripts/standin_hex.py`): `evaluate_QuadSource_integral` on 99 stand-ins of
`ComputeTargets/tests/test_quadsource_integral.py`, built by its `Case` exactly as the tests build them: the 36 cases
of `TestErrorBound` (exact and realistic, both `b`, every shape, every `x_resp`) at the tests' `(1e-25, 1e-8)` and at
production's `(1e-32, 1e-7)`, the 18 exact cases at `rtol = 1e-11`, the 6 short-range cases of `TestDirectQuadOracle`,
the `G_type` numeric and WKB cases and the `q = r` case. Every output written recursively, floats by `float.hex`,
wall-clock entries as `"<time>"`. Before at `0f4f04df`, tree clean; after on the changed tree.
`out/standin_compare.out`: **30,716 paths of the "before" outputs compared, 0 differ or are missing; OVERALL
EQUAL.** The paths present only after are the four item 2 adds: `metadata/A_row` (99 cases),
`metadata/numeric_quad/subintervals[0]/quad_message` (96 cases, all `null`), `numeric_quad_converged` (99, all
`true`) and `total_within_request` (99; `false` on 28). Each run emitted the same one `IntegrationWarning` ("The
maximum number of subdivisions (100) has been achieved", from an analytic `_three_bessel_quad` call, since every
`numeric_quad_converged` is True), so the warning survives `full_output`.

**Breakages** (`scripts/breakages.py`, `out/breakages/`), applied only after the roots' after-run, each file restored
byte for byte (SHA-256 checked) and the three test modules then run clean (25 tests, OK):

| breakage | caught by |
|---|---|
| (i) `A_row = fsum(atol_shares)`, unscaled | 7 failures: every `TestTotalWithinRequest` case (the $A_{\rm row}$ check), and `test_decided_by_A_row`'s verdicts |
| (ii) `A_row = (1.0 + z_resp) * atol` | `test_at_the_boundary`: `0x1.357c299a88ea8p-80` against `0x1.357c299a88ea9p-80` |
| (iii) the row ignores `quad_message_returned` | `test_false_when_one_subinterval_reports` |
| (iii′) `_quadrature_quad_impl` drops the message | that, and `TestQuadReport`'s two reporting tests |
| (iv) `<` for `<=` | `test_at_the_boundary`: False at `total_abserr == A_row` |
| (v) `build()` hands `None` for `total_within_request` | `test_build_reads_them`, both rows |

**The seven roots**, before (at `0f4f04df`, tree clean) and after (the tree committed):

| root | before | after |
|---|---|---|
| AdaptiveLevin | 163, OK | 163, OK |
| ComputeTargets | 784, 1 failure: `test_tk_wkb_phase … test_wall_time_per_object` (0.0636 s > 0.06 s) | 795, the same 1 failure (0.0618 s) |
| CosmologyModels | 39, OK | 39, OK |
| LiouvilleGreen | 156, OK (skipped=1) | 156, OK (skipped=1) |
| ObjectFactories | 280, OK | 285, OK |
| RunDrivers | 127, OK | 127, OK |
| tools | 64, OK | 64, OK |

The counts rise by the 16 tests added (11 + 5). The one failure is the known wall-clock flake. **Re-run alone, it
failed too**, both before (four times: 0.0617, 0.0621, 0.0620, 0.0619 s) and after (once: 0.0628 s), with the
laptop's load average between 6 and 23. It times `TkWKB` phase construction, which Part B does not touch, and it
fails the same way at the dispatch SHA.

**`black --check`** on every `.py` file changed or added: unchanged. `git diff --stat` names only the files above.

### Observations not acted on

1. **Part C cannot recompute $A_{\rm row}$ from R35's stored values to the bit.** §8.3 P4 recomputes each new column
   from R35's own stored values. `total_within_request` can be: `total`, `total_abserr`, the row's `rtol` and
   `metadata["A_row"]` are stored. $A_{\rm row}$ itself cannot. The shares are formed from `build_partition`'s
   `log_width`, which is not stored (`metadata["partition"]["subintervals"]` holds `z_max` and `z_min`, and
   $\log(1+z)$ recovered from $z$ is lossy at large $z$), and the groups' count is stored only as the length of each
   Levin sub-interval's `"groups"`. Part C can check $A_{\rm row}$ against $(1+z_{\rm response})\,{\rm atol}$ within
   a few ulps, and `total_within_request` against the stored $A_{\rm row}$ exactly. Storing the shares was not asked.
   Not opened as an issue; for the orchestrator writing Part C's addendum.
2. **The wall-clock flake now fails alone on this laptop**, at 0.0617–0.0636 s against 0.06 s, before and after the
   change. 08a's re-run alone passed. The machine was loaded by other processes throughout. Not opened.
3. **`docs/TOLERANCE-PROVENANCE.md`'s headings cite stale line numbers** (`config/defaults.py:166` and `:159` for the
   two constants, now at lines 205 and 174). They were stale before this change; the new subsection cites none.
4. **The 28 stand-ins with `total_within_request` False** are the tests' own fixtures, not production rows. They show
   that the column is False wherever `total_abserr` exceeds both terms. Recorded in `out/standin_after.json`.

### State handed on

- Part B's code is committed on `handover-remedial`, not pushed. Part C (§8.3) follows the push: R35 against R34 under
  the lock on the Mac Studio, with P1–P5, reading Observation 1 for P4.
- The issues ruled at G4 stay where §8.4 put them; Part C's records commit closes three. `docs/OPEN_ISSUES.md` is
  unchanged.
- The run `levin-phase-floor-09-b-standin-after-20261212T183137` is `done`; its directory stays in `var/runs/`.

## Part C: the Mac Studio record (appended by the orchestrator, 2026-12-12)

**Dispatch.** Part B's `5573c5e8` passed the orchestrator's review (orchestrator note, G4 addendum) and was pushed on
the user's word: *"Yes, push it and dispatch Part C."* The user asked whether other sessions were still running on the
Mac Studio. None was running a job: the load was 2.5, no other project's Python or Ray was running, the Claude session
processes were idle, the lock was free and the registry showed nothing running.

Three of §8.3's checks could not be made as written, so the orchestrator restated them at dispatch as prompt §8.5
(`9ac989ae`, pushed), changing no conclusion:
- **S0′.** R34's tree `2fe8c438` and Part B's parent `0f4f04df` differ in three code files by 08a–08c's text. The
  orchestrator compared them by AST on the laptop: equal with docstrings removed, except for the text of `ValueError`
  and `_logger.warning` messages in `levin_quadrature.py`.
- **P3** excludes 08's four volatile kinds.
- **P4** is checked against the stored `A_row`, because the shares cannot be rebuilt from stored values (Part B's
  observation 1).

**The run.** One Mac Studio Claude session ran in
the worktree `SecondaryGWKit-lpf09-9ac989a`, under the lock from acquire to release at 21:38:49Z. Its records are
`docs/levin-phase-floor/09/rehearsal/` (`log.md`, `verification.md`, `issues.md`, `out/`, `scripts/`, `state/`,
`KEPT_ON_MAC_STUDIO.txt`), with R35's run files under `runs/`.
- **R35** is `levin-phase-floor-09-r35-09-20261212T204046`: `done`, exit 0, 53.4 min (R34 55.3), fingerprint
  `1b332ffa…` (its classes equal R34's), store primary `8e811dad…`.
- **S0′ holds** in §8.5's form: the 18 differing strings are 7 in `ValueError` and 11 in `_logger.warning`.
- **P2 holds.** Outside `QuadSourceIntegral`, 360,462 value-table rows are identical. The other differences are timing,
  label, `rho_reuse` (27 rows) and `parents_digest` (291), and no row is in one store only.
- **P3 holds.** On 864 of 864 rows every column and metadata leaf of R34 is bit-identical, timing and label apart.
- **P4 holds.** The only other differences are the two columns, `A_row` (864 rows) and `quad_message` (396):
  - (a) 0 of 864 disagree in exact arithmetic; the bound is `rtol`·|total| on 722 and `A_row` on 142;
  - (b) 0 of 864;
  - (c) at most 1.60 ulps from the exact $(1+z)\,{\rm atol}$, with none beyond 16.
- **P5 holds:** `total_converged` True on 864 in both.
- **Counts:** `total_within_request` False on 310, `numeric_quad_converged` False on 0.
- **The readers:** all six exit 0, and R35 is byte-identical before and after them.
- **Its seven deviations** (two structurally required, three implementation choices, two drifts corrected at once)
  change no verdict. Deviation 1: R34's fingerprint was re-derived at Part A's tree, because Part B's code cannot read
  a store without the new columns.

**The review.** A laptop subagent re-checked P2–P5 over `ssh` with readers of its own, read-only, matching rows by
identity rather than by serial (serials are store-local). It agreed with every figure. Its comparator flagged all five
changes planted in memory as a control. The ten store files hashed the same after its reads. Its records are
`docs/levin-phase-floor/09/rehearsal_review/` (17 files checked, the two large pair files gzipped).

**The copy-back.** 74 records were checked against a list made on the Mac Studio from its `SHA256SUMS` (`ec9282c6…`,
copied as `laptop_rechecks/partC/SHA256SUMS_mac_studio`), and 5 run files against `run_files.sha256`, all OK. Kept
on the Mac Studio, as `KEPT_ON_MAC_STUDIO.txt` lists: R35's store, `extract/` (181 MB), the two store-diff JSONs
over 2 MB, and the run directory.

**Issues.** `[08D-atol-share-is-formed-in-unscaled-units]`, `[08D-total-converged-does-not-speak-for-numeric-quad]`
and `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]` close, as ruled at G4 (§8.4); the index goes
from 147 to 144. Part C's `issues.md` holds three observations, none proposed and none opened:
- a store written before `5573c5e8` can be fingerprinted or opened only from an older tree, which §8.2 intends;
- R35's False share (36 %) is not comparable with the census's (10 %), because R35's scope differs;
- `rho_reuse` touched 27 rows.

**`CLAUDE.md`.** Part C's `rehearsal/scripts/` (four of them not `black`-clean) join the exempt list as records of the
run. Part B's `code/scripts/` and the review's scripts are `black`-clean.

## State handed on (09 complete)

- 09 is complete. Its code is `5573c5e8`.
- **Kept on the Mac Studio until the user says otherwise:** R35 and R34, A3 v2's rebuilt copy at
  `var/levin-phase-floor-09/a3v2_copy/` (live and registered), and the worktrees `SecondaryGWKit-lpf09-9380f80` and
  `SecondaryGWKit-lpf09-9ac989a`.
- **Next for the campaign:** the triage table of the board's open issues, then the closing records commit.
