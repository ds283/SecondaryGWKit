# Prompt 08a — the depth cap's basis, and what `total_converged` means

**Campaign:** [`README.md`](README.md) · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-09, on the user's answers to gate G3 (the board's Decisions, **G3**; §2.4).
The user accepted the orchestrator's recommendation as given: *"I accept yout recommendations for
the G3 questions"*. Two of those answers ask for a change to code text, and nothing else:
- **Q4 (iii) (a):** `DEFAULT_LEVIN_MAX_DEPTH = 20` stays, as a cost guard, with the present rule.
  *"Its comment states the basis: 08's census and Part D."*
- **Q4 (v) (a):** *"Keep it, and document that meaning"*. At 08's code `total_converged` means
  that every Levin call met its own request. It says nothing about `numeric_quad`, about `atol`'s
  share of the bound, or about cancellation.

**Amended** 2026-12-09, after the first dispatch stopped under §4 with nothing written (§6). §6 replaces
§1.1 point 3, the census count in §1.1 point 4, and §1.2 point 1. Where §6 and §1 differ, §6 holds.
**Amended again** the same day, after the second dispatch stopped under §4 with nothing written
(§6 points 6–7). Point 6 corrects four details in §1 and §6; point 7 changes how §4 treats a
detail of this prompt's that the code contradicts.

**Where it runs:** on the laptop only, by a fresh-context subagent, in the main checkout at
`HEAD`. No Ray, no store, no Mac Studio. One commit.

**Changes no computed value.** Only comments and docstrings change. §3's check certifies this, so
`CLAUDE.md` rule 7's rehearsal pair does not apply: there is no change in how values are computed
for it to certify.

**Opens and closes no issue.** The issues G3 ruled were ruled in the G3 answers commit
(`1d05f841`). The three it opened stay open, and the docstrings name them:
- `[08D-atol-share-is-formed-in-unscaled-units]`;
- `[08D-total-converged-does-not-speak-for-numeric-quad]`;
- `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`.

**Recommended model:** **Opus**.

**Read first:**
1. The board's §2.4 (Gate G3: the evidence, the options and the user's answer) and its
   Decisions row **G3**.
2. Part D's tables, `docs/levin-phase-floor/08/factfinding/out/tables/D-cap.md` and `D-conv.md`,
   and Part D's log `docs/levin-phase-floor/08/factfinding/log.md`. Every number §1 asks for comes
   from these, and from the board's §2.4, which quotes them.
3. `AdaptiveLevin/levin_quadrature.py`:
   - the module constants around `DEFAULT_LEVIN_MAX_DEPTH`, for the style in which a constant's
     basis is written there (`DEFAULT_LEVIN_CHEBSHEV_ORDER`'s comment is the model);
   - `_adaptive_levin`: the loop's step 1 (the budget, then the lazy trust check), how a leaf at
     `depth_max` is treated, the `num_untrusted` / `num_unchecked` / `num_at_depth_max` counts,
     and the `converged` expression with the comment above it;
   - `adaptive_levin_sincos`'s docstring entry for `"converged"`.
4. `ComputeTargets/QuadSourceIntegral.py`:
   - in the function that assembles the row (around the comment block "The persisted columns keep
     their names…"): how `atol_sub` is formed per sub-interval, and how `WKB_Levin_converged` is
     ANDed;
   - `phase_group_Levin_integral`: `atol_group`, its `"converged"`, and the `1 + z_response`
     scaling;
   - `numeric_quad_integral` and what it returns: no convergence flag reaches the row;
   - the `QuadSourceIntegral.total_abserr` and `total_converged` properties.

**Gate:**
- the main checkout's `git status --short` is empty;
- `./venv/bin/python -m runregistrykit list` shows nothing `running` or stale on the laptop;
- the seven roots' counts are taken at the dispatch `HEAD` (`CLAUDE.md`).

---

## 0. What this prompt is

G3 decided not to change either the cap or `total_converged`, but to say what each is. As the code
stands:
- the constant's comment reads only `# default maximum bisection depth. 1/2^20 is roughly 1E-6`;
- the property's docstring reads only "Whether every phase group of every Levin sub-interval
  reported convergence".

Neither says why the value is what it is, or what a consumer may conclude from it. Part D measured
both (board §2.4). This prompt writes what Part D found into the code, at the sites a reader of the
code will look.

### 0.1 What it does not do

- It changes no value, no default, no rule and no flag. A row-level definition of `total_converged`
  is a later prompt, after `[08D-atol-share-is-formed-in-unscaled-units]` is decided (G3 Q4 (v),
  answer (b) after (iv)).
- It does not touch the stored column (`ObjectFactories/QuadSourceIntegral.py`), any reader,
  `docs/spec/`, or `RunDrivers/quadsource_atol_sweep.py`'s prose about the cap.
- It does not document `total_phase_limited`, or rewrite `total_abserr`'s docstring. The one
  exception is a cross-reference sentence (§1.2 point 6).

## 1. The text

**Every statement is checked against the code at `HEAD`, not copied from this prompt.** If the code
says something different from what follows, that is a stop (§4), not a rewording.

### 1.1 `DEFAULT_LEVIN_MAX_DEPTH`'s comment (`AdaptiveLevin/levin_quadrature.py`)

The comment replaces the present line. It states, in the module's style:
1. **What it is:** the maximum bisection depth of a leaf; a leaf at depth $d$ spans $2^{-d}$ of
   the call's span, so $2^{-20} \approx 10^{-6}$ (the present line's content, kept).
2. **What it is for: a cost guard,** not an accuracy setting. G3 Q4 (iii), 2026-12-08: the board's
   Decisions **G3**, and `prompts/levin-phase-floor/IMPLEMENTATION_STATE.md` §2.4.
3. **The rule at the cap,** as the code has it. A leaf at `depth_max` is not refined. A call stops
   on its budget only when every leaf is checked or floor-limited and no refinable leaf is
   untrusted. A call that stops with a leaf at the cap still untrusted, or still unchecked, has
   therefore not met its budget, and it returns `"converged"` False. A returned guarded leaf
   re-solved at `depth_max` also makes it False. Name the sites in `_adaptive_levin`: the stop
   test and the `converged` expression.
4. **The basis, with its numbers:** 08's census (`levin-phase-floor-08-census-20261202T184219`:
   289,482 Levin calls in 9,280 rows at each of `rtol = 1e-7` and `1e-8`, code `51ed6f69`) and
   Part D's D-cap.
   - At `1e-7` no call has a leaf at the cap.
   - At `1e-8` one call does (`h-1e-8-0-12783`, group #4: 14 unchecked leaves at depth 20).
   - Re-run at caps 22, 24 and 28, that call stays unconverged at 2.5723 of its request. From cap
     24 it has no leaf at the cap and stops at depth 22, its leaves floor-limited, and its value
     moves by $1.7\times10^{-7}$ of the summed errors.
   - So no census call is held from its request by the cap alone, and raising the cap changes no
     call's class.

   Give the census and Part D's records by path: `docs/levin-phase-floor/08/factfinding/`, and
   its `out/tables/D-cap.md`.
5. **When to revisit it:** the comment says that this basis holds for 08's code on A3 v2's rows,
   and that a census at another configuration may reopen it. This is L2's closure (Decisions
   **G3**) in a sentence.

Keep it to the length `DEFAULT_LEVIN_CHEBSHEV_ORDER`'s comment has, or near it. The census's own
counts by class stay in the records, not in the comment.

### 1.2 `total_converged`'s meaning (`ComputeTargets/QuadSourceIntegral.py`)

**The property's docstring** (`QuadSourceIntegral.total_converged`) is the canonical statement. It
says:
1. **What it is:** True iff every `adaptive_levin_sincos` call the row made reported
   `"converged"`. That is one call per phase group of every sub-interval taken by the Levin path.
   Point to the driver's docstring entry for what a call's `"converged"` means, rather than
   restating that in full: its `abserr` within `max(atol, rtol·|value|)` for its own `atol` and
   value, and no untrusted or guarded-at-cap leaf returned.
2. **Each call's request is its own.** Its `atol` is a share of the row's `atol`, by log-width
   across sub-intervals and equally across groups. That share is formed before the
   `1 + z_response` scaling of value and error. Its `rtol` is the row's, applied to the call's own
   value. State the absolute bound this implies for the row exactly as the code forms it, with the
   `1 + z_response` factor. Name `[08D-atol-share-is-formed-in-unscaled-units]` as the open
   question of what bound a row should request.
3. **It does not speak for `numeric_quad`.** The sub-intervals integrated by scipy's `quad`
   (`numeric_quad_integral`) report no convergence flag, and none enters `total_converged`. A row
   with no Levin sub-interval is therefore True by construction. Name
   `[08D-total-converged-does-not-speak-for-numeric-quad]`.
4. **It is not a test of the row's total.** Each call meets its own request. Where `atol` sets the
   calls' requests, or where calls and sub-intervals cancel, a row with `total_converged` True may
   have `total_abserr` well above `rtol·|total|`. Name
   `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`. One sentence may give the
   scale from Part D's D-conv: on 08's census, `total_abserr > rtol·|total|` on 6,183 rows at
   `1e-7` and 7,704 at `1e-8`, of 9,280, almost all of them converged. Cite the board's §2.4.
5. **What a consumer reads instead:** `total_abserr` against `|total|` and the consumer's own
   absolute tolerance, for what the row actually met. False is what it was before this prompt:
   some Levin call did not meet its request. The node-limited, floor-limited, stopped-leaf and
   capped classes are the ways that happens (the driver's docstring).
6. **What it says nothing about:** the error of the ingredients. Refer to `total_abserr`'s
   docstring, which already says this (`[09-abserr-is-a-quadrature-bound]`). That docstring may
   gain one sentence pointing back to `total_converged`'s, and nothing else.
7. **Its basis:** G3 Q4 (v) (a), 2026-12-08 (Decisions **G3**). A row-level definition waits on
   the `atol` question.

**The comment block** beside the returned dict ("The persisted columns keep their names…") changes
its `total_converged` line to say "the AND of the Levin calls' own `converged` flags; see
`QuadSourceIntegral.total_converged`". The `atol_sub` comment above stays as it is unless it
contradicts §1.2's statement, which is a stop (§4).

**`phase_group_Levin_integral`'s `:return:`** may say that its `"converged"` is the AND over its
groups' calls, each against `atol / n_groups` and the full `rtol`, if it does not already. Nothing
further.

## 2. Tests

**None is added.** The change is to text, and §3's check is its certificate.

**The seven roots, before and after:** every count is equal. A fall is a stop. The known
wall-clock flake (`test_tk_wkb_phase` `test_wall_time_per_object`) is re-run once in isolation
before it is called a flake, and the log says so.

## 3. The check: only comments and docstrings changed

A script, `docs/levin-phase-floor/08a/scripts/ast_check.py` (formatted with `black`), certifies
that nothing changed but comments and docstrings. For each changed `.py` file, it compares the
dispatch `HEAD`'s blob (`git show <SHA>:<path>`) with the working tree:
- parse both with `ast`;
- remove every docstring, meaning the first statement of a module, class or function body when
  it is a string constant;
- compare `ast.dump(…, include_attributes=False)`.

The two must be equal for every file. The script writes to
`docs/levin-phase-floor/08a/ast_check.out`:
- its own SHA-256, the dispatch SHA, and each file's two blob SHAs;
- the verdict per file;
- the list of docstrings that changed, by qualified name.

A comment is not in the AST, so this check also covers the comment changes.

**The script is checked against a deliberate breakage before it is trusted.** Change one
non-docstring token, say `DEFAULT_LEVIN_MAX_DEPTH = 21`, and run it: it must report the file
unequal. Then revert, run it again, and record both runs.

`git diff --stat` names only the files §1 names, plus the records in §5.

## 4. Stop conditions — stop and ask

- **The Gate** fails.
- **The code contradicts a statement §1 asks for.** For example: a call's `"converged"` does not
  depend on what §1.1 point 3 says; `total_converged` ANDs something other than the Levin calls;
  `numeric_quad` does carry a flag into the row; or the `atol` share is formed otherwise than §1.2
  point 2 says. Report what the code does, with lines. Do not write a docstring that contradicts
  this prompt, and do not write one that contradicts the code. **§6 point 7 narrows this bullet.**
- **A number** §1 asks for cannot be found in Part D's records or in the board's §2.4, or it
  differs from them.
- **§3's check** reports any file unequal, or the breakage is not caught.
- **A seven-roots count falls,** or any count changes.

## 5. Records

- `black` on the changed `.py` files and on `ast_check.py`.
- `docs/levin-phase-floor/08a/`, holding `scripts/ast_check.py`, `ast_check.out` and the two
  breakage runs.
- `logs/08a-cap-basis-and-total-converged.md`, in README §5.1's form. Its **Predictions and
  verdicts** says that 08a has none: it changes no value. It also records the two seven-roots
  tables and §3's results. **Observations not acted on** includes anything the agent found
  stale in nearby comments.
- The board: 08a's row in §1, with the code commit. No §3 or §4 entry moves.
  `docs/OPEN_ISSUES.md` changes only if the agent opens an issue for something it found.
- **One commit**, in `CLAUDE.md`'s form.

## 6. Amendments, 2026-12-09, before the code commit

The first dispatch, at `b3bccc9f`, checked §1 against the code and the records and stopped under
§4 on three statements. Each finding was confirmed by the orchestrator, and each is an error in
this prompt, not in the code. The user's word: *"Yes, make the amendments and re-dispatch 08a"*.
**No rule, value or answer to G3 changes.**

1. **§1.1 point 3 is replaced.** As the prompt stood, it said a call that stops with an untrusted
   leaf at the cap "has not met its budget". That holds for an unchecked leaf, not for an untrusted
   one. A leaf at `depth_max` is not refinable (`_refinable`), so it never enters
   `untrusted_refinable`. The budget stop can therefore fire with an untrusted leaf at the cap and
   the budget met. The comment states the rule as the code has it:
   - a leaf at `depth_max` is not refined;
   - the call stops on its budget only after every unchecked, non-floor-limited leaf is checked;
     so an unchecked leaf at the cap is returned only by a call that stopped with no leaf
     refinable and its running budget test unmet;
   - an untrusted leaf at the cap does not hold the stop open, but it makes `"converged"` False
     by its own term (`num_untrusted == 0`), and a returned guarded leaf re-solved at `depth_max`
     does the same by its own term;
   - name the sites: `_refinable`, the stop test in step 1, and the `converged` expression.

   **The rounding edge.** The running test and the re-summed returned sums can disagree at the
   boundary; the code logs `DISAGREE` when they do. A call that ends with an unchecked leaf could
   then, in principle, report `budget_met` True. This is unmeasured, and no issue opens for it.
   The comment does not claim that an unchecked leaf implies `"converged"` False in every case;
   it states the stop's rule and the `converged` expression, and leaves the conclusion to them.
   The log records the edge under **Observations not acted on**.
2. **§1.1 point 4's count is corrected.** 08's census holds **289,482 calls over 18,560 units,
   144,741 in 9,280 rows at each of `rtol = 1e-7` and `1e-8`** (107,416 analytic and 37,325 group
   at each). The sources are `docs/levin-phase-floor/08/factfinding/out/cmd/02_index.out` and
   `out/tables/D-atol.md`. The cap binds one call of 144,741 at `1e-8`, and none at `1e-7`. The
   board's §2.4 carried the same misreading, and is corrected with a dated note in this
   amendment's commit.
3. **§1.2 point 1 is replaced.** `total_converged` is True iff every `adaptive_levin_sincos` call
   made by `phase_group_Levin_integral` for this row reported `"converged"`: one call per phase
   group of every sub-interval taken by the Levin path. **The row's analytic calls do not enter
   it.** These are the calls `analytic_integral` makes through `_three_bessel_Levin`, eight per
   row; their flag is stored in `metadata["analytic"]["converged"]`, and the docstring says so.
   The rest of point 1 is unchanged: point to the driver's docstring entry for what a call's
   `"converged"` means, rather than restating it.
4. **§1.2 point 5's classes.** They are as the driver's docstring lists them. Where that list
   reads "untrusted at depth_max", it is the separate term of point 1 above, not a budget miss.
5. **The driver's `"converged"` docstring entry** (in `adaptive_levin_sincos`) says "The driver
   refines until both hold, so False means no subinterval could be refined further". That
   overstates the untrusted-at-cap case. It is not rewritten here: it lies outside §1's sites. The
   log records it under **Observations not acted on**. It may be cross-referred to, not edited.

### 6a. The second amendment, 2026-12-09

The second dispatch, at `7673a3d8`, checked §1 and §6 against the code and stopped under §4 on
point 3's count. It also raised three smaller points of wording. The orchestrator confirmed all
four against the code. Each is an error in this prompt, not in the code. The user's word:
*"Yes, make the amendment with the relaxed rule and re-dispatch"*. **No rule, value or answer to
G3 changes.**

6. **Four details are corrected.**
   - **(a) §6 point 3's count is wrong.** It said the analytic calls number "eight per row". They
     number 0, 8 or 16. `analytic_integral` calls `_three_bessel_integrals` once for each Bessel
     order, $\nu = 0.5$ and $2.5$ (`ComputeTargets/QuadSourceIntegral.py`, around lines 1598
     and 1610). Each order takes `_three_bessel_Levin`'s eight `adaptive_levin_sincos` calls only
     when its Levin range is non-empty (around line 1144); otherwise it takes `_three_bessel_quad`.
     The census agrees: 107,416 analytic calls at each `rtol` is 8 × 13,427 Levin-path orders over
     9,280 rows. The docstring either gives no count, or says "eight per Bessel order that takes
     the Levin path". The rest of point 3 stands: these calls do not enter `total_converged`, and
     their flag is `metadata["analytic"]["converged"]`.
   - **(b) §1.1 point 1:** a leaf at depth $d$ spans **at most** $2^{-d}$ of the call's span:
     exactly $2^{-d}$ of the depth-0 leaf it descends from. A windowed call is seeded with several
     depth-0 leaves (`AdaptiveLevin/levin_quadrature.py`, around lines 5736–5771). The figure
     $2^{-20} \approx 10^{-6}$ stays.
   - **(c) §6 point 1, second bullet:** for "its running budget test unmet", read "its budget test
     unmet: the running test, or its confirmation on the re-summed returned sums". A call whose
     running test passes but whose re-sum check fails, with no leaf left to refine, also stops
     with its unchecked leaves (around lines 5839–5868). The rounding-edge paragraph stands.
   - **(d) §1.1 point 4, last bullet:** for "raising the cap changes no call's class", read
     "raising the cap changes no call's convergence". The capped call's class in D-conv does
     change: at the cap at cap 20, floor-limited at caps 24 and 28. The comment may say so, or
     leave the class to the records.

7. **§4's second bullet is narrowed.** Twice, a detail of this prompt's was wrong while the
   statement it served was right, and each time the agent rightly stopped. From this amendment:
   - **These remain stops**, as §4 has them: what `total_converged` ANDs; how the `atol` share is
     formed, and where the `1 + z_response` scaling falls; whether `numeric_quad` carries a flag
     into the row; the terms of the cap rule and of the `converged` expression; any number that
     cannot be found in, or differs from, Part D's records or the board's §2.4; §3's check; and the
     seven roots.
   - **Any other detail** of this prompt's that the code contradicts — a mechanism's wording, a
     count of calls or leaves the records do not hold, a line number, how a step is phrased — and
     whose correction does not change what the statement concludes: the agent writes what the code
     does, citing its lines. It records each such case in the log as a deviation classed
     `IMPLEMENTATION CHOICE`, quoting this prompt's text and the code's lines. The orchestrator
     checks each one in review.
   - **When in doubt** whether a correction changes what a statement concludes, it is a stop.
