# Prompt 08b — stale text about convergence and `atol`, left by 08a

**Campaign:** [`README.md`](README.md) · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-09, on the user's word after 08a's review: *"Yes, push, write the residue commit,
and write 08b"*. **Added before dispatch,** the same day: a third warning in §1.3, the depth-cap
warning, which the orchestrator found while writing the note (*"Yes, push it, write the orchestrator
note and dispatch 08b"*).

**What it is.** 08a (`6cd4257f`) wrote G3's answers into `DEFAULT_LEVIN_MAX_DEPTH`'s comment and
`QuadSourceIntegral.total_converged`'s docstring. Its prompt confined it to those sites, so its log
recorded, under **Observations not acted on**, six neighbouring texts that now disagree with what it
wrote or with the code: `logs/08a-cap-basis-and-total-converged.md`, items 1–3 and 5–7. 08b corrects
those six texts, and one more of the same kind (§1.3's third message), and nothing else. Item 4, the rounding edge, is not among them: it stays an
observation.

**Where it runs:** on the laptop only, by a fresh-context subagent, in the main checkout at `HEAD`.
No Ray, no store, no Mac Studio. One commit.

**Changes no computed value.** Only comments, docstrings and the text of three log messages change.
§3's check certifies this, so `CLAUDE.md` rule 7's rehearsal pair does not apply.

**Opens and closes no issue.** The issues 08a's docstrings name stay open, and the texts below may
name them.

**Recommended model:** **Opus**.

**Read first:**
1. 08a's log, `logs/08a-cap-basis-and-total-converged.md`: **Observations not acted on**, and
   **Deviations from the prompt**.
2. What 08a wrote, which the six texts must agree with: `DEFAULT_LEVIN_MAX_DEPTH`'s comment
   (`AdaptiveLevin/levin_quadrature.py`) and `QuadSourceIntegral.total_converged`'s docstring
   (`ComputeTargets/QuadSourceIntegral.py`).
3. The code each text describes. In `_adaptive_levin`: `_refinable`, step 1 of the loop (the budget,
   the lazy trust check, the node-limited stop), step 3, and the block that computes `budget_met`
   and `converged` and logs the not-converged warnings. In `QuadSourceIntegral.py`: how `atol_sub`
   and `atol_group` are formed, and where value and `abserr` are scaled by `1 + z_response`.

**Gate:**
- the main checkout's `git status --short` is empty;
- `./venv/bin/python -m runregistrykit list` shows nothing `running` or stale on the laptop;
- the seven roots' counts are taken at the dispatch `HEAD` (`CLAUDE.md`).

---

## 1. The six texts

**Each text is written from the code at `HEAD`.** What follows says what each must conclude, not how
to word it, and not every step of the mechanism. Where this prompt's description of a mechanism
differs from the code, write what the code does (§4 says when that is a stop). Keep each text near
its present length: a pointer to 08a's comment or docstring is better than restating it.

### 1.1 `adaptive_levin_sincos`'s docstring entry for `"converged"` (08a observation 1)

It must say:
- when `"converged"` is True, as the `converged` expression has it: all three of its terms;
- the ways it is False, and that they differ in kind. A budget unmet with no leaf left to refine,
  and the node-limited stop, are budget misses. An untrusted leaf, or a guarded leaf re-solved at
  `depth_max`, makes it False by a term of its own, and need not hold the loop's stop open.

It must no longer say that False means no subinterval could be refined further. It may point to
`DEFAULT_LEVIN_MAX_DEPTH`'s comment for the rule at the cap.

### 1.2 The comment on the returned `"converged"` key in `_adaptive_levin` (08a observation 2)

The same content in brief, or a pointer to §1.1's entry. It must not list fewer ways to be False
than the code has.

### 1.3 The not-converged and depth-cap warnings in `_adaptive_levin` (08a observation 3)

Three log messages are corrected, **in their string constants only**. Their calls, their arguments,
and the order of those arguments do not change.
- **The first warning**, logged for every unconverged call, says that the aggregate error estimate
  exceeds what was requested. That is false for a call that is unconverged only by the untrusted
  or guard term. It must state the call's figures without claiming that the error exceeds the
  request.
- **The branch that is not node-limited** says that no leaf could be refined further, and advises a
  larger `depth_max`. Neither holds in general:
  - A call that stopped on its budget, and is False only by the untrusted or guard term, may have
    had leaves it could still refine.
  - G3's basis, which 08a wrote into `DEFAULT_LEVIN_MAX_DEPTH`'s comment, is that raising the cap
    changed no census call's convergence at 08's code.

  The message must report its counts without either claim. It may keep the other advice, if that
  advice is still sound.
- **The depth-cap warning**, logged after the health-check comment whenever bisection reached
  `depth_max`, says that the call's error budget was unmet. A call can reach `depth_max` and still
  meet its budget, for example with an untrusted leaf, or a guarded leaf re-solved, at the cap. The
  message must not claim the budget unmet. The health-check comment above it may be corrected in
  the same way, if it makes the same claim.

If a message cannot be made true without a change to its arguments or to the code around it, that
is a stop (§4).

### 1.4 The `atol_sub` comment in the function that assembles the row (08a observation 5)

"The caller's atol bounds the whole integral" is replaced. The comment must say what the shares
are: shares of the row's `atol` by log-width, summing to `atol` over the sub-intervals, in the
integral's unscaled units. It must point to `total_converged`'s docstring for the bound the row
meets. The rest of the comment stays, unless it is also wrong.

### 1.5 `phase_group_Levin_integral`'s docstring, its paragraph on `atol` (08a observation 6)

"So that the linear sum of the groups' error bounds is bounded by atol" is replaced. The paragraph
must say:
- the groups' shares sum to the sub-interval's `atol`, in unscaled units;
- the returned `"abserr"` is scaled by `1 + z_response`;
- a group's request is the larger of its share and `rtol` times its own value, so the groups' errors
  are not bounded by `atol` alone.

It may point to `total_converged`'s docstring. The `:return:` that 08a amended stays as it is.

### 1.6 A test docstring's stale reference (08a observation 7)

`ComputeTargets/tests/test_phase_groups.py`, `test_G_only_regime_is_the_current_Levin_integrand`,
cites `WKB_Levin_integral` and `QuadSourceIntegral.py:1099-1105`. No such function exists, and those
lines are something else. The docstring names the function that hands this integrand to the driver
at `HEAD`, without line numbers. The test's code is not touched.

### 1.7 What it does not do

- It changes no code but the string constants of §1.3: no value, default, rule, flag or condition.
- It does not touch `DEFAULT_LEVIN_MAX_DEPTH`'s comment or `total_converged`'s docstring, which are
  08a's and were reviewed. If one of them is wrong, that is a stop.
- It does not touch `docs/spec/`, any record under `docs/` (copies of the driver among them), any
  other test, or the rounding edge.

## 2. Tests

**None is added.** The seven roots, before and after: every count is equal, and a fall is a stop.
The known wall-clock flake (`test_tk_wkb_phase` `test_wall_time_per_object`) is re-run once in
isolation before it is called a flake, and the log says so.

**Before editing §1.3,** search the seven test roots for any test that matches the three messages'
text (`assertLogs`, or a substring of either message). If one does, stop (§4).

## 3. The check: nothing changed but text

A script, `docs/levin-phase-floor/08b/scripts/ast_check.py` (formatted with `black`), certifies the
change. It may begin as a copy of 08a's `docs/levin-phase-floor/08a/scripts/ast_check.py`; 08a's copy
is a record and is not edited. For each changed `.py` file, it compares the dispatch `HEAD`'s blob with
the working tree:
- parse both with `ast`, and remove every docstring, as 08a's script does;
- in both, replace with a fixed placeholder every string constant that is an argument, or part of an
  argument (an implicit concatenation is one constant), of a call to `_logger.warning`;
- compare `ast.dump(…, include_attributes=False)`. The two must be equal for every file.

It also lists every string constant that differs, with its enclosing function and line, and checks
that each one lies inside a `_logger.warning` call in `_adaptive_levin`. Any other difference is a
failure.

It writes `docs/levin-phase-floor/08b/ast_check.out`: its own SHA-256, the dispatch SHA, each file's
two blob SHAs, the verdict per file, the docstrings that changed (by qualified name) and the log
strings that changed.

**Two deliberate breakages** are run before the script is trusted, and both are recorded:
1. `DEFAULT_LEVIN_MAX_DEPTH = 21`: the file must be reported unequal.
2. A string constant outside any log call, such as the returned dict's key `"converged"` changed
   to `"converged_"`: the file must be reported unequal.

Revert each, run the check again, and record the clean run.

`git diff --stat` names only the three files of §1 and the records of §5.

## 4. Stop conditions — stop and ask

- **The Gate** fails.
- **A substantive contradiction.** The code contradicts what §1 says a text must conclude. Examples:
  the terms of `converged`; whether a term need not hold the stop open; how the `atol` shares are
  formed, or where `1 + z_response` falls; or a §1.3 message that cannot be made true in its
  string constants alone. Report what the code does, with lines.
- **08a's text is wrong:** `DEFAULT_LEVIN_MAX_DEPTH`'s comment or `total_converged`'s docstring
  contradicts the code. Report it; do not edit it.
- **A test matches a §1.3 message** (§2).
- **§3's check** reports a file unequal, a changed string outside the allowed calls, or a breakage
  not caught.
- **A seven-roots count falls,** or any count changes.

**Any other difference** between this prompt and the code is not a stop. That covers a mechanism's
wording, a line number, a name, or how a step is described, where correcting it does not change
what the text must conclude. Write what the code does, citing its lines, and record it in the log
as an `IMPLEMENTATION CHOICE` deviation, quoting this prompt's text and the code's lines. **When in
doubt** whether a correction changes the conclusion, stop.

## 5. Records

- `black` on the changed `.py` files and on `ast_check.py`.
- `docs/levin-phase-floor/08b/`, holding `scripts/ast_check.py`, `ast_check.out` and the breakage
  runs.
- `logs/08b-stale-convergence-text.md`, in README §5.1's form:
  - **Predictions and verdicts** says that 08b has none, because it changes no value;
  - it records the two seven-roots tables and §3's results, and quotes each of the six texts before
    and after;
  - **Observations not acted on** includes anything stale the agent found nearby.
- The board: 08b's row in §1, with the code commit. No §3 or §4 entry moves.
  `docs/OPEN_ISSUES.md` changes only if the agent opens an issue.
- **One commit**, in `CLAUDE.md`'s form.
