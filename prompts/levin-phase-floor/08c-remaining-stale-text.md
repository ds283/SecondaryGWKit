# Prompt 08c — the remaining stale text found by 08b

**Campaign:** [`README.md`](README.md) · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-09, on the user's word after 08b's review: *"Yes, push, write the residue
commit, and write 08c"*.

**What it is.** 08b (`619c6820`) corrected six texts about convergence and `atol`. Its log, under
**Observations not acted on** (`logs/08b-stale-convergence-text.md`), records five more:
- item 1, 08a's `total_converged` docstring (which 08a's review missed);
- item 2, `_adaptive_levin`'s step list;
- item 4, the depth-cap warning's second line;
- item 5, `phase_groups.py`'s stale references;
- item 6, a typo in warning and error messages.

08c corrects those five, and nothing else. Item 3, the rounding edge, stays an observation, and so
does every text whose only fault is that edge.

**Where it runs:** on the laptop only, by a fresh-context subagent, in the main checkout at `HEAD`.
No Ray, no store, no Mac Studio. One commit.

**Changes no computed value.** Only comments, docstrings, and the string constants of some log
messages and exception messages change. §3's check certifies this, so `CLAUDE.md` rule 7's
rehearsal pair does not apply.

**Opens and closes no issue.**

**Recommended model:** **Opus**.

**Read first:**
1. 08b's log, **Observations not acted on**, and 08b's prompt `08b-stale-convergence-text.md` §1.1
   and §1.3. These are the texts 08c must agree with.
2. `adaptive_levin_sincos`'s `"converged"` entry and the comment on the returned key, as 08b left
   them; and `DEFAULT_LEVIN_MAX_DEPTH`'s comment (08a).
3. The code each text describes. In `_adaptive_levin`, read step 1 of the loop, the `converged`
   expression, and the depth-cap warnings. Read `ComputeTargets/phase_groups.py` against
   `ComputeTargets/QuadSourceIntegral.py` at `HEAD`.

**Gate:**
- the main checkout's `git status --short` is empty;
- `./venv/bin/python -m runregistrykit list` shows nothing `running` or stale on the laptop;
- the seven roots' counts are taken at the dispatch `HEAD` (`CLAUDE.md`).

---

## 1. The texts

**Each text is written from the code at `HEAD`.** What follows says what each must conclude, not
how to word it. Where this prompt's description of a mechanism differs from the code, write what
the code does; §4 says when that is a stop. Keep each text near its present length.

### 1.1 `total_converged`'s docstring (08b observation 1)

"False means what it always has: some Levin call did not meet its request" must stop implying a
budget miss. A call that is False only through the untrusted or guard term met its budget; the
sentence says that some Levin call did not converge. The rest of the paragraph's list may name the
window stop beside the chase stop, as 08b's driver entry does. Nothing else in the docstring
changes.

### 1.2 `_adaptive_levin`'s docstring, its step list (08b observation 2)

Step 1, "If E_call meets the request, stop: converged", must not say the call is converged. A call
that stops there is converged unless it returns an untrusted leaf, or a guarded leaf re-solved, at
`depth_max`, and the text must say so or point to where the docstring does. Step 4 ("stop:
unconverged") is the rounding edge's claim, and is **not** touched. Nor is the comment above
`budget_met`.

### 1.3 The depth-cap warning's second line (08b observation 4)

This is a separate `_logger.warning` with no arguments: "consider relaxing atol/rtol, or check that
the phase function is accurate enough…". Its advice presumes an unmet budget, which the first line,
as 08b left it, no longer claims. Make the advice conditional on the budget being unmet, or
otherwise true of every call that logs it, **in its string constant only**.

### 1.4 `ComputeTargets/phase_groups.py`'s stale references (08b observation 5)

The module docstring and `PhaseGroup.levin_theta`'s docstring cite `WKB_Levin_integral` and
`WKB_Levin_integral.Levin_deriv`. They also cite line numbers in `QuadSourceIntegral.py` and
`levin_quadrature.py` that no longer point at what they name. Every such reference is replaced:
- with the name of what does that job at `HEAD` (a function, a constant such as
  `LEVIN_USE_THETA_DERIV`, or a construct), and **no line numbers**;
- or, if nothing at `HEAD` does that job, by a sentence saying what the module does, without the
  reference.

"The existing code" and "currently", where they mean the code as it was before phase groups, are
corrected to match. Every other sentence of those docstrings stays as it is.

### 1.5 The `np.-inf` typo (08b observation 6)

In `AdaptiveLevin/levin_quadrature.py`, the messages reporting non-numeric values say "np.nan,
np.inf, or np.-inf". There are seven `_logger.warning` calls and the seven `raise ValueError(...)`
calls that follow them. Each "np.-inf" becomes "-np.inf", and nothing else in those strings
changes. If the count at `HEAD` differs from seven and seven, correct every instance, and record
the count.

### 1.6 What it does not do

- It changes no code but the string constants of §1.3 and §1.5: no value, default, rule, flag or
  condition.
- It does not touch the rounding edge's texts (step 4 of §1.2's list, the comment above
  `budget_met`), or any text 08a or 08b wrote other than §1.1's sentence.
- It does not touch `docs/spec/`, any record under `docs/` (copies of the driver among them), or
  any test.

## 2. Tests

**None is added.** The seven roots, before and after: every count is equal, and a fall is a stop.
The known wall-clock flake (`test_tk_wkb_phase` `test_wall_time_per_object`) is re-run once in
isolation before it is called a flake, and the log says so.

**Before editing §1.3 and §1.5,** search the seven test roots for any test that matches the
messages' text: `assertLogs`, `assertRaisesRegex`, or a substring of a message, including
"non-numeric". If one does, stop (§4).

## 3. The check: nothing changed but text

A script, `docs/levin-phase-floor/08c/scripts/ast_check.py` (formatted with `black`), certifies the
change. It may begin as a copy of 08b's script; 08b's copy is a record, and is not edited. For each
changed `.py` file, it compares the dispatch `HEAD`'s blob with the working tree:
- parse both with `ast`, and remove every docstring;
- in both, replace with a fixed placeholder every string constant inside an argument of a call to
  `_logger.warning`, or of a `ValueError(...)` that is raised;
- compare `ast.dump(…, include_attributes=False)`. The two must be equal for every file.

It lists every string constant that differs, with its enclosing function and line, and allows only:
- a changed constant inside the depth-cap warning's second `_logger.warning` in `_adaptive_levin`;
- a changed constant anywhere among the masked ones whose only change is "np.-inf" → "-np.inf",
  which the script checks by substitution.

Any other difference is a failure. It writes `docs/levin-phase-floor/08c/ast_check.out`:
- its own SHA-256 and the dispatch SHA;
- each file's two blob SHAs, and the verdict per file;
- the docstrings that changed, by qualified name;
- the strings that changed, each with the rule that allows it;
- the count of "np.-inf" fixes.

**Three deliberate breakages** are run before the script is trusted, each reverted and the check
run again, and all are recorded:
1. `DEFAULT_LEVIN_MAX_DEPTH = 21`: the file must be reported unequal.
2. A `ValueError` message changed other than the typo, such as one word dropped: it must be
   reported as a disallowed string.
3. A `_logger.warning` string outside `_adaptive_levin` changed other than the typo: it must be
   reported as a disallowed string.

`git diff --stat` names only the files of §1 and the records of §5.

## 4. Stop conditions — stop and ask

- **The Gate** fails.
- **A substantive contradiction.** The code contradicts what §1 says a text must conclude. For
  example: a call that stops at step 1 can never return an untrusted or guarded leaf at
  `depth_max`; a §1.3 message cannot be made true in its string constant alone; or a reference of
  §1.4 has a replacement whose meaning differs from what the sentence claims. Report what the code
  does, with lines.
- **A test matches a §1.3 or §1.5 message** (§2).
- **§3's check** reports a file unequal, a disallowed string, or a breakage not caught.
- **A seven-roots count falls,** or any count changes.

**Any other difference** between this prompt and the code is not a stop. That covers a mechanism's
wording, a line number, a name, or a count, where correcting it does not change what the text must
conclude. Write what the code does, citing its lines, and record it in the log as an
`IMPLEMENTATION CHOICE` deviation, quoting this prompt's text and the code's lines. **When in
doubt** whether a correction changes the conclusion, stop.

## 5. Records

- `black` on the changed `.py` files and on `ast_check.py`.
- `docs/levin-phase-floor/08c/`, holding `scripts/ast_check.py`, `ast_check.out` and the breakage
  runs.
- `logs/08c-remaining-stale-text.md`, in README §5.1's form:
  - **Predictions and verdicts** says that 08c has none, because it changes no value;
  - it records the two seven-roots tables and §3's results;
  - it quotes each text of §1.1–§1.4 before and after; for §1.5 it gives the count and one example;
  - **Observations not acted on** includes anything stale the agent found nearby.
- The board: 08c's row in §1, with the code commit. No §3 or §4 entry moves.
  `docs/OPEN_ISSUES.md` changes only if the agent opens an issue.
- **One commit**, in `CLAUDE.md`'s form.
