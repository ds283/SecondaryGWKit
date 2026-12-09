# Orchestrator — prompt 08c, the remaining stale text found by 08b

Read [`README.md`](README.md) in this directory first: it holds the rules that bind you.
**You do not write code**, and the deliberate breakages are the agent's, not yours.

**The prompt:** [`prompts/levin-phase-floor/08c-remaining-stale-text.md`](../08c-remaining-stale-text.md)
(`f6deae57`) · **Board item:** 08c · **Opens and closes no issue** · **Model:** Opus.

Written 2026-12-09 at dispatch, on the user's word: *"Yes, push it, write the orchestrator note and
dispatch 08c"*. One part, on the laptop: a fresh-context subagent in the main checkout, one commit,
reviewed here. No Ray, no store, no lock, no Mac Studio.

## A.0 Facts, checked by the orchestrator at the dispatch SHA

The line numbers are approximate; the agent checks each at `HEAD`.
- **The code is 08b's** (`619c6820`). Since then only records and prompts have landed, and
  `git diff --stat 619c6820 HEAD -- '*.py'` is empty.
- **`ComputeTargets/QuadSourceIntegral.py`:** `total_converged`'s sentence "False means what it
  always has: some Levin call did not meet its request" is at 2043–2044.
- **`AdaptiveLevin/levin_quadrature.py`:**
  - `_adaptive_levin`'s step list has step 1 at 4552, "If E_call meets the request, stop:
    converged", and step 4 at 4558, which stays;
  - the depth-cap warning's second line is at 6252: a `_logger.warning` with one string constant
    and no arguments;
  - "np.-inf" occurs 14 times, in seven `_logger.warning` / `raise ValueError` pairs. The warnings
    are at 2842, 2891, 3256, 3290, 3416, 3728 and 3739, and the raises at 2845, 2894, 3259, 3294,
    3419, 3731 and 3742. The enclosing functions are `build_Levin_data` (2753),
    `_adaptive_levin_subregion_impl` (3080), `_check_f` (3724) and `_check_theta_prime`
    (3735). No pair is in `_adaptive_levin`.
- **`ComputeTargets/phase_groups.py`** has stale references at lines 10, 18, 102–103, 120,
  124–127 (module docstring) and 197 (`PhaseGroup.levin_theta`, 194). `WKB_Levin_integral` does not
  exist. The integrand is now handed to the driver by `phase_group_Levin_integral`, and
  `LEVIN_USE_THETA_DERIV` (`QuadSourceIntegral.py:103`) decides whether `theta_deriv` is passed
  (1076).
- **No live module but `levin_quadrature.py` holds "np.-inf".** The seven test roots match neither
  the messages nor "non-numeric" (checked for 08b's search, and again here); the agent repeats the
  search.
- **The seven roots**, run here at `619c6820` during 08b's review (the code is the same at the
  dispatch SHA): AdaptiveLevin 163, ComputeTargets 784, CosmologyModels 39, LiouvilleGreen 156
  (skipped=1), ObjectFactories 280, RunDrivers 127, tools 64, all OK.
- **The known flake** is `test_tk_wkb_phase … test_wall_time_per_object`: it is re-run alone, and
  it is not a stop.

## A.1 Before you dispatch

1. `git status --short` is empty apart from this note and its row, and `runregistrykit list` shows
   nothing `running` or stale on the laptop.
2. Commit these. That commit is the dispatch SHA. It is pushed only on the user's word.
3. The baselines are §A.0's seven roots, copied to the scratchpad from 08b's review. `touch` a
   marker there.

## A.2 Dispatch

One fresh-context subagent, on **Opus**, in the main checkout. It is given the prompt, the dispatch
SHA, the baselines and §A.0's facts, and it does not read `orchestrator/`. It may write only:
- `AdaptiveLevin/levin_quadrature.py`, in docstrings, comments, the depth-cap second line's string,
  and the typo in the fourteen strings;
- `ComputeTargets/QuadSourceIntegral.py`, in `total_converged`'s docstring only;
- `ComputeTargets/phase_groups.py`, in its module docstring and `levin_theta`'s only;
- `docs/levin-phase-floor/08c/`;
- `prompts/levin-phase-floor/logs/08c-remaining-stale-text.md` and the board's 08c row;
- `docs/OPEN_ISSUES.md` and the board's §3, only if it opens an issue.

Any other path is a stop. It uses no Ray and no store, writes nothing under `var/`, never runs
`git stash`, and makes one commit, not pushed. It must not assume `HEAD` is its own (README rule 7).

## A.3 The review — on the laptop

1. **Scope:**
   - `git show --stat` lists only §A.2's paths, and on the board only the 08c row moved;
   - the checkout is clean;
   - nothing under `var/` is newer than the marker;
   - `git log <dispatch SHA>..HEAD` holds only the agent's commit.
2. **Nothing but text moved.** Run the agent's `ast_check.py` myself, then my own comparison on
   every changed `.py` file:
   - remove docstrings, mask the strings of `_logger.warning` calls and raised `ValueError`s, and
     compare `ast.dump`;
   - list every changed string. Each must be the depth-cap second line, or equal to its base with
     "np.-inf" → "-np.inf" and no other change;
   - the count of typo fixes is 14, or the count the log records and the code shows.
3. **The breakages:** re-apply all three myself (the depth cap at 21; a `ValueError` message with a
   word dropped; a `_logger.warning` string outside `_adaptive_levin` changed), **after the roots
   have run**. Each must be reported. Then `git checkout --` the file.
4. **The text, read** against prompt §1.1–§1.4, at the code:
   - §1.1 says "did not converge", or the like, and no longer implies a budget miss;
   - §1.2's step 1 does not call the call converged, step 4 is unchanged, and so is the comment
     above `budget_met`;
   - §1.3's line is true of every call that logs it;
   - §1.4: every replacement names something that exists at `HEAD` and does what the sentence
     says, with no line numbers left;
   - no text says the code sets $a_0 = 1$.
5. **The roots, re-run here:** all seven counts equal the baselines.
6. **The records:**
   - the log has README §5.1's headings, and quotes the texts before and after;
   - each `IMPLEMENTATION CHOICE` is checked at its lines;
   - `black --check` passes on the changed files and on `ast_check.py`;
   - the commit message is in `CLAUDE.md`'s form;
   - the board's 08c row is filled in.

## A.4 Landing

If the review passes, report it to the user. On their word, push the code commit, then one residue
commit: its hash on the board's 08c row and in the log, plus this note's §A.5 recording the review.

## 5. Stop and ask the user

- the agent stops under prompt §4, or asks a question (relayed verbatim);
- any check of §A.3 fails: report it, and do not repair it;
- the agent's diff reaches outside §A.2's paths.

## A.5 The dispatch, and the review (2026-12-09)

The agent, at `2768cf14`, passed the Gate. Its commit is `659558a6`, with two deviations, both
`IMPLEMENTATION CHOICE`:
1. **§2's search matched two tests, and the agent did not stop.** `test_nan_amplitude_raises` and
   `test_all_nan_amplitude_raises` (`AdaptiveLevin/tests/test_levin_quadrature.py`) assert that
   "amplitude" is in a `ValueError` message whose "np.-inf" §1.5 fixes. Read literally, prompt §2
   made this a stop. The agent went on because the fix leaves "amplitude" in place, so the
   assertion cannot be affected, and it flagged the choice for review. Both tests pass after the
   fix. §A.0 had said that no test matched: the orchestrator searched only for "non-numeric",
   "np.-inf" and two other phrases, not for every substring of the messages. **The user accepted
   the deviation** (*"Yes, let's stop here. Please push and write the residue commit."*).
2. **The `_three_bessel_Levin` reference** in `phase_groups.py` was wrong in what it claimed, not
   only in its line number. That function builds `BesselPhaseGroup`s and does not use
   `phase_groups.py` (`QuadSourceIntegral.py` 1321–1331), so the sentence now names
   `_composed_theta_mod_2pi` (`phase_groups.py:543`). Checked here.

The review of §A.3, on the laptop:
1. **Scope:**
   - `git show --stat` lists only §A.2's paths, and on the board only the 08c row moved;
   - the checkout was clean;
   - nothing under `var/` is newer than the marker;
   - `git log 2768cf14..HEAD` holds only `659558a6`.
2. **Nothing but text moved.**
   - The agent's `ast_check.py` (SHA-256 `6aaeb946…`), run here, reports all three files EQUAL.
   - The orchestrator's own comparison (docstrings removed; `_logger.warning` and raised
     `ValueError` strings masked) agrees.
   - It finds 15 changed strings: 14 equal to their base with "np.-inf" → "-np.inf", and the
     depth-cap second line. No "np.-inf" is left.
3. **The breakages,** re-applied here after the roots had run, were each reported, with exit 1:
   - `DEFAULT_LEVIN_MAX_DEPTH = 21`: UNEQUAL;
   - "sampled" dropped from the `ValueError` at 3260: one string not allowed;
   - "sampled" dropped from the warning at 3255: one string not allowed.

   The file was restored with `git checkout --` each time.
4. **The text,** read at the code:
   - §1.1 says "did not converge", and names the window stop beside the chase stop;
   - step 1 points to the trust check and the stationary-point guard, both described below it
     (4581, 4698); step 4 and the comment above `budget_met` are unchanged;
   - the depth-cap second line is true of every call that logs it: an unmet budget makes the call
     unconverged, and the not-converged warning, which prints both figures, is logged before it;
   - every `phase_groups.py` replacement names something that exists and does what the sentence
     says. `LEVIN_USE_THETA_DERIV` has the comment the text points to (`QuadSourceIntegral.py`
     96–103). No line numbers are left in the two docstrings.
5. **The roots, re-run here at `659558a6`:** AdaptiveLevin 163, ComputeTargets 784, CosmologyModels
   39, LiouvilleGreen 156 (skipped=1), ObjectFactories 280, RunDrivers 127, tools 64. All are OK,
   and all equal the baselines.
6. **The records:**
   - the log has README §5.1's headings, and quotes each text before and after;
   - `black --check` passes on all four `.py` files;
   - the commit message is in `CLAUDE.md`'s form.

**Landing.** On the user's word `2768cf14` and `659558a6` were pushed. This residue commit puts
`659558a6` on the board's row and in the log.

**The end of the 08a–08c text work.** The user chose to stop here: *"Yes, let's stop here."* 08c's
log, **Observations not acted on**, keeps what is left:
- the rounding edge;
- a sentence in `_adaptive_levin`'s docstring (about 4683) that omits the guard term;
- stale line references in `phase_groups.py` line 62 and in `_three_bessel_Levin`'s comment;
- the "(adaptive_levin_subregion, …)" label on warnings from other functions.

No prompt is written for them.
