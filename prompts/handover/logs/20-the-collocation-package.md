# Log 20 — The Collocation package

**Prompt:** prompts/handover/20-the-collocation-package.md, read at the dispatch SHA `d867763e`.
**Commit:** none (dispatch rule). The orchestrator commits after review.
**Model:** Claude Opus 5.5, in a Claude Code session on the laptop, as a dispatched sub-agent.
- **The worktree.** `../SecondaryGWKit-handover-20`, on `handover-20-collocation` at
  `d867763e2f58b5918b86a6a5aaec37781b258b25`. `HEAD` was the same at the start and at the end.
- **The context** was compacted once, after the Chebyshev tests and before the solver tests. Nothing was lost from
  the records.

**Date:** 2026-12-15, about 08:50–09:50 UTC.
**Result:** COMPLETE WITH DEVIATIONS. No stop condition arose.
- **The record.** [`docs/handover/COLLOCATION-PACKAGE.md`](../../../docs/handover/COLLOCATION-PACKAGE.md) answers
  Q1–Q7 in its §1.
- **What was not acted on** is in
  [`docs/handover/collocation-package/issues.md`](../../../docs/handover/collocation-package/issues.md).
- **Not touched:** `IMPLEMENTATION_STATE.md` and `docs/OPEN_ISSUES.md`.

## Recorded before any edit outside `docs/`

**`out/levin_before.json`**, written 2026-12-15 08:59:34 UTC:
- **mtime** epoch 1797325174;
- **SHA-256** `5040bdb84a671395592c29bf7f3e65e41ed7c3fece35cba096b72b85125b6f8f`.

It was written by `scripts/levin_identity.py` (SHA-256
`7f7697b5b5a4288b6dced98c1bcd1e0a5bbba0352059e71011d8336186b06369`, unchanged since). Its `git_head` is the dispatch
SHA, with `tree_dirty` true: the only files then present were the script and its output, both under `docs/`.

**Determinism.** Two trial runs into the scratch directory were byte-identical to each other and to the record.

**The first edit outside `docs/`** was `Collocation/chebyshev.py`, after 08:59:34. `levin_quadrature.py` was first
edited at about 09:18 (deviation 2).

## Timeline (UTC)

- **About 08:50–08:56: dispatch and the Gate.** The suites at the dispatch SHA were started at 08:55.
- **08:59: the identity record.** `levin_identity.py` written, and `levin_before.json` taken.
- **09:00–09:12: the package.**
  - `Collocation/chebyshev.py`, `problem.py`, `kummer_collocation.py`, `kummer_ivp.py` and `__init__.py`;
  - the stand-in, and the Chebyshev tests.
- **09:12–09:17: the rest of the tests.** The solver tests, and both boundary tests.
- **09:17: the equivalence record.** `harness_equivalence.py` written and trial-run.
- **About 09:18–09:19: the move.** The move and `_format_time` in `levin_quadrature.py`; `levin_after.json`
  taken at 09:19:25, byte-identical.
- **09:19:25.** The `ComputeTargets` suite at the dispatch SHA finished: 795, OK.
- **09:20: the after suites.** All eight roots started in the background, and the boundary failure check made.
- **09:21–09:25: corrections** to comments (deviations 12–14) and messages (deviation 15).
- **09:24: the record of record.** `harness_equivalence.py` run.
- **09:25–09:50:** the record, `issues.md`, this log, and the last suite results.

## What shipped

Nothing is committed. `git status --short` at the end:

```
 M AdaptiveLevin/levin_quadrature.py
 M CLAUDE.md
?? AdaptiveLevin/tests/test_levin_format_time.py
?? AdaptiveLevin/tests/test_levin_import_boundary.py
?? Collocation/
?? docs/handover/COLLOCATION-PACKAGE.md
?? docs/handover/collocation-package/
?? prompts/handover/logs/20-the-collocation-package.md
```

**Code** (black-clean). SHA-256 at the end:

| file | SHA-256 |
|---|---|
| `Collocation/__init__.py` | `b654adbe30ba10cc084bee2f360531d26719c7176204fd3c21c69d01500687b9` |
| `Collocation/chebyshev.py` | `f5fafba2a89c1402e7f97bf520fcda69d89b085e422d6f4fc038a8fcf38194d4` |
| `Collocation/problem.py` | `f80eacaddd3d7944b194cb72d2b60072dd8b6b0649486714c68fcfeea09570f9` |
| `Collocation/kummer_collocation.py` | `b89387f2874b8894f038ed577afd7925cb64e738463b7af5c2a130a5e83bb382` |
| `Collocation/kummer_ivp.py` | `a93ebaa2a3c24404f1870a02336d5b9a15dfd32d108d9acddd8af4b38c4f6d22` |
| `Collocation/tests/__init__.py` | empty |
| `Collocation/tests/standin.py` | `a09388c47afb517906f4440993c4724f3e3ac41146cea7eb2f9b26206dc2c37e` |
| `Collocation/tests/test_chebyshev.py` | `abd3002b7cb01adebc824d6ec2e2ecb56fb9e6c46c93c1be996271b8633bec42` |
| `Collocation/tests/test_kummer_collocation.py` | `44190e1139e357aab957a00679ff9134547950f15cf4413f3d2e33eb2de322c0` |
| `Collocation/tests/test_kummer_ivp.py` | `8d0ab61178a2fba52708569c68ae30ecb2a1a2c3907d2988918a3f8f86922506` |
| `Collocation/tests/test_import_boundary.py` | `2efd93ec176232214ff95b5f3aa75fa2a2831c697c5066fb1975ec5a7315a9a9` |
| `AdaptiveLevin/levin_quadrature.py` | `25cf64207da8d82ef9ad6801adc96dbf71b3a1e703288288c6eda0a76146d8cb` (dispatch: `b17dfecb…1f284`) |
| `AdaptiveLevin/tests/test_levin_import_boundary.py` | `6602359147500c6eea0eb0ae5b01e4950db0d9f5d85c17ae32a5b323f0cd99ad` |
| `AdaptiveLevin/tests/test_levin_format_time.py` | `94c65dd5bb4281fda83a8f8bb8228e9570f433978f6309a141411c52bbb3b7a3` |

**Records**, under `docs/handover/collocation-package/`:

| file | SHA-256 |
|---|---|
| `scripts/levin_identity.py` | `7f7697b5b5a4288b6dced98c1bcd1e0a5bbba0352059e71011d8336186b06369` |
| `scripts/harness_equivalence.py` | `aa762851b5c8ac6f2b146853399202400ab7d73d3eaea199d965b5e577adc642` |
| `out/levin_before.json` | `5040bdb84a671395592c29bf7f3e65e41ed7c3fece35cba096b72b85125b6f8f` |
| `out/levin_after.json` | `5040bdb84a671395592c29bf7f3e65e41ed7c3fece35cba096b72b85125b6f8f` |
| `out/harness_equivalence.txt` | `8638c9b12f8958d23e42e97741684d4d81feac91621f698b74159cc9d411bd0b` |
| `out/harness_equivalence.json` | `5edcd40b224c91b3b4a68e2d7ebdb47a1f80b0b0a09c21e76ed4c7c8007cd612` |

**What each output names.**
- The two `levin_*.json` name their script's SHA-256 and the git SHA; the tree was dirty for both.
- `harness_equivalence.{txt,json}` name the same, plus the SHA-256 of every harness copy it imports and of every
  `Collocation` module. Each of those matches the file at the end.

**Also:** `CLAUDE.md` (the eighth root), `docs/handover/COLLOCATION-PACKAGE.md`, and `issues.md`.

## The Gate

- **The checkout.** `git status --short` was empty, and `HEAD` was the dispatch SHA.
- **The registry.** `./venv/bin/python -m runregistrykit list`, run read-only in the main checkout, showed 131 runs:
  129 finished, 2 unknown, none running or stale.
- **No `Collocation` or `collocation`** existed at the repository root.
- **The grep `grep -rn '^from utilities\|^import utilities' AdaptiveLevin/`** found **two** lines, not one
  (deviation 1):
  - `AdaptiveLevin/levin_quadrature.py:241`;
  - `AdaptiveLevin/tests/test_levin_quadrature.py:21`.
- **The seven roots at the dispatch SHA,** all OK:

| root | tests |
|---|---|
| `AdaptiveLevin` | 163 |
| `ComputeTargets` | 795 (1,415 s) |
| `CosmologyModels` | 39 |
| `LiouvilleGreen` | 156 (skipped 1) |
| `ObjectFactories` | 285 |
| `RunDrivers` | 127 (skipped 1) |
| `tools` | 64 |

- **§2.1's before record** was taken before any file outside `docs/` was edited (above).

## Deviations from the prompt

1. **The Gate's grep finds two lines.** `STRUCTURALLY REQUIRED`.
   - The second line is `AdaptiveLevin/tests/test_levin_quadrature.py:21`, a test that imports `format_time` for its
     progress prints.
   - It cannot go: the prompt forbids editing an existing `AdaptiveLevin` test.
   - It is outside the library boundary of §2.5, and §2.2 lets a test import `utilities`. So I read the Gate as
     "one line in the library" and went on.
   - `issues.md` item 3.
2. **`levin_quadrature.py` was edited while the `ComputeTargets` before run was still finishing.** `IMPLEMENTATION
   CHOICE`.
   - **The timing.** The run started at 08:55:51 and ended at 09:19:25. The first edit to `levin_quadrature.py` was
     at about 09:18.
   - **Why the count is still the dispatch tree's.** `unittest discover` imports every test module, and with them
     `AdaptiveLevin`, before it runs any test. I checked that no `ComputeTargets` test spawns a process or reads
     `levin_quadrature.py`'s source: the only mention is in a docstring.
   - **No other edit overlapped a before run.** Every other root had finished by 08:59:31.
   - **The orchestrator's check.** It may re-run `ComputeTargets` at the dispatch SHA if it wants the before count
     from a run that overlapped nothing.
3. **An extra module, `Collocation/problem.py`.** `IMPLEMENTATION CHOICE`.
   - **What it holds:** the Protocol, `KummerSolveError`, `segments_between`, `interior_points` and the call counter.
   - **Why a module of its own:** both solvers need these, and neither should import the other.
4. **`Collocation/__init__.py` re-exports lazily (PEP 562).** `IMPLEMENTATION CHOICE`. An eager re-export would load
   `scipy.integrate` with every import of `AdaptiveLevin`, about 0.28 s measured with `-X importtime`. The reason is
   in a comment there.
5. **$K_c$ has two entry points.** `IMPLEMENTATION CHOICE`.
   - **`solve_collocation`** takes points, a standoff and the caller's `intervals(t_a, t_b)` rule.
   - **`solve_segments`** takes `(t_a, t_b, n0)` segments as given, as `kc_solver.solve_segments` does. The
     equivalence and the refusal tests need it.
6. **Renames inside the moved functions.** `STRUCTURALLY REQUIRED`. Each internal call follows its function's new
   name: `_chebyshev_base(N)` became `lobatto_base(N)`, and `_cc_weights_base(N)` became `cc_weights_base(N)`. The
   diff of the moved bodies against the dispatch SHA's is below.
7. **Docstring edits in the moved functions.** `IMPLEMENTATION CHOICE`, within §2.2's allowance.
   - **Names replaced:** `_adaptive_levin()` and "the adaptive driver" became "AdaptiveLevin's driver";
     `chebyshev_matrices()` became `lobatto_matrices()`; "The Levin endpoint extraction" became "AdaptiveLevin's
     endpoint extraction".
   - **Reflowed:** two paragraphs whose lines those replacements lengthened.
8. **Two imports removed from `levin_quadrature.py`.** `IMPLEMENTATION CHOICE`. The move left
   `from scipy.linalg import toeplitz` and the `floor` of `from math import floor, ceil` with no user. They went with
   it, and `ceil` stays.
9. **`integrate_kummer` refuses a bad stop.** `IMPLEMENTATION CHOICE`.
   - **The refusal.** A stop outside `[t0, t_top]`, or inside a standoff gap, raises `ValueError`.
   - **The harness's way.** It moves such stops itself (`hybrid.stop_t`).
   - **In the equivalence script,** stops go through `hybrid.stop_t` before both calls, so both sides see the same
     stops.
10. **`KummerSolveError` carries more than its message.** `IMPLEMENTATION CHOICE`. It has `.reason` (one of four
    class constants: `MAX_DEPTH`, `STRICT_TEST`, `RADAU_FAILED`, `STEP_CAP`), `.where`, and `.result`, which holds the
    diagnostics. The message is `"<reason>: <where>"`.
11. **Extra keywords.**
    - **`integrate_kummer` takes `refuse`, `step_cap` and `record_steps`**, all of which the prompt asks for.
      `IMPLEMENTATION CHOICE` only as to spelling.
    - **The equivalence runs $K$ at tolerance $10^{-10}$ as well as $10^{-11}$.** `IMPLEMENTATION CHOICE`: more runs,
      not a replacement.
12. **The $K_c$ comment's wording.** `IMPLEMENTATION CHOICE`, to match the source.
    - **"Disagreed by", not "wrong by".** The prompt says the addendum found accepted solves "wrong by 3.5e-4 rad".
      The source (COLLOCATION-DOMAIN.md §10.1) reports two accepted solves, at degree 24 and 32, that differ by that
      much. No exact solution entered, so the comment says "disagreed by".
    - **Figures added** from their sources: the condition numbers, and the spans of 75–1480 rad for "long".
13. **The $K$ comment says "of the envelope".** `IMPLEMENTATION CHOICE`. The prompt's "1.7–4.1e-4" is a ratio to the
    envelope (HYBRID-PHASE.md §5.3, the bar's definition). The unit is now stated.
14. **`STEP_CAP`'s basis comment was corrected** before the run of record. `UNINTENDED DRIFT`, found and fixed in
    this prompt.
    - **The wrong first version** cited HYBRID-PHASE.md §5.1, saying no cell of prompts 18 and 19 reached the cap.
    - **The fix.** §5.1 says only that $K$ completed. The cap itself is in §8: no run capped, and at most 11,738
      steps. The comment now cites §8, and prompt 18 only.
15. **Status strings print `t` as a plain float.** `IMPLEMENTATION CHOICE`. `solver.t` is a numpy scalar, whose
    `repr` printed `np.float64(...)` in the message.
16. **The test domains were chosen to keep `scipy.special` accurate.** `IMPLEMENTATION CHOICE`.
    - **The domains:** $K_c$ over $x$ = 1000 .. $e^3$; $K$ from $x = e^5$ up to $e^2$.
    - **Why they stop at $x = 1000$:** scipy's $\rho$ error is 7.2e-14 at $x = 1000$ but 3.7e-13 at $10^4$ (spot
      checks against mpmath at 50 digits). Above 1000 the reference's own error would not stay ten times below a
      1e-12-class threshold.
17. **How the null-point test asserts C3's band.** `IMPLEMENTATION CHOICE`.
    - **The band itself** (1.6–1.8e-12) is asserted only at C3's own cell, $T$ at $w = 2/9$.
    - **Every cell** asserts that the jump equals the exact solution's own change over $2\sigma$, to 1.5e-14. That is
      what the band turned out to be (`issues.md` item 1).
18. **Q3's segments are the tests' stand-in domain**, one segment and the null-point pair, at 1 interval per decade
    of $x$. `IMPLEMENTATION CHOICE`.
    - Q3 asks about "the stand-ins". These are the segments the tests use, run through both codes.
    - On them the harness's end nodes happened to be exact (`issues.md` item 5).

## Verification performed

**Q1, the identity.**
- `cmp out/levin_before.json out/levin_after.json` reports no difference, and both have SHA-256
  `5040bdb84a671395592c29bf7f3e65e41ed7c3fece35cba096b72b85125b6f8f`.
- 23 calls; the paths reached, in calls: plain 4, knots 2, stationary 9, Clenshaw–Curtis 18, double-double 18.
- `_chebyshev_base_corrections.cache_info()`: 1,184 hits and 3 misses, the same in both.

**The moved bodies against the dispatch SHA's.** `git show d867763e:AdaptiveLevin/levin_quadrature.py`, lines
2278–2433, was diffed against `Collocation/chebyshev.py`'s four functions. The only differences are the four
`def` names, the two internal calls, and the docstring phrases of deviation 7:
- `def` names: `_chebyshev_base` became `lobatto_base`, `chebyshev_matrices` became `lobatto_matrices`,
  `_cc_weights_base` became `cc_weights_base`, and `_cc_weights` became `cc_weights`.
- Unchanged: the decorators, the code lines and the read-only flags.

**The boundary tests' failure check.** Each check copied `AdaptiveLevin/` and `Collocation/` into a scratch root
(`utilities.py` linked), added one forbidden import there, and ran the test there. Clean, the AdaptiveLevin test ran
4 tests OK and the Collocation test 3 tests OK.

| added to the scratch copy | test | result |
|---|---|---|
| `from utilities import format_time` at module scope in `levin_quadrature.py` | `AdaptiveLevin` | FAILED (2): "'utilities' is a module of this repository" |
| `import mpmath` at module scope in `levin_quadrature.py` | `AdaptiveLevin` | FAILED (2): "'mpmath' may be imported only lazily, at its one site" |
| `import seaborn` inside `_format_time` | `AdaptiveLevin` | FAILED (2): "'seaborn' may be imported only lazily, at its one site" |
| `from AdaptiveLevin import levin_quadrature` inside `restart_across` | `Collocation` | FAILED (2): "imports 'AdaptiveLevin' (in restart_across)" |
| `import mpmath` at module scope in `chebyshev.py` | `Collocation` | FAILED (2): "imports 'mpmath' (in module scope)" |

The scratch root was deleted after the checks, and the worktree's files were never edited for them. The outputs are
in the scratch directory, `boundary_check/*.txt`.

**Every figure in the two §2.6 comments, with its source.**

| comment | figure | source |
|---|---|---|
| $K_c$ (`solve_segments`) | "a floor only for a top interval with 2 omega L >= 30", at degree 24 | COLLOCATION-DOMAIN.md §2.3 (":136: At degree 24 with $2\omega L \ge 30$, the floor is the list's bottom") |
| $K_c$ | "spans of 75-1480 rad on QCD" not established | `prompts/handover/IMPLEMENTATION_STATE.md:597`, the 17-kc entry ("For spans of 75–1480 it is not established") |
| $K_c$ | "disagreed by 3.5e-4 rad" | COLLOCATION-DOMAIN.md §10.1, :685–687 |
| $K_c$ | "condition numbers were 1.2e8 and 2.1e10" | the same lines ("$1.2\times10^8$ and $2.1\times10^{10}$") |
| $K$ (`restart_across`) | "wrong by 1.7-4.1e-4 of the envelope" | HYBRID-PHASE.md §5.3, :172; the envelope is the bar's denominator (§5.3) |

The issue slugs are as on the board:
- `[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]`, `IMPLEMENTATION_STATE.md:597`;
- `[18-k-restarted-with-the-same-state-at-a-break-point-is-not-the-continued-solution]`, closed, §4.

**The constants' bases.**
- `STRICT_COND` and `STRICT_SPAN`: HYBRID-PHASE.md §5.1, :111–114 (236, 107, 1.19e4, 5.31e5).
- `STEP_CAP`: HYBRID-PHASE.md §8, :244–249.

**Acceptance item 8.**
- **No break point or standoff is a literal in the package.** A grep of every float literal in `Collocation/*.py`
  finds only:
  - the named module constants (`STRICT_COND`, `STRICT_SPAN`, `LOCATE_SLACK`);
  - structural coefficients of the formulas (0.5, 2.0, 0.25 and the like).
- **Both solvers take `points` and `standoff` as arguments.**
- **No module calls `np.seterr`.** Both solvers use `with np.errstate(all="ignore")`, and two tests assert that
  `np.geterr()` is unchanged after a solve.

**The suites after** (the final tree, except where noted), all OK:

| root | before | after |
|---|---|---|
| `AdaptiveLevin` | 163 | 170 (+4 boundary, +3 `_format_time`) |
| `Collocation` (new) | — | 25, in 2.1 s |
| `ComputeTargets` | 795 | 795 |
| `CosmologyModels` | 39 | 39 |
| `LiouvilleGreen` | 156 (skipped 1) | 156 (skipped 1) |
| `ObjectFactories` | 285 | 285 |
| `RunDrivers` | 127 (skipped 1) | 127 (skipped 1) |
| `tools` | 64 | 64 |

The `Collocation` and `AdaptiveLevin` rows were re-run on the final tree after the last edits; the others were
started at about 09:20, after the move. The edits since then touch only:
- comments and status messages in `kummer_collocation.py` and `kummer_ivp.py`;
- test docstrings and constants' comments;
- the docstring of `Collocation/__init__.py`.

The other roots reach `Collocation` only through `AdaptiveLevin`'s import of `Collocation.chebyshev`, which is
unchanged since 09:19:49, before they started.

**Formatting.** `./venv/bin/python -m black --check` is clean on:
- `Collocation/`;
- `AdaptiveLevin/` (`levin_quadrature.py` and both new tests);
- `docs/handover/collocation-package/scripts/`.

**Scope (§4 item 10).** `git diff --stat d867763e` lists `AdaptiveLevin/levin_quadrature.py` and `CLAUDE.md`. The
untracked files are:
- `Collocation/`;
- the two new `AdaptiveLevin` test modules;
- `docs/handover/collocation-package/`;
- `docs/handover/COLLOCATION-PACKAGE.md`;
- this log.

**No Ray, no store, no lock.**
- Nothing was written outside the worktree except the scratch directory. A one-line temporary file written to
  `/tmp` by mistake was deleted at once.
- The harness copies' SHA-256s are unchanged; the record checks this at its end. No `__pycache__` is under
  `docs/handover/`.

## The review: commands to re-run

```bash
PYTHONPATH=. ./venv/bin/python docs/handover/collocation-package/scripts/levin_identity.py <scratch>/levin_check.json   # then cmp with out/levin_before.json
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. ./venv/bin/python docs/handover/collocation-package/scripts/harness_equivalence.py
PYTHONPATH=. ./venv/bin/python -m unittest discover -s Collocation/tests -t .
PYTHONPATH=. ./venv/bin/python -m unittest discover -s AdaptiveLevin/tests -t .
```

**What the equivalence re-run gives.** It overwrites `out/harness_equivalence.{txt,json}`. The numbers are
deterministic and the header records the tree's state. max|D_package − D_Trefethen| at degree 24 is 8.53e-13.

## Observations not acted on

In `docs/handover/collocation-package/issues.md`:
1. C3's 1.6–1.8e-12 is α's own change across the gap, not a disagreement between the solves.
2. With a null point, $K$'s states above it shift by O(σ), about 2e-12.
3. The Gate's grep finds two lines.
4. The tests' $K_c$ accuracy figure is mostly `scipy.special`'s own error.
5. The harness's end nodes were exact on the tests' segments.
6. No test reaches the Radau-failure refusal.
7. The Chebyshev caches are shared between `AdaptiveLevin` and the solvers.

## State handed to the next prompt

**Prompt 21** writes the adapter. It turns production's model into a `KummerProblem`, and chooses:
- the junction;
- `intervals`;
- the settings;
- the cache.

It then calls `solve_collocation` and `integrate_kummer`. Nothing in production calls the package yet.

## Orchestrator review (2026-12-15)

Added by the orchestrator after the subagent's report; nothing above is changed.

**Nine of nine checks pass.**
1. **Scope.** `git status --short` in the worktree lists only acceptance item 10's paths. Nothing newer than the
   dispatch marker (08:44:33) in the main checkout or its `var/` but `.git`'s worktree metadata.
   `AdaptiveLevin/tests` gains two files and changes none.
2. **Levin's identity.** `levin_identity.py` was re-run by the orchestrator, each in a fresh process, in a second
   worktree at `d867763e` (with only the script copied in) and on the subagent's final tree. The two outputs, and
   both committed records, are byte-identical (`cmp`), so the record holds for the tree as committed, after the
   corrections the timeline lists at 09:21–09:25. Every path is reached: plain 4, knots 2, stationary 9,
   Clenshaw–Curtis 18, double-double 18.
3. **The move.** The `def` grep finds nothing in `AdaptiveLevin/`. The four package functions, extracted with `ast`,
   differ from the dispatch SHA's bodies only in their names, the internal call renamed, and docstring wording that
   named `AdaptiveLevin`'s internals. `AdaptiveLevin` imports no project module but `Collocation.chebyshev`.
   `_format_time` equals `utilities.format_time` with its constants renamed, its test passes, and the two
   `_notify_progress` format strings are unchanged (only their arguments' function name changed).
4. **The boundary tests.** In a scratch copy, four forbidden imports were added one at a time: a lazy
   `import AdaptiveLevin` and a module-scope `import pandas` in `Collocation`; a lazy `from utilities import …` and
   a module-scope `import mpmath` in `levin_quadrature.py`. Each made its test fail; each restored copy passes.
5. **The equivalence.** `harness_equivalence.py` re-run: `.txt` and `.json` identical to the committed outputs but
   for the wall time (the committed files were restored). The substituted runs are bit-identical in 32 of 32; $K$
   in 32 of 32 runs, 1,328 of 1,328 states, so no arithmetic difference needed explaining.
   $\max\lvert D_{\rm package}-D_{\rm Trefethen}\rvert$, recomputed from Trefethen's `cheb.m` formula written
   afresh: $8.527\times10^{-13}$ at degree 24 and $5.912\times10^{-12}$ at 32, as recorded.
6. **No literal, no global state.** An `ast` walk of the package's float constants finds three beyond the trivial
   ($0$, $\tfrac12$, $1$, $2$, $4$): `STRICT_COND`, `STRICT_SPAN` and `LOCATE_SLACK`, each named at module level
   with its basis. No `seterr` or `set_printoptions`; `np.errstate` is used locally twice. `solve_collocation` and
   `integrate_kummer` take `points` and `standoff`; `solve_segments` takes the caller's segments (§2.4).
7. **The refusals.** In a scratch copy each of the three refusal branches was replaced by `if False:`; each
   refusal test then fails, and passes restored. `refuse=False` is the only path past them.
8. **The comments.** Both name their issues by the board's full slugs. Checked in the sources: $2\omega L \ge 30$ at
   degree 24 (`COLLOCATION-DOMAIN.md` §2.3); $3.5\times10^{-4}$ rad between two accepted solves with condition
   numbers $1.2\times10^8$ and $2.1\times10^{10}$ (§10.1, "differ by", so deviation 12's "disagreed by" is the
   faithful reading); spans 75–1480 rad (the board's `[17-kc-…]` entry); $1.7$–$4.1\times10^{-4}$ of the envelope
   for $T$ (`HYBRID-PHASE.md` §5.3). The constants' bases also check: 236 and 107, $1.19\times10^4$ and
   $5.31\times10^5$ (§5.1); 11,738 steps and no run capped at 200,000 (§8).
9. **The suites and the records.** All eight roots run by the orchestrator on the final tree (counts below).
   `CLAUDE.md` names eight roots. `black --check` is clean on `Collocation/`, `AdaptiveLevin/` and the scripts.
   Every output names its script's SHA-256, which matches. No relative link in the record, `issues.md` or this log
   is broken. The log classifies all 18 deviations. Every figure in the record's §1 was found in the outputs; the
   Q5 maxima were checked against out §4 line by line.

**The baseline.** The orchestrator's own seven-root run at the dispatch SHA, in the worktree, ran 08:44–09:09 UTC,
before the first edit outside `docs/` of a file any old root imports (`levin_quadrature.py`, about 09:18):
AdaptiveLevin 163, ComputeTargets 795, CosmologyModels 39, LiouvilleGreen 156 (1 skipped), ObjectFactories 285,
RunDrivers 127 (1 skipped), tools 64, all OK. So deviation 2's question is settled: 795 is the dispatch tree's.

**After**, on the final tree: AdaptiveLevin 170, Collocation 25, ComputeTargets 795, CosmologyModels 39,
LiouvilleGreen 156 (1 skipped), ObjectFactories 285, RunDrivers 127 (1 skipped), tools 64, all OK.

**Issues opened on the board** from `issues.md`: item 2 as
`[20-a-null-point-shifts-ks-states-above-it-by-the-standoff]`, item 3 as
`[20-adaptivelevins-tests-still-import-utilities]`, item 4 as
`[20-the-collocation-tests-cannot-see-a-kc-regression-below-1e-13]`, item 6 as
`[20-ks-radau-failure-refusal-has-no-test]`. Items 1, 5 and 7 are record notes, not defects; 1 and 7 are carried
in the board's item 20 for prompt 21.

**Orchestrator housekeeping.** A stray copy of `Collocation/kummer_ivp.py` was written to `/tmp/x` by a scratch
command during check 4, and deleted at once. The second worktree (scratchpad `wt-dispatch`) is removed with this
prompt's.
