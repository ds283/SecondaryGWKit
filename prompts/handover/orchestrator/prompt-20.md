# Orchestrator note — prompt 20, the `Collocation` package

**Prompt:** [`../20-the-collocation-package.md`](../20-the-collocation-package.md) ·
**Written:** 2026-12-15 · **Runs:** on the laptop, in a worktree of its own. It is Ray-free, with no store and no
lock. **It changes production code:** `AdaptiveLevin/levin_quadrature.py` and a new package. **One stop**, after
the review, with the result put to the user.

## 0. Before dispatch

- **The dispatch SHA** is the commit that lands this note and the prompt on `handover-remedial`. The prompt runs on
  the laptop, so it needs no push.
- **Prompt 14 is paused** at its Part A stop, in `../SecondaryGWKit-handover-14` on `handover-14-b2a`, with
  uncommitted Part A edits. **Do not touch that worktree.** Prompt 14 calls `AdaptiveLevin`; this prompt must leave
  Levin's results bit-identical, which is what makes it safe to land under a paused prompt.
- **Commit by explicit path.**

## 1. Set-up and the Gate

1. **Discovery.** Run `./venv/bin/python -m runregistrykit list` in the main checkout. Report anything running or
   stale.
2. **The worktree.**
   - Create it with `git worktree add -b handover-20-collocation ../SecondaryGWKit-handover-20 <dispatch SHA>`.
   - Symlink `./venv` into it. Add `venv` to `.git/worktrees/SecondaryGWKit-handover-20/info/exclude`, creating its
     `info/` directory if it is missing.
3. **Take the seven roots' counts yourself**, at the dispatch SHA, in the worktree. Re-read the prompt's Gate.
4. **Touch a marker** in your scratchpad, for the review's scope check.

## 2. Dispatch

- **Dispatch one fresh-context Opus subagent.** Give it the prompt, the dispatch SHA, the worktree's path and this
  note's §0.
- **Tell it to take §2.1's "before" record first,** before any edit, and to stop if it cannot reach every path
  §2.1 lists.
- **Tell it that the package knows nothing about cosmology.** No break point and no standoff is a literal; the
  problem, the points and the settings are its callers'. A solver that cannot be written that way is a stop.
- **Tell it that the record's §1 must answer Q1–Q7 of the prompt's §0.1 directly**, each with a number.
- **Relay every question it asks to the user word for word.** Do not answer for the user. A likely one: an
  existing `AdaptiveLevin` test that reaches into a moved function in a way the alias does not serve.
- **The subagent commits nothing.** The commit is yours, after the review.

## 3. The review: nine checks

1. **Scope.**
   - `git status --short` in the worktree lists only the paths of the prompt's acceptance item 10.
   - `find -newer <marker>` across the main checkout and `var/` shows nothing else written.
   - `git diff <dispatch SHA> -- AdaptiveLevin/tests` shows only new files.
2. **Levin's identity.**
   - Check out the dispatch SHA's `AdaptiveLevin/levin_quadrature.py` into a scratch copy of the tree, or use a
     second worktree. Run `levin_identity.py` there yourself, and on the subagent's tree, each in a fresh process.
     Compare the two outputs with `cmp`, and against the committed `out/levin_before.json` and
     `out/levin_after.json`.
   - Check that the outputs show each path of §2.1 reached.
3. **The move.**
   - `grep -rn 'def _chebyshev_base\b\|def chebyshev_matrices\|def _cc_weights' --include='*.py'` outside `docs/`
     and `prompts/` finds nothing in `AdaptiveLevin/`. The package's four functions are the old bodies: diff
     them against the dispatch SHA's.
   - `AdaptiveLevin` imports no project module but `Collocation`.
   - `_format_time`'s test passes, and the two log messages' format strings are unchanged.
4. **The boundary tests.** Read both. Add a forbidden import to a scratch copy of one module of each package, run
   the test, and see it fail. Then remove the import.
5. **The equivalence.** Re-run `harness_equivalence.py` yourself.
   - The substituted-matrix run reproduces the harness's $K_c$ bit for bit.
   - $K$ against `run_K(restart="continuous")`: bit for bit, or the stated cause checked by reading the two pieces of
     arithmetic side by side.
   - Recompute $\max\lvert D_{\rm package} - D_{\rm Trefethen}\rvert$ at degree 24 yourself.
6. **No literal, no global state.**
   - Grep the package for float literals. Each one must be a tolerance, a limit or a constant of the method, named
     at module level with its basis.
   - `grep -rn 'seterr\|set_printoptions' Collocation/` finds nothing.
   - Every solver function takes the points as an argument.
7. **The refusals.** Read the three tests, and check that each would fail if the refusal were removed: comment it
   out in a scratch copy and run the test. Check that `refuse=False` is the only path that returns a failed solve.
8. **The comments.** The two comments of the prompt's §2.6 are at the functions named. Each names its issue by its
   full board slug, and each figure in them matches its source document. Check each figure there yourself, not
   through the log.
9. **The suites and the records.**
   - Run all eight roots yourself. Only `AdaptiveLevin/tests` rises among the seven old roots, by the new tests
     alone.
   - `CLAUDE.md` names eight roots.
   - `black --check` is clean on every new and changed file.
   - Every output names its script's SHA-256.
   - Every relative link resolves.
   - The log classifies every deviation.
   - The record's §1 answers Q1–Q7, and each number traces to an output.

## 4. After the review

**Make one commit** on `handover-remedial`, holding:
- the code, the tests, `CLAUDE.md`, the records, the document and the log;
- the board's row and item for 20, and anything `issues.md` opens;
- `docs/OPEN_ISSUES.md` to match, counted;
- this directory's README row for 20.

Afterwards, remove the worktree with `git worktree remove`, once the commit has been checked.

**Then put the result to the user, in plain terms:** the answers to Q1–Q7 from the record's §1, in order, each
with its number. Remind them that the question of `AdaptiveLevin`'s lazy `mpmath`, `seaborn` and `matplotlib`
imports is still theirs (design §2, P1). **Prompt 21, the adapter, is written after the user has seen the result.**

## 5. Stops

Relay the subagent's stops verbatim; do not adjudicate them. Never push without the user's word.
