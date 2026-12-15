# Orchestrator note — prompt 21, the exact-phase adapter

**Prompt:** [`../21-the-exact-phase-adapter.md`](../21-the-exact-phase-adapter.md) ·
**Written:** 2026-12-15 · **Runs:** on the laptop, in a worktree of its own. It is Ray-free, with no store and no
lock. **It adds production code that nothing calls:** `ComputeTargets/exact_phase.py`. **One stop**, after the
review, with the result put to the user.

## 0. Before dispatch

- **The dispatch SHA** is the commit that lands this note and the prompt on `handover-remedial`. The prompt runs on
  the laptop, so it needs no push.
- **Prompt 14 is paused** at its Part A stop, in `../SecondaryGWKit-handover-14` on `handover-14-b2a`, with
  uncommitted Part A edits. **Do not touch that worktree.** This prompt adds a module nothing imports, so it cannot
  change prompt 14's results.
- **Commit by explicit path.**
- **The prompt's §0.1 is a gap found while writing it:** prompt 20's `segments_between` refuses the zero-length
  segment a moved junction gives $K$, which prompt 19's `run_K` accepted. The prompt has the adapter do that first
  crossing itself. Make sure the subagent reads §0.1 before it writes the solve.

## 1. Set-up and the Gate

1. **Discovery.** Run `./venv/bin/python -m runregistrykit list` in the main checkout. Report anything running or
   stale.
2. **The worktree.**
   - Create it with `git worktree add -b handover-21-adapter ../SecondaryGWKit-handover-21 <dispatch SHA>`.
   - Symlink `./venv` into it. Add `venv` to `.git/worktrees/SecondaryGWKit-handover-21/info/exclude`, creating its
     `info/` directory if it is missing.
3. **Take the eight roots' counts yourself**, at the dispatch SHA, in the worktree. Re-read the prompt's Gate.
4. **Touch a marker** in your scratchpad, for the review's scope check.

## 2. Dispatch

- **Dispatch one fresh-context Opus subagent.** Give it the prompt, the dispatch SHA, the worktree's path and this
  note's §0.
- **Tell it that `state/rules.md` comes first,** with the bars, the sample and the comparison rules, before any
  script reads prompt 19's numbers. The bars are fixed by the prompt and are not to be loosened.
- **Tell it that the decomposition is the proof** (the prompt's §2.8, Q1). The production comparison only measures
  how far the intended differences carry. A decomposition that is not bit for bit is investigated to its
  arithmetic before anything else is run.
- **Tell it that the adapter is the only place cosmology meets the solvers.** No point and no standoff is a literal,
  and `Collocation/` does not change. A solve that cannot be written that way is a stop.
- **Tell it that the record's §1 must answer Q1–Q8 of the prompt's §0.2 directly**, each with a number.
- **Relay every question it asks to the user word for word.** Do not answer for the user. Likely ones: a structural
  fact that differs from prompt 19's on some cell, such as an acceptance decision flipped by the operators; and a
  reading over its bar.
- **The subagent commits nothing.** The commit is yours, after the review.

## 3. The review: nine checks

1. **Scope.**
   - `git status --short` in the worktree lists only the paths of the prompt's acceptance item 10.
   - `git diff <dispatch SHA> -- Collocation/` is empty.
   - `find -newer <marker>` across the main checkout and `var/` shows nothing else written.
   - `grep -rn "exact_phase" --include='*.py'` outside `docs/`, `prompts/` and `ComputeTargets/tests/` finds only
     the module itself.
2. **The decomposition, re-run by you.** On two sampled cells, a QCD cell whose junction moved and QCD $T$ at
   $k = 2.1637\times10^8$ (C2), each in a fresh process:
   - run the harness's cell live and check its readings against the JSON with `float.hex`;
   - run the record's decomposition for the same cell, and check it equals the live harness bit for bit, at every
     reading point, with the junction, segments, interval list and $K$'s step count.
3. **The production comparison, re-run by you.**
   - Re-run it on at least one shard, or ten cells including both models, both sectors and a moved junction. Check
     that it reproduces the recorded figures.
   - Recompute one cell's worst $\alpha$ and $R$ differences yourself, from the adapter's `read` and the JSON, without
     the record's comparison code.
   - Check the bars in `rules.md` are the prompt's, and that `rules.md` predates the outputs.
4. **The junction rule by hand.** For one moved and one unmoved QCD cell, compute $t_j$ yourself from
   `_cosmology_break_points`, `z_exit_subh_e5`, $x$ and the 150-rad test, and compare with the adapter's and the
   JSON's, bit for bit. Read the moved-junction crossing in the code: it must be `restart_across` at $u_b$, then
   `integrate_kummer` from $u_b + \sigma$.
5. **No literal; the coefficients.**
   - Grep `exact_phase.py` for float literals. Each must be one of the prompt's §2.1 settings or a named constant
     of the method, with its basis.
   - The points come only from `_cosmology_break_points`, and the standoff only from `BREAK_POINT_STANDOFF`.
   - Read `SectorProblem` beside `kc_solver.Interval` and `hybrid.alpha_lead`/`friction_t`: the same operations in
     the same order.
6. **The stop set and scheduling.** Read the stop set's construction against the prompt's §2.4. Run the scheduling
   test. Then, in a scratch copy, make a short integration add its result to the stop set, and see the test fail.
7. **The cache and the refusals.** Read the key, the guard and the cap. In a scratch copy:
   - drop `store_id` from the key, and see a test fail;
   - cache a failed solve, and see a test fail.

   Check that each refusal test reaches its reason through the adapter, and that the note names $k$ and the sector.
8. **The comments.** The three comments of the prompt's §2.7 are at the code named. Each names its issue by its full
   board slug, and each figure in them matches its source document. Check each figure there yourself, not through
   the log.
9. **The suites and the records.**
   - Run all eight roots yourself. Only `ComputeTargets/tests` rises, by the new tests alone.
   - `black --check` is clean on every new and changed file.
   - Every output names its script's SHA-256, and the SHA-256 matches the committed script.
   - Every relative link resolves.
   - The log classifies every deviation and records each test's mutation.
   - The record's §1 answers Q1–Q8, and each number traces to an output.

## 4. After the review

**Make one commit** on `handover-remedial`, holding:
- the code, the tests, the records, the document and the log;
- the board's row and item for 21, and anything `issues.md` opens;
- the narrowing of `[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]` to the
  top-segment question (design §6), as a dated **Narrowed** line on its board entry, with its index row to match;
- `docs/OPEN_ISSUES.md` to match, counted;
- this directory's README row for 21.

Afterwards, remove the worktree with `git worktree remove`, once the commit has been checked.

**Then put the result to the user, in plain terms:** the answers to Q1–Q8 from the record's §1, in order, each
with its number. **Prompt 22, $T$ end to end, is written after the user has seen the result.**

## 5. Stops

Relay the subagent's stops verbatim; do not adjudicate them. Never push without the user's word.
