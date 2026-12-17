# Orchestrator — prompt 25, the seam's residue at the repaired code

Read [`README.md`](README.md) in this directory first: it holds the rules that bind you.
**You do not write code**, and the deliberate breakages are the agent's, not yours.

**The prompt:** [`prompts/handover/25-the-seam-residue-at-the-repaired-code.md`](../25-the-seam-residue-at-the-repaired-code.md)
**Board item:** 25 (replaces B2a; prompt 14 is superseded) · **Closes, if its acceptance holds:**
`[13-the-tlg-term-depends-on-the-levin-subdivision]` (items 6 and 7), `[00-tk-lg-truncation-floor]`
(`GkTk-remedial`) and `[07-lg-derivative-truncation-at-handover]` (`source-remediation`) (item 8)
· **Narrows:** `[05-numeric-region-…]`, `[06-source-spline-…]` · **Model:** Opus, for both parts.

It runs as [`prompt-14.md`](prompt-14.md) was to run: on the laptop, in a worktree of its own, one
subagent continued across its stops. **§A**, Part A: the fixture, one commit; the agent stops and
you review. **§B**, Part B's launch: checks, `terms.md`, a registered run, one check, stop. You end
your turn; then the references' run (prompt §2.6) the same way. **§C**, Part B's records, after
the runs; you review and land.

## 0. The order, and why

- **Prompts 26 and 27 may run at the same time**, each under its own orchestrator: 26 on the Mac
  Studio, read-only; 27 on the laptop in its own worktree. Neither shares a file with this prompt
  except the board and `docs/OPEN_ISSUES.md`. Whichever lands second resolves those two by
  reading both sides, and re-counts the index. **One merge point to watch:** if 27's Part B
  changes `ComputeTargets/tests/test_quadsource_integral.py` or the $G$ policy's fixtures, and
  this prompt's Part A changes the same file, the second to land resolves it and re-runs
  `ComputeTargets/tests` before landing.
- **Commit your own records by explicit path** (`git commit -- <paths>`), never with a bare
  `git commit`. Other sessions work in the main checkout.
- **The laptop carries this prompt's runs.** Part B runs two cells at once for an hour or more.
  If 27 is running its roots at the same time, say so to the user before the launch; it is not a
  reason to wait.
- **The Mac Studio is not used.**

---

## A. Part A — the fixture

### A.0 Facts checked by the orchestrator

Check these at the dispatch SHA and pass them on, corrected if they have moved:
- `docs/handover/b2/scripts/b2_cells.py` hashes `0a8ae0ebdf6ff072…`, and imports at `HEAD`
  (checked 2026-12-17 at `e091b90c4`).
- The line references, at `e091b90c4`:
  - `test_quadsource_integral.py`: `Case` `:304`, `production_fixture` `:321`,
    `exact_with_the_geometry_of` `:537`, `TestAnalyticOracle` `:598`,
    `REALISTIC_LEVIN_THRESHOLD` `:629`, `test_realistic_fixtures` `:660`;
  - `test_g_phase_reanchor.py`: `_TableCsTauFixture` `:448`;
  - `tk_exact_phase_standin.py`: `const_w_model` `:137`, `prepare_T` `:229`, `run_T` `:255`,
    `reference_T` `:263`;
  - `gk_exact_phase_standin.py`: `exact_G` `:64`, `prepare_G` `:75`, `run_G` `:107`,
    `g_functions` `:161`.
- **Why the route matters.** The stand-ins drive production's payloads and `store()` through a
  fake Ray on prompt 21's constant-$w$ background. `Case` builds on `FakeModel`. Whether
  `FakeModel` can drive them is for the agent to find out; the prompt gives two fallbacks, each
  with its own check. $G$'s producer is optional: if it cannot be driven, $G$ stays as it is, and
  that is not a stop.
- **What prompt 14 stopped on is gone from production**, not hidden: the Liouville–Green `omega`
  is no longer what production stores (prompt 22). Since prompt 22 the fixture already stores the
  exact `M`, `dlnM_dz` and `omega`, so `test_realistic_fixtures` passes at `HEAD`. Part A's change
  is that the rows come from the producer, not from the fixture's own formulas. Expect moved
  numbers near $10^{-12}$, not the $10^{-3}$ prompt 14 saw.
- B2's checkpoint is `var/runs/handover-13-residue-20261027T110832/checkpoint.jsonl` in the main
  checkout, read only. B2-AT-HEAD's records are under `docs/handover/b2-at-head/`.
- B2's smoke-test deviation (log 13, item 8) is why no ladder cell may run before `terms.md`. The
  user accepted it at B2, and does not want it repeated.

### A.1 Before you dispatch

1. Commit the prompt, this note and the board's 25 row, **by explicit path**. That commit is the
   dispatch SHA.
2. `git worktree add -b handover-25-residue ../SecondaryGWKit-handover-25 <dispatch SHA>`; symlink
   `./venv` and add it to the worktree's `info/exclude`; `git status --short` empty there.
3. **Baselines**, in the worktree:
   - the eight roots, serially, with `uptime`;
   - `TestAnalyticOracle.test_realistic_fixtures` alone, with its printed rows saved: prompt 14's
     cell, `b=0.2 q-smooth x_resp=100`, is the number the agent reports against;
   - **B2's harness on one off-ladder cell**, `together` at $x_{\rm resp} = 300$, E and R, in a
     session scratchpad, with wall times. If it does not run, record why: prompt §2.4's
     B2-`R` control then falls away.
4. `touch` a marker in the scratchpad immediately before dispatch.

### A.2 Dispatch

One fresh-context subagent on **Opus**, given the prompt's path, the dispatch SHA, the worktree,
the baselines, and §0 and §A.0 of this note. It does not read `orchestrator/`. Tell it:
- **Work only in the worktree.** The main checkout is read only, for `runregistrykit list` and
  B2's checkpoint.
- **This turn is Part A only.** One commit on `handover-25-residue`, staged by explicit path: test
  modules under `ComputeTargets/tests/`, `prompts/handover/logs/25-the-seam-residue-at-the-repaired-code.md`
  and `prompts/handover/IMPLEMENTATION_STATE.md`. Anything else is a stop. No push, merge or
  rebase.
- Stop and ask at any of prompt §5's conditions.

### A.3 The review of Part A — six checks, in the worktree

1. **Scope.** Only §A.2's paths; no production file in the diff.
2. **The route.** Read the construction. If it is the producer on `FakeModel`, check that the
   captured rows are `store()`'s. If it is a fallback, check that its equality check exists and
   passes. For $G$: driven, or kept with a reason.
3. **Tests (a) and (b)'s numbers** are quoted, each with its bound's provenance. Run them.
4. **The roots, re-run here:** seven equal to the baselines; `ComputeTargets` up by exactly the
   tests added.
5. **Moved numbers** listed, prompt 14's cell among them; no tolerance changed (read the diff for
   bounds and constants).
6. **The breakage record and the log.** Three breakages, each caught and reverted; deviations
   classified; the board row says "Part A landed" and moves no issue; `black --check` clean.

---

## B. Part B's launch

Continue the same agent: Part A passed; now prompt §2.1–§2.5. Remind it that **no ladder cell
runs before `state/terms.md` exists**, that `terms.md` fixes the level for `Tphase` and `Tamp`
with its basis before the run, and that B2's `R` at `together` 980 and $10^8$ are controls run
with B2's unchanged harness, not ladder cells. When it reports the launch, confirm from the
registry alone that the run `handover-25-residue-*` is `running` with its pid alive and its
heartbeat fresh, and that `terms.md` is older than the manifest. **End your turn.** Tell the user
the run id and the estimate, and resume when they say so.

When the run is `done`, continue the agent for prompt §2.6, the references: a registered run of
its own (`handover-25-refs-*`), projected first, launched detached. Confirm it from the registry
in one check, end your turn, and resume when the user says so.

---

## C. Part B's records

When the user resumes you and both runs are `done`, continue the agent for prompt §2.7 and §5's
records commit. Then review.

### C.1 The review — nine checks

1. **Scope:** `docs/handover/residue-25/`, `docs/handover/SEAM-RESIDUE.md` (§8 added; §0–§7
   unchanged, by `git diff`), the log, the three boards, `docs/OPEN_ISSUES.md`, and
   `docs/UNFORMATTED_RECORDS.md` if the scripts are not `black`-clean. No `.py` outside
   `docs/handover/residue-25/scripts/`.
2. **Provenance:** the copied scripts' hashes equal the checkpoint's; every record carries Part
   A's SHA and an empty `git status --short`.
3. **`terms.md` first:** older than the manifest, with its `Tphase`/`Tamp` level and basis; the
   log says what the scripts were tested on. No checkpoint record or state file shows a ladder
   cell before it.
4. **Completeness**, bit for bit, as saved.
5. **One cell re-run** at a cheap rung with the copied cell script: bit-identical.
6. **The arithmetic:** $D$, $A_i$, $B_i$ and both interactions recomputed from the checkpoint at
   `together` 980 and one top rung, compared with §8's tables. Every exception to $A_i = B_i$ is
   reported in §8.
7. **§8 opens with the six direct answers**, each a number where there is one, and each answer
   agrees with the tables under it.
8. **The issue movement matches the evidence.** `[13-…]` closes only if acceptance items 6 and 7
   hold; `[00-tk-lg-truncation-floor]` and `[07-lg-derivative-…]` close only if item 8 holds;
   `[05-…]` and `[06-…]` are narrowed, not closed. The narrowings and closures are on their own
   boards, dated; the index count is right by counting.
9. **The references** (prompt §2.6): the four readings of each call are present; re-score one
   call yourself from the readings by B2-AT-HEAD §7.2's rule, and check its verdict in §8. A
   dishonest call means `[13-…]` is narrowed, not closed.

### C.2 Landing

As prompt 13's: rebase onto `handover-remedial` in the worktree, resolving a conflict on the
board or the index by reading both sides, and **re-counting the index after the rebase**. If 27
has landed first, re-run `ComputeTargets/tests` after the rebase. Re-run the roots if the rebase
brought other `.py` files outside `docs/`. Then `git merge --ff-only` in the main checkout. **If
the main checkout has staged or modified files that a fast-forward would touch, stop and ask the
user**: they are another session's. Record the landed SHAs on the board, then remove the worktree
and the branch. No push.
