# Orchestrator — prompt 28a, where the $T$ hand-over belongs

Read [`README.md`](README.md) in this directory first: it holds the rules that bind you. Read
[`prompt-28.md`](prompt-28.md) next. This note reuses its arrangement, step for step: a laptop
worktree and one subagent continued across its stops. **You do not write code.**

**The prompt:** [`prompts/handover/28a-where-the-t-hand-over-belongs.md`](../28a-where-the-t-hand-over-belongs.md)
**Board item:** 28a (D9's optimisation, for $T$)
**Owns:** nothing that closes. It narrows `[05-…]`, `[06-…]` (`source-remediation`, assigned to 30)
and this board's I1 and I3 of prompt 28.
**Model:** Opus.

## 0. The hand-off: read this if you did not orchestrate prompt 28

This prompt was written at the end of a long session that orchestrated prompt 28, and it may be run
from a new session under another account. Everything you need is in the repository. This section
says where.
- **What happened.** Prompt 28 measured $T$'s hand-over at nine extrema of its phase. The user chose
  the shallowest, the minimum #1, on 2026-12-20, and asked that the hand-over's place be optimised,
  with $G$ to follow by the same method. Read README §7 **D9** entire, including its **sequence of
  2026-12-20**: $T$'s measurement first (this prompt), then $G$'s (29), then one remedy for both
  (30). (d) is not implemented first.
- **The record:** [`docs/handover/T-STOP-DEPTH.md`](../../../docs/handover/T-STOP-DEPTH.md), and the
  log `logs/28-the-t-hand-over-depth-after-the-repair.md`. Its §6 tells how the runs went,
  including a laptop sleep that killed ten cells and a top-up run, and why.
- **Where things stand.** `handover-remedial` carries prompt 28 (`e6fc7b1f3`), its landed SHA
  (`13d0b01ee`) and this prompt's plan commit. Nothing is pushed. Check the board's preamble and
  "Last updated" line for anything later.
- **The user's preferences that bind you**, beyond `CLAUDE.md`:
  - Ask questions in plain text, with the options written out. Never use button or choice cards.
  - Relay every subagent question to the user verbatim, and their answers to the agent in their own
    words, quoted.
  - Correctness is the only objective. Sequence by what each step needs from the last, never by
    cost or urgency.
  - A choice that was made casually, like `TOP_EFOLDS = 2`, is not a principle. Say where a limit
    comes from before treating it as one.
- **Memory.** If this session's auto-memory directory holds notes from earlier sessions on this
  project, read its `MEMORY.md`. Nothing here depends on it.

## 1. The order, and why

- **Prompt 28 has landed.** This prompt extends its scripts and is controlled against its records.
- **Prompt 29 follows this one** and applies its method to $G$. It is not written yet. Do not start
  it in parallel: its method is this prompt's output.
- **The laptop carries every run here.** Part B runs two cells at once for several hours. **Keep the
  laptop awake and on power** for the whole run: prompt 28's Part B lost ten cells to a clamshell
  sleep on battery (its log, deviation 16). If other suites or runs are on the laptop at launch
  time, tell the user. It is not a reason to wait.
- **The Mac Studio is not used.**
- **Commit your own records by explicit path** (`git commit -- <paths>`), never with a bare
  `git commit`.

---

## A. Before you dispatch

### A.0 Facts checked by the orchestrator

Check these at the dispatch SHA and pass them on, corrected if they have moved. They were checked
at `13d0b01ee` on 2026-12-20.
- `ComputeTargets/exact_phase.py:85`, `TOP_EFOLDS = 2`; `:125`, `"top_efolds": int(TOP_EFOLDS)` in
  the settings; `:562`, `t_top` read through `getattr(k_exit, f"z_exit_subh_e{…}")`.
- `CosmologyConcepts/wavenumber.py:621`, `WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS = [1, 2, 3, 4, 5, 6]`;
  `:919`, `_solve_horizon_exit(cosmology, k, offset_subh=…)`, which takes a float; `z_exit` is
  depth 0.
- Prompt 28's lines (its §0.1 and this directory's `prompt-28.md` §A.0) are unchanged:
  `TkNumericIntegration.py:149–150`, `integration_tools.py:15`, `main.py:1599`,
  `main.py:1372–1374`, `TkWKBIntegration.py:522`. The guard at `:522` is the only read of
  `z_exit_subh_e3` on $T$'s producer path.
- Prompt 28's scripts hash as `docs/handover/t-stop-depth/out/script_hashes.md` records.

If a fact has moved so that the prompt's §0.2 stand-ins no longer cover it, stop and tell the user
before dispatching.

**What is cheap and what is not:** Part A is prompt 28's Part A with more points read off the same
numerical solutions, the exact phase solved at three tops, and a small density re-read. Part B is
about $9 \times 2 \times 16 \times 7$ cells, of the order of prompt 28's Part B. Neither figure is a
reason for anything; it is what the projections should be near.

### A.1 The steps

As `prompt-28.md` §A.1, with these names:
1. **The dispatch SHA** is the commit that wrote this note, unless something has landed on
   `handover-remedial` since.
2. `git worktree add -b handover-28a-place ../SecondaryGWKit-handover-28a <dispatch SHA>`. Symlink
   `./venv` to the main checkout's and add it to the worktree's `info/exclude` (create the
   directory if it is missing). Check that `git status --short` is empty there.
3. **Baselines**, in the worktree: the eight roots, serially and in the background. Every count
   must be **equal** at the end. Prompt 28's were AdaptiveLevin 171, Collocation 26, ComputeTargets
   861, CosmologyModels 39, LiouvilleGreen 156 (1 skipped), ObjectFactories 295, RunDrivers 137
   (1 skipped), tools 75.
4. `./venv/bin/python -m runregistrykit list`, from the main checkout. Report anything `running` or
   stale to the user before dispatching.

---

## B. Dispatch, and the launches

As `prompt-28.md` §B: one fresh-context subagent on **Opus**, given the prompt's path, the dispatch
SHA, the worktree, the baselines, and §1 and §A.0 of this note. It does not read `orchestrator/`.
Tell it plainly:
- **`HEAD` is not its own.** It works only in the worktree.
- **No production file and no test module changes.** The stand-ins are the prompt's §0.2, all
  in-process. Anything else is a stop.
- **`state/terms.md` comes first**, including Q8's criteria, before any point or cell runs.
- **Each run is registered and detached.** One check that it started, then end the turn.
- **Commit nothing until told.** Recommend nothing.
- **Per-cell outputs:** ask before copying them into `out/`
  (`[28-which-outputs-a-record-keeps-is-not-decided]`).

After each launch, confirm from the registry alone that the run (`handover-28a-place-prod-*`, then
`handover-28a-place-fixture-*`, then `handover-28a-refs-*`) is `running`, with its pid alive and
its heartbeat fresh, and that `terms.md` is older than its manifest. **End your turn.** Resume when
the user says the run has finished.

---

## C. The review — in the worktree, before the commit

`prompt-28.md` §C's nine checks, adapted:
1. **Scope.** Only `docs/handover/t-hand-over-place/`, `docs/handover/T-HAND-OVER-PLACE.md`, the
   log, the two boards, README §7 (D10, once decided), `docs/OPEN_ISSUES.md` and, if needed,
   `docs/UNFORMATTED_RECORDS.md`. No `.py` outside the record's `scripts/`.
2. **The stand-ins.** Grep the scripts for `mock.patch`, `setattr` and assignments to production
   names. Each hit is one of §0.2's four, `FakeRay`, or the tight-$K$ re-solve kept from the cache.
   `TOP_EFOLDS` is set in-process only, and the cache keeps the tops apart.
3. **Provenance.** Script hashes against the checkpoints. The dispatch SHA and a clean tree on every
   record.
4. **`terms.md` first**, with Q8's criteria in it before any cell.
5. **The controls, with your own reader:** today's stop by `numeric_T_stop` at three $k$ per model;
   Part B's $N = 2.25$ and $3.5$ cells at `TOP_EFOLDS = 2` against prompt 28's checkpoint
   (`docs/handover/t-stop-depth/out/run-fixture/checkpoint.jsonl`), as `float.hex`.
6. **One cell re-run** per part, bit-identical: one LambdaCDM $k$ at a raised top, and one Part B
   cell at $N = 1.0$.
7. **The arithmetic:** $D$, the $A_i$ and $B_i$ at two cells, one of them at the shallowest $N$;
   additivity at one full rung; the crossing of Q4 at one $k$ per model, from the tables' inputs.
8. **The record:** Q1–Q9 first; the method readable on its own; each criterion's pick read off the
   tables; no recommendation; the log in §5.1's form.
9. **The references:** re-score one call from its four readings.

Then run the eight roots; every count must equal the baseline. Then put §3.3's two decisions to the
user, verbatim from the record, recommending nothing. Relay their words to the agent, quoted; it
records them as D10, moves the issues per the prompt's §6, and makes one records commit.

## D. Landing

As `prompt-28.md` §D: rebase onto `handover-remedial`, resolving the board and the index by reading
both sides and re-counting; re-run the roots if the rebase brought `.py` files from outside `docs/`;
`git merge --ff-only` in the main checkout, stopping to ask if it has modified files the merge would
touch; record the landed SHA on the board in a commit of your own; remove the worktree and the
branch. No push without the user's word.

## E. Stops

Relay the prompt's §6 stops to the user as they are, and add `prompt-28.md` §E's. Never `ray stop`.
