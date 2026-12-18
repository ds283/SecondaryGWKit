# Orchestrator — prompt 28, the $T$ hand-over depth after the repair

Read [`README.md`](README.md) in this directory first: it holds the rules that bind you. Read
[`prompt-25.md`](prompt-25.md) next. This note reuses its arrangement: a laptop worktree and one
subagent continued across its stops. **You do not write code.**

**The prompt:** [`prompts/handover/28-the-t-hand-over-depth-after-the-repair.md`](../28-the-t-hand-over-depth-after-the-repair.md)
**Board item:** 28 (E1, and E2's measurement)
**Owns:** `[05-numeric-region-…]` and `[06-source-spline-…]` (`source-remediation`), for the
decision, and `[17-kc-with-no-boundary-condition-…]` (this board). The prompt's §6 says how each
moves.
**Model:** Opus.

The prompt runs in five steps, and you end your turn after each launch:
- **§A, the dispatch.** The agent writes `terms.md`, checks Part A's scripts off the ladder and
  launches Part A's run. One check, then end your turn.
- **§B, Part B's launch.** Part B's checks, then its run. One check, then end your turn.
- **The references.** The references' run. One check, then end your turn.
- **§C, the records.** The agent writes the record and stops before committing. You review and put
  Q8 to the user.
- **The commit.** The agent commits with the user's decision, and you land it.

## 0. The order, and why

- **Prompt 25 has landed** (`466d56816`, `c53204b67`). This prompt is scored on its fixture and
  against its attribution, which is README §4.2's only dependency for 28. 26 and 27 have landed too.
- **Prompt 29 may run at the same time** if the user dispatches it, under its own orchestrator. It
  is on the laptop, Ray-free, with a read-only check on the Mac Studio. It shares no file with this
  prompt except the board and `docs/OPEN_ISSUES.md`. Whichever lands second resolves those two by
  reading both sides, and re-counts the index.
- **Both prompts feed prompt 30.** 28's decision and 29's choice of $G$'s levers share the stop
  that C1 must justify. Neither one waits for the other.
- **The laptop carries every run here.** Part B runs two cells at once for several hours. If 29 or
  another session is running suites or runs on the laptop at launch time, tell the user before the
  launch. It is not a reason to wait.
- **The Mac Studio is not used.**
- **Commit your own records by explicit path** (`git commit -- <paths>`), never with a bare
  `git commit`. Other sessions work in the main checkout.

---

## A. Before you dispatch

### A.0 Facts checked by the orchestrator

Check these at the dispatch SHA and pass them on, corrected if they have moved. They were checked
at `a653737c1` on 2026-12-18.

**The lines of prompt §0.1:**
- `TkNumericIntegration.py:149–150`, the window `z_exit_subh_e3` / `z_exit_subh_e6`;
- `integration_tools.py:15`, `find_phase_extremum`;
- `main.py:1599`, `max_source = min(k_exit.z_exit_subh_e3, z_init)`;
- `main.py:1372–1374`, the numerical $T$'s sample set;
- `TkWKBIntegration.py:522`, the guard `z_limit = k.z_exit_subh_e3`;
- `exact_phase.py`: `JUNCTION_EFOLDS = 5`, `TOP_EFOLDS = 2`, read through
  `getattr(k_exit, f"z_exit_subh_e{n}")` at `:562–563`;
- $G$'s, for the "not moved here" list: `GkNumericIntegration.py:138–139`, `main.py:466`,
  `GkWKBIntegration.py:435`, `GkSource.py:265`.

**The guard is the only read of `z_exit_subh_e3` on $T$'s producer path:**
`grep -n 'subh_e' ComputeTargets/TkWKBIntegration.py ComputeTargets/exact_phase.py` shows it at
`:522` and nowhere else in `TkWKBIntegration.py`. The exact phase reads $e_2$ and $e_5$. If this has
changed, the prompt's §0.1 stand-in no longer covers it: stop and tell the user before dispatching.

**The window argument:** `numeric_with_phase_cut`'s undecorated function takes
`stop_search_window_z_begin` (`Quadrature/integrators/numeric_with_phase_cut.py:540`). Prompt 17's
`numeric_T_stop` (`collocation-domain/scripts/p2_backgrounds.py:133`) calls it that way.

**Prompt 25's records:**
- `docs/handover/residue-25/scripts/r25_cells.py` hashes `b280e560127db1cf…` and `r25_driver.py`
  `af2b2ce41ad5bcaa…`. These equal the hashes its checkpoint records carry;
- the residue run is `handover-25-residue-20261218T094448`. Its checkpoint is in
  `docs/handover/residue-25/out/run-residue/`, and in the main checkout's `var/runs/` if that
  directory is still there. Read it only.

**What is cheap and what is not:**
- Part A is one numerical $T$ per (model, $k$) at each of three levels, with every stop read off the
  same solutions. The exact phase is solved once per (model, $k$), whatever the stop.
- Part B is about $8 \times 2 \times 16 \times 7$ cells, plus the full thirteen objects at two rungs
  per shape. That is of the order of prompt 25's run (3,851 s for 208 cells) times ten, so several
  hours at two at once.
- Neither figure is a reason for anything (README §0.4). It is what the projections should be near.
  If a projection is far from it, ask the agent why before the launch.

**The guard matters only for $N < 3$**, in both parts. At or above $z_{e3}$ the stand-in's value is
$z_{e3}$ itself, so cells at $N \ge 3$ are production's path unchanged. That is what makes the
$N = 3.5$ control against prompt 25 meaningful.

### A.1 The steps

1. **The dispatch SHA.** The commit that wrote the prompt also wrote this note, this directory's
   README row for 28, and the board's row and items for 28, E1 and E2. If nothing has landed on
   `handover-remedial` since, that commit is the dispatch SHA. Otherwise the dispatch SHA is the
   branch's `HEAD` at dispatch: re-check §A.0 there.
2. `git worktree add -b handover-28-depth ../SecondaryGWKit-handover-28 <dispatch SHA>`. Symlink
   `./venv` and add it to the worktree's `info/exclude`. Check that `git status --short` is empty
   there.
3. **Baselines**, in the worktree: the eight roots, serially and in the background, with `uptime`.
   This prompt changes no tracked `.py` outside `docs/`, so every count must be **equal** at the end.
4. `./venv/bin/python -m runregistrykit list`, from the main checkout. Report anything `running` or
   stale to the user before dispatching.
5. `touch` a marker in your session scratchpad immediately before dispatch.

---

## B. Dispatch, and the launches

One fresh-context subagent on **Opus**. Give it:
- the prompt's path and the dispatch SHA;
- the worktree;
- the baselines;
- §0 and §A.0 of this note.

It does not read `orchestrator/`. Tell it plainly:
- **`HEAD` is not its own.**
- **Work only in the worktree.** The main checkout is read only, for `runregistrykit list` and
  prompt 25's checkpoint.
- **No production file and no test module changes.** The one stand-in is prompt §0.1's exit-time
  object. Anything else is a stop.
- **`state/terms.md` comes first**, before any stop of Part A or any ladder cell of Part B, smoke
  tests included. Its levels for `Tphase` and `Tamp` are prompt 25's, kept as they are.
- **Each run is registered and detached.** Verify in one check that it started, then end the turn.
  Do not poll (`CLAUDE.md` rule 4).
- **Commit nothing until told.** §3.3's decision belongs to the user, and the records commit carries
  it.
- **Recommend no option.**
- Stop and ask at any of the prompt's §6 conditions.

**After each launch the agent reports.** Confirm from the registry alone that the run (`handover-28-depth-prod-*`,
then `handover-28-depth-fixture-*`, then `handover-28-refs-*`) is `running`, with its pid alive and
its heartbeat fresh. Confirm that `terms.md`'s mtime is older than its manifest. **End your turn.**
Tell the user the run id and its projection, and resume when they say so. Then continue the same
agent for the next step:
1. **After Part A's run:** Part B's checks (prompt §2.5) and its launch.
2. **After Part B's run:** the references (prompt §2.7).
3. **After the references:** the record (prompt §3.1 and §3.2), stopping before the commit.

---

## C. The review — in the worktree, before the commit

1. **Scope.** `git status --short` in the worktree lists only:
   - `docs/handover/t-stop-depth/` and `docs/handover/T-STOP-DEPTH.md`;
   - the log;
   - this board, `source-remediation`'s board, and the campaign README for D9 once decided;
   - `docs/OPEN_ISSUES.md`, and `docs/UNFORMATTED_RECORDS.md` if needed.

   There is no `.py` outside `docs/handover/t-stop-depth/scripts/`, and
   `git diff <dispatch SHA> -- ComputeTargets main.py LiouvilleGreen Quadrature` is empty.
2. **The stand-in.** Read the harness. Prompt §0.1's exit-time object forwards every attribute but
   `z_exit_subh_e3`, and sets that to $\min(z_{e3}, z_{\rm init})$. Nothing else in production is
   patched, mocked or subclassed, except `FakeRay` and the stand-ins' own `Exit` and `Proxy`. The
   $K$-tolerance patch of prompt §1.3 (c) is in-process and kept from the cache. Grep the scripts
   for `mock.patch`, `setattr` and module-level assignments to production names, and account for
   each hit.
3. **Provenance.** The copied scripts' hashes equal those in the three checkpoints. Every record
   carries the dispatch SHA and an empty `git status --short`.
4. **`terms.md` first.** Its mtime is older than all three manifests. No checkpoint record or state
   file shows a stop or a ladder cell before it. It holds the envelope definition, prompt 25's
   levels unchanged, and the $f$/`Tnum` prediction with its basis. The log says what the scripts
   were tested on.
5. **The controls, re-checked with your own reader:**
   - **Part A:** today's stop on three $k$ per model, recomputed by calling prompt 17's
     `numeric_T_stop` yourself. It is bit-identical to the agent's;
   - **Part B:** at $N = 3.5$, $b = 0$, compare $N_R$ and $N_{E'}$ from this checkpoint with prompt
     25's at every rung. They must be bit-identical, or each difference attributed as the prompt
     requires.
6. **One cell re-run** per part with the copied scripts, bit-identical: one (model, $k$) of Part A
   on LambdaCDM, and one cheap Part B cell at $N = 2.25$ (it exercises the stand-in).
7. **The arithmetic.** Recompute $D$ and the five $A_i$ from the checkpoint at two cells:
   - `together` 980 at $N = 2.25$, $b = 0$;
   - one top rung at $N = 4.0$, $b = 0.2$.

   Compare them with the record's tables, and recompute additivity at one of the full-object rungs.
   Every exception is reported in the record.
8. **The record.**
   - It opens with Q1–Q8, each a number where there is one, and each agrees with its table.
   - Q5's "least $D$" and Q6's "what limits the shallow end" are read off the tables, not argued.
   - §3.3's options carry their figures and recommend nothing.
   - The log has every heading of `qcd-background-audit` README §5.1's form and classifies each
     deviation.
9. **The references.** All 16 calls have four readings. Re-score one call yourself from its
   readings by B2-AT-HEAD §7.2's rule, and check its verdict in the record.

Then **run the eight roots** in the worktree. Every count must equal the baseline.

**Put Q8 to the user.** Give each option with its figures, verbatim from the record's §3.3. Do not
choose for them. Relay their answer to the agent **in their own words**, quoted. The agent then:
- adds D9 to README §7;
- moves the issues as the prompt's §6 says for that answer;
- makes the one records commit on `handover-28-depth`.

Check the issue movement against §6 before landing:
- `[05-…]` and `[06-…]` are closed only if the user kept today's window. Otherwise they are
  narrowed and assigned to 30, with the date.
- `[17-kc-…]` goes Inert only if the junction stays at $z_{e5}$.
- The index's count is right by counting.

## D. Landing

As prompt 25's:
1. Rebase onto `handover-remedial` in the worktree. Resolve any conflict on the board or the index
   by reading both sides, and **re-count the index after the rebase**.
2. Re-run the roots if the rebase brought `.py` files from outside `docs/`.
3. Run `git merge --ff-only` in the main checkout. **If the main checkout has staged or modified
   files that a fast-forward would touch, stop and ask the user**: they belong to another session.
4. Record the landed SHA on the board in a commit of your own, by explicit path.
5. Remove the worktree and the branch.

No push without the user's word.

## E. Stops

Relay the prompt's §6 stops to the user as they are. Add these:
- the guard is no longer the only read of `z_exit_subh_e3` on $T$'s producer path (§A.0);
- a root's count differs from the baseline at the end;
- the agent commits before the user has decided.

Never `ray stop`. This prompt starts no Ray. A Ray process under `/tmp/ray-sgk` that appears while
it runs is a stop.
