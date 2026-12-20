# Orchestrator — prompt 28a, where the $T$ hand-over belongs

Read [`README.md`](README.md) in this directory first: it holds the rules that bind you. Then read
[`prompt-26.md`](prompt-26.md), whose arrangement this note reuses (a Mac Studio session that
dispatches and reviews, and a laptop session that copies back and commits), and
[`prompt-28.md`](prompt-28.md), whose review this note adapts. **You do not write code.**

**The prompt:** [`prompts/handover/28a-where-the-t-hand-over-belongs.md`](../28a-where-the-t-hand-over-belongs.md)
**Board item:** 28a (D9's optimisation, for $T$)
**Owns:** nothing that closes. It narrows `[05-…]`, `[06-…]` (`source-remediation`, assigned to 30)
and this board's I1 and I3 of prompt 28.
**Model:** Opus.

**Two sessions carry it.**
- **The laptop session**, in the main checkout, starts the Mac Studio session, copies the records
  back, puts the decisions to the user and makes the records commit (§0, §1, §4).
- **The Mac Studio session**, a Claude Code session over the saved `MacStudio` SSH connection in
  `/Users/ds283/Documents/Code/SecondaryGWKit`, dispatches the agent there, waits on its runs and
  reviews (§2, §3). **It commits nothing, and runs no git command that writes**, `fetch` included.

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
  including a laptop sleep that killed ten cells.
- **Why the Mac Studio.** Prompt 28 ran on the laptop by a habit inherited from prompt 13, whose
  cells cost seconds. 28's runs took most of a day, and the laptop sleeps when it is moved. On
  2026-12-20 the user agreed to run 28a on the Mac Studio, which is always on, as the long runs of
  this campaign were meant to.
- **Where things stand.** `handover-remedial` carries prompt 28 (`e6fc7b1f3`), its landed SHA
  (`13d0b01ee`), the re-plan that wrote this prompt and the commit that moved it to the Mac Studio.
  At writing it was **five or more commits ahead of `origin`, unpushed**; prompt 28's records are
  about 104 MB of them. Check the board's preamble and "Last updated" line for anything later.
- **The user's preferences that bind you**, beyond `CLAUDE.md`:
  - Ask questions in plain text, with the options written out. Never use button or choice cards.
  - Relay every subagent question to the user verbatim, and their answers to the agent in their own
    words, quoted.
  - Correctness is the only objective. Sequence by what each step needs from the last, never by
    cost or urgency.
  - A choice that was made casually, like `TOP_EFOLDS = 2` or "this runs on the laptop", is not a
    principle. Say where a limit comes from before treating it as one.
- **Memory.** If this session's auto-memory directory holds notes from earlier sessions on this
  project, read its `MEMORY.md`; its note on the Mac Studio says how it is reached and used. Nothing
  here depends on it.

## 1. The order, and the laptop session's steps before dispatch

- **Prompt 28 has landed.** This prompt extends its scripts and is controlled against its records,
  which the Mac Studio's checkout holds once it is at the dispatch SHA.
- **Prompt 29 follows this one** and applies its method to $G$. It is not written yet. Do not start
  it in parallel.
- **It is Ray-free and takes no lock.** The Mac Studio may be loaded by another project's build or
  the user's work; record the load at dispatch, and let the projections allow for it.

**The laptop session, before starting the Mac Studio session:**
1. **The dispatch SHA** is the commit that last wrote this note, unless something has landed on
   `handover-remedial` since. Then it is the branch's `HEAD`: re-check §1.A there.
2. **Push `handover-remedial`, on the user's word.** Tell them what the push carries (prompt 28's
   records are about 104 MB). If they decline, stop and ask how the Mac Studio is to get the
   commits.
3. **Ask the user to confirm that automatic macOS update installs are off on the Mac Studio**, since
   the runs take most of a day.
4. Over `ssh macstudio-tunnel`: `git status --short` in the checkout is empty; then `git fetch` and
   `git merge --ff-only` to the dispatch SHA. **Only the laptop session writes git on the Mac
   Studio.** Check that `./venv/bin/python -m runregistrykit list` there shows nothing `running` or
   stale, and that `docs/handover/t-stop-depth/out/script_hashes.md` matches the scripts there.
5. Start the Mac Studio session (`start_session`, target `ssh`, host `MacStudio`), giving it this
   note's path and the dispatch SHA. End your turn; you are woken when it ends one.

### 1.A Facts checked by the orchestrator

Check these at the dispatch SHA and pass them on, corrected if they have moved. They were checked
at `13d0b01ee` on 2026-12-20.
- `ComputeTargets/exact_phase.py:85`, `TOP_EFOLDS = 2`; `:125`, `"top_efolds": int(TOP_EFOLDS)` in
  the settings; `:562`, `t_top` read through `getattr(k_exit, f"z_exit_subh_e{…}")`.
- `CosmologyConcepts/wavenumber.py:621`, `WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS = [1, 2, 3, 4, 5, 6]`;
  `:919`, `_solve_horizon_exit(cosmology, k, offset_subh=…)`, which takes a float; `z_exit` is
  depth 0.
- Prompt 28's lines (its §0.1 and `prompt-28.md` §A.0) are unchanged:
  `TkNumericIntegration.py:149–150`, `integration_tools.py:15`, `main.py:1599`,
  `main.py:1372–1374`, `TkWKBIntegration.py:522`. The guard at `:522` is the only read of
  `z_exit_subh_e3` on $T$'s producer path.

If a fact has moved so that the prompt's §0.2 stand-ins no longer cover it, stop and tell the user
before dispatching.

**What is cheap and what is not:** Part A is prompt 28's Part A with more points read off the same
numerical solutions, the exact phase solved at three tops, and a small density re-read. Part B is
about $9 \times 2 \times 16 \times 7$ cells, of the order of prompt 28's Part B. Neither figure is a
reason for anything; it is what the projections should be near.

---

## 2. Dispatch, and the launches — the Mac Studio session

1. **The Gate**, re-read by you as the prompt states it: the checkout clean and at the dispatch SHA.
   Do not fetch. **No suite baselines:** the prompt changes no tracked file on the Mac Studio.
2. `touch` a marker in your session scratchpad immediately before dispatch.
3. One fresh-context subagent on **Opus**, in the checkout, given the prompt's path, the dispatch
   SHA, and §0, §1 and §1.A of this note. It does not read `orchestrator/`. Tell it plainly:
   - **`HEAD` is not its own.** Commit nothing, and run no git command that writes.
   - **Write only under `var/handover-28a/`** and its registered runs' directories under
     `var/runs/`. A write anywhere else is a stop.
   - **No production file and no test module changes.** The stand-ins are the prompt's §0.2, all
     in-process. Anything else is a stop.
   - **`state/terms.md` comes first**, including Q8's criteria, before any point or cell runs.
   - **Each run is registered and detached.** One check that it started, then end the turn. Do not
     poll (`CLAUDE.md` rule 4).
   - **Recommend nothing.** Stop and ask at any of the prompt's §6 conditions; relay each question
     to the user verbatim.
4. After each launch, confirm from the registry alone that the run (`handover-28a-place-prod-*`,
   then `handover-28a-place-fixture-*`, then `handover-28a-refs-*`) is `running`, with its pid alive
   and its heartbeat fresh, and that `terms.md` is older than its manifest. **End your turn** with a
   one-line report: the run id and its projection. You are resumed when it is done; continue the
   same agent for the next step, and after the references, for the record (prompt §3.1–§3.2).

## 3. The review — the Mac Studio session, after the agent reports

`prompt-28.md` §C's checks, adapted:
1. **Scope.** `git status --short` is empty and `HEAD` is the dispatch SHA. `find var -newer
   <marker>` lists only `var/handover-28a/` and the runs' directories.
2. **The stand-ins.** Grep the scripts for `mock.patch`, `setattr` and assignments to production
   names. Each hit is one of the prompt's §0.2 four, `FakeRay`, or the tight-$K$ re-solve kept from
   the cache. `TOP_EFOLDS` is set in-process only, and the cache keeps the tops apart.
3. **Provenance.** Script hashes against the checkpoints. The dispatch SHA and a clean tree on every
   record.
4. **`terms.md` first**, with Q8's criteria in it before any cell.
5. **The controls, with your own reader:** today's stop by prompt 17's `numeric_T_stop` at three $k$
   per model; Part B's $N = 2.25$ and $3.5$ cells at `TOP_EFOLDS = 2` against prompt 28's checkpoint
   (`docs/handover/t-stop-depth/out/run-fixture/checkpoint.jsonl`), as `float.hex`.
6. **One cell re-run** per part, bit-identical apart from timings: one LambdaCDM $k$ at a raised top,
   and one Part B cell at $N = 1.0$.
7. **The arithmetic:** $D$, the $A_i$ and $B_i$ at two cells, one of them at the shallowest $N$;
   additivity at one full rung; the crossing of Q4 at one $k$ per model, from the tables' inputs.
8. **The record:** Q1–Q9 first; the method readable on its own; each criterion's pick read off the
   tables; no recommendation; the log in §5.1's form; links written as from `docs/handover/`.
9. **The references:** re-score one call from its four readings.

Write your verdict on each check to `var/handover-28a/review.md`, with the commands you ran and what
they printed. Also write `var/handover-28a/MANIFEST.sha256`, the SHA-256 of every file the laptop
is to copy back. End the turn with a report: pass or stop; Q1–Q9, one line each; §3.3's two
decisions as the record puts them.

## 4. After the review — the laptop session

1. **Copy back** `var/handover-28a/` with `rsync -a` over `ssh macstudio-tunnel`, and check every
   file against `MANIFEST.sha256`. Per-cell outputs stay on the Mac Studio, listed in
   `var/handover-28a/KEPT_ON_MAC_STUDIO.txt` (`[28-which-outputs-a-record-keeps-is-not-decided]`).
   Re-check review check 6's Part B cell over ssh yourself.
2. **Put §3.3's two decisions to the user**, verbatim from the record, recommending nothing.
3. **One records commit**, by explicit path, after their answer:
   - the scripts, `out/` and `issues.md` to `docs/handover/t-hand-over-place/`;
   - the record as `docs/handover/T-HAND-OVER-PLACE.md`, and the log as
     `logs/28a-where-the-t-hand-over-belongs.md`;
   - README §7 **D10**, quoting the user's words;
   - the board: 28a's row, item E2, §3 and §4, and the issues per the prompt's §6;
     `source-remediation`'s board for `[05-…]` and `[06-…]`;
   - `docs/OPEN_ISSUES.md`, corrected by counting;
   - `docs/UNFORMATTED_RECORDS.md`, if the scripts are not `black`-clean;
   - this directory's README row for 28a.

No push without the user's word.

## 5. Stops

Relay the prompt's §6 stops to the user as they are, plus these:
- the Mac Studio checkout is not clean, or not at the dispatch SHA;
- the user declines the push, and no other way to bring the commits to the Mac Studio is agreed;
- a copied file's hash differs from `MANIFEST.sha256`.

Never `ray stop`. This prompt starts no Ray. A Ray process under `/tmp/ray-sgk` that appears while
it runs is a stop.
