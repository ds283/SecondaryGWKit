# Orchestrator note — prompt 18, the hybrid phase from a deep start

**Prompt:** [`../18-hybrid-phase-from-a-deep-start.md`](../18-hybrid-phase-from-a-deep-start.md) ·
**Written:** 2026-12-14 · **Runs:** on the laptop, in a worktree of its own. It is Ray-free, with
no store and no lock. **One stop**, after the review, with the result put to the user.

## 0. Before dispatch

- **The dispatch SHA** is the commit that lands this note and the prompt on `handover-remedial`.
  The prompt runs on the laptop, so it needs no push.
- **Prompt 14 is paused** at its Part A stop, in `../SecondaryGWKit-handover-14` on
  `handover-14-b2a`, with uncommitted Part A edits. **Do not touch that worktree.**
- **Commit by explicit path.**

## 1. Set-up and the Gate

1. **Discovery.** Run `./venv/bin/python -m runregistrykit list` in the main checkout. Report
   anything running or stale.
2. **The worktree.**
   - Create it with
     `git worktree add -b handover-18-hybrid-phase ../SecondaryGWKit-handover-18 <dispatch SHA>`.
   - Symlink `./venv` into it. Add `venv` to
     `.git/worktrees/SecondaryGWKit-handover-18/info/exclude`, creating its `info/` directory if
     it is missing.
3. **Re-read the Gate yourself** (prompt §1), in the worktree.
4. **Touch a marker** in your scratchpad, for the review's scope check.

## 2. Dispatch

- **Dispatch one fresh-context Opus subagent.** Give it the prompt, the dispatch SHA, the
  worktree's path and this note's §0.
- **Tell it to stop before any Part 1 or Part 2 run** if any copy is not byte-identical or either
  control (§2.1) does not reproduce its lines.
- **Relay every question it asks to the user word for word.** Do not answer for the user. Two such
  questions are likely: a proposed subset of $k$ under §5's time budget, and a numerical $T$ that
  cannot be run without Ray.
- **The subagent commits nothing.** The commit is yours, after the review.

## 3. The review: eight checks

1. **Scope.**
   - `git status --short` in the worktree lists only `docs/handover/hybrid-phase/`,
     `docs/handover/HYBRID-PHASE.md` and the log.
   - `find -newer <marker>` across the main checkout and `var/` shows nothing else written.
   - The code diff since `5573c5e8` is still empty.
2. **The copies and the controls.**
   - `sha256sum` the four files under `scripts/from_16/` against `docs/handover/exact-phase/scripts/`,
     and the four under `scripts/from_17/` against `docs/handover/collocation-domain/scripts/`.
   - Re-run both controls yourself:
     - C1, `s03_K.py --sector T --w 2/9 --xs 1e3`, against `exact-phase/out/s03_K.txt`;
     - C2, the cell `QCD k=1.1255e+08 T start=e5`, against
       `collocation-domain/out/a1_start_depth.txt`.
3. **The junctions by hand.**
   - For QCD, $T$, $k = 3.640\times10^6$/Mpc at $n = 5$, prompt 17's addendum puts a break point
     8.3 rad below $z_{e5}$. The rule must move the junction to its lower side. Check $z_j$ against
     `_cosmology_break_points` and the standoff with your own short script.
   - Pick one $k$ the rule does not move, and check that $z_j = z_{e5}$.
4. **`terms.md` came first.** Its mtime precedes every Part 1 and Part 2 output's, and its SHA-256
   matches the one the log recorded before the first run.
5. **Re-run two cells** from the committed scripts. Each must reproduce the recorded readings to the
   last printed digit:
   - Part 1: $T$, $w = 2/9$, $x_j = x_T(e^5)$, every setting;
   - Part 2: QCD, $T$, $k = 3.640\times10^6$/Mpc, $n = 5$, every setting.
6. **The numerical-$T$ check, spot-checked.**
   - For the Part 2 cell of check 5, take one sample of the numerical $T$ between the stop and
     $z_{e6}$.
   - Recompute $T_h$ there from the run's $\alpha$, $R$ and match, with your own call of
     production's match formula. It must agree with the record.
   - Confirm that the numerical solution's stated error was measured, not assumed.
7. **Issue movement.**
   - `issues.md` proposes a narrowing of `[17-kc-…]`, and of `[14-…]` and `[16-…]` if the
     numerical-$T$ check bears on them, and anything it opens.
   - Nothing in the records recommends a design or a hand-over window.
8. **The records.**
   - The new scripts are `black`-clean, and the copies are untouched.
   - Every output names its script's SHA-256.
   - Every relative link resolves.
   - The log classifies every deviation.

## 4. After the review

**Make one commit** on `handover-remedial`, holding:
- the worktree's records, the document and the log;
- the board's row and item for 18;
- the narrowings, and anything `issues.md` opens;
- `docs/OPEN_ISSUES.md` to match, counted;
- this directory's README row for 18.

If any copy or new script is not `black`-clean, add its folder to CLAUDE.md's list of unformatted
record scripts in the same commit.

Afterwards, remove the worktree with `git worktree remove`, once the commit has been checked.

**Then put the result to the user, in plain terms:**
- the error at production's hand-over (Part 1), and the admixture against the junction error;
- whether the hybrid solved every $k$, which $k$ the rule moved, and its self-convergence;
- the numerical-$T$ check, beside production's present representation;
- $K$'s cost, and whether its step count exploded;
- `terms.md`'s readings, as they came out.

**The user decides** between the hybrid, a deeper hand-over, and neither.

## 5. Stops

Relay the subagent's stops verbatim; do not adjudicate them. Never push without the user's word.
