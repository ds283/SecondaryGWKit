# Orchestrator note — prompt 19, the hybrid at the break points

**Prompt:** [`../19-the-hybrid-at-the-break-points.md`](../19-the-hybrid-at-the-break-points.md) ·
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
     `git worktree add -b handover-19-hybrid-breakpoints ../SecondaryGWKit-handover-19 <dispatch SHA>`.
   - Symlink `./venv` into it. Add `venv` to
     `.git/worktrees/SecondaryGWKit-handover-19/info/exclude`, creating its `info/` directory if
     it is missing.
3. **Re-read the Gate yourself** (prompt §1), in the worktree.
4. **Touch a marker** in your scratchpad, for the review's scope check.

## 2. Dispatch

- **Dispatch one fresh-context Opus subagent.** Give it the prompt, the dispatch SHA, the
  worktree's path and this note's §0.
- **Tell it to stop before any Part 1, 2, 3 or 4 run** if any copy is not byte-identical or C1, C2 or
  C3 (§2.1) does not hold.
- **Tell it that the user's standing requirement is §2.2:** break points come only from the
  cosmology's declaration, passed to the solver functions as a list; no break point is ever a
  literal. A treatment that cannot be written that way is a stop.
- **Tell it that the document's §1 must answer Q1–Q8 of the prompt's §0.1 directly**, each with
  a number, and hold the side-by-side table; that is what the user decides from. Readings organised
  only by Part are not enough: that was prompt 18's shortfall.
- **Relay every question it asks to the user word for word.** Do not answer for the user. Likely
  questions: a subset under §5's time budget, and production's Levin call needing Ray.
- **The subagent commits nothing.** The commit is yours, after the review.

## 3. The review: nine checks

1. **Scope.**
   - `git status --short` in the worktree lists only `docs/handover/hybrid-breakpoints/`,
     `docs/handover/HYBRID-BREAKPOINTS.md` and the log.
   - `find -newer <marker>` across the main checkout and `var/` shows nothing else written.
   - The code diff since `5573c5e8` is still empty.
2. **The copies and the controls.**
   - `sha256sum` every file under `scripts/from_18/` against `docs/handover/hybrid-phase/scripts/`.
   - Re-run C1 and C2 yourself against prompt 18's shard records, with your own line comparison.
   - Re-run C3 and check that the re-matched $B$ and $\delta\theta$ equal the un-re-matched ones.
3. **No literal break point.**
   - Grep every new script for the three QCD break redshifts, their $u$, and the equation of state's
     branch temperatures, in any spelling (`8.64`, `8.6448`, `1.187`, `1.1872`, `4.25`, `4.253`,
     and the temperatures from `QCD_EOS`). There must be none outside comments.
   - Check that every solver function takes the points as an argument, and that only the harness
     calls `_cosmology_break_points`.
4. **`terms.md` came first.** Its mtime precedes every Part 1, 2, 3 and 4 output, and its SHA-256
   matches the one the log recorded before the first run. The §2.5 addendum postdates every Part 1
   output and predates every Part 3 and 4 output, and is the only change.
5. **One re-match by hand.** For one QCD $T$ cell affected at $n = 5$, take the representation's
   $T$ and $T'$ at $u_b +$ standoff from the record, apply production's matching formula yourself
   (`TkWKBIntegration.store`'s lines, written out) on the far side, and check $B$ and
   $\delta\theta$ against the record.
6. **Re-run cells** from the committed scripts. Each must reproduce the recorded readings to the
   last printed digit:
   - Part 1: QCD, $T$, $k = 2.1637\times10^8$, $n = 5$, every treatment;
   - Part 3: QCD, $G$, one affected $k$, $n = 5$; and LambdaCDM $T$, $k = 10^5$, $n = 5$, which must
     also equal prompt 18's line.
7. **The answers.**
   - The document's §1 answers Q1–Q8 in order, each opening with a direct statement and a number.
   - Trace every number in §1 and in the side-by-side table to an output line or a cited committed
     record. Recompute one Part 4 off-node error yourself, for one $T$ interval, from the spline and
     the reference.
   - No cell of the table is empty, and none says "inconclusive" where a number exists.
8. **Issue movement.**
   - `issues.md` proposes a narrowing or closure of each `[18-…]` issue and of `[17-kc-…]`, and of
     `[14-…]` and `[16-…]` if Part 3 bears on them, and anything it opens.
   - Nothing in the records recommends a design, a treatment or a hand-over window.
9. **The records.**
   - The new scripts are `black`-clean, and the copies are untouched.
   - Every output names its script's SHA-256.
   - Every relative link resolves.
   - The log classifies every deviation.

## 4. After the review

**Make one commit** on `handover-remedial`, holding:
- the worktree's records, the document and the log;
- the board's row and item for 19;
- the narrowings and closures, and anything `issues.md` opens;
- `docs/OPEN_ISSUES.md` to match, counted;
- this directory's README row for 19.

If any copy or new script is not `black`-clean, add its folder to CLAUDE.md's list of unformatted
record scripts in the same commit.

Afterwards, remove the worktree with `git worktree remove`, once the commit has been checked.

**Then put the result to the user, in plain terms:** the answers to Q1–Q8 from the document's §1,
in order, each with its number, and the side-by-side table of option (d) against the hand-over at
$e^5$ with (b)+(c); then `terms.md`'s readings as they came out.

**The user decides.**

## 5. Stops

Relay the subagent's stops verbatim; do not adjudicate them. Never push without the user's word.
