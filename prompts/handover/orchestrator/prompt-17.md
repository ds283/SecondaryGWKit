# Orchestrator note — prompt 17, the collocation phase's domain

**Prompt:** [`../17-collocation-domain-and-handover-margin.md`](../17-collocation-domain-and-handover-margin.md) ·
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
     `git worktree add -b handover-17-collocation-domain ../SecondaryGWKit-handover-17 <dispatch SHA>`.
   - Symlink `./venv` into it, and add `venv` to
     `.git/worktrees/SecondaryGWKit-handover-17/info/exclude`.
3. **Re-read the Gate yourself** (prompt §1), in the worktree.
4. **Touch a marker** in your scratchpad, for the review's scope check.

## 2. Dispatch

- **Dispatch one fresh-context Opus subagent.** Give it the prompt, the dispatch SHA, the
  worktree's path and this note's §0.
- **Tell it to stop before any Part 1 or Part 2 run** if the copies are not byte-identical or the
  control (§2.1) does not reproduce prompt 16's cell.
- **Relay every question it asks to the user word for word.** Do not answer for the user. A
  proposed subset of $k$, under §5's time budget, is such a question.
- **The subagent commits nothing.** The commit is yours, after the review.

## 3. The review: eight checks

1. **Scope.**
   - `git status --short` in the worktree lists only `docs/handover/collocation-domain/`,
     `docs/handover/COLLOCATION-DOMAIN.md` and the log.
   - `find -newer <marker>` across the main checkout and `var/` shows nothing else written.
   - The code diff since `5573c5e8` is still empty.
2. **The copies and the control.**
   - `sha256sum` the three files under `scripts/from_16/` against
     `docs/handover/exact-phase/scripts/`.
   - Re-run the control cell yourself: $T$, $w = 2/9$, both tolerances. It must match
     `docs/handover/exact-phase/out/s04_Kc.txt`'s lines.
3. **The hand-over points by hand.**
   - At $w = 2/9$, compute $x_T(e^3)$ and $x_G(e^3)$ from $\tau = 2/((1+3w)aH)$.
   - On LambdaCDM at $k = 10^5$/Mpc, compute $z_{e3}$ and $x_T$ there with your own short script.
   - Both must agree with the document.
4. **`terms.md` came first.** Its mtime precedes every Part 1 and Part 2 output's, and its SHA-256
   matches the one the log recorded before the first run.
5. **Re-run two cells** from the committed scripts. Each must reproduce the recorded readings to the
   last printed digit:
   - Part 1: $T$, $w = 2/9$, $x_{\rm top} = x_T(e^3)$, top interval $2\omega L \approx 100$, degree
     24, both tolerances;
   - Part 2: LambdaCDM, $T$, $k = 10^5$/Mpc, $z_{\rm top} = z_{e3}$, both tolerances.
6. **The repair's size, spot-checked.** For the Part 2 cell, recompute
   $R.\text{delta} - \rho.\text{delta}$ at $z = 0.1$ from the run's $R$ and your own call of
   `cached_phase_residual`. Set its sign and size beside prompt 16 §6's $L_z - K_c$ phase difference
   for the same $k$ and sector.
7. **Issue movement.**
   - `issues.md` proposes narrowings of `[14-…]` and `[16-…]`, and anything it opens.
   - Nothing in the records recommends a hand-over window or a solver design.
8. **The records.**
   - The new scripts are `black`-clean, and the copies are untouched.
   - Every output names its script's SHA-256.
   - Every relative link resolves.
   - The log classifies every deviation.

## 4. After the review

**Make one commit** on `handover-remedial`, holding:
- the worktree's records, the document and the log;
- the board's row and item for 17;
- the narrowings, and anything `issues.md` opens;
- `docs/OPEN_ISSUES.md` to match, counted;
- this directory's README row for 17.

If the copies under `from_16/` or any other new script is not `black`-clean, add its folder to
CLAUDE.md's list of unformatted record scripts in the same commit.

Afterwards, remove the worktree with `git worktree remove`, once the commit has been checked.

**Then put the result to the user:**
- Part 1's floor table and the error at production's hand-over;
- Part 2's self-convergence, the repair's size and the break points;
- `terms.md`'s readings, as they came out.

**The user decides** whether the hand-over window moves, and what the production solver's domain
rule, acceptance test and break-point treatment are.

## 5. Stops

Relay the subagent's stops verbatim; do not adjudicate them. Never push without the user's word.
