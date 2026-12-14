# Orchestrator note — prompt 16, the exact-phase prototype

**Prompt:** [`../16-exact-phase-prototype.md`](../16-exact-phase-prototype.md) · **Written:**
2026-12-14 · **Runs:** on the laptop, in a worktree of its own, Ray-free, with no store and no
lock. **One stop**, after the review, with the result put to the user.

## 0. Before dispatch

- **The dispatch SHA** is the commit that lands this note and the prompt on `handover-remedial`.
  The prompt runs on the laptop, so it needs no push.
- **Prompt 14 is paused** at its Part A stop, in `../SecondaryGWKit-handover-14` on
  `handover-14-b2a`, with uncommitted Part A edits. **Do not touch that worktree.** Prompt 16
  shares nothing with it.
- **Commit by explicit path.** Another session may commit to `handover-remedial` in the main
  checkout. Whichever commit lands second resolves the board and `docs/OPEN_ISSUES.md` by reading
  both sides, and re-counts the index.

## 1. Set-up and the Gate

1. **Discovery.** Run `./venv/bin/python -m runregistrykit list` in the main checkout. Report
   anything running or stale.
2. **The worktree.**
   - Create it: `git worktree add -b handover-16-exact-phase ../SecondaryGWKit-handover-16 <dispatch SHA>`.
   - Symlink `./venv` into it, and add `venv` to `.git/worktrees/SecondaryGWKit-handover-16/info/exclude`.
3. **Re-read the Gate yourself** (prompt §1), in the worktree.
4. **Touch a marker** in your scratchpad, for the review's scope check.

No test baseline is needed: the prompt changes no production or test file, and acceptance item 6
checks that.

## 2. Dispatch

- **One fresh-context Opus subagent**, with the prompt, the dispatch SHA, the worktree's path and
  this note's §0.
- **Tell it to stop before any $K$ run** if the references (acceptance item 2) or the control
  (item 3) fail. These are stops, not things to work around.
- **Relay every question it asks to the user word for word.** Do not answer for the user.
- **The subagent commits nothing.** The commit is yours, after the review.

## 3. The review: eight checks

1. **Scope.**
   - `git status --short` in the worktree lists only `docs/handover/exact-phase/`,
     `docs/handover/EXACT-PHASE-PROTOTYPE.md` and the log.
   - `find` with `-newer <marker>` across the main checkout and `var/` shows nothing else written.
   - `git diff --stat 5573c5e8 HEAD` on the code directories is still empty.
2. **The references.** With your own `mpmath` code, compute the reference $\omega$ for $T$ and
   for $G$ at two points ($w = 2/9$, $x = 19$ and $x = 300$). They must agree with the subagent's
   to at least 12 digits. Check $\nu$ for both sectors against `domenech.py` and `analytic_Gk.py`
   yourself.
3. **The control.** Re-fit $L_z$'s $c_2$ for $T$ at $w = 2/9$ from the subagent's output. Compare
   it with $(1-m^2)/(8m^2) = 0.055$ by hand.
4. **`terms.md` came first.** Its mtime precedes every $K$ output's, and its SHA-256 matches the
   one the log recorded before the first $K$ run.
5. **Re-run one $K$ cell** yourself, from the committed script: $T$, $w = 2/9$, $x_s = 10^6$,
   both tolerances. It must reproduce the recorded readings to the last printed digit.
   **Since prompt §6 (2026-12-14):** also re-run one $K_c$ cell, $T$, $w = 2/9$, both tolerances,
   and check that `terms.md`'s $K_c$ readings (or its dated addendum) predate every $K_c$ output.
6. **The two tolerances.** Every $K$ reading in `EXACT-PHASE-PROTOTYPE.md` has both, and the
   document says where they differ by more than the tighter one's declared error.
7. **Issue movement.** `issues.md` proposes:
   - the narrowing of `[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]` by the
     control;
   - an issue for $G$, if $G$ carries the error.
   
   Nothing in the records recommends a choice between $K$ and $L_x$.
8. **The records.**
   - The scripts are `black`-clean.
   - Every output names its script's SHA-256.
   - Every relative link in the new documents resolves.
   - The log classifies every deviation.

## 4. After the review

**In one commit,** on `handover-remedial`:
- the worktree's records, the document and the log;
- the board's row and item for 16;
- `[14-…]` narrowed, and anything `issues.md` opens;
- `docs/OPEN_ISSUES.md` to match, counted;
- this directory's README row for 16.

Remove the worktree afterwards, with `git worktree remove`, once the commit has been checked.

Then put the result to the user: §3's tables and `terms.md`'s readings, as they came out. **The
user chooses** between the exact phase and LG in the right variable, and what follows for prompt 14
and E1.

## 5. Stops

Relay the subagent's stops verbatim; do not adjudicate them. Never push without the user's word.
