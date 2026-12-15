# Orchestrator note — prompt 22, the transfer function on the exact phase

**Prompt:** [`../22-the-transfer-function-on-the-exact-phase.md`](../22-the-transfer-function-on-the-exact-phase.md) ·
**Written:** 2026-12-15 · **Runs:** on the laptop, in a worktree of its own. It is Ray-free, with no store beyond
`StoreFixtures/` and no lock. **It changes production:** $T$'s producer, storage, key, fingerprint and consumers,
and `QuadSourceIntegral`'s partition. $G$ stays on $\rho$, bit for bit. **One stop**, after the review, with the
result put to the user.

## 0. Before dispatch

- **The dispatch SHA** is the commit that lands this note and the prompt on `handover-remedial`. The prompt runs on
  the laptop, so it needs no push.
- **Prompt 14 is paused** at its Part A stop, in `../SecondaryGWKit-handover-14` on `handover-14-b2a`, with
  uncommitted Part A edits. **Do not touch that worktree.** Its B2a measurement will resume on the repaired phase
  after prompt 24, so nothing here has to keep its results valid.
- **Commit by explicit path.**
- **This prompt makes no rehearsal pair.** `CLAUDE.md` invariant 7 would ask for one; design §4 gives the certificate
  to prompt 24, for $T$ and $G$ together. The prompt says so (its §0) and the log records it as `STRUCTURALLY
  REQUIRED`. Do not ask for one in the review.
- **The prompt's §0.1 holds four things found while writing it.** Make sure the subagent reads them before it writes
  code: $\varphi$ formed exactly from small terms (item 1); the end-sample measurement made first, because it decides
  the piece table (item 2); the stop-set cost measured, not changed (item 3); the $\rho$-based tests accounted for
  one by one (item 4).

## 1. Set-up and the Gate

1. **Discovery.** Run `./venv/bin/python -m runregistrykit list` in the main checkout. Report anything running or
   stale.
2. **The worktree.**
   - Create it with `git worktree add -b handover-22-t ../SecondaryGWKit-handover-22 <dispatch SHA>`.
   - Symlink `./venv` into it. Add `venv` to `.git/worktrees/SecondaryGWKit-handover-22/info/exclude`, creating its
     `info/` directory if it is missing.
3. **Take the eight roots' counts yourself**, at the dispatch SHA, in the worktree. Re-read the prompt's Gate.
4. **Run the Gate's live control yourself:** one QCD cell of Part 4 through
   `docs/handover/hybrid-breakpoints/scripts/p4_consumers.py --model QCD --k …`, its $T$ line against the shard's.
5. **Touch a marker** in your scratchpad, for the review's scope check.

## 2. Dispatch

- **Dispatch one fresh-context Opus subagent.** Give it the prompt, the dispatch SHA, the worktree's path and this
  note's §0.
- **Tell it the order:** `state/rules.md` first; then Q4 and the "before" records at the dispatch SHA (the prompt's
  §2.1), before any production file changes; then the code; then the reproduction. The bars and Q4's rule are fixed
  by the prompt and are not to be loosened.
- **Tell it that the reproduction of Part 4 is the proof** (Q1 and Q2): production's stored rows and consumer
  against `bp_rep.Rep` and `consumer_d` on all 100 cells. A difference over its bar is investigated to its
  arithmetic before anything else is run, and is a stop if it is not a defect in the new code.
- **Tell it that $G$ must not move** (Q6), and that `phase_residual_integrand` builds the source grid and is not
  touched.
- **Tell it that the adapter and `Collocation/` do not change**, and that the datastore layer is `datastorekit`'s:
  the piece table is declared through the factory and `config/`.
- **Tell it that the record's §1 must answer Q1–Q10 of the prompt's §0.2 directly**, each with a number.
- **Relay every question it asks to the user word for word.** Do not answer for the user. Likely ones: Q4's verdict
  if the two arrangements tie at three figures on one quantity and not the other; a $\rho$-based test whose subject
  is half gone; a reading over its bar on a QCD cell above a discontinuity.
- **The subagent commits nothing.** The commit is yours, after the review.

## 3. The review: nine checks

1. **Scope.**
   - `git status --short` in the worktree lists only the paths of the prompt's acceptance item 11.
   - `git diff <dispatch SHA> -- ComputeTargets/exact_phase.py Collocation/` is empty.
   - `git diff <dispatch SHA> -- ComputeTargets/phase_residual.py` touches nothing `phase_residual_integrand` or the
     $G$ path reads.
   - `find -newer <marker>` across the main checkout and `var/` shows nothing else written.
2. **The reproduction, re-run by you.** On two cells, QCD $T$ at $k = 2.1637\times10^8$ (C2, a discontinuity in
   $K$'s band) and one LambdaCDM cell, each in a fresh process:
   - build the $T$ object through production's compute and store yourself (fake Ray, as the tests do), and
     `TkSourceFunctions` from it;
   - run `bp_rep.Rep` and `p4_consumers`' `consumer_d` on the same cell;
   - compare at every stored sample and every off-node point with your own few lines, not the record's comparison
     code, and check the worst values against the record's.
3. **The rules and the records.**
   - `rules.md` holds the prompt's bars and Q4's rule, and predates every output that reads prompt 19's numbers.
   - Re-run one shard of the reproduction, or ten cells of both models, and check it reproduces the recorded
     figures.
   - Q4's verdict follows its rule from the recorded numbers, and the piece table follows the verdict.
4. **The re-match by hand.** At one QCD declared point below an anchor, take the piece above's $T$ and $T'$ at $u$,
   and the lower side's $\omega$, $d\ln\omega/dz$, $\epsilon$ and $c_s^2$ at $u - \sigma$ from the adapter's `read`,
   apply the matching formula yourself, and compare $B_j$, $\delta_j$ with the stored piece row, bit for bit or to
   the last ulp with the reason.
5. **$\varphi$ and the literals.**
   - Read how $\varphi$ is formed: the per-piece constant $c_j$ reduced exactly, the small terms summed, and never a
     float difference of two numbers of size $k\,x$. Rebuild $\Theta$ at a few samples in exact arithmetic yourself.
   - Read the re-match: the piece above's phase at $u$ is formed the same exact way and reduced modulo $2\pi$ before
     its sine and cosine, never as `k * float(delta)`. At one QCD point at the largest $k$, compare the stored
     $\delta_j$ with one formed from the float phase, and record the difference.
   - Grep the changed production files for float literals, break points and the standoff. Every point comes from
     the declaration, the standoff from `BREAK_POINT_STANDOFF`, the key's settings from `exact_phase_settings()`.
6. **The mutations.** In scratch copies, and see each fail its test:
   - remove the re-match (carry the constants across a point);
   - drop a declared point from `build_partition`'s edges;
   - drop the adapter's settings from the key;
   - form $\varphi$ as the float difference;
   - store an object whose solve failed.
7. **The store and $G$.**
   - `FINGERPRINT_FORMAT` is 7, the golden file was regenerated by the test's own procedure, and the format guard
     passes.
   - Run the round-trip test, and read the factory's write and read of `TkWKBPiece`: in the object's transaction,
     sharded with it.
   - Re-run Q6's $G$ comparison yourself on one cell: today's stored $G$ values at the dispatch SHA against the
     worktree's, in `float.hex`.
8. **The comments and the tests.**
   - The three comments of the prompt's §2.7 are at the code named. Each names its issue by its full board slug,
     and each figure matches its source document. Check each figure there yourself, not through the log.
   - `TestBreakPointKnotsBuyWhatTheSamplesResolve` was rewritten, not deleted, and its docstring says why.
   - Every test of the prompt's §0.1 item 4 has a line in the log: kept, rewritten or removed, and why. Read two of
     the rewritten ones against their originals.
9. **The suites and the records.**
   - Run all eight roots yourself. Every count change matches the log's test-by-test account.
   - `black --check` is clean on every new and changed file.
   - Every output names its script's SHA-256, and the SHA-256 matches the committed script.
   - Every relative link resolves.
   - The log classifies every deviation, including the deferred rehearsal pair, and records each test's mutation.
   - The record's §1 answers Q1–Q10, and each number traces to an output.

## 4. After the review

**Make one commit** on `handover-remedial`, holding:
- the code, the tests, the records, the document and the log;
- the board's row and item for 22, and anything `issues.md` opens;
- design §6's moves:
  - close `[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]` on Q5's evidence (to the board's §4,
    its index row deleted);
  - move `[19-the-ripple-…]` to the index's Inert section, once you have checked both its comments are in (prompt
    21's in `exact_phase.py`, this prompt's at the segmented splines);
  - add a dated line to `[18-the-representations-amplitude-jumps-with-h-at-qcds-break-points]` and
    `[19-levins-work-…]` saying their comments are in for $T$; they stay open (design §6);
- a **Narrowed** line on `[21-the-fixed-stop-set-makes-the-exact-phase-cost-four-times-the-residual-table]` with
  Q10's figures for $T$; the choice stays the user's;
- `docs/OPEN_ISSUES.md` to match, counted;
- this directory's README row for 22.

Afterwards, remove the worktree with `git worktree remove`, once the commit has been checked.

**Then put the result to the user, in plain terms:** the answers to Q1–Q10 from the record's §1, in order, each
with its number, and Q10's stop-set figures as a decision for them. **Prompt 23, $G$ end to end, is written after
the user has seen the result.**

## 5. Stops

Relay the subagent's stops verbatim; do not adjudicate them. Never push without the user's word.
