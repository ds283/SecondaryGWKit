# Orchestrator note — prompt 23, the Green's function on the exact phase

**Prompt:** [`../23-the-greens-function-on-the-exact-phase.md`](../23-the-greens-function-on-the-exact-phase.md) ·
**Written:** 2026-12-16, revised the same day for the logarithm's spline · **Runs:** on the laptop, in a worktree
of its own. It is Ray-free, with no store beyond `StoreFixtures/` and no lock. **It changes production:**
- $G$'s producer, storage, key, fingerprint and consumer, and `QuadSourceIntegral`'s partition;
- it retires the $\rho$ path whole and replaces the solver label for both sectors;
- it splines the logarithm of each sector's amplitude, $G$'s and $T$'s $M$, on the user's decision.

$T$'s stored values do not move; `TkSourceFunctions`' readings move through $M$ alone. **One stop is likely
early:** Q4's verdict, before any production code changes. Then one stop after the review, with the result put to
the user.

## 0. Before dispatch

- **The dispatch SHA** is the commit that lands this note and the prompt on `handover-remedial`. The prompt runs on
  the laptop, so it needs no push.
- **Prompt 14 is paused** at its Part A stop, in `../SecondaryGWKit-handover-14` on `handover-14-b2a`, with
  uncommitted Part A edits. **Do not touch that worktree.**
- **Commit by explicit path.**
- **This prompt makes no rehearsal pair.** Design §4 gives the certificate to prompt 24. The log records the deferral
  as `STRUCTURALLY REQUIRED`. Do not ask for one in the review.
- **What prompt 22 taught, which this note acts on:**
  1. **A harness that disagrees with production by a decision is changed to match, in place.** The user's words
     after prompt 22's second stop: *"Please just change `consumer_d` to use the same spline as production. Do not
     add kludgy workarounds such as keeping a special copy of `consumer_d`."* Never propose a parallel copy of
     `G_part`, or an argument that a committed record forbids the change.
  2. **Production carries no records-only hook.** Prompt 22's review removed a `phase=` keyword that only a script
     passed. A script that needs production to behave differently patches it, in the script.
  3. **Every quoted record is re-run at the final tree.** In prompt 22, several outputs named an earlier script or
     production file, and the review re-ran them all. Tell the subagent to plan for it (the prompt's §2.8,
     provenance), and check every output's SHA-256s against the committed files yourself (§3 check 9).
  4. **The cache is keyed by store id.** A script that builds two models with one id shares a solve between them,
     as prompt 22's round trip did. Check that every script clears the cache between models.
  5. **Time the two cost arms one straight after the other,** on a quiet machine. Run them yourself at the end if
     the subagent's ran in different sessions.
- **The prompt's §0.1 holds nine things found while writing it.** Make sure the subagent reads them before it writes
  code, above all:
  - item 1: Part 4's $G$ sources were all pure-WKB, so production runs on the harness's inputs;
  - item 2: Q4 decides the consumer, and can stop;
  - item 3: the stale solver label;
  - item 4: `phase_residual_integrand` stays, bit for bit;
  - item 6: both amplitudes are splined as their logarithms, the user's decision, and the harness is changed to
    match before Q4 runs;
  - item 9: the harness is changed to match, never copied.

## 1. Set-up and the Gate

1. **Discovery.** Run `./venv/bin/python -m runregistrykit list` in the main checkout. Report anything running or
   stale.
2. **The worktree.**
   - Create it with `git worktree add -b handover-23-g ../SecondaryGWKit-handover-23 <dispatch SHA>`.
   - Symlink `./venv` into it. Add `venv` to `.git/worktrees/SecondaryGWKit-handover-23/info/exclude`, creating its
     `info/` directory if it is missing.
3. **Take the eight roots' counts yourself**, at the dispatch SHA, in the worktree. ComputeTargets takes about 35
   minutes now: run it in the background, with its output in a file. Re-read the prompt's Gate.
4. **Run the Gate's two live controls yourself:**
   - one QCD $G$ cell of Part 4, its $G$ line against the shard's;
   - one QCD $G$ cell of Part 3 at $n = 5$, its lines against the shard's.
5. **Make a review copy of the dispatch tree** for the "before" comparisons: a detached worktree at the dispatch
   SHA under `var/handover-23-scratch/review/dispatch`, with the venv symlinked. Remove it with
   `git worktree remove` before you finish.
6. **Touch a marker** in your scratch directory, for the review's scope check.

## 2. Dispatch

- **Dispatch one fresh-context Opus subagent.** Give it the prompt, the dispatch SHA, the worktree's path and this
  note's §0.
- **Tell it the order:**
  1. `state/rules.md` first;
  2. then the prompt's §2.1 in its order, before any production file changes: the amplitude splines' "before"
     records, the harness change, Q4, and the other "before" records at the dispatch SHA;
  3. then the code;
  4. then the reproduction;
  5. last, every quoted record re-run at the final tree.

  The bars, Q4's rule and Q5's threshold are fixed by the prompt and are not to be loosened.
- **Tell it that Q4's "side" verdict is a stop**, made before any production code. It reports the three
  arrangements' figures and the seeded-range count, and waits.
- **Tell it that the reproduction is the proof** (Q1 and Q2): seeded objects against Part 3's `Rep`, pure-WKB
  objects and the consumer against Part 4's `G_part`. A difference over its bar is investigated to its arithmetic
  before anything else is run. It is a stop if it is not a defect in the new code.
- **Tell it that $T$'s stored values must not move** but for its solver label, and that its consumer moves only
  through $M$'s spline, within the bar of the changed `T_part_d` (Q6). `phase_residual_integrand` builds the source
  grid: moved if need be, never changed.
- **Tell it that the adapter and `Collocation/` do not change**, beyond `exact_phase.py`'s comments that name the
  retired module. The datastore layer is `datastorekit`'s: the piece table is declared through the factory and
  `config/`.
- **Tell it that the record's §1 must answer Q1–Q12 of the prompt's §0.2 directly**, each with a number.
- **Relay every question it asks to the user word for word.** Do not answer for the user, and do not argue for a
  side. Likely ones:
  - Q4's verdict, and how to produce side sources if it is "side";
  - a $\rho$-based test whose subject is half gone;
  - the unwrap and the rectifier, if the re-matched objects change what they repair;
  - a reading over its bar on a QCD cell above a discontinuity;
  - an amplitude that changes sign within a piece.
- **The subagent commits nothing.** The commit is yours, after the review.

## 3. The review: nine checks

1. **Scope.**
   - `git status --short` in the worktree lists only the paths of the prompt's acceptance item 12.
   - `git diff <dispatch SHA> -- Collocation/` is empty.
   - `git diff <dispatch SHA> -- ComputeTargets/exact_phase.py` touches comments and docstrings only.
   - `phase_residual_integrand`'s body is byte-identical to the dispatch SHA's, wherever it now lives.
   - `find -newer <marker>` across the main checkout and `var/` shows nothing else written.
2. **The reproduction, re-run by you.** Each in a fresh process:
   - a seeded QCD $G$ at C2's $k$ ($2.1637\times10^8$) from its numerical stop, built through production's compute
     and store yourself (fake Ray, as the tests do), against `bp_rep.Rep` at every stored sample;
   - one of Part 4's QCD $G$ cells whose band holds a declared point. Build the pure-WKB objects at its band
     sources, the `GkSource` at $z_R$ and `GkSourcePolicyData`'s functions. Compare with `Rep` and `G_part`'s
     `consumer_d` at every off-node source;
   - one LambdaCDM cell of each kind;
   - one QCD $T$ cell of prompt 22's Q2: `TkSourceFunctions` against the changed `T_part_d`, and against today's
     reading in your dispatch copy, where the two may differ only in the amplitude.

   Compare with your own few lines, not the record's comparison code, and check the worst values against the
   record's.
3. **The rules and the records.**
   - `rules.md` holds the prompt's bars, Q4's rule and Q5's threshold, and predates every output that reads prompt
     19's numbers.
   - Q4's verdict follows its rule from the recorded numbers, and the consumer follows the verdict.
   - Re-run one shard of the reproduction, or ten cells of both kinds, and check it reproduces the recorded figures.
4. **The re-match by hand.** At one QCD declared point below an anchor, for a seeded object:
   - take the piece above's $G$ and $G'$ at $u$, and the lower side's $\omega$, $d\ln\omega/dz$ and $\epsilon$ at
     $u - \sigma$, from the adapter's `read`;
   - apply the matching formula yourself, and compare $B_j$ and $\delta_j$ with the stored piece row, bit for bit
     or to the last ulp with the reason.
5. **$\varphi$ and the literals.**
   - Read how $\varphi$ and $\varphi_G$ are formed: the per-piece constant reduced exactly, the small terms summed,
     never a float difference of two numbers of size $k\tau$. Rebuild $\Theta$ at a few samples in exact arithmetic
     yourself.
   - Grep the changed production files for float literals, break points and the standoff. Every point comes from
     the declaration, the standoff from `BREAK_POINT_STANDOFF`, and the key's settings from
     `exact_phase_settings()`.
6. **The mutations.** In scratch copies, see each of the prompt's §2.9 mutations fail its test.
7. **The store, $T$ and $\rho$.**
   - `FINGERPRINT_FORMAT` is 8, the golden file was regenerated by the test's own procedure, and the format guard
     passes.
   - Read the factory's write and read of `GkWKBPiece`: in the object's transaction, sharded with it.
   - Re-run Q6's $T$ comparison yourself on one cell, today's stored $T$ in your dispatch copy against the
     worktree's, in `float.hex`.
   - Read the harness diff (`p4_consumers.py`, `te_common.py`): only the amplitude splines change, each with its
     reason, and no copy of the old spline is kept.
   - Build one model's source grid in both, and compare in `float.hex`.
   - Grep for every retired name outside `docs/` and `prompts/`, and read the new solver label's registration in
     `main.py`.
8. **The comments and the tests.**
   - The four comments of the prompt's §2.7 are at the code named. Each names its issue by its full board slug,
     and each figure matches its source document. Check each figure there yourself, not through the log.
   - Every test of the prompt's §0.1 item 8 has a line in the log: kept, rewritten or removed, and why. Read two of
     the rewritten ones against their originals.
   - Read what became of the unwrap and the rectifier, and whether the log's reason holds.
9. **The suites and the records.**
   - Run all eight roots yourself. Every count change matches the log's test-by-test account.
   - `black --check` is clean on every new and changed file.
   - **Every output names its script's SHA-256 and the production files' SHA-256s, and each matches the committed
     file.** Check every one with a script of your own. The only exceptions are the "before" records, which name
     the dispatch SHA's production files.
   - Every relative link resolves.
   - The log classifies every deviation, including the deferred rehearsal pair, and records each test's mutation.
   - The record's §1 answers Q1–Q12, and each number traces to an output.

Fix small residue yourself, in the worktree before the commit, and record it in the log's "Orchestrator review"
section. Anything larger is relayed to the user.

## 4. After the review

**Make one commit** on `handover-remedial`. Commit in the worktree, then fast-forward `handover-remedial` to it. The
commit holds:
- the code, the tests, the records, the document and the log;
- the board's row and item for 23, and anything `issues.md` opens;
- the closings, each to the board's §4 with its index row deleted:
  - `[16-the-gk-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]`, on Q5;
  - `[18-the-representations-amplitude-jumps-with-h-at-qcds-break-points]`, on Q3, once you have checked $G$'s
    re-match comment;
  - `[18-the-exact-phase-is-not-non-oscillatory-across-a-qcd-break-point]`, leaving the `[19-…]` issues (design §6);
  - `[22-phase-residual-integrand-builds-the-source-grid-and-must-outlive-phase-residual]`, on Q6's source grids;
  - `[22-the-consumers-cubic-spline-of-m-is-wrong-by-h4-p4-over-384]`, on Q12, once both splines are the
    logarithm's;
- a dated line on `[19-levins-work-…]` saying its comment is in for $G$; it stays open until prompt 24;
- `docs/OPEN_ISSUES.md` to match, counted;
- this directory's README row for 23.

Afterwards, remove both worktrees with `git worktree remove`, once the commit has been checked. **Do not push**
without the user's word, and ask before deleting `var/handover-23-scratch/`.

**Then put the result to the user, in plain terms:**
- the answers to Q1–Q12 from the record's §1, in order, each with its number;
- Q12's before and after for both sectors, and what now sets LambdaCDM's $T$ error against the tight reference.

**Prompt 24, the certification, is written after the user has seen the result.**

## 5. Stops

Relay the subagent's stops verbatim; do not adjudicate them. Ask the user questions in plain text, never as buttons.
Never push without the user's word.
