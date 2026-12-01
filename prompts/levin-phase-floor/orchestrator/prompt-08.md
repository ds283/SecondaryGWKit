# Orchestrator — prompt 08, the trust check's blind spot, then fact-finding for layer 3 and `rtol`

Read [`README.md`](README.md) in this directory first: it holds the rules that bind you.
**You do not write code**, and the deliberate breakages are the agent's, not yours.

**The prompt:** [`prompts/levin-phase-floor/08-trust-blind-spot-and-g3-fact-finding.md`](../08-trust-blind-spot-and-g3-fact-finding.md).

**Board item:** 08. **Model:** Opus, for every agent; you review on whatever model you were started with.

**Closes, in its records commit, on the user's word,** each under the prompt header's condition:
`[07c-r2-28-trusted-levin-leaf-hides-a-common-error]` and `[07d-trusted-q-beats-cc93-on-knotted-group-leaves]`.
**At G3,** on the user's answers: `[06m-calls-flagged-unconverged-within-their-request]`,
`[07c-stopped-leaf-declaration-overstates]`, `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`, and
G2's L2 as reopened.

The prompt runs in four parts:
- **Part A (prompt §2), the blind spot measured,** on the Mac Studio: one Claude Code session there, the measuring
  agent, in a worktree at the dispatch SHA. It ends at a planned stop. This note's §A.
- **Part B (prompt §1, §3, §4), the code,** on the laptop: a fresh-context subagent in the main checkout, one
  commit. This note's §B.
- **Part C (prompt §5, §6),** on the Mac Studio, through an orchestrator session there: R34 under the lock, then the
  census. This note's §C, completed by an addendum at its dispatch.
- **Part D (prompt §10), the fact-finding,** on the Mac Studio, after Part C's records land: one measuring session.
  It ends at gate G3. This note's §D.

## 0. The order, and why

1. **Part A first, because §1 and §3 wait on it,** and because Part D's questions read declared errors that the
   blind spot biases (prompt §0.2).
2. **At Part A's stop** relay the agent's tables **as it wrote them**, with your own re-scoring beside them (§A.3).
   The user chooses. Write §1, §3 and §9 from the choice, with the predictions it adds, and show the text to the user.
   It is committed and pushed on their word; that commit is Part B's dispatch SHA.
3. **Part B lands before Part C starts; Part C's records land before Part D starts.**
4. **Every tree on the Mac Studio is a worktree.** The main checkout there supplies the venv, the stores, `var/` and
   the registry, and never moves while anything runs. Git there is read with `--no-optional-locks`. Only the laptop
   writes git on the Mac Studio: `fetch`, `worktree add` and `remove`.
5. **What must not be touched:**
   - A3 v2 and its scratch copy `var/levin-phase-floor-06/wider/state/a3v2_copy/`, read-only;
   - R29's to R33's stores;
   - 07a's, 07b's, 07c's and 07d's census run directories, and 07d's refs7 and diag5 run directories;
   - `var/levin-phase-floor-07/` to `-07d/`.
6. **The Mac Studio is shared.** No part is dispatched until the user says it is free. Part C's R34 needs the shared
   rehearsal lock; exit 3 from `acquire` means stop and ask (`CLAUDE.md`).
7. **After 08,** remind the user to retire A3 v2's scratch copy on the Mac Studio, unless a later prompt needs it.

### 0.1 What 07d taught, which this note carries

- **A dispatch names the launcher by the parent run's recorded command line,** not from memory (07d's rehearsal
  deviation 1): R34's brief quotes R33's from `docs/levin-phase-floor/07d/rehearsal/out/r33_launch_check.txt`.
- **Brief the review's write paths explicitly,** including its own records directory (07d's `review/`).
- **A unit-level clause is vacuous when a change acts in most calls** (07d's census agent, item 5): X1's row clause
  and X0's quiet unit are written by calls, with a quiet-unit rule fixed before the run.
- **Values that move past the sum of two codes' abserrs get references before the records commit** (07d's refs7):
  the census's descriptive "moved past the sum" list is referenced as part of Part C's review, not after it.
- **A projection costs every reference rule it runs,** the 48-point rule included (07d's diag5 deviation).
- **`ray-processes` lists the shell that names `/tmp/ray-sgk`:** run it as a command of its own.

## A. Part A — the blind spot measured, on the Mac Studio

### A.0 Facts checked by the laptop orchestrator at `657ae5eb`, 2026-11-30

Read-only, over `ssh macstudio-tunnel`:
- The registry holds 117 runs, all finished; one, `levin-phase-floor-07d-diag5-20261130T102346`, is recorded
  `failed` with valid readings (07d's log). The lock is free; no Ray process of `/tmp/ray-sgk`.
- The only worktree is the main checkout, at `28ebaf07`; 07d's worktrees are removed.
- 07d's census run directory `levin-phase-floor-07d-census-20261125T131837` holds 149 files, 9.3 GB, checkpoint
  `529ed915…`, with 16 `regions_*.pkl` (330–455 MB each) and per-worker logs. Its census record per call holds leaf
  **counts** by kind, not per-leaf spans; the region pickles are the candidate source of §2.2's per-leaf count, and
  the agent establishes what they hold first.
- R33's store `var/datastores/levin-phase-floor-07d-r33*`, five files, primary `e23f46b7…`.
- refs7's captures and reference inputs (11 pickles) and `state/rows.json` are on the Mac Studio
  (`docs/levin-phase-floor/07d/refs7/KEPT_ON_MAC_STUDIO.txt`); diag5 kept nothing there.

### A.1 Before you dispatch

1. **The dispatch SHA.** The prompt and this note are committed and pushed; that commit is the dispatch SHA.
2. **The user's word that the Mac Studio is free.**
3. **On the Mac Studio, read-only:** the main checkout clean; `runregistrykit list` with nothing `running` or stale;
   the lock free; no `var/levin-phase-floor-08*`; load and free disk recorded; the files of §A.0 and the prompt's
   Gate hashed against their `KEPT_ON_MAC_STUDIO` lines; the scratch copy against `copy_files_certified.txt`.
4. **The worktree:** `git fetch origin` in the Mac Studio main checkout; `git worktree add --detach
   ../SecondaryGWKit-lpf08-<dispatch short SHA> <dispatch SHA>`, with no venv in it.
5. **The marker:** `touch` a file in your scratchpad, and record the time on the Mac Studio.

### A.2 Dispatch

Start one Claude Code session on the Mac Studio over the saved `MacStudio` SSH connection, in the worktree, on
Opus, with `mcp__ccd_session__start_session`. Its brief: prompt §2 is its whole scope; §A.0; the dispatch SHA; and
these rules:
- **Every command** runs with its cwd in the worktree, calls the main checkout's `venv/bin/python` by its absolute
  path, with `PYTHONPATH` set to the worktree and `-B`. Nothing is written in the worktree.
- **It writes only** `var/levin-phase-floor-08/measurement/` and its own registered run directories. No Ray, no
  lock, no store but A3 v2's scratch copy, read-only, for its captures.
- **`--cpus 6`**, and at most six worker processes.
- **Anything over ten minutes** runs as a registered detached run, launched, checked once, and waited on by one
  background `kill -0` loop. Nothing runs unregistered beyond a smoke test.
- **Projections first,** every reference rule costed (the 48-point rule included), reported to you before any
  reading. Beyond 36 hours in all is a stop.
- **Every draw's seed** is written to `state/` before the draw, and every selection saved before any solve.
- **Its records:** `log.md` in README §5.1's form, every deviation numbered and classified; `verification.md`;
  `issues.md`; `out/`, `scripts/` and `state/`; `KEPT_ON_MAC_STUDIO.txt`, listing every pickle and every file over
  2 MB with SHA-256 and size.
- **It stops at prompt §2.7,** and at any of §8's conditions, and reports to the laptop session. It recommends
  nothing.

### A.3 At the stop, before you relay

Read over `ssh macstudio-tunnel`, read-only, with scratch readers of your own:
1. **Scope:** `find var -newer <marker>` lists only the agent's paths; the worktree's `git status --short --ignored`
   is empty; §A.0's files and the scratch copy are unchanged.
2. **The replays:** three calls re-run at 07d's code yourself, one a carrier, compared with 07d's census record in
   `float.hex`.
3. **The count (B-C):** the counts by knot band re-read from the agent's per-leaf table; on two calls, the knots of
   one trusted leaf re-counted yourself with `production_edges`.
4. **The mechanism (B-M):** the sample re-drawn from its seed and the stratum counts checked; on three leaves, one a
   carrier's, the levels' true errors recomputed against the agent's reference, and one order or knot re-solve
   repeated yourself.
5. **The signals (B-S):** each signal's detections re-counted from the table's inputs; on the carriers, each signal's
   verdict checked yourself.
6. **The variants:** each diff against 07d's module touches only what it says; two calls re-run under two variants
   yourself; the qualification re-scored by your own reader, in exact `Fraction`s.
7. **(Rb):** the selection re-drawn from its seed; two readings re-scored.

### A.4 After the user's choice

Write prompt §1, §3 and §9 from the user's words, quoted. They cover:
- the trust test or declaration chosen, its constants with their basis and margin, and the value returned;
- any argument it adds to the integrator, its default, and what `QuadSourceIntegral` supplies (prompt §1's
  constraint); if it needs a provider change, the user rules on that scope at the stop, and §9 names every file
  outside `AdaptiveLevin/` and states what R34 then moves outside `QuadSourceIntegral`;
- the counts recorded, the tests and breakages;
- §9's additions to §6: X1's untouched counts, X8's replays, X9's rule, and the carriers' predictions.

Show the text to the user. On their word commit and push it, with Part A's records copied back as 07d's were: no
pickles and nothing over 2 MB, by a list made first and decided for what is worth keeping in git, each file
checked by SHA-256. That commit is Part B's dispatch SHA.

## A″. Part A″ — the hybrid scored, on the Mac Studio (prompt §9.2.4)

*Written 2026-12-01 by the orchestrator that took over at the handover.* At Part A's stop the user chose VKDV,
then, on the orchestrator's finding that $K$ is less accurate than $Q$ on few-knot leaves (prompt §9.2.3), asked
for a hybrid to be scored first, with every analytic component's knots (§9.2.2).

### A″.1 Before you dispatch

1. **The dispatch SHA:** the amendment commit carrying prompt §9.2, this section and Part A's records, pushed on the
   user's word.
2. **The user's word that the Mac Studio is free.**
3. **On the Mac Studio, read-only:** the main checkout clean; `runregistrykit list` with nothing `running` or
   stale; no `var/levin-phase-floor-08/measurement-add/`; Part A's records unchanged against
   `docs/levin-phase-floor/08/measurement/COPYBACK.txt`, `KEPT_ON_MAC_STUDIO.txt`, `KEPT_REPLAYS_ON_MAC_STUDIO/`
   and `DUPLICATES_IN_GIT.txt` (35,325 files between them); the scratch copy against its certification.
4. **The worktree:** `git fetch origin`; `git worktree add --detach ../SecondaryGWKit-lpf08-<short SHA> <SHA>`;
   Part A's worktree `SecondaryGWKit-lpf08-b97e619` removed on the user's word.
5. **The marker,** as §A.1 item 5.

### A″.2 Dispatch

One fresh Claude Code session on the Mac Studio, over the saved `MacStudio` connection, in the worktree, on Opus
(Part A's session is not reachable from this account). Its brief: prompt §9.2.4 is its whole scope, with §2's rules
and §A.2's, and:
- it writes only `var/levin-phase-floor-08/measurement-add/` and its own registered runs (`add-*`);
- Part A's records under `var/levin-phase-floor-08/measurement/` are read-only; its scripts are copied, not edited;
- the variants' diffs against VKDV's module touch only the value's knot threshold;
- projection first, reported before the runs; beyond 12 hours is a stop;
- it stops at §9.2.4 item 5, and at a reproduction that fails, and reports. It recommends nothing.

### A″.3 At the stop, before you relay

Read-only, with your own readers:
1. Scope, as §A.3 item 1.
2. **The reader:** on five analytic calls Part A read and five it did not, the knot list re-read yourself.
3. **Reproduction:** on three calls, VKD's and VKDV's records equal Part A's, by your own comparison.
4. **The variants:** each diff against VKDV's module touches only the threshold; one call re-run under VKDH20
   yourself.
5. **A1 and A2:** re-scored by your own reader (`k_vs_q_calls.py`'s method), in exact `Fraction`s where it decides.

Relay the tables as written, with your re-scoring beside them. The user chooses; §1, §3 and the predictions'
additions are then written as prompt §9.3 (the VKDV drafts are a start), shown to the user, and committed with
Part A″'s records as Part B's dispatch SHA.

*Done 2026-12-01.* All five checks passed (`docs/levin-phase-floor/08/measurement-add/orchestrator_check/`). The
user chose VKDH5; prompt §1, §3, §8 and §9.3 are written for it. One breach of Part A's records by the agent was found
and repaired on the user's word (prompt §9.3.1).

---

## B. Part B — the code, on the laptop

As 07d's note §B, with:
- **The baselines** at the dispatch SHA; nothing in `AdaptiveLevin/`, `ComputeTargets/` or `LiouvilleGreen/` changed
  since `2e6fee05`.
- **The commit's paths:** `AdaptiveLevin/levin_quadrature.py`; `AdaptiveLevin/tests/` as §3 and §9 name; the caller
  §9 names (`ComputeTargets/QuadSourceIntegral.py`, if the fix takes an argument from it); `docs/levin-phase-floor/08/code/`;
  the log `logs/08-trust-blind-spot-and-g3-fact-finding.md` and the board; `CLAUDE.md`, only for its `black`
  paragraph. **A path outside that list is a stop.**
- **The review's AST check** names as unchanged, unless §9 changes them: the Clenshaw–Curtis route
  (`_adaptive_levin_subregion_cc` and its helpers, `CC_GATE_PHASE_VARIATION`), `_roundoff_floor`, `_levin_G0_G1`,
  `_trust_noise_yardstick`, the chase stop and its constants, the location, the windows, $\Lambda_c$,
  `DEFAULT_LEVIN_MAX_DEPTH`, and `adaptive_levin_sincos`'s body except the argument §9 adds.
- **Replays at the code commit,** from copies of their captures: two carriers, each equal to the chosen variant's
  replay record and scored against its reference; one referenced call the fix acts in; one call it should not
  touch, bit-identical to 07d's census. **For VKDH5 these are prompt §9.3.5's six calls**, each equal to VKDH5's
  replay record in `docs/levin-phase-floor/08/measurement-add/out/replays/VKDH5/`, with `QuadSourceIntegral`'s list
  equal to the SHA-256 in `measurement-add/state/knots_lists_add.json`.

---

## C. Part C — R34 and the census, on the Mac Studio

### C.0 When it starts

As 07d's note §C.0, with: the user's word that the Mac Studio is free; no `var/levin-phase-floor-08/rehearsal` or
`census` yet, and no `var/datastores/levin-phase-floor-08-*`; R33's store and 07d's census checkpoint `529ed915…`
intact; the scratch copy certified. The laptop fetches, makes one worktree
`SecondaryGWKit-lpf08-<Part C dispatch short SHA>`, removes Part A″'s (`SecondaryGWKit-lpf08-6afe63f`) on the
user's word, and starts the Mac Studio orchestrator session
in it with this note's §C as its brief, and its review records directory `var/levin-phase-floor-08/review/` named.

### C.1 What the Mac Studio orchestrator is told

As 07d's note §C.1, with R33 as the parent rehearsal, R34 as the new one, R33's launch command line quoted, and:
- **Planned stops:** stop 1 after R34 and its comparison with R33; stop 2 after X0, with the predictions written;
  stop 3 after the census, before any verdict.
- **Before anything else is scored,** a call X1 says is untouched that differs from 07d's is a stop, and so is X8
  failing.
- **References:** X4 on every referenced set of prompt §2.1 with (Rb); X6 on 06b's $S_{10}$. **The calls that move
  past the sum of the two codes' abserrs** are referenced in the review by refs7's method, projected first, and
  scored for which code understates.
- **The sine-component leaves** (`[08-addendum-k-unmeasured-on-sine-component-leaves]`, assigned to Part C, prompt
  §9.3.6): after stop 3, Part A's B-M measurement ($K$ and $Q$ against v4, or the 48-point rule where v4 is
  undecided) on a stratified sample of the trusted Levin leaves of the census's three-Bessel calls whose knots are on
  the sine component, with the knots the census supplied; by knot band (1–4, 5–19) and $V/\pi$ band, at least 40
  scored a stratum or exhausted, the seed written first; projected first, beyond 12 hours a stop. Reported beside
  X1–X9, with $K$ against $Q$ and the returned value against $e' + |K-Q|$, as Part A″'s table A2 at leaf level.

### C.2 The review — on the Mac Studio

As 07d's note §C.2, with R34 against R33. X0–X9 re-scored from the two checkpoints by its own readers; X9's count
re-taken by its own reader; the moved-past-the-sum calls scored on their references.

### C.3 What it reports

Pass or stop on the first line. Then: R34 and S0′–S4; X0–X9 with their numbers; where the fix acted, by knot band;
convergence against 07d's; the moved-past-the-sum calls and who understates; cost.

### C.4 After the review — on the laptop

As 07d's note §C.4: the copy-back list first, decided for what is worth keeping in git, every file checked by
SHA-256; re-checks from the copies (X4 on one carrier and one (Rb) call, X6 on two calls, one untouched and one moved
rehearsal row in `float.hex`); the issues and the agents' `issues.md` put to the user; **one records commit**,
pushed on the user's word. **Kept until the user says otherwise:** R29–R34, the census run directories of 07a–08,
and A3 v2's scratch copy.

---

## D. Part D — the fact-finding, on the Mac Studio

### D.0 When it starts

After Part C's records commit is pushed, on the user's word that the Mac Studio is free. No
`var/levin-phase-floor-08/factfinding/` yet; Part C's census checkpoint intact. The laptop fetches, makes one
worktree at Part D's dispatch SHA (whose code is Part B's), removes Part C's, and writes the dispatch as an addendum
to this section with Part C's census run id and checkpoint.

### D.1 Dispatch

One measuring session on the Mac Studio, as §A.2, with prompt §10 its whole scope, writing only
`var/levin-phase-floor-08/factfinding/` and its own registered runs. The cap experiment's runs are projected first;
beyond 12 hours is a stop.

### D.2 At the end, before you relay

Read-only, with scratch readers of your own:
1. Scope, as §A.3 item 1.
2. **D-cap:** three calls re-run at cap 20 yourself, each equal to Part C's census; two at cap 28 re-run, equal to
   the agent's; the population counts re-read.
3. **D-atol:** the code reading checked against the module; the branch's reach re-counted on one rtol.
4. **D-conv:** the classes re-counted by your own reader; five calls classified by hand.
5. **D-rtol:** the row comparison re-computed in exact `Fraction`s on 20 rows; the referenced calls at both rtols
   re-scored.

### D.3 The G3 write-up — on the laptop

Copy Part D's records back as Part C's were. Then write the board's §2.4, **Gate G3: the questions, and the
evidence after 08**, as G2's §2.3 was: Q4 (iii) with L2, Q4 (iv), Q4 (v) and Q5, each with Part D's evidence and its
options, and the orchestrator's recommendation apart from the evidence. Commit it with Part D's records, pushed on
the user's word. **The user answers G3;** the issues at G3 close or narrow on the answers.

## 5. Stop and ask the user

- At Part A's planned stop, always; and at G3.
- Before any dispatch, for the word that the Mac Studio is free.
- At any stop condition of prompt §8 that an agent reports, with the agent's words.
- When a premise this note or the prompt states is found false at a dispatch.
- Before any write outside the paths named here, any deletion, and any push.
