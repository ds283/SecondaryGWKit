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
  failing, and X10 (prompt §9.4).
- **References:** X4 on every referenced set of prompt §2.1 with (Rb); X6 on 06b's $S_{10}$. **The calls that move
  past the sum of the two codes' abserrs** are referenced in the review by refs7's method, projected first, and
  scored for which code understates.
- **The Y calls' `f[1]` leaves** (`[08-addendum-k-unmeasured-on-sine-component-leaves]`, assigned to Part C, prompt
  §9.3.6): after stop 3, Part A's B-M measurement ($K$ and $Q$ against v4, or the 48-point rule where v4 is
  undecided) on a stratified sample of the trusted Levin leaves of the census's three-Bessel calls whose knots are on
  `f[1]` (the Y calls; the $\cos\theta$ component, prompt §9.5), with the knots the census supplied; by knot band (1–4, 5–19) and $V/\pi$ band, at least 40
  scored a stratum or exhausted, the seed written first; projected first, beyond 12 hours a stop. Reported beside
  X1–X9, with $K$ against $Q$ and the returned value against $e' + |K-Q|$, as Part A″'s table A2 at leaf level.

### C.2 The review — on the Mac Studio

As 07d's note §C.2, with R34 against R33. X0–X10 re-scored from the two checkpoints by its own readers; X9's count
re-taken by its own reader; the moved-past-the-sum calls scored on their references.

### C.3 What it reports

Pass or stop on the first line. Then: R34 and S0′–S4; X0–X10 with their numbers; where the fix acted, by knot band;
convergence against 07d's; the moved-past-the-sum calls and who understates; cost.

### C.4 After the review — on the laptop

As 07d's note §C.4: the copy-back list first, decided for what is worth keeping in git, every file checked by
SHA-256; re-checks from the copies (X4 on one carrier and one (Rb) call, X6 on two calls, one untouched and one moved
rehearsal row in `float.hex`); the issues and the agents' `issues.md` put to the user; **one records commit**,
pushed on the user's word. **Kept until the user says otherwise:** R29–R34, the census run directories of 07a–08,
and A3 v2's scratch copy.

### C.5 Addendum: Part C's dispatch

*Written 2026-12-02, at Part B's landing.*

**Part B** is the code commit **`51ed6f69`**, whose parent is **`d4056584`**. It was reviewed under §B's checks, all
passing (`docs/levin-phase-floor/08/code/orchestrator_check/`), and pushed on the user's word: *"Keep the negation,
add the check, and push it"*. Three orchestrator commits came between the prompt (`b97e6198`) and it, all pushed:
`bf5935aa` (Part A's stop and rulings, the handover), `6afe63f6` (§9.2, Part A's records, Part A″'s dispatch) and
`d4056584` (§9.3: VKDH5, §1 and §3, Part A″'s records).

**The tree.** Part C runs at **this addendum's commit**, in the worktree `SecondaryGWKit-lpf08-<this commit's short
SHA>`. Its code is `51ed6f69`'s.
- **S0′ holds by inspection:** `git diff --stat 2e6fee05 d4056584 -- . ':!docs' ':!prompts'` lists only `CLAUDE.md`,
  whose `black` paragraph gained 07d Part C's and 08 Part A's and Part A″'s record directories. R33 is the parent
  rehearsal. The agent still runs the check as prompt §5 writes it.
- `git diff --stat d4056584 51ed6f69 -- . ':!docs' ':!prompts'` touches only:
  - `AdaptiveLevin/levin_quadrature.py` (SHA-256 `b472367d…`): `_adaptive_levin` and `adaptive_levin_sincos`
    change, and `_LEVIN_KNOT_MIN_KNOTS` and `_LEVIN_KNOT_VALUE_MIN_KNOTS` are added;
  - `ComputeTargets/QuadSourceIntegral.py` (`9bf305e2…`): `_spline_knots`, `_phase_group_knots`,
    `_three_bessel_knots` and `KNOT_MERGE_SEPARATION` are added, and every `adaptive_levin_sincos` call passes
    `knots`;
  - `AdaptiveLevin/tests/` (`test_levin_knots.py` new, `test_levin_trust_yardstick.py`'s key set) and
    `ComputeTargets/tests/test_quadsource_knots.py`, new.

  Nothing under `ObjectFactories/`, `LiouvilleGreen/`, `CosmologyModels/` or `tools/` moved. **So outside
  `QuadSourceIntegral` R34 is predicted to equal R33**, as §9.3.4 says.

**What Part B's review found that Part C must carry:**
- **The review's numbers, re-run on the laptop:** the seven roots at the commit, 163, 784, 39, 156 (1 skipped), 280,
  127 and 64, all OK; the AST check (only the names above changed); breakages (i), (ii), (iii), (vi) and (vii) at 6
  and 1 re-applied, each caught; **prompt §9.3.5's six calls** replayed at the commit from hashed captures, each
  equal to VKDH5's record with the readers' list, R2-28 at 0.000132, `h-1e-8-0-33853` #4 at 0.00072 and
  `d:h-1e-7-2-1577|a18` at 0.0036 of their abserrs, all honest. The census scores X8 on every call Part A″
  replayed; these six do not stand in for it.
- **The harness records the counts** (X1, X8, X9). 07d's census worker records named result keys only. So the copy
  records `num_knot_checks`, `num_knot_values`, `num_knot_solves` and `knots_supplied` on every call, marked
  "prompt 08". At 07d's code (Z0's reproduction) the keys do not exist: they are recorded as absent there, not as 0,
  which would read as untouched. A call is untouched if `num_knot_checks` is 0.
- **X9 needs leaves.** For every returned trusted Levin leaf: its span, `value_kind`, declared resolution, and the
  number of the call's supplied knots strictly inside it. If the census records do not hold these, the harness
  records them, marked, and X0's projection includes the cost.
- **X10, every call's knot list** (prompt §9.4, on the user's word). The harness sees the list each
  `adaptive_levin_sincos` call is given and the call's integrand, reads the readers' list from that integrand
  (`production_edges`' interior edges for a group call; `knots_add.call_knots` from
  `docs/levin-phase-floor/08/measurement-add/scripts/knots_add.py`, every component, for a three-Bessel call), and
  compares them by hex, recording each call's list length and SHA-256. A difference is a stop before anything else is
  scored. The readers walk the integrand's closures, as they did in Part A″; they are not changed.
- **X8's records** are Part A″'s `var/levin-phase-floor-08/measurement-add/out/replays/VKDH5/`, 4,294 files on the
  Mac Studio, listed with SHA-256 in `docs/levin-phase-floor/08/measurement-add/KEPT_REPLAYS_ON_MAC_STUDIO/VKDH5.txt`.
  The counts map by prompt §1.4. Each call's list must also equal its SHA-256 in
  `docs/levin-phase-floor/08/measurement-add/state/knots_lists_add.json`.
- **A reversed span:** the code negates $K$ there, on the user's ruling (*"Keep the negation"*); no census call is
  predicted to have one (§9.4). One given knots is listed.
- **The cost.** Part A″ measured 2.24 times 07d's wall on its 795 group calls and 1.063 on its analytic calls, so the
  census could reach about 49 h if every call cost as those group calls did (prompt §9.3.3). **The census projects its
  wall from X0's K0 run at the new code, with the knot-list check on, before the full run.** Beyond 48 hours is a stop,
  reported with what would be cut.
- **The Y calls' `f[1]` leaves** (§C.1): after stop 3.
- **Not Part C's:** Part B's observations 2–6 (the private attributes, the test fixture's shape, the Clenshaw–Curtis
  intervals in test (a), the doubled crossovers, the absolute merge tolerance) and its one changed existing
  assertion. They are put to the user at the records commit (§C.4).

**§C.0, re-checked read-only on the Mac Studio, 10:10 UTC, 2026-12-02:**
- **The main checkout** is `handover-remedial` at `28ebaf07`, with `git status --short` empty. `git worktree list`
  shows it and Part A″'s worktree `SecondaryGWKit-lpf08-6afe63f` (at `6afe63f6`), which is removed at dispatch on the
  user's word.
- **The registry:** 129 runs, all finished; nothing `running` or stale.
- **The lock and Ray:** `rehearsal_lock status` reports the lock free; neither `~/.raypoolkit/rehearsal-lock` nor
  `~/ScienceData/.rehearsal-lock` exists; `ray-processes`, run alone, lists no Ray process of `/tmp/ray-sgk`.
- **Load and disk:** the load was 8.2 / 7.0 / 6.4, from desktop applications (OrbStack, `system_profiler`, Outlook,
  Excel), not from this project or another's runs. 87 GiB is free (91 % used).
- **The 08 paths:** `var/levin-phase-floor-08/` holds only `measurement/` and `measurement-add/`; there is no
  `rehearsal/` or `census/`, and no `var/datastores/levin-phase-floor-08-*`. `var/runs/` holds twelve 08 run
  directories, Part A's ten and Part A″'s two; their slugs do not collide with `r34-08`, `k0` or `census`.
- **The inputs, by SHA-256 against their recorded lists,** 4,458 files, all OK
  (`docs/levin-phase-floor/08/code/orchestrator_check/c0/`): R33's five store files, primary `e23f46b7…`, with no
  `-wal` or `-shm`; 07d's census run directory `levin-phase-floor-07d-census-20261125T131837`, 149 files with the
  checkpoint `529ed915…`, and 149 on disk; its K0 run directory's 5; the scratch copy's 5 against its certification;
  VKDH5's 4,294 replay records.
- **The venv** is Python 3.13.16, with `datastorekit` 0.5.0, `raypoolkit` 0.3.0, `runregistrykit` 0.2.0, `ray`
  2.59.0, `SQLAlchemy` 2.0.55, `numpy` 2.2.4, `scipy` 1.16.3 and `mpmath` 1.3.0.

**The dispatch** waits for the user's word that the Mac Studio is free (§0 item 6). Then the laptop:
1. fetches into the Mac Studio's main checkout, which moves no working tree;
2. repeats §C.0's checks, removes the worktree `SecondaryGWKit-lpf08-6afe63f`, and makes the one worktree at this
   commit, detached and with no venv;
3. starts the Mac Studio orchestrator session in that worktree, through the saved `MacStudio` connection, with this
   note's §C as its brief and its review records directory `var/levin-phase-floor-08/review/` named. The folder must
   be trusted in the app first.

*Done 2026-12-02 to 2026-12-08.* Part C was dispatched on the user's word (*"The Mac Studio is available for Part C"*);
Part A″'s worktree was removed on the user's word. The Mac Studio orchestrator passed every §C.2 check, and §C.4's
copy-back and re-checks agreed with the agents (`docs/levin-phase-floor/08/laptop_rechecks/`). The records commit
carries the board's Decisions row **08 Part C** and `VERIFICATION.md` §8. Part D is next.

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

### D.4 Addendum: Part D's dispatch

*Written 2026-12-08, after Part C's records commit `4b82821a` was pushed.* The user: *"Yes, archive the Part C session
and dispatch Part D"*.

**The tree.** Part D runs at **this addendum's commit**, in the worktree `SecondaryGWKit-lpf08-<this commit's short
SHA>`. Its code is Part B's, `51ed6f69`: nothing under `AdaptiveLevin/`, `ComputeTargets/`, `LiouvilleGreen/` or
`tools/` changed since. Part C's worktree `SecondaryGWKit-lpf08-2fe8c43` is removed at dispatch.

**The "before" is Part C's census:** `levin-phase-floor-08-census-20261202T184219`, 150 files, checkpoint
`8817b441023af67303b99e2bddd43ddd44a857dea3372df6f3bccfc5324d5d22` (3,775,913,334 bytes), its run files listed with
SHA-256 in `docs/levin-phase-floor/08/census/out/census_run_files.sha256`. Its harness is
`docs/levin-phase-floor/08/census/scripts/` (`worker.py`, `run_census.py`, `prov.py` and the scorers), copied, changed
where marked "prompt 08 Part D"; the cap is a harness variant, the module's `DEFAULT_LEVIN_MAX_DEPTH` left as it is
(prompt §0.4). It reads A3 v2's certified scratch copy read-only, as the census did.

**What Part C found that Part D carries:**
- **Unconverged calls at 08's code:** 1 at `1e-7` and 19 at `1e-8` (12 unconverged at 07d's code too; 7 newly
  unconverged, group calls at 1.00003–1.0047 of their request, listed in
  `docs/levin-phase-floor/08/census/out/stop3/newly_unconverged.md`). Rows' `total_converged` against 07d's: 3 gained, 6
  lost. D-conv classifies them all.
- **Nine re-solved leaves record no declared resolution** (NaN), floor-limited, in calls unconverged under both codes
  (`h-1e-*-0-14051` #6, `h-1e-8-0-14312` #5; `[08-knot-redeclared-leaves-outside-x9]`). D-conv says which class they
  fall in; it does not repair them.
- **References:** X4's sets as Part C scored them (`docs/levin-phase-floor/08/census/out/scores/`), and refs8's 55
  (`docs/levin-phase-floor/08/review/refs8/`), for D-rtol's referenced calls and D-conv's honesty per class. New
  references for D-cap use refs7's and refs8's method (split FCC at r1 and r2, QAWO where projected within 30
  minutes), the seed written first.
- **Cost:** Part C's census took 137,200 s with six workers. The D-cap population is unknown until counted; each cap's
  run is projected before it starts, and beyond 12 hours in all is a stop.

**The machine.** At 21:14Z on 2026-12-08 another project's job (Python 3.14, multiprocessing, one worker busy, running
for 37 hours) was on the Mac Studio, the load 4.9 on 10 cores. Part D uses at most six processes, and fewer if the
machine is busier when it projects; it projects with the load it sees, and says so.

**§D.0, checked read-only on the Mac Studio at 21:13Z, 2026-12-08:** the main checkout is `handover-remedial` at
`28ebaf07`, clean; worktrees: it and Part C's (clean with `--ignored`); the registry 136 runs, all finished; the lock
free; `var/levin-phase-floor-08/` holds `measurement/`, `measurement-add/`, `rehearsal/`, `census/` and `review/`, with
no `factfinding/`; the census checkpoint hashes to `8817b441…` and its run directory holds 150 files; the scratch
copy's five files equal their certification (`docs/levin-phase-floor/06e/review/checks/a3v2_copy_after.sha256`); 67 GiB
free.

**The dispatch** (§D.1): the laptop fetches into the Mac Studio's main checkout, removes Part C's worktree, makes the
one worktree at this commit, detached and with no venv, and starts one measuring session in it over the saved
`MacStudio` connection, on Opus, with prompt §10 its whole scope and this section. It writes only
`var/levin-phase-floor-08/factfinding/` and its own registered runs (slugs `d-*`), recommends nothing, and ends with
§10.6's report, stopping at any of prompt §8's Part D conditions.

*Done 2026-12-08.* Part D passed (§D.1); §D.2's checks agreed with it on every figure, the cap unit re-run at caps 20
and 28 by the laptop on the user's word (`docs/levin-phase-floor/08/factfinding_orchestrator_check/`); §D.3's copy-back
is in `docs/levin-phase-floor/08/laptop_rechecks/partD/`, and the G3 write-up is the board's §2.4. **G3 was answered on 2026-12-08** on the orchestrator's
recommendation (Decisions, **G3**). Prompt 08 is complete; remind the user to retire A3 v2's scratch copy (§0 item 7).

*Done 2026-12-09.* §0 item 7: the user asked for the scratch copy to be retired, and it was, on the Mac Studio, as
R9–R12's stores were (`docs/levin-phase-floor/08/KEPT_ON_MAC_STUDIO.md`, "After 08"; Decisions,
**A3 v2's scratch copy**).

## 5. Stop and ask the user

- At Part A's planned stop, always; and at G3.
- Before any dispatch, for the word that the Mac Studio is free.
- At any stop condition of prompt §8 that an agent reports, with the agent's words.
- When a premise this note or the prompt states is found false at a dispatch.
- Before any write outside the paths named here, any deletion, and any push.
