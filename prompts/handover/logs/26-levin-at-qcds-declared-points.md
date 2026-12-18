# Log 26 — Levin at QCD's declared points

**Prompt:** prompts/handover/26-levin-at-qcds-declared-points.md
**Commit:** none here; the records commit is the orchestrator's, on the laptop (prompt §7)
**Model:** Claude Opus 5.5 (`claude-opus-5-5`)
**Date:** 2026-12-18
**Result:** COMPLETE WITH DEVIATIONS. The run stopped at §7's scatter condition, and the user ruled to proceed
(deviation 5).

**Where:** the Mac Studio (mps026298.phys.susx.ac.uk, Mac13,1), main checkout, branch `handover-remedial` at the
dispatch SHA `fa91dc6a829be502b1676b916184cd8d75112450`, which was pulled fast-forward before the start. Python
3.13.16. Read-only and Ray-free throughout. Every script ran with `python -B` and `PYTHONDONTWRITEBYTECODE=1`.

**How it was run.** The user asked this session to "read and carry out" the prompt. So one session did the executing
agent's work itself, and afterwards ran the orchestrator note's review checks ([`review.md`](../../../docs/handover/qcd-levin/review.md)). No separate
executing subagent was dispatched (deviation 1).

## What shipped

Nothing in the tree. `git status --short` is empty before and after. Everything is under `var/handover-26/`, and in
the two registered run directories, copied to `var/handover-26/runs/`:
- **The record:** `verification.md` (to become `docs/handover/QCD-LEVIN-AT-POINTS.md`), this log, `issues.md`,
  `review.md`, `STOPPED.md` and `KEPT_ON_MAC_STUDIO.txt`.
- **`state/`:** `rules.md`, `rules_refs.md`, `rules_cut.md` (each with its `.sha256`), `sample.json`, the run specs,
  `refs_plan.json` and `refs_plan_cut.json`. `captures/` and `cache/` stay on the Mac Studio.
- **`scripts/`:** byte-identical to what ran (`scripts_sha256.txt`). Each superseded version a run used is in
  `scripts/superseded/`. The inline checks are in `scripts/inline/`, saved afterwards with the text that ran, and
  re-run to reproduce their outputs exactly.
- **`out/`:** Part 1's tables, the replay (`out/replay/`), the references (`out/refs/`, `out/refs_timing/`) and the
  scoring (`out/score/`). Each Part 1 output's header names the tree, the store and the readings by SHA-256. The
  replay and reference records carry the tree SHA in each record.
- **`gate/`:** the Gate's outputs, and the input hashes before and after.
- **`logs/`:** every command's output.

### The scripts

| Script | What it does |
|---|---|
| `rd26.py` | the readings loader, cached by the reading's SHA-256 in `state/cache/`, and the place helpers |
| `part1_26.py`, `part1b_26.py` | Part 1 (§2): flips, Q1's location, Q6, Q7, shares; and the requests (Q5's readings part) |
| `select26.py` | the sample, by `rules.md` §4 |
| `harness26.py` | the Ray-free stand-in route (below), adapted from `docs/levin-phase-floor/07d/refs7/scripts/harness.py` |
| `replay26.py` | the replay and capture of one or more rows |
| `launch26.py` | the registered, detached launcher and supervisor (≤ 6 processes) |
| `plan_refs26.py`, `cut_refs26.py` | the reference projection, and the cut to 6 h |
| `refs26.py` | one call: re-run bit for bit, reference (a), reference (b) |
| `score26.py`, `tables26.py` | `rules.md` §5's verdicts, the rows' true errors, and the record's tables |
| `part3_26.py`, `part3b_26.py` | cycles, knots, Q7 per cycle and Q5, from the replay |

## Deviations from the prompt

1. **One session did the executing and the review.** `IMPLEMENTATION CHOICE`. The prompt has an orchestrator dispatch
   an executing agent, and the user asked this session to carry the prompt out. The orchestrator note's §3 checks were
   run afterwards by the same session. So `review.md` is a self-review, not an independent one, and says so. The
   laptop orchestrator's records commit is the first independent reading.
2. **The sample's rule yields 3 rows, not 12, and a supplement was added.** The 3 rows are `STRUCTURALLY REQUIRED`;
   the supplement is an `IMPLEMENTATION CHOICE`.
   - Every failing group of the 65 rows has one class per $k$, $(k, 4.25\times10^7, \text{below}, G{+}T_q{+}T_r)$. So
     `rules.md` §4 gives 3 rows (one per $k$), and the 4 controls.
   - The rule was kept as written. To answer Q2 on more than 3 failing groups, `state/rules_refs.md` A2 (SHA-256
     `2a91f101…`, written before any reference of the run) added every failing call of the 65 rows as a separate
     "supplement".
   - The alternative was to rewrite the rule after seeing the classes. That was rejected, because the rule must
     precede the listing.
3. **32 calls got FCC readings only, not four.** `STRUCTURALLY REQUIRED`.
   - **The probes** (`out/refs_timing/`):
     - On a 20-cycle call (c003, 164 segments): QAWO 31.5 and 38.8 s, FCC 50.2 and 122.9 s, reference (a) 51 s.
     - On a $2\times10^8$-cycle call (c010, 1,061 segments): FCC at resolution 1 took 132 s on 2 workers, and QAWO at
       resolution 1 took 164 s on 4 workers.
   - **The resulting cost model:** QAWO costs $0.9$ cpu-s per segment plus $1.65\times10^{-5}$ cpu-s per cycle, so at
     $10^9$–$10^{10}$ cycles it is tens of cpu-hours per call. All four readings for the full plan would have cost
     4,816 cpu-h of QAWO.
   - `rules_refs.md` A3 takes QAWO only where it is projected at 3,600 cpu-s or less. Otherwise the reference is FCC at
     resolution 2, with the scatter of FCC at resolutions 1 and 2. 81 calls (≤ $1.1\times10^8$ cycles) have all four
     readings, and 32 ($2\times10^8$–$4.7\times10^{10}$) have FCC only.
4. **The reference run was cut to 6 hours.** `STRUCTURALLY REQUIRED` (prompt §3.2); the order of the cut is an
   `IMPLEMENTATION CHOICE`.
   - The plan for 177 calls projected 49.4 cpu-h and 8.31 h on 6 processes (`logs/plan_refs26.out`).
   - `state/rules_cut.md` (SHA-256 `58aaa408…`, written before the launch) keeps the rule's sample whole: 104 calls,
     4.30 h.
   - The supplement, being outside the rule's order, is cut first. Its rows are taken round-robin across $k$ while the
     projection × 1.2 stays ≤ 6 h. That keeps 5 of its 62 rows (9 calls) and cuts 57 rows (64 calls).
   - The run took 3.1 h against 4.95 h projected.
   - The alternative was to cut by plain row order. That would have kept only $k = 3.64\times10^6$, so it was rejected.
5. **§7's stop on scatter fired, and the user ruled to proceed.** A stop, then the user's decision.
   - `rules_refs.md` A5 reads "a reference's readings disagree beyond its own scatter in more than a quarter of the
     calls" as: the reference does not count (its scatter exceeds the declared error) in more than a quarter of the
     calls, counted separately by number of readings.
   - The count was 1 of 81 four-reading calls, and 18 of 32 FCC-only calls (56%). The run stopped, and `STOPPED.md`
     was written with the state and the facts.
   - **The user** (2026-12-18), asked whether the stop was genuine or a matter of counting, and whether it was
     expected from `levin-phase-floor`, answered *"Yes, proceed"* to: write the records and report the stop as a limit
     of the reference tool at these phases, with the dishonest calls reported as evidence for
     `[07b-large-raw-phase-calls-can-be-marginally-dishonest]`.
   - The user also said: *"I don't think we can commit 1260+ CPU hours to those references."* So no QAWO was taken
     for the 18.
6. **The replay is a successor of 07d's reference harness, not of 09's worker.** `IMPLEMENTATION CHOICE`.
   - `harness26.py` opens a real `datastorekit` `ShardedPool(read_only=True)`, every file `mode=ro`, on
     `StoreFixtures.standin_pool`'s in-process actors. `ray.put` and `ray.get` are replaced by cloudpickle copies.
   - `replay26.py` finds each row's six parents by the store's own lookups:
     - TkNumericIntegration by labels and tolerances;
     - TkWKBIntegration;
     - QuadSource;
     - GkSource `labels_only`;
     - GkSourcePolicyData.

     It checks that the existence query finds the stored row, then runs production's `compute()` with `main.py`'s own
     `build_QuadSourceIntegral_payload`, extracted by `ast` (`ComputeTargets/tests/test_main_plumbing`).
   - 09's worker reads A3 v2's census index, which does not cover prompt 24's QCD store. The bit-for-bit check is the
     guard that this route is production's call: 69 of 69 rows.
7. **Loading a capture needs a guard on `TkSourceSegment.__getattr__`.** `STRUCTURALLY REQUIRED`, with no production
   change.
   - Unpickling a captured call recursed in `TkSourceSegment.__getattr__` (`ComputeTargets/TkSourceFunctions.py:1065`),
     which reads `_parent` before cloudpickle has restored it.
   - `harness26.load_record` patches `__getattr__` only while `cloudpickle.load` runs. The patch raises
     `AttributeError` for `_parent` and for dunder names, and the original is restored and asserted before it returns.
   - Version 1 of the harness (`scripts/superseded/harness26.v1.py`, SHA-256 `ecc475bb…`) had no guard, and ctrl2's
     replay used it. The replay does not load captures, so ctrl2's results are unaffected.
   - Proposed as an issue (`issues.md` I4).
8. **The ZEND check is a relative tolerance.** `STRUCTURALLY REQUIRED`. The store's smallest source redshift is
   $249.99999999999994$, not 250. `main.py` takes `zend` = 250 from its argv. The check `z_min == ZEND` became
   $|z_{\min}/250 - 1| \le 10^{-12}$. The first ctrl2 attempt failed on it, and its log is kept as
   `out/replay/ctrl2.attempt1.log`.
9. **"Also given against reference (a)" uses (a)'s abserr as its scatter.** `IMPLEMENTATION CHOICE`. `rules.md` §5
   names no scatter for (a). The alternative, a scatter of zero, would score as between or dishonest any call (a) does
   not repeat to the last bit. In the event, (a) repeats production to about $10^{-44}$ on the FCC-only calls, so the
   verdict against (a) is honest or between by construction. It is reported, and the record says it is not
   independent.
10. **`refs26.py` has three versions; each run's is kept.** `IMPLEMENTATION CHOICE`.
    - v1 (`6d3800d2…`): the timing probes.
    - v2 (`56b4cd28…`): adds the re-run-and-compare of the captured call and the driver's counts. It was tested on c010
      (`logs/refs_c010_replaycheck.out`).
    - v3 (`2349f4a1…`, the one in `scripts/`): adds `ref_b` when only the FCC readings ran. It is the version the
      registered run used.
11. **The capture pickles stay on the Mac Studio, though each is under 2 MB.** `IMPLEMENTATION CHOICE`. They are 177
    files, 263 MB in all. Each one's SHA-256 is in its replay record (`capture_sha256`) and in
    `KEPT_ON_MAC_STUDIO.txt`.
12. **`part3_26.py`'s first run matched no sub-interval below $4.25\times10^7$.** `UNINTENDED DRIFT`, fixed.
    `rd26.places` returns the point's $z$, not its name. The first run compared it with the name, so its "converged
    groups in the same sub-intervals" section was empty. One line was changed to compare `rd26.point_name(z)`, and the
    script was re-run. The first output is kept as `logs/part3_26.attempt1.out`; every other section is the same in
    both runs.
13. **`score26.py` writes a call's places with the point's $z$, not its name** (for example `42533685.4…:below`).
    `UNINTENDED DRIFT`, kept. It is cosmetic, because `verification.md` names the points.
14. **The inline checks were saved as scripts after they ran.** `UNINTENDED DRIFT`, repaired. They were
    `scripts/inline/*.py`, outputs `logs/score26_extra.out`, `verify_claims.out` and `failing_all_qa.out`. Each was
    re-run from its saved file, and its output equals the log, compared with `diff`.

## Verification performed

### The Gate (`gate/gate.txt`, 2026-12-17T23:57Z)

- **Host and checkout.** Host mps026298 (Mac13,1); main checkout at `fa91dc6a8`; `git status --short` empty.
- **Registry.** `runregistrykit list`: 150 runs, all finished, none `running` or stale.
- **Lock and Ray.** The lock is free (`~/.raypoolkit/rehearsal-lock` does not exist), and there are no Ray processes.
  Load average 3.19 with 9 users.
- **Value-path commits since `3329c5da7`.** Exactly the five the prompt names: `42da6b311`, `abd32dbaa`, `37506f389`,
  `57b4756b6` and `ba909d0fd`. Their files are in `gate/value_neutral_commits.txt`. The replay's bit-for-bit result
  confirms them value-neutral for these rows.
- **Inputs.** All 13 input SHA-256 equal `KEPT_ON_MAC_STUDIO.txt` (`gate/inputs_check.txt`, all OK).
- **Fingerprint.** `runregistrykit store fingerprint var/datastores/handover-24-qcd-after.sqlite`, without `--write`,
  equals `docs/handover/certification/out/fingerprint_qcd-after.txt` (`cmp` equal).
- **Disk.** 131 G free.

### The rules, in order

| File | SHA-256 | Written (UTC) | Before |
|---|---|---|---|
| `state/rules.md` | `22376fb373269b7cbbc8d4da85c404319a1b671b9701a568b514653f7bc3f0a7` | 2026-12-18T00:01:03 | any listing |
| `state/rules_refs.md` | `2a91f101acf4bf82616acc8620d20547d8f05270de26e62558856cd65914d8f6` | 00:35:57 | any reference of the run |
| `state/rules_cut.md` | `58aaa4087c701a8493b38576426a3747334eb5f840fa2fd85639fc10bb7cd578` | 01:07:07 | the launch at 01:07:22 |

### Part 1 (`logs/part1_26.out`, `part1b_26.out`)

The flips are recomputed exactly as prompt 24 gave them: 65, 27, 11, 666 and 392, with 769 rows that gained
sub-intervals. All of Q1–Q7's readings parts are in `verification.md`.

### The replay

- **Trial on two control rows** (`logs/replay_ctrl2.out`): both reproduce bit for bit, with 14 and 16 groups. Compute
  took 318.7 s and 148.9 s.
- **The registered run.** `handover-26-replay-qcd-20261218T003013`, supervisor pid 7588, 6 worker processes:
  - 67 rows: the 65 True→False rows and controls 3 and 4;
  - checked once that it started, then not polled; `done` at 01:05:43Z after 36 min;
  - 67 of 67 rows reproduce, and every stored row equals its reading.

### The references

- **The registered run.** `handover-26-refs-qcd-20261218T010722`, supervisor pid 14291, 6 processes, 113 jobs:
  - checked once that it started (`running 0/113`, all 6 jobs started, no Ray process);
  - `done` at 04:13:11Z, 113 done and 0 failed, stderr empty.
- **The re-runs.** 113 of 113 captured calls re-ran bit for bit (value, abserr, converged).
- **The scoring** (`logs/score26.out`, `score26_extra.out`):
  - four-reading calls: 80 honest, 1 between;
  - FCC-only calls: 9 honest, 18 between, 5 dishonest against the declared error;
  - every call honest against its row's request;
  - all 12 rows within their request.

### After

- **Inputs.** `gate/inputs_sha256_after.txt` equals `inputs_sha256_before.txt` (`cmp`).
- **Writes.** `find var -newer var/handover-26/.marker`, excluding `var/handover-26/*` and `var/runs/handover-26-*`,
  lists only the two directories themselves. Outside `var/` it finds nothing (`.git` and `venv` excluded).
- **No bytecode.** No `__pycache__` is newer than the marker.
- **Ray.** `raypoolkit.rehearsal_lock ray-processes --ray-temp-dir /tmp/ray-sgk`: none. The lock was never taken.
- **Registry.** Both runs are `done`, and nothing is `running`. The final check is in `review.md`.

### Acceptance (prompt §6)

1. **The Gate held.** Yes, as above.
2. **`rules.md` predates every listing and reference.** Yes. It was written at 00:01:03, before Part 1's first output
   at 00:03, and its SHA-256 is above.
3. **Every replayed Q-a row reproduces bit for bit.** Yes: 69 of 69, counting ctrl2.
4. **Q1–Q8 answered, each traced to an output.** Yes (`verification.md`).
5. **The sample is the rule's, and every sampled call has both references or the reason one is missing.** Yes, for
   the rule's 104 calls: each has (a) and (b). (b) has four readings or, for 32 calls, FCC only (deviation 3). The
   supplement was cut (deviation 4).
6. **Prompt 24's stores and readings are byte-identical, and `find var -newer` lists only `var/handover-26/` and the
   run directories.** Yes. The prompt names "the registered run's directory"; there are two runs, so two directories.
7. **The registry lists the run `done`, and nothing `running`.** Yes, both runs.

### Commands

Every command's output is in `logs/`. The commands that produced them:
- **Part 1:**
  - `PYTHONPATH=.:var/handover-26/scripts ./venv/bin/python -B var/handover-26/scripts/part1_26.py`;
  - `select26.py`;
  - `part1b_26.py`.
- **Replay trial:** `replay26.py state/spec_ctrl2.json`.
- **Timing probes:** `refs26.py <capture> <out> --readings …`, recorded in each `logs/refs_timing_*.out`.
- **Registered runs:**
  - `launch26.py begin replay-qcd var/handover-26/state/jobs_replay.json "<purpose>"`;
  - `launch26.py begin refs-qcd var/handover-26/state/jobs_refs.json "<purpose>"`.

  The full purposes are in the two runs' `manifest.json`.
- **Planning and scoring:** `plan_refs26.py`, `cut_refs26.py`, `score26.py`, `tables26.py`, `part3_26.py` and
  `part3b_26.py`, each with `-B` from the main checkout. Its output is `logs/<name>.out`.

## Observations not acted on

The proposed issues are in `issues.md`. In short:
- **I1, the depth cap holds QCD group calls whose budget is met.** 96 Q-a group calls are unconverged only by an
  untrusted leaf at depth 20. `levin-phase-floor` G3 decided Q4 (iii) on 08's census, where the cap held 1 call.
- **I2, first production evidence for `[07b-large-raw-phase-calls-can-be-marginally-dishonest]`:** 5 calls at 1.4–7.9×
  their declared error, at $8\times10^9$–$1.3\times10^{11}$ rad. A note for that issue, not a new one.
- **I3, route B cannot settle declared errors above about $10^8$ cycles at an affordable cost.** FCC's scatter exceeds
  the declared error in 18 of 32 calls, and QAWO costs 2.6–260 cpu-h per call. Evidence for the reference-tools group.
- **I4, `TkSourceSegment.__getattr__` recurses when an instance is unpickled.**
- **The redshift grid's smallest source $z$ is $249.99999999999994$, not 250** (deviation 8). This is CLAUDE.md's
  redshift arithmetic. It is harmless here, and not proposed as an issue.

## State handed to the next prompt

- **26R, if the user wants one:** `verification.md` Q8 lists the options and what each was measured against.
- **For the orchestrator's records commit:**
  - `[24-qcds-re-match-edges-…]`: every sampled row's total is within its request, and no referenced failing group is
    dishonest beyond its row's request. This meets prompt §6's condition for closing it, with Q4's statement. The
    condition is measured on 12 of the 76 failing groups (deviation 4).
  - `[19-levins-work-…]`: Q7's numbers. Above/below per unit $\log(1+z)$ has a median of 0.594 and a maximum of 107,
    at $K$ for $k=3\times10^8$.
  - `[08-quadsource-knots-…]`: no note. Every failing group received knots, 244–1,060 each.
- **Files kept on the Mac Studio:** `KEPT_ON_MAC_STUDIO.txt`.
- **Formatting.** The scripts are records and were not run through `black`. If they are not `black`-clean, add
  `docs/handover/qcd-levin/scripts/` to `docs/UNFORMATTED_RECORDS.md`.
