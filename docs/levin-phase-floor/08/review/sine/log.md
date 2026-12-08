# levin-phase-floor 08 Part C: K and Q on the f[1] leaves of the three-Bessel Y calls (§9.3.6) — log of the agent

**Naming (noted once).** The population is the leaves of the Y calls, whose amplitudes are on **f[1]** (`f[0]` is
`lambda x: 0.0`). `adaptive_levin_sincos` integrates `f[0] sin θ + f[1] cos θ`, so f[1] multiplies cos θ; the prompt,
the dispatch, the census and the issue names call it the "sine component", a misnomer the orchestrator corrects at the
records commit (the user: "Fix the naming error at the records commit"). These records name it by index.

**Subject:** the dispatch `var/levin-phase-floor-08/review/dispatch_sine_agent.md`, steps 1–3 (the population, the
strata, the seed and the seeded orders, the projection), to its first planned stop. Mac Studio (`mps026298`),
2026-12-04, from 10:00Z (`state/started_utc.txt`). **Commit:** none; records committed by the orchestrator.
**Result (stop 1): at the planned stop after step 3. No leaf solved, nothing captured.** One process only (the coordinator's word).
**Result (stop 2, 2026-12-07T01:01Z): ready to launch, not launched; launched 09:29:49Z on the user's word** — see "After stop 1" below.
**Result (after the run, 2026-12-07T11:16Z): the run ended `done`, every check holds, 207 of 480 drawn leaves scored; tables in `out/tables/tables_sine.md`** — see "After the run" below.

- **Worktree** `SecondaryGWKit-lpf08-2fe8c43` at `2fe8c438`, code `51ed6f69` (`levin_quadrature.py` `b472367d…`,
  `QuadSourceIntegral.py` `9bf305e2…`), `status --short --ignored` empty before and at the stop; nothing written there.
- **The census** `levin-phase-floor-08-census-20261202T184219`, checkpoint `8817b441…` (checked by the population script
  before it read anything), region pickles read record by record, each record's SHA-256 checked against the checkpoint.

## What shipped (all under `var/levin-phase-floor-08/review/sine/`)

- `scripts/`: `rec_sine.sh` (command recorder; refuses an empty name or command, and an existing record),
  `prov_sine.py` (provenance, after Part A's `prov08.py`), `protected_sine.py` (hash and compare the protected inputs),
  `population_sine.py` (step 1), `select_sine.py` (step 2, after Part A's `select_sample_08.py`), `cost_sine.py` (step 3).
- `out/population/`: `population_leaves.npz` (45,599 leaves: 22,487 f[1], 23,112 f[0]), `population_calls.json` (every acted
  analytic call of class f[0] or f[1], with what a capture check needs), `population_summary.{json,md}`.
- `state/seeds_sine.json` (seed `203309421`, written 10:05:25Z, mode 0444, SHA-256 `5dcf86ab…`), before the draw;
  `state/sample_sine_order.json` (the whole seeded order of all six strata with each leaf's census record, written
  10:10:31Z, mode 0444, SHA-256 `395cb4c4…`), before any solve.
- `out/projection_sine.{md,json}`; `out/protected_before.txt`, `out/protected_at_stop1.txt`; `out/cmd/00`–`10`,
  `out/commands.log`.

## Step 1 — the population (`out/population/population_summary.md`)

**The component carrying each call's knots** is read from the census's X10 record of the call
(`knots_08.x10.components`: Part A″'s `knots_add.call_knots_add`, run by the census worker on the call's own integrand,
per component f[i] its knots strictly inside the span). Over all 214,832 analytic calls (both rtols):

| rtol | label | f[1] only | f[0] only | both | none |
|---|---|---|---|---|---|
| 1e-7 | J | 0 | 21,964 | 0 | 31,744 |
| 1e-7 | Y | 21,964 | 0 | 0 | 31,744 |
| 1e-8 | J | 0 | 21,964 | 0 | 31,744 |
| 1e-8 | Y | 21,964 | 0 | 0 | 31,744 |

Acted calls: Y 9,566 / 9,568 all f[1]; J 9,663 / 9,667 all f[0]. **The census's J/Y split equals the component reading on
every call.** No call has knots on two components; none is unread.

**The population** (f[1] calls; returned, type Levin, trusted, `knots_inside_08` ≥ 1): **22,487 leaves** — 1–4 knots 16,579,
5–19 knots 5,908, none at 20 or more — exactly the census's "analytic Y" counts. V of every leaf found (route_07a,
`returned` flag); every leaf passes X9's identities (m = knots inside, declared = D + |K − Q| by hex, kind and value).
3,269 re-solved f[1] leaves were returned floor-limited (`trusted` None) and are outside it, as the census listed.

| knots | rtol | 10–20 | 20–60 | 60–10³ | ≥ 10³ (counted, not sampled) | all |
|---|---|---|---|---|---|---|
| 1–4 | 1e-7 | 500 | 208 | 3,291 | 3,623 | 7,622 |
| 1–4 | 1e-8 | 500 | 218 | 3,727 | 4,512 | 8,957 |
| 5–19 | 1e-7 | 655 | 979 | 1,091 | 214 | 2,939 |
| 5–19 | 1e-8 | 655 | 982 | 1,095 | 237 | 2,969 |

No leaf below V/π 10. **Counted, not sampled (V/π ≥ 10³): 8,586** (8,135 + 451). Beside it, the f[0] (cosine) leaves:
1–4 16,904 (10–20 1,096; 20–60 459; 60–10³ 7,093; ≥ 10³ 8,256), 5–19 6,208 (1,306; 2,130; 2,312; 460).

## Step 2 — strata, seed, orders

Six strata, knot band (1–4, 5–19) × V/π band (10–20, 20–60, 60–10³), both rtols and the four Y labels pooled. Populations:
1–4: 1,000 / 426 / 7,018; 5–19: 1,310 / 1,961 / 2,186. Order of stratum s: `default_rng([203309421, s]).permutation(n)`
over the stratum's rows in the npz's order; the whole order saved. The first 48 of each stratum: 287 distinct calls in 284
units, both rtols about evenly, all four Y labels; value kind "quarters" on every 1–4 leaf, "knots" on every 5–19 leaf.

## Step 3 — the projection (`out/projection_sine.md`)

| stratum | population | main step s/leaf (Part A f[0] proxy, mean) | ref48 on every leaf s, 48 draws | 48 draws, s |
|---|---|---|---|---|
| 1–4 \| 10–20 | 1,000 | 3.1 | 2,346 | 2,496 |
| 1–4 \| 20–60 | 426 | 3.6 | 2,359 | 2,532 |
| 1–4 \| 60–10³ | 7,018 | 1.3 | 3,027 | 3,090 |
| 5–19 \| 10–20 | 1,310 | 4.5 | 4,737 | 4,954 |
| 5–19 \| 20–60 | 1,961 | 4.5 | 4,465 | 4,679 |
| 5–19 \| 60–10³ | 2,186 | 2.3 | 5,653 | 5,764 |

Captures: at most 16 jobs × 95 s = 1,520 s. **Central (48 draws a stratum, 288 leaves): 6.95 h in one process, 1.16 h in
six.** Under the other reading of "scored" (settled and the verdict decided; Part A's decided shares 3.5 % and 7.6 % in the
60–10³ analytic strata): 1,152 and 524 draws there, **41.5 h in one process, 6.9 h in six**.

## Predictions and verdicts

The dispatch states none for steps 1–3. Its stops: projection beyond 12 h — not met at six processes in either reading;
met at **one process** in the "decided" reading (41.5 h). No capture, no re-formed K or Q yet. No Ray.

## Deviations from the prompt and the brief

1. **The component is read from the census's X10 record** (the same reader, `knots_add.call_knots_add`, on the census's
   own integrand), not on a captured integrand, since no capture is made before the stop. Step 4 re-reads it on every
   captured call and compares. IMPLEMENTATION CHOICE.
2. **V matched as Part A did** (the solve with the leaf's span whose flags carry `returned`), not as the census's X9 (first
   solve with the span); none missing. IMPLEMENTATION CHOICE.
3. **Strata pool both rtols and the four Y labels** (Part A's deviation 13); a leaf of the same call at the two rtols can be
   two population rows. IMPLEMENTATION CHOICE.
4. **The whole order of each stratum is saved**, not the first 400 (so a stratum can be exhausted). IMPLEMENTATION CHOICE.
5. **The seed was drawn by `secrets.randbelow(10**9)`** in the command that wrote it. IMPLEMENTATION CHOICE.
6. **Steps 1–3 ran in the session through `rec_sine.sh`, unregistered** (85 s, 4 min 48 s, 7 s): each under ten minutes.
   `select_sine.py` was slow because it decompressed the npz's arrays once per leaf; the tool moved the command to the
   background at 120 s and it ran to completion in the one process, untouched. IMPLEMENTATION CHOICE.
7. **`out/cmd/01` ran `git status` without `--no-optional-locks`**, which can refresh a worktree's index stat cache (inside
   `.git`, not the tree). Every later git read used `--no-optional-locks`. UNINTENDED DRIFT.
8. **The projection's per-leaf main step** is Part A's `wall_s − orders_wall_s` on its f[0] analytic leaves of the same band
   (an over-estimate: it holds the knot groups, the mid split and CC₉₃/₁₈₅); ref48 is costed on every drawn leaf at 2,048
   panels a piece, at Part A's analytic ref48 evaluation rate; captures at 16 × Part A's largest job. IMPLEMENTATION CHOICE.
9. **`out/cmd/11` wrote `KEPT_ON_MAC_STUDIO.txt` and `COPY_BACK.txt` with a `stat -f %z` the PATH's `stat` (GNU) does not
   take**; both were rewritten by `out/cmd/11b` in Python. Only my own two lists were touched. UNINTENDED DRIFT.

## Verification performed

- Protected inputs (the census run directory, `census/`, `measurement/`, `measurement-add/`, the dispatch): 62,047 files
  hashed at 10:01Z and at the stop, **EQUAL** (`out/cmd/02`, `08`, `09`); the census checkpoint `8817b441…` as the census's
  `out/census_run_files.sha256`.
- Worktree at `2fe8c438`, 0 lines of `status --short --ignored`; no `__pycache__` in the tree or here; main checkout at
  `28ebaf07`, clean. No Ray process (`out/cmd/10`).
- Registry: 133 runs finished at the start; at the stop 134, one alive, `levin-phase-floor-08-refs8-capture-20261204T100715`,
  not mine. I registered nothing.

## Observations not acted on

1. **The prompt's "sine component" multiplies cos θ.** `adaptive_levin_sincos` integrates `f[0] sin θ + f[1] cos θ`
   (its docstring; `_Basis_SinCos.eval_basis` returns `[sin, cos]`), and `QuadSourceIntegral`'s own comment calls the J
   calls "the sin component" and the Y calls "the cos component". Prompt §1.2, §9.2.2, the dispatch and the census
   (`score_08.ckind_08`) call the f[1] component (Y calls, `f[0] = lambda x: 0.0`) the "sine component". The population is
   unambiguous by index (f[1], the component Part A's reader missed) and is taken so here.
2. The 10–20 counts are equal at both rtols (500/500, 655/655), as are the f[0] counts (548/548, 653/653).

## After stop 1 (2026-12-07, on the user's answers relayed by the coordinator)

The answers: "scored" = settled **and** decided, with Part A's batch top-up; six processes; v4 and ref48 split at the
census-supplied knots (STRUCTURALLY REQUIRED); Part A's ref48 rule; no issue for the naming (issue 1 dropped). The
coordinator's later word (refs8 finished 13:42Z on 2026-12-04): write the rule and columns, plan, re-project at six
processes, and launch if within 12 hours.

- **Fixed before the run, read-only (0444):** `state/rule_ref48_and_topup_sine.md` (`29ae2979…`) and
  `state/columns_tables_sine.md` (`a341c558…`), 00:51:16Z (`out/cmd/13`).
- **Harness:** 08's census harness copied byte for byte into `scripts/harness/` (296 files, equal to the source list,
  `out/cmd/12`), `prov.py`'s depth assertion changed (marked "sine"); Part A's scripts used copied byte for byte into
  `scripts/from_partA/` (55 files). New: `plan_units_sine.py`, `capture_sine.py` (Part A's `capture_worker_08.py`,
  changed where marked "sine"), `check_sine.py`, `leaf_sine.py` (Part A's `Ctx08`/`levels` verbatim), `topup_sine.py`,
  `run_sine.py` / `launch_sine.py` (Part A's, CWD and driver marked "sine"), `plan_run_sine.py`, `cost_decided_sine.py`,
  `smoke_units_sine.py`.
- **Units:** positions 0–399 of every stratum (all the top-up can reach): 2,353 calls in 2,064 units, 16 capture specs
  (rtol × k-key); `state/batch_1.json` 288 leaves (`7e8fdf9d…`) (`out/cmd/14`).
- **Smoke (not scored), on a leaf beyond every drawable position** (`5-19|20-60#0500`, `h-1e-7-3-14488` #16, 6 knots):
  capture matched (49 s, cache build included); its replay equal to the census in all nine fields, its list SHA-256, its
  per-component reading (f[1] only, 14 knots); the leaf reproduces V_P, Q, δ1, δ2, r, V and K, Q, |K − Q|, D, the value
  and the declaration by hex; ref48 read for (k) (K vs Q undecided on v4): Q closer, the returned K "farther", bounded
  against e′₀₈ (0.0106) and against D + |K − Q| (0.698); 85.5 s, of which ref48 82 s (6,283 evaluations/s, 2.4× slower
  than Part A's analytic rate) (`out/cmd/15`–`18b`, `state/smoke/`).
- **Projection under "settled and decided", six processes** (`out/projection_decided_sine.md`, `out/cmd/19`): ref48 on
  every drawn leaf at 2,048 panels, at the smoke's slower rate. **Expected (Part A's decided shares: batch 1 in the four
  10–60 strata, batches 1–2 in the two 60–10³ strata; 480 leaves): 3.79 h** (22.7 h in one process). **The worst the
  rule allows (every stratum to position 399, 2,400 leaves): 18.79 h.** The plan's backstop stops the run at 12 h of
  projected finish (divisor 6), which acts as a wall-clock cap.
- **Plan** `state/plan_sine-run.json` (`2eb5fc27…`): 42 commands in 7 stages, each `stop_on_fail` (`out/cmd/21`).
- **Pre-launch** (`out/cmd/22`–`23b`): scratch copy equal to its certification (5 OK); protected inputs re-hashed with the
  scratch copy, its certification and `leafcc_07d.py` added (62,054 files; every line of stop 1's listing present);
  worktree clean at `2fe8c438`; registry 135 runs, all finished; no Ray process; scripts' SHA-256 at
  `state/scripts_sha256_at_launch.txt` (367 files).
- **Not launched.** At 00:58–01:01Z another project's job started on this machine: `scripts/adiabatic_subtraction.py`
  in `/Users/ds283/Documents/Code/KYLoopTransport` (pid 17387, Python 3.14, ten multiprocessing workers at 65–85 % CPU
  each), load average 13.5 on 10 cores (`out/cmd/24`). The coordinator's word assumed the machine free for six
  processes; I stop and ask rather than add six processes to it. Launch command, on the word:
  `/Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python -B scripts/launch_sine.py sine-run state/plan_sine-run.json state/purpose_sine-run.txt state/scope_sine-run.txt`
  (from this records directory's paths, cwd the worktree).

- **Launched on the user's word** ("Launch now", beside the KYLoopTransport job; the 12 h backstop applies), relayed by
  the coordinator, who is putting deviations 10 and 11 to the user: every leaf record carries all three declaration
  verdicts (against e′₀₈, e′₀₈ + |K − Q|, D + |K − Q|) with their ratios, so the tables can be read under any of them; the
  top-up's "scored" (and ref48's reason (a)) used e′₀₈ as fixed in the rule. `out/cmd/28`: run
  `levin-phase-floor-08-sine-run-20261207T092949` at 09:29:49Z; sh pid 68796, driver (Python) pid 68800; first heartbeat
  09:29:50Z "capture-cap_1e-7_2_302 started". `out/cmd/29`, one check 5 s later: `running` 0/42, six capture jobs
  started, stderr and stdout empty; load average 14.6 (the other job's ten workers and mine).

### Deviations after stop 1 (numbered on)

10. **"Scored" is decided on the declaration verdict against e′₀₈** (08's `budget_err`, which at 08's code already holds
    D + |K − Q|), not on the literal e′ + |K − Q| (which would count |K − Q| twice); the literal form and D + |K − Q| are
    reported beside it. K against Q is tabulated on every settled leaf. IMPLEMENTATION CHOICE.
11. **The ref48 rule's (k)**: Part A's (a) screen carried over to the K-against-Q verdict. IMPLEMENTATION CHOICE.
12. **v4 and ref48 split at the census-supplied knots** (the captured `kw["knots"]`, the census's list) in place of Part
    A's `call_knots`. STRUCTURALLY REQUIRED (the user).
13. **ref48 is read inside the leaf's own record** (one pass), not in a second pass as Part A did; the rule is the same.
    IMPLEMENTATION CHOICE.
14. **Captures for positions 0–399 taken up front** (every position the top-up can reach), and all checked before batch
    1. IMPLEMENTATION CHOICE.
15. **D is formed from the region's census `abserr`** (`_check_leaf`'s `residual` is `region.abserr`), not the own solve's
    (whose dict has none); the first smoke attempt failed on that (`out/cmd/18`) and its one leaf record was deleted
    before re-running (`out/cmd/18b`); the command record is kept. UNINTENDED DRIFT.
16. **A smoke run on one leaf beyond the drawable positions**, before the launch, in the session. IMPLEMENTATION CHOICE.
17. **`protected_sine.py` gained three inputs** (the scratch copy, its certification, `leafcc_07d.py`); the smoke capture
    read the scratch copy before it was hashed here; it equals its certification (`out/cmd/20`). UNINTENDED DRIFT.
18. **`out/cmd/23` failed** (process substitution under `sh`); re-run under `bash` as `23b`. UNINTENDED DRIFT.
19. **Projection:** ref48 costed on every drawn leaf at the smoke leaf's measured rate where slower than Part A's; the
    capture cost at 95 s + 1 s a unit per job; the checks at twice the census's solve wall. IMPLEMENTATION CHOICE.

## State handed on (stop 1)

Nothing running of mine; nothing registered; no lock; no Ray. Next, on the word: step 4 (captures at 08's code, then the
leaves in the seeded order), with the table's columns and the ref48 rule written to `state/` first.

## After the run (2026-12-07, on the coordinator's relay that the run had exited)

The coordinator asked for the following, and that I recommend nothing:

- every capture's check and every leaf's K/Q re-formation checked, each holding or a stop;
- scoring;
- the table as A2 at leaf level, with the columns fixed in `state/` before the run.

Because the user has not ruled on deviations 10 and 11, two things are tabulated side by side and not chosen between:

- the value returned against its declaration, under all three declarations: e′₀₈, the literal e′₀₈ + |K − Q|, and
  D + |K − Q|;
- K against Q, with and without the noise-floor screen.

- **The run:** `levin-phase-floor-08-sine-run-20261207T092949`, `done` 42/42, every command exit 0, stderr and stdout
  empty, 09:29:49Z–11:16:04Z (1 h 46 min, beside the KYLoopTransport job; projected 3.79 h on a free machine). Its pids
  answer no more (`out/cmd/30`, one check). Stages ended:
  - captures 09:36:28Z (longest job 153 s);
  - checks 09:41:11Z (282 s);
  - batch 1 10:43:11Z (3,720 s);
  - top-up 2 10:43:13Z: 192 leaves, the two 60–10³ strata;
  - batch 2 11:15:58Z (1,964 s);
  - top-up 3 11:16:00Z: nothing drawn. 1-4|60-1e3 had 6 scored of 144 (4.2 %) and 5-19|60-1e3 14 of 144 (9.7 %),
    both below 10 %;
  - batch 3: six empty jobs.
- **The checks (each a stop in `tables_sine.py` before it writes; all hold)** (`out/cmd/33c`, T4):
  - **Captures.** 2,064 units done, every call matched; 2,353 calls captured and matched; 2,353 check rows, one for
    every captured call. In every row, all of these are equal: the blob SHA; the replay against the census in all nine
    fields (value, abserr, converged, num_regions, max_depth, the three knot counts, knots_supplied); the knots SHA; the
    per-component reading (f[1] only).
  - **Leaves.** All 480 drawn leaves: no error; reproduction (V_P, Q, δ1, δ2, r, V), the K/Q re-formation (m, K, Q) and
    the census checks (|K − Q|, D, value, declared) all equal by hex. 480 / 0 in every field.
  - **noise48_min re-formed:** equal on the 471 leaves that record it. The 9 leaves whose v4 did not settle do not
    record it; for them it is formed here by the same expression.
  - **Every verdict re-formed** in exact Fractions from the records' hex values equals the one the leaf worker
    recorded: 0 differ.
- **Scored (the rule: settled, and decided against e′₀₈):** 207 of 480. All 480 settled. Final reference by rule: v4 26,
  ref48 442, ref48 inside `one_leaf` 9, v4 where ref48 moved at 2,048 3.
- **Tables:** `out/tables/tables_sine.md` (`18de186c…`) and `.json` (`310486741927…`), written by `out/cmd/33c`.
  - T0: the accounting.
  - T1: K against Q, settled, then scored; per stratum, by knot count, and pooled; without and with the screen.
  - T2: as fixed, on the scored leaves, with the other two forms beside.
  - T2-all: each form on every settled leaf.
  - T3: the f[0]/f[1] population and Part A″'s leaves regrouped.
  - T4: the checks and the walls.
- **Protected inputs after:** 62,054 files, EQUAL to `out/protected_before_run.txt`, both after the run (`out/cmd/31`,
  `32`) and after the tables, which read Part A″'s `a2_leaves.json` (`out/cmd/34`, `35`).
- **Scripts:** against `state/scripts_sha256_at_launch.txt` the only difference is the new `tables_sine.py`
  (`out/scripts_sha256_final.txt`, 368 files; `out/cmd/36`). No `__pycache__`.

### Deviations after the run (numbered on)

20. **Tables added beyond the fixed columns, on the coordinator's instruction:**
    - T1's screened columns, for K against Q and for the value returned against the other;
    - T2-all (each declaration form on every settled leaf, not only on the leaves scored against e′₀₈);
    - T0's rule split into its four final-reference kinds.

    The fixed columns are all present. IMPLEMENTATION CHOICE.
21. **"With the noise-floor screen" for K against Q.** Deviation 11's screen (Part A's) is applied to the verdict on the
    final reference: a leaf is "at the noise floor" iff 2 noise48_min ≥ ||te_K| − |te_Q|| + 2 eps_final; otherwise its
    verdict is the 2-eps verdict.
    - For the 9 leaves whose v4 did not settle, noise48_min is formed from their v3 σ̂ by the run's expression.
    - The declaration's "at the noise floor" count (T0, T2-all) is noise48_min ≥ |decl − |te_v|| + eps_final, per form.

    IMPLEMENTATION CHOICE.
22. **`out/cmd/33` failed before writing** (it read `units_sine.json`'s units as a list; they are a dict by uid). Fixed
    and re-run as `33b`. UNINTENDED DRIFT.
23. **`33b`'s T0 counted every undecided leaf twice** in its "undecided" column; every other table and check was
    correct. The outputs are kept under `out/tables/superseded_33b/` with a README giving their SHA-256. Fixed and re-run
    as `33c`; the diff is T0's undecided column alone. UNINTENDED DRIFT.
24. **T3 regroups every Part A stratum**, the 20–59 and 60+ knot bands included, not only 1–4 and 5–19. IMPLEMENTATION
    CHOICE.

### Observations not acted on (after the run)

- **The 60–10³ strata are mostly undecided because the reference is too coarse to judge the declaration.** Against e′₀₈:
  - 1-4|60-1e3: 138 of 144 undecided, 137 of them with eps/decl > 10³;
  - 5-19|60-1e3: 130 of 144, all with eps/decl > 10³;
  - median eps/e′₀₈ over those undecided: 6.6 × 10¹¹ and 9.2 × 10¹⁰.

  1-4|20-60's 5 undecided are at eps/decl ≈ 4 × 10¹⁰. Part A's f[0] analytic strata at 60–10³ were the same
  (5 and 11 of 144 bounded; T3).
- **Against e′₀₈ and e′₀₈ + |K − Q|: 207 bounded, 0 understates** on every settled leaf where decided. The largest decided
  |te|/decl is 0.224 against e′₀₈ (5-19|60-1e3#0029, 6 knots).
- **Against D + |K − Q|: 186 bounded, 12 understate, 282 undecided** on the settled leaves. The largest decided |te|/decl
  is 9.16 (1-4|60-1e3#0143, 3 knots). On the scored leaves the counts are 186 / 12 / 9.
- **K against Q (settled):** 64 K closer, 101 Q closer, 315 undecided. The screen moves one leaf to "at the noise floor"
  (1-4|60-1e3, 2–4 knots); no decided verdict changes.

## State handed on (after the run)

Nothing of mine is running. The run is ended (`done`). No lock was taken; no Ray. Nothing written in the worktree;
nothing committed.
