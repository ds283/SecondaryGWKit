# Log 28a — Where the $T$ hand-over belongs

**Prompt:** prompts/handover/28a-where-the-t-hand-over-belongs.md
**Commit:** *"Record handover prompt 28a, where the T hand-over belongs"*, the laptop session's records commit, after the user's
decision (README §7 D10).
**Model:** Claude Opus 5.5, and Claude Opus 5.6 from the references' preparation on
**Date:** 2026-12-20 to 2026-12-22
**Result:** COMPLETE WITH DEVIATIONS. All three runs are `done`. Four expectations of `terms.md` did not
hold, and are reported.

Paths are relative to `var/handover-28a/` on the Mac Studio. The laptop places the record at
`docs/handover/T-HAND-OVER-PLACE.md` and `scripts/`, `out/` and `issues.md` under
`docs/handover/t-hand-over-place/`.

## What shipped

No production file and no test module changed. The tree stayed clean at
`28a39abce36da236171babc9b5a4fe79e88ff878` throughout.
- **The record:** `T-HAND-OVER-PLACE.md`. Its tables are copied from `out/` by script, and its prose counts
  are asserted against the summaries (`scratch/record/build.py`).
- **`scripts/`:** 19 files, all `black`-clean. `out/script_hashes.md` gives each SHA-256 and what recorded it.
  - Part A: `d28a_common.py`, `d28a_prod.py`, `d28a_prod_driver.py`, `d28a_prod_launch.py`.
  - Part B: `d28a_cells.py`, `d28a_fixture_cell.py`, `d28a_checks.py`, `d28a_fixture_driver.py`,
    `d28a_fixture_launch.py`.
  - References: `d28a_refs_depths.py`, `build_d28a.py`, `refs_d28a_time.py`, `refs_d28a_driver.py`,
    `refs_d28a_launch.py`, `refs_d28a_score.py`.
  - Tables: `d28a_tables_a.py`, `d28a_tables_b.py`, `d28a_tables_c.py`, `d28a_assemble.py`.
- **`out/`:** the three runs' checkpoints, manifests, status, logs and `RUN_ID` (`run-prod/`,
  `run-fixture/`, `run-refs/`); `state/` and `gate/`; the tables and their JSON summaries; `refs.md` and
  `refs_scores.json`. Every copy was checked equal to its source by SHA-256.
- **`issues.md`:** seven issues, and the proposed narrowings of `[05-…]`, `[06-…]`, I1 and I3.

| run | what | units | elapsed |
|---|---|---|---|
| `handover-28a-place-prod-20261220T234518` | Part A | 100/100 `ok` | 1 h 56 m |
| `handover-28a-place-fixture-20261221T113157` | Part B | 2472/2472 `ok` | 10 h 55 m |
| `handover-28a-refs-20261221T230621` | 16 references | 64/64 readings | 2 h 22 m |

## The stand-ins

Each is in the harness's own process.
1. **The exit-time object** (§0.2 item 1): `d28a_common.ExitTimes`, with prompt 28's `ExitAtStop`.
2. **`TOP_EFOLDS`** (item 2): `d28a_common.top_efolds`, whole numbers only.
3. **The fixed-depth point** (item 3): `d28a_prod.py`.
4. **Part B's `Exit` swap for $T$** (item 4): `d28a_cells.Swap28a`.
5. **$G$'s exit object answers `z_exit_subh_e0`**: approved by the user 2026-12-21. Deviation 1.
6. **The bypass of `exact_Tk_inputs`**: approved by the user 2026-12-21. Deviation 2.

Two more patches change how production's code is driven, not what it computes. They are prompt 28's:
- **`FakeRay`**, a pass-through for `ray.wait` and `ray.get` in `TkNumericIntegration`, `QuadSource` and
  `TkWKBIntegration`, so that production's own `store()` runs on a payload already computed. No Ray is started.
- **The tight-$K$ re-solve**: `exact_phase.K_TOL` patched to $10^{-13}$ for an uncached `build_exact_phase`. It
  supplies $K$'s own error only. No point is read from it.

## Deviations from the prompt

### 1. $G$'s exit object answers depth 0 — STRUCTURALLY REQUIRED
The prompt gave the extra depths to $T$'s exit-time object. `TOP_EFOLDS` is one constant, so at top 0 $G$'s solve reads
`z_exit_subh_e0` too, and the fixture's object for $G$ does not store it: every top-0 cell raised `AttributeError`. It was
given the same closed-form answer as $T$'s. The user: "Yes, launch Part B as built and record the failing sector".

### 2. The E bypass — STRUCTURALLY REQUIRED
§2.3 asks for E at every $(b, N)$. At five of them the fixture's exact case cannot be built, because
`exact_Tk_inputs` evaluates a Bessel modulus that is refused above the turning point. Its output is not used by the exact case. It
is replaced by sentinels that record and refuse any read. The user: "Run all 18 with the E bypass and every check. That's
(B')." No sentinel was read in any cell.

### 3. `d28a_fixture_cell.py` wraps `d28a_cells.py` — IMPLEMENTATION CHOICE
The failing-sector record and the bypass are in a new script rather than an edit, because Part A was running and each of its
records hashes `d28a_cells.py`.

### 4. Extrema above $z_{e2}$ come from a scan — STRUCTURALLY REQUIRED
The prompt asks for them "found as prompt 28 found them". Production's search raises from $z_{e0}$ at every $k$. The harness scans the
sign of $dT/dz$ on the dense solution instead. The user asked for the failure to be treated as a reading.

### 5. $\omega_{\rm eff}^2 < 0$ is recorded, not a stop — STRUCTURALLY REQUIRED
§6 stops on a refusal other than a `KummerSolveError`. `compute()` would refuse these points, and the harness does not call it
(prompt 28's deviation 9). The user: "Treat (i) and (ii) as readings for now."

### 6. §2.5's checks ran at every $(b, N)$ — IMPLEMENTATION CHOICE
Completeness and disjointness at all 18, where §2.3 names four. They were run again at all 18 with the bypass, not only at the five
that had failed.

### 7. Density was read at every point — IMPLEMENTATION CHOICE
Q5 asks for three points per model. One of the three was not known before the run.

### 8. The references used 2 workers, not 6 — IMPLEMENTATION CHOICE
To stay within two processes. Two readings off the ladder were identical to 30 digits with 1 and 2 workers. The run took 2 h 22 m, against
a projection of 2.4 h and `terms.md`'s estimate of about 1 h.

### 9. The captured calls were checked against the full cells — IMPLEMENTATION CHOICE
`build_d28a.verify`, bit for bit, at all 16. Prompt 28 argued this and did not test it.

### 10. The check runner recorded `exit 0` for every check — UNINTENDED DRIFT
`scratch/run_checks.sh` read `$?` after a command substitution had reset it, so the first pass's `summary.txt` says `exit 0` even for the
five checks that failed. The failures were read from the checks' own JSON, so no decision used it. The second runner is correct. The first
file is kept as it was.

### 11. Two statements in the working record were wrong — UNINTENDED DRIFT
- It said that production's search "succeeds on every k tested" from $z_{e1}$. That held for the four off-list $k$. On the 50 it misses at six
  QCD $k$. Corrected in the record and in `issues.md`.
- A comparison of two geometry tables was mis-stated, and corrected before the first report of it.

**The substitutes (1) and (3)** for the geometry control were worked out when E could not be built. They are kept as cross-checks beside the
real control, and nothing is judged by them. Both agree with it: $N_{E'} + 9/8$ is between $-5.5\times10^{-13}$ and $-4.6\times10^{-14}$ at $b = 0$, and $N_E$
spreads over $N$ by $5.6\times10^{-13}$ and $2.0\times10^{-14}$.

## Verification performed

**Run, with the output saved:**
- **The Gate** (`gate/gate.txt`): clean tree at the dispatch SHA; nothing running or stale; prompt 28's 16 scripts match their hashes.
- **§2.5's first pass** (`state/check_*_top0.json`): 13 of 18 $(b, N)$ held. **Five failed**, all with `x too small`: $b = 0$ at $N = 0.5$ and 0.75;
  $b = 0.2$ at $N = 0.5$, 0.75 and 1.0. I stopped and asked.
- **§2.5's second pass** (`state/check_*_bypass.json`): 18 of 18 hold at top 0. Both controls are bit-identical to prompt 28 at tops 2 and 0.
- **Part B's checkpoint**: 2,472 `ok`, one hash set, every cell file equal to its recorded SHA-256, and 568 of 568 shared units equal to prompt 28.
- **The references**: 16 of 16 honest. The scorer reproduces prompt 28's `refs.md` exactly when given its points.
- **The search's mechanism**: reproduced to the final `current_z` at one $k$; and at $z_{e1}$ all six misses, and only those, have a first
  step over 0.9 of $z$ or $\omega_{\rm eff}^2 < 0$.
- **The record**: every number in scientific notation is in a generated table or in this log, and 19 counts are asserted.

**Reasoned, not run:** what each option would move in production, and what raising the top would move for $G$ in a real store. Both are read from
the code at the dispatch SHA.

**Not run:** the unit-test suites. No file they cover changed.

### §5's acceptance

| # | item | met? |
|---|---|---|
| 1 | Part A `done`, every $(\text{model}, k)$ `ok` | yes, 100/100 |
| 2 | today's stop bit for bit; §1.4's control | yes, 100/100 and 900/900 |
| 3 | Q1 at both raised tops; Q3–Q5 at every point with the reference's error | yes. On QCD the admixture has no usable figure at most $k$ |
| 4 | §0.2's stand-ins are the only ones, and listed | **not as written**: two more, each approved by the user, and listed |
| 5 | both runs `done`; `terms.md` older than every manifest | yes |
| 6 | completeness at §2.3's four points; checks saved | yes, at all 18 |
| 7 | the controls at $N = 2.25$ and 3.5 | yes, bit for bit |
| 8 | every expectation held, or reported | yes: four not held, one not established on QCD (record §8) |
| 9 | 16 references taken and scored | yes, 16 honest |
| 10 | the record opens with Q1–Q9; the method stands alone; options without a recommendation | yes, for the reader to judge |

Items 11 and the board are the laptop's.

## Observations not acted on

Each is in `issues.md`.
- Production's stop search misses or raises when $\omega_{\rm eff}$ is small at its start, and can do so silently.
- That search's error message raises a `TypeError` when its first step leaves the window.
- $T$ and $G$ share one `TOP_EFOLDS`, and top 0 asks for an attribute production does not store.
- The consumer's $\omega$ is worst at its first node, and limits the shallow end in $dT/dz$.
- `Tphase` passes prompt 25's level on `q-smooth` at $N = 0.75$ to 1.25 ($b = 0$) and 0.5 to 1.25 ($b = 0.2$).
- On QCD the numerical side has a floor beside the discontinuity that no hand-over moves.
- `G_SEED_EFOLDS_SUBH`'s comment no longer describes the fixture.

## The review and the laptop session's corrections

The Mac Studio session's review ([`review.md`](../../../docs/handover/t-hand-over-place/review.md)) passed eight of nine checks and
stopped on check 8, the record's wording. No figure in a table was wrong. The laptop session copied `var/handover-28a/` back (1,178 of
1,178 files match `MANIFEST.sha256`), re-ran the cell `b = 0.2`, $N = 1$, R, `together` 980 on the Mac Studio (399 of 421 leaves equal bit
for bit; the other 22 are wall times, the pid and load averages), and made these corrections before the commit, on the review's findings:
- Q6, §8 and issue I4 said `Tphase` passes its level at $N \le 1.25$ at both $b$. At $b = 0$, $N = 0.5$ it does not (table B.4);
- Q8, §5 and §7.1 gave Q8-b's flat stretch on QCD as ending at `N=1.5`. It ends at `max#1`, as §1's table shows;
- §4 now defines $S_N$ and prompt 18's bar;
- Q4 and issue I3 said the consumer's $\omega$ is worst at the switch node. On QCD that holds at 987 of 1,200 points;
- §7 notes that the decision was taken.

`scripts/` and `out/` are byte-identical to the Mac Studio's. The working files `offladder/`, `offlist/` and `scratch/`, which this log
names, stay under `var/handover-28a/` on both hosts and are not in the record.

## State handed to the next prompt

- **For 29:** the record's §4 is the method. `d28a_prod.py` reads $T$ only. $G$ at a raised top was solved on the fixture, not on production's models.
- **For 30:** the user's decision is README §7 D10. Any fixed depth above $z_{e2}$ needs the top raised for both sectors.
- **To regenerate the tables**, from the checkout's root:
  ```bash
  W=var/handover-28a; R=var/runs
  ./venv/bin/python -B $W/scripts/d28a_tables_a.py $R/handover-28a-place-prod-20261220T234518 $W/out
  ./venv/bin/python -B $W/scripts/d28a_tables_b.py $R/handover-28a-place-fixture-20261221T113157 docs/handover/t-stop-depth/out $W/state $W/out
  ./venv/bin/python -B $W/scripts/d28a_tables_c.py $W/out
  ```
  Part A's needs the run directory's `cells/`, which `out/` does not hold.

---

# The working record

What follows was written as the prompt proceeded, and is kept as it was. Where it differs from the sections above, they are right.

## The user's decisions during the prompt

### Question 2 (relayed by the coordinator, answered 2026-12-20)

The question covered two findings from Part A's tests: (i) production's stop search
(`numeric_with_phase_cut` → `find_phase_extremum`) raises when begun at a raised top; (ii)
ω_eff² < 0 at the fixed depths N ≤ 0.75, where production's `TkWKBIntegration.compute()` would
refuse the point.

The user's words, quoted:

> "Treat (i) and (ii) as readings for now. For (ii), having `omega^2` negative probably means that
> the phase representation we derive from the Kummer equation may no longer be smooth and
> featureless, and probably this will rule it out."

and

> "why does the extremum search fail if started above `ze2`? Surely it should just proceed until it
> finds an extremum, one of the ones that is known to exist below `ze2` if needed."

Both (i) and (ii) are recorded as readings: the points are measured, `compute_would_refuse` is
recorded at each, and production's search from each raised top is recorded as it ran
(`production_walk_from_top`).

### Question 1 (relayed by the coordinator, answered 2026-12-21)

The question: at top 0, G's exact-phase solve in Part B asks G's exit object for
`z_exit_subh_e0`, which the stand-in does not store; `d28a_cells.GK_ANSWERS = True` gives it the
same closed-form answer as T's. Was that within stand-in 1, or a fifth stand-in?

The user's words, quoted:

> "Yes, launch Part B as built and record the failing sector"

**The deviation** (classified STRUCTURALLY REQUIRED): G's exit object answers `z_exit_subh_e0` at
top 0. **Its basis**, as the laptop orchestrator gave it to the user when they decided (recorded
here as given; it changes nothing in the method):
- The "missing depth 0" was a naming gap. Both exit objects store horizon crossing as `z_exit`,
  and `exact_phase.py:562` builds the name `z_exit_subh_e{TOP_EFOLDS}`, so at top 0 it asks for
  `z_exit_subh_e0`. `GK_ANSWERS` is that alias for G's exit object, which is the same class as
  T's (`gk_exact_phase_standin.py:40` takes `ts.Exit`).
- G's top changes no recorded number. Above the junction, K is integrated upward as an
  initial-value problem with a fresh stepper per stop, so values below the old top are unchanged.
  Each top has its own cache key. Part B reads G only at or below `G_SEED_EFOLDS_SUBH = 3.5`. The
  off-ladder top-0 cell at N = 2.25 equals the top-2 cell in every value, which agrees with this.
- For prompts 29 and 30 (Q9): T and G sharing one `TOP_EFOLDS` has no recorded basis. The design
  gives one domain, [0.1, z_e2], for both without saying why. Decoupling them would be a production
  change, a remedy question for prompt 30 (`issues.md`).
- `G_SEED_EFOLDS_SUBH`'s comment ("so that both factors of the fixture hand over at one depth") no
  longer describes Part B: there T moves from 0.5 to 3.5 while G stays at 3.5, deliberately, so
  that D's change with N is T's alone (`issues.md`).

**"Record the failing sector"**, as the coordinator relayed it: for every cell or point that
refuses at a raised top, record which sector's exact-phase solve raised (Tk or Gk), with the
exception's type and message; where §2.2's fallback to top 1 is taken, say whether T's solve or
G's caused it.

**How it was done** (IMPLEMENTATION CHOICE). A new cell script, `scripts/d28a_fixture_cell.py`,
imports `d28a_cells.py` unchanged and wraps `exact_phase.build_exact_phase` (through which
`cached_exact_phase` makes every solve, T's and G's) with a recorder that passes arguments and
results through unchanged and re-raises any exception unchanged. Each cell records
`exact_phase_solves` (sector, top, k, `ok` with K's steps, or the exception's type, message,
`reason` and notes), `failing_sector` and `failing_sectors`. The §2.5 checks (`d28a_checks.py`)
run through the same set-up, and the top decision per (b, N) (`state/top_b<B>_N<N>.json`) names
the sectors that caused any fallback to top 1. `d28a_cells.py` itself was not edited: Part A was
running, and each Part A cell's provenance hashes `d28a_cells.py` (which Part A never imports), so
an edit would have put a second hash for it into Part A's later records. Part A solves only the
sector `Tk` (`cached_exact_phase(model, kxs, "Tk", …)` and the K-tight `build_exact_phase(…,
"Tk", …)`), so a refusal recorded there is T's by construction.

Tested on the new script, off the ladder at `together` 300, R (`offladder/sector/`): b = 0,
N = 2.25 at top 2 and top 0 (both equal prompt 28's off-ladder record in `total`, `total_abserr`,
`numeric_quad`, `WKB_Levin`); b = 0, N = 0.5, top 0 and b = 0.2, N = 0.5, top 0 (both equal the
earlier top-0 tests of `d28a_cells.py`). Each recorded three solves, Tk (q), Tk (r), Gk, all `ok`.
The recorder's attribution of a raising solve was tested on a stand-in solve that raises
`KummerSolveError` for `Gk` only (`scratch/test_recorder.py`): `failing_sector = Gk`, the exception
re-raised unchanged. The script was then black-formatted (AST-equivalent); the §2.5 checks ran on
the formatted script.

## Why the stop search fails when begun above z_e2 (confirmed)

**The mechanism.** `find_phase_extremum` (`LiouvilleGreen/integration_tools.py`) steps down in z by
`2π/(PHASE_STEPS_PER_CYCLE · sqrt(ω²))` (16 steps a cycle) where ω_eff² > 0, and by the fallback
`DEFAULT_RELATIVE_STEP · z` = 1e-3·z where ω_eff² ≤ 0. Begun at z_e0 (x_T ≈ 0.58), ω_eff² is
negative (in radiation ω_eff² ∝ 1 − 2/x_T², negative for x_T < √2), so it takes the 1e-3·z
fallback steps. It keeps stepping until it reaches the zero of ω_eff² at x_T ≈ √2. The first
sample there has ω_eff² small and positive (1.6e-26 against ≈ −3e-24 just above), so the phase
step is huge (−3.1e12 in z), and it jumps past `stop_z` (z_e6) to negative z. The loop ends without
reaching the extrema below. No sign change of dT/dz occurs between x_T ≈ 0.58 and 1.415, which
agrees with the scan finding no extremum above z_e2. So the search does not "proceed until it
finds" one: its step is sized by the local ω, which is meaningless near ω²'s zero.

**The run's message, LambdaCDM k = 2e6 (off the 50)**, from the test record
`offlist/cells/LambdaCDM__2e6.json`, `production_walk_from_top["0"]`:

> RuntimeError: Did not find zero of derivative in the search window (start_z=9.2698e+11,
> stop_z=2.2978e+09), current_z=-2.7354e+12, start Gprime=7.0222e-14, last derivative=9.1553e-13,
> current derivative=9.1553e-13

The other off-list k print the same pattern: QCD 2e5 current_z = −2.2637e+11, QCD 3e7
−4.9557e+13, QCD 2.5e8 −5.9049e+14. Begun at z_e1 (x_T ≈ 1.57, ω_eff² already well positive) the
search succeeds on every k tested.

**The check run** (one k off the 50; only writes under `var/handover-28a/`):

```
cd var/handover-28a
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 ../../venv/bin/python -B scratch/search_mechanism.py
```

`scratch/search_mechanism.py` repeats `find_phase_extremum`'s step rule on the same ω_eff²
(`Tk_omegaEff_sq`), begun at z_e0 and stopped at z_e6, on LambdaCDM k = 2e6. With no sign change,
the z-sequence depends only on the step rule, not on the solution. Output
(`scratch/search_mechanism.out`):

```
start_z = z_e0 = 9.2698e+11, stop_z = z_e6 = 2.2978e+09
  step 0 from z=9.2698e+11: omega^2=-1.94e-24, step=-9.27e+08
  sample 100 at z=8.38724e+11 (x_T=0.6381): omega^2=-2.264e-24, step=-8.387e+08
  ...
  sample 800 at z=4.16352e+11 (x_T=1.2854): omega^2=-2.006e-24, step=-4.164e+08
  sample 896 at z=3.78223e+11 (x_T=1.4150): omega^2=1.591e-26, step=-3.114e+12
samples taken: 896; final current_z = -2.7354e+12
```

The final `current_z` equals the run's −2.7354e+12. **Confirmed.**

Recorded for prompt 30 in `issues.md` ([28a-production-stop-search-cannot-begin-from-a-raised-top]).

## Part B's §2.5 checks (2026-12-21 00:13–01:15, on the Mac Studio, while Part A ran)

Run by `scratch/run_checks.sh` (at most two processes; logs `state/check_logs/`), through
`scripts/d28a_checks.py` and `scripts/d28a_fixture_cell.py`. The runner's `summary.txt` says
`exit 0` for every check: its `$(date)` resets `$?` before the echo reads it, so that line carries
no exit code (a fault of the runner, recorded; the results are read from each check's own JSON and
log).

- **The control** (§2.4 item 3): at both b, E′ and R at `together` 980 and 1e8, N = 2.25 and 3.5,
  equal prompt 28's checkpoint bit for bit in `total`, `total_abserr`, `numeric_quad`, `WKB_Levin`
  and the Levin regions, **at top 2 and at top 0** (32 cells; `state/check_control_b0.json`,
  `check_control_b0.2.json`).
- **13 of the 18 (b, N) hold every check at top 0**, with no exact-phase solve raising (no
  fallback, no failing sector): b = 0 at N = 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 3.5; b = 0.2 at
  N = 1.25, 1.5, 1.75, 2.0, 2.25, 3.5. All 16 rungs reachable at each; the stationary-point scan
  finds no sign change at any.
- **5 (b, N) fail**: b = 0 at N = 0.5 and 0.75; b = 0.2 at N = 0.5, 0.75 and 1.0. At each,
  construction, the stationary scan, completeness and determinism raise the same error, before any
  exact phase is solved (no failing sector: it is not a Kummer solve):
  `ValueError: x=<x_T> too small (minimum value=<x_min>)`, from `LiouvilleGreen/bessel_phase.py`
  (`_resolve`), reached through `Case(exact=True)` → `test_quadsource_integral.exact_Tk_inputs` →
  `Fixture.exact_functions` → `Fixture.M_exact(z_init)` → the Bessel modulus. x_min is
  `bessel_tail.construction_min_x(nu)` = √(ν² − ¼), the turning point of ω_eff ("below which the
  solution is exponential rather than oscillatory"): 1.4142 at b = 0 (ν = 3/2), 1.6248 at b = 0.2
  (ν = 1.7). The x_T: 0.9519, 1.2223 (b = 0); 0.9327, 1.1976, 1.5377 (b = 0.2). Transparency (R
  with and without the group wrapper) holds at all five. E′ and R themselves ran at b = 0,
  N = 0.5 off the ladder (`ExactTk`, used by E′ and the hybrids, has no such limit); it is the
  exact reference E (`Case(exact=True)`) that cannot be built there.
- This is a §6 stop ("completeness fails"; "a cell raises for a reason other than its budget or
  reachability"). Part B is not launched; the question goes to the user.

## The substitute geometry control: checked and costed (2026-12-21, at the user's request)

The user, relayed: "Ask the agent to check and cost the substitute geometry control." Nothing was
launched. Work: tables from records that exist (`scratch/geometry_table.txt`, from the
determinism checks' E, E′, R at `together` 980; prompt 28's checkpoint), and one off-ladder test
(`scratch/e_bypass.py`, `offladder/e_bypass/`, six E cells at `together` 300, at most two at once).

- The reference `predicted` at a rung does not depend on N (prompt 28's checkpoint: identical at
  every N, both b). Every cell already records `N_plus_K` = N − K, its distance from that
  reference, so (1) and (2) cost no cell.
- b = 0 at 980, at the 13 holding depths: N_E′ + 9/8 between −5.5e-13 and −4.6e-14; N_E + 9/8
  between −4.7e-13 and +9.8e-14; N_E′ − N_E between −1.6e-13 and +3.5e-14; D between −4.7e-8
  (N = 1.0) and 3.5e-3 (N = 3.5). Spread of N_E over N: 5.6e-13.
- b = 0.2 at 980: N + K = −2.147e-3 for E and E′ at every depth (the Domènech target's O(1/x);
  `O_1_over_x_at_b0` 1.39e-3, scale 1.22e-3); N_E′ − N_E within ±8.2e-15; D between 3.8e-9
  (N = 1.25) and 2.2e-6 (N = 3.5); spread of N_E over N 1.4e-14.
- **E can be built below the turning point when the unused exact inputs are not formed.** In the
  exact case the only refusal is `exact_Tk_inputs` (the Bessel modulus at z_init); its output is
  passed by `evaluate_QuadSource_integral` only to the exact `Tk_builder`, which ignores it. Test:
  `exact_Tk_inputs` replaced in-process by sentinels that raise on any read. At N = 2.25 (b = 0 and
  0.2), E with sentinels equals E normal in every recorded value; the only differing field is
  `phase_objects.T{q,r}.rows_class` (the class name of the unused object); no sentinel was read.
  At N = 0.5 E then builds and runs: b = 0 N + 9/8 = 5.6e-15 (E′ there 3.3e-15); b = 0.2
  N + K = −0.0200909 (the target's error at x = 476, equal to E's at N = 2.25 to 1.3e-14).
  Recorded as a fact for the user's choice; not adopted.

## The user's choice (B′) and the fifth stand-in (2026-12-21)

The user's words, relayed: "Run all 18 with the E bypass and every check. That's (B')."
Part A ended before this: `handover-28a-place-prod-20261220T234518`, 100/100, exit 0, stderr
empty, at 01:41.

**The fifth in-process stand-in, approved by the user on 2026-12-21** (classified STRUCTURALLY
REQUIRED for E to exist at the five (b, N) below the fixture's turning point): while a Part B cell
or check runs, `test_quadsource_integral.exact_Tk_inputs` is replaced by a function returning two
sentinels that record and refuse any read (`d28a_fixture_cell.E_BYPASS`, `bypass_inputs`). Basis:
- `exact_Tk_inputs`' output goes only to the exact case's `Tk_builder`
  (`lambda model, k, Tn, Tw: exact_functions[float(k)]`, `test_quadsource_integral.py:413`), which
  ignores it; `evaluate_QuadSource_integral` passes it only to that builder;
- the sentinel test at N = 2.25, at both b (`offladder/e_bypass/`): E with sentinels equals E with
  the real inputs in every recorded value; the only differing field is
  `phase_objects.T{q,r}.rows_class`; no sentinel was read.

It is active at all 18 (b, N) (the user's "Run all 18 with the E bypass"). Every cell records
`e_bypass_active` and `e_bypass_sentinel_reads`.

**Scripts changed** (after Part A ended): `d28a_fixture_cell.py` (the bypass and its record),
`d28a_checks.py` (writes its files with the suffix `_bypass` beside the first run's, which are
kept), `d28a_fixture_driver.py` (reads the `_bypass` files), and `d28a_fixture_launch.py` (new;
preconditions on the `_bypass` files). Their SHA-256 at the checks and the launch:
`state/scripts_at_bypass_checks.sha256`. Re-tested off the ladder at `together` 300 through the
driver (`offladder/driver_test/`, top 0): E at b = 0, N = 0.5 (equal to the earlier bypass test);
E at b = 0.2, N = 0.5; E at b = 0, N = 2.25 (equal to E with the real inputs); R at b = 0,
N = 2.25 (equal to prompt 28's off-ladder record); E′ at b = 0.2, N = 1.0. All `ok`, bypass active,
no sentinel read, no failing sector.

**The §2.5 checks with the stand-in active** were re-run at all 18 (b, N) and both controls,
not only at the five, so that every check is made with the cell script as launched.

### The §2.5 checks with the fifth stand-in: results (2026-12-21, 10:20:59–11:30:29)

Runner `scratch/run_checks_bypass.sh` (two at a time; exit codes in
`state/check_logs_bypass/summary.txt`, every one 0). Tabulated by `scratch/bypass_summary.py`, output
`state/check_logs_bypass/bypass_summary.txt` (closes "ALL HOLD"). Every record carries
`e_bypass_active: true`, `e_bypass_sentinel_reads: []`, no failing sector, and script hashes equal to
`state/scripts_at_bypass_checks.sha256` (0 mismatches across every `check_*_bypass.json`).

- **All 18 (b, N) hold at top 0**: construction, stationary, completeness, determinism, transparency.
  No top-1 fallback was needed anywhere.
- **At the five** (b = 0, N = 0.5, 0.75; b = 0.2, N = 0.5, 0.75, 1.0), where the first run failed:
  construction holds with 136 cells, 4 of them E, 396 exact-phase solves, no problems. E's
  `rows_class` is `Sentinel`, which `R25.construction_problems` accepts. Completeness holds in both
  directions, (i) and (ii): total, total_abserr, numeric_quad and WKB_Levin are all equal, and (i)
  delegates nothing. Determinism and transparency hold.
- **Geometry control N_E′ − N_E** at `together` 980, from the determinism records (err = |K|·abserr/predicted,
  summed), is within its error at all 18:
  b = 0: −1.74e-13 (N = 0.5, err 1.6e-11), +1.14e-13 (0.75, 1.1e-11), −2.7e-14 (1.0) … −1.44e-13 (3.5);
  max |·| 1.74e-13. b = 0.2: within ±8.9e-15 at every N (N = 0.5: −6.0e-15, 0.75: +8.4e-15,
  1.0: +8.9e-15). At the 13 earlier depths E, E′ and R in the `_bypass` determinism records are
  bit-identical (total, total_abserr, groups) to the first run's. The geometry values differ from
  `scratch/geometry_table.txt` in the third digit at some N (e.g. +3.508e-14 there, +3.531e-14 here at b = 0,
  N = 1.25) only because that table formed K·(total/predicted − 1) and this one K·total/predicted − K:
  the two differ by about 1 ulp of |K| (≈ 2e-16), not because of a change in any value.
- D = N_R − N_E′ at the five (980): b = 0, N = 0.5: +2.19e-8; N = 0.75: +9.97e-9;
  b = 0.2, N = 0.5: −6.25e-10; 0.75: −5.78e-10; 1.0: +8.08e-10.
- Cross-checks, not the control: (1) b = 0, N_E′ + 9/8 between −5.5e-13 and −4.6e-14 at all nine N.
  (3) Spread of N_E over N: 5.63e-13 at b = 0 and 2.0e-14 at b = 0.2 (all nine N).
- Controls, b = 0 and 0.2, with the bypass: Ep and R at `together` 980 and 1e8, N = 2.25 and 3.5,
  are bit-identical to prompt 28's checkpoint at top 2 and at top 0 (`top2_all_bit_identical`,
  `top0_all_bit_identical`).

### Launch of place-fixture (2026-12-21 11:31:57)

- `--plan-only` (`gate/plan_only_place_fixture.txt`): 2472 units, 2472 cells to run, 0 not reachable,
  1236 per b. All at top 0.
- Projection: about 79,600 s of cell time, so about 11.1 h at two cells at once. The high case is
  about 33 h. The budget is one hour per cell.
- `runregistrykit list` before the launch: 153 runs, all finished, none running or stale.
- Load at launch (`gate/load_at_launch_place_fixture.txt`): 4.76 4.63 4.12, the trailing average
  of the checks that had just ended. No heavy process was running.
- Launched with `PYTHONDONTWRITEBYTECODE=1 ./venv/bin/python -B var/handover-28a/scripts/d28a_fixture_launch.py`
  (`gate/launch_place_fixture.txt`): run `handover-28a-place-fixture-20261221T113157`, sh pid 14336,
  driver pid 14337, launcher 14330 exited.
- One check, 20 s after the launch: `status.json` running, units_done 1/2472, heartbeat 11:32:14,
  the sh and driver pids answer `kill -0`, two cell children, `stderr.log` 0 bytes. The first
  checkpoint record (`b=0|N=0.5|Ep|together|980`) has status ok, `e_bypass_active` true, no sentinel read,
  no failing sector, tree_head 28a39abc, and the script hashes.

## Part B's end, checked (2026-12-21)

`handover-28a-place-fixture-20261221T113157`: `done`, exit 0, 2472/2472, ended 22:26:57, stderr
empty. My own check (`scratch/partb_median.py`), beside the coordinator's tally:
- 2,472 distinct units, all `ok`, all at 28a39abce on a clean tree, one driver hash (05bb462c), one
  cell hash (7d34e769) and one `d28a_cells` hash; top 0, bypass active, no sentinel read and no
  failing sector in every cell. Every cell JSON's SHA-256 equals the checkpoint's.
- The 568 units shared with prompt 28's fixture checkpoints (main run and top-up) are equal in
  `total`, `total_abserr`, `numeric_quad`, `WKB_Levin`, `analytic_rad` and `converged`: 0 differences.

**`converged: false` on 2,104 of 2,472 cells** (for the record).
- It is the AND over the row's phase-group Levin calls of each call's own flag
  (`QuadSourceIntegral.total_converged`). A call's flag needs its `abserr` ≤ max(atol, rtol·|value|)
  and no untrusted leaf and no guarded leaf re-solved at `depth_max`. Here rtol = 1e-12 and
  atol = 1e-45, so each call is asked for 1e-12 of its own value.
- All 2,104 are also `phase_limited`. Their declared relative errors: median 1.5e-11, largest 2.7e-8.
- The flag says a call missed that request. It does not test the declared error. The tables carry
  each cell's declared error; the references test it at 16 calls.

## The references (§2.7): the depths, the scripts, the checks and the launch (2026-12-21)

**The depths.** `scripts/d28a_refs_depths.py` → `state/refs_depths.md`, `.json` (the table). D is
formed over all 16 rungs. At b = 0.2 on T-first `predicted` is formed by prompt 28's
`d28_tables.complete_normalisation` (imported, 66b71147; 373 formed, 863 checked bit for bit).
By the rule of §2.7 and terms.md §B.3 item 6, at both b: the shallowest N reached is 0.5, and the
least median |D| is at N = 1.0 (1.861e-9 at b = 0, 6.371e-10 at b = 0.2), shallower than 2.25, so the
substitution does not apply. The two b agree, the two depths differ, and the texts agree: no
ambiguity. The minimum is shallow: N = 0.75 gives 1.983e-9 and 6.590e-10.

**The scripts**, successors of prompt 28's (records, not edited): `build_d28a.py` (imports prompt 28's
`build_d28.py`, hash-checked, for the labels and edges), `refs_d28a_driver.py`, `refs_d28a_time.py`,
`refs_d28a_launch.py`, `refs_d28a_score.py`, the last four generated by exact edits
(`scratch/gen_refs.py`). Hashes at the launch: `state/scripts_at_refs_launch.sha256`.

**Tests.**
- Off the ladder, `together` 300, N = 0.5, both b (`offladder/refs_test/`): the capture check held
  against the earlier R cell records. b = 0.2, G+q+r, QAWO 1 and FCC 1: identical to 30 digits with 1
  and 2 workers.
- The scorer, with its points set to prompt 28's, reproduces prompt 28's `refs.md` exactly.

**The capture check** (`build_d28a.verify`; `state/refs_capture_b*_N*.json`, logs in
`state/refs_logs/`), at `together` 980 at the four (b, N), with all the stand-ins active: holds.
- The full cell equals Part B's checkpointed cell bit for bit (total, total_abserr, numeric_quad,
  WKB_Levin, analytic_rad, declared, Levin_regions, and every group's raw value and error).
- The cut capture the Filon workers rebuild has the full cell's span, knots, integrand and phase
  (value, mod 2π and derivative) bit for bit at 2,261 (b = 0) or 2,789 (b = 0.2) points per call.
- The edges are the production knots, and prompt 28's patched walk agrees on all 16.

**Deviation, IMPLEMENTATION CHOICE:** 2 workers, not prompt 28's 6, to keep to two processes. It
changes no reading.

**terms.md** is unchanged (fc938b97). The projection is a separate dated file,
`state/refs_projection.md`: 8,507 s (2.4 h), high case 4.7 h.

**Launch**, 23:06:21: `handover-28a-refs-20261221T230621`, driver pid 81639 (sh 81637), 64 readings.
Load 2.44 3.00 3.10. One check at 23:08:06: running, 1/64, pid alive, stderr 0 bytes, the first
record carrying the hashes, 28a39abce, a clean tree, top 0, bypass active, no sentinel read.
