# Log 29 — where the $G$ hand-over belongs

**Prompt:** prompts/handover/29-where-the-g-hand-over-belongs.md
**Commit:** *"Record handover prompt 29, where the G hand-over belongs"*, the laptop session's records commit, after the user's decision (README §7 D11 and D7)
**Model:** Claude Opus 5.6
**Date:** 2026-12-22 to 2026-12-23
**Result:** complete, for the laptop session's review. Q1 to Q10 are answered in `G-HAND-OVER-PLACE.md`. Q9's criteria name depths at the edge of what was measured (-1), or none, and the fixture does not discriminate. **No arrangement or depth is recommended.** The choice (D11) and D7 are the user's.
One expectation of the ten (9) was not held, and its basis was wrong; 3, 4 and 5 were held in part. Nothing outside `var/` was written.

## The Gate (saved in `gate/`)

- `HEAD` 9329bfa54, branch `handover-remedial`, tree clean (`head.txt`).
- Registry: 155 runs, all finished, none running or stale (`registry.txt`).
- No Ray process under `/tmp/ray-sgk` (`ray.txt`). Load 2.08 2.22 2.26 (`uptime.txt`).
- Script hashes (`hashes.txt`): 27's `q2q3_geometry.py`, 28a's 19 scripts, 28's 16 and 23's 14 equal their
  records; `p2_backgrounds.py` equals 28a's checkpoint.

## Stand-ins used

Part A:
1. Exit times (0.4 item 1): depths from `_solve_horizon_exit` at its defaults, through
   `q2q3_geometry.exit_z`. No phase is solved in Part A, so `z_exit_subh_e3` as the sample limit enters
   as the limit applied to the coverage.
3. The stop (0.4 item 3): `joined`, z_eN; `shifted`, production's `find_phase_extremum` on the run's own dense
   solution, begun at min(z_eN, z_s), checked against a scan of G'.
4. The switch, the cut and the sample limit (0.4 item 4), formed by the harness.
- **Added, for Part A only** (approved by the laptop session, 2026-12-22): the depth to which a numerical run is stored,
  N for `joined` and N + 3 for `shifted`, beside today's 6. Formed in the harness with the terminal event's own
  formula. Reason: the prompt's error in 0.1 (deviation 1).

Q3 and Part B:
1. Exit times (0.4 item 1): `g29_common.Exit29`, on 28a's `d28a_common.ExitTimes`; `z_exit_subh_e3` answers the arrangement's sample limit.
2. The exact phase's top (0.4 item 2): `TOP_EFOLDS` 2, 1, 0, -1 around G's solve.
3. The stop (0.4 item 3): `joined`, (G, G') at z_eN from the production-level run's dense solution; `shifted`, production's own search from N.
4. The switch, cut and limit (0.4 item 4), formed by the harness.
- The storage depth, extended to Part B by the coordinator's ruling of 2026-12-22 (`terms.md` A).
- `g29_controls.py` patches `gk_numeric_sweep.PRODUCTION_K_GRID_INV_MPC` to one k a process. That divides the work, and changes no value.

## Deviations from the prompt

### 1. STRUCTURALLY REQUIRED — a numerical run does not end at its stop
- **The prompt assumed** (0.1, first row) that "each numerical run ends at the first maximum of G", and 0.2's
  argument for no `mixed` row under `joined(N)` moves four settings.
- **The code:** in "stop" mode the run ends on an event at z_e6 (`numeric_with_phase_cut.py`, `stop_event`; its samples
  are asked for down to 0.85 z_e6 at `main.py:2072`). The stop is found afterwards on the dense solution and only
  seeds the phase. Samples between the stop and z_e6 are stored and assembled.
- **Done:** each candidate measured in two readings, `run6` (as the code is) and `end` (runs end at z_eN). `shifted` likewise, to z_e6 and to
  N + 3. Put to the dispatching session,
  which checked it in the code. **Ruling (the laptop session's, not the user's), 2026-12-22:** the storage depth is a fifth
  setting; measure `joined` stored to 6 and to N and `shifted` stored to 6 and to N + 3; Q10 includes it. Which version
  Part B uses is not settled.
- The readings are now named `joined(N)/6`, `joined(N)/N`, `shifted(N)/6`, `shifted(N)/N+3`.

### 2. IMPLEMENTATION CHOICE — the reproduction and the arrangements are two registered runs
Neither the prompt nor its section 1 asks for registration; both take more than a few minutes.

### 3. IMPLEMENTATION CHOICE — one assembly call per distinct coverage of a row
`assemble_GkSource_values` and `_classify_crossover` read only which nodes hold data. Arrangements that give a
row the same coverage share one call. Today's arrangement goes through the same route and must equal item 1's counts.

### 5. STRUCTURALLY REQUIRED - LambdaCDM's grid starts from the pinned z_init, not today's solver's
Prompt 17's bundle pins `PRODUCTION_Z_INIT_LAMBDACDM`, 4e-14 relative off `main.py`'s solver, which Part A used. Nodes differ by at most 3.6e-13 relative; QCD's
are identical (`[27-wkb-reference-production-z-init-lambdacdm-is-stale]`). Part A's nearest node to any z_eN is 4e-6 away, so its geometry stands.

### 6. STRUCTURALLY REQUIRED - the references of the two deep rows are not all direct numerical solutions
The prompt asks for a new numerical solution at each midpoint. The row nearest N = 8 is reached from sources above the row nearest 6 by a numerical carry (two basis solutions). The lowest row,
1e9 and more radians away, cannot be reached by any numerical run: the tight state at the row nearest 6 is carried by the exact phase at stricter settings. So that row tests
the splines, not the exact phase. The figures are kept apart from the others.

### 7. STRUCTURALLY REQUIRED - the envelope of rows above the highest top
For -1.5 <= N_r < -1 the exact phase has no value, and the envelope uses omega = k/H and dlnM/dz = 0.

### 8. IMPLEMENTATION CHOICE - the join is measured at the source nearest z_eN from above
A seeded object cannot be anchored above its source. Not available at N = -1, where that source lies above the highest top.

### 9. IMPLEMENTATION CHOICE - density is measured at every joined N >= 0 and today, not at three places
The crossing of Q4 is not known before the run.

### 10. IMPLEMENTATION CHOICE - started objects are computed once, at the highest top
Q3 found every value independent of the top. Every tenth source is built again at the arrangement's own top and compared bit for bit (`start_check`).

### 11. IMPLEMENTATION CHOICE - a second reading on QCD, away from declared points
`terms.md` B.3, C.0. On the coordinator's instruction the picks are read from it, over the 40 k it can judge, with the plain figures and their picks beside.
The factor-2 tie rule and the test for too few midpoints were written before the launch.

### 12. IMPLEMENTATION CHOICE - Q3's solves and the controls are registered runs
`g-q3` and `g-controls`; the prompt names neither.

### 13. STRUCTURALLY REQUIRED - one reference solve of Part B raised, and is replaced by a rule
**What failed.** Part B's run is `failed` in the registry: 99 cells ok, QCD k = 1.922413e5 raised after 865 s, in the solve that gives the *own error* of a reference, not the reference:
level (1e-15, 1e-13) (`CARRY` G2), from the source z = 1.5117649e8 (interval 1100) to the row nearest N = 8. `scripts/g29_diag_1922.py`, `g29_diag_1922b.py`:
- It fails every time, and at the source moved by up to 1e-6 relative, and with both tolerances changed by 1% or 10%.
- Production's level, "tight", "tightest" and the partner (1e-14, 1e-12) all solve there, as do the six midpoints on either side at the level that failed.
- With only rtol raised by 1.1, or only atol lowered by 0.9, it solves; with both doubled or tripled it solves.
- It stops within 0.2 in z of the start of the segment below the step of H, z = 4.25337e7, with steps down to 3e-8 in z, against a spacing of doubles of 7e-9. G is at an extremum there, G' nearly zero, so the tolerance
  asked of G' is 1.2e-15. *Guess, not tested:* rounding inside the step then keeps the error estimate above that tolerance however small the step.

**The rule, written before any error of this cell was read or the cell existed.** (The two diagnostic scripts had been run: they printed values of G at this row, and the differences between levels given below.)
- Only a solve that raises "Required step size is less than spacing between numbers" is touched. It is repeated with atol and rtol both doubled, and if that raises, both multiplied by four; never by more, so the level stays
  tighter than its partner's, which is ten times. If four fails, the midpoint is left unscored: the cell stops and says so.
- Each replacement is recorded in the cell (`rerun.replaced`): source, points, level asked, level used.
- **Its own error, measured.** At the 12 midpoints beside it the doubled level differs from the original by 1.0e-12 to 1.4e-11 of the amplitude, and the partner from the original by 1e-11 to 1.3e-10. At the failing source
  the partner differs from the doubled level by 1.2e-10, inside that range.
- **What depends on it:** one number, the reference's own error at (z_s = 1.5117649e8, the row nearest 8). No reference G, amplitude, rate or scored error is formed from it.

`g29_prod.py` is not edited. The change is `scripts/g29_rerun.py`, which wraps it. `terms.md` is not edited: `state/terms-addition-2026-12-22.md`.

## Verification performed
- **Part B's re-run launched** (deviation 13): `handover-29-g-prod-rerun-20261222T213353`, driver pid 98783, two cells, QCD k = 1.922413e5 and, as the check, k = 2.263645e5, which succeeded in the first run.
  `scripts/g29_rerun.py` had been tried on the failing solve alone: replaced once, at (2e-15, 2e-13). `scripts/g29_same_cell.py` makes the comparison when the run ends.
- **Provisional tables of the 99 cells** are `scratch/partB_provisional.*`, by the script unchanged since launch. No figure is quoted from them in the record.
- **Origin of QCD's ripple** (`scripts/g29_ripple_all.py`, six low k of the seven, 1.922413e5 not used): the numerical G at the row nearest 8, below the step of H, has the ripple, amplitude 9.84e-4 in ln A,
  at most 7.1e-7 left after the fit, over 678 to 714 sources above the step. For sources below the step the same reading is at most 3.1e-8 (five k; the sixth has one such source and says nothing). It belongs to G itself.
  The script's first version took ln A above the step in the exact phase's frame for both tests; corrected to the same frame throughout, with the same figures.


**Part A item 1, the reproduction.** Run `handover-29-geometry-repro-20261222T131707` (4 workers), launched 13:17:07; one
check that it started. `done`, 3/3, ended 13:59:38, stderr
empty. `scripts/a29_compare_repro.py` (`out/repro_compare.txt`): every count of READING.md 3.2 comes back on
`a3v2`, `prod-lcdm` and `prod-qcd`, and every line of the three outputs equals the committed one (130, 638, 831 lines),
wall times, seconds and the command line apart.

**Tests of `a29_arrangements.py` off the production lists** (`scratch/test_p24l*`, `test_p24q*`, `testq.md`): one k
of `p24-l` (3.1623e5) and one of `p24-q` (3.6405e6). Today's counts at the first equal 27's recorded row (36 / 9 / 52).
`shifted(3)` equals today. `joined-end` has no mixed row, `joined-run6` has 11 to 29. Each sensitivity control does
what it was built to do: one mixed row, one row with no data. The tie control, a node exactly at z_eN, gives one
bad row: mixed, or numerical with its lowest node missing.

**Part A item 2, the arrangements.** Run named in `gate/launch_arr.txt`, 5 workers, launched only after the reproduction
passed. The final script gives the same classification as its first version on the `p24-l` test, 4,171 records.
The overlap, hole and tie controls are run at every k.

`handover-29-geometry-arrangements-20261222T140120`: `done`, 2/2, exit 0, stderr empty, 14:01:20 to 14:35:36 (518 s and 1,537 s).
Tables: `scripts/a29_tables.py` -> `out/tables_geometry.md`, `.json`; `scripts/a29_crossover.py` -> `out/crossover_depths.txt`.
- The class of every one of 817,500 records, formed again from the saved index ranges, equals the production classifier's.
- Today's counts equal READING.md 3.2's. `shifted(3)` equals today at both storage depths on coverage, class, quality and
  crossover in all 7,450 and 8,900 rows.
- `joined(N)/N`: no mixed row, no hole, no row holding both kinds, no exception, at every N on both models, consumed or not.
- `joined(N)/6`: mixed rows at every N (LambdaCDM 1,215 to 613, QCD 1,822 to 903), all `complete`, no hole.
- No node equals z_eN at any k, for N = 0 to 6 in halves, and none lies between z_eN and `main.py`'s round trip of it.
- Overlap, hole and tie controls: exactly one flagged row at each of 50 k, every N, both models.
- Production's stop search, begun at N = 0 to 3, agrees with the scan of G' in every run: 179,338 on LambdaCDM and 229,955 on QCD.

### 4. IMPLEMENTATION CHOICE - unconsumed rows, gaps and holes are three different counts
"Hole" is a source with no data of either kind (production's assembly raises). "Gap" is a source with no phase value above one that
has it, where the numerical value exists: today's seeded holes. The tables give both.

**Q3.** `handover-29-g-q3-20261222T144617`, `done`, 100/100, exit 0 (`out/q3_tables.txt`). Tops 2, 1, 0 and -1 all solve and pass at 50 of 50 k on both models. All 9,805 (LambdaCDM) and
13,584 (QCD) node readings from z_e2 to z_e6 are bit-identical at every top.

**Part B's harness, off its lists.** `g29_prod.py --offlist` at LambdaCDM 1.5e5, 2e6 (twice), 2.6e8 and QCD 3e6, 4e7, 2.5e8 (`scratch/prod`, `scratch/prod2`): all ran to the end; nothing raised; no scored pair without a
value; `start_check` 0 unequal of 2,640 to 4,361. A first test process (pid 63514) was stopped by this session: it was slow and printed nothing, not wrong.
The first versions read the consumer at z; the final script reads it at log(1+z), as the quadrature does, and takes the deep rows' references at tighter levels.

**The controls.** One k (1e5) on each model before the run: the stop is prompt 23's bit for bit on both; with every source started, as prompt 23 had them, its Q2 figure comes back
(LambdaCDM 7.105e-10, QCD 2.503e-9); the consumer-spline figures equal the sweep's own at all six rungs. Then the run
`handover-29-g-controls-20261222T153258`: `done`, 150/150, exit 0, stderr empty (`out/controls.txt`).
- (a) 100 of 100 stops equal prompt 23's bit for bit.
- (b) 12 of 12 Q2 figures come back at the same point, within 1.0e-13 relative, with every source started. Under today's arrangement, which seeds the upper 20 to 32 sources, LambdaCDM's worst is 1.8e-9 to 4.5e-9.
- (c) all 18 printed maxima of the consumer-spline table come back; this harness equals the sweep bit for bit at 600 of 600 (k, rung).

**Part B launched.** `handover-29-g-prod-20261222T155430`, 5 workers. `state/terms.md` is older than its manifest; its hash is in `gate/terms_sha.txt`.

**Part B, final, 100 cells** (99 of `handover-29-g-prod-20261222T155430`, which stays `failed`, and QCD k = 1.922413e5 of `handover-29-g-prod-rerun-20261222T213353`, `done`, 2/2, exit 0,
stderr empty; linked together in `state/partB_cells`). One solve replaced: z_s = 1.5117649e8 to the row nearest 8, (1e-15, 1e-13) asked, (2e-15, 2e-13) used. The check cell is bit-identical (the coordinator's comparison).
- `scripts/g29_tables.py`, unchanged since the launch -> `out/partB.md`, `.json`. `scripts/g29_partb_more.py` -> `out/partB_more.txt`; `scripts/g29_partb_tests.py` -> `out/partB_tests.txt`; `scripts/g29_ripple_all.py` -> `out/ripple.txt`.
- **QCD's largest E_rep, 6.4e-7 at every N** (`scripts/g29_trace.py` -> `out/trace_6e-7.txt`): k = 1e5, the row nearest 8 (z = 1.393e7), the interval 4.0198e7 to 3.9738e7, six intervals below the step of H at 4.253e7, all sources started.
  The stored rows are right there (3.6e-10) and the reference's own error is 1.2e-10; the splines err. Their error falls by 3.7 an interval away from the step, a cubic spline's own decay (2 + sqrt 3), and the "away" reading
  leaves out five. So it is an artefact of where the reading stops, and says nothing of a hand-over. The reading is not redefined. With that step's cut at 8 or 12 intervals, for description only, the largest is 4.7e-8 to 8.7e-8.
- **Numerical rows' density** was recorded once a distinct row, under `today`; the values are the same under every arrangement, so `joined(N)`'s numerical side is today's rows with N_r <= N.

**Part C, before its launch.** Scripts `g29_fix.py`, `g29_fix_checks.py`, `g29_fix_driver.py`, `g29_fix_launch.py`; 1,646 cells planned. Checks: `gate/launch_checks.txt`.
- **What N_G moves in the fixture** (`scripts/g29_fixture_geometry.py` -> `out/fixture_geometry.txt`): see deviation 14.

**terms.md section E against Part B:**
1. *No mixed row under `joined(N)/N`, mixed under `/6`*: **held**. 0 of 1,335 (LambdaCDM) and 0 of 1,945 (QCD) scored core rows at every N; under `/6`, 1,169 to 280 and 1,735 to 389.
2. *Values below z_e2 do not depend on the top*: **held**. `start_check` 0 unequal in every cell.
3. *Numerical side falls with the fourth power*: **held in the median on QCD and roughly on LambdaCDM, not as a law**. Halving divides a row's worst error, where above 1e-6, by 16.4 (QCD, 499 rows; 10-90%: 10.5 to 38) and
   18.0 (LambdaCDM, 364 rows; 8 to 45). The fitted power of the radians per interval is 4.75 and 5.17. Above 1e-3 the factor is about 33 on both. Not traced; the worst is at the spline's end.
4. *E_rep nearly flat, 1e-8 to 1e-7*: **held for the medians** (1.3e-8 to 6.9e-8; QCD "away" 1.7e-8 to 8.1e-8). **Not for the largest on QCD**, 6.4e-7 (the artefact above). The plain QCD figures: 2.0e-3 to 2.7e-3 at the 7 lowest k, as expected;
   up to 1.5e-4 at the highest k, as expected; **but 2.4e-6 to 2.9e-6 at the 33 k from 3.1e5 to 5.9e7, where below 1e-6 was expected**: the kink beside a declared point.
5. *The step at the join is the seed's own error*: **held on LambdaCDM** (with the tight seed the step falls to 7e-13 or less at every joined N). **Not on QCD**: with the tight seed up to 3.3e-10 is left. Not traced. Both are below E_rep.
8. *Storing deeper makes a mixed row slightly worse*: **held**.
6 and 7 are Part C's.

- **The checks:** run `handover-29-g-fixture-checks-20261222T221521`, `done`, 26/26, exit 0, stderr empty, 36 min at five at once. At all 22 (b, N_G): construction (136 objects, 0 problems), completeness bit for bit both ways, disjointness
  (9 accessors, none shared), determinism, transparency, and the stationary-point scan (112 rows of 4,001 points, no sign change). **The control:** at (1.5, 3.5), E', R and E'+G at each shape's 980 and `together` 1e8, both b:
  24 of 24 equal 28a's checkpoint by float.hex in total, error, both halves and region count. The run itself repeats this on all 96 cells at N_G = 3.5.
- `same:B` confirms deviation 14: E'+G at 980 is the same to the last bit at N_G = -0.5, 0, 1 and 1.5 on `together`, and at -0.5, 0 and 1 on `T-first`.
- Off-list probes (`scratch/fix`): section 3.2's rows build at x_resp 3.5, 5, 12, 50 and 90. With `--row phase` at `together` 300, b = 0, where N_G does change the rows, E'+G moves by at most 4.1e-24 over N_G = -0.5 to 3.5,
  against a declared error of 6.0e-22 a cell.
- The references' scripts (section 3.5) are not written yet.

- **Reads of the exact phase by the as-built and numerical rows** (the ruling's condition 3). The 1,564 cells whose G row is as built (1,532) or numerical (32) share 64 geometries (section 3.2's other 106 are whole-phase rows, under stand-in 6); for each, x at the top of every factor's oscillatory range was taken from the partition the integral uses, and x at z_resp, which `ExactGk` reads when built (`out/reads_bound.txt`).
  - **G at nu = 0.7:** least 4.0 in the as-built cells; 0.530 in section 3.2's (`T-first`, x_resp = 3, z_resp itself, since a numerical row has no phase to read). The count goes wrong below 0.0956.
  - **T:** least 1.567 at nu = 1.7 and 1.606 at nu = 1.5 (N_T = 1). The count goes wrong below 0.562 and 0.469.
  - 60 cells run in full under the watch, 36 as built and 24 with a numerical row, over all three shapes and every x_resp of section 3.2, read down to those x and no further (`out/reads_run.txt`).

### 14. STRUCTURALLY REQUIRED (stop, put to the coordinator) - the fixture's hand-over is not where its seed is
**The prompt assumed** (0.4 item 5, 3.1) that setting `G_SEED_EFOLDS_SUBH` to N_G moves G's hand-over. **The code:** the integral reads the numerical G, which is the exact one, down to `Shape.G_cross_x`
(33 for `together`, 4 for `T-first` and `q-smooth`; `test_quadsource_integral.py`), and the phase only below it, at N = 3.50 and 1.39 (b = 0), 3.31 and 1.20 (b = 0.2). The seed's depth only decides which sources below that place are
seeded, from the exact G, and which are started. On `together` no source is seeded at any N_G <= 3; on the others none at N_G <= 1 (b = 0.2) or 1.25 (b = 0). There the objects are the same objects.
`terms.md` expectation 6's basis named the wrong cause (T's hand-over); the cause is `G_cross_x`.

### 15. IMPLEMENTATION CHOICE - section 3.2's rows
A numerical row is production's assembly and consumer on production-level runs from every source of the fixture's grid, up to its top. The phase row is the fixture's own `G_type="WKB"`, with stand-in 1's sample limit. Both use
constructor options the fixture has. The unused phase object of a numerical row is the exact G, because the fixture's own cannot be built that high at b = 0.2. The numerical row's error is over the envelope with omega = k/H.

**Ruling on 14 (the laptop session's), 2026-12-22:** the prompt's error. Part C runs as built, and sections 3.1 and 3.3 are added with G's whole row on the phase. C-d, Q7 and Q8 are read from the whole-phase cells. Seeds stay exact: production-level seeds are not needed.
Conditions: the checks pass first on whole-phase rows; what N_G means is written down before the launch (`state/terms-addition-partC-2026-12-22.md`). Scripts: `g29_fix_rows.py`, `g29_fix_checks_rows.py`; `g29_fix.py` is unedited, so the as-built checks stand.

### 16. STRUCTURALLY REQUIRED (stop, put to the coordinator) - the exact G has no phase far outside the horizon at b = 0.2
With G's whole row on the phase, any object that keeps G exact (E', T's four terms, R-G) reads `ExactGk`'s phase from the top of the range, x_G = k tau = 7e-4 to 7e-3. `test_phase_groups.bessel_modulus_phase` fixes the number of whole turns from a
large-x formula containing (4 nu^2 - 1)/(8x). At b = 0 (nu = 1/2) that term is zero and all is right. At b = 0.2 (nu = 0.7) it is wrong below x about 0.0955: there the function raises, and lower still it can return a phase wrong by whole
turns without raising (4 pi at x = 0.01). Its docstring says "for every x used here", and the fixture as shipped never reads it there.
- So at b = 0.2 every whole-phase object with G exact raises, at every N_G and on every shape. Not touched: R and E'+G, whose G is production's producer's (off-list, `together` 300, b = 0.2: all ran); everything at b = 0; every as-built cell.
- Deviation 15's limit is another one (the fallback `BesselPhaseGk` for 3.2's numerical rows at shallow z_resp). On the ladder G is `ProducerGk` at every (b, N_G) and rung.
- Nothing was patched. `g-fixture` is not launched.

**Ruling on 16 (the laptop session's), 2026-12-22: correct the turn count, in the harness process only.** This is **stand-in 6**, outside section 0.4: `scripts/g29_fix_turns.py`. On whole-phase rows only, at nu = 0.7 and x < 0.5, the number of whole turns is zero. The
function is its own source with two lines changed (the count and its assertion), so amplitude, rate and d ln m/dx come from the shipped lines. Nothing is corrected at T's nu, nor on as-built or numerical rows.
- **Identity** (`scripts/g29_turns_test.py` -> `out/turns_test.txt`): 220,102 x from 1e-5 to 1e6 at each nu. Wherever the shipped count is right (all of them at nu = 0.5, 146,579 at the cells' own 0.7) all four values are identical to the last bit. The shipped function returns a wrong
  count silently below x = 0.0215 and raises from there to 0.0956.
- **Continuity:** over 4,001 neighbouring doubles through x = 0.5 the largest step is 3.3e-16; from 1e-5 to 60 the phase increases at every one of 200,000 steps. It equals an independent unwrapping at every x below 60.
- **A watch on every cell:** the smallest x read at each nu is recorded, and a wrong count raises.
- **The as-built cells do not read it there** (`scripts/g29_reads.py` -> `out/reads_bound.txt`, `out/reads_run.txt`): see "Verification", "Reads of the exact phase".
- The whole-phase checks at b = 0 were made with the shipped function, which is identical at nu = 0.5; one of them is repeated with the stand-in as a control.

### 17. UNINTENDED DRIFT, corrected before the launch - R-G at 24 rungs
Section 3.1 asks for the objects 28a's checkpoint lacks to be computed once. It has R-G at 4 of 16 rungs a b; `g29_fix.plan()` had left the other 12 out. They are in `g29_fix_rows.plan()`.

### 18. IMPLEMENTATION CHOICE (ruled) - the 32 references are taken on the whole-phase row
On the as-built row R's calls are one calculation at N_G = -0.5 and 1.5 on `together` (no source is seeded at either; to be confirmed from the run's own cells by `float.hex`). On the ruling, all 32 are then taken on the whole-phase row, `q-smooth` included, so that they are one family and
the one Q7 is read from. Scripts: `g29_refs_build.py`, `g29_refs_driver.py`, `g29_refs_launch.py`, `g29_refs_score.py`.

### 19. STRUCTURALLY REQUIRED (stop, put to the coordinator; ruled 2026-12-23) - a stationary point of G+q+r at N_T = 1
Whole-phase checks at b = 0 (`handover-29-g-fixture-checks-phase-20261222T225757`): 14 of 17 units hold. The three at N_T = 1 (N_G = 0.5, 1.5, 2.5) fail on the stationary-point scan alone; their other checks hold. On `together` the rate of G+q+r changes sign at all six
rungs, at z = 2491.8 at 980. The exact Bessel phases put it at 2492.1. So it is in the physics of the fixture, not an error of the harness. There N is 1.48 for k, 1.39 for q and 1.57 for r. At N_T = 1.5 T's phase region starts just below it, and the rate gets no nearer zero than 0.032 of its scale.
The as-built checks could not meet it: as built, G is numerical down to N = 3.50 on `together`.

**Ruling (the laptop session's): keep the cells, marked, once a reference check is made.** The rule for the scan, the check and its scoring are in `state/terms-addition-partC-3-2026-12-23.md`, written before any difference was looked at. Scripts: `g29_refs_stationary.py`.

**The references' projection** (section 3.5; `scratch/refs/`, off-ladder timings at `together` and `q-smooth` 300). One call of 1,432 edges took 1,073 s with one worker: 37 s and 48 s for QAWO, 194 s and 794 s for FCC. That is 0.75 s an edge (0.78 on a call of 18 edges).
The 32 calls have 32,008 edges, so about 6.7 h with one worker. With two workers, 28a's rate was 0.47 s an edge: **about 4.2 h, and 8.4 h if it runs twice as slow.**

**The check under way** (`handover-29-g-refs-stationary-20261223T003834`, 66 units; scored by `g29_refs_stat_score.py`).
- *N_G:* the call is **not** one calculation at N_G = 0.5, 1.5 and 2.5. Its samples differ in the last bits, because a deeper seed starts other sources on the phase. Its own value agrees to 14 figures at 980 and 13 at 1e8, and its declared error to 0.4 % and 0.02 %. So all six calls get a reference.
- *The guard*, on R's six calls: one point located in each, 70 window pieces at 980 and 79 at 1e8, 122 or 123 regions and 168. The call returns `converged` False and `phase_limited` True at each: the error it can reach is set by the rounding of the phase (declared error 1.5e-11 of the value at 980, 1.4e-10 at 1e8), not by the 1e-12 it was asked for.
- *Tried off the ladder* at x_resp = 300: on the stretch round the point the eight tool readings and the direct rule agree to 6e-15 of the value.

**Result for stop 19** (`out/stationary_refs.md`, `.json`): **all six calls confirmed.** The error is at most 0.0055 of the declared error, and the reference's own error at most 2.5e-4 of it. The guard located the one point in G+q+r in all 42 cells (six (rung, N_G), seven objects), at z = 2492.14 and 2.54402e8, with no region left at the
depth cap. No other group of the source integral has a point. The rungs `together` 980 and 1e8 are kept at N_T = 1, b = 0, and marked. Only R's call has a reference; the other six objects have the guard's record alone.

### 20. STRUCTURALLY REQUIRED (stop, put to the coordinator; ruled 2026-12-23) - a second stationary point, G-q+r on `T-first` at b = 0.2
Whole-phase checks at b = 0.2 with stand-in 6 (`handover-29-g-fixture-checks-turns-20261223T002905`): construction, completeness, determinism and transparency hold in all 17 units, and the b = 0 control holds. All 17 fail the stationary-point scan, at one place: G-q+r on `T-first`, at all five rungs, at every N_T and N_G.
The exact Bessel functions put it at k tau = 1.50995: N = 0.230 for k, 2.532 for q, 2.715 for r. The coordinator and the laptop session each confirmed it.
- **It is not an effect of N_G.** A whole-phase cell has G on its phase at every depth, so it holds this point whatever N_G is. The as-built cells do not: there G is the exact one down to N = 1.20.
- **`T-first` is not a triple production computes.** It has k = 1e3, q = 1e4, r = 1.2e4, so |q - r| = 2k, and k, q and r cannot close a triangle. `main.py`'s `closes_triangle` drops such triples before the source integral (DOMENECH-KERNEL-RECON.md says the same of the shape). `scripts/g29_closable.py` (-> `out/closable.txt`) looks for this
  point on 1,491 triples that do close, with the exact Bessel rates. At b = 0 none has it. At b = 0.2, 607 have it, the deepest at N_G about -2.5 (r - q = k, q about 40 k). At b = 0.1 the deepest is at -3.7, at 0.05 at -6.0. So on triples production computes it lies shallower than every depth Part B measured, whose shallowest is -1.
  The fixture's cells test the integrator, and are as valid there as before.

**Ruling (the laptop session's): check, then keep the cells, marked.** Terms: `state/terms-addition-partC-4-2026-12-23.md`, written before any reference and before the scan below.
- **The small-x_resp cells** (`g29_scan_small.py` -> `out/scan_small.txt`; all 106 whole-phase cells of section 3.2): the point is in all 16 of `T-first` at b = 0.2 (9 at 100, 5 at 30, 2 at 10), and no other cell has a sign change. After the point the phase turns by about 1 rad at most, so the references at 980 do not stand for them. Each of the 16 has its own.
- **References:** the twelve of the ruling, two more at N_G = -0.5 (980 and 1e7, N_T = 1.5; there the sources round the point are not seeded), and the 16. Run `handover-29-g-refs-point-20261223T025115`, 256 units, five at once. Scored by `g29_refs_point_score.py`.

**Result for stop 20** (`out/point_refs.md`, `.json`; run ended `done`, 256 of 256): **all 30 calls confirmed.** The error is at most 0.0069 of the declared error, and the reference's own error at most 0.012 of it, both at x_resp = 10. The guard located the one point in G-q+r in all 106 calls, none with a region left at the depth cap, and no point in any other group of the source integral.
*A label corrected, 2026-12-23, after the scoring:* the column "rad to the end of the range" in `out/point_refs.md` was the distance to the **nearer** edge, mostly the upper one (0.061 at N_T = 1.5). It is now two columns: from the point to the response (1.01e5 rad at 1e7, 9.72 at 980, 0.834 at 100, 0.148 at 30, 0.00185 at 10)
and from the start of the range to the point (0.061, 0.115 and 0.00479 at N_T = 1.5, 1 and 2.25). Nothing else in the table and no verdict changed. The argument for the 16 small cells' own references stands: it rests on the first distance, under 1 rad there against 9.7 at 980.
Nothing is dropped. The cells that hold one of the two points are listed in `out/marked_cells.json` and marked in the tables.

**For the record:** N_G <= 0.23 is a fact about the fixture's `T-first` at b = 0.2, given with the table of closing triples beside it, and is not a consideration for D11. The coordinator's own search agrees with that table at b = 0, 0.1, 0.2 and 0.3. The value at 0.05 has no second check. The search covers one group, on constant-b backgrounds only.

## The record, drafted while Part C runs
`G-HAND-OVER-PLACE.md` is generated from `scratch/draft/record.in.md` and the outputs by `scripts/g29_record_tables.py`. Two summaries of saved values were made for it: `scripts/g29_draft_figures.py` (-> `out/draft_figures.txt`; Q1, Q5) and `scripts/a29_stored.py` (-> `out/stored_values.txt`; Q10's stored values).
The three readings of Part B left open then are now in `out/partB_three.txt` (`scripts/g29_partb_three.py`, 23 s from the 100 saved cells; no new solve). G's phase at the stop was in the cells after all, as `delta0` of each seeded source.

## Part C's results and the end of the work, 2026-12-23
**The runs.** `handover-29-g-fixture-20261223T052227`: `done`, 3,306 of 3,306 `ok`, exit 0, stderr empty, 05:22 to 20:15, two at once; the longest cell 211 s, so none came near its hour. `handover-29-g-refs-20261223T052336`: `done`, 128 of 128, 05:23 to 09:19.

**Before any table: every stationary point** (`scripts/g29_scan_cells.py` -> `out/scan_cells.txt`, `.json`). The saved cells do not hold the integrator's guard record, so the scan was made again from each cell's own recorded sub-intervals: 22,950 group calls, 674 different ranges, B2's 4,001 points of the exact rates, each sign change then located.
- **298 points in 298 cells: the two confirmed ones and no other.** G+q+r on `together`, b = 0, N_T = 1 (42 cells, k tau 4.41210) and G-q+r on `T-first`, b = 0.2 (256 cells, k tau 1.50995). The set equals `out/marked_cells.json`. None is in an as-built cell or a numerical row.
- The nearest any other group comes to zero is 0.0084 of its scale (G-q+r, as built, `T-first` 1e7, b = 0.2).
- The 32 reference calls: every segment's phase is monotone in all 128 readings.
- *What the scan cannot see:* two sign changes between neighbouring points of the 4,001.

**The tables.** `scripts/g29_fix_tables.py` -> `out/partC.md`; `scripts/g29_fix_final.py` -> `out/partC_more.md`; `scripts/g29_refs_score.py` -> `out/g_refs.md`; `scripts/g29_refs_same.py` -> `out/refs_same.txt`; `scripts/g29_bar_counts.py` -> `out/bar_counts.txt`.
- C-d: "the fixture does not discriminate", at both b, by step 1 of the addition's rule. No pair of depths differs by more than its declared errors in E'+G, R or D, at any of 32 (b, rung).
- Control at (1.5, 3.5): 106 of 106 cells equal 28a's checkpoint by `float.hex`.
- References: 32 of 32 honest, by the rule of B2-AT-HEAD 7.2.
- No read of the exact Bessel phase had a wrong turn count: 11,288,253 were corrected by stand-in 6, all at nu = 0.7 on whole-phase rows.

### 21. IMPLEMENTATION CHOICE - the stationary-point scan is remade from the cells
As said above: the guard's record is not in the cells. The guard's own finding is recorded for the 148 calls of the two reference checks (stops 19 and 20), and agrees there.

### 22. STRUCTURALLY REQUIRED - the 32 references are 16 different calls
R's four calls G+-q+-r on the whole-phase row are the same to the last bit at N_G = -0.5 and 1.5, on both shapes at both b: the sources seeded at one depth and not at the other lie above the range of these groups. Deviation 18 had found this on the as-built row for `together` and moved the references to the whole-phase row, expecting them to differ there.
They do not (`out/refs_same.txt`). All 32 were taken and scored as the prompt lists them. **They certify the integrator and say nothing about N_G.** The groups that do differ, G and G+-r, have no reference; the prompt asks for none.
On the as-built row the confirmation deviation 18 asked for: on `together`, all 7 group calls are identical at the two N_G; on `q-smooth`, 4 of 7.

### 23. IMPLEMENTATION CHOICE - table C in the record shows three of the eleven N_G
The columns differ by at most 1.0e-12 of the total. The record gives N_G = -0.5, 1.5 and 3.5 with the most the quantity moves over all eleven; every value is in `out/partC_more.md` section 2.

### 24. IMPLEMENTATION CHOICE - most scripts are not `black`-clean
Their hashes are stamped in the runs' checkpoints and cells, so they are left as they ran. The six written or changed after the last run are clean. `docs/UNFORMATTED_RECORDS.md` needs the directory when the laptop session places it.

### Expectation 9, not held
A_f, A_Tnum and R-G differ between the whole-phase and the as-built rows by up to 4,000 times their declared errors, at 32 of 32 (b, rung). E', A_Tphase and A_Tamp agree at all. Settled without a new run (`out/partC_more.md` section 6): f changes only the direct quadrature, by `float.hex`, at 32 of 32, and a whole-phase row has no direct quadrature, so A_f is exactly 0 there.
Tnum changes only the phase quadrature, whose range differs between the rows. R-G holds both. The expectation took "the same integral" to mean the same error. No criterion or answer rests on it.

### Correction to the record after the coordinator's review, 2026-12-23
Q4, Q5 and D7's bullet did not say what QCD's plain represented error of up to 1.5e-4 at the highest k is. It is the ripple above the upper step that D8 accepted (1.41e-4 for G; here at most 1.48e-4), not the kink beside the step. `scripts/g29_upper_ripple.py` -> `out/upper_ripple.txt`, from the saved cells, no new solve:
at the seven k from 1.13e8 up the worst point is 0.52 to 0.68 above the step in log(1+z_s), 49 to 56 source intervals, at the same point under the four arrangements listed. `out/partB.json` has the value identical to the last bit under all 45 arrangements and storage depths. The stored rows err by at most 3.0e-9 there, and a cubic spline's estimated error on the ripple is within a factor 1.9 of what is found. Four sentences changed; no figure in a table and no pick.

## Observations not acted on

- `issues.md` I2: the ripple of QCD's lower discontinuity.
- `issues.md` I1: a node exactly at the hand-over depth is decided by rounding.

## The laptop session's part, 2026-12-24

Paths above are relative to `var/handover-29/` on the Mac Studio. On the laptop they are under
`docs/handover/g-hand-over-place/`, and the record is `docs/handover/G-HAND-OVER-PLACE.md`.
- **Copied back and checked:** 238 of 238 files against `MANIFEST.sha256`, and again after they were placed.
- **Re-run on the Mac Studio:** the Part B cell LambdaCDM $k = 1.142584\times10^7$, bit-identical.
- **Changed after the copy:** three lines added at the head of the record, saying where its files are and that D11
  followed; this log's **Commit** line and this section; and `out/partB.json` and `out/partB_more.json` gzipped (30.4 MB to
  3.3 MB together). Uncompressed, both still have the manifest's SHA-256. `gunzip -k` them before running a script that
  reads them. Nothing else differs from the manifest.
- **Not committed:** what `KEPT_ON_MAC_STUDIO.txt` lists.
- **Not run:** the unit-test suites. No file they cover changed.
- **The user's decision** (README §7 D11, D7): $G$ hands over at $N = 0$ on both models, everything joined there, the deeper
  numerical values stored and not read; a row $G$ cannot represent stops the run.
