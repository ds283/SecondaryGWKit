# Prompt 28a: the definitions, the terms, the expectations, the criteria and the projections (§1.3, §2.3, §2.4)

This file is written last before Part A's launch. It comes after the scripts and after their
tests, and before any point of Part A at one of production's 50 k and any cell of Part B's ladder.
Nothing here is edited after a run's cell has been seen. Its mtime, compared with each manifest's,
is the evidence that the terms were fixed first.

Written on the Mac Studio (`mps026298.phys.susx.ac.uk`), main checkout, branch `handover-remedial`,
at the dispatch SHA `28a39abce36da236171babc9b5a4fe79e88ff878` (clean), on 2026-12-20.

**The scripts** are `var/handover-28a/scripts/`, each record carrying their SHA-256:

| script | SHA-256 |
|---|---|
| `d28a_common.py` | `d446e3032230f736c477bd94e8952b3ed2792f826636b6c5f546678f0bec2e46` |
| `d28a_prod.py` | `2f05fcf3a5e660bf46ff40289deb5ca7b38fa0ba75321b13a9bd08e59c4d4d36` |
| `d28a_prod_driver.py` | `79d8ff6490feb17cc9875c86de125f50dedac1bd8d33a2678fbd88d17206012d` |
| `d28a_prod_launch.py` | `f9e85288e4f23a624690660e9f7d7b570bcfbda3c247a36b25f26ea45e2386d7` |
| `d28a_cells.py` | `c081a642e6c5fc3dd830f21fb2f104f9c6df0ce29ab8fc498f8aa8859c996407` |

They **import** prompt 28's `d28_common.py`, `d28_prod.py`, `d28_cells.py` (and hash
`d28_checks.py`), unedited, from `docs/handover/t-stop-depth/scripts/`, and refuse to run unless
those match the SHA-256 in prompt 28's `expected.sha256` (`d28a_common.check_d28_records`). Part B's
driver, its launcher and the §2.5 checks are written after Part A's launch; they add no definition
here. Part B's cell script `d28a_cells.py` is final and hashed above.

---

## 0. What had been seen when this was written (tests only: off the 50 k, off the ladder)

- **Part A**, on k not among the 50, through `d28a_prod.py --offlist` and
  `d28a_prod_driver.py --out-dir` (`var/handover-28a/offlist/`):
  - LambdaCDM k = 2e6; QCD k = 2e5, 3e7 and 2.5e8. Every cell `ok`, 24 points each (9 extrema
    and 15 fixed depths), all three tops solving.
  - At `TOP_EFOLDS = 2`, every field §A.4 lists, at prompt 28's 9 points, equal to prompt 28's own
    off-list records of the same k (`t-stop-depth/out/offlist/driver_test/cells/`, which hold
    LambdaCDM 2e6, QCD 3e7 and 2.5e8) bit for bit. Today's stop equal to `numeric_T_stop` bit for
    bit. Raising the top to 1 or 0 left α, R and dlnM/dz bit-identical at every grid node from
    z_e2 down to z_e6 (211–290 nodes per k).
  - ω_eff² (compute()'s check) negative at the fixed depths N = 0, 0.25, 0.5, 0.75 on both models
    and every k tested (x_T 0.58–1.22), positive from N = 1. In radiation ω_eff² = 1 − 2/x_T²,
    negative for x_T < √2, N < ln√6 ≈ 0.90.
  - Production's stop search (`numeric_with_phase_cut`) begun at z_e0 raised "Did not find zero of
    derivative in the search window" on every k tested (its next guess ran to z < 0); begun at
    z_e1 it found the first maximum below. The scan of §A.1 found no extremum above z_e2.
  - Values seen, for honesty about what the predictions below were written knowing: on LambdaCDM
    2e6, (b)'s consumer T fell from 6e-7 at N = 2.25 to a floor of 3.4e-9 by N ≤ 1.25; (c)'s T
    stayed 1e-9–6e-9; (c)'s dT/dz rose to 1e-6–1e-5 at N ≤ 1.25 (not holding the bar). On QCD
    2.5e8, (c)'s T was 6.3e-5 at N ≤ 0.5 with K's 2θ admixture 5.8e-4 there.
- **Part B**, off the ladder, at `together` x_resp = 300 only, never at a rung
  (`var/handover-28a/offladder/`):
  - top 2 (through `d28a_cells.run` in `scratch/cell_gk.py`): b = 0, N = 2.25, R: `total`,
    `total_abserr`, `numeric_quad` and `WKB_Levin` equal prompt 28's off-ladder record of the same
    cell bit for bit;
  - top 0: b = 0 at N = 0.5 (R, E′), 0.75 (R), 1.25 (R), 2.25 (R); b = 0.2 at N = 0.5 and 2.25
    (R). All `ok`. At N = 2.25 the top-0 cell equals the top-2 cell in every value.
  - Without G's exit object answering z_exit_subh_e0 (§B.0), the top-0 cell raised AttributeError
    in G's solve.

These cells timed the projections (§D). Their values set no criterion below.

---

## A. Part A

### A.0 What is prompt 28's, and what is new

Prompt 28's §A.2 (the envelope) and §A.3 (the readings) are copied below **unchanged**, from
`docs/handover/t-stop-depth/out/state/terms.md` (SHA-256
`84d42a78bd3a1d787aac75a1a1637712d7259ac27614b686f051c9b1c139e895`). Where they say "stop", read
"point": a point is read exactly as prompt 28 read a stop. Its §A.1 (the stops and the exit-time
object) holds with the changes of §A.1 here.

### A.1 The tops, the points, and the exit-time object (changes to prompt 28's §A.1)

- **The tops.** `TOP_EFOLDS` ∈ {2, 1, 0}, set by `d28a_common.top_efolds(n)`: it patches
  `ComputeTargets.exact_phase.TOP_EFOLDS` in the cell's process for the duration of one solve or
  reading, refuses a non-integer, and asserts that the settings dict then carries
  `top_efolds = n`. Production's settings take `int(TOP_EFOLDS)`, so a fractional top would need a
  production change, which this prompt does not make. The solve at each top is
  `cached_exact_phase` (cached apart: the top is in the key). A top that raises is recorded with
  its exception, `reason` and notes, and the cell continues at the next top down.
- **The exit-time object** (§0.2 stand-in 1, `d28a_common.ExitTimes`): forwards every attribute
  of the real `wavenumber_exit_time`; a depth it does not store (`z_exit_subh_e0`, any fractional
  depth) is `_solve_horizon_exit(cosmology, k, offset_subh=N)` at production's tolerances,
  recorded in the cell. Depth 0 equals the stored `z_exit` bit for bit (checked in each cell).
  Prompt 28's `ExitAtStop` (z_exit_subh_e3 = max(z_e3, z_init)) wraps it as there.
- **The extrema.** From the highest top that solves down to z_e4:
  - above z_e2: a scan of `dT/dz` on each level's dense replica (tight and production), on steps
    of 1e-3 in log(1+z) from the top down to z_e2, each sign change refined by `brentq`. Any
    extremum found there stops the cell (its walk would have to include it). This stands beside
    production's search, which cannot be begun above z_e2 (§0); production's search begun at each
    raised top is recorded, as it ran;
  - from z_e2 to z_e4: prompt 28's walks unchanged, begun at z_e2 as there (maxima by production's
    route, minima on −T over the tight dense solution).
- **The fixed depths** (stand-in 3): N ∈ {0, 0.25, …, 3.5} at or below the highest top that
  solves. z = z_exit − (z_exit − z_eN), as main.py forms z_init; (T, T′) from the production
  level's dense replica at z; the payload is today's production call's with the stop fields
  replaced. z − z_eN is recorded (it is nonzero by rounding at some N: +6.1e-5 at N = 1 on
  LambdaCDM 2e6).
- **Coverage.** (c) is read at each top that solves and whose z_e{top} ≥ z. A fixed depth N equal
  to a top can fall just above it by that rounding; it is then `not covered` at that top, with the
  reason, and read at the higher tops.
- **compute()** is never called (prompt 28's deviation 9); its two checks are read directly
  (`compute_checks`), and `compute_would_refuse` = ω_eff²(z_init) < 0 is recorded at every point.
  A point where it is true is still read; that production's compute() would refuse it is a fact
  for Q9 (what a hand-over there would move).

### A.2 The envelope (the same at every stop)

The local envelope of a quantity g at a reading z is defined as follows:
- it is the largest |g_ref| over the fine set's points whose x = k·c_sτ lies within ±π/2 of x(z);
- it is never less than |g_ref(z)| itself;
- g_ref is g from the tight reference.

**The fine set** is fixed per (model, k):
- the grid nodes above the numerical solution's top, where T = 1 and T′ = 0 as
  `compute_quad_source` takes them;
- within each interval of the numerical samples, its nodes and max(4, ⌈4·Δx⌉) points uniform in
  log(1+z), where Δx is the interval's width in x;
- every point evaluated on the tight dense solution.

The fine set is the same for every stop of a k.

The quantities enveloped this way are:
- T, for (b)'s T;
- (1+z)T′, for (b)'s dT/dz, where every dT/dz error is multiplied by (1+z);
- f = `source_function(T, T, T′, T′, z, wBackground)` on the diagonal q = r = k, for (a).

For (c), the envelope is the representation's own amplitude, as prompt 18 and prompt 23 normalise
it:
- M (`fns.M`) for T;
- M·ω (`fns.omega`) for dT/dz.

This keeps (c) comparable with prompt 23's Q12 controls.

### A.3 The readings at each stop

**(a) f, the source spline.**
- The QuadSource is built and stored by production's code: `compute_quad_source` on
  `TkNumericIntegration` objects holding the production-level payload for that stop, then
  `QuadSource.store()` through a pass-through `ray`.
- Its spline is `QuadSource.functions.source`, `QuadSourceFunctions`' own.
- It is read at the region's nodes and log-midpoints, from the region's top down to the switch
  node (the largest grid node strictly below z_init).
- The figure is |spline − f(T_tight)| / envelope.
- Reported:
  - the worst over the region;
  - the worst over the last e-fold above the switch node (N ≥ N_sw − 1, with
    N = ln((1+z)k/H));
  - the spline-only part, against f from the production-level T;
  - the reference's own error, f(T_tightest) against f(T_tight).

**(b) T_num.**
- *The solver's own error* is taken at the numerical nodes from the top down to the switch node
  and `HANDOVER_OVERLAP_NODES` below it: production level against tight, in T and (1+z)T′, per
  envelope.
- *The consumer* is `TkSourceFunctions(model, k, numeric, WKB)`'s `T` and `dT_dz` on production's
  objects for that stop. It is read at the log-midpoints of the numerical intervals above the
  switch node, against tight.
- Each is given over the region and over its last e-fold. The spline-only part and the
  reference's own error are given beside.

**(c) The representation.**
- **The objects.** `Tk_WKB_payload` and `TkWKBIntegration` are driven as `te_prod.py` drives them,
  with the exit-time object of §A.1. They are matched at z_init to the production-level (T, T′)
  there, and sampled on `grid.truncate(z_init, keep="lower")`. They are read through
  `TkSourceFunctions`' `T_WKB`, `dT_WKB_dz`, `M` and `omega`.
- **The comparison** is with T_tight at the nodes and log-midpoints from the switch node down to
  the last node at or above z_e6.
- **The bar** is prompt 18 §5.3's: the worst |T_WKB − T_tight|/M is at most 10 × the worst
  |T_prod − T_tight|/M over the same samples. The same holds in dT/dz per M·ω.
- **K's own error.** K is re-solved at K_TOL = 1e-13 by `build_exact_phase` under
  `mock.patch.object(exact_phase, "K_TOL", 1e-13)`. That call is uncached, and the production
  solve is `cached_exact_phase`. The figures are:
  - |α_tight/α − 1| at the stop;
  - the relative difference of dlnM/dz there;
  - the change of R between the stop and z_e6, in radians.
- **K's 2θ admixture** is prompt 18 §6's self-fit (`fit_2theta`, degree 20, at least 33 points),
  taken on K's accepted step ends. These come from `integrate_kummer(..., record_steps=True)`,
  whose states must equal the solve's bit for bit.
  - **The stretch:** the step ends with floor ≤ t ≤ t_stop. The floor is K's start or the upper
    standoff edge of the highest declared point below the stop, whichever is higher. This is the
    part of K that carried its state to the stop with no restart.
  - **The window:** the stretch's step ends from the stop down, until the window holds
    **at least 4 cycles of θ and at least 33 points**. A stretch that cannot give that gives no
    figure, and its cycles are recorded with the reason.
  - The fit over the whole stretch is recorded beside, for the record only.
  - The admixture is reported beside max(δ_j, B):
    - δ_j is the spread of `solve_collocation` α at t_j over (24, 1e-10), (32, 1e-10) and
      (32, 1e-11) together with production's (24, 1e-11);
    - B = 10·max(KC_TOL, K_TOL).
  - **The basis for 4 cycles** was measured off the 50 k, before this file. Over a 1-cycle window
    the fit is degenerate: spurious figures of 1e-8 to 1e-6 on LambdaCDM 2e6, and up to 4.5 on
    QCD 3e7. Over 2 cycles the figures are about 1e-12 and 1e-8. Over 4 cycles or more they are
    3e-14 to 5e-14 and about 1e-10, and stable. On QCD the stops at x 5.8 and 9.1 have the
    declared point 8.64e11 just below them, so they give no figure, with that reason.
- **The match.** Piece 0's (B, δ), read at its anchor with the solve's (ω, dlnM/dz), reproduces
  (T, T′) at the stop. The figure is |ΔT|/amplitude and |ΔT′|/(amplitude·ω), with the piece count
  and `handover_continuity`.
- **The Liouville–Green diagnostic.** `has_WKB_violation`, `WKB_violation_z` and
  `WKB_violation_efolds_subh` are recorded.
- **compute()'s checks**, read directly without calling compute(): ω_eff² at z_init (compute
  would refuse a negative one) and the WKB criterion there.
- **On QCD.** Every declared point with today's stop < z < this stop and z ≥ z_e6 is newly in the
  WKB band. For each, the record holds:
  - its kind (discontinuity or not);
  - the worst (c) error on the interval holding it;
  - the worst (c) error over every interval above it (R1's ripple), with the solver's own error
    there.

**(d) The bridge.**
- At the switch node, Δx_T = k·(c_sτ(z_sw) − c_sτ(z_above)) on production's grid, and
  Δx_f = 2Δx_T: f is quadratic in T on the diagonal, so its phase runs at twice T's.
- On the fixture's uniform 100-per-decade grid at the same x_T, for b = 0 and 0.2:
  Δx_T = x_T·(1 − exp(−(p−1)·ln10/100)), with p = 1.5(1+w) and w = (1−b)/(3(1+b)). This is
  c_sτ ∝ (1+z)^{1−p} in a constant-w background.


### A.3a What prompt 28a adds at each point

Prompt 28's (a)–(d) are read once per point at the highest top that solves and covers it ((a), (b)
and (d) do not depend on the top: the numerical side is the same row). Added:

- **(c) at every top that solves and covers the point**, each with its own WKB object, consumer,
  match, Liouville–Green diagnostic, K error and admixture. The top that prompt 30 would set is the
  highest that solves; the others are its controls.
- **(c), split** (Q4; `d28a_prod.split_c`). At the nodes and log-midpoints of (c)'s set (the switch
  node down to the last node at or above z_e6), each part of the consumer is read against the
  representation evaluated directly: production's `_PieceBuilder` on the WKB object's own pieces
  (B, δ, c, R_anchor, H_anchor), with the exact phase read at the reading (`phase.read(z)`: α, R,
  ω, dlnM/dz from the solve's dense state). The parts:
  - `lnM`: |ln M_consumer − ln M_direct|, M_direct = `_PieceBuilder.amplitude(model, z, ω, H)`;
  - `dlnM`: |dlnM/dz_consumer − dlnM/dz_direct| / ω (the consumer splines (1+z) dlnM/dz; per ω
    so that it is on T′'s scale);
  - `phi`: |φ_consumer − φ_direct| in radians, φ_consumer = the piece's `PrimitivePhase.phi` in
    log(1+z), φ_direct = `_PieceBuilder.phi(R)`;
  - `omega`: |ω_consumer − ω_direct| / ω_direct;
  - `rep_T`, `rep_dT`: the representation evaluated directly, T_direct = M_direct sin θ with θ from
    `theta_exact` reduced by `reduce_exactly_mod_2pi`, and T′_direct = M_direct (dlnM/dz sin θ +
    ω cos θ), against T_tight, per M and per M·ω. This separates the representation's own error
    from the consumer's splines;
  - `ref_T`, `ref_dT`: the tightest against the tight reference on the same set.

  Each is given as the worst over the whole set, over **the first e-fold below the point**
  (N ≤ N_point + 1) and over **the rest**, on all samples and on the log-midpoints alone.
- **K against depth** (Q1; at each top): at N = 5.0, 4.75, …, down to the top, K's own error
  (prompt 28's `k_error`: |α_tight/α − 1|, dlnM/dz relative, R from there to z_e6), the 2θ
  admixture by prompt 28's window rule taken at that depth, α, and y = ln α at that depth.
  Prompt 28's per-point K error and admixture are also read at each point, at each top.
- **The change below z_e2** (Q1): at each raised top, α, R and dlnM/dz at every grid node from z_e2
  down to z_e6 against top 2: the count bit-identical, and the largest relative change in α and
  dlnM/dz and absolute change in R.
- **Density** (Q5; `d28a_prod.density`) **at every point** (a superset of Q5's three). The refined
  grid is production's grid plus, in each interval between consecutive grid nodes from
  z_lo = the numerical sample `HANDOVER_OVERLAP_NODES` below the switch node up to z_hi = the
  lowest grid node at least one e-fold above the switch node (N ≤ N_sw − 1), one node at the
  interval's log-midpoint (`REFINE` = 2). A new node within the exact phase's standoff of a
  declared point is dropped, and recorded. On the refined grid: production's call at production's
  tolerances (today's window), its replica, the numerical object with the point's (T, T′)
  unchanged, the QuadSource, the WKB object at the highest top, the consumer, and (a), (b) by
  prompt 28's `readings_a_b`. Recorded: the refined replica's samples equal to the refined call's;
  the refined samples at production's nodes equal to production's (bit for bit); whether the
  switch node moved. The movement Q5 asks for is the refined (a), (b) against the unrefined at the
  same point, beside the change of (a), (b) between neighbouring points.
- **compute()'s checks** at every point (§A.1).
- **Q2's uniformity** is read off the records: at each fixed N and each extremum label, x_T's
  spread over the 50 k (min, max, max/min).

### A.4 The controls (recorded, never judged)

- **Prompt 28's points at top 2**: at every one of prompt 28's 9 points per (model, k), the fields
  `d28a_prod.CONTROL_FIELDS` (z, x_T, N, T, T′, margin below z_e2, z_sw, Δx_T, (a)'s four figures,
  (b)'s six, (c)'s T, dT, own and ref figures and bar verdicts, K error, admixture, the match's
  B, δ and continuity, the Liouville–Green flag, ω_eff² at z_init) against prompt 28's record of
  the same cell (`t-stop-depth/out/run-prod/cells/`), bit for bit; and K's accepted steps.
  Basis: the inputs are unchanged (Gate: no production change between prompt 28's SHA and the
  dispatch SHA), and the cell imports prompt 28's code.
- Today's stop against `numeric_T_stop`, bit for bit.
- At the raised tops, the change at prompt 28's points (Q1's last part, Q7's second): (c) at tops
  1 and 0 against top 2 at the same point.


---

## B. Part B

### B.0 What prompt 28a changes in Part B

Prompt 28's §B.1 and §B.2 (copied below unchanged) hold, with these changes:
- **The depths and the top:** N ∈ {0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 3.5}, b ∈ {0, 0.2},
  the same 16 rungs; the fixture's exact phase at `TOP_EFOLDS = 0` (`d28a_cells.py --top 0`, by
  `d28a_common.top_efolds`). Where it does not solve at some (b, N), top 1 there, with the depths it
  cannot reach recorded. N = 2.25 and 3.5 are the controls.
- **Which cells run:** prompt 28's `objects_at` unchanged: E′, R and E′+i at every reached rung;
  E and R−i at `together` 980 and each shape's top reached rung; E at every rung at N = 3.5 (the
  oracles, once per b). Completeness and disjointness at `together` 980 at N = 0.5 and N = 2.25,
  both b (prompt 28a §2.3).
- **The exit-time objects** (`d28a_cells.FixtureExitTimes`). The fixture's stand-in `Exit` stores
  whole depths 1–6 from its closed form (1+z)^m = k/(H0 e^n). While a cell runs, prompt 28's swap
  of T's `Exit` wraps it in an object answering any other depth by the same closed form; depth 0
  equals the stand-in's own z_exit expression bit for bit. **`TOP_EFOLDS` is one constant read by
  both sectors' solves**, so at top 0 G's solve reads `z_exit_subh_e0` too; G's exit object
  (`gk_exact_phase_standin.Exit`) is given the same answer (`GK_ANSWERS = True`, recorded per
  cell). G's seed stays at `G_SEED_EFOLDS_SUBH`.

### B.1 The objects, the terms and the mapping (§2.3)

The objects, the five terms and the accessor mapping are prompt 25's, imported unchanged from
`docs/handover/residue-25/scripts/r25_cells.py` (SHA-256 b280e560…). Its `terms.md` is the
statement:

| object | construction |
|---|---|
| E | `Case(exact=True)` |
| R | `Case(exact=False)`: production's `TkWKBIntegration` rows from `realistic_producers.produce_T`, and `ProducerGk` or `BesselPhaseGk`. Production's seam |
| E′ | R with all five terms delegated |
| E′+i | R with every term but i delegated |
| R−i | R with term i delegated |

The terms are:
- `f`: `QuadSource.functions.source`;
- `Tnum`: `T.T` and `T.dT_dz`;
- `Tphase`: `T.phase` and `T.omega`;
- `Tamp`: `T.M` and `T.dlnM_dz`;
- `G`: `Gk.phase` and `Gk.sin_amplitude`.

`segment_for` is in no term: `HybridT.segment_for` returns the hybrid.

The only changes are the depth and b:
- `Case._fixtures` is seeded with `Fixture(w, k=kk, x_max=fixture_x_max(x_resp, kk, shape),
  efolds_subh=N)` for q and r;
- w = `w_of_b(b)`.

G's depth (`G_SEED_EFOLDS_SUBH`) is untouched.

**Which cells run.** For each (b, N), with b ∈ {0, 0.2} and N ∈ {2.25, 2.5, …, 4.0}, on A2's
`RUNS` with `REALISTIC_CEILING` (16 rungs):
- E′, R and E′+i (5) run at every rung;
- E and R−i (5) run at `together` 980 and at each shape's top reached rung;
- E also runs at every rung at N = 3.5 for each b, for the oracles.
- A cell above the ceiling is `not reached`. A rung the fixture's Liouville–Green region cannot
  reach is `not reachable`, with the assertion's numbers.

### B.2 The quantities and the additivity rule (prompt 25's, unchanged)

N = K·total/predicted. At b = 0, K = −9/8 and predicted is A2's `reference_of`: KT eq. (22) less
the head, between the code's limits. At b = 0.2:
- K = `kt_convention_norm(0.2)` = −1.194214876…;
- predicted = −(I_target − head)/k², with I_target `domenech.I_target` and the head 0 → x_min by
  `domenech.I_quadrature`;
- beside it, the target's O(1/x) error. It is measured at b = 0 on the same (u, v, x), as
  |I_target(b=0) − (9/8)·KT.I_RD|/|(9/8)·KT.I_RD|, and accompanied by the scale
  1/(c_s·min(u, v)·x).

Where that O(1/x) exceeds E's distance from the oracle, the report says so: it is the limit of the
instrument. The reference is common to a rung's cells, so it cancels in every difference.

| quantity | definition |
|---|---|
| residue | D = N_R − N_E′ |
| add-one | A_i = N_{E′+i} − N_E′ |
| remove-one | B_i = N_R − N_{R−i} |
| interactions | Σ A_i − D and Σ B_i − D |
| geometry control | N_E′ − N_E |

- **Errors.** Each quantity carries the sum of its cells' declared errors, |N|·declared per cell,
  with declared = max(total_abserr, REF_RTOL·(|numeric_quad| + |WKB_Levin|))/|total|.
- **Additivity.** A rung where |Σ A_i − D| or |Σ B_i − D| exceeds the largest |A_i| is **not
  additive at that rung**. No per-term attribution is given there without saying so. There is no
  other threshold.
- **Missing cells.** A rung missing a cell gives only the quantities whose cells exist, and no
  additivity verdict.
- **Completeness and disjointness** are proven as prompt 25 proved them, bit for bit, at
  `together` 980 at N = 2.25 and N = 4.0, at both b.

### B.3 The expectations, each with its basis (fixed here)

1. **At `TOP_EFOLDS = 2`, Part B's cells at N = 2.25 and 3.5 equal prompt 28's checkpoint bit for
   bit** (`t-stop-depth/out/run-fixture/`), in `total`, `total_abserr`, `numeric_quad` and
   `WKB_Levin`. Taken in the §2.5 checks at `together` 980 and 1e8, at both b.
   - *Basis:* at top 2 the harness is prompt 28's, imported and hash-checked; no production change
     since prompt 28's SHA (Gate); and off the ladder, together 300, b = 0, N = 2.25, R equalled
     prompt 28's off-ladder record bit for bit.
   - **At top 0 the same cells are expected to equal the top-2 cells bit for bit** at N ≥ 2.
     *Basis:* Part A found α, R and dlnM/dz bit-identical below z_e2 at tops 1 and 0 on every k
     tested, and a point at N ≥ 2 reads the phase only at and below itself; off the ladder the
     N = 2.25 cell at top 0 equalled top 2's in every value. The run's cells at 2.25 and 3.5 (top 0)
     against prompt 28's checkpoint are that test, at every rung.
2. **`Tphase` and `Tamp` stay below prompt 25's levels** at every depth, both b, in A_i and B_i:
   L_phase = 1.5e-7 and L_amp = 1.7e-8 of the rung's scale S_N, verdicts as prompt 25's terms §2
   defines them. These are prompt 25's levels, kept, and not re-derived after any cell runs.
   - *Basis:* prompt 25's carry of the producer's measured per-row errors.
   - **Beside it, a prediction from prompt 28's growth** (T-STOP-DEPTH.md Q6): `Tphase`'s largest
     grew by 20 at b = 0 and by 80 at b = 0.2 from N = 3.5 to 2.25, about x_T^−2.4 and x_T^−3.5. If
     that continues, `Tphase` reaches L_phase near **N ≈ 0.9 at b = 0** and **N ≈ 1.2 at
     b = 0.2**, and the expectation fails at the depths above those. `Tamp` (×2.5 and ×16 over
     the same range, about x_T^−0.7 and x_T^−2.2, at most 0.012 of L_amp at 2.25) would stay below
     at every depth of the ladder at b = 0, and at b = 0.2 reach L_amp only near N ≈ 0.3 (if that
     0.012 is b = 0.2's), above the ladder's shallowest depth. Both are predictions to test, not models to fit.
3. **A_i = B_i within the declared errors** wherever both are computed:
   |A_i − B_i| ≤ err(A_i) + err(B_i). *Basis:* every hybrid is consistent, as prompts 25 and 28
   found.
4. **f and Tnum scale as x_T⁴ at fixed density** (prompt 28's expectation 4, kept): at fixed
   (b, shape, rung), |A_f| and |A_Tnum| fall with N as (x_T(N)/x_T(2.25))⁴: 0.37 at N = 2.0, 0.05 at
   1.5, 6.7e-3 at 1.0, 9.1e-4 at 0.5 (b = 0), until each reaches its floor (the declared error or
   E′'s |N_E′ − N_E|). *Basis:* as prompt 28's; prompt 28 measured median |D| falling by 100 (b = 0)
   and 45 (b = 0.2) from 3.5 to 2.25, about x_T^3.7 and x_T^3.0.
5. **Where |D| is least** (Q6), a prediction: where the falling `f`/`Tnum` part of |D| meets the
   rising `Tphase`. With prompt 28's measured slopes (item 4's x_T^3.7 and x_T^3.0 from median |D|
   7.77e-7 and 3.13e-7 at 2.25; item 2's `Tphase` from 5.8e-9 and 3.9e-9 of S_N), the two meet
   near **N ≈ 1.45 at b = 0 and N ≈ 1.55 at b = 0.2**; a floor (declared errors) reached first would
   move the least |D| deeper, to where the floor is reached.
6. **Every Filon reference call is honest** by B2-AT-HEAD §7.2's rule (prompt 28's expectation 5,
   kept): R's four `G±q±r` calls at `together` 980, at the shallowest N reached and at the N of
   least median |D| (N = 1.0 if that is 2.25 or deeper), both b: 16 calls. *Basis:* prompts 25 and
   28 found them honest at N = 3.5, 2.25 and 4.0.

### B.4 Part A's expectations, each with its basis

1. **Top 2 reproduces prompt 28** (§A.4) bit for bit at prompt 28's 9 points, at all 100 cells.
   *Basis:* §A.4; and the four off-list cells did.
2. **The exact phase solves at tops 1 and 0 at every k on both models.** *Basis:* it did at the
   four off-list k, with K's own error at the top ≤ 6e-13 and K's accepted steps rising 5–84% from
   top 2 to top 0 (536 → 967 on LambdaCDM 2e6; 611 → 1123, 1319 → 1897 and 9209 → 9691 on QCD 2e5,
   3e7 and 2.5e8). A top that raises is a finding
   (Q1), not a stop.
3. **Nothing below z_e2 changes** when the top is raised: α, R, dlnM/dz bit-identical at every node
   from z_e2 to z_e6. *Basis:* the off-list cells; the junction is at z_e5, and the K solve from
   the junction upward is the same integration until it passes z_e2 (the IVP runs upward; the top
   only lengthens it). This is a prediction about production's code that the run tests.
4. **K's 2θ admixture grows towards horizon crossing.** *Basis:* off the list, from ~4e-14 at
   N ≥ 1.5 to 3.6e-13 at N = 1, 4.9e-11 at 0.5 and 1.3e-9 at 0 (LambdaCDM 2e6), and 5.8e-4 on QCD
   2.5e8 at N ≤ 0.5.
5. **The crossing** (Q4), a prediction. *The numerical side*: prompt 28 found (b)'s consumer
   falling roughly as 9e-7 (x_T/5.76)^5.1 in T on LambdaCDM. *The representation side*: (c) in T
   about 1.5e-9 of M on LambdaCDM (prompt 23's Q12 1.45e-9; prompt 28's 1–2e-9), flat in depth until
   K's 2θ admixture (item 4) or the spline of a shortened first piece grows. Equating them gives
   **x_T ≈ 1.7, N ≈ 1.1 in T** on LambdaCDM; in dT/dz, where (c) is several times larger,
   **N ≈ 1.3**. On QCD at the k where (c) at today's stop already exceeds (b) (prompt 23's
   1.39e-4), **no crossing below today's stop** is expected there: "not established" at those k.
   A numerical floor (seen at 3.4e-9 off the list) stops the numerical side falling, and would move
   the crossing deeper.

---

## C. The criteria of Q8 (fixed here, before any cell runs)

**Labels.** A point is identified across k by its label: `N=<n>` for a fixed depth, and `min#j` or
`max#j` for the j-th minimum or maximum counted from the shallowest below the highest solving top
(`min#1` is D9's minimum #1, x_T ≈ 5.8; `max#2` is today's stop, x_T ≈ 15.5). Labels are ordered
shallow to deep by their median N over the k where they exist.

**The quantities**, per (model, k, label), all read from the cell records:
- the numerical side: E_num^T = (b)'s consumer T (`b.consumer.T.value`) and E_num^dT = (b)'s
  consumer dT/dz (`b.consumer.dT.value`), worst over the region, per prompt 28's envelope; and
  E_f = (a)'s figure (`a.err.value`);
- the representation side: E_rep^T = (c)'s T (`c.T.value`) and E_rep^dT = (c)'s dT/dz
  (`c.dT.value`), worst from the point down to z_e6, per M and M·ω; and (c)'s bar verdicts
  `c.holds_T`, `c.holds_dT`. (c) is taken **at the highest top that solves and covers the point**:
  the top prompt 30 would set.
- Both sides are relative to T's own local amplitude; they are compared as prompt 28 compared them.

**The criteria.** Each picks one label per model (Q8-e one N per b), mechanically:
- **Q8-a (the bar).** The shallowest label at which the number of k where (c) holds prompt 18's bar
  in both T and dT/dz is no fewer than at today's stop (`max#2`).
- **Q8-b (minimax of the consumers).** The label minimising the median over k of
  S = max(E_num^T, E_num^dT, E_rep^T, E_rep^dT). The maximum over k of S is given beside. A tie
  goes to the shallower.
- **Q8-c (minimax with f).** As Q8-b, with S_f = max(S, E_f).
- **Q8-d (the crossing).** The shallowest label P such that at P and at every deeper label,
  median_k E_rep^X ≤ median_k E_num^X for both X = T and X = dT. If there is none, "not
  established". Q4's crossing per k (the first label, going shallower from z_e4, at which
  E_rep^X > E_num^X) is given beside, per X.
- **Q8-e (the fixture).** Per b, the N of least median over the reached rungs of |D|/S_N, with the
  term that bounds |D| there (the largest |A_i|) and the term that grows above it. Its model point
  is the label `N=<that N>`, with the nearest extremum label beside, by x_T.

For each, the record gives the point it picks on each model (on each b), with that point's figures
from Q3–Q6. **None is preferred here**; the user chooses (§3.3).

**Q5's three points**, per model: `max#2` (today's), `min#1`, and Q8-d's point (where it is "not
established", the shallowest label at which median_k E_rep^X ≤ median_k E_num^X for both X, and if
there is none, the shallowest label measured). Density is read at every point, so the three are
tabulated from records that exist for all.

---

## D. The projections (§2.4 item 5)

Timed at the dispatch SHA on this host (Mac Studio, 10 cores), `OMP_NUM_THREADS=1`, two cells at
once unless said. Load average at the time 3–5 (the host's own background work).

**place-prod (Part A, 100 cells).**
- Off-list cells, as driver or cell wall, against prompt 28's driver wall at the nearest of
  production's k (`t-stop-depth/out/run-prod/checkpoint.jsonl`):

  | cell | 28a | 28 (nearest k) | ratio |
  |---|---|---|---|
  | LambdaCDM 2e6 | 26.1 s (driver) | 8.0–8.4 s | 3.3 |
  | QCD 2e5 | 139.0 s (driver) | 20 s (28's own off-list) | 7.0 |
  | QCD 3e7 | 205 s (cell) | 31 s (28's own off-list) | 6.6 |
  | QCD 2.5e8 | 602 s (cell) | 71 s (28's own off-list) | 8.5 |

  The QCD 2.5e8 cell's 600 s: 196 s in the tops (three solves, three K-tight re-solves, K's steps
  and the admixture at 13–21 depths per top), 393 s in the 24 points (about 20 s each with density).
- Applied to prompt 28's 100 recorded cell walls (LambdaCDM 415 s, QCD 1,706 s), the QCD ratio
  piecewise linear in log k between the timed k: LambdaCDM about 1,350 s, QCD about 12,300 s.
- **Projection about 13,700 s of cell time, about 1.9 h at two at once.** The largest cell about
  670 s, inside the 1 h budget. **High case about 5.7 h**, three times that.

**place-fixture (Part B).**
- 18 (b, N) × (16 rungs × 7 + 4 × 6) = 2,448 cells, plus 2 × 12 extra E cells at N = 3.5:
  **2,472 cells** if every rung is reachable at every N.
- Prompt 28's run: 104,589 s of cell time for 2,200 cells (14.7 h elapsed); per (b, N) about
  3,400 s at b = 0 and 4,500 s at b = 0.2, except (b = 0, N = 3.0) at 50,963 s (10 cells over the
  1 h budget).
- The depth's cost, from R at `together` 300 off the ladder at top 0 (this host, against N = 2.25's
  23.4 s at b = 0 and 28.9 s at b = 0.2): b = 0, N = 0.5 ×1.44, 0.75 ×1.47, 1.25 ×1.07; b = 0.2,
  N = 0.5 ×1.66. E′ at N = 0.5: 4.4 s. Top 0 against top 2 at N = 2.25: 23.4 s and 23.9 s. This
  host ran prompt 28's N = 2.25 R cell in 23.4–23.9 s against the laptop's 24.7 s.
- Factors interpolated over N (b = 0: 1.44, 1.47, 1.25, 1.07, 1.05, 1.03, 1.0, 1.0; b = 0.2: 1.66,
  1.70, 1.38, 1.10, 1.06, 1.03, 1.0, 1.0) on prompt 28's per-(b, N) cost at 2.25, plus its cost at
  3.5: b = 0 about 34,800 s, b = 0.2 about 49,000 s.
- **Projection about 84,000 s of cell time, about 11.6 h at two at once. High case about 35 h**,
  three times that (prompt 28's run took 1.5 times its projection, from one (b, N) whose cells hit
  the budget).
- The §2.5 checks before it are timed when they are written, after Part A's launch.

**refs (16 Filon calls).**
- Prompt 28's 16 calls (64 readings) took 56 minutes elapsed (2026-12-20 08:19 → 09:15).
- **Projection about 1 h.** Re-timed on one off-ladder call before that run's launch.
