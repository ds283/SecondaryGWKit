# Prompt 28: the definitions, the terms, the expectations and the projections (§1.3, §2.3, §2.4)

This file is written last before Part A's launch. It comes after the scripts and after their
tests, and before any stop of Part A at one of production's 50 k and any cell of Part B's ladder.
Nothing here is edited after a run's cell has been seen. Its mtime, compared with each manifest's,
is the evidence that the terms were fixed first.

**What had been seen when this was written (tests only: off the 50 k, off the ladder).**

- **Part A**, on k not among the 50:
  - LambdaCDM k = 2e6;
  - QCD k = 2e5, 3e7 and 2.5e8.

  Through `d28_prod.py --offlist` and `d28_prod_driver.py --out-dir`
  (`var/handover-28/offlist/`). Every stop of each was `ok`:
  - 4 maxima and 5 minima per k, from x_T ≈ 5.8 to 31.3;
  - the replica equal to the production call at all three levels;
  - today's stop equal to `numeric_T_stop` bit for bit, and to prompt 17's printed LambdaCDM
    x_T 15.5146.

  Earlier, the same k with the prompt's min(z_e3, z_init) gave the guard refusal reported to the
  user (§A.1).
- **Part B**, off the ladder, at `together` x_resp = 300 and 3e7 only, never at a rung (scripts
  `d28_cells.py --offladder`, `var/handover-28/offladder/`):
  - N ∈ {2.25, 4.0}, both b;
  - the objects E, R, E′, E′+Tnum and R−G at 300, and R, E′ and R−f at 3e7.

  Every cell was `ok`. The recorded x_T are as §2.2 gives them: 5.48 and 31.52 at b = 0, and 5.37
  and 30.89 at b = 0.2. These cells timed the projection (§C). Their values set nothing below.

The scripts are `var/handover-28/scripts/`: `d28_common.py`, `d28_prod.py`, `d28_prod_driver.py`,
`d28_prod_launch.py` and `d28_cells.py`. Each record carries their SHA-256.

---

## A. Part A

### A.1 The stops, and the exit-time object

- **The maxima** come by production's route. `numeric_with_phase_cut` (undecorated) is called at
  production's tolerances with `stop_search_window_z_begin` at z_e2. The next window starts a
  quarter cycle of T's phase below the stop found: Δz = (π/2)/ω_eff(z_stop) (`QUARTER_CYCLE`).
  The walk ends at the first stop below z_e4.
- **Today's stop** is the first maximum below z_e3, from today's window [z_e3, z_e6]. It is
  production's stop. It replaces the walk's maximum at the same place, and the two are recorded
  beside each other.
- **The minima** are labelled "not reachable by today's search":
  - found by `find_phase_extremum` on −T over the tight level's dense solution, walked the same
    way;
  - their (T, T') are the production level's dense solution at the root;
  - their z is formed as main.py forms z_init, z_exit − (z_exit − z_root);
  - the payload is the production call's, with the stop fields replaced.
- **The dense solution** is the `Replica`: the same `solve_ivp` (DOP853) call, or
  `_solve_segmented` on QCD, with production's RHS, arguments, t_eval and terminal event, and
  `dense_output=True`. It is used only where its samples equal the production call's bit for bit,
  and where `find_phase_extremum` on it reproduces the production call's stop bit for bit.
- **The exit-time object** (§0.1), as the user decided it on 2026-12-18 ("Go with
  `max(z_e3, z_init)`, then. That seems harmless to me."):
  - every attribute is the real `wavenumber_exit_time`'s, except
    z_exit_subh_e3 = max(z_e3, z_init);
  - at or below z_e3 it is z_e3 exactly.
  - Basis: the prompt's min(z_e3, z_init) left the guard at `TkWKBIntegration.py:522` refusing
    both stops above z_e3 (LambdaCDM k = 2e6, x_T 5.76 and 9.10), and max admits them.
  - Part B uses the same object through an in-process swap of `tk_exact_phase_standin.Exit`
    (`mock.patch.object`). No file is changed. The user allowed it on 2026-12-18.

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

### A.4 The controls (recorded, never judged)

- Today's stop against `numeric_T_stop`, bit for bit, and against prompt 17:
  - its json, at full precision, where the k is there;
  - its table to the printed figures: QCD's rows, and LambdaCDM's x_T = 15.5146.
- (c) at today's stop against prompt 23's Q12:
  - LambdaCDM T: 1.45e-9 of M;
  - QCD: 1.391e-4 (T) and 2.342e-4 (dT/dz).
- (a) at today's stop against `[06-…]`'s real-row 1.4e-5 to 1.4e-4. That figure was taken on the
  superseded grid, so it is context only.

---

## B. Part B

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

1. **At N = 3.5, b = 0, E′ and R equal prompt 25's checkpoint bit for bit**, in `total`,
   `total_abserr`, `numeric_quad` and `WKB_Levin`, at every rung.
   - *Basis:* at N = 3.5 and b = 0 the harness is prompt 25's. The seeding is identical
     (`efolds_subh` = 3.5 is `Fixture`'s default), and §0.1's exit-time object is z_e3 exactly at
     and below z_e3. Any difference is attributed to a named commit since `fa91dc6a8`, or reported.
2. **`Tphase` and `Tamp` stay below prompt 25's levels** at every depth, both b, in A_i and B_i:
   - L_phase = 1.5e-7 and L_amp = 1.7e-8, each as a fraction of the rung's scale S_N;
   - the verdicts below / above / undecided are as prompt 25's terms §2 defines them.
   - *Basis:* prompt 25's carry of the producer's measured per-row errors, kept and not
     re-derived. The producer and its tables do not change with N or b. Only the row's start
     moves.
3. **A_i = B_i within the declared errors** wherever both are computed:
   |A_i − B_i| ≤ err(A_i) + err(B_i).
   - *Basis:* every hybrid is consistent, as prompt 25 found at N = 3.5.
4. **f and Tnum scale as x_T⁴ at fixed density.**
   - The prediction: at fixed (b, shape, rung), |A_f| and |A_Tnum| grow with N as
     (x_T(N)/x_T(3.5))⁴. This is a factor of about 6.7e-3 at N = 2.25 and about 7.4 at N = 4.0
     at b = 0.
   - *Basis:* a cubic spline's interior error on a fixed density in log(1+z) scales as the fourth
     power of the radians per interval. The radians per interval at the switch node are
     proportional to x_T (§A.3 (d)), and the spline-limited part of each term sits at the bottom
     of the smooth region.
   - This is a prediction to test, not a model to fit. Where it fails, the record says where, and
     by how much.
   - It is not expected where a term sits at its numerical floor: the declared error, or E′'s
     own |N_E′ − N_E|.
5. **Every Filon reference call is honest** by B2-AT-HEAD §7.2's rule, on the call's `raw_value`
   and `raw_abserr`. These are R's four `G±q±r` calls at `together` 980, at N = 2.25 and 4.0, both
   b: 16 calls.
   - honest: |value − ref| + scatter ≤ abserr;
   - dishonest: |value − ref| − scatter > abserr;
   - between: otherwise.
   - A dishonest call is reported with its ratio, and is not a stop.
   - *Basis:* prompt 25 §8.6 found R's declared errors honest at N = 3.5.

---

## C. The projections (§2.4 item 4)

All timings were taken at the dispatch SHA on the laptop, two cells at once, with
`OMP_NUM_THREADS=1`.

**depth-prod (Part A, 100 cells).**
- Timed off-list cells, as driver wall:
  - LambdaCDM 2e6: 8 s;
  - QCD 2e5: 20 s;
  - QCD 3e7: 31 s;
  - QCD 2.5e8: 71 s. QCD's cost rises with k, steeply above 3e7.
- Taken piecewise in log k over the 50:
  - LambdaCDM about 400–600 s;
  - QCD about 1,600 s.
- **Projection about 2,100 s of cell time, about 0.3 h at two at once. High case about 1 h**,
  three times that.

**depth-fixture (Part B).**
- 16 (b, N) × (16 rungs × 7 + 4 × 6) = 2,176 cells, plus 2 × 12 extra E cells at N = 3.5:
  **2,200 cells**.
- *At b = 0:* prompt 25's ladder at N = 3.5 took 4,545 s of driver wall for 208 cells, 21.9 s a
  cell. The 16 off-ladder cells here at b = 0 took 15.2 s a cell on average. N moves R's cost by
  under a factor of 1.6 (R at 300: 23.7 s at N = 2.25 and 15.5 s at 4.0).
- *At b = 0.2:* the same 16 objects and points took 29.0 s a cell, 1.9 times b = 0's.
- **Projection:** 1,100 cells × 21.9 s + 1,100 × 1.9 × 21.9 s ≈ 70,000 s of cell time, about
  **9.7 h** at two at once. **High case about 29 h**, three times that, for the high rungs' tails
  (prompt 25's slowest cell was 51 s).

**refs (16 Filon calls).**
- Prompt 25's four calls at 980 took 767 s, so 16 calls would take about 3,070 s, **about 0.9 h**
  serial.
- This figure was not timed at this SHA: the refs scripts are not yet written. It is re-timed on
  one off-ladder call before that run's launch.
