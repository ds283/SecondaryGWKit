# Prompt 29a: the definitions, the criteria, the rules and the expectations

Written on the Mac Studio on 2027-01-01, at the dispatch SHA `d008e9732421add3024273322305c5f8e7725cd1`, before any cell of Part A ran on production's k and before any call of Part C was made.
Nothing in it is edited after a result is seen. What has to be added later is a dated file beside it, `terms-addition-N.md`, older than the run it governs.

**Seen when this was written.**
- Part A, off the 50 k only: LambdaCDM 2e6, `QCD_Cosmology` 3e7, `QCD_Consistent` 2e5 and 3e7 (`offlist/A_*.json`), and prompt 29a's own section 0.2. On `QCD_Consistent` 3e7 and `QCD_Cosmology` 3e7 the spline of f
  is worst, at most depths, at z = 3.3e15, in the first intervals of the numerical T.
- Part B's count, whole, on the three cosmologies (`out/count/`), and the sample that the rule of section D draws from it. Seeing that draw led to one change of the rule, made here before any call was made: "a different triangle" is judged on the wavenumbers in the group, since the first draw took the same `G+r` point four times.
- Part C: the route's check against five stored rows (section E.4), and no reference on any production triple.

`QCD_Consistent` and `QCD_Cosmology` are written in full. In the text copied from prompt 28a, "QCD" is `QCD_Cosmology`.

---

## A. Part A: the readings, copied from prompt 28a

From `docs/handover/t-hand-over-place/out/state/terms.md` (SHA-256 `fc938b978520816391e9c0aaab2c30c0aadd2c41e7f48293fda3ce017de21035`), unchanged. They hold on all three cosmologies. In 28a's text "stop" reads "point".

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

**The split of (c)** (28a's §A.3a)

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

### A.5 What 29a adds to the readings

- **The cells.** `QCD_Consistent` and `QCD_Cosmology` at production's 50 k; LambdaCDM at k index 0, 12, 25, 37 and 49 of the same list (1e5 and 3e8/Mpc are the ends). `a29a_cell.py` calls `d28a_prod.run_cell`, unedited.
- **The fine scan** (Q3), on the two QCD cosmologies: eight depths at (j + 1/2)/8 of the one source-grid interval that holds N = 1.5, in log(1+z); and N = 1.275, 1.300, ..., 1.725 (18 values; 1.25, 1.5 and 1.75 are 28a's). A depth is rounded to
  five decimals. At these 26, 28a's reading on a refined grid is not taken. Each point's place in its own interval is recorded as the fraction of the interval, in log(1+z), from the node above.
- **Bands of redshift** (Q5, Q6). Every row behind a worst error is kept (`*.rows.npz`), so any band can be read.
- **The split splines** (Q6), on `QCD_Cosmology` alone: f, T and dT/dz splined by the same `make_interp_spline` on the same samples, piece by piece between the cosmology's declared points. At a reading in an interval that holds a point, the piece on the reading's own side
  is extended to it. A piece of fewer than four samples takes the degree its samples allow.

---

## B. The criteria, copied from prompt 28a

Q8-e is the fixture's and is not run again: 28a's pick, N = 0.75 at both b, is quoted as the fixture's.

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

**In 29a.** "QCD" in the criteria's text is either QCD cosmology, each by itself. The labels are 28a's 24 points. The fine scan's depths are not labels: they enter Q3 only, so that a pick is comparable with 28a's.

### B.1 What "1.5 stands" is read from (Q2)

No threshold is set here; the user decides. For `QCD_Consistent`, and for `QCD_Cosmology` beside it:
1. each criterion's pick, and the cost at 1.5 against it: S and S_f at 1.5 over the same at the pick, in the median over k, and at the worst k (the largest over k at 1.5 over the largest at the pick; and the largest over k of the ratio at one k);
2. how flat the criterion is: every label whose median S, or S_f, is within 10 % and within a factor of 2 of the least;
3. Q3's spread: at each k the largest over the least, over the eight depths in the interval and over the wider scan (N = 1.25 to 1.75), of E_rep^dT, E_rep^T, S and S_f; where 1.5's own value lies among the wider scan's (its rank, and its ratio to the scan's median);
4. the gain on today's stop: each median and largest at `max#2` over the same at 1.5;
5. where omega_eff^2 < 0 at some k, the pick is marked: production's constructor refuses it there.

**A candidate depth** is any pick of Q8-a to Q8-d on `QCD_Consistent` other than 1.5 at which omega_eff^2 > 0 at all 50 k. Part B is counted there too. A pick where it is negative is reported, with that reason, and is not counted.

### B.2 Q4, Q5 and Q6

- **Q4.** E_f, E_num and E_rep at 1.5, k by k, on the two QCD cosmologies. Where `QCD_Cosmology`'s is the larger by more than 1.5 times, the cause is a declared point if (i) the worst reading lies in an interval that holds a point, or within three intervals of one; or (ii) it lies above a
  discontinuity of H on the phase side, and the same k on `QCD_Consistent`, over the same redshifts, errs by less than half as much. Otherwise the cause is "not a point" and the place is given.
- **Q5, the ripple.** On `QCD_Cosmology`, reading (c) in the intervals wholly above the declared discontinuity nearest 8.64e11, per M and per M omega, its largest over the 50 k, at today's stop and at N = 1.5. Before: the same intervals in 28a's kept cells
  (`var/runs/handover-28a-place-prod-20261220T234518/cells/`), which hold the old sound speed. `QCD_Consistent`: the same redshifts.
- **Q6, the floor.** At each k, the place of the worst reading of f's spline, and of the consumer's dT/dz, at N = 1.5 and at the shallowest label, put in the first class it fits:
  *a declared point* (within three source-grid intervals of one); *the start* (within half an e-fold, in log(1+z), of the numerical T's first sample); *the hand-over* (within one e-fold above the switch node); *the crossover* (photon temperature between 0.05 and 0.5 GeV); else *elsewhere*, with its z.

---

## C. Part B: the count

`b29a_k.py` and `b29a_count.py` say how. In short: a **point** is a root of a group's rate, from the exact phases, inside a Levin sub-interval; a **call** is one group of one sub-interval of one (k, q, r, z_r). A **near-miss** is a minimum of |rate| inside a sub-interval that
does not cross zero. Its Airy parameter is the integrator's own, |rate|^(3/2)/sqrt(|rate''|/2), and the integrator treats one below 4 as a point. **Just outside**: at a switch node where the rate is heading for a zero beyond the sub-interval's end, at less than 10 rad by its slope.

**What was seen.** This section was written with Part B's counts in hand; its tests were fixed in `b29a_tables.py` before that script was run.

**Early and late** are divided at z = 1e5 if that lies in the widest empty stretch, in log z, of the `G+q+r` points at the new place; otherwise in that stretch.

**What makes a late point** (a reading to be tested, not a finding). Once all three waves are deep inside the horizon, G's rate is k dtau/dlog(1+z) and T's is its wavenumber times c_s times the same, so the rate of `G+q+r` is zero where c_s(z) = k/(q + r).
In radiation c_s is 1/sqrt(3). As matter takes over it falls to zero. So a triangle with k < c_s (q + r) in radiation has one late point, where c_s has fallen to k/(q + r), wherever the hand-overs are, as long as that is above the lowest response; one with k > c_s (q + r) has none.
Tests: (i) at each late point, c_s (q + r)/k - 1, which the reading makes small; (ii) the triangles with a late point are those with k/(q + r) between c_s at the lowest response and c_s in late radiation, by name and not only by number; (iii) the late list is the same today and at the new place.
The same equation can hold where c_s dips: at the QCD transition and at electron-positron annihilation, on the two QCD cosmologies. Such a point is called a *dip* point if |c_s (q + r)/k - 1| < 0.02 there, and a *hand-over* point otherwise, in which T's rate is held back because it is near its horizon crossing.
The divide between early and late stays the gap's.

---

## D. Part C: the sample

Drawn by `c29a_list.py` from Part B's list at the **new** place, by this rule, before any call is made. One cosmology at a time. Lists are sorted by (k, q, r) unless said. "Spread in k over n" takes the places floor((j + 1/2) m / n), j = 0..n-1, of a list of m sorted by k.

| class | calls | rule |
|---|---|---|
| early | 8 | triangles with a gained early `G+q+r` point (a point at the new place with none of the same group within 1e-6 in log(1+z) today) that hold one early point only. Cut by k into four equal groups; from each, the point whose shallower leg (the smaller of N_q and N_r) is shallowest and the one where it is deepest |
| partial | 6 | triangles with a gained point of `G+r` or `G+q`, spread in k over 6 |
| several | 8 | pairs of neighbouring points of one group in one sub-interval, no declared point between: the four least apart in phase, each of a different triangle; then four spread over the rest, sorted by the phase between |
| near an end | 4 | the points nearest in phase to an end of their sub-interval, the ends being the switch nodes, the crossover, a declared point, or the response itself, each of a different triangle |
| near-miss | 4 | the minima of least |rate|, each of a different triangle, in triangles with no point of that group in that sub-interval |
| late | 6 | the late `G+q+r` points, spread in k over 6 |
| none | 4 | for the 1st, 3rd, 5th and 7th of the early class: the same q, r, response and group, at the nearest other k (by its place in the list, the smaller k first) whose `G+q+r` call has no point and whose triangle closes |

**The response.** Within a class the calls alternate: *near*, the first consumed response later than the point (than the later of the two, for a pair) whose row holds the call; *far*, the consumed response nearest halfway, in log(1+z), from the point to the lowest response. The first is near.
A point nearest to an end that is its response has that response. A call already drawn is passed over for the next in the list, and so is one whose group's own wavenumbers a call of the same class already has ("a different triangle" means this: a `G+r` point is the same point at every q). A class with fewer members than asked is taken whole. On LambdaCDM the class is drawn if it has such pairs, and it has (an early and a late point in one call).

### D.1 The reference and the score (prompt 29's additions 3 and 4)

- **Readings.** Four, by route B of `tools/filon_reference.py` on the call's own knots: QAWO and FCC at resolutions 1 and 2. The reference is FCC at 2.
- **Long calls** (not in prompt 29's rule). The QAWO rule works on panels of at most 4,096 rad (1,024 at resolution 2), so its cost grows with the phase the call turns through; the FCC rule's does not. Late in the history a call turns by 1e8 to 1e12 rad and the QAWO readings would not finish.
  A call that turns by more than 1e7 rad has in their place the two FCC readings again with every segment halved, over the whole call, and QAWO at 1 and 2 on each stretch. Such a call is marked *long* wherever it is reported: its reference has two rules round the points and one rule elsewhere.
- **Edges added** (not in prompt 29's rule). Late in the history one source interval turns by 1e6 rad and more, and the tool would integrate the segment that holds the root on panels of a few rad. Where a root's segment or a neighbour turns by more than 2,000 rad from the root, edges are added at the root +- h 1.8^n, h being 10 rad from the root, out to three segments. Every knot stays an edge, and all four readings use the same edges.
- **The stretch.** The six segments of those edges either side of each root of the consumed rate (for a near-miss, of its nearest approach), stretches that meet made one, integrated alone three ways: FCC at 2 on the edges; the same with every segment halved; a composite Gauss-Legendre rule on the captured amplitude and phase as they are, on panels of 2 and of 1 rad.
- **The reference's own error**, e_ref: the largest of the scatter of the four readings, the fit noise (1 sigma, FCC at 2), and the stretch's two differences from its first value (three, with QAWO's, for a long call). Where a call has more than one stretch, each difference is summed over them.
- **The score.** err = |value - reference|, and a the declared error, both before the factor (1 + z_r):
  *confirmed* if err + e_ref <= a; *missed* if err - e_ref > a; *undecided* otherwise. For an undecided call: how far e_ref would have to fall. The verdict with the scatter alone is given beside.
- **Q9.** The integrator's located points against Part B's, by redshift, to 1e-3 in log(1+z): any that one has and the other lacks is reported by itself. The roots of the consumed rate are found a third way, on 32 points in every segment.
- **Q11.** err times (1 + z_r) over |total|, for every call, and for a miss the same triple, response and group at the other depths of T that Part A read.
- **Q12.** Evaluations and seconds of the call and of the row, at the new place and at today's.

---

## E. The controls and the expectations, each with its basis

1. **The five LambdaCDM cells equal 28a's, value for value.** Basis: the plan check at 1e5; off the list, 2e6 is equal in 45,281 values (`a29a_same.py`). A difference stops the run.
2. **Today's stop equals `numeric_T_stop` bit for bit** at every cell. Basis: 28a's 100 of 100.
3. **The exact phase solves** for T at top 1 on both QCD cosmologies and for G at 0. Basis: the plan check, 50 of 50.
4. **Part C's route is production's.** Shown before the sample is drawn: five stored rows, on all three cosmologies, whole, mixed and with q unequal to r, have the same `total`, `total_abserr` and every group's value and error, bit for bit (`offlist/route/`).
5. **Q5's factor of about six.** Basis: README section 3: ln c_s steps by 2.3e-3 at the discontinuity at the new sound speed, against 3.8e-4, if the ripple follows it. So about 1e-3 against 1.5e-4 at k = 3e8.
6. **On `QCD_Consistent` no ripple** above 8.64e11: it declares no point. So E_rep there is LambdaCDM's in kind, 1e-9 in T and below 1e-7 in dT/dz at N = 1.5 (28a, table A.4), except where the crossover raises it.
7. **The counts of section 0.3.** Part B was finished before this was written, so this is not a prediction; the record compares them.
8. **Errors over declared at most about 0.007.** Basis: prompt 29, 36 calls on the constant-b fixture. A production call differs: its phases are splined through a grid with features, and far responses have phases of 1e6 rad and more, where the declared error is set by the phase's rounding.
9. **The integrator locates every point with an Airy pair parameter that its scan resolves**: its scan is 4,097 points over the sub-interval, in log(1+z), against the source grid's 100 a decade. Basis: levin-phase-floor 07; it did in every call of prompt 29.

---

## F. The projections

**Part A (`t-depth`), 105 cells.** Off-list cells timed here, four or five at once: LambdaCDM 2e6 29 s (28a's, two at once: 26 s); `QCD_Consistent` 2e5 203 s and 3e7 319 s; `QCD_Cosmology` 3e7 469 s. 28a's cells, interpolated in log k, take 139 s at 2e5 and 206 s at 3e7, and 12,015 s over the 50.
Ratios 1.46 and 1.55 (`QCD_Consistent`) and 2.28 (`QCD_Cosmology`, whose split reading costs more), applied to 28a's walls: about 18,000 s and 27,400 s, and 150 s for LambdaCDM. **About 45,500 s of cell time: 4.2 h at three at once, 2.5 h at five.** Largest cell about 1,600 s, in a budget of 3 h. High case: twice that.

**Part C (`stationary-refs`), 120 calls by the rule (40 a cosmology).** Timed so far, off the lists: one early call at a near response on LambdaCDM, 185 s in all (two rows 89 s, readings 77 s, stretch 18 s, for 107 segments); and one LambdaCDM call over the whole history, 3,002 segments, whose FCC reading at resolution 1 took 261 s.
From the first, FCC at 2 costs about 0.5 s a segment, so a long call costs about an hour. **First estimate about 9 h at five at once.** It is made again from the run `stationary-refs-test` (off-list calls) and given, with the basis, in a dated addendum and to the caller before Part C is launched.
