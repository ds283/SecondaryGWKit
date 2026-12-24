# Prompt 29: the definitions, the bar, the criteria, the expectations and the projections (section 1.4)

Written before any point of Part B at one of production's 50 k, and before any cell of Part C. Nothing here is edited after a
result is seen; the file's time, against each manifest's, shows the order. Mac Studio, main checkout, branch `handover-remedial`,
dispatch SHA `9329bfa543607e0f09ee93bf7f84d313a084a149`, 2026-12-22.

The choice this measurement serves is G's: where the Green's function G(z_s; z_r) stops being read from its numerical solution and is
read from the exact phase. T is provisionally at N = 1.5 (README section 7, D10). Prompt 30 fixes both. Nothing here prefers a depth or an
arrangement.

| script (`var/handover-29/scripts/`) | SHA-256 |
|---|---|
| `g29_common.py` | `48e7e5183fc21094520e8ead52322737f66a66ce69e5cedb8ee124d131f2b2da` |
| `g29_prod.py` | `fce8a599bafdb4045f89e86e5ea4e394348f7f9daa52c469593d72988d646121` |
| `g29_driver.py` | `15617a681453bb2475b1c845f3e74d1f03f02131877cc0a45471c80d4f12f1ba` |
| `g29_launch.py` | `bc788e82a3aacf50e1fefc8c72173538514b073a401937ffd8d61786143cde5f` |
| `g29_read.py` | `a86396362e4e3685ca04e05711723121c34b1a2b7207273eca83a3050ffd8351` |
| `g29_tables.py` | `6a3214cb517d06f26400170a0b96296131f33d0b6176ef87e74eadf123008f50` |
| `g29_below_step.py` | `010b132e7d6709a74d39151541396f94f50bc50032d9bc0bed6d1954995d7af0` |
| `g29_controls.py` | `7871e9c19a70c3f67e61c144cddd6f85d96d781eb0dc031eec9f24839a357f56` |
| `g29_controls_table.py` | `68aed3cc3cfce3684790bbd65cf812686665af36d2cf5fcac5df176caa7459ba` |
| `g29_q2_inputs.py` | `1613a9fc9f933aa63ee33236f94d4e72513dc80cd03a9b2e18af214b12268c9f` |
| `g29_ripple.py` | `7ddac4a90d88cb729ae8126a3e85f7a7c1173fa97e7254d9f1b717f8bf1bb3aa` |
| `g29_q3.py` | `468ee96441f6509948bef38acaaf064ade458c2543b23abc93e2dbd3851646a7` |

The analysis scripts (`g29_read`, `g29_tables`, `g29_ripple`) may gain tables later; the definitions here bind them.

## 0. What had been seen when this was written

- **Part A**, accepted: the geometry of every arrangement (`out/tables_geometry.md`).
- **Q3**, run `handover-29-g-q3-20261222T144617`, 100 cells of 100 (`out/q3_tables.txt`). G's exact phase solves and passes with its top at
  1, 0 and -1 at all 50 k on both models. Every node value from z_e2 to z_e6 is bit-identical at every top. K's own error in alpha
  is at most 1.4e-15 on LambdaCDM and 8.1e-13 on QCD, with no trend in depth. The 2 theta admixture is at most 2e-15 on LambdaCDM. On QCD it is up to
  1.44e-4 at every depth, set by the declared discontinuity at z = 8.645e11 and carried upward unchanged. So the highest top that
  solves is -1 everywhere.
- **Off-list cells of Part B** (k not among the 50): LambdaCDM 1.5e5, 2e6, 2.6e8; QCD 3e6, 4e7, 2.5e8. Their values were looked at. At LambdaCDM 2e6:
  E_num rises from 3.5e-8 at `joined(-1)` through 9.5e-8 (0), 1.2e-7 (1), 2.8e-7 (1.5), 1.6e-6 (2) to 3.6e-4 (3.5), and is 7.0e-4 today;
  E_rep is 1.3e-8 to 5.6e-8 at every depth; E_mix is 1.1e-7 at storage to 6. The other LambdaCDM cells look alike.
- **On QCD** the same cells give E_num of about the same size and rise, and **a plain E_rep of 2.4e-6, 2.5e-6 and 1.3e-4** at k = 3e6, 4e7, 2.5e8, the same at every N. That is not the
  hand-over's: a stored row read directly at the same midpoints is within 1e-7. It has two sources, neither moved by N:
  - *Beside a declared point in z_s* the splines err, within about four intervals.
  - *The ripple of a step of H.* For sources above it, G's amplitude and phase ripple in z_s at twice the phase, and the source grid does not resolve that
    well inside the horizon. At z = 8.645e11 (step 1.38e-4) D8 accepted the resulting error, 1.41e-4 for G.
    **At z = 4.253e7 (step 1.97e-3) the ripple is 9.84e-4 in ln A for rows below that redshift** (`scripts/g29_ripple.py`, off-list), and the consumer errs by 2.5e-3 to 2.8e-3 there, 18 to
    20 times D8's figure. D8 does not cover it: it is an open issue (`issues.md` I2).
  - **At the lowest k this second ripple is in the core rows.** From the grid (`out/below_step.json`): at the 7 k from 1e5 to 2.665e5 the row nearest N = 8 lies below z = 4.253e7 (z_r = 1.39e7 to
    4.23e7), and no other core row does at any k. The off-list k are all higher, so no such row has been seen. The plain E_rep is expected near 2.5e-3 at those 7 k, and to set
    the plain largest over k at every N.
- **Off-ladder cells of Part C**, `together` 300, N_T = 1.5, both b, N_G from 3.5 to -0.5: E', R, E'+G. A_G is about 1e-24 at
  b = 0 and 4e-23 at b = 0.2 against totals of 6e-10 and 2e-10, and does not move at all from N_G = 1.5 to -0.5 (see B.4 and expectation 6).
- **The controls** of section 2.3, on production's k: all hold (`out/controls.txt`, run `handover-29-g-controls-20261222T153258`). They score only prompt 23's points and
  the consumer-spline issue's, not Part B's.

## A. The arrangements and the two storage depths

z_eN is the redshift at which k is N e-folds inside the horizon. A row is one (k, z_r), read as a function of z_s.

| arrangement | sources that get a numerical run (cut) | seeded above, started below (switch) | anchor of a seeded source | highest phase sample |
|---|---|---|---|---|
| today | z_s >= z_e4 | sqrt(z_e3 z_e4) | first maximum of G below z_e3 | min(z_e3, anchor) |
| `joined(N)` | z_s >= z_eN | z_eN | z_eN | z_eN |
| `shifted(N)` | z_s >= z_e(N+1) | sqrt(z_eN z_e(N+1)) | first maximum below z_eN | min(z_eN, anchor) |

`joined`: N = -1, -0.5, 0, 0.25, ... 3.5. `shifted`: N = 0.5, 1, 1.5, 2, 2.5.

**Storage depth.** Production's numerical run is integrated and stored to z_e6 whatever its stop, so deeper rows hold numerical values
too. Part B measures each arrangement twice (the coordinator's ruling of 2026-12-22 on the stand-in "end the stored samples at a chosen depth"):
- `joined(N)/N`: stored to z_eN. `joined(N)/6`: stored to z_e6.
- `shifted(N)/N+3`: stored to z_e(N+3). `shifted(N)/6`: stored to z_e6.
- `today/6`: production.

A row whose stored coverage is the same at both depths is computed once, and carries both names. The two differ only in rows between
the two depths: under `joined(N)/N` such a row is read from the phase alone, under `joined(N)/6` it is `mixed`, read from the
numerical spline above a super-horizon crossover node and from the phase below it.

**Which storage depth each criterion is read from:** every criterion of section C is computed at both and both picks are given. The first
column of every table is `joined(N)/N` and `shifted(N)/N+3`.

**The exact phase's top** (stand-in 2). TOP_EFOLDS is the nearest whole depth at or shallower than N, the next one up if the anchor lies above it by
rounding. Started sources, whose anchor is their own z_s, use the highest top that solves; on every tenth source the object
is built again at the arrangement's own top, and must be equal bit for bit (`start_check`).

## B. Part B: the definitions

### B.1 Samples
- **Rows:** every consumed response node with -1.5 <= N_r <= 4.5, which includes the rows either side of every z_eN; the nodes nearest N_r = 5, 6 and 8;
  and the lowest node production reads (z about 0.1). "The core rows" are all but the lowest.
- **Sources:** every source node of the version-2 grid for the splines. **Scored** at log-midpoints: every interval within one
  e-fold (in log(1+z) or in N) of any row, any joined z_eN, z_e4, the top node or a declared point, and every tenth elsewhere.
  **45,320 midpoints on LambdaCDM and 59,594 on QCD** over the 50 k (896 to 913 and 1,103 to 1,298 a k), 410,778 and 773,524
  (z_s, z_r) pairs, and 39,198 and 54,902 quarter points for density. No interval a refinement touches goes unscored.

### B.2 The reference, the envelope and the rate
- **Reference:** a new numerical solution at each scored midpoint, at (atol, rtol) = (1e-12, 1e-10), 100 times tighter than
  production's (1e-10, 1e-8). Its own error is against (1e-13, 1e-11).
  - *The row nearest 8.* Sources above the row nearest 6 are carried on from it by two basis solutions at (1e-14, 1e-12), error against
    (1e-15, 1e-13); the equation is linear. Sources below it are solved directly at those levels.
  - *The lowest row* is about 1e9 or more radians from the sources, and no numerical run reaches it. Its reference is the tight state at the
    row nearest 6, carried by the exact phase solved again at stricter settings (KC_DEGREE 32, K_TOL 1e-13). Sources below that row
    start from (0, 1). It therefore tests the splines and what lies above, **not** the exact phase itself.
- **Envelope**, one definition for every row and both sides:
  A(z_s; z_r)^2 = G^2 + ((G' - G dlnM/dz)/omega)^2, with G and G' = dG/dz the reference's at z_r and omega, dlnM/dz the exact phase's there. For rows
  above the highest top (N_r < -1) omega = k/H and dlnM/dz = 0. So A is the amplitude of oscillation, also where a numerical row passes through zero.
- **Reference rate** of the phase in log(1+z_s): (1+z_s) H(z_s) J / (H(z_r) omega(z_r) A^2), from the Wronskian. J is the product of H's
  ratios across the declared discontinuities between z_r and z_s (1 on LambdaCDM).
- **Solver's own error:** the production-level run at the same midpoint against the reference, over A. Not taken at the row
  nearest 8 nor at the lowest row.

### B.3 The readings, per (model, k, arrangement, storage depth)
All are worst values over the scored midpoints of the core rows, over A, with the (z_s, z_r) that carries them.
- **E_num:** the consumer's `numeric_Gk` in rows classed `numeric`. Beside it, its worst in the deepest e-fold of z_s, the
  radians per interval there, the spline's part (against the production-level run) and the solver's part.
- **E_mix:** the consumer's `numeric_Gk` above the crossover of `mixed` rows. Beside it, both sides' errors at the crossover.
- **E_rep:** the consumer's `WKB_Gk` wherever it is what is read: all of a `WKB` row, and a `mixed` row below its crossover.
- **E_cons** = max(E_num, E_mix, E_rep): what the consumer receives. Where there is no mixed row it is max(E_num, E_rep).
- **The rate's error**, two figures because the rate goes to zero outside the horizon: relative to the reference's rate over midpoints
  with N_s >= 0, and absolute, in radians per unit log(1+z_s), over all midpoints. It is reported beside E_rep, not put into it: at the off-list k the
  relative figure over all midpoints is 2e-5 to 4e-2 at every depth, all from N_s < -8 where the phase no longer moves, and would hide G's error.
- **Q5's split** at the same midpoints. "Direct" is a `GkWKBIntegration` at the midpoint itself, what a stored row there would hold.
  Consumer against direct is the splines' error, in ln A and in phi mod 2 pi; direct against reference is the stored rows' own. Given also for N_s < 0, for
  the e-fold above z_r, for seeded and started sources, and on QCD for intervals within one interval of a declared point, in z_s and in z_r.
- **The join:** at the source node nearest z_eN from above, seeded against started ln A and phi, with production's seed and with the tight one,
  beside the seed's own error. Not available at N = -1: that source lies above the highest top. **Reported separately** for the k whose
  shallowest phase row has fewer than five sources below z_eN and for the other k, at each N, with the consumer's error on that row.
- **Density:** both sides at quarter points of the intervals in the e-fold above the place and above z_r, before and after the
  harness halves those intervals; the places are every `joined(N)`, N >= 0, and today's.

- **"Away"** (from the declared points and the ripples; the same as the plain reading on LambdaCDM). The same worsts, leaving out:
  - on both sides, midpoints within 5 intervals of a declared point in z_s;
  - on the phase side, midpoints where a ripple is not resolved: z_s above a step of H, and step x (2 r)^4 / 384 > 3e-9, r being the radians per interval there. That is a cubic spline's error on the ripple; 3e-9 is a
    third of the least E_rep seen off-list. It applies to rows below the step, and for z = 8.645e11 to every row, because the exact phase's own alpha carries that ripple above it.
    It leaves in every source outside the horizon and up to N_s about 1.7.
  - Off-list, "away" E_rep is 1.2e-8 to 7.5e-8 at every N on QCD, as on LambdaCDM.
- **Which k "away" can judge.** What tests a hand-over at N is the phase midpoints inside the horizon and within one e-fold of its place. "Near midpoints" is their number in the row that keeps most.
  Counted from the grid before any solve (`out/below_step.json`, per k and N): at every N from -1 to 2.5 all 50 k keep at least 29. At N >= 2.75 the count falls below 20 at 10 k, all those from 6.894e7 up:
  6.894e7 (least 19), 8.118e7 (9), 9.558e7 (8), 1.126e8 (4), 1.325e8 (4), 1.561e8 (4), 1.838e8 (2), 2.164e8 (0), 2.548e8 (6), 3e8 (3).
  **A k is judged if it keeps at least 20 at every `joined` N. So on QCD the picks are taken over the 40 k up to 5.855e7**, the same set at every N, so that no median compares different k.
  The same figures over all 50 k, and the plain ones, stand beside, each with what it would have picked. The 10 k are listed with their own figures; if the 50 k would pick outside the tied range, the record says so
  in the same sentence as the pick.

**Storage depth's answer** is formed as: the number of core rows whose coverage differs; in those, the worst and median of the consumed error under
each storage depth, and each side's error at the crossover.

### B.4 The bar
Prompt 18's, ten times the solver's own error over the same samples, taken **row by row**: a row holds it if the worst E_rep over the midpoints read from the phase is
at most ten times the solver's worst over the same midpoints. **A k holds it if every core row that has a solver error does.** Beside it, the
same with both worsts taken over all those rows together; that form is looser, since the solver's error grows with depth.

## C. The criteria (Q9), fixed here
Each picks one N per model, per family (`joined`, `shifted`) and per storage depth (`scripts/g29_tables.py`).

### C.0 What a pick is read from, and ties
- **An error that is the same at every depth decides no pick.** On QCD every pick is read from the "away" figures over the 40 judged k. The plain figures and what they would have picked are shown beside. On LambdaCDM the two are one.
- **Ties: a factor 2.** Depths whose value is within a factor 2 of the least are tied. The whole tied set is the answer; the shallowest is named only as the convention, and the depth of the least value is given.
  *Basis for the factor:* at one k, E_rep has no trend in N but scatters from one N to the next, because each N seeds from a different point of production's numerical run. At the six off-list k the standard deviation of ln E_rep over the 17 depths is
  0.40 to 0.61, a factor 1.5 to 1.8. A largest over k is one k's value and carries that scatter in full. A median over 40 or 50 k scatters less, but the same factor is used so that no pick rests on a difference
  that does not matter to a reader. The reference's own error (at most 2.5e-9 in rows to N = 6, about 1e-10 near the place) is far below it.
- A tied set with a gap in it is given as it is, and the gap is said.

### C.1 The criteria
- **C-a, the bar:** the shallowest N at which no fewer k hold the bar than under `today/6`. A count is not a least value, so near-equality is at the bar: the pick is given with the bar at 10 times, and again at 5 and 20 times
  (a factor 2 either way). If the three differ, the range they span is the answer and the 10-times pick is named as the convention.
- **C-b, minimax:** the N of least median over k of E_cons; and separately **the N of least largest** E_cons over k. Ties as C.0. At storage to z_e6, E_mix is about 1e-7 at every N; there it can only widen a tie, and it is said if it does.
- **C-c, the crossing:** the shallowest N from which, at every deeper N, the median E_rep is at most the median E_num. "Not established" if none. Near-equality: the same with E_rep at most twice, and at most half, E_num. If these
  differ, the crossing is the range they span, and the strict one is named as the convention. Beside it, per k, the first N going shallower at which E_rep exceeds E_num.
- **C-d, the fixture** (Part C, per b): the N_G of least median |A_G|/S_N over the rungs reached, and the N_G of least largest. Ties as C.0, and also any depth whose value differs from the least by no more than the terms' declared
  errors. It measures the represented side alone, and that is said beside every pick.
- **T's place:** each quantity at N = 1.5 against its least value, and whether 1.5 is in the tied set.

C-b and C-c are also given with the lowest row included. It is left out of the picks because its error is common to every arrangement at the off-list k: up to
1.5e-6 on LambdaCDM, the rounding of log(1+z_s) at 1e12 radians per unit of it, and 2.5e-3 to 2.8e-3 on QCD, the ripple of section 0.

### C.2 The ripple below z = 4.253e7 (I2): read from Part B's own points, no new study
- **Whether it is the exact G's or the representation's.** The lowest row cannot settle it, its reference being carried by the exact phase. At the 7 lowest k the row nearest 8 is below the step and its reference is numerical alone.
  There ln A is formed twice from the numerical (G, G'): in the exact phase's frame (B.2), and with omega = k/H, dlnM/dz = 0, which uses nothing of the exact phase. If the 2 theta ripple is there in both at the same size, for sources above
  the step and not below it, it belongs to the exact G.
- **Its size over all 50 k** at the rows Part B reads (the row nearest 8 at 7 k, the lowest row at 50), with the k, z_s and source interval of the worst. The halved-interval points of Q6 stop at the row nearest N = 6, which is above the step at every k,
  so **they do not reach it**, and no halved figure will exist.
- **Its effect on the source integral is not measured:** Part C's fixture has no step of H.

## D. Part C: the definitions
28a's `terms.md` B.1 and B.2, unchanged: the objects E', R, E'+i, R-i; N = K total/predicted; D = N_R - N_E'; A_i = N_{E'+i} - N_E';
the additivity rule; each quantity's error the sum of its cells' declared errors. S_N is the rung's scale as there.
- N_T = 1.5; N_G in {0, 0.5, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5}, and -0.5, which the off-ladder cells reach (top -1). b in {0, 0.2}; A2's 16 rungs.
- **Top:** 0, as 28a had it; -1 only at N_G = -0.5.
- **Independence** (section 3.3): A_G at fixed N_G over N_T, and each T term at fixed N_T over N_G, are independent if they differ by no more than the
  sum of their declared errors; otherwise the largest difference is given, over S_N.
- **Section 3.2's addition:** the numerical row's error in the total is (N_R with G's row numerical) - (N_R with the row on the phase), with |N_R - N_E'| beside it.
- **Filon references:** B2-AT-HEAD section 7.2's rule: a call is honest if its declared error covers its distance from the reference.

## E. The expectations, each with its basis. Predictions to test
1. **No `mixed` row under `joined(N)/N`**, and mixed rows under `joined(N)/6`. *Already found* in Part A. Part B's rows must show the same.
2. **Phase values below z_e2 do not depend on the top.** *Already found* in Q3 at every node; `start_check` tests it on the objects.
3. **The numerical side falls with the fourth power of the radians per interval**, until it meets a floor from the solver and the slowly varying part, near 1e-7.
   *Basis:* a cubic spline's error; prompt 24's table. *Test:* halving the interval divides E_num by about 16 where it is above about 1e-6.
4. **E_rep is nearly flat in N**, set by production's own G tolerance in the seed and by the splines: 1e-8 to 1e-7 on LambdaCDM and, "away", on QCD. On QCD the plain E_rep is a floor N does not move:
   about 2.5e-3 at the 7 lowest k, 2e-6 to 1.5e-4 where z = 8.645e11 is inside the horizon, and below 1e-6 at the k between if no declared point lies in the way. So the plain largest over k is about 2.5e-3 at every N. *Basis:* the off-list cells, and for
   the 7 k the size of the ripple at the lowest row.
5. **The step at the join is the seed's own error.** *Basis:* the representation is exact; the off-list cells agree to every figure. Under `joined` the seed at the
   nearest source has run almost no distance, so its error is near rounding and the step will be too; the error of a source far above the join is in E_rep's `seeded` figure.
6. **A_G does not depend on N_T**, and T's terms do not depend on N_G. *Basis:* 28a's table B.10, at one N_G. **And A_G stops moving once N_G is shallower than the depth at which the phase
   quadrature starts**, which T's hand-over fixes: *basis*, the off-ladder cells, identical from N_G = 1.5 to -0.5. If it holds on the ladder, the fixture cannot
   tell those depths apart, and C-d is a tie there.
7. **At (N_T, N_G) = (1.5, 3.5) Part C equals 28a's checkpoint bit for bit.** *Basis:* the same code; Gate.
8. **Storing deeper makes a mixed row's outer part slightly worse, not better:** E_mix about 1e-7 against E_rep about 1e-8. *Basis:* the off-list cells.

## F. The projections (this host; one thread a process)

**g-prod (Part B, 100 cells).** Off-list cells, five or six at once: LambdaCDM 365, 420, 456 s (2.6e8, 1.5e5, 2e6); QCD 1,519, 1,584 and 1,542 s (3e6, 4e7, 2.5e8). At 450 s and 1,560 s a
cell: 22,500 + 78,000 = about 100,000 s of cell time, **about 5.6 h at five at once. High case 12 h**: low k has more rows (47 against 32 to 42). Output about 1.6 GB.

**g-fixture (Part C).** From 28a's recorded cells at N_T = 1.5 (this host): E', R and E'+G over the 16 rungs take 1,120 s at b = 0 and 1,540 s at b = 0.2, so 11 depths
take about 29,000 s. Section 3.3's 504 cells at a mean of 40 s: 20,000 s. Section 3.2's 208 cells: at most 8,000 s. Off the ladder, `together` 300, R takes 23.1 s (b = 0) and 38.3 s (0.2) at every
N_G, so depth costs nothing there. **About 57,000 s, 8 h at two at once. High case 24 h.** Section 3.4's checks are timed when written, and section 3.2's cells before their launch.

**g-refs (32 Filon calls).** 28a's 16 took 8,433 s of a run 2 h 22 min long. **About 4.7 h; high case 14 h.** Re-timed on one off-ladder call first.

None exceeds three days, singly or together.
