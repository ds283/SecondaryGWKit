# Issues from prompt 29 (nothing here was fixed)

## I1. `[29-a-source-node-at-the-hand-over-depth-is-decided-by-rounding]`

The producers' limits compare differently at a node that lies exactly on a depth. The cut is strict
(`z_source.z > z_e4 - 1e-7`, `main.py:2058`); the switch (`main.py:466`) and the sample limit (`redshift_array.truncate`, "lower") are
inclusive. The tolerance 1e-7 is absolute and is below a double's rounding at z above about 1e9, so there it does nothing.
- **Shown by** the tie control (`out/tables_geometry.md`, "Detection checks"): with every limit of `joined(N)/N` put on a response
  node, exactly one row per k is bad, at 50 of 50 k, every N, both models: `mixed`, or numerical with its lowest source missing.
- **Impact:** none on the grids that ship. No node equals any z_eN, N = 0 to 6 in halves. Today's cut and switch are at different depths, so today cannot meet it.
  An arrangement with one depth could, on another grid or k list.
- **Next step:** prompt 30, if it puts the limits at one depth: one comparison, made once, used by all.

## I2. `[29-the-ripple-of-qcds-lower-step-is-aliased-by-gs-splines]`

**Open, and not covered by D8.** On QCD H steps by 1.97e-3 at z = 4.253e7. For a row below it, G's amplitude as a function of z_s ripples at twice the phase, by
9.84e-4 in ln A, for every source above it. The source grid does not resolve that inside the horizon, and the consumer's splines hand on an error of **1.95e-3 to 2.77e-3 of the envelope, median 2.31e-3, at all 50 k** in the lowest row (z about 0.1).
The largest is at k = 6.9985e6, z_s = 1.1692e10 (N_s = 5.72), between the sources 1.1760e10 and 1.1625e10.
- **Against D8:** it accepted the upper step's ripple only (z = 8.645e11, step 1.38e-4), at 1.41e-4 for G. This is 14 to 20 times larger, 16 at the median.
- **Shown:** at the 7 lowest k (1e5 to 2.665e5) the row nearest N = 8 lies below the step and its G is purely numerical. That G has the ripple, amplitude 9.84e-4 at all 7, at most 7.1e-7 left after the fit, over 678 to 714 sources
  above the step. For sources below the step it is absent: at most 3.1e-8 at 6 k (the seventh, 2.665e5, has one such source and says nothing). The consumer errs by 1.97e-3 to 2.67e-3 there; the stored rows by at most 5.0e-8. So at those k it is G's own,
  and the splines, not the stored rows, are wrong.
- **Inferred, not shown, at the other 43 k:** no numerical run reaches a row below the step there. The lowest row's reference is carried by the exact phase, which has the same ripple at the same size.
- **Not moved by the hand-over:** the same at `today/6` and `joined(1.5)/N` at every k.
- **Its effect on the source integral is not measured** (Part C's fixture has no step of H), nor is T's.
- **Next step:** a decision of the kind D8 records, or source nodes that resolve the ripple below the step.

## I3. `[29-the-test-oracles-exact-bessel-phase-miscounts-turns-at-small-x]`

`ComputeTargets/tests/test_phase_groups.py`, `bessel_modulus_phase`: the number of whole turns is taken from a large-x formula with a term (4 nu^2 - 1)/(8x). When nu is not 1/2 that term makes the count wrong at small x. **It raises over part of the range and returns a wrong count silently over the rest.**
The value modulo 2 pi, the rate and the amplitude are right throughout.

| nu | read by | wrong or raising below x = | silently wrong below x = | examples, whole turns too many |
|---|---|---|---|---|
| 0.5 | G at b = 0 | never | never | |
| 0.7 | G at b = 0.2 | 0.0956 | 0.0215 | 2 at 0.01; 19 at 0.001 |
| 1.5 | T at b = 0 | 0.469 | 0.149 | 3 at 0.05 (the coordinator's check) |
| 1.7 | T at b = 0.2 | 0.562 | 0.189 | 4 at 0.05, 2 at 0.09 (the same) |

(`out/turns_test.txt`: 220,102 x at each nu, against an independent unwrapping.)
- **Who reads it there.** Committed records with b other than 0, or that read T's exact phase: 28's and 28a's checkpoints record x at T's hand-over, and the smallest are 5.37 and **0.933** (28a, N = 0.5, b = 0.2), above 0.562. Their G is read from x = 4 or 33. In `tolerance-convergence`'s
  `quadsource_readonly.py` and `levin-phase-floor/09`'s `standin_hex.py` the depths are the fixture's own, 3.5 for T and x = 4 or 33 for G. The other scripts that build the exact case use b = 0 and the fixture's own depths. Found by reading the scripts and their recorded depths, not by running them again.
  Committed tests: 16 modules run under a recorder (`out/reads_tests.txt`), 245 tests, none failing: **no read with a wrong count, and none below x = 3 at nu other than 0.5**. The smallest are 3.03 (nu 0.75), 4.0 (0.7), 19.1 (1.5), 18.6 (1.75) and 18.7 (1.7).
- **Impact:** none found on a committed figure. It stopped prompt 29's whole-phase rows at b = 0.2 (log deviation 16), which use a corrected count in process. T's margin is not large: at N = 0 T's hand-over is near x = 0.57.
- **Next step:** count zero turns below the first zero of J. A test module, so not changed here.

## I4. `[29-shallower-hand-overs-bring-more-stationary-points-into-the-phase-region]` (for prompt 30)

Handing T or G over nearer the horizon puts more of the integral on the phases. That can bring a stationary point of G+q+r inside the range the Levin integrator works on. **How many production (k, q, r) gain one at the new places is not measured, nor whether the declared errors hold on them.**

**Where the point is** (at b = 0; the laptop session's derivation, checked here).
- T's phase advances in x = c_s q tau at the rate f(x) = x^2/(1 + x^2). This is exact for nu = 3/2: it equals the rate from the Bessel functions at x = 0.7, 1.57, 2.59 and 15.5. G's phase advances in k tau at the rate 1.
- So G+q+r is stationary where k = c_s [q f(x_q) + r f(x_r)]. The right side rises steadily from 0 to c_s (q + r), so there is exactly one such time when k < c_s (q + r), and none otherwise. It moves later (deeper) as k approaches the resonance k = c_s (q + r).
- On the fixture's `together` this gives z = 2492.14 (at x_resp = 980). The integrator's guard locates it at 2492.14 on the producers' phases.
- G+q-r, G-q+r and G-q-r have none at b = 0: x f(x) rises at most 9/8 as fast as x, and k >= |q - r|.

**When it is inside the all-phase region.** T must be on its phase there, G too, and the point must be earlier than the response. For q = r the first condition is k/(c_s (q + r)) between f(x_T) and 1:

| T's hand-over | x_T | N at b = 0 | f(x_T): the window's lower edge |
|---|---|---|---|
| production's stop today (`max#2`; T-STOP-DEPTH) | 15.5 | 3.29 | 0.996 |
| the fixture's today | 19.1 | 3.50 | 0.997 |
| `min#1`, not in use | 5.76 to 5.98 | 2.30 | 0.971 to 0.973 |
| D10's provisional place | 2.59 | 1.50 | 0.870 |
| N = 1 | 1.57 | 1.00 | 0.711 |

- **Correction:** 5.8 is not today's x_T. It is the first minimum, an option 28a listed.
- **G's condition**, q = r: at the point k tau = 2 x f(x), so G must hand over no deeper than N = ln(2 x f(x)). That is 0.80 at x = 1.57, 1.51 at 2.59 and 3.43 at 15.5.
- So T's place widens the window, and so does G's wherever G is then on its phase there. **It is not a matter of a shallow G alone.**

**What exists already.** `levin-phase-floor` 07 locates such points and integrates round them directly, and A3 v2 holds calls that need it: its log references 14 (S1: 12, S2: 2), all within their declared errors. 
**Tested here,** on the fixture's R at N_T = 1, b = 0, `together` 980 and 1e8, three N_G each (log, stop 19): the guard locates the point in all six calls, and their errors are at most 0.0055 of the declared ones against Filon references (`out/stationary_refs.md`). 

**A second point, on a triple that production does not compute** (log, stop 20). At b = 0.2, `T-first` has G-q+r stationary at N = 0.230 for k. It is there because G's rate falls below 1 at small k tau when b is not 0, and because this shape has r - q = 2k. Such k, q, r do not close a triangle, and `main.py` drops them.
On triples that do close, the point is at N about -2.5 or shallower at b = 0.2, and does not exist at b = 0 (`out/closable.txt`: 1,491 triples at each of b = 0, 0.05, 0.1, 0.2 and 0.3, with the exact Bessel rates; the LambdaCDM and QCD backgrounds were not searched).
The search is for this group only. G+q+r's point, above, is on triples that close, and is the one that matters.
- **Next step:** for prompt 30, count the (k, q, r) of the production grid with a point in the all-phase region at the chosen places, on LambdaCDM and QCD, and take references on a sample of them.
