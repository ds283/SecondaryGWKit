# Issues from prompt 29a (nothing here was fixed)

Paths are relative to `var/handover-29a/`, unless they begin with a package's name or `docs/`. Each entry separates what was shown from what is inferred. None proposes a fix.

## I1. `[29a-a-levin-call-ending-at-a-declared-point-reads-the-background-from-the-far-side]`

On `QCD_Cosmology`, a sub-interval that ends at a declared break point reads H, w and c_s^2 at that end from the other side of the point. T's amplitude and phase pieces are chosen for the sub-interval's own side. The background is not.

**The code.**
- `ComputeTargets/phase_groups.py`, `evaluate`: line 551, `H = Hubble(z)`, and line 554, `source_coefficients(w_background(z))`. Both take a bare z.
- `ComputeTargets/TkSourceFunctions.py`, the sub-interval's `omega`: line 1102 calls `Tk_omegaEff_sq_leading(p._model, p._k_float, raw_z)`, which reads `model.functions.Hubble(z)` and `model.functions.wPerturbations(z)` at `ComputeTargets/WKB_Tk.py` lines 46 and 47. Again a bare z.
- `CosmologyModels/GenericEOS/LambdaCDM_GenericEOS.py` line 143 (and the docstring at lines 100 to 103): at an edge, `bisect_right` takes the segment **above**. So it is the **top** end of a sub-interval that is read from the wrong side. The bottom end is read from the right one.
- `ComputeTargets/primitive_phase.py` line 501 reads a phase's leading rate the same way, `self._rate(raw_x)`. This was read in the code and not measured by itself.

**What was measured** (`out/where.json`, key `ends`). The integrand exactly at the top end, against one rounding step inside it:

| calls | end | H | c_s^2 | w | f_sin | f_cos | the group's rate |
|---|---|---|---|---|---|---|---|
| 30, 31, 32, 33, 34, 35 | 4.253e7 | +0.197 % | +3e-5 % | +3e-5 % | -0.784 % | -0.589 % | -0.197 % |
| 23 | 8.645e11 | +0.014 % | -0.477 % | -0.078 % | -0.715 % | -0.277 % | 2.3 times |
| 03, 05 | 8.645e11 | +0.014 % | -0.477 % | -0.078 % | -0.85 %, -0.64 % | -0.28 %, -0.27 % | 1.07 and 2.2 times |

So it is H at the lower point, and mainly c_s^2 at the upper one. At the seven calls measured whose bottom end is a declared point (03, 05, 07, 11, 15, 17, 25) every one of these agrees to 3e-13 or better.

**Effect.**
- On the integrator (`integrator` and `integrator_inside`): call 30's answer moves by 1,221 times its declared error when it is given the one-sided integrand. Call 34's moves by 0.13, 23's by 9e-4, and those of 31, 32, 33 and 35 by 4.2e-4 or less. Call 30's integrator covers 0.98 to 17.57 in log(1+z) with one region that has the end in it.
- On the references (`one_sided`): the FCC rule's readings are spoiled at calls 23, 31, 32 and 34, which is why they are undecided. QAWO's are not moved.
- Against the source integral: 1.13e-7 of `total` at call 30 (`out/refs_scores.json`).

**How many calls.** In Part B's list for `QCD_Cosmology`, at the new places, 158,605 calls hold a stationary point, and 112,983 of them have a declared point as their top end: 79,683 at 4.253e7, 20,235 at 1.187e10, 13,065 at 8.645e11. H is continuous at 1.187e10, which is declared as no discontinuity. So 92,748 end at one of the two discontinuities.
The output is `out/declared_ends.json` (`scripts/d29a_record.py`, from `out/count/QCD_Cosmology.json.gz`). **The list has no call without a point or a near-miss, so the number over all of Part B's calls cannot be had from it, and none is estimated.** Nor can the number whose declared error fails: the sample was chosen by class.

- **LambdaCDM and `QCD_Consistent`** declare no point and are not affected.
- **T's depth** does not reach it (`out/repeats.json`).
- **What a fix would have to settle.** None is chosen.
  1. Which reads take a side: H and w in the amplitudes, H and c_s^2 in T's frequency, and the leading rate of each phase, G's as well as T's.
  2. How the sub-interval's side reaches them: as an argument, by the piece, or by keeping the integrator off the end.
  3. What is meant by an end that is the declared point to within a rounding step, on either side.
  4. Whether the numerical-quadrature sub-intervals need the same. They were not examined here.
  5. Whether G's stored amplitude and phase know the side.
  6. Whether `tools/filon_reference.py` must be told, since its FCC rule reads the ends.
  7. A test. The stand-in cosmology has to have a discontinuity of H at an edge of the partition.
  8. Which stored values change, and how that is certified.
- **I2 is separate.** A fix of this would not by itself confirm call 30.

## I2. `[29a-one-declared-error-fails-by-ten-times-on-a-one-sided-integrand]`

**Shown.** On call `QCD_Cosmology__30`, with the integrand held to the call's own side at both ends, production's integrator is still 10.5 times its declared error from the reference (`out/where.json`, key `readings_inside`: -10.47 against each of the four readings). So it is a declared error that fails with a correct integrand, if the reference is right.
- The call is long. Its reference is the FCC rule alone over the whole call: two resolutions, and both halved. The four agree to 1.1e-5 of the declared error. QAWO was read on the first and last blocks only, and agrees there.
- **It is one call.** The other eight calls read whole in this way have errors of at most 0.039 of the declared.
- In size it is 1.40e-33 before the factor (1 + z_r), and 9.9e-10 of the source integral's `total`. The group's absolute tolerance was 1.13e-33 and its declared error 1.33e-34 (the cell's `atol` and `raw_abserr`).
- The integrator used 5 regions, one of them from 0.9845 to 17.5658 in log(1+z). On the same triangle on `QCD_Consistent` it used 65 and is confirmed, at 0.0025 (`out/where.json`, key `integrator_inside`).

**Cause: not established.** The long region and the nearness to the absolute tolerance are observations. Neither was tested.

**Impact:** not known beyond this call. **Next step:** the same region read at other tolerances and split, against the reference, and a second rule over the whole call.

## I3. `[29a-the-numerical-T-errs-by-6e-5-at-one-k-on-qcd-cosmology]`

**Shown.** On `QCD_Cosmology` at k = 1.345e7 per Mpc, production's numerical T is wrong by 7.6e-6 in T, at z = 1.34e14, and by 6.0e-5 in dT/dz, at z = 2.33e14, about 3.2 e-folds outside the horizon. *(The first redshift corrected on the laptop, 2027-01-02; the review found it.)* The tight reference's own error there is 3.6e-9 (`out/partA/more.json`, `QCD_Cosmology`, `solver`, `above_5_medians`). It is the solver's and not the spline's: splitting the splines does not move it. It is the same at every depth, and is still 1.6e-6 in the last e-fold above the switch.
- It is the largest E_num at N = 1.5 on that cosmology.
- 28a's cell at the same k, with the old sound speed, had 1.2e-8 (`out/partA/more.json`, `28a_solver`).
- The same in kind, and smaller, on `QCD_Consistent`: k = 5.048e6 (6.7e-7 in T, 3.2e-6 in dT/dz), 3.09e6, 2.59e7 and 4.35e5. At 2.665e5 the reference's own error is as large as the reading, so nothing is shown there.

**Cause: not established.** That it comes and goes from one k to the next suggests a step that the solver accepts across a feature. That is a guess.
**Impact:** it sets S at that k on `QCD_Cosmology`. **Next step:** the accepted steps of that solve.

## I4. `[29a-gs-consumed-phase-rate-differs-from-the-exact-one-by-two-parts-in-a-thousand]`

**Shown.** On `QCD_Cosmology`, in nine of the sampled calls whose points move (03, 05, 07, 09, 11, 13, 15, 17, 25), the phase rate that G's production spline gives differs from the exact phase's by up to 0.2 % (`out/where.json`, key `worst_factor`). Stationary points move by up to 0.014 in log(1+z). In call 17 they move by 0.025, and two of its four are not points of the consumed rate (`out/q9.json`).
- It goes with the response. The group's rate is off by about 1e-3 in 13 of the 14 sampled calls with z_r below 4.253e7 and sources above it; the other, call 21, has 8e-5. It is at most 1.5e-4 in the 20 with z_r above 4.253e7, and at most 4e-7 in the six whose sources all lie below (`out/refs_scores.json`, key `rate_worst`).
- On LambdaCDM it is at most 2e-7 and on `QCD_Consistent` 1.4e-5.

**Inferred.** This is the pattern of `[29-the-ripple-of-qcds-lower-step-is-aliased-by-gs-splines]`: rows below the lower step carry a ripple in G, at every source above it. It was not tested that it is the same thing.
**Not established:** which of the two rates describes that row's G better. 29 found the ripple to be G's own, and the exact phase used for the count may not carry it.
**Impact:** none on the declared errors, which are for the consumed integrand. What it does to the source integral was not measured. It does mean that Part B's list and the integrator's own can differ on that cosmology.
**Next step:** read G of one such row at redshifts between its nodes, against a numerical solution.

## I5. `[29a-the-phase-sides-dT-error-jumps-between-neighbouring-depths]` (for prompt 30a)

**Shown.** On the phase side, the error in dT/dz at one k changes by 4.4 times in the median between depths 0.025 e-folds apart, and by 28 times in the median (3,190 at most) over N = 1.25 to 1.75, on `QCD_Consistent`. Within one grid interval it hardly changes. The worst reading is in the first source interval below the hand-over at 32 of 50 k at N = 1.5, and is larger when the hand-over falls in the crossover (`out/partA/tables_partA.md` §4; `out/partA/more.json`).
**Inferred:** the consumer's spline at its end interval, as in `[28a-the-consumers-omega-is-worst-at-its-first-node]`.
**Impact:** a comparison of two depths at one k says little. The largest S at any depth is set by a few k in the crossover.
**Next step:** 30a's, with the issue just named.

## What 29a adds to open issues

- `[29-shallower-hand-overs-bring-more-stationary-points-into-the-phase-region]` (owned by 29a). Its two questions are answered: the counts in the record's Q7 and Q8, and the declared errors on a sample in Q10. What is left of it is I1, I2 and the limits of the sample.
- `[28a-the-numerical-side-has-a-floor-at-qcds-discontinuity]` (owned by 29a). At N = 1.5 a declared point sets the floor of f at 25 of 50 k on `QCD_Cosmology`, and where T starts sets it at 24. On `QCD_Consistent` where T starts sets it at 47. Split splines would halve f's floor on `QCD_Cosmology` and take dT/dz's median from 1.9e-6 to 6.1e-8 (the record's Q6).
- `[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`. T's part is now 6.5e-4 in T and 1.5e-3 in dT/dz, 4.7 and 5.3 times 28a's (Q5).
- `[27-wkb-reference-production-z-init-lambdacdm-is-stale]`. LambdaCDM's two grids differ by 3.5e-13 relative. Code that looks a response up by exact value fails between them, and it cost this prompt 40 calls (`out/regrid_LambdaCDM.json`; `log.md`). The two QCD cosmologies' grids are equal.
