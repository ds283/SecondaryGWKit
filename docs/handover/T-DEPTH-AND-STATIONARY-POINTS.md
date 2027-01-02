# Where T's hand-over belongs on `QCD_Consistent`, and the stationary points of the source integral

Handover prompt 29a. Run on the Mac Studio (mps026298) on 2027-01-01 and 2027-01-02, at `d008e9732421add3024273322305c5f8e7725cd1`. No production file was changed, no store was opened, and no Ray process was started.
**Where the files are now.** [`t-depth-and-stationary-points/`](t-depth-and-stationary-points/) holds `scripts/`, `out/`, `state/`, `gate/`, `review/`, `offlist/route/`, `issues.md` and `review.md`; the log is [`29a-…`](../../prompts/handover/logs/29a-ts-depth-on-qcd-consistent-and-the-stationary-points.md). **The user's choice, made after this was written, is N = 1.5 on all three cosmologies** (README §7 D10, 2027-01-02).
Every path below is relative to `var/handover-29a/`, and so to that directory, unless it begins with `var/`, `docs/`, `tools/`, `prompts/`, or a package's name. The log is `log.md` and the issues are `issues.md`.

**In short.**
- On `QCD_Consistent` the four criteria of prompt 28a pick four different depths: N = 1.25, 2, 2.25, and today's stop. N = 1.5 is none of them. Against the three shallow picks its typical error is between 2.5 times smaller and 1.1 times larger, and its largest error over the 50 k is smaller. At single k it is up to 60 times worse.
- The phase side's error is not smooth in the depth. Neighbouring depths differ by about 4 times in the median, and by up to thousands over N = 1.25 to 1.75. N = 1.5 is an ordinary depth in that range. It is neither lucky nor unlucky.
- The new hand-overs bring more stationary points into the phase region. On `QCD_Consistent` the rows with an early point rise from 17,939 to 50,732, of 780,216.
- On a sample of 120 calls the integrator's declared error held on 114, was undecided on 5, and failed on 1. The failure is on `QCD_Cosmology`, and is the same at all 18 other depths of T that were tried. So no depth tried avoids it.
- **No depth is recommended.** What the user decides, and the figures for it, are in section 9.

**Words used.**
- **N** is the depth of a hand-over, in e-folds inside the horizon: N = ln[(1+z) k/H].
- **The numerical side** is T above the hand-over, from the ODE solution. **The phase side** is T below it, from its amplitude and phase.
- **E_num^T** and **E_num^dT** are the worst errors, over the numerical side, of the T and dT/dz that the source integral reads. **E_rep^T** and **E_rep^dT** are the same on the phase side. **E_f** is the worst error of the source function's spline. All are relative to the local amplitude.
- **S** is the largest of the first four, and **S_f** the larger of S and E_f. "Median" and "largest" are over the 50 k unless said.
- **Today's stop** is where production hands T over now: the second maximum, at N near 3.29. It is called `max#2` in the tables.
- **A stationary point** is a redshift at which a group's combined phase stops turning. The phase region is where the Levin integrator works.
- **A triangle** is (k, q, r) with q ≤ r. **A row** is a triangle and a response redshift z_r. **A call** is one group of one sub-interval of one row, which is one call of the integrator.
- **Early and late**: a point above or below z = 1e5.
- **The declared error** is what the integrator returns as its error. **The reference** is an independent quadrature of the same integrand.
- **A long call** turns through more than 1e7 rad. The reference of a long call rests, over the whole call, on one rule only (FCC, at two resolutions, and both again with every segment halved). The second rule, QAWO, was read only on the stretches round the points. An ordinary call has both rules over the whole call. The two kinds are kept apart everywhere below.

---

## 1. The answers

### Q1. Each side's error against depth on `QCD_Consistent`, and the criteria's picks

Going shallower makes the numerical side better and the phase side worse. At today's stop the numerical side sets the error, at 4.0e-5 in the median. At N = 1.5 the median has fallen to 4.6e-7, and dT/dz sets it: on the numerical side at 20 of the 50 k and on the phase side at 30.

| depth | E_num^T | E_num^dT | E_rep^T | E_rep^dT | E_f | S | S_f |
|---|---|---|---|---|---|---|---|
| N = 1.25 | 4.0e-9 (6.7e-7) | 1.1e-7 (3.1e-6) | 6.2e-8 (7.0e-7) | 1.1e-6 (8.7e-5) | 5.1e-6 (1.3e-5) | 1.14e-6 (8.7e-5) | 5.71e-6 (8.7e-5) |
| **N = 1.5** | 9.0e-9 (6.7e-7) | 1.1e-7 (3.1e-6) | 6.7e-8 (7.0e-7) | 4.2e-7 (2.8e-5) | 5.1e-6 (1.3e-5) | 4.62e-7 (2.8e-5) | 5.80e-6 (2.8e-5) |
| N = 2 | 1.8e-8 (6.7e-7) | 1.2e-7 (3.1e-6) | 2.8e-8 (2.3e-6) | 3.7e-7 (1.8e-4) | 5.1e-6 (1.3e-5) | 4.18e-7 (1.8e-4) | 6.89e-6 (1.8e-4) |
| N = 2.25 | 2.9e-7 (6.7e-7) | 4.7e-7 (3.1e-6) | 1.1e-8 (1.5e-6) | 1.4e-7 (9.2e-5) | 5.1e-6 (1.3e-5) | 5.45e-7 (9.2e-5) | 6.89e-6 (9.2e-5) |
| today's stop | 4.1e-5 (4.8e-5) | 3.0e-5 (4.3e-5) | 5.0e-9 (3.6e-6) | 4.1e-9 (3.2e-6) | 2.4e-4 (3.1e-4) | 4.05e-5 (4.8e-5) | 2.35e-4 (3.1e-4) |

Each entry is the median over k, and in brackets the largest. All 24 points are in section 2.

The criteria are prompt 28a's, unchanged (`state/terms.md` B).

| criterion | what it asks for | `QCD_Consistent` | `QCD_Cosmology` (28a's pick) | LambdaCDM (5 k) |
|---|---|---|---|---|
| Q8-a | the shallowest depth whose phase side holds prompt 18's bar at no fewer k than today's stop | today's stop (37 k hold; 22 at N = 1.5) | today's stop (today's stop) | 1.5 |
| Q8-b | the least median S | N = 2 | N = 1.5 (0.75) | 1.5 |
| Q8-c | the least median S_f | N = 1.25 | N = 0.25 (0) | 1.5 |
| Q8-d | the shallowest depth below which the phase side is the better one | N = 2.25 | N = 1.75 (1.5) | 1.5 |

- `QCD_Cosmology`'s N = 0.25 cannot be used: production refuses it at all 50 k, because omega_eff^2 is negative there. The four picks on `QCD_Consistent` are allowed at every k.
- 28a's fixture pick, N = 0.75, is the constant-b fixture's. It was not run again.
- **Round the picks it is flat in the median.** Depths within a factor of 2 of the least median S are N = 1.5, 1.75, 2, 2.25 and the first minimum (N near 2.30). Only N = 2 is within 10 %; 1.5 is at 1.106 times. For S_f, 1.25, 1.5, 1.75 and the first minimum are within 10 %.
- 28a's picks on `QCD_Cosmology` were taken with the old sound speed, and three of the four have moved. Q8-d turns on a small margin: at 1.5 the phase side's E_rep^T has a median of 1.64e-8 against the numerical side's 1.19e-8.

Files: `out/partA/tables_partA.md` §2 and §3; `out/partA/summary_partA.json`, keys `by_label`, `criteria`, `flat`, `sets_S`.

### Q2. Does N = 1.5 stand on `QCD_Consistent`?

No threshold was set for this, and whether it stands is the user's to say. These are the costs and gains.

**What 1.5 costs against each pick.** A figure below 1 means that 1.5 has the smaller error. "Medians" divides the median over k at 1.5 by the median at the pick. "Largest" does the same with the largest over k. "Worst k" is the single k at which 1.5 compares worst.

| pick | S: medians | largest | worst k | S_f: medians | largest | worst k |
|---|---|---|---|---|---|---|
| today's stop (Q8-a) | 0.0114 | 0.585 | 0.621 | 0.0247 | 0.090 | 0.111 |
| N = 2 (Q8-b) | 1.11 | 0.158 | 37.3 | 0.841 | 0.158 | 17.1 |
| N = 1.25 (Q8-c) | 0.405 | 0.323 | 15.2 | 1.02 | 0.323 | 14.0 |
| N = 2.25 (Q8-d) | 0.849 | 0.303 | 60.4 | 0.841 | 0.303 | 16.2 |

- The worst k is the same in every row: 8.24e6 per Mpc. Its hand-over at N = 1.5 falls in the QCD crossover, and its error there, 2.8e-5 in dT/dz, is the largest of the 50 k.
- k by k, 1.5 is worse than the pick by more than 2 times, and better by more than 2 times, at: today's stop 0 and 49 k; N = 2, 4 and 10 k; N = 1.25, 2 and 16 k; N = 2.25, 5 and 26 k.

**What 1.5 gains on today's stop.** The median S falls 88 times, and the largest 1.7 times. S_f falls 41 times, and the largest 11 times.
One error grows: the phase side's dT/dz is 102 times larger in the median at 1.5 (4.2e-7 against 4.1e-9) and 8.7 times larger at most. Its T is 13 times larger in the median. Even so, S is smaller at 1.5 than at today's stop at every k: the worst ratio is 0.621.

Files: `out/partA/tables_partA.md` §3; `out/partA/summary_partA.json`, keys `cost`, `gain`; `out/partA/scan.json`, for the counts of k and the worst k.

### Q3. Is the figure at 1.5 typical, or luck?

**It is typical of its neighbourhood, and that neighbourhood is rough.**

- **Where 1.5 falls between two grid nodes does not matter.** Over eight depths across the one grid interval that holds N = 1.5, the phase side's dT/dz error changes by 1.0005 times in the median over k and by 1.13 times at most. S changes by at most 1.03. On `QCD_Cosmology` these are 1.07 and 1.02. Prompt §0.2 had guessed otherwise.
- **Which interval it falls in matters a great deal.** Over 21 depths from N = 1.25 to 1.75, which cross 23 to 43 grid intervals, the phase side's dT/dz error changes at one k by 28 times in the median and by 3,190 times at most. Depths next to each other, 0.025 apart, differ by 4.35 times in the median. S is steadier: 3.2 times in the median and 209 at most.
- **1.5 among its neighbours.** The median S over the scan runs from 3.4e-7 to 1.14e-6, and 6 of the 21 depths are lower than 1.5. The largest S runs from 1.1e-5 (at N = 1.6) to 8.7e-5, and 9 of the 21 are lower.
- **What sets the size.** The worst error on the phase side lies in the first source interval below the hand-over at 32 of the 50 k at N = 1.5. It is larger where the hand-over falls in the crossover: a median of 2.8e-6 over those 15 k, against 1.0e-7 over the other 35. That the spline's end interval is the cause is an inference from this and was not tested.

`QCD_Cosmology`, measured the same way: the dT/dz error changes over the scan by 17.5 times in the median and 8,010 at most; neighbours differ by 5.07; the first interval is the worst at 26 of 50 k; the crossover's median is 8.7e-7 and the others' 7.8e-8.

Files: `out/partA/tables_partA.md` §4; `out/partA/scan.json`; `out/partA/more.json`, keys `inside_median`, `inside_largest`, `neighbours_median`, `worst_c_dT_place`, `rep_dT_1p5_in`, `rep_dT_1p5_out`.

### Q4. Does 1.5 cost more on `QCD_Cosmology`, and is a declared point the cause?

**Yes in most of the readings, and mostly through the declared points.** At N = 1.5 and the same k, the error on `QCD_Cosmology` over that on `QCD_Consistent`:

| error | median ratio | k above 1.5 times | of these, a declared point or a discontinuity | other |
|---|---|---|---|---|
| E_f | 3.45 | 37 | 23 | 14 |
| E_num^T | 1.09 | 20 | 15 | 5 |
| E_num^dT | 9.55 | 27 | 26 | 1 (k = 1.345e7; see `issues.md` I3) |
| E_rep^T | 1.87 | 28 | 27 | 1 |
| E_rep^dT | 0.577 | 13 | 13 | 0 |

The cause is assigned by the rule in `state/terms.md` B.2. The 14 in E_f that are no declared point all lie where the numerical T starts, at k of 7e6 and above. In E_rep^dT `QCD_Consistent` is the worse of the two in the median.

Files: `out/partA/tables_partA.md` §5 (k by k); `out/partA/summary_partA.json`, key `q4`.

### Q5. T's ripple above z = 8.645e11 on `QCD_Cosmology`

**It was 1.4e-4 in T, and is now 6.5e-4.** The estimate was about 1e-3.

| cells | T | dT/dz |
|---|---|---|
| 28a, old sound speed | 1.39e-4 | 2.83e-4 |
| `QCD_Cosmology` now | 6.51e-4 | 1.51e-3 |
| now over then | 4.7 | 5.3 |
| `QCD_Consistent` now, same redshifts, N = 1.5 | 6.97e-7 | 2.80e-5 |
| `QCD_Consistent` now, same redshifts, today's stop | 3.56e-6 | 3.21e-6 |

- On `QCD_Cosmology` the largest is at k = 3e8, and the same at N = 1.5 and at today's stop. The depth does not move it.
- `QCD_Consistent` shows no such ripple. Its largest dT/dz there, 2.8e-5, is at k = 8.24e6 just below the hand-over, in the crossover.

Files: `out/partA/tables_partA.md` §6; `out/partA/summary_partA.json`, key `ripple`.

### Q6. What sets the numerical side's floor?

At N = 1.5, the number of k whose worst reading lies at each place:

| error, cosmology | a declared point | where T starts | the crossover | the hand-over | elsewhere |
|---|---|---|---|---|---|
| E_f, `QCD_Consistent` | none declared | 47 | 0 | 3 | 0 |
| E_f, `QCD_Cosmology` | 25 | 24 | 0 | 0 | 1 |
| E_num^dT, `QCD_Consistent` | none declared | 0 | 21 | 25 | 4 |
| E_num^dT, `QCD_Cosmology` | 27 | 0 | 0 | 22 | 1 |

- On `QCD_Consistent` the source function's floor is where T starts, at 47 of 50 k (median 5.5e-6 there).
- On `QCD_Cosmology` the floor of 28a's issue, 3e-5, is a declared point, at 25 of 50 k. At the other half it is where T starts.
- **If the numerical side's splines were split at the declared points** (`QCD_Cosmology`, N = 1.5): E_f's median falls from 6.91e-6 to 3.59e-6 and its largest from 3.07e-5 to 1.59e-5; 21 k gain by more than 2 times. E_num^dT's median falls from 1.86e-6 to 6.06e-8, and 27 k gain by more than 2 times. Its largest, 6.0e-5, does not move: it is the solver's own error at k = 1.345e7 (`issues.md` I3). E_num^T's median falls from 1.19e-8 to 9.72e-9. At no k is the split worse at N = 1.5.
- At today's stop the hand-over sets the floor on both cosmologies at nearly every k, and the split changes nothing in the medians.

Files: `out/partA/tables_partA.md` §7; `out/partA/summary_partA.json`, keys `floor`, `split`.

### Q7. How many production rows have a stationary point?

**Every cosmology has the same 2,371 triangles with a late point, at both places. The new places add early ones.** Each cosmology has 5,133 triangles. Only two groups ever have a point: `G+q+r` and, with q still numerical, `G+r`.

| triangles (rows) | LambdaCDM | `QCD_Consistent` | `QCD_Cosmology` |
|---|---|---|---|
| all | 5,133 (759,684) | 5,133 (780,216) | 5,133 (908,541) |
| late, `G+q+r`, either place | 2,371 (76,463) | 2,371 (76,463) | 2,371 (79,683) |
| early `G+q+r`, today | 0 | 156 (15,717) | 266 (27,580) |
| early `G+q+r`, T at 1.5 and G at 0 | 95 (10,237) | 333 (36,636) | 364 (44,614) |
| early `G+r`, today | 0 | 20 (2,222) | 19 (2,442) |
| early `G+r`, new | 184 (20,396) | 127 (14,096) | 115 (14,491) |
| any early point, today | 0 | 176 (17,939) | 285 (30,022) |
| any early point, new | 279 (30,633) | 460 (50,732) | 479 (59,105) |
| rows with any point, today and new | 76,463 and 96,243 | 86,632 and 108,160 | 96,492 and 117,912 |

- **What makes the late point.** G's phase then turns at a rate k, and the sum of T's at c_s (q + r), in the same units. So the point is where the sound speed has fallen to c_s = k/(q + r). This was tested: the triangles it predicts are the 2,371 found, by name, on all three cosmologies, and it holds at each point to 2e-12.
- **Other depths of T on `QCD_Consistent`**, G at 0, any early point: N = 1.25, 517 triangles (56,961 rows); N = 2, 277 (30,297); N = 2.25, 247 (26,626); today's stop, 176 (18,022). Shallower means more.
- **Against prompt §0.3.** All its counts are found again but two, both on `QCD_Cosmology`. Early `G+q+r` at 1.5 is 364 and not 363: the plan check tested the depth of q at a grid node and not at the real switch. Early `G+r` today is 19 and not 22: the plan check held the stop at N = 3.29 for every k.

Files: `out/count/q7.json`; `out/count_candidates/q7.json` (the other depths); `out/count/*.summary.json`, key `late`; for the two differences `out/count/plan_rerun.json` and `out/count/plan_gr.json`.

### Q8. Several points in a call, close pairs, near-misses, and points near an end

| cosmology | place | calls with a point | with two or more | most | calls with a near-miss | of them Airy < 4 | neighbouring pairs | under 1 rad | closest, rad | near the top | near a lower edge | near the first response |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LambdaCDM | today | 76,463 | 0 | 1 | 0 | 0 | 0 | 0 | none | 0 | 0 | 0 |
| LambdaCDM | new | 102,683 | 4,413 | 2 | 33,205 | 33,205 | 95 | 0 | 2.46e+04 | 279 | 56 | 223 |
| QCD_Consistent | today | 87,338 | 12,607 | 4 | 62,176 | 25,156 | 286 | 20 | 0.000866 | 117 | 20 | 231 |
| QCD_Consistent | new | 112,604 | 26,068 | 7 | 162,350 | 109,504 | 560 | 105 | 0.000604 | 441 | 31 | 688 |
| QCD_Cosmology | today | 115,921 | 23,077 | 4 | 200,540 | 82,533 | 233 | 14 | 3.05e-05 | 164 | 20 | 389 |
| QCD_Cosmology | new | 158,605 | 32,767 | 8 | 300,439 | 153,587 | 302 | 79 | 3.05e-05 | 478 | 25 | 842 |

- **Two or more in a call.** On `QCD_Consistent` they double, from 12,607 calls to 26,068. The most in one call is 7. For the other depths of T there (G at 0): N = 1.25, 30,338; N = 2, 21,164; N = 2.25, 19,334; today's stop, 12,609.
- **The closest pairs** on both QCD cosmologies are a tiny fraction of a radian apart: 6.0e-4 rad on `QCD_Consistent` and 3.0e-5 rad on `QCD_Cosmology`, where the same pair is there today. On LambdaCDM the closest are 2.5e4 rad apart, an early and a late point.
- **Near-misses.** At the new places 109,504 calls on `QCD_Consistent` have a minimum of the rate that the integrator would treat as a point.
- **Near an end.** Of the 3,165 points on `QCD_Consistent` at the new places, 441 lie within π rad of the top of their sub-interval, 31 of a lower edge, and 688 of the first response that consumes them. A point can be in more than one of these.

Files: `out/q8.json`, `out/q8.md`; `out/count_candidates/q7.json`; `out/count/*.summary.json`, keys `pairs`, `ends`, `near_misses`.

### Q9. Does the integrator find every point that Part B finds?

**It finds every root of the rate it is given, with one exception. On `QCD_Cosmology` the rate it is given is not quite the exact one, so some points are moved, and one pair of points is not there.** Part B uses the exact phases' rates, and the integrator the rates that the production splines give.

Of the 120 sampled calls, 109 agree with Part B to 1e-3 in log(1+z). The other 11:
- **Ten on `QCD_Cosmology`** (calls 03, 05, 07, 09, 11, 13, 14, 15, 17, 25). In nine the same number of points is found, moved by up to 0.014. In the tenth, call 17, Part B has 4 points inside the call and the integrator 2, moved by 0.019 and 0.025. The other two, a close pair at log(1+z) = 29.145 and 29.178, are not roots of the consumed rate at all. The integrator lists near-misses there.
- **One on `QCD_Consistent`** (call 23). The consumed rate has its root at 25.1121504, as Part B says. The integrator treats it as part of the call's end, at 25.1127. This is the exception. Its declared error held.
- None on LambdaCDM.

In nine of the ten, G's consumed phase rate differs from the exact one by up to 0.2 %. T's differs by 6e-6 or less, but by up to 4.5e-4 in calls 15 and 17. In the tenth, call 14, G's differs by 8e-5 and T's by 4e-4. Why G's differs was not established (`issues.md` I4).

Files: `out/q9.json`; `out/where.json`, keys `rates_at_points`, `worst_factor`; `out/refs_scores.json`.

### Q10. Do the declared errors hold on the sample?

**On 114 of 120 calls, yes. Five are undecided and one is missed. All six are on `QCD_Cosmology`.** The rule was fixed before the first call (`state/terms.md` D.1). *Confirmed* means that the error and the reference's own error together are within the declared error. *Missed* means that the error, less the reference's, is above it. *Undecided* is anything between.

**The 100 ordinary calls.** The reference has two independent rules over the whole call.

| cosmology | calls | confirmed | undecided | missed | largest error / declared |
|---|---|---|---|---|---|
| LambdaCDM | 31 | 31 | 0 | 0 | 0.0125 |
| `QCD_Consistent` | 34 | 34 | 0 | 0 | 0.0122 |
| `QCD_Cosmology` | 35 | 32 | 3 | 0 | 0.787 (undecided; 0.0179 among the confirmed) |

**The 20 long calls.** The reference has the FCC rule alone over the whole call, at two resolutions and both again halved. QAWO was read only round the points.

| cosmology | calls | confirmed | undecided | missed | largest error / declared |
|---|---|---|---|---|---|
| LambdaCDM | 9 | 9 | 0 | 0 | 0.0183 |
| `QCD_Consistent` | 6 | 6 | 0 | 0 | 0.00246 |
| `QCD_Cosmology` | 5 | 2 | 2 | 1 | 1,204 (the missed call) |

**By class:**

*Ordinary calls: both rules over the whole call*

| cosmology | class | calls | confirmed | undecided | missed | largest error / declared | largest reference error / declared |
|---|---|---|---|---|---|---|---|
| LambdaCDM | early | 8 | 8 | 0 | 0 | 0.0125 (LambdaCDM__05) | 3.21e-05 |
| LambdaCDM | partial | 6 | 6 | 0 | 0 | 0.00083 (LambdaCDM__13) | 0.000428 |
| LambdaCDM | several | 4 | 4 | 0 | 0 | 0.000296 (LambdaCDM__14) | 5.66e-07 |
| LambdaCDM | near an end | 4 | 4 | 0 | 0 | 0.000794 (LambdaCDM__25) | 0.000147 |
| LambdaCDM | near-miss | 4 | 4 | 0 | 0 | 0.00407 (LambdaCDM__27) | 3.05e-06 |
| LambdaCDM | late | 1 | 1 | 0 | 0 | 0.000336 (LambdaCDM__32) | 1.6e-07 |
| LambdaCDM | none | 4 | 4 | 0 | 0 | 0.00583 (LambdaCDM__38) | 4.02e-06 |
| LambdaCDM | all | 31 | 31 | 0 | 0 | 0.0125 (LambdaCDM__05) | 0.000428 |
| QCD_Consistent | early | 8 | 8 | 0 | 0 | 0.0115 (QCD_Consistent__01) | 0.000965 |
| QCD_Consistent | partial | 6 | 6 | 0 | 0 | 0.000853 (QCD_Consistent__11) | 0.00136 |
| QCD_Consistent | several | 7 | 7 | 0 | 0 | 0.0122 (QCD_Consistent__18) | 9e-06 |
| QCD_Consistent | near an end | 4 | 4 | 0 | 0 | 0.00126 (QCD_Consistent__24) | 0.000209 |
| QCD_Consistent | near-miss | 4 | 4 | 0 | 0 | 0.00153 (QCD_Consistent__27) | 1.25e-06 |
| QCD_Consistent | late | 1 | 1 | 0 | 0 | 0.000286 (QCD_Consistent__32) | 1.49e-06 |
| QCD_Consistent | none | 4 | 4 | 0 | 0 | 0.000481 (QCD_Consistent__36) | 7.68e-06 |
| QCD_Consistent | all | 34 | 34 | 0 | 0 | 0.0122 (QCD_Consistent__18) | 0.00136 |
| QCD_Cosmology | early | 8 | 7 | 1 | 0 | 0.0313 (QCD_Cosmology__00) | 1.88 |
| QCD_Cosmology | partial | 6 | 6 | 0 | 0 | 0.000509 (QCD_Cosmology__10) | 0.000349 |
| QCD_Cosmology | several | 8 | 8 | 0 | 0 | 0.0028 (QCD_Cosmology__14) | 1.04e-07 |
| QCD_Cosmology | near an end | 4 | 3 | 1 | 0 | 0.787 (QCD_Cosmology__23) | 5.32 |
| QCD_Cosmology | near-miss | 4 | 4 | 0 | 0 | 0.00118 (QCD_Cosmology__26) | 2.9e-07 |
| QCD_Cosmology | late | 1 | 0 | 1 | 0 | 0.352 (QCD_Cosmology__32) | 2.35 |
| QCD_Cosmology | none | 4 | 4 | 0 | 0 | 0.0179 (QCD_Cosmology__36) | 0.00715 |
| QCD_Cosmology | all | 35 | 32 | 3 | 0 | 0.787 (QCD_Cosmology__23) | 5.32 |

*Long calls: FCC alone over the whole call*

| cosmology | class | calls | confirmed | undecided | missed | largest error / declared | largest reference error / declared |
|---|---|---|---|---|---|---|---|
| LambdaCDM | several | 4 | 4 | 0 | 0 | 0.00462 (LambdaCDM__21) | 9.14e-06 |
| LambdaCDM | late | 5 | 5 | 0 | 0 | 0.0183 (LambdaCDM__35) | 1.28e-05 |
| LambdaCDM | all | 9 | 9 | 0 | 0 | 0.0183 (LambdaCDM__35) | 1.28e-05 |
| QCD_Consistent | several | 1 | 1 | 0 | 0 | 0.000761 (QCD_Consistent__21) | 3.99e-09 |
| QCD_Consistent | late | 5 | 5 | 0 | 0 | 0.00246 (QCD_Consistent__30) | 1.23e-06 |
| QCD_Consistent | all | 6 | 6 | 0 | 0 | 0.00246 (QCD_Consistent__30) | 1.23e-06 |
| QCD_Cosmology | late | 5 | 2 | 2 | 1 | 1.2e+03 (QCD_Cosmology__30) | 573 |
| QCD_Cosmology | all | 5 | 2 | 2 | 1 | 1.2e+03 (QCD_Cosmology__30) | 573 |

**The missed call** is `QCD_Cosmology__30`: a long call with a late point, k = 1.633e5, q = r = 5.048e6, z_r = 1.551, 4.13e9 rad. Its error is 1,204 times the declared error. The reference's own error on it is 573 times, so the miss is by more than the reference's error. It has two parts, which are different things (section 6):
1. **The end value, established.** The call ends at the declared point z = 4.253e7. At that one redshift the integrand is read with the background of the far side, and both the integrator and the reference use that value. With the integrand held to its own side the integrator's answer moves by 1,221 times the declared error.
2. **A remainder of 10.5 times the declared error, cause not established.** It is there with the integrand held to its own side.

**The sample is not a random one.** It was chosen by class, to hold the hard cases. So neither 1 in 120 nor 1 in 40 is a rate, and nothing here says how often a declared error fails over the full set.

**The undecided calls** are described one by one in section 6. Four of the five are undecided because the same end value spoils the reference. This is established.

The verdicts stand as the fixed rule gave them. The readings that explain them were made afterwards, are a diagnosis, and change none.

Files: `out/refs_scores.json`; `out/verdicts.json`, `out/verdicts.md`; `out/where.json`.

### Q11. How large is the missed error, and would another depth avoid it?

**It is 1.13e-7 of the source integral's `total`, and no depth of T that was tried avoids it.** So it is the integrator's and the integrand's, and no reason to move T.

- **At the candidate depths** N = 1.25, 2 and 2.25, and at today's stop, the call is missed every time, by 1,204 times the declared error. The reference's own error is 573 times each time, and the error is 1.13e-7 of `total`.
- **At 14 further depths** it is the same. These went beyond the candidates: N = 1, 1.75, 2.5, 2.75, 3, 3.25 and 3.5, and the extrema at N = 2.325, 2.776, 3.078, 3.491, 3.646, 3.780 and 3.897. The call lies far below every hand-over, which is why the depth does not reach it.
- N = 0 to 0.75 were not tried, because the exact phase refuses T there.
- The remainder alone, 10.5 times the declared error, is 9.9e-10 of `total`.
- **The other 119 calls.** The largest error against `total` is 1.3e-6 among the ordinary calls (`QCD_Cosmology__17`, confirmed), and 3.6e-8 among the other long ones (`QCD_Cosmology__34`, undecided).

Like every long call's, this reference rests on the FCC rule alone over the whole call.

Files: `out/repeats.json`; `out/refs_scores.json`, key `err_in_total`; `out/where.json`, key `readings_inside`.

### Q12. What do the points cost?

Recorded figures only. They are no reason for a depth (README §0.4). Each is the median over the class and, in brackets, the largest. Evaluations are the integrator's own count. The numerical quadrature of a row records none, so a row that is wholly numerical today shows 0. Seconds were taken with up to five calls running at once.

| class | cosmology | calls | the call: evaluations | seconds | the row, new: evaluations | seconds | the row, today: evaluations | seconds |
|---|---|---|---|---|---|---|---|---|
| early | LambdaCDM | 8 | 21.5 (29) | 0.626 (1.44) | 320 (759) | 1.57 (3.56) | 392 (1.08e+03) | 1.03 (3.67) |
| early | QCD_Consistent | 8 | 49.5 (301) | 0.79 (3.3) | 459 (1.37e+03) | 3.8 (8.97) | 396 (1.54e+03) | 3.37 (9.12) |
| early | QCD_Cosmology | 8 | 34 (422) | 1.53 (18.6) | 1.79e+03 (9.84e+03) | 40.8 (191) | 1.35e+03 (9.75e+03) | 32.7 (181) |
| partial | LambdaCDM | 6 | 14 (38) | 0.0322 (0.0717) | 358 (896) | 1.3 (2.99) | 288 (849) | 1.12 (2.44) |
| partial | QCD_Consistent | 6 | 14 (22) | 0.0718 (0.103) | 344 (1.37e+03) | 3.26 (7.85) | 660 (1.4e+03) | 3.35 (7.9) |
| partial | QCD_Cosmology | 6 | 14 (14) | 0.885 (1.06) | 1.13e+03 (5.42e+03) | 37.1 (96.8) | 1.06e+03 (5.83e+03) | 32.9 (106) |
| several | LambdaCDM | 8 | 244 (290) | 1.43 (1.79) | 984 (1.13e+03) | 3.48 (3.7) | 1.14e+03 (1.27e+03) | 2.8 (3.28) |
| several | QCD_Consistent | 8 | 66.5 (370) | 2.73 (4.3) | 904 (1.46e+03) | 7.73 (9.56) | 947 (2.59e+03) | 7.3 (11.8) |
| several | QCD_Cosmology | 8 | 43 (757) | 1.69 (35.1) | 1.82e+03 (9.46e+03) | 75.4 (202) | 1.8e+03 (9.39e+03) | 69.1 (199) |
| near an end | LambdaCDM | 4 | 18 (38) | 0.0418 (0.0699) | 48 (80) | 0.11 (0.138) | 0 (0) | 0.00114 (0.00126) |
| near an end | QCD_Consistent | 4 | 22 (86) | 0.152 (1.42) | 82 (912) | 0.637 (7.03) | 3.5 (655) | 0.0162 (5.69) |
| near an end | QCD_Cosmology | 4 | 118 (166) | 5.38 (7.26) | 525 (8.97e+03) | 12 (190) | 0 (9.05e+03) | 0.00198 (191) |
| near-miss | LambdaCDM | 4 | 14 (29) | 0.724 (1.48) | 228 (719) | 1.83 (3.62) | 392 (825) | 1.37 (3.02) |
| near-miss | QCD_Consistent | 4 | 7 (269) | 0.0456 (1.94) | 409 (973) | 3.23 (8.25) | 616 (1.32e+03) | 3.88 (8.31) |
| near-miss | QCD_Cosmology | 4 | 7 (7) | 0.529 (0.532) | 1.58e+03 (3.13e+03) | 38.7 (81.7) | 1.3e+03 (2.69e+03) | 27.9 (63.4) |
| late | LambdaCDM | 6 | 374 (428) | 1.3 (1.96) | 1.08e+03 (1.45e+03) | 3.64 (4.3) | 1.03e+03 (1.24e+03) | 3.26 (3.43) |
| late | QCD_Consistent | 6 | 348 (516) | 4.04 (4.98) | 1.53e+03 (1.64e+03) | 9.36 (10.4) | 1.6e+03 (1.89e+03) | 8.8 (10) |
| late | QCD_Cosmology | 6 | 416 (892) | 3.79 (8.69) | 5.98e+03 (1.1e+04) | 122 (225) | 6e+03 (1.08e+04) | 125 (220) |
| none | LambdaCDM | 4 | 7 (7) | 0.0159 (0.0161) | 61 (81) | 0.0902 (0.123) | 0 (0) | 0.00117 (0.0021) |
| none | QCD_Consistent | 4 | 7 (7) | 0.0386 (0.0391) | 65 (81) | 0.161 (0.185) | 0 (0) | 0.00213 (0.00272) |
| none | QCD_Cosmology | 4 | 7 (23) | 0.487 (0.747) | 106 (207) | 1.17 (3.64) | 0 (0) | 0.00328 (0.00509) |

Files: `out/cost.json`, `out/cost.md`.

---

## 2. Each side against depth

From `out/partA/tables_partA.md` §2. `bar holds` is the number of k at which the phase side holds prompt 18's bar in T and in dT/dz. `k refused` is where production's constructor refuses the depth. x_T is T's own argument, k c_s tau.

### LambdaCDM: each side against depth (5 k)

| label | k | N | x_T | E_num^T | E_num^dT | E_rep^T | E_rep^dT | E_f | S | S_f | bar holds, both | k refused (omega^2 < 0) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N=0 | 5 | 5.39e-11 | 0.577 | 3.65e-10 (3.7e-10) | 6.06e-09 (6.1e-09) | 5.42e-09 (5.4e-09) | 1.11e-05 (1.1e-05) | 1.93e-08 (5e-08) | 1.11e-05 (1.1e-05) | 1.11e-05 (1.1e-05) | 0 | 5 |
| N=0.25 | 5 | 0.25 | 0.741 | 5.19e-10 (5.3e-10) | 7.88e-09 (8.5e-09) | 3.45e-09 (3.7e-09) | 4.49e-06 (4.9e-06) | 1.93e-08 (5e-08) | 4.49e-06 (4.9e-06) | 4.49e-06 (4.9e-06) | 0 | 5 |
| N=0.5 | 5 | 0.5 | 0.952 | 6.38e-10 (6.9e-10) | 9.09e-09 (1e-08) | 1.07e-09 (1.4e-09) | 1.21e-07 (3e-07) | 1.93e-08 (5e-08) | 1.21e-07 (3e-07) | 1.21e-07 (3e-07) | 3 | 5 |
| N=0.75 | 5 | 0.75 | 1.22 | 5.4e-10 (7.4e-10) | 7.83e-09 (1e-08) | 5.54e-09 (5.7e-09) | 1.44e-06 (1.5e-06) | 1.93e-08 (5e-08) | 1.44e-06 (1.5e-06) | 1.44e-06 (1.5e-06) | 1 | 5 |
| N=1 | 5 | 1 | 1.57 | 5.4e-10 (7.4e-10) | 7.61e-09 (1e-08) | 5.92e-09 (6e-09) | 1.24e-06 (1.2e-06) | 1.93e-08 (5e-08) | 1.24e-06 (1.2e-06) | 1.24e-06 (1.2e-06) | 0 | 0 |
| N=1.25 | 5 | 1.25 | 2.02 | 3.12e-09 (3.2e-09) | 2.56e-08 (2.7e-08) | 2.17e-09 (2.3e-09) | 5.12e-07 (5.3e-07) | 1.93e-08 (5e-08) | 5.12e-07 (5.3e-07) | 5.12e-07 (5.3e-07) | 2 | 0 |
| N=1.5 | 5 | 1.5 | 2.59 | 9.49e-09 (9.7e-09) | 6.98e-08 (7.1e-08) | 1.63e-09 (1.7e-09) | 5.88e-08 (6.8e-08) | 5.94e-08 (6.2e-08) | 6.98e-08 (7.1e-08) | 6.98e-08 (7.1e-08) | 5 | 0 |
| N=1.75 | 5 | 1.75 | 3.32 | 1.9e-08 (2e-08) | 9.09e-08 (1.1e-07) | 2.49e-09 (2.5e-09) | 5.73e-08 (5.7e-08) | 1.02e-07 (1.3e-07) | 9.09e-08 (1.1e-07) | 1.02e-07 (1.3e-07) | 5 | 0 |
| N=2 | 5 | 2 | 4.27 | 1.7e-08 (2.3e-08) | 9.02e-08 (1.1e-07) | 4.12e-10 (5.1e-10) | 1.05e-08 (1.4e-08) | 1.02e-06 (1.1e-06) | 9.02e-08 (1.1e-07) | 1.02e-06 (1.1e-06) | 5 | 0 |
| N=2.25 | 5 | 2.25 | 5.48 | 3.57e-07 (4.5e-07) | 5.16e-07 (5.4e-07) | 1.19e-09 (1.2e-09) | 1.02e-08 (1.1e-08) | 1.26e-06 (1.4e-06) | 5.16e-07 (5.4e-07) | 1.26e-06 (1.4e-06) | 5 | 0 |
| min#1 | 5 | 2.3 | 5.76 | 7.32e-07 (7.6e-07) | 5.88e-07 (6e-07) | 1.12e-09 (1.2e-09) | 5.43e-09 (7.2e-09) | 2.29e-06 (2.5e-06) | 7.32e-07 (7.6e-07) | 2.29e-06 (2.5e-06) | 5 | 0 |
| N=2.5 | 5 | 2.5 | 7.03 | 7.33e-07 (1e-06) | 5.48e-07 (7.4e-07) | 2.71e-10 (3.7e-10) | 1.84e-08 (1.9e-08) | 5.44e-06 (7.1e-06) | 7.33e-07 (1e-06) | 5.44e-06 (7.1e-06) | 5 | 0 |
| N=2.75 | 5 | 2.75 | 9.03 | 5.1e-06 (5.3e-06) | 3.47e-06 (4.4e-06) | 4.9e-10 (5.6e-10) | 3.29e-09 (4.3e-09) | 2.23e-05 (2.5e-05) | 5.1e-06 (5.3e-06) | 2.23e-05 (2.5e-05) | 5 | 0 |
| max#1 | 5 | 2.76 | 9.1 | 5.16e-06 (5.5e-06) | 3.41e-06 (4.4e-06) | 4.51e-10 (5.4e-10) | 1.81e-09 (3.8e-09) | 2.31e-05 (2.7e-05) | 5.16e-06 (5.5e-06) | 2.31e-05 (2.7e-05) | 5 | 0 |
| N=3 | 5 | 3 | 11.6 | 7.12e-06 (8.1e-06) | 1.37e-05 (1.6e-05) | 4.43e-10 (4.8e-10) | 8.7e-09 (9.9e-09) | 7.5e-05 (7.7e-05) | 1.37e-05 (1.6e-05) | 7.5e-05 (7.7e-05) | 5 | 0 |
| min#2 | 5 | 3.06 | 12.3 | 1.84e-05 (1.9e-05) | 1.17e-05 (1.5e-05) | 3.3e-10 (4.2e-10) | 1.18e-09 (2e-09) | 9e-05 (0.0001) | 1.84e-05 (1.9e-05) | 9e-05 (0.0001) | 5 | 0 |
| N=3.25 | 5 | 3.25 | 14.9 | 1.99e-05 (2.9e-05) | 3.5e-05 (3.6e-05) | 2.44e-10 (4.1e-10) | 4.22e-09 (5.3e-09) | 0.000241 (0.0003) | 3.5e-05 (3.6e-05) | 0.000241 (0.0003) | 5 | 0 |
| max#2 | 5 | 3.29 | 15.5 | 4.5e-05 (4.8e-05) | 3.13e-05 (4.1e-05) | 4.16e-10 (5.6e-10) | 1.03e-09 (1.3e-09) | 0.000265 (0.0003) | 4.5e-05 (4.8e-05) | 0.000265 (0.0003) | 5 | 0 |
| min#3 | 5 | 3.48 | 18.7 | 9.4e-05 (0.0001) | 7.07e-05 (9e-05) | 3.63e-10 (4.5e-10) | 9.82e-10 (1.5e-09) | 0.000685 (0.00075) | 9.4e-05 (0.0001) | 0.000685 (0.00075) | 5 | 0 |
| N=3.5 | 5 | 3.5 | 19.1 | 0.000101 (0.0001) | 7.04e-05 (9.1e-05) | 2.87e-10 (3.5e-10) | 2.44e-09 (3.3e-09) | 0.00102 (0.0011) | 0.000101 (0.0001) | 0.00102 (0.0011) | 5 | 0 |
| max#3 | 5 | 3.63 | 21.9 | 0.000171 (0.00018) | 0.000141 (0.00017) | 3.3e-10 (3.9e-10) | 7.74e-10 (1.1e-09) | 0.0014 (0.0017) | 0.000173 (0.00018) | 0.0014 (0.0017) | 5 | 0 |
| min#4 | 5 | 3.77 | 25 | 0.000267 (0.0003) | 0.000256 (0.0003) | 3.74e-10 (4.3e-10) | 8.24e-10 (1.1e-09) | 0.00235 (0.0036) | 0.000296 (0.0003) | 0.00235 (0.0036) | 5 | 0 |
| max#4 | 5 | 3.89 | 28.2 | 0.000458 (0.00055) | 0.000436 (0.00052) | 4.25e-10 (4.6e-10) | 9.31e-10 (1.1e-09) | 0.00662 (0.0081) | 0.000458 (0.00055) | 0.00662 (0.0081) | 5 | 0 |
| min#5 | 5 | 3.99 | 31.3 | 0.000638 (0.00096) | 0.00069 (0.0007) | 4.62e-10 (5.4e-10) | 7.97e-10 (1e-09) | 0.00964 (0.014) | 0.000705 (0.00096) | 0.00964 (0.014) | 5 | 0 |

Each entry: the median over k (the largest).

### QCD_Cosmology: each side against depth (50 k)

| label | k | N | x_T | E_num^T | E_num^dT | E_rep^T | E_rep^dT | E_f | S | S_f | bar holds, both | k refused (omega^2 < 0) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N=0 | 50 | -2.49e-11 | 0.577 | 3.77e-09 (7.6e-06) | 1.69e-08 (6e-05) | 2.73e-08 (0.00065) | 8.41e-06 (0.0015) | 6.19e-06 (3.1e-05) | 8.77e-06 (0.0015) | 2.76e-05 (0.0015) | 1 | 50 |
| N=0.25 | 50 | 0.25 | 0.74 | 4.33e-09 (7.6e-06) | 1.69e-08 (6e-05) | 2.66e-08 (0.00065) | 4.33e-06 (0.0015) | 6.46e-06 (3.1e-05) | 7.6e-06 (0.0015) | 2.63e-05 (0.0015) | 2 | 50 |
| N=0.5 | 50 | 0.5 | 0.951 | 4.83e-09 (7.6e-06) | 1.69e-08 (6e-05) | 2.55e-08 (0.00065) | 1.67e-06 (0.0015) | 6.46e-06 (3.1e-05) | 7.27e-06 (0.0015) | 2.75e-05 (0.0015) | 14 | 50 |
| N=0.75 | 50 | 0.75 | 1.22 | 5.21e-09 (7.6e-06) | 2.1e-08 (6e-05) | 2.16e-08 (0.00065) | 1.83e-06 (0.0015) | 6.46e-06 (3.1e-05) | 7.21e-06 (0.0015) | 2.63e-05 (0.0015) | 13 | 50 |
| N=1 | 50 | 1 | 1.57 | 6.87e-09 (7.6e-06) | 8.1e-07 (6e-05) | 1.94e-08 (0.00065) | 1.46e-06 (0.0015) | 6.89e-06 (3.1e-05) | 6.95e-06 (0.0015) | 2.63e-05 (0.0015) | 12 | 3 |
| N=1.25 | 50 | 1.25 | 2.01 | 7.68e-09 (7.6e-06) | 1.6e-06 (6e-05) | 1.8e-08 (0.00065) | 9.85e-07 (0.0015) | 6.91e-06 (3.1e-05) | 6.78e-06 (0.0015) | 2.63e-05 (0.0015) | 17 | 0 |
| N=1.5 | 50 | 1.5 | 2.58 | 1.19e-08 (7.6e-06) | 1.86e-06 (6e-05) | 1.64e-08 (0.00065) | 1.51e-07 (0.0015) | 6.91e-06 (3.1e-05) | 6.63e-06 (0.0015) | 2.63e-05 (0.0015) | 28 | 0 |
| N=1.75 | 50 | 1.75 | 3.32 | 1.84e-08 (7.6e-06) | 2.08e-06 (6e-05) | 1.42e-08 (0.00065) | 8.67e-08 (0.0015) | 6.91e-06 (3.1e-05) | 7.49e-06 (0.0015) | 2.63e-05 (0.0015) | 30 | 0 |
| N=2 | 50 | 2 | 4.26 | 2.18e-08 (7.6e-06) | 3.12e-06 (6e-05) | 1.2e-08 (0.00065) | 1.19e-07 (0.0015) | 1.09e-05 (5.3e-05) | 7.68e-06 (0.0015) | 2.75e-05 (0.0015) | 29 | 0 |
| N=2.25 | 50 | 2.25 | 5.47 | 2.79e-07 (7.6e-06) | 3.12e-06 (6e-05) | 1.2e-08 (0.00065) | 2.06e-08 (0.0015) | 1.35e-05 (5.3e-05) | 7.55e-06 (0.0015) | 2.75e-05 (0.0015) | 31 | 0 |
| min#1 | 50 | 2.3 | 5.8 | 4.38e-07 (7.6e-06) | 3.41e-06 (6e-05) | 9.92e-09 (0.00065) | 2.39e-08 (0.0015) | 1.35e-05 (5.3e-05) | 7.21e-06 (0.0015) | 2.75e-05 (0.0015) | 32 | 0 |
| N=2.5 | 50 | 2.5 | 7.02 | 8.57e-07 (7.6e-06) | 3.54e-06 (6e-05) | 9.32e-09 (0.00065) | 3.8e-08 (0.0015) | 1.73e-05 (5.3e-05) | 7.9e-06 (0.0015) | 3.01e-05 (0.0015) | 33 | 0 |
| N=2.75 | 50 | 2.75 | 9.01 | 3.73e-06 (7.6e-06) | 4.66e-06 (6e-05) | 8.95e-09 (0.00065) | 1.38e-08 (0.0015) | 2.35e-05 (7.7e-05) | 7.21e-06 (0.0015) | 2.93e-05 (0.0015) | 34 | 0 |
| max#1 | 50 | 2.76 | 9.13 | 3.85e-06 (7.6e-06) | 4.66e-06 (6e-05) | 8.93e-09 (0.00065) | 9.59e-09 (0.0015) | 2.45e-05 (7.7e-05) | 6.95e-06 (0.0015) | 2.89e-05 (0.0015) | 34 | 0 |
| N=3 | 50 | 3 | 11.6 | 6.01e-06 (1.7e-05) | 1.17e-05 (6e-05) | 6.34e-09 (0.00065) | 1.37e-08 (0.0015) | 6.8e-05 (9.5e-05) | 1.55e-05 (0.0015) | 7.21e-05 (0.0015) | 36 | 0 |
| min#2 | 50 | 3.06 | 12.4 | 1.58e-05 (2.2e-05) | 1.11e-05 (6e-05) | 6.57e-09 (0.00065) | 7.68e-09 (0.0015) | 7.73e-05 (0.00012) | 1.77e-05 (0.0015) | 7.93e-05 (0.0015) | 36 | 0 |
| N=3.25 | 50 | 3.25 | 14.9 | 1.89e-05 (3.2e-05) | 3.19e-05 (6e-05) | 6.28e-09 (0.00065) | 9.1e-09 (0.0015) | 0.000208 (0.00033) | 3.44e-05 (0.0015) | 0.00021 (0.0015) | 37 | 0 |
| max#2 | 50 | 3.3 | 15.6 | 3.3e-05 (6.7e-05) | 3.03e-05 (6e-05) | 7.35e-09 (0.00065) | 6.14e-09 (0.0015) | 0.000231 (0.00044) | 3.87e-05 (0.0015) | 0.000234 (0.0015) | 38 | 0 |
| min#3 | 50 | 3.48 | 18.7 | 7.98e-05 (0.00014) | 6.32e-05 (8.9e-05) | 5.98e-09 (0.00065) | 5.49e-09 (0.0015) | 0.00052 (0.00084) | 8.74e-05 (0.0015) | 0.000524 (0.0015) | 39 | 0 |
| N=3.5 | 50 | 3.5 | 19.1 | 8.31e-05 (0.00014) | 6.37e-05 (8.9e-05) | 5.91e-09 (0.00065) | 5.45e-09 (0.0015) | 0.000644 (0.0011) | 9.14e-05 (0.0015) | 0.000654 (0.0015) | 39 | 0 |
| max#3 | 50 | 3.64 | 21.9 | 0.000148 (0.00026) | 0.000122 (0.00017) | 5.59e-09 (0.00065) | 5.19e-09 (0.0015) | 0.00117 (0.0019) | 0.000153 (0.0015) | 0.00117 (0.0019) | 40 | 0 |
| min#4 | 50 | 3.77 | 25.1 | 0.000213 (0.00037) | 0.000194 (0.0003) | 5.78e-09 (0.00065) | 5.11e-09 (0.0015) | 0.00174 (0.0036) | 0.000248 (0.0015) | 0.00174 (0.0036) | 41 | 0 |
| max#4 | 50 | 3.89 | 28.2 | 0.000378 (0.00058) | 0.00036 (0.00056) | 5.43e-09 (0.00065) | 5.29e-09 (0.0015) | 0.00407 (0.0079) | 0.000414 (0.0015) | 0.00407 (0.0079) | 41 | 0 |
| min#5 | 27 | 4 | 31.3 | 0.000496 (0.0011) | 0.00057 (0.00099) | 8.85e-09 (0.00065) | 8.98e-09 (0.0015) | 0.00638 (0.011) | 0.000625 (0.0015) | 0.00638 (0.011) | 20 | 0 |

Each entry: the median over k (the largest).

### QCD_Consistent: each side against depth (50 k)

| label | k | N | x_T | E_num^T | E_num^dT | E_rep^T | E_rep^dT | E_f | S | S_f | bar holds, both | k refused (omega^2 < 0) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N=0 | 50 | -3.26e-11 | 0.577 | 3.73e-09 (6.7e-07) | 6.99e-08 (3.1e-06) | 8.15e-08 (7e-07) | 1.15e-05 (0.00034) | 5.06e-06 (1.3e-05) | 1.15e-05 (0.00034) | 1.17e-05 (0.00034) | 1 | 50 |
| N=0.25 | 50 | 0.25 | 0.741 | 3.8e-09 (6.7e-07) | 9.03e-08 (3.1e-06) | 8.35e-08 (7e-07) | 4.88e-06 (0.00032) | 5.06e-06 (1.3e-05) | 4.88e-06 (0.00032) | 7.12e-06 (0.00032) | 2 | 50 |
| N=0.5 | 50 | 0.5 | 0.951 | 3.8e-09 (6.7e-07) | 1.06e-07 (3.1e-06) | 9.28e-08 (7e-07) | 2.69e-06 (0.00019) | 5.06e-06 (1.3e-05) | 2.69e-06 (0.00019) | 6.74e-06 (0.00019) | 8 | 50 |
| N=0.75 | 50 | 0.75 | 1.22 | 3.8e-09 (6.7e-07) | 1.07e-07 (3.1e-06) | 8.17e-08 (7e-07) | 2.46e-06 (0.00015) | 5.06e-06 (1.3e-05) | 2.46e-06 (0.00015) | 6.74e-06 (0.00015) | 11 | 50 |
| N=1 | 50 | 1 | 1.57 | 3.9e-09 (6.7e-07) | 1.1e-07 (3.1e-06) | 7.02e-08 (7e-07) | 1.94e-06 (8e-05) | 5.06e-06 (1.3e-05) | 1.94e-06 (8e-05) | 6.74e-06 (8e-05) | 1 | 3 |
| N=1.25 | 50 | 1.25 | 2.01 | 3.99e-09 (6.7e-07) | 1.14e-07 (3.1e-06) | 6.18e-08 (7e-07) | 1.14e-06 (8.7e-05) | 5.06e-06 (1.3e-05) | 1.14e-06 (8.7e-05) | 5.71e-06 (8.7e-05) | 15 | 0 |
| N=1.5 | 50 | 1.5 | 2.58 | 8.98e-09 (6.7e-07) | 1.14e-07 (3.1e-06) | 6.69e-08 (7e-07) | 4.18e-07 (2.8e-05) | 5.06e-06 (1.3e-05) | 4.62e-07 (2.8e-05) | 5.8e-06 (2.8e-05) | 22 | 0 |
| N=1.75 | 50 | 1.75 | 3.32 | 1.79e-08 (6.7e-07) | 1.16e-07 (3.1e-06) | 3.32e-08 (7e-07) | 3.51e-07 (5.7e-05) | 5.06e-06 (1.3e-05) | 4.62e-07 (5.7e-05) | 5.8e-06 (5.7e-05) | 23 | 0 |
| N=2 | 50 | 2 | 4.26 | 1.81e-08 (6.7e-07) | 1.17e-07 (3.1e-06) | 2.84e-08 (2.3e-06) | 3.68e-07 (0.00018) | 5.06e-06 (1.3e-05) | 4.18e-07 (0.00018) | 6.89e-06 (0.00018) | 24 | 0 |
| N=2.25 | 50 | 2.25 | 5.47 | 2.86e-07 (6.7e-07) | 4.7e-07 (3.1e-06) | 1.07e-08 (1.5e-06) | 1.44e-07 (9.2e-05) | 5.06e-06 (1.3e-05) | 5.45e-07 (9.2e-05) | 6.89e-06 (9.2e-05) | 27 | 0 |
| min#1 | 50 | 2.3 | 5.79 | 6.44e-07 (9e-07) | 5.32e-07 (3.1e-06) | 1.37e-08 (2.7e-06) | 7.22e-08 (5.2e-05) | 5.06e-06 (1.3e-05) | 7.59e-07 (5.2e-05) | 5.8e-06 (5.2e-05) | 29 | 0 |
| N=2.5 | 50 | 2.5 | 7.02 | 7.15e-07 (1.1e-06) | 5.69e-07 (3.1e-06) | 8.91e-09 (2.1e-06) | 1.07e-07 (0.00011) | 6.55e-06 (1.3e-05) | 1.02e-06 (0.00011) | 7.72e-06 (0.00011) | 29 | 0 |
| N=2.75 | 50 | 2.75 | 9.01 | 3.96e-06 (5.3e-06) | 3.51e-06 (4.6e-06) | 6.6e-09 (2.7e-06) | 3.45e-08 (3.3e-05) | 1.78e-05 (2.5e-05) | 4.59e-06 (3.3e-05) | 1.86e-05 (3.3e-05) | 32 | 0 |
| max#1 | 50 | 2.76 | 9.13 | 4.6e-06 (5.6e-06) | 3.2e-06 (4.6e-06) | 6.48e-09 (2.7e-06) | 8.57e-09 (1.6e-05) | 2.15e-05 (2.7e-05) | 4.75e-06 (1.6e-05) | 2.15e-05 (2.7e-05) | 34 | 0 |
| N=3 | 50 | 3 | 11.6 | 6.46e-06 (1.5e-05) | 1.24e-05 (1.6e-05) | 3.72e-09 (4e-06) | 2.64e-08 (6.3e-05) | 7.24e-05 (9.8e-05) | 1.29e-05 (6.3e-05) | 7.24e-05 (9.8e-05) | 33 | 0 |
| min#2 | 50 | 3.06 | 12.4 | 1.71e-05 (1.9e-05) | 1.12e-05 (1.6e-05) | 6.39e-09 (2.9e-06) | 4.26e-09 (1e-05) | 8.75e-05 (0.0001) | 1.71e-05 (1.9e-05) | 8.75e-05 (0.0001) | 35 | 0 |
| N=3.25 | 50 | 3.25 | 14.9 | 1.97e-05 (3.1e-05) | 3.25e-05 (3.6e-05) | 3.44e-09 (2.2e-06) | 1.86e-08 (3.7e-05) | 0.000224 (0.00031) | 3.27e-05 (3.7e-05) | 0.000224 (0.00031) | 35 | 0 |
| max#2 | 50 | 3.29 | 15.6 | 4.05e-05 (4.8e-05) | 3.01e-05 (4.3e-05) | 4.95e-09 (3.6e-06) | 4.08e-09 (3.2e-06) | 0.000235 (0.00031) | 4.05e-05 (4.8e-05) | 0.000235 (0.00031) | 37 | 0 |
| min#3 | 50 | 3.48 | 18.7 | 8.88e-05 (0.00011) | 6.76e-05 (9.4e-05) | 5.16e-09 (2.5e-06) | 3.94e-09 (9.7e-06) | 0.000574 (0.00077) | 8.88e-05 (0.00011) | 0.000574 (0.00077) | 38 | 0 |
| N=3.5 | 50 | 3.5 | 19.1 | 9.17e-05 (0.00011) | 6.63e-05 (9.4e-05) | 5.14e-09 (2.3e-06) | 5.76e-09 (2e-05) | 0.000723 (0.0011) | 9.17e-05 (0.00011) | 0.000723 (0.0011) | 38 | 0 |
| max#3 | 50 | 3.64 | 21.9 | 0.00016 (0.00022) | 0.000132 (0.00018) | 3.75e-09 (1.8e-06) | 3.63e-09 (4.2e-06) | 0.00122 (0.002) | 0.00016 (0.00022) | 0.00122 (0.002) | 40 | 0 |
| min#4 | 50 | 3.77 | 25.1 | 0.00026 (0.00032) | 0.000232 (0.00031) | 3.79e-09 (1.4e-06) | 3.52e-09 (3e-06) | 0.00228 (0.0046) | 0.00026 (0.00032) | 0.00228 (0.0046) | 41 | 0 |
| max#4 | 50 | 3.89 | 28.2 | 0.000407 (0.00061) | 0.000404 (0.00056) | 3.34e-09 (1.5e-06) | 3.56e-09 (3e-06) | 0.00467 (0.0091) | 0.000423 (0.00061) | 0.00467 (0.0091) | 42 | 0 |
| min#5 | 30 | 3.99 | 31.3 | 0.000621 (0.00098) | 0.000659 (0.0008) | 2.2e-09 (1.6e-06) | 2.35e-09 (4.1e-06) | 0.00866 (0.014) | 0.000661 (0.00098) | 0.00866 (0.014) | 25 | 0 |

Each entry: the median over k (the largest).

## 3. The criteria's picks and their cost

From `out/partA/tables_partA.md` §3.

| criterion | cosmology | pick | N | k refused | S at the pick | S_f at the pick | S at 1.5 / pick: medians | largest | worst k | S_f: medians | largest | worst k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Q8-a | QCD_Consistent | max#2 | 3.29 | 0 | 4.05e-05 | 0.000235 | 0.0114 | 0.585 | 0.621 | 0.0247 | 0.09 | 0.111 |
| Q8-b | QCD_Consistent | N=2 | 2 | 0 | 4.18e-07 | 6.89e-06 | 1.11 | 0.158 | 37.3 | 0.841 | 0.158 | 17.1 |
| Q8-c | QCD_Consistent | N=1.25 | 1.25 | 0 | 1.14e-06 | 5.71e-06 | 0.405 | 0.323 | 15.2 | 1.02 | 0.323 | 14 |
| Q8-d | QCD_Consistent | N=2.25 | 2.25 | 0 | 5.45e-07 | 6.89e-06 | 0.849 | 0.303 | 60.4 | 0.841 | 0.303 | 16.2 |
| Q8-a | QCD_Cosmology | max#2 | 3.3 | 0 | 3.87e-05 | 0.000234 | 0.171 | 1 | 1 | 0.113 | 1 | 1 |
| Q8-b | QCD_Cosmology | N=1.5 | 1.5 | 0 | 6.63e-06 | 2.63e-05 | 1 | 1 | 1 | 1 | 1 | 1 |
| Q8-c | QCD_Cosmology | N=0.25 | 0.25 | 50 | 7.6e-06 | 2.63e-05 | 0.872 | 1 | 2.77 | 1 | 1 | 2.29 |
| Q8-d | QCD_Cosmology | N=1.75 | 1.75 | 0 | 7.49e-06 | 2.63e-05 | 0.885 | 1 | 4.99 | 1 | 1 | 1 |

- QCD_Consistent, median S: least 4.178794e-07; 1.5 is 4.620546e-07; within 10 %: N=2; within a factor 2: N=1.5, N=1.75, N=2, N=2.25, min#1.
- QCD_Consistent, median S_f: least 5.709536e-06; 1.5 is 5.796581e-06; within 10 %: N=1.25, N=1.5, N=1.75, min#1; within a factor 2: N=0.25, N=0.5, N=0.75, N=1, N=1.25, N=1.5, N=1.75, N=2, N=2.25, min#1, N=2.5.
- QCD_Cosmology, median S: least 6.626465e-06; 1.5 is 6.626465e-06; within 10 %: N=0.5, N=0.75, N=1, N=1.25, N=1.5, min#1, N=2.75, max#1; within a factor 2: N=0, N=0.25, N=0.5, N=0.75, N=1, N=1.25, N=1.5, N=1.75, N=2, N=2.25, min#1, N=2.5, N=2.75, max#1.
- QCD_Cosmology, median S_f: least 2.63401e-05; 1.5 is 2.63401e-05; within 10 %: N=0, N=0.25, N=0.5, N=0.75, N=1, N=1.25, N=1.5, N=1.75, N=2, N=2.25, min#1, max#1; within a factor 2: N=0, N=0.25, N=0.5, N=0.75, N=1, N=1.25, N=1.5, N=1.75, N=2, N=2.25, min#1, N=2.5, N=2.75, max#1.

Picks other than 1.5 on QCD_Consistent: ['N=1.25', 'N=2', 'N=2.25', 'max#2']; allowed by production's constructor at every k: ['N=1.25', 'N=2', 'N=2.25', 'max#2'].

The gain from today's stop to 1.5 (median over k, then largest over largest):

| cosmology | num_T | num_dT | rep_T | rep_dT | E_f | S | S_f |
|---|---|---|---|---|---|---|---|
| QCD_Consistent | 4.5e+03; 71 | 264; 13.7 | 0.0741; 5.11 | 0.00977; 0.115 | 46.5; 23.2 | 87.5; 1.71 | 40.5; 11.1 |
| QCD_Cosmology | 2.78e+03; 8.92 | 16.3; 1 | 0.448; 1 | 0.0408; 1 | 33.4; 14.4 | 5.84; 1 | 8.88; 1 |

Which error sets S, over the k: {'QCD_Consistent|max#2': {'num_T': 38, 'num_dT': 12}, 'QCD_Consistent|N=1.5': {'num_dT': 20, 'rep_dT': 30}, 'QCD_Cosmology|max#2': {'num_T': 22, 'num_dT': 21, 'rep_dT': 7}, 'QCD_Cosmology|N=1.5': {'num_dT': 28, 'rep_dT': 22}}

## 4. The fine scan, the two QCD cosmologies k by k, the ripple, and the floor's causes

These tables are long and are kept in `out/partA/tables_partA.md`: §4 the fine scan (Q3), §5 k by k (Q4), §6 the ripple (Q5), §7 the floor and the split splines (Q6). Their figures are in Q3 to Q6 above.

## 5. The counts

How a point is found is in `scripts/b29a_count.py` and `state/terms.md` C. Every group of every regime with an oscillating factor was scanned, on a grid 16 times finer than the source grid, and each minimum of |rate| was looked at for a pair of roots.

- **Density.** With half of the fine grid the count is the same on all three cosmologies: the same 5,021, 5,862 and 6,418 points, moved by at most 1.1e-13 in log(1+z) (`out/count/density.json`).
- **Early and late.** The early points and the late ones are separated by an empty stretch: 5.0e4 to 6.8e9 on LambdaCDM, 5.0e4 to 3.4e8 on `QCD_Consistent`, and 5.0e4 to 2.9e8 on `QCD_Cosmology`. The divide at 1e5 lies in all three (`out/count/*.summary.json`, key `gap`).
- **Gained and lost.** On `QCD_Consistent` the new places add 230 points of `G+q+r` that the hand-over itself makes, 127 where the sound speed dips, and 131 of `G+r`. They lose 20 of `G+r`. No point was found where G's rate is continued above its top (keys `gained`, `lost`, `continued`).

**Calls that end at a declared point, on `QCD_Cosmology`.** Part B's list holds every call with a stationary point. At the new places there are 158,605 of them, and 112,983 have a declared point as their upper end: 79,683 at z = 4.253e7, 20,235 at 1.187e10, and 13,065 at 8.645e11. The 79,683 are all the calls with a late point. 56,800 have a declared point as their lower end.
**The list does not hold the calls without a point or a near-miss, so it cannot give the number over all calls, and none is given.** The ends of the 36 sampled calls that are in the list agree with the integrator's own (`out/declared_ends.json`).

## 6. The sample, and where the readings disagree

The sample was drawn by the rule of `state/terms.md` D from Part B's list, before any call was made (`out/sample/sample.json`). The 40 LambdaCDM calls were made twice: the first time they failed before any reading was taken (`state/terms-addition-2.md`). The calls one by one are in section 11.

**The one-sided readings.** After the scores were in, twenty calls were read again to see where the readings disagree (`state/terms-addition-3.md`, `scripts/c29a_where.py` and `c29a_where2.py`, `out/where.json`).
In a *one-sided* reading the integrand is held one rounding step inside each end of the call, so that the end is read from the call's own side. This is a diagnosis and enters no verdict. "Error, one-sided" below is production's integrator against the reference, both on the one-sided integrand.

| call | kind | verdict | error / declared, as scored | error / declared, one-sided | ends at | is the cause established? |
|---|---|---|---|---|---|---|
| `QCD_Cosmology__30` | long, late | missed | 1,204 | 10.5 | 4.253e7 | the end value: yes. The remainder: no |
| `QCD_Cosmology__31` | long, late | undecided | 0.340 | 0.0002 | 4.253e7 | yes: the end value spoils the reference |
| `QCD_Cosmology__34` | long, late | undecided | 0.447 | 0.0073 | 4.253e7 | yes: the same |
| `QCD_Cosmology__32` | ordinary, late | undecided | 0.352 | 0.0004 | 4.253e7 | yes: the same |
| `QCD_Cosmology__23` | ordinary, near an end | undecided | 0.787 | 0.0039 | 8.645e11 | yes: the same |
| `QCD_Cosmology__00` | ordinary, early | undecided | 0.031 | 0.031 | no declared point | no |

For the long calls, 30, 31 and 34, the one-sided reference too is the FCC rule alone over the whole call. QAWO was read one-sided on the first and last blocks, and agrees there.

**Call 30.** The four readings of the reference disagree in one block of 95, the last, which ends at the declared point: by 569 and 189 times the declared error. On the one-sided integrand they agree with each other to 1.1e-5 of the declared error over the whole call.
- *The end value.* As scored, the integrator is 1,210 times the declared error away from the one-sided reference. Given the one-sided integrand, its answer moves by 1,221 times the declared error. So nearly all of the miss comes from the one value at the end.
- *The remainder.* The integrator on the one-sided integrand is still 10.5 times its own declared error from the one-sided reference. **This is a declared error that fails with a correct integrand, if the reference is right, and it is one call.** The reference for it is four readings by one rule, which agree to 1.1e-5. Its cause is not established.
- The same triangle on `QCD_Consistent`, call 30 there, has no declared point. It is confirmed, at 0.0025 of its declared error.

**Calls 31, 34, 32 and 23.** The reference readings disagree in the last block only, and there only because the value at the end moves the FCC rule's readings. It does not move QAWO's. On the one-sided integrand all of them agree, and the integrator is well inside its declared error.

**Call 00.** It does not end at a declared point, and the one-sided readings change nothing. One reading, QAWO at resolution 2, stands apart by 1.86 times the declared error. The other three agree to 0.023 of it, and so do the two halved ones. The declared error is 3e-14 of the value, so rounding in that reading is a possible cause. This was not tested.

**How far the reference would have to improve** for the undecided calls to be confirmed. Its error, over the declared one, would have to fall: call 00, from 1.88 to 0.97; 23, from 5.32 to 0.21; 31, from 2.13 to 0.66; 32, from 2.35 to 0.65; 34, from 1.78 to 0.55 (`out/refs_scores.json`, keys `e_ref_over_declared`, `need_e_ref`).

**What the sample can say about calls that end at a declared point.** Of its 40 calls on `QCD_Cosmology`, 13 have one as their upper end: one missed, four undecided, eight confirmed. Of the other 27, one is undecided and 26 are confirmed. That shows that the end value can spoil a call. The sample was chosen by class, so it does not show how often (`out/declared_ends.json`, key `sample`).

**What Part C tests.** The references integrate the same integrand as the integrator, the one the production splines give. So a confirmed call says that the integration is right, and nothing about the splines.

## 7. The controls

- **The five LambdaCDM cells equal 28a's in every value**: 40,961, 40,449, 42,141, 46,553 and 43,313 values, 0 different (`out/controls_LambdaCDM.txt`).
- **Today's stop equals production's `numeric_T_stop` bit for bit** at 5 of 5, 50 of 50 and 50 of 50 cells. The exact phase solves for T with its top at 1 at every k (`out/partA/summary_partA.json`, key `controls`).
- **Part C's route is production's.** Five stored rows on all three cosmologies were made again. `total`, `total_abserr` and every group's value and error are the same bit for bit (`offlist/route/`; the stored rows are in `var/phase-arrays-02/readings/`).
- **Part A's and Part B's switch nodes agree**, 1,260 of 1,260 (`out/count/switch_check.json`).
- **The reference rule was tried on seven calls off the lists** before the sample was run: all seven confirmed. One of them was long (`out/refs_test_scores.json`).
- **The junction** is each cosmology's own, checked at each start (`scripts/h29a_common.py`, `check_junction`).

## 8. The expectations of `state/terms.md` E

| | expectation | held? |
|---|---|---|
| 1 | the LambdaCDM cells equal 28a's | yes |
| 2 | today's stop is production's, bit for bit | yes |
| 3 | the exact phase solves for T at 1 and for G at 0 | yes |
| 4 | Part C's route is production's | yes, shown before the sample was drawn |
| 5 | the ripple grows about six times | in size: 4.7 times in T and 5.3 in dT/dz |
| 6 | no ripple on `QCD_Consistent`; E_rep near 1e-9 in T and below 1e-7 in dT/dz, except where the crossover raises it | no ripple: yes. In T, at the 22 k whose worst reading is outside the crossover, the median is 2.0e-9 and the largest 8.8e-8. In dT/dz the median there is 7.1e-8, but the largest is 7.6e-6, at k = 3.59e7, 1 % above the crossover's upper edge as defined here |
| 7 | the counts of §0.3 | all but two; both explained in Q7 |
| 8 | errors at most about 0.007 of the declared | **no**: 0.0125, 0.0122 and 0.0179 among the confirmed ordinary calls, more where a declared point is an end, and one miss |
| 9 | the integrator locates every point that its scan resolves | of the rate it is given, yes, but for one located as an end (Q9) |

Expectation 6's figures are from `out/partA/summary_partA.json`, keys `q4` and `crossover`.

The projections: Part A 4.2 h at three at once, and it took 3.9 h. Part C 11.6 h at five at once, and its 120 calls took 7.4 h in two runs.

## 9. The decision for the user

**The depth that each of the three cosmologies declares for T: 1.5 on all, or another with its reason.** Nothing is recommended here.

**First, the missed error.** No depth that was tried avoids it: it is the same at the 18 others. It is the integrator's and the integrand's, and not a reason to move T.

The figures, all for `QCD_Consistent` unless said:

| | N = 1.25 | N = 1.5 | N = 2 | N = 2.25 | today's stop |
|---|---|---|---|---|---|
| picked by | Q8-c | none | Q8-b | Q8-d | Q8-a |
| median S | 1.14e-6 | 4.62e-7 | 4.18e-7 | 5.45e-7 | 4.05e-5 |
| largest S | 8.7e-5 | 2.8e-5 | 1.8e-4 | 9.2e-5 | 4.8e-5 |
| median S_f | 5.71e-6 | 5.80e-6 | 6.89e-6 | 6.89e-6 | 2.35e-4 |
| largest S_f | 8.7e-5 | 2.8e-5 | 1.8e-4 | 9.2e-5 | 3.1e-4 |
| k whose phase side holds the bar | 15 | 22 | 24 | 27 | 37 |
| triangles with an early point, G at 0 | 517 | 460 | 277 | 247 | 176 |

- **Q3:** differences of a few times between two of these depths at one k are what moving the hand-over by 0.025 also does. The largest S in particular is decided by a few k in the crossover.
- **Q4:** on `QCD_Cosmology` 1.5 is the pick of Q8-b. Its largest S, 1.5e-3, is the ripple's, and is the same at every depth (`out/partA/scan.json`).
- **LambdaCDM:** every criterion picks 1.5, at the five k that were run.
- **Q10:** at N = 1.5 no declared error was missed on LambdaCDM or on `QCD_Consistent`. The ordinary calls were 31 of 31 and 34 of 34 confirmed, and the long ones, by FCC alone, 9 of 9 and 6 of 6. On `QCD_Cosmology` the ordinary calls were 32 confirmed and 3 undecided, and the long ones 2 confirmed, 2 undecided and 1 missed. Part C was run at N = 1.5 only, but for the missed call.

## 10. What this does not cover

- **The declared errors at another depth.** If another is chosen, its sample has not been run.
- **A rate of failure.** The sample was chosen by class.
- **The number of all calls that end at a declared point** (section 5).
- **The integrand itself.** Part C tests the integration of the spline functions, not the functions.
- **The long calls by a second rule** over their whole length.
- **LambdaCDM at more than five k**, in Part A.
- **G's place, the junctions, and where T starts.**
- **Not established:** the cause of the remainder of 10.5; the cause of the one reading that stands apart in call 00; why G's consumed rate differs by 0.2 % on `QCD_Cosmology`; why the solver errs at k = 1.345e7; and the spline's end interval as the cause of Q3's roughness.

## 11. The sample, call by call

err and e_ref are over the declared error. "in total" is the error over the source integral's total. near/far: the response just later than the point, or much later.

### Ordinary calls: both rules over the whole call

| call | class | k, q, r | z_r | near/far | group | roots | phase, rad | err | e_ref | verdict | in total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LambdaCDM__00 | early | 8.366e+05, 7.105e+05, 8.366e+05 | 4.711e+10 | near | G+q+r | 1 | 0.0498 | 0.000171 | 1.55e-05 | confirmed | 5.76e-15 |
| LambdaCDM__01 | early | 1.633e+05, 1e+05, 1.922e+05 | 7.613e+04 | far | G+q+r | 1 | 2.18e+04 | 0.000482 | 1.21e-06 | confirmed | 4.71e-13 |
| LambdaCDM__02 | early | 5.943e+06, 5.048e+06, 5.943e+06 | 3.187e+11 | near | G+q+r | 1 | 0.0561 | 0.000491 | 1e-05 | confirmed | 1.77e-13 |
| LambdaCDM__03 | early | 9.851e+05, 6.034e+05, 1.16e+06 | 2.3e+05 | far | G+q+r | 1 | 5.87e+04 | 0.00178 | 1.57e-06 | confirmed | 9.62e-13 |
| LambdaCDM__04 | early | 4.223e+07, 3.586e+07, 4.223e+07 | 2.206e+12 | near | G+q+r | 1 | 0.06 | 0.000196 | 3.18e-06 | confirmed | 5.34e-14 |
| LambdaCDM__05 | early | 6.998e+06, 4.287e+06, 8.241e+06 | 5.27e+05 | far | G+q+r | 1 | 1.95e+05 | 0.0125 | 1.89e-06 | confirmed | 2.93e-11 |
| LambdaCDM__06 | early | 3e+08, 2.548e+08, 3e+08 | 1.527e+13 | near | G+q+r | 1 | 0.0646 | 0.000598 | 3.21e-05 | confirmed | 8.19e-14 |
| LambdaCDM__07 | early | 4.972e+07, 3.045e+07, 5.855e+07 | 1.592e+06 | far | G+q+r | 1 | 4.76e+05 | 0.000279 | 2.94e-06 | confirmed | 1.78e-13 |
| LambdaCDM__08 | partial | 1.633e+05, 2.665e+05, 3.139e+05 | 2.774e+10 | near | G+r | 1 | 0.00478 | 4.68e-05 | 0.000187 | confirmed | 9.17e-17 |
| LambdaCDM__09 | partial | 6.034e+05, 8.366e+05, 1.16e+06 | 3.032e+05 | far | G+r | 1 | 0.0144 | 3.8e-05 | 3.19e-05 | confirmed | 2.15e-15 |
| LambdaCDM__10 | partial | 2.23e+06, 2.23e+06, 4.287e+06 | 3.187e+11 | near | G+r | 1 | 0.0142 | 5.61e-05 | 2.57e-05 | confirmed | 1.86e-15 |
| LambdaCDM__11 | partial | 6.998e+06, 1.143e+07, 1.345e+07 | 1.208e+06 | far | G+r | 1 | 0.00476 | 0.000528 | 5.56e-05 | confirmed | 4.25e-15 |
| LambdaCDM__12 | partial | 2.586e+07, 3.586e+07, 4.972e+07 | 3.834e+12 | near | G+r | 1 | 0.0103 | 2.17e-05 | 0.000428 | confirmed | 4.98e-17 |
| LambdaCDM__13 | partial | 9.558e+07, 9.558e+07, 1.838e+08 | 4.809e+06 | far | G+r | 1 | 0.0783 | 0.00083 | 1.53e-05 | confirmed | 3.32e-14 |
| LambdaCDM__14 | several | 1.633e+05, 1e+05, 1.922e+05 | 4.38e+04 | near | G+q+r | 2 | 2.51e+04 | 0.000296 | 1.64e-07 | confirmed | 7.37e-12 |
| LambdaCDM__16 | several | 2.264e+05, 1.387e+05, 2.665e+05 | 4.38e+04 | near | G+q+r | 2 | 3.48e+04 | 4.64e-05 | 4.04e-07 | confirmed | 9.35e-13 |
| LambdaCDM__18 | several | 2.264e+05, 1.922e+05, 2.264e+05 | 1.912e+04 | near | G+q+r | 2 | 1.47e+05 | 0.000262 | 5.66e-07 | confirmed | 6.97e-12 |
| LambdaCDM__20 | several | 3.586e+07, 2.197e+07, 4.223e+07 | 4.38e+04 | near | G+q+r | 2 | 5.51e+06 | 4.6e-07 | 1.48e-07 | confirmed | 2.84e-13 |
| LambdaCDM__22 | near an end | 4.287e+06, 4.287e+06, 8.241e+06 | 7.302e+11 | near | G+r | 1 | 0.00496 | 0.000757 | 1.92e-05 | confirmed | 2.86e-15 |
| LambdaCDM__23 | near an end | 1.561e+08, 1.561e+08, 3e+08 | 2.654e+13 | near | G+r | 1 | 0.00484 | 0.000352 | 0.000147 | confirmed | 1.71e-15 |
| LambdaCDM__24 | near an end | 1.633e+05, 1.633e+05, 3.139e+05 | 2.774e+10 | near | G+r | 1 | 0.00478 | 0.000137 | 0.000145 | confirmed | 4.71e-16 |
| LambdaCDM__25 | near an end | 3.045e+07, 1.865e+07, 3.586e+07 | 1.269e+12 | near | G+q+r | 1 | 0.0582 | 0.000794 | 1.88e-06 | confirmed | 7.99e-13 |
| LambdaCDM__26 | near-miss | 3e+08, 2.164e+08, 3e+08 | 5.054e+12 | near | G+q+r | 0 | 0.615 | 0.000145 | 6.14e-08 | confirmed | 2.85e-12 |
| LambdaCDM__27 | near-miss | 2.548e+08, 1.838e+08, 2.548e+08 | 2.099e+06 | far | G+q+r | 0 | 3.74e+05 | 0.00407 | 3.05e-06 | confirmed | 6.18e-12 |
| LambdaCDM__28 | near-miss | 2.164e+08, 1.561e+08, 2.164e+08 | 3.834e+12 | near | G+q+r | 0 | 0.602 | 0.000742 | 3.78e-08 | confirmed | 2.05e-12 |
| LambdaCDM__29 | near-miss | 1.838e+08, 1.325e+08, 1.838e+08 | 2.099e+06 | far | G+q+r | 0 | 2.7e+05 | 0.00039 | 1.41e-06 | confirmed | 1.13e-12 |
| LambdaCDM__32 | late | 1.894e+06, 1.366e+06, 2.23e+06 | 1.45e+04 | near | G+q+r | 1 | 2.37e+06 | 0.000336 | 1.6e-07 | confirmed | 2.77e-11 |
| LambdaCDM__36 | none | 7.105e+05, 7.105e+05, 8.366e+05 | 4.711e+10 | near | G+q+r | 0 | 0.406 | 0.000147 | 3.89e-07 | confirmed | 2.18e-13 |
| LambdaCDM__37 | none | 5.048e+06, 5.048e+06, 5.943e+06 | 3.187e+11 | near | G+q+r | 0 | 0.474 | 0.000593 | 7.33e-07 | confirmed | 6.48e-13 |
| LambdaCDM__38 | none | 3.586e+07, 3.586e+07, 4.223e+07 | 2.206e+12 | near | G+q+r | 0 | 0.511 | 0.00583 | 4.02e-06 | confirmed | 1.03e-12 |
| LambdaCDM__39 | none | 2.548e+08, 2.548e+08, 3e+08 | 1.527e+13 | near | G+q+r | 0 | 0.55 | 0.000167 | 6.09e-07 | confirmed | 2.23e-13 |
| QCD_Consistent__00 | early | 9.851e+05, 7.105e+05, 1.16e+06 | 7.266e+10 | near | G+q+r | 1 | 0.00631 | 0.000484 | 0.000965 | confirmed | 4.4e-15 |
| QCD_Consistent__01 | early | 2.23e+06, 1.894e+06, 2.23e+06 | 4.013e+05 | far | G+q+r | 1 | 1.68e+05 | 0.0115 | 5.36e-07 | confirmed | 3.42e-11 |
| QCD_Consistent__02 | early | 8.241e+06, 9.703e+06, 1.143e+07 | 1.14e+12 | near | G+q+r | 1 | 0.00761 | 0.000491 | 1.16e-05 | confirmed | 6.9e-14 |
| QCD_Consistent__03 | early | 5.943e+06, 5.048e+06, 5.943e+06 | 5.291e+05 | far | G+q+r | 1 | 3.42e+05 | 0.000159 | 5.22e-07 | confirmed | 2.35e-12 |
| QCD_Consistent__04 | early | 9.703e+06, 8.241e+06, 1.345e+07 | 8.647e+11 | near | G+q+r | 1 | 0.0398 | 0.00025 | 6.59e-07 | confirmed | 2.22e-13 |
| QCD_Consistent__05 | early | 1.345e+07, 1.143e+07, 1.345e+07 | 6.976e+05 | far | G+q+r | 1 | 5.92e+05 | 0.000953 | 1.55e-08 | confirmed | 1.63e-10 |
| QCD_Consistent__06 | early | 1.584e+07, 1.143e+07, 2.586e+07 | 1.309e+12 | near | G+q+r | 1 | 0.00641 | 0.000403 | 3.77e-06 | confirmed | 6.2e-14 |
| QCD_Consistent__07 | early | 3.586e+07, 3.045e+07, 3.586e+07 | 9.198e+05 | far | G+q+r | 1 | 1.2e+06 | 0.00246 | 2.6e-10 | confirmed | 3.4e-08 |
| QCD_Consistent__08 | partial | 1.387e+05, 1.922e+05, 2.665e+05 | 2.377e+10 | near | G+r | 1 | 0.00751 | 0.00049 | 0.00136 | confirmed | 4.79e-16 |
| QCD_Consistent__09 | partial | 3.696e+05, 3.696e+05, 7.105e+05 | 3.044e+05 | far | G+r | 1 | 0.0832 | 2.03e-05 | 8.45e-07 | confirmed | 5.35e-15 |
| QCD_Consistent__10 | partial | 1.366e+06, 1.366e+06, 2.626e+06 | 1.467e+11 | near | G+r | 1 | 0.0623 | 0.000306 | 3.34e-05 | confirmed | 6.36e-14 |
| QCD_Consistent__11 | partial | 5.048e+06, 6.998e+06, 1.143e+07 | 1.213e+06 | far | G+r | 1 | 0.119 | 0.000853 | 7.5e-08 | confirmed | 7.46e-12 |
| QCD_Consistent__12 | partial | 2.197e+07, 2.586e+07, 4.223e+07 | 3.607e+12 | near | G+r | 1 | 0.088 | 8.48e-05 | 2.45e-06 | confirmed | 4.63e-14 |
| QCD_Consistent__13 | partial | 9.558e+07, 1.126e+08, 1.838e+08 | 4.831e+06 | far | G+r | 1 | 0.0266 | 1.9e-05 | 4.62e-05 | confirmed | 1.32e-15 |
| QCD_Consistent__14 | several | 4.972e+07, 4.223e+07, 4.972e+07 | 2.932e+12 | near | G+q+r | 2 | 0.265 | 0.00105 | 1.21e-08 | confirmed | 7.37e-10 |
| QCD_Consistent__15 | several | 6.894e+07, 6.894e+07, 8.118e+07 | 1.213e+06 | far | G+q+r | 2 | 6.74e+06 | 0.000327 | 4.33e-11 | confirmed | 1.44e-08 |
| QCD_Consistent__16 | several | 3.586e+07, 2.197e+07, 4.972e+07 | 1.828e+12 | near | G+q+r | 3 | 0.0651 | 0.000323 | 5.66e-08 | confirmed | 1.94e-11 |
| QCD_Consistent__17 | several | 4.223e+07, 3.586e+07, 4.972e+07 | 1.599e+06 | far | G+q+r | 4 | 2.07e+06 | 0.000722 | 7.87e-10 | confirmed | 7.06e-10 |
| QCD_Consistent__18 | several | 8.366e+05, 3.696e+05, 1.16e+06 | 4.028e+08 | near | G+q+r | 2 | 15.1 | 0.0122 | 2.18e-07 | confirmed | 2.7e-11 |
| QCD_Consistent__19 | several | 3.092e+06, 1.366e+06, 4.287e+06 | 2.529e+04 | far | G+q+r | 4 | 1.31e+06 | 0.00383 | 9e-06 | confirmed | 4.48e-10 |
| QCD_Consistent__20 | several | 4.287e+06, 3.092e+06, 5.048e+06 | 1.455e+04 | near | G+q+r | 2 | 5.35e+06 | 0.000894 | 4.23e-07 | confirmed | 2.78e-11 |
| QCD_Consistent__22 | near an end | 1.366e+06, 1.16e+06, 1.366e+06 | 8.838e+10 | near | G+q+r | 1 | 0.0881 | 0.000325 | 1.25e-06 | confirmed | 7.9e-14 |
| QCD_Consistent__23 | near an end | 9.851e+05, 7.105e+05, 1.16e+06 | 3.044e+05 | far | G+q+r | 1 | 1.39e+05 | 0.000838 | 5.51e-07 | confirmed | 6.73e-12 |
| QCD_Consistent__24 | near an end | 3.045e+07, 1.345e+07, 4.223e+07 | 5.845e+11 | near | G+q+r | 1 | 1.88 | 0.00126 | 1.54e-09 | confirmed | 2.16e-09 |
| QCD_Consistent__25 | near an end | 3.139e+05, 3.139e+05, 6.034e+05 | 5.838e+10 | near | G+r | 1 | 0.00501 | 0.0003 | 0.000209 | confirmed | 1.79e-15 |
| QCD_Consistent__26 | near-miss | 1.143e+07, 1.143e+07, 2.197e+07 | 2.329e+12 | near | G+r | 0 | 0.023 | 0.000145 | 1.37e-08 | confirmed | 1.21e-12 |
| QCD_Consistent__27 | near-miss | 1.345e+07, 1.865e+07, 3.045e+07 | 2.108e+06 | far | G+r | 0 | 0.0745 | 0.00153 | 3.26e-08 | confirmed | 2.07e-11 |
| QCD_Consistent__28 | near-miss | 2.586e+07, 3.045e+07, 4.972e+07 | 6.271e+12 | near | G+r | 0 | 0.0116 | 0.000277 | 1.25e-06 | confirmed | 1.01e-14 |
| QCD_Consistent__29 | near-miss | 5.943e+06, 3.045e+07, 3.586e+07 | 2.108e+06 | far | G-q+r | 0 | 6.21e+05 | 0.000749 | 9.96e-10 | confirmed | 3.35e-10 |
| QCD_Consistent__32 | late | 1.894e+06, 1.366e+06, 2.23e+06 | 1.455e+04 | near | G+q+r | 2 | 2.36e+06 | 0.000286 | 1.49e-06 | confirmed | 2.16e-11 |
| QCD_Consistent__36 | none | 8.366e+05, 7.105e+05, 1.16e+06 | 7.266e+10 | near | G+q+r | 0 | 0.109 | 0.000481 | 7.68e-06 | confirmed | 5.19e-15 |
| QCD_Consistent__37 | none | 6.998e+06, 9.703e+06, 1.143e+07 | 1.14e+12 | near | G+q+r | 0 | 0.0555 | 0.000268 | 1.1e-06 | confirmed | 1.17e-14 |
| QCD_Consistent__38 | none | 8.241e+06, 8.241e+06, 1.345e+07 | 8.647e+11 | near | G+q+r | 0 | 0.178 | 0.000169 | 4.93e-09 | confirmed | 2.01e-12 |
| QCD_Consistent__39 | none | 1.865e+07, 1.143e+07, 2.586e+07 | 1.309e+12 | near | G+q+r | 0 | 0.136 | 1.21e-05 | 4.14e-08 | confirmed | 1.12e-14 |
| QCD_Cosmology__00 | early | 7.105e+05, 7.105e+05, 7.105e+05 | 7.688e+10 | near | G+q+r | 1 | 0.00131 | 0.0313 | 1.88 | undecided | 4.75e-17 |
| QCD_Cosmology__01 | early | 2.23e+06, 2.23e+06, 2.23e+06 | 5.05e+05 | far | G+q+r | 1 | 13 | 5.17e-06 | 1.48e-08 | confirmed | 2.76e-13 |
| QCD_Cosmology__02 | early | 9.703e+06, 8.241e+06, 1.345e+07 | 9.579e+11 | near | G+q+r | 1 | 0.00773 | 0.000441 | 2.22e-06 | confirmed | 1.83e-13 |
| QCD_Cosmology__03 | early | 9.703e+06, 9.703e+06, 9.703e+06 | 8.778e+05 | far | G+q+r | 1 | 60.5 | 0.00178 | 0.0123 | confirmed | 2.08e-10 |
| QCD_Cosmology__04 | early | 1.143e+07, 6.998e+06, 1.584e+07 | 7.786e+11 | near | G+q+r | 1 | 0.00564 | 1.36e-05 | 2.32e-05 | confirmed | 6.61e-16 |
| QCD_Cosmology__05 | early | 1.345e+07, 1.345e+07, 1.345e+07 | 8.778e+05 | far | G+q+r | 1 | 84.2 | 0.000586 | 0.00408 | confirmed | 5.34e-10 |
| QCD_Cosmology__06 | early | 1.584e+07, 9.703e+06, 2.197e+07 | 8.695e+11 | near | G+q+r | 1 | 0.256 | 3.6e-05 | 6.99e-09 | confirmed | 1.16e-11 |
| QCD_Cosmology__07 | early | 2.586e+07, 2.586e+07, 2.586e+07 | 1.157e+06 | far | G+q+r | 1 | 0.804 | 0.00102 | 4.52e-09 | confirmed | 1.74e-10 |
| QCD_Cosmology__08 | partial | 1.387e+05, 1.633e+05, 2.665e+05 | 2.544e+10 | near | G+r | 1 | 0.00562 | 0.000128 | 0.000349 | confirmed | 1.67e-16 |
| QCD_Cosmology__09 | partial | 3.139e+05, 3.139e+05, 6.034e+05 | 2.905e+05 | far | G+r | 1 | 0.0787 | 9.05e-05 | 2.12e-05 | confirmed | 1.07e-14 |
| QCD_Cosmology__10 | partial | 7.105e+05, 9.851e+05, 1.366e+06 | 1.111e+11 | near | G+r | 1 | 0.0297 | 0.000509 | 1.61e-05 | confirmed | 1.96e-14 |
| QCD_Cosmology__11 | partial | 3.64e+06, 6.998e+06, 8.241e+06 | 1.157e+06 | far | G+r | 1 | 0.0111 | 0.000232 | 2.4e-05 | confirmed | 3.94e-15 |
| QCD_Cosmology__12 | partial | 3.045e+07, 3.045e+07, 5.855e+07 | 5.33e+12 | near | G+r | 1 | 0.0455 | 0.000456 | 1.86e-05 | confirmed | 2.43e-13 |
| QCD_Cosmology__13 | partial | 9.558e+07, 1.325e+08, 1.838e+08 | 4.61e+06 | far | G+r | 1 | 0.0143 | 8.75e-05 | 0.000168 | confirmed | 2.47e-15 |
| QCD_Cosmology__14 | several | 2.548e+08, 1.838e+08, 3e+08 | 2.121e+12 | near | G+q+r | 4 | 2.25 | 0.0028 | 1.39e-11 | confirmed | 2.16e-07 |
| QCD_Cosmology__15 | several | 1.561e+08, 1.126e+08, 2.164e+08 | 1.157e+06 | far | G+q+r | 4 | 7.56 | 0.000643 | 1.04e-11 | confirmed | 2.42e-08 |
| QCD_Cosmology__16 | several | 8.118e+07, 5.855e+07, 1.126e+08 | 1.369e+12 | near | G+q+r | 3 | 2.63 | 0.000641 | 2.06e-11 | confirmed | 8.04e-08 |
| QCD_Cosmology__17 | several | 1.561e+08, 6.894e+07, 2.164e+08 | 2.012e+06 | far | G+q+r | 2 | 7.85 | 0.00143 | 2.44e-11 | confirmed | 1.28e-06 |
| QCD_Cosmology__18 | several | 3.045e+07, 2.586e+07, 3.586e+07 | 1.764e+12 | near | G+q+r | 2 | 0.0452 | 0.0004 | 1.04e-07 | confirmed | 2.19e-11 |
| QCD_Cosmology__19 | several | 1.894e+06, 1.366e+06, 2.23e+06 | 2.413e+04 | far | G+q+r | 2 | 1.75e+03 | 7.13e-07 | 1.62e-08 | confirmed | 3.8e-14 |
| QCD_Cosmology__20 | several | 2.197e+07, 1.584e+07, 2.586e+07 | 3.756e+08 | near | G+q+r | 2 | 657 | 3.76e-08 | 1.8e-08 | confirmed | 2.46e-15 |
| QCD_Cosmology__21 | several | 2.197e+07, 1.345e+07, 2.586e+07 | 1.831e+04 | far | G+q+r | 2 | 7.97e+03 | 1.19e-05 | 5.66e-09 | confirmed | 8.47e-12 |
| QCD_Cosmology__22 | near an end | 1.584e+07, 1.345e+07, 2.197e+07 | 1.075e+12 | near | G+q+r | 1 | 0.202 | 0.000803 | 1.58e-08 | confirmed | 7.67e-11 |
| QCD_Cosmology__23 | near an end | 1.143e+07, 9.703e+06, 1.345e+07 | 8.594e+11 | near | G+q+r | 1 | 3.67e-05 | 0.787 | 5.32 | undecided | 1.64e-09 |
| QCD_Cosmology__24 | near an end | 1.345e+07, 1.345e+07, 1.345e+07 | 8.594e+11 | near | G+q+r | 1 | 3.91e-05 | 0.000907 | 4.69e-09 | confirmed | 3.4e-13 |
| QCD_Cosmology__25 | near an end | 1.894e+06, 1.608e+06, 2.23e+06 | 5.05e+05 | far | G+q+r | 1 | 12 | 5.47e-05 | 1.06e-08 | confirmed | 3.42e-12 |
| QCD_Cosmology__26 | near-miss | 1.584e+07, 1.584e+07, 3.045e+07 | 2.609e+12 | near | G+r | 0 | 0.0563 | 0.00118 | 2.9e-07 | confirmed | 9.79e-13 |
| QCD_Cosmology__27 | near-miss | 9.703e+06, 9.703e+06, 1.865e+07 | 1.526e+06 | far | G+r | 0 | 0.339 | 0.000267 | 1.28e-08 | confirmed | 2.99e-11 |
| QCD_Cosmology__28 | near-miss | 1.143e+07, 1.143e+07, 2.197e+07 | 1.764e+12 | near | G+r | 0 | 0.0992 | 7.49e-06 | 1.8e-08 | confirmed | 1.06e-13 |
| QCD_Cosmology__29 | near-miss | 1.865e+07, 1.865e+07, 3.586e+07 | 2.012e+06 | far | G+r | 0 | 0.0859 | 0.000502 | 7.11e-09 | confirmed | 1.6e-11 |
| QCD_Cosmology__32 | late | 1.894e+06, 1.366e+06, 2.23e+06 | 1.388e+04 | near | G+q+r | 1 | 2.4e+06 | 0.352 | 2.35 | undecided | 3.02e-09 |
| QCD_Cosmology__36 | none | 6.034e+05, 7.105e+05, 7.105e+05 | 7.688e+10 | near | G+q+r | 0 | 0.0332 | 0.0179 | 0.00715 | confirmed | 1.89e-17 |
| QCD_Cosmology__37 | none | 8.241e+06, 8.241e+06, 1.345e+07 | 9.579e+11 | near | G+q+r | 0 | 0.0644 | 0.000175 | 1.98e-06 | confirmed | 1.7e-13 |
| QCD_Cosmology__38 | none | 9.703e+06, 6.998e+06, 1.584e+07 | 7.786e+11 | near | G+q+r | 0 | 0.108 | 0.000582 | 4.23e-07 | confirmed | 1.44e-15 |
| QCD_Cosmology__39 | none | 1.865e+07, 9.703e+06, 2.197e+07 | 8.695e+11 | near | G+q+r | 0 | 0.79 | 9.85e-05 | 2.2e-08 | confirmed | 7.31e-13 |

### Long calls: reference by FCC alone over the whole call

| call | class | k, q, r | z_r | near/far | group | roots | phase, rad | err | e_ref | verdict | in total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LambdaCDM__15 | several | 1.922e+05, 1.178e+05, 2.264e+05 | 229.6 | far | G+q+r | 2 | 8.1e+07 | 1.55e-05 | 1.06e-07 | confirmed | 4.73e-13 |
| LambdaCDM__17 | several | 2.665e+05, 1.633e+05, 3.139e+05 | 229.6 | far | G+q+r | 2 | 1.12e+08 | 2.3e-05 | 1.78e-07 | confirmed | 7.87e-13 |
| LambdaCDM__19 | several | 5.943e+06, 3.64e+06, 6.998e+06 | 229.6 | far | G+q+r | 2 | 2.5e+09 | 0.000818 | 9.14e-06 | confirmed | 2.94e-12 |
| LambdaCDM__21 | several | 5.855e+07, 4.972e+07, 5.855e+07 | 174.1 | far | G+q+r | 2 | 3.05e+10 | 0.00462 | 1.81e-07 | confirmed | 1.59e-09 |
| LambdaCDM__30 | late | 1.633e+05, 5.048e+06, 5.048e+06 | 1.586 | near | G+q+r | 1 | 4.13e+09 | 0.00153 | 8.08e-07 | confirmed | 5.43e-13 |
| LambdaCDM__31 | late | 6.034e+05, 3.139e+05, 8.366e+05 | 132.1 | far | G+q+r | 1 | 3.88e+08 | 7.48e-06 | 5.46e-07 | confirmed | 3.77e-13 |
| LambdaCDM__33 | late | 5.943e+06, 5.048e+06, 6.998e+06 | 100.2 | far | G+q+r | 1 | 4.6e+09 | 0.000967 | 1.28e-05 | confirmed | 2.24e-11 |
| LambdaCDM__34 | late | 1.865e+07, 3.045e+07, 4.223e+07 | 693.5 | near | G+q+r | 1 | 2.95e+09 | 0.00439 | 1.62e-06 | confirmed | 4.4e-11 |
| LambdaCDM__35 | late | 8.118e+07, 6.894e+07, 1.325e+08 | 57.64 | far | G+q+r | 1 | 8.68e+10 | 0.0183 | 1.51e-06 | confirmed | 4.14e-09 |
| QCD_Consistent__21 | several | 3.045e+07, 2.197e+07, 4.223e+07 | 76.13 | far | G+q+r | 3 | 2.86e+10 | 0.000761 | 3.99e-09 | confirmed | 3.16e-08 |
| QCD_Consistent__30 | late | 1.633e+05, 5.048e+06, 5.048e+06 | 1.587 | near | G+q+r | 1 | 4.13e+09 | 0.00246 | 3.49e-07 | confirmed | 9.18e-12 |
| QCD_Consistent__31 | late | 6.034e+05, 3.139e+05, 8.366e+05 | 132.3 | far | G+q+r | 1 | 3.87e+08 | 0.000121 | 1.23e-06 | confirmed | 2.96e-12 |
| QCD_Consistent__33 | late | 5.943e+06, 5.048e+06, 6.998e+06 | 100.4 | far | G+q+r | 1 | 4.59e+09 | 0.000126 | 1.03e-06 | confirmed | 4.95e-12 |
| QCD_Consistent__34 | late | 1.865e+07, 3.045e+07, 4.223e+07 | 695.1 | near | G+q+r | 1 | 2.95e+09 | 2.86e-05 | 1.7e-09 | confirmed | 9.22e-11 |
| QCD_Consistent__35 | late | 8.118e+07, 6.894e+07, 1.325e+08 | 57.74 | far | G+q+r | 1 | 8.67e+10 | 8.78e-05 | 1.35e-08 | confirmed | 3.72e-09 |
| QCD_Cosmology__30 | late | 1.633e+05, 5.048e+06, 5.048e+06 | 1.551 | near | G+q+r | 1 | 4.13e+09 | 1.2e+03 | 573 | missed | 1.13e-07 |
| QCD_Cosmology__31 | late | 6.034e+05, 3.139e+05, 8.366e+05 | 129.3 | far | G+q+r | 1 | 3.95e+08 | 0.34 | 2.13 | undecided | 1.1e-10 |
| QCD_Cosmology__33 | late | 5.943e+06, 5.048e+06, 6.998e+06 | 98.05 | far | G+q+r | 1 | 4.68e+09 | 0.0496 | 0.31 | confirmed | 9.93e-10 |
| QCD_Cosmology__34 | late | 1.865e+07, 3.045e+07, 4.223e+07 | 679 | near | G+q+r | 1 | 2.96e+09 | 0.447 | 1.78 | undecided | 3.61e-08 |
| QCD_Cosmology__35 | late | 8.118e+07, 6.894e+07, 1.325e+08 | 56.41 | far | G+q+r | 1 | 8.83e+10 | 0.271 | 0.629 | confirmed | 2.71e-08 |

