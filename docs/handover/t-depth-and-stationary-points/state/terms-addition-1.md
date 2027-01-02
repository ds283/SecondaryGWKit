# Addition 1 to terms.md: Part C's projection

Written 2027-01-01T18:20Z, after Parts A and B were read and before any sampled call is made. It changes no rule of terms.md, and no call of the sample has been run.

**Projected time: 11.6 h at five calls at once; high case 23.2 h. Both are under three days.** In all 57.9 h of work in 120 calls, 20 of them long (more than 1e7 rad). The longest single call is projected at 2.5 h; each has a budget of 8 h.

Script `scripts/c29a_project.py`, output `out/partC_projection.json`. Each call's phase and length are from Part B's tables. Its number of segments is that length times the density of the timed calls.

## The basis: seven timed calls off the lists (run handover-29a-stationary-refs-test-20270101T141440)

For each cosmology, the largest cost seen in its timed calls. QAWO is charged by its panels of 4,096 and 1,024 rad where they outnumber the segments (the cost of a panel is taken to be that of a segment: an assumption). A long call is charged three times the two FCC readings and no whole-call QAWO. 120 s is added to every call for the stretches.

| cosmology | segments a unit of log(1+z) | QAWO 1, s a segment | QAWO 2 | FCC 1 | FCC 2 | the rows, s a call |
|---|---|---|---|---|---|---|
| QCD_Consistent | 108 | 0.097 | 0.131 | 0.211 | 0.628 | 253 |
| QCD_Cosmology | 151 | 0.210 | 0.263 | 0.325 | 0.806 | 528 |
| LambdaCDM | 97 | 0.028 | 0.035 | 0.153 | 0.533 | 61 |

The same formula on the timed calls, from their own segments and phase:

| timed call | formula, s | measured, s |
|---|---|---|
| 1_Consistent_near | 487 | 356 |
| 2_Consistent_pair_far | 2247 | 1685 |
| 3_Cosmology_near | 836 | 392 |
| 4_Cosmology_far | 1575 | 1455 |
| 5_LambdaCDM_whole | 6366 | 4223 |
| 6_LambdaCDM_miss | 259 | 142 |
| 7_Consistent_mid | 1104 | 962 |

It is above the measured time at all seven, by 1.08 to 2.1 times. One long call was timed, on LambdaCDM; the long calls of the two QCD cosmologies are priced from their own FCC costs, measured on calls that were not long.

## Class by class: calls, of them long, hours of work

| class | LambdaCDM | QCD_Consistent | QCD_Cosmology | hours in all |
|---|---|---|---|---|
| early | 8, 0, 1.5 | 8, 0, 2.7 | 8, 0, 2.4 | 6.6 |
| partial | 6, 0, 0.4 | 6, 0, 0.7 | 6, 0, 1.2 | 2.3 |
| several | 8, 4, 6.1 | 8, 1, 5.2 | 8, 0, 3.2 | 14.5 |
| near an end | 4, 0, 0.2 | 4, 0, 0.9 | 4, 0, 1.0 | 2.1 |
| near-miss | 4, 0, 0.9 | 4, 0, 0.9 | 4, 0, 0.9 | 2.7 |
| late | 6, 5, 7.1 | 6, 5, 10.0 | 6, 5, 11.2 | 28.2 |
| none | 4, 0, 0.2 | 4, 0, 0.5 | 4, 0, 0.8 | 1.5 |

The high case is twice the projection. Its basis is a judgement: the largest excess of the formula over a timed call is 2.1, and the same factor is allowed the other way.

## Two things settled in the scripts, before any sampled call

- `c29a_score.py`: the integrator's located points have a kind. Part B's points are compared with those of kind "root" only; a near-miss that the integrator treats as a point is counted apart. The verdicts do not depend on it.
- `c29a_list.py`: the budget of a call is 8 h in place of 4 h. The sample was drawn again with the rule as terms.md states it: 120 calls, all different. A first draw in `scratch/sample1/` predates the final rule and is not used.
