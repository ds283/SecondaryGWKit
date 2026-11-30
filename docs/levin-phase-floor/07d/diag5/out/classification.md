# levin-phase-floor 07d diag5: classification of the five calls (brief section 3 item 5)

Written 2026-11-30 on mps026298 by the diag5 measuring agent. Sources: `out/tables_diag5.json` (per-call, sum checks,
dissection), `out/leaves_diag5.json` and `out/leaves_<call>.md` (every leaf, both codes), `out/culprits_diag5.{json,md}`
(the carrying leaf, its halves and quarters), `out/trajectory/` (the budget's pops). Every replay reproduced its own
code's census record bit for bit (12 of 12). Ratios are exact `Fraction`s shown rounded. "Inference" marks what the
measurements do not show directly.

## The per-call table

err = v − ref_call (refs7, fccsplit-r2). share = Σ(value − ref) over the leaves that differ between the codes, over err
(leaves with the same span and the same value bits at both codes cancel; see "the sum check").

| call | code | value | abserr | ratio | regions (Levin/CC) | depth | num_cc_solves, route changes, noise set, resampled | err | carried by |
|---|---|---|---|---|---|---|---|---|---|
| 33853 #4 | 07c | -7.20063992615737e-25 | 6.13e-33 | 0.00018 | 41 (27/14) | 7 | - | 1.1e-36 | - |
| | 07d | -7.20064019026666e-25 | 6.32e-33 | 4.177 | 16 (1/15) | 6 | 110, 7, 108, 0 | -2.641e-32 | Levin leaf k0: 1.0002 |
| 12591 #5 | 07c | -1.06488546246186e-23 | 8.46e-32 | 0.1054 | 124 (28/96) | 15 | - | 8.92e-33 | shared Levin leaf (k44 at 07d) |
| | 07d | -1.06488543598890e-23 | 9.53e-32 | 2.872 | 52 (15/37) | 10 | 290, 49, 269, 0 | 2.736e-31 | Levin leaf k45: 0.967; shared leaves 0.033 |
| 37337 #1 | 07c | 8.32005438158578e-26 | 1.17e-33 | 0.00033 | 87 (46/41) | 12 | - | -3.8e-37 | - |
| | 07d | 8.32005409177100e-26 | 9.70e-34 | 2.987 | 55 (45/10) | 10 | 206, 54, 194, 0 | -2.899e-33 | Levin leaf k50: 1.0012 |
| 12977 #3 | 07c | -2.57199697275374e-24 | 2.00e-31 | 0.000027 | 189 (75/114) | 16 | - | 5.5e-36 | - |
| | 07d | -2.57199741672688e-24 | 1.89e-31 | 2.348 | 132 (65/67) | 14 | 635, 104, 516, 0 | -4.440e-31 | Levin leaf k125: 1.0001 |
| 33699 #4 | 07c | 2.89105234499572e-26 | 3.12e-34 | 0.0449 | 24 (12/12) | 7 | - | -1.4e-35 | - |
| | 07d | 2.89105242495892e-26 | 4.69e-34 | 1.676 | 15 (5/10) | 5 | 79, 14, 79, 0 | 7.857e-34 | Levin leaf k4: 1.0037 |
| control 13905 #2 | 07c | 1.01025819336180e-22 | 9.63e-31 | 3.785 | 39 (26/13) | 10 | - | 3.645e-30 | Levin leaf k22: 0.9999 |
| | 07d | 1.01025815692057e-22 | 6.88e-31 | 0.00092 | 67 (43/24) | 11 | 318, 60, 302, 0 | 6.3e-34 | spread over ~30 leaves, none > 0.15 |

The gate-changed CC leaves carry |share| ≤ 5.4e-5 of each call's error (33853 −5.4e-5, 12591 3.9e-5, 37337 −3.7e-6,
12977 −4.4e-5, 33699 6.7e-6). All 80 returned route-changed CC leaves at 07d are **bounded** (max |te|/D 0.62); of 163
returned CC leaves at 07d, 160 bounded, 2 undecided, 1 understates (12977 k48, V 2.9π, not route-changed, |te|/D 1.34,
share 3e-6). The noise term κ·s_own sets the declaration of 160 of the 163 (the solve's own `cc_noise_set`);
standardChop found a plateau on 112, the 8-coefficient fallback on 51.

## The carrying leaf, call by call

In each of the five, **one coarse Levin leaf**, trusted by the trust check, with its value the quarters sum, carries the
call's whole error. Its declaration D = max(abserr, δ1)/(1 − r) (`budget_err`; on a Levin leaf abserr, the step-(4) residual, is δ1
itself) understates its true error by 2.6 to 15 times, with eps_ref 4 to 8 orders below |te|: **understates** by v4's
item 6 on every one. 07c's tree splits the same span into 5 to 22 leaves.

| call | leaf | span start | depth | V/π | knots inside | r | D | te | \|te\|/D | 07c leaves over it |
|---|---|---|---|---|---|---|---|---|---|---|
| 33853 #4 | k0 | 0x1.34160a3e0d67fp+4 | 1 | 343.6 | 137 | 0.030 | 2.374e-33 | -2.641e-32 | 11.1 | 22 (depths 4-6) |
| 12591 #5 | k45 | 0x1.2e0171c6b800ep+4 | 2 | 124.1 | 103 | 0.124 | 4.009e-32 | 2.647e-31 | 6.6 | 10 (5-6) |
| 37337 #1 | k50 | 0x1.67dd1ce098de2p+4 | 4 | 58.3 | 103 | 0.053 | 3.268e-34 | -2.902e-33 | 8.9 | 9 (6-9) |
| 12977 #3 | k125 | 0x1.28d3a3cb6f6e2p+4 | 4 | 57.6 | 79 | 0.041 | 2.965e-32 | -4.440e-31 | 15.0 | 17 (6-10) |
| 33699 #4 | k4 | 0x1.5dba5cade640ep+4 | 2 | 112.6 | 82 | 0.204 | 3.059e-34 | 7.886e-34 | 2.6 | 5 (3-5) |
| control, 07c | k22 | 0x1.12ac7cc4bf439p+4 | 3 | 450.0 | 178 | 0.120 | 3.678e-31 | 3.645e-30 | 9.9 | 28 at 07d (7-10) |

**Why the declaration misses it** (`culprits_diag5.md`; truth of each sub-span = the exact sum of the other code's leaf
references tiling it). The leaf's own Levin solve V_P, its halves and its quarters all carry errors of the same order
as the leaf's, and mostly of one sign: on 33853, P −2.40e-32, R −2.50e-32, RL −7.2e-33, RR −1.88e-32; on 12977,
P −4.14e-31, L −3.39e-31, LL −2.63e-31, RL −2.13e-31. δ1 = |V_P − (V_L + V_R)| and δ2 measure only the differences
between levels, which are 10-15 times smaller than the errors the levels share, so r is small (0.03-0.20) and the leaf
is trusted with D ≈ δ1. Every sub-solve with V ≥ 10π is Levin at both codes and **bit-identical** between them.
*Inference:* the shared error comes from the 79-178 amplitude-table knots inside each span (production_edges), which no
level of the Levin solve resolves and which halving does not remove; across the six calls, all 7 distinct Levin leaves
(either code) whose reference decides an understatement have 60 or more knots inside, and none of 249 with fewer than
20 understates (194 bounded, 55 undecided). The knot link is a correlation in these leaves, not shown by a knot-split
solve.

**Why 07c refined the leaf and 07d did not** (the budget's trajectory, a read-only instrument on `_pop_candidate`):
- **33853, 33699, 12591: the budget's order.** The leaf's own solves and its declaration are identical at both codes.
  07c popped it for bisection while Σe' was still above the request (33853: pop 12 of 40, Σe' 8.83e-33 against
  7.20e-33, before any trust check; 33699: pop 6, 5.90e-34 against 5.75e-34, unchecked; 12591: pop 9, 1.151e-31 against
  1.065e-31, trusted with the same D 4.009e-32) and it was then the largest error. 07d reached its request with the leaf
  in the tree and never popped it (final Σe' 6.26e-33, 4.66e-34, 9.53e-32). *Inference:* 07d's other leaves declared
  less at that stage (the gate-changed spans' CC declarations in place of 07c's Levin residuals and CC47 pairs), so the
  budget closed before the leaf was reached; the trajectory shows the totals, not which leaves made the difference.
- **37337, 12977: the route change flipped the trust check.** The leaf's last quarter (RR) has V = 9.20π and 9.95π. At
  07d the gate sends it to CC₉₃, whose value is accurate (err −1.7e-36, −9.8e-36); at 07c it went to the Levin solve,
  whose value was poor (−1.01e-33, +1.88e-31). With the poor quarter δ2 was large and 07c's check found the leaf
  **untrusted** (popped first: pop 4 and pop 16); with the accurate quarter 07d's δ2 is small, r = 0.053 and 0.041, and
  the leaf is **trusted** with D ≈ δ1. A better quarter value made a wrong declaration pass.

## Classification and shares

| call | (a) CC leaf on a route-changed span understates | (b) Levin leaf's declaration understates | (c) the stop's assembly | (d) else |
|---|---|---|---|---|
| 33853 #4 | no (−5.4e-5) | **yes, 1.000** (k0) | no | the budget closed before reaching k0 (inference) |
| 12591 #5 | no (3.9e-5) | **yes, 0.967** (k45) + 0.033 shared with 07c (k44, Levin, 104 knots, \|te\|/D 1.42 at both codes) | no | as 33853 |
| 37337 #1 | no (−3.7e-6) | **yes, 1.001** (k50) | no | a route-changed **quarter** (V 9.20π) made the trust check pass |
| 12977 #3 | no (−4.4e-5) | **yes, 1.000** (k125) | no | a route-changed quarter (V 9.95π) made the trust check pass |
| 33699 #4 | no (6.7e-6) | **yes, 1.004** (k4) | no | as 33853 |

(c) is excluded by the measurements: each call's value is the plain ascending sum of its leaf values and its abserr
Σ budget_err + |fsum E|, both equal to the returned values by hex at both codes; the value's rounding is ≤ 8e-39; |ΣE|
and the converged test act as specified. The shares sum to 1 within the dissection's eps (below).

**What the five have in common:** a coarse (depth 1-4), trusted Levin leaf over a span of V/π 58-344 holding 79-137
table knots, whose solve, halves and quarters share one error, declared by δ1/(1 − r) at 2.6-15 times below it. 07d's
change did not create the defect: the Levin solves involved are bit-identical at the two codes. It changed **which
calls expose it**, by changing the budget's path (three calls) or a trust-check quarter's route (two).

**What the control does differently:** nothing in kind. It is the mirror image: 07c's leaf k22 (V/π 450, 178 knots,
r 0.120) understates 9.9 times and carries 0.9999 of 07c's error; 07d bisected the same span, trusted and with the same
D, only because at pop 17 its Σe' (1.0143e-30) exceeded the request (1.0103e-30) by 0.4%; 07c closed at 9.63e-31 without
reaching it. Which code is honest on a call is decided by such margins.

**What that suggests for the fix (inference; no code was changed or run as a variant):** neither the gate nor the CC
estimate is at fault on these calls; the CC declarations are honest and generous. The defect is that the Levin trust
check cannot see an error common to a span's solve, halves and quarters. Candidates, for a measured prompt to choose
between: refuse trust (or the δ1/(1 − r) declaration) to a Levin leaf with amplitude-table knots inside beyond a
threshold, or bisect such leaves at the knots, or check a Levin leaf against a knot-split solve of the same span; the
rate rule's spirit (07b) applied to knots. Undoing the 10π gate would only move the problem back to calls like the
control.

## Where the evidence stops short

- The knot cause is a correlation over 7 understating Levin leaves, all with ≥ 60 knots inside; no knot-split solve
  was made (a variant would be a code change; the brief forbids it).
- "07d's other leaves declared less" (three calls) is inferred from the budget's totals at the pops, not from a
  leaf-by-leaf accounting of the trajectory.
- The full per-leaf sum check closes only where every leaf's reference is tight (33853, 12591, 33699). On 37337, 12977
  and the control, shared Levin leaves of V/π 10³ to 1.6×10⁸ have v4/ref48 references dominated by their noise term
  (eps_ref up to 4e-23, far above the calls' errors); there the sum "closes" only because Σeps is huge, which says
  nothing. The dissection below does not need them.

## The sum check

Each call's value is the plain ascending sum of its returned leaves' values (checked by hex at both codes; the
rounding against the exact sum is ≤ 8e-39). Full sum, Σ(value − ref) over all leaves against v − ref_call (residual =
Σref_leaf − ref_call), against Σeps_ref + spread:

| call | code | residual | Σeps + spread | informative |
|---|---|---|---|---|
| 33853 | 07d / 07c | 3.0e-37 / 3.5e-37 | 1.24e-35 / 1.72e-35 | yes, closes |
| 12591 | 07d / 07c | -3.2e-36 / -5.6e-36 | 2.07e-34 / 2.19e-34 | yes, closes |
| 33699 | 07d / 07c | -3.0e-39 / -2.8e-39 | 1.79e-37 / 1.83e-37 | yes, closes |
| 37337 | both | 1.9e-26 | 2.5e-24 | **no** (noisy high-V references) |
| 12977 | both | 1.4e-24 | 1.4e-22 | **no** |
| 13905 | both | -6.2e-23 | 1.6e-21 | **no** |

The dissection (as the addendum's dissect_b): leaves with the same span and value bits at both codes cancel exactly, so
Σte(differing 07d leaves) − Σte(differing 07c leaves) must equal v07d − v07c (less the two roundings). Every differing
leaf of every call is referenced, all with eps_ref ≤ 6.7e-35:

| call | v07d − v07c | residual | Σeps (differing) | Σte(diff 07d) / err07d |
|---|---|---|---|---|
| 33853 | -2.641e-32 | 4.7e-38 | 2.9e-35 | 1.000 |
| 12591 | 2.647e-31 | -2.4e-36 | 1.7e-34 | 0.967 (shared leaves 0.033) |
| 37337 | -2.898e-33 | -3.1e-38 | 1.7e-36 | 1.000 |
| 12977 | -4.440e-31 | 2.9e-36 | 2.7e-34 | 1.000 |
| 33699 | 7.996e-34 | 2.1e-40 | 1.8e-37 | 1.004 |
| control | -3.644e-30 | -2.3e-35 | 1.3e-33 | 0.65 at 07d; 07c's diff leaves carry 1.000 of err07c |

All six close within their summed eps_ref (refs7's spread is ≤ 1.4e-35 and not needed).
