# levin-phase-floor 08 Part A: the tables' columns (prompt section 2.6), fixed before any variant runs

Written 2026-11-30 by the measuring agent, before any leaf of section 2.3 was solved and before any variant existed.
Every ratio is formed in exact `Fraction`s from the doubles (hex) and shown rounded. Verdicts are v4's item 6:
for a declaration D of a value v against a reference ref with stated error eps, **bounded** if D >= |v - ref| + eps,
**understates** if D < |v - ref| - eps, **undecided** otherwise; "closer" between two values only where their
|errors| differ by more than 2 eps.

## Table 1 — B-C (out/tables/t1_bc.md)
Over every returned trusted Levin leaf of 07d's census (trusted == 1, type Levin):
- leaves by knot band (0, 1–4, 5–19, 20–59, 60+, unread) x call kind (g group, a analytic) x V/pi band (10–20, 20–60,
  60–1e3, >=1e3) x rtol (1e-7 / 1e-8);
- calls holding at least one such leaf, by knot band x kind x rtol, and the distribution of the share of each call's
  abserr that the band's trusted Levin leaves declare (sum of their e' over the call's abserr: <0.01, <0.1, <0.5, <0.9,
  >=0.9);
- the knot pass's own counts: units in error, unmatched, leaves not reached; calls unread by kind.

## Table 2 — B-M (out/tables/t2_bm.md), per stratum (knot band x kind x V/pi band) and for the carriers
- drawn, reproduced (V_P, Q, delta1, delta2, r, V equal to the census by hex), settled (v4 settled, or ref48 not moving
  at 2,048), scored (settled and the verdict of Q against its e' decided);
- of the scored: bounded / understating (Q against e'); median and max |te_Q| / e';
- the levels: median |te_P|, |te_H|, |te_Q| over e'; the shared part s (the smallest in magnitude of te_P, te_H, te_Q,
  signed) over delta1 and over delta2 (median, max); the share of leaves whose three errors have one sign;
- order: for N' = N - 8, N + 8, 2N, the median |s(N')| / |s(N)| and the share of leaves where s moves by more than half
  of itself; the median |te_Q(N')| / e';
- knots: for the knot-interval sum (Levin; production route), the groups of 8 (both) and the midpoint split (both), the
  median |te| / e' and the share of leaves where |te| < |te_Q|;
- another method: CC_93, CC_185 and composite CC_93 on the knot intervals, median |te| / e' and the share decided closer
  than Q;
- the value closest among V_P, Q and CC_93 (counts; undecided counted).

## Table 3 — B-S (out/tables/t3_bs.md)
For each signal (at most six; each with its definition, constant and basis):
- per stratum and on the carriers: understating leaves detected / understating leaves; bounded leaves refused (false
  refusals) / bounded leaves; undecided leaves refused;
- the margin: for a threshold signal, the smallest signal-to-threshold ratio over detected understating leaves and the
  largest over undetected ones;
- the solves (or Clenshaw-Curtis evaluations) it adds per trusted Levin leaf;
- qualified (detects every understating leaf of the sample and of the carriers, within the stated margin): yes / no.

## Table 4 — the variants on every referenced call, the carriers and (Rb) (out/tables/t4_variants.md)
Per variant (07d's code, "tree", first):
- referenced calls (scored by 07's rule: spread <= min abserr / 100 over the codes scored; honest if converged and
  |v - ref| <= abserr, dishonest if converged and above, else unconverged): honest / dishonest / unconverged, by set;
- every referenced call honest or unconverged at the tree that becomes dishonest under the variant (named, with its
  ratio);
- the carriers (R2-28 at both rtols, R:a:W2-0-12977-5, refs7's seven): each call's ratio and verdict;
- (Rb): each call's ratio and verdict where scored; reported, not scored, where the reference spread is not below a tenth
  of its abserr;
- converged changes against 07d's code (lost / gained), calls touched (not equal to 07d's replay record);
- qualifies (no referenced call honest or unconverged at 07d's code becomes dishonest; every carrier honest or
  unconverged): yes / no.

## Table 5 — cost against 07d's code, per call kind (out/tables/t5_cost.md)
Per variant and per call kind (g, a) over every replayed call: regions / 07d's, subregion solves / 07d's, wall / 07d's
(summed), the variant's own counts (refusals, re-declarations, value choices, added solves), calls whose knots could
not be read (the variant behaves as 07d's code there).
