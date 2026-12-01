# levin-phase-floor 08 Part A: the 48-point pass and the strata's top-up — rules fixed before either is read

Written 2026-11-30 (about 14:40Z), after batch 1 and the carriers were read on v4 (and ref48 where v4 did not settle,
diag5's `one_leaf`), before any second-pass reading and before batch 2 was drawn from the saved orders.

## 1. The 48-point rule where v4 is undecided (prompt section 2.3)

Batch 1 read ref48 only where v4 did not settle (diag5's `one_leaf`); the prompt asks for it "where v4 is undecided".
So a second pass, `ref48_bm_08.py`, takes ref48 exactly as `ref48_add.py`/`one_leaf` form it (the leaf split at the
reader's knots; composite 48-point Gauss-Legendre, n = 512 and 1,024 panels a piece, and 2,048 where |I_1024 - I_512|
exceeds 2 sigma_hat sqrt(sum w^2); eps48 = c + noise; sigma_hat the leaf record's v3 sigma_hat) on:
- (a) **every settled leaf whose v4 verdict of Q against its e' is undecided, unless ref48 cannot decide it**: ref48's
  noise term is at least noise48_min = 2 sigma_hat sqrt(S48 / 4096 * L^2 / (k + 1)) (S48 the sum of the squared
  48-point weights on [-1, 1], L the leaf's width, k its knots; the most favourable split), and a verdict needs
  |e' - |te|| > eps48 >= noise48_min. A leaf with noise48_min >= |e' - |te_Q,v4|| + eps_v4 cannot be decided by ref48
  and is reported "at the reference's noise floor", not read;
- (b) **every leaf whose v4 verdict is "understates"**, to confirm it (v4 can understate its own error,
  `[07d-leaf-reference-understates-its-own-error]`; an IMPLEMENTATION CHOICE);
- (c) every leaf of batch 2 (section 2 below) meeting (a) or (b).

**The final reference** of a leaf: ref48 where read and not "moving at 2,048"; else v4's (settled); a leaf whose ref48
is moving at 2,048 and whose v4 is unsettled is unscored. Verdicts are v4's item 6 on the final reference. A leaf whose
verdict changes between v4 and ref48 is listed.

**Cost:** projected before it runs from diag5's ref48 walls (median 142 s, 21 s to 1,244 s, by pieces); run as a
registered run; beyond 3 hours is reported to the orchestrator before it runs.

## 2. The top-up (prompt section 2.3, "at least 40 scored leaves a stratum, or exhausted")

The strata's orders are saved (state/sample_bm_order.json, 400 a stratum, seeded). Exhausting a stratum of 10^5 leaves
is not possible, so:
- **batch 2:** positions 48–143 (96 more) of every stratum with fewer than 40 scored leaves after batch 1 and the
  second pass;
- **batch 3:** positions 144–399 of every stratum still below 40 scored after batch 2 whose scored share over batches 1
  and 2 is at least 10 % (so that 400 draws could plausibly reach 40);
- a stratum still below 40 is reported with its drawn, settled, scored and noise-floor counts. Every drawn leaf is
  reported, scored or not.
