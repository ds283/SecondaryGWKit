# The ten group calls converged at 07c and unconverged at 07d

Asked by the laptop orchestrator for the final report; this is not a stop. Everything here is read-only from the two
census checkpoints and their region pickles, with each line's and each pickle record's SHA-256 checked. Nothing was
re-run.
- Scripts: `scripts/newly_unconverged.py` (output `newly_unconverged.out`, `.json`) and the inline reads recorded beside
  it.
- `converged` is set at `levin_quadrature.py:5967`: `budget_met = abserr_total <= max(atol, rtol|v|)`. A call stops
  without meeting the budget only when no leaf is refinable: every leaf holding error is floor-limited or at
  `depth_max`, or the call is node-limited.

**None of the ten is referenced.** None is in Z4's 432 scorings, Part A's regression sets, Z6's 24, or Part A′'s 4,204
replayed calls. There is no honesty ratio to give. None has an untrusted leaf, a leaf at depth 20 or a guarded leaf.

| # | call | triangle (k, q, r)/Mpc | request | 07d: abserr/req | 07c: abserr/req | regions 07d / 07c | leaves Levin/CC 07d; 07c | CC solves / route changes / noise set (07d) | stop at 07d |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `h-1e-7-0-14051` #6 G-q-r | 3.14e5, 1e5, 3.14e5 | atol | 1.914 | 0.9985 | 592 / 371 | 135/457; 74/297 | 1928 / 216 / 1668 | all 592 leaves floor-limited |
| 2 | `h-1e-8-0-14051` #6 G-q-r | same | atol | 1.913 | 0.9985 | 591 / 371 | 134/457; 74/297 | 1928 / 216 / 1668 | all 591 floor-limited |
| 3 | `h-1e-8-0-14312` #5 G-q+r | 3.14e5, 1e5, 3.14e5 | rtol | 1.256 | 0.9988 | 688 / 293 | 128/560; 74/219 | 3483 / 267 / 2896 | all 688 floor-limited |
| 4 | `h-1e-8-0-12660` #0 G | 3.14e5, 1e5, 3.14e5 | rtol | 1.540 | 0.976 | 166 / 78 | 0/166; 0/78 | 753 / 1 / 433 | all 166 floor-limited |
| 5 | `h-1e-8-0-12858` #0 G | same | rtol | 1.497 | 0.9455 | 162 / 79 | 0/162; 0/79 | 737 / 1 / 430 | all 162 floor-limited |
| 6 | `h-1e-8-0-33925` #0 G | same | rtol | 1.661 | 0.9414 | 167 / 79 | 0/167; 0/79 | 757 / 1 / 433 | all 167 floor-limited |
| 7 | `h-1e-8-1-11248` #4 G+q-r | 9.85e5, 1e5, 9.85e5 | atol | 5.461 | 0.9245 | 576 / 109 | 59/517; 60/49 | 1891 / 222 / 1618 | all 576 floor-limited; one chase-stopped leaf |
| 8 | `h-1e-8-0-12720` #4 G+q-r | 3.14e5, 1e5, 3.14e5 | rtol | 1.0006 | 0.991 | 103 / 167 | 39/64; 51/116 | 582 / 72 / 479 | node-limited |
| 9 | `h-1e-8-1-10926` #6 G-q-r | 9.85e5, 3.14e5, 9.85e5 | rtol | 1.0003 | 0.8603 | 26 / 42 | 15/11; 22/20 | 162 / 28 / 159 | node-limited |
| 10 | `h-1e-8-3-38017` #4 G-q-r | 1e5, 9.85e5, 9.85e5 | rtol | 1.0002 | 0.977 | 83 / 94 | 48/35; 55/39 | 370 / 51 / 337 | node-limited |

Notes on the table:
- **Resampled** is 0 on all ten.
- **07c's code records no CC-solve count.** The leaves column gives the returned Clenshaw–Curtis leaves at both codes
  instead.
- **At 07c**, every one of the ten stopped on the budget (`running_stop` true), with only 5–180 of its leaves
  floor-limited.

## Three mechanisms

**(A) The noise term makes every leaf floor-limited (calls 1–6).** The failing leg is the Clenshaw–Curtis leaves' own
declarations, summed.
- **Every returned leaf is floor-limited at 07d,** so no leaf can be refined. The loop ends with the sum of the leaves'
  floors above the request.
- **The round-off (floor) term is now the call's error:**
  - at 07d it is 0.86–1.17 of abserr, and the resolution term is 0.000;
  - at 07c it was 0.001 of abserr on the three G calls and 0.09–0.22 on the others, where the resolution term carried
    0.95–1.0.
- **On intervals the two codes both returned as CC leaves,** the CC declarations rose:
  - 5.9×, 5.9× and 8.5× on calls 4, 5 and 6;
  - 3.5× on calls 1–2 and 4.3× on call 3.

  The rule's nested estimate, |CC₁₈₅ − CC₉₃|, is that of finer rules than 07c's (CC₄₇ with an estimate against CC₂₄),
  and should not exceed it. So the rise on an unchanged interval is the noise term κ s_own entering the floor. That is
  an inference. The record does not say, leaf by leaf, which term set it;
  the noise term set the declaration on 57–87% of these calls' CC solves.
- **Cause: the noise term s_own.**
  - On calls 4–6 the 10π gate made one route change each; it is not the cause there.
  - On calls 1–3 (216 and 267 route changes) the gate also moved spans from Levin to CC. The Levin leaves' resolution
    share went 0.95–0.98 → 0, so the gate widens the part of the call that carries the noise floor.
- **Calls 1–2 are one computation at two rtols.** Their request is the call's atol (rtol|v| is below it at both rtols),
  so the two rtols give the same tree and the same miss.

**(B) A chase-stop declaration at r ≈ 1 (call 7).** The failing leg is one chase-stopped CC leaf at depth 9, on
[19.32799, 19.33514].
- Its declared e′ is 2.278×10⁻³³, which is 4.9× the request on its own and 0.899 of the call's abserr.
- It is exactly 07c's stopped-leaf rule: max(residual 5.97×10⁻³⁷, δ₁ 1.86×10⁻³⁷)/(1 − r), with r = 0.99974.
- The leaf's residual is below its ν_B (1.36×10⁻³⁶): it sits at the noise level, and its halves converge no faster
  than itself.
- Without that leaf, the other leaves' floors sum to about 0.1 of abserr, below the request.
- All 576 leaves are floor-limited, so the leaf could not be refined instead.
- At 07c, the chase carrier on this call held 0.013 of a converged abserr.
- **Cause: something else.** It is 07c's stopped-leaf declaration, reached because the noise term left every leaf
  floor-limited (576 of 576 against 62 of 109) and the 10π gate reshaped the tree (222 route changes; 109 → 576
  regions). The request here is also the call's atol.

**(C) Node-limited stops at the request (calls 8–10).**
- **The failing leg** is the signed node-error term |ΣE|.
  - Σe′ is 0.998–1.000 of abserr, essentially at the request.
  - |ΣE| is 0.000–0.002 of abserr and tips the total 1.0002–1.0006× over.
  - These are node-limited stops: refinement ended with Σe′ meeting the request (the comment at
    `levin_quadrature.py:5958`).
- **The Levin leaves' resolution still carries 0.74–0.75 of abserr.** The CC share rose to 0.16 on calls 8–9 (from
  0.006 and 0.056) and stayed near 0.21 on call 10.
- **The trees changed under 28–72 gate route changes,** with 4–5 Levin → CC changes on intervals both codes returned.
  The leaves only 07d returned carry most of the new abserr.
- **Cause: something else**, the node-limited stop, on trees reshaped by the 10π gate. The noise term raised the CC
  share but is not what tips the call over.

## Issues already on the board
- **Call 7** belongs to `[07c-stopped-leaf-declaration-overstates]`, assigned 2026-11-21 to 08. Its numbers are that
  issue's formula exactly.
- **Calls 8–10** belong to `[06g-node-limited-stop-can-end-a-call-refinement-would-converge]`.
- **Calls 1–6** are the cost of the fix for `[07c-integrand-noise-above-the-cc-floor]` (assigned to 07d, closing or
  narrowing in 07d's records commit). They are new evidence for the census agent's proposed issue 1, the noise term
  inflating declarations, and for no open issue as it stands.
- **The triangles:**
  - nine of the ten are at r = k > q, the geometry of
    `[a3-baseline-quadrature-tolerance-is-unreachable-on-squeezed-triangles]`;
  - calls 1, 2 and 7 are atol-bound, which touches `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`'s
    length-share atol.

  Both are context only: neither issue explains the change between the codes.
