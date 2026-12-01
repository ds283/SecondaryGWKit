# levin-phase-floor 08 Part A: proposed issues

Each for the orchestrator to open, narrow or leave; nothing is opened here.

1. **[08a-blind-spot-at-census-scale-is-knot-structure]** (narrows `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`)
   — the trusted Levin leaf's shared error is the collocation's failure to resolve the amplitude tables' piecewise
   structure. On 86 understating sample leaves the leaf re-solved between its knots leaves a median 8 × 10⁻⁵ of the error,
   the midpoint split leaves 1.00 of it, and 2N leaves 0.19. 07d's census holds 2.02 M trusted Levin leaves; 141 k group
   leaves span 60+ knots and 268 k span 20–59; in 60+|g|60–1e3 50 of 97 scored leaves understate.
2. **[08a-no-signal-catches-every-understating-leaf]** — the best signal, SKS (|K − Q| > D, K the leaf re-solved on its
   knot intervals), catches 84 of 86; its misses are an analytic leaf with no knots read (probably a reference failure:
   every level and order agrees to 10⁻²⁷ against a claimed error of 5.6 × 10⁻²⁴; ref48 still moving at 2,048) and a leaf
   at |te_Q|/e′ 1.011 with ratio 0.978. Its smallest detection margin is 1.0045. A margin stated for the code (section 1)
   would have to cover these.
3. **[08a-leaf-references-at-their-noise-floor-above-60pi]** (with `[07d-leaf-reference-understates-its-own-error]`,
   `[07d-v4-cannot-reference-high-v-levin-leaves]`) — in seven strata (all V/π 60–10³ and analytic or 0–4 knots, and
   0|g|20–60) fewer than 40 leaves could be scored from up to 144 drawn: v4's and ref48's stated errors exceed e′ by 10 to
   10¹³ times. Two strata (0|g|20–60, 0|g|60–1e3) are exhausted with none scored. The blind spot there is unmeasured.
4. **[08a-v3-sigma-least-squares-fails-on-one-piece-high-v-leaves]** — v4's σ̂ (Part A's v3 `chebfit`) raises an SVD
   failure on one-piece leaves at V/π 654 and 953 (`0|g|60-1e3#133`, `unread|a|60-1e3#113`): two leaves unreferenced.
5. **[08a-composite-cc93-on-knot-intervals-can-be-wrong-by-orders]** — VCKR's signal on some bounded leaves is 10⁴–10⁷
   times D (high V between knots): CC₉₃ on a knot interval does not resolve it; VCKR loses convergence on 16 calls.
6. **[08a-2n-misses-r2-28]** — VN2R (Q at 2N) leaves R2-28 dishonest at 1.10 at both rtols; order alone does not see
   R2-28's error.
7. **[08a-probe-ran-unregistered-past-ten-minutes]** — the cost probe's sixth worker (07c's control leaf k22, a ref48
   reading of 1,307 s) passed ten minutes unregistered and was stopped by pid (log deviation 7); the orchestrator's rule
   since: register from the start anything whose cost is not known.
8. **[08a-ref48-screen-excludes-nothing]** — the second pass's screen (state/rule_ref48_and_topup_08.md section 1 (a))
   took noise48_min from σ̂; on the undecided leaves v4's eps is its change term, not its noise, so the screen excluded
   none, and 1,154 of 1,464 second-pass leaves stayed undecided (about 6 h of the 14 h).
