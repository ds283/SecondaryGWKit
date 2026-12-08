# levin-phase-floor 08 Part D: issues found

Written by Part D's measuring agent on the Mac Studio, 2026-12-08. Each entry is a **proposal** for the orchestrator:
a tag, what was measured, where the numbers are, and which open issue it bears on. None is acted on (prompt §10.5);
none is a recommendation. The measurements are in `out/tables/` and `out/analysis/`.

## Proposed new issues

### `[08D-atol-share-is-formed-in-unscaled-units]`

`QuadSourceIntegral` forms each Levin call's `atol` share (by log-length, `ComputeTargets/QuadSourceIntegral.py:821`,
and by group, `:1057`) for the integral **before** the factor `1 + z_response` is applied to the value and abserr. A
call's absolute floor therefore stands in the row as `(1 + z_response)·atol_i`, so the row's effective absolute bound is
`A_s = s·Σ atol_i`, with `s` from about 1 to about 4×10¹² across the census. On 4,308 rows at 1e-7 and 5,193 at 1e-8
(class R2, `out/tables/D-conv.md`), `total_abserr` exceeds `rtol·|total|` (median ×265 and ×1,190) but is within `A_s`.
So the row's declared error is set by atol, scaled, not by rtol. Whether that is intended is not stated anywhere this
agent read. Bears on `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]` and
`[06-analytic-rad-is-computed-at-the-callers-tolerance]`.

### `[08D-total-converged-does-not-speak-for-numeric-quad]`

`total = numeric_quad + WKB_Levin`, and `total_abserr` is their sum, but `total_converged = WKB_Levin_converged` (the
AND over group calls only). On the 2,489 rows per rtol with no group call (class R0), `total` is `numeric_quad` alone
and `total_converged` holds by default. `total_abserr > rtol·|total|` on 711 of them at 1e-7 and 1,278 at 1e-8. On
rows that have group calls, numeric_quad carries most of `total_abserr` on most R3b rows (its share's 90th percentile
is 0.999 at 1e-7 and 0.998 at 1e-8). Bears on `[a3-baseline-unconverged-rows-are-stored-and-cannot-be-removed]` and on Q4 (v).

### `[08D-numeric-quad-moves-beyond-its-declared-error-between-rtols]`

Of the 9,280 rows at both rtols, 49 move between 1e-7 and 1e-8 by more than 1e-7's `total_abserr`, by up to 26.3×
(`out/tables/D-rtol.md`). All 49 are seam band with `cls` None. On 26 of them (class R0) the row has no group call, so
the difference is numeric_quad's (scipy `quad`) alone; on 36 of the 49 the move also exceeds `1e-7·|total(1e-8)|`. No
Levin call's reference shows a dishonest call at either rtol (312 referenced pairs, max ratio 0.888). This agent did
not compute a reference for numeric_quad, so which rtol's value is the further from the truth on these rows is not
known.

### `[08D-cap-call-is-floor-limited-past-the-cap]`

The one census call with a leaf at `depth_max` (`h-1e-8-0-12783|group|4`, 14 unchecked leaves at depth 20) stays
unconverged at caps 22, 24 and 28. From cap 24 on, it ends at depth 22 with no leaf at the cap, every one of its 1,153
leaves floor-limited, and abserr/request 2.572 unchanged (`out/tables/D-cap.md`). Across caps its value moves by
1.7×10⁻⁷ of the summed abserrs. So in this census the cap is never the only thing between a call and its request. It is
a population of one, with no reference. Bears on `[06m-calls-flagged-unconverged-within-their-request]` and L2.

## Observations recorded, not proposed as issues

- **The atol branch at the request sites.** Inside `_adaptive_levin` atol enters only as the larger term of one
  request per call (four sites). On the 100-unit instrumented sample, a comparison goes the other way against
  `rtol·|V|` alone on 128 of 289 group calls at 1e-7 and 217 of 279 at 1e-8, always at a comparison before the end
  (running stop, check pass, split). The final budget differs exactly where the record-level reading says it does
  (2,112 of 2,112). Analytic calls never have atol as the larger term. This is the answer to Q4 (iv); it is not a
  defect.
- **NaN declared-resolution leaves** (`[08-knot-redeclared-leaves-outside-x9]`): located in `h-1e-7-0-14051|group|6`
  (leaf 9), `h-1e-8-0-14051|group|6` (leaf 8) and `h-1e-8-0-14312|group|5` (leaves 1, 2, 3, 5, 6, 8, 136): nine in
  all, each call floor-limited (class 3d).
- **The node-limited stops** (`[06g-node-limited-stop-can-end-a-call-refinement-would-converge]`): 8 calls at 1e-8,
  abserr/request 1.00003–1.0139, e′ sum/request below 1 on all eight (0.9929–0.99996): each is held above its request by
  `|Σ E|` alone. None has a reference.
- **The stopped-leaf call** (`[07c-stopped-leaf-declaration-overstates]`): `h-1e-8-1-11248|group|4`, 16 stopped
  leaves, one carrying 0.897 of the declared error; abserr/request 5.47; without the stopped leaves' declared errors it
  would meet its request. No reference.
