# Part D's rules, fixed before any replay or reference (prompt 08 §10)

Written 2026-12-08 by Part D's measuring agent, after the index of Part C's census (`state/index/`) and before any
replay, any run of the census worker, and any reference. Before this file was written two tallies had been read from the
index, both definitions of the prompt with no choice in them: the D-cap population (calls with `n_at_depth_max > 0`) and
the record-level D-atol counts (§2 below, items 1–2). They are recorded in the log as such.

## 0. Common

- **The "before"** is Part C's census `levin-phase-floor-08-census-20261202T184219`, checkpoint `8817b441…`. A call is
  named `<unit>|<kind>|<index>`, kind `group` (the unit's `calls`) or `analytic` (`other_calls`).
- **The request** of a call is `max(atol, rtol·|value|)`, with the call's own `atol` (the share `QuadSourceIntegral` gives
  it) and `rtol`, all from the census record; comparisons in exact `Fraction`s of the hex values.
- **A cap-20 replay equals the census** iff, for every call of the unit, the call summary the census worker emits equals
  the census's in every key except the timing keys (`elapsed`, every key ending `_s`, `recorded`, `worker_pid`), and
  the unit's `result` equals the census's but for `compute_time`. Any other difference is the stop of prompt §8.
- Honesty, where a reference exists: `|value − ref| / abserr`; honest iff ≤ 1.

## 1. D-cap (§10.1)

- **Population:** every census call with `n_at_depth_max > 0`, both rtols, both kinds. Each returned leaf at `depth_max` is
  classed from the unit's pickle record, first match: **window piece** (`window_07` = 1); **guarded at the cap**
  (`guard_at_depth_max_07` = 1); **floor-limited** (`phase_limited`); **untrusted at the cap** (`trusted` = 0);
  **unchecked at the cap** (`trusted` = −1, never checked: the budget was never met); **trusted at the cap**
  (`trusted` = 1). A call is listed with every class it holds and its row. "Stopped" (07c's chase stop) is read from the
  call's `chase_07c` record: a stopped leaf at the cap is counted beside its class.
- **The experiment:** each population unit re-run by Part C's census worker (copied, changed only where marked "prompt 08
  Part D": the spec's `depth_max_d` passed as `depth_max` to every `adaptive_levin_sincos` call of the unit) at caps 20,
  22, 24 and 28, one registered run per cap (slugs `d-cap20`, `d-cap22`, `d-cap24`, `d-cap28`). The cap-20 run comes
  first and must equal the census (§0); the others are launched only after it does.
- **Per call and cap:** `converged`, value, abserr, regions, depth reached, leaves at the cap by class, wall; and against
  cap 20, `|Δvalue|` over `abserr(20) + abserr(C)`. A call is **moved** at cap C iff that ratio exceeds 1. Every other
  call of the unit is compared with its cap-20 record: a cap that changes a call with no leaf at depth ≥ 20 is reported.
- **References:** the calls among the population for which any two caps' values differ by more than the sum of their
  abserrs, at most 30, drawn (if more than 30) uniformly without replacement with `random.Random(20261208)`; every one if
  30 or fewer. Method: refs7's and refs8's (split FCC at r1 and r2; QAWO where projected within 30 minutes), projected
  first. Scored at each cap. A population member that already has a reference in Part C's records (X4's sets, refs8) is
  scored on it and not read again.
- **Projection:** from the call's census wall and regions, each cap's worst case taking every leaf at the cap to the new
  cap; the four runs together beyond 12 hours is a stop.

## 2. D-atol (§10.2)

1. **The code reading:** the per-region acceptance test with a length-share `local_atol` (from prompt 05 to 06c) is
   gone; what is left is the call's request at four sites in `_adaptive_levin`, and `QuadSourceIntegral`'s length and
   group shares of `atol` that form each call's `atol`. Reported with lines.
2. **Record level, every call:** `atol > rtol·|value|` (the share is the larger term of the request at the end); and
   **decides the call's convergence** iff `rtol·|value| < abserr ≤ atol`.
3. **Mid-loop, an instrumented replay** on a sample: 100 units, 50 per rtol, drawn uniformly without replacement with
   `random.Random(20261208)` from the units holding at least one group call, the unit list saved before any run. The
   census worker (copied, changed only where marked "prompt 08 Part D": spec key `instrument_d_atol`) puts a pass-through
   `max` in `levin_quadrature`'s namespace for each call, returning the builtin's result unchanged. At each of the four
   sites where the driver forms `max(atol, rtol·|V|)` it records, from the frame's locals, whether `atol` is the larger
   term, and whether each comparison taken against that request there would go the other way against `rtol·|V|`
   alone: the running stop and its `e'` test (line 5839), the check pass and the node-limited test (5845), the final
   budget (6131), and the split clause's first test (5702; its second test, line 5733, is not seen, and only whether
   `atol` was the larger term there is recorded). **`atol` decides in a call** iff any recorded comparison goes the other
   way. One registered run, slug `d-atol`, at most four workers; every unit must equal the census (§0).

## 3. D-conv (§10.3)

Every call with `converged` False and every row with `total_converged` False, at both rtols. A call is classed by the
first rule that holds, with every flag it holds also listed:
1. **infinite declared error:** abserr not finite;
2. **within the request** (abserr ≤ request): (a) with an untrusted leaf at the cap (06m's class); (b) otherwise, named by
   what flags it (an unchecked leaf returned, a guarded leaf at the cap, other);
3. **over the request:**
   (a) **node-limited** (`node_limited`): with `abserr_eprime_sum`/request and abserr/request;
   (b) **at the cap:** a returned leaf at `depth_max`;
   (c) **budget missed with a stopped leaf:** a chase-stopped leaf returned (`chase_07c`), and the call would meet its
       request with the stopped leaves' declared errors removed from abserr;
   (d) **floor-limited:** every returned leaf floor-limited or trusted, `phase_limited` True;
   (e) **other.**
- The nine re-solved leaves without a declared resolution (NaN; `[08-knot-redeclared-leaves-outside-x9]`) are located and
  their calls' classes stated.
- **Rows:** `total_converged` False rows by the classes of their unconverged calls; for every row, `total_abserr/|total|`
  against `rtol`; cancellation `C = max_i |part_i| / |total|` over the row's parts (each group call's value times
  `1 + z_response`, with `1 + z_response` taken as `WKB_Levin / Σ_i v_i` and checked against the label's 5 digits, and
  `numeric_quad` as one part); the **cancelling rows** are those where every group call meets its request and
  `total_abserr > rtol·|total|`.
- **Honesty per class** from the references in Part C's records (X4's sets, refs8) and D-cap's.

## 4. D-rtol (§10.4)

- **Rows:** every row computed at both rtols: `d = |total(1e-7) − total(1e-8)|` over `total_abserr(1e-7)`, by band
  (`rows.json`'s `band`), by `cls`, and by the row's convergence at each rtol; with `d` over `rtol·|total(1e-8)|` beside it.
- **Referenced calls at both rtols:** every call with a reference in Part C's records, its ratio at each rtol.
- **Cost:** regions and census unit wall at each rtol.
- **Rows where 1e-7's declared error exceeds `1e-7·|total|`**, listed with their classes.
