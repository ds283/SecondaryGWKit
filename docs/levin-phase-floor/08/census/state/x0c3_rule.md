# levin-phase-floor 08, Part C census: Gate X0 (3) and (4) — the units, by a rule fixed before the K0 run at the new code

Written by the census agent on 2026-12-02, before the `k0` run is launched (so before any unit runs at the new code).
`scripts/select_x0_units_08.py` applies it, unchanged, inside the `k0` run (stage `x0_select`, after the K0 pass at h),
and writes `state/x0c3_units.json` and `state/x0c4_units.json`. A call is **untouched** iff its `num_knot_checks` is 0
(08 §1.4, §9.3.4); a call is **given a non-empty list** iff X10's record has `n_passed` > 0. "Levin calls" are the unit's
recorded `adaptive_levin_sincos` calls (group and analytic, the record's `calls` and `other_calls`).

1. **The unit where the fix acts** (clauses 3 and 4): `g-1e-8-0-33853` (run at h as `h-1e-8-0-33853`), fixed by name.
   It holds `h-1e-8-0-33853` #4, refs7's worst call (4.18 of its abserr at 07d's code) and one of §9.3.5's review calls
   (15 knot checks / 11 values / 255 solves at the code commit). It is the cheapest of the units holding a §9.3.5 review
   call in 07d's census (11.8 s; R2-28's `h-1e-7-0-13757` 18.7 s, `h-1e-7-2-1577` 22.0 s). That the fix acts in it at h
   (some call's `num_knot_checks` > 0) is read from the clause runs' own records; if it does not act, the clause is not
   met and the agent stops.
2. **The unit where the fix does not act** (clause 3), chosen from the K0 units at h (`state/k0/h/units.jsonl`), each
   recorded `done`, with at least one Levin call, other than the unit of item 1:
   1. **if some such unit has `num_knot_checks` 0 in every Levin call**, the one with the most Levin calls given a
      non-empty knot list (so that the knot check ran over knots on them and re-solved nothing), then the most Levin
      calls, then the most group calls, then the first in 06k's K0 order. Clause 3 is then read on that unit whole;
   2. **otherwise**, the unit with the most untouched Levin calls, then the most untouched calls given a non-empty list,
      then the fewest acted calls, then the most group calls, then the first in 06k's K0 order. Clause 3 is then read on
      that unit whole and, for "where it does not act", on each of its untouched calls, each compared with the
      instruments on and off (as the whole unit must be).
   A call whose four counts (`num_knot_checks`, `num_knot_values`, `num_knot_solves`, `knots_supplied`) are missing at h
   is a fault: the script exits 1 and writes nothing.
3. **Clause 4** runs the unit of item 1 twice at h, in two fresh workers at once.

The stop-2 report says which reading (2.1 or 2.2) was used and why.
