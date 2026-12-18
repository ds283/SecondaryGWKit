# handover prompt 26 — addendum to rules.md, fixed before the reference run

Written 2026-12-18 on the Mac Studio, after Part 1's listing, the sample (`state/sample.json`, by rules.md §4
unchanged) and the replay of two control rows, and **before any reference of the run was taken**. The only reference
readings seen before this file are the timing probes of `out/refs_timing/` on two calls of the first control row
(`c003`, 20 cycles, all four readings; `c010`, $2\times10^8$ cycles, FCC and QAWO at resolution 1, and reference (a)).
rules.md is not changed; its SHA-256 stays `22376fb3…`.

## A1. Why an addendum

rules.md §4's rule, applied as written, yields **3** True→False rows (not up to 12), because every failing group of the
65 rows falls in one class per $k$: just below the declared point at $z=4.25\times10^7$ (QCD's `T_LO`, where $H$ jumps
by $4.44\times10^{-4}$), declared by G, Tq and Tr together. The 4 controls are as the rule gives them. The sample is
kept as the rule gives it.

## A2. The supplement (a census, not a sample)

Because 3 rows answer Q2 for only 1 + 1 + 1 failing groups, **every** failing group call of the 65 True→False rows (76
calls) is referenced as well, and reported apart from the rule's sample as "the supplement". It is not a selection:
it is all of them. Its row totals are scored as rules.md §5 says, with the unreferenced groups' declared errors stated
separately.

## A3. Which readings a call gets

The replay shows that the sub-interval below $4.25\times10^7$, where every failing group is, holds
$10^8$–$10^{10}$ cycles of a group's phase. QAWO's panels span at most $2^{12}$ rad (resolution 1) and $2^{10}$ rad
(resolution 2), so its cost grows with the cycle count (probe: 656 cpu-s for resolution 1 at $2\times10^8$ cycles),
while FCC's does not (one to three $t$-panels per segment). The rule, fixed here:
- a call gets all four readings when the projected cost of its two QAWO readings,
  $0.9\,{\rm s}\times n_{\rm segments} + 1.65\times10^{-5}\,{\rm s}\times n_{\rm cycles}$, is at most 3,600 cpu-s;
- otherwise it gets the two **FCC** readings only (resolutions 1 and 2). Its scatter is then the spread of those two,
  and the record says, per call, that the QAWO readings were not taken and why. Its reference value is still FCC at
  resolution 2, as the tool's own.

This is a deviation from §3.2's "four readings" for those calls (log: STRUCTURALLY REQUIRED by the 6-hour cap).

## A4. Every call is replayed before it is referenced

`refs26.py` re-runs each captured call exactly as captured and requires its value, abserr and converged to equal the
capture's by hex before using it. A call that does not reproduce is reported and not scored. The driver's counts for
that re-run (`num_untrusted_regions`, `num_guard_at_depth_max`, `num_phase_limited_regions`, `max_depth`, the abserr
components) are recorded, and say why a call reports `converged` False.

## A5. The stop of §7 on scatter

"A reference's readings disagree beyond its own scatter in more than a quarter of the calls" is read as: the
reference does not **count** (its scatter exceeds the call's declared abserr, rules.md §5) in more than a quarter of
the calls. Counted separately for calls with four readings and with two.
