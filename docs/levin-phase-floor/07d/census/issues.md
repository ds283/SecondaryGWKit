# levin-phase-floor 07d Part C §6 (census agent): issues proposed, for the laptop and the user

Proposed only; none is opened here. Numbers from `log.md` ("Z1–Z8 scored") and `out/scores/summary.json`.

1. **The noise term raises many declarations by orders of magnitude.**
   - $\kappa s_{\rm own}$ exceeds $\max(|{\rm CC}_{185}-{\rm CC}_{93}|, \text{floor})$ on 11,610,586 of the census's
     13,698,101 Clenshaw–Curtis solves (84.8%).
   - On acted group calls, abserr against 07c's has median 1.02 and p99 41×.
   - 38 calls exceed 1,000×; the largest is `h-1e-7-2-33388` #0 at 57,180× (1.05×10⁻³⁴ against 1.9×10⁻³⁹). All 38
     are converged under both codes.
   - It costs accuracy claimed, not honesty: no referenced call becomes dishonest. It may weigh on 08's
     `total_converged` and the depth cap.
   - Next step: tabulate the overstatement factor on referenced calls by stratum, against Part A′'s
     $D/\text{true}$ (median 5.85 on group leaves).
2. **Seven group calls move past the sum of 07c's and 07d's abserrs.** Each is converged under both codes, with a move
   over the sum of 1.02–2.21:
   - `h-1e-8-3-13905` #2 and #3;
   - `h-1e-8-0-33853` #4;
   - `h-1e-8-0-12591` #5;
   - `h-1e-8-3-37337` #1;
   - `h-1e-7-0-12977` #3 (the W2 call's unit);
   - `h-1e-8-0-33699` #4.

   One of the two declarations understates on each, and none is referenced. Next step: references for the seven (07's
   V4 method), to say which code understates.
3. **Ten group calls are newly unconverged against 07c's**, as budget misses at 1.0002–5.46 of the request. None has an
   untrusted leaf or a leaf at depth 20; 9 of 10 have no stopped leaf. The change acts in all ten (162–3,483 CC solves).
   The largest is `h-1e-8-1-11248` #4 (G+q-r) at 5.46, its abserr carried 0.899 by a stopped trusted Clenshaw–Curtis
   leaf at depth 9. This is descriptive, never a stop (the dispatch). It is the pattern of Part B's draws at rtol 1e-10
   at census scale: 10 lost, 172 gained.
4. **The largest honest ratios rose toward 1.** Both stay below 1, and nothing is attributed here (the dispatch). Worth a
   look in 08 beside the blind spot.
   - Z6: 0.828 → 0.964 (`b-1e-7-3-37351` #1).
   - Z4: 0.805 → 0.964 (`R2-08~o`).
5. **No census unit with a Levin call is untouched in every call.** So Z1's row clause is vacuous at 07d, and Z0 (3)'s
   "unit where the change does not act" had to be read by calls (deviation 4, accepted by the user). Any later prompt
   whose change acts in most calls needs its unit-level clauses written for that.
6. **Harness:** 07a's diagnostic `route_07a.min_margin_6pi_same` now carries the gate's threshold (10π) under a 6π name.
   Its values are not comparable with 07c's. A later harness should rename it, or record the threshold beside it.
