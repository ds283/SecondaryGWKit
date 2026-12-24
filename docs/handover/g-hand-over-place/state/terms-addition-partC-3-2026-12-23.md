# Third addition to `terms.md` for Part C, 2026-12-23

`terms.md` and the two earlier additions for Part C are unchanged. Written before any cell of `g-fixture` ran, before any reference of the call below was taken, and before the call's own value, declared error or guard record was read.

**The case.** At N_T = 1, b = 0, `together`, on the whole-phase row, the rate of the G+q+r phase changes sign inside the integration range at all six rungs (log, stop 19). Part C uses two of them, 980 and 1e8 (section 3.3).

**The scan's rule, rewritten on the ruling.** A sign change that the integrator's guard locates, and whose call a Filon reference confirms, is not a stop. Any other sign change is, including any at b = 0.2.

**The reference check**, at 980 and at 1e8. The call is R's G+q+r.
- *N_G.* The call is built at N_G = 0.5, 1.5 and 2.5. Two of them are one calculation if the span, the knots, and the integrand and phase at 28a's sample points are identical bit for bit, and the call's own value and declared error too. Each distinct calculation has its own reference.
- *Readings.* Four, by route B of `tools/filon_reference.py`: QAWO and FCC, at resolutions 1 and 2. The reference value is FCC at resolution 2.
- *At the stationary point.* The tool integrates the segment that holds the point directly in its own variable, on panels of at most 1 to 4 rad (FCC readings: Gauss-Legendre in mpmath; QAWO readings: QUADPACK's QAG). FCC does the same for a neighbour whose rate varies by more than a factor 2.
- *A check that does not use the tool's fit.* The stretch of six segments either side of the point is integrated alone, three ways: FCC at resolution 2 on the tool's own edges; the same with every segment halved, which moves the point within its segment and changes every fit; and a composite Gauss-Legendre rule applied straight to the captured amplitude and phase, at two densities. 
- *The reference's own error*, e_ref, is the largest of: the scatter of the four readings (largest less smallest); the tool's fit noise (1 sigma, FCC resolution 2); and the largest difference between the FCC value on the stretch and the other two ways.

**The score** (B2-AT-HEAD section 7.2's rule, with e_ref in place of the scatter). With err = |raw_value - reference|:
- *confirmed* if err + e_ref <= raw_abserr;
- *missed* if err - e_ref > raw_abserr;
- *undecided* otherwise.

The verdict with the scatter alone, which is the rule as section 3.5 has it, is given beside it.
- **Confirmed** at every distinct calculation, and the point located by the guard: the rung is kept and marked.
- **Missed** at any: the rung is dropped from Q8's whole-phase cells at N_T = 1, b = 0, and the miss is reported with its size.
- **Undecided**, or the guard did not locate the point: a stop.

**What is reported for each kept cell** (N_T = 1, b = 0, `together`, whole phase, each N_G, each object): the number of points located in each G+q+r call, the window pieces, the depth reached, and whether it converged. Only R's call has a reference; the other objects' calls have the guard's record alone.
