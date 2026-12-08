# Issues seen by the 08 rehearsal agent (R34), not acted on

For the orchestrator to put to the user at 08's records commit. None is a stop, and none blocks a verdict of §5.

1. **Some analytic calls re-solve leaves on their knots and yet leave their stored abserr bit-identical to R33's.**
   Proposed slug: `[08-r34-analytic-knot-redeclaration-leaves-abserr-unchanged]`.
   - **Measured:** of the 1,713 analytic calls with `num_knot_checks` > 0, 1,466 have a stored block record (abserr,
     regions, converged, the guard counts) equal to R33's. 719 of those return K on some leaf. 247 differ, all in abserr.
     25 rows did not move although an analytic call in each had a check; each such call has `num_knot_values` 0
     (`out/knot_counts.txt`, `out/knot_counts.json`).
   - **Expected otherwise:** §1.1 re-declares every re-solved leaf as D + |K − Q|. So a call's abserr should move unless
     |K − Q| falls below the resolution of the call's abserr sum, or unless the stored block abserr is not the call's
     own.
   - **Not verified here.** The replay records the counts, not |K − Q| per leaf.
   - **Bearing:** §9.3.4's row prediction allows it, and it holds. X9 counts what each re-declared leaf declares, so §6's
     census could settle the mechanism.
   - **Next step:** in §6, tabulate |K − Q| against the call's abserr on the analytic leaves with a knot check.

2. **QuadSourceIntegral's stage took 2.07× R33's** (53 m 4 s against 25 m 41 s), with summed regions up 0.3%.
   - The replay took 1.82× 07d's.
   - The added work counted is 1,341,038 knot-interval solves. They sit outside every older count, as §1.1 says.
   - This is a cost fact, not an argument (README §5 rule 4). §6's X0 projection is the census's check against 48 h.
   - **Next step:** none here.

3. **48 group records declare a smaller abserr under R34** (down to 0.451 of R33's), and 21 rows do.
   - None fails S3. Two of the four records beyond e33 + e34 (record level, descriptive) have a smaller declaration.
   - This is the behaviour §9.3.6 folded into `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`: wider leaf
     declarations change where the driver refines.
   - **Next step:** nothing new to open; recorded under that issue.
