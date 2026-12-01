# levin-phase-floor 08, Part A″: issues proposed (none opened)

Proposed for the orchestrator and the user to rule on. Nothing here is opened on the board or in `docs/OPEN_ISSUES.md`.

1. **`[08-addendum-k-unmeasured-on-sine-component-leaves]`.** Part A's leaf sample (B-M) read its knots with Part A's
   reader, which reads nothing on the Y calls (the three-Bessel sine component). So its 238 unread sample leaves, all
   of them analytic, carry no K. Table A2's leaf level says nothing about K against Q on the sine component's leaves.
   At call level, the 1,760 newly knotted analytic calls are 82 referenced, all honest under every code (A3). But on 6
   of those 82, VKDV, now given knots, is decidedly farther from the reference than without them (closer on none), and
   VKDH5 on 2 (log, observation 2). If a threshold below 20 is chosen, K's accuracy on those leaves is measured only at
   call level. *Impact:* the A2 leaf evidence for T = 1 or 5 covers the cosine component and the group calls only.
   *Next step, if wanted:* the B-M measurement (K against v4 or ref48) on a stratified sample of the Y calls' trusted
   Levin leaves with the extended reader's knots.

2. **`[08-addendum-vkd-value-moves-through-refinement]` (for the record; may be folded).** §9.2.3 says that VKD "returns
   Q, 07d's value, ... so it is never less accurate than 07d's code". Leaf by leaf it does return Q. But the wider
   declarations move where the driver refines, and VKD's call value differs from 07d's on 33 of 4,294 calls. Of the 21
   scored, it is closer on 19, farther on 1 by a factor of 1.000 (`d:h-1e-8-3-38473|g1`), undecided on 1. *Impact:*
   none on honesty. It qualifies §9.2.3's sentence, and it means Part C's X1 ("a call the fix does not touch equals
   07d's") must count calls whose value moves without any leaf returning K. *Proposed:* fold into
   `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]` with §9.2.3.
