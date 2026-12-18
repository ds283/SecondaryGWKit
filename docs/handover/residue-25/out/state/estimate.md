# Prompt 25 Part B: the run's time estimate (§2.5), formed before the launch

**Central: about 4,900 s of cell time (1.4 h), so about 0.7 h of wall time at two cells at once.
High case: about 4 h of wall time.**

**The inputs.**
- B2's `R`, re-run at the dispatch SHA (`state/control_b2r.txt`): integral time 19.5 s at
  `together` 980 and 56.8 s at $10^8$. Over the ladder's span the cost grows as
  $x_{\rm resp}^{\alpha}$, with $\alpha = \ln(56.8/19.5)/\ln(10^8/980) = 0.093$.
- Off the ladder, at `together` 300, the driver ran all 13 objects of this harness
  (`offladder/driver300/`). Their walls sum to 153.7 s, and R's integral time was 16.5 s.

**The model.** Each rung's 13 cells cost $153.7\ {\rm s}\times(19.5/16.5)\times(x/980)^{0.093}$.
Summed over the 16 rungs this is 4,918 s of cell time. Two cells run at once, so the wall time is
about 2,460 s.

**The high case.** Every cell at the rungs $10^7$ (three shapes) and $10^8$ costs what 07c's `R`
cost at `together` $10^8$, 480 s (B2-AT-HEAD §7.6). That is $4\times13\times480 = 25{,}000$ s, plus
the rest, about 2,700 s: roughly 7.7 h of cell time, or 3.9 h of wall time.

**The ceiling.** Each cell has a 1 h budget. Prompt 14 estimated 6,000 s of cell time, at 07c's
driver.
