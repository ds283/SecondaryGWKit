# Log 03 — what each difference does

**Prompt:** [`03-what-each-difference-does.md`](../03-what-each-difference-does.md)
**Commit:** *"Measure what each difference between the QCD cosmologies does"*
**Model:** Claude Opus 5.6
**Date:** 2026-12-29 (begun 2026-12-28)
**Result:** complete. The chain's first end is `QCD_Cosmology` bit for bit, no variant is refused, and D2's effect is as predicted to 4e-7. **One finding is new: above $k\approx1.7\times10^7$/Mpc the knot spacing of the fit moves $T$'s amplitude by up to 3.9 %,
as much as steps 2 and 3 do.** Q1 failed as written over 50 $k$, so the work stopped there; the user accepted the answer below on 2026-12-29 and it went on. **The addendum at the end, of the same day, explains the 3.9 % and replaces it by 0.6 %:** the spacing stays at 0.1 (D11).

## Answers

All from [`measure_chain.py`](../measure_chain.py), with its output in [`measure_chain.txt`](../measure_chain.txt). "Over 50" is the production $k$; the predictions came from five $k$. Changes are at fixed redshift, later variant less earlier.

| # | Answer | Prediction |
|---|---|---|
| Q1 | **0 is `QCD_Cosmology` exactly:** $H$, $w$, $c_s^2$, $T$, $G$. **5 has `QCD_Consistent`'s $H$, $w$ and $c_s^2$ exactly,** and meets its $T$ to **1.3e-5** of the envelope and its $G$ to **2.6e-9** over 50 $k$ (medians 2.2e-8 and 1.2e-10). At the prediction's five $k$: 6.5e-8 and 9.9e-10 | identical; 6.8e-8 and 1.0e-9 |
| Q2 | **0 of 198 refused, for every variant,** the six beside the chain and both registered cosmologies too. Deepest bisection **6** of 6 allowed, on 1a and 1b for $T$; at most 4 on the others. Largest condition number **2.6e2** of $10^4$ | none |
| Q3 | Against its own equation, largest over 50 $k$: 0 **6.6e-9**, 1a and 1b 1.2e-8, 2 9.5e-8, 3 3.3e-7, 4 and 5 **3.4e-7**, the registered `QCD_Consistent` **3.0e-10**. From 3 to 4: **2.4e-7 rad** and **3.1e-5** in $\ln\lvert T\rvert$. **The floor for comparing two variants is where $T$ starts, up to 8e-5** | 2.1e-9 (0), 7.0e-8 (5); 2.4e-7 rad, 9.0e-8 |
| Q4 | $\ln H$: 1a **−1.5e-3** at every time before 10 keV; 2 **+1.2e-2** at 0.18 GeV; 3 **−8.3e-3** at 0.22 GeV; 4 and 5 **0**. $\ln(1+z)$ at exit: up to **1.4e-2** (step 2, $k = 2.6\times10^6$, which exits at 0.18 GeV), and 7.1e-3 for the whole chain | §0's table; about 6e-3 |
| Q5 | Amplitude of $T$: **step 5, −7.5e-2** at every $k$. Then 2 and 3, up to +5.6e-2 and −5.0e-2, both at $1.3\times10^7$, and above 1e-2 only for $k > 4\times10^6$; 1a −3.1e-3. Amplitude of $G$: 2 and 3, up to +1.2e-2 and −8.2e-3, for $k > 4\times10^7$; below $3\times10^7$ 1a, −1.5e-3. Phase: before 10 keV **5 for $T$, 1a for $G$**; by $z = 0.1$ **1b for both** | the same order; 2 and 3 above about $10^7$ |
| Q6 | **It puts `wBackground` off its own $H$ by 0.032 at 0.144 GeV and 0.007 at 48 GeV. On 2 that is gone, to 1.7e-9.** The 0.034 at 0.16 MeV is our clamp, and stays until step 4. Removing the disagreement moves $\ln H$ by **+1.2e-2** (2) or **+8.9e-3** (2e), $T$ by up to 5.6e-2 or 1.3e-2, $G$ by up to 1.2e-2 or 8.6e-3 | 0.032 and 0.034; first gone, second stays |
| Q7 | **Most of the split is choice.** 2e less 2: $\ln H$ **6.5e-3**, $T$ **4.9e-2**, $G$ **6.5e-3**; that is 0.8, 1.4 and 0.8 of steps 2 and 3 together. The phases are not: 0.14 rad of 53 in $T$, 0.33 of 100 in $G$ | 5.4e-3; 2.6e-2 |
| Q8 | **−0.075045, as predicted, to 3.9e-7 for every $k > 10^7$** and 2.9e-5 for all 44 $k$ more than 3 e-folds inside at 2 MeV. Below that it wavers, never by more than 1.4e-3; the largest $k$ off by 1e-3 is $1.6\times10^5$. At $10^5$: −0.0756 | −0.0750 to 1e-3; −0.076 |
| Q9 | Step 4 at 0.16 MeV: **+0.84 %** and **+2.5 %**. The chain at 0.175 GeV: **+0.64 %** and **+1.8 %**. Elsewhere at most 0.1 % and 0.3 % | +0.9 % and +2.6 %; +0.6 % and +1.7 % |
| Q10 | **Firm in everything but $T$'s amplitude above $1.7\times10^7$.** There $\delta$ = 0.05 and 0.2 move it by up to **3.9e-2** and **2.5e-2**, 1.15 and 0.72 of steps 2 and 3 together. $\mu$: 1.2e-3 in $\ln\lvert T\rvert$ (0.03), 1.8e-3 in $\ln H$ at 30 GeV (0.23) | $\delta$: 1.9e-2, as large as the steps; $\mu$: 9.4e-4 in $\ln H$ |
| Q11 | $c_s^2$ **+0.031** at 0.144 GeV. $T$'s amplitude: median **−3.0e-2**, from **−0.10** ($1.9\times10^7$) to +2.7e-2 ($1.3\times10^7$). Phase 0.02 rad at $10^6$, 8.4 at $3\times10^8$. $H$ and $G$ do not move | the same; −1.0e-2 to −3.2e-2 |

### In plain words

**Measured: what the inconsistency does.** `QCD_Cosmology`'s $H$ and its $w$ describe two different fluids near the QCD transition, by up to 0.032 in $w$. Making the two fits agree raises $H$ by about 1 % near 0.18 GeV, and by less than 0.7 % above 1 GeV. A mode that leaves the
horizon then does so up to 1.4 % away in $1+z$. $G$'s amplitude moves by about 1 %, for $k > 4\times10^7$/Mpc, and by 0.02 % at $10^6$. $T$'s amplitude moves by less than 1 % for $k < 4\times10^6$ and again above $7\times10^7$, and by up to 5.6 % between.
**How much, above $10^7$, is not settled:** it depends on how the disagreement is shared out (Q7) and, above $1.7\times10^7$, on the knots (Q10).

**Measured: what else changes.** Four things that have nothing to do with the disagreement of the fits:
- **the value of $g_s$ today** (1a) lowers $H$ by 0.15 % at every time before 10 keV, $T$ by 0.3 % and $G$ by 0.15 %. $g_\rho$ today (1b) acts only after, on the phases;
- **the table for the fits** (3) lowers $H$ by up to 0.8 % near 0.2 GeV. It largely undoes step 2, and the two together leave at most 7.9e-3;
- **$w$ below 10 MeV** (4) changes only the source's weights, by up to 0.8 % and 2.5 % near 0.16 MeV;
- **$c_s^2$ below 10 MeV** (5, D2) lowers $T$ by 7.2 %. It is the largest change to $T$, and is our choice of $c_s^2$, not a correction of the fits.

**Inferred: what the source integral of 04 should see.** $T$ enters squared, so step 5 lowers the source by 14 % at every time after about 50 keV, and by less than 0.3 % before 1 MeV. If the integral is set at earlier times it will not show. Near the transition the weights (+0.6 % and +1.8 %), $H$ and
$T$'s amplitude all change. For a triangle with a $k$ above $10^7$ the last could be the largest. 1a's 0.3 % in $T$ is everywhere. No part of this was measured: 03 does not compute the integral.

### More on some answers

**Q1.** Two causes, both small beside the steps.
- **Where $T$ starts.** Production sets $T = 1$ at the first grid node inside 5 e-folds outside the horizon. The two grids (2011 and 1828 nodes) begin one node apart at two of the 50 $k$, $7.1\times10^5$ and $7.0\times10^6$. The registered cosmology started from each of the two nodes gives 1.34e-5 and 2.97e-6,
  which is the whole of the difference there.
- **Splined against exact derivatives,** for $k > 3\times10^7$: up to 3.3e-7 in $T$, at $1.6\times10^8$, with the same hand-over. 02a found 6.8e-8 at $3\times10^8$, the one such $k$ among its five.

  The third largest, 3.3e-7 at $4.3\times10^6$, is variant 5's own numeric solve.

**Q3, the floor.** Starting one node lower moves $T$ by 2.1e-5 (median) and **7.6e-5** (largest) on `QCD_Cosmology`, and 3.2e-5 and **8.3e-5** on `QCD_Consistent`. So a change of $\ln\lvert T\rvert$ below about 1e-4 between two cosmologies means nothing. Step 4 shows it: 3.1e-5 and 8.9e-6 at the two $k$ whose first node differs,
and at most 2.7e-7 elsewhere. The phases, $G$ and $H$ are not affected.

**Q8, when it happens.** The change in $\ln\lvert T\rvert$ is $\tfrac12\ln[(\rho+p)/(sT)]$ at the time, for a mode well inside: −0.001 at 1 MeV, −0.006 at 0.5, −0.028 at 0.2, −0.061 at 0.1 and −0.0747 at 0.05 MeV.

**Q10, where it happens.** At $k = 5.0\times10^7$ and $8.1\times10^7$, all of the 3.9e-2 is there by 0.08 GeV. The largest change of $c_s^2$ itself is −1.0e-2, at 0.121 GeV, next to the table's own step at 0.12 GeV (AUDIT §3). **It has not converged:** over the $k$ above $10^7$ halving $\delta$ moves the amplitude
by 1.6e-2 rms and doubling it by 1.0e-2. Below $10^7$ neither moves it by more than 1.0e-3, nor by more than 3.9e-3 up to $1.7\times10^7$. *Inferred, not tested:* these modes are already oscillating as they cross the transition, so structure in $c_s^2$ on the scale of the knots can drive them.
The solves themselves are good to 4.5e-6 or better.

### What the user decides from this

- **D2.** Both forms are equally well solved. $dp/d\rho$ gives $T$ 7.2 % lower ($T^2$ 14 %) after 50 keV, at every $k$ inside by then, and a sound phase 31 rad ahead at $k = 10^6$/Mpc, in proportion to $k$. Before 1 MeV it changes $T$ by less than 0.2 %, and it never changes $H$, $G$ or the weights.
- **D7.** $\mu$ is firm: a factor of 3 either way moves $T$ by at most 1.2e-3, $G$ by 2.4e-4 and $H$ by 1.8e-3, near 30 GeV. **The knot spacing is not,** for $T$'s amplitude above $1.7\times10^7$/Mpc.
- **D6.** Abe, Tada and Ueda's $c_s^2$ moves $T$ by 1 to 10 %, most between $4\times10^6$ and $2\times10^7$. That is as large as D2, and unlike D2 its $c_s^2$ differs mainly at the QCD transition. It is far above what the knots do for $k < 1.7\times10^7$, and comparable with it above.

## What shipped

- **`measure_chain.py`** and its output. It imports the variants from `plan-checks/chain.py`, which is unchanged.
- **AUDIT §11,** with the chain's table and Q8's. **AUDIT's "the fits made consistent" row in §6 is 2e,** and the two agree: half its $\ln\rho_r$ is 5.6e-3, 8.3e-3, 1.2e-3 and 2.3e-3 at 0.144, 0.18, 1 and 50 GeV, against 5.5e-3, 8.2e-3, 1.1e-3 and 2.1e-3 here.
- **One issue opened,** `[03-the-knot-spacing-moves-ts-amplitude-above-1e7]`.
- No production code, and nothing registered.

## Deviations from the prompt

- **STRUCTURALLY REQUIRED — Q1's acceptance was not met, and the work stopped.** §3 allows 5 to R a factor of 1.5 on 6.8e-8 and 1.0e-9. Those came from five $k$; over 50 they are 1.3e-5 and 2.6e-9. The user accepted the answer above, with its cause, on 2026-12-29.
- **IMPLEMENTATION CHOICE — Q3 at all 50 $k$,** not five, as told to the user then. It is what shows the registered cosmology's 3.0e-10 everywhere.
- **IMPLEMENTATION CHOICE — two measurements added:** how far $T$ depends on its first node (Q1, Q3), and the temperature at which $\delta$ acts (Q10).
- **IMPLEMENTATION CHOICE — Q2 covers the variants beside the chain and both registered cosmologies** as well as the chain.
- **IMPLEMENTATION CHOICE — the plan check's five $k$ are measured beside the 50,** to compare with its figures. Medians and largest values are over the 50 alone, apart from Q1's and Q8's, which are over both.

## Verification performed

- **The steps sum to "0 to 5" exactly,** at every redshift and $k$, and no solution failed. Every phase is within **0.31 rad** of $k\int c_s\,dz/H - \pi/2$ or $k\int dz/H$, so no turn is lost. No $k$ was left out at any redshift: all are 4 e-folds inside by $z = 10^8$.
- **Answers more than 1.5 times their prediction,** besides Q1: Q3 for 0 and 5; Q4's exit times; Q5's steps 2 and 3; Q7's $T$; Q10; Q11. **The five $k$ of the plan check reproduce its figures in each,** and the larger ones are at $k$ it did not try. Q4's is at the $k$ that exits at step 2's peak in $H$. Q10's $\mu$ was read
  at 50 GeV, and is largest at 30.
- **The table's SHA-256** is AUDIT's, 545,033 bytes. It is in a scratch directory, and none of its rows is in the diff.
- **`measure_chain.txt` is one run of the committed script** from an empty folder. The parts ran one after the other, on eight processes. An earlier run of the same measurements gave the first answers; the two reports agree byte for byte.
- `black --check` is clean. The diff touches only `prompts/` and `docs/OPEN_ISSUES.md`, so no test root was run.

## Observations not acted on

- **1a and 1b reach the last bisection allowed,** 6 of 6, for $T$. They are accepted, but with no margin. They exist only here.
- **The start-node effect is another side of `[31-qcds-t-depends-on-where-it-starts]`** on `handover`'s board, which compares starts at 5 and 11 e-folds. Here the start moves by one grid node only, and `QCD_Consistent` shows it as much as `QCD_Cosmology`. That board is not edited.
- $k\tau$ is $4\times10^{12}$ rad at $k = 3\times10^8$ and $z = 0.1$, so $G$'s phase there is only good to about 5e-4 rad in double precision. Production stores it reduced, and is not affected.

## State handed to the next prompt

**The size of each step,** largest in each band of `QCD_Cosmology`'s temperature:

| Step | | 10 keV–10 MeV | 10 MeV–0.1 GeV | 0.1–1 GeV | 1 GeV–1 TeV |
|---|---|---|---|---|---|
| 1a | $\ln H$ | −1.5e-3 | −1.5e-3 | −1.5e-3 | −1.5e-3 |
| 2 + 3 | $\ln H$ | +2.3e-4 | +1.8e-4 | +7.9e-3 | −4.4e-3 |
| 2 + 3 | $\ln\alpha$, $\ln\beta$ | 2.5e-4, 7.5e-4 | −1.1e-4, 3.4e-4 | 6.4e-3, 1.8e-2 | 1.0e-3, 3.0e-3 |
| 4 | $\ln\alpha$, $\ln\beta$ | 8.4e-3, 2.5e-2 | 0 | 0 | 0 |
| 5 | $c_s^2$ | +2.8e-2 | 0 | 0 | 0 |

($\alpha = (5+3w)/3(1+w)$, $\beta = 2/3(1+w)$. Below 10 keV only 1b matters: +4.6e-4 in $\ln H$.) $\ln\lvert T\rvert$ and $\ln\lvert G\rvert$ at $z = 10^8$:

| $k$ [1/Mpc] | $10^5$ | $10^6$ | $5.0\times10^6$ | $2.449\times10^7$ | $3\times10^8$ |
|---|---|---|---|---|---|
| $T$: 1a | −3.1e-3 | −3.1e-3 | −3.0e-3 | −2.9e-3 | −3.1e-3 |
| $T$: 2 + 3 | +1.3e-3 | +6.9e-4 | +5.4e-3 | +1.9e-2 | +2.8e-3 |
| $T$: 5 | −7.6e-2 | −7.5e-2 | −7.5e-2 | −7.5e-2 | −7.5e-2 |
| $G$: 1a | −1.5e-3 | −1.5e-3 | −1.5e-3 | −1.5e-3 | −1.5e-3 |
| $G$: 2 + 3 | +2.2e-5 | +2.2e-4 | +1.3e-4 | −8e-5 | +3.3e-4 |

- **Cuts in source redshift that separate them.** Above 10 MeV ($z > 5.9\times10^{10}$) only 1a, 2 and 3 act, and 1a is the same everywhere. From 1 to 10 MeV almost only 1a does, though a mode already inside keeps the amplitude it got at the transition. Below 1 MeV ($z < 5.9\times10^9$) 4 and 5 act together, and no cut separates
  them: 4 is in the weights and 5 in $T$.
- **The floor:** about 1e-4 in $\ln\lvert T\rvert$, from where $T$ starts. Two stores have different grids, so 04 meets it too. For $k > 1.7\times10^7$ a difference of up to 4e-2 in $\ln\lvert T\rvert$ is not firm either (Q10).
- **Whole phases cannot be compared between the two cosmologies after 10 keV.** 1b moves them by $10^5$ rad and more by $z = 0.1$, at $k = 10^6$.

## Addendum, 2026-12-29: the knot spacing

**Commit:** *"Keep the knot spacing at 0.1, and record why"*. The user asked what the knots are, why only $T$ moves, and whether the wiggles in $c_s^2$ are physical; then decided **D11**, that the spacing stays at 0.1, and asked for this second commit. From [`measure_spacing.py`](../measure_spacing.py),
output [`measure_spacing.txt`](../measure_spacing.txt), over the 21 production $k$ above $10^7$/Mpc. What is written above stands as measured. This replaces what it concludes about the knots: "firm", "not settled" and the last floor handed to 04.

| Question | Answer |
|---|---|
| Is it the $z$ grid? | **No.** The knots are in $\ln$(temperature), in the fit of the pressure. Twice the source grid's nodes, 4021 for 2011, move $\ln\lvert T\rvert$ by at most **2.7e-5**, which is below the effect of $T$'s first node (8e-5) |
| Why $T$ and not $G$? | **It is $c_s^2$.** The 0.05 fit's $c_s^2$ with the 0.1 fit's $H$ and $w$ moves $T$ by **4.0e-2** and $G$ by 1.2e-9. Its $H$ and $w$ with the 0.1 fit's $c_s^2$: 4.5e-4 and 3.7e-5. $H$ holds one derivative of $g_p$, and $c_s^2$ two |
| Does it settle? | **Between 0.1 and 0.14 it does: 5.8e-3** at most, 2.0e-3 rms. 0.2 is too coarse (2.3e-2 from 0.14), and from 0.07 down each step moves $T$ by 2.6e-2 to 3.9e-2 |
| Are the finer wiggles physical? | **Almost certainly not.** The table's corners between 60 and 600 MeV lie within about 1 MeV of 120, 130, 140, 165, 175, 185, 195, 260, 320 and 380 MeV, as the points of an interpolation would. Following them moves $g_\rho$ and $g_s$ by at most 0.5 %, or **0.04 of the quoted error**. Turning points of $c_s^2$: 2 at 0.1, then 12, 18 and 34 at 0.07, 0.05 and 0.035 |
| How much is the step at 0.12 GeV? | Part. With the step smoothed over, 0.05 less 0.1 falls from 3.9e-2 to 2.1e-2. At 0.1, smoothing it moves $T$ by **4.9e-3** |

- **So 0.1 represents this table to about 0.6 % in $T$'s amplitude above $10^7$/Mpc:** 5.8e-3 from the spacing and 4.9e-3 from the step. The 3.9 % holds only if the table's corners are taken as physical.
- **It is not the uncertainty of the physics.** The depth and shape of the real dip in $c_s^2$ are less well known: the table in place of the fits, once these agree (2e), moves $T$ by up to 3.5e-2.
- *Inferred:* the step at 0.12 GeV is where the paper's fits change formula, and probably where the table changes treatment. The paper was not checked. A mode is driven by a wiggle whose period matches that of twice its phase. That is 0.15 in $\ln T$ at $5\times10^7$/Mpc and 0.09 at $8\times10^7$,
  which would explain why finer spacings act at higher $k$. A spline also rings at a step: 0.035 less 0.1 goes +0.014, −0.017 and +0.009 in $c_s^2$ at 115, 120 and 126 MeV.

**For 04,** in place of the last floor above: state 0.6 % for the construction on $\ln\lvert T\rvert$ at $k > 10^7$/Mpc, and keep it apart from the uncertainty of the physics.

**Deviation:** IMPLEMENTATION CHOICE, at the user's word: a second commit for prompt 03, where the rule is one. **Not acted on:** a comment in `tools/build_qcd_consistent_eos.py`, above `DEGREE`, says that $c_s^2$ holds the third derivative of $g_p$. It holds the second; $dc_s^2/dz$ holds the third. No value depends on it.
