# Prompt 16 — the readings, fixed before any $K$ or $K_c$ run

**Written** 2026-12-14, after the references and the control held
([`out/s01_references.txt`](out/s01_references.txt), [`out/s02_control_and_Lx.txt`](out/s02_control_and_Lx.txt))
and before any run of $K$ or $K_c$. Nothing here changes after a $K$ or $K_c$ run; a later thought goes in the log,
[`prompts/handover/logs/16-exact-phase-prototype.md`](../../../prompts/handover/logs/16-exact-phase-prototype.md),
as a dated addendum. The prompt is
[`prompts/handover/16-exact-phase-prototype.md`](../../../prompts/handover/16-exact-phase-prototype.md); its §6
amendment ($K_c$) reached this run before `terms.md` was written, so $K_c$'s two readings are fixed here, with
$K$'s, rather than in an addendum.

These are **readings, not pass marks**. Each is reported as it comes out. None is a threshold on cost.

## 1. What is measured, in brief

- **Variable.** Both $K$ and $K_c$ run in $t = \ln(1+z)$, the variable production integrates in.
- **Unknown.** Both solve Kummer's equation for $\alpha = d\theta/dt$, written as a residual against production's
  own *leading* rate: $y = \ln(\alpha/\alpha_{\rm lead})$ with $\alpha_{\rm lead} = (1+z)\sqrt{A}$, $A$ the leading
  part of $Q_z$ (`Tk_omegaEff_sq_leading`, $c_s^2k^2/H^2$; `Gk_omegaEff_sq_leading`, $k^2/H^2$). With
  $C_{\rm corr}$ production's correction $B + C$ (`*_omegaEff_sq_correction`, never formed by subtraction) and
  $p = d\ln\alpha/dt$, Kummer's equation in $t$ is
  $$p' = -2\alpha_{\rm lead}^2\,{\rm expm1}(2y) + 2(1+z)^2C_{\rm corr} - \tfrac12 + \tfrac12p^2,\qquad y' = p - (\ln\alpha_{\rm lead})'.$$
  Nothing large is differenced, and the right-hand side needs only what $Q_z$ itself needs. The phase is
  production's leading primitive ($kc_s\tau$ or $k\tau$) plus the small residual
  $R = \int\alpha_{\rm lead}\,{\rm expm1}(y)\,dt$.
- **$K$.** The initial-value problem above, from $x_s$ down to $x = 1$, by `scipy.integrate.Radau` (implicit,
  L-stable, order 5) with the analytic Jacobian. *Why an L-stable implicit solver:* linearised about the smooth
  solution, the equation has eigenvalues $\pm2i\alpha$. An explicit solver must resolve them, so its steps grow with
  the cycles crossed. An L-stable one damps the $2\theta$ component instead, which is how the smooth solution would be
  selected without resolving the mode.
  - State $(y, p, R)$; `rtol = tol` and `atol = tol` on every component ($y$ is $\ln$ of a ratio, so `atol` on $y$ is
    a relative tolerance on $\omega$; $R$ is in radians).
  - Started twice at each $x_s$: from $L_z$'s data ($\alpha = (1+z)\sqrt{Q_z}$, $p$ from `*_d_ln_omegaEff_dz`) and
    from $L_x$'s ($\alpha^2 = (1+z)^2(Q_z - \tfrac12\{x,z\})$, $p$ from its derivative).
  - Readings come from a run stopped exactly at every reading point (no dense-output interpolation). Cost comes from
    a separate run with no stops, timed best of three.
- **$K_c$.** The same equation for $y$, solved by Newton iteration on Chebyshev–Lobatto collocation nodes with no
  boundary condition, from $y_0 = \tfrac12\log(Q_z/A)$ (that is, $\alpha_0 = (1+z)\sqrt{Q_z}$), on adaptive intervals
  covering $x_{\rm prod}$ down to $x = 1$.
  - **Degree** 24 (25 nodes).
  - **Initial partition:** one interval per decade of $x$, uniform in $t$.
  - **Splitting rule:** an interval not accepted is bisected, to at most 6 levels (1/64 of a decade). Where even
    that is not accepted, the solve has failed there, and its $x$ is recorded.
  - **Accepted** when Newton's update and the residual (relative to $\alpha_{\rm lead}^2$) are both at most `tol` in max-norm
    within 30 iterations, and the last three Chebyshev coefficients of $\alpha$ are at most `tol` times
    $\max|\alpha|$ on the interval.
  - Where $Q_z \le A/4$ (below $T$'s turning point), $\sqrt{Q_z}$ does not exist or is not a usable guess, and the
    starting guess there is $y_0 = -\ln 2$.
  - **The phase:** $R$ is integrated spectrally on each interval and joined continuously.
  - **The fixed-point variant**, $y_{n+1} = \tfrac12\,{\rm log1p}\big[((1+z)^2C_{\rm corr} - \tfrac14 - \tfrac12S[r_n])/\alpha_{\rm lead}^2\big]$,
    with $r_n = \ln\alpha_{\rm lead} + y_n$ and $S[r] = r'' - \tfrac12r'^2$ spectrally,
    is run on the same final intervals. It is **converged** when its update is at most `tol` within 500 iterations.
    It is **stalled** otherwise, or when its update grows for 10 consecutive iterations, or when the logarithm's
    argument leaves its domain.

A change to any of these settings after a $K$ or $K_c$ run is recorded in the log as a dated addendum, with its
reason. The readings below do not change.

## 2. The solver tolerances, and why

**`tol` = 1e-10 and 1e-11**, a decade apart, for every $K$ and $K_c$ reading.

- **Against §1 item 6's scales.** In units of $N$, the seam's residue $D$ reaches $3.6\times10^{-3}$ and the LG term
  `TLG` lies between $10^{-6}$ and $1.4\times10^{-4}$. A relative error in $\omega$ or `dlnM_dz`, or a phase error in
  radians, maps into an oscillatory integrand at about its own size. So `tol` = 1e-10 is four decades below the
  smallest scale of §1 item 6, and `tol` = 1e-11 five. An arm exact to either tolerance is negligible against every
  term of the seam's budget.
- **Against the rounding floor.** The comparison itself carries about $10^{-14}$:
  - production's $Q_z$ on the stand-ins agrees with the closed form to $1\times10^{-16}$–$7\times10^{-15}$ relative
    (`s01`);
  - the stand-in's $(1+z)^p$ carries about $10^{-16}\ln(1+z) \lesssim 4\times10^{-15}$.
  
  So both tolerances sit three or more decades above the floor, and a reading at either measures the method, not
  rounding.
- **Against the solver.** `scipy`'s Radau accepts `rtol` down to $100\varepsilon \approx 2\times10^{-14}$. Both
  tolerances are well inside its range.

## 3. The reading points and the error measures

These are fixed as in `ep_common.py` at the time of writing.

- **Reading grid.** 41 log-spaced $x$ from $x_s$ down to 1, plus $x = 400, 100, 19, 10, 5, 2$ where they are at or
  below $x_s$.
- **$\omega$ error:** $e_\omega = \omega/\omega_{\rm ref} - 1$.
- **`dlnM_dz` error:** relative for $T$. For $G$ it is scaled by $\epsilon/(2(1+z))$ rather than divided by
  `dlnM_dz`, which is the difference of two parts of that size and vanishes identically at $w = 1/3$.
- **Phase error:** $E(x) = \int_{z(x_s)}^{z(x)}(\omega - \omega_{\rm ref})\,dz$, in radians.
- **The band at a tolerance**, $B = 10\,$`tol`:
  - for $e_\omega$ and the `dlnM_dz` error, pointwise;
  - for the phase, $B\cdot n(x)$, where $n(x)$ is the number of solver steps ($K$) or intervals ($K_c$) between $x_s$
    and $x$. The phase is a running sum, so its local errors add.

  The factor of 10 is the conventional allowance between a solver's local tolerance and its global error.
  Every value is also reported raw, so that a reader may apply another factor.
- **Hand-over points:** the reading points with $19 \le x \le e^6 \approx 403$. That is the window $x \approx e^3$–$e^6$
  of `TkNumericIntegration`'s stop search, with $x = 19$, the hand-over production actually reaches, included.
- **Start data's error:** $\delta_s = |e_\omega(x_s)|$ of the data $K$ is started from ($L_z$'s or $L_x$'s).

## 4. The readings

1. **"$K$ is exact to tolerance at the hand-over."** Per cell (sector × $w$ × start × $x_s$), it holds when, **at both
   tolerances**, every hand-over point has $|e_\omega| \le B$, $|$`dlnM_dz` error$| \le B$ and $|E| \le B\,n(x)$.
   - It is reported per cell and summarised per sector.
   - Where it fails, the largest of the three ratios (error/band) is reported.
   - Separately, and as a statement only: whether all three errors at the hand-over points are below $10^{-7}$, a
     decade below `TLG`'s smallest value.
2. **"$K$ is selected."** Per family (sector × $w$ × start × tolerance), it holds when both of the following do.
   - **(a) The admixture** $a \le \max(\delta_s, B)$ at every $x_s$. The admixture $a = \sqrt{a_c^2 + a_s^2}$ is
     fitted by least squares on every genuine solver point (accepted steps and reading points) with
     $e^3 \le x \le x_s$:
     $$e_\omega(x) = \sum_{j=0}^{4}c_jx^{-2j} + a_c\cos2\vartheta(x) + a_s\sin2\vartheta(x),$$
     with $\vartheta$ the reference phase. With fewer than 12 such points it is reported as not measured. The
     $\max(\cdot, B)$ is there because an admixture below the tolerance cannot be told from the solver's own error.
   - **(b) The steps per cycle crossed fall strictly** as $x_s$ runs $10^2, 10^3, 10^4, 10^6, x_{\rm prod}$. Steps per
     cycle = accepted steps of the cost run from $x_s$ to $x = 1$, divided by
     $(\vartheta(x_s) - \vartheta(1))/2\pi$.
3. **"$K$ has a floor in the hand-over window."** $K$'s floor $x_f$ is defined per cell from the reading points,
   descending from $x_s$.
   - $j_0$ is the first point at which $\max(|e_\omega|, |$`dlnM_dz` error$|) \le B$.
   - $x_f$ is the largest point below $j_0$ at which that maximum exceeds $B$, or at which the solve failed.
   - If there is none, there is no floor above $x = 1$.
   - If $j_0$ does not exist, $x_f = x_s$, "never within tolerance".

   The reading holds for a cell when $e^3 \le x_f \le e^6$ at either tolerance. Both tolerances are reported.
4. **"$L_x$ is $O(x^{-4})$."** Per sector and $w$, it holds when both of the following do.
   - The fitted $x^{-2}$ coefficient of $L_x$'s $e_\omega$ on §0's window (41 points, $x = 10$–$1000$; fit
     $c_2x^{-2} + c_4x^{-4} + c_6x^{-6}$) satisfies $|c_2| \le 10^{-5}\,c_2^{\rm pred}$, where
     $c_2^{\rm pred} = (1-m^2)/(8m^2)$. That is $L_z$'s coefficient, reduced below the control's four-figure
     resolution. At $w = 1/3$, where $c_2^{\rm pred} = 0$, the condition is $|c_2| \le 10^{-6}$.
   - The log-log slope of $|e_\omega|$ between $x = 30$ and $x = 300$ is within $-4 \pm 0.1$.

   At $w = 1/3$ for $G$ the error is at rounding ($L_x = L_z$ = exact), and the reading is reported as "exact, no
   power law".

   **Disclosure:** $L_x$'s numbers (`s02`) were computed with the control, in one script, before this file was
   written. The definition above is the one the prompt's wording implies, but it was not written blind. The log
   classifies this.
5. **"$K_c$ is exact to tolerance at the hand-over."** As reading 1, with $K_c$'s phase measured from
   $x_{\rm prod}$ and $n(x)$ counted in intervals.
6. **"$K_c$'s conditioning floor lies below the hand-over window."** Per cell (sector × $w$ × tolerance):
   - $x_{\rm cond}$ is the largest $x$ (an interval's upper-$x$ end) at which either the solve fails (not accepted at
     the deepest bisection), or the condition number of the collocation Jacobian passes $10^{12}$.
   - The Jacobian is row-scaled by $1/\alpha_{\rm lead}^2$, the system as solved.
   - The reading holds when $x_{\rm cond} < e^3$, or when there is no such $x$ down to $x = 1$.
   - Reported beside it, per interval: the condition number and $2\omega L$. Here $\omega = \min\alpha$ on the
     interval (in $t$) and $L$ is its length in $t$.

## 5. What is reported for cost

No threshold. $K$'s and $K_c$'s wall time and right-hand-side (or $Q$) evaluations are reported as ratios to
production's residual table, `build_phase_residual`, measured in `s02`. Both are taken on the same stand-in, at
production's lattice density, best of three. The span is from $x_s$ down to the bottom of production's own node range
(`residual_node_range`, $x \approx 1$–$2.6$). Beside them sits $L_x$'s residual table on the same nodes.

- **$K$'s cost over the same span** is taken from its cost run, which stops at that bottom and then continues to
  $x = 1$. The steps per cycle of reading 2 (b) use the whole run, from $x_s$ to $x = 1$.
- **$K_c$** covers $x_{\rm prod}$ to 1 in one solve. Its cost is set beside the residual table for
  $x_s = x_{\rm prod}$.
