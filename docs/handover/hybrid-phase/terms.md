# Prompt 18 — the readings, fixed before any Part 1 or Part 2 run

**Written** 2026-12-14, after the gate, the copies (byte-identical to prompts 16's and 17's scripts) and both
controls held ([`out/c00_controls.txt`](out/c00_controls.txt): C1 8 of 8 lines and C2 6 of 6 lines identical to
the committed records), and **before any Part 1 or Part 2 run**. Nothing here changes after such a run; a later
thought goes in the log,
[`prompts/handover/logs/18-hybrid-phase-from-a-deep-start.md`](../../../prompts/handover/logs/18-hybrid-phase-from-a-deep-start.md),
as a dated addendum. The prompt is
[`prompts/handover/18-hybrid-phase-from-a-deep-start.md`](../../../prompts/handover/18-hybrid-phase-from-a-deep-start.md).

These are **readings, not pass marks**. Each is reported as it comes out. None is a threshold on cost.

**Disclosure.** Before this file was written, one scratch probe (not a record) read QCD's background on both sides
of its three break points, $10^{-12}$ in $u$ from each: $H$, $\epsilon$, `wPerturbations` and its derivative,
$\alpha_{\rm lead}$ and production's correction $C$. It ran no $K_c$ solve, no $K$ run and took no reading defined
below. It found $\alpha_{\rm lead}$ jumping by $-1.97\times10^{-3}$ at $z = 4.25\times10^7$ (both sectors, from a
jump of $+1.97\times10^{-3}$ in $H$), by $-2\times10^{-12}$ at $1.19\times10^{10}$, and by $-5.3\times10^{-4}$ ($T$)
and $-1.4\times10^{-4}$ ($G$) at $8.64\times10^{11}$, where $\epsilon$ jumps by $-9.4\times10^{-3}$. It is the
reason for the variant "c" of §1.4.

## 1. What is solved

### 1.1 The hybrid

- **Below the junction $t_j = \ln(1+z_j)$: $K_c$**, prompt 17's solver, copied unchanged
  ([`scripts/from_17/kc_solver.py`](scripts/from_17/kc_solver.py)): Chebyshev–Lobatto collocation of Kummer's
  equation for $y = \ln(\alpha/\alpha_{\rm lead})$ in $t$, no boundary condition, Newton to at most 30 steps.
  An interval is accepted when Newton's update and the residual are at most `tol` and the last three Chebyshev
  coefficients of $\alpha$ are at most `tol`$\cdot\max|\alpha|$. The domain is partitioned as prompt 17's Part 2
  (Part 1: as prompt 16's), and an interval not accepted is bisected to at most 6 levels.
  - It is driven by the copy's own `solve_segments`. The only addition ([`scripts/hybrid.py`](scripts/hybrid.py)'s
    `LoggingInterval`) records each attempt — depth, leading span $2\int\alpha_{\rm lead}\,dt$, acceptance,
    condition number — for the stricter test. It changes no arithmetic.
- **Above the junction: $K$**, prompt 16's arm ([`scripts/from_16/s03_K.py`](scripts/from_16/s03_K.py)'s
  `KummerK`, its right-hand side and analytic Jacobian unchanged): state $(y, p, R)$, $p = d\ln\alpha/dt$,
  $R = \int\alpha_{\rm lead}\,{\rm expm1}(y)\,dt$, by SciPy's `Radau` with `rtol` = `atol` = the $K$ tolerance,
  upward in $t$ from $t_j$ to $t(z_{e2})$.
  - **Its start** is $K_c$'s $(y, p, R)$ at $t_j$, read from the accepted interval whose upper end is $t_j$
    (checked: the interval `Solution.state` returns ends exactly at $t_j$). $p$ is $K_c$'s spectral derivative.
    $R$ is continuous at $t_j$ by construction.
  - It is driven as `s03_K.integrate` drives it: a fresh stepper to each requested $t$, so every state read is the
    solver's own step end, never an interpolant.
  - **A run is stopped at 200,000 accepted steps** and recorded as capped.
- **$K$ at a break point $u_b$:** it stops at $u_b - 10^{-12}$ and restarts at $u_b + 10^{-12}$ with **the same
  state** $(y, p, R)$, as the prompt states. At every break point crossed, the jump this leaves in $\alpha$ (equal to
  $\alpha_{\rm lead}$'s), and $\alpha_{\rm lead}$'s jump, are recorded.

### 1.2 The junction and the per-$k$ rule (Part 2)

- **Nominal junction** $z_{en}$, $n = 4, 5, 6$, from production's `_solve_horizon_exit` ($k/(aH) = e^n$).
- **The rule.** Let $u_b$ be the first break point (`_cosmology_break_points`, kind `all`) below $z_{en}$ and above
  $z = 0.1$. Its span is $2[x(u_b + 10^{-12}) - x(z_{en})]$, with $x$ the sector's ($k\,c_s\tau$ or $k\tau$, from
  the model's tables): prompt 17's measure of the top segment. If the span is under $\Lambda_j = 150$ rad, the
  junction moves to $t_j = u_b - 10^{-12}$ exactly; $K_c$'s domain then starts below the break point and $K$ crosses
  it. The $k$ that $\Lambda = 100$ would move are reported beside it. 150 is prompt 17's stricter setting
  ([`../COLLOCATION-DOMAIN.md`](../COLLOCATION-DOMAIN.md) §10), chosen so that no $K_c$ top segment shorter than
  prompt 17's worst accepted case is used.
- Where no break point is moved past, $K_c$'s segments are prompt 17's `segments_for` from $z_{en}$ (checked equal
  to this prompt's own builder).

### 1.3 The settings

- **The eight:** $K_c$ degree $\in\{24, 32\}$ × $K_c$ `tol` $\in\{10^{-10}, 10^{-11}\}$ × $K$ `tol`
  $\in\{10^{-10}, 10^{-11}\}$. The reference setting is (24, $10^{-11}$, $10^{-11}$).
- **The stricter test** is recorded beside each $K_c$ solve and changes nothing: every accepted interval has a
  condition number $\le 10^4$, and no attempt at depth $\ge 1$ (a halving) spans under 30 rad
  ($2\int\alpha_{\rm lead}\,dt$, measured on the attempt whether Newton converged or not).

### 1.4 The variants, and why

- **"q": $K$ in $(y, q, R)$ with $q = p/(2\alpha_{\rm lead})$**, the same equations rewritten, `rtol` = `atol` =
  the $K$ tolerance. Radau's absolute tolerance on $q$ is a tolerance on $p$ scaled by $1/(2\alpha_{\rm lead})$.
  Prompt 16 (observation 2) proposed that $K$'s step count explodes at $10^{-11}$ because the $2\theta$ admixture
  appears in $p$ with size $2\alpha a$, held to an absolute tolerance; this variant tests that. At
  (24, $10^{-11}$, both $K$ tolerances): Part 1 every cell, Part 2 at $n = 5$. Its break-point restart is the
  prompt's (same $y$, $p$, $R$).
- **"c": the break-point restart carrying the solution continuously.** The numerical integrations carry $T$ (or $G$)
  and its derivative unchanged across a break point. For the equation $v_{tt} + a_t v_t + b_t v = 0$ this keeps the
  modulus $M^2 = u_1^2 + u_2^2$ and the Wronskian continuous, hence $\alpha = W/M^2$ continuous, while
  $p = d\ln\alpha/dt = -a_t - (M^2)'/M^2$ jumps by $-\Delta a_t$. So the restart is
  $y_{\rm hi} = y_{\rm lo} + \ln(\alpha_{\rm lead,lo}/\alpha_{\rm lead,hi})$, $p_{\rm hi} = p_{\rm lo} - \Delta a_t$,
  $R$ unchanged, with $a_t = \epsilon - 3(1 + w_P) - 1$ ($T$) and $\epsilon - 1$ ($G$), read from the numerical
  right-hand sides ($a_t = (1+z)a_z - 1$). At (24, $10^{-11}$, both $K$ tolerances), Part 2, every $n$, wherever $K$
  crosses a break point. It is a measurement beside the prompt's rule, not a replacement for it.

## 2. Tolerances, band, phase target, and the numerical bar

- **Tolerances and phase target: prompt 17's** ([`../collocation-domain/terms.md`](../collocation-domain/terms.md)
  §2), for the same reasons: $10^{-10}$ and $10^{-11}$; **phase target $10^{-9}$ rad**.
- **Band** $B = 10\times\max(K_c\ {\rm tol}, K\ {\rm tol})$ for a setting, pointwise, for relative errors in
  $\alpha$ and in `dlnM_dz` (relative for $T$; for $G$ scaled by $\epsilon/(2(1+z))$, as prompts 16 and 17).
- **The numerical solution's own error.** The numerical $T$ is production's `numeric_with_phase_cut` (undecorated,
  no Ray), in "stop" mode, set up as `TkNumericIntegration` sets it up and sampled on `main.py`'s sample set, at
  production's tolerances (`atol` $10^{-13}$, `rtol` $3\times10^{-11}$), and re-run at $(10^{-15}, 3\times10^{-13})$
  ("tight") and $(10^{-16}, 3\times10^{-14})$ ("tightest"). Its own error at a sample is
  $|T_{\rm prod} - T_{\rm tight}|/{\rm envelope}$; at the tight level, $|T_{\rm tight} - T_{\rm tightest}|/{\rm env}$.
  The envelope is the representation's amplitude at the sample.
- **The bar:** a representation reproduces the numerical $T$ when, over every sample from the numerical stop down to
  $z_{e6}$, $\max|T_{\rm rep} - T_{\rm num}|/{\rm env} \le 10\times$ the numerical solution's own error (the
  maximum over the same samples). Both levels are reported; the reading is taken at production's tolerances.
- **$G$.** A numerical $G$ can be run without Ray, by the same route with `GkNumericIntegration`'s right-hand side,
  initial data (0, 1) at the source, break-point kind and `config/defaults.py`'s tolerances (`atol` $10^{-10}$,
  `rtol` $10^{-8}$), tightened to $(10^{-12}, 10^{-10})$ and $(10^{-14}, 10^{-12})$. One source per $k$: the
  largest source-grid node at or below horizon exit; responses on the grid from it down to $0.85\,z_{e6}$; its stop
  window $[\min(z_{e3}, z_{\rm source}), z_{e6}]$. It is used with the same bar, its own error stated.

## 3. Reading points and measures

### 3.1 Part 1 (constant-$w$ stand-ins)

- **Models, references, $x_{\rm prod}$:** prompt 16's (`ConstWModel`, $w$ = 1/3, 2/9, 1/5, 1/9, both sectors, the
  40-digit Bessel-modulus reference, $x_{\rm prod}$ from `s01_references.json`). $x(e^n)$ is prompt 17's:
  $x_G = 2e^n/(1+3w)$, $x_T = \sqrt w\,x_G$.
- **Cells:** $x_j \in \{x(e^4), x(e^5), x(e^6), 10^3\}$. $K_c$ from $x_j$ to $x_{\rm prod}$: one segment,
  $\lceil\log_{10}(x_{\rm prod}/x_j)\rceil$ intervals uniform in $t$, bisected. $K$ from $x_j$ up to $x = 2$.
- **Points:** $x(e^2)$; nine points $x(e^3) + 2\pi i/8$, $i = 0..8$ (one cycle, "the hand-over"); $x_j$; $x = 2$.
- **Errors:** $e_\alpha = \alpha/\alpha_{\rm ref} - 1$ and the `dlnM_dz` error, as prompt 16.
- **Phase:** $E_{a\to b} = [R(b) - R(a)] - [\rho_{\rm ref}(a) - \rho_{\rm ref}(b)]$, anchored at $x(e^3)$ read at
  $x_j$ and $x_{\rm prod}$, and anchored at $x_j$ read at $x(e^3)$.
- **Junction error** $\delta_j = |e_\alpha(x_j)|$ ($K_c$'s, against the reference).
- **Admixture:** the amplitude of $\cos2\vartheta$, $\sin2\vartheta$ in $K$'s $e_\alpha$, fitted as
  `s03_K.admixture` fits it (columns $x^{-2j}$, $j = 0..4$, and $\cos2\vartheta$, $\sin2\vartheta$, $\vartheta$ the
  reference's), on $K$'s accepted step ends with $x(e^2) \le x \le x_j$, at most 600 by stride. Beside it the
  self-fit of §3.2, to show what that fit gives where the truth is known.
- **$K$'s cost:** accepted steps, cycles $x_j \to 2$ (from the reference's $\vartheta$), steps per cycle, $Q$
  evaluations (every evaluation of the coefficients, from the right-hand side and the Jacobian), wall time best of
  three, from a run with no reading stops. The hybrid's wall time and $Q$ evaluations ($K_c$ + $K$) against $K_c$
  alone from $x(e^3)$ (prompt 17's Part 1 domain: top interval $\Delta x = 50$, then decades) and against prompt 16's
  residual-table timing (`s02_control_and_Lx.json`).

### 3.2 Part 2 (production's backgrounds)

- **Models:** prompt 17's `model_bundle` (LambdaCDM 1778 nodes, QCD 2034 nodes), all 50 $k$, both sectors,
  $n = 4, 5, 6$.
- **Points:** $T$'s stop (prompt 17's numeric stop) or $G$'s estimated stop ($x_G(e^3) + 2\pi$); the numerical
  stops; the junction; $z_{e3}$, $z_{e2}$; each break point between $z = 0.1$ and $z_{e2}$, on its lower side;
  $z_{\rm eq}$; $z = 0.1$.
- **Junction error** $\delta_j$: the spread $(\max - \min)/\min$ of $K_c$'s $\alpha$ at $t_j$ over its four solves.
- **Self-convergence** over the eight settings: for $\alpha$ (relative) and `dlnM_dz` at the stop, and $R$ anchored
  at the stop, $R(z_{\rm stop}) - R(z)$, at each break point, $z_{\rm eq}$ and $z = 0.1$: the largest difference of
  any setting from the reference setting. Also across $n$ at the reference setting.
- **Admixture above the junction:** the self-fit — least squares of $K$'s $y$ on its accepted step ends against a
  Chebyshev polynomial of degree 20 in $t$ plus $\cos2\theta$, $\sin2\theta$, with
  $\theta = k\,\Delta x_s + \Delta R$ from the window's first point. Its amplitude, rms residual, points and cycles
  are reported per window: junction to the first break point crossed (or $z_{e2}$), and each break point crossed to
  the next. A window with fewer than 33 points gives none. Above each break point it is set beside prompt 17's $K_c$
  $\alpha$ jump there (the clean $K_c$ below, re-solved).
- **Independent checks.**
  - **The clean $K_c$:** prompt 17's $K_c$ from $z_{e3}$, re-solved here with the copied solver at its four
    settings. Hybrid (reference setting) against clean $K_c$ (24, $10^{-11}$): $\alpha$ at the stop, and $R$
    anchored at the stop at each break point, $z_{\rm eq}$ and $z = 0.1$. LambdaCDM at every $k$; QCD on the cells
    where the clean $K_c$ was solved at all four settings with every accepted condition number $\le 10^4$ (the
    count is reported).
  - **LambdaCDM against $L_x$**, as prompt 17 §3.2, on the hybrid's $K_c$ at the reference setting.
  - **The numerical $T$ (and $G$)**, §2: $T_h = B\,M\sin(\theta + \delta)$ in production's form,
    $B\sqrt{H_s/H}\,\omega^{-1/2}e^{F.{\rm delta}}\sin(\theta+\delta)$ ($G$: no $e^F$), with
    $\theta = -[k\,x_s.{\rm delta}(z_s, z) + R.{\rm delta}(z_s, z)]$, $R.{\rm delta}(z_s, z) = R(t_s) - R(t)$, matched
    at the numerical stop by production's formula (prompt 17's `match`) with the hybrid's $\omega$ and
    $d\ln\omega/dz$ there. The same for production's present representation ($L_z$'s $\omega$ and
    `cached_phase_residual`'s $\rho$) at the same samples.
- **Repair size**, as prompt 17 §3.2 (stop, break points, $z_{\rm eq}$, $z = 0.1$), at (24, tol, tol) for both tol.
- **$K$:** status, steps, steps per segment, cycles (junction to $z_{e2}$), steps per cycle, $Q$ evaluations,
  wall time (best of three at degree 24, one at 32, from a run with no reading stops), break points crossed and the
  state carried across each.
- **Cost:** $K_c$ and $K$ apart; against the clean $K_c$ from $z_{e3}$ and `cached_phase_residual`
  (best of three, cache cleared), as ratios.

## 4. The readings

1. **"The hybrid is within tolerance at production's hand-over."** Part 1, $x_j = x(e^5)$, every $w$, both sectors,
   degree 24, each of the four ($K_c$ tol, $K$ tol). Holds when $|e_\alpha| \le B$ and $|$`dlnM_dz` error$| \le B$ at
   all nine points $x(e^3) + 2\pi i/8$. The other $x_j$ and degree 32 are reported beside it.
2. **"$K$ carries no more than the junction's error."** Holds where $K$'s admixture $\le \max(\delta_j, B)$: Part 1 at
   $x_j = x(e^5)$ (every $w$, sector, degree-24 setting); Part 2 at $n = 5$ in the junction window (every model, $k$,
   sector, setting). Counts and the worst ratio are reported.
3. **"The hybrid solves every $k$."** Part 2, $n = 5$, both models, both sectors, every $k$: no $K_c$ interval not
   accepted and no $K$ run failed or capped, at all eight settings. Reported per $n$.
4. **"The phase does not accumulate."** Part 2, $n = 5$, both models, both sectors, every $k$: the self-convergence
   of $R(z_{\rm stop}) - R(0.1)$ over the eight settings $\le 10^{-9}$ rad. A cell not solved at every setting is
   counted apart.
5. **"The hybrid agrees with the clean $K_c$."** Part 2, $n = 5$, on the cells of §3.2: every $R$ difference
   $\le 10^{-9}$ rad, and $\alpha$ at the stop within $B = 10^{-10}$.
6. **"The hybrid reproduces the numerical $T$."** Part 2, $n = 5$, both models, every $k$, reference setting: the bar
   of §2 at production's tolerances. Production's present representation is reported beside it at the same samples,
   and the variant "c" where it was run. $G$ is reported as a statement.
7. **"$K$'s cost is bounded."** Every cell: no $K$ run capped, and steps at $K$ tol $10^{-11}$ at most 100 times
   those at $10^{-10}$ (same $K_c$ setting, same variant). The count of exceptions is reported.
8. **"The repair is material."** As prompt 17 §4 reading 5, at $n = 5$: the size is the largest of
   $|R.{\rm delta} - \rho.{\rm delta}|$, $|M_h/M_{\rm prod} - 1|$ (matched) and the `dlnM_dz` difference over the
   points; **material** $\ge 10^{-6}$, **negligible** $\le 10^{-8}$, **below `TLG`'s scale** between. Beside
   prompt 17's.

## 5. Cost

No threshold. Ratios only.
