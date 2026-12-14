# handover prompt 16 — issues found and not acted on

Each item gives its measurement and the output that holds it, under [`out/`](out/). This prompt fixes nothing.
Opening, narrowing or assigning issues on the board is the orchestrator's job, in the records commit.

## 1. `[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]` narrows: the control confirms it, and $L_x$ removes it

The control reproduces the issue's coefficient on the constant-$w$ stand-ins, with production's own
`TkSourceFunctions.omega` and `.dlnM_dz`. It does so at every $w$, to within $3\times10^{-6}$ relative of
$(1-m^2)/(8m^2)$. Source: [`out/s02_control_and_Lx.txt`](out/s02_control_and_Lx.txt).

| $w$ | $(1-m^2)/(8m^2)$ | $L_z$ $\omega$ $c_2$, fitted | §0's | $L_z$ `dlnM_dz` $c_2$ | §0's |
|---|---|---|---|---|---|
| 2/9 | 0.055 | 0.05500007 | 0.0550013 | −0.02500011 | −0.0250021 |
| 1/5 | 0.0703125 | 0.07031259 | 0.0703142 | −0.03125015 | −0.0312528 |
| 1/9 | 0.15625 | 0.15625013 | — | −0.06250027 | — |
| 1/3 | 0 | −7.6e-09 ($c_4$ −1.49996) | $c_4$ −1.4999 | $c_4$ +1.49981 | $c_4$ +1.4995 |

The second-order frequency $L_x$, $\omega_z^2 = Q_z - \tfrac12\{x,z\}$, removes the $x^{-2}$ term to the fit's
resolution in both sectors and at every $w$:
- $|c_2| \le 1.1\times10^{-7}$ against $c_2 \ge 0.055$;
- the log-log slope over 30–300 is between −3.997 and −4.004.

The $x^{-4}$ residue that remains at $x = 19$ is $1.2$–$2.2\times10^{-5}$ in $T$'s $\omega$, against $L_z$'s
$1.4$–$4.2\times10^{-4}$ away from $w = 1/3$.

**On production's LambdaCDM the term is second order in the hand-over window.** Source:
[`out/s05_lcdm.txt`](out/s05_lcdm.txt) and [`out/s07_lcdm_schwarzian.txt`](out/s07_lcdm_schwarzian.txt).
- **Why.** With radiation and matter, $(1+z)^2\{x,z\} = \Omega_m^2/(2\Omega_r^2(1+z)^2)$: the first order in
  $\Omega_m/(\Omega_r(1+z))$ cancels, because $\{1/s, s\} = 0$.
- **The numbers.** At $k = 10^5$/Mpc ($T$), $1 - 3w$ = 5.1e-05 at $x = 400$, but $(1+z)^2\{x,z\}$ = 1.3e-09.
- **So in the window,** $L_z$ and $L_x$ agree to rounding, and production's error there is the radiation
  $-1.5/x^4$ of `[00-tk-lg-truncation-floor]`.
- **Where it acts instead.** Near $x_{\rm prod}$, towards equality: $L_z$'s phase accumulated from $x_{\rm prod}$
  departs by $8.7\times10^{-8}$ rad ($T$, $k = 10^5$) and $4.7\times10^{-9}$ rad ($T$, $k = 3\times10^8$).
- **QCD was not run.** Across its transition $w$ departs from 1/3 at first order, and this cancellation is not
  established there.

**Proposed narrowing, for the board:** "Confirmed by `handover` 16's control on constant-$w$ stand-ins
(production's consumer, $c_2$ to $3\times10^{-6}$ relative of $(1-m^2)/(8m^2)$ at $w$ = 2/9, 1/5, 1/9). The
same coefficient holds in $G$ (item 2). $L_x$ removes it ($|c_2| \le 1.1\times10^{-7}$; slope −4.00). On
production's LambdaCDM it is second order in the hand-over window and acts near $x_{\rm prod}$ ($\le 9\times10^{-8}$
rad of phase). QCD not measured. Repair not chosen: 16 reports $L_x$, $K$ and $K_c$ side by side and recommends
nothing."

## 2. $G$ carries the same $x^{-2}$ error (proposed new issue)

Production's Green's-function Liouville–Green frequency, $\sqrt{Q_z}$ from `Gk_omegaEff_sq`, is off by
$(1-m^2)/(8m^2x^2)$, with $x = k\tau$, exactly as $T$'s is. This is the coefficient the issue states for $T$, and it
does not depend on the Bessel index. Source: [`out/s02_control_and_Lx.txt`](out/s02_control_and_Lx.txt).

| $w$ | predicted | $G$ $\omega$ $c_2$, fitted | $G$ `dlnM_dz` $c_2$ (scaled by $\epsilon/2(1+z)$) | $\omega$ error at $x = 19$ | phase error at $x = 19$ from $10^3$ |
|---|---|---|---|---|---|
| 2/9 | 0.055 | 0.05499996 | −0.0499999 | +1.51e-04 | +2.83e-03 rad |
| 1/5 | 0.0703125 | 0.07031245 | −0.0624998 | +1.93e-04 | +3.62e-03 rad |
| 1/9 | 0.15625 | 0.15624992 | −0.1249998 | +4.29e-04 | +8.04e-03 rad |
| 1/3 | 0 | exact (rounding) | exact | 5e-17 | 3e-15 rad |

- **Where it enters.** $G$ has no closed-form `dlnM_dz` consumer. `GkSourcePolicyData` splines the amplitude
  `sin_coeff*sqrt(H_ratio/sqrt(omega_WKB_sq))`, so the amplitude carries the $\omega$ error to a quarter power.
  The phase carries it as the integral in the last column.
- **Impact.** It is zero in radiation ($w = 1/3$, where $G$'s Liouville–Green form is exact). It is $O(x^{-2})$ wherever
  $w \ne 1/3$: towards equality on LambdaCDM, and across the QCD transition. [`out/s05_lcdm.txt`](out/s05_lcdm.txt)
  gives production's LambdaCDM figures, as $L_z$ against $K$.
- **Next step, not taken:** whatever repair is chosen for `[14-…]` applies to $G$ unchanged. $L_x$, $K$ and $K_c$ are
  all measured here for $G$.

## 3. $K$, the exact phase as an initial-value problem, keeps its start error as a $2\theta$ admixture (observation)

- **The measurement.** In every cell where the start data's error $\delta_s$ exceeds the band, the fitted admixture is
  $\delta_s$ to $2\times10^{-4}$ relative. The L-stable solver (Radau) does not remove it.
- **The consequence.** $K$ is exact at the hand-over only when started where $\delta_s$ is already below tolerance:
  - from $L_z$'s data, $x_s \ge 10^6$;
  - from $L_x$'s, $x_s \ge 10^3$, with two marginal cells at `tol` = 1e-11.

  Source: [`out/s06_readings.txt`](out/s06_readings.txt), readings 1 and 2.
- **Not an issue against production.** It bears on how an exact phase would be started.

## 4. $K$'s step count explodes at the tighter tolerance in some cells (observation)

- **Where.** At `tol` = 1e-11, $K$ from $L_z$'s data at $x_s = 10^6$ ($w \ne 1/3$) takes 0.52–1.66 M steps, against
  364–527 at 1e-10. At $w = 1/9$ it takes about 65k steps even at 1e-10.
- **On production's LambdaCDM** ($T$, $k = 10^5$/Mpc, from $x_{\rm prod}$): 628,035 steps at 1e-11 against 464.
- **A mechanism is proposed in the log (observation 2) and not established.** An admixture in $y$ is amplified by
  $2\alpha$ in the state $p$, which carries an absolute tolerance.
- **Not tested.**

## 5. $K_c$ cannot solve $T$ below $x \approx 9.4$ with no boundary condition (observation)

- **The measurement.** The collocation Jacobian's condition number rises as $2\omega L$ falls: 670 at 42,
  $6\times10^8$ at 4, and $10^{13}$–$10^{16}$ below 1. So bisection worsens it.
- **The consequence.** $T$'s last interval ($9.415 \to 1$, which contains the turning point at $x \approx 1.6$–1.8)
  is not accepted at any depth. $G$ solves down to $x = 1$.
- **Against the window.** Both are below the hand-over window. [`out/s04_Kc.txt`](out/s04_Kc.txt).

## 6. Nothing else
