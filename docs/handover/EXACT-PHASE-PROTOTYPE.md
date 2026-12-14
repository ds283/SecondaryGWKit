# The exact non-oscillatory phase: a prototype measured against the Liouville–Green fixes

**Campaign:** `handover`, prompt 16
([`prompts/handover/16-exact-phase-prototype.md`](../../prompts/handover/16-exact-phase-prototype.md), with its §6
amendment, the arm $K_c$). **Date:** 2026-12-14. **Code:** the dispatch SHA `fdf0cb70`; no production or test file
changed. **Log:** [`prompts/handover/logs/16-exact-phase-prototype.md`](../../prompts/handover/logs/16-exact-phase-prototype.md).
**Records:** [`exact-phase/`](exact-phase/), with [`scripts/`](exact-phase/scripts/), [`out/`](exact-phase/out/)
(every output names its script's SHA-256 and that of `ep_common.py`), [`terms.md`](exact-phase/terms.md) (the
readings, fixed before any $K$ or $K_c$ run) and [`issues.md`](exact-phase/issues.md).

This document reports measurements. **It recommends nothing**, about $K$ against $K_c$, or about either against
$L_x$.

## 0. What was measured, for a reader who has not seen the prompt

Production's Liouville–Green (LG) consumers use $\omega = \sqrt{Q_z}$, where $Q_z$ is the normal-form coefficient in
$z$ (`Tk_omegaEff_sq`, `Gk_omegaEff_sq`). The exact phase rate obeys Kummer's equation,
$\omega^2 = Q - \tfrac12\{\theta, s\}$. Against it, $\sqrt{Q_z}$ is off by $(1-m^2)/(8m^2x^2)$ away from radiation,
with $m = (1+3w)/2$ (`[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]`). Four arms are compared
with an exact reference:

- **$L_z$**, the control: production's $\omega$ and `dlnM_dz`, as the consumers form them.
- **$L_x$**: $\omega_z^2 = Q_z - \tfrac12\{x, z\}$, the LG frequency in $x$, carried to $z$.
- **$K$**: Kummer's equation integrated as an initial-value problem from $x_s$ down to $x = 1$.
  - It is started from $L_z$'s data and from $L_x$'s.
  - The starts are $x_s \in \{10^2, 10^3, 10^4, 10^6, x_{\rm prod}\}$.
  - It is run at two tolerances, $10^{-10}$ and $10^{-11}$.
- **$K_c$**: Kummer's equation solved by Newton iteration on Chebyshev collocation with **no boundary condition**.
  It is one solve from $x_{\rm prod}$ to $x = 1$, at the same two tolerances.

**The backgrounds.** They are constant-$w$ stand-ins at $w$ = 1/3, 2/9, 1/5, 1/9, in both sectors: $T$, with
$x = k\tau_s$, and $G$, with $x = k\tau$.
- No constant-$w$ cosmology exists under `CosmologyModels/`, so each stand-in carries production's `ModelFunctions`
  names in closed form.
- Each is given production's `CumulativeTable`s through `_attach_tables_from_integrands`.

**The reference.** The Bessel modulus phase, $\alpha_x = 2/(\pi x(J_\nu^2 + Y_\nu^2))$, evaluated with `mpmath` at
40 digits.
- **$T$:** $\nu = 3/2 + b$, with $T \propto x^{-\nu}J_\nu$.
- **$G$:** $\nu = 1/2 + b$, with $G \propto \sqrt{x}\,J_\nu$.
- Here $b = (1-3w)/(1+3w)$.

**The variable.** $K$ and $K_c$ both work in $t = \ln(1+z)$, production's variable. The unknown is
$y = \ln(\alpha/\alpha_{\rm lead})$, with $\alpha = d\theta/dt$ and $\alpha_{\rm lead} = (1+z)\sqrt{A}$, where $A$
is production's leading term. The phase is production's leading primitive plus a small residual $R$
([`terms.md`](exact-phase/terms.md) §1).

**The error measures.**
- **The $\omega$ error** $e_\omega$ is relative.
- **The `dlnM_dz` error** is relative for $T$. For $G$ it is scaled by $\epsilon/(2(1+z))$, because $G$'s `dlnM_dz`
  vanishes identically at $w = 1/3$.
- **The phase error** $E$ is $\int(\omega - \omega_{\rm ref})\,dz$ from the start, in radians.

**The time budget.** The runs of record took 37.4 min of wall time in all (about 45 min with trials and re-runs), against a budget of about 3 h.

| step | wall |
|---|---|
| references (`s01`) | 10.0 s |
| control and $L_x$ (`s02`) | 52.2 s |
| $K$ (`s03`) | 2091.1 s |
| $K_c$ (`s04`) | 8.9 s |
| LambdaCDM (`s05`) | 81.8 s |

## 1. The references and the control

**The references hold.** [`out/s01_references.txt`](exact-phase/out/s01_references.txt):
- $\nu$ derived from the code's own $Q_z$ is $3/2 + b$ ($T$) and $1/2 + b$ ($G$), exactly in rationals at every $w$.
  This agrees with `domenech.py` (order $b + 1/2$ for $G$) and `analytic_Gk.py`/`analytic_Tk.py`.
- The exact solutions satisfy the code's ODE to $\le 6.9\times10^{-61}$, and Kummer's equation to
  $\le 3.1\times10^{-61}$, at 60 digits.
- The stand-in functions agree with the closed forms to $\le 7\times10^{-15}$.

**The control holds.** $L_z$ reproduces §0's $T$ coefficients to four significant figures. It also gives the same
$x^{-2}$ coefficient for $G$. [`out/s02_control_and_Lx.txt`](exact-phase/out/s02_control_and_Lx.txt).

| $w$ | $(1-m^2)/(8m^2)$ | $T$: $L_z$ $\omega$ $c_2$ (§0) | $T$: $L_z$ `dlnM_dz` $c_2$ (§0) | $G$: $L_z$ $\omega$ $c_2$ | $G$: `dlnM_dz` $c_2$ (scaled) |
|---|---|---|---|---|---|
| 2/9 | 0.055 | 0.05500007 (0.0550013) | −0.02500011 (−0.0250021) | 0.05499996 | −0.0499999 |
| 1/5 | 0.0703125 | 0.07031259 (0.0703142) | −0.03125015 (−0.0312528) | 0.07031245 | −0.0624998 |
| 1/9 | 0.15625 | 0.15625013 (—) | −0.06250027 (—) | 0.15624992 | −0.1249998 |
| 1/3 | 0 | $c_2$ −7.6e-09, $c_4$ −1.49996 (−1.4999) | $c_4$ +1.49981 (+1.4995) | exact | exact |

## 2. The per-sector tables

**What each row is.**
- **$L_z$ and $L_x$:** $e_\omega$ and `dlnM_dz` at the point; $E$ accumulated from $x = 10^3$.
- **$K$ and $K_c$:** $E$ is accumulated from the start.
- **The rows shown here:** $K$ from $x_{\rm prod}$ (both starts), from $10^6$ ($L_z$ start) and from $10^3$ ($L_x$
  start), and $K_c$. The full table, every $x_s$ × start × tolerance, is
  [`out/s06_tables.md`](exact-phase/out/s06_tables.md).

**What the last four columns are.**
- **Admixture:** the amplitude of the $\cos 2\vartheta$, $\sin 2\vartheta$ component of $e_\omega$, fitted on
  $e^3 \le x \le x_s$.
- **$\delta_s$:** the start data's $|e_\omega|$.
- **Steps/cycle:** accepted steps from $x_s$ to 1, divided by the mode cycles crossed.
- **Floor:** [`terms.md`](exact-phase/terms.md) reading 3.

**$x_{\rm prod}$** is $6.1746663300\times10^7$ ($T$) and $1.3728009502\times10^9$ ($G$). These are production's
LambdaCDM values at $k = 10^5$/Mpc, `--zend 0.1`, from `compute_background` on the version-2 grid without Ray
(`s01`).

### 2.1 $T$

| $w$ | arm | start | $x_s$ | tol | $e_\omega$ (400) | dlnM (400) | $E$ (400) | $e_\omega$ (19) | dlnM (19) | $E$ (19) | $e_\omega$ (5) | dlnM (5) | $E$ (5) | admixture | $\delta_s$ | steps/cycle | floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1/3 | $L_z$ | — | $10^3$ (phase) | — | -5.86e-11 | +5.86e-11 | -7.31e-09 | -1.15e-05 | +1.15e-05 | -7.29e-05 | -2.47e-03 | +2.46e-03 | -3.97e-03 | — | — | — | — |
| 1/3 | $L_x$ | — | $10^3$ (phase) | — | -5.86e-11 | +5.86e-11 | -7.31e-09 | -1.15e-05 | +1.15e-05 | -7.29e-05 | -2.47e-03 | +2.46e-03 | -3.97e-03 | — | — | — | — |
| 1/3 | $K$ | $L_z$ | 1e+06 | 1e-10 | -4.23e-15 | -3.23e-12 | +4.20e-14 | -6.29e-13 | +1.88e-12 | +1.47e-13 | +7.12e-13 | +8.91e-13 | +2.36e-13 | 1.47e-14 | 5.67e-17 | 0.00305 | none above x = 1 |
| 1/3 | $K$ | $L_z$ | 1e+06 | 1e-11 | -7.96e-15 | -4.95e-13 | +2.76e-13 | -5.09e-14 | +2.81e-13 | +2.92e-13 | +8.60e-14 | +2.97e-13 | +3.40e-13 | 4.88e-15 | 5.67e-17 | 0.00487 | none above x = 1 |
| 1/3 | $K$ | $L_z$ | x_prod | 1e-10 | +3.29e-14 | +1.60e-11 | +2.88e-13 | -1.28e-14 | +2.41e-12 | +3.72e-13 | +6.24e-14 | -3.44e-14 | +2.37e-13 | 1.08e-14 | 3.97e-17 | 5.3e-05 | none above x = 1 |
| 1/3 | $K$ | $L_z$ | x_prod | 1e-11 | -4.74e-15 | -1.78e-12 | +3.26e-13 | +1.19e-14 | +2.39e-13 | +3.43e-13 | +3.23e-14 | -2.84e-14 | +3.24e-13 | 1.63e-15 | 3.97e-17 | 8.27e-05 | none above x = 1 |
| 1/3 | $K$ | $L_x$ | 1e+03 | 1e-10 | -4.40e-15 | -1.43e-12 | -6.05e-15 | -4.74e-13 | -2.08e-13 | -1.55e-14 | +1.33e-12 | +6.56e-13 | +1.34e-13 | 1.85e-13 | 1.50e-12 | 2.74 | none above x = 1 |
| 1/3 | $K$ | $L_x$ | 1e+03 | 1e-11 | -6.41e-13 | +5.88e-11 | +1.45e-13 | -3.23e-14 | +4.36e-13 | +2.15e-14 | +3.96e-14 | +3.09e-13 | +6.37e-14 | 8.55e-13 | 1.50e-12 | 10.5 | 841.4 |
| 1/3 | $K$ | $L_x$ | x_prod | 1e-10 | +3.29e-14 | +1.60e-11 | +2.88e-13 | -1.28e-14 | +2.41e-12 | +3.72e-13 | +6.24e-14 | -3.44e-14 | +2.37e-13 | 1.08e-14 | 3.97e-17 | 5.3e-05 | none above x = 1 |
| 1/3 | $K$ | $L_x$ | x_prod | 1e-11 | -4.74e-15 | -1.78e-12 | +3.26e-13 | +1.19e-14 | +2.39e-13 | +3.43e-13 | +3.23e-14 | -2.84e-14 | +3.24e-13 | 1.63e-15 | 3.97e-17 | 8.27e-05 | none above x = 1 |
| 1/3 | $K_c$ | — | x_prod | 1e-10 | -1.62e-16 | +3.44e-17 | +7.37e-18 | -1.29e-16 | -1.33e-15 | +2.08e-17 | +8.97e+01 | -3.25e+01 | nan | 1.95e-18 | — | — | 6.013 |
| 1/3 | $K_c$ | — | x_prod | 1e-11 | -1.62e-16 | +3.44e-17 | +7.37e-18 | -1.29e-16 | -1.33e-15 | +2.08e-17 | +8.97e+01 | -3.25e+01 | nan | 1.95e-18 | — | — | 6.013 |
| 2/9 | $L_z$ | — | $10^3$ (phase) | — | +3.44e-07 | -1.56e-07 | +8.25e-05 | +1.38e-04 | -5.62e-05 | +2.75e-03 | -1.02e-03 | +2.00e-03 | +5.74e-03 | — | — | — | — |
| 2/9 | $L_x$ | — | $10^3$ (phase) | — | -7.73e-11 | +7.03e-11 | -9.65e-09 | -1.53e-05 | +1.39e-05 | -9.64e-05 | -3.46e-03 | +3.21e-03 | -5.41e-03 | — | — | — | — |
| 2/9 | $K$ | $L_z$ | 1e+06 | 1e-10 | -2.06e-14 | +7.79e-12 | +1.26e-13 | -6.55e-13 | +1.22e-12 | +1.73e-13 | +1.15e-12 | +5.62e-14 | +1.15e-13 | 4.39e-15 | 5.51e-14 | 0.00327 | none above x = 1 |
| 2/9 | $K$ | $L_z$ | 1e+06 | 1e-11 | -6.74e-15 | -8.46e-13 | +3.28e-13 | -5.83e-14 | +3.44e-13 | +3.51e-13 | +8.88e-14 | +2.65e-13 | +3.93e-13 | 3.37e-14 | 5.51e-14 | 3.31 | none above x = 1 |
| 2/9 | $K$ | $L_z$ | x_prod | 1e-10 | -1.48e-14 | -1.15e-11 | +2.75e-13 | +1.88e-14 | +1.82e-12 | +4.10e-13 | +2.84e-14 | +1.07e-13 | +3.29e-13 | 5.83e-14 | 5.45e-17 | 5.65e-05 | none above x = 1 |
| 2/9 | $K$ | $L_z$ | x_prod | 1e-11 | -1.17e-14 | +1.68e-13 | +4.07e-13 | -2.26e-15 | +4.34e-13 | +4.32e-13 | +1.71e-14 | -1.04e-13 | +3.82e-13 | 6.20e-15 | 5.45e-17 | 8.9e-05 | none above x = 1 |
| 2/9 | $K$ | $L_x$ | 1e+03 | 1e-10 | -1.12e-14 | -4.59e-12 | -1.50e-14 | -9.71e-13 | +6.92e-12 | +3.98e-13 | +1.38e-12 | -2.09e-12 | -5.02e-13 | 2.41e-13 | 1.98e-12 | 3.03 | none above x = 1 |
| 2/9 | $K$ | $L_x$ | 1e+03 | 1e-11 | -9.52e-13 | +7.78e-11 | +2.12e-13 | -2.68e-14 | +5.02e-13 | +2.68e-14 | +4.01e-14 | +3.45e-13 | +7.94e-14 | 1.35e-12 | 1.98e-12 | 12.3 | 707.9 |
| 2/9 | $K$ | $L_x$ | x_prod | 1e-10 | -1.48e-14 | -1.15e-11 | +3.08e-13 | +2.11e-14 | +1.73e-12 | +4.37e-13 | +3.28e-14 | +1.29e-13 | +3.66e-13 | 4.50e-14 | 5.45e-17 | 5.58e-05 | none above x = 1 |
| 2/9 | $K$ | $L_x$ | x_prod | 1e-11 | -6.74e-15 | -1.28e-12 | +4.13e-13 | -2.07e-15 | +4.41e-13 | +4.42e-13 | +1.64e-14 | -1.04e-13 | +3.92e-13 | 5.13e-15 | 5.45e-17 | 8.86e-05 | none above x = 1 |
| 2/9 | $K_c$ | — | x_prod | 1e-10 | -8.97e-17 | -1.39e-18 | -3.47e-18 | +5.69e-17 | -4.89e-16 | -5.41e-16 | +1.74e-01 | -8.77e+00 | nan | 1.48e-17 | — | — | 6.013 |
| 2/9 | $K_c$ | — | x_prod | 1e-11 | -8.97e-17 | -1.39e-18 | -6.07e-18 | +5.69e-17 | -4.89e-16 | -5.41e-16 | +1.74e-01 | -8.77e+00 | nan | 1.48e-17 | — | — | 6.013 |
| 1/5 | $L_z$ | — | $10^3$ (phase) | — | +4.39e-07 | -1.95e-07 | +1.05e-04 | +1.80e-04 | -7.32e-05 | +3.53e-03 | -6.01e-04 | +1.89e-03 | +8.46e-03 | — | — | — | — |
| 1/5 | $L_x$ | — | $10^3$ (phase) | — | -8.24e-11 | +7.32e-11 | -1.03e-08 | -1.63e-05 | +1.45e-05 | -1.03e-04 | -3.75e-03 | +3.43e-03 | -5.81e-03 | — | — | — | — |
| 1/5 | $K$ | $L_z$ | 1e+06 | 1e-10 | -3.79e-14 | +9.24e-13 | -1.73e-14 | -1.27e-12 | +1.85e-12 | +8.79e-14 | +1.70e-12 | -7.91e-13 | -2.16e-13 | 7.16e-14 | 7.00e-14 | 0.00331 | none above x = 1 |
| 1/5 | $K$ | $L_z$ | 1e+06 | 1e-11 | -6.17e-15 | -1.59e-12 | +2.44e-13 | -6.08e-14 | +3.15e-13 | +2.67e-13 | +7.74e-14 | +1.04e-13 | +2.73e-13 | 4.35e-14 | 7.00e-14 | 4.48 | none above x = 1 |
| 1/5 | $K$ | $L_z$ | x_prod | 1e-10 | -6.05e-14 | -3.60e-13 | +2.35e-13 | -1.27e-13 | +1.66e-12 | +3.32e-13 | +2.61e-14 | -3.84e-13 | +1.39e-13 | 2.77e-14 | 1.80e-16 | 5.69e-05 | none above x = 1 |
| 1/5 | $K$ | $L_z$ | x_prod | 1e-11 | -1.04e-14 | -4.87e-13 | +3.86e-13 | +8.35e-15 | +3.93e-13 | +4.11e-13 | +1.58e-14 | -7.24e-14 | +3.69e-13 | 3.16e-15 | 1.80e-16 | 9.03e-05 | none above x = 1 |
| 1/5 | $K$ | $L_x$ | 1e+03 | 1e-10 | -1.59e-14 | -6.64e-12 | -1.86e-14 | -8.32e-13 | +8.88e-12 | +5.26e-13 | +1.20e-12 | -2.19e-12 | -5.37e-13 | 2.26e-13 | 2.11e-12 | 3.07 | none above x = 1 |
| 1/5 | $K$ | $L_x$ | 1e+03 | 1e-11 | -8.62e-13 | +8.45e-11 | +2.36e-13 | -2.56e-14 | +6.74e-13 | +3.79e-14 | +1.86e-14 | +1.13e-13 | +2.55e-14 | 1.32e-12 | 2.11e-12 | 13.1 | 707.9 |
| 1/5 | $K$ | $L_x$ | x_prod | 1e-10 | -6.41e-14 | +1.39e-12 | +2.18e-13 | -9.95e-14 | +1.90e-12 | +3.25e-13 | -1.34e-14 | -3.94e-13 | +1.14e-13 | 2.36e-14 | 1.80e-16 | 5.68e-05 | none above x = 1 |
| 1/5 | $K$ | $L_x$ | x_prod | 1e-11 | -8.14e-15 | -2.85e-12 | +3.53e-13 | +1.28e-14 | +3.60e-13 | +3.83e-13 | +1.50e-14 | -6.31e-14 | +3.46e-13 | 3.12e-15 | 1.80e-16 | 8.95e-05 | none above x = 1 |
| 1/5 | $K_c$ | — | x_prod | 1e-10 | -1.17e-16 | -7.93e-16 | +6.46e-17 | +1.49e-16 | +5.62e-16 | -2.08e-16 | +9.03e+01 | -3.94e+02 | nan | 9.62e-18 | — | — | 6.013 |
| 1/5 | $K_c$ | — | x_prod | 1e-11 | -1.17e-16 | -7.93e-16 | +5.90e-17 | +1.49e-16 | +5.62e-16 | -2.08e-16 | +9.03e+01 | -3.94e+02 | nan | 9.62e-18 | — | — | 6.013 |
| 1/9 | $L_z$ | — | $10^3$ (phase) | — | +9.76e-07 | -3.91e-07 | +2.34e-04 | +4.15e-04 | -1.59e-04 | +7.94e-03 | +1.80e-03 | +1.36e-03 | +2.38e-02 | — | — | — | — |
| 1/9 | $L_x$ | — | $10^3$ (phase) | — | -1.10e-10 | +8.79e-11 | -1.37e-08 | -2.19e-05 | +1.76e-05 | -1.38e-04 | -5.49e-03 | +4.67e-03 | -8.11e-03 | — | — | — | — |
| 1/9 | $K$ | $L_z$ | 1e+06 | 1e-10 | -2.70e-14 | -4.16e-12 | -5.72e-14 | -1.29e-12 | +5.58e-12 | +3.23e-13 | +9.19e-13 | -2.00e-12 | -6.05e-13 | 9.23e-14 | 1.56e-13 | 0.398 | none above x = 1 |
| 1/9 | $K$ | $L_z$ | 1e+06 | 1e-11 | -8.15e-15 | +2.67e-12 | +2.80e-13 | -4.75e-14 | +2.21e-13 | +2.87e-13 | +1.12e-13 | +1.07e-13 | +3.02e-13 | 1.01e-13 | 1.56e-13 | 10.4 | 7.079e+05 |
| 1/9 | $K$ | $L_z$ | x_prod | 1e-10 | +9.15e-14 | +7.43e-12 | +3.41e-13 | +1.05e-13 | +2.49e-12 | +4.80e-13 | -4.60e-13 | -3.08e-13 | +2.28e-13 | 5.67e-14 | 2.64e-16 | 6.12e-05 | none above x = 1 |
| 1/9 | $K$ | $L_z$ | x_prod | 1e-11 | +1.07e-14 | +2.76e-12 | +3.34e-13 | +1.67e-14 | +4.98e-13 | +3.58e-13 | +4.14e-15 | -4.45e-14 | +3.12e-13 | 7.31e-15 | 2.64e-16 | 9.69e-05 | none above x = 1 |
| 1/9 | $K$ | $L_x$ | 1e+03 | 1e-10 | -2.60e-14 | -1.06e-11 | -3.61e-14 | -1.09e-12 | +9.06e-12 | +5.95e-13 | +1.24e-12 | -3.03e-12 | -8.50e-13 | 4.97e-13 | 2.81e-12 | 3.35 | none above x = 1 |
| 1/9 | $K$ | $L_x$ | 1e+03 | 1e-11 | -1.85e-12 | +7.76e-11 | +2.40e-13 | -3.21e-14 | +6.26e-13 | +3.86e-14 | +7.11e-14 | +1.21e-13 | +3.06e-14 | 2.00e-12 | 2.81e-12 | 14.2 | 707.9 |
| 1/9 | $K$ | $L_x$ | x_prod | 1e-10 | +8.92e-14 | -8.07e-12 | +2.58e-13 | -4.58e-14 | +2.56e-12 | +4.50e-13 | -3.63e-13 | -5.18e-13 | +1.35e-13 | 8.74e-14 | 2.64e-16 | 6.09e-05 | none above x = 1 |
| 1/9 | $K$ | $L_x$ | x_prod | 1e-11 | +1.60e-14 | -2.47e-12 | +3.99e-13 | +1.63e-14 | +5.11e-13 | +4.40e-13 | +2.66e-15 | -4.88e-14 | +3.92e-13 | 8.29e-15 | 2.64e-16 | 9.69e-05 | none above x = 1 |
| 1/9 | $K_c$ | — | x_prod | 1e-10 | -1.04e-16 | +1.85e-16 | -8.59e-17 | -1.47e-16 | +1.21e-15 | -1.39e-16 | +9.12e-01 | -7.86e+00 | nan | 1.06e-17 | — | — | 6.013 |
| 1/9 | $K_c$ | — | x_prod | 1e-11 | -1.04e-16 | +1.85e-16 | -1.06e-16 | -1.47e-16 | +1.21e-15 | -1.67e-16 | +9.12e-01 | -7.86e+00 | nan | 1.06e-17 | — | — | 6.013 |

### 2.2 $G$

| $w$ | arm | start | $x_s$ | tol | $e_\omega$ (400) | dlnM (400) | $E$ (400) | $e_\omega$ (19) | dlnM (19) | $E$ (19) | $e_\omega$ (5) | dlnM (5) | $E$ (5) | admixture | $\delta_s$ | steps/cycle | floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1/3 | $L_z$ | — | $10^3$ (phase) | — | -4.53e-17 | +1.44e-49 | -3.88e-15 | -5.44e-17 | -1.64e-51 | -2.86e-15 | +6.23e-17 | +0.00e+00 | -2.84e-15 | — | — | — | — |
| 1/3 | $L_x$ | — | $10^3$ (phase) | — | -4.53e-17 | +1.44e-49 | -3.88e-15 | -5.44e-17 | -1.64e-51 | -2.86e-15 | +6.23e-17 | +0.00e+00 | -2.84e-15 | — | — | — | — |
| 1/3 | $K$ | $L_z$ | 1e+06 | 1e-10 | +6.35e-18 | -7.47e-50 | +0.00e+00 | -5.44e-17 | -1.64e-51 | +0.00e+00 | -1.26e-16 | +1.56e-51 | +0.00e+00 | 6.57e-18 | 6.42e-17 | 6.28e-05 | none above x = 1 |
| 1/3 | $K$ | $L_z$ | 1e+06 | 1e-11 | +6.35e-18 | -7.47e-50 | +0.00e+00 | -5.44e-17 | -1.64e-51 | +0.00e+00 | -1.26e-16 | +1.56e-51 | +0.00e+00 | 6.57e-18 | 6.42e-17 | 6.28e-05 | none above x = 1 |
| 1/3 | $K$ | $L_z$ | x_prod | 1e-10 | +6.35e-18 | -7.47e-50 | +5.38e-16 | -2.84e-16 | +9.52e-16 | -3.98e-15 | -1.26e-16 | -2.58e-16 | -4.08e-15 | 2.72e-17 | 2.62e-17 | 3.66e-08 | none above x = 1 |
| 1/3 | $K$ | $L_z$ | x_prod | 1e-11 | -3.91e-16 | -1.74e-14 | +2.08e-14 | -5.44e-17 | -1.64e-51 | +2.19e-14 | -1.26e-16 | +1.56e-51 | +2.19e-14 | 1.25e-16 | 2.62e-17 | 1.37e-08 | none above x = 1 |
| 1/3 | $K$ | $L_x$ | 1e+03 | 1e-10 | +6.35e-18 | -7.47e-50 | +0.00e+00 | -5.44e-17 | -1.64e-51 | +0.00e+00 | -1.26e-16 | +1.56e-51 | +0.00e+00 | 1.14e-17 | 6.89e-17 | 0.0566 | none above x = 1 |
| 1/3 | $K$ | $L_x$ | 1e+03 | 1e-11 | +6.35e-18 | -7.47e-50 | +0.00e+00 | -5.44e-17 | -1.64e-51 | +0.00e+00 | -1.26e-16 | +1.56e-51 | +0.00e+00 | 1.14e-17 | 6.89e-17 | 0.0566 | none above x = 1 |
| 1/3 | $K$ | $L_x$ | x_prod | 1e-10 | +6.35e-18 | -7.47e-50 | +5.38e-16 | -2.84e-16 | +9.52e-16 | -3.98e-15 | -1.26e-16 | -2.58e-16 | -4.08e-15 | 2.72e-17 | 2.62e-17 | 3.66e-08 | none above x = 1 |
| 1/3 | $K$ | $L_x$ | x_prod | 1e-11 | -3.91e-16 | -1.74e-14 | +2.08e-14 | -5.44e-17 | -1.64e-51 | +2.19e-14 | -1.26e-16 | +1.56e-51 | +2.19e-14 | 1.25e-16 | 2.62e-17 | 1.37e-08 | none above x = 1 |
| 1/3 | $K_c$ | — | x_prod | 1e-10 | +6.35e-18 | -7.47e-50 | -1.25e-18 | -5.44e-17 | +2.72e-15 | +1.60e-16 | +1.79e-12 | +9.49e-12 | +1.09e-13 | 7.40e-18 | — | — | none above x = 1 |
| 1/3 | $K_c$ | — | x_prod | 1e-11 | +6.35e-18 | -7.47e-50 | -1.25e-18 | -5.44e-17 | +2.72e-15 | +1.60e-16 | +1.79e-12 | +9.49e-12 | +1.09e-13 | 7.40e-18 | — | — | none above x = 1 |
| 2/9 | $L_z$ | — | $10^3$ (phase) | — | +3.44e-07 | -3.12e-07 | +8.25e-05 | +1.51e-04 | -1.36e-04 | +2.83e-03 | +1.97e-03 | -1.60e-03 | +1.05e-02 | — | — | — | — |
| 2/9 | $L_x$ | — | $10^3$ (phase) | — | -7.03e-12 | +1.28e-11 | -8.77e-10 | -1.37e-06 | +2.47e-06 | -8.68e-06 | -2.51e-04 | +4.30e-04 | -4.39e-04 | — | — | — | — |
| 2/9 | $K$ | $L_z$ | 1e+06 | 1e-10 | -1.22e-15 | +1.15e-12 | +5.72e-14 | -3.65e-13 | +1.18e-14 | +5.55e-14 | +3.09e-13 | +1.06e-12 | +1.73e-13 | 2.08e-14 | 5.49e-14 | 0.00229 | none above x = 1 |
| 2/9 | $K$ | $L_z$ | 1e+06 | 1e-11 | -3.94e-16 | -8.96e-13 | +1.94e-13 | -1.17e-13 | +6.48e-13 | +2.14e-13 | +1.05e-13 | -1.07e-13 | +1.83e-13 | 3.49e-14 | 5.49e-14 | 3.27 | none above x = 1 |
| 2/9 | $K$ | $L_z$ | x_prod | 1e-10 | -5.50e-15 | -1.17e-11 | +1.57e-13 | -7.33e-14 | +1.72e-12 | +2.22e-13 | +4.13e-13 | +7.56e-12 | +1.01e-12 | 4.26e-14 | 3.81e-17 | 1.87e-06 | none above x = 1 |
| 2/9 | $K$ | $L_z$ | x_prod | 1e-11 | +1.22e-14 | -8.39e-14 | +3.11e-13 | +2.42e-14 | -1.70e-13 | +3.06e-13 | -5.07e-14 | +1.59e-13 | +3.29e-13 | 8.71e-15 | 3.81e-17 | 2.27e-06 | none above x = 1 |
| 2/9 | $K$ | $L_x$ | 1e+03 | 1e-10 | -7.50e-16 | -8.87e-13 | -2.91e-15 | -1.46e-12 | -6.56e-12 | -1.93e-13 | +2.25e-12 | +1.47e-12 | +1.60e-13 | 4.77e-13 | 1.80e-13 | 1.77 | none above x = 1 |
| 2/9 | $K$ | $L_x$ | 1e+03 | 1e-11 | -1.11e-15 | -1.26e-13 | +7.58e-16 | -1.03e-13 | +1.67e-12 | +4.99e-14 | +1.27e-13 | -1.35e-13 | -1.35e-14 | 1.95e-14 | 1.80e-13 | 2.77 | none above x = 1 |
| 2/9 | $K$ | $L_x$ | x_prod | 1e-10 | -5.50e-15 | -1.17e-11 | +1.39e-13 | -2.00e-14 | -4.85e-12 | +1.35e-14 | +4.79e-13 | +9.28e-12 | +1.18e-12 | 1.09e-13 | 3.81e-17 | 1.81e-06 | none above x = 1 |
| 2/9 | $K$ | $L_x$ | x_prod | 1e-11 | -3.76e-17 | -1.08e-12 | +2.89e-13 | +1.83e-14 | -1.35e-14 | +2.91e-13 | -4.77e-14 | +1.14e-13 | +3.04e-13 | 2.75e-15 | 3.81e-17 | 2.31e-06 | none above x = 1 |
| 2/9 | $K_c$ | — | x_prod | 1e-10 | +8.10e-17 | -2.98e-16 | -5.58e-18 | +4.45e-18 | +1.39e-16 | +5.20e-17 | +5.03e-12 | -5.85e-11 | +2.13e-13 | 1.25e-17 | — | — | none above x = 1 |
| 2/9 | $K_c$ | — | x_prod | 1e-11 | +8.10e-17 | -2.98e-16 | -2.54e-17 | +4.45e-18 | +1.39e-16 | +3.21e-17 | +5.03e-12 | -5.85e-11 | +2.13e-13 | 1.25e-17 | — | — | none above x = 1 |
| 1/5 | $L_z$ | — | $10^3$ (phase) | — | +4.39e-07 | -3.91e-07 | +1.05e-04 | +1.93e-04 | -1.70e-04 | +3.62e-03 | +2.51e-03 | -2.00e-03 | +1.34e-02 | — | — | — | — |
| 1/5 | $L_x$ | — | $10^3$ (phase) | — | -9.16e-12 | +1.63e-11 | -1.14e-09 | -1.78e-06 | +3.14e-06 | -1.13e-05 | -3.29e-04 | +5.53e-04 | -5.73e-04 | — | — | — | — |
| 1/5 | $K$ | $L_z$ | 1e+06 | 1e-10 | -2.47e-15 | -8.05e-13 | +1.26e-13 | -1.46e-13 | +3.98e-13 | +1.36e-13 | +1.36e-13 | +1.80e-12 | +3.29e-13 | 4.11e-14 | 7.03e-14 | 0.00234 | none above x = 1 |
| 1/5 | $K$ | $L_z$ | 1e+06 | 1e-11 | -1.82e-15 | -3.43e-12 | +3.49e-13 | -9.14e-14 | +1.09e-12 | +3.87e-13 | +4.59e-14 | -2.11e-13 | +3.31e-13 | 4.46e-14 | 7.03e-14 | 4.41 | none above x = 1 |
| 1/5 | $K$ | $L_z$ | x_prod | 1e-10 | +1.60e-15 | -2.69e-12 | +1.91e-13 | +4.82e-13 | +1.12e-11 | +5.24e-13 | +8.17e-14 | +4.55e-12 | +7.07e-13 | 8.45e-14 | 6.69e-17 | 1.89e-06 | none above x = 1 |
| 1/5 | $K$ | $L_z$ | x_prod | 1e-11 | -6.85e-15 | +8.27e-14 | +2.27e-13 | +4.45e-14 | -8.79e-14 | +2.25e-13 | -6.69e-14 | +1.51e-13 | +2.45e-13 | 1.01e-14 | 6.69e-17 | 2.44e-06 | none above x = 1 |
| 1/5 | $K$ | $L_x$ | 1e+03 | 1e-10 | +2.25e-15 | +3.81e-13 | -1.07e-15 | -2.70e-13 | +6.21e-12 | +1.80e-13 | +9.77e-13 | -5.38e-13 | -6.44e-14 | 8.20e-14 | 2.34e-13 | 1.88 | none above x = 1 |
| 1/5 | $K$ | $L_x$ | 1e+03 | 1e-11 | -1.17e-15 | -9.07e-13 | +9.65e-16 | -1.26e-13 | +1.48e-12 | +4.64e-14 | +1.25e-13 | -2.22e-13 | -2.24e-14 | 3.08e-14 | 2.34e-13 | 3.03 | none above x = 1 |
| 1/5 | $K$ | $L_x$ | x_prod | 1e-10 | +1.60e-15 | -2.69e-12 | +2.43e-13 | +5.79e-13 | +8.70e-12 | +5.01e-13 | +3.74e-14 | +5.31e-12 | +8.46e-13 | 7.06e-14 | 6.69e-17 | 1.91e-06 | none above x = 1 |
| 1/5 | $K$ | $L_x$ | x_prod | 1e-11 | +6.64e-15 | +3.10e-12 | +2.43e-13 | +3.84e-14 | -2.65e-14 | +2.38e-13 | -6.23e-14 | +1.26e-13 | +2.54e-13 | 8.35e-15 | 6.69e-17 | 2.43e-06 | none above x = 1 |
| 1/5 | $K_c$ | — | x_prod | 1e-10 | +1.35e-16 | +1.57e-15 | +4.72e-17 | -2.34e-16 | +2.26e-15 | +2.27e-16 | -1.09e-11 | +2.10e-10 | -3.99e-13 | 5.40e-18 | — | — | none above x = 1 |
| 1/5 | $K_c$ | — | x_prod | 1e-11 | +1.35e-16 | +1.57e-15 | +1.49e-17 | -2.34e-16 | +2.26e-15 | +1.94e-16 | +6.30e-12 | -5.55e-11 | +2.61e-13 | 5.40e-18 | — | — | none above x = 1 |
| 1/9 | $L_z$ | — | $10^3$ (phase) | — | +9.77e-07 | -7.81e-07 | +2.34e-04 | +4.29e-04 | -3.41e-04 | +8.04e-03 | +5.60e-03 | -3.98e-03 | +2.98e-02 | — | — | — | — |
| 1/9 | $L_x$ | — | $10^3$ (phase) | — | -2.20e-11 | +3.52e-11 | -2.74e-09 | -4.28e-06 | +6.83e-06 | -2.72e-05 | -8.22e-04 | +1.27e-03 | -1.40e-03 | — | — | — | — |
| 1/9 | $K$ | $L_z$ | 1e+06 | 1e-10 | +9.39e-16 | -3.86e-12 | +2.33e-13 | -5.86e-13 | +1.13e-11 | +6.08e-13 | +2.21e-13 | -2.24e-12 | -4.83e-14 | 9.45e-14 | 1.56e-13 | 0.426 | none above x = 1 |
| 1/9 | $K$ | $L_z$ | 1e+06 | 1e-11 | -3.47e-15 | -1.54e-12 | +2.94e-13 | +5.73e-15 | -3.28e-14 | +2.96e-13 | -7.67e-14 | +4.00e-13 | +3.48e-13 | 1.01e-13 | 1.56e-13 | 10.4 | 7.079e+05 |
| 1/9 | $K$ | $L_z$ | x_prod | 1e-10 | +1.66e-14 | +2.13e-11 | +4.07e-13 | +1.56e-13 | -3.37e-12 | +2.59e-13 | +2.00e-13 | +6.23e-12 | +1.16e-12 | 4.25e-14 | 4.47e-17 | 1.97e-06 | none above x = 1 |
| 1/9 | $K$ | $L_z$ | x_prod | 1e-11 | -4.23e-15 | -1.01e-12 | +3.18e-13 | +5.24e-14 | +1.10e-12 | +3.56e-13 | -1.29e-13 | +4.66e-14 | +3.26e-13 | 8.98e-15 | 4.47e-17 | 2.9e-06 | none above x = 1 |
| 1/9 | $K$ | $L_x$ | 1e+03 | 1e-10 | -1.17e-15 | -1.13e-12 | -1.47e-15 | -1.31e-12 | +6.05e-12 | +1.96e-13 | +2.56e-12 | -4.09e-12 | -5.22e-13 | 1.98e-13 | 5.63e-13 | 1.97 | none above x = 1 |
| 1/9 | $K$ | $L_x$ | 1e+03 | 1e-11 | -7.85e-16 | +2.27e-12 | +4.85e-15 | -8.97e-14 | +8.63e-13 | +3.00e-14 | +5.03e-14 | +1.02e-13 | +1.44e-14 | 1.91e-13 | 5.63e-13 | 4.71 | none above x = 1 |
| 1/9 | $K$ | $L_x$ | x_prod | 1e-10 | +1.30e-14 | +2.15e-11 | +4.44e-13 | +1.00e-13 | -2.96e-12 | +3.09e-13 | +2.42e-13 | +6.04e-12 | +1.17e-12 | 8.70e-14 | 4.47e-17 | 2.1e-06 | none above x = 1 |
| 1/9 | $K$ | $L_x$ | x_prod | 1e-11 | -5.19e-15 | -7.61e-13 | +3.35e-13 | +4.90e-14 | +1.13e-12 | +3.74e-13 | -1.27e-13 | +3.54e-14 | +3.41e-13 | 1.17e-14 | 4.47e-17 | 2.87e-06 | none above x = 1 |
| 1/9 | $K_c$ | — | x_prod | 1e-10 | +1.73e-16 | +5.68e-16 | -1.09e-16 | +1.25e-17 | -2.50e-16 | +2.43e-17 | +2.57e-11 | -3.83e-10 | +6.64e-13 | 1.48e-17 | — | — | none above x = 1 |
| 1/9 | $K_c$ | — | x_prod | 1e-11 | +1.73e-16 | +5.68e-16 | -1.09e-16 | +1.25e-17 | -2.50e-16 | +2.08e-17 | +1.14e-11 | -1.61e-10 | +2.95e-13 | 1.48e-17 | — | — | 5 |

### 2.3 What the tables show

These are observations of the numbers. They are not readings.

**$L_x$ against $L_z$.**
- $L_x$ removes $L_z$'s $x^{-2}$ term in both sectors.
- $L_x$'s $x^{-4}$ residue at $x = 19$:

  | sector | $e_\omega$ at $x = 19$ | $E$ from $10^3$ |
  |---|---|---|
  | $T$ | −1.15e-05 to −2.19e-05 | −7.3e-05 to −1.4e-04 rad |
  | $G$ | −1.4e-06 to −4.3e-06 | −8.7e-06 to −2.7e-05 rad |

- At $w = 1/3$ the two arms are the same function: $T$'s error there is the $-1.5/x^4$ of `[00-tk-lg-truncation-floor]`,
  and $G$'s is zero.

**$K$ from $x_{\rm prod}$, $10^6$, or (from $L_x$'s data) $10^3$.**
- **At the hand-over points ($19 \le x \le e^6$), over all those cells:**
  - $|e_\omega| \le 1.8\times10^{-12}$;
  - $|E| \le 8.9\times10^{-13}$ rad;
  - the `dlnM_dz` error is $\le 8.0\times10^{-11}$ from $x_{\rm prod}$, $\le 1.1\times10^{-10}$ from $10^6$ and
    $\le 2.2\times10^{-10}$ from $10^3$.
- **From $x_{\rm prod}$ it has no floor above $x = 1$.** There are three exceptions elsewhere, all at `tol` = 1e-11:
  - $L_x$'s data at $10^3$, with floors 841 and 708;
  - $L_z$'s at $10^6$ for $w = 1/9$, with floor 707,946.

**$K$ does not select the non-oscillatory solution: it keeps the start data's error as a $2\theta$ admixture of the
same size.**
- In every cell where $\delta_s$ exceeds the band, the admixture is $\delta_s$ to within $2\times10^{-4}$ relative.
- So $K$'s error below $x_s$ is the start error, and that is $L_z$'s $c_2/x_s^2$ or $L_x$'s $c_4/x_s^4$.
- It is within tolerance at the hand-over only when the start error is below the band:
  - from $L_z$'s data, $x_s$ between $10^4$ (where it fails) and $10^6$ (where it holds);
  - from $L_x$'s, $x_s \gtrsim 10^3$, or $10^2$ for $G$ at $w = 1/3$.

**$K_c$ is at rounding at the hand-over points in every cell:** $|e_\omega| \le 1.4\times10^{-15}$, the
`dlnM_dz` error $\le 3.2\times10^{-14}$, and $|E| \le 5.4\times10^{-16}$ rad.
- **$G$:** it solves down to $x = 1$. At $x = 5$ it gives $10^{-11}$–$10^{-12}$ in $\omega$ and up to
  $3.8\times10^{-10}$ in `dlnM_dz`. That is the last interval, $x$ 8.2–1, where the condition number is
  $6\times10^8$.
- **$T$:** it solves down to $x = 9.415$ and fails below (§4).
  - Its readings at $x = 5$ and $2$ are those of failed intervals. They are reported as they came out (inf, nan,
    $O(1)$).
  - $T$'s turning point at $w$ = 2/9, 1/5, 1/9 is $x = 1.62$, $1.68$ and $1.84$.

## 3. Cost against the present quadrature

**The present cost** is production's residual table, `build_phase_residual`, on the stand-in:
- at production's lattice density (`residual_node_range`, 100 per decade of $z$);
- from $x_s$ down to its own bottom node ($x \approx 2.0$–$2.6$ for $T$, $1$ for $G$);
- best of three.

**$K$'s cost** is its run with no reading stops, over the same span. It is best of three, or one run where a run
took more than 10 s (the log, deviation 6).

**$K_c$'s cost** is one solve from $x_{\rm prod}$ to $x = 1$, set beside the residual table from $x_{\rm prod}$.

Selected rows follow; every $x_s$ is in [`out/s06_tables.md`](exact-phase/out/s06_tables.md).

| sector, $w$ | $x_s$ | residual: integrand evals, ms | $L_x$ residual ÷ residual | $K$, $L_z$ start: steps, RHS evals, wall ratio at 1e-10 · 1e-11 | $K$, $L_x$ start: the same |
|---|---|---|---|---|---|
| T w=1/3 | 1e+03 | 1076, 1.87 | 1.22× | 367, 4056, 24.8× · 1550, 14518, 93.4× | 367, 4056, 25.6× · 1550, 14518, 95.9× |
| T w=1/3 | 1e+06 | 2276, 5.36 | 1.12× | 417, 5402, 11.4× · 659, 7249, 15.3× | 417, 5402, 11.4× · 659, 7249, 15.4× |
| T w=1/3 | x_prod | 3000, 8.33 | 1.1× | 452, 6148, 8.3× · 697, 8010, 10.9× | 452, 6148, 8.71× · 697, 8010, 11.7× |
| G w=1/3 | 1e+03 | 1200, 1.56 | 1.52× | 8, 34, 0.377× · 8, 34, 0.376× | 8, 34, 0.412× · 8, 34, 0.389× |
| G w=1/3 | 1e+06 | 2400, 4 | 1.76× | 9, 38, 0.165× · 9, 38, 0.162× | 7, 63, 0.217× · 7, 63, 0.212× |
| G w=1/3 | x_prod | 3656, 7.19 | 2× | 7, 63, 0.118× · 2, 16, 0.0333× | 7, 63, 0.12× · 2, 16, 0.0318× |
| T w=2/9 | 1e+03 | 1268, 2.22 | 1.2× | 11329, 98704, 522× · 18651, 145149, 783× | 394, 4323, 23.2× · 1813, 16924, 97.6× |
| T w=2/9 | 1e+06 | 2708, 6.79 | 1.13× | 432, 5526, 9.88× · 526543, 4470411, 8.79e+03× | 425, 5434, 9.01× · 696, 7730, 13.3× |
| T w=2/9 | x_prod | 3572, 10.5 | 1.31× | 467, 6280, 6.93× · 729, 8345, 9.1× | 460, 6141, 6.56× · 725, 8245, 9.13× |
| G w=2/9 | 1e+03 | 1440, 2.46 | 1.12× | 11289, 98070, 477× · 18603, 144639, 677× | 282, 3668, 17× · 441, 4520, 21.2× |
| G w=2/9 | 1e+06 | 2880, 7.14 | 1.08× | 364, 5275, 8.86× · 520196, 4417561, 7.85e+03× | 359, 5167, 8.22× · 454, 5250, 8.93× |
| G w=2/9 | x_prod | 4384, 14.5 | 1.07× | 409, 6222, 4.86× · 497, 6202, 5.46× | 395, 6109, 5.07× · 504, 6299, 5.49× |
| T w=1/5 | 1e+03 | 1316, 2.4 | 1.21× | 11866, 102862, 500× · 19602, 152322, 756× | 394, 4287, 21.1× · 1926, 17951, 97.6× |
| T w=1/5 | 1e+06 | 2816, 7.48 | 1.16× | 434, 5540, 8.68× · 713021, 6053256, 1.06e+04× | 432, 5498, 8.32× · 698, 7687, 11.9× |
| T w=1/5 | x_prod | 3716, 11.7 | 1.09× | 466, 6261, 6.4× · 733, 8367, 8.25× | 465, 6197, 6.04× · 726, 8291, 8.35× |
| G w=1/5 | 1e+03 | 1500, 2.56 | 1.12× | 11832, 101595, 465× · 19581, 151890, 694× | 298, 3771, 18.4× · 481, 4866, 31× |
| G w=1/5 | 1e+06 | 3000, 7.84 | 1.05× | 371, 5315, 8.32× · 702517, 5962154, 9.59e+03× | 367, 5250, 7.59× · 486, 5516, 7.85× |
| G w=1/5 | x_prod | 4568, 16.2 | 1.06× | 411, 6323, 4.45× · 532, 6504, 4.59× | 416, 6334, 4.79× · 529, 6495, 4.89× |
| T w=1/9 | 1e+03 | 1548, 2.87 | 1.18× | 13788, 117012, 485× · 22949, 176342, 750× | 416, 4549, 18.3× · 2050, 18915, 87.8× |
| T w=1/9 | 1e+06 | 3348, 9.4 | 1.12× | 63285, 562795, 800× · 1660626, 14115588, 1.95e+04× | 443, 5632, 6.94× · 724, 7998, 9.94× |
| T w=1/9 | x_prod | 4424, 14.9 | 1.14× | 485, 6472, 5.16× · 753, 8522, 6.47× | 482, 6382, 4.91× · 753, 8522, 6.55× |
| G w=1/9 | 1e+03 | 1800, 3.35 | 1.12× | 13844, 118151, 438× · 22962, 176358, 626× | 312, 3566, 12× · 748, 7299, 25.7× |
| G w=1/9 | 1e+06 | 3600, 10.1 | 1.11× | 67877, 611179, 754× · 1660319, 14189392, 1.8e+04× | 411, 5651, 6.37× · 590, 6523, 7.28× |
| G w=1/9 | x_prod | 5480, 21 | 1.06× | 429, 6218, 3.35× · 632, 7519, 3.95× | 458, 6802, 3.66× · 627, 7394, 3.96× |

| sector, $w$ | tol | intervals (accepted) | accepted down to $x$ | Newton steps (accepted intervals) | max join mismatch | largest cond, accepted · $2\omega L$ there | $x_{\rm cond}$ | fixed point converged | $Q$ evals | wall/residual($x_{\rm prod}$) |
|---|---|---|---|---|---|---|---|---|---|---|
| T w=1/3 | 1e-10 | 71 (7) | 9.415 | 10 (1, 1, 1, 1, 1, 2, 3) | 0.0e+00 | 667 · 41.8 | 9.415 | 6/71 | 3484 | 13.2× |
| T w=1/3 | 1e-11 | 71 (7) | 9.415 | 10 (1, 1, 1, 1, 1, 2, 3) | 0.0e+00 | 667 · 41.8 | 9.415 | 6/71 | 3484 | 13× |
| G w=1/3 | 1e-10 | 10 (10) | 1 | 10 (1, 1, 1, 1, 1, 1, 1, 1, 1, 1) | 2.0e-12 | 6.08e+08 · 4.21 | none | 10/10 | 260 | 0.19× |
| G w=1/3 | 1e-11 | 10 (10) | 1 | 10 (1, 1, 1, 1, 1, 1, 1, 1, 1, 1) | 2.0e-12 | 6.08e+08 · 4.21 | none | 10/10 | 260 | 0.192× |
| T w=2/9 | 1e-10 | 71 (7) | 9.415 | 12 (1, 1, 1, 2, 2, 2, 3) | 5.6e-16 | 670 · 41.6 | 9.415 | 6/71 | 3484 | 10.9× |
| T w=2/9 | 1e-11 | 71 (7) | 9.415 | 14 (1, 1, 2, 2, 2, 3, 3) | 5.6e-16 | 670 · 41.6 | 9.415 | 6/71 | 3484 | 10.8× |
| G w=2/9 | 1e-10 | 10 (10) | 1 | 19 (1, 1, 1, 1, 1, 2, 2, 3, 3, 4) | 3.8e-12 | 5.97e+08 · 3.92 | none | 8/10 | 260 | 0.121× |
| G w=2/9 | 1e-11 | 10 (10) | 1 | 20 (1, 1, 1, 1, 2, 2, 2, 3, 3, 4) | 3.8e-12 | 5.97e+08 · 3.92 | none | 8/10 | 260 | 0.116× |
| T w=1/5 | 1e-10 | 71 (7) | 9.415 | 12 (1, 1, 1, 2, 2, 2, 3) | 6.7e-16 | 671 · 41.6 | 9.415 | 6/71 | 3484 | 9.91× |
| T w=1/5 | 1e-11 | 71 (7) | 9.415 | 14 (1, 1, 2, 2, 2, 3, 3) | 6.7e-16 | 671 · 41.6 | 9.415 | 6/71 | 3484 | 9.93× |
| G w=1/5 | 1e-10 | 10 (10) | 1 | 19 (1, 1, 1, 1, 1, 2, 2, 3, 3, 4) | 6.6e-12 | 5.93e+08 · 3.83 | none | 8/10 | 260 | 0.108× |
| G w=1/5 | 1e-11 | 10 (10) | 1 | 44 (1, 1, 1, 1, 2, 2, 2, 3, 3, 28) | 5.1e-12 | 5.93e+08 · 3.83 | none | 8/10 | 260 | 0.148× |
| T w=1/9 | 1e-10 | 71 (7) | 9.415 | 13 (1, 1, 1, 2, 2, 3, 3) | 0.0e+00 | 676 · 41.3 | 9.415 | 6/71 | 3484 | 7.33× |
| T w=1/9 | 1e-11 | 71 (7) | 9.415 | 14 (1, 1, 2, 2, 2, 3, 3) | 0.0e+00 | 676 · 41.3 | 9.415 | 6/71 | 3484 | 7.39× |
| G w=1/9 | 1e-10 | 10 (10) | 1 | 20 (1, 1, 1, 1, 2, 2, 2, 3, 3, 4) | 2.0e-11 | 5.74e+08 · 3.33 | none | 8/10 | 260 | 0.0836× |
| G w=1/9 | 1e-11 | 10 (10) | 1 | 27 (1, 1, 1, 1, 2, 2, 2, 3, 4, 10) | 9.0e-12 | 5.74e+08 · 3.33 | none | 8/10 | 260 | 0.0932× |

**What the cost tables show.**
- **$K$ from $x_{\rm prod}$** costs 3.4–11.7× the residual table's wall time ($T$ 4.9–11.7×, $G$ 3.4–5.5×; $G$ at
  $w = 1/3$ 0.03–0.12×), with 400–750 steps. Its steps per cycle crossed are $10^{-5}$–$10^{-8}$.
- **Where the start error exceeds the tolerance, $K$ resolves the admixture it carries.** From $L_z$'s data at
  $x_s = 10^3$–$10^4$ ($w \ne 1/3$) it costs 42–146 steps per cycle, and 440–4200× the residual.
- **At `tol` = 1e-11, $K$ from $L_z$'s data at $x_s = 10^6$ ($w \ne 1/3$)** took 0.52–1.66 M steps, 3.3–10.4 per
  cycle.
  - **At 1e-10** the same cells took 364–527 steps, except at $w = 1/9$: 63,401 ($T$) and 67,878 ($G$).
  - **Nowhere else.** No other start or $x_s$ does this, at either tolerance.
  - **On production's LambdaCDM** at $k = 10^5$/Mpc ($T$, §6) the same happens from $x_{\rm prod}$: 628,035 steps at
    1e-11 against 464 at 1e-10.
  - **A mechanism is proposed in the log (observation 2) and not established.** An admixture in $y$ appears in
    $p = d\ln\alpha/dt$ multiplied by $2\alpha \approx 2mx$. With an absolute tolerance on $p$, the error controller
    can then elect to resolve it.
- **$K_c$:**
  - $G$ costs 0.08–0.19× the residual table's wall time, with 260 $Q$ evaluations.
  - $T$ costs 7.3–13.2×, almost all of it the 64 failed bisections below $x = 9.4$ (3484 $Q$ evaluations).
  - $K_c$ needs **1–4 Newton steps per interval** wherever $2\omega L \gtrsim 30$.

## 4. $K_c$: conditioning, joins, intervals and the fixed point

**The settings** are fixed in [`terms.md`](exact-phase/terms.md) §1.
- Degree 24 on Chebyshev–Lobatto nodes in $t$.
- The initial partition is one interval per decade of $x$.
- Bisection on failure, to 6 levels.
- An interval is accepted when Newton's update and the residual are $\le$ `tol` and $\alpha$'s last three Chebyshev
  coefficients are $\le$ `tol`.

**The intervals.**
- **$G$:** 10 intervals over 9.14 decades (1.09 per decade), all accepted at the first partition.
- **$T$:** the 7 intervals above $x = 9.415$ (1.03 per decade) are accepted at the first partition. The interval
  $9.415 \to 1$ is not accepted, and its 64 depth-6 sub-intervals are not accepted either.

**The joins.** $\alpha$'s mismatch across a join between accepted intervals is $\le 6.7\times10^{-16}$ for $T$. For $G$
it is $2.0\times10^{-12}$–$2.0\times10^{-11}$, at the join into the last interval.

**The 2θ component** is 2e-18 to 1.5e-17 in every cell, against the amendment's expectation that it would sit at
tolerance.

**Conditioning against $2\omega L$.** This is the same in every $w$ and sector; the per-interval lists are in
[`out/s04_Kc.txt`](exact-phase/out/s04_Kc.txt).

| $2\omega L$ on the interval | condition number of the collocation Jacobian |
|---|---|
| $\ge 3\times10^4$ | 1.000 |
| 2300–3700 | 1.00–1.02 |
| 280–400 | 3.0–6.1 |
| 34–42 | 670–1110 |
| 3.3–4.2 ($G$'s last interval, accepted) | $5.7$–$6.1\times10^8$ |
| 0.003–3 ($T$'s bisected intervals below 9.4, not accepted) | $10^{2}$–$10^{16}$, mostly $10^{13}$–$10^{16}$ |

**Where the solve fails.**
- $x_{\rm cond}$, the largest $x$ at which the solve fails or the condition number passes $10^{12}$, is **9.415 for $T$
  at every $w$**. **For $G$ there is none down to $x = 1$.**
- Without a boundary condition, the collocation operator's near-null space is the linearised $2\theta$ mode. It is
  resolvable by a degree-24 polynomial once $2\omega L$ is small, so **bisection lowers $2\omega L$ and raises the
  condition number**.
- The splitting rule fixed in [`terms.md`](exact-phase/terms.md) therefore cannot rescue $T$'s last interval (the
  log, observation 3).

**The fixed-point variant**, $y_{n+1} = \tfrac12\,{\rm log1p}[\ldots]$:
- **converges** in 1–4 iterations on every interval with $2\omega L \ge 280$;
- **stalls** (its update grew 10 times running, at iteration 17–18) on the intervals with $2\omega L \approx 34$–$42$;
- **leaves the logarithm's domain** in 1–4 iterations on every interval with $2\omega L \lesssim 4$.

It converges on 6 of $T$'s 7 accepted intervals; on 8 of 10 of $G$'s at $w \ne 1/3$; and on 10 of 10 at $w = 1/3$.


## 5. What a real background must supply (§2.5; read-only inspection)

**What each arm reads from `BackgroundModel.functions`.** Read from `WKB_Tk.py` and `WKB_Gk.py` at the dispatch SHA.
$\epsilon$, $\epsilon'$ and $\epsilon''$ are built from `d_lnH_dz`, `d2_lnH_dz2` and `d3_lnH_dz3`.

| arm | $T$ | $G$ |
|---|---|---|
| $L_z$, $\omega$ (`*_omegaEff_sq`) | `Hubble`, `wPerturbations`, `d_wPerturbations_dz`, $\epsilon$, $\epsilon'$ | `Hubble`, $\epsilon$, $\epsilon'$ |
| $L_z$, `dlnM_dz` (`*_d_ln_omegaEff_dz`) | adds `d2_wPerturbations_dz2`, $\epsilon''$ | adds $\epsilon''$ |
| $L_x$, $\omega$ (adds $\{x,z\}$) | adds `d2_wPerturbations_dz2` | adds nothing beyond $L_z$'s $\omega$ |
| $L_x$, `dlnM_dz` (adds $d\{x,z\}/dz$) | adds $w'''$, **which no model supplies**, and $\epsilon''$ | adds $\epsilon''$ |
| $K$, the integration | the same as $L_z$'s $\omega$ | the same as $L_z$'s $\omega$ |
| $K$, started from $L_z$ | adds $L_z$'s `dlnM_dz` inputs, once, at $x_s$ | the same |
| $K$, started from $L_x$ | adds $L_x$'s `dlnM_dz` inputs ($w'''$), once, at $x_s$ | adds $\epsilon''$, once |
| $K_c$ | the same as $L_z$'s $\omega$. Its Schwarzian is taken spectrally from $\alpha$ itself | the same |

**How the two real backgrounds supply them.**

| function | `LambdaCDM` | `LambdaCDM_GenericEOS` (QCD) |
|---|---|---|
| `Hubble`, `wPerturbations` | closed form (cosmology method) | cosmology method, through the $T(z)$ representation |
| `d_lnH_dz` | closed form | quintic spline (`DERIVATIVE_SPLINE_ORDER = 5`) of $\ln H$ over `_build_derivative_fit_grid`, a padded 3× refinement of the source grid. It is segmented at `_cosmology_break_points` and differentiated. It is stored per node and re-splined cubic (`STORED_SAMPLE_SPLINE_ORDER = 3`, segmented) by `_create_functions` |
| `d2_lnH_dz2` | closed form | a quintic spline of the **fitted `d_lnH_dz` samples**, differentiated (stacked), then stored and re-splined cubic |
| `d3_lnH_dz3` | closed form | a quintic spline of the fitted `d2_lnH_dz2` samples (stacked twice), then stored and re-splined cubic |
| `d_wPerturbations_dz` | closed form | quintic spline of `wPerturbations`, differentiated, then stored and re-splined cubic |
| `d2_wPerturbations_dz2` | closed form | quintic spline of the fitted `d_wPerturbations_dz` samples (stacked), then stored and re-splined cubic |
| $w''' $ | **absent** (not in `ModelFunctions`) | **absent** |

**What is known about their conditioning.**
- **`LambdaCDM`:** nothing is recorded against its closed forms.
- **QCD:**
  - `docs/qcd-background-verification.md` §10.4 records that before `qcd-background-audit` prompt 13, the unsegmented
    fit rang at the two genuine steps: $\epsilon$ off by 2.04e-02 at `T_LO` and 1.03e-03 at `T_120_MEV`. It also
    records that "the stacked `d2_lnH_dz2` and `d3_lnH_dz3` amplify what `d_lnH_dz` leaves behind".
  - Prompt 13 segmented both spline sites. After it, $\epsilon$ agrees to 1.9e-09 and 4.1e-09 at the crossings,
    against 3.9e-09 away from them (`prompts/qcd-background-audit/IMPLEMENTATION_STATE.md`, prompt 13).
  - The same record gives `d_wPerturbations_dz` at `EOS_T_LO` as 346 % wrong without the third declared crossing and
    7.8e-04 with it ([`docs/OPEN_ISSUES.md`](../OPEN_ISSUES.md), the `qcd-background-audit` narrative).
  - No record measures `d2_lnH_dz2`, `d3_lnH_dz3` or `d2_wPerturbations_dz2` on QCD after prompt 13. The three
    stacked fields are therefore **not established** to the accuracy $L_x$'s `dlnM_dz` would need there.
  - `[00-perturbation-sound-speed-is-p-over-rho-not-dp-drho]` records that on QCD `wPerturbations` is $p/\rho$, not
    the adiabatic $c_s^2$. That concerns what every arm is given, not how it is differentiated.
- **What the arms need, ranked.** By the table above:
  - $K$ and $K_c$ need from a real background only what production's $L_z$ frequency already reads, which is one
    derivative of $w$ and two of $\ln H$.
  - $L_x$'s frequency needs one more derivative of $w$.
  - $L_x$'s `dlnM_dz` needs $w'''$, which does not exist in the code, and $\epsilon''$, which is the twice-stacked
    spline on QCD.

## 6. Production's own background (§2.6)

**The model.** It is the LambdaCDM model `main.py` builds, assembled without Ray or a store:
- `LambdaCDM(Planck2018)`;
- the version-2 source grid (1778 nodes, $z$ 0.1 to $2.06\times10^{16}$);
- `compute_background._function`;
- a `BackgroundModel` populated through `values_from_payload`, as
  `ComputeTargets/tests/test_background_tau.py`'s `_offline_model` does.

Source: [`out/s05_lcdm.txt`](exact-phase/out/s05_lcdm.txt).

**What ran.** At $k = 10^5$ and $3\times10^8$/Mpc, in each sector, from $x_{\rm prod}$ down to $x = 2$:
- $L_z$;
- $L_x$, whose $\omega$ needs only $w''$ and $\epsilon'$;
- $K$, from $L_z$'s data only, because $L_x$'s start needs $w'''$, which LambdaCDM does not supply;
- $K_c$.

**The phases** are the residual beyond the leading primitive, accumulated from $x_{\rm prod}$. The $L$ arms are
integrated by Gauss–Legendre at 16 and 32 panels per unit $t$, which agree to the last bit.

**There is no exact reference.** Pairwise differences, at $x$ = 1e7 … 2:

| case | $\omega$: $L_z - K$ at $x$ = 400 · 19 · 5 | $\omega$: $L_x - L_z$ (max) | $\omega$: $K_c - K$ (max, $x \ge 2$) | phase: $L_z - K$ at $10^3$ · 19 | phase: $L_x - K$ at $10^5$ · 19 | phase: $K_c - K$ at 19 | phase: $K(10^{-10}) - K(10^{-11})$ |
|---|---|---|---|---|---|---|---|
| $k = 10^5$, $T$ | −5.86e-11 · −1.15e-05 · −2.47e-03 | 4.0e-15 | 4.5e-14 | +8.69e-08 · −7.28e-05 | −1.37e-09 · −7.29e-05 | −1.42e-09 | +1.1e-10 |
| $k = 10^5$, $G$ | −7.31e-13 · −1.32e-12 · −6.64e-11 | 6.7e-16 | 7.3e-13 | +9.62e-09 · +9.58e-09 | −2.24e-09 · −3.55e-09 | −3.54e-09 | +1.35e-09 |
| $k = 3\times10^8$, $T$ | −5.86e-11 · −1.15e-05 · −2.47e-03 | 2.2e-16 | 2.1e-14 | +4.67e-09 · −7.29e-05 | +5.14e-09 · −7.29e-05 | +5.14e-09 | +1.07e-07 |
| $k = 3\times10^8$, $G$ | −3.3e-16 · +4.0e-15 · −2.5e-14 | 0 | 1.2e-14 | +1.32e-09 · +1.32e-09 | +1.40e-09 · +1.32e-09 | +1.32e-09 | −7.9e-09 |

What the differences show:
- **In the hand-over window $L_x$ and $L_z$ coincide on this model, though $w$ is not exactly 1/3 there.**
  - At $k = 10^5$/Mpc ($T$), $1 - 3w$ = 5.1e-05 at $x = 400$ and 2.4e-06 at $x = 19$.
  - Yet $(1+z)^2\{x,z\}$ is only 1.3e-09 and 2.9e-12 at those points, scaling as $(1+z)^{-2}$.
  - **An analytic remark, checked against those numbers** ([`out/s07_lcdm_schwarzian.txt`](exact-phase/out/s07_lcdm_schwarzian.txt)
    agrees with the code to $3\times10^{-4}$ at $x = 400$ and 19, $k = 10^5$): with radiation and matter,
    $x' \propto 1/(s(\Omega_m + \Omega_r s))$. In $u = 1/s$, $x$ is a logarithm of $\Omega_r + \Omega_m u$, so
    $\{x, s\} = \Omega_m^2/(2\Omega_r^2 s^4)$, since $\{1/s, s\} = 0$. The first-order departure from radiation
    cancels in the Schwarzian, and `[14-…]`'s $x^{-2}$ term is second order in $\Omega_m/(\Omega_r s)$ here.
  - So $L_z - K$ in $T$ is the radiation $x^{-4}$ term, $-1.5/x^4$: the same numbers as the constant-$w$ $w = 1/3$
    row.
  - In $G$, within the window, every arm agrees to $1.4\times10^{-12}$ or better.
- **The $x^{-2}$ error of `[14-…]` appears only near $x_{\rm prod}$, towards equality and later.** There $L_z$'s
  accumulated phase departs from the other three arms by $9\times10^{-8}$ rad ($T$, $k = 10^5$), against
  $\le 1.4\times10^{-9}$ for $L_x$ and $K_c$.
- **$K_c$ and $L_x$ agree with each other in accumulated phase to $\le 10^{-12}$ rad** at $x \ge 10^4$. That is
  where $L_x$'s $x^{-4}$ error is below $10^{-15}$.
- **$K$ differs from both** by $1$–$5\times10^{-9}$ rad at its tighter tolerance. Its two tolerances differ by
  $10^{-10}$–$10^{-7}$ rad in phase.
- **$K_c$'s two tolerances give the same solution**, to $\le 2\times10^{-18}$.

The prompt allows $K$ at two tolerances to stand as the reference "only if §2.4 validates it on the constant-$w$
models". On the constant-$w$ models, §2.4's readings validate $K$ from $x_{\rm prod}$ at both tolerances to
$\le 6.9\times10^{-13}$ rad in phase at the hand-over (§2.3). On this model it accumulates more phase error over the longer
span from $x_{\rm prod}$, and the numbers above give it.

## 7. The two tolerances side by side

[`out/s06_readings.txt`](exact-phase/out/s06_readings.txt), last section, lists every reading that differs between
the two tolerances by more than the tighter tolerance's band ($10\times10^{-11}$). There are 32 such readings.

**$K$ (20):**
- 18 are `dlnM_dz` in cells started from $L_z$'s data at $10^3$–$10^4$, where the error is the start's admixture,
  $10^{-9}$–$10^{-6}$. The two tolerances resolve its phase slightly differently there; the difference is $\le 6\%$
  of the error.
- 2 are `dlnM_dz` at $x = 100$, at the $10^{-10}$ level, from $L_x$'s data: $G$ $w = 1/5$ at $10^6$, and $G$
  $w = 1/9$ at $10^4$.
- No $\omega$ reading and no phase reading of $K$ is flagged.

**$K_c$ (12):**
- 9 are nan or inf at $x = 5$ and 2 in $T$, on failed intervals.
- 3 are $G$'s `dlnM_dz` on the last interval, at $x = 5$ and 2: up to $3.8\times10^{-10}$ against
  $1.6\times10^{-10}$.

**Everywhere else** the two tolerances agree to within the tighter band.

## 8. The readings of `terms.md`, as they came out

Each reading's definition is in [`terms.md`](exact-phase/terms.md) §4, and each is given here as it came out, with
no recommendation. The per-cell outcomes are in [`out/s06_readings.txt`](exact-phase/out/s06_readings.txt) and
[`out/s06_readings.json`](exact-phase/out/s06_readings.json).

1. **"$K$ is exact to tolerance at the hand-over."** It holds in 52 of 80 cells (sector × $w$ × start × $x_s$).
   - **Where it holds:**
     - every cell with $x_s = 10^6$ or $x_{\rm prod}$, from either start, in both sectors at every $w$;
     - every cell started from $L_x$'s data at $x_s = 10^4$;
     - the $L_x$-started cells at $10^3$, except $T$ $w = 2/9$ and $T$ $w = 1/9$;
     - $G$ at $w = 1/3$ from every $x_s$;
     - $T$ at $w = 1/3$ from $10^3$ up.
   - **Where it does not:**
     - $T$ $w = 2/9$ and $T$ $w = 1/9$ from $L_x$'s data at $10^3$: at `tol` = 1e-11 the worst ratio of error to band
       is 1.28 and 2.19, while every hand-over error is below $10^{-10}$;
     - every cell at $x_s = 10^2$ except $G$ $w = 1/3$;
     - every $L_z$-started cell at $10^3$ and $10^4$ with $w \ne 1/3$.

     In these the error ratio is $10^2$–$10^7$: it is the start data's error, carried as the admixture.
   - **The supplementary statement** (all hand-over errors below $10^{-7}$) holds in 55 of 80 cells.
2. **"$K$ is selected."**
   - **Overall, it holds in 7 of 32 families.** The seven are $G$ $w = 1/3$ (4 families), and $G$ $w$ = 2/9, 1/5 and
     1/9 from $L_x$'s data at 1e-10.
   - **Part (b), steps per cycle falling strictly with $x_s$, holds in all 32.**
   - **Part (a), admixture $\le \max(\delta_s, B)$, fails in 25.** In every one of the 25 the failure is at the
     single cell $x_s = 10^2$. There the admixture exceeds $\delta_s$ by $4\times10^{-5}$ to $2\times10^{-4}$
     relative: the start error passes into the admixture whole, and the fit puts it a little above.
     - At every larger $x_s$, part (a) holds.
     - In the 7 families that hold, the $10^2$ cell's admixture is at or below $\max(\delta_s, B)$.
3. **"$K$ has a floor in the hand-over window."**
   - **Literally, it holds in the 14 cells at $x_s = 10^2$ that are "never within tolerance".** [`terms.md`](exact-phase/terms.md)
     sets $x_f = x_s$ for such a cell, and $x_s = 100$ lies in the window.
   - **In no cell does $K$ enter the band and then leave it inside $[e^3, e^6]$.**
   - **Where $K$ has a floor above $x = 1$, it is outside the window.** The floors are:
     - 7943 (from $L_z$'s data at $10^4$, 1e-10);
     - 841 and 708 (from $10^3$ at 1e-11: $L_x$'s data, and $L_z$'s at $w = 1/3$, where the two are the same);
     - 707,946 (from $L_z$'s data at $10^6$, 1e-11, $w = 1/9$);
     - $x_s$ itself, $10^3$ or $10^4$, where an $L_z$-started cell is never within tolerance.
4. **"$L_x$ is $O(x^{-4})$."** It holds at every $w$ in both sectors.
   - $|c_2| \le 1.1\times10^{-7}$, against limits of $5.5\times10^{-7}$–$1.6\times10^{-6}$.
   - The slope over 30–300 is −3.998 to −4.003.
   - $G$ at $w = 1/3$ is exact, with no power law.
5. **"$K_c$ is exact to tolerance at the hand-over."** It holds in all 8 cells, at both tolerances. The worst ratio of
   error to band is $3.2\times10^{-4}$. Every hand-over error is $\le 3.2\times10^{-14}$.
6. **"$K_c$'s conditioning floor lies below the hand-over window."** It holds in all 16 cells.
   - $x_{\rm cond} = 9.415$ for $T$ at every $w$ and both tolerances, below $e^3 = 20.1$.
   - For $G$ there is none down to $x = 1$.

## 9. Re-running

From the repository root, at Python 3.13 with the repository's venv:

```bash
PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s01_references.py    # references, x_prod
PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s02_control_and_Lx.py # control, L_x, present cost
PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s03_K.py              # K, all cells (~35 min)
PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s04_Kc.py             # K_c, all cells
PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s05_lcdm.py           # production's LambdaCDM
PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s06_readings.py       # terms.md readings, tables
```

**The review's two cells.** Each command prints the cell's summary lines and writes nothing. Each printed line equals
the corresponding line of the committed output, character for character.

```bash
# K, T, w = 2/9, x_s = 1e6, both starts, both tolerances (8 lines; ~2.5 min): compare with out/s03_K.txt
PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s03_K.py --sector T --w 2/9 --xs 1e6
# K_c, T, w = 2/9, both tolerances (146 lines; ~4 s): compare with out/s04_Kc.txt
PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s04_Kc.py --sector T --w 2/9
```

The printed lines carry no wall times. They reproduced on the laptop at 10:45 UTC, all 8 and all 146 identical to the
committed outputs.
