# The collocation phase's domain: where it can start, and whether it holds to $z = 0.1$

`handover` prompt 17, 2026-12-14. Prompt: [`prompts/handover/17-collocation-domain-and-handover-margin.md`](../../prompts/handover/17-collocation-domain-and-handover-margin.md).
Log: [`prompts/handover/logs/17-collocation-domain-and-handover-margin.md`](../../prompts/handover/logs/17-collocation-domain-and-handover-margin.md).
Records: [`collocation-domain/`](collocation-domain/). The readings were fixed in advance in
[`collocation-domain/terms.md`](collocation-domain/terms.md) (SHA-256 `528720ac…`), and issues found are in
[`collocation-domain/issues.md`](collocation-domain/issues.md).

**What this is.** Prompt 16 ([`EXACT-PHASE-PROTOTYPE.md`](EXACT-PHASE-PROTOTYPE.md)) built $K_c$: the exact
non-oscillatory phase, found by Newton's method on Chebyshev–Lobatto collocation of Kummer's equation, with no boundary
condition. The equation is solved for $y = \ln(\alpha/\alpha_{\rm lead})$ in $t = \ln(1+z)$, where
- $\alpha = d\theta/dt$;
- $\alpha_{\rm lead} = (1+z)\sqrt{A}$, with $A$ production's leading part of $Q$.

Its residual phase $R = \int\alpha_{\rm lead}\,{\rm expm1}(y)\,dt$ takes the place of production's $\rho$. This
prompt measures two things:
- **Part 1, on constant-$w$ stand-ins:** how close to the horizon the solve can start;
- **Part 2, on production's LambdaCDM and QCD backgrounds at production's 50 $k$:** whether it holds from the hand-over
  down to $z = 0.1$, and how large the repair is against production.

**This document recommends nothing.** In particular it says nothing about the hand-over window or the solver's design.
Every table below is copied from [`out/r1_tables.md`](collocation-domain/out/r1_tables.md) or
[`out/r2_tables.md`](collocation-domain/out/r2_tables.md), which `scripts/r1_readings.py` and `scripts/r2_readings.py`
write from the runs' JSON.

**Definitions used throughout.**
- **The tolerances:** `tol` = 1e-10 and 1e-11. The band is $B = 10\,$`tol`, and the phase target is $10^{-9}$ rad
  (terms.md §2).
- **$2\omega L$:** an interval's phase span, twice the phase it covers.
- **$x$:** the sector's own variable. For $T$ it is $x_T = k\tau_s$, with $\tau_s$ the sound horizon; for $G$ it is
  $x_G = k\tau$.
- **The hand-over points:** $x(e^n)$ is $x$ at $n$ e-folds inside the horizon, at $z_{en}$.

## 1. The control

The copies are byte-identical, and the control reproduces prompt 16's cell exactly.

- **The copies.** [`scripts/from_16/`](collocation-domain/scripts/from_16/) holds prompt 16's `ep_common.py`,
  `s01_references.py` and `s04_Kc.py`, copied with `cp -p`. Each has the same SHA-256 as
  `docs/handover/exact-phase/scripts/`: `ea27df8d…`, `bb325e9b…` and `50b47e30…`. They are not `black`-formatted or
  edited.
- **The control** ([`out/c00_control.txt`](collocation-domain/out/c00_control.txt)). It runs the copy of `s04_Kc.py`
  on prompt 16's $K_c$ cell, $T$ at $w = 2/9$ at both tolerances. It prints 146 lines, and all 146 are identical to
  lines 176–321 of `docs/handover/exact-phase/out/s04_Kc.txt`.
- **The solver used here** is [`scripts/kc_solver.py`](collocation-domain/scripts/kc_solver.py): 16's `Interval`, given
  a degree parameter and a segment driver.
  - At degree 24 it equals the copy bit for bit, on all 268 interval attempts of the control cell, in every field
    ([`out/c01_solver_equivalence.txt`](collocation-domain/out/c01_solver_equivalence.txt)).
  - Its Clenshaw–Curtis weights integrate $t^j$ to $1.1\times10^{-16}$ at degrees 24 and 32.

## 2. Part 1: where the solve can start (constant-$w$ stand-ins)

**The set-up** (terms.md §1.1).
- **The cells.** $w$ = 1/3, 2/9, 1/5 and 1/9, sectors $T$ and $G$, degrees 24 and 32, both tolerances.
- **The domain** runs from $x_{\rm top}$ up to $x_{\rm prod}$, the stand-in's equivalent of $z = 0.1$.
- **$x_{\rm top}$** is one of 2, 4, 6, 8, 9.4, 10, 11.6, 13, 15, 18, 20 and 25, plus $x_T(e^3)$ and $x_G(e^3)$ at that
  $w$.
- **The top interval** is $[x_{\rm top}, x_{\rm top} + \Lambda/2]$ in $x$, at nominal $2\omega L = \Lambda$ = 10, 30,
  100, 300 or 1000. It is never bisected.
- **The rest** is one interval per decade of $x$, bisected to at most 6 levels, as prompt 16's.
- **Size of the run.** 2240 cells, in 7.7 s ([`out/p1_domain.txt`](collocation-domain/out/p1_domain.txt)).
- **Below the top interval** every interval was accepted, in every cell.

### 2.1 Production's hand-over points on the stand-ins

| $w$ | $x_T(e^3)$ | $x_T(e^3)+2\pi$ | $x_T(e^4)$ | $x_T(e^6)$ | $x_G(e^3)$ | $x_G(e^3)+2\pi$ | $x_G(e^4)$ | $x_G(e^6)$ |
|---|---|---|---|---|---|---|---|---|
| 1/3 | 11.5964 | 17.8796 | 31.522 | 232.92 | 20.0855 | 26.3687 | 54.598 | 403.43 |
| 2/9 | 11.3621 | 17.6453 | 30.885 | 228.21 | 24.1026 | 30.3858 | 65.518 | 484.11 |
| 1/5 | 11.2282 | 17.5113 | 30.521 | 225.52 | 25.1069 | 31.3901 | 68.248 | 504.29 |
| 1/9 | 10.0428 | 16.3260 | 27.299 | 201.71 | 30.1283 | 36.4115 | 81.897 | 605.14 |

### 2.2 The top interval: actual phase span, conditioning, acceptance

From nominal 30 up, the actual span $2\int\alpha\,dt$ is within 5% of the nominal $\Lambda$ (column 4). At 10 it is
9.1–12.7 at degree 24. $2\min(\alpha)L$ is smaller, since $\alpha$ grows across a long interval.

| sector | nominal $2\omega L$ | degree | actual $2\int\alpha dt$ (range) | $2\min(\alpha)L$ (range) | cond (min–max) | accepted (of cells, both tol) | Newton steps (accepted) |
|---|---|---|---|---|---|---|---|
| T | 10 | 24 | 9.079–12.73 | 0.4864–9.233 | 1.09e+05–1.76e+15 | 0/112 | — |
| T | 10 | 32 | 8.78–inf | 0–9.235 | 6.78e+04–7.43e+55 | 0/112 | — |
| T | 30 | 24 | 28.47–29.97 | 5.388–24.3 | 9.65e+04–5.89e+05 | 112/112 | 2, 3, 4, 5 |
| T | 30 | 32 | 28.48–29.97 | 5.395–24.3 | 8.04e+06–1.49e+10 | 95/112 | 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 14, 16, 17, 27, 28, 29 |
| T | 100 | 24 | 98.32–99.95 | 8.203–58.82 | 3.31e+02–1.09e+04 | 112/112 | 2, 3, 4, 5 |
| T | 100 | 32 | 98.32–99.95 | 8.203–58.82 | 1.65e+03–4.66e+04 | 112/112 | 2, 3, 4, 5 |
| T | 300 | 24 | 298.3–299.9 | 10.9–107.5 | 6.22e+01–4.84e+03 | 111/112 | 2, 3, 4, 5 |
| T | 300 | 32 | 298.3–299.9 | 10.9–107.5 | 2.98e+02–1.99e+04 | 112/112 | 2, 3, 4, 5 |
| T | 1000 | 24 | 998.3–999.9 | 13.91–172.4 | 1.80e+01–2.62e+03 | 111/112 | 2, 3, 4 |
| T | 1000 | 32 | 998.3–999.9 | 13.91–172.4 | 8.30e+01–1.13e+04 | 112/112 | 2, 3, 4, 5 |
| G | 10 | 24 | 9.761–10 | 4.636–9.248 | 2.54e+12–1.12e+15 | 1/112 | 2 |
| G | 10 | 32 | 9.761–10.03 | 4.635–9.245 | 2.05e+13–2.41e+17 | 0/112 | — |
| G | 30 | 24 | 29.7–30 | 7.919–24.34 | 8.26e+04–5.78e+05 | 112/112 | 1, 3, 4 |
| G | 30 | 32 | 29.7–30 | 7.919–24.34 | 1.59e+07–1.46e+10 | 112/112 | 1, 2, 3, 4, 5, 6, 8, 11, 12 |
| G | 100 | 24 | 99.67–100 | 12.06–58.92 | 3.31e+02–9.63e+03 | 112/112 | 1, 3, 4 |
| G | 100 | 32 | 99.67–100 | 12.06–58.92 | 1.65e+03–4.05e+04 | 112/112 | 1, 3, 4 |
| G | 300 | 24 | 299.7–300 | 16.03–107.7 | 6.19e+01–4.30e+03 | 112/112 | 1, 3, 4 |
| G | 300 | 32 | 299.7–300 | 16.03–107.7 | 2.97e+02–1.89e+04 | 112/112 | 1, 3, 4 |
| G | 1000 | 24 | 999.7–1000 | 20.45–172.7 | 1.80e+01–2.27e+03 | 112/112 | 1, 3, 4 |
| G | 1000 | 32 | 999.7–1000 | 20.45–172.7 | 8.27e+01–9.59e+03 | 112/112 | 1, 3, 4 |

**At nominal 10 the top interval is accepted in 1 of 224 degree-24 cells:** $G$, $w = 1/3$, $x_{\rm top} = 2$,
`tol` 1e-10. The condition number there is $10^{5}$–$10^{15}$.

**From 30 up every top interval is accepted at degree 24, with two exceptions.** One is at 300 and one at 1000, both
$T$, $w = 1/9$, $x_{\rm top} = 2$, `tol` 1e-11. In each, Newton converged, and the trailing coefficients were
$1.04\times10^{-11}$ and $1.39\times10^{-11}$, just above `tol`.

**Degree 32 is worse conditioned than 24 at the same span.** At 30 its condition number is $10^7$–$10^{10}$, and 17 of
112 $T$ cells are not accepted.

### 2.3 The floor, against the top interval's $2\omega L$

The floor $x_f$ is the smallest listed $x_{\rm top}$ such that it and every larger listed $x_{\rm top}$ are within
tolerance at $x_{\rm top}$: $|e_\alpha| \le B$ and $|$`dlnM_dz` error$| \le B$. Each cell reads degree 24 · degree 32,
and within each, `1e-10` / `1e-11`.

**Sector $T$:**

| $w$ | $2\omega L$ = 10 | $2\omega L$ = 30 | $2\omega L$ = 100 | $2\omega L$ = 300 | $2\omega L$ = 1000 |
|---|---|---|---|---|---|
| 1/3 | none in the list / none in the list · none in the list / none in the list | 2 / 2 · none in the list / none in the list | 2 / 2 · 2 / 2 | 2 / 2 · 2 / 2 | 2 / 2 · 2 / 2 |
| 2/9 | none in the list / none in the list · none in the list / none in the list | 2 / 2 · none in the list / none in the list | 2 / 2 · 2 / 2 | 2 / 2 · 2 / 2 | 2 / 4 · 2 / 2 |
| 1/5 | none in the list / none in the list · none in the list / none in the list | 2 / 2 · 25.11 / none in the list | 2 / 2 · 2 / 2 | 2 / 4 · 2 / 2 | 2 / 4 · 2 / 2 |
| 1/9 | none in the list / none in the list · none in the list / none in the list | 2 / 2 · none in the list / none in the list | 2 / 2 · 2 / 2 | 2 / 4 · 2 / 2 | 2 / 4 · 2 / 2 |

**Sector $G$:**

| $w$ | $2\omega L$ = 10 | $2\omega L$ = 30 | $2\omega L$ = 100 | $2\omega L$ = 300 | $2\omega L$ = 1000 |
|---|---|---|---|---|---|
| 1/3 | none in the list / none in the list · none in the list / none in the list | 2 / 2 · none in the list / none in the list | 2 / 2 · 2 / 2 | 2 / 2 · 2 / 2 | 2 / 2 · 2 / 2 |
| 2/9 | none in the list / none in the list · none in the list / none in the list | 2 / 2 · none in the list / none in the list | 2 / 2 · 2 / 2 | 2 / 2 · 2 / 2 | 2 / 2 · 2 / 2 |
| 1/5 | none in the list / none in the list · none in the list / none in the list | 2 / 2 · none in the list / none in the list | 2 / 2 · 2 / 2 | 2 / 2 · 2 / 2 | 2 / 2 · 2 / 2 |
| 1/9 | none in the list / none in the list · none in the list / none in the list | 2 / 2 · none in the list / none in the list | 2 / 2 · 2 / 2 | 2 / 2 · 2 / 2 | 2 / 2 · 2 / 2 |

**What the tables say.**
- **At degree 24 with $2\omega L \ge 30$, the floor is the list's bottom, $x_{\rm top} = 2$, in both sectors, at every
  $w$ and at 1e-10.**
- **The exceptions are at 1e-11.** At $2\omega L$ = 300 and 1000 the floor is 4 for $T$ at $w$ = 2/9 (1000 only), 1/5
  and 1/9. There the single degree-24 top interval, from $x = 2$ to 152 or 502, has an error at $x = 2$ above
  $B = 10^{-10}$: `dlnM_dz` $1.07\times10^{-10}$ to $1.9\times10^{-10}$ where it was accepted, and up to
  $7.1\times10^{-10}$ at $w = 1/9$, where it was not.
- **At $2\omega L = 10$ there is no floor in the list.**

**The turning point.**
- **None of the 2240 top intervals contains one.** The minimum over every top-interval node of $Q_z$, and of
  $Q_x \propto Q_z - \tfrac12\{x,z\}$, is positive (§3.1 of terms.md; $+1.3\times10^{-32}$ and $+1.2\times10^{-32}$ in
  the code's $z$ units).
- **Where it is.** $T$'s turning point lies at $x \approx 1.6$–$1.8$ (prompt 16), below the list's lowest
  $x_{\rm top}$, 2. So it does not bear on the floor in the range listed.
- **Prompt 16's unaccepted interval ran $9.415 \to 1$**, across the turning point. Here no top interval reaches below
  $x = 2$.

### 2.4 The error at production's hand-over points

**$T$, with $x_{\rm top} = x_T(e^3)$.** Each cell gives $e_\alpha$ · `dlnM_dz` error · $E(x_{\rm prod})$ in rad, at
`1e-10` / `1e-11`:

| $w$ | $x_{\rm top}$ | $2\omega L$ = 10 | $2\omega L$ = 30 | $2\omega L$ = 100 | $2\omega L$ = 300 | $2\omega L$ = 1000 |
|---|---|---|---|---|---|---|
| 1/3 | 11.5964 | -8.1e-06 · +1.1e-04 · -2.0e-05 (top not acc.) / -8.1e-06 · +1.1e-04 · -2.0e-05 (top not acc.) | -2.5e-14 · +2.7e-13 · -3.5e-14 / -2.5e-14 · +2.7e-13 · -3.5e-14 | -5.9e-16 · -2.0e-15 · +2.4e-16 / -5.9e-16 · -2.0e-15 · +2.4e-16 | +4.0e-16 · -1.6e-15 · +1.4e-16 / +4.0e-16 · -1.6e-15 · +1.4e-16 | +4.5e-18 · +3.8e-15 · -3.7e-16 / +4.5e-18 · +3.8e-15 · -3.7e-16 |
| 2/9 | 11.3621 | +5.1e-06 · +1.9e-05 · -2.3e-06 (top not acc.) / +5.1e-06 · +1.9e-05 · -2.3e-06 (top not acc.) | +7.9e-15 · -1.9e-13 · +2.2e-14 / +7.9e-15 · -1.9e-13 · +2.2e-14 | -5.4e-16 · +4.1e-15 · -3.3e-16 / -5.4e-16 · +4.1e-15 · -3.3e-16 | -3.9e-16 · -5.1e-15 · +7.9e-16 / -3.9e-16 · -5.1e-15 · +7.9e-16 | +5.1e-16 · -8.6e-16 · +4.3e-16 / +5.1e-16 · -8.6e-16 · +4.9e-16 |
| 1/5 | 11.2282 | +6.9e-06 · -4.6e-05 · +1.0e-05 (top not acc.) / +6.9e-06 · -4.6e-05 · +1.0e-05 (top not acc.) | +5.4e-15 · +1.0e-13 · -7.7e-15 / +5.4e-15 · +1.0e-13 · -7.7e-15 | -1.5e-15 · +6.4e-16 · -8.3e-17 / -1.5e-15 · +6.4e-16 · -8.3e-17 | +9.3e-16 · -9.9e-17 · +5.6e-17 / +9.3e-16 · -9.9e-17 · +5.6e-17 | -2.8e-16 · +8.9e-16 · +5.6e-17 / -2.8e-16 · +8.9e-16 · +5.6e-17 |
| 1/9 | 10.0428 | +4.6e-05 · +1.5e-04 · -2.7e-05 (top not acc.) / +4.6e-05 · +1.5e-04 · -2.7e-05 (top not acc.) | -2.3e-15 · -6.1e-14 · +6.5e-15 / -2.3e-15 · -6.1e-14 · +6.5e-15 | +6.1e-16 · +3.1e-16 · +9.2e-16 / +6.1e-16 · +3.1e-16 · +9.2e-16 | -8.5e-16 · -2.1e-15 · -5.6e-16 / -8.5e-16 · -2.1e-15 · -5.3e-16 | -7.3e-16 · -1.4e-15 · +1.1e-16 / -7.3e-16 · -1.4e-15 · +1.1e-16 |

**$G$, with $x_{\rm top} = x_G(e^3)$:**

| $w$ | $x_{\rm top}$ | $2\omega L$ = 10 | $2\omega L$ = 30 | $2\omega L$ = 100 | $2\omega L$ = 300 | $2\omega L$ = 1000 |
|---|---|---|---|---|---|---|
| 1/3 | 20.0855 | +1.1e-06 · +2.2e-04 · -9.9e-06 (top not acc.) / +1.1e-06 · +2.2e-04 · -9.9e-06 (top not acc.) | -1.4e-13 · -3.1e-13 · -6.2e-14 / -1.4e-13 · -3.1e-13 · -6.2e-14 | +5.6e-16 · +8.0e-15 · -2.1e-16 / +5.6e-16 · +8.0e-15 · -2.1e-16 | +9.7e-16 · -3.9e-16 · -3.8e-18 / +9.7e-16 · -3.9e-16 · -3.8e-18 | +5.6e-16 · -1.1e-14 · +2.7e-16 / +5.6e-16 · -1.1e-14 · +2.7e-16 |
| 2/9 | 24.1026 | -6.3e-04 · +4.8e-03 · -3.7e-04 (top not acc.) / -6.3e-04 · +4.8e-03 · -3.7e-04 (top not acc.) | -4.9e-14 · -2.3e-12 · +2.0e-14 / -4.9e-14 · -2.3e-12 · +2.0e-14 | +7.1e-16 · +5.3e-15 · -4.8e-16 / +7.1e-16 · +5.3e-15 · -4.6e-16 | +9.3e-16 · +1.9e-15 · -1.8e-17 / +9.3e-16 · +1.9e-15 · -1.8e-17 | -7.7e-17 · +9.6e-15 · -1.2e-16 / -7.7e-17 · +9.6e-15 · -9.8e-17 |
| 1/5 | 25.1069 | -6.1e-04 · +4.7e-03 · -3.6e-04 (top not acc.) / -6.1e-04 · +4.7e-03 · -3.6e-04 (top not acc.) | +4.1e-14 · -4.8e-13 · +2.9e-14 / +4.1e-14 · -4.8e-13 · +2.9e-14 | -8.7e-18 · -3.3e-15 · -1.9e-16 / -8.7e-18 · -3.3e-15 · -1.7e-16 | +3.1e-16 · -7.8e-15 · +1.8e-16 / +3.1e-16 · -7.8e-15 · +1.8e-16 | -8.7e-18 · +1.8e-15 · -2.0e-16 / -8.7e-18 · +1.8e-15 · -1.7e-16 |
| 1/9 | 30.1283 | +2.1e-05 · +4.9e-04 · -1.3e-05 (top not acc.) / +2.1e-05 · +4.9e-04 · -1.3e-05 (top not acc.) | -9.9e-16 · +2.0e-12 · -3.6e-14 / -9.9e-16 · +2.0e-12 · -3.6e-14 | -3.1e-17 · -1.3e-14 · +1.4e-16 / -3.1e-17 · -1.3e-14 · +2.6e-16 | +2.1e-16 · -1.6e-14 · +4.4e-16 / +2.1e-16 · -1.6e-14 · +4.4e-16 | -1.5e-16 · -5.7e-15 · +1.2e-16 / -1.5e-16 · -5.7e-15 · +1.2e-16 |

From $2\omega L = 30$ up, every error at the hand-over is at most $3\times10^{-12}$, and the phase to $x_{\rm prod}$ is
at most $7\times10^{-14}$ rad. At 10 the top interval is not accepted, and the errors are $10^{-6}$–$5\times10^{-3}$.

### 2.5 Reading 1, per nominal $2\omega L$

The cells are those with $x_{\rm top}$ from $x(e^3)$ to one cycle below it, $x(e^3) + 2\pi$. The worst ratio is the
largest of $|e_\alpha|/B$ and $|$`dlnM_dz` error$|/B$ at $1$, $1.5$ and $2\,x_{\rm top}$, and of $|E|/10^{-9}$ at
$1.5$, $2$ and $10\,x_{\rm top}$ and at $x_{\rm prod}$.

| sector | degree | $2\omega L$ | holds | cells holding | worst error/band |
|---|---|---|---|---|---|
| T | 24 | 10 | False | 0/32 | 1.85e+06 |
| T | 24 | 30 | True | 32/32 | 0.00502 |
| T | 24 | 100 | True | 32/32 | 0.000123 |
| T | 24 | 300 | True | 32/32 | 5.96e-05 |
| T | 24 | 1000 | True | 32/32 | 5.25e-05 |
| T | 32 | 10 | False | 0/32 | 7.11e+08 |
| T | 32 | 30 | False | 14/32 | 14.4 |
| T | 32 | 100 | True | 32/32 | 6.67e-05 |
| T | 32 | 300 | True | 32/32 | 9.26e-05 |
| T | 32 | 1000 | True | 32/32 | 6.54e-05 |
| G | 24 | 10 | False | 0/12 | 5.31e+07 |
| G | 24 | 30 | True | 12/12 | 0.0477 |
| G | 24 | 100 | True | 12/12 | 0.000156 |
| G | 24 | 300 | True | 12/12 | 0.00019 |
| G | 24 | 1000 | True | 12/12 | 0.000106 |
| G | 32 | 10 | False | 0/12 | 3.27e+08 |
| G | 32 | 30 | False | 0/12 | 300 |
| G | 32 | 100 | True | 12/12 | 0.000529 |
| G | 32 | 300 | True | 12/12 | 0.000147 |
| G | 32 | 1000 | True | 12/12 | 0.000208 |

## 3. Part 2's hand-over facts

**The set-up** (terms.md §1.2).
- **The backgrounds.** Both are built without Ray or a store, by `test_background_tau._offline_model`'s route:
  `compute_background`'s undecorated function, then `BackgroundModel.values_from_payload`.
  - **LambdaCDM(Planck2018)** is on its version-2 source grid: 1778 nodes, $z$ = 0.1 to $2.06\times10^{16}$.
  - **QCD_Cosmology(Planck2018, `max_z` = 1e20)** is built as `config/model_list.py` and `main.py` build it, on the
    version-2 grid at its own anchor `PRODUCTION_Z_INIT_QCD`: 2034 nodes, $z$ = 0.1 to $3.30\times10^{16}$.
- **The $k$.** All 50 of production's $k$, `logspace` from $10^5$ to $3\times10^8$/Mpc.
- **$T$'s stop** is production's own, from `numeric_with_phase_cut`'s undecorated function, set up as `main.py` sets
  it up for the $T$ numeric integration: the search window $[z_{e3}, z_{e6}]$, the first maximum below $z_{e3}$, and
  the same tolerances and break-point kind.
- **$G$'s stop** is estimated one cycle below $z_{e3}$, at $x_G = x_G(e^3) + 2\pi$. Production's $G$ numeric
  integration starts at each source redshift, so it has no single stop per $k$.

**On LambdaCDM the facts do not depend on $k$** to the figures shown:
- $x_T(e^3) = 11.5964$ and $x_G(e^3) = 20.0855$;
- $T$'s stop is at $x_T = 15.5146$ ($x_G = 26.872$), with $1 - 3c_s^2$ from $6.6\times10^{-10}$ to
  $1.97\times10^{-6}$;
- $G$'s estimated stop is at $x_G = 26.3687$.

**On QCD:**
- $x_T(e^3)$ runs from 11.603 to 11.742, and $x_G(e^3)$ from 20.17 to 22.35;
- $T$'s stop is at $x_T$ = 15.515–15.732 ($x_G$ = 26.89–29.63);
- $1 - 3w$ at the stop runs from $-7.2\times10^{-4}$ to $0.248$.

On both models $c_s^2 = w$ at every stop, to $1.1\times10^{-16}$. The full per-$k$ table, with $z$, $x_T$ and $x_G$ at
$z_{e3}$, $z_{e4}$ and $z_{e6}$, is in [`out/r2_tables.md`](collocation-domain/out/r2_tables.md).

**QCD, per $k$.** The last column is $\ln(k/aH)$ at each of QCD's three break points ($z = 4.25\times10^7$,
$1.19\times10^{10}$, $8.64\times10^{11}$): positive means inside the horizon.

| $k$ /Mpc | $T$ stop $z$ | $x_T$ | $x_G$ | $1-3c_s^2$ | $G$ stop $z$ | $x_G$ | $1-3w$ | e-folds inside at the break points |
|---|---|---|---|---|---|---|---|---|
| 1.000e+05 | 1.8751e+09 | 15.5156 | 26.8854 | -7.164e-04 | 1.8985e+09 | 26.5587 | -7.164e-04 | +6.99 +1.45 -2.76 |
| 1.178e+05 | 2.2121e+09 | 15.5154 | 26.8890 | -7.167e-04 | 2.2429e+09 | 26.5234 | -7.167e-04 | +7.16 +1.62 -2.59 |
| 1.387e+05 | 2.6085e+09 | 15.5154 | 26.8934 | -7.169e-04 | 2.6479e+09 | 26.4967 | -7.169e-04 | +7.32 +1.78 -2.43 |
| 1.633e+05 | 3.0750e+09 | 15.5153 | 26.8986 | -7.171e-04 | 3.1243e+09 | 26.4777 | -7.172e-04 | +7.48 +1.94 -2.27 |
| 1.922e+05 | 3.6239e+09 | 15.5154 | 26.9049 | -7.173e-04 | 3.6845e+09 | 26.4653 | -7.173e-04 | +7.65 +2.11 -2.10 |
| 2.264e+05 | 4.2699e+09 | 15.5156 | 26.9125 | -7.175e-04 | 4.3436e+09 | 26.4585 | -7.175e-04 | +7.81 +2.27 -1.94 |
| 2.665e+05 | 5.0302e+09 | 15.5159 | 26.9216 | -7.176e-04 | 5.1191e+09 | 26.4566 | -7.177e-04 | +7.97 +2.43 -1.78 |
| 3.139e+05 | 5.9251e+09 | 15.5164 | 26.9325 | -7.178e-04 | 6.0316e+09 | 26.4589 | -7.178e-04 | +8.14 +2.60 -1.61 |
| 3.696e+05 | 6.9783e+09 | 15.5172 | 26.9459 | -7.179e-04 | 7.1057e+09 | 26.4651 | -7.179e-04 | +8.30 +2.76 -1.45 |
| 4.352e+05 | 8.2179e+09 | 15.5187 | 26.9624 | -7.179e-04 | 8.3699e+09 | 26.4751 | -7.180e-04 | +8.46 +2.92 -1.29 |
| 5.124e+05 | 9.6765e+09 | 15.5212 | 26.9833 | -7.180e-04 | 9.8581e+09 | 26.4887 | -7.180e-04 | +8.63 +3.09 -1.12 |
| 6.034e+05 | 1.1392e+10 | 15.5253 | 27.0098 | -7.181e-04 | 1.1610e+10 | 26.5062 | -7.181e-04 | +8.79 +3.25 -0.96 |
| 7.105e+05 | 1.3410e+10 | 15.5315 | 27.0435 | -7.249e-04 | 1.3673e+10 | 26.5279 | -7.255e-04 | +8.95 +3.41 -0.80 |
| 8.366e+05 | 1.5783e+10 | 15.5402 | 27.0854 | -7.246e-04 | 1.6101e+10 | 26.5541 | -7.238e-04 | +9.12 +3.58 -0.63 |
| 9.851e+05 | 1.8573e+10 | 15.5509 | 27.1356 | -7.119e-04 | 1.8961e+10 | 26.5856 | -7.095e-04 | +9.28 +3.74 -0.47 |
| 1.160e+06 | 2.1855e+10 | 15.5623 | 27.1927 | -6.880e-04 | 2.2327e+10 | 26.6230 | -6.841e-04 | +9.44 +3.90 -0.31 |
| 1.366e+06 | 2.5719e+10 | 15.5727 | 27.2546 | -6.554e-04 | 2.6292e+10 | 26.6674 | -6.505e-04 | +9.61 +4.07 -0.14 |
| 1.608e+06 | 3.0270e+10 | 15.5806 | 27.3198 | -6.171e-04 | 3.0959e+10 | 26.7199 | -6.115e-04 | +9.77 +4.23 +0.02 |
| 1.894e+06 | 3.5635e+10 | 15.5853 | 27.3885 | -5.746e-04 | 3.6455e+10 | 26.7817 | -5.682e-04 | +9.93 +4.39 +0.18 |
| 2.230e+06 | 4.1959e+10 | 15.5872 | 27.4631 | -5.187e-04 | 4.2928e+10 | 26.8542 | -5.075e-04 | +10.10 +4.56 +0.35 |
| 2.626e+06 | 4.9409e+10 | 15.5878 | 27.5479 | -3.842e-04 | 5.0551e+10 | 26.9384 | -3.486e-04 | +10.26 +4.72 +0.51 |
| 3.092e+06 | 5.8182e+10 | 15.5893 | 27.6483 | +8.406e-05 | 5.9538e+10 | 27.0337 | +2.085e-04 | +10.42 +4.88 +0.68 |
| 3.640e+06 | 6.8505e+10 | 15.5937 | 27.7692 | +1.549e-03 | 7.0148e+10 | 27.1375 | +1.908e-03 | +10.59 +5.05 +0.84 |
| 4.287e+06 | 8.0651e+10 | 15.6033 | 27.9134 | +5.169e-03 | 8.2700e+10 | 27.2445 | +6.003e-03 | +10.75 +5.21 +1.00 |
| 5.048e+06 | 9.4951e+10 | 15.6197 | 28.0795 | +1.222e-02 | 9.7593e+10 | 27.3480 | +1.380e-02 | +10.91 +5.37 +1.17 |
| 5.943e+06 | 1.1182e+11 | 15.6433 | 28.2608 | +2.325e-02 | 1.1531e+11 | 27.4423 | +2.572e-02 | +11.08 +5.54 +1.33 |
| 6.998e+06 | 1.3178e+11 | 15.6728 | 28.4458 | +3.744e-02 | 1.3642e+11 | 27.5249 | +4.063e-02 | +11.24 +5.70 +1.49 |
| 8.241e+06 | 1.5550e+11 | 15.7033 | 28.6186 | +5.270e-02 | 1.6157e+11 | 27.5979 | +5.610e-02 | +11.40 +5.86 +1.66 |
| 9.703e+06 | 1.8383e+11 | 15.7263 | 28.7609 | +6.657e-02 | 1.9153e+11 | 27.6671 | +6.949e-02 | +11.57 +6.03 +1.82 |
| 1.143e+07 | 2.1782e+11 | 15.7319 | 28.8569 | +7.699e-02 | 2.2713e+11 | 27.7410 | +7.886e-02 | +11.73 +6.19 +1.98 |
| 1.345e+07 | 2.5868e+11 | 15.7156 | 28.9066 | +8.281e-02 | 2.6937e+11 | 27.8288 | +8.349e-02 | +11.89 +6.35 +2.15 |
| 1.584e+07 | 3.0759e+11 | 15.6872 | 28.9385 | +8.402e-02 | 3.1938e+11 | 27.9381 | +8.377e-02 | +12.06 +6.52 +2.31 |
| 1.865e+07 | 3.6593e+11 | 15.6522 | 28.9748 | +8.180e-02 | 3.7857e+11 | 28.0731 | +8.115e-02 | +12.22 +6.68 +2.47 |
| 2.197e+07 | 4.3529e+11 | 15.6172 | 29.0374 | +7.849e-02 | 4.4872e+11 | 28.2317 | +7.803e-02 | +12.38 +6.84 +2.64 |
| 2.586e+07 | 5.1695e+11 | 15.6059 | 29.1718 | +7.753e-02 | 5.3216e+11 | 28.4040 | +7.789e-02 | +12.55 +7.01 +2.80 |
| 3.045e+07 | 6.1401e+11 | 15.5989 | 29.3363 | +8.321e-02 | 6.3191e+11 | 28.5768 | +8.512e-02 | +12.71 +7.17 +2.96 |
| 3.586e+07 | 7.3028e+11 | 15.5913 | 29.5013 | +1.004e-01 | 7.5474e+11 | 28.6343 | +1.054e-01 | +12.87 +7.33 +3.13 |
| 4.223e+07 | 8.7153e+11 | 15.5775 | 29.6135 | +1.376e-01 | 9.1094e+11 | 28.4600 | +1.477e-01 | +13.04 +7.50 +3.29 |
| 4.972e+07 | 1.0446e+12 | 15.5675 | 29.6328 | +1.785e-01 | 1.1031e+12 | 28.2130 | +1.901e-01 | +13.20 +7.66 +3.45 |
| 5.855e+07 | 1.2563e+12 | 15.5587 | 29.5341 | +2.157e-01 | 1.3335e+12 | 27.9739 | +2.258e-01 | +13.36 +7.82 +3.62 |
| 6.894e+07 | 1.5150e+12 | 15.5512 | 29.3103 | +2.425e-01 | 1.6080e+12 | 27.7478 | +2.470e-01 | +13.53 +7.99 +3.78 |
| 8.118e+07 | 1.8300e+12 | 15.5458 | 28.9910 | +2.482e-01 | 1.9342e+12 | 27.5362 | +2.448e-01 | +13.69 +8.15 +3.94 |
| 9.558e+07 | 2.2084e+12 | 15.5424 | 28.6459 | +2.286e-01 | 2.3196e+12 | 27.3546 | +2.204e-01 | +13.85 +8.31 +4.11 |
| 1.126e+08 | 2.6566e+12 | 15.5394 | 28.3396 | +1.946e-01 | 2.7731e+12 | 27.2093 | +1.862e-01 | +14.02 +8.48 +4.27 |
| 1.325e+08 | 3.1833e+12 | 15.5364 | 28.0958 | +1.602e-01 | 3.3065e+12 | 27.0952 | +1.536e-01 | +14.18 +8.64 +4.43 |
| 1.561e+08 | 3.8017e+12 | 15.5332 | 27.9085 | +1.318e-01 | 3.9342e+12 | 27.0042 | +1.271e-01 | +14.34 +8.81 +4.60 |
| 1.838e+08 | 4.5285e+12 | 15.5301 | 27.7634 | +1.101e-01 | 4.6737e+12 | 26.9295 | +1.068e-01 | +14.51 +8.97 +4.76 |
| 2.164e+08 | 5.3841e+12 | 15.5271 | 27.6481 | +9.383e-02 | 5.5457e+12 | 26.8662 | +9.146e-02 | +14.67 +9.13 +4.92 |
| 2.548e+08 | 6.3924e+12 | 15.5244 | 27.5533 | +8.142e-02 | 6.5741e+12 | 26.8113 | +7.967e-02 | +14.84 +9.30 +5.09 |
| 3.000e+08 | 7.5812e+12 | 15.5221 | 27.4732 | +7.170e-02 | 7.7873e+12 | 26.7627 | +7.035e-02 | +15.00 +9.46 +5.25 |

## 4. Part 2's accuracy

### 4.1 Where $K_c$ did not solve the domain

**On LambdaCDM every interval of every solve was accepted.** On QCD, 260 of 800 solves have intervals that were not:
50 $k$, two sectors, two $z_{\rm top}$, two degrees, two tolerances. The table counts them per solve.

$x$ is the sector's own ($x_T$ or $x_G$). The top segment runs from $x(z_{\rm top})$ to the nearest break point; its phase span is about $2(x_{\rm bp} - x_{\rm top})$.

| model | sector | $z_{\rm top}$ | solve | $k$ with failures | of | failed $x$, lowest–highest | stop's interval failed at |
|---|---|---|---|---|---|---|---|
| LambdaCDM | T | e3 | 24:1e-10 | 0 | 50 | — | — |
| LambdaCDM | T | e3 | 24:1e-11 | 0 | 50 | — | — |
| LambdaCDM | T | e3 | 32:1e-10 | 0 | 50 | — | — |
| LambdaCDM | T | e3 | 32:1e-11 | 0 | 50 | — | — |
| LambdaCDM | T | e2 | 24:1e-10 | 0 | 50 | — | — |
| LambdaCDM | T | e2 | 24:1e-11 | 0 | 50 | — | — |
| LambdaCDM | T | e2 | 32:1e-10 | 0 | 50 | — | — |
| LambdaCDM | T | e2 | 32:1e-11 | 0 | 50 | — | — |
| LambdaCDM | G | e3 | 24:1e-10 | 0 | 50 | — | — |
| LambdaCDM | G | e3 | 24:1e-11 | 0 | 50 | — | — |
| LambdaCDM | G | e3 | 32:1e-10 | 0 | 50 | — | — |
| LambdaCDM | G | e3 | 32:1e-11 | 0 | 50 | — | — |
| LambdaCDM | G | e2 | 24:1e-10 | 0 | 50 | — | — |
| LambdaCDM | G | e2 | 24:1e-11 | 0 | 50 | — | — |
| LambdaCDM | G | e2 | 32:1e-10 | 0 | 50 | — | — |
| LambdaCDM | G | e2 | 32:1e-11 | 0 | 50 | — | — |
| QCD | T | e3 | 24:1e-10 | 12 | 50 | 11.6–41.02 | 7 $k$ |
| QCD | T | e3 | 24:1e-11 | 15 | 50 | 11.6–68.29 | 10 $k$ |
| QCD | T | e3 | 32:1e-10 | 12 | 50 | 11.6–41.83 | 9 $k$ |
| QCD | T | e3 | 32:1e-11 | 17 | 50 | 11.6–63.23 | 12 $k$ |
| QCD | T | e2 | 24:1e-10 | 22 | 50 | 4.269–49.26 | 5 $k$ |
| QCD | T | e2 | 24:1e-11 | 31 | 50 | 4.269–80.42 | 14 $k$ |
| QCD | T | e2 | 32:1e-10 | 25 | 50 | 4.269–31.6 | 6 $k$ |
| QCD | T | e2 | 32:1e-11 | 31 | 50 | 4.269–67.23 | 17 $k$ |
| QCD | G | e3 | 24:1e-10 | 6 | 50 | 20.21–35.26 | 2 $k$ |
| QCD | G | e3 | 24:1e-11 | 9 | 50 | 20.21–79.51 | 3 $k$ |
| QCD | G | e3 | 32:1e-10 | 5 | 50 | 20.21–41.36 | 2 $k$ |
| QCD | G | e3 | 32:1e-11 | 9 | 50 | 20.21–67.53 | 4 $k$ |
| QCD | G | e2 | 24:1e-10 | 12 | 50 | 7.434–29.83 | 2 $k$ |
| QCD | G | e2 | 24:1e-11 | 22 | 50 | 7.434–93.63 | 3 $k$ |
| QCD | G | e2 | 32:1e-10 | 14 | 50 | 7.434–29.83 | 1 $k$ |
| QCD | G | e2 | 32:1e-11 | 18 | 50 | 7.434–52 | 5 $k$ |

The failed intervals lie between $z_{\rm top}$ and the first break point below it, or just above a break point.
- **A short top segment.** Where a break point falls a few cycles below $z_{\rm top}$, no interval of the segment
  above it is accepted at any depth. Example: $T$, $z_{e3}$, 1e-10, spans $2(x_{\rm bp} - x_{\rm top})$ of 2–37.
  This is Part 1's conditioning limit, met at a segment edge.
- **Longer segments.** Failures appear just above a break point (spans 75–113), or at the top with no break point
  near (spans 85–1480, at 1e-11). Their mechanism is not established ([`issues.md`](collocation-domain/issues.md)
  §3).
- **The per-solve list,** with each solve's failed $x$ range and the break points' $x$, is in
  [`out/r2_readings.txt`](collocation-domain/out/r2_readings.txt) ("SOLVES WITH INTERVALS NOT ACCEPTED").
- **How such a reading is counted.** A reading at a point in a failed interval, or whose $R$ runs through one, is
  counted as "solve failed". It does not hold, and it enters no maximum below.

### 4.2 Self-convergence

The three pairs: (24, 1e-10) against (24, 1e-11); (32, 1e-11) against (24, 1e-11); (32, 1e-10) against (32, 1e-11).

| model | sector | $z_{\rm top}$ | pair | $\alpha$ rel | `dlnM_dz` | $R$ from the stop (rad) | $R$ at $z=0.1$ (rad) | readings failed ($\alpha$ / $R$) |
|---|---|---|---|---|---|---|---|---|
| LambdaCDM | T | e3 | 24:1e-10 vs 24:1e-11 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 / 0 of 150 |
| LambdaCDM | T | e3 | 32:1e-11 vs 24:1e-11 | 8.88e-16 | 8.17e-12 | 7.77e-16 | 7.77e-16 | 0 / 0 of 150 |
| LambdaCDM | T | e3 | 32:1e-10 vs 32:1e-11 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 / 0 of 150 |
| LambdaCDM | T | e2 | 24:1e-10 vs 24:1e-11 | 2.22e-16 | 5.96e-16 | 8.33e-17 | 8.33e-17 | 0 / 0 of 150 |
| LambdaCDM | T | e2 | 32:1e-11 vs 24:1e-11 | 8.88e-16 | 3.94e-12 | 1.03e-15 | 1.03e-15 | 0 / 0 of 150 |
| LambdaCDM | T | e2 | 32:1e-10 vs 32:1e-11 | 6.66e-16 | 2.54e-15 | 2.50e-16 | 2.50e-16 | 0 / 0 of 150 |
| LambdaCDM | G | e3 | 24:1e-10 vs 24:1e-11 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 / 0 of 150 |
| LambdaCDM | G | e3 | 32:1e-11 vs 24:1e-11 | 4.44e-16 | 6.27e-12 | 6.26e-16 | 6.26e-16 | 0 / 0 of 150 |
| LambdaCDM | G | e3 | 32:1e-10 vs 32:1e-11 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 / 0 of 150 |
| LambdaCDM | G | e2 | 24:1e-10 vs 24:1e-11 | 0.00e+00 | 0.00e+00 | 4.42e-19 | 4.42e-19 | 0 / 0 of 150 |
| LambdaCDM | G | e2 | 32:1e-11 vs 24:1e-11 | 2.22e-16 | 4.73e-12 | 8.01e-16 | 8.01e-16 | 0 / 0 of 150 |
| LambdaCDM | G | e2 | 32:1e-10 vs 32:1e-11 | 0.00e+00 | 0.00e+00 | 3.21e-19 | 3.21e-19 | 0 / 0 of 150 |
| QCD | T | e3 | 24:1e-10 vs 24:1e-11 | 3.60e-09 | 2.56e-08 | 4.94e-06 | 4.94e-06 | 12 / 73 of 254 |
| QCD | T | e3 | 32:1e-11 vs 24:1e-11 | 5.43e-07 | 4.24e-06 | 7.65e-09 | 7.65e-09 | 15 / 89 of 254 |
| QCD | T | e3 | 32:1e-10 vs 32:1e-11 | 5.47e-07 | 4.22e-06 | 5.42e-10 | 5.42e-10 | 13 / 84 of 254 |
| QCD | T | e2 | 24:1e-10 vs 24:1e-11 | 1.37e-05 | 3.44e-05 | 8.22e-06 | 8.22e-06 | 24 / 102 of 266 |
| QCD | T | e2 | 32:1e-11 vs 24:1e-11 | 1.27e-06 | 2.20e-05 | 7.21e-06 | 7.21e-06 | 28 / 114 of 266 |
| QCD | T | e2 | 32:1e-10 vs 32:1e-11 | 4.29e-10 | 4.64e-09 | 6.33e-10 | 6.33e-10 | 24 / 111 of 266 |
| QCD | G | e3 | 24:1e-10 vs 24:1e-11 | 1.17e-09 | 5.49e-08 | 1.94e-05 | 1.94e-05 | 3 / 33 of 254 |
| QCD | G | e3 | 32:1e-11 vs 24:1e-11 | 1.72e-05 | 4.85e-04 | 1.90e-05 | 1.90e-05 | 4 / 39 of 254 |
| QCD | G | e3 | 32:1e-10 vs 32:1e-11 | 7.39e-06 | 1.67e-04 | 3.10e-10 | 3.10e-10 | 4 / 34 of 254 |
| QCD | G | e2 | 24:1e-10 vs 24:1e-11 | 2.99e-05 | 1.57e-03 | 9.20e-08 | 9.20e-08 | 6 / 46 of 266 |
| QCD | G | e2 | 32:1e-11 vs 24:1e-11 | 3.71e-05 | 1.41e-03 | 3.30e-07 | 3.30e-07 | 9 / 53 of 266 |
| QCD | G | e2 | 32:1e-10 vs 32:1e-11 | 7.18e-06 | 1.62e-04 | 3.29e-07 | 3.29e-07 | 9 / 43 of 266 |

- **On LambdaCDM every reading agrees to rounding:** $\alpha$ to $9\times10^{-16}$, $R$ to $10^{-15}$ rad. Degree 32
  against 24 differs in `dlnM_dz` by up to $8\times10^{-12}$.
- **On QCD, where both solves are accepted,** $R$ still differs by up to $8\times10^{-6}$ rad ($T$) and
  $2\times10^{-5}$ ($G$) at some $k$.
  - This includes cells in which neither solve has a failed interval: $G$, $z_{e3}$, $k = 9.56\times10^7$,
    $1.9\times10^{-5}$ rad between tolerances ([`issues.md`](collocation-domain/issues.md) §5).

### 4.3 The independent check (LambdaCDM)

$L_x$ (prompt 16's second-order frequency) is compared with $K_c$ at $x \ge 10^3$, and $R$ from the anchor $x = 10^4$.

| sector | $z_{\rm top}$ | worst $\alpha$ rel | worst $\vert R - L_x\vert $ from $x=10^4$ (rad) | its range over $k$ | $L_x$'s own phase error, radiation | $L_x$ quadrature 16 vs 32 |
|---|---|---|---|---|---|---|
| T | e3 | 1.50e-12 | 5.00e-13 | +4.995e-13 … +5.002e-13 | 5.0e-13 ($0.5/x_a^3$) | 2.3e-19 |
| T | e2 | 1.50e-12 | 5.00e-13 | +4.995e-13 … +5.002e-13 | 5.0e-13 ($0.5/x_a^3$) | 2.3e-19 |
| G | e3 | 2.22e-16 | 4.66e-17 | -3.633e-18 … +4.657e-17 | 0 (exact in radiation) | 3.8e-21 |
| G | e2 | 2.22e-16 | 4.12e-17 | -9.832e-18 … +4.115e-17 | 0 (exact in radiation) | 3.8e-21 |

On QCD no independent check whose own error is stated is available, and none is used (terms.md §3.2).

**$K_c$ agrees with $L_x$ to $L_x$'s own error.**
- **$T$.** $\alpha$ agrees to $1.5\times10^{-12}$, which is $1.5/x^4$ at $x = 10^3$. $R$ agrees to
  $5.0\times10^{-13}$ rad, which is $L_x$'s $x^{-3}$ phase from $x_a = 10^4$.
- **$G$.** Agreement is to rounding.

### 4.4 The phase budget against the observed phase

The budget is $\sum\int\alpha_{\rm lead}|\delta y|\,dt$, from the stop's interval down to $z = 0.1$.

| model | sector | $z_{\rm top}$ | $k$ | budget at 1e-10 | budget at 1e-11 | observed $\vert R\vert $ at $z=0.1$, tolerances | smallest budget / observed |
|---|---|---|---|---|---|---|---|
| LambdaCDM | T | e3 | 50 | 7.65e-11–1.29e-07 | 7.65e-11–1.29e-07 | 0.00e+00–0.00e+00 | — (observed 0 at every $k$) |
| LambdaCDM | T | e2 | 50 | 3.74e-10–1.29e-07 | 3.66e-10–1.29e-07 | 0.00e+00–8.33e-17 | 8.79e+06 |
| LambdaCDM | G | e3 | 50 | 4.50e-12–1.35e-08 | 4.50e-12–1.35e-08 | 0.00e+00–0.00e+00 | — (observed 0 at every $k$) |
| LambdaCDM | G | e2 | 50 | 4.53e-12–1.36e-08 | 4.53e-12–1.35e-08 | 0.00e+00–4.42e-19 | 1.87e+10 |
| QCD | T | e3 | 37 | 1.34e-09–3.89e-07 | 5.88e-10–3.31e-07 | 0.00e+00–4.94e-06 | 0.0472 |
| QCD | T | e2 | 33 | 1.33e-09–3.31e-07 | 6.44e-10–3.31e-07 | 0.00e+00–8.22e-06 | 7.83e-05 |
| QCD | G | e3 | 44 | 2.27e-10–1.56e-06 | 7.29e-11–3.12e-07 | 0.00e+00–1.94e-05 | 0.0157 |
| QCD | G | e2 | 42 | 2.33e-10–1.56e-06 | 8.62e-11–3.12e-07 | 0.00e+00–9.20e-08 | 0.00118 |

- **On LambdaCDM** the budget exceeds the observed tolerance difference by $8.8\times10^6$ or more, where that
  difference is not zero.
- **On QCD it does not bound it.** The smallest ratio of budget to observed is $8\times10^{-5}$ ($T$, $z_{e2}$).

### 4.5 Reading 3, per model, $z_{\rm top}$ and sector

| model | $z_{\rm top}$ | sector | $k$ holding | beyond $10^{-9}$ | solve failed | worst, tolerances (deg 24) | worst, degrees (1e-11) |
|---|---|---|---|---|---|---|---|
| LambdaCDM | e3 | T | 50/50 | 0 | 0 | 0.00e+00 | 7.77e-16 |
| LambdaCDM | e3 | G | 50/50 | 0 | 0 | 0.00e+00 | 6.26e-16 |
| LambdaCDM | e2 | T | 50/50 | 0 | 0 | 8.33e-17 | 1.03e-15 |
| LambdaCDM | e2 | G | 50/50 | 0 | 0 | 4.42e-19 | 8.01e-16 |
| QCD | e3 | T | 33/50 | 1 | 16 | 1.16e-10 | 7.65e-09 |
| QCD | e3 | G | 40/50 | 3 | 7 | 4.64e-09 | 1.90e-05 |
| QCD | e2 | T | 26/50 | 5 | 19 | 7.22e-06 | 7.21e-06 |
| QCD | e2 | G | 39/50 | 2 | 9 | 9.17e-10 | 3.30e-07 |

## 5. The repair's size

The repair is $K_c$ against production's present functions, read-only, from the stop. At $z_{\rm top} = z_{e3}$ and
degree 24:
- $\Delta R = R.\text{delta} - \rho.\text{delta}$, against `cached_phase_residual`;
- $M_{K_c}/M_{\rm prod} - 1$, both matched at the stop by production's own matching formula;
- the `dlnM_dz` difference.

**Over the solves with no failed interval, ranges over $k$:**

| model | sector | tol | $k$ | $\vert \Delta R\vert $ max | $\Delta R$ at $z = 0.1$ | $\vert M\vert $ max | $\vert $`dlnM`$\vert $ max |
|---|---|---|---|---|---|---|---|
| LambdaCDM | T | 1e-10 | 50 | 1.34e-04–1.34e-04 | +1.34e-04 … +1.34e-04 | 1.21e-05–1.21e-05 | 2.59e-05–2.59e-05 |
| LambdaCDM | T | 1e-11 | 50 | 1.34e-04–1.34e-04 | +1.34e-04 … +1.34e-04 | 1.21e-05–1.21e-05 | 2.59e-05–2.59e-05 |
| LambdaCDM | G | 1e-10 | 50 | 4.37e-12–1.31e-08 | -1.31e-08 … -4.37e-12 | 1.11e-16–2.49e-13 | 5.03e-14–2.44e-12 |
| LambdaCDM | G | 1e-11 | 50 | 4.37e-12–1.31e-08 | -1.31e-08 … -4.37e-12 | 1.11e-16–2.49e-13 | 5.03e-14–2.44e-12 |
| QCD | T | 1e-10 | 38 | 2.73e-06–3.05e-03 | -2.54e-03 … +6.06e-04 | 9.39e-06–1.04e-04 | 3.04e-06–2.83e-04 |
| QCD | T | 1e-11 | 35 | 1.29e-05–1.92e-03 | -1.55e-03 … +6.06e-04 | 9.39e-06–5.53e-05 | 3.04e-06–2.20e-04 |
| QCD | G | 1e-10 | 44 | 2.03e-06–1.35e-03 | -1.35e-03 … -1.66e-06 | 2.34e-08–1.35e-05 | 7.96e-09–6.25e-05 |
| QCD | G | 1e-11 | 41 | 2.03e-06–1.10e-03 | -1.10e-03 … -1.66e-06 | 2.34e-08–1.35e-05 | 7.96e-09–6.25e-05 |

**The class, by terms.md's reading 5, counted over $k$:**

| model | sector | tol | material | below `TLG` | negligible | stop's interval failed | classified with $R$ lost at a point | worst $\vert \Delta R\vert $ | worst $\vert M\vert $ | worst `dlnM` |
|---|---|---|---|---|---|---|---|---|---|---|
| LambdaCDM | T | 1e-10 | 50 | 0 | 0 | 0 | 0 | 1.34e-04 | 1.21e-05 | 2.59e-05 |
| LambdaCDM | T | 1e-11 | 50 | 0 | 0 | 0 | 0 | 1.34e-04 | 1.21e-05 | 2.59e-05 |
| LambdaCDM | G | 1e-10 | 0 | 2 | 48 | 0 | 0 | 1.31e-08 | 2.49e-13 | 2.44e-12 |
| LambdaCDM | G | 1e-11 | 0 | 2 | 48 | 0 | 0 | 1.31e-08 | 2.49e-13 | 2.44e-12 |
| QCD | T | 1e-10 | 43 | 0 | 0 | 7 | 2 | 3.05e-03 | 5.10e-04 | 2.74e-03 |
| QCD | T | 1e-11 | 40 | 0 | 0 | 10 | 3 | 1.92e-03 | 5.53e-05 | 2.20e-04 |
| QCD | G | 1e-10 | 48 | 0 | 0 | 2 | 1 | 1.35e-03 | 1.86e-05 | 5.53e-04 |
| QCD | G | 1e-11 | 47 | 0 | 0 | 3 | 3 | 1.10e-03 | 1.86e-05 | 5.53e-04 |

**What the numbers are.**
- **LambdaCDM $T$: $\Delta R = +1.34\times10^{-4}$ rad at every $k$.** That is $0.5/x_T^3$ at $x_T = 15.5146$: the
  radiation $-1.5/x^4$ of `[00-tk-lg-truncation-floor]`, in phase. Prompt 16 measured the $x^{-2}$ term there as
  second order.
  - Matched $M$: $1.21\times10^{-5}$.
  - `dlnM_dz` at the stop: $2.59\times10^{-5}$.
- **LambdaCDM $G$: at most $1.31\times10^{-8}$ rad, falling as $1/k$.**
- **QCD.**
  - $T$: from $2.7\times10^{-6}$ (1e-10) or $1.3\times10^{-5}$ (1e-11) up to $3.05\times10^{-3}$ rad;
  - $G$: $2\times10^{-6}$–$1.35\times10^{-3}$ rad, with the same sign at every $k$;
  - matched $M$: up to $10^{-4}$ ($T$) and $1.4\times10^{-5}$ ($G$).

  [`issues.md`](collocation-domain/issues.md) §1–2 turns these into proposed narrowings of `[14-…]` and `[16-…]`.

The per-$k$ table, at both tolerances, is in [`out/r2_tables.md`](collocation-domain/out/r2_tables.md) ("The repair's
size, per $k$").

## 6. The break points

$\alpha$'s and $\alpha'$'s jumps across each of QCD's break points inside the domain: degree 24, both $z_{\rm top}$.

| sector | break point $z$ | tol | jumps | within $B$ | beyond $B$ | a side failed | $\alpha$ jump range | $\vert \alpha'$ jump$\vert $ max |
|---|---|---|---|---|---|---|---|---|
| T | 4.2534e+07 | 1e-10 | 100 | 0 | 100 | 0 | -1.966e-03 … -1.966e-03 | 1.966e-03 |
| T | 4.2534e+07 | 1e-11 | 100 | 0 | 100 | 0 | -1.966e-03 … -1.966e-03 | 1.966e-03 |
| T | 1.1872e+10 | 1e-10 | 86 | 46 | 31 | 9 | -4.162e-06 … +6.451e-06 | 1.236e-04 |
| T | 1.1872e+10 | 1e-11 | 86 | 32 | 42 | 12 | -1.446e-12 … +6.451e-06 | 1.022e-04 |
| T | 8.6448e+11 | 1e-10 | 34 | 0 | 13 | 21 | -1.818e-03 … -5.426e-04 | 4.422e-02 |
| T | 8.6448e+11 | 1e-11 | 34 | 0 | 5 | 29 | -5.486e-04 … -5.426e-04 | 4.012e-02 |
| G | 4.2534e+07 | 1e-10 | 100 | 0 | 100 | 0 | -1.966e-03 … -1.966e-03 | 1.966e-03 |
| G | 4.2534e+07 | 1e-11 | 100 | 0 | 100 | 0 | -1.966e-03 … -1.966e-03 | 1.966e-03 |
| G | 1.1872e+10 | 1e-10 | 86 | 77 | 4 | 5 | -2.756e-04 … +1.461e-05 | 4.177e-03 |
| G | 1.1872e+10 | 1e-11 | 86 | 75 | 4 | 7 | -1.457e-10 … +2.640e-05 | 1.998e-03 |
| G | 8.6448e+11 | 1e-10 | 34 | 0 | 23 | 11 | -1.792e-03 … -9.759e-05 | 2.143e-02 |
| G | 8.6448e+11 | 1e-11 | 34 | 0 | 13 | 21 | -1.384e-04 … -1.310e-04 | 1.076e-02 |

**$Q$'s continuity at the largest jump.** These are production's `Gk_omegaEff_sq_leading` and `_correction`, read at
$u_b \pm h$:

One-sided extrapolations to $u_b$ from $u_b \pm h$, $u = \ln(1+z)$; each jump relative to the larger one-sided value. Value: $2F(u_b\pm h) - F(u_b\pm 2h)$; slope and curvature: one-sided first and second differences.

| $h$ | leading: value | slope | curvature | correction: value | slope | curvature |
|---|---|---|---|---|---|---|
| 1e-02 | -3.801e-03 | +4.959e-01 | -2.625e+00 | +3.935e-03 | -2.838e-01 | +1.567e+00 |
| 1e-03 | -3.928e-03 | +6.362e-02 | -3.183e-01 | +4.176e-03 | +1.356e-01 | +1.636e+01 |
| 1e-04 | -3.928e-03 | +2.050e-02 | -8.840e-02 | +4.194e-03 | +2.355e-01 | +1.999e+01 |
| 1e-05 | -3.928e-03 | +1.619e-02 | -6.539e-02 | +4.194e-03 | +2.465e-01 | +2.078e+01 |
| 1e-06 | -3.928e-03 | +1.576e-02 | -9.283e-02 | +4.194e-03 | +2.476e-01 | +4.109e+01 |
| 1e-07 | -3.928e-03 | +1.572e-02 | -2.620e+00 | +4.194e-03 | +2.476e-01 | +1.163e+03 |
| 1e-08 | -3.928e-03 | +1.571e-02 | +2.963e+02 | +4.194e-03 | +2.471e-01 | +3.877e+05 |
| 1e-09 | -3.928e-03 | +1.571e-02 | -9.824e+02 | +4.194e-03 | +2.431e-01 | +1.514e+07 |
| 1e-10 | -3.928e-03 | +1.571e-02 | +2.783e+06 | +4.194e-03 | +1.436e-01 | -5.570e+07 |

**What the tables say.**
- **At $z = 4.25\times10^7$, $Q$ is discontinuous.**
  - The leading part jumps by $-3.928\times10^{-3}$ relative, steady from $h = 10^{-3}$ to $10^{-10}$. For $G$ that
    part is $(k/H)^2$, so $H$ jumps by $+0.197\%$.
  - The correction jumps by $+4.19\times10^{-3}$ of itself.
  - $K_c$'s $\alpha$ jumps by $-1.966\times10^{-3}$ at every $k$ and in both sectors: half the leading jump, as
    $\alpha \propto \sqrt{Q}$.
- **At $z = 8.64\times10^{11}$** the jumps that could be read are $-9.8\times10^{-5}$ to $-1.8\times10^{-3}$.
- **At $z = 1.19\times10^{10}$** they are at most $6.5\times10^{-6}$ ($T$) and $2.8\times10^{-4}$ ($G$).
- **Production's own account.** `BackgroundModel._cosmology_break_points` says two of QCD's three break points are
  genuine jumps.

## 7. Cost, as ratios

Degree 24, best of three, against production's `cached_phase_residual` for the same (model, $k$, sector), timed the
same way, with its cache cleared before each. Only solves with no failed interval are counted.

| model | sector | $z_{\rm top}$ | tol | $k$ with no failed interval | intervals | Newton / interval (max) | $Q$ evals | wall (ms) | production wall (ms) | production evals | wall ratio | evals ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LambdaCDM | T | e3 | 1e-10 | 50/50 | 8–12 (10) | 3 | 234–338 (286) | 1.7–2.54 (1.92) | 21.6–34.9 (27.8) | 4.46e+03–6.02e+03 (5.33e+03) | 0.0615–0.0895 (0.0691) | 0.0509–0.0567 (0.0536) |
| LambdaCDM | T | e3 | 1e-11 | 50/50 | 8–12 (10) | 3 | 234–338 (286) | 1.69–2.45 (1.9) | 21.6–34.9 (27.8) | 4.46e+03–6.02e+03 (5.33e+03) | 0.0613–0.0838 (0.0686) | 0.0509–0.0567 (0.0536) |
| LambdaCDM | T | e2 | 1e-10 | 50/50 | 9–12 (10) | 3 | 260–338 (286) | 1.83–2.26 (2.02) | 20.8–33.9 (27.9) | 4.46e+03–6.02e+03 (5.33e+03) | 0.064–0.0897 (0.0709) | 0.0528–0.0583 (0.0561) |
| LambdaCDM | T | e2 | 1e-11 | 50/50 | 9–12 (10) | 4 | 260–338 (286) | 1.84–2.62 (2.01) | 20.8–33.9 (27.9) | 4.46e+03–6.02e+03 (5.33e+03) | 0.0652–0.0899 (0.0726) | 0.0528–0.0583 (0.0561) |
| LambdaCDM | G | e3 | 1e-10 | 50/50 | 9–13 (11) | 1 | 260–364 (312) | 1.57–2.42 (1.87) | 40–44.1 (41.1) | 7.11e+03–7.11e+03 (7.11e+03) | 0.0367–0.056 (0.0453) | 0.0366–0.0512 (0.0439) |
| LambdaCDM | G | e3 | 1e-11 | 50/50 | 9–13 (11) | 1 | 260–364 (312) | 1.55–2.47 (1.85) | 40–44.1 (41.1) | 7.11e+03–7.11e+03 (7.11e+03) | 0.0366–0.0607 (0.0451) | 0.0366–0.0512 (0.0439) |
| LambdaCDM | G | e2 | 1e-10 | 50/50 | 10–13 (11.5) | 1 | 286–364 (325) | 1.7–2.28 (1.98) | 40–45.6 (41.6) | 7.11e+03–7.11e+03 (7.11e+03) | 0.0396–0.0555 (0.0462) | 0.0402–0.0512 (0.0457) |
| LambdaCDM | G | e2 | 1e-11 | 50/50 | 10–13 (11.5) | 2 | 286–364 (325) | 1.7–2.32 (1.95) | 40–45.6 (41.6) | 7.11e+03–7.11e+03 (7.11e+03) | 0.0397–0.0563 (0.0459) | 0.0402–0.0512 (0.0457) |
| QCD | T | e3 | 1e-10 | 38/50 | 8–14 (10) | 5 | 234–442 (286) | 6.97–17 (9.99) | 162–296 (229) | 4.69e+03–6.91e+03 (5.74e+03) | 0.0397–0.0575 (0.0439) | 0.048–0.0647 (0.0512) |
| QCD | T | e3 | 1e-11 | 35/50 | 8–17 (10) | 20 | 234–598 (286) | 6.92–24.8 (9.69) | 162–296 (228) | 4.69e+03–6.91e+03 (5.68e+03) | 0.0402–0.0858 (0.0436) | 0.0486–0.0876 (0.0513) |
| QCD | T | e2 | 1e-10 | 28/50 | 9–16 (11) | 14 | 260–520 (312) | 7.96–20.9 (10.8) | 162–295 (226) | 4.69e+03–6.91e+03 (5.66e+03) | 0.0425–0.073 (0.0477) | 0.0513–0.0771 (0.0541) |
| QCD | T | e2 | 1e-11 | 19/50 | 9–18 (11) | 19 | 260–624 (312) | 7.99–25 (10.8) | 162–295 (224) | 4.69e+03–6.91e+03 (5.64e+03) | 0.0424–0.0847 (0.0469) | 0.0513–0.0909 (0.0534) |
| QCD | G | e3 | 1e-10 | 44/50 | 10–16 (12.5) | 12 | 286–494 (351) | 4.21–8.64 (5.61) | 98.3–154 (124) | 5.57e+03–7.54e+03 (6.59e+03) | 0.0394–0.0567 (0.0451) | 0.0499–0.0675 (0.0535) |
| QCD | G | e3 | 1e-11 | 41/50 | 10–18 (12) | 25 | 286–598 (338) | 4.26–11.7 (5.39) | 98.3–154 (122) | 5.57e+03–7.54e+03 (6.5e+03) | 0.0397–0.0806 (0.0444) | 0.0499–0.0815 (0.0534) |
| QCD | G | e2 | 1e-10 | 38/50 | 11–17 (13) | 20 | 312–546 (364) | 4.72–9.87 (5.73) | 98.1–155 (122) | 5.57e+03–7.54e+03 (6.47e+03) | 0.0393–0.0682 (0.0479) | 0.0528–0.0747 (0.0564) |
| QCD | G | e2 | 1e-11 | 28/50 | 11–18 (13) | 3 | 312–572 (364) | 4.75–9.82 (5.71) | 98.1–155 (121) | 5.57e+03–7.54e+03 (6.33e+03) | 0.0428–0.0637 (0.0472) | 0.0532–0.0763 (0.056) |

**What the ratios compare.**
- **$K_c$ takes 4–9% of the wall time and 4–9% of the evaluations** of production's `cached_phase_residual`. The
  medians are 4.4–7.3%.
- **The two outputs differ.** Production's tabulates $\rho$ at every one of the grid's 1778 (or 2034) nodes. $K_c$'s
  is a set of 8–18 Chebyshev interpolants.
- **The cost of failures is not in the ratio.** For example, QCD's $T$ at $k = 1.92\times10^5$, $z_{e2}$, degree 24,
  1e-10, took 137 attempts and 1560 Newton steps. LambdaCDM's $T$ at $k = 10^5$, $z_{e3}$, took 9 attempts and 11
  Newton steps
  ([`out/p2_backgrounds.txt`](collocation-domain/out/p2_backgrounds.txt)).

The whole Part 2 run took 322.5 s.

## 8. `terms.md`'s readings, as they came out

1. **"$K_c$ is within tolerance at production's $T$ hand-over."**
   - **Degree 24.** It holds at nominal $2\omega L$ = 30, 100, 300 and 1000, in 32 of 32 cells each. The worst ratio
     of error to band is $5.0\times10^{-3}$, at 30. It does not hold at 10: 0 of 32, with the top interval not
     accepted.
   - **Degree 32,** as a statement: it holds at 100, 300 and 1000, not at 30 (14 of 32) or 10.
   - **$G$,** as a statement: at degree 24 it holds from 30 up; at degree 32 from 100 up.
2. **"$T$'s floor is set by the domain, not by the method."** It holds, with $\Lambda^* = 30$.
   - At every listed $2\omega L \ge 30$, every $w$ and both tolerances, $x_f \le 8$ at degree 24.
   - $x_f$ is 2, the list's bottom, everywhere except at 1e-11 with $2\omega L$ = 300 or 1000, where it is 4 at three
     $w$.
   - No top interval contains the turning point.
   - As a statement, degree 32 holds from 100 up.
3. **"The phase does not accumulate."**
   - **On LambdaCDM it holds** at all 50 $k$, both sectors and both $z_{\rm top}$. The worst difference is
     $1.0\times10^{-15}$ rad.
   - **On QCD it does not hold.** It holds at 33 of 50 $k$ ($T$, $z_{e3}$), 40 ($G$, $z_{e3}$), 26 ($T$, $z_{e2}$) and
     39 ($G$, $z_{e2}$).
   - **Of the rest on QCD,** 1, 3, 5 and 2 respectively exceed $10^{-9}$ rad (worst $1.9\times10^{-5}$). In 16, 7, 19 and
     9 the solve failed on the path.
4. **"The break points need no re-matching."** It does not hold.
   - 230 of 880 jumps are within $B$, and 115 have a side in a failed interval.
   - At $z = 4.25\times10^7$ every jump is $-1.966\times10^{-3}$, where $Q$ itself is discontinuous.
5. **"The repair is material."**
   - **LambdaCDM $T$:** material at all 50 $k$, at both tolerances ($1.34\times10^{-4}$ rad).
   - **LambdaCDM $G$:** negligible at 48 and below `TLG`'s scale at 2, at both tolerances.
   - **QCD $T$:** material at 43 (1e-10) and 40 (1e-11) of 50; the stop's interval failed at 7 and 10.
   - **QCD $G$:** material at 48 and 47; the stop's interval failed at 2 and 3.
   - **Partial readings.** Of the QCD cells classified, 2, 3, 1 and 3 lost $R$ at one or more points and were
     classified on the rest.

## 9. Re-running

From the repository root, with no Ray, store or lock:

```bash
PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/c00_control.py              # the control (1.5 s)
PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/c01_solver_equivalence.py   # kc_solver against the copy
PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/p1_domain.py                # Part 1 (8 s)
PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/p2_backgrounds.py           # Part 2 (5.5 min)
PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/r1_readings.py              # Part 1's readings and tables
PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/r2_readings.py              # Part 2's readings and tables
```

**Single cells.** `p1_domain.py` and `p2_backgrounds.py` take filters and then print the cell's lines without writing.
The lines carry no wall time.

```bash
PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/p1_domain.py --sector T --w 2/9 --xtop xT3 --L 100 --degree 24
PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/p2_backgrounds.py --model LambdaCDM --k 1e5 --sector T --ztop e3
```

- **The first** prints 4 lines, both tolerances. Each equals a line of `out/p1_domain.txt`.
- **The second** prints a header, the facts line and 10 lines, both degrees and tolerances. Every one of the 12 lines
  equals a line of `out/p2_backgrounds.txt`.
  - It also prints LambdaCDM's own banner, 7 lines beginning `@@` or `|`. Production's constructor prints these, and
    they are not part of the record.

## 10. Addendum 1 (2026-12-14, after the review): the start depth

**Why.** On QCD every failure, and every disagreement between settings, arose near the start of the solve: in the
**top segment**, the piece from the start down to the first break point below it. The orchestrator's scratch probes
(degree 24, $e^3$–$e^6$) suggested that starting deeper helps. On the user's request this addendum records that
measurement, from $e^3$ to $e^7$. **It was not fixed in advance:** the probes came first, and are why it was asked.

**What ran.** [`a1_start_depth.py`](collocation-domain/scripts/a1_start_depth.py) starts the solve at
$z_{en}$, where $k/(aH) = e^n$, for $n = 3, \dots, 7$. Everything else is Part 2's, through
`p2_backgrounds.segments_for` and `kc_solver.solve_segments`:
- both models, production's 50 $k$, both sectors;
- degrees 24 and 32, tolerances 1e-10 and 1e-11;
- the same partition (split at the break points, one interval per decade of $x$, halved to at most 6 levels) and the
  same acceptance test.

$R$ is anchored at the start, which every setting of a cell shares. Outputs:
[`out/a1_start_depth.txt`](collocation-domain/out/a1_start_depth.txt) (per cell),
[`out/a1_start_depth.json`](collocation-domain/out/a1_start_depth.json) and
[`out/a1_tables.md`](collocation-domain/out/a1_tables.md), whose tables are copied below. It takes 68 s.

### 10.1 Failures and self-convergence, by start

A cell is (model, $k$, sector, start), solved at four settings. It *fails* at a setting if any interval is not
accepted. Self-convergence is the largest $|\Delta R|$ at $z = 0.1$ between settings that solved.

| model | sector | start | $k$ failing at 24:1e-10 | at 24:1e-11 | at any setting | failures outside the top segment | cells with an accepted interval of cond $> 10^6$ | worst accepted cond | worst self-convergence at $z = 0.1$ (rad) | its $k$ |
|---|---|---|---|---|---|---|---|---|---|---|
| LambdaCDM | T | e3 | 0 | 0 | 0 | 0 | 0 | 1e+03 | 1.2e-15 | 2.164e+08 |
| LambdaCDM | T | e4 | 0 | 0 | 0 | 0 | 0 | 9e+01 | 7.1e-16 | 2.164e+08 |
| LambdaCDM | T | e5 | 0 | 0 | 0 | 0 | 0 | 8e+00 | 4.6e-16 | 1.561e+08 |
| LambdaCDM | T | e6 | 0 | 0 | 0 | 0 | 0 | 1e+00 | 4.1e-16 | 1.366e+06 |
| LambdaCDM | T | e7 | 0 | 0 | 0 | 0 | 0 | 1e+00 | 1.4e-16 | 1.160e+06 |
| LambdaCDM | G | e3 | 0 | 0 | 0 | 0 | 0 | 4e+02 | 1.5e-15 | 1.561e+08 |
| LambdaCDM | G | e4 | 0 | 0 | 0 | 0 | 0 | 2e+01 | 9.7e-16 | 5.943e+06 |
| LambdaCDM | G | e5 | 0 | 0 | 0 | 0 | 0 | 3e+00 | 5.9e-16 | 8.366e+05 |
| LambdaCDM | G | e6 | 0 | 0 | 0 | 0 | 0 | 1e+00 | 2.6e-16 | 6.998e+06 |
| LambdaCDM | G | e7 | 0 | 0 | 0 | 0 | 0 | 1e+00 | 1.0e-16 | 9.558e+07 |
| QCD | T | e3 | 12 | 15 | 18 | 2 | 12 | 7e+10 | 4.9e-06 | 2.164e+08 |
| QCD | T | e4 | 2 | 8 | 9 | 0 | 8 | 8e+10 | 3.5e-04 | 1.126e+08 |
| QCD | T | e5 | 1 | 1 | 2 | 0 | 2 | 2e+10 | 2.8e-11 | 4.287e+06 |
| QCD | T | e6 | 1 | 1 | 1 | 0 | 0 | 6e+02 | 5.0e-12 | 1.160e+06 |
| QCD | T | e7 | 1 | 1 | 1 | 0 | 0 | 6e+01 | 1.3e-12 | 8.241e+06 |
| QCD | G | e3 | 6 | 9 | 10 | 0 | 9 | 2e+11 | 1.9e-05 | 9.558e+07 |
| QCD | G | e4 | 1 | 3 | 3 | 0 | 4 | 3e+10 | 5.5e-07 | 1.608e+06 |
| QCD | G | e5 | 0 | 0 | 1 | 0 | 2 | 3e+12 | 5.6e-08 | 2.548e+08 |
| QCD | G | e6 | 0 | 0 | 0 | 0 | 1 | 3e+12 | 1.2e-07 | 9.703e+06 |
| QCD | G | e7 | 0 | 0 | 1 | 0 | 1 | 4e+11 | 1.5e-12 | 1.000e+05 |

- **LambdaCDM** solves every cell at every start, to $1.5\times10^{-15}$ rad.
- **On QCD, failures fall steeply with depth.** In $T$, 18 of 50 $k$ fail at some setting at $e^3$, 9 at $e^4$, 2 at
  $e^5$ and 1 at $e^6$ and $e^7$. In $G$, 10, 3, 1, 0 and 1.
- **They never vanish.** At every start some $k$ has a break point just below it. The one $T$ failure at $e^7$
  ($k = 2.59\times10^7$) has a top segment of 9.8 rad.
- **Failures outside the top segment.** Two cells at $e^3$ ($T$, $k = 3.59\times10^7$ and $4.22\times10^7$, at 1e-11)
  also failed in the segment just below a short top segment, out to $x = 22$–26. Over all 133 failing (cell, setting)
  pairs, every failed interval lies within $2(x - x_{\rm top}) \le 126$ rad of the start.
- **Silent disagreements are as large as $3.5\times10^{-4}$ rad.** $T$ at $e^4$, $k = 1.13\times10^8$: degree 24 and 32
  at 1e-10 both accepted every interval, with condition numbers $1.2\times10^8$ and $2.1\times10^{10}$, and differ by
  $3.5\times10^{-4}$ rad at $z = 0.1$. That is the size of the repair itself (§5). The acceptance test does not read the
  condition number.

### 10.2 The top segment's span against failure (all starts pooled, QCD)

The span is $2(x_{\rm bp} - x_{\rm top})$, with $x_{\rm bp}$ the first break point below the start; it is close to the
phase span $2\omega L$.

| model | sector | span (rad) | 24:1e-10 | 24:1e-11 | 32:1e-10 | 32:1e-11 | worst self-convergence at $z = 0.1$ among cells solved at two or more settings |
|---|---|---|---|---|---|---|---|
| QCD | T | no break point below | 0/1 | 0/1 | 0/1 | 0/1 | 1.3e-13 |
| QCD | T | [0, 10) | 8/8 | 8/8 | 8/8 | 8/8 | — |
| QCD | T | [10, 20) | 3/6 | 4/6 | 6/6 | 6/6 | 5.5e-11 |
| QCD | T | [20, 30) | 2/4 | 3/4 | 2/4 | 4/4 | 3.5e-04 |
| QCD | T | [30, 50) | 2/8 | 3/8 | 2/8 | 3/8 | 2.2e-06 |
| QCD | T | [50, 75) | 1/7 | 3/7 | 1/7 | 3/7 | 1.0e-04 |
| QCD | T | [75, 100) | 1/7 | 2/7 | 0/7 | 3/7 | 6.7e-06 |
| QCD | T | [100, 150) | 0/8 | 2/8 | 0/8 | 2/8 | 4.9e-06 |
| QCD | T | [150, 300) | 0/15 | 0/15 | 0/15 | 0/15 | 5.4e-10 |
| QCD | T | [300, inf) | 0/186 | 1/186 | 0/186 | 0/186 | 1.4e-10 |
| QCD | G | no break point below | 0/1 | 0/1 | 0/1 | 0/1 | 1.5e-12 |
| QCD | G | [0, 10) | 3/3 | 3/3 | 3/3 | 3/3 | — |
| QCD | G | [10, 20) | 2/5 | 3/5 | 5/5 | 5/5 | 1.5e-12 |
| QCD | G | [20, 30) | 1/5 | 1/5 | 0/5 | 1/5 | 1.9e-05 |
| QCD | G | [30, 50) | 1/4 | 2/4 | 1/4 | 2/4 | 3.4e-08 |
| QCD | G | [50, 75) | 0/6 | 2/6 | 0/6 | 2/6 | 1.6e-05 |
| QCD | G | [75, 100) | 0/5 | 0/5 | 0/5 | 1/5 | 1.9e-05 |
| QCD | G | [100, 150) | 0/7 | 1/7 | 0/7 | 0/7 | 4.6e-09 |
| QCD | G | [150, 300) | 0/14 | 0/14 | 0/14 | 0/14 | 4.4e-10 |
| QCD | G | [300, inf) | 0/200 | 0/200 | 0/200 | 0/200 | 1.1e-10 |

- **Below 10 rad** every cell fails at every setting.
- **From 150 rad** no cell fails at degree 24 or 32, at either tolerance, except one at $e^3$ (a 1480-rad segment, at
  1e-11, where QCD's faster variation forced halving at the top).
- **Between,** the outcome depends on the setting, and the worst disagreements ($10^{-4}$ rad) are there.

### 10.3 A per-$k$ domain rule, applied to these cells

The rule: a $k$ whose top segment spans less than a threshold is set aside. In production its start would move below
that break point, with the numerical solution carried past it. **The $k$ set aside are not solved from below their
break point here;** the table reads only the cells already measured.

| model | sector | start | threshold (rad) | $k$ set aside | of the rest: failing at any setting | worst self-convergence at $z = 0.1$ (rad) | worst accepted cond |
|---|---|---|---|---|---|---|---|
| QCD | T | e3 | 100 | 20 | 3 | 4.9e-06 | 1e+10 |
| QCD | T | e3 | 150 | 24 | 1 | 5.4e-10 | 1e+07 |
| QCD | T | e4 | 100 | 12 | 1 | 4.2e-10 | 1e+09 |
| QCD | T | e4 | 150 | 15 | 0 | 1.9e-10 | 1e+04 |
| QCD | T | e5 | 100 | 5 | 0 | 1.7e-11 | 5e+02 |
| QCD | T | e5 | 150 | 6 | 0 | 1.7e-11 | 2e+02 |
| QCD | T | e6 | 100 | 2 | 0 | 5.0e-12 | 1e+02 |
| QCD | T | e6 | 150 | 2 | 0 | 5.0e-12 | 1e+02 |
| QCD | T | e7 | 100 | 1 | 0 | 1.3e-12 | 6e+01 |
| QCD | T | e7 | 150 | 1 | 0 | 1.3e-12 | 6e+01 |
| QCD | G | e3 | 100 | 15 | 1 | 4.6e-09 | 2e+09 |
| QCD | G | e3 | 150 | 18 | 0 | 4.4e-10 | 5e+05 |
| QCD | G | e4 | 100 | 7 | 0 | 3.4e-10 | 1e+06 |
| QCD | G | e4 | 150 | 10 | 0 | 1.7e-10 | 5e+05 |
| QCD | G | e5 | 100 | 4 | 0 | 8.6e-12 | 3e+02 |
| QCD | G | e5 | 150 | 5 | 0 | 8.6e-12 | 1e+02 |
| QCD | G | e6 | 100 | 1 | 0 | 3.4e-12 | 1e+02 |
| QCD | G | e6 | 150 | 1 | 0 | 3.4e-12 | 1e+02 |
| QCD | G | e7 | 100 | 1 | 0 | 1.5e-12 | 1e+01 |
| QCD | G | e7 | 150 | 1 | 0 | 1.5e-12 | 1e+01 |

- **At $e^5$ with a 100-rad threshold,** 5 $k$ in $T$ and 4 in $G$ are set aside. Every other cell solves at all four
  settings, self-converged to $1.7\times10^{-11}$ rad at $z = 0.1$, with no accepted interval above condition number
  $5\times10^2$.
- **At $e^6$,** 2 and 1 are set aside, and the rest are within $5\times10^{-12}$ rad.
- **At $e^7$,** 1 and 1.

### 10.4 What this does not show

- **The set-aside $k$** are not solved from below their break point. Every segment below the first break point was
  solved, except the two at $e^3$ in §10.1, where the top segment above it was only 3–8 rad; that is evidence, not the
  same test.
- **The numerical side.** Production's numeric $T$ and $G$ run to $z_{e6}$ today (the `"stop"` event; the search
  window is $[z_{e3}, z_{e6}]$). A start at $e^5$, and the rule's moves at $e^5$, stay inside that range; a start at
  $e^6$ with the rule, or at $e^7$, does not. `wavenumber`'s exit times stop at $e^6$
  (`WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS`). Nothing here measures the numerical solution's accuracy at depth, or
  the source-grid splines that consume it (`[06-source-spline-residual-vs-handover]`, item D1).
- **$G$'s sources.** $G$ is integrated numerically only for sources above $\sqrt{z_{e3} z_{e4}}$, and from the
  source by Liouville–Green below. A deeper start for $G$'s phase moves that limit too. Not measured.

**Re-running:**

```bash
PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/a1_start_depth.py   # 68 s
```
