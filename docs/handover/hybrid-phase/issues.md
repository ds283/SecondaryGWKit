# Prompt 18 — issues proposed for the board

Proposals only. The orchestrator writes the board's §3 and `docs/OPEN_ISSUES.md`. Every number is from
[`out/p3_readings.txt`](out/p3_readings.txt) and [`out/p3_tables.md`](out/p3_tables.md), which read the run records
in [`out/`](out/). The readings are defined in [`terms.md`](terms.md).

## Narrowings proposed

### `[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]`

**Proposed narrowing (2026-12-14, prompt 18).** Below a junction at $z_{e5}$ (with the 150-rad per-$k$ rule), $K_c$
accepted every interval at every one of the eight settings, at all 50 $k$, both sectors, both models. The stricter
test (every accepted condition number $\le 10^4$, no halving under 30 rad) held at all eight settings in every cell.
The largest accepted condition number was 236 ($T$) and 107 ($G$).
- At $z_{e6}$ the same holds: largest accepted condition number 100 and 117.
- At $z_{e4}$ every cell is still solved, but one cell per sector fails the stricter test: accepted condition
  numbers $1.19\times10^4$ ($T$) and $5.31\times10^5$ ($G$).
- **What remains is not $K_c$'s.** Above the junction the hybrid hands the domain to $K$, and $K$ crosses QCD's break
  points. What that costs is in the three new issues below.

### `[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]` and `[16-the-gk-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]`

**Proposed narrowing (2026-12-14, prompt 18): the first check against the numerical solution itself.** Production's
present representation ($L_z$'s $\omega$, `cached_phase_residual`'s $\rho$) was matched at the numerical stop by
production's own formula and read against production's numerical $T$ (and a numerical $G$, one source per $k$) at
every source-grid sample from the stop down to $z_{e6}$. Its largest error over the envelope:
- **$T$:** $1.41\times10^{-4}$ (LambdaCDM) and $4.96\times10^{-3}$ (QCD);
- **$G$:** $2.6\times10^{-7}$ (LambdaCDM) and $1.69\times10^{-3}$ (QCD).

The numerical solution's own error there, from re-runs at tighter tolerances, is at most $3.9\times10^{-8}$ ($T$)
and $2.8\times10^{-7}$ ($G$). The hybrid at (24, $10^{-11}$, $10^{-11}$) reproduces the numerical solution to within
its own error (ratio $\le 1.03$) at all 50 $k$ on LambdaCDM. On QCD the same holds wherever no break point lies
between the stop and $z_{e6}$ (see `[18-…-restart…]`).

## New issues proposed

### `[18-k-restarted-with-the-same-state-at-a-break-point-is-not-the-continued-solution]`

**What.** Prompt 18 restarts $K$ at $u_b + 10^{-12}$ with the state $(y, p, R)$ it had at $u_b - 10^{-12}$. Because
$y = \ln(\alpha/\alpha_{\rm lead})$, this makes $\alpha$ jump with $\alpha_{\rm lead}$. The numerical integrations
carry $T$ (or $G$) and its derivative across the point. Then $\alpha$ is continuous, and $p$ jumps by
$-\Delta a_t$, with $a_t$ the friction coefficient in $t$ (terms.md §1.4).
- At $z = 8.64\times10^{11}$, $\alpha_{\rm lead}$ jumps by $-5.27\times10^{-4}$ ($T$) and $-1.38\times10^{-4}$ ($G$),
  and $\epsilon$ by $-9.4\times10^{-3}$.
- At $z = 1.19\times10^{10}$ the jumps are $2\times10^{-12}$ and $1.9\times10^{-9}$, and the restart is harmless.

**Measured.** QCD, every $n$, at the $k$ where $8.64\times10^{11}$ lies between the numerical stop and $z_{e6}$
($k \ge 4.22\times10^7$ for $T$, $k \ge 3.59\times10^7$ for $G$: 13 and 14 $k$). The hybrid's error against the
numerical $T$ is $1.7$–$4.1\times10^{-4}$ of the envelope, at 6,000–14,000 times the numerical solution's own error.
For $G$ it is $5.6\times10^{-5}$–$2.1\times10^{-4}$, at 210–830 times.
- **The eight settings agree to $10^{-10}$**, so self-convergence does not see it.
- **The variant "c"** (the continuous restart of terms.md §1.4) brings every one of these cells to
  $6.88$–$6.89\times10^{-5}$. That is what is left once the restart is continuous; it is the next issue.

**Impact.** It bears on the hybrid's rule at a break point, not on $K_c$. **Next step:** the user's.

### `[18-the-representations-amplitude-jumps-with-h-at-qcds-break-points]`

**What.** QCD's $H$ is discontinuous at its break points: $+1.97\times10^{-3}$ at $z = 4.25\times10^7$ and
$+1.377\times10^{-4}$ at $8.64\times10^{11}$ (read $10^{-12}$ in $u$ either side). The numerical $T$ and $G$ are
continuous there, with continuous derivative. Production's representation carries $\sqrt{H_s/H}$ in its amplitude, so
it jumps by $\tfrac12\Delta H/H$.

**Measured.** With $\alpha$ carried continuously (variant "c"), the hybrid's error against the numerical solution is
$6.88$–$6.89\times10^{-5}$ in every QCD cell whose check window contains $8.64\times10^{11}$. That is
$\tfrac12\times1.377\times10^{-4}$, the same in both sectors. Production's present representation carries the same
factor.

**Impact.** It is a floor on any representation in production's form that is matched on one side of such a point and
used on the other, whatever the phase. It does not touch the phase. **Next step:** the user's. The background's
discontinuity in $H$ is `qcd-background` territory; whether the representation should carry it is the hand-over's.

### `[18-the-exact-phase-is-not-non-oscillatory-across-a-qcd-break-point]`

**What.** Where $\alpha$ is continued across a break point (continuously, as the numerical solution is), the result
above it is not the non-oscillatory solution there. It carries a $2\theta$ admixture. $K_c$ with no boundary
condition is non-oscillatory on each side separately, so a $K_c$ solution that crosses a break point does not
represent one solution across it. Prompt 17's reading 4 ("the break points need no re-matching") measured only
$\alpha$'s jump. What also matters is the jump in $p = d\ln\alpha/dt$, divided by $2\alpha$.

**Measured.**
- **Above $1.19\times10^{10}$ ($T$):** $K$'s admixture is $1.98\times10^{-7}$ at $k = 3.64\times10^6$, $n = 5$,
  the same at every setting. The fit against the clean $K_c$ gives $1.98\times10^{-7}$ too, with rms
  $1.9\times10^{-11}$. Its source is the jump in `wPerturbations`' derivative ($2.4\times10^{-5}$ in
  $(1+z)\,dw/dz$), which moves $d\ln\alpha_{\rm lead}/dt$ but not the numerical equation.
  - Where $K_c$ itself spans that point inside the check window ($T$, $n = 5$, $k = 7.0\times10^6$ and
    $8.24\times10^6$; at $n = 4$ also $5.05$ and $5.94\times10^6$), the hybrid's error against the numerical $T$ at the
    tight level is $1.0\times10^{-7}$ and $5.4\times10^{-8}$, against own errors of $4.8$ and $6.6\times10^{-10}$. At
    production's tolerances it is hidden: $1.26\times10^{-7}$ against $2.8\times10^{-8}$, inside the 10× bar.
- **Above $8.64\times10^{11}$:** with the continuous restart the admixture is $6.0\times10^{-4}$ ($T$,
  $k = 2.16\times10^8$) and $1.38\times10^{-4}$ ($G$). With the prompt's restart it is $2.9\times10^{-4}$ and
  $3.4\times10^{-5}$ (and the solution is wrong, as above).

**Impact.** It bears on whether a non-oscillatory phase can be carried across QCD's break points without re-matching,
which is the premise of `[14-…]`'s repair on QCD. **Next step:** the user's.
