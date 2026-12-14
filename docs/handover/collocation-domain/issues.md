# handover prompt 17 — issues found and not acted on

Each item gives its measurement and the output that holds it, under [`out/`](out/). This prompt fixes nothing and
recommends nothing. Opening, narrowing or assigning issues on the board is the orchestrator's job, in the records commit.

The repair's size is $R.\text{delta} - \rho.\text{delta}$: $K_c$'s residual phase from the stop, against production's
`cached_phase_residual` over the same span, in radians. The figures below are at $z_{\rm top} = z_{e3}$ and degree 24,
over the solves in which no interval failed (§3 below), from [`out/r2_readings.txt`](out/r2_readings.txt) and
[`out/r2_tables.md`](out/r2_tables.md).

## 1. `[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]` narrows: its size on QCD

**On QCD, $T$'s phase repair from the stop to $z = 0.1$ is $3\times10^{-6}$–$3\times10^{-3}$ rad.**

| | LambdaCDM $T$ (50 $k$) | QCD $T$, `tol` 1e-10 (38 $k$) | QCD $T$, `tol` 1e-11 (35 $k$) |
|---|---|---|---|
| $\Delta R$ at $z = 0.1$ | $+1.34\times10^{-4}$ at every $k$ | $-2.5\times10^{-3}$ … $+6.1\times10^{-4}$ | $-1.5\times10^{-3}$ … $+6.1\times10^{-4}$ |
| largest $\lvert\Delta R\rvert$ over the points | $1.34\times10^{-4}$ | $2.7\times10^{-6}$ – $3.05\times10^{-3}$ | $1.3\times10^{-5}$ – $1.92\times10^{-3}$ |
| matched $\lvert M_{K_c}/M_{\rm prod} - 1\rvert$ | $1.21\times10^{-5}$ | $9.4\times10^{-6}$ – $1.0\times10^{-4}$ | $9.4\times10^{-6}$ – $5.5\times10^{-5}$ |
| `dlnM_dz` difference (relative) | $2.59\times10^{-5}$ | $3.0\times10^{-6}$ – $2.8\times10^{-4}$ | $3.0\times10^{-6}$ – $2.2\times10^{-4}$ |

- **What LambdaCDM's figure is.** It is not the $x^{-2}$ term. $0.5/x_T^3$ at $x_T = 15.5146$ is
  $1.34\times10^{-4}$, which is the radiation $-1.5/x^4$ in $\omega$ integrated from the stop: the
  `[00-tk-lg-truncation-floor]` term, in phase. On LambdaCDM it is the same at all 50 $k$. The
  $x^{-2}$ term there is second order, as prompt 16 found.
- **What QCD's adds.** Across the transition $w$ leaves 1/3 at first order: $1 - 3c_s^2$ at $T$'s stop runs from
  $-7.2\times10^{-4}$ to $0.248$ over the 50 $k$. QCD's $T$ figures differ from the LambdaCDM baseline by up to
  $2.7\times10^{-3}$ rad at $z = 0.1$ ($-2.67\times10^{-3}$ to $+4.7\times10^{-4}$). That difference is the $x^{-2}$
  term's size on QCD, with the break points' jumps folded in (item 4).
- **What is not measured.** At 12 of 50 $k$ (`tol` 1e-10) and 15 (`tol` 1e-11), $T$'s solve did not accept every
  interval (§3). The figures are over the others. $\Delta R$ at $k = 1.56\times10^8$ and $1.84\times10^8$ is from
  `tol` 1e-10 alone, since the 1e-11 solve lost the path.

**Proposed narrowing, for the board:** "Measured on production's QCD by `handover` 17 ($K_c$ against production, from
$T$'s numeric stop to $z = 0.1$, $z_{\rm top} = z_{e3}$): phase $3\times10^{-6}$–$3\times10^{-3}$ rad, matched amplitude
$\le 1.0\times10^{-4}$, `dlnM_dz` $\le 2.8\times10^{-4}$, at the 35–38 of 50 $k$ where $K_c$ solved the whole domain.
LambdaCDM's figure, $1.34\times10^{-4}$ rad at every $k$, is `[00-tk-lg-truncation-floor]`'s $x^{-3}$ phase, not this
term."

## 2. `[16-the-gk-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]` narrows: its size on QCD

**$G$ is the clean measure of the $x^{-2}$ term**, since $G$'s Liouville–Green form is exact in radiation.

| | LambdaCDM $G$ (50 $k$) | QCD $G$, `tol` 1e-10 (44 $k$) | QCD $G$, `tol` 1e-11 (41 $k$) |
|---|---|---|---|
| $\Delta R$ at $z = 0.1$ | $-1.31\times10^{-8}$ … $-4.4\times10^{-12}$ | $-1.35\times10^{-3}$ … $-1.7\times10^{-6}$ | $-1.10\times10^{-3}$ … $-1.7\times10^{-6}$ |
| matched $\lvert M - 1\rvert$ | $\le 2.5\times10^{-13}$ | $2.3\times10^{-8}$ – $1.35\times10^{-5}$ | the same |
| `dlnM_dz` difference (scaled) | $\le 2.4\times10^{-12}$ | $8\times10^{-9}$ – $6.3\times10^{-5}$ | the same |

- **On LambdaCDM** the phase repair falls as $1/k$, from $1.31\times10^{-8}$ rad at $k = 10^5$/Mpc. By terms.md's
  reading 5 it is negligible at 48 of 50 $k$ and "below `TLG`'s scale" at the two smallest.
- **On QCD** it is material at every $k$ that solved: 44 of 50 at 1e-10, 41 at 1e-11. It falls from
  $2.9\times10^{-4}$ rad at $k = 10^5$ to $2\times10^{-6}$ near $k = 2.6\times10^6$, then rises to $4$–$5\times10^{-4}$
  over $10^7$–$3.6\times10^7$ and $1.35\times10^{-3}$ at $6.9\times10^7$. The sign is the same at every $k$.

**Proposed narrowing, for the board:** "Measured on production's QCD by `handover` 17 ($K_c$ against production, from
$G$'s stop estimated one cycle below $z_{e3}$, to $z = 0.1$): phase $2\times10^{-6}$–$1.35\times10^{-3}$ rad,
matched amplitude $\le 1.4\times10^{-5}$, `dlnM_dz` (scaled) $\le 6.3\times10^{-5}$, at the 41–44 of 50 $k$ where $K_c$
solved the whole domain. On LambdaCDM $\le 1.3\times10^{-8}$ rad, falling as $1/k$."

## 3. $K_c$ with no boundary condition does not solve every segment of QCD's domain (proposed new issue)

**The measurement.** On QCD, 260 of 800 solves have intervals that were not accepted: 50 $k$, two sectors, two
$z_{\rm top}$, two degrees, two tolerances. LambdaCDM has none in 800. In 7 of 50 $k$ at 1e-10, and 10 at 1e-11 ($T$,
$z_{\rm top} = z_{e3}$, degree 24), the interval holding $T$'s stop is one of them. See
[`out/r2_readings.txt`](out/r2_readings.txt), "SOLVES WITH INTERVALS NOT ACCEPTED".

**Where.** The failed intervals lie between $z_{\rm top}$ and the first break point below it, or just above a break
point. Over the 260 solves, the top segment's phase span $2(x_{\rm bp} - x_{\rm top})$ runs from 0.95 to 1480.
- **Short spans.** Every interval from $x_{\rm top}$ up to $x_{\rm bp}$ failed. Examples: $T$, $z_{e3}$, `tol` 1e-10,
  $k = 5.1\times10^5$–$7.1\times10^5$ (spans 2.1–11.9) and $k = 3.6\times10^7$–$8.1\times10^7$ (spans 3.2–37).
- **Longer spans, just above a break point.** $T$, $z_{e3}$, `tol` 1e-11, $k = 1.3\times10^8$–$1.8\times10^8$ (spans
  75–113): failed $x$ from 0.5–0.8 $x_{\rm bp}$ up to $x_{\rm bp}$, the break point at $z = 8.6\times10^{11}$.
- **Longer spans, at the top.** These have no break point near.
  - $T$, $z_{e2}$, `tol` 1e-11, $k = 1.9\times10^6$–$4.3\times10^6$ (spans 85–203): failed $x$ from
    $x_{\rm top} = 4.27$ up to 8.7–14.
  - $T$, $z_{e3}$, `tol` 1e-11, $k = 3.05\times10^7$ (span 1480): failed $x$ from 11.74 to 19.39, including the
    stop's interval.

The full list, solve by solve, is in [`out/r2_readings.txt`](out/r2_readings.txt).

**The mechanism.** For the short spans it is the one Part 1 measures. Collocation with no boundary condition is well
conditioned only when an interval's phase span $2\omega L$ is large: Part 1 finds 30 enough and 10 not, at every $w$.
Bisection lowers the span, so it cannot rescue a short segment.

**For the longer spans the mechanism is not established.** The partition is the one `terms.md` §1.2 fixed: split at
the break points, one interval per decade, bisected to 6 levels. Nothing here is against production's code.

**Impact.** Reading 3 holds at 26–40 of 50 $k$ on QCD, by sector and $z_{\rm top}$. Readings at a point in a failed
interval, or whose phase runs through one, are counted as failed.

**Next step, not taken:** what a solver would do over a short segment is a design question for the solver, which this
prompt does not answer.

## 4. Two of QCD's three break points are jumps in $H$, and $\alpha$ jumps with them (observation)

**The measurement.** These are production's own functions.
- **At $z = 4.25\times10^7$ ($u = 17.566$):**
  - `Gk_omegaEff_sq_leading` $= (k/H)^2$ jumps by $-3.928\times10^{-3}$ relative, to $h = 10^{-10}$. So $H$ jumps by
    $+0.197\%$.
  - $K_c$'s $\alpha$ jumps by $-1.966\times10^{-3}$, at every $k$ and in both sectors.
  - `Gk_omegaEff_sq_correction` jumps by $+4.19\times10^{-3}$ of itself.
- **At $z = 8.6\times10^{11}$:** $\alpha$ jumps by $-5.4\times10^{-4}$ to $-1.8\times10^{-3}$ in $T$ (13 of 34 jumps
  read from accepted intervals at 1e-10) and $-9.8\times10^{-5}$ to $-1.8\times10^{-3}$ in $G$ (23 of 34). None is
  within $B$.
- **At $z = 1.19\times10^{10}$:** $\alpha$ jumps by at most $6.5\times10^{-6}$ ($T$) and $2.8\times10^{-4}$ ($G$);
  46 of 86 ($T$) and 77 of 86 ($G$) are within $B$ at 1e-10. $Q$'s continuity was read only at the largest jump
  (terms.md §3.2), which is at $z = 4.25\times10^7$.

`BackgroundModel._cosmology_break_points`'s docstring already says two of the three are genuine jumps. This prompt
measures what they do to the phase. Source: [`out/r2_tables.md`](out/r2_tables.md), "Break points on QCD" and "$Q$'s
continuity".

**Consequence for the readings.** Reading 4 ("the break points need no re-matching") does not hold: 230 of 880 jumps
are within $B$, 535 are beyond it, and 115 have a side in a failed interval.

**Not an issue against production.** The jumps are the equation of state's own. They bear on how an exact phase is
carried across a break point, which this prompt does not decide.

## 5. The phase budget is not a bound on QCD (observation)

- **On LambdaCDM,** the a-priori bound $\sum\int\alpha_{\rm lead}\lvert\delta y\rvert\,dt$ ($4.5\times10^{-12}$–$1.3\times10^{-7}$ rad)
  exceeds the observed tolerance difference at $z = 0.1$ by more than $10^6$.
- **On QCD it does not bound it.** At some $k$ the observed difference reaches $8\times10^{-6}$ ($T$) and
  $2\times10^{-5}$ ($G$), and the smallest ratio of budget to observed is $8\times10^{-5}$.
- **Where that happens.** Some of these cells have failed intervals above the stop, but not all. In
  $G$, $z_{e3}$, $k = 9.56\times10^7$ both degree-24 solves accepted every interval and still differ by
  $1.94\times10^{-5}$ rad at $z = 0.1$. In $G$, $z_{e3}$, $k = 7.1\times10^5$, degrees 24 and 32 (both at 1e-11, no
  failed interval) differ by $1.9\times10^{-5}$ rad, with $\alpha$ at the stop differing by $1.7\times10^{-5}$.
  The acceptance test (Newton update, residual and trailing coefficients each $\le$ `tol`) did not separate them.

Source: [`out/r2_readings.txt`](out/r2_readings.txt), "PHASE BUDGET" and "SELF-CONVERGENCE".

## 6. Nothing else
