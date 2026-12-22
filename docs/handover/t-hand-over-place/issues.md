# Handover prompt 28a — issues found and not fixed, and proposed narrowings

For the `handover` board's §3 and `docs/OPEN_ISSUES.md`, by the laptop session. The figures are from
[`out/tables_partA.md`](out/tables_partA.md) (A), [`out/tables_partB.md`](out/tables_partB.md) (B) and
[`out/tables_options.md`](out/tables_options.md) (C). Nothing here was fixed.

## I1. `[28a-the-stop-search-jumps-its-window-where-omega-is-small]`

`find_phase_extremum` (`LiouvilleGreen/integration_tools.py`) steps down by $2\pi/(16\,\omega_{\rm eff})$ where
$\omega_{\rm eff}^2 > 0$, and by $10^{-3}z$ where it is not. Where $\omega_{\rm eff}$ is small, one step can exceed the window.
- **From $z_{e0}$** it raises at 100 of 100 $(\text{model}, k)$ (table A.1).
- **From $z_{e1}$** it returns the first maximum at 94 of 100. At six QCD $k$, $5.05\times10^6$ to $1.14\times10^7$, it does not (table A.1a): at
  four it raises, and **at two it returns a deeper maximum with no error**.
- At three of the four the loop body never runs, so `current_deriv` is `None` and formatting the error message raises `TypeError`. The
  real reason is hidden.

- **Impact:** none today: the window starts at $z_{e3}$, where $\omega_{\rm eff}$ is well resolved, and today's stop is reproduced at 100 of 100.
  A window that starts near or above $x_T \approx 2$ would meet it, silently at some $k$.
- **Next step:** prompt 30, if its remedy searches from there: bound the step, and make the message safe when no sample was taken.

## I2. `[28a-t-and-g-share-one-top-efolds]`

`exact_phase.TOP_EFOLDS` is one constant read by both sectors' solves, with no recorded reason for sharing it. It is in the lookup key of both
sectors' WKB rows (`ep_top_efolds`). At top 0 the code reads `z_exit_subh_e0`, which production does not store: depths 1–6 only, with horizon
crossing under `z_exit`.
- **Impact:** raising the top for $T$ recomputes every $T$ and $G$ WKB row. Top 0 raises `AttributeError` in both sectors as the code
  stands. No value below $z_{e2}$ moved: for $T$ on production's models (table A.1), and for both sectors on the fixture (table B.8). $G$ on
  production's models was not measured.
- **Next step:** prompt 29 measures $G$ at a raised top. Prompt 30 decides whether the sectors keep one top.

## I3. `[28a-the-consumers-omega-is-worst-at-its-first-node]`

The consumer's $\omega$ is $\sqrt A$ plus the derivative of its $\phi$ spline. Its largest error over the first e-fold is mostly at the switch node, the
spline's end (1,199 of 1,200 points on LambdaCDM, 987 of 1,200 on QCD), and grows towards the horizon. On LambdaCDM the median is $7.9\times10^{-9}$ of $\omega$ at today's stop, $2.16\times10^{-8}$ at `min#1`,
$3.77\times10^{-7}$ at `N=1.5` and $1.12\times10^{-5}$ at `N=0` (tables A.4b and C.3). The exact phase evaluated directly is good to $1.55\times10^{-9}$ there.
- **Impact:** it sets (c) in $dT/dz$, and with it the bar's failures at $N \le 1.25$ on LambdaCDM. At today's stop it is far inside the bar. It bears on
  any hand-over shallower than about $N = 1.5$. `[22-the-scaled-dlnm-dz-spline-is-worse-in-the-top-end-interval]` is the same kind of
  end effect in another spline.
- **Next step:** read it on a refined grid (not done here), and against $\omega$ taken from the exact phase's own samples. Prompt 30.

## I4. `[28a-tphase-passes-prompt-25s-level-on-q-smooth-at-shallow-depth]`

On the fixture `Tphase` is above $L_{\rm phase} = 1.5\times10^{-7}$ of $S_N$ on `q-smooth` at $N = 0.75$ to 1.25 ($b = 0$) and 0.5 to 1.25 ($b = 0.2$), by up to 22.8 times. `Tamp` is above
$L_{\rm amp}$ there at $b = 0.2$, $N = 0.5$ and 1.0, by up to 2.25 times (table B.4). On `together` and `T-first` both stay below everywhere. It
sets the largest $|D|$ at those depths: $1.37\times10^{-5}$ at $b = 0.2$, $N = 1.0$, where the median is $6.37\times10^{-10}$.
- **Impact:** the median and the largest $|D|$ choose different depths, so a choice by the median accepts this. It is not referenced: the 16 Filon
  calls are at `together` 980.
- **Next step:** split `Tphase` into the phase and $\omega$ on `q-smooth` (I3 is a candidate), and reference one of its calls.

## I5. `[28a-the-numerical-side-has-a-floor-at-qcds-discontinuity]`

On QCD, where the numerical region contains the discontinuity $z = 8.6448\times10^{11}$, the consumer's $dT/dz$ and $f$'s spline are worst in the grid interval
beside it. From `N=0` to `N=2.25` that sets (b) in $dT/dz$ at nearly every $k$ where (b) is the larger side (table A.6). Its median is $1.93\times10^{-6}$ at `min#1`
and $1.50\times10^{-6}$ at `N=1.5`. $f$'s is $1.66\times10^{-5}$ and $1.24\times10^{-5}$.
- **Impact:** no hand-over between `min#1` and `N=0` removes it, and refining the grid near the hand-over does not either (table A.7: a factor of 1 at the
  median). It makes the criteria Q8-b and Q8-c nearly flat on QCD.
- **Next step:** say whether the consumers' numerical-side splines should be split at a declared point, as the representation's pieces are. Prompt 30, with
  `[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`, which is the representation side's counterpart.

## I6. `[28a-compute-refuses-a-hand-over-above-the-turning-point]`

`TkWKBIntegration.compute()` raises where the Liouville–Green $\omega_{\rm eff}^2 < 0$ at $z_{\rm init}$ (`TkWKBIntegration.py:757`). That is every $k$ at
$N \le 0.75$, and QCD $k = 6.998\times10^6$ at $N = 1$ (table A.2). The exact phase solves at all of them.
- **Impact:** only if a hand-over is placed there. Three of the criteria's picks are (record §5).
- **Next step:** if one is chosen, say what the check protects now that the stored phase is the exact one. The user expects that the region will be ruled out;
  the record's §3 sets out what was measured for and against.

## I7. `[28a-g-seed-comment-no-longer-describes-the-fixture]`

`G_SEED_EFOLDS_SUBH`'s comment says it makes both factors of the fixture hand over at one depth. In prompts 28 and 28a $T$ moves and $G$ stays at 3.5, on purpose.
- **Impact:** a misleading comment. No value depends on it.
- **Next step:** correct it when prompt 29 or 30 settles $G$'s depth.

---

## Proposed narrowings

### `[05-numeric-region-is-now-the-accuracy-floor]` (source-remediation, assigned to prompt 30)

Narrowed 2026-12-22 by prompt 28a: **the numerical $T$'s consumer error keeps falling above $z_{e2}$, to a floor.**
- On LambdaCDM, in $T$: $4.50\times10^{-5}$ at today's stop, $7.35\times10^{-7}$ at `min#1`, $9.48\times10^{-9}$ at $N = 1.5$ and $7.42\times10^{-10}$ at
  $N = 1$ (medians over $k$).
- On QCD, in $T$: $3.35\times10^{-5}$, $4.51\times10^{-7}$, $1.23\times10^{-8}$ and $7.38\times10^{-9}$. In $dT/dz$ it stops at about $10^{-6}$ (I5).
- **Below about $N = 1.25$ the numerical region is no longer the floor** on LambdaCDM: the representation's $dT/dz$ is.
- **Still open:** the place, and the grid's density. Refining by two divides it by about 15 at today's stop and at `min#1`.

### `[06-source-spline-residual-vs-handover]` (source-remediation, assigned to prompt 30)

Narrowed 2026-12-22 by prompt 28a: **$f$'s spline falls to a floor on production's grid, and stops bounding $D$ on the fixture.**
- Production's grid, medians: LambdaCDM $2.52\times10^{-4}$, $2.34\times10^{-6}$, $5.75\times10^{-8}$ at today's stop, `min#1` and $N = 1.5$, with a floor of
  $1.91\times10^{-8}$; QCD $2.25\times10^{-4}$, $1.66\times10^{-5}$, $1.24\times10^{-5}$ (I5).
- The fixture: `f` bounds $|D|$ at 11 of 16 rungs at $N = 2.25$, at both $b$, and at none at $N \le 0.75$.
- **Still open:** as `[05-…]`.

### `[28-a-declared-point-in-the-first-interval-below-a-stop-fails-the-bar-in-dt-dz]` (prompt 28's I1)

Narrowed 2026-12-22 by prompt 28a (table A.4e). Over 24 points and 50 $k$:
- **The case recurs exactly once more in kind.** At QCD $k = 4.287\times10^6$, $N = 1$, the point is also in the first interval, but no sample of (c) falls in it, so
  its size there is not known.
- **The original case is unchanged:** $2.51\times10^{-6}$ in $dT/dz$, 10 times the bar, at $k = 3.696\times10^5$, `max#1` (prompt 28's #2).
- **One new case** has one interval above the point: $k = 2.626\times10^6$, $N = 0.5$, $7.91\times10^{-7}$, 3.1 times the bar.
- Every other newly-in-band point is at most $4.34\times10^{-8}$ on its interval.
- **It matters only for a hand-over at one of those labels.** It does not occur at `min#1` or at $N = 1.5$.

### `[28-q-smooths-f-term-does-not-move-with-the-t-depth]` (prompt 28's I3)

Narrowed 2026-12-22 by prompt 28a: **it does move, but only above $N = 1.5$** (table B.6). The median of $|A_f(N)|/|A_f(3.5)|$ over `q-smooth`'s five rungs is 0.99 ($b = 0$)
and 0.97 ($b = 0.2$) at $N = 1.5$, 0.78 and 0.83 at 1.25, and 0.081 and 0.046 at 1.0.
- So what sets it is an error in $z$ that a hand-over leaves in the numerical region until $N$ is between 1.5 and 1.0.
- **Still open:** where it is in $z$. The depth at which it drops is new evidence, not an answer.
