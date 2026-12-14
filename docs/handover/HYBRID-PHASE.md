# The hybrid phase: collocation from a deep start, carried up to the hand-over by Kummer's equation

`handover` prompt 18, 2026-12-14. Prompt: [`prompts/handover/18-hybrid-phase-from-a-deep-start.md`](../../prompts/handover/18-hybrid-phase-from-a-deep-start.md).
Log: [`prompts/handover/logs/18-hybrid-phase-from-a-deep-start.md`](../../prompts/handover/logs/18-hybrid-phase-from-a-deep-start.md).
Records: [`hybrid-phase/`](hybrid-phase/). The readings were fixed in advance in
[`hybrid-phase/terms.md`](hybrid-phase/terms.md) (SHA-256 `a287a196…`), and the issues found are in
[`hybrid-phase/issues.md`](hybrid-phase/issues.md).

**This document recommends nothing.** In particular it says nothing about the hand-over window, the junction or the
solver's design. Every number is from [`out/p3_readings.txt`](hybrid-phase/out/p3_readings.txt) or
[`out/p3_tables.md`](hybrid-phase/out/p3_tables.md). Those are written by `scripts/p3_readings.py` from the runs'
JSON: [`out/p1_standins.json`](hybrid-phase/out/p1_standins.json) and the eight Part 2 shards
`out/p2_hybrid_shard{0..7}of8.json`.

**Definitions.**
- **$y$, $\alpha$, $R$:** $y = \ln(\alpha/\alpha_{\rm lead})$ in $t = \ln(1+z)$, with $\alpha = d\theta/dt$ and
  $\alpha_{\rm lead} = (1+z)\sqrt A$. $p = d\ln\alpha/dt$. The residual phase is
  $R = \int\alpha_{\rm lead}\,{\rm expm1}(y)\,dt$ (prompts 16 and 17).
- **$z_{en}$:** where $k/(aH) = e^n$.
- **A setting** is ($K_c$ degree, $K_c$ tol, $K$ tol), from $\{24, 32\}\times\{10^{-10}, 10^{-11}\}^2$. The reference
  setting is (24, $10^{-11}$, $10^{-11}$).
- **The band:** $B = 10\times\max$(tolerances). **The phase target:** $10^{-9}$ rad.

## 1. What the hybrid is

- **Below a junction $z_j$:** $K_c$, prompt 17's collocation solver with no boundary condition (copied unchanged).
  It runs from $z_j$ down to $z = 0.1$. Its domain is cut at QCD's break points, partitioned by decades of $x$, and
  bisected where an interval is not accepted.
- **Above the junction:** $K$, prompt 16's Kummer initial-value arm (copied unchanged): $(y, p, R)$ by Radau with
  its analytic Jacobian. It is integrated upward in $t$ from $z_j$ to $z_{e2}$, starting from $K_c$'s $y$, its
  spectral $p$, and $R$ at $z_j$. $R$ is continuous at the junction by construction.
- **The junction** is nominally $z_{en}$, for $n = 4, 5, 6$.
  - **The per-$k$ rule:** if the first break point below $z_{en}$ is less than $\Lambda_j = 150$ rad below it,
    measured as $2[x(u_b) - x(z_{en})]$, the junction moves to just below that break point ($u_b - 10^{-12}$). $K$
    then crosses it.
  - The $k$ a 100-rad threshold would move are reported beside it.
- **$K$ at a break point:** it stops $10^{-12}$ below it and restarts $10^{-12}$ above it with the same
  $(y, p, R)$, as the prompt states.
  - A variant "c", stated in `terms.md` §1.4 before any run, restarts instead with the solution and its derivative
    continuous, as the numerical integrations carry them: $\alpha$ continuous, and $p$ jumping by $-\Delta a_t$.
  - A variant "q" integrates $(y, q, R)$, with $q = p/(2\alpha_{\rm lead})$.
- **The domains:**
  - **Part 1:** prompt 16's constant-$w$ stand-ins, against their 40-digit Bessel references, with
    $x_j \in \{x(e^4), x(e^5), x(e^6), 10^3\}$.
  - **Part 2:** production's LambdaCDM (1778 nodes) and QCD (2034 nodes) backgrounds, all 50 production $k$, both
    sectors, $n = 4, 5, 6$.
- No Ray, no store, no lock, no change to production.

## 2. The copies and the controls

- **The copies are byte-identical** to their sources, and were checked again at the end:
  - `scripts/from_16/`: `ep_common.py`, `s01_references.py`, `s03_K.py`, `s04_Kc.py`;
  - `scripts/from_17/`: `cd_common.py`, `kc_solver.py`, `p2_backgrounds.py`, `a1_start_depth.py`.

  Their SHA-256s are in the log. In the new layout they are imported through `scripts/hp_common.py`, which corrects
  two paths in `cd_common`'s module namespace and edits no copy (log, deviation 1).
- **The controls hold**, both of them, exactly ([`out/c00_controls.txt`](hybrid-phase/out/c00_controls.txt)):
  - **C1,** prompt 16's $K$ cell `T w=2/9 x_s=1000`: 8 of 8 lines identical to `exact-phase/out/s03_K.txt`;
  - **C2,** prompt 17's cell QCD $k = 1.1255\times10^8$ $T$ at $e^5$: 6 of 6 lines identical to
    `collocation-domain/out/a1_start_depth.txt`.

## 3. Part 1: the constant-$w$ stand-ins

- **At production's hand-over, the hybrid is within its band everywhere.** Over the nine points
  $x(e^3) + 2\pi i/8$, in every sector, $w$, $x_j$ and setting, the largest error over $B$ in $\alpha$ or `dlnM_dz`
  is at most $1.95\times10^{-2}$ (base settings).
  - It does not depend on $x_j$. At degree 24 the worst over $B$ was $1.7\times10^{-2}$ at $x(e^4)$, $1.95\times10^{-2}$ at $x(e^5)$,
    $1.45\times10^{-2}$ at $x(e^6)$ and $1.8\times10^{-2}$ at $10^3$.
  - The error is set by $K$'s tolerance, not $K_c$'s. For example, at $T$, $w = 2/9$, $x_j = x(e^5)$, $|e_\alpha|$
    at the hand-over is $2\times10^{-14}$ at $K$ tol $10^{-11}$ and $6\times10^{-13}$ at $10^{-10}$, whatever $K_c$'s
    tolerance.
- **Phase:** $|E| \le 5.5\times10^{-13}$ rad for every anchor ($x(e^3)\to x_j$, $x(e^3)\to x_{\rm prod}$,
  $x_j\to x(e^3)$) and every base cell.
- **Junction error and admixture.**
  - $K_c$'s error at $x_j$ is $\delta_j \le 1.6\times10^{-15}$.
  - $K$'s $2\theta$ admixture over $x(e^2)\le x\le x_j$ is at most $6.0\times10^{-13}$, by the s03-style fit, with the
    self-fit beside it agreeing.
  - So the admixture is $K$'s own, at its tolerance. It is typically $10^2$–$10^3$ times $\delta_j$, and it is below
    $B$ by a factor of $1.7\times10^3$ or more.
- **Variant q** is worse: admixture up to $8.4\times10^{-12}$, hand-over error up to $0.24\,B$.
- **$K$'s cost.**
  - Steps per cycle are at most 94 ($x(e^4)$, $T$), and below 42 from $x(e^5)$.
  - Steps at $10^{-11}$ are 1.0–4.5 times those at $10^{-10}$. No run was capped.
  - Wall time against $K_c$ alone from $x(e^3)$ (prompt 17's domain), median by $x_j$: ×19.5 ($e^4$), ×23.5 ($e^5$),
    ×26.5 ($e^6$), ×33 ($10^3$).
  - Against prompt 16's residual table: ×2.2–3.5 in wall time, ×0.6–0.95 in $Q$ evaluations.

## 4. Part 2: the junctions

On LambdaCDM there are no break points, and no junction moved. On QCD the first break point below $z_{en}$ is
$1.19\times10^{10}$ or $8.64\times10^{11}$. The full list, with each span and the new $z_j$, is in `p3_tables.md`
("the junctions").

| $n$ | QCD $T$: moved at 150 rad (at 100) | QCD $G$: moved at 150 rad (at 100) | cells where $K$ crosses a break point ($T$, $G$) |
|---|---|---|---|
| 4 | 15 (12) | 10 (7) | 39, 34 |
| 5 | 6 (5): $k$ = 3.64, 4.29, 5.05, **5.94**$\times10^6$; 2.55, 3.00$\times10^8$ | 5 (4): 3.64, 4.29, **5.05**$\times10^6$; 2.55, 3.00$\times10^8$ | 42, 41 |
| 6 | 2 (2): 9.70$\times10^6$, 1.14$\times10^7$ | 1 (1): 9.70$\times10^6$ | 46, 45 |

- **In bold:** the $k$ at $n = 5$ that 150 rad moves and 100 rad does not.
- **Where the moved junctions go.** Every moved junction lands at $z_j = 1.187214\times10^{10}$ or
  $8.644781\times10^{11}$. The next segment below it spans $4.6\times10^3$–$2.1\times10^5$ rad.
- **The review's cell.** QCD $T$ $k = 3.640\times10^6$, $n = 5$: $z_{e5} = 1.2444\times10^{10}$, and the break
  point $1.1872\times10^{10}$ is 8.25 rad below it. The junction moves to $z_j = 1.187214\times10^{10}$.

## 5. Part 2: accuracy

### 5.1 Every $k$ solved, and self-convergence

- **$K_c$ accepted every interval, and $K$ completed, in every cell at every setting.** That is 600 cells × 8
  settings (reading 3).
- **The stricter test held at every setting** in every cell at $n = 5$ and $n = 6$. The largest accepted condition
  numbers were 236 ($T$) and 107 ($G$) at $n = 5$. At $n = 4$, one QCD cell per sector exceeded $10^4$
  ($1.19\times10^4$, $5.31\times10^5$).
- **Self-convergence over the eight settings** (largest difference from the reference setting):

| model | sector | $n$ | $\alpha$ at stop | `dlnM_dz` at stop | $R(z_{\rm stop}) - R(0.1)$ | any $R$ point |
|---|---|---|---|---|---|---|
| LambdaCDM | $T$ | 5 | $3.2\times10^{-12}$ | $2.0\times10^{-11}$ | $1.3\times10^{-12}$ | $1.3\times10^{-12}$ |
| LambdaCDM | $G$ | 5 | $2.2\times10^{-16}$ | $4.9\times10^{-15}$ | $5.5\times10^{-14}$ | $5.5\times10^{-14}$ |
| QCD | $T$ | 5 | $1.8\times10^{-10}$ | $8.1\times10^{-10}$ | $8.5\times10^{-11}$ | $1.1\times10^{-10}$ |
| QCD | $G$ | 5 | $6.9\times10^{-11}$ | $2.0\times10^{-9}$ | $4.4\times10^{-11}$ | $5.8\times10^{-11}$ |
| QCD | $T$ | 4 / 6 | $6.5\times10^{-10}$ / $1.7\times10^{-11}$ | | $5.2\times10^{-10}$ / $7.1\times10^{-12}$ | |
| QCD | $G$ | 4 / 6 | $3.5\times10^{-10}$ / $1.1\times10^{-11}$ | | $1.7\times10^{-10}$ / $4.5\times10^{-12}$ | |

- **Across junction depths** at the reference setting, the largest difference among $n = 4, 5, 6$:
  - LambdaCDM: $7\times10^{-14}$ in $\alpha$ and $4\times10^{-14}$ rad in $R(z_{\rm stop}) - R(0.1)$.
  - QCD $T$: $2.5\times10^{-5}$ and $2.1\times10^{-4}$ rad (at $k = 3\times10^8$).
  - QCD $G$: $2.9\times10^{-5}$ and $1.4\times10^{-5}$ rad.
  - The QCD differences come from whether $K$ or $K_c$ spans $8.64\times10^{11}$ (§6).
- **Self-convergence does not see what happens at a break point.** The restart's error (§5.3) is the same at every
  setting.

### 5.2 Against the clean $K_c$ (prompt 17's, from $z_{e3}$, re-solved here) and $L_x$

At $n = 5$, hybrid at the reference setting against the clean $K_c$ at (24, $10^{-11}$):

| model | sector | eligible cells | $R$ within $10^{-9}$ rad | worst $R$ | $\alpha$ at stop within $10^{-10}$ | worst $\alpha$ |
|---|---|---|---|---|---|---|
| LambdaCDM | $T$ | 50/50 | 50 | $6.1\times10^{-14}$ | 50 | $8.8\times10^{-14}$ |
| LambdaCDM | $G$ | 50/50 | 50 | $3.1\times10^{-14}$ | 50 | $8.9\times10^{-16}$ |
| QCD | $T$ | 25/50 | 19 | $3.2\times10^{-7}$ ($k = 2.23\times10^6$) | 15 | $2.4\times10^{-7}$ |
| QCD | $G$ | 34/50 | 31 | $2.1\times10^{-5}$ ($k = 1.84\times10^8$) | 31 | $4.0\times10^{-5}$ |

- **Eligible on QCD** means the clean $K_c$ was solved at all four settings with every accepted condition number
  $\le 10^4$.
- **Where they differ,** the two disagree about what happens at a break point (§6). The clean $K_c$ is
  non-oscillatory on each side of it; the hybrid's $K$ carries one solution across.
- **On LambdaCDM against $L_x$** at $x \ge 10^3$: $\alpha$ within $1.5\times10^{-12}$ ($T$) and $2.2\times10^{-16}$
  ($G$); $R$ from $x = 10^4$ within $5.0\times10^{-13}$ and $4.6\times10^{-17}$ rad.

### 5.3 The numerical check, beside production's present representation

The representation is production's form $B\sqrt{H_s/H}\,\omega^{-1/2}[e^{F.{\rm delta}}]\sin(\theta+\delta)$. It is
matched at the numerical stop by production's formula, and read at every source-grid sample from the stop to $z_{e6}$.

- **The bar:** worst $|{\rm rep} - {\rm num}|/{\rm envelope} \le 10\times$ the numerical solution's own error.
- **The own error,** from tighter re-runs, is at most $3.9\times10^{-8}$ ($T$) and $2.8\times10^{-7}$ ($G$) at
  production's tolerances, and $2.3\times10^{-9}$ and $3.3\times10^{-9}$ at the tight level.

| model | sector | within the bar, $n$ = 4 / 5 / 6 | worst hybrid / own | production's present representation, worst |
|---|---|---|---|---|
| LambdaCDM | $T$ | 50 / 50 / 50 | 1.03 | $1.41\times10^{-4}$ |
| LambdaCDM | $G$ | 50 / 50 / 50 | 1.02 | $2.6\times10^{-7}$ |
| QCD | $T$ | 37 / 37 / 37 | $1.4\times10^4$ | $4.96\times10^{-3}$ |
| QCD | $G$ | 36 / 36 / 36 | 830 | $1.69\times10^{-3}$ |

- **On LambdaCDM the hybrid reproduces the numerical $T$ and $G$ to within their own error,** at production's
  tolerances and at the tight level alike.
- **On QCD it fails where $8.64\times10^{11}$ lies between the stop and $z_{e6}$:** $k \ge 4.22\times10^7$ ($T$, 13
  $k$) and $k \ge 3.59\times10^7$ ($G$, 14 $k$).
  - With the prompt's restart, the error is $1.7$–$4.1\times10^{-4}$ ($T$) and $5.6\times10^{-5}$–$2.1\times10^{-4}$
    ($G$).
  - With the variant "c" it is $6.88$–$6.89\times10^{-5}$ in every one of them. That is $\tfrac12\Delta H/H$ at that
    point, from the representation's amplitude, not the phase.
  - See `[18-k-restarted-with-the-same-state-…]` and `[18-the-representations-amplitude-jumps-with-h-…]` in
    [`issues.md`](hybrid-phase/issues.md).
- **At the tight level, the cells where $K_c$ spans $1.19\times10^{10}$ inside the window also fail:** $T$ at
  $k = 7.0, 8.2\times10^6$ ($n = 5$; also 5.0 and $5.9\times10^6$ at $n = 4$). The error is
  $5$–$10\times10^{-8}$ against an own error under $10^{-9}$. At production's tolerances they pass, at 2.5–4.5 times
  the own error.

## 6. The admixture above the junction and above each break point

- **LambdaCDM:** above the junction, $K$'s $2\theta$ admixture is at most $8\times10^{-4}\,B$ ($T$) and
  $4\times10^{-6}\,B$ ($G$). It is under $\max(\delta_j, B)$ in all 400 (cell, setting) pairs per sector. The
  self-fit's rms is often at or above its amplitude: there is nothing to resolve.
- **QCD, junction window:** where the window spans at least two cycles, the self-fit is under $\max(\delta_j, B)$ in
  304 of 384 pairs ($T$) and 364 of 392 ($G$).
  - The windows that are not are the ones starting at a break point $K$ crossed. For a moved junction, the window
    above the break point it moved past is its first.
  - A window under one cycle (a junction just below a break point) gives a degenerate fit. At $k = 2.16\times10^8$,
    $T$, $n = 5$, it gives 0.0087 over 0.99 cycles, where the fit against the clean $K_c$ gives $1.1\times10^{-11}$.
- **Above a break point** (QCD; fit amplitude, the same at every setting):

| break point | sector | prompt's restart | variant "c" | source |
|---|---|---|---|---|
| $1.19\times10^{10}$ | $T$ | $\approx 2\times10^{-7}$ (e.g. $1.98\times10^{-7}$ at $k = 3.64\times10^6$, $n = 5$) | the same | `wPerturbations`' derivative jumps; $\alpha_{\rm lead}$ does not |
| $8.64\times10^{11}$ | $T$ | $2.9\times10^{-4}$ ($k = 2.16\times10^8$) | $6.0\times10^{-4}$ | $\alpha_{\rm lead}$ $-5.3\times10^{-4}$, $\epsilon$ $-9.4\times10^{-3}$ |
| $8.64\times10^{11}$ | $G$ | $2.5$–$3.4\times10^{-5}$ | $1.38\times10^{-4}$ | $\alpha_{\rm lead}$ $-1.4\times10^{-4}$, $\epsilon$ $-9.4\times10^{-3}$ |

- **What $K$ carried across.**
  - With the prompt's restart, $\alpha$ jumps by exactly $\alpha_{\rm lead}$'s jump: $-5.270\times10^{-4}$ ($T$),
    $-1.377\times10^{-4}$ ($G$), $-2\times10^{-12}$ at $1.19\times10^{10}$.
  - With the variant "c", $\alpha$ is continuous ($\le 2\times10^{-16}$), and $p$ moves by $+8.7\times10^{-3}$ ($T$)
    and $+9.4\times10^{-3}$ ($G$).
  - Every crossing is listed in `p3_tables.md` ("what K carries across a break point").
- **Against prompt 17's $K_c$ $\alpha$ jumps.** Prompt 17's reading 4 measured the jump in $\alpha$ between the two
  sides' non-oscillatory solutions. The admixture the continued solution carries above a break point is set by the
  jump in $p/(2\alpha)$ as well. At $1.19\times10^{10}$ that term dominates: $\alpha$'s jump is $\sim10^{-12}$, the
  admixture $2\times10^{-7}$. Where the clean $K_c$ spans the break point, its $y$ and $p/(2\alpha)$ jumps and the
  admixture they predict are set beside each window in `p3_tables.md` ("the admixture above the junction…").

## 7. The repair's size

At $n = 5$, the largest of $|R.{\rm delta} - \rho.{\rm delta}|$, $|M_h/M_{\rm prod} - 1|$ (matched) and the `dlnM_dz`
difference, over the stop and the points below it. Beside it are prompt 17's, at $z_{e3}$ and degree 24, over its
cells with a size (no failed point).

| model | sector | tol | material / below `TLG` / negligible | range | prompt 17 |
|---|---|---|---|---|---|
| LambdaCDM | $T$ | both | 50 / 0 / 0 | $1.34\times10^{-4}$ | 50 / 0 / 0, $1.34\times10^{-4}$ |
| LambdaCDM | $G$ | both | 0 / 2 / 48 | $4.4\times10^{-12}$–$1.31\times10^{-8}$ | 0 / 2 / 48, $1.31\times10^{-8}$ |
| QCD | $T$ | $10^{-10}$ ($10^{-11}$) | 50 / 0 / 0 | $2.7\times10^{-5}$–$1.0\times10^{-2}$ | 43 of 43 (40 of 40) material, up to $3.05\times10^{-3}$ ($1.92\times10^{-3}$) |
| QCD | $G$ | $10^{-10}$ ($10^{-11}$) | 50 / 0 / 0 | $2.0\times10^{-6}$–$4.2\times10^{-3}$ | 48 of 48 (47 of 47) material, up to $1.35\times10^{-3}$ ($1.10\times10^{-3}$) |

- **On LambdaCDM** the hybrid's repair equals prompt 17's.
- **On QCD** it is material at every $k$, both sectors, where prompt 17 had cells it could not size.
- **Its largest values** ($1.0\times10^{-2}$, `dlnM_dz` at $T$'s stop at $k = 4.22\times10^7$) are at the $k$ where
  $8.64\times10^{11}$ lies below the stop and above the junction. There they include the restart's error of §5.3.

## 8. Cost, as ratios

At the reference setting, medians over $k$ (max in brackets). The hybrid is $K_c$ below the junction plus $K$ above
it. "Clean $K_c$" is prompt 17's from $z_{e3}$; "residual" is production's `cached_phase_residual`. Walls are best of
three, taken with eight Part 2 processes and Part 1 running at once (log, deviation 7).

| model | sector | $n$ | hybrid / clean $K_c$ (wall) | hybrid / residual (wall) | hybrid / clean $K_c$ ($Q$) | hybrid / residual ($Q$) |
|---|---|---|---|---|---|---|
| LambdaCDM | $T$ | 4 / 5 / 6 | 14 / 23 / 28 (16 / 135 / 57) | 0.98 / 1.7 / 2.0 | 8.4 / 12 / 15 | 0.45 / 0.64 / 0.82 |
| LambdaCDM | $G$ | 4 / 5 / 6 | 2.3 / 2.9 / 3.3 | 0.11 / 0.13 / 0.15 | 1.6 / 1.9 / 2.1 | 0.08 / 0.09 / 0.10 |
| QCD | $T$ | 4 / 5 / 6 | 22 / 38 / 67 (172 / 163 / 276) | 1.4 / 2.1 / 3.5 (12 / 10 / 13) | 10 / 17 / 31 | 0.79 / 1.2 / 2.0 |
| QCD | $G$ | 4 / 5 / 6 | 11 / 25 / 44 (157 / 234 / 241) | 0.51 / 1.3 / 2.1 (8.9 / 12 / 12) | 6.9 / 14 / 24 | 0.38 / 0.79 / 1.4 |

- **The cost is $K$'s.** Its steps at the reference setting have median 789 ($T$) and 474 ($G$) on QCD at $n = 5$,
  and at most 8,661 and 11,738. Steps per cycle reach 662 ($T$) and 537 ($G$) on QCD, against at most 49 and 8 on
  LambdaCDM.
- **No step explosion.** Steps at $K$ tol $10^{-11}$ are 1.4–3.4 times those at $10^{-10}$ (LambdaCDM $G$'s
  0.2–25 is on runs of a few tens of steps). No pair exceeds 100×, and no run was capped (200,000 steps).
- **The variant q** takes 0.36–0.79 of the steps on QCD and agrees with the reference within $8.4\times10^{-11}$ rad
  in $R(z_{\rm stop}) - R(0.1)$. On LambdaCDM $G$ it takes 3–57 times more.

## 9. The readings of `terms.md`, as they came out

1. **"The hybrid is within tolerance at production's hand-over"** (Part 1, $x_j = x(e^5)$, degree 24): **holds**,
   in every $w$, sector and setting. Worst ratio to $B$ $1.95\times10^{-2}$.
2. **"$K$ carries no more than the junction's error."**
   - **Part 1:** holds, in 32 of 32. Worst admixture/$\max(\delta_j, B)$ $4.6\times10^{-4}$.
   - **Part 2, $n = 5$, self-fit:** holds in 400/400 (LambdaCDM $T$), 400/400 (LambdaCDM $G$), 304/400 (QCD $T$),
     364/400 (QCD $G$). Worst ratios $8.7\times10^7$ ($T$, a window of 0.99 cycles) and $2.9\times10^5$ ($G$).
   - **Beside it** (log addendum 1): the fit against the clean $K_c$ holds in 320/376 ($T$) and 380/400 ($G$).
3. **"The hybrid solves every $k$"** ($n = 5$, both models): **holds** — 50/50 in each model and sector, at all eight
   settings. The same at $n = 4$ and $n = 6$.
4. **"The phase does not accumulate"** ($n = 5$): **holds** at 50/50 in each model and sector. Worst
   $8.5\times10^{-11}$ rad (QCD $T$).
5. **"The hybrid agrees with the clean $K_c$"** ($n = 5$, eligible cells):
   - **holds** on LambdaCDM (50/50, both sectors);
   - on QCD, $R$ within $10^{-9}$ rad at 19 of 25 ($T$) and 31 of 34 ($G$), and $\alpha$ within $10^{-10}$ at 15 of
     25 and 31 of 34.
6. **"The hybrid reproduces the numerical $T$"** ($n = 5$, the bar at production's tolerances):
   - **holds** on LambdaCDM at 50/50 ($G$ too);
   - on QCD at 37/50 ($T$) and 36/50 ($G$), with the variant "c" no different in count. Production's present
     representation's worst errors are beside it in §5.3.
7. **"$K$'s cost is bounded":** **holds** — no pair over 100×, no run capped, in either part.
8. **"The repair is material"** ($n = 5$):
   - **material** at all 50 $k$ for LambdaCDM $T$, QCD $T$ and QCD $G$;
   - LambdaCDM $G$ **negligible** at 48 and **below `TLG`'s scale** at 2, as in prompt 17.
