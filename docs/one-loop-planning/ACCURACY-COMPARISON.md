# How accurate is our source integral, and how accurate is arXiv:2609.29078's?

**Date:** 2026-12-23 · **Tree:** `handover-remedial` at `9329bfa54` plus the scripts below ·
**Author:** Claude Opus 5.6 · **Status:** measurement, taken before `handover` prompt 30, as material
for the collaborators' report. No production file changed. Companion to
[`QCD-CROSSOVER-KERNELS-REVIEW.md`](QCD-CROSSOVER-KERNELS-REVIEW.md), which scored only their
trapezoid rule.

**Amended twice on 2026-12-23.** First, after the paper's published kernel table was read: §2a is new, and
answer 1, §4 and §5 were rewritten to match. Then §2b, answers 6 and 7 and the row "interpolation
removed" were added. **Amended 2026-12-24:** §3a is new, with answer 8 and items 3 and 6 of §5.

Everything outside §2a and §2b's source term is **exact radiation domination**, where Kohri and Terada's integral is a
reference good to $3\times10^{-14}$. §2a scores the paper on its own thermal history, QCD crossover
included. Only §3a touches **our** code on the QCD background, and only for where $T$ starts.

## The answers

**1. How accurate are the paper's kernels?** About **1 %**.
- **Their published table, against an accurate solution on their own background:** half of a flat
  spectrum comes from kernels that are wrong by more than $0.9\times10^{-2}$ at $10^{-3}$ nHz,
  $1.0\times10^{-2}$ at 3.4 nHz and $0.3\times10^{-2}$ at 66 nHz. The flat-spectrum integral itself is low by
  0.9 to 1.1 % at all three (§2a).
- **In exact radiation**, from our re-implementation of their method: $1.2\times10^{-2}$ in the median over 20
  kernels, from $1.3\times10^{-3}$ to $5\times10^{-2}$ (§2).
- The re-implementation reproduces their table to $3\times10^{-5}$ or better in the median, so the two agree.

**2. How accurate are ours, on the same kernels?**

| | median | largest |
|---|---|---|
| the paper, everything together | $1.2\times10^{-2}$ | $5.0\times10^{-2}$ |
| the paper, interpolation removed | $9.0\times10^{-4}$ | $7.8\times10^{-3}$ |
| the paper, trapezoid rule alone | $7.1\times10^{-4}$ | $7.1\times10^{-3}$ |
| **ours, as the code is today** | $3.4\times10^{-5}$ | $4.9\times10^{-4}$ |
| **ours, hand-over at $N=1.5$** (prompt 30, not built) | $5.0\times10^{-6}$ | $5.3\times10^{-6}$ |
| ours, that and a series start for $T$ (not built, not scheduled) | $2.0\times10^{-8}$ | $2.0\times10^{-7}$ |
| ours, Levin quadrature alone, exact ingredients | $5\times10^{-15}$ | $1\times10^{-13}$ |

Ten kernels in exact radiation, $x_c = k\tau = 400$. The paper's rows are the
re-implementation. The figure is the kernel's error over its oscillation envelope. Ours is scored
over the code's own integration range; the piece above that range is §3's "head".

**3. Are we doing better?** Yes: by about 330 times today in the median, and by about 2,300 once
prompt 30 lands. If they removed the interpolation error, the factors would be about 26 and 180.
Against their quadrature alone the factor today is about 20.

**4. Is $10^{-6}$ to $10^{-7}$ our accuracy?** Not quite, in either direction.
- It is what 28a's fixture shows with $T$ handed over near $N = 2.25$. The code today is worse.
- At $N = 1.5$ that fixture shows $1.5\times10^{-8}$ in the median and $1.7\times10^{-7}$ at worst. But it
  feeds the integral *exact* samples of $T$, so it cannot see the error of $T$'s starting condition.
  With production's own solve for $T$ that error is $5\times10^{-6}$ and dominates.

**5. What limits each?** Neither side is limited by its quadrature rule.
- Theirs: reading the transfer functions by linear interpolation from about 1,130 samples.
- Ours today: splining the oscillating numerical $T$ and source before the hand-over.
- Ours after prompt 30: starting $T$ from $T = 1$, $T' = 0$ five e-folds outside the horizon, which is
  `[00-tk-superhorizon-ic-series]` in [`docs/OPEN_ISSUES.md`](../OPEN_ISSUES.md).

**6. Does their source term matter?** Not in radiation, where their coefficients are the correct ones. On
their own background it is their **largest error in the PTA band**: it lowers the flat-spectrum
integral by 12 % at 9.6 nHz and 10 % at 27 nHz (§2b). This rests on the September review's derivation of
the correct source.

**7. Is $k\tau = 400$ late enough?** Not to better than a few per cent. In radiation the averaged kernel there
is typically 3.7 % from its late-time value, and the flat-spectrum integral is 1.3 % low (§2b). This is a
choice of when to evaluate, and it would affect us equally if we stopped there.

**8. Is $5\times10^{-6}$ our limit after prompt 30?** Not in radiation: starting $T$ eight e-folds outside the
horizon instead of five gives $2\times10^{-8}$ to $3\times10^{-7}$ (§3a). **On QCD the start matters at $2\times10^{-3}$ in the
median and $6\times10^{-3}$ at worst**, and an earlier start alone does not cure that: the sound speed has to
be corrected too.

## 1. What is scored

With $J = \int_0^{x_c}\bar x f(\bar x)\,(\sin\bar x, \cos\bar x)\,d\bar x$, the kernel is
$x_c I = J_c\sin x_c - J_s\cos x_c$ and the averaged kernel is $|J|^2/2$.

- $E_{\rm kernel} = |J - J_{\rm ref}|/|J_{\rm ref}|$. Every table uses it unless it says otherwise.
- $E_{\rm power} = \big||J|^2/|J_{\rm ref}|^2 - 1\big|$, the error of the averaged kernel. It is at most about
  twice $E_{\rm kernel}$.

$u = (t+s+1)/2$ and $v = (t-s+1)/2$. Our pipeline returns the kernel at one response time, so its $J$
comes from two, $x_c = 400$ and $400 + \pi/2$, each scored against its own reference.

## 2. The paper, one approximation at a time

`accuracy_fpt_pipeline.py`; full table in [`accuracy-comparison/fpt.md`](accuracy-comparison/fpt.md).
$E_{\rm kernel}$ over 20 kernels, $t = 0.1$ to 1000 at $s = 0$ and 0.5:

| approximation, alone | smallest | median | largest |
|---|---|---|---|
| start at finite time with $\Phi = 1$, $\Phi' = 0$ | 7.9e-6 | 1.5e-5 | 2.6e-4 |
| **linear interpolation of $\Phi$ and $\Phi'$** | 1.2e-3 | 9.5e-3 | 4.1e-2 |
| leading-order WKB continuation | 2.5e-5 | 2.7e-4 | 2.2e-3 |
| trapezoid rule | 8.1e-6 | 4.8e-4 | 1.0e-2 |
| **all together** | 1.3e-3 | 1.2e-2 | 5.0e-2 |
| all but the interpolation | 7.1e-5 | 8.0e-4 | 1.0e-2 |

All together, $E_{\rm power}$ is 1.3e-2 in the median and 5.3e-2 at worst.

- **The interpolation.** `eval_fast` reads the modes with `np.interp` from about 1,130 points spaced
  geometrically up to the WKB matching time. At the end of that range there are about 2.6 points per
  oscillation. More samples or a cubic would remove it, and would leave them near $10^{-3}$.
- **For a scale-invariant spectrum**, on their $(t,s)$ grid of 1,444 × 24, $x_c^2\mathcal P_h/A^2$ is:

  | kernel | value | against the exact kernel at $x_c = 400$ |
  |---|---|---|
  | exact, $x_c = 400$ | 19.494 | |
  | trapezoid rule alone | 19.493 | $-3\times10^{-5}$ |
  | all but the interpolation | 19.495 | $+8\times10^{-5}$ |
  | all together | 19.301 | $-9.9\times10^{-3}$ |
  | exact, late-time average | 19.748 | $+1.3\times10^{-2}$ |

  The trapezoid's errors cancel over the grid, so a smooth spectrum hides them; a narrow one would
  not. Stopping at $x_c = 400$ is a separate 1.3 % effect: a choice of when to evaluate, not a
  numerical error, but it counts if the result is quoted as the late-time value.

## 2a. The paper's published table, on its own background

`accuracy_fpt_published_table.py`; output in
[`accuracy-comparison/published-table.md`](accuracy-comparison/published-table.md), with every kernel and
the SHA-256 of each file read in the `.json` beside it. The table is `kernels_data/` of
`github.com/gfranciolini/QCD-SIGW` at commit `e9898f15`. The files are not copied here. Their code was read,
not run.

It is scored against an accurate calculation of the same thing: their $g_*(T)$, background, source
term, starting times and averaging window, with modes solved to $x = 400$ at `rtol` 1e-11 and
Gauss–Legendre quadrature. So only the numerical method differs. The reference agrees with a tighter one to
$10^{-6}$ at the six kernels tried. The score is $E_{\rm power}$, since the table holds averaged kernels.

| 1,320 kernels each, $t \le 28$ | $10^{-3}$ nHz | 3.40 nHz | 65.5 nHz |
|---|---|---|---|
| table's error, median weighted by share of a flat spectrum | 9.1e-3 | 1.0e-2 | 3.3e-3 |
| table's error in the flat-spectrum integral | −9.5e-3 | −1.1e-2 | −8.8e-3 |
| the same two without the interpolation (re-implementation) | 8.1e-4, +1.3e-4 | 9.2e-4, −6.2e-4 | 1.3e-3, −1.1e-3 |
| table against the re-implementation, median | 2.8e-5 | 4.8e-6 | 8.2e-6 |

By range of $t$, median over kernels: 3 to 4 % for $t < 0.3$ (2 % in one case), 5 to 7 % for $0.3 < t < 1$,
0.4 to 0.6 % for $1 < t < 3$ and 0.1 to 0.3 % above. The unweighted median over the whole grid, 5 to 6 %,
is mostly the 1,040 of 1,444 $t$ values packed around the resonance, so do not quote it.

- **The interpolation is the cause.** Reading the modes exactly, with every other approximation of theirs
  kept, brings the error down by 8 to 70 times in the integral and by 2.5 to 11 times in the weighted median.
- **Not every kernel is reproduced.** 278 of the 3,960 differ from the re-implementation by more than
  $10^{-3}$, by up to 0.4. The table's error at those points is as large as elsewhere. The likely reason is
  their sample count, which jumps between fixed sizes, so a rounding difference in the matching point changes
  the whole sample grid. That was not traced.
- **Their 19.7 benchmark is not in conflict.** Integrated on their full grid, the $10^{-3}$ nHz table gives
  19.65, 0.4 % below 19.73. In exact radiation their method gives 19.30. The difference is that node's
  background: it enters the horizon near 70 keV, with $e^+e^-$ annihilation not quite over ($w = 0.325$),
  which raises the integral by about as much as the interpolation and the finite $x_c$ lower it. So
  agreement with 19.7 at a few per mille does not bound the kernels' error. Which node or
  calculation the paper's own check used is not known here.

## 2b. Two errors that are not numerical

`accuracy_fpt_beyond_numerics.py`; output in
[`accuracy-comparison/beyond-numerics.md`](accuracy-comparison/beyond-numerics.md) and
[`beyond-numerics-band.md`](accuracy-comparison/beyond-numerics-band.md). Neither error is in any figure of §2
or §2a, where both sides share the source and the stopping time.

**The source term.** The review's §4.1 finds their three coefficients right only at $w = 1/3$. Here both
their source and the correct one go through §2a's accurate reference, on their background, so only the
coefficients differ. Averaged kernel, theirs over correct, minus one:

| $f$ / nHz | flat spectrum | typical size (median weighted by share of a flat spectrum) | $w$ at $k\tau$ = 1, 10 |
|---|---|---|---|
| $10^{-3}$ | −0.3 % | 0.2 % | 0.325, 0.333 |
| 3.40 | −3.4 % | 3 % | 0.235, 0.325 |
| 9.59 | **−12 %** | 11 % | 0.287, 0.304 |
| 27.0 | **−10 %** | 11 % | 0.311, 0.267 |
| 65.5 | −18 % | 17 to 24 % | 0.323, 0.266 |

- **NANOGrav's 14 bins run from 2.0 to 27.7 nHz**, so the last row is above the band.
- **It is largest where $w$ dips after the mode has entered**, not at entry. The coefficient furthest from
  right multiplies $\Phi'\Phi'/\mathcal H^2$, which dominates inside the horizon.
- **Sampling.** Halving the steps in $t$ and $s$ moves the flat-spectrum figure by at most 0.002 at the three
  frequencies tried ($10^{-3}$, 3.40 and 65.5 nHz). The typical size at 65.5 nHz moves from 17 to 24 %. The
  other two rows were not repeated.
- **Normalisation.** The correct source uses $N = (2/3)^2$, which assumes the mode starts in radiation.
  At their starting time $w$ is 0.322 to 0.333. Using that $w$ instead changes $N$ by 0.6 % at most, and the kernel by twice
  that, which does not alter the picture.
- **What it rests on.** The correct coefficients are the review's. `QuadSource.source_function` has the same
  ratios, but it comes from the same project's derivation, so it is not an independent check.

**Stopping at $k\tau = 400$**, in exact radiation. Half of a flat spectrum comes from averaged kernels more
than 3.7 % from the late-time value, and a tenth from ones more than 19 % away. The gap falls roughly as
$1/k\tau$, unevenly, at $s = 0.5$:

| $k\tau$ | $t$ = 0.1 | 0.3 | 0.6 | 1 | 1.6 | 3 | 10 |
|---|---|---|---|---|---|---|---|
| 400 | +5.3e-2 | −8.1e-2 | −8.2e-2 | +9.7e-3 | −4.3e-2 | −2.1e-3 | +9.7e-4 |
| 1600 | −2.2e-2 | −1.3e-2 | +8.3e-3 | +1.5e-3 | −1.2e-2 | −1.1e-3 | −2.3e-5 |
| 6400 | −3.3e-3 | +4.1e-3 | −4.3e-3 | +2.2e-3 | +2.4e-3 | +4.2e-4 | +1.0e-4 |

Their number of points grows in proportion to $k\tau$, so reaching a late-time value to $10^{-5}$ by their
method would need of order a thousand times more. This, rather than accuracy at $k\tau = 400$, is where
Levin quadrature should pay. That was not measured here: our own kernels were scored only at 400.

## 3. Ours, one ingredient at a time

`accuracy_our_pipeline.py`; output in [`accuracy-comparison/ours.txt`](accuracy-comparison/ours.txt).
It runs production's `evaluate_QuadSource_integral` at `rtol` 1e-7 with production's own numerical
solve for $T$. "Today" hands $T$ over at $x_T = 15.5$ and $G$ at 3.5 e-folds inside the horizon.
"Planned" hands both over at 1.5.

| $t$ | $s$ | paper, all | today | planned | planned, series start | head |
|---|---|---|---|---|---|---|
| 0.7 | 0 | 3.0e-2 | 5.2e-5 | 5.1e-6 | 6.9e-9 | 5.6e-6 |
| 1.5 | 0 | 5.0e-2 | 4.9e-4 | 5.3e-6 | 2.0e-7 | 1.1e-4 |
| 0.1 | 0.5 | 1.6e-2 | 4.5e-5 | 5.1e-6 | 2.0e-8 | 2.5e-5 |
| 0.3 | 0.5 | 1.1e-2 | 3.3e-5 | 5.0e-6 | 2.9e-8 | 1.8e-5 |
| 0.7 | 0.5 | 1.2e-2 | 1.1e-5 | 5.0e-6 | 2.1e-8 | 3.2e-6 |
| 1 | 0.5 | 6.1e-3 | 3.6e-5 | 5.0e-6 | 2.1e-8 | 6.1e-6 |
| 1.5 | 0.5 | 1.3e-2 | 1.7e-4 | 4.9e-6 | 9.4e-8 | 4.0e-5 |
| 3 | 0.5 | 3.2e-3 | 4.6e-6 | 5.0e-6 | 4.6e-9 | 5.3e-6 |
| 10 | 0.5 | 1.3e-3 | 1.2e-5 | 5.0e-6 | 7.9e-10 | 2.8e-6 |
| 30 | 0.5 | 3.5e-3 | 4.6e-6 | 5.0e-6 | 2.1e-9 | 2.0e-6 |

- **The starting condition.** At five e-folds outside the horizon $y = kc_s\tau = 0.0039$. Starting from
  $T = 1$, $T' = 0$ leaves $T$ too large by $y^2/6 = 2.5\times10^{-6}$ for ever. The integral has two $T$'s, so
  it is off by $5\times10^{-6}$, the same for every kernel. That is the "planned" column. Starting from
  $T = 1 - y^2/10$ removes it.
- **The head** is the integral from $\bar x = 0$ to where our source grid starts, here five e-folds outside
  the horizon. It is left out of the other columns of ours, and it is included in the paper's. In production
  only the largest $k$ start this late; at smaller $k$ the grid starts further outside and the head
  falls as $k^2$. **Including it here**, ours is $2.8\times10^{-5}$ median and $6.0\times10^{-4}$ largest today, and
  $9.7\times10^{-6}$ and $1.2\times10^{-4}$ planned.
- **Tightening `rtol`** to 1e-10 does not move the series column at the two kernels tried. What is left
  there is not the quadrature.
- **Where $G$ hands over matters today.** With $G$ handed over at $x = 4$ instead of 33, "today" was
  $5.3\times10^{-6}$ in the median, not $3.4\times10^{-5}$.
- **Check.** `--known-cell` repeats 28a's worst radiation cell (`together`, $x$ 980, $N = 3.5$). It gives
  $-3.12\times10^{-3}$ of the total, as 28a recorded. That is $1.5\times10^{-4}$ of the envelope: the total is near a
  zero of its oscillation. 28a's figures are fractions of the total, so they read larger than ours here.

28a's own end-to-end residue, $|{\rm total}_R/{\rm total}_{E'} - 1|$, recomputed from its checkpoint (16 cells
each, exact samples of $T$):

| $T$ handed over at $N$ | radiation: median / largest | $b = 0.2$: median / largest |
|---|---|---|
| 3.5 | 7.1e-5 / 3.1e-3 | 1.2e-5 / 6.5e-5 |
| 2.25 | 6.9e-7 / 6.1e-6 | 2.6e-7 / 3.2e-6 |
| **1.5** | 1.5e-8 / 1.7e-7 | 3.5e-9 / 1.1e-6 |
| 1.0 | 1.7e-9 / 7.8e-6 | 5.3e-10 / 1.1e-5 |

## 3a. Where $T$ starts (added 2026-12-24)

**In radiation the $5\times10^{-6}$ is not a floor.** `accuracy_our_pipeline.py --start`, output in
[`accuracy-comparison/t-start.md`](accuracy-comparison/t-start.md): both hand-overs at $N = 1.5$, $T$ and the
grid started $n$ e-folds outside the horizon. The error is over the code's own range; in
brackets, with the head counted.

| | $t=1$, $s=0.5$ | $t=1.5$, $s=0$ | $t=0.1$, $s=0.5$ |
|---|---|---|---|
| $n = 5$, as production | 5.0e-6 (4e-6) | 5.3e-6 (1e-4) | 5.1e-6 (3e-5) |
| $n = 6$ | 6.8e-7 | 8.3e-7 | 6.8e-7 |
| $n = 7$ | 9.3e-8 | 2.6e-7 | 9.1e-8 |
| $n = 8$ | 2.5e-8 (1e-8) | 2.8e-7 (6e-7) | 2.2e-8 (8e-8) |
| $n = 9$ | 2.1e-8 | 8.2e-8 | 1.5e-8 |
| $n = 8$, grid twice as dense | 1.4e-8 | 1.5e-7 | 6.9e-9 |
| $n = 5$ with the series | 2.1e-8 (6e-6) | 2.0e-7 (1e-4) | 2.0e-8 (3e-5) |
| the series, grid twice as dense | 6.5e-9 | 2.1e-7 | 1.2e-8 |
| the series, grid four times as dense | 5.3e-9 | 2.7e-7 | 1.4e-8 |

- An earlier start removes the error with no series, and shrinks the head too, which the series does not.
- Past about $2\times10^{-8}$ something else limits the error. It was not traced. $T$'s solver tolerance is a candidate.

**On QCD the start is a $10^{-3}$ effect, and starting earlier does not cure it.** `accuracy_t_start.py`,
output in [`accuracy-comparison/t-start-production.md`](accuracy-comparison/t-start-production.md): $T$ at
horizon crossing against a start at $n = 11$, on production's two backgrounds, its right-hand side and its
tolerances. Median / largest over the 50 $k$:

| $n$ | LambdaCDM | QCD | QCD, times $c_*(w^*)$ | QCD, that and a consistent $c_s^2$ |
|---|---|---|---|---|
| 5 | 2.5e-6 / 2.5e-6 | **1.9e-3 / 5.8e-3** | 1.3e-3 / 3.5e-3 | 2.5e-6 / 2.6e-6 |
| 7 | 4.6e-8 / 5.2e-8 | 5.9e-4 / 4.9e-3 | 8.3e-4 / 3.5e-3 | 4.5e-8 / 1.0e-7 |
| 8 | 6.2e-9 / 1.2e-8 | 2.4e-4 / 5.4e-3 | 2.7e-4 / 4.3e-3 | 5.9e-9 / 5.9e-8 |
| 9 | 8.3e-10 / 7.7e-9 | 1.7e-4 / 2.9e-3 | 1.6e-4 / 3.1e-3 | 1.5e-9 / 6.1e-8 |

Two causes, and both have to go:
- **$T = 1$ means something different at each $w$.** Outside the horizon the curvature perturbation is
  conserved, not $\phi$, so $\phi = c_*\zeta$ with $c_* \propto (1+w^*)/(5+3w^*)$. Spec 03 §0.2 applies $c_*$ outside $T$
  and requires $z_{\rm init}$ to sit deep in an epoch of constant $w$. On QCD five e-folds does not do that, and
  the two legs of one integral start at different $w^*$. `OneLoopIntegral` is a stub, so nothing applies $c_*$ yet.
- **The sound speed.** `wPerturbations` is $p/\rho$, not $dp/d\rho$
  (`[00-perturbation-sound-speed-is-p-over-rho-not-dp-drho]`). With it the curvature perturbation is not
  conserved outside the horizon, so the answer depends on the path as well as on $w^*$.

The sound speed alone would leave the change in $c_*$, up to $4.5\times10^{-3}$ at $n = 5$; $c_*$ alone leaves the third
column. With both put right, QCD behaves as LambdaCDM does. The last column takes $w$ and $c_s^2$ from the
background's own $H(z)$; it is a check, not a proposal for how to compute them.

**So our $T$ on QCD is uncertain at the few $10^{-3}$ level today**, before any effect of the sound speed inside the
horizon, which the audit puts at 0.05 to 0.6 rad across the PTA band. `handover` prompt 31 takes the start.

## 4. What this does not establish

**About the paper.**
- Three of its 110 frequencies were scored, on every eighth $t$ and third $s$, up to $t = 28$.
- $\Omega_{\rm GW}$ for a peaked spectrum was not computed. A narrow spectrum samples few kernels, so it
  averages the error less than a flat one does.
- Their background and source coefficients were taken as given. The review's §4.1 finds the coefficients
  wrong away from $w = 1/3$. That is separate from, and on top of, everything in §2 and §2a; §2b
  measures it.
- The correct source has not been checked by anyone outside this project.
- Not reported to the authors.

**About ours.**
- The background is constant-$w$, the grid is uniform at 100 per decade, and $G$'s seeds are exact.
- Only $x_c \approx 400$, where $G$ is read from its phase. At earlier response times $G$ is read from
  splined numerical rows. Prompt 29's **draft** finds errors there of 3.9e-3 (median over $k$ of the
  worst row) and 8.4e-3 (largest) on LambdaCDM today, and 2.8e-7 and 5.4e-7 with $G$ joined at 1.5.
- The QCD background. The paper is likely further off there for reasons of physics, not numerics (the
  review's §4.1 on its source coefficients). Prompt 29's draft also finds a 2e-3 ripple in our $G$ below
  $z = 4.25\times10^7$ that the hand-over does not cure.

## 5. For the report

1. Repeat §3 after prompt 30, on production's code and grid. The "planned" column is a prediction.
2. Quote kernels against the envelope. A fraction of the total at one response time diverges at each zero
   of the oscillation.
3. Take `handover` prompt 31 first (§3a). In radiation the start of $T$ is worth a factor of 20 to 230 at the
   three kernels tried.
4. For the paper, quote §2a: it is their own table. The fix on their side is small (more samples per
   oscillation, or a cubic), and they may want to hear of it before the comparison is circulated.
5. Have §2b's source term derived independently first. It is the larger finding, and the one that would
   change their spectra.
6. Quote no accuracy for our QCD kernels until the sound speed is corrected and prompt 31 has run (§3a).

## 6. Corrections to the September review

The review is left as written.
- **§4.3** gives their WKB phase error at matching as $1/x \approx 7\times10^{-3}$ rad at $x \approx 134$. The
  expansion is in $y = c_s x$, so at that point it is $1/y = 1.3\times10^{-2}$ rad. Their code also matches
  at twice that time (`safety = 2`), where it is $6.5\times10^{-3}$ rad.
- **§0 item 4 and §4.2** score the trapezoid rule with exact transfer functions. That is not their
  whole numerical error: §2 above finds the interpolation larger.

## 7. Reproduction

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/accuracy_fpt_pipeline.py --grid --processes 9
PYTHONPATH=. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/accuracy_our_pipeline.py --processes 8
PYTHONPATH=. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/accuracy_our_pipeline.py --known-cell
PYTHONPATH=. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/accuracy_fpt_published_table.py DIRECTORY
PYTHONPATH=. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/accuracy_fpt_beyond_numerics.py DIRECTORY --fine 2
PYTHONPATH=. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/accuracy_fpt_beyond_numerics.py DIRECTORY --source-only --nodes 9.58631 26.9894
```

About two minutes, four minutes, half a minute, seven, nine and two minutes. §3a's two take nine minutes and
half a minute:

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/accuracy_our_pipeline.py --start --processes 8
PYTHONPATH=. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/accuracy_t_start.py
```

The three `accuracy_fpt_published_table.py` and `accuracy_fpt_beyond_numerics.py` commands need `DIRECTORY` to
hold `kernel_f<f>nHz.npz` from their `kernels_data/`, for `<f>` = 0.001, 3.40494, 9.58631, 26.9894 and 65.5411, and
`lattice_gstar_table.txt` from their `core/`. None needs Ray or a datastore. `--json FILE` saves
the numbers; those behind this page are in [`accuracy-comparison/`](accuracy-comparison/). `accuracy_our_pipeline.py` imports 28a's harness from `docs/handover/t-hand-over-place/scripts/`.
