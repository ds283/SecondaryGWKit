# How accurate is our source integral, and how accurate is arXiv:2609.29078's?

**Date:** 2026-12-23 · **Tree:** `handover-remedial` at `9329bfa54` plus the two scripts below ·
**Author:** Claude Opus 5.6 · **Status:** measurement, taken before `handover` prompt 30, as material
for the collaborators' report. No production file changed. Companion to
[`QCD-CROSSOVER-KERNELS-REVIEW.md`](QCD-CROSSOVER-KERNELS-REVIEW.md), which scored only their
trapezoid rule.

Everything here is **exact radiation domination**, where Kohri and Terada's integral is a reference
good to $3\times10^{-14}$. Nothing here measures the QCD background.

## The answers

**1. How accurate are the paper's kernels?** About **1 %**: $1.2\times10^{-2}$ in the median over 20
kernels, from $1.3\times10^{-3}$ to $5\times10^{-2}$. This is from **our re-implementation** of their
published code, not from their code or their tables (§4).

**2. How accurate are ours, on the same kernels?**

| | median | largest |
|---|---|---|
| the paper, everything together | $1.2\times10^{-2}$ | $5.0\times10^{-2}$ |
| the paper, trapezoid rule alone | $7.1\times10^{-4}$ | $7.1\times10^{-3}$ |
| **ours, as the code is today** | $3.4\times10^{-5}$ | $4.9\times10^{-4}$ |
| **ours, hand-over at $N=1.5$** (prompt 30, not built) | $5.0\times10^{-6}$ | $5.3\times10^{-6}$ |
| ours, that and a series start for $T$ (not built, not scheduled) | $2.0\times10^{-8}$ | $2.0\times10^{-7}$ |
| ours, Levin quadrature alone, exact ingredients | $5\times10^{-15}$ | $1\times10^{-13}$ |

Ten kernels, $x_c = k\tau = 400$. The figure is the kernel's error over its oscillation envelope. Ours
is scored over the code's own integration range; the piece above that range is §3's "head".

**3. Are we doing better?** Yes: by about 330 times today in the median, and by about 2,300 once
prompt 30 lands. Against their quadrature alone the factor today is about 20.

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
- **For a scale-invariant spectrum**, on their $(t,s)$ grid of 1,443 × 24, $x_c^2\mathcal P_h/A^2$ is:

  | kernel | value | against the exact kernel at $x_c = 400$ |
  |---|---|---|
  | exact, $x_c = 400$ | 19.494 | |
  | trapezoid rule alone | 19.494 | $-5\times10^{-6}$ |
  | all but the interpolation | 19.496 | $+1.1\times10^{-4}$ |
  | all together | 19.302 | $-9.8\times10^{-3}$ |
  | exact, late-time average | 19.748 | $+1.3\times10^{-2}$ |

  The trapezoid's errors cancel over the grid, so a smooth spectrum hides them; a narrow one would
  not. Stopping at $x_c = 400$ is a separate 1.3 % effect: a choice of when to evaluate, not a
  numerical error, but it counts if the result is quoted as the late-time value.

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

## 4. What this does not establish

**About the paper.**
- **Their code was not run and their tables were not read.** §2 is a re-implementation from
  `core/modes.py`, `core/kernel_table.py`, `core/kernel.py` and the export settings, read on 2026-12-23.
- **There is a tension with what they report.** They quote agreement with the 19.7 benchmark at the
  few-per-mille level. Our version of their method gives 19.30, about 2 % low: 1 % from the interpolation and
  1.3 % from stopping at $x_c = 400$. Either their benchmark was evaluated differently or our version
  is missing something. **Do not quote the 1 % to collaborators as the paper's error until this is
  settled.** Comparing their published radiation-era table with the closed form would settle it.
- Without the interpolation finding, what stands is about $8\times10^{-4}$ in the median and $10^{-2}$ at worst.
- Their tensor modes and their background were taken as exact, so those errors are not charged.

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
3. Decide whether to take the series start for $T$ first. It is worth a factor of 25 to 6,000 here.
4. Settle §4's tension.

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
```

About two minutes, four minutes and half a minute. None needs Ray or a datastore. `--json FILE` saves
the numbers; those behind this page are in [`accuracy-comparison/`](accuracy-comparison/). The second
script imports 28a's harness from `docs/handover/t-hand-over-place/scripts/`.
