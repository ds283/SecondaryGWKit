# Where the $G$ hand-over belongs

**The choice this serves is $G$'s:** where the Green's function $G_k(z_s, z_r)$ stops being read from its numerical solution and is read from the exact phase. $T$ stands provisionally at
$N = 1.5$ (README §7 **D10**), and prompt 30 fixes both. **Nothing here is recommended.**

**Campaign:** `prompts/handover`, prompt 29. Mac Studio, main checkout, dispatch SHA `9329bfa54`. Offline: no Ray, no datastore, no lock. Definitions, criteria and expectations were fixed first, in `state/terms.md`.

**Words used**
- $N$ is a depth in e-folds inside the horizon; *shallower* is a smaller $N$, and a negative $N$ is outside. $N_s$ is the source's depth and $N_r$ the response's. $z_{eN}$ is the redshift where $k$ is at depth $N$.
- A **row** is one $(k, z_r)$, read as a function of $z_s$, as the source integral reads it. It is *numerical*, *on the phase*, or *mixed* (numerical for the earlier sources, on the phase for the later ones).
- **`today`**: the numerical run's stop is $G$'s first maximum below depth 3, the switch is at 3.5, the cut at 4, and the phase is sampled below 3.
- **`joined(N)`**: all four of those at one depth $N$. **`shifted(N)`**: today's design moved, so `shifted(3)` is today.
- **Storage depth**, a fifth setting: how deep the numerical runs are stored. It is written after a slash. Today it is 6. `joined(N)/N` stores to $N$, `joined(N)/6` to 6, `shifted(N)/N+3` to $N+3$.
- **$E_{\rm num}$**, **$E_{\rm mix}$**, **$E_{\rm rep}$**: the worst error of what the consumer reads in numerical rows, in the numerical part of mixed rows, and wherever it reads the phase. **$E_{\rm cons}$** is the largest of them. All are fractions of $G$'s amplitude.
  "a / b" is the median and the largest over $k$.
- **"Away"** (QCD): leaving out sources beside a declared discontinuity of $H$ and those where the ripple it makes is not resolved. Those errors are the same at every $N$ and would hide the hand-over's. The away figures are over the 40 $k$ up to $5.855\times10^7$; at the
  other 10 too few sources are left. On LambdaCDM the two readings are the same.
- **The reference** is a new numerical solution at each midpoint of the source grid, 100 times tighter than production's. Its own error is at most $7.7\times10^{-9}$, and $6.3\times10^{-10}$ in the median row (rows to $N_r = 6.5$). It stands beside every error below.

---

## D7, in one sentence

**Storing the numerical runs deeper than the hand-over does not make $G$ better: in the rows it changes, $G$'s error is typically 2 to 8 times larger, though still below $3\times10^{-7}$ of its amplitude.**

That is for `joined`, over every $N$ measured. The counts at `joined(1.5)`, as the example, where it is about three times (table B.3 has every $N$):

| | LambdaCDM | QCD, away |
|---|---|---|
| rows changed, of those scored | 687 of 1,335 | 1,031 of 1,945 |
| consumed rows changed, over the whole grid (table A) | 919 of 7,400 | 1,388 of 8,850 |
| worst error in such a row, stored to 1.5 | 2.2e-8 / 7.2e-8 | 2.7e-8 / 8.7e-8 |
| the same, stored to 6 | 7.2e-8 / 2.6e-7 | 7.4e-8 / 2.9e-7 |
| rows more than twice as bad / more than twice as good / between | 463 / 0 / 224 | 602 / 0 / 429 |

- Over all seventeen depths, 4 rows in all are more than twice as good when stored to 6 (LambdaCDM, `joined(1.25)`).
- The reason: a row stored to 6 is mixed, and its super-horizon part is read from the numerical runs, which err by about 1e-7 there. The phase errs by about 1e-8.
- QCD's plain figures show no difference (1.5e-6 / 1.5e-4 either way). There the discontinuities set the error: in most of these rows by the kink beside $z = 8.645\times10^{11}$ (at most 5.0e-6), and at the largest by the ripple above it that D8 accepted (`out/upper_ripple.txt`).

**What this means for D7** (what to do with a $(k, z_r)$ that $G$ cannot represent). On the grids that ship, no consumed row is in that state under any arrangement measured, today's included: none fails, none is incomplete, none has a source without data.
They differ in how near they come:
- **`joined(N)/N`** has no mixed row at any $N$ on either model, so there is no crossover to find and the question does not arise.
- **`joined(N)/6`** has 613 to 1,215 (LambdaCDM) and 903 to 1,822 (QCD) mixed rows, all `complete`, with at least 217 source intervals of overlap.
- **`today` and `shifted`** have mixed rows of quality `minimal`, with an overlap of 4 source intervals at the least: 5 and 16 under today, more as `shifted` moves shallower.

This is a count on two grids and one list of 50 $k$, not a proof for others. **What would keep it so:** a check that refuses any consumed row that is mixed or lacks data under `joined(N)/N`, and one comparison, made once, for a node exactly at $z_{eN}$ (issue I1).

---

## The answers

### Q1. Today's hand-over
Part B, `today/6` (`out/draft_figures.txt`, `out/partB_tests.txt`, `out/partB.md`). The figures are of the rows with $-1.5 \le N_r \le 4.5$ and those nearest 5, 6 and 8.
- **Where numerical rows end.** At each $k$ the numerical row with the worst error lies at $N_r$ = 3.15 to 3.59 on LambdaCDM (median 3.45) and 3.05 to 3.58 on QCD (3.45).
- **Radians in the interval that carries that error:** 0.71 / 0.83 on LambdaCDM (least 0.53) and 0.70 / 0.82 on QCD (least 0.34). It is beside the diagonal, $z_s$ just above $z_r$.
- **Error the consumer receives there:** 3.9e-3 / 8.4e-3 on LambdaCDM (least 4.1e-4) and 2.6e-3 / 8.0e-3 on QCD (least 9.4e-5). It is the spline's: the solver's own part is at most 2.6e-7.
- **The 1e-4 to 9e-3 of `[03-numeric-g-consumer-spline-…]` is still what consumed rows carry.** 149 numerical rows on LambdaCDM and 159 on QCD are above 1e-4, and 62 and 48 of them above 1e-3. All span 0.36 radians or more. They are among 989 and 1,494 rows read, all inside $N_r > -1.5$; consumed numerical rows number
  2,326 and 3,106. The mixed rows of the next point are not in these counts, and on QCD sources beside a declared point are left out.
- **Mixed rows.** On every `complete` one the crossover is a super-horizon node. There the numerical side errs by about 8e-8 on LambdaCDM (2e-7 on QCD) and the phase by about 1.5e-8 (medians over $k$).
  The `minimal` rows (5 and 16) cross inside the horizon, 3.5 to 3.8 below $z_{e0}$ in $\log(1+z)$. At 5 and 13 $k$ a mixed row's numerical part errs by more than 1e-4, at most 1.0e-3 and 1.2e-3; elsewhere it is below 3e-7 (QCD away).

### Q2. The geometry of each arrangement
Table A. Part A's harness first reproduced 27's counts on all three grids, line for line (`out/repro_compare.txt`).
- **`joined(N)/N` has no mixed row** at $N$ = 0, 0.5, 1, 1.5, 2, 2.5 and 3, on LambdaCDM (7,400 consumed rows, 50 not consumed) and on QCD (8,850 and 50). There is no exception. In Part B it has none at the seventeen depths from −1 to 3.5 either, among the scored rows.
- **`joined(N)/6` has mixed rows at every $N$.** A numerical run does not end at its stop: it runs to $z_{e6}$ and all its samples are stored. The prompt assumed otherwise. That is why storage depth is a fifth setting.
- **Failures, incomplete rows, no overlap, sources with no data:** none among consumed rows, under any arrangement.
- **Nodes.** No consumed row on one side has too few nodes to spline (5 are needed): the fewest is 14 on LambdaCDM and 18 on QCD. The only rows with too few are LambdaCDM's 50 highest response nodes, one a $k$. They fail under every arrangement and are not consumed.
- **Under today a row classed numerical may hold phase values too.** Two counts, both of rows read as numerical:
  - in 19 (LambdaCDM) and 20 (QCD) the unbroken run of phase values down to $z_r$ has 1 to 4 nodes;
  - in all, 120 and 175 hold some phase values, and in 101 and 155 of those the lowest source has no phase value.
- **Ties.** No source or response node equals $z_{eN}$ for $N$ = 0 to 6 in halves. The nearest is 4e-6 away in $\log(1+z)$ (QCD, $N = 3.5$). A node placed there on purpose gives one bad row at each $k$ (issue I1).

### Q3. The exact phase above $z_{e2}$
`out/q3_tables.txt`.
- **It solves** with its top at 2, 1, 0 and −1, at 50 of 50 $k$ on both models.
- **$K$'s own error** in $\alpha$ is at most 1.4e-15 (LambdaCDM) and 8.1e-13 (QCD), with no trend in depth.
- **The $2\theta$ admixture** is at most 1.7e-15 on LambdaCDM. On QCD it is up to 1.44e-4 at every depth: the discontinuity at $z = 8.645\times10^{11}$ sets it and it is carried upward. QCD has a figure at 13 $k$ at $N = -1$ and 29 at 1.5.
- **Raising the top changes nothing below $z_{e2}$**: 9,805 of 9,805 and 13,584 of 13,584 nodes are bit-identical.
- $(1+z)^2\omega_{\rm eff}^2$ is positive at every $k$ down to $N = -1$ (least 0.135 on LambdaCDM, 0.028 on QCD). So $T$'s limit at the turning point does not carry over to $G$.

### Q4. The two sides against depth
Tables B.1 and B.2.
- **The numerical side** grows steeply below about $N = 1.25$. On LambdaCDM it is 3.5e-8 at −1, 8.7e-8 at 0, 1.2e-7 at 1, 2.8e-7 at 1.5, 1.4e-6 at 2, 1.7e-4 at 3 and 2.4e-3 at 3.5 (medians). QCD is alike.
- **The represented side** does not move with $N$ in any steady way: medians of 1.3e-8 to 6.9e-8 on LambdaCDM and 1.7e-8 to 8.1e-8 on QCD, away. It scatters from one depth to the next, because each seeds from another point of production's numerical runs.
- **Where they cross.** From $N = 0$ downward, at every depth, the numerical side is the larger in the median, on both models. At −1 and −0.5 the two are within a factor 1.5 of each other. By $N = 1.5$ the numerical side is more than twice the represented one, and stays so at every deeper $N$.
- **Variation with $k$.** For the numerical side the largest over $k$ is at most 1.3 times the median down to $N = 1.25$ on LambdaCDM (1.7 on QCD), and at most 2.8 (3.9) times it deeper. At $N = 1.5$ the numerical side is 1.1e-7 to 5.4e-7 on LambdaCDM and 1.0e-7 to 5.4e-7 on QCD.
- **Which point is worst.** Numerical side, at $N = 1.5$ and deeper: a row near the deepest, beside the diagonal (at 1.5 the median is $N_r$ = 1.35 on LambdaCDM; at a few $k$ it is much shallower). Represented side at $N = 1.5$ on LambdaCDM: a seeded source at $N_s$ = 0.29 to 0.70. At $N = 0$ and shallower: a source outside the horizon.
- **The phase rate.** For sources inside the horizon its relative error is 1.6e-9 to 1.1e-6 in the median and at most 2.6e-6 on LambdaCDM. On QCD, plain, it is about 1e-5 / 2.6e-3 at every depth. Over all sources, in radians per unit $\log(1+z_s)$, it is at most 4.3e-6 on LambdaCDM.
- **QCD without the away reading.** $E_{\rm rep}$ is 2.4e-6 / 2.7e-3 at every $N$ and today: 2.0e-3 to 2.7e-3 at the 7 lowest $k$ (the ripple, below), about 2.4e-6 at most others and up to 1.5e-4 at the highest. The hand-over moves none of it.
  At the seven highest $k$, from 1.13e8 up, the worst is the ripple above the step at $z = 8.645\times10^{11}$ that **D8** accepted at 1.41e-4 for $G$, and it does not move with $N$: 8.9e-6, 2.0e-5, 4.5e-5, 8.7e-5, 1.23e-4, 1.47e-4 and 1.48e-4, the same at `today/6`, `joined(-1)/N`, `joined(1.5)/N` and `joined(3)/N` (`out/upper_ripple.txt`).

### Q5. What sets the represented side's error
`out/draft_figures.txt`, `out/partB_more.txt` §3 and §4, `out/partB_tests.txt`; tables B.4 and B.5.
- **It is the seeds' error, not interpolation,** on LambdaCDM. A row computed directly at the midpoint, with no spline, errs by as much (4.5e-8 against 3.6e-8 at $N = 1.5$, medians). Halving the source interval does not lower it (factor 0.9 to 1.1 at every depth). Sources started on the phase, which have no seed, err by 2.7e-9.
- **The splines alone**, consumer against direct, at `joined(1.5)`: 3.9e-8 / 7.7e-8 in $\ln A$ and 2.1e-8 / 4.1e-8 in $\varphi_G$ on LambdaCDM. The scatter of the seeds is in those figures.
- **At the join** the step between seeded and started rows is at most **3.5e-9** at any $N$ on either model, and at $N = 1.5$ at most 3.7e-10.
  - With fewer than five sources below $z_{eN}$ in the shallowest phase row (12 to 24 $k$, by $N$) the step and the consumer's error on that row are no worse in kind than at the other $k$: at 1.5, 1.9e-8 / 3.6e-8 against 1.4e-8 / 2.1e-8 on LambdaCDM.
  - On LambdaCDM the step is the seed's own error: a tighter seed removes it (7e-13 is left at most). On QCD up to 3.3e-10 is left. That was not traced.
  - It is not available at $N = -1$: the source above that join lies above the highest top solved.
- **Outside the horizon** the represented side errs by 1.3e-8 / 1.9e-8 at $N = 1.5$ on LambdaCDM.
- **Near the diagonal.** The spline's end at $z_r$ is not where the represented side is worst (`out/partB_three.txt` §1). On LambdaCDM the error within one e-fold of $z_r$ is 5.1e-9 / 2.9e-8 at $N = 1.5$, against 3.6e-8 / 7.2e-8 in the rest of the row, and it is the smaller at all 50 $k$ under every arrangement tabulated.
  In the one interval next to $z_r$ it is 4.4e-11 / 9.3e-11. On QCD, away, it is 1.1e-8 / 5.3e-7 against 4.8e-8 / 6.4e-7, and the larger at 4 of 40 $k$, all below 2.3e5. There it is in the source interval, just below the step of $H$ at $4.253\times10^7$, that carries the artefact of Q9.
- **Beside QCD's discontinuities.** The splines err where the stored rows do not. The plain error of about 2.4e-6 at most $k$ is the kink beside $z = 8.645\times10^{11}$. At the seven highest $k$ the plain error is instead D8's ripple, read 0.52 to 0.68 above that step in $\log(1+z_s)$ (49 to 56 source intervals), where the stored rows are right to 3e-9 and the splines are not; it is the same at every $N$ tabulated. At `joined(1.5)`, within one interval of each point (`out/partB_three.txt` §2; medians / largest):

  | declared point | $z_s$ beside it: represented side | the stored rows alone | $z_s$ beside it: numerical side | $z_r$ beside it: consumed error of the row, away from the points in $z_s$ | the same, over other rows of similar depth |
  |---|---|---|---|---|---|
  | $4.253\times10^7$ (step of $H$, 1.97e-3) | 7.9e-4 / 1.8e-3 at the 7 $k$ that read it | 1.4e-10 / 3.1e-10 | not read | 3.4e-8 in the one row there is | – |
  | $1.186\times10^{10}$ (no step of $H$) | 1.9e-9 / 8.0e-9 at 41 $k$ | 1.9e-9 / 3.5e-9 | 3.4e-9 at 1 $k$ | 2.3e-8 / 8.8e-8 over 39 rows | the row is 1.2 times them, in the median |
  | $8.645\times10^{11}$ (step of $H$, 1.38e-4) | 2.4e-6 / 2.9e-5 at 50 $k$ | 3.0e-9 / 3.8e-8 | 2.4e-6 / 2.5e-6 at 27 $k$ | 4.2e-8 / 1.1e-7 over 111 rows | the row is 1.1 times them, in the median |

  So a step costs accuracy where $z_s$ passes it, on both sides, and also leaves a ripple that the splines miss for sources well above it; it costs nothing that can be seen where $z_r$ sits beside it. The represented side's figures in $z_s$ are the same at every $N$ tabulated at the two steps.
- **QCD's ripple below $z = 4.253\times10^7$** (issue I2). $H$ steps there by 1.97e-3, and $G$'s amplitude ripples in $z_s$ in rows below it, faster than the source grid resolves.
  - The consumer errs by **1.95e-3 to 2.77e-3, median 2.31e-3, at all 50 $k$** in the lowest row, the same under `today` and `joined(1.5)`. That is 14 to 20 times the 1.41e-4 that D8 accepted for $G$ at the upper discontinuity. D8 does not cover it.
  - *Shown* at the 7 lowest $k$: the numerical $G$ alone has the ripple, so it belongs to $G$ and not to the phase. *Inferred* at the other 43, where no numerical run reaches such a row.
  - Its effect on the source integral is not measured: Part C's fixture has no step of $H$.

### Q6. Position against density; a fixed depth against an extremum
- **Density** (medians over $k$, `out/partB_tests.txt`), the numerical side:

  | | LambdaCDM | halved interval | QCD | halved interval |
  |---|---|---|---|---|
  | $N = 1.5$ | 2.8e-7 | 4.1e-8 | 1.3e-7 | 4.4e-8 |
  | $N = 2.5$ | 6.4e-6 | 3.6e-7 | 6.7e-6 | 3.9e-7 |
  | $N = 3.5$ (nearly today's place) | 2.4e-3 | 7.4e-5 | 1.7e-3 | 6.6e-5 |

  (QCD here is over all 50 $k$.) Halving the interval at 3.5 gains a factor of about 30; moving from 3.5 to 1.5 at today's density gains about 9,000 on LambdaCDM and 13,000 on QCD. Halving does nothing for the represented side at any depth.
- **`shifted` against `joined` at equal $N$.** `shifted(N)`'s numerical rows reach half an e-fold or more deeper, to $G$'s first maximum, so its numerical side is larger: at 1.5, 1.5e-6 against 2.8e-7 on LambdaCDM. Its represented side is somewhat smaller, 1.3e-8 against 3.6e-8. $E_{\rm cons}$ is 2.0e-6 against 2.8e-7, and on QCD 2.0e-6 against 2.0e-7.
- **$G$'s phase at the stop**, as the source varies (`out/partB_three.txt` §3; the range over a $k$'s seeded sources, medians over $k$).
  - Under `shifted`, and today, the stop is $G$'s first maximum, so the phase is $\pi/2$ at every source: it moves by 1.2e-3 rad today and 3.8e-4 at `shifted(1.5)` on LambdaCDM (1.2e-3 and 5.3e-4 on QCD). That is as closely as the search finds the maximum. What moves is the depth of the stop: 3.00 to 3.63 today, 1.50 to 2.49 at `shifted(1.5)`.
  - Under `joined` the depth is fixed and the phase moves with the source: by 4.4 rad at $N = 1.5$, 2.7 at 1, 0.99 at 0 and 33 at 3.5 (LambdaCDM; QCD within 0.3 of these to $N = 2$). Most of that is from sources inside the horizon. Those outside it account for 0.99 rad at any $N \ge 0$, and those more than two e-folds outside for 0.13.
  - So from $N$ about 1.25 deeper the range exceeds $\pi$, and some sources stop near a zero of $G$ and others near an extremum. At $N \le 1$ it does not reach that. The step at the join (Q5) shows no cost from that: at most 3.5e-9 at any $N$.

### Q7. End to end on the fixture
`out/partC.md`, `out/partC_more.md`; table C. $A_G$ is what $G$'s representation alone adds to the total, $D$ what all the representations add, both over the total $S_N$. $T$ is at 1.5.

**$A_G$ and $|D|$ do not move with $G$'s seeding depth.** On the whole-phase cells, over the eleven $N_G$ from −0.5 to 3.5, at 16 rungs and both $b$:

| | $b = 0$ | $b = 0.2$ |
|---|---|---|
| $\|A_G\|/S_N$, median / largest over rungs, the same at every $N_G$ | 4.2e-11 / 3.0e-8 (`together` $10^8$) | 5.2e-12 to 5.4e-12 / 5.2e-9 (`together` $10^8$) |
| $\|D\|/S_N$, the same at every $N_G$ | 2.0e-8 / 3.1e-7 (`q-smooth` $10^4$) | 2.6e-9 / 1.0e-6 (`q-smooth` $10^5$) |
| the most either moves between two depths, over $S_N$ | 2.8e-13 | 1.0e-12 |
| pairs of depths that differ by more than their declared errors, in $E'{+}G$, $R$ or $D$ | 0 | 0 |
| rungs where $A_G$ is itself below its declared error | 6 of 16 | 9 of 16 |

- **So the fixture does not discriminate between depths.** No depth is better or worse by it, 1.5 included. This was expected before the run (expectation 10).
- **Which term is the largest.** $G$'s is, at `together` $10^7$ and $10^8$ at $b = 0$ (1.1 and 4.7 times the largest of $T$'s) and at `together` $10^8$ at $b = 0.2$ (1.9 times), at every $N_G$. At the other 29 of 32 (b, rung) it is one of $T$'s. On the as-built cells $G$'s is never the largest.
- **$|D|$ on the two families is not the same quantity in one respect.** A whole-phase cell has no direct quadrature, so the spline of the source, which only the direct quadrature reads, does not enter it (expectation 9).
- **The numerical side in the total** (table C.4; the rows at small $x_{\rm resp}$). The source interval is production's, 0.0230. The error of a numerical $G$ row in the total, by the depth of $z_r$:

  | $N$ of $z_r$ | radians in the interval beside $z_r$ | the row's own worst error, of the amplitude | its error in the total, of $S_N$ |
  |---|---|---|---|
  | 0.37 to 0.39 | 0.03 | 1.0e-7 to 1.2e-7 | 6.9e-9 |
  | 1.47 to 1.58 | 0.10 to 0.11 | 4.9e-7 to 1.1e-6 | 6.6e-9 to 8.6e-8 |
  | 2.67 to 2.79 | 0.33 to 0.37 | 5.8e-5 to 1.1e-4 | 5.4e-8 to 5.1e-6 |
  | 3.86 to 3.88 | 1.1 | 3.0e-2 to 3.4e-2 | 6.7e-5 to 3.4e-4 |
  | 5.07 to 5.09 | 3.6 to 3.7 | 2.0 to 2.1 | 4.0e-2 to 6.3e-2 |

  With the same rows on the phase, $R$ is within 6.5e-11 to 1.1e-8 of $E'$, at every $N_G$. At $N$ = −0.84 and −0.82 there is no phase row to compare with; against $E'$ the numerical row gives 1.3e-8 and 1.2e-8. The deepest line is deeper than any hand-over here. These are two shapes at eight places.

What the fixture can and cannot show:
- **There are three families of cells, tabulated apart.** *As built*: $G$ is read from the exact solution down to a fixed place ($N$ = 3.50 or 1.39 at $b = 0$; 3.31 or 1.20 at $b = 0.2$) whatever $N_G$ is, so there $N_G$ is not a hand-over depth. *Whole phase*: $G$ is on the phase at every source, and $N_G$ is the depth of the
  seeds. *Numerical row*: $G$ from production-level runs, at small $x_{\rm resp}$ only.
- **Q7, Q8 and criterion C-d are read from the whole-phase cells.** They test the seeding depth **on exact seeds**, not the numerical side, nor the error of a seed. Part B measures the error of a seed: the step at the join is at most 3.5e-9. **So every fixture pick sees the represented side only.**
- **The numerical rows are the only end-to-end evidence on the numerical side.**
- **Three shapes do not establish other shapes.**
- **Two stationary points, and no others.** Every phase group of all 3,306 cells was scanned over the range the cell integrated (22,950 group calls, 674 different ranges; `out/scan_cells.txt`), and the 32 reference calls. Some cells hold a point where the combined phase of a group is stationary, and are marked † (298 cells, one point each). Against independent references the error is at most 0.007 of the declared one in all 36 calls tested (`out/stationary_refs.md`, `out/point_refs.md`).
  - $G{+}q{+}r$ on `together`, $b = 0$, at $N_T = 1$.
  - $G{-}q{+}r$ on `T-first`, $b = 0.2$, at $N$ = 0.230 for $k$, in every whole-phase cell **whatever $N_G$ is**. The as-built cells do not hold it. The difference must not be read as an effect of $N_G$.
- **The 0.230 is a fact about the fixture, and not a consideration for $G$'s place (D11).** `T-first` has $|q - r| = 2k$, which cannot close a triangle, and `main.py` drops such triples. On triples that do close (1,491 at each $b$; the $G{-}q{+}r$ group; constant-$b$ backgrounds only):

  | $b$ | triples with a point | the deepest is at $N$ = | second check |
  |---|---|---|---|
  | 0 | none | – | yes |
  | 0.05 | 99 | −6.0 | **none** |
  | 0.1 | 333 | −3.7 | yes |
  | 0.2 | 607 | −2.5 | yes |
  | 0.3 | 734 | −2.0 | yes |

  LambdaCDM and QCD were not searched, nor was any other group.

### Q8. Are the two sectors independent?
**Yes, on the fixture, within what it can resolve** (`out/partC.md`, "Independence"; table C.3; the full grid in `out/partC_more.md` §4). Read from the whole-phase cells, at $N_T$ = 1, 1.5, 2.25 with $N_G$ = 0.5, 1.5, 2.5, at four rungs and both $b$:
- **$A_G$ does not depend on $N_T$.** The most it moves is 3.9e-12 of the total, against a declared error of 1.0e-10 there. It is below its error everywhere.
- **$T$'s terms do not depend on $N_G$**, to the last bit. That is by construction: they hold $G$ exact.
- **$R$, which holds both, shows no joint effect.** Its cross difference is at most 2.4e-14, against errors of 1e-10 to 3e-9.
- **The terms still add up to $D$** at all 72 points, to 2.2e-4 of the largest term or better, and within their declared errors.
- **What this does not show.** $N_G$ has no effect of its own above the errors, so there was little for $N_T$ to change. The seeds are exact. Nor does it cover the stationary points: they enter by where *both* sectors are on the phase (issue I4), which ties the two depths together in another way, at the integrator and not in these terms.

### Q9. The criteria's picks
From `out/partB.md` and `out/partB_more.txt` §5. **−1 is the edge of what was measured.** Shallower depths were not measured, and the join is not available at −1. A pick of −1 therefore says "at or beyond the edge", not "at −1".

| criterion | LambdaCDM, stored to N | QCD, stored to N | LambdaCDM, stored to 6 | QCD, stored to 6 |
|---|---|---|---|---|
| **C-a**, the bar at 10 times (5, 20 times) | −1 (−1, −1) | −1 (−1, −1) | −1 (−1, −1) | −1 (0, −1) |
| **C-b**, least median | −1, tied with −0.5 | −1 | −1, tied to 1.25 | −1, tied to 1.5 |
| **C-b**, least largest | −1 | **no pick**: a tie from −1 to 1.75 | −1, tied to 1.25 | **no pick**: a tie from −1 to 1.75 |
| **C-c**, the crossing (range) | 0 (−1 to 1.5) | 0 (−1 to 1.5) | 0 (−1 to 0) | 0 (−1 to 1.5) |
| **C-d**, the fixture, at $b = 0$ and at $b = 0.2$ | **the fixture does not discriminate**: no depth, by the median or by the largest | (one fixture; not by model) | | |

- **C-a's counts do not rise or fall steadily with $N$, so a pick of −1 does not mean that every deeper choice passes the bar.** The number of $k$ that hold it at 5 / 10 / 20 times the solver's own error (`out/bar_counts.txt`; today's is every $k$ at all three):

  | `joined(N)/N` | LambdaCDM, of 50 | QCD, of 40 |
  |---|---|---|
  | −1 | 50 / 50 / 50 | 40 / 40 / 40 |
  | −0.5 | 22 / 48 / 50 | 12 / 37 / 40 |
  | 1.5 | 42 / 49 / 50 | 26 / 38 / 40 |

  At 10 times, −0.5 and 1.5 fall short of today's count on both models, and 1.25 on QCD (39). At 5 times six depths deeper than −1 fall short on each. At 20 times none does. Table B.1 has every $N$.
- **C-b's largest on QCD cannot separate depths**, so the depth it would name is only the first of a tie. 6.4e-7 at every $N$ is one $k$ (1e5), one row and one source interval, six intervals below the step of $H$ at $4.253\times10^7$. The stored rows are right there (3.6e-10); what is left is the splines' decaying disturbance from the step, just outside the five
  intervals that "away" leaves out. It is an artefact of the reading (`out/trace_6e-7.txt`).
- **`shifted`:** C-b and C-c name 0.5, the shallowest measured, on both models. C-a names 0.5 on LambdaCDM; on QCD it names none at 5 and 10 times and 2.5 at 20 times.
- **The 40 $k$ against all 50** (QCD): every pick is the same.
- **With the lowest row included,** its error (at most about 1.1e-6 on LambdaCDM, 2.3e-3 / 2.8e-3 on QCD) is common to every depth. Then C-b's largest ties −1 to 2 on LambdaCDM, and both forms of C-b tie at every depth on QCD.
- **Per $k$,** the shallowest $N$ from which the represented side is the smaller at every deeper depth: LambdaCDM −1 at 12 $k$, −0.5 at 4, 0 at 34; QCD −1 at 3, −0.5 at 6, 0 at 26, 0.5 at 1, and 2 to 2.5 at 4.

**What $N = 1.5$, $T$'s place, gives for $G$** under `joined`:

| | LambdaCDM, stored to N | QCD, stored to N | LambdaCDM, stored to 6 | QCD, stored to 6 |
|---|---|---|---|---|
| median $E_{\rm cons}$ | 2.8e-7 | 2.0e-7 | 2.8e-7 | 2.6e-7 |
| times the least median | 7.8 | 4.9 | 2.5 | 1.4 |
| largest $E_{\rm cons}$ | 5.4e-7 | 6.4e-7 (the artefact) | 5.4e-7 | 6.4e-7 (the artefact) |
| times the least largest | 13.5 | 1.0 | 2.1 | 1.0 |
| bar held at 5 / 10 / 20 times | 42 / 49 / 50 of 50 | 26 / 38 / 40 of 40 | 38 / 49 / 50 | 25 / 37 / 40 |

Today's median is 3.9e-3 on LambdaCDM and 2.6e-3 on QCD.

### Q10. What each option moves in production

| option | the stop | switch, cut, sample limit | storage depth | the exact phase's top |
|---|---|---|---|---|
| `today/6` | nothing | nothing | nothing | nothing (2) |
| `joined(N)`, $2 \le N \le 3.5$ | a fixed depth, not an extremum | all three at $N$ | nothing, or to $N$ | nothing |
| `joined(N)`, $1 \le N < 2$ | the same | the same | the same | 1, or the depth itself (D10's note for prompt 30) |
| `joined(N)`, $0 \le N < 1$ | the same | the same | the same | 0, or the depth itself |
| `joined(N)`, $N < 0$ | the same | the same | the same | −1, or the depth itself |
| `shifted(N)` | still the first maximum; the search starts at $N$, not 3 | at $N+0.5$, $N+1$ and $\min(N, \text{stop})$ | nothing, or to $N+3$ | the same by $N$ |

- **Exit times.** Production stores depths 1 to 6 and horizon exit. $N$ = 1.5 or any other fraction, and any negative depth, is not stored.
- **Rounding at the top.** Where $N$ equals the top, rounding can put the depth just above it, where a read is refused. One stored number for both avoids that.
- **Checks that would refuse as the code stands:**
  - `GkWKBIntegration.py:435` refuses a phase sample above $z_{e3}$. Any $N < 3$ meets it.
  - the numerical run's search window is $z_{e3}$ to $z_{e6}$ (`GkNumericIntegration.py:138`);
  - a read of the exact phase above its top, for any $N < 2$;
  - `GkWKBIntegration.py:675` refuses $\omega_{\rm eff}^2 < 0$ at the start. No depth measured meets it. It also *warns* where $|d\ln\omega/dz|/\omega > 1$, which by the leading form is at $N \lesssim 0.7$; that was worked out, not measured.
- **What is shared with $T$.** One constant, `TOP_EFOLDS`, serves both sectors (T-HAND-OVER-PLACE §4.1). $T$ at 1.5 already needs a top shallower than 2. It is in the lookup key of both sectors' phase rows, so those are all computed again whatever is chosen for $G$.
- **Stored rows** (table A.3). All of $G$'s values change identity under any option but today's. At `joined(1.5)/1.5` there are 0.48 (LambdaCDM) and 0.45 (QCD) times today's numerical values, 1.03 and 1.04 times its phase values, and 0.95 and 0.94 times the total. Stored to 6 the total is 1.01 and 1.02. Numerical runs fall from 29,290 to 23,172 and from 38,105 to 29,303.
- **What becomes unreachable or unnecessary:**
  - under `joined(N)/N`, on these grids: every mixed row, so the choice of a crossover, its quality grades and the `minimal` fallback, and the levers that size the overlap (README §2 (q), B4);
  - under `joined`, stored to either depth: the search for an extremum in $G$'s runs, and its root tolerance (C1);
  - under `joined(N)/6` and `shifted`: mixed rows remain, and so does the crossover's choice.
- **What an option does not touch:** QCD's errors beside its discontinuities and the ripple.

---

## The decisions, for the user
**Nothing is recommended.** They are $G$'s, with $T$ provisionally at 1.5; prompt 30 fixes both.
1. **$G$'s arrangement, its depth and its storage depth, on each model.** Q4 and Q9 have the figures, Q10 what each moves.
2. **D7.** On these grids the question arises under none of them, and under `joined(N)/N` there is no mixed row for it to concern. The section above says what would keep it so.
3. **Nothing Q8 found ties $T$'s depth to $G$'s**, on the fixture and within its errors. What does link them, outside these measurements, is the stationary points of issue I4.

---

## Tables

### A. Geometry, consumed rows
LambdaCDM, 7,400 rows (`out/tables_geometry.md`):

{{GEOM_L}}

QCD, 8,850 rows:

{{GEOM_Q}}

### A.3 Stored values of $G$ over all $k$ (of today's)
`scripts/a29_stored.py`, counted from Part A's coverage.

{{STORED}}

### B.1 Each side against depth, `joined`: median / largest over $k$
QCD's columns are the away reading over 40 $k$; the last column is the plain one over 50. $E_{\rm mix}$ is "-" where there is no mixed row. In QCD's $E_{\rm rep}$ and $E_{\rm cons}$ a largest of 6.4e-07 is the artefact of Q9.

{{JOINED_N}}

Stored to 6:

{{JOINED_6}}

### B.2 Each side against depth, `shifted`

{{SHIFTED_N3}}

Stored to 6:

{{SHIFTED_6}}

### B.3 Storage depth: the rows it changes, `joined`
The worst consumed error in such a row, median / largest over rows; QCD away. The last two columns are each side's error at the crossover of the row stored to 6.

{{STORAGE}}

### B.4 The join, `joined(N)/N`: $k$ with fewer than five sources below $z_{eN}$ in the shallowest phase row, and the others
Median / largest over those $k$.

{{JOIN}}

### B.5 The split of the represented side
Medians / largest over 50 $k$, plain reading. "Stored" is a row computed directly at the midpoint, against the reference; "splines" is the consumer against that.

| model | arrangement | E_rep | stored | splines, $\ln A$ | splines, $\varphi_G$ | seeded sources | started sources | outside the horizon |
|---|---|---|---|---|---|---|---|---|
| LambdaCDM | `today/6` | 1.7e-08 / 2.4e-08 | 1.7e-08 / 2.4e-08 | 6.9e-09 / 8.7e-09 | 5.5e-09 / 6.8e-09 | 1.7e-08 / 2.4e-08 | 2.7e-09 / 4.2e-09 | 1.7e-08 / 2.4e-08 |
| LambdaCDM | `joined(0)/N` | 1.4e-08 / 1.9e-08 | 1.5e-08 / 2.4e-08 | 1.1e-08 / 2.2e-08 | 3.6e-09 / 7.8e-09 | 1.4e-08 / 1.9e-08 | 2.7e-09 / 3.1e-09 | 1.4e-08 / 1.9e-08 |
| LambdaCDM | `joined(1)/N` | 4.0e-08 / 5.5e-08 | 4.3e-08 / 4.9e-08 | 2.0e-08 / 4.0e-08 | 2.8e-08 / 4.4e-08 | 4.0e-08 / 5.5e-08 | 2.7e-09 / 3.1e-09 | 1.9e-08 / 2.8e-08 |
| LambdaCDM | `joined(1.5)/N` | 3.6e-08 / 7.2e-08 | 4.5e-08 / 7.7e-08 | 3.9e-08 / 7.7e-08 | 2.1e-08 / 4.1e-08 | 3.6e-08 / 7.2e-08 | 2.7e-09 / 3.1e-09 | 1.3e-08 / 1.9e-08 |
| LambdaCDM | `joined(2)/N` | 1.9e-08 / 2.5e-08 | 2.0e-08 / 2.8e-08 | 1.5e-08 / 3.3e-08 | 1.5e-08 / 2.5e-08 | 1.9e-08 / 2.5e-08 | 2.7e-09 / 3.1e-09 | 1.6e-08 / 2.1e-08 |
| LambdaCDM | `joined(3)/N` | 1.9e-08 / 2.3e-08 | 1.8e-08 / 2.2e-08 | 7.0e-09 / 9.3e-09 | 1.7e-08 / 2.3e-08 | 1.9e-08 / 2.3e-08 | 2.6e-09 / 3.2e-09 | 1.9e-08 / 2.3e-08 |
| LambdaCDM | `shifted(1.5)/N+3` | 1.3e-08 / 1.8e-08 | 1.3e-08 / 1.8e-08 | 8.5e-09 / 1.2e-08 | 1.2e-08 / 2.3e-08 | 1.3e-08 / 1.8e-08 | 2.8e-09 / 5.0e-09 | 1.2e-08 / 1.8e-08 |
| QCD | `today/6` | 2.4e-06 / 2.7e-03 | 1.9e-08 / 3.1e-08 | 2.4e-06 / 2.6e-03 | 3.7e-07 / 2.3e-03 | 2.4e-06 / 2.2e-05 | 3.4e-09 / 2.7e-03 | 2.0e-08 / 2.4e-06 |
| QCD | `joined(0)/N` | 2.4e-06 / 2.7e-03 | 1.7e-08 / 4.7e-08 | 6.3e-06 / 2.6e-03 | 1.0e-06 / 2.3e-03 | 1.8e-08 / 2.4e-06 | 2.4e-06 / 2.7e-03 | 1.8e-08 / 2.4e-06 |
| QCD | `joined(1)/N` | 2.5e-06 / 2.7e-03 | 4.4e-08 / 6.2e-08 | 6.3e-06 / 2.6e-03 | 1.0e-06 / 2.3e-03 | 6.6e-08 / 2.4e-06 | 2.4e-06 / 2.7e-03 | 2.3e-08 / 2.4e-06 |
| QCD | `joined(1.5)/N` | 2.4e-06 / 2.7e-03 | 5.2e-08 / 8.4e-08 | 6.2e-06 / 2.6e-03 | 1.0e-06 / 2.3e-03 | 2.4e-06 / 2.4e-06 | 2.4e-06 / 2.7e-03 | 1.5e-08 / 2.4e-06 |
| QCD | `joined(2)/N` | 2.4e-06 / 2.7e-03 | 2.2e-08 / 3.6e-08 | 6.1e-06 / 2.6e-03 | 1.0e-06 / 2.3e-03 | 2.4e-06 / 2.4e-06 | 2.4e-06 / 2.7e-03 | 1.9e-08 / 2.4e-06 |
| QCD | `joined(3)/N` | 2.4e-06 / 2.7e-03 | 1.9e-08 / 3.1e-08 | 2.4e-06 / 2.6e-03 | 3.7e-07 / 2.3e-03 | 2.4e-06 / 2.5e-06 | 3.6e-09 / 2.7e-03 | 1.8e-08 / 2.4e-06 |
| QCD | `shifted(1.5)/N+3` | 2.4e-06 / 2.7e-03 | 1.5e-08 / 2.4e-08 | 6.1e-06 / 2.6e-03 | 1.0e-06 / 2.3e-03 | 2.4e-06 / 2.4e-06 | 2.4e-06 / 2.7e-03 | 1.3e-08 / 2.4e-06 |

### C. The fixture
All over $S_N$. † marks a rung whose cells hold one of the two stationary points. In table C.3 the point is in the cells with $N_T = 1$ on `together`, and in all of `T-first`'s at $b = 0.2$.

**C.0 The three families**

{{C_FAM}}

**C.1 Whole phase: $N_G$ is the seeding depth, on exact seeds** (every $N_G$ in `out/partC_more.md` §2)

$b = 0$:

{{C_P0}}

$b = 0.2$:

{{C_P2}}

**C.2 As built: $N_G$ is not a hand-over depth.** It only decides which sources below the fixture's own fixed place are seeded. Over the eleven $N_G$ there are 2 different calculations at a `together` rung, and 7 ($b = 0$) or 8 ($b = 0.2$) at the others.

$b = 0$:

{{C_M0}}

$b = 0.2$:

{{C_M2}}

**C.3 Independence, whole phase** (here $N_R$ and its errors are not divided by $S_N$, which is 1.04 to 1.23 at these rungs)

{{C_IND}}

**C.4 The numerical rows** (`out/partC_more.md` §7)

{{C_ROW}}

**C.5 The references.** The 32 calls, on the whole-phase row, by B2-AT-HEAD §7.2's rule. "True" is the distance from the reference; "scatter" is the reference's own. **All 32 are honest.** The error is at most 0.023 of the declared one, and the references' scatter at most 0.0039 of it.
They are 16 different calls, each at two $N_G$: these four groups are the same to the last bit at −0.5 and 1.5 (`out/refs_same.txt`), because the sources seeded at one and not the other lie above their range. So they certify the integrator, and say nothing about $N_G$.

{{C_REFS}}

---

## The controls (all hold; `out/controls.txt`)
- Today's stop equals prompt 23's bit for bit at 100 of 100 $(\text{model}, k)$.
- Prompt 23's Q2 figures come back at 12 of 12, at the same point, within 1.0e-13 relative.
- The consumer-spline issue's 18 printed maxima come back, and 600 of 600 values under them are bit-identical.
- `shifted(3)` equals today in every row of both grids, at both storage depths.
- Controls with one interval of overlap, one hole, or one node on the depth flag exactly one row at each of 50 $k$, at every $N$, on both models.
- Every tenth started source was built again at its arrangement's own top: 0 unequal in every cell.
- The fixture at $(N_T, N_G) = (1.5, 3.5)$, as built, equals 28a's checkpoint by `float.hex` in 106 of 106 cells.
- $E'$, and every term that holds $G$ exact, is the same to the last bit at every $N_G$, at all rungs where it was repeated.
- The 32 references: all honest (table C.5).

## The expectations of `terms.md`, each held or not
1. *No mixed row under `joined(N)/N`, mixed rows under `/6`:* **held.**
2. *Values below $z_{e2}$ do not depend on the top:* **held.**
3. *The numerical side falls as the fourth power of the radians per interval:* **roughly.** Halving divides the error by 18.0 (LambdaCDM) and 16.4 (QCD) in the median, but by about 33 above 1e-3; the fitted power is 5.2 and 4.8. Not traced.
4. *$E_{\rm rep}$ nearly flat in $N$, 1e-8 to 1e-7:* **held for the medians.** Not for QCD's largest (the artefact), and not at the 33 QCD $k$ from 3.1e5 to 5.9e7, where the plain error is 2.4e-6 to 2.9e-6 and below 1e-6 was expected.
5. *The step at the join is the seed's own error:* **held on LambdaCDM, not on QCD.**
6. *$A_G$ does not depend on $N_T$, nor $T$'s terms on $N_G$:* **held.** Its second part, that $A_G$ stops moving below some depth, holds to the last bit on the as-built cells (from 3 down on `together`, from 1.25 or 1 on the others). On the whole-phase cells it goes on changing in the last figures, far below the errors.
7. *At $(1.5, 3.5)$ Part C equals 28a's checkpoint:* **held**, 106 of 106.
8. *Storing deeper makes a mixed row slightly worse:* **held.**
9. *(added)* *The $T$ terms and $R{-}G$ agree on the whole-phase and as-built rows within their declared errors:* **not held.** $E'$, $A_{T\rm phase}$ and $A_{T\rm amp}$ agree at 32 of 32 (b, rung). $A_f$, $A_{T\rm num}$ and $R{-}G$ do not at any, by up to 4,000 times the errors.
   *Why* (`out/partC_more.md` §6): the expectation's basis was wrong, not a cell. The integral is the same, as $E'$ shows. But an error enters through the part of the integral that reads it, and the row decides the parts. $f$ is a spline that only the direct quadrature reads (32 of 32 as built), and a whole-phase row has none, so there $A_f$ is exactly 0.
   $T$'s numerical values enter only through the phase quadrature, whose range differs between the rows. No answer above rests on this expectation.
10. *(added)* *$N_G$'s effect on the whole-phase rungs is below the declared error at every rung:* **held**, 32 of 32.

## The runs
- **Part B's run is recorded `failed`** (`handover-29-g-prod-20261222T155430`): 99 of 100 cells ended well. QCD $k = 1.922413\times10^5$ raised in one solve, the one that gives a reference's *own error* at $z_s = 1.5117649\times10^8$, into the row nearest $N = 8$.
  - That cell comes from a second run, `handover-29-g-prod-rerun-20261222T213353` (`done`, 2 of 2). In it that one solve was made with both tolerances doubled. The level is still tighter than its partner's. A cell that had succeeded was run again beside it and is bit-identical.
  - One number depends on the change: the reference's own error at that one midpoint. No error of $G$ does.
  - The ripple's origin does not rest on this $k$: the other six low $k$ show it alone.
- Part A: `handover-29-geometry-repro-20261222T131707`, `handover-29-geometry-arrangements-20261222T140120`. Q3: `handover-29-g-q3-20261222T144617`. Controls: `handover-29-g-controls-20261222T153258`. All `done`.
- Part C: `handover-29-g-fixture-20261223T052227` (`done`, 3,306 of 3,306) and `handover-29-g-refs-20261223T052336` (`done`, 128 readings of 32 calls). The references for the two stationary points: `handover-29-g-refs-stationary-20261223T003834` and `handover-29-g-refs-point-20261223T025115`, both `done`.
- Part C's checks before the launch: `handover-29-g-fixture-checks-20261222T221521` (`done`), and two recorded `failed`: `…-checks-phase-20261222T225757` and `…-checks-turns-20261223T002905`.
  - The first failed at $b = 0$ on the stationary point at $N_T = 1$ alone, and at $b = 0.2$ on the test oracle's count of whole turns (issue I3), which was then corrected in the harness process.
  - The second, with that correction, failed at $b = 0.2$ on the other stationary point alone. Both points were then checked against references and the cells kept, marked.

## What this does not cover
- **Depths shallower than −1**, and the join at −1.
- **Rows shallower than $N_r = -1.5$**, which are numerical under every arrangement here, and most rows deeper than 4.5: only those nearest 5, 6 and 8 and the lowest were scored.
- **The exact phase itself in the lowest row.** No numerical run reaches it. Its reference is carried by the exact phase, so that row tests the splines alone.
- **Other grids and other $k$.** Every count is on the grids that ship.
- **The effect of QCD's ripple on the source integral** was not measured. The fixture has no step of $H$.
- **Other shapes.** Three shapes of triple do not establish others.
- **The numerical side's error, end to end, at a depth $N_G$.** The fixture's ladder sees the represented side only, on exact seeds. The numerical rows show it at eight places in $z_r$, on two shapes.
- **An error of a real seed, end to end.** Part B measures it row by row.
- **How many production triples gain a stationary point** at new places for $T$ and $G$ (issue I4, for prompt 30).
