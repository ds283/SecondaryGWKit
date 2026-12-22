# Where the $T$ hand-over belongs

**Written:** 2026-12-22, from the records of three registered runs (§8). All three ran on the Mac
Studio (`mps026298`; Python 3.13.16), in its checkout on `handover-remedial`, at the dispatch SHA
`28a39abce`, on a clean tree. Offline: no Ray, no datastore, no lock.
**Campaign:** [`prompts/handover`](../../prompts/handover/README.md); prompt
[28a](../../prompts/handover/28a-where-the-t-hand-over-belongs.md), which completes board item E2's
measurement and amends [`T-STOP-DEPTH.md`](T-STOP-DEPTH.md).
**Records:** [`t-hand-over-place/`](t-hand-over-place/): `scripts/`, `out/` and
[`issues.md`](t-hand-over-place/issues.md). The figures come from four generated files:
- [`out/tables_partA.md`](t-hand-over-place/out/tables_partA.md) (A.0–A.7), production's models;
- [`out/tables_partB.md`](t-hand-over-place/out/tables_partB.md) (B.1–B.11), the fixture;
- [`out/tables_options.md`](t-hand-over-place/out/tables_options.md) (C.1–C.3), the criteria's picks and the options;
- [`out/refs.md`](t-hand-over-place/out/refs.md), the Filon references.

The terms, expectations and criteria were fixed first, in
[`out/state/terms.md`](t-hand-over-place/out/state/terms.md) (SHA-256 `fc938b978520…`), which is older than
every manifest and has not been changed.

**Vocabulary.**
- $N$ is a depth in e-folds inside the horizon, and $x_T = k\,c_s\tau$. *Shallower* means nearer
  horizon crossing: smaller $N$ and $x_T$.
- A **point** is a candidate hand-over. `N=<n>` is a fixed depth. `min#j` and `max#j` are $T$'s
  minima and maxima, counted from the shallowest. **`min#1`** is D9's minimum #1; **`max#2`** is
  today's stop (prompt 28's "maximum #4").
- **(a)**, **(b)** and **(c)** are three errors. (a) is $f$'s source spline. (b) is the numerical $T$ as
  the consumer reads it. (c) is the representation (the exact phase) as the consumer reads it. Each
  is the worst over its region, as a fraction of the local envelope. "Median" is over the 50 $k$.
- $D$ is the fixture's end-to-end residue, $N_R - N_{E'}$. Its five terms are `f`, `Tnum`, `Tphase`,
  `Tamp` and `G`.

**The stand-ins.** Nothing in production or in a test module changed. The harness stood in for the
exit-time object, `TOP_EFOLDS`, the fixed-depth stop and the fixture's `Exit`. The user approved two
more on 2026-12-21: $G$'s exit object answering depth 0, and the bypass that lets the exact case E be
built above the fixture's turning point. The log lists each.

---

## The answers

**Q1. The domain top.** Table A.1.
- **It solves.** `build_exact_phase` returns at tops 2, 1 and 0 at all 50 $k$ on both models. It raises
  nowhere.
- **$K$'s own error** in $\alpha$, at top 0, is at most $9.59\times10^{-14}$ (LambdaCDM) and $9.06\times10^{-13}$
  (QCD) at the top, and at most $1.07\times10^{-13}$ and $6.80\times10^{-13}$ at $z_{e2}$.
- **$K$'s $2\theta$ admixture against depth** (table A.1b):
  - LambdaCDM: the median is $2.97\times10^{-14}$ at $N = 2$, $3.06\times10^{-13}$ at $N = 1$,
    $4.98\times10^{-11}$ at $N = 0.5$ and $1.40\times10^{-9}$ at $N = 0$;
  - QCD: a figure exists at 27 of 50 $k$ at $N = 2$ and at 11 at $N = 0$. Where a $k$ has both, at 10 $k$,
    the figure grows by at most 1.56 times (median 1). It is the reading prompt 28's I4 says is not established near a
    declared point, so on QCD the growth is **not established**.
- **Radau's steps** at top 0 are 1.80–2.00 times top 2's (LambdaCDM) and 1.04–2.01 times (QCD).
- **Below $z_{e2}$ nothing changes.** $\alpha$, $R$ and $d\ln M/dz$ are bit-identical to top 2 at every node
  from $z_{e2}$ to $z_{e6}$: 9,805 of 9,805 (LambdaCDM) and 13,584 of 13,584 (QCD), at each raised top.
  The largest change is 0.

**Q2. The candidate points.** Table A.2.
- **24 per $(\text{model}, k)$:** the fifteen fixed depths and nine extrema. **No extremum lies above
  $z_{e2}$**: the scan from $z_{e0}$ found none at any of the 100. So every point shallower than `min#1`
  is a fixed depth.
- **$x_T$ across $k$:**

  | | LambdaCDM | QCD |
  |---|---|---|
  | at a fixed $N$ | $1.3\times10^{-6}$ % | 1.2–1.7 % |
  | at a fixed extremum | $\le 1.8\times10^{-6}$ % | 0.7–3.8 % (`min#1` 3.8 %) |

- **Margin below the top:** table A.2, in e-folds and radians.

**Q3. The numerical side.** Table A.3; medians in §1.
- **On LambdaCDM every error falls towards the horizon, then stops at a floor.** From `max#2` to `min#1` to
  `N=1.5`:
  - (a) goes $2.52\times10^{-4}$, $2.34\times10^{-6}$, $5.75\times10^{-8}$, with a floor of $1.91\times10^{-8}$ at $N \le 1.25$;
  - (b) in $T$ goes $4.50\times10^{-5}$, $7.35\times10^{-7}$, $9.48\times10^{-9}$;
  - (b) in $dT/dz$ goes $3.13\times10^{-5}$, $5.90\times10^{-7}$, $6.82\times10^{-8}$.
- **On QCD, (a) and (b) in $dT/dz$ stop falling much sooner.** Their medians at `min#1` are
  $1.66\times10^{-5}$ and $1.93\times10^{-6}$, and at `N=1.5` they are still $1.24\times10^{-5}$ and $1.50\times10^{-6}$. For
  the $k$ whose numerical region contains QCD's discontinuity at $z = 8.6448\times10^{11}$, the worst error is
  in the grid interval beside it, and moving the hand-over does not reach it.
- **The references' own errors** are at most $3.8\times10^{-11}$ (LambdaCDM) and $5.3\times10^{-9}$ (QCD) for (a), and
  $1.9\times10^{-11}$ and $2.3\times10^{-9}$ for (b) in $T$.

**Q4. The representation side, and the crossing.** Tables A.4, A.4b–e and A.5.
- **In $T$ the representation holds as well at horizon crossing as deeper.** On LambdaCDM (c) in $T$
  holds prompt 18's bar at 50 of 50 $k$ at every point. Its median grows from $5.86\times10^{-10}$ at `max#2` to $5.40\times10^{-9}$ at `N=0`,
  and it is never over $6.54\times10^{-9}$. On QCD it holds at 41 of 50 from
  `N=2.75` up to `N=0`.
- **In $dT/dz$ it degrades towards the horizon.** On LambdaCDM (c) in $dT/dz$ is $5.96\times10^{-9}$ at `min#1`,
  $5.94\times10^{-8}$ at `N=1.5`, $5.10\times10^{-7}$ at `N=1.25` and $1.12\times10^{-5}$ at `N=0`. The bar holds at 50 of 50
  down to `N=1.5` and at 14 at `N=1.25`.
- **What carries it is the consumer's $\omega$**, the derivative of its $\phi$ spline. It is worst at the switch
  node at 1,199 of 1,200 $(k, \text{point})$ on LambdaCDM and at 987 of 1,200 on QCD (table A.4b). The phase itself is not at fault: evaluated directly, the representation agrees with
  the tight reference in $dT/dz$ over the first e-fold below the point to $1.55\times10^{-9}$ (LambdaCDM) and
  $2.66\times10^{-8}$ (QCD) at worst, over `N=0` to `N=2`.
- **The match** is continuous to $4.2\times10^{-15}$ (LambdaCDM) and $6.6\times10^{-15}$ (QCD) of the amplitude at worst, both at `N=0`.
- **The Liouville–Green diagnostic** fires at every $k$ at $N \le 1.5$ and at none deeper.
- **$\omega_{\rm eff}^2 < 0$** at all 100 $(\text{model}, k)$ at $N \le 0.75$, **and at one QCD $k$ ($6.998\times10^6$) at
  $N = 1$**. Production's `TkWKBIntegration.compute()` would refuse there (§3).
- **On QCD, a declared point newly inside the WKB band:** at 11 $k$ at `min#1`, 21 at `N=1.5` and 32 at `N=0`.
  On its own interval (c) is at most $1.27\times10^{-8}$ in $T$. In $dT/dz$ it is at most $4.34\times10^{-8}$ but for two
  cases (table A.4e; issue I1).
- **Where the two sides cross**, going shallower:

| model | in | first label at which (c) > (b), over k | N there, median (range) | x_T there |
|---|---|---|---|---|
| LambdaCDM | T | N=1 ×50 | 1.00 (1.00 – 1.00) | 1.57 (1.57 – 1.57) |
| LambdaCDM | dT/dz | N=1.25 ×36, N=1.5 ×14 | 1.25 (1.25 – 1.50) | 2.02 (2.02 – 2.59) |
| QCD | T | N=0 ×2, N=0.25 ×1, N=0.5 ×2, N=0.75 ×2, N=1.5 ×3, N=1.75 ×4, N=2 ×10, N=2.25 ×1, min#1 ×1, N=2.5 ×2, max#1 ×1, N=3 ×1, N=3.25 ×1, max#2 ×1, N=3.5 ×1, none ×17 | 2.00 (-0.00 – 3.50) | 4.28 (0.58 – 19.2) |
| QCD | dT/dz | N=0 ×7, N=0.25 ×1, N=0.5 ×2, N=0.75 ×2, N=1 ×1, N=1.25 ×2, N=1.5 ×2, N=1.75 ×1, N=2 ×1, N=2.25 ×1, min#1 ×1, N=2.5 ×4, N=2.75 ×1, max#1 ×4, N=3 ×2, min#2 ×1, max#2 ×2, N=3.5 ×2, min#4 ×1, none ×12 | 2.12 (-0.00 – 3.77) | 4.93 (0.578 – 25) |

  On the medians, (c) exceeds (b) in $T$ from `N=1` and in $dT/dz$ from `N=1.25` on LambdaCDM. On QCD it does
  so in $T$ from `N=1.25` and in $dT/dz$ from `N=1`. **On QCD the crossing depends on $k$:** there is none in $T$ at 17
  $k$, all below $1.9\times10^6$, and it lies at or deeper than today's stop at the largest $k$.

**Q5. Position against density.** Table A.7.
- **Both levers work on LambdaCDM, and position moves further.** Refining the grid by two divides (a) at
  today's stop by 13.9 and (b) in $T$ by 15.2 (medians). Moving the point from `max#2` to `min#1` divides them by 108 and
  61.2. Moving it to `N=1.5` divides them by $4.38\times10^3$ and $4.74\times10^3$.
- **On QCD neither lever moves the region's worst (a) once the discontinuity sets it.** At `min#1` and
  `N=1.5`, refining divides the region's (a) by 1 at the median. Over the last e-fold alone it divides it by 14.9 and 5.66.
- The refinement was read on the numerical side only. Whether it also lowers the consumer's $\omega$ error was
  **not measured**.

**Q6. $D$ up towards horizon crossing.** Tables B.1–B.4.
- **Median $|D|$ has a minimum, at $N = 1.0$ at both $b$:** $1.86\times10^{-9}$ ($b = 0$) and $6.37\times10^{-10}$ ($b = 0.2$).
  It is shallow: $N = 0.75$ gives $1.98\times10^{-9}$ and $6.59\times10^{-10}$.
- **The largest $|D|$ does not agree.** At $N = 1.0$ it is $8.72\times10^{-6}$ and $1.37\times10^{-5}$, larger than at every
  other depth but 3.5. It is least at $N = 0.5$ ($b = 0$) and $N = 1.5$ ($b = 0.2$). Both columns, with the
  rung that carries each largest value, are in §2.
- **What bounds it at $N = 1.0$** is `f`, at 10 of 16 rungs ($b = 0$) and 9 ($b = 0.2$).
- **What grows above it** is `Tphase`, which bounds $|D|$ at 10 of 16 ($b = 0$) and 14 of 16 ($b = 0.2$) at
  $N = 0.75$. Every largest value at $N \le 1.25$ is `Tphase` on `q-smooth`.
- **`Tphase` and `Tamp` do not stay below prompt 25's levels.** `Tphase` is above $L_{\rm phase}$ on `q-smooth` at
  $N = 0.75$ to 1.25 at $b = 0$ and at $N = 0.5$ to 1.25 at $b = 0.2$, by up to 22.8 times. At $b = 0$, $N = 0.5$ it is
  below, at 0.52 of the level at most. `Tamp` is above $L_{\rm amp}$ on `q-smooth` at $b = 0.2$, at $N = 0.5$ and
  1.0, by up to 2.25 times. On `together` and `T-first` both stay below at every depth.

**Q7. The controls and the references.**
- **Part A at top 2** reproduces prompt 28's records bit for bit at 100 of 100 cells and 900 of 900 points.
  Today's stop equals `numeric_T_stop` bit for bit at 100 of 100 (table A.0).
- **Part B at $N = 2.25$ and 3.5** equals prompt 28's checkpoint bit for bit at all 568 shared units (table
  B.8). Those cells ran at top 0. The same control at top 2, at `together` 980 and $10^8$, also holds.
- **With the top raised, the same cells do not move at all**, in either part.
- **The declared errors are honest where they were tested:** 16 of 16 calls, the largest true/declared being
  0.00304 ([`refs.md`](t-hand-over-place/out/refs.md)). §6 says what that does and does not test.

**Q8. The method** is §4. **Its criteria pick:**

| criterion | model | picks | x_T | E_f | E_num^T | E_num^dT | E_rep^T | E_rep^dT | bar holds, both | k with ω_eff² < 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| Q8-a (the bar) | LambdaCDM | N=1.5 | 2.59 | 5.75e-08 | 9.48e-09 | 6.82e-08 | 1.70e-09 | 5.94e-08 | 50/50 | 0 |
| Q8-b (minimax) | LambdaCDM | N=1.5 | 2.59 | 5.75e-08 | 9.48e-09 | 6.82e-08 | 1.70e-09 | 5.94e-08 | 50/50 | 0 |
| Q8-c (minimax with f) | LambdaCDM | N=1.5 | 2.59 | 5.75e-08 | 9.48e-09 | 6.82e-08 | 1.70e-09 | 5.94e-08 | 50/50 | 0 |
| Q8-d (the crossing) | LambdaCDM | N=1.5 | 2.59 | 5.75e-08 | 9.48e-09 | 6.82e-08 | 1.70e-09 | 5.94e-08 | 50/50 | 0 |
| Q8-a (the bar) | QCD | max#2 | 15.6 | 2.25e-04 | 3.35e-05 | 3.03e-05 | 9.78e-09 | 1.07e-08 | 39/50 | 0 |
| Q8-b (minimax) | QCD | N=0.75 | 1.22 | 1.24e-05 | 6.91e-09 | 1.78e-08 | 1.23e-08 | 8.30e-07 | 16/50 | 50 |
| Q8-c (minimax with f) | QCD | N=0 | 0.578 | 1.03e-05 | 5.74e-09 | 1.50e-08 | 1.42e-08 | 8.14e-06 | 2/50 | 50 |
| Q8-d (the crossing) | QCD | N=1.5 | 2.59 | 1.24e-05 | 1.23e-08 | 1.50e-06 | 1.17e-08 | 7.82e-08 | 33/50 | 0 |

  Q8-e, on the fixture, picks $N = 0.75$ at both $b$ (table C.1). Its nearest extremum by $x_T$ is `min#1`.
  **Some of these picks do not discriminate, or fall where production refuses a hand-over** (§5):
  - Q8-b on QCD picks `N=0.75` by a margin of 1 part in $10^4$: the median of $S$ is $6.608177\times10^{-6}$ there and
    $6.608895\times10^{-6}$ at `N=1.5`. It stays flat, to 2 parts in $10^4$, down to `max#1` ($N \approx 2.76$), so the stretch
    includes `min#1`;
  - Q8-b's and Q8-c's picks on QCD, and Q8-e's, lie where $\omega_{\rm eff}^2 < 0$.

**Q9. $T$'s place.** The options are §7's: today's stop, `min#1`, `N=1.5`, `N=0.75` and `N=0`, each with its
figures and what it moves. The user chooses.

---

## 1. Part A — both sides at every point

Medians over the 50 $k$. $S$ is the largest of (b) and (c) in $T$ and $dT/dz$; $S_f$ includes (a). "Holds" counts the
$k$ where (c) holds prompt 18's bar in both.

**LambdaCDM**

| label | k | E_num^T | E_rep^T | rep ≤ num, T | E_num^dT | E_rep^dT | rep ≤ num, dT/dz | E_f | S, median | S, largest | S_f, median | S_f, largest | bar holds, both |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N=0 | 50 | 4.32e-10 | 5.40e-09 | **no** | 7.62e-09 | 1.12e-05 | **no** | 1.91e-08 | 1.12e-05 | 1.15e-05 | 1.12e-05 | 1.15e-05 | 0 |
| N=0.25 | 50 | 5.97e-10 | 3.47e-09 | **no** | 9.12e-09 | 4.60e-06 | **no** | 1.91e-08 | 4.60e-06 | 4.91e-06 | 4.60e-06 | 4.91e-06 | 0 |
| N=0.5 | 50 | 7.67e-10 | 1.32e-09 | **no** | 1.09e-08 | 1.70e-07 | **no** | 1.91e-08 | 1.70e-07 | 3.17e-07 | 1.70e-07 | 3.17e-07 | 35 |
| N=0.75 | 50 | 7.42e-10 | 5.68e-09 | **no** | 1.03e-08 | 1.44e-06 | **no** | 1.91e-08 | 1.44e-06 | 1.47e-06 | 1.44e-06 | 1.47e-06 | 11 |
| N=1 | 50 | 7.42e-10 | 5.98e-09 | **no** | 1.03e-08 | 1.23e-06 | **no** | 1.91e-08 | 1.23e-06 | 1.26e-06 | 1.23e-06 | 1.26e-06 | 0 |
| N=1.25 | 50 | 3.37e-09 | 2.21e-09 | yes | 2.69e-08 | 5.10e-07 | **no** | 1.91e-08 | 5.10e-07 | 5.48e-07 | 5.10e-07 | 5.48e-07 | 14 |
| N=1.5 | 50 | 9.48e-09 | 1.70e-09 | yes | 6.82e-08 | 5.94e-08 | yes | 5.75e-08 | 6.92e-08 | 8.75e-08 | 6.92e-08 | 8.75e-08 | 50 |
| N=1.75 | 50 | 1.90e-08 | 1.90e-09 | yes | 9.17e-08 | 5.73e-08 | yes | 1.02e-07 | 9.17e-08 | 1.08e-07 | 1.02e-07 | 1.42e-07 | 50 |
| N=2 | 50 | 1.73e-08 | 5.21e-10 | yes | 8.59e-08 | 1.25e-08 | yes | 9.86e-07 | 8.59e-08 | 1.08e-07 | 9.86e-07 | 1.27e-06 | 50 |
| N=2.25 | 50 | 3.71e-07 | 1.21e-09 | yes | 5.17e-07 | 1.01e-08 | yes | 1.26e-06 | 5.17e-07 | 5.44e-07 | 1.26e-06 | 1.46e-06 | 50 |
| min#1 | 50 | 7.35e-07 | 1.18e-09 | yes | 5.90e-07 | 5.96e-09 | yes | 2.34e-06 | 7.35e-07 | 8.95e-07 | 2.34e-06 | 2.57e-06 | 50 |
| N=2.5 | 50 | 7.33e-07 | 3.94e-10 | yes | 5.68e-07 | 1.80e-08 | yes | 5.35e-06 | 7.33e-07 | 1.01e-06 | 5.35e-06 | 8.19e-06 | 50 |
| N=2.75 | 50 | 5.05e-06 | 5.70e-10 | yes | 3.52e-06 | 3.12e-09 | yes | 2.15e-05 | 5.05e-06 | 5.36e-06 | 2.15e-05 | 2.56e-05 | 50 |
| max#1 | 50 | 5.19e-06 | 5.84e-10 | yes | 3.40e-06 | 1.80e-09 | yes | 2.34e-05 | 5.19e-06 | 5.46e-06 | 2.34e-05 | 2.68e-05 | 50 |
| N=3 | 50 | 7.33e-06 | 4.98e-10 | yes | 1.36e-05 | 7.83e-09 | yes | 7.50e-05 | 1.36e-05 | 1.61e-05 | 7.50e-05 | 9.65e-05 | 50 |
| min#2 | 50 | 1.84e-05 | 8.24e-10 | yes | 1.17e-05 | 1.21e-09 | yes | 9.19e-05 | 1.84e-05 | 1.96e-05 | 9.19e-05 | 1.04e-04 | 50 |
| N=3.25 | 50 | 2.26e-05 | 3.97e-10 | yes | 3.54e-05 | 4.32e-09 | yes | 2.37e-04 | 3.54e-05 | 3.84e-05 | 2.37e-04 | 3.02e-04 | 50 |
| max#2 | 50 | 4.50e-05 | 5.86e-10 | yes | 3.13e-05 | 1.22e-09 | yes | 2.52e-04 | 4.50e-05 | 4.78e-05 | 2.52e-04 | 3.47e-04 | 50 |
| min#3 | 50 | 9.46e-05 | 4.66e-10 | yes | 7.08e-05 | 1.18e-09 | yes | 5.88e-04 | 9.46e-05 | 1.15e-04 | 5.88e-04 | 7.73e-04 | 50 |
| N=3.5 | 50 | 1.01e-04 | 3.81e-10 | yes | 6.97e-05 | 2.08e-09 | yes | 9.89e-04 | 1.01e-04 | 1.19e-04 | 9.89e-04 | 1.12e-03 | 50 |
| max#3 | 50 | 1.71e-04 | 4.59e-10 | yes | 1.41e-04 | 1.17e-09 | yes | 1.42e-03 | 1.73e-04 | 2.18e-04 | 1.42e-03 | 1.98e-03 | 50 |
| min#4 | 50 | 2.85e-04 | 4.54e-10 | yes | 2.56e-04 | 1.11e-09 | yes | 2.84e-03 | 2.88e-04 | 3.35e-04 | 2.84e-03 | 4.20e-03 | 50 |
| max#4 | 50 | 4.31e-04 | 5.12e-10 | yes | 4.38e-04 | 1.06e-09 | yes | 5.67e-03 | 4.69e-04 | 5.66e-04 | 5.67e-03 | 8.53e-03 | 50 |
| min#5 | 50 | 6.64e-04 | 5.63e-10 | yes | 7.00e-04 | 9.86e-10 | yes | 8.72e-03 | 7.04e-04 | 9.67e-04 | 8.72e-03 | 1.37e-02 | 50 |

**QCD**

| label | k | E_num^T | E_rep^T | rep ≤ num, T | E_num^dT | E_rep^dT | rep ≤ num, dT/dz | E_f | S, median | S, largest | S_f, median | S_f, largest | bar holds, both |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N=0 | 50 | 5.74e-09 | 1.42e-08 | **no** | 1.50e-08 | 8.14e-06 | **no** | 1.03e-05 | 1.08e-05 | 2.83e-04 | 1.70e-05 | 2.83e-04 | 2 |
| N=0.25 | 50 | 5.74e-09 | 1.40e-08 | **no** | 1.57e-08 | 3.56e-06 | **no** | 1.03e-05 | 7.73e-06 | 2.83e-04 | 1.91e-05 | 2.83e-04 | 1 |
| N=0.5 | 50 | 5.88e-09 | 1.37e-08 | **no** | 1.68e-08 | 3.84e-07 | **no** | 1.11e-05 | 6.86e-06 | 2.83e-04 | 2.01e-05 | 2.83e-04 | 23 |
| N=0.75 | 50 | 6.91e-09 | 1.23e-08 | **no** | 1.78e-08 | 8.30e-07 | **no** | 1.24e-05 | 6.61e-06 | 2.83e-04 | 2.01e-05 | 2.83e-04 | 16 |
| N=1 | 50 | 7.38e-09 | 1.31e-08 | **no** | 1.98e-08 | 1.15e-06 | **no** | 1.24e-05 | 6.61e-06 | 2.83e-04 | 2.01e-05 | 2.83e-04 | 15 |
| N=1.25 | 50 | 8.84e-09 | 1.22e-08 | **no** | 9.95e-07 | 3.30e-07 | yes | 1.24e-05 | 6.61e-06 | 2.83e-04 | 2.01e-05 | 2.83e-04 | 23 |
| N=1.5 | 50 | 1.23e-08 | 1.17e-08 | yes | 1.50e-06 | 7.82e-08 | yes | 1.24e-05 | 6.61e-06 | 2.83e-04 | 2.01e-05 | 2.83e-04 | 33 |
| N=1.75 | 50 | 1.77e-08 | 1.26e-08 | yes | 1.50e-06 | 1.01e-07 | yes | 1.24e-05 | 6.61e-06 | 2.83e-04 | 2.01e-05 | 2.83e-04 | 33 |
| N=2 | 50 | 2.08e-08 | 1.17e-08 | yes | 1.93e-06 | 8.85e-08 | yes | 1.44e-05 | 6.61e-06 | 2.83e-04 | 2.23e-05 | 2.83e-04 | 30 |
| N=2.25 | 50 | 2.62e-07 | 1.12e-08 | yes | 1.93e-06 | 3.09e-08 | yes | 1.66e-05 | 6.61e-06 | 2.83e-04 | 2.38e-05 | 2.83e-04 | 33 |
| min#1 | 50 | 4.51e-07 | 1.16e-08 | yes | 1.93e-06 | 2.03e-08 | yes | 1.66e-05 | 6.61e-06 | 2.83e-04 | 2.38e-05 | 2.83e-04 | 37 |
| N=2.5 | 50 | 8.45e-07 | 1.16e-08 | yes | 2.31e-06 | 3.24e-08 | yes | 1.81e-05 | 6.61e-06 | 2.83e-04 | 2.50e-05 | 2.83e-04 | 33 |
| N=2.75 | 50 | 3.99e-06 | 1.10e-08 | yes | 4.00e-06 | 1.31e-08 | yes | 2.40e-05 | 6.61e-06 | 2.83e-04 | 2.63e-05 | 2.83e-04 | 36 |
| max#1 | 50 | 4.04e-06 | 1.11e-08 | yes | 3.92e-06 | 1.34e-08 | yes | 2.50e-05 | 6.61e-06 | 2.83e-04 | 2.65e-05 | 2.83e-04 | 35 |
| N=3 | 50 | 6.67e-06 | 9.61e-09 | yes | 1.15e-05 | 1.36e-08 | yes | 6.49e-05 | 1.30e-05 | 2.83e-04 | 6.50e-05 | 2.83e-04 | 36 |
| min#2 | 50 | 1.53e-05 | 9.96e-09 | yes | 1.13e-05 | 1.16e-08 | yes | 7.58e-05 | 1.71e-05 | 2.83e-04 | 7.74e-05 | 2.83e-04 | 38 |
| N=3.25 | 50 | 1.98e-05 | 9.65e-09 | yes | 3.09e-05 | 1.10e-08 | yes | 1.92e-04 | 3.28e-05 | 2.83e-04 | 1.92e-04 | 3.21e-04 | 37 |
| max#2 | 50 | 3.35e-05 | 9.78e-09 | yes | 3.03e-05 | 1.07e-08 | yes | 2.25e-04 | 3.75e-05 | 2.83e-04 | 2.25e-04 | 4.38e-04 | 39 |
| min#3 | 50 | 7.25e-05 | 8.68e-09 | yes | 6.54e-05 | 9.42e-09 | yes | 5.09e-04 | 7.89e-05 | 2.83e-04 | 5.09e-04 | 8.11e-04 | 39 |
| N=3.5 | 50 | 8.45e-05 | 7.71e-09 | yes | 6.07e-05 | 1.02e-08 | yes | 7.22e-04 | 8.75e-05 | 2.83e-04 | 7.22e-04 | 1.14e-03 | 39 |
| max#3 | 50 | 1.33e-04 | 8.41e-09 | yes | 1.27e-04 | 9.00e-09 | yes | 1.10e-03 | 1.54e-04 | 2.83e-04 | 1.10e-03 | 2.03e-03 | 40 |
| min#4 | 50 | 2.31e-04 | 7.66e-09 | yes | 2.12e-04 | 9.09e-09 | yes | 1.86e-03 | 2.44e-04 | 3.71e-04 | 1.86e-03 | 3.80e-03 | 40 |
| max#4 | 50 | 3.57e-04 | 6.79e-09 | yes | 3.62e-04 | 8.28e-09 | yes | 3.59e-03 | 3.98e-04 | 6.13e-04 | 3.59e-03 | 7.62e-03 | 41 |
| min#5 | 50 | 5.45e-04 | 6.57e-09 | yes | 6.22e-04 | 7.96e-09 | yes | 6.91e-03 | 6.37e-04 | 1.11e-03 | 6.91e-03 | 1.29e-02 | 42 |

The references' own errors, the ranges over $k$ and the last e-fold are in tables A.3 and A.4. Every $k$
where the bar fails is in A.4c. The crossing per $k$ on QCD is in A.5.

**What sets $S$ on QCD** (table A.6). From `N=0` to `min#1` it is, at all but a few $k$, either (b) in $dT/dz$
beside the discontinuity or (c) in $dT/dz$. At the eight largest $k$, (c) fails the bar at every point: that is the ripple of
`[19-the-ripple-above-qcds-discontinuity-…]`. Neither moves with the hand-over, so $S$'s median is
$6.61\times10^{-6}$ from `N=0.75` to `max#1`.

---

## 2. Part B — $D$ against depth on the fixture

| b | N | x_T | median \|D\| | largest \|D\| | at | its bounding term | second largest | median \|D\|/S_N | median error of D | f bounds | Tnum bounds | Tphase bounds | Tamp bounds | G bounds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.5 | 0.95 | 2.82e-09 | 1.28e-07 **least** | q-smooth 10000 | Tphase | 1.20e-07 | 2.50e-09 | 7.6e-11 | 0 | 0 | 10 | 5 | 1 |
| 0 | 0.75 | 1.22 | 1.98e-09 | 1.64e-06 | q-smooth 1e+07 | Tphase | 1.42e-06 | 1.16e-09 **least** | 9.8e-11 | 0 | 3 | 10 | 2 | 1 |
| 0 | 1 | 1.57 | 1.86e-09 **least** | 8.72e-06 | q-smooth 10000 | Tphase | 8.24e-06 | 1.47e-09 | 1.3e-10 | 10 | 0 | 5 | 1 | 0 |
| 0 | 1.25 | 2.02 | 6.36e-09 | 2.44e-06 | q-smooth 10000 | Tphase | 2.36e-06 | 3.43e-09 | 8.7e-11 | 9 | 1 | 4 | 2 | 0 |
| 0 | 1.5 | 2.59 | 1.71e-08 | 1.88e-07 | q-smooth 1e+07 | Tnum | 1.73e-07 | 1.03e-08 | 6.3e-11 | 6 | 7 | 3 | 0 | 0 |
| 0 | 1.75 | 3.32 | 5.45e-08 | 1.47e-06 | together 980 | f | 4.76e-07 | 2.42e-08 | 7.5e-11 | 10 | 4 | 2 | 0 | 0 |
| 0 | 2 | 4.27 | 9.75e-08 | 8.84e-07 | together 980 | f | 7.80e-07 | 5.82e-08 | 7.9e-11 | 10 | 6 | 0 | 0 | 0 |
| 0 | 2.25 | 5.48 | 7.77e-07 | 6.82e-06 | together 980 | f | 3.11e-06 | 4.50e-07 | 8.3e-11 | 11 | 5 | 0 | 0 | 0 |
| 0 | 3.5 | 19.12 | 7.97e-05 | 3.51e-03 | together 980 | f | 1.10e-03 | 2.23e-05 | 2.0e-09 | 11 | 5 | 0 | 0 | 0 |
| 0.2 | 0.5 | 0.93 | 7.13e-10 | 9.03e-06 | q-smooth 1e+06 | Tphase | 4.94e-06 | 5.06e-10 | 3.0e-11 | 0 | 0 | 14 | 1 | 1 |
| 0.2 | 0.75 | 1.20 | 6.59e-10 | 1.52e-06 | q-smooth 1e+06 | Tphase | 7.71e-07 | 4.15e-10 **least** | 2.1e-11 | 0 | 0 | 14 | 1 | 1 |
| 0.2 | 1 | 1.54 | 6.37e-10 **least** | 1.37e-05 | q-smooth 1e+06 | Tphase | 6.53e-06 | 5.21e-10 | 3.3e-11 | 9 | 0 | 5 | 1 | 1 |
| 0.2 | 1.25 | 1.97 | 3.57e-09 | 4.59e-06 | q-smooth 1e+06 | Tphase | 2.48e-06 | 2.99e-09 | 2.0e-11 | 10 | 0 | 5 | 1 | 0 |
| 0.2 | 1.5 | 2.54 | 4.16e-09 | 1.35e-06 **least** | q-smooth 100000 | Tphase | 1.16e-06 | 3.49e-09 | 2.2e-11 | 10 | 1 | 5 | 0 | 0 |
| 0.2 | 1.75 | 3.26 | 3.20e-08 | 3.22e-06 | q-smooth 1e+06 | Tnum | 2.00e-06 | 2.55e-08 | 1.6e-11 | 10 | 6 | 0 | 0 | 0 |
| 0.2 | 2 | 4.18 | 4.74e-08 | 3.38e-06 | q-smooth 1e+06 | Tnum | 2.82e-06 | 3.95e-08 | 2.0e-11 | 11 | 5 | 0 | 0 | 0 |
| 0.2 | 2.25 | 5.37 | 3.13e-07 | 3.78e-06 | q-smooth 100000 | Tnum | 3.60e-06 | 2.58e-07 | 2.8e-11 | 11 | 5 | 0 | 0 | 0 |
| 0.2 | 3.5 | 18.73 | 1.40e-05 | 7.77e-05 | q-smooth 100000 | Tnum | 5.60e-05 | 8.34e-06 | 1.0e-09 | 6 | 10 | 0 | 0 | 0 |

- **The two columns disagree because different rungs carry them.** The median follows `together` and
  `T-first`. The largest values at $N \le 1.25$ all sit on `q-smooth`, from `Tphase`.
- **Per rung** (table B.2), $|D|$ is least at $N$ between 0.5 and 2.0. At $b = 0$ it is least at 0.5, the shallowest
  measured, at 5 of 16 rungs, so nothing here shows a minimum on those five. At $b = 0.2$ it never is.
- **Additivity** holds at 72 of 72 full rungs, and $A_i = B_i$ at 360 of 360 (table B.5). The geometry control
  $N_{E'} - N_E$ is within its error at all 72. Completeness is bit for bit at all 18 $(b, N)$.
- **No $D$ is estimated.** At $b = 0.2$ on `T-first` the record has no `N_plus_K` and no `predicted`, because the cell's
  reference calculation stopped at its $O(1/x)$ figure. Its target and head were already recorded, and
  `predicted` is formed from those two by the cell's own arithmetic. That arithmetic reproduces `predicted`
  bit for bit on all 863 $b = 0.2$ cells that do record it. It affects 5 of the 16 rungs at $b = 0.2$.
- **`converged` is false on 2,104 of 2,472 cells (85 %)**, beside 1,907 of 2,200 (87 %) in prompt 28 (table B.9).
  - **What it means:** at least one Levin call in the cell missed its own request, here $10^{-12}$ of that call's
    value, or returned a leaf the code does not trust. Every one of these cells is also `phase_limited`.
  - **Why the figures can be used:** the flag does not test the declared error, and every figure here carries
    that error. For these cells it is $1.51\times10^{-11}$ relative at the median and $2.71\times10^{-8}$ at the largest.
    The median error of $D$ is at least 14 times below the median $|D|$ at every depth.
  - **What it leaves:** the declared errors are tested only at §6's 16 calls.

$D$ and its five terms at every rung and depth, with their errors, are in table B.10.

---

## 3. The region where $\omega_{\rm eff}^2 < 0$

$T$'s equation has a turning point, where its Liouville–Green frequency vanishes. That is a property of the
equation. In radiation it is at $x_T = \sqrt2$, about 0.9 e-folds inside the horizon. Where it falls depends on the background:
- on production's models $\omega_{\rm eff}^2$ is negative at every $k$ at $N \le 0.75$, positive at every $k$ at
  $N \ge 1.25$, and at $N = 1$ negative at one QCD $k$ only;
- on the fixture at $b = 0.2$ it vanishes at $x_T = 1.6248$, so it is negative at $N = 1.0$ ($x_T = 1.54$), the depth of
  least median $|D|$ there. At $b = 0$ it is positive at $N = 1.0$ ($x_T = 1.57$).

**Production's `compute()` refuses a hand-over there** (`TkWKBIntegration.py:757`). That is a production check, on
the Liouville–Green frequency. The phase that is stored is the exact phase's, whose frequency is the
Kummer solution's and not $\omega_{\rm eff}$. The harness measured these points without calling `compute()`.

**The user's expectation** (2026-12-20), quoted as it was relayed:

> "Treat (i) and (ii) as readings for now. For (ii), having `omega^2` negative probably means that the phase
> representation we derive from the Kummer equation may no longer be smooth and featureless, and probably this
> will rule it out."

It is an expectation, not a result. **What was measured** (table C.3):
- **For it:**
  - $K$'s $2\theta$ admixture rises on LambdaCDM by a median factor of $4.62\times10^4$ from $N = 2$ to $N = 0$;
  - (c) in $dT/dz$ rises to $1.12\times10^{-5}$ at `N=0` on LambdaCDM, and the bar fails there at every $k$;
  - on the fixture `Tphase` passes prompt 25's level.
- **Against it:**
  - the phase solves at every $k$, and on LambdaCDM its own error at the top stays at most $9.59\times10^{-14}$;
  - the admixture is still only $1.40\times10^{-9}$ at `N=0` on LambdaCDM;
  - evaluated directly, the phase reproduces $T$ to $5.69\times10^{-10}$ and $dT/dz$ to $2.73\times10^{-10}$ over the first
    e-fold below `N=0` on LambdaCDM;
  - nothing switches on at $\omega_{\rm eff}^2 = 0$. On LambdaCDM (c) in $dT/dz$ is about as large at `N=1`
    ($1.23\times10^{-6}$, $\omega_{\rm eff}^2 > 0$) as at `N=0.75` ($1.44\times10^{-6}$, $< 0$), and smaller at `N=0.5`
    ($1.70\times10^{-7}$);
  - median $|D|$ at $N = 0.5$ and 0.75 is within a factor of 1.6 of its least.
- **Not settled:** on QCD the admixture cannot be read (Q1), so whether the phase is featureless there is not
  established.

### 3.1 Why the extremum search fails from above $z_{e2}$

The user asked (as relayed): "why does the extremum search fail if started above `ze2`? Surely it should just
proceed until it finds an extremum, one of the ones that is known to exist below `ze2` if needed."

**It does not proceed, because its step is set by the local frequency.** `find_phase_extremum` steps down by one
sixteenth of a cycle of $\omega_{\rm eff}$ where $\omega_{\rm eff}^2 > 0$, and by $10^{-3}z$ where it is not. Near the
turning point $\omega_{\rm eff}$ is almost zero, so a sixteenth of a cycle is longer than the whole window. The search
jumps over every extremum and leaves the window.
- **From $z_{e0}$** it raises at 100 of 100 $(\text{model}, k)$. The mechanism was reproduced exactly at LambdaCDM
  $k = 2\times10^6$ (the log): small steps down to $x_T = 1.4150$, then one step of $-3.1\times10^{12}$ in $z$, to
  $z = -2.7354\times10^{12}$.
- **From $z_{e1}$** it returns `max#1`, the first maximum, at 94 of 100. **It misses at six QCD $k$**, where
  $\omega_{\rm eff}^2$ is small or negative at $z_{e1}$ too:

| model | k | first step / z | the search |
|---|---|---|---|
| QCD | 5.048e+06 | 0.941 | max#4 |
| QCD | 5.943e+06 | 2.787 | raised TypeError |
| QCD | 6.998e+06 | ω_eff² < 0 | raised RuntimeError |
| QCD | 8.241e+06 | 2.273 | raised TypeError |
| QCD | 9.703e+06 | 1.149 | raised TypeError |
| QCD | 1.143e+07 | 0.913 | max#2 |

  At two of them it returns a deeper maximum **without any error**. At three the first step leaves the window at
  once, and the search's own error message then fails to format, so a `TypeError` hides the real reason.

---

## 4. The method

*Written to be read without this record's tables. It says how to measure a candidate hand-over, and lists criteria
for choosing. It does not choose one.*

A hand-over at a point splits a mode in two. Above it (earlier) the consumer reads the **numerical solution**; below
it the consumer reads the **representation**, an amplitude and phase. Moving the point shallower takes oscillation
away from the numerical side's splines and gives the representation a harder region. Each side is measured **as the
consumer receives it**, after splining, because that is where the errors are.

**1. List the candidates, per $k$.**
- Every extremum of the numerical solution, and fixed depths $N$ in steps of 0.25 e-folds.
- Raise the exact phase's domain top until the solver, not the setting, stops the list. Record whether it solves,
  its own error against a tighter solve, and whether anything below the old top changes.
- Find extrema by scanning the derivative's sign on a dense solution. Production's search cannot be trusted near
  $\omega_{\rm eff}^2 = 0$ (§3.1).
- Record $\omega_{\rm eff}^2$ at each point, and any production check that would refuse it.

**2. Make a reference**: the same equation at tolerances 100 times tighter, and again tighter, so that the
reference's own error is known. Normalise every error by the local envelope of the quantity.

**3. Measure the numerical side.** Take the worst error, over the region and over its last e-fold, of:
- the source $f$'s spline, $E_f$;
- the consumer's spline of the function and of its derivative, $E_{\rm num}$;
- the solver itself, which should not depend on the point.

**4. Measure the representation side.** Take the worst error from the point down:
- the consumer's function and derivative, $E_{\rm rep}$;
- then **split it**: the consumer's splines of $\ln M$, $(1+z)\,d\ln M/dz$, $\phi$ and $\omega$ against the
  representation evaluated directly, and the direct evaluation against the reference. This says whether a failure is
  the phase's or the spline's;
- the match's continuity, and the behaviour at every declared point of the background that newly falls in the band.

**5. Separate position from density.** At a few points, repeat step 3 with the grid refined by two near the
hand-over. An error that neither lever moves is set elsewhere, and will make a criterion flat.

**6. Measure the end-to-end residue $D$** on a fixture whose exact answer is known, against depth, with its error split
into one term per factor. Prove the split complete bit for bit. Report the median **and** the largest $|D|$, with the
rung that carries it: here they pick different depths. Check the quadrature's declared errors against an independent
reference.

**7. Apply the criteria**, stated before the runs. A *label* is a fixed $N$ or a numbered extremum.

| criterion | the rule |
|---|---|
| Q8-a, the bar | the shallowest label at which the representation holds prompt 18's bar (below), in function and derivative, at no fewer $k$ than at today's stop |
| Q8-b, minimax | the label with the least median over $k$ of $S = \max(E_{\rm num}, E_{\rm rep})$ over function and derivative |
| Q8-c, minimax with $f$ | the same, with $E_f$ inside the maximum |
| Q8-d, the crossing | the shallowest label such that there, and at every deeper label, the median $E_{\rm rep}$ is at most the median $E_{\rm num}$, in function and derivative |
| Q8-e, the fixture | the depth with the least median $\lvert D\rvert/S_N$ over the rungs |

- **Prompt 18's bar** is ten times the solver's own error: the representation holds it where its error, in the
  quantity named, is no larger than that.
- **$S_N$** is the rung's scale, from prompt 25's `terms.md` §2. It is the largest of the three parts of the realistic
  total (the numerical quadrature, the Levin part and the analytic radiation part), in the units of $N$:
  $S_N = |N_R|\,\max(|{\rm numeric\_quad}_R|, |{\rm WKB\_Levin}_R|, |{\rm analytic\_rad}_R|)/|{\rm total}_R|$.
- **A median hides $k$ that never improve.** Where an error is set far from the hand-over, Q8-b and Q8-c compare
  numbers that do not depend on the point. Count which error sets the maximum at each label before reading the pick.
- **Q8-a and Q8-d constrain the representation; Q8-b, Q8-c and Q8-e balance the two sides.** None looks at the
  largest $|D|$.

**What is particular to $T$, and what $G$ needs instead:**
- **One run or many.** $T$ is one solution per $k$. $G$ is assembled from runs at many $z_{\rm source}$, and its hand-over
  is in $z_{\rm response}$, per source. "The worst over the region" becomes the worst over sources as well, and the
  consumer splines across runs. That is a new error with no counterpart here.
- **The source $f$.** $E_f$ is $T$'s alone: $f$ is built from $T$, not from $G$. Q8-c needs a substitute, or falls away.
- **Uniformity.** A fixed $N$ gives $T$ one phase at every $k$. $G$'s phase at a fixed $N$ also depends on the source, so
  that is to be measured.
- **The turning point** is that of $G$'s own equation. $T$'s $x_T = \sqrt2$ does not carry over.
- **The domain top** is shared (below), so the list in step 1 cannot be raised for $G$ alone without a production change.
- **The fixture** here holds $G$ at $N = 3.5$. $G$'s scan holds $T$ fixed and moves $G$.

### 4.1 $T$ and $G$ share one `TOP_EFOLDS`

`exact_phase.TOP_EFOLDS = 2` is **a choice**, not a principle: prompt 17's one e-fold of margin above $z_{e3}$ (D9). It is
one constant, read by both sectors' solves; no record gives a reason for sharing it. **Raising it for $T$ would move, for $G$:**
- **the stored rows.** It is in the lookup key of both sectors' WKB rows (`ep_top_efolds`), so every $T$ and every $G$
  WKB row would miss and be computed again;
- **the solve.** $G$'s $K$ would run up to the new top. On the fixture it solved at top 0 in all 2,376 solves;
- **no value below $z_{e2}$, on the fixture:** the 568 units shared with prompt 28 ran with both sectors at top 0
  and are bit-identical to top 2. On production's models $G$ was **not measured**;
- **at top 0, both sectors would raise.** The code reads `z_exit_subh_e0`, and production stores depths 1–6 only.
  Horizon crossing itself is stored, as `z_exit`. Top 1 has no such gap.

It would not move $G$'s hand-over, window or guards.

---

## 5. The criteria's picks

| b | picks | x_T | median \|D\|/S_N | terms bounding \|D\| there (rungs) | term whose median grows most one depth shallower | nearest extremum by x_T | its x_T | least median \|D\| (not the criterion) | least largest \|D\| (not the criterion) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | N=0.75 | 1.22 | 1.16e-09 | Tphase 10, Tnum 3, Tamp 2, G 1 | Tphase (5.03e-10 → 9.19e-10 at N = 0.5) | min#1 | 5.76 | N=1 | N=0.5 |
| 0.2 | N=0.75 | 1.20 | 4.15e-10 | Tphase 14, G 1, Tamp 1 | G (7.25e-12 → 1.10e-11 at N = 0.5) | min#1 | 5.76 | N=1 | N=1.5 |

- **On LambdaCDM Q8-a to Q8-d all pick `N=1.5`.** The four are not independent: each reads (c), whose error in $dT/dz$ rises by
  a factor of 8.6 between `N=1.5` and `N=1.25`.
- **On QCD they pick four different points.**
  - **Q8-a picks today's stop.** Its count there is 39, and no shallower label exceeds 38.
  - **Q8-b picks `N=0.75`, but is flat** to 2 parts in $10^4$ from there to `max#1`, $N \approx 2.76$ (§1). As stated it picks a point; the figures
    do not distinguish that point from its neighbours.
  - **Q8-c picks `N=0`**, the domain top itself, with $S_f = 1.70\times10^{-5}$ against $2.01\times10^{-5}$ at `N=0.5`.
  - **Q8-d picks `N=1.5`**, on medians. At 33 $k$ in $T$ and 38 in $dT/dz$ the sides cross at some depth, and that depth varies
    from `N=0` to `min#4`.
- **Q8-e picks `N=0.75` at both $b$.** `Tphase` bounds $|D|$ there at 10 and 14 of 16 rungs. One depth shallower, the
  term whose median grows most is `Tphase` at $b = 0$. At $b = 0.2$ it is `G`, at $10^{-11}$: no term's median accounts for the rise
  there. Unnormalised, the least median $|D|$ is at $N = 1.0$, which is the depth §2.7's references used.

**No criterion was adjusted after the runs.**

---

## 6. The references

Four Filon readings of each of $R$'s four $G\pm q\pm r$ calls at `together` 980, at $N = 0.5$ (the shallowest measured) and
$N = 1.0$ (the least median $|D|$), at both $b$. Each captured call was first checked, bit for bit, to be the call Part B's
cell made. The rule is [B2-AT-HEAD.md](B2-AT-HEAD.md) §7.2's.

| (b, N) | call | regions | depth | converged | declared / value | true error / value | true / declared | scatter / declared | verdict |
|---|---|---|---|---|---|---|---|---|---|
| b=0, N=0.5 | `G+q+r` | 70 | 12 | False | 3.04e-11 | 2.64e-14 | 0.000868 | 2.3e-05 | honest |
| b=0, N=0.5 | `G+q-r` | 91 | 11 | False | 9.61e-11 | 2.88e-13 | 0.00299 | 0.000175 | honest |
| b=0, N=0.5 | `G-q+r` | 105 | 11 | False | 3.45e-11 | 6.51e-14 | 0.00188 | 0.000142 | honest |
| b=0, N=0.5 | `G-q-r` | 112 | 11 | False | 2.3e-10 | 6.97e-13 | 0.00304 | 0.000689 | honest |
| b=0, N=1 | `G+q+r` | 86 | 12 | False | 7.66e-11 | 7.81e-16 | 1.02e-05 | 5.71e-06 | honest |
| b=0, N=1 | `G+q-r` | 118 | 11 | False | 1.16e-10 | 2.87e-13 | 0.00247 | 0.000187 | honest |
| b=0, N=1 | `G-q+r` | 130 | 11 | False | 3.66e-11 | 2.58e-14 | 0.000704 | 0.000189 | honest |
| b=0, N=1 | `G-q-r` | 80 | 11 | False | 2.83e-10 | 1.14e-13 | 0.000403 | 0.0002 | honest |
| b=0.2, N=0.5 | `G+q+r` | 101 | 13 | False | 1.55e-11 | 6.82e-15 | 0.00044 | 5.4e-06 | honest |
| b=0.2, N=0.5 | `G+q-r` | 72 | 12 | False | 6.71e-11 | 3.87e-14 | 0.000576 | 0.000133 | honest |
| b=0.2, N=0.5 | `G-q+r` | 127 | 12 | False | 3.97e-11 | 4.03e-14 | 0.00102 | 5.59e-05 | honest |
| b=0.2, N=0.5 | `G-q-r` | 130 | 12 | False | 1.14e-10 | 2.02e-13 | 0.00178 | 0.000249 | honest |
| b=0.2, N=1 | `G+q+r` | 43 | 10 | False | 5.14e-11 | 2.49e-14 | 0.000485 | 2.17e-06 | honest |
| b=0.2, N=1 | `G+q-r` | 94 | 12 | False | 7.92e-11 | 6.91e-14 | 0.000873 | 4.61e-05 | honest |
| b=0.2, N=1 | `G-q+r` | 108 | 11 | False | 4.44e-10 | 1.87e-13 | 0.000422 | 4.3e-06 | honest |
| b=0.2, N=1 | `G-q-r` | 95 | 11 | False | 1.08e-10 | 4.76e-15 | 4.4e-05 | 5.18e-05 | honest |

**16 honest, 0 dishonest, 0 between.**
- **They test** that the Levin quadrature's declared errors bound its true errors on these calls, although every one is
  flagged unconverged.
- **They do not test:**
  - the integrand. A wrong $f$, $T$ or phase would be integrated just as honestly;
  - the calls nearest $T$'s hand-over. These 16 lie where $G$ is already a phase too, far below it; the $r$ and $q\pm r$ calls
    above them were not referenced;
  - any rung but `together` 980. In particular **not `q-smooth`**, which carries every excess of `Tphase` and `Tamp`;
  - the regions integrated by `quad`.

---

## 7. The decisions, for the user

**Nothing is recommended.** Points are listed from the deepest to the shallowest.

**The user decided on 2026-12-22** (README §7 **D10**, after this record was written): no single criterion; the
best compromise among them all, which for $T$ is $N = 1.5$ on both models, provisionally until prompt 30.

### 7.1 The method

Which criterion, or which combination, places the hand-over for $T$ and then for $G$? Another may be named instead.

| criterion | LambdaCDM | QCD | fixture |
|---|---|---|---|
| Q8-a, the bar | `N=1.5` | `max#2` | — |
| Q8-b, minimax | `N=1.5` | `N=0.75` (flat to `max#1`, $N \approx 2.76$; $\omega_{\rm eff}^2 < 0$) | — |
| Q8-c, minimax with $f$ | `N=1.5` | `N=0` ($\omega_{\rm eff}^2 < 0$) | — |
| Q8-d, the crossing | `N=1.5` | `N=1.5` | — |
| Q8-e, the fixture | — | — | $N = 0.75$, both $b$ ($\omega_{\rm eff}^2 < 0$) |

Each criterion's own figures at its pick are in Q8's table and table C.1.

### 7.2 $T$'s place, provisionally until prompt 30

**On production's models:**

| point | model | x_T, median (range) | N | (a) f | (b) T | (b) dT/dz | (c) T | (c) dT/dz | S | S, largest over k | bar holds: T / dT/dz / both (of 50) | LG fires | k with ω_eff² < 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `max#2` | LambdaCDM | 15.5 (15.5 – 15.5) | 3.29 – 3.29 | 2.52e-04 | 4.50e-05 | 3.13e-05 | 5.86e-10 | 1.22e-09 | 4.50e-05 | 4.78e-05 | 50 / 50 / 50 | 0 | 0 |
| `max#2` | QCD | 15.6 (15.5 – 15.7) | 3.28 – 3.30 | 2.25e-04 | 3.35e-05 | 3.03e-05 | 9.78e-09 | 1.07e-08 | 3.75e-05 | 2.83e-04 | 39 / 39 / 39 | 0 | 0 |
| `min#1` | LambdaCDM | 5.76 (5.76 – 5.76) | 2.30 – 2.30 | 2.34e-06 | 7.35e-07 | 5.90e-07 | 1.18e-09 | 5.96e-09 | 7.35e-07 | 8.95e-07 | 50 / 50 / 50 | 0 | 0 |
| `min#1` | QCD | 5.79 (5.76 – 5.98) | 2.30 – 2.33 | 1.66e-05 | 4.51e-07 | 1.93e-06 | 1.16e-08 | 2.03e-08 | 6.61e-06 | 2.83e-04 | 41 / 37 / 37 | 0 | 0 |
| `N=1.5` | LambdaCDM | 2.59 (2.59 – 2.59) | 1.50 – 1.50 | 5.75e-08 | 9.48e-09 | 6.82e-08 | 1.70e-09 | 5.94e-08 | 6.92e-08 | 8.75e-08 | 50 / 50 / 50 | 50 | 0 |
| `N=1.5` | QCD | 2.59 (2.59 – 2.62) | 1.50 – 1.50 | 1.24e-05 | 1.23e-08 | 1.50e-06 | 1.17e-08 | 7.82e-08 | 6.61e-06 | 2.83e-04 | 41 / 33 / 33 | 50 | 0 |
| `N=0.75` | LambdaCDM | 1.22 (1.22 – 1.22) | 0.75 – 0.75 | 1.91e-08 | 7.42e-10 | 1.03e-08 | 5.68e-09 | 1.44e-06 | 1.44e-06 | 1.47e-06 | 50 / 11 / 11 | 50 | 50 |
| `N=0.75` | QCD | 1.22 (1.22 – 1.24) | 0.75 – 0.75 | 1.24e-05 | 6.91e-09 | 1.78e-08 | 1.23e-08 | 8.30e-07 | 6.61e-06 | 2.83e-04 | 41 / 16 / 16 | 50 | 50 |
| `N=0` | LambdaCDM | 0.577 (0.577 – 0.577) | -0.00 – 0.00 | 1.91e-08 | 4.32e-10 | 7.62e-09 | 5.40e-09 | 1.12e-05 | 1.12e-05 | 1.15e-05 | 50 / 0 / 0 | 50 | 50 |
| `N=0` | QCD | 0.578 (0.577 – 0.585) | -0.00 – -0.00 | 1.03e-05 | 5.74e-09 | 1.50e-08 | 1.42e-08 | 8.14e-06 | 1.08e-05 | 2.83e-04 | 41 / 2 / 2 | 50 | 50 |

**On the fixture:**

| point | b | fixture N | match | median \|D\| | largest \|D\| | at, bounding term | median \|D\|/S_N | bounding terms (rungs) |
|---|---|---|---|---|---|---|---|---|
| `max#2` | 0 | 3.5 | nearest measured here (x_T 15.5 against 19.1) | 7.97e-05 | 3.51e-03 | together 980, f | 2.23e-05 | f 11, Tnum 5 |
| `max#2` | 0.2 | 3.5 | nearest measured here (x_T 15.5 against 19.1) | 1.40e-05 | 7.77e-05 | q-smooth 100000, Tnum | 8.34e-06 | Tnum 10, f 6 |
| `min#1` | 0 | 2.25 | nearest (5.76 against 5.48) | 7.77e-07 | 6.82e-06 | together 980, f | 4.50e-07 | f 11, Tnum 5 |
| `min#1` | 0.2 | 2.25 | nearest (5.76 against 5.48) | 3.13e-07 | 3.78e-06 | q-smooth 100000, Tnum | 2.58e-07 | f 11, Tnum 5 |
| `N=1.5` | 0 | 1.5 | the same N | 1.71e-08 | 1.88e-07 | q-smooth 1e+07, Tnum | 1.03e-08 | Tnum 7, f 6, Tphase 3 |
| `N=1.5` | 0.2 | 1.5 | the same N | 4.16e-09 | 1.35e-06 | q-smooth 100000, Tphase | 3.49e-09 | f 10, Tphase 5, Tnum 1 |
| `N=0.75` | 0 | 0.75 | the same N | 1.98e-09 | 1.64e-06 | q-smooth 1e+07, Tphase | 1.16e-09 | Tphase 10, Tnum 3, Tamp 2, G 1 |
| `N=0.75` | 0.2 | 0.75 | the same N | 6.59e-10 | 1.52e-06 | q-smooth 1e+06, Tphase | 4.15e-10 | Tphase 14, G 1, Tamp 1 |
| `N=0` | 0 | – | not measured: the shallowest depth is 0.5 | – | – | – | – | – |
| `N=0` | 0.2 | – | not measured: the shallowest depth is 0.5 | – | – | – | – | – |

`max#2` was measured nearer its own $x_T$ by prompt 28, at $N = 3.25$ ([`T-STOP-DEPTH.md`](T-STOP-DEPTH.md) §3 (a)).

**What each would move in production:**

| point | the numerical run's stop | the exact phase's top | other changes |
|---|---|---|---|
| `max#2`, today | nothing | nothing (2) | nothing |
| `min#1`, D9 | `find_phase_extremum` must return a minimum; the search window's start moves up from $z_{e3}$ | nothing (2); 0.30–0.33 e-folds of margin | the row's grid top (`main.py:1599`) and the guard at `TkWKBIntegration.py:522` |
| `N=1.5` | a stop at a fixed depth, not an extremum; the exit time at depth 1.5 is not stored today | 1, for $T$ **and $G$** (§4.1); 0.5 e-folds of margin | as `min#1` |
| `N=0.75` | as `N=1.5`, at depth 0.75 | 0, for $T$ and $G$, which also needs depth 0 under the name the code reads; 0.75 e-folds | as `min#1`, and `compute()`'s refusal of $\omega_{\rm eff}^2 < 0$ |
| `N=0` | as `N=1.5`; the depth is stored, as `z_exit` | 0, as `N=0.75`; no margin | as `N=0.75` |

- **QCD $k$ with a declared point newly in the band:** none at `max#2`, 11 at `min#1`, 21 at `N=1.5`, 27 at `N=0.75` and 32 at `N=0`.
- **For $G$:** `max#2` and `min#1` move nothing. The other three move what §4.1 lists.

**The limits these options meet, and what kind each is:**

| limit | kind | from |
|---|---|---|
| `TOP_EFOLDS = 2` | a choice | prompt 17's margin (D9) |
| the search window $[z_{e3}, z_{e6}]$, and the guard at $z_{e3}$ | production settings | `TkNumericIntegration.py:149–150`, `TkWKBIntegration.py:522` |
| stops at maxima only | production's search as written | `find_phase_extremum` |
| exit times at depths 1–6 | a production setting | `WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS` |
| the turning point, $\omega_{\rm eff}^2 = 0$ | a property of $T$'s equation | §3 |
| `compute()`'s refusal where $\omega_{\rm eff}^2 < 0$ | a production check, on the Liouville–Green frequency | `TkWKBIntegration.py:757` |
| the bar, ten times the solver's own error | a choice | prompt 18 §5.3 |
| $L_{\rm phase}$, $L_{\rm amp}$ | levels from the producers' measured errors | prompt 25 |
| the grid's density | a production setting | the source grid |

---

## 8. The expectations of `terms.md`, each held or not

**Part B (§B.3)**
1. **Top 2 equals prompt 28 bit for bit, and top 0 equals top 2 at $N \ge 2$.** **Held:** 568 of 568 shared units at top 0, and
   the 32 cells of §2.5's control at tops 2 and 0.
2. **`Tphase` and `Tamp` stay below prompt 25's levels at every depth.** **NOT HELD.** Of 360 verdicts each, `Tphase` is above at 35 and
   undecided at 1; `Tamp` is above at 6 and undecided at 1. All are on `q-smooth`: `Tphase` at $N = 0.75$ to 1.25 ($b = 0$)
   and 0.5 to 1.25 ($b = 0.2$), undecided at 1.5 (table B.4). The prediction written beside it, that `Tphase` would reach its level near $N \approx 0.9$ ($b = 0$) and 1.2
   ($b = 0.2$), was close: it first passes at $N = 1.25$ at both. The prediction for `Tamp` was that it stays below at $b = 0$, which
   it does but for one undecided, and reaches its level only near $N \approx 0.3$ at $b = 0.2$, which it does not: it passes at 0.5 and 1.0.
3. **$A_i = B_i$ within the errors.** **Held,** 360 of 360; the worst ratio is 0.00924.
4. **`f` and `Tnum` fall as $x_T^4$.** **NOT HELD** (table B.6). Below $N = 2.25$, `f` is within a factor of 3 of it at 81 of 224 and
   `Tnum` at 101 of 224. On `q-smooth`, `f` does not fall until $N < 1.5$.
5. **$|D|$ is least near $N \approx 1.45$ ($b = 0$) and 1.55 ($b = 0.2$).** **NOT HELD:** the least median is at $N = 1.0$ at both.
6. **Every Filon call is honest.** **Held,** 16 of 16.

**Part A (§B.4)**
1. **Top 2 reproduces prompt 28.** **Held,** 100 of 100 cells.
2. **The phase solves at tops 1 and 0 everywhere.** **Held.**
3. **Nothing below $z_{e2}$ changes.** **Held,** bit for bit at every node.
4. **The $2\theta$ admixture grows towards the horizon.** **Held on LambdaCDM. Not established on QCD** (Q1).
5. **The crossing, on LambdaCDM near $N \approx 1.1$ in $T$ and 1.3 in $dT/dz$.** **Held to the step of 0.25** in $T$ (between 1.0 and 1.25 at
   50 of 50) and at 36 of 50 $k$ in $dT/dz$ (between 1.25 and 1.5); at the other 14 it is between 1.5 and 1.75. **On QCD**, no crossing deeper
   than today's stop was expected where (c) already exceeds (b) there: **NOT HELD.** There is one, at `N=3.5` or `min#4`, at
   1 $k$ in $T$ and 3 in $dT/dz$.

None of the four failures puts a measurement in doubt: additivity, completeness, the geometry control and the bit-for-bit
controls hold everywhere. Item 2 bears on the choice, because it is what the shallow end costs.

---

## 9. What this does not cover

- **$G$** (prompt 29): its place, its solve at a raised top on production's models, and its assembly.
- **A fractional domain top.** The settings take `int(TOP_EFOLDS)`, so a top between whole e-folds needs a production change.
- **The junction** at $z_{e5}$, and **the stop's root tolerance** (C1).
- **The consumer's $\omega$ error under a denser grid** (Q5), which is what limits the shallow end in $dT/dz$.
- **$D$ on production's models.** The fixture has a uniform grid, exact numerical samples, constant $w$ and $x_{\rm resp} \le 10^8$. It has
  no declared point, so nothing in Part B sees QCD's discontinuity.
- **`q-smooth` against an independent reference** (§6), and which part of `Tphase`, the phase or $\omega$, grows there.
- **Depths shallower than $N = 0.5$ on the fixture**, and an extremum shallower than `min#1`: there is none.

---

## 10. The runs

| run | id | state | exit | units | manifest written | ended | stderr | time in units (s) | git_head | dirty |
|---|---|---|---|---|---|---|---|---|---|---|
| `run-prod` | `handover-28a-place-prod-20261220T234518` | done | 0 | 100/100 | 2026-12-20T23:45:18Z | 2026-12-21T01:41:08+00:00 | 0 bytes | 13,209 | 28a39abce36d | [False] |
| `run-fixture` | `handover-28a-place-fixture-20261221T113157` | done | 0 | 2472/2472 | 2026-12-21T11:31:58Z | 2026-12-21T22:26:57+00:00 | 0 bytes | 71,287 | 28a39abce36d | [False] |
| `run-refs` | `handover-28a-refs-20261221T230621` | done | 0 | 64/64 | 2026-12-21T23:06:22Z | 2026-12-22T01:28:35+00:00 | 0 bytes | 8,433 | 28a39abce36d | [False] |

The first pass of §2.5's checks failed at five $(b, N)$ because the exact case E could not be built above the
fixture's turning point. The user's decision, as relayed: "Run all 18 with the E bypass and every check. That's (B')." All
18 then held. On $G$'s exit object, the user's words were "Yes, launch Part B as built and record the failing sector"; no solve
in either sector failed. Per-cell outputs stay on the Mac Studio (listed in
[`out/tables_runs.md`](t-hand-over-place/out/tables_runs.md)).
