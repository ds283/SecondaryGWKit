# Prompt 19 — issues proposed for the board

These are proposals only. The orchestrator writes the board's §3 and `docs/OPEN_ISSUES.md`.

Every number is from the readings in [`out/p5_readings_part{1,2,3,4}.txt`](out/), which read the run records in
[`out/`](out/), or from prompt 18's committed records where that is said. The readings are defined in
[`terms.md`](terms.md). "The reference setting" is (24, $10^{-11}$, $10^{-11}$).

## Closure proposed

### `[18-k-restarted-with-the-same-state-at-a-break-point-is-not-the-continued-solution]`

**Proposed closure (2026-12-14, prompt 19).** The same-state restart is no longer used. Every reading below restarts
$K$ continuously (prompt 18's variant "c": $\alpha$ continuous, $p$ moved by $-\Delta a_t$) and re-matches the
representation at the point (R1).
- **Part 1.** That is within 10× the numerical solution's own error in all 163 cells where a declared point lies in
  $K$'s band, and in all 1,304 (cell, setting) checks. The worst ratio is 1.3.
- **Part 3, option (d) whole.** It is within the bar at all 50 $k$, both models, both sectors, $n$ = 4, 5, 6, at
  both settings. Prompt 18 had QCD within it at 37 ($T$) and 36 ($G$) of 50 at $n = 5$
  ([`../hybrid-phase/out/p3_readings.txt`](../hybrid-phase/out/p3_readings.txt), Reading 6).

## Narrowings proposed

### `[18-the-representations-amplitude-jumps-with-h-at-qcds-break-points]`

**Proposed narrowing (2026-12-14, prompt 19): a re-match at the point removes it.**
- **The re-match** uses production's own matching formula: $T$ and $T'$ from the piece above, a new $(B, \delta)$
  below.
- **What it changes.** At the 77 re-matches at $z = 8.64\times10^{11}$ (R1, reference setting), $B$ moves by exactly
  $\sqrt{H_{\rm below}/H_{\rm above}}$: $B'/B_{\rm equiv} - 1 - \tfrac12\Delta H/H = -2.37\times10^{-9}$ in every one,
  which is the square root's second-order term. $\delta$ does not move ($\le 6.7\times10^{-14}$ rad).
- **The error at the same 163 cells:**
  - prompt 18's variant "c" had its worst error over the envelope between $2.24\times10^{-8}$ and
    $6.895\times10^{-5}$;
  - R1 has it between $2.24\times10^{-8}$ and $2.78\times10^{-7}$.

**What remains:** production's present representation carries no such re-match. It still carries the factor
wherever it is matched on one side of a discontinuity and used on the other.

### `[18-the-exact-phase-is-not-non-oscillatory-across-a-qcd-break-point]`

**Proposed narrowing (2026-12-14, prompt 19).** What is now measured:
- **The ripple is the predicted one.** R1's ripple, against R2's non-oscillatory $\alpha$, equals
  $\sqrt{\Delta y^2 + (\Delta p/2\alpha)^2}$ at the point in every cell where both were read. That is
  $1.38$–$5.82\times10^{-4}$ above $8.64\times10^{11}$, and up to $7.5\times10^{-7}$ above $1.19\times10^{10}$.
- **It costs Levin no accuracy.** Over the window from the point to the stop, Levin, called as production calls it,
  is within its tolerance in all 163 R1 integrals, with worst error $2.3\times10^{-9}$ of the integral. Its work is a
  different matter (`[19-levins-work-…]` below).
- **Where $K_c$ spans the kink inside the check window, the re-match closes the gap.** Prompt 18 measured
  $1.0\times10^{-7}$ and $5.4\times10^{-8}$ at the tight level ($T$, $n = 5$, $k = 7.0$ and $8.24\times10^6$),
  against own errors of $4.8$ and $6.6\times10^{-10}$. With the re-match it is $5.16\times10^{-10}$ and
  $5.97\times10^{-10}$, at ratios of 1.08 and 0.90. All 16 such cells are at ratio $\le 1.33$ at the tight level.
- **Re-selecting the non-oscillatory solution above the point (R2) is mostly not available.** That is
  `[19-kc-cannot-solve-the-segment-above-a-qcd-break-point-at-most-k]` below.

**What remains** is in three new issues: `[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`,
`[19-the-phase-differs-across-junction-depths-where-a-break-point-changes-side]` and `[19-levins-work-…]`.

### `[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]`

**Proposed narrowing (2026-12-14, prompt 19).**
- **Below the junction**, $K_c$ accepted every interval in all 600 Part 3 cells, at both settings: 0 not solved.
- **Above a point in $K$'s band**, on $[u_b + 10^{-12}, t(z_{e2})]$, it does not, at most $k$. That is
  `[19-kc-cannot-solve-…]` below. The board may prefer to move that finding here rather than open a new issue.

### `[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]` and `[16-the-gk-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]`

**Proposed narrowing (2026-12-14, prompt 19).** On QCD, too, option (d) now reproduces the numerical solution to
within its own error at every $k$: 50 of 50 for each sector, $n$ and setting, worst ratio 1.3 ($T$) and 1.03 ($G$).
That holds with the continuous restart and the re-match at every declared point.

Production's present representation is unchanged: it is in error by up to $4.96\times10^{-3}$ ($T$) and
$1.69\times10^{-3}$ ($G$) on QCD, as prompt 18 measured. The repair from production's to option (d)'s, per prompt
17's classes:
- **$T$:** material in 648 of 648 QCD readings, largest $|R_{\rm eff}.{\rm delta} - \rho.{\rm delta}|$
  $9.88\times10^{-3}$;
- **$G$:** material in 645 of 648, largest $1.39\times10^{-3}$;
- **LambdaCDM:** as prompt 18 had it ($T$ material in 300 of 300, largest $1.34\times10^{-4}$; $G$ negligible or
  below `TLG`'s scale).

## New issues proposed

### `[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`

**What.** Under option (d) with R1, $\alpha$ and the amplitude carry the $2\theta$ ripple above
$z = 8.64\times10^{11}$. A consumer that splines the phase, the amplitude and $d\ln M/dz$ through source-grid
samples (production's `PrimitivePhase` construction, Part 4) cannot follow a ripple at $2\theta$ when the phase per
grid interval is 0.2–1.4 rad.

**Measured** (Part 4, QCD; "by location" lines of `p5_readings_part4.txt`):

| | intervals above the discontinuity | worst | intervals over $10^{-6}$ | worst below every discontinuity |
|---|---|---|---|---|
| $T$ | 994 | $1.46\times10^{-4}$ ($k = 3\times10^8$, interval phase 1.38 rad) | 293 | $1.48\times10^{-7}$ |
| $dT/dz$ | 994 | $2.40\times10^{-4}$ ($k = 3\times10^8$) | 571 | $9.97\times10^{-8}$ |
| $G$ | 189 | $1.41\times10^{-4}$ ($k = 3\times10^8$) | 115 | $1.09\times10^{-7}$ |

- **The representation itself is not in error there.** Read directly at the same off-node points it is within
  $1.55\times10^{-8}$ ($T$) and $1.91\times10^{-9}$ ($G$).
- **The control is clean.** On LambdaCDM, over the same range of $z$, the consumer's worst is $1.16\times10^{-7}$.
- **The consumer's error grows with $k$**, from $1.07\times10^{-6}$ at $k = 6.89\times10^7$ to $1.46\times10^{-4}$ at
  $3\times10^8$ ($T$). It is above today's hand-over baseline at 3 of 50 $k$ for $T$ and 7 of 50 for $dT/dz$. It is
  below it at all 6 $G$ $k$.

**Impact.** It is what option (d) with R1 hands production's consumers above QCD's discontinuity. It is still
$10^2$–$10^3$ times below a hand-over at $e^5$ (worst $1.62\times10^{-1}$ for $T$). **Next step:** the user's. A
re-selected non-oscillatory phase above the point would remove the ripple, but see `[19-kc-cannot-solve-…]`. So would
a denser consumer sampling there.

### `[19-kc-cannot-solve-the-segment-above-a-qcd-break-point-at-most-k]`

**What.** R2 re-selects the non-oscillatory phase above the lowest point in $K$'s band. It solves $K_c$ (prompt 17's
partition) on $[u_b + 10^{-12}, t(z_{e2})]$.

**Measured** (Part 1, 163 cells):
- **Available in 12.** "Available" means every interval accepted and the stricter test held, at all four $K_c$
  settings. That is none for $T$, and 3, 3 and 6 for $G$ at $n$ = 4, 5, 6.
- **Every interval accepted** at (24, $10^{-10}$), (24, $10^{-11}$), (32, $10^{-10}$) and (32, $10^{-11}$) in 129, 90,
  124 and 96 cells. The stricter test then held in 59, 56, 12 and 12.
- **The segment's span** in the unavailable cells is 22.8–555.6 rad ($T$) and 35.2–494.8 rad ($G$).
- **With its top at $z_{e1}$**, it is available in none of the 151.
- **Where read, R2 is within the bar except at $T$, $k = 2.5478\times10^8$** (each $n$): 423 times the own error,
  with every interval accepted at (24, $10^{-11}$) but condition numbers up to $1.78\times10^9$.
- **At R2's re-match** ($K$ carried from below, $K_c$ above), $\alpha$ jumps by up to $5.5\times10^{-4}$ at the
  discontinuity. That is two different solutions meeting: $K$ continued from the non-oscillatory solution below, and
  the non-oscillatory solution above.

**Impact.** The re-selection that would remove the ripple is not available at most $k$ with this partition.
**Next step:** the user's. It may belong under `[17-kc-…]` instead.

### `[19-the-phase-differs-across-junction-depths-where-a-break-point-changes-side]`

**What.** Under option (d) with R1, $R$ from the stop down (Part 3 reading 2) depends on the junction depth $n$ when a
declared point lies in $K$'s band at some $n$ and below the junction at others. Above the point, $K$'s $\alpha$ then
carries the ripple at one depth and $K_c$'s re-selected $\alpha$ is used at the other. Both are exact phases, and
reading 1 holds at every $n$.

**Measured** (reference setting; "reading 2 split" lines of `p5_readings_part3.txt`):

| | $k$ | $\alpha$ at the stop | $R$ to $z = 0.1$ | $R_{\rm eff}$ | $R_{\rm eff}$ + the stop's $\delta$ | the stop's $B$ |
|---|---|---|---|---|---|---|
| QCD $T$, same points in the band at every $n$ | 43 | $2.9\times10^{-10}$ | $1.29\times10^{-10}$ | $1.29\times10^{-10}$ | $1.19\times10^{-10}$ | $1.28\times10^{-10}$ |
| QCD $T$, a point in the band at some $n$ only | 7 | $5.0\times10^{-4}$ | $2.16\times10^{-4}$ ($k = 3\times10^8$) | $1.97\times10^{-4}$ | $4.8\times10^{-8}$ | $2.76\times10^{-4}$ |
| QCD $G$, same | 39 | $3.8\times10^{-10}$ | $1.41\times10^{-10}$ | $1.41\times10^{-10}$ | $2.97\times10^{-10}$ | $1.58\times10^{-10}$ |
| QCD $G$, at some $n$ only | 11 | $1.29\times10^{-4}$ | $6.89\times10^{-5}$ ($k = 2.55\times10^8$) | $7.67\times10^{-5}$ | $1.03\times10^{-4}$ | $6.68\times10^{-5}$ |

- **For $T$ the stop's matched constants absorb the difference:** the whole phase,
  $R_{\rm eff} + \delta_{\rm stop}$, agrees across $n$ to $4.8\times10^{-8}$.
- **For $G$ the same sum does not close** ($1.03\times10^{-4}$), although reading 1 holds at every $n$ (ratio
  $\le 1.03$ down to $z_{e6}$). The sum was formed after the runs (log, Deviation 12). Whether $G$'s convention needs
  another term was not established.
- Prompt 18 measured $2.08\times10^{-4}$ ($T$) and $1.40\times10^{-5}$ ($G$) in $R$.

**Impact.** The phase handed on below the stop is not unique at those $k$. Whether the hand-over's phase must be
depth-independent as a function, or only the representation, is the user's. **Next step:** the user's.

### `[19-levins-work-on-a-window-above-a-qcd-break-point-is-up-to-79-times-a-window-below]`

**What.** Levin, called as production calls it for a `QuadSourceIntegral`, integrates the representation over the
window from the lowest point in $K$'s band to the stop. Its error stays within tolerance. Its work does not stay
within a factor 2 of a window of the same length just below the point.

**Measured** (Part 2, reference setting):
- **Within a factor 2** in subintervals and $f$ evaluations: 102 of 163 cells. That is 42 of 77 above
  $8.64\times10^{11}$ and 60 of 86 above $1.19\times10^{10}$.
- **R1 against the baseline**, $f$ evaluations: 0.23–78.9.
- **Above the discontinuity** in the 17 cells where R2 was read: medians 5.40 (R1) and 1.65 (R2).
- **Above the kink** (73 cells): both medians are 1.00.
- **R2 itself**, which has no ripple, reaches 31.7 times the baseline. So not all of the excess is the ripple.

**Impact.** It is a cost, not an accuracy loss. **Next step:** the user's.

### `[19-a-hand-over-at-e5-hands-the-consumers-errors-of-order-one]`

**What.** Prompt 17's hand-over at $e^5$ with rules (b)+(c) moves the numerical solution's stop down to the junction.
In the band between that stop and today's, production's consumers then read the numerical solution through their
splines. Those are `TkSourceFunctions._build_numeric`'s $T$ and $dT/dz$, and `GkSourcePolicyData`'s $G$, at a phase
per source-grid interval of up to 2.1 rad ($T$) and 3.5 rad ($G$).

**Measured** (Part 4; worst over the band, off the nodes, over the envelope):

| | $T$ | $dT/dz$ | $G$ |
|---|---|---|---|
| LambdaCDM | $1.71\times10^{-1}$ | $1.43\times10^{-1}$ | $1.83$ |
| QCD | $1.62\times10^{-1}$ | $1.36\times10^{-1}$ | $1.82$ |
| today's hand-over (LambdaCDM, QCD) | $4.6$, $6.7\times10^{-5}$ | $4.5$, $4.5\times10^{-5}$ | $5.6\times10^{-2}$, $5.2\times10^{-2}$ |

The node values themselves are good: their own error against the tight level is at most $1.6\times10^{-8}$ ($T$) and
$1.1\times10^{-7}$ ($G$).

**Impact.** Under that design, the consumers' splines, not the solution, set the error in the band. **Next step:**
the user's. Today's $G$ baseline ($5.6\times10^{-2}$) is itself large, and is recorded here because it was measured
beside it.
