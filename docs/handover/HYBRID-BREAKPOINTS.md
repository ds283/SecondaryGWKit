# The hybrid at QCD's break points: carry, re-match, or re-select

**Prompt:** [`prompts/handover/19-the-hybrid-at-the-break-points.md`](../../prompts/handover/19-the-hybrid-at-the-break-points.md)
(handover prompt 19). **Log:**
[`prompts/handover/logs/19-the-hybrid-at-the-break-points.md`](../../prompts/handover/logs/19-the-hybrid-at-the-break-points.md).
**Records:** [`hybrid-breakpoints/`](hybrid-breakpoints/): the scripts, `out/`, [`terms.md`](hybrid-breakpoints/terms.md)
(the readings, fixed before any run) and [`issues.md`](hybrid-breakpoints/issues.md). Every number below is from a file
in `out/`, or from prompt 18's committed records under [`hybrid-phase/out/`](hybrid-phase/out/), and says which.

## 1. The answers

**Q1. Across a declared break point in $K$'s band, which treatment reproduces production's numerical $T$ and $G$?**
R1 and R3 do; R2 does not. The bar is 10 times the numerical solution's own error, read at the reference setting
(24, $10^{-11}$, $10^{-11}$).

| treatment | $T$ (82 cells) | $G$ (81 cells) | where it fails |
|---|---|---|---|
| R1 | 82 of 82, worst ratio 1.3 | 81 of 81, worst ratio 1.03 | nowhere |
| R2 | 33 of 82 | 54 of 81 | its upper $K_c$ cannot be read in 46 $T$ and 27 $G$ cells; where it can, it fails at $k = 2.5478\times10^8$ ($T$, each $n$), at 423 times the own error |
| R3 | 80 of 82, worst 1.3 | 80 of 81, worst 1.01 | undefined in 3 cells ($k = 9.70\times10^6$ and $1.14\times10^7$, $n = 6$), where the point lies below $z_{e6}$ |

R1 also holds in all 1,304 (cell, setting) checks across the eight settings (§5.1).

**Q2. Is what prompt 18 left with $\alpha$ continuous ($6.9\times10^{-5}$) the amplitude's jump, and does the
re-match remove it?** Yes on both counts.
- **The re-match moves $B$ by exactly the amplitude's $\sqrt H$ jump.** At all 77 re-matches at the discontinuity,
  $B'/B_{\rm equiv} - 1 - \tfrac12\Delta H/H = -2.37\times10^{-9}$, which is the square root's second-order term,
  with $\tfrac12\Delta H/H = 6.885\times10^{-5}$. $\delta$ moves by at most $6.7\times10^{-14}$ rad.
- **The error at the same 163 cells:**
  - before (prompt 18's variant "c"): worst over the envelope $2.24\times10^{-8}$ to $6.895\times10^{-5}$;
  - after (R1): $2.24\times10^{-8}$ to $2.78\times10^{-7}$.
- Detail in §5.2.

**Q3. Is R2 available, that is, can $K_c$ solve the segment above the break point?** No, in 151 of 163 cells. It is
available in 12: none of the 82 $T$ cells, and 12 of the 81 $G$ cells.
- **The segment's span** in the unavailable cells: 22.8–555.6 rad ($T$) and 35.2–494.8 rad ($G$).
- **With the segment's top at $z_{e1}$**, it is available in none of the 151.
- Detail in §5.3.

**Q4. Does R1's $2\theta$ ripple cost Levin accuracy or work?** Not accuracy; work, in some cells.
- **Accuracy.** Levin, called as production calls it, is within its tolerance in all 163 integrals. The worst
  relative errors are:
  - R1: $2.3\times10^{-9}$;
  - R2: $2.2\times10^{-8}$ (90 integrals);
  - no break point (the baseline): $5.3\times10^{-10}$.
- **Work.** It is within a factor 2 of the baseline (subintervals and $f$ evaluations) in 102 of 163 cells. R1
  against the baseline in $f$ evaluations is 0.23–78.9.
  - Above the discontinuity: median 1.72 over 77 cells. In the 17 cells where R2 was read, the medians are R1 5.40
    and R2 1.65.
  - Above the kink: both medians 1.00.
- Detail in §6.

**Q5. With re-matching at every declared point, does option (d) reproduce the numerical $T$ and $G$ at every $k$ on
both backgrounds, and does the across-depth difference go?** It reproduces them, at 50 of 50 $k$ in every
(model, sector, $n$, setting): worst ratio 1.3 ($T$) and 1.03 ($G$). Prompt 18 had QCD at 37 and 36 of 50. The
across-depth difference does not go.
- **On QCD, $R$ still differs across $n$** by $2.16\times10^{-4}$ rad ($T$) and $6.89\times10^{-5}$ ($G$). Prompt 18
  had $2.08\times10^{-4}$ and $1.40\times10^{-5}$.
- **It is confined to the 7 $T$ and 11 $G$ $k$ whose point lies in $K$'s band at some $n$ only.** At the other 43
  and 39 $k$ it is $1.3$ and $1.4\times10^{-10}$ rad.
- For $T$ the stop's matched $\delta$ absorbs it, to $4.8\times10^{-8}$ rad.
- Detail in §7.1–7.2.

**Q6. In the band from $z_{e5}$ up to today's stop, what error does each design hand to production's consumers?**
Option (d)'s is the smaller at every $k$ read: $T$ and $dT/dz$ at 50 of 50, $G$ at 6 of 6, on both models.
Worst over the band, off the nodes, over the envelope:

| | option (d), consumer splines | hand-over at $e^5$, consumer splines | today's hand-over |
|---|---|---|---|
| LambdaCDM $T$ / $dT/dz$ / $G$ | $1.2\times10^{-7}$ / $6.0\times10^{-8}$ / $1.1\times10^{-7}$ | $1.71\times10^{-1}$ / $1.43\times10^{-1}$ / $1.83$ | $4.6\times10^{-5}$ / $4.5\times10^{-5}$ / $5.6\times10^{-2}$ |
| QCD $T$ / $dT/dz$ / $G$ | $1.46\times10^{-4}$ / $2.40\times10^{-4}$ / $1.41\times10^{-4}$ | $1.62\times10^{-1}$ / $1.36\times10^{-1}$ / $1.82$ | $6.7\times10^{-5}$ / $4.5\times10^{-5}$ / $5.2\times10^{-2}$ |

- **The $e^5$ hand-over's phase per grid interval** is 0.54–2.12 rad at its stop ($T$) and 1.23–3.46 rad at the
  band's bottom ($G$). Today's is at most 0.36 ($T$).
- **On QCD, option (d)'s error lies entirely above the discontinuity.** It is R1's ripple, which the consumers'
  cubic splines cannot follow at 0.2–1.4 rad per interval. Below the discontinuity it is at most $1.5\times10^{-7}$;
  read directly, without the splines, the representation is within $1.6\times10^{-8}$.
- Detail in §8.1.

**Q7. What does each design cost?**
- **Option (d).** $K_c$ + $K$, against production's `cached_phase_residual`, medians at $n = 5$:
  - $Q$ evaluations 0.67 ($T$) and 0.097 ($G$) on LambdaCDM, 0.92 and 0.74 on QCD;
  - wall 1.54, 0.154, 1.63 and 1.08.
  - R1's $K$ costs 0.97–1.29 ($T$) and 0.80–1.46 ($G$) times prompt 18's $K$ in $Q$ evaluations.
  - Nothing changes on the numerical side.
- **Hand-over at $e^5$:**
  - 76–116 (LambdaCDM) and 77–186 (QCD) extra numerical $T$ samples per $k$;
  - for $G$, 43–67 and 45–100 extra numerical solves per $k$ below $z_{e4}$, which today are pure WKB.
- **R3, at its 80 $T$ and 80 $G$ cells:**
  - 27–203 and 22–213 extra samples;
  - phase per interval at the moved stop up to 1.60 and 4.12 rad.
- Detail in §5.5, §7.3 and §8.2.

**Q8. What is still unresolved under each design?**
- **Option (d) with R1:**
  - `[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]` ($2.4\times10^{-4}$ handed on);
  - `[19-the-phase-differs-across-junction-depths-where-a-break-point-changes-side]` ($2.16\times10^{-4}$ rad);
  - `[19-levins-work-on-a-window-above-a-qcd-break-point-is-up-to-79-times-a-window-below]`;
  - `[19-kc-cannot-solve-the-segment-above-a-qcd-break-point-at-most-k]`, which is why R2, the ripple-free
    alternative, is not available;
  - `[18-the-exact-phase-is-not-non-oscillatory-across-a-qcd-break-point]`, narrowed to those.
- **The hand-over at $e^5$:**
  - `[19-a-hand-over-at-e5-hands-the-consumers-errors-of-order-one]` (up to 1.83 for $G$);
  - below its stop, production's present representation, with `[14-…]`/`[16-the-gk-lg-frequency-…]` (not measured
    from the $e^5$ stop here) and `[18-the-representations-amplitude-jumps-with-h-at-qcds-break-points]`, at any
    discontinuity it is used across.
- **Both:** `[17-kc-with-no-boundary-condition-…]` and the `[14-…]`/`[16-…]` repair in production are open;
  `issues.md` proposes narrowings.

### The two designs side by side

| | option (d), R1 in $K$'s band, re-match at every point | hand-over at $e^5$ with (b)+(c) |
|---|---|---|
| **error handed to consumers in the band** (Q6), worst over the envelope | LambdaCDM: $T$ $1.2\times10^{-7}$, $dT/dz$ $6.0\times10^{-8}$, $G$ $1.1\times10^{-7}$. QCD: $1.46\times10^{-4}$, $2.40\times10^{-4}$, $1.41\times10^{-4}$, all above the discontinuity | LambdaCDM: $T$ $1.71\times10^{-1}$, $dT/dz$ $1.43\times10^{-1}$, $G$ $1.83$. QCD: $1.62\times10^{-1}$, $1.36\times10^{-1}$, $1.82$ |
| **agreement with the numerical solution** (Q1, Q5) | within 10× its own error at 50 of 50 $k$, every model, sector, $n$ and setting; worst ratio 1.3 | above its stop it is the numerical solution (node values' own error $\le 1.6\times10^{-8}$ $T$, $1.1\times10^{-7}$ $G$). Below, production's representation, not measured from the $e^5$ stop here; from today's stop prompt 18 measured up to $4.96\times10^{-3}$ ($T$) and $1.69\times10^{-3}$ ($G$) on QCD: `[14-…]`, `[16-…]` |
| **behaviour at a declared point** | re-matched: $B$ moves by $\sqrt{H_-/H_+}$ to $2.4\times10^{-9}$. Above the discontinuity $\alpha$ ripples at $1.4$–$5.8\times10^{-4}$: `[19-the-ripple-…]` | the numerical solution crosses it with production's standoff. In the interval holding the discontinuity, the consumer's error is at most $6.21\times10^{-4}$ ($T$) and $3.81\times10^{-5}$ ($G$) (`out/p4_consumers_shard*of5.json`, the band intervals that hold it). Production's representation below its stop carries $\tfrac12\Delta H/H$ at any discontinuity: `[18-the-representations-amplitude-jumps-…]` |
| **every $k$ solved** | yes: 600 of 600 cells, both settings, no $K_c$ or $K$ failure | yes: 100 of 100 $T$ runs, 12 of 12 $G$ response sets, no failure |
| **numerical-side cost** (Q7) | none: today's runs unchanged | +76–186 $T$ samples per $k$; +43–100 $G$ solves per $k$ below $z_{e4}$ |
| **phase-side cost** (Q7) | $K_c$ + $K$ against `cached_phase_residual`, $n = 5$ medians: $Q$ 0.67 / 0.097 (LambdaCDM $T$ / $G$), 0.92 / 0.74 (QCD); wall 1.54 / 0.154 / 1.63 / 1.08 | production's `cached_phase_residual`, unchanged (ratio 1) |
| **what is unresolved** (Q8) | `[19-the-ripple-…]`, `[19-the-phase-differs-across-junction-depths-…]`, `[19-levins-work-…]`, `[19-kc-cannot-solve-…]` | `[19-a-hand-over-at-e5-hands-the-consumers-errors-of-order-one]`, `[14-…]`/`[16-…]` below its stop, `[18-the-representations-amplitude-jumps-…]` |

The choice between the two designs is the user's; nothing in this document recommends one.

## 2. The question

**Option (d)** is prompt 18's hybrid: a phase computed by $K_c$ (prompt 17's Chebyshev collocation, with no boundary
condition) below a junction at $z_{e5}$, and carried up to the numerical solution's stop by $K$ (prompt 16's Kummer
initial-value problem). Production's representation, $T = B\sqrt{H_s/H}\,\omega^{-1/2}[e^{F}]\sin(\theta + \delta)$, is
matched to the numerical $T$ (or $G$) at the stop and used below it. Prompt 18 found it reproduces the numerical solution
to within the solution's own error everywhere on LambdaCDM. On QCD it does so except where a declared break point lies
in $K$'s band, between the stop and the junction. There:
- restarting $K$ with the same state made $\alpha$ jump (`[18-k-restarted-…]`);
- carrying $\alpha$ continuously (its variant "c") still left an error of $6.88$–$6.89\times10^{-5}$ of the envelope,
  which is $\tfrac12\Delta H/H$ at the point (`[18-the-representations-amplitude-jumps-…]`);
- above the point the continued $\alpha$ carries a $2\theta$ ripple (`[18-the-exact-phase-is-not-non-oscillatory-…]`).

This prompt measures three treatments of a point $u_b$ in $K$'s band:
- **R1, carry and re-match.** $K$ carries $\alpha$ continuously across $u_b$, as variant "c" did. The representation is
  re-matched at $u_b$ by production's own matching formula: $T$ and $T'$ from the piece above, a new $(B, \delta)$
  below.
- **R2, re-select.** Above $u_b$, $\alpha$ is taken from a new $K_c$ solved on $[u_b + 10^{-12}, t(z_{e2})]$, which
  is non-oscillatory on that side. The representation is re-matched at $u_b$. It needs $K_c$ to solve that segment.
- **R3, hand over below it.** The numerical solution's stop is moved below $u_b$, so the point is never in $K$'s band.
  It costs the numerical side samples and phase per grid interval.

Then it asks whether option (d), with the treatment Part 1 supports, reproduces the numerical solution at every $k$
(Part 3). It also asks what option (d) and a hand-over at $e^5$ with rules (b)+(c) each hand production's consumers
in the band between them (Part 4).

## 3. How break points reach the solvers, and C3

**Declared, passed, never literal.** The only reader of the break points is the harness:
- `p1_treatments.declared` calls `ComputeTargets.BackgroundModel._cosmology_break_points(cosmology, z_lo, z_hi, kind=…)`
  for kind `all` and kind `discontinuity`. It asserts that kind `all` is the list prompt 18's `k_setup` read.
- `p2_levin.py`, `p3_option_d.py` and `p4_consumers.py` call the same function.
- Every solver function takes the points as a list in $t$: `bp_rep.Rep`, `bp_rep.segments`, `bp_rep.solve_upper`,
  and the copies' `run_K`, `k_segments` and `own_segments`.
- No new script imports a cosmology or an equation of state for its points. A grep of every new script for the
  points' values and the equation of state's branch temperatures, in any spelling, finds nothing (log, Verification).

**QCD's declared points.** Kind `all` gives three:
- $z = 8.6448\times10^{11}$, a discontinuity: $H$ jumps there by $+1.377\times10^{-4}$, as prompt 18 measured;
- $z = 1.1872\times10^{10}$, a kink only: `wPerturbations`' derivative;
- $z = 4.2534\times10^{7}$, a discontinuity ($H$ jumps by $+1.970\times10^{-3}$), which lies below $z_{e6}$ at every
  $k$ here and enters no reading.

Across $1.1872\times10^{10}$, $H$ moves by $4.0\times10^{-12}$ between $u \pm 10^{-12}$, which is its slope.

**Where they fall** ([`out/p5_readings_part1.txt`](hybrid-breakpoints/out/p5_readings_part1.txt), census):

| sector | $n$ | $k$ with a point in $K$'s band | of which at $8.64\times10^{11}$ ($k$ range) | of which at $1.19\times10^{10}$ ($k$ range) | $k$ with a point in $K_c$'s part of the check window |
|---|---|---|---|---|---|
| $T$ | 4 | 24 of 50 | 12 ($4.22\times10^7$–$2.55\times10^8$) | 12 ($7.10\times10^5$–$4.29\times10^6$) | 5 (4 at the kink) |
| $T$ | 5 | 27 | 13 ($4.22\times10^7$–$3\times10^8$) | 14 ($7.10\times10^5$–$5.94\times10^6$) | 2 (both at the kink) |
| $T$ | 6 | 31 | 13 | 18 ($7.10\times10^5$–$1.14\times10^7$) | 0 |
| $G$ | 4 | 21 | 11 ($3.59\times10^7$–$1.84\times10^8$) | 10 ($6.03\times10^5$–$2.63\times10^6$) | 10 (7 at the kink) |
| $G$ | 5 | 28 | 14 ($3.59\times10^7$–$3\times10^8$) | 14 ($6.03\times10^5$–$5.05\times10^6$) | 3 (all at the kink) |
| $G$ | 6 | 32 | 14 | 18 ($6.03\times10^5$–$9.70\times10^6$) | 0 |

Each affected cell has exactly one point in $K$'s band: 163 cells in all.

The band includes a point the junction rule moved the junction below. In 3 cells, $T$ and $G$ at
$k = 9.70\times10^6$, $n = 6$, and $T$ at $k = 1.14\times10^7$, $n = 6$, that point lies below $z_{e6}$, outside the
check window.

**C3, a null break point** ([`out/c00_controls.txt`](hybrid-breakpoints/out/c00_controls.txt)). Prompt 16's stand-in
$T$, $w = 2/9$, has an exact solution and no break point. One synthetic point was declared halfway in $t$ between
$x(e^3)$ and $x(e^5)$, and every reading was taken with and without it, at all eight settings:
- **Every reading agrees to well inside the band** $B \ge 10^{-10}$, 24 of 24 (configuration, setting, treatment).
  With the point, the representation differs from the one without it by at most $1.47\times10^{-12}$ of its
  envelope.
- **R1** (one $\alpha$ carried across): the re-matched $B'/B_{\rm equiv} - 1$, less the standoff's own
  $\tfrac12\Delta H/H$ ($-1.8\times10^{-12}$ between $u \pm 10^{-12}$), is at most $1.33\times10^{-14}$. The re-matched
  $\delta$ moves by at most $3.20\times10^{-14}$ rad, and $\alpha$'s jump is $2.2\times10^{-16}$: rounding.
- **R2**, and the re-match below a junction: these join two separate $K_c$ solves. $B$ and $\delta$ then agree to
  $5.4\times10^{-13}$ and $7.0\times10^{-13}$ rad. That is the two solves' own difference in $\alpha$ at the point,
  $1.6$–$1.8\times10^{-12}$, carried through the match.
- R2's upper $K_c$ (53.4 rad) accepted every interval at all eight settings. It held the stricter test at the four
  degree-24 settings only.

## 4. The copies and the controls

- **The copies.** Prompt 18's whole `scripts/` (with its `from_16/` and `from_17/`) is in
  [`hybrid-breakpoints/scripts/from_18/`](hybrid-breakpoints/scripts/from_18/). All 14 files are byte-identical to
  their sources, at the start and at the end; their SHA-256s are in the log, and match prompt 18's log.
- **They are imported through `bp_common.py`.** It re-points five path constants that the copies compute from their
  own location, which is one level deeper here than where they were written. No copy was edited.
- **C1:** QCD $T$, $k = 3.640\times10^6$, $n = 5$, through the copy of `p2_hybrid.py`. 37 of 37 lines are identical
  to prompt 18's `p2_hybrid_shard0of8.txt`.
- **C2:** QCD $T$, $k = 2.1637\times10^8$, $n = 5$, the same way. 37 of 37 lines are identical to
  `p2_hybrid_shard1of8.txt`, including the variant "c" lines (check worst $6.88\times10^{-5}$, own error
  $2.86\times10^{-8}$).
- **C3:** §3.
- **The fourth control, LambdaCDM in Part 3:** §7.

## 5. Part 1: the three treatments in $K$'s band

All 163 affected cells (QCD; both sectors; $n$ = 4, 5, 6), at all eight settings
([`out/p1_treatments_shard{0..6}of7.txt`](hybrid-breakpoints/out/), readings in
[`out/p5_readings_part1.txt`](hybrid-breakpoints/out/p5_readings_part1.txt)).

### 5.1 The numerical check (reading 1)

The representation, re-matched at every declared point, is read against production's numerical $T$ and $G$ at every
source-grid sample from the stop to $z_{e6}$. The bar is 10 times the numerical solution's own error; production
level, reference setting (24, $10^{-11}$, $10^{-11}$):

| treatment | $T$, $n$ = 4 / 5 / 6 | worst ratio ($T$) | $G$, $n$ = 4 / 5 / 6 | worst ratio ($G$) | all eight settings |
|---|---|---|---|---|---|
| R1 | 24/24, 27/27, 31/31 | 1.3 ($k = 7.10\times10^5$) | 21/21, 28/28, 32/32 | 1.03 | 1,304 of 1,304 |
| R2 | 8/24, 11/27, 14/31 (15, 15, 16 not read) | 423 ($k = 2.5478\times10^8$) | 12/21, 19/28, 23/32 (9 not read each) | 1.03 | 830 of 878 read |
| R3 | 24/24, 27/27, 29/31 (2 undefined) | 1.3 | 21/21, 28/28, 31/32 (1 undefined) | 1.01 | 1,280 of 1,280 |

- **"Not read"** for R2 means its upper $K_c$ had a failed interval at that setting.
- **"Undefined"** for R3 means the point lies below $z_{e6}$, the stop window's end (§3).
- **At the tight level**, R1's worst ratio is 6.97 ($T$, $k = 4.22\times10^7$) and 1.52 ($G$); R3's is 3.02 and 1.22.
- **The one R2 failure** is $T$ at $k = 2.5478\times10^8$ (each $n$). There its upper $K_c$ accepted every interval
  at (24, $10^{-11}$), but with condition numbers up to $1.78\times10^9$. The stricter test fails it.

### 5.2 The re-matched constants (reading 2), and what prompt 18 left

At the reference setting:

| treatment, kind of point | re-matches | $B'/B_{\rm equiv} - 1 - \tfrac12\Delta H/H$ | $\lvert\tfrac12\Delta H/H\rvert$ | $\lvert\delta' - \phi_{\rm above}\rvert$ (rad) | $\lvert\Delta\alpha/\alpha\rvert$ | $\lvert\Delta(p/2\alpha)\rvert$ |
|---|---|---|---|---|---|---|
| R1, discontinuity | 77 | $-2.37\times10^{-9}$ (every one) | $6.885\times10^{-5}$ | $\le 6.7\times10^{-14}$ | $\le 4.4\times10^{-16}$ | $\le 3.05\times10^{-4}$ |
| R1, kink | 83 | $-1.2\times10^{-14}$ to $+2.1\times10^{-14}$ | $\le 2.0\times10^{-12}$ | $\le 3.2\times10^{-14}$ | $\le 3.3\times10^{-16}$ | $\le 5.4\times10^{-11}$ |
| R2, discontinuity | 17 | $-2.76\times10^{-4}$ to $+1.03\times10^{-4}$ | $6.885\times10^{-5}$ | $\le 3.7\times10^{-4}$ | $\le 5.5\times10^{-4}$ | $\le 2.4\times10^{-4}$ |
| R2, kink | 71 | $-2.2\times10^{-7}$ to $+3.8\times10^{-7}$ | $\le 2.0\times10^{-12}$ | $\le 5.4\times10^{-7}$ | $\le 7.1\times10^{-8}$ | $\le 8.9\times10^{-7}$ |

**Under R1 the re-match moves $B$ by exactly $\sqrt{H_{\rm below}/H_{\rm above}}$.** The constant
$-2.37\times10^{-9}$ is $-(\Delta H/H)^2/8$, the second-order term of that square root at $\Delta H/H = 1.377\times10^{-4}$.
The phase does not move. So what the re-match removes is the amplitude's $\sqrt H$ jump and nothing else.

**Prompt 18's error, before and after.** In the same 163 cells at the reference setting:
- prompt 18's variant "c" (no re-match) has its worst error over the envelope between $2.24\times10^{-8}$ and
  $6.895\times10^{-5}$;
- R1 (variant "c" plus the re-match) has it between $2.24\times10^{-8}$ and $2.78\times10^{-7}$.

Under R2, $\alpha$ itself jumps at the point, by up to $5.5\times10^{-4}$ (two different non-oscillatory solutions
meet). So its re-matched constants absorb more than the $\sqrt H$ jump.

### 5.3 R2: can $K_c$ solve the segment above the point?

**Mostly not.** R2 is available in 12 of 163 cells: none for $T$, and 3, 3 and 6 for $G$ at $n$ = 4, 5, 6 ($G$ at
$k = 1.16$, $1.37$, $1.61\times10^6$ for every $n$, and $7.00$, $8.24$, $9.70\times10^6$ at $n = 6$). Available means
every interval accepted and the stricter test held, at all four $K_c$ settings.
- **Every interval accepted** at (24, $10^{-10}$) in 129 cells, (24, $10^{-11}$) in 90, (32, $10^{-10}$) in 124 and
  (32, $10^{-11}$) in 96.
- **The stricter test then held** in 59, 56, 12 and 12 of the 163.
- **The segment's span,** $2[x(u_b) - x(z_{e2})]$, in the unavailable cells: 22.8–555.6 rad ($T$) and 35.2–494.8 rad
  ($G$).
- **Failed intervals at (24, $10^{-11}$):** up to 128 ($T$) and 64 ($G$).
- **With the segment's top at $z_{e1}$ instead,** R2 is available in none of the 151 unavailable cells.

### 5.4 The ripple (reading 3)

Fitted between $u_b + 10^{-12}$ and the stop, at the reference setting. A window under one cycle gives a degenerate
fit; the counts below are of windows of at least one cycle.

| treatment, point below | cells | $\alpha$'s relative ripple (self-fit) | against R2's $\alpha$ | predicted from the jump | $d\ln M/dz$ ripple over its scale |
|---|---|---|---|---|---|
| R1, discontinuity | 62 (1.6–29.8 cycles) | $8.8\times10^{-5}$–$9.4\times10^{-4}$ | $1.38$–$5.82\times10^{-4}$ | $1.38$–$5.82\times10^{-4}$ | $\le 2.1\times10^{-2}$ |
| R1, kink | 74 (1.4–62.3 cycles) | $5.3\times10^{-12}$–$8.0\times10^{-7}$ | $4.7\times10^{-12}$–$7.5\times10^{-7}$ | $4.7\times10^{-13}$–$7.5\times10^{-7}$ | $\le 1.3\times10^{-5}$ |
| R2, discontinuity | 17 | $\le 2.3\times10^{-6}$ | — | — | $\le 6.2\times10^{-5}$ |
| R2, kink | 64 | $\le 3.7\times10^{-11}$ | — | — | $\le 4.0\times10^{-6}$ |

- **The ripple against R2's $\alpha$ equals the prediction** $\sqrt{\Delta y^2 + (\Delta p/2\alpha)^2}$ at the point,
  in every cell where both were read. The self-fit runs above both where a window holds few cycles.
- **$M$'s ripple is half of $\alpha$'s.**
- **Including the degenerate windows** (under one cycle), the self-fit reaches 1.91 above a discontinuity.

### 5.5 Self-convergence (reading 4) and cost (reading 5)

**Self-convergence.** The largest difference of any of the eight settings from the reference setting:

| treatment | check's worst | re-matched $B$ ratio | $\delta$ (rad) | ripple (windows $\ge 1$ cycle) |
|---|---|---|---|---|
| R1 | $6.7\times10^{-10}$ | $7.8\times10^{-16}$ | $7.1\times10^{-15}$ | $1.9\times10^{-6}$ |
| R2 | $1.0\times10^{-5}$ | $4.2\times10^{-9}$ | $2.4\times10^{-9}$ | $2.3\times10^{-6}$ |
| R3 | $1.7\times10^{-10}$ | 0 | 0 | 0 |

**Cost, as ratios to prompt 18's same cell and setting** (reference setting; $Q$ evaluations are the robust measure,
because walls were taken under 7- and 8-way load):

| | $T$ | $G$ |
|---|---|---|
| R1's $K$, $Q$ evaluations (wall) | 0.965–1.29 (0.74–1.77) | 0.80–1.46 (0.27–1.52) |
| R2's $K$ plus its upper $K_c$, $Q$ evaluations | 0.013–1.34 | 0.006–0.90 |
| $K_c$ below the junction, $Q$ evaluations | 1 (the same solve) | 1 |

**R3 on the numerical side** (80 $T$ and 80 $G$ cells where it is defined):

| | $T$ | $G$ |
|---|---|---|
| phase per source-grid interval at the moved stop (rad) | 0.057–1.604 | 0.107–4.118 |
| today's (rad) | 0.067–0.363 | 0.128–0.559 |
| extra numerical samples | 27–203 | 22–213 |
| moved stop below the junction | 23 cells | 17 |

## 6. Part 2: the ripple, as Levin sees it

Every Part 1 cell at the reference setting ([`out/p2_levin_shard{0..6}of7.txt`](hybrid-breakpoints/out/), readings in
[`out/p5_readings_part2.txt`](hybrid-breakpoints/out/p5_readings_part2.txt)).

**The integral and the call:**
- **The integral** is $I = \int W\,T_{\rm rep}\,dz$ over the window from the point to the stop, with $W$ making it
  $T$'s mean in $t$ there.
- **Levin is called as production calls it** for a `QuadSourceIntegral`: `adaptive_levin_sincos` with
  `chebyshev_order` 24, $\theta$ with `theta_mod_2pi` and `theta_deriv`, `rtol` $10^{-7}$ and `atol` $10^{-32}$.
- **The reference** is Gauss–Legendre on panels of $\pi$ in phase, at orders 16 and 24. Its error (their
  difference) is at most $6.1\times10^{-12}$ of $|I|$ for R1, $3.5\times10^{-11}$ for the baseline and
  $4.0\times10^{-8}$ for R2.
- **The baseline** is a window of the same length in $t$ directly below the point, on the re-matched piece below,
  with no point inside.
- No window had a declared point inside it.

**Accuracy: none lost.**

| | integrals | within the reference's error plus `rtol`$\,|I|$ | worst $|{\rm Levin} - {\rm ref}|/|{\rm ref}|$ |
|---|---|---|---|
| R1 | 163 | 163 | $2.3\times10^{-9}$ |
| R2 | 90 | 90 | $2.2\times10^{-8}$ |
| baseline | 163 | 163 | $5.3\times10^{-10}$ |

**Work** ("costs nothing" is: within Levin's tolerance, with subintervals and $f$ evaluations within a factor 2 of
the baseline's):
- **102 of 163 cells.** 42 of 77 where the point is the discontinuity, 60 of 86 where it is the kink.
- **R1 against the baseline:** subintervals 0.25–10.0, subregion solves 0.23–11.3, $f$ evaluations 0.23–78.9.
- **Above the discontinuity** (ripple $1.4$–$5.8\times10^{-4}$): R1 against the baseline has median $f$-evaluation
  ratio 1.72 over the 77 cells. In the 17 cells where R2 was read, R1's median is 5.40 and R2's 1.65; 6 and 9 of the
  17 are within a factor 2.
- **Above the kink** (ripple $\le 8\times10^{-7}$): R1's median ratio is 1.00. In the 73 cells where R2 was read, both
  medians are 1.00; 52 (R1) and 55 (R2) are within a factor 2.
- **What the counts show:** the work varies from cell to cell by more than the ripple explains (R2, with no ripple,
  reaches 31.7 times the baseline). Above the discontinuity, R1's median ratio in the cells where R2 was read is
  3.3 times R2's.

## 7. Part 3: option (d) whole, on both backgrounds

**The design and its runs.**
- **The design** is prompt 18's option (d), with R1 in $K$'s band (terms.md §6) and the re-match at every declared
  point from the stop down.
- **The cells:** both models, all 50 $k$, both sectors, $n$ = 4, 5, 6, at (24, $10^{-11}$, $10^{-11}$) and
  (32, $10^{-10}$, $10^{-10}$): 600 cells.
- **The records:** [`out/p3_option_d_shard{0..4}of5.txt`](hybrid-breakpoints/out/), readings in
  [`out/p5_readings_part3.txt`](hybrid-breakpoints/out/p5_readings_part3.txt).

**The fourth control.** Every LambdaCDM cell's printed lines match prompt 18's, at both settings, to the last printed
digit: 300 of 300. On QCD, the 53 cells where $K$ crosses no declared point match too, 53 of 53. The other 247 QCD
cells change by design, because $K$ now restarts continuously at every point it crosses, up to $z_{e2}$.

### 7.1 The numerical check (reading 1)

| | $T$, $n$ = 4 / 5 / 6 | worst ratio | $G$, $n$ = 4 / 5 / 6 | worst ratio |
|---|---|---|---|---|
| LambdaCDM, both settings | 50/50 each | 1.03 ($k = 4.29\times10^6$) | 50/50 each | 1.02 ($k = 3.70\times10^5$) |
| QCD, both settings | 50/50 each | 1.3 ($k = 7.10\times10^5$) | 50/50 each | 1.03 ($k = 5.94\times10^6$) |

- Every $K_c$ below the junction was solved: 0 failed.
- Prompt 18's option (d), at $n = 5$, had QCD within the bar at 37 ($T$) and 36 ($G$) of 50, with worst ratios
  $1.37\times10^4$ and 828 ([`../hybrid-phase/out/p3_readings.txt`](hybrid-phase/out/p3_readings.txt), Reading 6).
- **Reading 5, the cells where $K_c$ spans the kink inside the check window:** 16. At the tight level their ratio is
  0.32–1.33. Prompt 18 had $1.0\times10^{-7}$ and $5.4\times10^{-8}$ at $T$, $n = 5$, $k = 7.0$ and
  $8.24\times10^6$, against own errors of $4.8$ and $6.6\times10^{-10}$. Now it is $5.16$ and $5.97\times10^{-10}$.

### 7.2 Across junction depths (reading 2)

Reference setting, largest difference over $n$ = 4, 5, 6.

| | $\alpha$ at the stop (relative) | $R$ from the stop to $z = 0.1$ (rad) | $R_{\rm eff}$ (rad) | prompt 18's $R$ |
|---|---|---|---|---|
| LambdaCDM $T$ | $7.2\times10^{-14}$ | $3.67\times10^{-14}$ | $3.67\times10^{-14}$ | $3.67\times10^{-14}$ |
| LambdaCDM $G$ | $1.5\times10^{-15}$ | $3.74\times10^{-14}$ | $3.74\times10^{-14}$ | $3.74\times10^{-14}$ |
| QCD $T$ | $5.01\times10^{-4}$ | $2.16\times10^{-4}$ ($k = 3\times10^8$) | $1.97\times10^{-4}$ | $2.08\times10^{-4}$ |
| QCD $G$ | $1.29\times10^{-4}$ | $6.89\times10^{-5}$ ($k = 2.5478\times10^8$) | $7.67\times10^{-5}$ | $1.40\times10^{-5}$ |

**On QCD, the difference sits in the $k$ whose point changes side.**

| QCD | $k$ | $\alpha$ at the stop | $R$ | $R_{\rm eff}$ | $R_{\rm eff}$ + the stop's $\delta$ | the stop's $B$ (relative) |
|---|---|---|---|---|---|---|
| $T$, the same points in $K$'s band at every $n$ | 43 | $2.9\times10^{-10}$ | $1.29\times10^{-10}$ | $1.29\times10^{-10}$ | $1.19\times10^{-10}$ | $1.28\times10^{-10}$ |
| $T$, a point in $K$'s band at some $n$ only | 7 | $5.0\times10^{-4}$ | $2.16\times10^{-4}$ | $1.97\times10^{-4}$ | $4.8\times10^{-8}$ | $2.76\times10^{-4}$ |
| $G$, the same points | 39 | $3.8\times10^{-10}$ | $1.41\times10^{-10}$ | $1.41\times10^{-10}$ | $2.97\times10^{-10}$ | $1.58\times10^{-10}$ |
| $G$, a point at some $n$ only | 11 | $1.29\times10^{-4}$ | $6.89\times10^{-5}$ | $7.67\times10^{-5}$ | $1.03\times10^{-4}$ | $6.68\times10^{-5}$ |

- **When the junction moves past a point, the point changes side.** At $n = 4$ the point lies below the junction, so
  $K_c$, cut there, is non-oscillatory on its upper side too. At $n = 5, 6$ it lies in $K$'s band, and $K$ carries
  the ripple above it.
  - At $k = 3\times10^8$ ($T$) that is $8.64\times10^{11}$. $n = 5$ and $n = 6$ agree to $6\times10^{-10}$ in $R$;
    $n = 4$ differs by $2.16\times10^{-4}$.
  - The 7 $T$ and 11 $G$ $k$ include 6 and 8 where the point is the kink. There the $R$ difference is at most
    $1.0\times10^{-7}$ ($T$) and $4\times10^{-11}$ ($G$).
- **Both are exact phases.** Reading 1 holds at every $n$.
  - For $T$, the stop's matched $\delta$ absorbs the difference: the whole phase agrees to $4.8\times10^{-8}$ rad,
    and the stop's matched $B$ moves by the amplitude's share.
  - For $G$, the same sum does not close ($1.03\times10^{-4}$). That sum was formed after the runs (log,
    Deviation 12), and whether $G$'s convention needs another term was not established.
- **Even where the points agree,** $\alpha$ at the stop differs across $n$ by $2.9$–$3.8\times10^{-10}$. That is
  above $B = 10^{-10}$.

### 7.3 Re-matches below the junction (reading 3), the repair (reading 4), the cost (reading 6)

**Re-matches between two $K_c$ pieces below the junction** (reference setting):
- **$T$, at the discontinuity:** 1 re-match. $B'/B_{\rm equiv} - 1 - \tfrac12\Delta H/H = -2.76\times10^{-4}$, and
  $\delta$ moves $1.87\times10^{-5}$ rad.
- **$T$, at the kink:** 6. $+1.3$ to $+5.6\times10^{-8}$; $\delta$ $\le 1.0\times10^{-7}$.
- **$G$, at the discontinuity:** 3. $-6.7\times10^{-5}$ to $+3.1\times10^{-5}$; $\delta$ $\le 6.1\times10^{-5}$.
- **$G$, at the kink:** 10. $\le 2.7\times10^{-12}$; $\delta$ $\le 6.4\times10^{-12}$.

These are two non-oscillatory solutions, one either side of the point, meeting.

**The repair, from production's representation to option (d)'s** (prompt 17's classes: material $\ge 10^{-6}$,
negligible $\le 10^{-8}$; at the stop, the points, $z_{\rm eq}$ and $z = 0.1$; every $n$; both settings):

| | $\lvert R_{\rm eff}.{\rm delta} - \rho.{\rm delta}\rvert$ | $\lvert M_h/M_{\rm prod} - 1\rvert$ | $d\ln M/dz$ difference |
|---|---|---|---|
| LambdaCDM $T$ | material 300/300, largest $1.34\times10^{-4}$ | material 300/300, $1.21\times10^{-5}$ | material 150/450, $2.59\times10^{-5}$ |
| LambdaCDM $G$ | negligible 294/300, largest $1.31\times10^{-8}$ | negligible 300/300 | negligible 450/450 |
| QCD $T$ | material 648/648, largest $9.88\times10^{-3}$ | material 648/648, $5.58\times10^{-3}$ | material 249/798, $1.80\times10^{-2}$ |
| QCD $G$ | material 645/648, largest $1.39\times10^{-3}$ | material 444/648, $2.35\times10^{-4}$ | material 159/798, $3.81\times10^{-3}$ |

Prompt 18 had QCD $T$ at $2.7\times10^{-5}$–$1.01\times10^{-2}$ and $G$ at $2.0\times10^{-6}$–$4.19\times10^{-3}$, at
$n = 5$ (its Reading 8).

**The cost**, $K_c$ + $K$, reference setting, as medians (ranges in the readings):
- **Against production's `cached_phase_residual`:**
  - $Q$ evaluations at $n = 5$: 0.67 (LambdaCDM $T$), 0.097 (LambdaCDM $G$), 0.92 (QCD $T$), 0.74 (QCD $G$);
  - wall at $n = 5$: 1.54, 0.154, 1.63, 1.08.
- **Against prompt 18's clean $K_c$ from $z_{e3}$,** $Q$ at $n = 5$: 13, 2.15, 17.7, 13.5.
- **Beside prompt 18's ratios** at $n = 5$: 0.642, 0.086, 1.22 and 0.793 against production; 12, 1.88, 17.3 and 13.9
  against the clean $K_c$.
- **The walls were taken under 5-way load**, prompt 18's under 8-way.

## 8. Part 4: what each design hands the consumers in the band

**The cells:** both models; $T$ at all 50 $k$; $G$ at $k$ indices 0, 10, 22, 30, 40 and 49
([`out/p4_consumers_shard{0..4}of5.txt`](hybrid-breakpoints/out/), readings in
[`out/p5_readings_part4.txt`](hybrid-breakpoints/out/p5_readings_part4.txt)).

**The band** runs from the hand-over at $e^5$ (rule (b): $z(t_j)$ at $n = 5$) up to today's stop.

**What is read:**
- the error off the source-grid nodes (at each interval's midpoint and quarter points), over option (d)'s envelope;
- against production's numerical solution at the tight level, read off its dense output.

### 8.1 The error handed on (reading 9)

**Worst over the band and over $k$:**

| | hand-over at $e^5$, consumer splines | option (d), consumer splines | option (d), read directly | today's hand-over, its last 5 intervals |
|---|---|---|---|---|
| LambdaCDM $T$ | $1.71\times10^{-1}$ | $1.17\times10^{-7}$ | $1.44\times10^{-9}$ | $4.63\times10^{-5}$ |
| LambdaCDM $dT/dz$ | $1.43\times10^{-1}$ | $6.02\times10^{-8}$ | $1.45\times10^{-9}$ | $4.52\times10^{-5}$ |
| LambdaCDM $G$ | $1.83$ | $1.12\times10^{-7}$ | $7.19\times10^{-10}$ | $5.63\times10^{-2}$ |
| QCD $T$ | $1.62\times10^{-1}$ | $1.46\times10^{-4}$ | $1.55\times10^{-8}$ | $6.69\times10^{-5}$ |
| QCD $dT/dz$ | $1.36\times10^{-1}$ | $2.40\times10^{-4}$ | $1.55\times10^{-8}$ | $4.45\times10^{-5}$ |
| QCD $G$ | $1.82$ | $1.41\times10^{-4}$ | $1.91\times10^{-9}$ | $5.21\times10^{-2}$ |

**Per $k$, option (d)'s consumer error is below the $e^5$ hand-over's in every case:** $T$ and $dT/dz$ at 50 of 50
$k$, and $G$ at 6 of 6, on each model. Against today's hand-over it is below at:
- 50 of 50 ($T$ and $dT/dz$) and 6 of 6 ($G$) on LambdaCDM;
- 47 ($T$), 43 ($dT/dz$) and 6 ($G$) on QCD.

**Where option (d)'s consumer error comes from on QCD.** It lies above the discontinuity at $8.64\times10^{11}$,
where R1's ripple is. By interval ("by location" lines):

| QCD | above the discontinuity: intervals, worst, over $10^{-6}$ | holding it | below it |
|---|---|---|---|
| $T$ | 994, $1.46\times10^{-4}$ ($k = 3\times10^8$, interval phase 1.38 rad), 293 | 13, $1.84\times10^{-5}$, 5 | 5,172, $1.48\times10^{-7}$, 0 |
| $dT/dz$ | 994, $2.40\times10^{-4}$, 571 | 13, $8.2\times10^{-5}$, 9 | 5,172, $9.97\times10^{-8}$, 0 |
| $G$ | 189, $1.41\times10^{-4}$, 115 | 1, $6.8\times10^{-8}$, 0 | 531, $1.09\times10^{-7}$, 0 |

- **The control is clean.** LambdaCDM, over the same range of $z$, has at most $1.16\times10^{-7}$ above it.
- **It grows with $k$, though not monotonically.** For $T$ it is $1.07\times10^{-6}$ at $k = 6.89\times10^7$,
  $5.2\times10^{-7}$ at $8.12\times10^7$, $2.82\times10^{-6}$ at $1.33\times10^8$, $1.60\times10^{-5}$ at
  $1.84\times10^8$, $6.09\times10^{-5}$ at $2.55\times10^8$ and $1.46\times10^{-4}$ at $3\times10^8$. The largest
  phase per interval above the point grows from 0.33 to 1.44 rad over the same $k$.
- **The cubic splines through the node samples cannot follow a $2\theta$ ripple at that spacing.** The
  representation itself, read directly, is within $1.55\times10^{-8}$.
- **One interval holding the point is a construction effect** ($T$, $k = 4.22\times10^7$, $1.84\times10^{-5}$). The
  point lies just below today's switch node there, so the spline piece above it has two samples and is linear
  (log, Observations).

### 8.2 The numerical-side cost of a hand-over at $e^5$

| | LambdaCDM | QCD |
|---|---|---|
| extra $T$ samples per $k$ | 76–116 | 77–186 |
| phase per interval at the $e^5$ stop, $T$ (today's) | 1.04–2.12 rad (0.18–0.36) | 0.54–2.12 rad (0.07–0.36) |
| extra numerical $G$ solves below $z_{e4}$, per ($k$, $z_R$) | 43–67 | 45–100 |
| $G$ source nodes in the band | 76–114 | 79–155 |
| phase per interval at the band's bottom, $G$ | 1.70–3.46 rad | 1.23–3.45 rad |
| own error of the $e^5$ node values (against tight) | $T$ $\le 5.7\times10^{-9}$; $G$ $\le 7.0\times10^{-8}$ | $T$ $\le 1.6\times10^{-8}$; $G$ $\le 1.1\times10^{-7}$ |

## 9. The readings of `terms.md` §4, as they came out

1. **"R$i$ reproduces the numerical solution across a declared point":**
   - **R1** does, in 163 of 163 cells (worst ratio 1.3).
   - **R2** does not. It can be read (its upper $K_c$ with no failed interval) in 90 of 163 at the reference
     setting. It is within the bar in 87 of those; the 3 cells at $k = 2.5478\times10^8$ ($T$) are at 423.
   - **R3** does in 160 of 163; it is undefined in 3.
2. **"R2 is available":** in 12 of 163 cells. It does not come out.
3. **"The ripple costs Levin nothing":**
   - accuracy: yes, in 163 of 163;
   - work within a factor 2 of the baseline: 102 of 163.
   - As defined (both), it does not come out.
4. **"The re-match removes the across-depth difference":** no. On QCD $R$ differs across $n$ by $2.16\times10^{-4}$
   ($T$) and $6.89\times10^{-5}$ ($G$), and $\alpha$ at the stop by $5.0\times10^{-4}$ and $1.3\times10^{-4}$.
   - Where the band's points are the same at every $n$, $R$ agrees to $1.3$–$1.4\times10^{-10}$ rad (within the phase
     target), but $\alpha$ to $2.9$–$3.8\times10^{-10}$ (not within $B$).
   - LambdaCDM is within both.
5. **"Option (d) reproduces the numerical solution":** yes, at 50 of 50 $k$, both models, both sectors, every $n$,
   both settings.
6. **"R3's numerical-side cost":**
   - phase per interval at the moved stop: up to 1.60 rad ($T$) and 4.12 rad ($G$);
   - today's: up to 0.36 and 0.56;
   - the $e^5$ hand-over's: up to 2.12 and 3.46.
7. **"A null break point costs nothing":** yes (C3, §3).
8. **"No break point is hard-coded":** yes (§3; the grep is in the log).
9. **"Option (d) hands the consumers a smaller error than a hand-over at $e^5$":** yes, at every $k$ read: $T$,
   $dT/dz$ 50 of 50 and $G$ 6 of 6, on both models.
