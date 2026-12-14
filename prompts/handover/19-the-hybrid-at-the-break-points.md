# Prompt 19 — the hybrid at QCD's break points: carry, re-match, or re-select

**Campaign:** [`README.md`](README.md) · **Board item:** **19**, outside workstreams A–E. It comes
before the choice between the hybrid of prompt 18 and a deeper hand-over, and before the production
repair of `[14-…]` and `[16-…]` by $K_c$ ·
**Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-14, on the user's request of the same day, after prompt 18's result was set
against the brief for option (d).

**Where it runs:** on the laptop, in a worktree of its own at the dispatch SHA. Orchestrated on the
laptop ([`orchestrator/prompt-19.md`](orchestrator/prompt-19.md)).
**Uses:** no Ray, no lock, no datastore, and **no change to any production or test file**. It uses:
- measurement scripts, with `numpy`, `scipy` and `mpmath`;
- prompt 18's scripts, copied, with prompts 16's and 17's copies inside them;
- production's functions, background models and `AdaptiveLevin`, imported read-only.

**Commits:** one commit, made by the orchestrator after review. It holds the records, the log, the
board and `docs/OPEN_ISSUES.md`.
**Closes nothing by itself.** It bears on the three `[18-…]` issues and on
`[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]`, and proposes what
its readings support.
**Recommended model:** **Opus**. Its readings are fixed before the runs that produce them.

---

## 0. Why this exists

**Option (d), as prompt 18 measured it.** $K_c$, the exact non-oscillatory phase by collocation, is
solved from a junction deep inside the horizon (nominally $z_{e5}$, moved below a break point that
falls less than 150 rad beneath it) down to $z = 0.1$. Above the junction, prompt 16's arm $K$
integrates Kummer's equation upward to $z_{e2}$, so production's hand-over does not move
([`HYBRID-PHASE.md`](../../docs/handover/HYBRID-PHASE.md)).

**What it found.**
- The start problem is solved: below the junction every $K_c$ interval was accepted, at every $k$,
  on both backgrounds, and the stricter acceptance test held at $e^5$ and $e^6$.
- $K$'s step count did not explode.
- On LambdaCDM the hybrid reproduces production's numerical $T$ and $G$, from the stop to $z_{e6}$,
  to within their own measured error.
- **On QCD it does not where the break point at $z = 8.64\times10^{11}$ lies in that window**: 13
  $k$ for $T$ and 14 for $G$, at every junction depth.

**Why, in three parts** (`docs/handover/hybrid-phase/issues.md`):
1. `[18-k-restarted-with-the-same-state-at-a-break-point-is-not-the-continued-solution]`. Prompt 18
   restarted $K$ with $y = \ln(\alpha/\alpha_{\rm lead})$ unchanged, so $\alpha$ jumped with
   $\alpha_{\rm lead}$. The physical solution carries $T$ and $T'$ across, so $\alpha$ is continuous
   and $p = d\ln\alpha/dt$ jumps by the jump in the friction coefficient. Its variant "c" did that.
2. `[18-the-representations-amplitude-jumps-with-h-at-qcds-break-points]`. With $\alpha$ continuous,
   $6.9\times10^{-5}$ is left in every such cell: $\tfrac12\Delta H/H$, from the factor
   $\sqrt{H_s/H}$ in production's amplitude. The amplitude must be re-matched there. Prompt 17's
   agent had already said that production would re-match amplitude and phase at each break point
   with the hand-over's own formula. Prompt 18 did not.
3. `[18-the-exact-phase-is-not-non-oscillatory-across-a-qcd-break-point]`. Carried continuously
   across $8.64\times10^{11}$, $\alpha$ above it carries a $2\theta$ ripple of $6\times10^{-4}$ ($T$)
   and $1.4\times10^{-4}$ ($G$). It is an exact solution, so the representation of $T$ can still be
   exact; but production hands $\alpha$ and the amplitude to Levin quadrature as smooth functions.

**What is shared and what is not.** Option (d) and the user's earlier choice — the hand-over at
$e^5$, with prompt 17's per-$k$ rule (b) and its stricter acceptance test (c) — are the same below
$e^5$. Both need the representation re-matched at the break points below it. They differ in what
covers $e^3$ to $e^5$:
- under (b)+(c), the numerical solution, consumed through source-grid splines at about 2 rad per
  interval for $T$ and 3.4 for $G$;
- under (d), $K$, which must then cross any break point in that band.

**So the open question is narrow.** At a declared break point in $K$'s band, which treatment
reproduces the numerical solution, and does it hand Levin something it can integrate? Three
treatments are on the table:
- **R1, carry and re-match.** $K$ carries $\alpha$ continuously (prompt 18's variant "c"). The
  representation's amplitude and phase are re-matched at the break point, by production's own
  matching formula, from $T$ and $T'$, which are continuous there. $\alpha$ keeps its $2\theta$
  ripple above the break point.
- **R2, re-select and re-match.** Above the break point, $\alpha$ is replaced by the non-oscillatory
  solution of the upper side, solved by $K_c$ on the segment from the break point up to $z_{e2}$,
  and the representation is re-matched at the break point. No ripple, but the segment may be too
  short for $K_c$: prompt 17's original difficulty.
- **R3, hand over below it.** For that $(k, {\rm sector})$ only, the numerical solution is carried
  past the break point and the hand-over moves just below it: rule (b), applied at the hand-over
  side. $K$ never crosses the break point, but the numerical region and its splines grow for that
  $k$.

**And one requirement the user stated.** Break points are **declared by the cosmology** and must
never be hard-coded into a solver. They come from the equation of state's branch temperatures
(`GenericEOSBase.break_temperatures_GeV`, `discontinuity_temperatures_GeV`), are turned into
redshifts by `LambdaCDM_GenericEOS.integration_break_points`, and reach every consumer through
`ComputeTargets.BackgroundModel._cosmology_break_points(cosmology, z_lo, z_hi, kind=…)`. A cosmology
that declares none (LambdaCDM, the stand-ins) is smooth. Production's numerical integrators and the
background tables already take them only from there, and prompts 17's and 18's scripts did too. This
prompt keeps that property and checks it (§2.2).

**What this prompt measures.**
1. R1, R2 and R3 at every declared break point in $K$'s band, on every QCD $(k, {\rm sector}, n)$
   affected, against production's numerical $T$ and $G$.
2. Whether R1's ripple costs Levin anything.
3. The whole of option (d), with re-matching at every declared point below the junction as well,
   on all 50 $k$ of both backgrounds: the numerical check, the across-depth difference, and the
   repair's size.
4. That a declared point where nothing jumps changes nothing, and that no break point is a literal.
5. **The other side of the comparison:** the error production's consumer splines would hand on if
   the hand-over moved to $e^5$, measured the same way as the hybrid's (Part 4).

**Recommend nothing.** Whether option (d), the hand-over at $e^5$ with (b)+(c), or neither becomes
the production design, and which break-point treatment it uses, is the user's decision. **But
answer every question below directly.** A factual answer is not a recommendation: "R$i$ reproduces
the numerical $T$ at $a$ of $b$ affected cells, worst $r$ times its own error" is the form wanted,
not "the readings are reported in §5". Never write "inconclusive" where a number exists; where a question
cannot be answered, say which measurement is missing and why.

### 0.1 The questions this prompt must answer, and what answers each

The user will decide from these answers. Each names the reading that answers it and the form the
answer takes. The document's §1 (§3 below) answers them in this order, before any detail.

| # | Question | Answered by | Form of the answer |
|---|---|---|---|
| Q1 | Across a declared break point in $K$'s band, which of R1, R2 and R3 reproduces production's numerical $T$ and $G$? | Part 1, reading 1 | Per treatment and sector: cells within the bar / cells affected, the worst ratio to the numerical error, and at which $k$ it fails |
| Q2 | Is what prompt 18 left with $\alpha$ continuous ($6.9\times10^{-5}$) the amplitude's jump, and does the re-match remove it? | Part 1, readings 1 and 2 | Yes or no, with the re-matched $B$ ratio against $\tfrac12\Delta H/H$, and the error before and after |
| Q3 | Is R2 available, that is, can $K_c$ solve the segment above the break point? | Part 1, R2 | Cells available / affected, and for each unavailable one the segment's span in rad |
| Q4 | Does R1's $2\theta$ ripple cost Levin accuracy or work? | Part 2 | Levin's error and work with R1, with R2, and with no break point, as numbers and ratios to the baseline |
| Q5 | With re-matching at every declared point, does option (d) reproduce the numerical $T$ and $G$ at every $k$ on both backgrounds, and does the across-depth difference go? | Part 3, readings 1 and 2 | Cells within the bar / 50 per model and sector; the across-depth difference before (prompt 18) and after |
| Q6 | In the band the two designs cover differently, $z_{e5}$ up to today's stop, what error does each hand to production's consumers? | Part 4 | Per model, sector and $k$: the worst error per envelope off the source-grid nodes, for option (d)'s representation and for the consumer splines of a hand-over at $e^5$, side by side, with the phase per grid interval |
| Q7 | What does each design cost? | Part 1, reading 5; Part 3, reading 6; Part 4 | (d): $K$'s time against today's residual table. Hand-over at $e^5$: the extra numerical samples per $k$, and for $G$ the extra source-grid solves per $k$. R3: the same for its $k$ only |
| Q8 | What is still unresolved under each design? | All parts, and `issues.md` | A list per design, each item naming its issue |

**Then a side-by-side table**, in the document's §1 after the answers, with one column for option
(d) (with the treatment Part 3 used) and one for the hand-over at $e^5$ with (b)+(c), and one row
each for: the error handed to consumers in the band (Q6); agreement with the numerical solution
(Q1, Q5); behaviour at a declared break point; every $k$ solved; the numerical-side cost and the
phase-side cost (Q7); and what is unresolved (Q8). Every cell holds a number or a named issue,
taken from an output this prompt wrote or from a cited committed record.

---

## 1. Read first

Every path is read at the dispatch SHA.

1. [`docs/handover/HYBRID-PHASE.md`](../../docs/handover/HYBRID-PHASE.md), all of it, §5.3 and §6
   especially. From [`docs/handover/hybrid-phase/`](../../docs/handover/hybrid-phase/):
   - `terms.md` (§1.4, variant "c", and §2, the numerical bar) and `issues.md`;
   - `scripts/hp_common.py`, `scripts/hybrid.py` (`run_K`, `restart_state`, `k_segments`) and
     `scripts/p2_hybrid.py` (`numeric_run`, `represent`, `junction`, `run_cell`);
   - `out/p3_readings.txt`.
   - Prompt 18's log, deviations 1, 4 and 8:
     [`logs/18-hybrid-phase-from-a-deep-start.md`](logs/18-hybrid-phase-from-a-deep-start.md).
2. [`docs/handover/COLLOCATION-DOMAIN.md`](../../docs/handover/COLLOCATION-DOMAIN.md) §6 (the jumps
   at break points) and §10 (the deep start).
3. The board's §3: the three `[18-…]` issues, `[17-kc-…]`, `[14-…]` and `[16-…]`. Item D1, and
   `[06-source-spline-residual-vs-handover]` in `docs/OPEN_ISSUES.md`.
4. **How break points are declared and consumed:**
   - `CosmologyModels/GenericEOS/GenericEOS.py`: `BREAK_POINT_ALL`, `BREAK_POINT_DISCONTINUITY`,
     `break_temperatures_GeV`, `discontinuity_temperatures_GeV`;
   - `CosmologyModels/GenericEOS/LambdaCDM_GenericEOS.py`: `integration_break_points`;
   - `ComputeTargets/BackgroundModel.py`: `_cosmology_break_points`;
   - `Quadrature/integrators/numeric_with_phase_cut.py` (`break_point_kind`, `BREAK_POINT_STANDOFF`),
     and the `BREAK_POINT_KIND` of `TkNumericIntegration` and `GkNumericIntegration`.
5. **Production's matching and representation:**
   - `ComputeTargets/TkWKBIntegration.py` and `ComputeTargets/GkWKBIntegration.py`, `store()`:
     the matching formula ($B$, $\delta\theta$ from the value and derivative);
   - `ComputeTargets/TkSourceFunctions.py` (`M`, `dlnM_dz`, `omega`) and
     `ComputeTargets/GkSourcePolicyData.py`'s amplitude and `_build_phase`.
6. **How production hands a phase and an amplitude to Levin:** the `AdaptiveLevin` call in
   `ComputeTargets/QuadSourceIntegral.py` (`evaluate_QuadSource_integral`), and what it is given as
   the phase and as the smooth amplitude. `levin-phase-floor` 09 Part B ran that function without
   Ray or a store, on stand-ins.

**The Gate.**
- `HEAD` of the worktree is the dispatch SHA, and `git status --short` is empty.
- The code is unchanged since `levin-phase-floor` 09's: this is empty.
  ```bash
  git diff --stat 5573c5e8 <dispatch SHA> -- AdaptiveLevin ComputeTargets CosmologyModels LiouvilleGreen Quadrature config main.py
  ```
- `./venv/bin/python -m runregistrykit list` shows nothing running or stale.
- `docs/handover/hybrid-phase/` holds prompt 18's committed records, and
  `docs/handover/hybrid-breakpoints/` does not exist.

---

## 2. What to measure

### 2.1 The copies, and three controls

**Copy before anything else.** Prompt 18's `scripts/` directory, whole — `hp_common.py`,
`c00_controls.py`, `hybrid.py`, `p1_standins.py`, `p2_hybrid.py`, `p3_readings.py`, and its
`from_16/` and `from_17/` — goes into `docs/handover/hybrid-breakpoints/scripts/from_18/`, with its
layout kept.
- Every copy is byte-identical. Record each SHA-256 in the log.
- A copy is never edited. Where a copy's path arithmetic needs another layout, use a wrapper, as
  prompt 18's `hp_common` did for 17's copies, and say so in the log.

**New scripts** go beside it in `scripts/`. Each imports from the copies or adapts them. Every change
to a method is stated in the log and classified.

**The controls, before anything else.**
- **C1, prompt 18's rule:** the cell `QCD k=3.640e6 T n=5`, through the copy of `p2_hybrid.py`
  (`--model QCD --k 3.640e6 --sector T --n 5`). It must reproduce that cell's 37 lines in
  `docs/handover/hybrid-phase/out/p2_hybrid_shard*of8.txt`.
- **C2, the continuous restart:** the cell `QCD k=2.1637e+08 T n=5`, the same way. It must reproduce
  that cell's lines, including variant "c"'s numerical check.
- **C3, a null break point** (new; run after C1 and C2, before `terms.md`):
  - On prompt 16's constant-$w$ stand-in, $T$, $w = 2/9$, pass the new code **one synthetic break
    point** halfway in $t$ between $x(e^3)$ and $x(e^5)$, where nothing jumps. Run each of R1 and R2
    (and, where it applies, the re-match below a junction) with it and without it.
  - Every reading of §2.3 must agree between the two to within the setting's tolerance, and the
    re-matched $B$ and $\delta\theta$ must equal the un-re-matched ones to rounding.
  - This is the check that the treatments are driven by the list they are given, and that a declared
    point where nothing jumps costs nothing.

### 2.2 Break points: declared, passed, never literal

- **The only source** of a break point is `_cosmology_break_points(cosmology, z_lo, z_hi, kind=…)`,
  called by the harness. The solver functions take the list of points in $t$ as an argument. No
  solver function imports a cosmology, an equation of state or `_cosmology_break_points`.
- **Kinds.** Segment $K_c$ and stop $K$ at every point of kind `all`. The re-match is applied at
  every point of kind `all`, and the readings are reported apart for the points of kind
  `discontinuity` (where $H$ jumps) and the rest (kinks).
- **Which $(k, {\rm sector}, n)$ are affected** is computed, not listed: those where a declared
  point lies between the numerical stop and the junction (K's band), and, separately, those where
  one lies between the junction and $z_{e6}$ ($K_c$'s part of the check window).
- **No literal.** No new script holds a break point's redshift, $u$ or temperature as a number. A
  test in the review (§4) greps for it.

### 2.3 Part 1: the three treatments in $K$'s band

**The cells.** QCD, both sectors, $n$ = 4, 5 and 6, every $k$ where a declared point lies between
the numerical stop and the junction. For each, at each such point $u_b$:

**R1, carry and re-match.**
- $K$ crosses $u_b$ with prompt 18's variant "c" restart: $y$ moved so that $\alpha$ is continuous,
  $p$ moved by $-\Delta a_t$, $R$ unchanged (`terms.md` §1.4 of prompt 18).
- **The re-match.** The representation below $u_b$ (the side nearer the junction, matched at the
  numerical stop and carried down) is matched again at $u_b$: take $T$ and $T'$ from the
  representation on the stop's side at $u_b +$ standoff, and apply production's matching formula on
  the far side at $u_b -$ standoff, with that side's $\omega$, `dlnM_dz`, $\epsilon$ and $c_s^2$.
  Below $u_b$ the representation uses the new $(B, \delta\theta)$, anchored at $u_b$.
- **Say which side is matched to which.** The numerical solution is the truth above $u_b$ when $u_b$
  is below the stop. Write the re-match so that the representation is continuous in $T$ and $T'$ at
  $u_b$; state the convention in `terms.md`.

**R2, re-select and re-match.**
- Solve $K_c$ on the segment $[u_b +$ standoff$, t(z_{e2})]$ with prompt 17's partition, both degrees
  and both tolerances, and the stricter test.
- If every interval is accepted and the stricter test holds, use that $\alpha$ above $u_b$, and $K$'s
  (or the junction's $K_c$'s) below it. Re-match at $u_b$ as in R1.
- If not, record **R2 unavailable** for that cell, with the segment's span $2(x_{\rm bp} - x(z_{e2}))$
  in rad and the failing intervals. Do not move the segment's top to rescue it; report what a top at
  $z_{e1}$ would give beside it, once, for the cells where $z_{e2}$ fails.

**R3, hand over below it.**
- Run production's numerical solution (`numeric_with_phase_cut`, without Ray, as prompt 18 did) with
  its stop-search window moved so that the stop falls below $u_b -$ standoff. State the window rule
  in `terms.md`.
- Below the new stop, the hybrid as prompt 18 ran it, with the junction rule unchanged. $K$ then
  starts below $u_b$ and does not cross it.
- **Its cost on the numerical side**, read from the geometry, not run through production's
  consumers: the phase per source-grid interval at the new stop for $T$ and at $x_G$ for $G$, against
  the same at today's stop; and the number of extra source-grid samples the numerical solution must
  supply. Item D1 measures $G$'s spline at up to 1.24 rad per interval today.

**The readings, per cell and treatment:**
1. **The numerical check**, exactly as prompt 18's (`terms.md` §2 of prompt 18): at every source-grid
   sample from the numerical stop down to $z_{e6}$, $|T_{\rm rep} - T_{\rm num}|/{\rm env}$ against
   10× the numerical solution's own measured error; at production's tolerances and at the tight
   level. For R3, the stop is the new one.
2. **The re-matched constants:** $B$ and $\delta\theta$ either side of $u_b$, their ratio and
   difference, against $\tfrac12\Delta H/H$ and the jumps in $\alpha$ and $p/(2\alpha)$ there.
3. **The ripple:** the $2\theta$ amplitude in $\alpha$, $M$ and `dlnM_dz` between $u_b$ and the
   numerical stop, fitted as prompt 18 fitted it, against prompt 18's band $B$.
4. **Self-convergence** over prompt 18's eight settings, for readings 1–3.
5. **The cost:** wall time and $Q$ evaluations of $K_c$ and $K$ apart, as ratios against prompt 18's
   same cell.

### 2.4 Part 2: the ripple, as Levin sees it

The question is whether a phase and an amplitude that carry a $2\theta$ ripple cost Levin accuracy or
work. Answer it directly, on the cells of Part 1 where R1 runs.

- **The model integral.** On the window from $u_b$ up to the numerical stop:
  $I = \int W(z)\,T_{\rm rep}(z)\,dz$, with $W$ a smooth weight stated in `terms.md` (for example a
  power of $1+z$ normalised on the window).
- **Evaluated three ways:**
  1. by `AdaptiveLevin`, called as production calls it for a `QuadSourceIntegral`, with R1's phase
     $\theta$ and R1's amplitude as the smooth parts;
  2. the same, with R2's phase and amplitude where R2 is available;
  3. **the reference**: the same representation integrated by dense adaptive quadrature, with its
     own error stated.
- **Readings:** Levin's error against the reference, and its work (subintervals, collocation
  points), for R1 and R2; and the same for a window of the same length with no break point in it, as
  the baseline.
- If production's Levin call cannot be made without Ray or a store, stop and ask.

### 2.5 Part 3: option (d) whole, on both backgrounds

**The design measured.** The junction and its per-$k$ rule as prompt 18's, $\Lambda_j = 150$ rad;
$K_c$ below it with prompt 17's partition; $K$ above it; **at every declared point the re-match**,
both below the junction (between $K_c$'s segments) and in $K$'s band; in $K$'s band, the treatment
Part 1 shows reproducing the numerical solution with the least ripple — or, if Part 1 leaves no
single one, R1 and R2 both.
- **Write in `terms.md`, before Part 3 runs,** which treatment Part 3 uses in $K$'s band, and why,
  from Part 1's readings. That choice is a dated addendum to `terms.md`, and the only one allowed.
  Say in it how Part 1 bore on it.

**The cells.** LambdaCDM and QCD, all 50 of production's $k$, both sectors, $n$ = 4, 5 and 6, at the
reference setting (24, $10^{-11}$, $10^{-11}$) and at (32, $10^{-10}$, $10^{-10}$). LambdaCDM declares
no break point, so its cells must reproduce prompt 18's to the last printed digit: that is the
fourth control.

**The readings, per cell:**
1. **The numerical check** for $T$ and $G$, as in Part 1, from the stop to $z_{e6}$.
2. **Across junction depths:** $\alpha$ and `dlnM_dz` at the stop, and $R$ anchored at the stop read
   at each break point, at $z_{\rm eq}$ and at $z = 0.1$, between $n$ = 4, 5 and 6. Prompt 18 found
   $2.1\times10^{-4}$ rad ($T$) and $1.4\times10^{-5}$ ($G$) on QCD; say whether the re-match removes
   it.
3. **The re-matched constants** at each declared point below the junction, as Part 1 reading 2.
4. **The repair's size**, against production's present functions, as prompt 18 §2.4 reading 6, now
   with the re-match.
5. **The cells where $K_c$ spans $1.19\times10^{10}$ inside the check window** (prompt 18: $5$–
   $10\times10^{-8}$ at the tight level against an own error under $10^{-9}$). Identify them from the
   declaration, not by redshift, and read them at the tight level as well.
6. **The cost**, as prompt 18 §2.4 reading 7.

### 2.6 Part 4: the other side — what a hand-over at $e^5$ would hand the consumers

Without this, Q6 and Q7 compare a measured option (d) with an estimate of the alternative. Measure
both the way production consumes them.

**The band** is the one the two designs cover differently: from $z_{e5}$ up to today's numerical
stop, for $T$ at $x_T$'s stop and for $G$ at its estimated one.

**The hand-over at $e^5$ (the (b)+(c) design).**
- **$T$.** Run production's numerical $T$ (as prompt 18 ran it, without Ray) with its stop window
  moved so that the stop falls near $z_{e5}$: the window rule in `terms.md`, with prompt 17's per-$k$
  rule (b) where a declared point lies within 150 rad below. Sample it on the source grid, as
  `main.py` does. Build the consumer's splines exactly as `TkSourceFunctions._build_numeric` builds
  them: `make_interp_spline` in $\log(1+z)$ through $T$, and separately through the stored $dT/dz$.
- **$G$.** Build `GkSourcePolicyData`'s numeric-$G$ spline as it does: `make_interp_spline` in
  $\log(1+z_{\rm source})$ through $G$ at a fixed response, one numerical solve per source node
  in the band. This is the expensive part. Use a subset of $k$ stated in `terms.md`: at least five,
  spanning production's range, including at least one QCD $k$ that Part 1 affects. Use one response
  redshift per $k$, also stated.
- **The reference.** The same numerical solutions at the tight level, evaluated **off the nodes**:
  at the midpoint in $\log(1+z)$ of every source-grid interval in the band, and at its quarter
  points. Use a re-run that samples there, not an interpolant.
- **Reading:** per interval, $|{\rm spline} - {\rm reference}|/{\rm envelope}$ for $T$, $dT/dz$ and
  $G$, against the interval's phase ($\Delta x_T$ for $T$, $\Delta x_G$ for $G$, as D1 counts it),
  and its worst over the band, per $k$.

**Option (d) in the same band, consumed the same way.**
- Production does not spline the oscillating solution below the hand-over: it splines the smooth
  parts, the amplitude and the phase, through the representation's samples on the same grid.
  Build those splines from Part 3's option (d), as production's WKB consumers build them
  (`TkSourceFunctions._build_WKB`, `GkSourcePolicyData`'s amplitude and phase splines), and
  evaluate $T$, $dT/dz$ and $G$ from them at the same off-node points.
- **Reading:** the same error against the same reference, per interval and worst per $k$.

**Beside both:**
- **the cost** on the numerical side: the extra source-grid samples of $T$ per $k$, and the extra
  numerical $G$ solves per $k$, between today's stop and the one at $e^5$;
- **today's hand-over**, read the same way over its own last few intervals, as the baseline: that
  is what D1 and `[06-source-spline-residual-vs-handover]` describe.

The product $f$ that `QuadSource` integrates is built downstream from these; this prompt reads $T$,
$dT/dz$ and $G$ and says so. It does not run a `QuadSource` integral over the band.

### 2.7 The readings fixed before the runs

Write `docs/handover/hybrid-breakpoints/terms.md` **after the controls C1–C3 hold and before any
Part 1, 2, 3 or 4 run.** It must say, in advance:
- **The tolerances, band and phase target:** prompt 18's (`terms.md` §2), unless there is a stated
  reason not to. **The numerical bar:** 10× the numerical solution's own measured error, as prompt 18.
- **The re-match's convention:** which side is matched from which, and where it is anchored.
- **R3's window rule**, $W$ for Part 2, and for Part 4 the $e^5$ stop window, the $G$ subset of $k$
  and its response redshifts.
- **What reading would count as each of the following:**
  - **"R$i$ reproduces the numerical solution across a declared point"**: Part 1 reading 1 within the
    bar at every affected cell, both sectors, every $n$;
  - **"R2 is available"**: every R2 segment accepted under the stricter test, at every affected cell;
  - **"The ripple costs Levin nothing"**: Part 2's R1 error within the reference's stated error and
    Levin's tolerance, and its work within a stated factor of the baseline's;
  - **"The re-match removes the across-depth difference"**: Part 3 reading 2 within the phase target
    for $R$, and within $B$ for $\alpha$ and `dlnM_dz`;
  - **"Option (d) reproduces the numerical solution"**: Part 3 reading 1 within the bar at all 50 $k$,
    both models, both sectors, $n = 5$;
  - **"R3's numerical-side cost"**: Part 1's phase per interval at the moved stop, against today's
    and against $e^5$'s (prompt 17's agent: about 2 rad for $T$, 3.4 for $G$);
  - **"A null break point costs nothing"**: C3;
  - **"No break point is hard-coded"**: §2.2 and the review's grep;
  - **"Option (d) hands the consumers a smaller error than a hand-over at $e^5$"**: Part 4's worst
    off-node error for (d) below the splines' at every $k$ read, for $T$, $dT/dz$ and $G$.
- **Which reading answers which of Q1–Q8 (§0.1)**, restated against the definitions above.

These are readings, not pass marks. No threshold is set on cost; cost is reported as ratios.
Nothing in `terms.md` is changed after a run, apart from the one addendum of §2.5. A later thought
goes in the log as a dated addendum.

---

## 3. What to report

In `docs/handover/HYBRID-BREAKPOINTS.md`, written for a reader who has not seen this prompt.

**§1 is the answers**, before anything else, and is written last:
- **Q1–Q8 of §0.1, in order.** Each answer opens with a direct statement — yes, no, or which, and how
  many of how many — then gives the number that supports it and the section that holds the detail.
  Two to five sentences each.
- **The side-by-side table** of §0.1: option (d) against the hand-over at $e^5$ with (b)+(c).
- **One sentence** saying that the choice between them is the user's, and that nothing here
  recommends one.

Then the detail:
2. **The question,** in plain terms: what option (d) is, what prompt 18 left open, and what R1, R2
   and R3 each do at a break point.
3. **How break points reach the solvers:** declared by the cosmology, passed as a list, never a
   literal; and C3.
4. **The copies and the controls.**
5. **Part 1:** per treatment, the numerical check at every affected cell, the re-matched constants,
   the ripple and the cost. Where R2 was unavailable, and why. R3's cost on the numerical side.
6. **Part 2:** Levin's error and work with the ripple, without it, and with no break point.
7. **Part 3:** option (d) whole on both backgrounds: the numerical check, the across-depth
   difference, the repair's size and the cost.
8. **Part 4:** the off-node error handed to consumers in the band, for both designs and today's
   hand-over, against phase per interval; and the numerical-side cost of a hand-over at $e^5$.
9. **Each of `terms.md`'s readings, stated as it came out,** with no recommendation.

---

## 4. Acceptance

1. The Gate holds.
2. **The copies are byte-identical** to prompt 18's scripts, and C1, C2 and C3 hold.
3. **`terms.md` predates every Part 1, 2, 3 and 4 output.** Its mtime and SHA-256 are in the log; so
   are the addendum's, which predates every Part 3 and Part 4 output and postdates every Part 1
   output.
4. **No break point is a literal** in any new script, and every solver function takes the points as
   an argument.
5. **Every reading is at every setting it names,** reported side by side.
6. **§1 of the document answers Q1–Q8,** each with a number traceable to an output of this prompt
   or a cited committed record, and the side-by-side table has no empty cell.
7. **Nothing outside the records changed.** `git diff --stat <dispatch SHA>` lists only
   `docs/handover/hybrid-breakpoints/`, `docs/handover/HYBRID-BREAKPOINTS.md` and the log. The new
   scripts are `black`-clean; the copies are left as they were.

---

## 5. Stop conditions, the log, the records

**Stop and ask if:**
- the Gate fails;
- any copy is not byte-identical, or C1, C2 or C3 does not hold;
- production's Levin call, or the numerical $T$ or $G$, cannot be run without Ray or a store;
- anything needs Ray, a store, the lock, or a change to a production or test file;
- a treatment cannot be written without naming a break point by its value;
- the runs together look like taking more than about three hours of wall time. Then propose a subset
  first. Part 3 and Part 4's numerical $G$ solves are the likeliest cost; prompt 18 ran Part 3's
  equivalent in 24 minutes over eight shards.

**The log:** `prompts/handover/logs/19-the-hybrid-at-the-break-points.md`, in the form of this
campaign's earlier logs. Every deviation is classified `STRUCTURALLY REQUIRED`,
`IMPLEMENTATION CHOICE` or `UNINTENDED DRIFT`.

**The records:**
- `docs/handover/hybrid-breakpoints/`, holding:
  - `scripts/`, with `from_18/` inside it;
  - `out/`, each output naming its script's SHA-256;
  - `terms.md` and `issues.md`;
- `docs/handover/HYBRID-BREAKPOINTS.md`.

**`issues.md`** holds what this prompt finds and does not act on. It proposes a narrowing, or a
closure where a reading supports one, of each of the three `[18-…]` issues and of `[17-kc-…]`, and of
`[14-…]` and `[16-…]` if Part 3 bears on them. The orchestrator opens, narrows and closes on the
board.

**The commit** is the orchestrator's, after review. It holds:
- the records and the log;
- the board's row and item for 19;
- the narrowings and closures, and anything `issues.md` opens;
- `docs/OPEN_ISSUES.md` to match, counted.
