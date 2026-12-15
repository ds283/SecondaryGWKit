# Prompt 19 — the readings, fixed before any Part 1, 2, 3 or 4 run

**Written** 2026-12-14, after the Gate, the copies (byte-identical to prompt 18's `scripts/`, with its `from_16/`
and `from_17/`) and the three controls held ([`out/c00_controls.txt`](out/c00_controls.txt): C1 37 of 37 lines and
C2 37 of 37 lines identical to prompt 18's records; C3 below), and **before any Part 1, 2, 3 or 4 run**. Nothing here
changes after such a run, apart from the one dated addendum of the prompt's §2.5 (§6 below), written after every
Part 1 output and before any Part 3 or 4 output. A later thought goes in the log,
[`prompts/handover/logs/19-the-hybrid-at-the-break-points.md`](../../../prompts/handover/logs/19-the-hybrid-at-the-break-points.md),
as a dated addendum. The prompt is
[`prompts/handover/19-the-hybrid-at-the-break-points.md`](../../../prompts/handover/19-the-hybrid-at-the-break-points.md).

These are **readings, not pass marks**. Each is reported as it comes out. None is a threshold on cost.

**Disclosure.** One Part 1 trial (`p1_treatments.py` on one cell) was started by mistake before this file, while C2
was running. It was stopped about 40 s in, inside the per-$k$ set-up (production's numerical runs), before it
printed or wrote anything; its log was deleted unread. No reading defined below was taken.

**C3, as it came out** ([`out/c00_controls.txt`](out/c00_controls.txt)): on prompt 16's stand-in $T$, $w = 2/9$,
one synthetic point halfway in $t$ between $x(e^3)$ and $x(e^5)$, at all eight settings:
- every reading agrees with and without the point to well inside the setting's band $B$: the representation
  differs by at most $1.5\times10^{-12}$ of its envelope, against $B \ge 10^{-10}$;
- **R1** (one $\alpha$ carried across, the two sides read at $u \pm 10^{-12}$): the re-matched $B$, less the
  standoff's own $\tfrac12\Delta H/H$ between $u - 10^{-12}$ and $u + 10^{-12}$ ($-1.8\times10^{-12}$ on this
  stand-in), equals the un-re-matched one to $1.3\times10^{-14}$, and $\delta$ to $3.2\times10^{-14}$ rad;
- **R2** and the **re-match below a junction**, where the two sides are two separate $K_c$ solves: $B$ and $\delta$
  agree to $5$–$7\times10^{-13}$, which is the two solves' own difference in $\alpha$ at the point,
  $1.6$–$1.8\times10^{-12}$, carried through the match;
- R2's upper $K_c$ (53.4 rad) is accepted at all eight settings, but fails the stricter test at degree 32.

## 1. What is solved

### 1.1 The hybrid, and where break points come from

- **The hybrid is prompt 18's** ([`../hybrid-phase/terms.md`](../hybrid-phase/terms.md) §1): $K_c$ below the
  junction, with prompt 17's partition, cut at every declared point; $K$ above it, from the junction up to
  $z_{e2}$; the junction $z_{en}$, $n = 4, 5, 6$, with the per-$k$ rule at $\Lambda_j = 150$ rad. The eight
  settings and the reference setting (24, $10^{-11}$, $10^{-11}$) are prompt 18's.
- **$K$ crosses a point by prompt 18's variant "c"** (its `terms.md` §1.4): $y$ moved so that $\alpha$ is
  continuous, $p$ moved by $-\Delta a_t$, $R$ unchanged. That is the copy's own `restart_state(…, "continuous")`.
  $K$ stops at every point of kind `all`.
- **Break points.** The harnesses, and only they, call
  `ComputeTargets.BackgroundModel._cosmology_break_points(cosmology, z_lo, z_hi, kind=…)`, for kind `all` and kind
  `discontinuity`. They assert that kind `all` is the list prompt 18's `k_setup` read, and hand the points, in
  $t = \ln(1+z)$, to every solver function as a list (`bp_rep`'s `Rep`, `segments`, `solve_upper`; the copies'
  `run_K`, `k_segments`, `own_segments`). No new script holds a break point as a number.
- **The re-match is applied at every point of kind `all`** between the representation's anchor and the bottom of
  what is read, in $K$'s band and below the junction alike. Readings are reported apart for points of kind
  `discontinuity` and for the rest (kinks).

### 1.2 The representation, and the re-match's convention

- **The form is production's,** as prompt 18 read it (`p2_hybrid.represent`):
  $T = B\sqrt{H_a/H}\,\omega^{-1/2}\,[e^{F.{\rm delta}(z_a, z)}]\sin(\phi + \delta)$, with
  $\phi = -[k\,x_s.{\rm delta}(z_a, z) + R(t_a) - R(t)]$, zero at the anchor $z_a$ ($G$: no $e^F$). $\omega$ and
  $d\ln\omega/dz$ come from the state $(y, p)$; $d\ln M/dz$ is prompt 18's `reading`'s.
- **Piece 0 is matched at the numerical stop** by production's formula (the copy's `p2_backgrounds.match`), from
  the numerical $(T, T')$ there. The numerical solution is the truth above every point below the stop.
- **At each declared point $u$ below the stop, the piece above is matched onto the piece below:**
  - $T$ and $T'$ are taken from the piece above, at the point. Its state $(y, p, R)$ and the upper side's
    background ($H$, $\epsilon$, $c_s^2$, $Q$'s leading part) are read at $u + 10^{-12}$. Its phase, its friction
    integral and $1 + z$ are taken at $u$ itself.
  - Production's matching formula is applied on the lower side: $\epsilon$ and $c_s^2$ read at $u - 10^{-12}$;
    $\omega$ and $d\ln\omega/dz$ from the lower side's state at $u - 10^{-12}$, with $\alpha$ converted at
    $1 + z(u)$.
  - The piece below is anchored at $u$: $H_a = H(u - 10^{-12})$, $R(t_a) = R(u - 10^{-12})$.
  - So the representation is continuous in $T$ and $T'$ at $u$, by construction.
  - The $10^{-12}$ is production's `BREAK_POINT_STANDOFF`, read from `numeric_with_phase_cut`.
- **The re-matched constants are reported as:**
  - $B'/B_{\rm equiv} - 1$, where $B_{\rm equiv} = B\sqrt{H_a/H(u - 10^{-12})}\,[e^{F.{\rm delta}(z_a, z(u))}]$ is
    what the un-re-matched representation carries below $u$;
  - $\delta' - (\phi_{\rm above}(u) + \delta)$, reduced to $(-\pi, \pi]$;
  - beside them $\tfrac12\Delta H/H = \tfrac12[H(u - 10^{-12})/H(u + 10^{-12}) - 1]$, and the jumps in $\alpha$, in
    $p/(2\alpha)$ and in $\epsilon$, lower side less upper.
- **"Re-match removed"** (for the readings that compare): the same representation with the constants carried on
  unchanged across every point, prompt 18's.

### 1.3 The three treatments in $K$'s band

**$K$'s band** is $t_j < u < t({\rm numerical\ stop})$, with the production-tolerance stop. **$u_{\rm low}$** is the
lowest declared point in it.

- **R1, carry and re-match.** $K$ from the junction to $z_{e2}$, crossing every point by variant "c". The
  representation is re-matched at every point (§1.2).
- **R2, re-select and re-match.**
  - $K$ runs from the junction up to $u_{\rm low} - 10^{-12}$ only.
  - $K_c$ is solved on $[u_{\rm low} + 10^{-12}, t(z_{e2})]$ with prompt 17's partition (one interval per decade
    of $x$, uniform in $t$, bisected to 6 levels, cut at any point inside), at both degrees and both tolerances.
    Above $u_{\rm low}$, $\alpha$, $p$ and $R$ are that solution's.
  - **R2 is available for a cell** when, at all four $K_c$ settings, every interval is accepted and the stricter
    test holds: accepted condition numbers $\le 10^4$, and no halved attempt spans under 30 rad.
  - Otherwise it is recorded unavailable, with the segment's span $2[x(u_{\rm low}) - x(z_{e2})]$ in rad and the
    failing intervals. Where intervals are accepted but the test fails, the readings are still taken and marked.
  - For each unavailable cell, the same $K_c$ with its top at $z_{e1}$ is recorded once, at the four settings.
- **R3, hand over below it.**
  - **The window rule:** production's numerical $T$ (and $G$) is re-run with its stop-search window begun at
    $\min(z_{e3}, z_{\rm init}, z(u_{\rm low} - 10^{-12}))$, and ended at $z_{e6}$ as today. The stop is the first
    maximum below that, so it falls below $u_{\rm low} - 10^{-12}$. Everything else is `p2_hybrid.numeric_run`.
  - Below the new stop, the hybrid is prompt 18's, with the junction rule unchanged. $K$ runs from the junction up
    to the new stop and crosses nothing; where the new stop is below the junction, there is no $K$.
  - **Its cost on the numerical side**, from the geometry: the phase across the source-grid interval holding the
    stop, $\Delta x_T$ ($T$) or $\Delta x_G$ ($G$), at the new stop and at today's; and the number of source-grid
    nodes between the two stops (the extra samples).

### 1.4 The cells

- **Part 1:** QCD; both sectors; $n$ = 4, 5, 6; every $k$ with a declared point in $K$'s band. The cells with a
  point between $z_{e6}$ and the junction ($K_c$'s part of the window) are listed beside them, from the same
  census.
- **Part 3:** LambdaCDM and QCD, all 50 $k$, both sectors, $n$ = 4, 5, 6, at (24, $10^{-11}$, $10^{-11}$) and
  (32, $10^{-10}$, $10^{-10}$).

## 2. Tolerances, band, phase target and the numerical bar

All are prompt 18's ([`../hybrid-phase/terms.md`](../hybrid-phase/terms.md) §2), with no change:
- tolerances $10^{-10}$ and $10^{-11}$;
- band $B = 10\times\max(K_c\ {\rm tol}, K\ {\rm tol})$;
- phase target $10^{-9}$ rad;
- the numerical $T$ and $G$, their three levels and their own error;
- **the bar:** $\max|T_{\rm rep} - T_{\rm num}|/{\rm env} \le 10\times$ the numerical solution's own error, over
  every source-grid sample from the stop down to $z_{e6}$. It is read at production's tolerances, and the tight
  level is reported beside it. The envelope is the representation's amplitude at the sample. For R3, the stop and
  the own error are the re-run's.

## 3. The measurements

### 3.1 Part 1

Per affected cell, treatment and setting:
1. **The numerical check:** the bar of §2, at both levels, each matched at its own stop. Also the ratio to the
   own error.
2. **The re-matched constants** at every point re-matched (§1.2), with the point's kind and whether it lies in
   $K$'s band or in $K_c$'s part of the window.
3. **The ripple** between $u_{\rm low} + 10^{-12}$ and the numerical stop.
   - **R1:** prompt 18's self-fit (`hybrid.fit_2theta`: Chebyshev degree 20 in $t$ plus $\cos2\theta$,
     $\sin2\theta$) on $K$'s accepted step ends, of $y$ (the relative ripple in $\alpha$) and of
     $d\ln M/dz$ over its scale. $M$'s ripple is half of $\alpha$'s.
   - Beside it, where R2's upper $K_c$ has no failed interval at that setting: the fit of the difference from it
     (degree 4 plus the same two columns, prompt 18's log addendum 1), and the amplitude the jump predicts,
     $\sqrt{\Delta y^2 + (\Delta p/2\alpha)^2}$ at $u_{\rm low} + 10^{-12}$.
   - **R2:** the same self-fit, on 400 points of its upper $K_c$ uniform in $t$.
   - The window's cycles beside each; a fit over less than about one cycle is degenerate, as prompt 18 found.
4. **Self-convergence:** for readings 1–3, the largest difference of any of the eight settings from the reference
   setting.
5. **The cost:** wall time (best of three at degree 24, one at 32, from runs with no reading stops) and $Q$
   evaluations, of $K_c$ below the junction, R2's upper $K_c$ and $K$ apart, as ratios against prompt 18's same cell
   and setting (`p2_hybrid_shard*of8.json`). Prompt 18's walls were taken under eight-way load; $Q$-evaluation
   ratios are the robust ones.

### 3.2 Part 2

- **The cells:** every Part 1 cell, at the reference setting.
- **The window:** $[u_{\rm low}, t_{\rm stop}]$ in $t$.
- **The integral:** $I = \int W(z)\,T_{\rm rep}(z)\,dz$ with $W(z) = 1/[(1+z)\,\Delta t]$, $\Delta t$ the window's
  width in $t$. So $I = \Delta t^{-1}\int T_{\rm rep}\,dt$, the mean of $T_{\rm rep}$ over the window in $t$.
- **Levin, as production calls it** for a `QuadSourceIntegral` (`phase_group_Levin_integral`):
  - `adaptive_levin_sincos(x_span, [f_sin, f_cos], theta={"theta", "theta_mod_2pi", "theta_deriv"}, atol, rtol,
    chebyshev_order=24)`, in $x = \ln(1+z)$;
  - `atol` = `DEFAULT_QUADRATURE_ATOL` and `rtol` = `DEFAULT_QUADRATURE_RTOL` (`config/defaults.py`), no knots;
  - with $\theta$ = the piece's $\phi$, $\theta'$ = $\alpha$ from the state;
  - $f_{\sin} = W\,(1+z)\,A\cos\delta$ and $f_{\cos} = W\,(1+z)\,A\sin\delta$, where
    $A = B\sqrt{H_a/H}\,\omega^{-1/2}[e^F]$ is the representation's amplitude.
- **The state as a function.** $\theta$ and $A$ need the state at any $t$:
  - **R1:** quintic interpolating splines in $t$ of $K$'s $y$, $p$ and $R$ through its accepted step ends, per
    $K$ segment;
  - **R2:** the upper $K_c$'s own Chebyshev solution;
  - **the baseline:** the representation below the point (the re-matched lower piece, the same for R1 and R2),
    on the window $[u_{\rm low} - \Delta t, u_{\rm low}]$, of the same length in $t$ and with no declared point
    in it. It uses $K$'s splines above the junction and $K_c$'s solution below.
- **The reference:** the same callables, integrated by Gauss–Legendre on panels split at every $\pi$ of $\phi$, at
  orders 16 and 24. Its stated error is the difference between the two.
- **Readings:** Levin's value against the reference ($|{\rm Levin} - {\rm ref}|$, absolute and over $|{\rm ref}|$),
  its reported `abserr`, and its work. The work is the number of subintervals (`num_regions`), subregion solves
  (`evaluations`), and evaluations of $f_{\sin}$ and $f_{\cos}$ (counted). All three are given for R1, for R2
  where it is available, and for the baseline, with the window's cycles beside each.

### 3.3 Part 3

- **The design:** prompt 18's junction and per-$k$ rule, $K_c$ below the junction, $K$ above it. The re-match is
  applied at every declared point from the stop down (§1.2). In $K$'s band, Part 3 uses the treatment written in
  the addendum (§6).
- **The settings:** (24, $10^{-11}$, $10^{-11}$) and (32, $10^{-10}$, $10^{-10}$). The cells are those of §1.4.
- **$K$'s stops are prompt 18's:** its reading points and the samples of both levels, so that a cell with no
  declared point is computed exactly as prompt 18 computed it.
- **The readings, per cell:**
  1. **the numerical check**, as §3.1 reading 1;
  2. **across junction depths**, between $n$ = 4, 5, 6 at each setting: $\alpha$ and $d\ln M/dz$ at the stop, and
     $R$ anchored at the stop, $R(t) - R(t_{\rm stop})$, read at each declared point (lower side), at $z_{\rm eq}$
     and at $z = 0.1$. Beside it, the representation's own phase from the stop,
     $R_{\rm eff}(t) = [R(t) - R(t_{\rm stop})] + \sum(\delta' - \phi_{\rm above} - \delta)$ over the points
     re-matched between them: the phase the representation actually carries. Both are compared with prompt 18's
     $2.1\times10^{-4}$ rad ($T$) and $1.4\times10^{-5}$ ($G$) on QCD;
  3. **the re-matched constants** at every point below the junction, as §3.1 reading 2;
  4. **the repair's size,** as prompt 18 §2.4 reading 6 (`p2_hybrid.repair`): $|R_{\rm eff}.{\rm delta} -
     \rho.{\rm delta}|$, $|M_h/M_{\rm prod} - 1|$ with $M_h$ the re-matched amplitude, and the $d\ln M/dz$
     difference, at the stop, the declared points, $z_{\rm eq}$ and $z = 0.1$. Classed as prompt 17: material
     $\ge 10^{-6}$, negligible $\le 10^{-8}$, below `TLG`'s scale between;
  5. **the cells where $K_c$ spans a kink inside the check window**, found from the declaration: a point of kind
     `all` but not `discontinuity`, with $z_{e6} < z < z_j$. They are read at the tight level as well;
  6. **the cost:** $K_c$ and $K$ wall time and $Q$ evaluations, as ratios against production's
     `cached_phase_residual` (best of three, cache cleared, as prompt 18) and against prompt 18's clean $K_c$
     from $z_{e3}$ (read from its JSON).
- **The fourth control (LambdaCDM).** For every LambdaCDM cell at both settings, Part 3's line is compared with
  prompt 18's line for the same cell and setting, to the last printed digit. That covers the $K_c$ and $K$
  summary, the readings at every point, and the $T$/$G$ check's worst error, own error and sample count.

### 3.4 Part 4

**The band:** from the hand-over at $e^5$ up to today's numerical stop. For $T$ that is $T$'s production-tolerance
stop; for $G$ it is prompt 17's estimated stop, $x_G(e^3) + 2\pi$.

**The hand-over at $e^5$ with (b)+(c): its stop window.**
- **The window begins at $z(t_j)$ for $n = 5$,** with $t_j$ given by prompt 18's per-$k$ rule (`p2_hybrid.junction`;
  that rule is prompt 17's rule (b)). That is $z_{e5}$, or just below a declared point less than 150 rad below
  $z_{e5}$.
- The window ends at $z_{e6}$, as today.

**$T$, all 50 $k$, both models.**
- Production's numerical $T$ at production's tolerances, with that window (`numeric_run_window`), sampled on the
  source grid.
- **The consumer's splines are `TkSourceFunctions._build_numeric`'s:** `make_interp_spline` in $\ln(1+z)$ through
  $T$, and separately through the stored $dT/dz$. They run over every sample from $z_{\rm init}$ down to the
  switch node (the first node below the stop) and the `HANDOVER_OVERLAP_NODES` = 2 nodes below it.
- **The intervals read:** every source-grid interval from the switch node up to today's stop.
- **Today's hand-over, the baseline:** the same splines from today's production run, read over the 5 intervals
  above its own switch node.

**$G$, a subset.**
- **The $k$:** indices 0, 10, 22, 30, 40 and 49 of production's 50, that is $k = 1.0\times10^5$,
  $5.12\times10^5$, $3.64\times10^6$, $1.35\times10^7$, $6.89\times10^7$ and $3\times10^8$, on both models. On QCD,
  index 22 is a cell whose junction prompt 18 moved, and index 40 has a declared point in $K$'s band for $G$ at
  $n = 5$ (prompt 18's §5.3); which Part 1 cells they are is read from Part 1's census.
- **One response per $k$:** $z_R$ = the largest source-grid node at or below the band's bottom.
- **The solves:** for each source node $z_s$ in the band (and the 4 nodes above its top, so that the spline does
  not end there), production's numerical $G$ is solved from $z_s$ down to $z_R$. It uses `GkNumericIntegration`'s
  right-hand side, initial data (0, 1), break-point kind and tolerances, through `numeric_with_phase_cut` in
  plain (not "stop") mode, sampled at $z_R$.
- **The consumer's spline is `GkSourcePolicyData`'s:** `make_interp_spline` in $\ln(1+z_s)$ through
  $G(z_R; z_s)$.
- **Today's hand-over, the baseline:** the same spline over today's numerical sources, which begin at $z_{e4}$
  (`main.py` solves a numerical $G$ only for $z_s \ge z_{e4}$), read over the 5 intervals above the lowest source,
  with the same $z_R$.

**The reference.**
- The same numerical solutions at the tight level, sampled **off the nodes**: at the midpoint in $\ln(1+z)$ of
  every interval read, and at its two quarter points.
- For $T$, one tight re-run whose sample list holds those points. Its values there are the solver's own dense
  output, the same mechanism that gives production its node values, and not a spline of node values.
- For $G$, one tight solve per off-node source.
- The own error of each design's node values, production's against tight, is reported beside.

**Option (d) in the same band, consumed the same way** (from Part 3, $n = 5$, the reference setting, the
treatment of §6, with an extra $K$ run stopped at every node and off-node point of the band):
- **$T$.** The consumer's spline is production's `PrimitivePhase` construction: a cubic `make_interp_spline` in
  $\ln(1+z)$ of $\varphi = \Theta + k\,x_s.{\rm delta}(z_s, z)$, with $\Theta$ the representation's total phase.
  Since $\omega$ is not in closed form under (d), the amplitude $A$ (with $B$) and $d\ln M/dz$ are cubic splines
  through the same node samples. $\omega$ is $k\,c_s/H + \varphi'$ from the phase spline, as
  `PrimitivePhase.theta_deriv` forms it. Then $T = A\sin\Theta$ and $dT/dz = A(d\ln M/dz\,\sin\Theta +
  \omega\cos\Theta)$.
- **$G$.** For each source node $z_s$, the representation is matched at the source to (0, 1), re-matched at
  every declared point between $z_s$ and $z_R$, and read at $z_R$. It is consumed as `GkSourcePolicyData` consumes
  it: cubic `make_interp_spline`s in $\ln(1+z_s)$ of the amplitude $B\sqrt{H_a/H_R}/\sqrt{\omega_R}$ and of
  $\varphi_G = \Theta + k\,\tau.{\rm delta}(z_s, z_R)$, with $G = A\sin(-k\,\tau.{\rm delta}(z_s, z_R) +
  \varphi_G)$.
- **Every spline under (d) is split at every declared point** inside its range, as production's background splines
  are split (`build_stored_sample_spline`).
- The representation's own value at the off-node points, from the extra $K$ run, is reported beside the spline's.

**The readings, per model, sector and $k$:**
- per interval, $|{\rm consumer} - {\rm reference}|/{\rm envelope}$ for $T$, $dT/dz$ and $G$, against the
  interval's phase ($\Delta x_T$ or $\Delta x_G$);
- the worst over the band, for each design and for today's baseline;
- the envelope is option (d)'s amplitude at the point (for $dT/dz$, times $\omega$), the same for every design.

**The cost on the numerical side**, per $k$:
- the extra source-grid samples of $T$ between today's stop and the $e^5$ stop;
- the extra numerical $G$ solves: the band's source nodes, and of those, the ones below $z_{e4}$, which today
  are pure WKB;
- the phase per grid interval at the $e^5$ stop.

## 4. What each reading would count as

1. **"R$i$ reproduces the numerical solution across a declared point":** Part 1 reading 1 within the bar, at
   production's tolerances, at the reference setting, at every affected cell, both sectors, every $n$. Counts are
   given per treatment, sector and $n$, with the worst ratio and the $k$ where it fails.
2. **"R2 is available":** §1.3's availability at every affected cell. Counts are given.
3. **"The ripple costs Levin nothing":** at every Part 2 cell, R1's Levin error is within the reference's stated
   error plus `rtol`$\,|I|$ (Levin's tolerance), and its subintervals and $f$ evaluations are within a factor 2 of
   the baseline's.
4. **"The re-match removes the across-depth difference":** at the reference setting, Part 3 reading 2's largest
   difference across $n$ is within the phase target ($10^{-9}$ rad) in $R$, and within $B$ ($10^{-10}$) in $\alpha$
   and in $d\ln M/dz$ at the stop, at every $k$ of both models and sectors. Reported for $R$ and for $R_{\rm eff}$.
5. **"Option (d) reproduces the numerical solution":** Part 3 reading 1 within the bar at all 50 $k$, both models,
   both sectors, $n = 5$, at the reference setting. Counts are given per model and sector, at every $n$ and both
   settings.
6. **"R3's numerical-side cost":** Part 1's $\Delta x$ per interval at the moved stop, set beside today's and
   beside the $e^5$ hand-over's (prompt 17's agent: about 2 rad for $T$ and 3.4 for $G$; Part 4 measures it).
7. **"A null break point costs nothing":** C3 (above).
8. **"No break point is hard-coded":** §1.1, and the review's grep of every new script.
9. **"Option (d) hands the consumers a smaller error than a hand-over at $e^5$":** Part 4's worst off-node error
   for (d) is below the $e^5$ splines' at every $k$ read, for $T$, $dT/dz$ and $G$. Counts are given.

## 5. Which reading answers which question (prompt §0.1)

| Q | answered by |
|---|---|
| Q1 | §4 reading 1, per treatment, sector and $n$ |
| Q2 | Part 1 readings 1 and 2: the re-matched $B'/B_{\rm equiv} - 1$ against $\tfrac12\Delta H/H$ at points of kind `discontinuity`, and R1's check against prompt 18's variant "c" error ($6.88$–$6.89\times10^{-5}$) at the same cells |
| Q3 | §4 reading 2, with each unavailable cell's span and the $z_{e1}$ top beside it |
| Q4 | §4 reading 3: Part 2's errors and work, with ratios to the baseline |
| Q5 | §4 readings 5 and 4 |
| Q6 | Part 4's worst off-node error per model, sector and $k$, for (d), for the $e^5$ hand-over and for today's, with the phase per interval |
| Q7 | Part 1 reading 5 (and R3's geometry); Part 3 reading 6; Part 4's cost |
| Q8 | every reading above that does not come out as its definition reads, and `issues.md` |

## 6. Addendum (the prompt's §2.5): the treatment Part 3 uses in $K$'s band

**Dated addendum, 2026-12-14, written after every Part 1 output** (`out/p1_treatments_shard{0..6}of7.*`, run
22:32–22:52 UTC) **and before any Part 3 or 4 output.**

**Part 3 uses R1: carry $\alpha$ continuously across every point in $K$'s band (prompt 18's variant "c"), and re-match
the representation at every declared point (§1.2).** Part 4's option (d) is the same.

**Why, from Part 1** ([`out/p5_readings_part1.txt`](out/p5_readings_part1.txt), the reference setting unless stated):
- **R1 is the only treatment that is defined, and reproduces the numerical solution, in every affected cell.**
  - R1 is within the bar in 163 of 163 cells, and in 1,304 of 1,304 (cell, setting) checks, worst ratio 1.3.
  - **R2** is available (every interval accepted and the stricter test held, at all four $K_c$ settings) in 12 of
    the 163 cells: none for $T$, 3, 3 and 6 for $G$ at $n$ = 4, 5, 6. Its upper $K_c$ has failed intervals at
    (24, $10^{-11}$) in 73 cells. Where it can be read there (every interval accepted), it is within the bar except
    at $k = 2.5478\times10^8$ ($T$, each $n$), where it is 423 times the own error.
  - **R3** is undefined in 3 cells (the point lies below $z_{e6}$), and is within the bar in the other 160. It moves
    the numerical stop: the phase per source-grid interval at the moved stop rises to 1.6 rad ($T$) and 4.1 rad
    ($G$), from at most 0.36 and 0.56 today, with 22–213 extra samples.
- **The rule:** the treatment defined in every affected cell, reproducing the numerical solution in every one, with
  no change to the numerical side. Only R1 meets all three.

Part 3's script, `p3_option_d.py`, sets `TREATMENT = "R1"`. That is `hybrid.run_K`'s `restart="continuous"` at
every point $K$ crosses.
