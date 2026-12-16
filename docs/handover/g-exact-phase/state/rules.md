# Prompt 23 — the rules, fixed before any script reads prompt 19's numbers

**Written:** 2026-12-16, in the worktree `../SecondaryGWKit-handover-23` at the dispatch SHA `8492f61b0`, before any
script of `docs/handover/g-exact-phase/scripts/` existed, before any process of this prompt opened
`docs/handover/hybrid-breakpoints/out/p4_consumers_shard{0..4}of5.json` or `p3_option_d_shard*`, and before any
production file or harness file changed. Its mtime and SHA-256 are in the log
(`prompts/handover/logs/23-the-greens-function-on-the-exact-phase.md`). It is not edited after the first such read; a
change would be a new dated section at the end.

**Words.** "Part 4" is prompt 19's `p4_consumers.py` `G_part` (and `T_part` where $T$ is named); "Part 3" is
`p3_option_d.py`'s $G$ sector, with its numerical $G$ from `from_18/p2_hybrid.py`'s `numeric_run`. "The shards" are
Part 4's five JSON outputs; Part 4's $G$ cells are its 12, the $k$ indices `G_K_INDICES = (0, 10, 22, 30, 40, 49)` of
`p2_backgrounds.K_INV_MPC` in both models. "The harness" is prompt 19's scripts in
`docs/handover/hybrid-breakpoints/scripts/`, imported read-only through `bp_common.py`; the only edits to it are §0's.
"A cell" is (model, $k$), $k$ one of `K_INV_MPC`'s 50, matched within a relative $10^{-3}$ as `p4_consumers.py` matches
it. $\sigma$ is `BREAK_POINT_STANDOFF`. Every declared point comes from
`_cosmology_break_points(cosmology, z_bot, z_hi, kind=BREAK_POINT_ALL)` (as `p1_treatments.declared` reads them), the
discontinuities from the same with `kind=BREAK_POINT_DISCONTINUITY`. "env" is a representation's envelope $|a|$ (the
amplitude) at the point read; $\omega$ the exact frequency there.

Every script clears the adapter's cache (`clear_exact_phase_cache`) between models and before each timed object
(prompt §0.1 item 5).

## 0. The harness change (prompt §0.1 item 6, §2.1 step 3)

Made after the "before" records of the amplitude splines (§7) and before Q4. In `p4_consumers.py`, `T_part`'s and
`G_part`'s amplitude columns, and in `t-exact-phase/scripts/te_common.py`, `T_part_d`'s, hold $\ln A$ in place of $A$, and
each `consumer_d` exponentiates the spline it reads, each with its reason in a comment. Nothing else changes, and no
copy splining $A$ itself is kept. The amplitudes are positive by construction (env $= |a|$, and the matching formula's
$B = \sqrt{\cdot} > 0$), so no sign is carried; §7 confirms it at every sample read. One $T$ cell and one $G$ cell of
Part 4 are re-run after the change (QCD $k = 1.3454\times10^7$ for $G$, the orchestrator's live control; QCD
$k = 2.1637\times10^8$ for $T$), and how far each moved from its shard's line is recorded.

## 1. Q4: the end arrangement in $z_s$ (prompt §2.1 step 4), before any production change

**The cells:** all 100 (both models, all 50 $k$), with the harness as §0 changed it.

**The construction**, per cell, line for line `G_part`'s: its band, $z_R$, `d_nodes` (the nodes of `src_e5_i`), the
off-node sources `offs_band` (the 0.25, 0.5, 0.75 points in $\log(1+z)$ of every band interval), `option_d`, `br.Bg`,
the reference `exact(z_s)` $=$ `br.Rep(bg, src, z_s, 0, 1, bps, so, t_R - 1e-9).at(z_R)`, `split_splines`, `consumer_d`'s
formulas. **One `Src` per cell**, `option_d` stopped exactly as Part 4 stopped it (`d_nodes`, the side samples, every
off-node source of band and baseline, and $z_R$), shared by the three arrangements, so that only the consumer's
samples differ between them. (Production's fixed stop set always holds the $\pm2\sigma$ stops, so this is also the
production case.)

**The three arrangements**, each with the amplitude splined as its logarithm (§0):
- **"unsplit"**: the samples are `d_nodes`, and one spline of each column runs across every point (`split_splines` with
  no cuts), as production splines today;
- **"pair"**: the samples are `d_nodes`, split at every declared point; each piece's spline is read up to the point by
  extrapolation from its last node (`split_splines`' own evaluation outside the nodes). A run of fewer than two nodes
  between two cuts has no spline: an off-node source there is "unrepresented" and scores $+\infty$;
- **"side"**: the samples are `d_nodes` plus `side_samples(bps, d_nodes[-1], d_nodes[0], so)`, split at every point: Part
  4 as it ran, but for §0's change.

**The measure** (the rule's): at every off-node source $z_s$ of every band interval,
$\lvert G_c(z_s) - G_{\rm Rep}(z_s)\rvert/{\rm env}_{\rm Rep}(z_s)$, with $G_{\rm Rep}$, env from `exact(z_s)`. An interval's
error is the largest over its three sources. **"Over the band"**: the largest over every band interval of every cell
of the model. **"Near a point"**: the largest over the band intervals that hold a declared point
($z_{\rm lo} < z(u) < z_{\rm hi}$) or are next to one that does (the band interval immediately above or below it in $z$).
A model with no such interval (LambdaCDM declares none) has no near-point figure, and that half of the test holds
trivially for it.

**Beside it, not in the rule:** on Part 4's 12 cells, each arrangement against the tight reference
($\lvert G_c - G_{\rm tight}\rvert/{\rm env}$, `G_part.read`'s score, with `ref` recomputed live as `G_part` computes it), per
model; and each arrangement's `d_exact` (the representation itself against the tight reference).

**The rule (prompt §2.1, not to be changed):** take **unsplit** if, for each model, its worst is no larger than
**side**'s at three significant figures (each rounded to three significant figures, then compared as numbers; a tie
counts as no larger; $+\infty$ is larger than every finite number), both over the band and near a point. Otherwise take
**pair** on the same test. Otherwise **side**. **If the verdict is side, the prompt stops** (prompt §5) and reports
the figures.

**Reported:** the worst per model with each arrangement, over the band and near a point; the ten cells where
unsplit/side and pair/side differ most (by the ratio of the cell's worst), with where the worst interval lies (§3's
locations).

**The seeded count.** For every cell, at Part 4's $z_R$: production seeds a source $z_s$ from the numerical run when
$z_s \ge \sqrt{z_{e3}z_{e4}}$ (`main.Gk_WKB_numeric_parent`). The count is of cells whose seeded $z_s$ range inside the
consumer's WKB range holds a declared point, reported twice:
- **(i)** up to Part 4's band top (the largest source of `src_e5_i`): the consumer Part 4 measured;
- **(ii)** up to the grid's largest node: production's whole seeded range at a $z_R$ below every numerical stop, since
  `main.py` computes a numerical $G$ for every source at or above $z_{e4}$, so every seeded source has a WKB value at
  such a $z_R$ and `assemble_GkSource_values`' primary WKB region runs to the top.

Each point found is listed with its kind and its $z$.

## 2. The bars of §2.8 (not to be loosened, ever)

Production against the harness at $10^{-9}$, in Q1 and Q2. **Basis** (prompt §2.8, prompt 22's unchanged): the
consumer is linear in the phase and the amplitude, and prompt 21 held the adapter to $10^{-9}$ of the harness in
$\alpha$, $p$, $R$ and $d\ln M/dz$. **A reading over its bar is a stop**, investigated to its arithmetic first.

| reading | quantity | bar |
|---|---|---|
| Q1 $G$ | $\lvert G_{\rm prod} - G_{\rm Rep}\rvert/{\rm env}_{\rm Rep}$ at every stored sample | $10^{-9}$ |
| Q1 $G'$ | $\lvert G'_{\rm prod} - G'_{\rm Rep}\rvert/({\rm env}_{\rm Rep}\,\omega_{\rm Rep})$ at every stored sample | $10^{-9}$ |
| Q1 pieces | $\lvert B_j^{\rm prod}/B_j^{\rm Rep} - 1\rvert$; $\lvert{\rm wrap}(\delta_j^{\rm prod} - \delta_j^{\rm Rep})\rvert$ rad; anchors $z_{a_j}$ identical in `float.hex`; the same number of pieces | $10^{-9}$; $10^{-9}$; identical |
| Q2 $G$ | $\lvert G_{\rm prod}(z_s) - G_{\rm d}(z_s)\rvert/{\rm env}$ at every off-node source of the band | $10^{-9}$ |

- $G_{\rm prod}$ at a stored sample is the stored `G_WKB`; $G'_{\rm prod}$ is
  $A\,(d\ln M/dz\,\sin\Theta + \omega\cos\Theta)$ with the stored amplitude $A$, $\omega$ and $\Theta$ (`theta_mod_2pi`), and
  $d\ln M/dz$ the adapter's reading at the sample's $z$ ($G$ stores no $d\ln M/dz$: prompt §0.1 item 7). It is also
  checked that the stored `G_WKB` equals $A\sin\Theta$ from the stored columns.
- $G_{\rm Rep}$, $G'_{\rm Rep}$, env and $\omega$ are `br.Rep`'s `at(z)` (its `eval_with`: $T$, $T'$, $|a|$, $\omega$).
- ${\rm wrap}$ is into $(-\pi, \pi]$. $G_{\rm d}$ is the changed `G_part`'s `consumer_d`; env is `exact(z_s)`'s.
- Differences from $\varphi$'s exact formation are expected far below the bars; their size is reported.

## 3. The reproduction's cells and comparison rules (Q1–Q3)

**Rep for Q1** is `br.Rep` built **to below the lowest stored sample** (so re-matched at every declared point production
re-matches at), on a `Src` from `p4_consumers.option_d` stopped at every stored sample and at the anchor. Its `Bg` is
given, through `Bg`'s own `lead_delta` hook, $k\,\tau.{\rm delta}(z_a, z)$ formed exactly and reduced modulo $2\pi$
exactly (`exact_leading_phase`, `reduce_exactly_mod_2pi`'s remainder), as prompt 22's rules §3 did for $T$: the harness's
own `k * float(tau.delta(z_a, z))` carries ${\rm ulp}(k\tau)$. Nothing else of `Rep` changes.

**(a) Seeded, all 100 cells.** Per cell, in one process:
1. Part 3's source: the largest grid node at or below horizon exit ($z_s$ = `numeric_run`'s `zs.max`), and production's
   numerical $G$ from it at the `prod` level (`p2h.NUM_LEVELS["G"]`), as `p2h.numeric_run` computes it: its stop
   $z_{\rm stop}$, $G$ and $G'$ there.
2. Production: `GkWKBIntegration` constructed as `main.py:2337-2381` constructs a seeded object — `z_source` the grid
   node, `numeric_serial` given, $z_{\rm init} = z_{\rm exit} - (z_{\rm exit} - z_{\rm stop})$, `G_init`, `Gprime_init`
   the stop's, `z_sample` the grid truncated at $z_s$ and then at $\min(z_{e3}, z_{\rm init})$ (`keep="lower"`) — then
   `compute()`'s task through its plain function and `store()` with a fake Ray.
3. Q1's table at every stored sample, and the pieces against `Rep`'s.

**(b) Pure WKB, and the consumer, on Part 4's 12 $G$ cells.** Per cell:
1. Part 4's inputs recomputed live as `G_part` computes them (the band, $z_R$, `d_nodes`, the off-node sources, the
   tight reference), and Part 4's option (d) in Q4's arrangement (`consumer_d`, its `exact`).
2. At every band source $z_s$ of `d_nodes` (and Q4's end samples where its arrangement has them), production's pure-WKB
   `GkWKBIntegration` (`z_source` the node, $G = 0$, $G' = 1$), sampled at every grid node $z$ with
   $z_R \le z < \min(z_s, z_{e3})$ (`main.py`'s response samples below the source, cut at $z_R$).
3. **Q1:** each against `Rep(…, 0, 1, …)` built as above, at every stored sample.
4. The values at $z_R$ assembled into a `GkSource` (`assemble_GkSource_values`, WKB only), and `GkSourcePolicyData`'s
   WKB functions built from it (type `"WKB"`, no crossover). On one cell per model ($k$ index 22 of QCD, whose band
   holds a declared point, and $k$ index 22 of LambdaCDM) the objects and the source also go through a store round
   trip (an in-memory schema built by `build_schema` from the real factories, as prompt 22's round trip): the functions
   built from the rows read back must equal the ones built in memory in every `float.hex` read here (`WKB_Gk`,
   `phase.theta_mod_2pi`, `phase.theta_deriv`, the amplitude, at every off-node source).
5. **Q2:** production's `WKB_Gk` against `consumer_d` at every off-node source of the band. Beside it, not barred:
   both against the tight reference, scored as `G_part.read` scores, per model, beside Part 4's (LambdaCDM
   $1.12\times10^{-7}$, QCD $1.41\times10^{-4}$).

**Q3**, at every declared point a stored object re-matched at (both kinds): the piece above's $G$, $G'$ at $u$ (its
state at $u + \sigma$, its phase and $1 + z$ at $u$) against the piece below's at $u$ (its state at $u - \sigma$), over
env and env$\cdot\omega$ of the piece above there; and $B_j/B_{\rm equiv} - 1 - \tfrac12\Delta H/H$, with $B_{\rm equiv}$
and $\tfrac12\Delta H/H$ formed as `Rep` forms `B_equiv` and `H_jump_half`, beside prompt 19's $-2.37\times10^{-9}$ at a
discontinuity in $K$'s band. Reported, not barred. Where $K_c$ solves, $\alpha$ itself changes across the point, so
the reading is not prompt 19's quantity there; it is reported beside `Rep`'s own.

**Locations** (as `p5_readings.py` Part 4 classifies an interval, and prompt 22's `te_common.location`): "holding one"
if a discontinuity lies strictly inside it, "above a discontinuity" if one lies at or below its bottom, else "below
every one". Beside each worst value: Part 3's or Part 4's own number for the cell, from the shards.

## 4. Q5: the constant-$w$ controls

- **The stand-in:** prompt 21's `ConstWModel` ($G$ sector), no declared point, at $w = 1/3, 2/9, 1/5, 1/9$.
- **The objects:** $z_R$ the grid's lowest node ($x = 1000$); a pure-WKB `GkWKBIntegration` at every grid node $z_s$
  with $8 \le x(z_s) < 1000$, sampled at every grid node $z$ with $z_R \le z < z_s$; `compute()`'s task and `store()` as
  in production; then `GkSourcePolicyData`'s WKB functions at $z_R$ from them.
- **The fit**, as prompt 16 and prompt 22's `q5_controls.py` (`fit_power_law`, powers 2, 4, 6), at prompt 16's 41
  points `FIT_X` (log-spaced $x = 1000$ to 10) inside the range read:
  - **the consumer's phase rate:** the relative error of $\lvert$`phase.theta_deriv`$(z_s)\rvert$ against the exact
    rate. At constant $w$, $G(z_R; z_s) \propto M_\nu(x_R)M_\nu(x_s)\sin(\phi_\nu(x_s) - \phi_\nu(x_R))$, so the exact rate
    in $z_s$ is the Bessel-modulus frequency at $z_s$, $\omega_{\rm exact}(z_s)$ (40-digit `mpmath`, prompt 22's
    `Reference` with $c = 1$ and $G$'s $\nu$). The leading term's derivative is the same closed form in both, so this
    is also the relative error of `theta_deriv` less the leading term's derivative, against the exact rate less it,
    over the exact rate;
  - **the stored exact $\omega$:** the relative error of the stored `omega` against $\omega_{\rm exact}(z)$ at every
    stored sample with $x$ in the same range.
- **The threshold: $\lvert c_2\rvert \le 5\times10^{-6}$ at every $w$**, for both. **Basis** (prompt §2.8, prompt 22's
  rules §4): the solver's own level is $10^{-11}$, far below what a $c_2$ fit resolves; prompt 16's $L_x$, which has no
  $x^{-2}$ term, fitted $\lvert c_2\rvert \le 1.1\times10^{-7}$ over this window; the rate's cubic-spline error of the
  residual is predicted at most $5.1\times10^{-7}\,x^{-2}$; the threshold is ten times that, rounded, and $1.1\times10^4$
  times below the smallest non-zero $(1-m^2)/(8m^2)$ of the four. Prompt 16's production figures beside it:
  $0.05499996$, $0.07031245$, $0.15624992$ at $2/9$, $1/5$, $1/9$.
- **If the threshold is not met at some $w$, that is a stop** (prompt §5).

## 5. Q6: nothing outside $G$ moves, but $T$'s amplitude spline

**(a) $T$'s stored values.** The sample is prompt 22's Q6 sample: QCD $k$ indices 22 and 47, LambdaCDM 47. Each a
`TkWKBIntegration` seeded at today's numerical stop as prompt 22's `te_prod.tk_object` builds it ("new" path),
compute and store (fake Ray), at the dispatch SHA and after. **Every value's every stored field, every piece's every
field (end samples included), and the object's fields, identical in `float.hex`** (integers by equality). The phase and
friction solver labels are recorded and are expected to differ (prompt §0.1 item 3): that is the one allowed difference.

**(b) $T$'s consumer.** On prompt 22's Q2 cells (all 100), `TkSourceFunctions` against the changed `te_common.T_part_d`
("side", as prompt 22's Q4 decided), at every off-node point of the band: $\lvert T - T_d\rvert/{\rm env}$ and
$\lvert T' - T'_d\rvert/({\rm env}\,\omega)$, **bar $10^{-9}$**; a reading over it is a stop. At the dispatch SHA the same
run compares the dispatch consumer with the dispatch `T_part_d` (it should reproduce prompt 22's Q2 figures).

**(c) $T$'s readings move only through $M$.** At every off-node point of the band of every cell of (b), before and
after: `phase.theta_mod_2pi`, `dlnM_dz` and `omega` identical in `float.hex`; and in each tree
`T_WKB` $=$ `M` $\cdot\sin\Theta$ and `dT_WKB_dz` $=$ `M`$\cdot(d\ln M/dz\,\sin\Theta + \omega\cos\Theta)$ exactly, so that `M`
is the only reading that moves.

**(d) The source grid**, both models, as `main.py` builds it (`ComputeTargets/tests/wkb_reference.source_grid`, which
drives `main.py`'s own `source_grid_spacing_profile` read with `ast`): every node identical in `float.hex`, before and
after.

**(e) The background:** both models as `p2_backgrounds.model_bundle` builds them: `tau`, `cs_tau`, `friction_F` at every
grid node and their `delta` between consecutive nodes, and `Hubble`, `epsilon`, `wBackground`, `wPerturbations` at every
grid node, identical in `float.hex`.

## 6. Q10: the cost

**The cells:** $k$ indices 0, 5, 11, 16, 22, 27, 33, 38, 44, 47, 49 of `K_INV_MPC`, both models (11 per model).

**Per cell, the objects:**
- **seeded:** Part 3's source (§3 (a)), with its numerical run at the `prod` level (outside the timing);
- **pure WKB:** the four grid nodes below $\sqrt{z_{e3}z_{e4}}$ that are the 1st, 11th, 21st and 31st below it,
  `z_sample` the grid nodes below each source and below $z_{e3}$ (`main.py`'s truncation).

**The timing**, per object, best of three, in one process per arm, the two arms run one straight after the other on the
laptop, the load noted:
- **today** (the dispatch SHA): the residual cache cleared before the first object of each $k$, then `compute()`'s task
  (`WKB_phase_function._function`) and `store()` (fake Ray);
- **the new:** the adapter's cache cleared before the first object of each $k$, then the same calls. The first object
  of each $k$ (which pays the solve) is reported apart from the rest. In each repetition the cache is cleared again
  before that $k$'s first object, so that every repetition pays the solve on the first;
- **a `GkSourcePolicyData` build** at Part 4's $z_R$ per $k$: pure-WKB objects at Part 4's `d_nodes`, sampled at $z_R$,
  assembled into a `GkSource`; the time of `_create_functions` (best of three), today's and the new.

**Reported:** per model, medians and ranges of wall per object (first-of-$k$ and the rest apart), and per build, and the
ratios new/today.

## 7. Q12: the amplitude's spline, both sectors, before and after

**Before** = at the dispatch SHA, with the harness as committed (§0 not yet made). **After** = at the final tree, with
§0 made.

**(a) The spline error at the log-midpoints** of consecutive samples, relative to the representation's own amplitude
there, beside $h^4p^4/384$ ($h$ the local step in $u$, $p$ the local $d\ln A/du$ from consecutive samples):
- **$T$**: prompt 22's `m_spline_error` measure of `TkSourceFunctions.M` (per piece, against
  $B_j\sqrt{H_a/H}\,\omega^{-1/2}e^{F}$ with $\omega$ read from the exact phase at the midpoint), on the four `ConstWModel`
  stand-ins ("from the switch node" range), and on all 100 of prompt 22's Q2 cells (in §5 (b)'s run);
- **$G$**, on Part 4's 12 cells: the consumer's amplitude spline at the log-midpoints of consecutive `d_samples` of each
  piece, against the representation's own env there (`exact(z_s)`). Before: `G_part`'s spline of $A$ (the harness as
  committed); after: production's `GkSourcePolicyData` amplitude. A cubic spline of $\ln A$ (before) and of $A$
  (after) on the same samples is reported beside each;
- **$G$**, on `ConstWModel` at the four $w$ (§4's objects and $z_R$): the amplitude at the sources,
  $A(z_s) = B(z_s)\sqrt{H(z_s)/H(z_R)}\,\omega(z_R)^{-1/2}$ with $B = \omega(z_s)^{-1/2}$ (the matching formula for
  $(0, 1)$), $\omega$ from the adapter; a cubic spline in $\log(1+z_s)$ of $A$ (before) and production's consumer (after),
  against the formula at the log-midpoints.

**(b) The consumer's worst error against the tight reference**, over the band and in its end intervals (the first and
last band interval of each cell):
- **$T$** and $dT/dz$ on prompt 22's Q2 cells (§5 (b)'s run): before beside prompt 22's (LambdaCDM $1.169\times10^{-7}$
  and $5.936\times10^{-8}$; QCD $1.457\times10^{-4}$ and $2.394\times10^{-4}$);
- **$G$** on Part 4's 12 cells: before, `G_part`'s `consumer_d` as committed, which must reproduce Part 4's per-cell
  `worst.d` (as `float` after the JSON round trip) in 12 of 12 cells — **the control of the live recomputation of
  Part 4's $G$ inputs**; a cell that does not is investigated to its arithmetic before anything that uses those inputs
  runs. After: production's consumer (Q2's run).

**(c) Whether $M$'s spline set LambdaCDM's $T$ figure:** the cell and interval of LambdaCDM's worst $T$ against the tight
reference, before and after, and what sets the worst after (the representation's own `d_exact`, the phase spline, or
the amplitude).

## 8. The Gate items of this prompt (prompt §1)

- **The domain:** every anchor of a production object built in Q1 (a) (each seeded object's $z_{\rm init}$), Q1 (b)
  (each band source of the 12 cells) and Q10, and every band source of the 100 cells of Q4, lies below $z_{e2}$ of its
  $k$, inside the adapter's domain $[t_{\rm bot}, t_{\rm top}]$; every $z_R$ and every response sample lies at or above
  its lower end. If one does not, stop.
- **The grids:** whether production's response samples are source-grid nodes, and so stops of the adapter's fixed set
  (or read from $K_c$ directly below the junction). The count of samples, and of anchors, read by a short integration.
