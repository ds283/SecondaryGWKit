# Prompt 22 — the rules, fixed before any script reads prompt 19's numbers

**Written:** 2026-12-15, in the worktree `../SecondaryGWKit-handover-22` at the dispatch SHA `261f53eb0`, before any
script of `docs/handover/t-exact-phase/scripts/` existed, before any process of this prompt opened
`docs/handover/hybrid-breakpoints/out/p4_consumers_shard{0..4}of5.json`, and before any production file changed. Its
mtime and SHA-256 are in the log (`prompts/handover/logs/22-the-transfer-function-on-the-exact-phase.md`). It is not
edited after the first such read; a change would be a new dated section at the end, and none is planned.

"Part 4" is prompt 19's `p4_consumers.py` `T_part`; "the shards" are its five JSON outputs (100 $T$ cells, 50 per
model). "The harness" is prompt 19's scripts under `docs/handover/hybrid-breakpoints/scripts/`, imported read-only
through `bp_common.py` (no copy is edited, no bytecode is written beside them). "A cell" is (model, $k$), $k$ one of
`p2_backgrounds.K_INV_MPC`'s 50, matched to a shard's key within a relative $10^{-3}$ as `p4_consumers.py` matches it.
$\sigma$ is `BREAK_POINT_STANDOFF`. Every cell's declared points come from
`_cosmology_break_points(cosmology, z_bot, z_hi, kind=BREAK_POINT_ALL)` (as `p1_treatments.declared` reads them).

## 1. Q4: the end samples (prompt §2.1), measured before any production change

**The cells:** all 100.

**The two arrangements**, each built from Part 4's `T_part` pieces exactly as `T_part` forms them (the band, the
off-node points, the tight reference `numeric_at(..., *lev["tight"])` from today's $z_{\rm init}$, `option_d`, `br.Bg`,
`br.Rep` to $t_{e6}$, `split_splines`, `consumer_d`'s formulas, and `read`'s error measures):
- **"side"**: as Part 4 ran it: `d_samples = d_nodes + side_samples(...)`, and the side samples among $K$'s stops;
- **"pair"**: `side_samples` removed, from `d_samples` and from $K$'s stops, so that each piece's spline ends at the
  source grid's last node before a point (the straddling pair, where the grid carries it). Nothing else changes.

**The measure**, as `T_part.read` scores `consumer_d`: at each off-node point $z$ of the band,
$\lvert T_c - T_{\rm ref}\rvert/{\rm env}$ and $\lvert T'_c - T'_{\rm ref}\rvert/({\rm env}\,\omega)$, with env and
$\omega$ from the arrangement's own `Rep` at $z$. "The worst" is the maximum over the band's intervals and every cell
of the model.

**The control.** The "side" arrangement's per-cell worst (`worst.d.T`, `worst.d.dT`) must equal the shard's, as
`float` after the JSON round trip, in all 100 cells. A cell that does not is investigated to its arithmetic before the
verdict is read; an unexplained difference is a stop.

**The rule (prompt §2.1, not to be changed):** the straddling pair is taken **only if**, for each model and for each of
$T$ and $dT/dz$, its worst is no larger than the side samples' worst, the two compared at three significant figures
(each rounded to three significant figures, then compared as numbers). Otherwise the side samples are kept. A tie at
three figures counts as "no larger".

Reported: the worst per model and quantity with each arrangement; the ten cells where the two differ most (by the
larger of the two ratios pair/side over $T$ and $dT/dz$, per cell), with where the worst interval lies (§5).

## 2. The bars of §2.8 (not to be loosened, ever)

Production against the harness, at $10^{-9}$, in both Q1 and Q2. **Basis** (prompt §2.8): the consumer is linear in
the phase and the amplitude, and prompt 21 held the adapter to $10^{-9}$ of the harness in $\alpha$, $p$, $R$ and
$d\ln M/dz$ (its worst $1.25\times10^{-10}$, in $p$). **A reading over its bar is a stop**, investigated to its
arithmetic first.

| reading | quantity | bar |
|---|---|---|
| Q1 $T$ | $\lvert T_{\rm prod} - T_{\rm Rep}\rvert/{\rm env}_{\rm Rep}$ at every stored sample | $10^{-9}$ |
| Q1 $T'$ | $\lvert T'_{\rm prod} - T'_{\rm Rep}\rvert/({\rm env}_{\rm Rep}\,\omega_{\rm Rep})$ at every stored sample | $10^{-9}$ |
| Q1 pieces | $\lvert B_j^{\rm prod}/B_j^{\rm Rep} - 1\rvert$; $\lvert{\rm wrap}(\delta_j^{\rm prod} - \delta_j^{\rm Rep})\rvert$ rad; anchors $z_{a_j}$ identical in `float.hex` | $10^{-9}$; $10^{-9}$; identical |
| Q2 $T$ | $\lvert T_{\rm prod} - T_{\rm d}\rvert/{\rm env}$ at every off-node point of the band | $10^{-9}$ |
| Q2 $T'$ | $\lvert T'_{\rm prod} - T'_{\rm d}\rvert/({\rm env}\,\omega)$ at the same points | $10^{-9}$ |

Here $T_{\rm prod}$ and $T'_{\rm prod}$ at a stored sample are the stored `T_WKB` and
$M(d\ln M/dz\,\sin\Theta + \omega\cos\Theta)$ from the stored row's columns; ${\rm wrap}$ is into $(-\pi, \pi]$;
$T_{\rm d}$ is `consumer_d`. env and $\omega$ for Q2 are the "Rep" ones at the point, as Part 4 scores.

## 3. The reproduction's cells and comparison rules (Q1–Q3)

**The cells:** all 100. For each, in one process:
1. **Part 4's inputs**, recomputed live as `T_part` computes them: `p2h.k_setup`'s facts for $T$ (only the levels Part
   4's $T$ reads: `prod` for today's run and `tight` for the reference; $G$ and production's $\rho$ are not needed),
   today's $z_{\rm init} = $ `today["z_stop"]`, $T_{\rm init} = $ `today["v"]`, $T'_{\rm init} = $ `today["vp"]`, the
   band, the off-node points, the tight reference, and `option_d` with Q4's arrangement of end samples.
2. **Production:** `TkWKBIntegration` constructed as `main.py:1590-1615` constructs it (`z_sample` = the model's grid
   truncated at $\min(z_{e3}, z_{\rm init})$, `keep="lower"`), `compute()`'s task through its plain function, `store()`
   through the fake-Ray stand-in of `test_tk_wkb_phase`, then `TkSourceFunctions` from the stored object and a
   numerical stand-in carrying today's run's samples. On one cell per model ($k$ index 47, $2.1637\times10^8$) the
   object also goes through a store round trip (`StoreFixtures`), and the consumer built from the row read back must
   equal the one built in memory in every `float.hex` read here.
3. **The harness:** `br.Rep` and `consumer_d`.
   - **Q1** compares the stored rows with `br.Rep` built **to below the lowest stored sample** (so re-matched at every
     declared point production re-matches at), at every stored sample. Its `Bg` is given, through `Bg`'s own
     `lead_delta` hook, the leading phase $k\,x.{\rm delta}(z_a, z)$ formed exactly and reduced modulo $2\pi$ exactly
     (`exact_leading_phase`, `reduce_exactly_mod_2pi`'s remainder), because the harness's own
     `k * float(xs.delta(z_a, z))` carries ${\rm ulp}(k\,x)$, up to $\sim5\times10^{-4}$ rad at $z = 0.1$ and
     $k = 3\times10^8$ (`[02-consumer-phi-below-the-storage-granularity]`; prompt §0.1 item 1). Nothing else of
     `Rep` changes, and $T$ and $T'$ depend on the phase only through its sine and cosine.
   - **Q1, second comparison:** the same at Part 4's own `d_samples` only, against `br.Rep` exactly as Part 4 builds it
     (its float `lead_delta`, to $t_{e6}$). Same bars.
   - **Q2** compares production's consumer (`TkSourceFunctions`: its WKB $T = M\sin\Theta$ and
     $T' = M(d\ln M/dz\,\sin\Theta + \omega\cos\Theta)$, $\Theta$ from `phase.theta_mod_2pi`) with `consumer_d` built
     exactly as Part 4 builds it (from Part 4's `Rep` on `d_samples`), at every off-node point of the band.
     Reported beside it, not barred: the same against the harness's `split_splines`/`consumer_d` formulas applied to
     production's own sample list (isolates the samples' extent from the arithmetic).
   - **Q2 against the tight reference:** production's consumer and `consumer_d`, each scored as Part 4 scores, per
     model, beside Part 4's (LambdaCDM $1.17\times10^{-7}$, $6.02\times10^{-8}$; QCD $1.46\times10^{-4}$,
     $2.40\times10^{-4}$).
   - **Q3** at every declared point production re-matched at: the piece above's $T$, $T'$ at $u$ (its state at
     $u + \sigma$, its phase, friction and $1+z$ at $u$) against the piece below's at $u$ (its state at $u - \sigma$),
     over env and env·$\omega$ of the piece above there; and $B_j/B_{\rm equiv} - 1 - \tfrac12\Delta H/H$, with
     $B_{\rm equiv}$ and $\tfrac12\Delta H/H$ formed as `Rep` forms `B_equiv` and `H_jump_half`, beside prompt 19's
     $-2.37\times10^{-9}$. Reported, not barred.
4. **Locations** (as `p5_readings.py` Part 4 classifies an interval): "holding one" if a discontinuity (QCD's points of
   kind `BREAK_POINT_DISCONTINUITY`, from the declaration) lies strictly inside it, "above a discontinuity" if one lies
   at or below its bottom, else "below every one" — applied to both models' intervals, as `p5_readings.py` does.
   Beside each worst value: Part 4's own number for the cell, from the shards.
5. **Differences from $\varphi$'s exact formation** are expected and far below the bars; their size is reported.

## 4. Q5: the constant-$w$ controls

- **The stand-in:** prompt 21's `ConstWModel` ($T$ sector), with a `friction_F` table attached as
  `test_gk_wkb_phase._attach_tables_from_integrands` attaches it, at $w = 1/3, 2/9, 1/5, 1/9$, no declared point.
- **The object:** $z_{\rm init}$ at $x = 15$ (inside $[z_{e6}, z_{e3}]$ at every $w$, off the grid), $T_{\rm init}$ and
  $T'_{\rm init}$ from the exact $T \propto x^{-\nu}J_\nu(x)$, samples the grid's nodes at or below
  $\min(z_{e3}, z_{\rm init})$; `compute()`'s task and `store()` as in production; `TkSourceFunctions` on it.
- **The fit**, as prompt 16 (`s02_control_and_Lx.py`, `ep_common.fit_power_law` with powers 2, 4, 6): the relative
  error of `TkSourceFunctions.omega` and of `.dlnM_dz` against the 40-digit Bessel-modulus reference (prompt 16's
  `Reference` formulas, with this stand-in's own $k$, $c$, $m$, $H_0$), at prompt 16's 41 points `FIT_X` (log-spaced
  $x = 1000$ to 10) that lie inside the consumer's WKB region (from its switch node, $x \approx 15$, to $x = 1000$).
  Reported beside it, not barred: the same fit of the stored exact $\omega$ and $d\ln M/dz$ columns at the stored
  samples in the same $x$ range.
- **The threshold: $\lvert c_2\rvert \le 5\times10^{-6}$ at every $w$**, for both `omega` and `dlnM_dz`. **Basis:** the
  solver's own level is $K$'s and $K_c$'s tolerance, $10^{-11}$, far below what a $c_2$ fit resolves; prompt 16's
  $L_x$, which has no $x^{-2}$ term, fitted $\lvert c_2\rvert \le 1.1\times10^{-7}$ over this window, which is the fit's
  floor for a quantity with none. The consumer's $\omega = \sqrt A + \varphi'$ also carries the derivative of a cubic
  spline of $\varphi$ ($\varphi' = R'$, $R' \propto x^{-1}$ in $t$), whose error is predicted at most
  $(h^3/24)\,m^3\,\tfrac{4\nu^2-1}{8}\,x^{-2}$ relative, with $h = \ln 10/100$ the stand-in grid's step in $t$: at most
  $5.1\times10^{-7}\,x^{-2}$ (at $w = 1/3$; $3.9\times10^{-7}$ at $2/9$, $3.7\times10^{-7}$ at $1/5$, $2.8\times10^{-7}$ at
  $1/9$), which a $c_2$ fit absorbs. The threshold is ten times the larger of the two floors ($5.1\times10^{-7}$),
  rounded, and $1.1\times10^4$ times below the smallest non-zero $(1-m^2)/(8m^2)$ of the four, $0.055$ at $w = 2/9$
  (prompt 16 production figures: $0.0550013$ at $2/9$, $0.0703142$ at $1/5$). At $w = 1/3$ the "before" is already
  $c_2 = -7.6\times10^{-9}$ (LG is exact at second order in radiation); the threshold applies there too.
- **If the threshold is not met at some $w$, that is a stop** (prompt §5).

## 5. Q6: $G$ unchanged

**The sample, fixed here** (built Ray-free with `p2_backgrounds.model_bundle`):

| model | $k$ index (1/Mpc) | objects |
|---|---|---|
| QCD | 22 ($3.6405\times10^6$, C1) | a pure-WKB and a seeded `GkWKBIntegration` |
| QCD | 47 ($2.1637\times10^8$, C2) | the same |
| LambdaCDM | 47 ($2.1637\times10^8$) | the same |

- **Pure WKB:** `z_source` the largest grid node at or below $z_{e4}$ (of $G$'s exit, `kx.z_exit_subh_e4`), $G = 0$,
  $G' = 1$ there, `z_sample` every grid node strictly below `z_source`.
- **Seeded:** `z_source` the largest grid node at or below $z_{e2}$; `z_init` $= {\rm expm1}(\log(1+z_{e3}) - 0.1)$
  (off the grid); $G_{\rm init} = 0.123456789$, $G'_{\rm init} = -9.87654321\times10^{-3}/(1 + z_{\rm init})$;
  `z_sample` every grid node at or below `z_init`.
- Each through today's `GkWKBIntegration.compute` (`WKB_phase_function._function`) and `.store` with a fake-Ray
  stand-in, at the dispatch SHA and after. **Every value's every stored field, and the object's, identical in
  `float.hex`** (integers by equality).
- **`PrimitivePhase` on $G$'s use:** for each (model, $k$) above, pure-WKB `GkWKBIntegration`s at the 16 consecutive
  grid nodes from the largest at or below $z_{e4}$ downwards, each sampled at $z_R$, the grid node 60 nodes below the
  lowest of them; then `GkSourcePolicyData._build_phase` on stand-ins carrying those values (pure WKB, no rectifier
  shift). **Readings:** `raw_theta`, `theta_mod_2pi`, `theta_deriv` (and with `log_derivative=True`) and `phi`, at the
  16 nodes and at the 0.25, 0.5 and 0.75 points in $\log(1+z)$ of each of the 15 intervals between them, each with
  `x_is_log` False and True. **Identical in `float.hex`**, before and after.

## 6. Q10: the cost

**The cells, fixed here:** $k$ indices 0, 5, 11, 16, 22, 27, 33, 38, 44, 47, 49 of `K_INV_MPC`, in both models
(11 per model). Per cell, one process for both models' cells in turn (a process per shard), best of three, on the
laptop:
- **today** (at the dispatch SHA): the residual cache cleared, then `TkWKBIntegration` compute (`WKB_phase_function`'s
  plain function) and `store()` (fake Ray), then `TkSourceFunctions`;
- **the new** (after the change): the adapter's cache cleared, then the same calls;
- **the sparse stop set** (`[21-the-fixed-stop-set-makes-the-exact-phase-cost-four-times-the-residual-table]`), in a
  script only: the solve through `build_exact_phase(..., stops=...)` with $t_j$, $t_{\rm top}$ and the side stops
  $u\pm\sigma$, $u\pm2\sigma$ of the points in $(t_j, t_{\rm top})$ only, then the same representation; the time of
  the object and the largest change it makes to a stored $T$ over the envelope (env = the stored $M$), over all the
  object's samples. **Production keeps the fixed stop set.**
- Inputs as §3 step 1 (today's $z_{\rm init}$, $T_{\rm init}$, $T'_{\rm init}$; the model's grid truncated as
  `main.py` truncates it); the numerical runs that supply them are outside the timing.
- Reported per model: median and range of wall per object (compute and store, then `TkSourceFunctions`, and the sum),
  and the ratios new/today and sparse/new.
