# The exact-phase adapter: `ComputeTargets/exact_phase.py` (`handover` prompt 21)

**Prompt:** [`prompts/handover/21-the-exact-phase-adapter.md`](../../prompts/handover/21-the-exact-phase-adapter.md).
**Log:** [`prompts/handover/logs/21-the-exact-phase-adapter.md`](../../prompts/handover/logs/21-the-exact-phase-adapter.md).
**Records:**
- [`exact-phase-adapter/state/rules.md`](exact-phase-adapter/state/rules.md), the bars, the sample and the comparison
  rules, written before any script read prompt 19's numbers;
- [`exact-phase-adapter/scripts/`](exact-phase-adapter/scripts/);
- [`exact-phase-adapter/out/`](exact-phase-adapter/out/);
- [`exact-phase-adapter/issues.md`](exact-phase-adapter/issues.md).

**Where and when.** Taken at the dispatch SHA `ded999fe9`, on 2026-12-15, in the worktree, on the laptop. No Ray, no
store, no lock. The tree was dirty with this prompt's own files, and every output says so. Every output under `out/`
names its script's SHA-256, `ea_common.py`'s, `ComputeTargets/exact_phase.py`'s (`4039f640…` in every one), each
harness copy's, `Collocation/`'s and `rules.md`'s.

"The JSON" is prompt 19's `docs/handover/hybrid-breakpoints/out/p3_option_d_shard{0..4}of5.json`: 600 cells, 200 of
them at $n = 5$, each at the two settings `24:1e-11:1e-11` (the reference setting; `rules.md` writes it `24:1e-11`)
and `32:1e-10:1e-10`. "The harness" is prompt 19's scripts, copied byte for byte under
`docs/handover/hybrid-breakpoints/scripts/` and imported read-only.

---

## 1. The answers

**Q1. Driven as prompt 19's harness drove it, does the adapter reproduce prompt 19's Part 3 bit for bit? Yes: 10 of
10 cells, 768 of 768 reading fields identical in every `float.hex`.**
([`out/decomposition.txt`](exact-phase-adapter/out/decomposition.txt))
- **The live control** (the harness's cell re-run from its pieces) equals the JSON in 10 of 10 cells: every
  `float.hex` of every reading, `failed` and `R_path_failed`, the $K_c$ summary, the junction and $K$'s
  `steps_readings_run` (80–110 fields a cell).
- **The adapter**, with the harness's operators and the harness's $K$ stops, equals the live harness in every reading
  field, every $K$ state, the junction, the segments, the interval list, the attempts, $K$'s steps and the points
  crossed.
- **Four of the ten are moved junctions** (QCD $T$ and $G$ at $k = 3.6405\times10^6$ and $3\times10^8$), so §0.1's
  crossing reproduces `run_K`'s zero-length segment bit for bit, in both sectors.
- **The remaining differences, as production runs it,** are the operators' and the stop set's last bits: up to
  $3.3\times10^{-15}$ in $\alpha$ and $2.5\times10^{-13}$ in $p$ with the adapter's own operators, and up to
  $1.5\times10^{-13}$ and $3.6\times10^{-12}$ with its own stop set as well (§3).

**Q2. As production will call it, how far is the adapter from prompt 19's readings, over all 200 cells at $n = 5$?
At most $8.0\times10^{-12}$ in $\alpha$, $1.25\times10^{-10}$ in $p$, $4.2\times10^{-12}$ rad in $R$ and
$6.2\times10^{-11}$ in scaled $d\ln M/dz$. Within every bar: yes, 1,832 of 1,832 readings.**
([`out/production_comparison_summary.txt`](exact-phase-adapter/out/production_comparison_summary.txt))
- The closest to its bar is $p$, $8\times$ below it, at QCD $G$, $k = 3.6957\times10^5$, `bp1`. The JSON's own two
  settings differ there by $1.8\times10^{-10}$.
- Per model and sector, §4's table.

**Q3. Does the adapter choose prompt 19's junctions, segments and partitions? Yes: 200 of 200 junctions bit for bit
(11 moved), 200 of 200 $K_c$ segment lists identical, 200 of 200 final interval lists identical.**
([`out/production_comparison_summary.txt`](exact-phase-adapter/out/production_comparison_summary.txt))
- $t_j$ by `float.hex` and `moved` against the JSON; the points $K$ crosses against the JSON's `crossed_u` (83 cells
  cross one point, counting the moved junction's own crossing).
- The segments and the interval lists $(t_a, t_b, {\rm depth})$ against the harness's `own_segments` and `solve_kc`
  re-run live; the totals (2,011 intervals, 2,218 attempts over the 200 cells) against the JSON's `kc`.

**Q4. Does every cell solve, with every interval accepted and the stricter test holding, as in prompt 19? Yes: 200 of
200, against prompt 19's 200 of 200.** Every adapter solve `passed`; the JSON's `kc.failed` is 0 and
`kc.strict.holds` true in every one of the same cells.

**Q5. Does a value depend on what else was asked, or on the cache? No, in each case:**
- the stop set's values in two orders of evaluation, on two fresh solves: identical in every `float.hex`;
- an off-stop value in two orders, and asked alone against again after all eleven points of the list (two of them
  off-stop in the same stop interval): identical;
- a cached against a fresh solve: identical at 16 points.

From `TestScheduling` and `TestCache.test_a_cached_phase_reads_as_a_fresh_build` in
`ComputeTargets/tests/test_exact_phase.py`. A short integration's result is not added to the stop set
(`test_a_short_integration_does_not_join_the_stop_set`).

**Q6. What does a solve cost, against today's residual table on the same cells? Median wall ratio 2.86 (LambdaCDM
$T$), 0.57 ($G$), 3.04 (QCD $T$), 1.76 ($G$), against prompt 19's 1.54, 0.154, 1.63, 1.08; over all 200 cells the
adapter takes 96.4 s and the residual 23.5 s, a ratio of 4.1.**
([`out/cost_summary.txt`](exact-phase-adapter/out/cost_summary.txt),
[`out/cost_extras.txt`](exact-phase-adapter/out/cost_extras.txt))
- **Problem calls over integrand evaluations**, median [range]: 3.19 [2.72, 3.69], 0.72 [0.65, 0.82], 5.20 [3.61,
  36.6], 3.21 [2.73, 52.2]. The package counts every method call; prompt 19 counted one per `rates` call. Counting
  `q_rest` calls only, the nearer unit: 1.04, 0.23, 1.71, 1.05, against prompt 19's 0.67, 0.097, 0.92, 0.74.
- **Why it costs more than prompt 19's run:** the stop set. Every grid node in $K$'s band is a stop, and each
  restarts the stepper. Against prompt 19's own figures for the same cells, the adapter's $K$ takes 1.35–8.3× the
  steps (median per model and sector) of prompt 19's run without reading stops, and 1.13–1.47× those of its run with
  them; its `q_rest` calls are 1.33–2.59× prompt 19's $Q$ evaluations. `issues.md` item 1.
- **One short integration** to an off-stop $z$ halfway between two stops: 0.16–0.38 ms on LambdaCDM, 0.5–14.6 ms on
  QCD; 28–1,034 calls against the solve's 4,669–263,447.
- **The cache:** 0.226 MB per entry (`tracemalloc`, 40 entries; clearing them releases 0.225 MB each). The cap is
  256 entries: above the 200 keys of both models in one worker, about 58 MB at most.

**Q7. Does each refusal reach the caller, naming the model, $k$ and sector, with nothing cached? Yes, for each of
$K_c$'s two (`MAX_DEPTH`, `STRICT_TEST`) and $K$'s two (`RADAU_FAILED`, `STEP_CAP`).** From `TestRefusals`: each
raises `KummerSolveError` with its reason through `cached_exact_phase`, its note names the store id, $k$ in 1/Mpc and
the sector, and `exact_phase_cache_size()` is unchanged.

**Q8. Does `[20-a-null-point-shifts-ks-states-above-it-by-the-standoff]` bear on this prompt? No: no bar here reaches
$10^{-12}$.** The bars are all $10^{-9}$ (`rules.md` §1). The shift is about $2\times10^{-12}$: in the tests' null-point
case it is $1.67\times10^{-12}$ in $y$ and $9.3\times10^{-13}$ rad in $R$
([`out/test_thresholds.txt`](exact-phase-adapter/out/test_thresholds.txt)), and the test's threshold for it,
$10^{-11}$, is 6× above.

---

## 2. The adapter

**The module.** [`ComputeTargets/exact_phase.py`](../../ComputeTargets/exact_phase.py). Nothing in production calls
it: outside `docs/`, `prompts/` and `ComputeTargets/tests/`, `grep -rn exact_phase --include='*.py'` finds only the
module.

**The settings** are module constants, each with its basis: `KC_DEGREE = 24`, `KC_TOL = K_TOL = 1e-11`,
`JUNCTION_EFOLDS = 5`, `JUNCTION_SPAN = 150.0`, `TOP_EFOLDS = 2`. `exact_phase_settings()` returns them, read at call
time, for prompts 22 and 23's lookup key. The named constants of the method are `Y_GUESS_CA_FLOOR` and
`Y_GUESS_BELOW_FLOOR` ($K_c$'s Newton start), `DECADES_SLACK` (the partition's ceiling) and
`SIDE_SAMPLE_STANDOFFS = 2`. No point and no standoff is a literal: points come only from
`_cosmology_break_points(model.cosmology, z_lo, z_hi, kind=BREAK_POINT_ALL)`, the standoff only from
`BREAK_POINT_STANDOFF`. The other literals are the equations' exact coefficients, as the harness writes them.

**The problem**, `SectorProblem(model, k, sector)`, from production's split of $Q_z$ (`Tk|Gk_omegaEff_sq_leading`
$A$ and `_correction` $C$): $\alpha_{\rm lead} = s\sqrt A$; $(\ln\alpha_{\rm lead})'$; `q_rest` $= s^2C - \tfrac14$;
`y_guess`; `friction` $= (1+z)a_z - 1$; and $x$ from `cs_tau` ($T$) or `tau` ($G$). Each is formed in the harness's
order of operations; Q1 is the proof.

**The junction** (`Junction`): $t_{en} = \ln(1+z_{e5})$; $u_b$ the highest declared point in $(t_{\rm bot}, t_{en})$;
span $= 2[x(u_b+\sigma) - x(t_{en})]$; moved to $t_j = u_b - \sigma$ when the span is under 150 rad.

**The solve** (`build_exact_phase`): $K_c$ on $[t_{\rm bot}, t_j]$, one interval per decade of $x$ per segment; $K$
from $K_c$'s state at $t_j$ (`side="lo"`) up to $t_{\rm top} = \ln(1+z_{e2})$, over the stop set.

**§0.1's crossing.** On a moved junction $K$'s first segment would be $[u_b-\sigma, u_b-\sigma]$, which
`segments_between` refuses. The adapter applies `restart_across(problem, u_b, σ, y, p, R)` to $K_c$'s state at $t_j$
and starts `integrate_kummer` at $u_b + \sigma$. `Collocation/` is unchanged. Four of Q1's cells and 11 of the 200
production cells take this path.

**The stop set** (`stop_set`), fixed per (model, $k$, sector): every grid node in $(t_j, t_{\rm top})$; $t_j$ and
$t_{\rm top}$; $u\pm\sigma$ and $u\pm2\sigma$ for each point in $(t_j, t_{\rm top})$, within $[t_j, t_{\rm top}]$. On
a moved junction $u_b - 2\sigma$ lies below $t_j$ and is read from $K_c$. A grid node or stop inside a gap raises; the
grid nodes within $2\sigma$ of a point are kept in `near_point_nodes`. 132–280 stops a cell on the production grid.

**The readings** (`ExactPhase.read(z, side=None)`, `read_t(t, side=None)`), each a `PhaseReading`: $z$, $t$, $y$, $p$,
$R$, $\alpha$, $\omega = \sqrt A\,e^y$, $d\ln\omega/dz$, $d\ln M/dz$ and `dlnM_scale`, by `hybrid.reading`'s
formulas.
- At or below $t_j$: $K_c$'s solution (`side` picks the interval at a join; `None` is `"lo"`).
- At a stop above $t_j$: $K$'s stored state, exactly.
- Between stops: a short `integrate_kummer` from the nearest stop below, never stored.
- Inside a gap, outside $[t_{\rm bot}, t_{\rm top}]$, at $u-\sigma$ with `side="hi"` or at $u+\sigma$ with
  `side="lo"`: `ValueError` naming the $z$ and the gap or domain. $u-\sigma$ belongs to the piece below and
  $u+\sigma$ to the piece above, so `side=None` is never ambiguous there.
- `ExactPhase` is immutable once built.

**The cache** (`cached_exact_phase(model, k_exit, sector, z_grid, store_id=None)` → `(phase, reused)`): keyed
`("store", store_id, k, sector, settings)` or `("obj", id(model), k, sector, settings)`; `phase_residual`'s weak
reference guard; an LRU cap of 256 with its measured basis in the comment. An entry holds its model through its
problem (a short integration needs the model's functions), as `phase_residual`'s tables pin theirs.

**The refusal.** `KummerSolveError` from either solver propagates unchanged in type and reason, with an `add_note`:
"exact_phase: K_c below the junction did not pass for model store id N, k = …/Mpc, sector Tk". Nothing is cached.
`refuse=False` exists on `build_exact_phase` only.

**The D8 comments** are at the junction (`[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]`,
the 150-rad rule and its basis), at the junction depth
(`[19-the-phase-differs-across-junction-depths-where-a-break-point-changes-side]`), and where $K$ crosses a point
(`[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`, R2 not taken, and §0.1). Every
figure in them was checked against its source; the log lists each.

---

## 3. The decomposition, cell by cell

Sample fixed in `rules.md` §2: rows 1–8, plus the smallest and largest moved QCD $k$ per sector. C1's $k$
($3.6405\times10^6$) is itself the smallest moved $k$ in both sectors, so the rule added two cells, not four.
"Control" is the live harness against the JSON; "bit for bit" is the adapter (harness operators, harness stops)
against the live harness; the last two columns are the worst differences, by `rules.md` §1, of the adapter with its
own operators (harness stops), and with its own operators and stop set.

| cell | moved | control | bit for bit | own operators: $\alpha$, $p$ | own operators and stops: $\alpha$, $p$ | stops (own / harness) |
|---|---|---|---|---|---|---|
| QCD $T$ 3.6405e6 (C1) | **yes** | 100/100 | 80 fields, 156 states | 3.3e-16, 1.8e-14 | 1.1e-13, 2.0e-12 | 242 / 155 |
| QCD $T$ 2.1637e8 (C2) | no | 110/110 | 88, 136 | 2.2e-16, 1.0e-14 | 1.1e-15, 1.7e-14 | 210 / 135 |
| QCD $G$ 3.6405e6 | **yes** | 100/100 | 80, 167 | 3.3e-15, 1.1e-13 | 1.5e-13, 3.6e-12 | 242 / 166 |
| QCD $G$ 2.1637e8 | no | 110/110 | 88, 144 | 8.9e-16, 1.7e-13 | 1.6e-15, 1.7e-13 | 210 / 143 |
| LambdaCDM $T$ 3.6405e6 | no | 80/80 | 64, 116 | 0, 1.4e-14 | 5.8e-14, 8.1e-13 | 178 / 116 |
| LambdaCDM $T$ 2.1637e8 | no | 80/80 | 64, 78 | 6.7e-16, 1.3e-12 | 4.7e-14, 1.3e-12 | 132 / 78 |
| LambdaCDM $G$ 3.6405e6 | no | 80/80 | 64, 122 | 0, 1.2e-14 | 2.7e-15, 1.1e-13 | 178 / 122 |
| LambdaCDM $G$ 2.1637e8 | no | 80/80 | 64, 83 | 0, 4.2e-15 | 7.6e-14, 4.6e-13 | 132 / 83 |
| QCD $T$ 3e8 | **yes** | 110/110 | 88, 140 | 1.6e-15, 2.5e-13 | 2.4e-15, 2.5e-13 | 217 / 139 |
| QCD $G$ 3e8 | **yes** | 110/110 | 88, 148 | 4.4e-16, 1.8e-13 | 6.7e-16, 1.8e-13 | 217 / 147 |

$R$ and $d\ln M/dz$ for each are in the output. No difference needed investigating: the first run of record was bit
for bit.

---

## 4. The production comparison

**The structural facts agree in 200 of 200 cells:** $t_j$, `moved`, the points crossed, the segments, the interval
lists, the totals, every interval accepted, the stricter test. **No reading is over its bar.** The reading points'
$t$ equal `log1p` of the JSON's $z$ in every case (0 ulps), the three taken from the JSON included.

Worst value per model and sector, with its cell and point, and the JSON's own difference between its two settings at
the same cell and point (the self-convergence; not a bar). Bars all $10^{-9}$.

| | $\lvert\Delta\alpha/\alpha\rvert$ | $\lvert\Delta p\rvert$ | $\lvert\Delta R\rvert$ (rad) | scaled $\lvert\Delta\,d\ln M/dz\rvert$ |
|---|---|---|---|---|
| LambdaCDM $T$ | 8.8e-14 (1.89e6, e3; 2.0e-12) | 1.3e-12 (2.16e8, z=0.1; 1.3e-12) | 6.2e-14 (1.37e6, e2; 9.0e-13) | 5.4e-13 (2.16e8, z=0.1; 5.2e-13) |
| LambdaCDM $G$ | 3.8e-13 (2.55e8, e2; 3.7e-13) | 2.7e-12 (3.59e7, e2; 2.0e-12) | 3.0e-13 (2.55e8, e2; 3.4e-13) | 2.5e-12 (2.55e8, z=0.1; 1.1e-13) |
| QCD $T$ | 5.6e-13 (1.0e5, e3; 2.5e-12) | 7.4e-12 (1.18e5, e3; 3.2e-11) | 4.0e-13 (1.0e5, e2; 3.7e-12) | 1.8e-12 (1.18e5, e3; 7.9e-12) |
| QCD $G$ | 8.0e-12 (2.26e5, bp1; 1.4e-12) | 1.25e-10 (3.70e5, bp1; 1.8e-10) | 4.2e-12 (7.10e5, e2; 8.9e-12) | 6.2e-11 (3.70e5, bp1; 8.9e-11) |

By where the reading comes from: from $K_c$ (760 readings) at most $2.0\times10^{-15}$ in $\alpha$ and
$1.4\times10^{-12}$ in $p$; at a $K$ stop (272) the worst of the table; by a short integration (800)
$2.3\times10^{-12}$ and $1.1\times10^{-10}$. The 11 moved-junction cells: at most $1.5\times10^{-13}$ in $\alpha$ and
$3.6\times10^{-12}$ in $p$.

---

## 5. The cost

All 200 cells at $n = 5$, best of three each side, five shard processes at once, both sides in the same process one
after the other. Ratios are adapter over `cached_phase_residual` built fresh.

| | calls / evaluations, median [range] | `q_rest` / evaluations | wall, median [range] | prompt 19: $Q$, wall | adapter wall median, total | residual wall median, total |
|---|---|---|---|---|---|---|
| LambdaCDM $T$ | 3.19 [2.72, 3.69] | 1.04 | 2.86 [2.06, 3.70] | 0.67, 1.54 | 0.080 s, 4.1 s | 0.029 s, 1.4 s |
| LambdaCDM $G$ | 0.72 [0.65, 0.82] | 0.23 | 0.57 [0.45, 0.71] | 0.097, 0.154 | 0.025 s, 1.2 s | 0.043 s, 2.2 s |
| QCD $T$ | 5.20 [3.61, 36.6] | 1.71 | 3.04 [2.09, 18.2] | 0.92, 1.63 | 0.905 s, 64.1 s | 0.271 s, 13.0 s |
| QCD $G$ | 3.21 [2.73, 52.2] | 1.05 | 1.76 [1.30, 21.4] | 0.74, 1.08 | 0.224 s, 26.9 s | 0.139 s, 6.9 s |

**The units.** Prompt 19 counted one $Q$ evaluation per `rates` call (one per $K$ right-hand side or Jacobian, one
per $K_c$ node and centre). The package counts each of the five methods, so the "calls" column is not prompt 19's
unit; `q_rest` alone is the nearer one.

**Against prompt 19's own figures for the same cells** (medians [range]):

| | prompt 19 over this run's residual: $Q$, wall | adapter `q_rest` / prompt 19's $Q$ | adapter wall / prompt 19's | $K$ steps / prompt 19's (no reading stops) | / prompt 19's (with them) |
|---|---|---|---|---|---|
| LambdaCDM $T$ | 0.64, 1.55 | 1.58 [1.54, 1.75] | 1.81 [1.21, 2.12] | 1.58 [1.55, 1.76] | 1.22 [1.21, 1.36] |
| LambdaCDM $G$ | 0.086, 0.143 | 2.59 [1.74, 5.41] | 3.90 [2.22, 10.4] | 8.28 [2.97, 43.7] | 1.47 [1.26, 1.77] |
| QCD $T$ | 1.22, 2.38 | 1.37 [0.99, 1.69] | 1.49 [0.98, 2.74] | 1.35 [1.02, 1.72] | 1.13 [1.01, 1.35] |
| QCD $G$ | 0.80, 1.14 | 1.33 [1.00, 1.58] | 1.41 [1.02, 1.80] | 1.45 [1.03, 1.67] | 1.16 [1.00, 1.30] |

Prompt 19's own ratios come back near its published medians (QCD $T$ 1.22 against 0.92). The adapter's extra cost is
the stop set's: every grid node in $K$'s band restarts the stepper, against prompt 19's reading stops (themselves
more steps than its unstopped run). The large maxima are at the highest $k$, where $K$'s own cost dominates in both
(QCD $G$ at $3\times10^8$: 17,982 steps here over 217 stops, 17,904 in prompt 19's run with its reading stops, 17,462 without; [`out/production_comparison_shard4of5.json`](exact-phase-adapter/out/production_comparison_shard4of5.json) and the JSON).

**A short integration** ([`out/cost_extras.txt`](exact-phase-adapter/out/cost_extras.txt)):

| | LambdaCDM $T$ | LambdaCDM $G$ | QCD $T$ | QCD $G$ |
|---|---|---|---|---|
| $k = 3.6405\times10^6$ | 0.31 ms, 58 calls | 0.16 ms, 28 | 2.61 ms, 98 | 0.51 ms, 49 |
| $k = 2.1637\times10^8$ | 0.38 ms, 67 | 0.16 ms, 28 | 14.6 ms, 656 | 9.18 ms, 1,034 |

**The cache entry:** 0.226 MB; a production worker's 100 keys about 23 MB, both models' 200 about 45 MB, the cap's
256 about 58 MB.

---

## 6. What prompt 22 inherits, and what was found

**The calls.** `cached_exact_phase(model, k_exit, sector, z_grid, store_id=...)` only, with `sector` `"Tk"` or
`"Gk"`, `k_exit` the `wavenumber_exit_time` (it reads `.k.k`, `.k.k_inv_Mpc`, `z_exit_subh_e2` and `_e5`) and
`z_grid` the model's grid. Then `phase.read(z)` or `phase.read_t(t, side)`; $u\pm\sigma$ through `read_t` with the
$t$ held exactly (`phase.points`, `phase.standoff`). The phase is composed by the caller (design §1.2).

**The readings** are `PhaseReading`s; the domain is `phase.domain_z`, $[z_{\rm bot}, z_{e2}]$.

**The settings for the key:** `exact_phase_settings()`.

**Found and not acted on** ([`issues.md`](exact-phase-adapter/issues.md)):
1. The fixed stop set costs $K$ 1.13–1.47× the steps of prompt 19's run with reading stops (median), and makes the
   adapter 4.1× the residual table in wall over the 200 cells.
2. `DECADES_SLACK` has no recorded basis in prompts 16–19.
3. Prompt 21 §2.7 attributes the R2 "wrong in one" figure to HYBRID-BREAKPOINTS §5.3; it is in §5.1.
4. The closest reading to its bar, $p$ at QCD $G$ `bp1`, is 8× below it.
