# Prompt 21 — the rules, fixed before any script reads prompt 19's numbers

**Written:** 2026-12-15, in the worktree `../SecondaryGWKit-handover-21` at the dispatch SHA `ded999fe9`, before any
script of `docs/handover/exact-phase-adapter/scripts/` existed and before any process opened
`docs/handover/hybrid-breakpoints/out/p3_option_d_shard{0..4}of5.json`. Its mtime and SHA-256 are in the log
(`prompts/handover/logs/21-the-exact-phase-adapter.md`). It is not edited after the first such read; a change would be
a new dated section below, and none is planned.

"The JSON" is those five files. "The reference setting" is `24:1e-11`: $K_c$ degree 24, $K_c$ tolerance $10^{-11}$,
$K$ tolerance $10^{-11}$. "A cell" is (model, $k$, sector, $n$). Sectors are written `T` and `G` as the JSON writes
them; the adapter's names are `"Tk"` and `"Gk"`.

## 1. The bars (prompt §2.8; not to be loosened, ever)

For each reading point of a cell, at the reference setting, adapter (a) against the JSON's `reads` (h):

| reading | quantity compared | bar |
|---|---|---|
| $\alpha$ | $\lvert\alpha_a/\alpha_h - 1\rvert$ | $10^{-9}$ |
| $p$ | $\lvert p_a - p_h\rvert$ | $10^{-9}$ |
| $R$ | $\lvert R_a - R_h\rvert$, rad, both $R(t) = \int_{t_{\rm bot}}^{t}$ as the JSON stores it | $10^{-9}$ |
| $d\ln M/dz$ | $\lvert d\ln M/dz_a - d\ln M/dz_h\rvert / {\tt dlnM\_scale}_h$ (the harness's scale) | $10^{-9}$ |

- **A reading over its bar is a stop.** The figures are reported as measured, with the cell and the reading point.
- **Basis** (prompt §2.8): about 3× the largest difference prompt 19 measured between two of its own solves that
  differ only in solver arrangement, with the declared points on the same side (HYBRID-BREAKPOINTS §7.2: $\alpha$ at
  the stop $2.9\times10^{-10}$, $R$ $1.29\times10^{-10}$ rad for $T$; $3.8\times10^{-10}$, $1.41\times10^{-10}$ for $G$).
- **Q8:** none of the bars is at or below $10^{-12}$; the record says so against
  `[20-a-null-point-shifts-ks-states-above-it-by-the-standoff]`.
- **Beside each worst value** the same cell's and point's difference between the JSON's two settings, `24:1e-11` and
  `32:1e-10`, by the same formula (the solution's self-convergence, for scale). It is not a bar.

## 2. The decomposition's sample (Q1), fixed here

`k` is matched to the JSON's `k_inv_Mpc` within a relative $10^{-3}$, as `p3_option_d.py` matches it. Every sampled
cell is at $n = 5$.

| # | model | sector | $k$ (1/Mpc) | why |
|---|---|---|---|---|
| 1 | QCD | T | $3.640\times10^6$ | C1, prompt 19's control (the kink in $K$'s band) |
| 2 | QCD | T | $2.1637\times10^8$ | C2, prompt 19's control (the discontinuity in $K$'s band) |
| 3 | QCD | G | $3.640\times10^6$ | $G$ at C1's $k$ |
| 4 | QCD | G | $2.1637\times10^8$ | $G$ at C2's $k$ |
| 5 | LambdaCDM | T | $3.640\times10^6$ | |
| 6 | LambdaCDM | T | $2.1637\times10^8$ | |
| 7 | LambdaCDM | G | $3.640\times10^6$ | |
| 8 | LambdaCDM | G | $2.1637\times10^8$ | |
| + | QCD | T and G | by the rule below | moved junctions, §0.1's path |

**The moved-junction rule.** For each sector separately: among the JSON's QCD cells at $n = 5$ whose
`junction.moved` is `true`, take the one with the **smallest** `k_inv_Mpc` and the one with the **largest**. Each is
added to the sample unless it is already one of rows 1–8. The rule is applied by the decomposition script itself,
reading only `model`, `sector`, `junction.n`, `junction.moved` and `k_inv_Mpc` from the JSON, and the script prints
the cells it chose. If a sector had no moved cell at $n = 5$ that would be a stop (prompt §2.8 requires one per
sector).

## 3. The decomposition's rules (Q1)

For each sampled cell, in one process:

1. **The live control.** The harness's cell is re-run from its pieces, exactly as `p3_option_d.run_cell` forms them at
   the reference setting: `p2h.junction`; the segments (`p2h.own_segments`, and `p2.segments_for` with the same
   assertion when unmoved); the reading points (`stop`, `num_stop`, `num_stop_tight`, `junction`, `e3`, `e2`,
   `bp{i}` at $u - \sigma$ with `side="lo"`, `z_eq`, `z=0.1`) and the $K$ stops (`hy.k_segments`, `hy.stop_t`, the
   numerical samples from $z_{e6}$ to each level's stop), from the per-$k$ facts of `p2.k_facts`, `p2.exit_times` and
   `p2h.numeric_run` at the `prod` and `tight` levels only (the `tightest` level and production's $\rho$ enter no
   reading compared here); then `hy.solve_kc` at (24, $10^{-11}$), `kc.Solution`, `hy.run_K` with
   `restart = "continuous"` if $K$ crosses a point (else `"same"`, as `run_cell` does; it is then never applied), and
   `hy.Joined.read` at each point as `run_cell` reads it.
   - **It must equal the JSON** in every `float.hex` of `z`, `alpha`, `omega`, `p`, `dlnM`, `dlnM_scale`,
     `dln_omega_dz`, `R`, and in `failed` and `R_path_failed`, at every reading point; and in the $K_c$ summary
     (`intervals`, `attempts`, `failed`, `q_evals`, every field of `strict`), the junction (every field of the JSON's
     `junction`, floats by `float.hex`) and $K$'s `steps_readings_run`. **A difference is a stop.**
2. **The adapter, with the harness's operators.** `Collocation.kummer_collocation.interval_operators` is replaced,
   inside the script's process only, by the harness's (Trefethen's `cheb_D`, its affine nodes, $D^2 = D\,D$ and its
   Clenshaw–Curtis weights, as `harness_equivalence.harness_operators` forms them). The adapter's
   `build_exact_phase` is then run with the harness's $K$ stop list (step 1's) in place of its own stop set. Its
   problem, junction, segments, partition and moved-junction crossing are its own.
3. **Bit for bit.** Each of step 2's readings, taken by the adapter's `read_t` at the harness's exact $t$ and `side`,
   must equal step 1's in every `float.hex` of the fields above. So must: the junction ($t_j$, `moved`, $u_b$, the
   span, $t_{en}$); the $K_c$ segments $(t_a, t_b, n_0)$; $K_c$'s final interval list $(t_a, t_b, {\rm depth})$ and
   its attempt count; $K$'s accepted-step count over the run with stops, and the points crossed.
   - **A difference** is followed to the arithmetic that differs before anything else is run. A difference in the
     adapter's own coefficients is a defect, fixed, and the decomposition re-run. Any other cause is a stop.
4. **Also recorded, not compared bit for bit:** the same adapter run with its own operators (the operators' share
   alone), and with its own stop set (both shares), each against step 1 by §1's formulas.

## 4. The production comparison (Q2–Q4), all 200 cells at $n = 5$

The adapter as production will call it: its own operators, its own stop set (§2.4 of the prompt), short
integrations to off-stop points. Read at each cell's reading points, against the JSON's `reads` at `24:1e-11`.

**The reading points' $t$.**
- Rebuilt as the harness did, with no numerical run: the junction ($t_j$, from the adapter, checked against the
  JSON's `junction.t_j` by `float.hex`), $z_{e3}$ and $z_{e2}$ (`log1p` of `p2.exit_times`' `z_exit_subh_e3`,
  `_e2`), each declared point's $u - \sigma$ with `side="lo"` (points from `_cosmology_break_points` over the grid's
  range, $\sigma$ = `BREAK_POINT_STANDOFF`), $z_{\rm eq}$ (`log1p(cosmology.z_matter_radiation_equality)`) and
  $z = 0.1$ ($t_{\rm bot}$).
- **From the JSON's $z$ by `log1p`:** `stop`, `num_stop` and `num_stop_tight`. For $T$ these are numerical runs; for
  $G$ `stop` is `k_facts`' root-find one cycle below $z_{e3}$, which is rebuilt only by running `k_facts`, and that
  runs the numerical $T$; so it too comes from the JSON. The $\le 1$ ulp this costs in $t$ is harmless in $K$'s band
  (`CLAUDE.md`, "Redshift arithmetic"), and the record states the $t$ differences it finds against the JSON's own
  $z$ re-mapped.
- A point in $K$'s band that falls in a standoff gap is moved to the nearer segment end, as `hy.stop_t` moves it.
- The point set is the JSON's `points` for the cell; every point the JSON reads (not `null`) is compared.

**The structural facts, which must agree exactly:**
- $t_j$ and `moved` (against the JSON's `junction`);
- the points crossed by $K$ (against the JSON's `crossed_u`; on a moved junction the adapter's crossing of $u_b$
  counts as crossed, as `hy.k_segments` counts it);
- $K_c$'s segments $(t_a, t_b, n_0)$ against the harness's own (`p2h.own_segments`, re-run live: no numerical run);
- $K_c$'s intervals per segment and its final interval list $(t_a, t_b, {\rm depth})$, against the harness's
  `hy.solve_kc` at (24, $10^{-11}$) re-run live on the same segments (no numerical run); and its totals
  (`intervals`, `attempts`) against the JSON's `kc`;
- every interval accepted (JSON `kc.failed == 0` and the adapter's `failed` empty), and the stricter test holding
  (JSON `kc.strict.holds` and the adapter's).
- **A difference in a structural fact is a stop.** A difference in the number of $K_c$ attempts or intervals is
  reported with its cell, and investigated: it can only come from an acceptance decision flipped by the operators.

**The tabulation.** The worst value of each of §1's four quantities, per model and sector, with its cell and point,
and that cell's self-convergence (§1) at the same point beside it.

## 5. The cost (Q6)

- **All 200 cells at $n = 5$**, both sides on the same machine under the same load, in one process per shard, best of
  three wall times each:
  - the adapter's `build_exact_phase`: wall, and the problem's calls by method (total, and `q_rest` calls);
  - production's `cached_phase_residual` for the same (model, $k$, sector), built fresh (`clear_phase_residual_cache`
    before each), on the model's grid as `p2.production_rho` passes it: wall and `total_evaluations`.
- **Reported:** medians and ranges of the ratios, per model and sector, beside prompt 19's (design §2, P2: problem
  calls 0.67, 0.097, 0.92, 0.74; wall 1.54, 0.154, 1.63, 1.08 for LambdaCDM $T$, $G$, QCD $T$, $G$). The record
  states that prompt 19 counted one "Q evaluation" per `rates` call (one per $K$ right-hand side or Jacobian, one per
  $K_c$ node and centre), where the package counts each method call, so the two counts are not the same unit.
- **Also:** one short integration's cost (wall and problem calls) to an off-stop $z$ in $K$'s band; the bytes one
  cache entry holds (`tracemalloc`, over a set of built entries, as `phase_residual` measured its own); and the cap
  set from them.

## 6. What every output carries

Each output under `out/` names its script's SHA-256, the SHA-256 of every harness copy it imports, the git SHA it ran
at and whether the tree was dirty, and the SHA-256 of `ComputeTargets/exact_phase.py`. Scripts are `black`-formatted
before they produce a recorded output.
