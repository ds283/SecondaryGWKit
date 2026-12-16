# The predictions (`handover` prompt 24 §1.3)

**Written:** 2026-12-16, in Part A, before any build and before the tool's final edit. Its SHA-256 and mtime are in
the Part A log (`prompts/handover/logs/24-certify-the-phase-repair.md`).

**The basis:**
- [`dependencies.md`](dependencies.md), which classes are outside and inside, from the code at `b99d38bdb`;
- the records of prompts 22 and 23:
  - [`T-ON-THE-EXACT-PHASE.md`](../../T-ON-THE-EXACT-PHASE.md) ("T record");
  - [`G-ON-THE-EXACT-PHASE.md`](../../G-ON-THE-EXACT-PHASE.md) ("G record");
  - their logs `prompts/handover/logs/22-…` ("log 22") and `23-…` ("log 23");
- the commit that removed the rectifier, `eba7455b6`.

Line numbers are at `b99d38bdb`.

**The pairs:**
- L, LambdaCDM: L-b at `261f53eb0` against L-a at the after tree;
- Q, QCD_Cosmology: Q-b against Q-a;
- B-R35: R35, read at `9ac989ae`, against L-b, with no `--pair`.

**Where the move sizes come from, and the gap that leaves.** Prompts 22 and 23 never built a store. Their records
compare production's new code with prompt 19's reference representation `Rep`:
- T record Q1, lines 33–46: $\le 7.6\times10^{-13}$ of the envelope;
- G record Q1, lines 31–46: $\le 3.1\times10^{-13}$.

They do not compare it with the old production's stored values. The size of the old-to-new move is prompt 19's
measurement, which prompts 22 and 23 inherit: [`HYBRID-BREAKPOINTS.md`](../../HYBRID-BREAKPOINTS.md) §7.3, lines
433–441, "the repair, from production's representation to option (d)'s". That is the representation 22 and 23 put in
production. Below, each figure says which record it is from. A move beyond its prediction is reported and explained
in Part B. It is a stop only in an outside class (§5).

---

## P1. Outside classes: bit-identical

In pairs L and Q, these classes are bit-identical, row for row and value row for value row:
- `version`, `store_tag`, `redshift`, `wavenumber`, `tolerance`;
- `LambdaCDM`, `QCD_Cosmology`, `GkSourcePolicy`, `QuadSourcePolicy`;
- `wavenumber_exit_time`;
- `BackgroundModel` with `BackgroundModelValue`;
- `TkNumericIntegration` with `TkNumericValue`;
- `GkNumericIntegration` with `GkNumericValue`;
- `QuadSource` with `QuadSourceValue`;
- `IntegrationSolver`, except one row in each store (P2).

The only exception is the volatile kinds of prompt §2.5: timing columns, the job-name `label`, and `GkSource`'s
`parents_digest`.

In **B-R35** every class is bit-identical, with the volatile kinds of levin-phase-floor 09 excluded. Those are timing,
`label`, `parents_digest` and `rho_reuse`, the last on `GkWKBIntegration` (09 `rehearsal/log.md` line 57). Both
stores have the before schema, so no `--pair` is used and none is needed.

**Where the record disagrees.** G record §7 (lines 340–344) lists "`QuadSource` and its integrals" among the classes
whose values move. The code says otherwise. `compute_quad_source` reads `Tq.values` and `Tr.values`, numerical $T$
only (`ComputeTargets/QuadSource.py:120`–`121`). So `QuadSource` is predicted bit-identical, and only
`QuadSourceIntegral` moves. This is prompt §0.1 item 4's prediction too.

---

## P2. The only unpaired rows

These are the `--pair` specs for both pairs, **verbatim**:

```
--pair 'key:TkWKBIntegration:rho_gauss_order=4->ep_kc_degree=24,ep_kc_tol=1e-11,ep_k_tol=1e-11,ep_junction_efolds=5,ep_junction_span=150.0,ep_top_efolds=2' --pair 'key:GkWKBIntegration:rho_gauss_order=4->ep_kc_degree=24,ep_kc_tol=1e-11,ep_k_tol=1e-11,ep_junction_efolds=5,ep_junction_span=150.0,ep_top_efolds=2' --pair 'row:IntegrationSolver:label=wkb-primitive,stepping=4->label=exact-phase,stepping=0'
```

**Where the values come from:**
- `4` is `261f53eb0:ComputeTargets/phase_residual.py:90`, `RHO_GAUSS_ORDER`.
- The six `ep_*` values are `ComputeTargets/exact_phase.py:72`–`85`. `ep_kc_degree`, `ep_junction_efolds` and
  `ep_top_efolds` are Integer columns, and the rest are Float(64) (`ObjectFactories/exact_phase_key.py:27`).
  `float("1e-11")` is the double the after tree stores.
- The solver rows' `label` is the base label, and `stepping` is a leaf of its own:
  - before: `wkb-primitive`/4 (`261f53eb0:Quadrature/integrators/WKB_phase_function.py:110`–`111`);
  - after: `exact-phase`/0 (`ComputeTargets/exact_phase_solver.py:18`–`21`).

  The combined `exact-phase-stepping0` is a label in `main.py`'s solver dictionary only.

**Expected unpaired rows in both pairs, L and Q:**

| class / table | only in before | only in after |
|---|---|---|
| `IntegrationSolver` | 1 (`wkb-primitive`/4) | 1 (`exact-phase`/0) |
| `TkWKBPiece` (table only in after) | 0 | every row: one per piece of every `TkWKBIntegration` |
| `GkWKBPiece` (table only in after) | 0 | every row: one per piece of every `GkWKBIntegration` |
| every other class and value table | 0 | 0 |

- **Pair L.** Every object has one piece (P4), so `TkWKBPiece` holds as many rows as `TkWKBIntegration`, and
  `GkWKBPiece` as many as `GkWKBIntegration`. If L's scope reproduces R35's, those are **3** and **3,477**. R35's
  counts, from 09's comparison of R34 and R35: `TkWKBIntegration` 3, `GkWKBIntegration` 3,477, `IntegrationSolver` 7.
- **Pair Q.** The piece counts follow from P4: $\sum_{\rm objects}(1 + n_{\rm points})$ per sector. Both are taken
  from the after store, as prompt §1.3 says.
- **Value rows pair one for one.** Each WKB object's sample redshifts are chosen outside the repair, by `main.py`'s
  work lists and the numerical parent's stop. The three-e-fold refusal of $G$'s samples is the old production's
  (log 23 lines 115–116, "as in production"). So `TkWKBValue`, `GkWKBValue` and `GkSourceValue` have the same row sets
  in both stores.
- **The spec report.** Each spec pairs rows. The two key specs substitute every WKB record of their class, and the
  solver spec redirects every WKB row's solver reference. The two solver rows keep their own identities, and so stay
  unpaired: that is the table's first row.
- **`rho_reuse` and `stage_1_RHS_evaluations`** are among `GkWKBIntegration`'s metadata and counts. They exist in the
  before stores only, and `GkWKBIntegration` is inside, so they come under P3 here, not P1.

---

## P3. The inside classes: the largest move expected

**Notation.**
- "0" means bit-identical.
- $\epsilon_\theta$ and $\epsilon_M$ are the repair's phase and amplitude moves, prompt 19 lines 437–441:

  | | $\epsilon_\theta$ (rad), $\lvert R_{\rm eff}.\delta - \rho.\delta\rvert$ | $\epsilon_M$, $\lvert M_h/M_{\rm prod}-1\rvert$ |
  |---|---|---|
  | LambdaCDM $T$ | $1.34\times10^{-4}$ | $1.21\times10^{-5}$ |
  | LambdaCDM $G$ | $1.31\times10^{-8}$ | negligible, $\le10^{-8}$ (prompt 17's class) |
  | QCD $T$ | $9.88\times10^{-3}$ | $5.58\times10^{-3}$ |
  | QCD $G$ | $1.39\times10^{-3}$ | $2.35\times10^{-4}$ |

- **Which prompt moved which sector.** All of $T$'s move is prompt 22's. Under prompt 23, $T$'s stored values are
  identical in `float.hex` but for the solver labels (G record Q6, lines 79–83). $G$'s move is prompt 23's and the
  rectifier's removal.
- **What the stored phase is, at both trees.**
  - **Before:** $\theta + \delta\Theta = -[k\,\tau.\delta(z_{\rm init},z) + \rho.\delta(z_{\rm init},z)] + \delta\Theta$,
    counted from $z_{\rm init}$ (`261f53eb0:ComputeTargets/TkWKBIntegration.py:541`–`556`).
  - **After:** $\Theta_j = -[k\,\tau.\delta(z_{a_j},z) + R_{a_j} - R] + \delta_j$, counted from the piece's anchor
    $z_{a_j}$ (`ComputeTargets/TkWKBIntegration.py:106`–`115`; T record lines 160–167).
  - **On piece 0**, $z_{a_0} = z_{\rm init}$, so the two differ by the repair alone.
  - **On a piece $j \ge 1$**, the count starts at $z_{a_j}$ and $c_j$ is reduced modulo $2\pi$ (log 23 lines
    384–388). So `theta_div_2pi` and `theta_residual` differ there by whole cycles, as well as by the repair.
- $|\Delta|/|a|$ is unbounded near a zero of an oscillating column. Those columns are predicted against the envelope
  (or the amplitude), as prompts 22 and 23 scored them.

### `TkWKBIntegration` (rows)

| column | LambdaCDM (one piece) | QCD (pieces) | source |
|---|---|---|---|
| `rho_gauss_order` / `ep_*` | substituted by the key spec, compared through the identity | the same | P2 |
| `phase_solver_serial`, `friction_solver_serial` | 0 under the row spec | 0 | P2 |
| `z_min_serial`, `z_samples`, `z_init`, `T_init`, `Tprime_init`, `init_efolds_subh` | 0 | 0 | the numerical parent and the work list (dependencies §1) |
| `has_WKB_violation`, `WKB_violation_z`, `WKB_violation_efolds_subh` | 0 | 0 | the same first-sample LG test at both trees (dependencies §1) |
| `cos_coeff` | 0 (0.0 at both) | 0 | `261f53eb0` `:523`; T record line 171 ff. |
| `sin_coeff` ($B$ before; `pieces[0].B` after) | relative $\lesssim \epsilon_M = 1.2\times10^{-5}$ | relative $\lesssim 5.6\times10^{-3}$ | prompt 19 lines 437, 440 |
| `stage_*_steps`, `stage_*_RHS_evaluations`, `friction_*` counts | differ (another solver); not bounded | differ | log 22 line 355 (`test_stage_and_friction_data`) |
| `metadata` | differs: other keys (`solver`, `pieces`, `kc_intervals`, `K_steps`, …) | differs | `ComputeTargets/TkWKBIntegration.py:353`–`362` |
| `validated` | 0 | 0 | |
| timing, `label` | volatile | volatile | prompt §2.5 |

### `TkWKBValue`

| column | LambdaCDM | QCD | source |
|---|---|---|---|
| `H_ratio`, `friction`, `omega_WKB_sq`, `WKB_criterion`, `analytic_T_rad`, `analytic_Tprime_rad`, `analytic_T_w`, `analytic_Tprime_w` | 0 | 0 | the same closed forms at the same $z$ (dependencies §1) |
| `theta_mod_2pi` | $\lesssim 1.5\times10^{-4}$ rad ($\epsilon_\theta+\epsilon_M$); $2\pi$ less that across a wrap | $\lesssim 1.6\times10^{-2}$ rad, with the same caveat at a wrap | prompt 19 lines 437, 440 |
| `theta_div_2pi` | 0, but $\pm1$ where the moved phase crosses a multiple of $2\pi$ | piece 0 as LambdaCDM; piece $\ge1$ shifted by about the cycles between $z_{\rm init}$ and the anchor, not bounded | log 23 lines 384–388; T record lines 162–164 |
| `theta_residual` (before $\delta\Theta - \rho.\delta$; after $\varphi$) | $\lesssim 1.5\times10^{-4}$ rad | piece 0 $\lesssim 1.6\times10^{-2}$; piece $\ge1$ by whole multiples of $2\pi$, plus that | T record lines 162, 173; log 22 lines 360–361 |
| `T_WKB` | $\lesssim 1.5\times10^{-4}$ of the envelope | $\lesssim 1.6\times10^{-2}$ of the envelope | prompt 19 lines 437, 440 |
| `M`, `dlnM_dz`, `omega`, `piece_index` | after only (columns only in B) | the same | T record line 172 |

### `TkWKBPiece`

Only in the after store (P2).

### `GkWKBIntegration` (rows)

| column | LambdaCDM | QCD | source |
|---|---|---|---|
| `rho_gauss_order` / `ep_*`, `solver_serial` | as for $T$ | as for $T$ | P2 |
| `z_source_serial`, `z_min_serial`, `z_samples`, `z_init`, `G_init`, `Gprime_init`, `init_efolds_subh`, `has_WKB_violation`, `WKB_violation_*` | 0 | 0 | the numerical parent or the analytic seed, and the work list |
| `cos_coeff` | 0 | 0 | |
| `sin_coeff` | relative $\lesssim 10^{-8}$ | relative $\lesssim 2.4\times10^{-4}$ | prompt 19 lines 438, 441 |
| `stage_*` counts, `metadata` | differ (another solver; `rho_reuse` and the residual's keys before only) | differ | prompt §2.5; log 23 deviation 9 |
| timing, `label` | volatile | volatile | |

### `GkWKBValue`

| column | LambdaCDM | QCD | source |
|---|---|---|---|
| `H_ratio`, `omega_WKB_sq`, `WKB_criterion`, `analytic_G_rad`, `analytic_Gprime_rad`, `analytic_G_w`, `analytic_Gprime_w` | 0 | 0 | closed forms |
| `theta_mod_2pi` | $\lesssim 2\times10^{-8}$ rad; $2\pi$ less across a wrap | $\lesssim 1.6\times10^{-3}$ rad, with the same caveat | prompt 19 lines 438, 441 |
| `theta_div_2pi` | 0 but at a wrap | piece 0 as LambdaCDM; piece $\ge1$ by whole cycles, not bounded | log 23 lines 384–388 |
| `theta_residual` | $\lesssim 2\times10^{-8}$ rad | piece 0 $\lesssim 1.6\times10^{-3}$; piece $\ge1$ by multiples of $2\pi$ as well | log 23 lines 134–135 |
| `G_WKB` | $\lesssim 2\times10^{-8}$ of the amplitude | $\lesssim 1.7\times10^{-3}$ of the amplitude | prompt 19 lines 438, 441 |
| `amplitude`, `omega`, `piece_index` | after only | the same | G record Q1 lines 42–43 |

### `GkWKBPiece`

Only in the after store (P2).

### `GkSourceValue` (and `GkSource` rows)

- **`GkSource` rows:** 0, but for `parents_digest`, which is volatile. `primary_WKB_largest_z` and
  `numeric_smallest_z` depend on which values exist, not on their values (`ComputeTargets/GkSource.py:310`–`323`).
- **Numerical and closed-form columns:** `G`, `Gprime`, `H_ratio`, `omega_WKB_sq`, `WKB_criterion`, `analytic_G_rad`,
  `analytic_Gprime_rad` and `z_init` are 0.
- **The WKB columns copied from `GkWKBValue`:** `theta_mod_2pi`, `theta_residual`, `G_WKB` and `new_G_WKB` move as
  `GkWKBValue`'s do, and `sin_coeff` as `GkWKBIntegration`'s.
- **`theta_div_2pi` moves on any WKB value** where the before store's rectified count differs from the after store's
  producer count:
  - The rectifier shifted counts at 162 of 165 values at QCD $k$ index 22, 57 of 152 at 40, 145 of 147 at 49, and 0
    of 124 at LambdaCDM index 22 (log 23 lines 384–388).
  - `eba7455b6`'s message says "the stored theta_div_2pi moves on every WKB value".
  - So: LambdaCDM, wherever the producer's count moved (a wrap, as for `GkWKBValue`); QCD, on piece $\ge1$ by whole
    cycles, not bounded.
- **`abs_G_WKB_err`, `rel_G_WKB_err`:**
  - After: exactly 0.0 where set, since `G_WKB` is `amplitude * sin(theta_mod_2pi)` exactly (G record Q1, line 43;
    `ComputeTargets/GkSource.py:352`).
  - Before: rounding, $\lesssim 10^{-15}$ relative.
- **`raw_theta_div_2pi`:** before only, a column only in A (prompt §1.3; `eba7455b6`).
- **`amplitude`, `omega`, `piece_index`:** after only, columns only in B.

### `GkSourcePolicyData`

| column | LambdaCDM | QCD | source |
|---|---|---|---|
| `type`, `quality`, `crossover_z` | 0 | 0 | region bounds only, `ComputeTargets/GkSourcePolicyData.py:376`–`520` |
| `Levin_z` | 0 | 0, unless a source's $\lvert d\theta/d\log(1+z)\rvert$ lies within the repair of `Levin_threshold`; then one source-grid node | `:318`–`330`: $-k(1+z)/H$ dominates; only $d\varphi/d\log(1+z)$ moves |
| `metadata.Levin_z_dtheta_dlogz` | absolute $\lesssim 10^{-8}$ (estimate) | absolute $\lesssim 10^{-3}$ (estimate) | the change in $d\varphi/d\log$, prompt 19's $\epsilon_\theta$ for $G$; an estimate, not measured |

### `QuadSourceIntegral`

| column | LambdaCDM | QCD | source |
|---|---|---|---|
| `b`, `analytic_rad`, `eta_source_max`, `eta_response` | 0 | 0 | the background and the arguments |
| `numeric_quad`, `numeric_quad_converged`, `numeric_quad_*` counts | 0 (no declared points: the partition is unchanged) | 0 expected. A declared point is an edge only inside its factor's oscillatory range, so it never splits an all-smooth sub-interval. Each share is `log_width / total_log_width`, and a rounding change of one ulp in that sum could move a row at quad's own tolerance | `ComputeTargets/QuadSourceIntegral.py:431`–`454`, `:854`, `:896` |
| `WKB_Levin`, `total` | relative $\lesssim \max(1.5\times10^{-4},$ the row's requested tolerance$)$ | relative $\lesssim \max(1.6\times10^{-2},$ tolerance$)$, more where the integral cancels | $T$'s repair on LambdaCDM; $T$'s and $G$'s on QCD, prompt 19 lines 437–441 |
| `total_abserr`, `total_converged`, `total_within_request`, `total_phase_limited`, `WKB_Levin_*` counts, `WKB_phase_spline_chunks` | differ (another integrand); a flag may flip in a marginal row | differ | |
| `metadata` | differs: `partition` gains `declared_points` (empty on LambdaCDM) | differs: `declared_points` holds $T_q$'s, $T_r$'s and $G$'s points | log 23 deviation 10 |
| timing, `label` | volatile | volatile | |

### `OneLoopIntegral`

`compute` is a stub (`ComputeTargets/OneLoopIntegral.py:98`), so no rows are expected, as in R35 (0 rows).

---

## P4. Pieces

- **LambdaCDM:** every `TkWKBIntegration` and `GkWKBIntegration` object has **exactly one piece**, `piece_index` 0,
  and every value row has `piece_index` 0. LambdaCDM declares no break point, so it has no re-match (T record Q3,
  line 77; Q1 lines 39–40, "LambdaCDM 1 per cell").
- **QCD:** every object has **$1 + n$ pieces**, where $n$ is the number of declared points strictly inside its WKB
  range. QCD's points, from T record §4.2 lines 265–270, are $z = 8.6448\times10^{11}$, $1.1872\times10^{10}$ and
  $4.2534\times10^{7}$.
  - $T$'s WKB range runs from $z_{\rm init}$ down to the bottom sample. $G$'s runs from its anchor, the numerical stop
    or $z_s$, down to the bottom sample.
  - Prompt 22 found 2–4 pieces per $T$ cell (T record line 40). Prompt 23 found 2–4 per seeded $G$ object and up to 2
    per pure-WKB one (G record lines 41–42).
  - Each piece's value rows are those of its own range, so the per-piece counts sum to the object's `TkWKBValue` or
    `GkWKBValue` rows.
- **Partition edges (prompt Q4):**
  - LambdaCDM: every `QuadSourceIntegral` row has as many regions before as after.
  - QCD: an after row has one extra edge for each declared point strictly inside the integration range and inside
    the oscillatory range of $T_q$, $T_r$ or $G$, deduplicated. The before tree has none of these
    (`build_partition`'s declared-points loop, `ComputeTargets/QuadSourceIntegral.py:431`–`454`, arrived with prompts
    22 and 23). Those edges inside $G$'s oscillatory range are $G$'s points.
