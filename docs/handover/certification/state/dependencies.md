# The dependency table (`handover` prompt 24 §1.2)

**Written:** 2026-12-16, in Part A, before any code of the prompt changed. It decides which classes of the store
inventory must be bit-identical across the rehearsal pairs (P1, Q1), and which the phase repair is meant to move (P3,
Q3).

**The two trees:**
- **before** `261f53eb0`, prompt 22's parent (`git log -1 d5810a082^`);
- **after** `b99d38bdb`, the dispatch SHA of Part A (head of `handover-remedial`). Part A's code commit changes only
  `tools/store_value_diff.py` and its tests, so the after tree's production code is this one.

**How it was read.** Each tree's `config.datastore.factories` was given to `datastorekit.store_inventory`'s
`inventory_classes` and `inventory_specs`, and each class's spec, columns and value tables were listed, in a
worktree of each tree. Both trees have the same 21 classes in the same order:

`version`, `store_tag`, `redshift`, `wavenumber`, `tolerance`, `LambdaCDM`, `QCD_Cosmology`, `IntegrationSolver`,
`GkSourcePolicy`, `QuadSourcePolicy`, `wavenumber_exit_time`, `BackgroundModel`, `TkNumericIntegration`,
`TkWKBIntegration`, `GkNumericIntegration`, `GkWKBIntegration`, `GkSource`, `GkSourcePolicyData`, `QuadSource`,
`QuadSourceIntegral`, `OneLoopIntegral`.

The specs differ only in `TkWKBIntegration` and `GkWKBIntegration` (§2). The production code that differs between the
trees is `git diff --stat 261f53eb0 b99d38bdb -- . ':!docs' ':!prompts'`. Outside tests, it is:
- the WKB producers and their factories;
- `TkSourceFunctions`, `GkSourcePolicyData`, `GkSource` and `QuadSourceIntegral`;
- `exact_phase*.py` and `primitive_phase.py`;
- `phase_residual.py` and `Quadrature/integrators/WKB_phase_function.py`, both deleted;
- `ComputeTargets/source_grid_density.py`, new;
- `main.py`, `config/`, `StoreFixtures/`, the extract scripts and this tool.

Three of these changes look as if they could reach an "outside" class. None does:
- **`main.py`** changes only comments, the phase solver's label (§2), and the module it imports
  `phase_residual_integrand` and `residual_node_range` from. Both are equal by AST, without docstrings, to
  `261f53eb0:ComputeTargets/phase_residual.py`'s, and so are `SECTORS`, `_SECTOR_FUNCTIONS`, `_check_sector` and
  `RESIDUAL_WKB_REGION_MARGIN`. So the source grid (`main.py:784` `source_grid_spacing_profile`, imports at
  `main.py:33`) is computed by the same code.
- **`ComputeTargets/TkNumericIntegration.py`**, **`ComputeTargets/GkNumericIntegration.py`**,
  **`ComputeTargets/exact_phase.py`** and **`LiouvilleGreen/WKBtools.py`** change in comments only.
- **`config/datastore.py`** and **`config/sharding.py`** add the two piece tables, and nothing else.

---

## 1. One row per class

"HEAD" line numbers are at `b99d38bdb`. **Outside**: the class reads nothing the phase repair changed, and its values
must be bit-identical (Q1). **Inside**: a WKB class, or one that reads one, directly or through a descendant.

| class | identity (spec at HEAD) | computed from | verdict |
|---|---|---|---|
| `version` | `label` (`ObjectFactories/version.py:47`) | the run's version label, written by the pool | **outside** |
| `store_tag` | `label` (`ObjectFactories/store_tag.py:47`) | `main.py`'s labels (`main.py:1186`–`1207`); the source-grid label hashes the grid, which is unchanged | **outside** |
| `redshift` | `z` (`ObjectFactories/redshift.py:133`) | the source and response grids, `main.py:4227` (`convert_to_redshifts`), from `source_grid_spacing_profile` (`main.py:784`). Its functions are AST-equal at both trees (above) | **outside** |
| `wavenumber` | `k_inv_Mpc` (`ObjectFactories/wavenumber.py:126`) | the command line's $k$ grid (`main.py:4211`) | **outside** |
| `tolerance` | `log10_tol` (`ObjectFactories/tolerance.py:56`) | constants (`main.py:4262`–`4269`) | **outside** |
| `LambdaCDM` | six parameters (`ObjectFactories/LambdaCDM.py:93`) | the model's constants | **outside** |
| `QCD_Cosmology` | eight parameters (`ObjectFactories/QCD_Cosmology.py:128`) | the model's constants | **outside** |
| `IntegrationSolver` | `label`, `stepping` (`ObjectFactories/integration_metadata.py:58`) | the labels `main.py:4286`–`4310` asks for. Six rows are the same at both trees. **The phase solver's row differs**: `wkb-primitive`/4 before, `exact-phase`/0 after (§2) | **outside**, but for that one row at each tree (P2) |
| `GkSourcePolicy` | `Levin_threshold`, `numeric_policy` (`ObjectFactories/GkSourcePolicy.py:69`) | constants (`main.py:4324`–`4330`) | **outside** |
| `QuadSourcePolicy` | the same (`ObjectFactories/QuadSourcePolicy.py:106`) | constants (`main.py:4343`–`4345`) | **outside** |
| `wavenumber_exit_time` | `k`, `cosmology` (polymorphic), `atol`, `rtol`, `cosmology_type`, `stepping` (`ObjectFactories/wavenumber.py:385`) | the background and $k$ (`CosmologyConcepts/wavenumber.py:700`); unchanged | **outside** |
| `BackgroundModel` (+ `BackgroundModelValue`) | cosmology, `z_init`, Gauss orders, source-grid digest (`ObjectFactories/BackgroundModel.py:881`) | `compute_background` (`ComputeTargets/BackgroundModel.py:390`), unchanged; the grid digest of an unchanged grid | **outside** |
| `TkNumericIntegration` (+ `TkNumericValue`) | model, $k$, tolerances, `z_init`, `break_point_kind` (`ObjectFactories/TkNumericIntegration.py:636`) | `compute` (`ComputeTargets/TkNumericIntegration.py:341`), changed in a comment only | **outside** |
| `TkWKBIntegration` (+ `TkWKBValue`, + `TkWKBPiece` after) | model, $k$, numeric parent; leaves `rho_gauss_order` before, the six `ep_*` after (`ObjectFactories/TkWKBIntegration.py:1031`) | `Tk_WKB_payload` on `cached_exact_phase` (`ComputeTargets/TkWKBIntegration.py:164`, `:209`), values assembled at `:283`–`:321` and `store()` `:808`–`:873`. Before: `WKB_phase_function` on the residual $\rho$ | **inside** |
| `GkNumericIntegration` (+ `GkNumericValue`) | model, $k$, tolerances, `z_source`, `break_point_kind` (`ObjectFactories/GkNumericIntegration.py:634`) | `compute` (`ComputeTargets/GkNumericIntegration.py:315`), changed in a comment only | **outside** |
| `GkWKBIntegration` (+ `GkWKBValue`, + `GkWKBPiece` after) | model, $k$, `z_source`, numeric parent (nullable); leaves `rho_gauss_order` before, the six `ep_*` after (`ObjectFactories/GkWKBIntegration.py:1017`) | `Gk_WKB_payload` on `cached_exact_phase` (`ComputeTargets/GkWKBIntegration.py:104`, `:149`). Before: `WKB_phase_function` on $\rho$ | **inside** |
| `GkSource` (+ `GkSourceValue`) | model, $k$, `z_response`, and the parent set `GkSource_parents` of (`z_source`, `GkNumericIntegration`, `GkWKBIntegration`) (`ObjectFactories/GkSource.py:848`) | `assemble_GkSource_values` (`ComputeTargets/GkSource.py:179`) copies each `GkWKBValue` into a `GkSourceValue` (`:273`–`:352`). The rectifier is gone since `eba7455b6` (`:191`–`:199`) | **inside**. Its identity reaches `GkWKBIntegration`'s through the parent set |
| `GkSourcePolicyData` | `source` (`GkSource`), `policy`, $k$ (`ObjectFactories/GkSourcePolicyData.py:177`) | `apply_GkSource_policy` (`ComputeTargets/GkSourcePolicyData.py:58`): the classification `_classify_crossover` (`:363`) reads region bounds only. `Levin_z` reads the WKB phase through `_build_phase` (`:167`, `:300`–`:330`) | **inside** (identity through `GkSource`) |
| `QuadSource` (+ `QuadSourceValue`) | model, $q$, $r$, `Tq`, `Tr`, both `TkNumericIntegration` (`ObjectFactories/QuadSource.py:542`) | `compute_quad_source` (`ComputeTargets/QuadSource.py:107`) reads `Tq.values` and `Tr.values` only (`:120`–`:121`), numerical $T$ | **outside** |
| `QuadSourceIntegral` | model, policies, $k$, $q$, $r$, `z_response`, `z_source_max`, tolerances, `source`, `data` (`GkSourcePolicyData`), `Tq_numeric`, `Tq_WKB`, `Tr_numeric`, `Tr_WKB` (`ObjectFactories/QuadSourceIntegral.py:982`) | `evaluate_QuadSource_integral` (`ComputeTargets/QuadSourceIntegral.py:787`): `TkSourceFunctions` of the $T$ WKB rows (`:832`–`:833`), $G$'s functions through `GkSourcePolicyData`, the partition with every factor's declared points (`:314`, `:431`–`:441`) | **inside** (identity through `TkWKBIntegration` and `GkSourcePolicyData`) |
| `OneLoopIntegral` | model, $k$, `z_response`, tolerances (`ObjectFactories/OneLoopIntegral.py:341`) | `compute` is a stub (`ComputeTargets/OneLoopIntegral.py:98`). R35 holds 0 rows, and so will these builds | **inside** by design, but no rows expected |

**Inside a class, some columns are computed as before.** They are predicted bit-identical in P3:
- **`TkWKBValue` and `GkWKBValue`:** `H_ratio`, `omega_WKB_sq`, `WKB_criterion` and the four `analytic_*` columns are
  formed from the same closed forms at the same $z$ at both trees. At HEAD they are at
  `ComputeTargets/TkWKBIntegration.py:296`–`:300`, `:310` and `:838`–`:845`; at `261f53eb0` at that file's
  `:569`–`:585`. `friction` is `friction_F.delta(z_init, z)` from the background's table at both trees (HEAD `:314`).
- **`TkWKBIntegration`:** `has_WKB_violation`, `WKB_violation_z` and `WKB_violation_efolds_subh` are the first sample
  whose LG criterion exceeds 1, at both trees (HEAD `:284`–`:305`; before, `WKB_phase_function.py:362`–`:382`).
  `T_init`, `Tprime_init` and `z_init` come from the numeric parent, and `init_efolds_subh` from `z_init` (HEAD
  `:825`–`:826`).
- **`GkSourcePolicyData`:** `type`, `quality` and `crossover_z` come from the source's region bounds only
  (`ComputeTargets/GkSourcePolicyData.py:376`–`:520`).
- **`QuadSourceIntegral`:** `numeric_quad` integrates $G$'s numerical spline against the `QuadSource` spline
  (`ComputeTargets/QuadSourceIntegral.py:1815`, `:1830`–`:1836`). Each sub-interval's tolerance share is its log-width
  over the partition's total (`:896`). A declared point is an edge only inside its factor's oscillatory range, so it
  cannot split a `quad` sub-interval. `analytic_rad`, `eta_source_max`, `eta_response` and `b` read the background or
  the arguments only.

---

## 2. What exists at one tree only

| what | before (`261f53eb0`) | after (`b99d38bdb`) |
|---|---|---|
| **key column** of `TkWKBIntegration` | `rho_gauss_order` = 4 (`ComputeTargets/phase_residual.py:90` `RHO_GAUSS_ORDER`) | `ep_kc_degree` 24, `ep_kc_tol` 1e-11, `ep_k_tol` 1e-11, `ep_junction_efolds` 5, `ep_junction_span` 150.0, `ep_top_efolds` 2 (`ObjectFactories/exact_phase_key.py:22`, values from `ComputeTargets/exact_phase.py:72`–`:85` through `exact_phase_settings()` `:117`) |
| **key column** of `GkWKBIntegration` | `rho_gauss_order` = 4 | the same six `ep_*` |
| **solver row** (`IntegrationSolver`) named by `TkWKBIntegration.phase_solver_serial`, `.friction_solver_serial` and `GkWKBIntegration.solver_serial` | `label` `wkb-primitive`, `stepping` 4 (`Quadrature/integrators/WKB_phase_function.py:110`–`:112`) | `label` `exact-phase`, `stepping` 0 (`ComputeTargets/exact_phase_solver.py:18`–`:25`; `main.py:4304`–`:4308`) |
| **table** `TkWKBPiece` (value table of `TkWKBIntegration`, ordinal `piece_index`) | absent | `ObjectFactories/TkWKBIntegration.py:1058` |
| **table** `GkWKBPiece` (value table of `GkWKBIntegration`, ordinal `piece_index`) | absent | `ObjectFactories/GkWKBIntegration.py:1045` |
| **columns** of `TkWKBValue` | — | `M`, `dlnM_dz`, `omega`, `piece_index` |
| **columns** of `GkWKBValue` | — | `amplitude`, `omega`, `piece_index` |
| **columns** of `GkSourceValue` | `raw_theta_div_2pi` | `amplitude`, `omega`, `piece_index` |

- **Neither solver is in a WKB row's identity.** Both are non-key reference columns, compared through the named row's
  reference digest (the inventory spec names `model`, `k` and `numeric`, and for $G$ `z_source`). Without a pairing,
  each WKB row's solver reference differs, even where its identity pairs.
- **The identity cascade.** A WKB row's key leaves differ, so its reference digest differs. That reaches:
  - `GkSource`, through its parent set's `wkb` members;
  - `GkSourcePolicyData`, through `source`;
  - `QuadSourceIntegral`, through `Tq_WKB`, `Tr_WKB` and `data`;
  - every value row of each of these, through its parent's identity.

  Nothing else names a WKB row.

---

## 3. The volatile kinds (§2.5)

These are levin-phase-floor 08's and 09's (09 `rehearsal/log.md`, P2 row): timing, the job-name `label`, and
`parents_digest`. `parents_digest` is a digest of the parent set's serials, so it differs between any two builds.
`rho_reuse` is 09's name for the differences a reused residual table makes in `GkWKBIntegration` (its metadata keys
`rho_reused`/`rho_evals`, and `stage_1_RHS_evaluations`). It exists in the before stores only, and `GkWKBIntegration` is
inside, so it falls under P2/P3 here, not under P1.
