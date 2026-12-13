# handover prompt 15, step 2 — what `levin-phase-floor` 08's census rebuilt, and what it read as stored

Written 2026-12-13 on the Mac Studio (`mps026298`), from the census's scripts and one unit's checkpoint record, before
the join. Every path is read at the dispatch SHA `c9a59b06` unless it is under `var/`.

## Sources read

- The scripts the census ran. Every unit's checkpoint record names their SHA-256 (`data.scripts_sha256`, read from the
  first record, `out/step2_checkpoint_shape.txt`). Three of them are byte-identical to the committed copies under
  `docs/levin-phase-floor/07d/census/scripts/` (`harness.py` `17f66120…`, `rebuild.py` `dd6aafca…`, `rerun.py`
  `6efcfa11…`). `worker.py` (`a2e598e7…`) is byte-identical to `docs/levin-phase-floor/08/census/scripts/worker.py`.
  The copies the run used, `var/levin-phase-floor-08/census/scripts/`, hash the same. The command and its output are in
  `out/step2_script_hashes.txt`.
- `docs/levin-phase-floor/08/census/verification.md`, `KEPT_ON_MAC_STUDIO.txt`, and
  `docs/levin-phase-floor/08/census/scripts/prov.py`.
- One unit's record: the checkpoint's line 0, unit `h-1e-7-2-32862` (`out/step2_checkpoint_shape.txt`).

## The tree

- `prov.py` lines 1–6: "07d's census re-run at 08's code commit 51ed6f69, Ray-free, on the Mac Studio … one tree,
  ``h``: Part C's dispatch SHA ``2fe8c438`` …, whose code is the code commit ``51ed6f69``'s".
- The unit record has `tree_head` `2fe8c438e754b73642c482762c6b0c369f0c2a59` and `tree_status_short` `''`. Its
  `modules.all_in_tree` is `True` and `modules.foreign` is empty.
- The census's `verification.md`: "18,560 of 18,560 units: modules from h, no variant, no foreign module, no Ray".

## Rebuilt in-process at 08's code (per unit, or once per worker through the producer cache)

1. **`QuadSourceIntegral` itself.** This is the integral, the partition, `total`, `total_abserr`, `total_converged`
   and `analytic_rad`.
   - `harness.py` 63–66: "``compute_QuadSource_integral.remote``. ``QuadSourceIntegral.compute()`` dispatches its work
     with it. The stand-in runs the undecorated production function (``compute_QuadSource_integral._function``) in
     this process".
   - `worker.py` 3213: `ref = rb["work"].compute(payload=rb["compute_payload"])`.
   - `rebuild.py` `_rebuild_row_census` docstring: "Then main.py's own build_QuadSourceIntegral_payload and the work
     object, per row".
2. **`QuadSource`.** The source $f$, splined.
   - `rebuild.py` 35: "**``QuadSource`` is recomputed in-process** … ``rebuild_row`` computes the row's ``QuadSource``
     as ``main.py`` would compute it at this tree".
   - The unit records `qs_check`: `n_stored 559`, `n_recomputed 562`, `n_common_differing_columns 0`,
     `added_is_B1s true`.
3. **The WKB producers, `GkWKBIntegration` and `TkWKBIntegration`.**
   - `rebuild.py` 1–9 (06a): "the row's ``GkSourcePolicyData`` (with its ``GkSource``), ``TkWKBIntegration``s,
     ``TkNumericIntegration``s and ``QuadSource`` come from the cache, each computed once (``_rebuild_row_census``),
     through the same functions ``_rebuild_row_rerun`` calls".
   - `rerun.py` 5–7: "``rerun_row`` re-runs, in this process and under the tree on ``PYTHONPATH``, every
     ``GkWKBIntegration`` whose value at the row's ``z_response`` its ``GkSource`` is assembled from, and the
     ``TkWKBIntegration`` of each of ``q`` and ``r``."
   - `rerun.py` 10–11: "**Each producer is re-run from what A3 v2 stores** (… "from its stored ``z_init``, initial
     data, ``z_sample`` and model, through the producer's own code")".
   - The unit's `cache_built` lists `producers_G` (k 2), `producers_T` (modes 1 and 2), `Gk` (k 2, $z_{\rm response}$
     12) and `QuadSource` (q 1, r 2).
4. **`GkSource` and `GkSourcePolicyData`.**
   - `rerun.py` 7–8: "Then it assembles the ``GkSource`` and computes the ``GkSourcePolicyData`` from them."
   - `harness.py` 31–37: the stand-ins `assemble_GkSource_values.remote` (`GkSource.compute()`) and
     `apply_GkSource_policy.remote` (`GkSourcePolicyData.compute()`) "run the function's own body in-process".
   - The unit records `GkPolicy`, with `type`, `quality`, `crossover_z` and `Levin_z`.
5. **The transfer functions' consumers.** `TkSourceFunctions` (the two-region $T_q$ and $T_r$, with their
   Liouville–Green seam) and `GkSourceFunctions`. These are built inside `evaluate_QuadSource_integral`
   (`ComputeTargets/QuadSourceIntegral.py`, "Tq_f = Tk_functions_builder(model, q.k, Tq_numeric, Tq_WKB)") from the
   objects above. The unit's `modules.files` names `ComputeTargets.TkSourceFunctions` and
   `ComputeTargets.primitive_phase` from the tree h.
6. **The Bessel phase objects** of the oracle (`analytic_rad`).
   - `rebuild.py` `build_context`, "main.py:1252-1294 Bessel phase objects": `bessel_phase(0.5 + b_value, …)` and
     `bessel_phase(2.5 + b_value, …)`, built in-process.

## Read from A3 v2 as stored

The census read A3 v2 through 06's **certified scratch copy** of it, read-only (route (B)).
- `prov.py` 269–270: "Route (B), as in 06: h reads, read-only, 06's certified scratch copy of A3 v2
  (var/levin-phase-floor-06/wider/state/a3v2_copy/), since no post-06 tree can open A3 v2 itself."
- The census's `verification.md`: "The scratch copy is EQUAL to its certification before, at stop 2, before the
  launch, after the census and at the end".
- The copy has since been retired; only its sidecar is left at that path.

Step 3 checks, bit for bit, that each unit's stored row is A3 v2's own row.

What was read as stored:
- **The numeric $T_k$ rows (`TkNumericIntegration`).** `rebuild.py` `CensusCache` docstring: "per mode: the full
  TkNumericIntegration lookup and the TkWKBIntegration re-run". They are read, not re-integrated.
- **The numeric $G_k$ values (`GkNumericIntegration` / `GkNumericValue`).** `rerun.py` 31–32: "the ``GkSource``:
  ``GkSource.compute()`` with the numeric values production's reader returns (``GkNumericValue.read_batch``,
  unchanged by prompt 06)".
- **The WKB producers' starting data.** Their `z_init`, initial data, `z_sample` and parent are read from the stored
  integration rows (`rerun.py` 10–22), and then the producers are re-run from them.
- **The grids, the background model, the exit times, the tolerances, the solvers and the tags.**
  - `rebuild.py` 76–78: "Mirrored … the top level (tolerances, solvers, policies, the k sample) and ``run_pipeline``'s
    steps 0-2 (exit times, the source grid, the response grid, the tags, the background model …)".
  - Each is a `pool.object_get` on the read-only pool. `harness.py` 74–75: "a miss that would insert raises
    ``ReadOnlyMiss``", so each must be found as stored.
  - The worker's context check records "rebuilt redshifts equal stored z exactly" (`worker_*_context.json`).
- **The stored `QuadSourceIntegral` row,** for comparison only. `worker.py` 3327:
  `data["stored"] = summarise_stored(rb["stored"])`, which holds `total`, `total_abserr`, `total_converged`,
  `WKB_Levin`, `numeric_quad` and `compute_time`.

## What a unit records, and where

- The checkpoint's `data.result` is `_slim_result` (`worker.py` 907). It holds `total`, `total_abserr`,
  `total_converged`, `total_phase_limited`, `numeric_quad`, `WKB_Levin`, `analytic_rad`, `compute_time` and
  `WKB_Levin_data`. **It holds no partition**, as the planning check found.
- The checkpoint's `data.calls` holds one summary per group call (`_summarise_call_06g`): its `regime`, `group`,
  `x_span`, `value`, `abserr`, `converged`, `num_regions`, `max_depth`, `depth_max` and so on.
- The checkpoint's `data.analytic_06h.h` holds the census's own analytic block: `value`, `abserr` and `converged`.
- **The partition at 08's code** is recorded only in the worker's pickle, `regions_<worker>.pkl`, in the run
  directory.
  - `worker.py` 3679: `"result_full": None if result is None else summarise_result(result)`.
  - `summarise_result` (`worker.py` 666): `"partition": json.loads(json.dumps(md.get("partition"), default=float))`.
  - The checkpoint gives each unit's offset, length and SHA-256 (`pickle`, `pickle_offset`, `pickle_length`,
    `pickle_record_sha256`).

## In three lines

1. **Rebuilt at 08's code (`51ed6f69`, tree h `2fe8c438`):**
   - `QuadSourceIntegral`'s whole evaluation, with its partition, groups and `analytic_rad`;
   - `QuadSource`;
   - the WKB producers `GkWKBIntegration` and `TkWKBIntegration`, re-run from their stored initial data;
   - `GkSource` and `GkSourcePolicyData`;
   - `TkSourceFunctions` and `GkSourceFunctions`;
   - the Bessel phases.
2. **Read as stored,** from 06's certified read-only scratch copy of A3 v2:
   - the numeric $T_k$ (`TkNumericIntegration`) and numeric $G_k$ (`GkNumericValue`) rows;
   - the WKB producers' starting data;
   - the background model, the exit times, the source and response grids, the tolerances, the solvers and the tags;
   - the stored `QuadSourceIntegral` row, kept only for comparison.
3. **Not in the checkpoint:** the partition at 08's code. It is in the worker pickles' `result_full`. The checkpoint
   holds the totals, `analytic_rad`, the per-group-call summaries and the analytic block.
