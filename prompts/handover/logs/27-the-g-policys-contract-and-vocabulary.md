# Log 27 — The $G$ policy's contract and vocabulary

## Part A — the reading

**Prompt:** prompts/handover/27-the-g-policys-contract-and-vocabulary.md, read at the dispatch SHA `e59d650ef`.
**Commit:** none (dispatch rule). The orchestrator commits after review.
**Model:** Claude Opus 5.5, in a Claude Code session on the laptop, as a dispatched sub-agent, with no sub-agents of
its own.
- **The worktree.** `../SecondaryGWKit-handover-27`, on `handover-27-policy` at `e59d650ef`. `HEAD` was the same at
  the start and at the end; `git status --short` was empty at the start.
- **Context** was compacted once, after the reading and before the scripts.

**Date:** 2026-12-18, about 11:00–12:25 UTC.
**Result:** PART A COMPLETE WITH DEVIATIONS; stopped at §2.4 for the user's choice.
- **The record.** [`docs/handover/g-policy/READING.md`](../../../docs/handover/g-policy/READING.md) answers Q1–Q7 in
  its §1 and sets out the three options in its §4.
- **Scripts and outputs.** `docs/handover/g-policy/scripts/` (two scripts, copied byte for byte from
  `var/handover-27/scripts/`) and `docs/handover/g-policy/out/` (their outputs, each naming its script's SHA-256).
- **Changed outside `docs/handover/g-policy/`:** this log and the board's row for 27. Not `docs/OPEN_ISSUES.md`, not
  the board's §3/§4, not `docs/UNFORMATTED_RECORDS.md` (the scripts are `black`-clean), no production file, no test,
  no fixture.

## The Gate

- **Worktree and SHA.** `../SecondaryGWKit-handover-27` at `e59d650ef7d6008f1fe978dad6bf94c220ea0f16`, `git status
  --short` empty. `CLAUDE.md` identical to the main checkout's.
- **`./venv/bin/python -m runregistrykit list`**, run in the main checkout at 11:17:12 GMT, saved to
  `var/handover-27/gate/runregistry-list.txt` (gitignored): **nothing `running` and nothing stale.** 133 runs, 131
  finished and 2 `unknown` (`a3-pilot` and `a3-pilot-resume`, 88 days old, no manifest; they predate the registry).
  The run the orchestrator named as the permitted exception, `handover-25-refs-20261218T102718`, was already `done`
  (32/32), so the exception was not needed.
- **The eight roots' counts**, taken by the orchestrator at the dispatch SHA (`var/handover-27/baselines/`), all OK:
  AdaptiveLevin 171, Collocation 26, CosmologyModels 39, LiouvilleGreen 156 (skipped 1), ObjectFactories 287,
  RunDrivers 137 (skipped 1), tools 75, ComputeTargets 853 (1577 s). Part A changes no code, so they were not
  re-run.

## §0.1's eight readings at `e59d650ef`

| # | Reading | Status | Lines at the dispatch SHA |
|---|---|---|---|
| 1 | `GkSourcePolicyData` is a classifier and $G$'s consumer | **Confirmed** | classifier `ComputeTargets/GkSourcePolicyData.py:58-84` (`apply_GkSource_policy`), `:275-336` (`_classify_Levin`), `:363-580` (`_classify_crossover`); consumer `:714-868` (`_create_functions`) |
| 2 | Only `type` and `crossover_z` reach a computed value | **Confirmed** | `QuadSourceIntegral.py:359-373` (partition edge), `:1836` (numeric path's refusal); `quality` read at `GkSourcePolicyData.py:300`, `main.py:3131-3139`, `:3227`, `:2886-2909`, `extract_common.py:734-738`, and in error text at `QuadSourceIntegral.py:498`, `:504`, `:1843`, `:1848`; `Levin_z` comment `GkSourcePolicyData.py:73-79` |
| 3 | `numeric_policy` has one reachable value | **Confirmed; lines moved** | `main.py:4321-4351` (was `:4321-4344`), `config/defaults.py:210-223`, `extract_GkSource_data.py:852-866`, `extract_QuadSourceIntegral_data.py:1192-1206`; the fixture's `"maximize-numeric"` at `StoreFixtures/real_store_fixtures.py:465` (`GkSourcePolicy`) and `:481` (`QuadSourcePolicy`) |
| 4 | There is no $T$ policy | **Confirmed** | `ComputeTargets/handover.py:61-79` (`handover_switch_node`, the largest node strictly below $z_{\rm init}$, no tolerance); `MetadataConcepts/QuadSourcePolicy.py:10-43` (docstring: no computation reads its fields); key `ObjectFactories/QuadSourceIntegral.py:200-202` |
| 5 | Two policies of each kind are built; the `5pt0` pair is read by nothing | **Confirmed** | `_5pt0` occurs in `main.py` only at `:1030`, `:1032` (signature), `:4321`, `:4339` (creation), `:4394`, `:4396` (call). Also: both readers create a `GkSourcePolicy` `5pt0` they never use (`extract_GkSource_data.py:852-866`, `extract_QuadSourceIntegral_data.py:1192-1206`) |
| 6 | The ungated dump is `validate_GkSourcePolicy_work`, `main.py:3227-3228`, firing on any `incomplete` row | **Corrected** | `validate_GkSourcePolicy_work` (`main.py:3221-3228`) is **never wired**: `GkSourcePolicy_queue` passes `validation_handler=None` (`:3262-3276`), and a grep finds the name only at its definition. So there is **no** ungated dump. The gated path (`:3131-3144`) lists only rows that **already existed** before the run (`obj.available`), and the dump itself, `dump_incomplete_GkSourcePolicy` (`:2813-2884`), reads `obj.z_response` (`:2817`), which `GkSourcePolicyData` does not have (`out/q3_routes.txt` §4): it would raise `AttributeError` inside a Ray task whose reference is discarded, flag or no flag |
| 7 | `crossover_z` is one super-horizon node on A3 v2's complete rows; it must not move | **Confirmed** | reproduced Ray-free: 71 of 71 `mixed`/`complete` rows at $3.1218665904\times10^{15}$, above every $k$'s $z_{\rm exit}$ (largest $1.39\times10^{14}$ at $k = 3\times10^8$) (`out/q2q3_geometry_a3v2.txt`) |
| 8 | `test_quadsource_integral.py` stands in for `GkSourcePolicyData` | **Confirmed** | `ComputeTargets/tests/test_quadsource_integral.py:211-212`, `FakeGkPolicy`: "GkSourcePolicyData as the integral reads it: type, crossover_z, Levin_z, functions" |

## Deviations from the prompt

1. **The realistic geometry does not come from `StoreFixtures/`.** `STRUCTURALLY REQUIRED`. §2.1 step 3 asks for
   `GkSource`s built from `real_store_fixtures` "where a real geometry is needed". The fixture store holds three
   `GkSource`s of 1–3 values whose value columns are placeholders (no numeric and no WKB data): no fixture has a
   real geometry. They are classified as they are (all `fail`, `out/q3_routes.txt` §1). The realistic `GkSource`s
   are built Ray-free from the test tree's production reproduction instead: the grids by
   `ComputeTargets/tests/wkb_reference.source_grid` (`SOURCE_GRID_V2`) and `winnow(12)`, every numeric $G$ row by the
   production `numeric_with_phase_cut._function` as `GkNumericIntegration` calls it, every `GkSource` by the
   production `assemble_GkSource_values._function`. Its fidelity is checked, not assumed: the rebuilt grids carry
   the recorded tags bit for bit, and A3 v2's census is reproduced in every cell (READING.md, preamble).
2. **The WKB rows' coverage is modelled, not computed.** `IMPLEMENTATION CHOICE`. The classifier reads only which
   $(z_s, z_{\rm resp})$ pairs have numeric and which WKB data, so each WKB row is taken to produce every response
   `main.py` asks of it; the stand-in values carry the coverage and placeholder numbers. The numeric side, and every
   stop point $z_{\rm init}$ that sets the seeded rows' range, are computed.
3. **Exit times by the production solver.** `IMPLEMENTATION CHOICE`, made after a first run. The first version of
   `q2q3_geometry.py` took $z_{e3}$, $z_{e4}$, $z_{e6}$ from `wkb_reference.horizon_exit_z` and $z_{\rm init}$ of the
   grid from `wkb_reference`'s constants; its A3 v2 run matched the census in every cell but its grid digests did not
   match the recorded tags. Both scripts now call `CosmologyConcepts.wavenumber._solve_horizon_exit`, as
   `find_horizon_exit_time` does, and every digest matches. The superseded outputs were deleted and every output in
   `out/` comes from the final scripts (their SHA-256s are below).
4. **Four scopes beyond A3 v2.** `IMPLEMENTATION CHOICE`. Q3 asks whether "the grid that ships" can reach each route.
   A3 v2 is the only scope with a census; prompt 24's L and Q scopes are the most recent stores built, and main.py's
   defaults (50 $k$, zend 0.1, both models) are the grid that ships. All five are classified.
5. **The `GkSource` payload's `metadata`.** `IMPLEMENTATION CHOICE`. `assemble_GkSource_values` returns no
   `metadata` key and `GkSource.__init__` requires one; the scripts supply `{}`, what the factory read supplies for an
   empty column.
6. **§2.3 (i)'s "the dump at `main.py:3227-3228` gated on `--dump-incomplete`" rests on §0.1 item 6, which does not
   hold.** `STRUCTURALLY REQUIRED`. READING.md §4 (i) states what holds instead (the validator is never wired, the
   gated dump reads a missing attribute) and asks the user whether a dump is wanted at all.
7. **Parallelism by `multiprocessing` (spawn), six workers.** `IMPLEMENTATION CHOICE`. No Ray; each worker rebuilds
   the grid and the background stand-in itself.

## Verification performed

- **The scripts** (SHA-256; each output's first line names it):
  - `q2q3_geometry.py` `7c6c0d36b44e0ac37b99b238b96412019e734141933e61d7d157b7d90d7caa03`;
  - `q3_routes.py` `73f53c6c5219e2c77a1d4a4c1f56f65670df828270ea5819656bf4b54ff626ee` (its output also names the
    `q2q3_geometry.py` it imports).
  The copies in `docs/handover/g-policy/scripts/` are byte-identical to `var/handover-27/scripts/` (`cmp`), and
  `black --check` passes on them, so `docs/UNFORMATTED_RECORDS.md` is unchanged.
- **The runs** (laptop, Python 3.13.16, six spawned workers, 11:40–12:16 GMT): A3 v2 87 s; prompt 24 L 53 s;
  prompt 24 Q 132 s; main.py's LambdaCDM defaults 461 s; main.py's QCD defaults 1401 s; `q3_routes.py` about 5 s.
  Each exited 0.
- **Fidelity of the reproduction.** Every rebuilt grid carries its recorded tag: A3 v2 `1740_8d1d43b6` /
  `145_c51d43ac`, prompt 24 L `1159_7139cb9c` / `97_d128e5d7`, prompt 24 Q `1468_9ef15300` / `130_83d8c56a`. A3 v2's
  census is reproduced in 8 of 8 rows of its by-$k$ table, its single `crossover_z` and its one `minimal` row
  (`out/q2q3_geometry_a3v2.txt`). Row counts equal prompt 24's (291 L, 390 Q).
- **Q2.** `_classify_crossover` against the policy-free rule, by `==` on `type`, `quality`, the crossover float and
  the crossover node's store id: 18,191 of 18,191 realistic `GkSource`s, 3 of 3 fixture `GkSource`s, 11 of 11
  hand-built. The rule's restated thresholds and bands are asserted equal to the module's
  (`check_rule_constants`).
- **Q3.** Routes reached: `fail` 53 (50 on main.py's LambdaCDM defaults, 3 on prompt 24 Q), all at the top response
  node and none consumed; band-9 `minimal` 23, all consumed; no `numeric`/`incomplete`, `WKB`/`incomplete`, no-overlap
  `mixed` or fallback `minimal`. Hand-built R1–R10 take every route (`out/q3_routes.txt` §2).
- **The tests that name these objects**, for §4's file lists (`grep -l 'GkSourcePolicy\|numeric_policy\|crossover_z\|QuadSourcePolicy\|Levin_z'`
  over the test roots and `StoreFixtures/`, 32 files): `ComputeTargets/tests/gk_exact_phase_standin.py`, `ComputeTargets/tests/test_g_phase_reanchor.py`, `ComputeTargets/tests/test_gk_source_policy.py`, `ComputeTargets/tests/test_gk_source_primitive_phase.py`, `ComputeTargets/tests/test_gk_wkb_exact_phase_store.py`, `ComputeTargets/tests/test_gk_wkb_phase.py`, `ComputeTargets/tests/test_gksource_parent_set_main.py`, `ComputeTargets/tests/test_main_plumbing.py`, `ComputeTargets/tests/test_phase_groups.py`, `ComputeTargets/tests/test_primitive_phase.py`, `ComputeTargets/tests/test_quadsource_integral_parent_main.py`, `ComputeTargets/tests/test_quadsource_integral.py`, `ComputeTargets/tests/test_quadsource_knots.py`, `ComputeTargets/tests/test_quadsource_policy_main.py`, `ComputeTargets/tests/test_quadsource_row_flags.py`, `ComputeTargets/tests/test_quadsource.py`, `ComputeTargets/tests/test_stored_phase_residual.py`, `ComputeTargets/tests/test_t_phase_reanchor.py`, `ComputeTargets/tests/test_tk_source_functions.py`, `ComputeTargets/tests/test_tk_wkb_phase.py`, `ObjectFactories/tests/test_exact_identity_lookups.py`, `ObjectFactories/tests/test_factory_select_columns.py`, `ObjectFactories/tests/test_gksource_parent_set.py`, `ObjectFactories/tests/test_quadsource_integral_parent_key.py`, `ObjectFactories/tests/test_quadsource_policy_foreign_key.py`, `ObjectFactories/tests/test_quadsource_policy_key.py`, `ObjectFactories/tests/test_store_fingerprint_golden.py`, `StoreFixtures/real_store_fixtures.py`, `StoreFixtures/standin_pool.py`, `tools/tests/test_inventory_report_labels.py`, `tools/tests/test_inventory_report.py`, `tools/tests/test_store_value_diff_readings.py`.
  `_classify_crossover` is named by none of them: it has no test.
- **Nothing outside the allowed paths changed.** `git status --short` at the end lists only
  `docs/handover/g-policy/`, this log and `prompts/handover/IMPLEMENTATION_STATE.md` (one row).

## Observations not acted on

Each is a candidate for the board's §3, which Part A may not touch. The orchestrator decides.
1. **There is no incomplete-row dump that can run.** `validate_GkSourcePolicy_work` (`main.py:3221-3228`) is never
   passed to a `RayWorkPool`; the gated path (`:3131-3144`) lists only rows that existed before the run; and
   `dump_incomplete_GkSourcePolicy` (`:2813-2884`) reads `obj.z_response`, which `GkSourcePolicyData` lacks (it
   would raise `AttributeError` in a Ray task whose reference is discarded). Q3 / §0.1 item 6.
2. **A `fail` row's comment is false when its numeric region has 1–4 points.** `GkSourcePolicyData.py:421` writes
   "No WKB region and no numeric region" for every `fail`; the top-of-grid rows have a numeric region of 2–4 points
   (`numeric_spline_points` is recorded beside it). B3's refusal must name the geometric reason.
3. **`ObjectFactories/GkSourcePolicy.py` persists a rejected `numeric_policy` raw.** `build` inserts
   `payload["numeric_policy"]` (`:29`, `:48`) before the constructor (`:58-61`) substitutes the default, so the row
   and the object it returns would disagree. No production caller passes a rejected value.
4. **The 7 `fail` rows of verification 5.5's store, "unexplained" in `docs/handover/POLICY-GEOMETRY.md` §2 (`:352`),
   are explained by the top-of-grid arithmetic**: $N = 784$, $(N-1) \bmod 12 = 3$, 4 values at the top response
   node of each of 7 $k$. A correction to that record is the orchestrator's to make.
5. **`wkb_reference.PRODUCTION_Z_INIT_LAMBDACDM` is not what `_solve_horizon_exit` gives at this SHA.** The constant
   is $2.0636395964161516\times10^{16}$, the solver $2.0636395964154036\times10^{16}$, while the comment above it
   (`ComputeTargets/tests/wkb_reference.py:99-100`) says both constants reproduce. The QCD constant does. The grid
   built at the constant has 1740 nodes but digest `9ccf7e6a`, not A3 v2's `8d1d43b6`.
6. **`main.py`'s default LambdaCDM grid stores `fail` rows** (READING.md §3); every run at the defaults writes them,
   and the statistics print them, with no consumer.
7. **`_classify_Levin` builds the WKB phase a second time** (`GkSourcePolicyData.py:313`), the same build
   `_create_functions` makes, for a diagnostic.

## State handed to the next step

Part A stops here (prompt §2.4). Part B does not start without the user's choice in the user's words. The questions
for the user are READING.md §4's four. `docs/OPEN_ISSUES.md` and the board's §3/§4 are unchanged; the observations
above are not yet issues.
