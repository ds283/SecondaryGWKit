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

---

## Part B — C2, as re-scoped

**Prompt:** prompts/handover/27-the-g-policys-contract-and-vocabulary.md, **§8** (it governs Part B; where §2.3, §3,
§5 items 5–12 and §7 disagree with it, §8 is right). Read at the Part B dispatch SHA
`793355383badd0917e6aafd99313ff48d582fe9f` ("Re-scope handover prompt 27's Part B to C2 alone").
**Commit:** none (dispatch rule). The orchestrator commits after review.
**Model:** Claude Opus 5.5, in a Claude Code session on the laptop, as a dispatched sub-agent, with no sub-agents of
its own.
- **The worktree.** `../SecondaryGWKit-handover-27`, on `handover-27-policy` at `793355383`. `HEAD` was the same at
  the start and at the end; `git status --short` was empty at the start.
- **Context** was compacted once, between Part A and Part B.

**Date:** 2026-12-18, about 14:50–15:35 UTC.
**Result:** PART B COMPLETE WITH DEVIATIONS; stopped at §8's end for review.
- **No Ray, no store outside `StoreFixtures/`, no lock.** No rehearsal pair (§8.3).

### The user's decision (§8.1), quoted

> It's true that currently `GkSourcePolicy` makes no active decision and serves no purpose. It has a single
> implementation and it does the same thing for all `Gk` rows. The question is whether we need a policy step at all,
> or whether there is a clearly correct version of the calculation that we would always want to apply.

> Neither of those seems to need a *post-integration* policy step. These are questions about how to *build* each
> row, not how to post-process its output.

> I think probably (b) is the most economical option; we are better off designing the interface when we know what it
> is supposed to do and how it must work.

> Do C2 in Part B; outline looks right, draft it

Route (b): C2 alone in 27; the layer's removal, B3 and its route tests go to prompt 30.

### The order, as run

| Step | When (UTC) | Evidence |
|---|---|---|
| `docs/handover/g-policy/state/predictions.md` written: no pair, with the diff that justifies it | 14:56:32 | its mtime; the file |
| `ComputeTargets/tests/test_gk_crossover_pinned.py` written and run at the dispatch SHA, no production file changed: 2 tests OK | 14:57:17 | `var/handover-27/partb/pin_at_dispatch.txt`: `HEAD` `793355383…`, `git status` lists only the test and `state/` |
| First production change (`MetadataConcepts/GkSourcePolicy.py` and the rest of §8.2 items 1–6, one script) | 14:57:58 | that file's mtime then; the mutation harness rewrote every mutated file with its own content later, so mtimes now read 15:03 |
| C2 tests written, mutated (10 mutations, each failed), tree restored | 15:00–15:03 | `var/handover-27/partb/mutations.txt`; `git diff` before and after compared equal |
| The eight roots, serially | 15:03:48 onward | `var/handover-27/after-b/` |

### What changed (§8.2)

1. **`MetadataConcepts/GkSourcePolicy.py`.** `_allowed_numeric_policies = ["maximize-WKB"]`. The check moved into a
   static `accepted_numeric_policy(value)`, which returns the value if it is allowed and otherwise prints
   `!! Unknown GkSource numeric policy "<value>". Defaulting to policy "maximize-WKB"` and returns the default. The
   constructor calls it. Comment citing `[03-gksource-policy-accepts-a-value-that-raises]` and
   `[03-gk-classification-is-diagnosed-and-ignored]`.
2. **`ComputeTargets/GkSourcePolicyData.py`, `_classify_crossover`.** The `policy_name` read and the branches for
   `"minimize-WKB"` and for any other value (the `raise`) are deleted (at `5301e4a05` `:474`, `:541-551`). The
   `"maximize-WKB"` code is kept unchanged: the descending sort and the first candidate, then `break`. Comment citing
   both issues and the pinning test.
3. **`MetadataConcepts/QuadSourcePolicy.py`.** The same: `["maximize-WKB"]` and `accepted_numeric_policy`, warning
   `!! Unknown Quadsource numeric policy "<value>". …`. Comment citing `[03-quadsource-policy-vocabulary-differs]`.
4. **Both warnings name the rejected value** (item 4), through `accepted_numeric_policy`.
5. **`ObjectFactories/GkSourcePolicy.py` and `ObjectFactories/QuadSourcePolicy.py`** (the same shape). `build` takes
   `numeric_policy = <Class>.accepted_numeric_policy(payload["numeric_policy"])`, then matches, inserts and
   constructs with it, so the row and the returned object agree. Comment citing Part A's log observation 3. No
   column, key or `inventory_spec` change.
6. **`StoreFixtures/real_store_fixtures.py`.** `GkSourcePolicy` serial 1 and `QuadSourcePolicy` serial 1
   (`:465`, `:481` at `5301e4a05`) hold `"maximize-WKB"`. **Each pair stays two identities by `Levin_threshold`**
   (0.1 and 0.5), already in both rows and a leaf of both classes' `inventory_spec` and of `build`'s match. The
   labels (`policy-a`, `policy-b`, `qpolicy-a`, `qpolicy-b`) are not identity (the factories' `inventory_spec`
   comment), so `Levin_threshold` is the only field that keeps two rows two policies, and the rows did not need a new
   value.
7. **`crossover_z` pinned first:** `ComputeTargets/tests/test_gk_crossover_pinned.py`, two tests. The six hand-built
   `GkSource`s of `q3_routes.py` §2 whose route returns a crossover: R4a, R4b (no overlap), R5 (the fallback), R6
   (band 9, 3 candidates), R7 (band 0, 15 candidates), R10 (the WKB island). Each pins `type`, `quality`,
   `crossover_z.hex()` and the crossover node's store id, against `out/q3_routes.txt`. A second test pins that R7
   takes the highest of its 15 candidates and not the lowest.
8. **The C2 tests:** `ObjectFactories/tests/test_policy_vocabulary.py`, seven tests.
   - `TestOneSpelling` (3): the legal value is kept with no warning; the default is the legal value; each class's
     vocabulary is exactly `["maximize-WKB"]`, and five near misses are refused.
   - `TestTheWarningNamesTheRejectedValue` (1): the exact warning text for each refused value, in each class.
   - `TestTheFactoryStoresWhatTheObjectHolds` (2): through each real `build`, against an in-memory schema, the row
     equals the returned object for the legal value and each refused one; and a second build under a refused value
     finds the first row instead of inserting another.
   - `TestTheFixturePoliciesAreLegalAndDistinct` (1): the full fixture's policy rows are legal and pairwise distinct
     by key.

**Also changed, because the fixture moved** (§8.3):
- `ObjectFactories/tests/data/full_store_fingerprint_handover-27.json` (new), and
  `ObjectFactories/tests/test_store_fingerprint_golden.py`. `GOLDEN` is the new file, `GOLDEN_08` names prompt 23's,
  `test_format_8_…` reads `GOLDEN_08`, and a new test pins which classes moved.
- `ObjectFactories/tests/test_quadsource_policy_key.py:458`: one no-match lookup used the deleted spelling as its
  "not this policy" value; it now uses `"no-such-policy"`.

**Not changed** (§8.2's exclusions): `main.py`, `config/`, the readers, `tools/`, `QuadSourceIntegral.py`,
`GkSource.py`, `test_quadsource_integral.py`, any factory column or key.

### §8.3's decision: no rehearsal pair — `STRUCTURALLY REQUIRED`

Written before any production change ([`state/predictions.md`](../../../docs/handover/g-policy/state/predictions.md),
14:56:32). The final diff bears it out:
- **Functions that compute a value.** One changed: `_classify_crossover`. Its only change is the deletion of branches
  that no production value reaches. Every production `GkSourcePolicy` is `"maximize-WKB"` (Part A, §0.1 item 3). The
  pinning test passes before and after, and M8 shows it catches a change in the rule.
- **Constructors and factories.** For `"maximize-WKB"`, `accepted_numeric_policy` returns its argument, so the object,
  the query, the inserted row and the key are what they were.
- **No production key, identity, value or fingerprint changes.** Only the fixture store's fingerprint moves (below).

### Pinned values that moved

Only the fixture store's golden fingerprint (`build_full_store()`, format 8, `encoding_format` unchanged). The old
values are prompt 23's golden, kept; the new are `full_store_fingerprint_handover-27.json`:

| Where | Old (`…_handover-23.json`) | New (`…_handover-27.json`) |
|---|---|---|
| `GkSourcePolicy` class (count 2), and its one tag set | `15634c5ae8ceb3cfe83659d3041e5d0430e649f72780290cec186fc1d27c1be9` | `2eca1b8ad702d48a51ce4b863e7759a593216185f81f8e715f658729c10e2d5d` |
| `QuadSourcePolicy` class (count 2), and its one tag set | `15634c5ae8ceb3cfe83659d3041e5d0430e649f72780290cec186fc1d27c1be9` | `2eca1b8ad702d48a51ce4b863e7759a593216185f81f8e715f658729c10e2d5d` |
| `GkSourcePolicyData` class (count 3), and its one tag set | `47adc1f0b53f8ef88b2707dd9090f450b3fe588105e1da6bbcf012e46258e359` | `92a284fafb7f1dcb348dab9c80f9be8b07738b8b0e4a2038ddc87781a6d3846d` |
| `QuadSourceIntegral` class (count 3) | `d664cf049dce8a73ee92d0d0d5614404689883505ce8f1859233817f88add9d8` | `9ee71ad7f8fa2b6678014d1d9ae5fedf06ae45749b4a4b8375a3ebcd1fae0307` |
| `QuadSourceIntegral` tag set `["Run_fixture"]` (count 2) | `b06bffb301beb547eb179294aca16c2af1c80ef97afd60fd9a8672ca2021abfb` | `412a170c84a8310689f7f3d7db4e5500c1b9352c7eeb9531be8bd7b4fab97f9a` |
| `QuadSourceIntegral` tag set `["Run_fixture", "grid-A"]` (count 1) | `40ea6f4debd40600adae0a5a4b832108480e22b7f1c4b9912d4fc641cd221c69` | `0bee9d490bb2d7af09b6040904efe418c35ca07274967bfb79c72dcbdcb5fa35` |
| the store digest | `2f47077ef20cc5644d40f825806540a03c40222c4adfcd9e85c5bcfad51fe735` | `826390e40d6316b48a0dc27aee86cdbdeb49f511db4d4bb18c0c4073e2e5e36d` |

No count moved, and no other class moved. `GkSourcePolicyData` moves because its key names its `GkSourcePolicy`, and
`QuadSourceIntegral` because its key names its `GkSourcePolicyData` and its `QuadSourcePolicy`. The two policy
classes share one digest before and after: their tables hold the same identities, since the labels are not identity.
The table was read from the two JSON files, not from the test's failure diff. The new
golden was taken twice in fresh directories and the two were equal, and the JSON is written as the old one was
(`indent=2`, sorted keys, final newline; re-serialising prompt 23's file reproduces it byte for byte).

No other pinned value moved: the eight roots pass with no other change to a test.

### Mutations

Harness `var/handover-27/partb/mutations.py` (SHA-256
`b13fdd536810c0231f9aa1ab7553a3f82e93a8adc96d13e1a46afc26d5df688d`). It applies one textual mutation, runs the one
test, and restores the file. Output `var/handover-27/partb/mutations.txt`, run on the final tree; `all files
restored: True`, and `git diff` was byte-identical before and after.

| # | Test | Mutation | Failure |
|---|---|---|---|
| M1 | `TestOneSpelling.test_the_legal_value_is_kept_without_a_warning` | `GkSourcePolicy.accepted_numeric_policy` prints before its check | `'always warn\n' != ''` |
| M2 | `TestOneSpelling.test_the_default_is_the_legal_value` | `config/defaults.py`: `DEFAULT_QUADSOURCE_NUMERIC_POLICY = "maximize_numeric"` | `'maximize_numeric' != 'maximize-WKB'` |
| M3 | `TestOneSpelling.test_no_other_spelling_is_accepted` | `GkSourcePolicy`'s list regains `"maximize-numeric"` | `Lists differ: ['maximize-numeric', 'maximize-WKB'] != ['maximize-WKB']` |
| M4 | `TestTheWarningNamesTheRejectedValue.test_the_warning_names_the_value_and_the_default` | `QuadSourcePolicy` reassigns the default before printing (the pre-27 order) | each refused value: the warning reads `"maximize-WKB"` where it should read the value |
| M5 | `TestTheFactoryStoresWhatTheObjectHolds.test_the_row_equals_the_object` | `ObjectFactories/GkSourcePolicy.py` takes the raw `payload["numeric_policy"]` | for each refused value, the row holds it and the object `"maximize-WKB"` |
| M6 | `TestTheFactoryStoresWhatTheObjectHolds.test_a_refused_value_finds_the_legal_row_and_adds_none` | `ObjectFactories/QuadSourcePolicy.py` takes the raw value | `2 != 1` rows |
| M7 | `TestTheFixturePoliciesAreLegalAndDistinct.test_every_fixture_policy_row_is_legal_and_two_are_distinct` | the fixture's `GkSourcePolicy` serial 1 takes `Levin_threshold` 0.5, serial 2's | `1 != 2` identities |
| M8 | `TestCrossoverIsPinned.test_every_pinned_crossover_is_unchanged_by_a_bit` | `_classify_crossover` sorts ascending (the deleted lowest-candidate rule) | R6 `0x1.2e25458ddf5a1p+35` (the lowest candidate) for `0x1.341a91a3354c0p+35`; R7 `0x1.5739d501f2fd2p+22` for `0x1.08fbf9dd18e92p+34` |
| M9 | `TestCrossoverIsPinned.test_a_row_with_many_candidates_takes_the_highest` | takes `sorted_values[-1]` | `5623413.251903491 == 5623413.251903491` (the lowest) |
| M10 | `TestConfigFingerprint.test_prompt_27_moved_only_the_classes_keyed_on_the_policies` | `GOLDEN` points at prompt 23's file again | the moved set is empty |

M8 fails on the two rows with more than one candidate, as expected: on R4a, R4b, R5 and R10 the rule has one node to
choose, or none. That is why the pin includes R6 and R7.

### Deviations from the prompt

1. **`accepted_numeric_policy`, one static method per class, used by the constructor and the factory.**
   `IMPLEMENTATION CHOICE`. §8.2 items 4 and 5 need the same decision in two places: what the object holds, and what
   the row stores. One function makes them unable to disagree, and M5/M6 test the factories through it. It adds a
   public name to each class.
2. **The factories also match on the accepted value, not only store it.** `STRUCTURALLY REQUIRED`. If `build` matched
   the raw request and stored the accepted one, a second build under the same refused value would miss its own row
   and insert another. `test_a_refused_value_finds_the_legal_row_and_adds_none` pins this.
3. **No literal of a removed value is left in the code, `config/`, `StoreFixtures/` or the tests — including
   comments, docstrings and the refusal tests' inputs.** `IMPLEMENTATION CHOICE`, to make §8.4 item 6's grep find
   nothing as written. The refusal is tested by the exact-list check (which M3 shows catches a re-added value) and
   by near misses of the legal value through the constructors and factories. The comments name the issue slugs and
   describe the removed values ("a second value", "a lowest-candidate rule") rather than spelling them. The values
   are spelled in the records (`docs/`, `prompts/`) and in the mutation harness under `var/`.
4. **`ObjectFactories/tests/test_quadsource_policy_key.py:458` changed.** `STRUCTURALLY REQUIRED` by §8.4 item 6.
   The test's subject, that a lookup matching nothing returns `[]` and inserts nothing, is unchanged; its probe
   value is now `"no-such-policy"`. §8.2 does not list this file.
5. **The golden fingerprint: a new file, not an overwrite.** The move is `STRUCTURALLY REQUIRED` (§8.3 predicts it);
   its form is an `IMPLEMENTATION CHOICE`. The module's docstring says golden files are "never overwritten", so the
   new state is `full_store_fingerprint_handover-27.json`, prompt 23's stays as `GOLDEN_08`, and
   `test_format_8_moved_only_the_classes_keyed_on_gk_wkb` reads `GOLDEN_08` (its subject unchanged). A new test,
   `test_prompt_27_moved_only_the_classes_keyed_on_the_policies`, pins that the 27 golden differs from 23's in
   exactly the four classes, with the same format and counts. The docstring's rule now reads "one per format change,
   or per change of the fixture store's content".
6. **`_classify_crossover` keeps its `policy` parameter, which it no longer reads.** `IMPLEMENTATION CHOICE`. Removing
   it changes `apply_GkSource_policy`'s call and the signature that prompt 30 redesigns. A comment says so.
7. **The pinning test's redshifts are literals.** `IMPLEMENTATION CHOICE`. `q3_routes.py` builds them with
   `numpy.logspace`/`geomspace`; the test writes the 30 + 11 values as `repr` literals, generated from those calls
   at this SHA, so that a pin of `crossover_z` by `float.hex` cannot move with a library's rounding.
8. **Every C2 test lives in `ObjectFactories/tests/`**, including the constructor tests, because `MetadataConcepts`
   has no test root of its own. `IMPLEMENTATION CHOICE`.

No `UNINTENDED DRIFT`.

### Verification performed

- **The pin at the dispatch SHA and at the end:** 2 of 2 OK both times (`pin_at_dispatch.txt`; the final
  `ComputeTargets` root).
- **The acceptance grep (§8.4 item 6).** `grep -rn 'maximize-numeric\|maximize_numeric\|minimize-WKB'` over the
  tree, excluding `docs/`, `prompts/`, `var/`, `venv/` and `.git/`, JSON included, finds nothing.
- **`black`** on every changed `.py` file: clean (`black --check`, below).
- **The eight roots**, serially at the final tree (`var/handover-27/after-b/`, verbose), against the orchestrator's
  baselines at the dispatch SHA (`var/handover-27/baselines-b/`):

| Root | Before (`baselines-b/`) | After (`after-b/`) | Change |
|---|---|---|---|
| AdaptiveLevin | 171 OK | 171 OK | — |
| Collocation | 26 OK | 26 OK | — |
| CosmologyModels | 39 OK | 39 OK | — |
| LiouvilleGreen | 156 OK (skipped 1) | 156 OK (skipped 1) | — |
| ObjectFactories | 287 OK | **295** OK | +8: the seven of `test_policy_vocabulary.py`, and `test_store_fingerprint_golden.TestConfigFingerprint.test_prompt_27_moved_only_the_classes_keyed_on_the_policies` |
| RunDrivers | 137 OK (skipped 1) | 137 OK (skipped 1) | — |
| tools | 75 OK | 75 OK | — |
| ComputeTargets | 859 OK (1282 s) | **861** OK (1264 s) | +2: the two of `test_gk_crossover_pinned.py` |

  No test was deleted, and each rise equals the tests added (§8.4 item 9). The roots ran from 15:03:48 to 15:28:42
  with `HEAD` `793355383` and the final working tree; no `.py` file changed after they started (mtimes checked).

### Observations not acted on

1. **`config/defaults.py` keeps two names for the one value** (`DEFAULT_GKSOURCE_NUMERIC_POLICY` and
   `DEFAULT_QUADSOURCE_NUMERIC_POLICY`, both `"maximize-WKB"`, `:210-211`). Not a defect, and `config/` is outside
   §8.2. The layer's removal in prompt 30 decides whether either stays. No issue opened.
2. **The board's `[25-the-g-term-and-the-stored-rows-grow-with-x-resp]`** sits under §3's sub-heading "Assigned here,
   held on another board", though it is this board's own issue (placed there by prompt 25). This prompt's three
   issues were placed above that sub-heading; 25's entry was not moved.
3. **`apply_GkSource_policy` still passes a `GkSourcePolicy` that nothing in `_classify_crossover` reads**, and
   `_classify_Levin` reads only `Levin_threshold`. That is the layer the user framed as deciding nothing; it is prompt
   30's (`[03-gk-classification-is-diagnosed-and-ignored]`).

### The board and the index (§8.5)

- **Closed**, moved to §4 with what closed each: `[03-gksource-policy-accepts-a-value-that-raises]`,
  `[03-quadsource-policy-vocabulary-differs]`.
- **Kept open, assigned to 30** (by the re-scope commit): `[03-gk-classification-is-diagnosed-and-ignored]`, with a
  dated note carrying Part A's observations 1 (no dump can run) and 2 (the false `fail` comment).
- **Opened:**
  - `[27-wkb-reference-production-z-init-lambdacdm-is-stale]` (observation 5), not assigned;
  - `[27-the-default-lambdacdm-grid-stores-unconsumed-fail-rows]` (observation 6, with observation 4's explanation of
    `POLICY-GEOMETRY.md`'s 7 `fail` rows; that record is not edited), assigned to 29 and 30;
  - `[27-classify-levin-builds-the-wkb-phase-twice]` (observation 7), assigned to 30 with `Levin_z`.
- **Observation 3** (the factory stores the raw value) is fixed by §8.2 item 5, so no issue.
- **Not renamed:** `crossover_z`, `_classify_crossover` and `primary_WKB_largest_z` keep their names, so
  `[03-the-g-crossover-…]` and `[03-gksource-wkb-holes-…]` need no note.
- **Rows:** 27 (§1 and §2), C2 (§1 and §2); B3's rows already say prompt 30 (the re-scope commit) and are unchanged.
  The "Where each open issue goes" table and the header's status paragraph are updated.
- **Counts, by counting.** Board §3: 19 entries before, **20** after (`- **[` entries between `## 3.` and `## 4.`).
  `docs/OPEN_ISSUES.md`: 139 index rows before (equal to its header's 139), **140** after (`^| \`[` rows); header
  set to 140, dated 2026-12-18.

### State handed to the next step

Part B stops here, uncommitted, for the orchestrator's review. The commit holds the code, the tests, the golden
file, `state/predictions.md`, this log, the board and the index. Prompt 30 inherits B3, the layer's removal, the
dump and the `fail` comment, `[27-the-default-lambdacdm-grid-…]` (with 29) and `[27-classify-levin-…]`.

## Orchestrator review

**Part A** (2026-12-18), the note's §3, **6/6**:
- **Scope.** Only the expected paths changed, and nothing was written in the main checkout.
- **§0.1's readings.** Items 2, 5 and 6 re-read at `e59d650ef`. Item 6's correction holds: `GkSourcePolicy_queue`
  has `validation_handler=None`, and `GkSourcePolicyData` has no `z_response`.
- **Q2, re-run in a fresh process** with a comparison of the orchestrator's own: 2 hand-built `mixed` `GkSource`s,
  and all 97 of one prompt 24 L wavenumber (captured from `run_k`). 0 mismatches.
- **Q3, the options and the record:** checked as listed. Each script is byte-identical to its `var/` copy, and every
  output names its script's SHA-256.

Committed as `5301e4a05`. The user then re-scoped Part B (prompt §8, `793355383`).

**Part B** (2026-12-18), the note's §9.3, **7/7**:
1. **Scope.** The diff is §8.2's files, the tests and the records. The forbidden-paths diff (`main.py`, `config/`,
   the readers, `tools/`, `QuadSourceIntegral.py`, `GkSource.py`, `test_quadsource_integral.py`, `Collocation/`,
   `AdaptiveLevin/`, `exact_phase.py`, `TkSourceFunctions.py`, `handover.py`) is empty. Nothing was written in the
   main checkout. No factory column or key changed.
2. **C2.** The grep's only hits are Part A's committed record scripts under `docs/`.
3. **`crossover_z`.** The final pin test passes at the final tree and, copied alone into a detached worktree at
   `793355383`, at the dispatch SHA. Its file was edited at 15:03:01, after its dispatch-SHA run at 14:57 (deviation 7,
   the literals), so the orchestrator re-ran it there.

   Independently, in fresh processes at both trees: `type`, `quality` and `crossover_z.hex()` were written out for
   6 hand-built `GkSource`s and all 97 of prompt 24 L's third wavenumber (15 `mixed`). The two files are
   byte-identical, 103 lines each.
4. **Two mutations, re-run in a scratch copy:**
   - the `GkSourcePolicy` factory storing the raw request fails 6 tests;
   - the `GkSourcePolicy` warning naming the default fails 5.
5. **The eight roots, re-run by the orchestrator** (`var/handover-27/review-b/`): AdaptiveLevin 171, Collocation 26,
   CosmologyModels 39, LiouvilleGreen 156 (skipped 1), ObjectFactories **295**, RunDrivers 137 (skipped 1), tools 75,
   ComputeTargets **861**. All OK, and each rise equals the tests added. `black --check` is clean on the 10 changed
   `.py` files.
6. **No pair.** `predictions.md` (14:56:32) predates the first production change (15:03:23), and its reasoning
   matches the diff.
7. **Bookkeeping.** By counting, §3 holds 20 entries and the index 140 rows. Both C2 issues are in §4, and
   `[03-gk-classification-…]` is open under prompt 30 with its note. On committing, the orchestrator changed the board's
   "awaiting review" cells to reviewed and named the commits.

The three Part B observations not acted on (`config/defaults.py`'s two names, 25's issue under the "held on
another board" sub-heading, the policy argument that nothing reads) open no issue. The first and third belong to the
layer prompt 30 removes. The second is the board's layout, reported to the user.
