# The $G$ policy's contract and vocabulary — Part A, the reading

**Handover prompt 27, Part A.** 2026-12-18, on the laptop, in the worktree `../SecondaryGWKit-handover-27` at the
dispatch SHA `e59d650ef`. Every line number below is at that SHA. Nothing outside this folder, the log and the
board's row for 27 was changed.

**Scripts** (Ray-free; no store outside `StoreFixtures/`; no lock), in [`scripts/`](scripts/), each output
in [`out/`](out/) naming the SHA-256 of the script that wrote it:
- [`q2q3_geometry.py`](scripts/q2q3_geometry.py) — rebuilds `main.py`'s $G$ producer geometry for a scope
  (source and response grids; every numeric $G$ row through the production integrator, so every stop point is the
  integrator's own; every seeded and pure WKB row's response range), assembles every `GkSource` through the production
  `assemble_GkSource_values`, calls `_classify_crossover` on each, and compares it with a policy-free rule.
- [`q3_routes.py`](scripts/q3_routes.py) — the fixture store's `GkSource`s; one hand-built `GkSource` per
  route; the top-of-grid arithmetic on every recorded grid; three reading checks.

**The reproduction is exact where it can be checked.** The rebuilt grids carry the recorded tags bit for bit: A3 v2's
`SourceRedshiftGrid_1740_8d1d43b6` / `ResponseRedshiftGrid_145_c51d43ac`, R35's and prompt 24 L's
`_1159_7139cb9c` / `_97_d128e5d7`, prompt 24 Q's `_1468_9ef15300` / `_130_83d8c56a`. On A3 v2 the classification
equals the census of `docs/handover/a3-v2/policy-geometry/` in every cell of its by-$k$ table (8 of 8 wavenumbers;
363 numeric, 71 mixed complete, 1 mixed minimal, 725 WKB), with the same `crossover_z` ($3.1218666\times10^{15}$) and
the same `minimal` row ($k = 3.0917\times10^6$, $z_{\rm resp} = 3.9637\times10^{10}$, crossover
$4.2472907\times10^{10}$).

---

## 1. The answers

**Q1. Two outputs reach a stored, computed value: `type` and `crossover_z`, both through
`QuadSourceIntegral.build_partition` (`ComputeTargets/QuadSourceIntegral.py:359-373`), plus `functions`, the
consumer, which is not a policy output.** `type` chooses $G$'s partition edge (none, all-oscillatory or at
`crossover_z`) and `crossover_z` places it; `type` also gates the numeric path (`:1836`). `quality` gates no work: its
readers are `_classify_Levin`'s early return (`GkSourcePolicyData.py:300`), `main.py`'s statistics (`:2886-2909`),
the gated dump's list (`:3131-3139`), the dead `validate_GkSourcePolicy_work` (`:3227`), a plot label
(`extract_common.py:734-738`) and error text (`QuadSourceIntegral.py:498`, `:504`, `:1843`, `:1848`). `Levin_z` reaches
only stored metadata (`Levin_z_unused`, `:597-598`) and two plots. Of the policy objects' fields, `numeric_policy`
is read once (`GkSourcePolicyData.py:474`), `Levin_threshold` once (`:326`, setting `Levin_z` only), `label` by the
statistics and a plot; their `store_id`s are keys. The full reader table is §2.

**Q2. The crossover is a consequence. A rule with no policy argument reproduces today's `crossover_z` bit for bit,
with the same `type`, `quality` and crossover node, on every `GkSource` examined: 18,191 of 18,191 realistic ones on
five scopes (1,352 of them `mixed`), the 3 fixture `GkSource`s and the 11 hand-built ones.** The rule: the highest overlap node
with numeric and WKB data in the first band of clearances that holds any node; with none, the top of the primary WKB
run, at `minimal` (`scripts/q2q3_geometry.py`, `policy_free_crossover`). It is what `maximize-WKB` computes, and
`maximize-WKB` is the only value any caller passes (§0.1 item 3); the other accepted value, `"maximize-numeric"`,
reaches no branch and raises once a band holds a candidate (§3.3). **Every realistic `mixed` row has more than one
candidate a policy could choose between**: all 72 on A3 v2 (band 0 holds 239–620 nodes on its complete rows, the
`minimal` row's band 9 holds 6), and all 1,352 on the five scopes (band 0 holds 239–896; band 9 holds 3–11 on the 23
rows that reach it). So the policy *could* be a choice; no reachable value makes it one. On the fixture `GkSource`s
the classifier walks no band: all three are `fail` (1–3 values, none with numeric or WKB data). On the realistic
ones it reaches band 0 on 1,329 `mixed` rows and band 9 on 23; the fallback is reached on none.

**Q3. Of the five routes, the grid that ships reaches one: `fail`, on main.py's default LambdaCDM grid, at the top
response node of every $k$ (50 rows), a row the source integral never reads.** The cause is arithmetic:
`winnow(12)` anchors the response grid at the lowest source node, so the top response node has $(N-1) \bmod 12 + 1$
source nodes at or above it, all super-horizon with no WKB data; when that is below `MIN_SPLINE_DATA_POINTS = 5` the
row is `fail`. $N = 1778$ gives 2. The same arithmetic predicts **3 `fail` rows on prompt 24's QCD stores** ($N =
1468$, 4 values; the reproduction classifies them so) and **the 7 `fail` rows of verification 5.5's 462-row store**
($N = 784$, 4 values, 7 $k$), which `POLICY-GEOMETRY.md` §2 left "unexplained". `main.py` builds a
`QuadSourceIntegral` only for responses strictly below `z_source_sample[10]` (`main.py:3296-3304`), i.e. with at
least 12 source nodes at or above them, so no `fail` row of this kind is ever consumed. **`numeric`-incomplete,
`WKB`-incomplete, `mixed` with no overlap and the `minimal` fallback were reached on no realistic `GkSource`** (§3).
The `minimal` quality *is* reached, on 23 consumed rows (A3 v2 1, prompt 24 L 1, main.py's defaults 5 on LambdaCDM
and 16 on QCD), but from band 9, not from the fallback. A hand-built `GkSource` takes each route (`out/q3_routes.txt` §2): R1–R5 for the five, R6 for band 9's
`minimal`, R7–R10 for the successes and a WKB island above a hole.

**Q4. `QuadSourcePolicy` does nothing besides key `QuadSourceIntegral`.** Its fields are read by no computation
(`MetadataConcepts/QuadSourcePolicy.py:10-43`, confirmed by grep). Deleting it removes: its class, factory
(`ObjectFactories/QuadSourcePolicy.py`, with `read_table`) and table; the `quad_policy_serial` column and foreign key
of `QuadSourceIntegral` (`ObjectFactories/QuadSourceIntegral.py:200-202`), its build filter (`:379-391`) and reads
(`:787-788`, `:836-837`) and its inventory parent (`:1013-1023`); the registry entries (`config/datastore.py:69`,
`:129`, `:194`; `config/sharding.py:16`, `:42-43`); its `SPEC_DIGESTS` entries and a `FINGERPRINT_FORMAT` bump
(`config/fingerprint.py`; it shares a spec digest with `GkSourcePolicy`, `:59-61`); `tools/inventory_report.py:100`;
`QuadSourceIntegral.__init__`'s required `quad_policy` (`:1920`); `main.py`'s creation (`:4339-4351`), threading
(`:1031-1032`, `:4395-4396`) and two keyed calls (`:3672-3673`, `:4093-4094`); `config/defaults.py:219-223`; the
reader's `find_QuadSource_policy` (`extract_QuadSourceIntegral_data.py:1029-1060`, `:1212`, `:1258-1260`). Tests:
`ObjectFactories/tests/test_quadsource_policy_key.py`, `test_quadsource_policy_foreign_key.py`,
`ComputeTargets/tests/test_quadsource_policy_main.py` go or are rewritten; `test_exact_identity_lookups.py`,
`test_factory_select_columns.py`, `test_quadsource_integral_parent_key.py`, `test_main_plumbing.py`,
`tools/tests/test_inventory_report.py`, `test_inventory_report_labels.py` and the fixture store
(`StoreFixtures/real_store_fixtures.py:481`) change. No value moves; every `QuadSourceIntegral` identity does.

**Q5. The `5pt0` pair is read by nothing.** In `main.py` the names occur only at the signature (`:1030`, `:1032`),
creation (`:4321`, `:4339`) and call (`:4394`, `:4396`); every stage reads `1pt5` (`:2974`, `:3080`, `:3211`,
`:3564`, `:3672-3673`, `:3830`, `:4093-4094`). The readers create a `GkSourcePolicy` `5pt0` and never use it
(`extract_GkSource_data.py:852-866`, `extract_QuadSourceIntegral_data.py:1192-1206`). Removing the pair changes
`run_pipeline`'s signature and its call, the creation blocks, the readers' blocks, and
`test_quadsource_policy_main.py`'s two `5pt0` tests (`:195`, `:206`). Each run stops inserting one `GkSourcePolicy`
row and one `QuadSourcePolicy` row that nothing keys on; a store's replicated inventory loses those rows. No computed
row or value changes.

**Q6. `Levin_z` costs one extra phase build per `mixed` or `WKB` row and serves no computation.** `_classify_Levin`
(`GkSourcePolicyData.py:275-336`) builds a `PrimitivePhase` over the WKB range (`_build_phase`, the same build
`_create_functions` repeats) and evaluates `theta_deriv` node by node until it exceeds `Levin_threshold`. Readers:
`QuadSourceIntegral`'s metadata `Levin_z_unused` (`:597-598`) and `_Gk_diagnostics` text (`:683`);
`extract_common.add_GkSourcePolicyData_lines` (`:589-617`, a plot line); `extract_GkSource_data.py:622-630` (a plot
window); `ComputeTargets/tests/test_gk_source_policy.py` (`TestClassifyLevin`, three tests), and stand-ins in
`test_quadsource_integral.py`, `gk_exact_phase_standin.py`, `StoreFixtures/standin_pool.py:565-575`. Removing it and
`Levin_threshold` removes the `Levin_z` column (`ObjectFactories/GkSourcePolicyData.py`) and `Levin_threshold`
column (`ObjectFactories/GkSourcePolicy.py`, `QuadSourcePolicy.py`, both inventory leaves), so `SPEC_DIGESTS` and
`FINGERPRINT_FORMAT` move; the metadata key `Levin_z_unused` and `Levin_z_dtheta_dlogz` leave stored metadata. The
wall-clock cost was not measured (§5).

**Q7. Under no option can a stored *value* move, provided the crossover is computed by Q2's rule; identities move
under (ii) and (iii), and under (i) only if the refusal sits where it fires.**
- **(i)** changes no row's values or keys on any production store (every production policy row is `maximize-WKB`).
  If B3's refusal sits in `apply_GkSource_policy`, it fires on the shipping LambdaCDM grid (50 `fail` rows) and on
  prompt 24's QCD scope (3): those `GkSourcePolicyData` rows stop being written, and the run stops, unless it is
  confined to rows the integral reads. At `main.py:385` it fires on no row of any scope examined. The fixture store
  changes (`:465`, `:481`), so the fixture fingerprints the tests pin change. **No rehearsal pair** is needed by
  `CLAUDE.md` rule 7: no value is computed differently.
- **(ii)** removes `GkSourcePolicy`, `QuadSourcePolicy` and the classifier; `GkSourcePolicyData` either goes (its
  consumer moving to be built from the `GkSource`) or loses its policy key. `QuadSourceIntegral` loses
  `policy_serial` and `quad_policy_serial` and its `data_serial` names a different row, so **every
  `QuadSourceIntegral` identity changes**, with `FINGERPRINT_FORMAT`. Its value columns cannot move if `type`,
  `crossover_z` and `functions` are bit-identical; its stored metadata changes (`GkPolicy_serial`, and
  `Levin_z_unused` if `Levin_z` goes). **A rehearsal pair is needed** under rule 7 as written: the code that computes
  the crossover and builds $G$'s functions changes, and certification is by physical identity across replaced
  identities, as prompt 24 did (its §2.3–§2.5, declared pairings).
- **(iii)** sits between: dropping `QuadSourcePolicy` alone changes `QuadSourceIntegral`'s identities and nothing
  else (no pair needed: no value is computed differently); dropping the policy objects but keeping
  `GkSourcePolicyData` as $G$'s stored consumer row changes the identities of `GkSourcePolicyData` and
  `QuadSourceIntegral`, and needs a pair only if the classifier's code is replaced rather than kept.

---

## 2. The reader table (Q1)

Every reader in production of each output of the classifier and the policy objects. "Value" means it changes a
stored computed value; "metadata" a stored metadata string; "key" a datastore identity; "diagnostic" printed or
plotted only.

| Output | Reader | What it changes |
|---|---|---|
| `type` | `QuadSourceIntegral.build_partition`, `ComputeTargets/QuadSourceIntegral.py:359-373` | **value**: $G$'s partition edge — none (`numeric`), all oscillatory (`WKB`), or at `crossover_z` (`mixed`); raises on `fail` (`:373`) |
| `type` | `numeric_quad_integral`, `:1836` | **value** (gate): refuses a `type` other than `numeric` or `mixed` |
| `type` | partition metadata `G_type`, `:590` | metadata |
| `type` | `_classify_Levin`, `GkSourcePolicyData.py:300` | `Levin_z` (diagnostic): early return on `numeric` and `fail` |
| `type` | `_create_functions` copies it into `functions.type` | carried; read by `extract_common.py:734-738` (label) |
| `type` | `main.py` `postprocess_GkSourcePolicy`, `:2886-2909`; summary `:3278-3291` | diagnostic |
| `type` | `extract_common.add_GkSourcePolicyData_lines`, `:589-617` | diagnostic (plot) |
| `crossover_z` | `build_partition`, `QuadSourceIntegral.py:364-371` | **value**: the edge itself, `float(GkPolicy.crossover_z)` |
| `crossover_z` | partition metadata `breakpoints` (the G record), `:591` | metadata |
| `crossover_z` | `_create_functions`, `GkSourcePolicyData.py:724-727`, `:769-772` | consistency checks only (raises if outside the numeric or WKB range); the splines do not depend on it |
| `crossover_z` | `_classify_Levin`, `:303` | `Levin_z` (diagnostic): the top of its search |
| `crossover_z` | `_Gk_diagnostics`, `QuadSourceIntegral.py:683`; `main.py` dump `:2827` | diagnostic |
| `crossover_z` | `extract_common.py:589-617` | diagnostic (plot) |
| `quality` | `_classify_Levin`, `GkSourcePolicyData.py:300` | `Levin_z` (diagnostic): early return on `incomplete` |
| `quality` | `main.py:3131-3139` (gated dump list), `:3227` (never-wired validator), `:2886-2909` (statistics) | diagnostic |
| `quality` | `QuadSourceIntegral.py:498`, `:504`, `:1843`, `:1848` | error text only |
| `quality` | `extract_common.py:734-738` | diagnostic (plot label) |
| `Levin_z` | `QuadSourceIntegral.py:597-598` (`Levin_z_unused`), `:683` | metadata; diagnostic |
| `Levin_z` | `extract_common.py:589-617`; `extract_GkSource_data.py:622-630` | diagnostic (plots) |
| `metadata` | stored in `GkSourcePolicyData.metadata`; `main.py` dump | metadata; diagnostic |
| `functions` (the consumer) | `QuadSourceIntegral.py:349`, `:824`, `:1830`; `extract_common.py:695`; `extract_QuadSourceIntegral_data.py:631` | **value** — not a policy output: built from the `GkSource` and range-checked against `crossover_z` |
| `GkSourcePolicy.numeric_policy` | `_classify_crossover`, `GkSourcePolicyData.py:474` | `crossover_z` (only `maximize-WKB` reaches a result; anything else raises at `:548-551` once a band holds a candidate) |
| `GkSourcePolicy.Levin_threshold` | `_classify_Levin`, `:326` | `Levin_z` (diagnostic) |
| `GkSourcePolicy.label` | `main.py:2889-2891` (statistics key); `extract_common.py:779` | diagnostic |
| `GkSourcePolicy` (`store_id`) | `GkSourcePolicyData` key `policy_serial` (`ObjectFactories/GkSourcePolicyData.py`); `QuadSourceIntegral` key `policy_serial` (`ObjectFactories/QuadSourceIntegral.py:188-190`); `QuadSourceIntegral.compute`'s match check, `QuadSourceIntegral.py:2415` | key |
| `GkSourcePolicyData` (`store_id`) | `QuadSourceIntegral` key `data_serial` (`ObjectFactories/QuadSourceIntegral.py:213-215`, `QuadSourceIntegral.py:2508`); stored `GkPolicy_serial`, `:1030` | key; metadata |
| `QuadSourcePolicy` (all fields) | `QuadSourceIntegral` key `quad_policy_serial` (`ObjectFactories/QuadSourceIntegral.py:200-202`) | key only |
| any | `tools/inventory_report.py:100`, `:111`; `config/fingerprint.py` `SPEC_DIGESTS` | inventory / fingerprint |

---

## 3. The routes (Q3)

### 3.1 What reaches each route, and whether the grid that ships can

Every node of a `GkSource`'s source sample carries data (`assemble_GkSource_values` raises otherwise,
`GkSource.py:228-232`). The geometry is `main.py`'s:
- numeric $G$ for $z_s > z_{e4}$ (**L1**, `main.py:2058`), at every response node in $[0.85\,z_{e6}, z_s]$, produced
  down to the `"stop"` event at $z_{e6}$ (**L4**);
- WKB seeded from the numeric stop point for $z_s \ge \sqrt{z_{e3}z_{e4}}$ (**L2**, `main.py:466`) at responses
  $\le \min(z_{e3}, z_{\rm init}(z_s))$ (**L3**); pure WKB below L2 at every response $\le z_s$.

| Route | What it needs | Reached on (realistic scopes) | Can the grid that ships reach it? |
|---|---|---|---|
| `fail` | fewer than 5 numeric and fewer than 5 WKB values | the top response node when $(N-1)\bmod12 \le 3$: main.py's LambdaCDM defaults (50 rows), prompt 24 Q (3), verification 5.5 (7, predicted) | **Yes**, on LambdaCDM; never on a row the integral reads |
| `numeric`/`incomplete` | a primary WKB run of 1–4 nodes at the bottom, then numeric | none | No: at $z_{\rm resp} < $ L2 pure WKB covers $[z_{\rm resp}, {\rm L2})$, far more than 4 nodes; at $z_{\rm resp} \ge$ L2 the bottom node has no WKB (seeded WKB starts below $z_s$) and numeric reaches it, so `numeric`/`complete` |
| `WKB`/`incomplete` | a primary WKB run of 5+ nodes not reaching the top, numeric fewer than 5 | none | No: wherever WKB stops below the top, numeric ($z_s > z_{e4}$ at every $z_{\rm resp} \ge z_{e6}$) holds every node above, at least the 5 needed; below $z_{e6}$ the response has WKB to the top |
| `mixed`, no overlap | `numeric_smallest_z` $\ge$ `primary_WKB_largest_z` | none | Not seen. Possible in principle for a response node in $[z_{e4}, {\rm L2})$ whose next source node up is a seeded hole ($z_{\rm init}(z_s) < z_{\rm resp}$), making the primary run end at $z_{\rm resp}$ itself (hand-built as R4b). No scope examined has one |
| `mixed`/`minimal`, the fallback | an overlap holding no node with positive clearance on both sides: exactly two nodes | none | Not seen; same geometry as above with the primary run ending one node above $z_{\rm resp}$ (R5) |
| (`mixed`/`minimal` from band 9) | an overlap whose interior clearances are all below 0.01 | A3 v2 (1), prompt 24 L (1), main.py's defaults: LambdaCDM (5), QCD (16) | Yes; reported as a success, and a success by the classifier's own bands |

### 3.2 By scope

| Scope | Grid (source / response) | Rows | numeric | mixed complete | mixed minimal (band 9) | WKB | fail | Q2 equal |
|---|---|---|---|---|---|---|---|---|
| A3 v2 (LambdaCDM, 8 $k$, zend 0.1) | 1740 `8d1d43b6` / 145 `c51d43ac` | 1160 | 363 | 71 | 1 | 725 | 0 | 1160 |
| R35, prompt 24 L (LambdaCDM, 3 $k$ 1e5–1e6, zend 250) | 1159 `7139cb9c` / 97 `d128e5d7` | 291 | 109 | 25 | 1 | 156 | 0 | 291 |
| prompt 24 Q (QCD, 3 $k$ 3.64e6–3e8, zend 250) | 1468 `9ef15300` / 130 `83d8c56a` | 390 | 128 | 34 | 0 | 225 | **3** | 390 |
| main.py defaults, LambdaCDM (50 $k$, zend 0.1) | 1778 `f08361c7` / 149 `133d1bb2` | 7450 | 2326 | 488 | 5 | 4581 | **50** | 7450 |
| main.py defaults, QCD (50 $k$, zend 0.1) | 2034 `21ffc126` / 178 `8610f1c8` | 8900 | 3156 | 711 | 16 | 5017 | 0 | 8900 |

Every `mixed` row on every scope has more than one candidate in the band it reaches. The `crossover_z` of every
`mixed`/`complete` row of one scope is one node: $3.1218666\times10^{15}$ (A3 v2), $1.3706493\times10^{13}$
(prompt 24 L), $4.8811441\times10^{15}$ (prompt 24 Q), $3.1218666\times10^{15}$ (main.py's LambdaCDM defaults) and
$4.8769948\times10^{15}$ (main.py's QCD defaults). Every `fail` row is at the top response node and every one is
unconsumed; every band-9 `minimal` row is consumed.

### 3.3 Hand-built `GkSource`s (for the tests)

`out/q3_routes.txt` §2: each built by the production `assemble_GkSource_values` from a stated coverage pattern
(lowest node first; `n` numeric, `w` WKB, `b` both), then classified, and compared with Q2's rule (equal on all 11).

| | Pattern | Route | Under `maximize-numeric` |
|---|---|---|---|
| R1 | `nnnn` | `fail` | the same |
| R2 | `wwwnnnnnn` | `numeric`/`incomplete` | the same |
| R3 | `wwwwwwnnn` | `WKB`/`incomplete` | the same |
| R4a | `wwwwwwnnnnnn` | `mixed`/`incomplete` (disjoint) | the same |
| R4b | `wwwwwbnnnnn` | `mixed`/`incomplete` (one shared node) | the same |
| R5 | `wwwwwbbnnnn` | `mixed`/`minimal` by the fallback | the same |
| R6 | `wwwbbbbbnnn` (narrow) | `mixed`/`minimal` from band 9 | **raises** `RuntimeError` |
| R7 | `w`×5 `b`×20 `n`×5 | `mixed`/`complete`, 15 candidates | **raises** |
| R8, R9 | `n`×8, `w`×8 | `numeric`/`complete`, `WKB`/`complete` | the same |
| R10 | `wwwwwbbbbnbbbbnn` | `mixed`/`acceptable` (WKB island above a hole) | **raises** |

`"maximize-numeric"` is accepted silently by `GkSourcePolicy` and raises only on a `mixed` row whose band walk finds
a candidate; on every other route it passes unnoticed.

### 3.4 Where B3's refusal could sit: what Q3 implies

A finding for the user to decide, not a recommendation.
- **In `apply_GkSource_policy`** (the point of detection). Every `fail` row it would refuse on the scopes examined is
  a top-of-grid row that no `QuadSourceIntegral` reads. On main.py's default LambdaCDM grid it would refuse
  50 rows, one per $k$, and on prompt 24's QCD scope 3; the refusal would stop those runs over rows with no
  consumer, unless the stage first leaves out responses the integral does not read, or the refusal knows which rows
  are consumed. Whether a row is `fail` there depends on $N \bmod 12$, so a change of grid density or $k$ list can
  turn it on or off.
- **At `main.py:385`** (where the source integral takes the row). It sees only consumed rows. On every scope
  examined no consumed row is `fail` or `incomplete`. It is also where the `functions` would be refused today, by
  `build_partition` (`QuadSourceIntegral.py:373`, `:498`, `:504`), far later and with less to say.
- **The geometric reason** a refusal must name is available from the classifier's metadata, with one defect: a `fail`
  row whose numeric region has 4 points carries `comment = "No WKB region and no numeric region"`
  (`GkSourcePolicyData.py:421`; R1 and the three prompt 24 Q rows), which is false.

---

## 4. The options, as the reading leaves them

No option is recommended. C2 (delete `"maximize-numeric"`, `"minimize-WKB"` and the branch; one spelling; each
warning keeps the offending value) is done under all three, as decided on 2026-12-17. `crossover_z` does not move
under any of them: Q2's rule reproduces it bit for bit on every `GkSource` examined.

### (i) Keep the layer; B3 and C2

- **Changes.** `MetadataConcepts/GkSourcePolicy.py` and `QuadSourcePolicy.py` (vocabulary, warnings);
  `ComputeTargets/GkSourcePolicyData.py` (the branch, `:541-551`; the refusal if it sits there; the `fail` comment);
  `main.py` (the refusal if it sits at `:385`; the dump: `validate_GkSourcePolicy_work` is never wired and
  `dump_incomplete_GkSourcePolicy` reads a non-existent `obj.z_response`, so "gate the dump" means first deciding
  whether there is to be one); `StoreFixtures/real_store_fixtures.py:465`, `:481`; possibly
  `ObjectFactories/GkSourcePolicy.py` (it inserts the raw `numeric_policy` before the constructor substitutes the
  default). New tests: one per route of §3.3 and one pinning `maximize-WKB`'s choice; existing tests touched where
  the fixture's policy value is read (`test_exact_identity_lookups.py`, `test_quadsource_policy_key.py`,
  `test_quadsource_policy_foreign_key.py`, `test_quadsource_integral_parent_key.py`, the fingerprint goldens).
- **Tables.** No schema change. Production rows unchanged (every one is `maximize-WKB`). Fixture rows change value.
- **Stored values.** None can move. Which rows exist changes only if the refusal fires (§3.4).
- **Pair.** Not needed.

### (ii) Remove the classifier and both policy objects

- **Changes.** The consumer, `functions` (`GkSourcePolicyData._create_functions`, `:714-868`, with `_build_phase`
  and its helpers), moves to where `QuadSourceIntegral` builds it from the `GkSource`; the crossover is Q2's rule there.
  Deleted: `MetadataConcepts/GkSourcePolicy.py`, `QuadSourcePolicy.py`; `ObjectFactories/GkSourcePolicy.py`,
  `GkSourcePolicyData.py` (or its policy key only), `QuadSourcePolicy.py`; `apply_GkSource_policy`,
  `_classify_crossover` as a policy function, `_classify_Levin` unless kept. `main.py`: the
  `GkSourcePolicyData` stage (`:2804-3216`, `:3218-3291`), `Gk_cache` (`:3549-3598`, `:3824-3855`) becomes a
  `GkSource` cache, `build_QuadSourceIntegral_payload` (`:358-432`), the four policies (`:4320-4351`),
  `run_pipeline`'s signature and call. `ComputeTargets/QuadSourceIntegral.py`: `build_partition`'s and the numeric
  path's reads, the metadata (`GkPolicy_serial`, `Levin_z_unused`), `__init__`'s `policy`/`quad_policy`, `compute`'s
  check (`:2415`), the parent key (`:2508`). `ObjectFactories/QuadSourceIntegral.py` (three key columns, filters,
  reads, inventory spec). `config/datastore.py`, `config/sharding.py`, `config/fingerprint.py` (format bump, specs),
  `config/defaults.py:208-223`; `tools/inventory_report.py`; the three readers. Tests: about thirty files name these
  objects (`grep -l` in the log); `test_quadsource_integral.py`'s `FakeGkPolicy` (`:211`) and prompt 25's fixture
  there (§6 of the prompt).
- **Tables.** `GkSourcePolicy`, `QuadSourcePolicy` and (or the key of) `GkSourcePolicyData` go; `QuadSourceIntegral`'s
  key changes.
- **Stored values.** No value column can move if `type`, `crossover_z` and `functions` are bit-identical; stored
  metadata changes; every `QuadSourceIntegral` identity changes.
- **Pair.** Needed under `CLAUDE.md` rule 7 (the computing code changes), compared across declared pairings as in
  prompt 24.
- **B3** moves with the representation: a `GkSource` that cannot be represented is refused where it is built, and the
  route tests move with it. §3.4 applies unchanged.

### (iii) Between

Two that the reading shows are clean cuts:
- **(iii-a) Delete `QuadSourcePolicy` alone** (Q4), with C2 and B3 on the layer that stays. No value moves; every
  `QuadSourceIntegral` identity changes; no pair needed.
- **(iii-b) Keep `GkSourcePolicyData` as $G$'s stored consumer row, keyed on its `GkSource` alone; delete
  `GkSourcePolicy`, `QuadSourcePolicy`, `numeric_policy` and the `5pt0` pair; keep the classifier as a function with
  no policy argument (Q2's rule).** No value moves; `GkSourcePolicyData` and `QuadSourceIntegral` identities change;
  a pair is needed only if the classifier's code is replaced rather than its policy argument removed.

### Questions the reading leaves for the user

These are stated, not answered:
1. Which of (i), (ii), (iii-a), (iii-b), or another cut?
2. Under (ii) or (iii-b), are `Levin_z` and `Levin_threshold` kept?
3. Where does B3's refusal sit (§3.4): in `apply_GkSource_policy`, at `main.py:385`, or at the first with the
   top-of-grid rows left out of the stage?
4. Is there to be an incomplete-row dump at all? Today none can run (never wired, and the gated one reads a missing
   attribute).

---

## 5. What the reading could not establish

- **No production store was read.** The `fail` rows on prompt 24's QCD stores (3) and in verification 5.5's store (7)
  are predictions from the grid arithmetic and, for prompt 24 Q, from the reproduction; the stores are on the Mac
  Studio and the second no longer exists. Nothing in this reading ran on a store.
- **The WKB producer's coverage is modelled, not run.** The scripts take every requested WKB sample to be produced
  (`GkWKBIntegration` samples where asked); the numeric side and every stop point are the production integrator's
  own. The model reproduces A3 v2's census in every cell, which it could not do if this were wrong there.
- **`main.py`'s default QCD and LambdaCDM scopes have no recorded census** to compare with; their classification is the
  reproduction's alone.
- **`Levin_z`'s wall-clock cost was not measured**: `_build_phase` needs a stored WKB phase and a background
  $\tau$ table, which only a store or a full Ray-free WKB run would supply.
- **Whether `mixed` with no overlap or the `minimal` fallback can occur on some other shipping $k$ list** is open:
  §3.1 gives the geometry; the scopes examined have none.
