# levin-phase-floor 08 — the trust check's blind spot, then fact-finding for layer 3 and `rtol`

> **Part B, §1, §3 and §4** (the code, its tests and these records), written by the executing agent on the laptop, on
> the prompt as amended by its §9.3 (2026-12-01). **Part A, §2** and **Part A″, §9.2.4** (the measurements, on the Mac
> Studio) are recorded in `docs/levin-phase-floor/08/measurement/` and `docs/levin-phase-floor/08/measurement-add/`;
> prompt §9 holds the rulings. **Part C, §5 and §6** (R34 and the census) and **Part D, §10** (the fact-finding) run
> later on the Mac Studio; the orchestrator appends their records.

**Subject:** prompt 08 §1, §3 and §4, as amended by §9.3 (Part B), on the laptop, in the main checkout
`/Users/ds283/Documents/Code/SecondaryGWKit`, branch `handover-remedial`.
- **Dispatch SHA:** `d4056584` (pushed), the amendment at Part A″'s stop. Its code is 07d's, `2e6fee05`
  (`git diff --stat 2e6fee05 d4056584 -- AdaptiveLevin ComputeTargets LiouvilleGreen tools` empty); the parent module
  is `d4056584:AdaptiveLevin/levin_quadrature.py` (SHA-256 `90e2cd3a…`, 6,805 lines). The parent was run from a
  temporary detached worktree at `d4056584` in the session scratchpad, the main checkout's `venv` symlinked into it,
  removed afterwards.
- The reference implementation is VKDH5, `docs/levin-phase-floor/08/measurement-add/scripts/variants_add/
  levin_quadrature_VKDH5.py` (SHA-256 `77b9b113…`, checked before each use): 07d's module with Part A's `variant 08`
  lines (`measurement/out/variants/VKDV.diff`) and Part A″'s three "prompt 08 addendum" lines
  (`measurement-add/out/variants/VKDH5.diff`). `diff` of the dispatch module against it is exactly those lines.
- `git log --oneline d4056584..HEAD` was empty at the start, at the resume after the session's rate limit, and before
  staging.
- `runregistrykit list` at the start: 115 runs, 113 finished, 2 `unknown` (pre-registry), nothing `running` or stale.
  No Ray was started, no store was opened, no run was registered, nothing was written under `var/`, no `ssh`.

**Commit:** the code commit of this log (one commit, not pushed), on `d4056584`.

**Result:**
- **§1 as amended (VKDH5) is in `AdaptiveLevin/levin_quadrature.py`:** with knots supplied, a Levin leaf the trust
  check and the rate rules trust, spanning $m \ge$ `_LEVIN_KNOT_MIN_KNOTS = 1` knots, is re-solved on its knot
  intervals ($K$), declares $D + |K - Q|$, and returns $K$ if $m \ge$ `_LEVIN_KNOT_VALUE_MIN_KNOTS = 5`, else $Q$;
  value kind `"knots"`; the result gains `num_knot_checks`, `num_knot_values`, `num_knot_solves` and `knots_supplied`;
  `adaptive_levin_sincos(..., knots=None)` passes them through. **It equals VKDH5 bit for bit**, counts mapped, on all
  15 driver calls compared and on the six review calls of §9.3.5 (every leaf included); the 6 calls in which the fix
  does not act equal the parent. One difference from the variant, on reversed spans only, which no knotted call has:
  $K$ is negated there to keep the leaf's orientation (deviation 2).
- **`ComputeTargets/QuadSourceIntegral.py` supplies the knots on every `adaptive_levin_sincos` call**, read from the
  objects it builds the integrand from (the route below), equal value for value to `production_edges`' interior edges
  on group calls and to Part A″'s extended reader on three-Bessel calls of both components (test (e); the six review
  calls, each list's SHA-256 equal to `knots_lists_add.json`'s).
- **§3:** `AdaptiveLevin/tests/test_levin_knots.py` (12 tests: (a) ×3 and a reversed-span (a′), (b) ×4, (c) ×3, (d))
  and `ComputeTargets/tests/test_quadsource_knots.py` (3 tests, (e)). **(a) reproduces the blind spot:** without knots
  a trusted Levin root leaf over 40 knots ends its call at **5.92×** its declaration; with them the leaf returns $K$,
  declares $D + |K-Q|$ (hex-equal to the test's recomputation) above its error, and the call is honest (0.0012).
  **Every breakage caught**, (i)–(viii), by the test §3 names.
- **(f), the review replays:** all six equal VKDH5's replay records (value, abserr, regions, depth, `converged`, the
  rate-rule and chase counts, the knot counts mapped, every leaf); R2-28 honest at 0.000132, `h-1e-8-0-33853` #4 at
  0.00072, `d:h-1e-7-2-1577|a18` at 0.0036 of abserr, as §9.3.4 predicts.
- **Existing assertions:** one test changed, `test_levin_trust_yardstick` test 2's key set, admitting §1.4's four keys,
  with assertions added (deviation 12). No `converged` change in any existing test.
- **The seven roots:** AdaptiveLevin 151 → 163 (+12, the tests added), ComputeTargets 781 → 784 (+3, the tests added;
  the wall-clock flake did not fire, 0.0534 s against 0.06 s), CosmologyModels 39, LiouvilleGreen 156 (skipped 1),
  ObjectFactories 280, RunDrivers 127, tools 64, each equal to its baseline.
- **The LiouvilleGreen draws:** 80 of 80 units pass at both trees; **4,320 of 4,320 calls bit-identical** to the
  parent, none given knots, `num_knot_checks` 0 on every one.

## What shipped

### §1, the code (line numbers at the commit)

**`AdaptiveLevin/levin_quadrature.py`** (7,003 lines):
1. **§1.1, the change in `_check_leaf`** (lines 5505–5583). After the rate rules, on a leaf still trusted, not
   `leaf.is_direct`, and only when the call was given knots (`knots_sorted is not None`): the knots strictly inside
   the leaf's ordered span `[min(a, b), max(a, b)]`, $m$ of them; if $m \ge$ `max(_LEVIN_KNOT_MIN_KNOTS, 1)`, each of
   the $m + 1$ knot intervals is solved by `_adaptive_levin_subregion` called directly, with the call's own arguments
   exactly as the variant passes them (`chebyshev_order`, `rtol`, `notify_label`, `build_p_sample`, the resolved
   diagnostics path, the vectorize cache, `force_direct=False`, `guard_rates`, `guard_sign_change_phases`); $K$ is
   `math.fsum` of their values, **negated when the leaf's span is reversed** (deviation 2); `knot_term = |K - Q|`
   (`float(np.fabs(K - Q))`). The trust declaration is formed as before and then `+ knot_term`, in the variant's two
   statements (line 5561); the value returned is $K$ (`_set_value(leaf, K, "knots")`) if $m \ge$
   `_LEVIN_KNOT_VALUE_MIN_KNOTS`, else $Q$ (`"quarters"`) (line 5577). Nothing else in the check moves: $r$,
   $\delta_1$, $\delta_2$, the chase stop's record, the trust verdict.
2. **§1.2, the argument:** `_adaptive_levin(..., knots=None)` (line 4514, after the two test-only flags, where the
   variant has it), sorted once into `knots_sorted` (line 4967ff., `np.asarray(sorted(float(k) for k in knots))`, the
   variant's expression); `adaptive_levin_sincos(..., knots=None)` (line 6699) passes it through (line 7002), its body
   otherwise unchanged.
3. **§1.4, the counts** (initialised at line 4967, returned at line 6328): `num_knot_checks`, `num_knot_values`,
   `num_knot_solves` (ints) and `knots_supplied` (`knots is not None`). The variant's `num_08_checks` and
   `num_08_redeclared` are both `num_knot_checks`; `num_08_refusals` (always 0 in VKDH5) is not carried.
4. **§1.5, the constants** (lines 556–589): `_LEVIN_KNOT_MIN_KNOTS = 1` and `_LEVIN_KNOT_VALUE_MIN_KNOTS = 5`, under one
   comment giving each one's basis from §1.5 (Part A's tables 2 and 3; the margin 0.743 / 0.442 from `a2_leaves.md`;
   the leaf bands 9/9, 15/33, 55/36, 101/23, 205/0; the call-level counts 247/90, 148/109, 162/99 and the 10×-farther
   counts 13, 153, 27, 49, 113), that the margin is thinnest on 1–4-knot leaves at $V/\pi$ 10–20, that $K$ is
   unmeasured at leaf level on the three-Bessel sine component (`[08-addendum-k-unmeasured-on-sine-component-leaves]`),
   and that $K$'s own error is not added (§9.2.1).
5. **§1.6, docstrings and comments:**
   - the comment above `_LEVIN_TRUST_MAX_RATIO` (what the test cannot see) gains a paragraph, "The knots" (lines
     542–553): what is done where the caller gives knots, and that nothing is where it gives none;
   - `used_interval`'s comment on the value kinds (line 1728), `declared_resolution`'s docstring (line 1908),
     `value`'s (line 1915ff.) and `value_kind`'s (line 1929): the kind `"knots"`;
   - `_adaptive_levin`'s docstring: a paragraph "The knot re-solve" (line 4647) and `:param knots:` (line 4765);
   - `_set_value`'s comment (line 5327): the three kinds and when each is set;
   - `_check_leaf`'s docstring: the trust paragraph's pointer (line 5388) and a paragraph "The knot re-solve" (line
     5407);
   - the result dict's comment on the four keys (line 6323ff.);
   - `adaptive_levin_sincos`'s docstring: `:param knots:` (line 6826), the value kinds under `"num_untrusted_regions"`
     (line 6891) and the four keys (line 6928).

**`ComputeTargets/QuadSourceIntegral.py`** (2,338 lines):
6. **§1.2, the knots on every `adaptive_levin_sincos` call.** A comment block "THE INTEGRAND'S KNOTS" (line 135) and
   three helpers: `_spline_knots` (line 161), `_phase_group_knots` (line 167) and `_three_bessel_knots` (line 225), with
   `KNOT_MERGE_SEPARATION = 1e-9` (line 158). `phase_group_Levin_integral` passes
   `knots=_phase_group_knots(x_span, regime, group.signs, Gk_f, Tq_f, Tr_f)` on each group's call (line 1071);
   `_three_bessel_Levin` forms one list (line 1333) and passes it on all eight calls. `import numpy as np` added.

**The route** (§1.2, "Part B finds the route"). `QuadSourceIntegral` builds each integrand from objects it holds as
arguments, so the helpers read those objects directly, not the integrand's closures:
- **group calls:** from `regime`, the group's `PhaseGroup.signs` and `Gk_f`, `Tq_f`, `Tr_f` — exactly the objects
  `build_phase_groups` wraps (`_OscillatoryG.phase` is `Gk_f.phase`, `_OscillatoryT.phase` is `Tq_f.phase`, a
  `_SmoothT`/`_OscillatoryT`'s `_f` is the `TkSourceFunctions`): for each constituent active in the group (sign
  non-zero and oscillatory), its phase's spline knots (`phase._spline.t`) and its leading table
  (`phase._leading.table`); each `TkSourceFunctions`' friction table (`_friction_F.table`), whatever the regime; the
  Green's function's amplitude-spline knots (`Gk_f.sin_amplitude._spline.t`) if G is oscillatory; each distinct
  table's nodes (`u_nodes` reversed, the values of `_u_asc`), their midpoints formed as `production_edges` forms them,
  and its breaks (`break_points`); then `production_edges`' merge (sorted, strictly inside, kept if more than 1e-9 above
  the last kept, the last dropped if within 1e-9 of the top), and its interior edges;
- **three-Bessel calls:** from the Bessel phase objects at the groups' coefficients and the moduli `Levin_f` evaluates
  (`phase_Gk`, `phase_Tk` at `(k, q c_s, r c_s)`; `mod_Gk` at `k`, `mod_Tk` at `q c_s` and `r c_s`): each object's
  `_corrections.x_star` crossing $\log(x_*/c)$, and, where $c\,e^{\rm lo} < x_*$, its near region's `r_interp` and
  `log_a_interp` breakpoints less $\log c$; sorted, distinct, strictly inside. The objects are the same for the J
  calls (amplitude in `f[0]`) and the Y calls (amplitude in `f[1]`, `f[0]` the constant 0), so every component is
  covered (§9.2.2's (b)). A span that reaches no near region gets `[]`.
Some of the attributes are private to their classes (`_spline`, `_leading`, `_friction_F`, `_corrections`): no public
accessor exposes them, the readers read the same ones, and Part B's paths do not include the classes' modules
(deviation 4; Observations 2). Public accessors are used where they exist (`TablePrimitive.table`,
`CumulativeTable.u_nodes` and `break_points`, `NearRegionData.r_interp` and `log_a_interp`). An object without such
a representation contributes no knots (a test's closed-form stand-in). The integrator names none of this.

### §3, the tests

**`AdaptiveLevin/tests/test_levin_knots.py`** (new, 12 tests). Without Ray or a datastore. The parent is `d4056584`'s
module by `git show` (`load_parent_08()`). The constructed integrand of (a), (c), (d): on $[0, 1]$, $f = (p, 0)$
against $\sin\theta$, $\theta = 90\pi x$ ($V = 90\pi$, $\theta'$ supplied), $p(x) = 1 + x/2 + 10^{-6} z(x)$, $z$ linear
between 40 knots drawn uniformly (numpy `default_rng(5008)`) with values uniform in $[-1, 1]$: a derivative jump at
every knot; its integral exact in closed form piece by piece (mpmath, 40 digits). $N = 24$, rtol $10^{-6}$, atol
$10^{-15}$.

| §3 | test | what it asserts (measured) |
|---|---|---|
| (a) | `TestBlindSpot.test_a1_without_knots_a_trusted_leaf_understates` | no knots: one region, the root, a trusted Levin leaf over all 40 knots, $r = 0.165$; its true error $6.87\times10^{-9}$ is **5.92×** its $e'$ ($1.16\times10^{-9}$, = its declared resolution); the call converged and dishonest |
| (a) | `test_a2_with_knots_the_leaf_returns_K_and_bounds_its_error` | with the knots, the same leaf (held by `depth_max=0`): trusted, value kind `"knots"`, value $= K$, `value_own` $= V_P$, $r$ and declaration $D + |K-Q|$ equal, by hex, to the test's own recomputation from the leaf's solves; declaration $8.03\times10^{-9}$ ≥ true error $1.4\times10^{-16}$; call unconverged; counts 1 / 1 / 41 |
| (a) | `test_a3_with_knots_the_call_is_honest` | with the knots, default depth: converged, 12 regions, error/abserr 0.00118, every leaf within its $e'$; counts 7 / 6 / 76 |
| (a′) | `test_a4_reversed_span_K_keeps_the_orientation` | on $(1, 0)$, depth 0, 40 knots: value kind `"knots"`, value $= K$ recomputed, $K$ of the sign of $-\int_0^1$, declaration ≥ its error (deviation 2) |
| (b) | `TestArgument.test_b1_none_and_empty_on_a` | (a)'s call with `knots=None` and `knots=[]` each equal the parent (every compared key and region field), `knots_supplied` False / True, counts 0 |
| (b) | `test_b2_none_empty_and_outside_on_an_existing_test` | 07c's (f1) (07d's (d) test's call): `None`, `[]` and knots all outside the span equal the parent |
| (b) | `test_b3_knots_only_inside_clenshaw_curtis_leaves` | 07d's (e) window integrand: four knots inside the window, which is Clenshaw–Curtis leaves only: equal to the parent |
| (b) | `test_b4_unsorted_knots_as_sorted` | shuffled knots give the sorted call bit for bit |
| (c) | `TestThresholds.test_c1_one_knot` | root leaf (`depth_max=0`, atol $10^{-6}$) over 1 knot: re-solved as the two intervals $[0, k_1]$, $[k_1, 1]$ (wrapper), declares $D + |K-Q|$ (hex), returns $Q$ (`"quarters"`, hex) |
| (c) | `test_c4_four_knots` | over 4: 5 intervals, $D + |K-Q|$, returns $Q$ |
| (c) | `test_c5_five_knots` | over 5: 6 intervals, $D + |K-Q|$, returns $K$ (`"knots"`, hex) |
| (d) | `TestCounts.test_d_counts` | on (a) with knots, through a wrapper of `_adaptive_levin_subregion` (an interval solve is one made from `_check_leaf`; a check's intervals start at the leaf's start, which is not a knot, then at its knots): `num_knot_checks` = 7 groups, `num_knot_values` = 6 groups over ≥ 5 knots, `num_knot_solves` = 76 interval solves; `num_subregion_solves` and `num_cc_solves` equal the counts of the driver's own (`_solve`) solves and their Clenshaw–Curtis ones; 75 of the 76 interval solves went to Clenshaw–Curtis, none counted in `num_cc_solves` |

**`ComputeTargets/tests/test_quadsource_knots.py`** (new, 3 tests): §3 (e). `adaptive_levin_sincos` is replaced in
`QuadSourceIntegral`'s namespace by a recorder (span, integrand, phase, keywords) returning a stand-in result; nothing
is integrated. The readers are the records: `tools.filon_reference.production_edges` (imported), and Part A″'s
`knots_add.py`, loaded from `docs/levin-phase-floor/08/measurement-add/scripts/` by path, its SHA-256 (`b4c346d6…`)
checked.
- **(e1) group calls:** `test_quadsource_integral.py`'s realistic Case (shape "together", $x_r = 100$), every Levin
  sub-interval (regimes (F,F,T), (T,F,T), (T,T,T); 7 group calls), with two stand-ins made production's shape for the
  test (`mock.patch`, restored): G's `sin_amplitude` (a bound method in the fixture) as a `ZSplineWrapper` of a spline
  through its samples, and each T's `_friction_F` (a closed form in the fixture) as a `TablePrimitive` on a
  `CumulativeTable` with two declared breaks, one 4e-10 from a node (the merge then drops one value on the four (T,T,T)
  calls: 453 knots against 454 unmerged). Each call's list equals `production_edges`' interior edges by hex (7, 27, 27,
  453, 453, 453, 453 knots).
- **(e2) the cosine and sine components:** `_three_bessel_Levin` with `bessel_phase` objects (G at order 1/2, closed
  form; T at 5/2, a near region below $x_* = 64.5$), $k = 2$, $q = 1$, $r = 1.5$, $b = 0$, over $\eta$ from the cut to
  200: each of the eight calls' list equals the extended reader's (15 knots each); the reader reads the J calls'
  `f[0]` "direct" and the Y calls' `f[1]` "via Levin_f", `f[0]` "no closure".
- **(e3) no near region:** a span above $x_*$ for every object: each of the eight calls gets `[]` (not `None`), as the
  reader's.

**Existing tests.** §3 predicts every existing assertion unchanged. One existing assertion changed:
**`AdaptiveLevin/tests/test_levin_trust_yardstick.py`**, test 2 (`TestCodeIsTheVariants.test_bit_identical_to_the_variant`,
all nine cells and the test). It pins the commit's result **key set** against 06l's variant's, admitting each prompt's
new keys by name (`NEW_KEYS`); the four keys §1.4 adds made the sets differ (10 failures at the commit before the
change). Changed: `KNOT_KEYS_08` (the three counts and `knots_supplied`) joins `NEW_KEYS`, so they are admitted and left
out of the comparison as 07d's four counts are; and, since no cell passes knots, **assertions added** per cell: each
count 0 and `knots_supplied` False. A docstring paragraph beginning "Since prompts/levin-phase-floor/08-…" says so.
Every other assertion is unchanged and passes; no value or region field of any cell moves (none is given knots). No
other existing test changed, in `AdaptiveLevin/` or `ComputeTargets/`: the existing `ComputeTargets` tests that run
`QuadSourceIntegral`'s Levin calls are now given knots (the realistic flavour's phases' splines and leading tables;
the exact flavour's stand-ins, `[]`) and all pass unchanged (784 OK, Verification 1).

### Records (`docs/levin-phase-floor/08/code/`)

- `compare_vkdh5_08.py`, `out/compare_vkdh5_08.{txt,json}`: the commit against VKDH5 and the parent on 15 driver calls,
  and, apart, the reversed span.
- `breakages_08.py`, `out/breakages_summary.txt`, `out/breakages/`.
- `replay_review_08.py`, `out/replay_review_08.{txt,json}`: §3 (f) and §9.3.5's six review calls, from the captures'
  copies (an argument; not in the repository).
- `lg_draws_08.py` (07d's harness copied, changed where marked "prompt 08": 08's four keys recorded and left out of
  the result digest; two trees; the report classed by `num_knot_checks`), `out/parent/`, `out/commit/`,
  `out/lg_draws_report.{txt,json}`.
- Each script is `black`-formatted before its recorded run, and its outputs record its SHA-256; no `CLAUDE.md` change
  is needed.

## Predictions and verdicts

### Part B's acceptance (§7 item 2)

| Rule | Number | Verdict |
|---|---|---|
| §1 as amended | §1.1–§1.6; equal to VKDH5 with mapped counts on 15 driver calls and the six review calls (deviation 2 apart, reversed spans only) | holds |
| `QuadSourceIntegral`'s lists equal §1.2's readers' | test (e) on 7 group and 16 three-Bessel calls; the six review calls, SHA-256 as recorded | holds |
| every test of §3 passing | the seven roots (Verification 1) | holds |
| every breakage caught | (i)–(viii), each by the test §3 names (Verification 2) | holds |
| existing assertions unchanged (§3's prediction) | one changed: the yardstick test's key set (deviation 12) | fails, as listed |
| the seven roots rising only by the tests added | AdaptiveLevin +12, ComputeTargets +3 = tests added; the other five equal | holds |
| the LiouvilleGreen draws with no new failure, every call bit-identical | 0 of 80 units newly failing; 4,320 of 4,320 calls bit-identical | holds |
| the review calls equal VKDH5's records (§9.3.5) | 6 of 6, every leaf | holds |

### §5's and §6's predictions, copied before they run — not yet scored (Part C)

*Copied word for word from the prompt, §5 and §6, their headings demoted two levels. Not yet scored.*

#### 5. Rehearsal R34 — on the Mac Studio, after the code commit is pushed

As 07d §5, with:
- records under `var/levin-phase-floor-08/rehearsal/`;
- slug `r34-08`, `--prompt 08`, `--job-name levin-phase-floor-08`, and the fingerprint `1b332ffa…`; R33's command
  line, as recorded in 07d's rehearsal (`out/r33_launch_check.txt`), with only the names changed.

**The parent rehearsal is R33** (`levin-phase-floor-07d-r33-07d-20261125T024452`, `var/datastores/levin-phase-floor-07d-r33*`,
kept), built at `80804e75`, whose code is `2e6fee05`'s. S0′ through the readers are 07d §5's items 1–6 with R33 for
R32 and R34 for R33. **S3** reports every row whose new declaration is smaller and fails, with its calls' refusals.

#### 6. The census — on the Mac Studio, Ray-free, on A3 v2's scratch copy

07d's census harness (`docs/levin-phase-floor/07d/census/scripts/`) is copied, changed where marked "prompt 08", and
re-run at the code commit. The "before" is 07d's census (`levin-phase-floor-07d-census-20261125T131837`, checkpoint
`529ed915…`). The harness records the fix's counts on every call, and the per-leaf records §2.2 needed if the region
pickles did not hold them, so that Part D and later prompts can count without a replay.

**Gate X0, before the run:** as 07d's Z0, with 07d for 07c: the parent's code is 07d's; the harness reproduces 07d's
census at the parent on the 100 K0 units; the instrument changes nothing; the new code is deterministic; the
projection from K0. Beyond 48 hours is a stop.

**Predictions, fixed before the run,** copied unchanged into `state/predictions.md` with §9's additions:
- **X1 — nothing else moves.** Every call in which the fix does not act equals 07d's call bit for bit in value,
  abserr, `converged`, `num_regions` and maximum depth; every row all of whose calls are such equals 07d's totals.
- **X2–X3, X5–X7:** as 07d's Z2–Z3 and Z5–Z7.
- **X4 — honest where it is referenced:** every referenced call of §2.1, (Rb) and the carriers included, scored from
  the census by 07's rule, honest or unconverged.
- **X8 — the code is the chosen variant:** every census call Part A replayed equals the variant's replay record.
- **X9 — the blind spot under the fix:** §2.2's count re-taken on this census; every trusted Levin leaf of the kind
  the fix addresses is refused, re-declared or bounded as §9 states.

**Descriptive, not scored:** as 07d's, against 07d's census; and where the fix acts, by knot band.

### §9.3.4's additions to §5's and §6's predictions, copied before they run — not yet scored (Part C)

*Copied word for word from the prompt, §9.3.4. Not yet scored.*

#### 9.3.4 Additions to §5's and §6's predictions

- **X1** counts a call untouched if `num_knot_checks` is 0, and compares value, abserr, `converged`, `num_regions` and
  the maximum depth. On Part A″'s 4,294 replays, 2,970 are untouched, and each equals 07d's code in those and in every
  returned leaf it has (§1.3). 1,324 are touched; 354 of them equal 07d's code at call level, their leaves not.
- **X4.** Every referenced call of §2.1 is predicted honest or unconverged, as in VKDH5's replays: 492 honest and 1
  unconverged (the regression call unconverged at 07d's code too) of 493 scored, and the 82 referenced newly knotted
  analytic calls honest. The carriers' ratios under VKDH5: R2-28 0.000132 and 0.000133 (1.10 at 07d's code);
  `R:a:W2-0-12977-5` 0.00033 and 0.00215; refs7's seven at both rtols $9.9\times10^{-7}$–0.00072; (Rb)'s
  `h-1e-*-2-21710` #3 $6.4\times10^{-5}$ (1.10 at 07d's code).
- **X8 — the code is VKDH5.** Every census call among Part A″'s 4,294 VKDH5 replay records
  (`measurement-add/KEPT_REPLAYS_ON_MAC_STUDIO/VKDH5.txt`) equals its record bit for bit in value, abserr,
  `converged`, `num_regions` and maximum depth, and in the counts by §1.4's mapping (`num_knot_checks` to
  `num_08_checks`, `num_knot_values` to `num_08_value_changed`, `num_knot_solves` to `num_08_extra_solves`). A
  record whose rtol override no census call has is not scored. **Holds** if all do.
- **X9 — the blind spot under the fix.** §2.2's count re-taken on the census, with the knots `QuadSourceIntegral`
  supplied: every returned trusted Levin leaf that spans one or more knots declares $D + |K - Q|$; it has value kind
  `"knots"` if it spans five or more, and `"quarters"` if it spans 1–4. **Holds** if so. Reported by knot band, kind
  and $V/\pi$ band, with the sine-component calls apart. A census call given no list (`knots_supplied` false) is
  listed: none is predicted.
- **§5, R34 against R33.** Outside `QuadSourceIntegral` nothing moves (no provider changes). Inside it, a row may move
  only if one of its calls has `num_knot_checks` above 0; every other row equals R33's. S3 is scored as written; a row
  past its bound is reported with its calls' `num_knot_checks`.
- **Descriptive, added:** `num_knot_checks`, `num_knot_values` and `num_knot_solves` by kind, knot band, $V/\pi$ band
  and rtol; the share of each call's abserr the re-solved leaves declare; `converged` changes against 07d's in each
  direction, with the calls listed (none predicted: none on the 4,294); values moved past the sum of the two codes'
  abserrs, listed for references (orchestrator note §0.1).

## Deviations from the prompt

1. **`IMPLEMENTATION CHOICE`** — the names §1 leaves to the agent: in `_check_leaf`, `knot_term` ($|K - Q|$),
   `knot_value` ($K$), `num_leaf_knots` ($m$), `leaf_knots`, `breaks`, `interval_values`, and `knots_sorted` in the
   driver, for the variant's `dS_08`, `alt_08`, `ks_08`, `brk_08`, `vals_08` and `knots_08`; in `QuadSourceIntegral`,
   `_phase_group_knots`, `_three_bessel_knots`, `_spline_knots` and `KNOT_MERGE_SEPARATION`; the test modules
   `test_levin_knots.py` and `test_quadsource_knots.py`. The variant's `max(_V08_MIN_KNOTS, 1)` is kept as
   `max(_LEVIN_KNOT_MIN_KNOTS, 1)`, so that a leaf spanning no knot is never re-solved whatever the constant.
2. **`IMPLEMENTATION CHOICE`** — **$K$ is taken in the leaf's orientation.** §1.1 re-solves the leaf on the knot
   intervals of its ordered span $[\ell, h]$ and calls their sum $K$; the variant does exactly that, so on a leaf whose
   span is reversed ($a > b$, which the driver supports for a reversed `x_span`) its $K$ is $\int_\ell^h = -\int_a^b$
   while $Q$ is $\int_a^b$: it declares about $2|Q|$ and returns the wrong sign (`compare_vkdh5_08.txt`, "Apart": on
   (a)'s integrand over $(1, 0)$, VKDH5 returns $-1.768\times10^{-3}$ declaring $3.5\times10^{-3}$, where the integral
   is $+1.768\times10^{-3}$). The commit solves the same ordered intervals and negates their sum when $a > b$
   (two lines). On an ascending span, which is every span `QuadSourceIntegral` makes (both its `x_span`s are
   `(log(lower), log(upper))`), the computation is the variant's bit for bit; no call passing knots has a reversed span
   in production, and LiouvilleGreen passes none. Test (a′) holds it. Reported for the orchestrator to confirm or
   reverse; reverting is the two lines.
3. **`IMPLEMENTATION CHOICE`** — `knots_supplied` is a bool (`knots is not None`), the inverse of the variant's int
   `num_08_no_knots`; the variant's `num_08_refusals` (0 on every call: VKDH5 refuses nothing) is not carried. §1.4
   names the four counts and their mapping; the compare and replay scripts check `num_08_refusals == 0` and
   `num_08_redeclared == num_08_checks` on every call.
4. **`IMPLEMENTATION CHOICE`** — **the route reads private attributes, duck-typed.** `QuadSourceIntegral` has the
   objects in hand (no closure is walked), but the knots live in attributes their classes keep private
   (`PrimitivePhase._spline` and `._leading`, `TkSourceFunctions._friction_F`, `ZSplineWrapper._spline`,
   `BesselPhaseFunction`/`BesselAmplitude._corrections`), the readers read the same ones, and the classes' modules are
   outside Part B's paths. Public accessors are used where they exist. Each read is `getattr`-guarded: an object
   without the representation contributes no knots, where the reader raises. Without that the closed-form stand-ins of
   the existing `ComputeTargets` tests (exact flavour) would raise. On production's objects the two agree (test (e),
   the six review calls); the census's X8 and X9 check every call's list.
5. **`IMPLEMENTATION CHOICE`** — test (a)'s integrand: an amplitude piecewise **linear** (a first-derivative jump at
   each of 40 knots), $V = 90\pi$ over the region. It was found by a search in the session scratchpad (knot counts 24
   and 40, $V$ 40π, 64π, 90π, seeds 0–15, the jumps scaled by $10^{-6}$): kinks of $O(1)$ forced refinement to
   Clenshaw–Curtis leaves, and smaller $V$ left the leaf honest; this one ends its call on a trusted root leaf at 5.92×
   its declaration, r = 0.165, in the range 07d's census found (1.68–4.18 of the call's abserr). $90\pi$ is at the top
   of "a few tens of π". The leaf with knots is observed at `depth_max = 0`, since at full depth the re-declared leaf is
   bisected and not returned; the call at full depth is checked honest separately (a3).
6. **`IMPLEMENTATION CHOICE`** — (c) uses (a)'s root leaf, held by `depth_max = 0` and accepted by atol $10^{-6}$
   (atol changes no solve), with the first 1, 4 and 5 of (a)'s knots; (b)'s "existing test" calls are 07d's (d)
   (07c's (f1)) and 07d's (e) window integrand, compared with `d4056584`'s module by `git show`.
7. **`IMPLEMENTATION CHOICE`** — a test §3 does not list, (a′), on the reversed span (deviation 2).
8. **`IMPLEMENTATION CHOICE`** — (e)'s group call is `test_quadsource_integral.py`'s realistic Case, with two of its
   stand-ins replaced for the test by production's shapes (`mock.patch`, restored): G's `sin_amplitude`, a bound
   method there, by a `ZSplineWrapper`; each T's `_friction_F`, a closed form there, by a `TablePrimitive` on a
   `CumulativeTable` with breaks. On the fixture as it stands `production_edges` raises (it reads
   `sin_amplitude._spline.t` and `_friction_F._table`). The extended reader is loaded from its record under `docs/`
   by path, its SHA-256 checked, and `tools.filon_reference` is imported by a `ComputeTargets` test (read, not
   changed).
9. **`IMPLEMENTATION CHOICE`** — (f)'s "if your route can be exercised on a capture's objects": the replay script
   recovers from each capture's closures the objects `QuadSourceIntegral` would hold (as the readers recover them) and
   runs `QuadSourceIntegral`'s helper on them; the list it returns is the one the replay passes, checked against the
   readers' and `knots_lists_add.json`. The objects' assembly by `phase_group_Levin_integral` / `_three_bessel_Levin`
   itself is covered by test (e).
10. **`IMPLEMENTATION CHOICE`** — the LiouvilleGreen draws run two trees (parent and commit), not three: VKDH5 given
    no knots is 07d's code, and §3 predicts the commit bit-identical to the parent on every draw call.
11. **`STRUCTURALLY REQUIRED`** — the breakages are reverted by writing the files' original bytes back, not by
    `git checkout --`, which would restore the dispatch's files and discard the change under test; after each, both
    files' SHA-256 and `git status --short` are checked equal to their values at the start.
12. **`STRUCTURALLY REQUIRED`** — an existing assertion changed (§3 predicted none): `test_levin_trust_yardstick` test 2 pins the result's key set against 06l's variant, admitting each
    prompt's new keys by name; §1.4's four keys had to be admitted for it to pass, which is as 07b, 07c and 07d each
    changed it. Assertions were added (each count 0, `knots_supplied` False), none weakened (above, "Existing tests").

## Verification performed

1. **The seven roots at the commit, serially** (the commit's working tree; `levin_quadrature.py` SHA-256
   `b472367d…`, `QuadSourceIntegral.py` `9bf305e2…`). The laptop carried a heavy system load during the ComputeTargets
   run (load average 50 at its start, 16 at its end: Time Machine and Spotlight), which slowed it to 1,404 s:

| root | baseline (dispatch SHA) | at the commit |
|---|---|---|
| AdaptiveLevin | 151 OK | 163 OK (+12, the tests added) |
| ComputeTargets | 781, 1 failure (the wall-clock flake) | 784 OK (+3, the tests added; the flake did not fire: 0.0534 s against 0.06 s) |
| CosmologyModels | 39 OK | 39 OK |
| LiouvilleGreen | 156 OK, skipped 1 | 156 OK, skipped 1 |
| ObjectFactories | 280 OK | 280 OK |
| RunDrivers | 127 OK | 127 OK |
| tools | 64 OK | 64 OK |

   Only the log and the board changed after that.

2. **The breakages** (`breakages_08.py`, `out/breakages_summary.txt`, `out/breakages/`), each applied as text
   replacements, both new test modules run, the file's bytes written back (both files' SHA-256 and `git status
   --short` as at the start, after each):

| breakage | caught by (tests failing) | named in §3 |
|---|---|---|
| (i) $K$ returned, declaration left at $D$ | a2 (the declaration and the bound), c1, c4, c5 (the declaration), (d) | (a)'s bound |
| (ii) $Q$ on every leaf, $D + |K-Q|$ declared (VKD) | a2 and c5 (value kind and value), a4 | (a)'s and (c)'s value kind and value |
| (iii) `adaptive_levin_sincos` not passing `knots` | a2, a3, a4, b1 (`[]`'s `knots_supplied`), c1, c4, c5, (d) | (a) |
| (iv) `_LEVIN_KNOT_MIN_KNOTS = 2` | c1 | (c) |
| (v) the interval solves through `_solve()` | (d); also c1, c4, c5 (the wrapper sees no interval solve) | (d) |
| (vi) `QuadSourceIntegral` passing no knots | e1, e2, e3, every call | (e) |
| (vii) `_LEVIN_KNOT_VALUE_MIN_KNOTS = 1` | c1, c4 (return $K$); also (d) | (c) |
| (vii) `_LEVIN_KNOT_VALUE_MIN_KNOTS = 6` | c5 (returns $Q$); also (d) | (c) |
| (viii) the Y calls (`f[0]` constant) given no knots | e2 and e3 on Y1–Y4 only | (e)'s sine-component case |

3. **The comparison with VKDH5** (`compare_vkdh5_08.py`): 15 driver calls ((a)'s integrand with `None`, `[]`, 40, 20
   alternate and the first 20 knots, at depth 0 with 40, and (c)'s three; 07c's (f1) with `None`, `[]`, knots outside
   and 25 interior knots on a smooth integrand; 07d's (e) window integrand with `None` and 60 knots across it): **15 of
   15 equal to VKDH5** in every result key but `elapsed` and every region field (28 of them), the counts equal by §1.4's
   mapping with `num_08_redeclared = num_08_checks` and `num_08_refusals = 0`; the fix acts in 9; **the 6 where it does
   not equal the parent**. Apart: on the reversed span the commit returns $K = +1.768\times10^{-3}$ declaring
   $2.4\times10^{-9}$ (5 knots) where VKDH5 returns $-1.768\times10^{-3}$ declaring $3.5\times10^{-3}$ (deviation 2).

4. **The review replays** (`replay_review_08.py`, §3 (f) and §9.3.5), from the six captures' copies in the session
   scratchpad, each SHA-256 checked:

| call | knots (route = readers, SHA-256 as recorded) | value | abserr | regions | depth | converged | checks / values / solves | equal to VKDH5's record (keys, counts, leaves) | against its reference |
|---|---|---|---|---|---|---|---|---|---|
| R2-28 (`c-1e-7-0-13757-5`) | 1,651 (yes, yes) | `-0x1.654fbb8b39413p-96` | `0x1.2fe1f1b98b719p-121` | 92 | 12 | yes | 15 / 9 / 488 | yes, 92 leaves | 0.000132, honest |
| `h-1e-8-0-33853` #4 | 273 (yes, yes) | `-0x1.bdb2b1ad905b4p-81` | `0x1.2670d0ec16d1ep-107` | 43 | 8 | yes | 15 / 11 / 255 | yes, 43 leaves | 0.00072, honest |
| `d:h-1e-7-2-1577\|a18` (Y2) | 14 (yes, yes) | `0x1.3f74fdfb0edfap-45` | `0x1.4974601cc5487p-81` | 15 | 4 | yes | 2 / 1 / 11 | yes, 15 leaves | 0.0036, honest |
| `R:a:R2-21` (J1) | 8 (yes, yes) | `0x1.2ee37d4214665p-47` | `0x1.27e222c031f6ap-84` | 5 | 3 | yes | 1 / 0 / 4 | yes, 5 leaves | — |
| `R:a:R2-27` (J3) | 0 (yes, yes) | `0x1.3d166564682cep-50` | `0x1.e975a4fc38548p-86` | 1 | 0 | yes | 0 / 0 / 0 | yes, 1 leaf | — |
| `R:a:R2-23` (Y1) | 3 (yes, yes) | `0x1.0ad00b751b38ep-38` | `0x1.d8f1ca6d0c9abp-77` | 1 | 0 | yes | 0 / 0 / 0 | yes, 1 leaf | — |

   Every value equals §9.3.5's table. The references' spreads are at most $1.4\times10^{-4}$ of the abserr. The route
   was exercised on each capture's objects (deviation 9); Ray was not initialised.

5. **The LiouvilleGreen draws:** `lg_draws_08.py` over seeds 0–19, the four default tests of `test_3bessel_analytic.py`,
   80 units under each of the two trees, `--jobs 6` (`out/lg_draws_report.txt`): test outcomes pass → pass 80, newly
   failing 0; 4,320 Levin calls paired, none unpaired; **4,320 with `num_knot_checks` 0, every one bit-identical to the
   parent** (value, abserr, every region, every result key but `elapsed`, `location_skipped_phases` and the counts);
   none given knots; regions 96,191 at both; 07a's three and 07c's 26 named calls unchanged; the three-Bessel results
   547 honest of 1,080 at both. Wall summed over units: parent 986.3 s, commit 987.0 s.

6. **black** on every Python file changed or added; `--check` clean on `AdaptiveLevin/`, the two `ComputeTargets`
   files and `docs/levin-phase-floor/08/code/`. `git log --oneline d4056584..HEAD` empty before staging; `git status
   --short` lists only the dispatch's paths; the scratch worktree removed and pruned.

## Observations not acted on

1. **VKDH5 mis-signs $K$ on a reversed span.** Deviation 2: the variant's $K$ is the integral over the ordered
   span, so on a leaf with $a > b$ it has the opposite sign to $Q$; the declaration then carries $\approx 2|Q|$ and the
   value returned on a leaf over five or more knots is $-$(the integral). No call Part A or A″ replayed has a reversed
   span with knots (QuadSourceIntegral's spans ascend), so no record is affected. The commit negates $K$ there.
2. **The knots are read through private attributes.** `QuadSourceIntegral` reads `PrimitivePhase._spline` and
   `._leading`, `TkSourceFunctions._friction_F`, `ZSplineWrapper._spline` and the Bessel objects' `_corrections`,
   as 08's readers do. A public accessor on each (e.g. a `knots` or `breakpoints` property beside `z_samples`) would
   make the route independent of those names; the classes' modules are outside Part B's paths. And an object without
   the representation contributes nothing silently (deviation 4): a production object of another shape would give a
   short list without an error. Part C's X8 (each census call's list against `knots_lists_add.json`) and X9
   (`knots_supplied` on every call) see that on the census.
3. **`test_quadsource_integral.py`'s realistic Case is not production's shape where the knots live:** G's
   `sin_amplitude` is `bessel_phase`'s modulus (a bound method, no spline) and each T's friction primitive is closed
   form (no table), so `production_edges` cannot read it and the realistic tests' group calls get fewer knots than a
   production call of the same shape would (still some: the phases' splines and leading tables). Test (e) patches
   both for its own calls only.
4. **On test (a)'s calls the knot intervals go almost all to Clenshaw–Curtis:** 75 of 76 interval solves under the
   gate (its leaves are short, $V/\pi$ ≈ 11 at depth 3, split by up to 15 knots). $K$ there is a sum of
   Clenshaw–Curtis solves, the regime §9.2.3 found $K$ less accurate on few-knot leaves; here it is exact to
   $10^{-16}$ (the amplitude is linear between knots).
5. **`_three_bessel_knots` reads each crossover twice:** a Bessel phase and its modulus share one `_corrections`, so
   each knot is computed twice and deduplicated by the set, as in the reader.
6. **The merge tolerance is absolute, $10^{-9}$ in $\log(1+z)$,** as `production_edges` has it: two knots closer than
   that are one. On test (e)'s constructed table it drops one value on the four (T, T, T) calls. Not measured on the
   census.

## State handed on

- The code commit (not pushed). Part C (§5 R34, §6 the census) runs on the Mac Studio after it is pushed; Part D after.
- No issue moves in this commit (§4); `docs/OPEN_ISSUES.md` is not touched.
- The scratch worktree at `d4056584` is removed and pruned; nothing is running.

## Part C: the Mac Studio record (appended by the orchestrator, 2026-12-08)

Part C ran from 2026-12-02 to 2026-12-07 on the Mac Studio (`mps026298`), through an orchestrator session there, from the
worktree `SecondaryGWKit-lpf08-2fe8c43` at Part C's dispatch SHA `2fe8c438`, whose code is the code commit `51ed6f69`'s
(the orchestrator note's §C.5). The Mac Studio orchestrator dispatched a rehearsal agent (R34) and a census agent, and
held them at the note's planned stops 1, 2 and 3, checking each stop with readers of its own. After stop 3, on the user's
word (*"Yes, please go ahead with your proposed six steps"*), it scored X10, X1 and X8 first, then X2–X9, reviewed Part C
under the note's §C.2 with an independent review reader, **all passing**, took references for the 55 calls that moved
past the sum of the two codes' abserrs (refs8), and measured K and Q on the f[1] leaves of the three-Bessel Y calls
(`[08-addendum-k-unmeasured-on-sine-component-leaves]`, the sine agent). The records are in `docs/levin-phase-floor/08/`:
- `rehearsal/` and `census/`: each agent's log, verification, issues, scripts and outputs;
- `review/`: the Mac Studio orchestrator's stop records, checks and scripts, its review (`review/review.md`), its review
  reader's re-score (`review/final/`), refs8 (`review/refs8/`) with its own scorer (`review/refs8_check/`), and the
  sine measurement (`review/sine/`) with its own re-score (`review/sine_check/`);
- `laptop_rechecks/`: the laptop orchestrator's copy-back lists and re-checks at §C.4.

The four agents' logs are appended below as written on the Mac Studio, refs8's and the sine agent's with their headings
moved down one level; Part A's and Part A″'s logs follow them, also moved down one level. What stays on the Mac Studio
is in `08/KEPT_ON_MAC_STUDIO.md`. `VERIFICATION.md` §8 is the summary.

**A naming correction.** `adaptive_levin_sincos` integrates $f_0 \sin\theta + f_1 \cos\theta$. The three-Bessel calls
this prompt and its issues call the "sine component" carry their amplitudes on `f[1]` (with `f[0]` the constant
`lambda x: 0.0`): they are the Y calls, and `f[1]` multiplies $\cos\theta$. The issue identifiers keep their names; the
prose of the prompt is corrected (§9.5). Every reader and measurement selected the population by index, so nothing
computed depends on the name.

**The user's words at the stops,** relayed by the laptop orchestrator: stop 1 *"Yes, please continue"*; stop 2 *"Yes,
please accept these readings and launch the census"* (X0 (3) read by calls, the quiet unit `h-1e-8-1-14543`); stop 3
*"Yes, please go ahead with your proposed six steps"*; the sine agent's questions *"Yes, please send those answers, as
you recommend. Fix the naming error at the records commit."* ("scored" as Part A read it, settled and decided; six
processes after refs8; v4 and the 48-point rule split at the census's knots; Part A's 48-point rule), and *"Launch now"*
beside another project's job; the final report *"Yes, accept both and start the copy-back"* (the sine agent's
deviations 10 and 11). Two usage-limit breaks of the session were resumed on *"Try again"*.

**The verdicts on the predictions** (§5; §6; §9.3.4 and §9.4):

| | Verdict | Numbers |
|---|---|---|
| Part B's review (§9.3.5) | **holds** | the six review calls replayed at `51ed6f69` from hashed copies of their captures, each equal to VKDH5's replay record in `float.hex`, counts included, with the readers' knot lists (Decisions, **08 Part B lands**) |
| §5, S0′ | **holds** | `git diff --stat 2e6fee05 d4056584 -- . ':!docs' ':!prompts'` lists `CLAUDE.md` alone; R33 is the parent |
| §5, the fingerprint | **holds** | R34 `levin-phase-floor-08-r34-08-20261202T103054` gives `1b332ffa…`, re-taken read-only; R34's files hash the same before and after |
| §5, the lock | **holds** | acquired before R34, `set-pid` at R34's launch and at the replay's, released 15:04:10Z after `ray-processes` listed nothing |
| §5 and §9.3.4, R34 against R33 | **holds, and tabulated** | outside `QuadSourceIntegral` 360,462 value-table rows identical, 0 unclassified differences; inside it 536 of 864 rows moved, 328 identical; `total_converged` 864 → 864, no record's `converged` flipped; no row past the sum of its two abserrs. §9.3.4's row prediction: 536 moved rows each with a call with a knot check, 0 moved without one (25 unmoved with one, 303 without) |
| §5, S3 | **holds** | 0 violations in 864 rows, scored exactly; the largest $\|t_{34}-t_{33}\|/(e_{33}+e_{34})$ 0.0447; of the 21 rows whose declaration fell, none fails; 4 group records past $e_{33}+e_{34}$ (1.019–1.145), each in a row that holds |
| §5, S1, S2, S4 | **hold** | S1 12 of 12 located and honest, worst 0.0477 (w10); S2 $5.66\times10^{-5}$ and $1.57\times10^{-4}$ (R33 0.0186 and 0.167); S4 4 of 4 located, guarding nothing, honest at $2.2\times10^{-5}$–$4.7\times10^{-4}$ |
| §5, the replay and the readers | **hold** | 13,177 of 13,177 Levin records and 864 of 864 row totals reproduce R34 bit for bit; 6 of 6 readers exit 0, R34 unchanged; R33 and R34 kept |
| §6, Gate X0 | **holds, on the user's reading of (3)** | the parent's code is 07d's; 100 of 100 K0 units (2,110 calls) at the parent equal 07d's census; the instrument changes nothing (`h-1e-8-0-33853`, where the fix acts, and `h-1e-8-1-14543`, the K0 unit with the most untouched calls, 18 of 23: no K0 unit with a Levin call is untouched in every call; the census agent's deviation 6); the code is deterministic (`h-1e-8-0-33853` twice; the Mac Studio orchestrator's `h-1e-8-0-34019` twice) |
| §9.3.3, the projection | **holds** | central 132,046 s, 148,666 s at the highest margin, within 48 h; measured 137,200 s (1.039) |
| §9.4, X10 | **holds** | 289,482 calls each given a list equal to the readers' by hex (126,976 empty, all analytic); 0 given none; 0 reversed spans. An independent draw of 24 calls (seed 804081204), each list re-read from Part A″'s captured integrands: all equal |
| §6 and §9.3.4, X1 | **holds** | 194,859 untouched calls equal 07d's in hex value, abserr, `converged`, `num_regions` and maximum depth; 5,242 untouched rows equal in both totals |
| §9.3.4, X8 | **holds** | 4,293 replay records over 4,278 census calls (1,323 acted, 2,970 untouched) equal the census in all five outputs, the counts by §1.4's mapping and the list's SHA-256; `R:r31` names a rehearsal call and is set aside |
| §6, X2 | **holds** | 0 returned Levin leaves hold a sign change; 3,122 calls with one, all at Clenshaw–Curtis leaves |
| §6, X3 | **holds** | 0 violations; 784 skipped phases, all `zero_rate` |
| §6 and §9.3.4, X4 | **holds, as §9.3.4 predicted** | 930 scorings on 508 calls, **0 converged and dishonest**. Part A″'s 493: 492 honest, `c-1e-8-3-13490-2` unconverged (0.0035), against 07d's 480 / 12 / 1. R2-28 0.000132 and 0.000133 (07d 1.10); `R:a:W2-0-12977-5` 0.00033 and 0.00215; refs7's seven at both rtols $9.9\times10^{-7}$–0.00072; (Rb)'s `h-1e-*-2-21710` #3 $6.4\times10^{-5}$ (07d 1.10). Largest converged ratio 0.888. The 40 newly knotted referenced analytic calls all honest, largest 0.562 |
| §6, X5 | **holds** | 0 Clenshaw–Curtis solves with a Levin half, 0 unforced partitions, 0 guarded regions; 16,340 forced partitions (07d 16,340) |
| §6, X6 | **holds** | 24 of 24 converged and honest against $S_{10}$, $1.6\times10^{-6}$–0.00137 (07d up to 0.964) |
| §6, X7 | **holds** | $r_g \le 1$ on all 2,484 pairs, the largest 0.110 (07d 0.433) |
| §9.3.4, X9 | **holds** | 1,520,517 returned trusted Levin leaves over at least one knot, every one re-solved, declaring $D + \|K-Q\|$ (by hex) with the value kind its knot count gives; $D$ equal by hex on all 1,597,384 re-solved returned leaves. 76,867 re-solved leaves returned floor-limited lie outside its population |
| §9.3.4, `converged` changes ("none predicted") | **fails, descriptively** | 7 group calls at `1e-8` newly unconverged at 1.00003–1.0047 of their request, their regions and depth as at 07d; 3 newly converged (three of 07d's ten newly unconverged). Not a stop (§6: descriptive). The prediction rested on Part A″'s 4,294 replays, which held none of the seven |

**R34.** `levin-phase-floor-08-r34-08-20261202T103054`, 10:30–11:26Z, fingerprint `1b332ffa…`. `QuadSourceIntegral`'s
stage took 53 m 4 s against R33's 25 m 41 s (2.07×), its summed regions 1.002×.

**The census.** `levin-phase-floor-08-census-20261202T184219`, checkpoint `8817b441…`, 18,560 of 18,560 units in
137,200 s (38.1 h, 1.73× 07d's), none over budget or in error. It is Part D's "before".
- **Where the fix acts:** group calls 28,140 / 28,019 of 37,325 (`1e-7` / `1e-8`); J calls 9,663 / 9,667 and Y calls
  9,566 / 9,568 of 53,708 each. At `1e-7`, knot checks by band (1–4, 5–19, 20–59, 60+): group 179,632, 367,507,
  140,386 and 86,595; J 9,956 and 3,160; Y 9,865 and 3,011; about 20 million knot-interval solves per rtol on group
  calls. The re-solved leaves declare a median 0.96 of an acted group call's abserr, and 0.005 of an analytic one's.
- **abserr against 07d:** untouched calls 1.0; analytic acted calls median 1.0, at most 1.41; group acted calls median
  1.006, from 0.235 to 22.5. 35,801 of 38,464 acted analytic calls keep their abserr bit-identical.
- **Convergence:** above. Rows' `total_converged`: 3 gained, 6 lost.
- **Values:** 55 group calls (18 at `1e-7`, 37 at `1e-8`), converged at both codes, moved past the sum of the two codes'
  abserrs (1.001–8.25×); refs8 below.

**refs8: references for the 55 calls.** `levin-phase-floor-08-refs8-20261204T103124`, by a refs8 agent with refs7's
method, Ray-free, 3 h 11 m against 2.68 h projected, 160 of 160 commands exit 0: 55 captures at the code, each equal to
08's census bit for bit; split FCC at r1 and r2 on all, QAWO at r1 and r2 where projected within 30 minutes; the
reference split FCC at r2. **55 of 55 decided** (spread at most $7.5\times10^{-5}$ of each move). **07d understates on all
55**, at 1.676 (`h-1e-8-0-33699` #4) to 22.38 (`h-1e-*-0-34030` #1) times its abserr, median 3.08; **08 is honest on all
55**, at most 0.00293. On every call 08's value sits on the reference and 07d's is off by the whole move. Five of the 55
are refs7's; the other 50 are 07d understatements on converged census calls not referenced before. The Mac Studio
orchestrator's own scorer agrees with the agent's on every call.

**The sine measurement: K and Q on the f[1] leaves** (`[08-addendum-k-unmeasured-on-sine-component-leaves]`).
`levin-phase-floor-08-sine-run-20261207T092949`, by the sine agent, Ray-free, 1 h 46 m beside another project's job (3.8 h
projected on an idle machine), 42 of 42 commands exit 0. Seed `203309421`, written before the draw; 480 leaves drawn from
22,487 (8,586 more at $V/\pi \ge 10^3$ counted only), every capture and every re-formed $K$, $Q$ and $m$ equal to the
census by hex; all 480 settled, 207 scored (settled and decided against the leaf's declaration $e'_{08}$, its
`budget_err`). The Mac Studio orchestrator's own re-score equals every cell.
- **Honesty:** against $e'_{08}$, 207 bounded, 0 understate, 273 undecided (the 60–$10^3$ strata, where the reference's
  error is about $10^{11}$ of the declaration); the largest decided ratio 0.224.
- **Against $D + |K-Q|$ alone,** 12 leaves understate, 1.11–9.16; on each $e'_{08}$ is 5.7–129 times $D + |K-Q|$. 08's
  declaration is honest there through `budget_err`'s other terms. Not attributed.
- **$K$ against $Q$:** at 1–4 knots (where $Q$ is returned) $K$ closer 25, $Q$ closer 46; **at 5–19 knots (where $K$ is
  returned) $K$ closer 39, $Q$ closer 55**. On Part A's group and f[0] (J-call) leaves at 5–19 knots $K$ was closer more
  often (55 to 36 pooled; 11 to 4 on the J calls). So on the Y calls the threshold of five knots returns the less
  accurate value more often than not; honestly declared.

**The laptop's copy-back and re-checks (§C.4,** `08/laptop_rechecks/`**):** 1,764 files copied by an inventory made on the
Mac Studio, each equal to its SHA-256 after the copy and after placing; X4 on R2-28 and (Rb) `h-1e-7-2-21710` #3, X6 on
`b-1e-7-0-35070` #4 and `b-1e-7-3-38538` #3, and one untouched and the most-moved R34 row, each equal to the agents'.

**The issues, on the user's word** (*"Yes, go ahead with the issue rulings as recommended"*):
- **Closed:** `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]` (the header's three conditions hold: every carrier
  honest, §6's predictions hold, X9 re-declares every trusted Levin leaf over a knot; refs8 its closing evidence);
  `[07d-trusted-q-beats-cc93-on-knotted-group-leaves]` (the value a region returns chosen on §2.4's measurement);
  `[08-addendum-k-unmeasured-on-sine-component-leaves]` (measured).
- **Opened:** `[08-k-loses-to-q-on-three-bessel-cos-component-leaves]` (the f[1] finding, with the 12 leaves);
  `[08-analytic-knot-redeclaration-leaves-abserr-unchanged]` (the rehearsal agent's item 1 and the census agent's item 3);
  `[08-knot-redeclared-leaves-outside-x9]` (the census agent's item 4 and the review's observation 4);
  `[08-quadsource-knots-read-through-private-attributes]` (Part B's observation 2).
- **Narrowed:** `[07d-knot-readers-miss-the-three-bessel-sine-component]` (`QuadSourceIntegral` and Part A″'s reader read
  f[1]; the `tools/` readers do not), with the naming note.
- **Recorded, not opened:** the seven newly unconverged calls (Part D's §10.3 classifies every unconverged call); the
  cost (the rehearsal agent's item 2, the census agent's item 6); the 48 group records and 21 rows declaring less (the
  rehearsal agent's item 3, under the closed R2-28 issue's Part A″ narrowing); the census agent's item 5 (harness
  diagnostics only); refs8's cost-model miss; Part B's observations 1 (ruled: the negation kept) and 3–6.

## State handed on (Part C)

- The records commit, which this section is part of. No code changed in Part C.
- On the Mac Studio: R34's store and 08's census run directory, kept; the worktree `SecondaryGWKit-lpf08-2fe8c43`, clean
  at `2fe8c438`; the registry 136 runs, all finished; the lock free; no Ray process.
- Part D's "before" is 08's census. A3 v2's scratch copy stays for Part D's depth-cap experiment.

## Part C §5: rehearsal R34 on the Mac Studio

**Subject:** levin-phase-floor prompt 08, Part C, §5 — rehearsal R34 at the code commit `51ed6f69` (variant VKDH5),
against the parent rehearsal R33. Mac Studio (mps026298), worktree `SecondaryGWKit-lpf08-2fe8c43` detached at the
dispatch SHA `2fe8c438`. Records committed by the orchestrator; this agent committed nothing.

**Result:** every check of §5 holds.
- S0′ holds, R34 gives `1b332ffa…`, and nothing outside `QuadSourceIntegral` moves beyond the four volatile kinds.
- §9.3.4's prediction holds: a row moves only if one of its calls has `num_knot_checks` above 0.
- S3, S1, S2 and S4 hold. The readers exit 0 and leave the store unchanged.
- The replay reproduces all 13,177 Levin records and all 864 rows of R34 bit for bit.
- The lock is released.

Dispatch: `var/levin-phase-floor-08/review/dispatch_rehearsal_agent.md` (the orchestrator's). Every command is in
[`out/commands.log`](out/commands.log). The turns were:
1. the gate and R34's launch;
2. planned stop 1, after R34's comparison with R33;
3. after the user's "Yes, please continue": S3, the replay's launch, then S1, S2, S4, the knot scoring, the readers
   and the release.

### What shipped

Nothing in the repository. Everything is under `var/levin-phase-floor-08/rehearsal/`, as listed below. The store and the
run directories are listed in [`KEPT_ON_MAC_STUDIO.txt`](KEPT_ON_MAC_STUDIO.txt).

- **R34**, run `levin-phase-floor-08-r34-08-20261202T103054`.
  - Launched 10:30:53Z with R33's command line, with only the five names changed
    ([`out/launch_r34_argv.diff`](out/launch_r34_argv.diff)): driver pid 81525, `sh` pid 81521.
  - Finished `done`, exit 0, at 11:26:13Z: 55.3 min, against R33's 27.9.
  - `QuadSourceIntegral`'s stage took 53 m 4.0 s, against R33's 25 m 41.4 s. Every other stage was within 3 s
    ([`out/stage_timings_r33_r34.diff`](out/stage_timings_r33_r34.diff)).
  - Fingerprint `1b332ffa…`. Store primary `2ea1c439…`.
- **The replay**, run `levin-phase-floor-08-r34-replay-20261202T135335`: 8 of 8 commands exit 0, 3692.6 s for the
  replay stage. It is 07d's harness, changed where marked "prompt 08 r34" ([`out/harness_edits_08.diff`](out/harness_edits_08.diff)).
  - Each call records `knot_08`: the four counts of §1.4, the length of its knot list and whether its span is reversed.
  - The check writes, for every row, the counts summed over every call of its unit (`rows_knot_08` in
    `out/replay_calls.checks.json`).
- **Scripts** ([`scripts/`](scripts/)), each with its diff against 07d's copy in `out/`.
  - Generated from 07d's by `scripts/gen/*.py`, with asserted replacements: `s0prime.py`, `normalise_jobname_labels.py`,
    `tabulate_qsi_r33_r34.py`, `qsi_summary_r33_r34.py`, `s3_score.py`, `capture/replay08_r34.py`, `launch_r34.py`,
    `s1_score_r34.py`, `s2_score_r34.py` and `block_score_r34.py`.
  - Copied unchanged: `classify_non_qsi.py`, `run_06j.py`, `block_reference_r30.py` and `run_readers_worktree.sh`.
  - New: `knot_counts_r34.py`, `pilot_look_blocks1.py` and `replay_row_totals_look.py`.

### Predictions and verdicts

| Rule (prompt 08 §5, §8, §9.3.4, §9.4; 07d §5 items 1–6 with R33 for R32 and R34 for R33) | Measured | Verdict |
|---|---|---|
| **S0′.** `git diff --stat 2e6fee05 d4056584 -- . ':!docs' ':!prompts'` lists nothing the build imports | `CLAUDE.md` only ([`out/s0prime.json`](out/s0prime.json)) | **holds** |
| R34's fingerprint is `1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7` | It is, in `status.json` and in my own re-run without `--write`. Its 21 classes equal R33's | **holds** |
| **Outside `QuadSourceIntegral`:** every value table identical, every other difference of the four volatile kinds, no row in one store only (§9.3.4: "nothing moves", no provider changes) | 360,462 value-table rows identical; 0 unclassified. The differences are timing, label (job-name prefix normalised in a copy), `rho_reuse` (24 GkWKBIntegration rows) and `parents_digest` (291) ([`out/classify_non_qsi_r33_r34_labels_normalised.txt`](out/classify_non_qsi_r33_r34_labels_normalised.txt)) | **holds** |
| **Inside it,** every moved row tabulated, with the `total_converged` changes in each direction | 328 rows unmoved and 536 moved: `total` in 528, `total_abserr` in 528, `analytic_rad` in 203 (8 rows in that only). Regions 121,084 → 121,453; maximum depth changed in 1 row (6 → 7); no row at depth 20 in either. **`total_converged`: 0 up, 0 down**, and no record's `converged` changed ([`out/qsi_tabulation_r33_r34.txt`](out/qsi_tabulation_r33_r34.txt), [`out/qsi_summary_r33_r34.txt`](out/qsi_summary_r33_r34.txt)) | tabulated |
| **§9.3.4:** a row may move only if one of its calls has `num_knot_checks` above 0; every other row equals R33's | Moved with a call with a check: 536. Moved with none: **0**. Unmoved with a call with a check: 25. Unmoved with none: 303 ([`out/knot_counts.txt`](out/knot_counts.txt)). The same holds at record level: 0 records differ whose call had no check | **holds** |
| **S3.** \|t34 − t33\| ≤ e33 + e34 on every row with finite abserr in both, evaluated exactly | 864 scored, 0 violations; largest 0.0447, at (1e6, 1e5, 1e6; z 47846.43) ([`out/s3_scores.txt`](out/s3_scores.txt)) | **holds** |
| §5: every row whose new declaration is smaller and fails S3, reported with its calls' refusals and counts | 21 rows have e34 < e33; **none fails** (largest 0.0105). The counts of all 21 are in `out/knot_counts.txt` | none to report |
| §9.3.4: a row past its bound, reported with its calls' `num_knot_checks` | None past its bound | none to report |
| §9.4: a call given knots over a reversed span is listed | 0 of 13,177 calls. All 13,177 were given knots; 5,360 analytic calls got an empty list | none |
| **S1.** V1's twelve locate z ≈ 10211 and are honest against 06g's references | 12 of 12 locate (within 8.52e-6 of z = 10211.3179; spacing ≥ 31.0); 12 of 12 honest, largest 0.0477 (w10); 0 of 12 equal to R33's ([`out/s1_scores.txt`](out/s1_scores.txt)) | **holds** |
| **S2.** P1's two rows locate within one spacing and are honest against `p1_references` | \|x − x_s\| 7.09e-9 and 5.56e-9 against 4.12e-3; ratios 5.66e-5 and 1.57e-4 (R33: 0.0186 and 0.167) ([`out/s2_scores.txt`](out/s2_scores.txt)) | **holds** |
| **S4.** R29's four guarded 2pt5 J4/Y4 blocks each locate their root, guard no leaf, and are honest against R29's block references | 4 of 4 locate the reference root bit for bit; 0 guarded; ratios 1.31e-4, 4.12e-4, 2.21e-5 and 4.69e-4. Each block equals R33's; the integrand is bit-identical to R29's capture. Each block was given 7 knots and none was checked ([`out/block_scores.txt`](out/block_scores.txt)) | **holds** |
| **The readers** on R34 exit 0, with the store byte-identical before and after | 6 of 6 exit 0; R34 identical in hashes, sizes and mtimes, with no journal ([`out/readers_check.txt`](out/readers_check.txt)) | **holds** |
| **The lock** is released and `ray-processes` lists nothing | Released 15:04:10Z; free; nothing listed ([`state/lock.log`](state/lock.log)) | **holds** |
| R33 and R34 kept; R29–R33 and A3 v2 unchanged | All equal to their before-hashes; R33 equal to 07d's KEPT ([`out/final_check.txt`](out/final_check.txt)) | **holds** |

**The replay** ([`out/cmd/r34-replay/`](out/cmd/r34-replay/)):
- 13,177 of 13,177 Levin records reproduce R34 bit for bit, and so do 864 of 864 rows' `total`, `total_abserr` and
  `analytic_rad` ([`out/replay_row_totals_look.txt`](out/replay_row_totals_look.txt)). Ray was never initialised.
- **Knot counts, group calls:** 3,105 calls; 2,081 with a check, all returning K on some leaf. 60,882 checks, 47,567
  values (leaves returning K) and 1,329,496 interval solves.
- **Knot counts, analytic calls:** 10,072 calls; 1,713 with a check, 763 returning K. 2,005 checks, 832 values and
  11,542 solves.
- **The four group records past the sum of their abserrs** (S3's descriptive (b), 1.019–1.145, each in a row that holds
  S3) were captured and checked against R34 ([`out/refcap.json`](out/refcap.json)). Each call had knot checks:

  | record | knot checks / values / solves | knots given | R34's declaration smaller? |
  |---|---|---|---|
  | (3.16e5, 1e5, 3.16e5; z 755.69) groups[3] G−q−r | 41 / 35 / 1,178 | 1,269 | no |
  | (1e6, 3.16e5, 1e6; z 755.69) groups[3] G−q−r | 48 / 39 / 1,548 | 1,369 | yes |
  | (1e6, 3.16e5, 1e6; z 1313.84) groups[1] G+q−r | 37 / 35 / 1,054 | 1,321 | no |
  | (1e6, 3.16e5, 1e6; z 760071.6) groups[1] G+q−r | 19 / 18 / 833 | 769 | yes |

### Deviations from the prompt

1. **`s0prime.py`'s tree checks were rewritten for 08's commits**, marked "prompt 08" ([`out/s0prime.diff`](out/s0prime.diff)).
   - 07d's version required the code commit to touch only `levin_quadrature.py` and its tests, the dispatch to equal the
     code commit, and nothing to change between R32's tree and the dispatch under ComputeTargets.
   - 08's code commit also touches `QuadSourceIntegral.py` and its tests, and `2fe8c438` changes `CLAUDE.md`, so those
     checks would fail on a tree the dispatch describes correctly. They now state the dispatch's facts.
   - S0′'s own logic is unchanged. **STRUCTURALLY REQUIRED.**
2. **The protected listing leaves out `var/levin-phase-floor-08/review/`**, the orchestrator's directory, which may change
   during the rehearsal. This agent never wrote there. **IMPLEMENTATION CHOICE.**
3. **`02-stores-before`'s first comparison was loosely posed.** 07d's `stores_sha256_final.txt` holds R29–R32 only, so
   R33's five lines showed as extra. It was made exact in `02b`, and no check was skipped. **UNINTENDED DRIFT**
   (corrected).
4. **The classifier's exit line goes to each run's `.stderr`**, where 07d's normalised run had it in the `.txt`. No output
   changes. **IMPLEMENTATION CHOICE.**
5. **The blocks1 pilot's look is a script file** (`scripts/pilot_look_blocks1.py`), where 07d used an inline command. It
   is read-only and makes the same checks plus the knot counts. **IMPLEMENTATION CHOICE.**
6. **The replay records more than 07d's**, marked "prompt 08 r34": `knot_08` per call, the per-row sums over every call
   of a unit, and the lists of calls given no knots and of calls with a reversed span. The store does not keep the knot
   counts, so §9.3.4's row prediction cannot be scored without them. **STRUCTURALLY REQUIRED.**
7. **`block_score_r34.py` compares the S4 calls' keyword arguments with R29's capture without `knots`**, marked "prompt 08
   r34".
   - `51ed6f69`'s `QuadSourceIntegral` passes knots (7 on each S4 block). R29's code had no such argument.
   - 07d's comparison would have read every block as differing in its keyword arguments, and failed S4 for that alone.
   - `x_span`, the other keyword arguments and the integrand at 1001 samples are still compared bit for bit, and the
     knot list's length is recorded. **STRUCTURALLY REQUIRED.**
8. **`knot_counts_r34.py` and `replay_row_totals_look.py` are new scripts**, where 07d had `cc_counts_r33.py` and an inline
   command. They score the knot prediction in every direction and check the row totals. **IMPLEMENTATION CHOICE.**

No deviation changes a verdict.

### Verification performed

- **Gate:** S0′; tree hashes; registry 129 finished; lock free, no Ray process. R29–R33, R33's run directory and A3 v2
  equal to 07d's records ([`out/00-gate.txt`](out/00-gate.txt), [`out/02-stores-before.txt`](out/02-stores-before.txt),
  [`out/02b-stores-before-recheck.txt`](out/02b-stores-before-recheck.txt)).
- **Launch:** checked once after it started ([`out/r34_launch_check.txt`](out/r34_launch_check.txt)). End checked
  ([`out/r34_end_check.txt`](out/r34_end_check.txt)). Fingerprint re-derived read-only
  ([`out/r34_fingerprint_own.txt`](out/r34_fingerprint_own.txt)).
- **Comparison:** `tools.store_value_diff --json` (exit 1, differences: 73bf2e08); the classifier on the raw and the
  normalised JSON; the QuadSourceIntegral tabulation and its summary.
- **Copied and generated scripts:** every tag shift was audited (each shifted token a store tag:
  [`out/tabulate_qsi_r33_r34_shift_audit.txt`](out/tabulate_qsi_r33_r34_shift_audit.txt) and the `make_*.txt` outputs),
  and each script parses.
- **Pilot:** two block rows replayed, both equal to R34 ([`out/blocks1_pilot_look.txt`](out/blocks1_pilot_look.txt)).
- **Stores read-only:** R33 and R34 hashed before and after the comparisons (byte-identical) and around the readers.
- **Nothing outside the brief's paths written:** the protected listing (198,733 lines) is identical before, at stop 1
  and at the end. The worktree stayed clean throughout (`status --short --ignored` empty, nothing newer than the launch
  marker), and the main checkout stayed clean at `28ebaf07`.
- **No residue:** no `__pycache__` in the records. No Ray or harness process is left, and `~/.raypoolkit` is empty.

### Observations not acted on

1. **QuadSourceIntegral's stage took 2.07× R33's**: 53 m 4 s against 25 m 41 s, with regions up only 0.3%. The replay
   took 1.82× 07d's (3692.6 s against 2033.4 s). The extra work counted is the 1,341,038 knot-interval solves (`route_07a`
   records them as "called from `_check_leaf`"). This is a cost fact only (README §5 rule 4); §6's X0 projection is the
   census's own check.
2. **Some analytic calls re-solve leaves on their knots and yet leave their stored abserr bit-identical to R33's.**
   - 1,466 analytic calls had a knot check; 719 of them return K on some leaf.
   - 25 rows did not move although an analytic call in each had a check (each of those calls with `num_knot_values` 0).
   - §9.3.4 allows rows with checks to stay unmoved, so this is not a failure. The mechanism is not verified here: either
     |K − Q| falls below the resolution of the call's abserr, or the stored block abserr is not the call's own.
   - Proposed as an issue in [`issues.md`](issues.md).
3. **48 group records declare a smaller abserr in R34**, down to 0.451 of R33's, although the fix only adds |K − Q| to a
   trusted leaf's declaration. Two of the four records past e33 + e34 are among them.
   - This is §9.3.6's fold into `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`: wider declarations move where
     the driver refines.
   - 21 rows declare less, and none fails S3.
4. **S1 and S2 moved towards their references.**
   - S1: every V1 call changed (0 of 12 equal R33). 11 of 12 ratios fell. w02 rose, 2.2e-5 → 2.7e-4, and w10 is nearly
     unchanged (0.0478 → 0.0477).
   - S2: 0.0186 → 5.7e-5 and 0.167 → 1.6e-4.
   - Each call has 31–67 knot checks.
5. **07d's six `UserWarning`s from `extract_GkWKB_data`'s `plot_Gk` did not recur.** The six shard-count warnings and two
   Matplotlib deprecation warnings did ([`out/readers_warnings.txt`](out/readers_warnings.txt)). The GkWKB value tables
   are bit-identical to R33's.

### State handed on

- **R34** `var/datastores/levin-phase-floor-08-r34*` (5 files, primary `2ea1c439…`, fingerprint `1b332ffa…`) is kept, with
  its run directory, the replay's run directory and the launch log.
- **R33** is unchanged and kept.
- **The lock** is released and free; no Ray process is left.
- **No run** is `running`: 131 runs, all finished.
- The worktree `SecondaryGWKit-lpf08-2fe8c43` is clean at `2fe8c438`, and the main checkout is clean at `28ebaf07`.
- Nothing is committed. The records' copy-back is the orchestrator's; the pickles, files over 2 MB, `state/capture/`,
  `state/inputs/` and `extract/` stay here, as listed in `KEPT_ON_MAC_STUDIO.txt`.
- §6's census is not started by this agent.

## Part C §6: the census at 08's code (Mac Studio), the census agent — log to planned stop 2

**Subject:** prompt 08 §6, with §9.3.3, §9.3.4, §9.4 and §8's Part C stops. Mac Studio (`mps026298`), 2026-12-02, by
Part C's census agent. Ray-free, no lock, no store built. Commit: none here.
- **The tree h:** the worktree `SecondaryGWKit-lpf08-2fe8c43`, detached at the dispatch SHA `2fe8c438`; code `51ed6f69`'s
  (`levin_quadrature.py` `b472367d…`, `QuadSourceIntegral.py` `9bf305e2…`). Clean with `--ignored`, no `__pycache__`.
- **The parent:** no worktree. Both of the parent's changed modules are installed in h by `variant_loader.py`:
  `state/variants/levin_quadrature_parent.py` (`90e2cd3a…`) and `state/variants/QuadSourceIntegral_parent.py`
  (`33cb161e…`), each `git show d4056584:…`, byte-identical to 2e6fee05's and 80804e75's (`out/cmd/03`).
- **The "before":** 07d's census `levin-phase-floor-07d-census-20261125T131837`, checkpoint `529ed915…`, read only.

### Done (to stop 2)

| Check | Result | Record |
|---|---|---|
| Harness is 07d's | docs copy, 07d's Mac Studio copy, this copy before changes: 273 files each, list hash `54a3f89f…` | `out/cmd/00` |
| **X0 (1), S0′** | `git diff --stat 2e6fee05 d4056584 -- . ':!docs' ':!prompts'` lists `CLAUDE.md` alone; AST check holds | `out/cmd/01`, `09`; `out/x0/x0a_ast.txt` |
| X0 (1), files loaded | parent workers (15) loaded 101 files of h, none changed parent→h or 80804e75→h; neither of h's two changed modules loaded; both variants the parent's | `out/cmd/24`; `out/x0/x0a_imports.txt` |
| Registry | 131 runs all finished before; 132 at stop 2 | `out/cmd/02`, `21`, `31` |
| Scratch copy | EQUAL to certification, `shasum -c` 5 OK; EQUAL at stop 2 | `out/cmd/04b`–`06`, `29`–`29c` |
| Protected inputs | 07d census 149/149 (ckpt `529ed915…`), 07d K0 5/5, 07d records 99/99, VKDH5 replays 4,294/4,294; 08 measurement, measurement-add, rehearsal hashed; ALL HOLD before and at stop 2, every line equal | `out/cmd/07`, `30`, `30c` |
| X0 (3) rule | `state/x0c3_rule.md` `c458c0c1…`, written 15:21:48Z before the k0 launch | — |
| Smoke (not scored) | `h-1e-8-0-33853` at h, parent, h off: parent whole equal to 07d's; X10 equal on 21/21; #4 = §9.3.5's row; on/off IDENTICAL | `out/cmd/13b`–`19`, `state/smoke/` |
| **k0 run** | `levin-phase-floor-08-k0-20261202T152705`, `done`, 11/11 exit 0, stderr empty, 15:27:05Z–15:59:13Z (parent pass 684 s, h pass 1,031 s) | `out/cmd/22b`, `23`, `out/cmd/k0/`, `out/k0_final_status.json` |
| **X0 (2)** | 100/100 K0 units at the parent equal to 07d's census whole (08's new keys set aside, 0 in 07d's records): 2,110 calls (566 group), 44,573 returned regions; 15 workers' evidence holds | `out/k0/compare_x0b.json` |
| **X0 (3)** | rule reading 2.2 (no K0 unit with a Levin call is untouched in every call: 0 of 97). `h-1e-8-0-33853` (6 acted / 15 untouched of 21) and `h-1e-8-1-14543` (5 acted / 18 untouched of 23, 15 of them given a non-empty list) IDENTICAL on/off; every instrument on every call ON, none OFF | `out/x0c3/compare_instr.json` |
| **X0 (4)** | `h-1e-8-0-33853` twice: IDENTICAL | `out/x0c4/compare_det.json` |
| **X0 (5)** | central 132,046 s (36.7 h), highest margin 148,666 s (41.3 h) < 172,800 s; conditions factor 0.996; 07d's shortfall 0.977 not applied | `out/census_projection.json`, `out/cmd/26` |
| Predictions | `state/predictions.md` `aea91290…`, 0444, 16:02:55Z, after the last X0 output and before any census | `out/cmd/27`, `28` |

**K0 at h, descriptive** (`out/k0/k0_descriptive.json`, `out/cmd/25`):
- X10: 2,110 calls, all given a list, all equal to the readers' by hex; 0 reader errors; 0 reversed; 880 empty lists.
- Acted: group 223/293 (1e-7), 208/273 (1e-8); analytic 165/792, 157/752. Checks 14,270; values 10,643; solves 355,304.
- Untouched 1,357 calls, all equal to 07d's whole; 183 of 753 acted calls equal in the five outputs.
- Instrument consistency: counts equal to the result's on every call; 0 unrecorded; 14,208 returned re-solved leaves, every
  one declares D + |K − Q| by hex; 0 trusted Levin leaves over knots unresolved; 543 returned re-solved leaves are
  floor-limited (`trusted` None, kind "own").
- `converged`: 1 newly unconverged (`h-1e-8-0-34019` group #1, abserr 1.00003 of its request, 34 checks); 0 newly converged.

### Deviations (to stop 2)

1. Harness changes (`out/scripts_diff_at_stop2.txt`, `bb7b0569…`), each marked "prompt 08": `prov.py`, `worker.py`,
   `run_k0.py`, `variant_loader.py`, `run_census.py`. STRUCTURALLY REQUIRED.
2. The parent's two modules run as variants in h; QuadSourceIntegral through a meta-path finder for its one name.
   STRUCTURALLY REQUIRED (the finder: IMPLEMENTATION CHOICE).
3. New scripts: `ast_check_08.py`, `x0a_imports_08.py`, `hash_runs_08.py`, `index_07d_08.py`, `compare_08.py`,
   `select_x0_units_08.py`, `launch_08.py`, `k0_descriptive_08.py`, `census_projection_08.py`, `write_predictions_08.py`,
   `launch_census_08.py`; `knots_add.py` copied byte for byte. IMPLEMENTATION CHOICE.
4. X9's instrument reads `_check_leaf`'s frame locals before each knot interval solve and re-forms K, |K − Q| and D;
   checked bitwise against each returned leaf. IMPLEMENTATION CHOICE.
5. X10 and X9's records are finished after the timed section (`knots_08_s`); the projection counts it. X10 uses
   `call_knots_add` for every call. IMPLEMENTATION CHOICE.
6. X0 (3)'s quiet unit by reading 2.2 of the rule (no K0 unit with a Levin call is untouched in every call).
   STRUCTURALLY REQUIRED. The acts unit `g-1e-8-0-33853` fixed by name. IMPLEMENTATION CHOICE.
7. Smoke runs and stop-2 checks ran in the session through `rec.sh`. The orchestrator's review directory is not hashed.
   IMPLEMENTATION CHOICE.
8. Failed attempts, each re-run: `04`/`05` (zsh did not split `$P`); `14` (07d's SHA check left in `run_k0.py`); `13`
   (numpy int64 in the JSON summary; `state/smoke/h_failed1` kept); `22` (a comment swallowed `purpose=`; nothing
   registered; `state/plan_k0_failed_launch1.json`); `30b` (process substitution under `sh`). UNINTENDED DRIFT.
9. The registry's `git_head` for the k0 run is the main checkout's (`28ebaf07`); the workers' hellos prove h at
   `2fe8c438`. STRUCTURALLY REQUIRED.
10. `predictions.md` adds 07d's §6 and §9.4.5 blocks as reference (X2–X3, X5–X7 are "as 07d's"), and part 7's readings.
    IMPLEMENTATION CHOICE.
11. `launch_census_08.py` and `run_census.py`'s changes are written and not run. `KEPT_ON_MAC_STUDIO.txt` is written at
    the end. IMPLEMENTATION CHOICE.

### State handed on (stop 2)

Nothing running; no lock; no Ray. The census is not launched. Launch command, on the word:
`scripts/launch_census_08.py 132046 148666`.

### The launch (after stop 2)

- **The user's word at stop 2**, relayed by the coordinator: *"Yes, please accept these readings and launch the census"*.
  X0 (3) is read by the rule's reading 2.2 (quiet unit `h-1e-8-1-14543`, compared by calls), as the user's ruling;
  deviation 6 stands as STRUCTURALLY REQUIRED.
- **The §9.3.6 sine-component measurement** is not this agent's: the coordinator arranges it after stop 3, on the user's
  word.
- **Correction to the stop-2 report** (noted by the coordinator): of the quiet unit's 18 untouched calls, **10** were given
  a non-empty knot list (calls 0, 1, 2, 15, 16, 18–22), as `state/x0c3_units.json` records; the "15" in the report was
  `select_x0_units_08.py`'s printed count of all the unit's calls given a non-empty list, acted calls included. The choice
  is unchanged (the rule's first key is the count of untouched calls). The table row above should read "10 of them".
- **A usage-limit interruption** (coordinator's resume at 18:41Z): the last recorded command was `out/cmd/33` (the
  registry, 132 runs all finished) at 16:14:09Z. Checked at 18:42Z: no `levin-phase-floor-08-census-*` run directory, no
  `state/scripts_sha256_at_census_launch.txt` (written first by the launcher), no worker process, the worktree clean. So
  nothing half-done: the launcher had not been run.
- `out/cmd/33b`–`33e`: the registry holds 132 runs, all finished. Then, before the launch:
  - h is at `2fe8c438`, clean with `--ignored`;
  - the two modules (`b472367d…`, `9bf305e2…`), `predictions.md` (`aea91290…`), `rows.json`, `x0c3_rule.md` and
    `knots_add.py` all have their stop-2 SHA-256;
  - the scripts are unchanged since stop 2 (diff `bb7b0569…`);
  - the scratch copy is EQUAL to its certification.
- `out/cmd/34`: `scripts/launch_census_08.py 132046 148666` at 2026-12-02T18:42:19Z.
  - The run is `levin-phase-floor-08-census-20261202T184219`.
  - `sh` pid 30683; driver pid 30688.
  - `run_census.py` `cb3920d7…`; 18,560 units expected.
  - The scripts' SHA-256 at the launch are in `state/scripts_sha256_at_census_launch.txt`.
- `out/cmd/35`: one check, 5 s after the launch.
  - `running`; heartbeat 18:42:19Z, stage "started worker 1e-7-k2_302 (1160 units)".
  - Six workers up; `stderr.log` empty; the worktree's `status --short --ignored` 0 lines.

### The census's end, and the stop checks (on the coordinator's resume)

**The run.** `levin-phase-floor-08-census-20261202T184219` is `done`, exit 0 (`out/cmd/40`).
- 18,560 of 18,560 units, 0 in error, 0 over budget. `stderr.log` is empty.
- Checkpoint: 3,775,913,334 bytes, 18,560 lines, SHA-256 `8817b441…`. 150 files in the run directory
  (`out/census_run_files.sha256`, `out/cmd/45b`), unchanged at the end (`out/cmd/65`).
- Wall 137,200 s (38.1 h), from `created` (2026-12-02T18:42:19Z) to the last heartbeat (2026-12-04T08:48:59Z).
  - 1.039 of the central projection; 0.923 of the highest margin; 1.727× 07d's census.
- The user's word at stop 3, relayed: *"Yes, please go ahead with your proposed six steps"*.

**In the order the dispatch set:**
1. **X10** (`out/stop3/x10.json`, `out/cmd/46`): **holds**.
   - All 289,482 calls were given a list, and every list equals the readers' by hex.
   - 0 reader errors, 0 reversed spans, 0 calls without a record; 126,976 lists were empty (analytic only).
2. **X1** (`out/stop3/compare_census_calls.json`, `.calls.jsonl`; `out/cmd/47`): **holds**.
   - 194,859 untouched calls, all equal to 07d's in the five outputs and whole.
   - 5,242 untouched rows (812 of them with Levin calls), all equal in both totals.
   - Four untouched rows differ whole only in the harness's own diagnostics (`route_07a_post_unit.n_solves`;
     `analytic_06h.parent_counterfactual.value`): `h-1e-*-2-21699` and `h-1e-*-3-877`.
3. **X8** (`out/stop3/x8.json`, `out/cmd/48b`): **holds**.
   - 4,294 files equal to their list.
   - 4,293 scored (4,278 distinct census calls), all equal in the five outputs, the three mapped counts, `knots_supplied`
     and the list's SHA-256 (against `knots_lists_add.json` and the record's own).
   - `R:r31` is not a census call and was not scored. 1,323 of the scored records are acted.

### X1–X10 scored (on the user's word)

`state/predictions.md` is unchanged (`aea91290…`, `out/cmd/66`). The summary is `out/scores/summary.json` (`out/cmd/55b`).

| Prediction | Verdict | Numbers |
|---|---|---|
| **X1** | holds | 194,859 untouched calls (67.3%): 97,372 at 1e-7 (88,187 analytic, 9,185 group) and 97,487 at 1e-8 (88,181, 9,306), all equal in the five. 5,242 untouched rows (2,617 + 2,625), all totals equal. 0 calls lack counts |
| **X2** | holds | 0 Levin leaves listed; window leaves 1,682 (analytic, 1e-7) and 526 (group, each rtol), as at 07d |
| **X3** | holds | 30,205 calls scored, 0 violations; 784 set aside (`zero_rate`, no sign change), as at 07d |
| **X4** | holds | 07b's U4: V4 33/33 honest; Part A 143 honest and 6 not scored (as at 07d); 07a's rows 8/8. R2-28 is honest here (07d 1.10). 07c Part A: R4 59 honest + 1 unconverged (`c-1e-8-3-13490-2`, 0.0035), R5 60/60, R2-28 2/2. Part A″'s set: 492 scored (`R:r31` not a census call), 491 honest + 1 unconverged (07d's census on the same calls: 479 / 12 dishonest / 1). Largest honest ratio 0.888. Carriers: R2-28 0.000132 and 0.000133; `R:a:W2-0-12977-5` 0.00033 and 0.00215; refs7's seven at both rtols 9.9e-7 to 0.00072; (Rb) `h-1e-*-2-21710` #3 6.36e-5 — each as §9.3.4 predicted |
| **X5** | holds | 0 node-partition sums on gated solves, 0 CC regions with a Levin half, 0 guarded regions; 16,340 forced solves took the node-partition sum (07d 16,340) |
| **X6** | holds | 24/24 honest and converged; ratios 1.64e-6 to 0.00137 (07d 1.81e-5 to 0.964) |
| **X7** | holds | 2,484/2,484 pairs r_g ≤ 1, 0 unpaired; largest 0.110 (07d 0.433); `3-14501` 0.00051, `3-35006` 0.00054; 3 pairs with an unconverged member |
| **X8** | holds | as above |
| **X9** | holds | Population 1,520,517 returned trusted Levin leaves over ≥ 1 knot; every one passes. By kind and band: group 1–4 341,235 (quarters), 5–19 724,287, 20–59 268,317, 60+ 141,079 (knots); analytic J 1–4 16,904 / 5–19 6,208; analytic Y 1–4 16,579 / 5–19 5,908. V/π: all ≥ 10 (group 10–20 489,548, 20–60 303,653, 60–200 224,871, 200+ 456,846). 0 calls without a list, 0 reversed spans. Outside the population: 76,867 re-solved leaves returned floor-limited (`trusted` None, kind `own`; group 70,472, J 3,126, Y 3,269) |
| **X10** | holds | as above |

#### Descriptive (not scored)
- **Acted calls** (`num_knot_checks` > 0):
  - group 28,140 / 37,325 (1e-7) and 28,019 / 37,325 (1e-8);
  - analytic J 9,663 / 53,708 and 9,667; analytic Y 9,566 / 53,708 and 9,568.
- **Checks / values / solves:**
  - group 774,120 / 594,488 / 19,944,893 (1e-7) and 775,624 / 595,216 / 20,003,139 (1e-8);
  - J 13,116 / 3,160 / 60,614 and 13,122 / 3,160 / 60,628;
  - Y 12,876 / 3,011 / 58,975 and 12,880 / 3,011 / 58,985.
- **Share of a call's abserr declared by its re-solved leaves:** group median 0.958 / 0.915 (1e-7 / 1e-8);
  analytic median 0.004–0.005. 3 group calls have a re-solved leaf without a declared resolution, so their share is
  NaN; they are counted apart.
- **`converged` against 07d's:**
  - 7 newly unconverged, all 1e-8 group calls, abserr/request 1.00003–1.0047 (listed in `out/stop3/newly_unconverged.md`).
  - 3 newly converged (`h-1e-8-1-10926` #6, `h-1e-8-0-12720` #4, `h-1e-8-3-38017` #4).
  - Unconverged under both: 1 + 12.
- **Values moved past the sum** of the two codes' abserrs: 55 group calls (18 at 1e-7, 37 at 1e-8), all converged
  under both, move/sum 1.001–8.25. Listed with identity in `out/scores/values_past_the_sum.md`.
- **Analytic acted calls with abserr bit-identical to 07d's:** 35,801 (J 17,983, Y 17,818); 25,174 of them have an
  equal value too.
  - 49,179 re-solved leaves; per call, the largest |K−Q|/D has median 1.14, p90 39, max 1.4e5.
  - 513 calls have |K−Q| = 0 on every leaf. Not attributed.
- **abserr against 07d's:** untouched 1.0; analytic acted median 1.0, max 1.41; group acted median 1.006–1.007,
  p99 2.6–2.7, min 0.235, max 22.5.
- **Row totals:**
  - 13,161 rows differ; their move over 07d's `total_abserr` has median 8.3e-5, p99 0.148 and max 2.87, and 4 rows
    move by more than it;
  - `total_converged` changes: 3 false→true, 6 true→false;
  - rows with a leaf at depth 20: 0 at 1e-7 and 1 at 1e-8, as at 07d.
- **Regions:** analytic 1.000; group 1.0008 (1e-7) and 1.0029 (1e-8); all 1.0011.
- **Unit wall over 07d's:** 2.12 (1e-7) and 2.05 (1e-8). Largest unit 88.7 s; 0 units over budget.
- Referenced sine-component calls given knots in Part A″'s set: 40, all honest, the largest ratio 0.562
  (`out/scores/x4_sine_component_referenced.txt`).

#### Deviations since the launch (numbered on from 11)
12. **Failed or replaced attempts, each re-run.** UNINTENDED DRIFT.
    - `out/cmd/30b`: process substitution under `sh`; re-run as `30c`.
    - `48`: `score_x8_08.py` stopped on `R:r31`, whose census name has no `|`; patched to list it, re-run as `48b`.
    - `52c`: `score_x4_partA2_08.py`, the same; re-run as `52d`.
    - `49`: its markdown table kept 07d's column names. Re-run as `49b`; the first outputs were replaced, and their
      SHA-256 are in `out/cmd/49`.
    - `55`: the share quantiles were taken over NaNs. Re-run as `55b`; the first summary is kept as
      `out/scores/summary_first.json`.
13. **X4 (c)** is Part A's scored set as Part A″ scored it (`score_x4_partA2_08.py`, new). It covers (Rt), (Ra), table
    7's regression sets, the carriers on refs7's references, and (Rb); it replaces 07d's `score_refs_rtra`. `R:r31` is
    not a census call: 492 scored. IMPLEMENTATION CHOICE.
14. **X8 and X4 set `R:r31` aside** (R31's rehearsal row), as 07d's deviation 15 did. IMPLEMENTATION CHOICE.
15. **X9's reading:**
    - V/π is read from the 07a record of the leaf's own solve, matched by span; the bands are <10, 10–20, 20–60,
      60–200 and 200+.
    - The population is trusted leaves only; floor-limited re-solved leaves are listed apart.

    IMPLEMENTATION CHOICE.
16. **Scorers.**
    - Copied from 07d's and changed where marked "prompt 08": `stop3_08.py` (labels relabelled), `score_08.py` (`r08`
      added), `score_v4_08.py`, `score_refs_08.py`, `score_refs_partA_08.py`, `xcheck_08.py`.
    - New: `x10_08.py`, `score_x8_08.py`, `score_x4_partA2_08.py`, `summarise_08.py` (07d's Z blocks verbatim; in
      their keys `07c`/`07b` read 07d/07c), `kept_list_08.py`.

    IMPLEMENTATION CHOICE.
17. **The stop checks and the scoring ran in the session through `rec.sh`**, not as registered runs. The longest (X1's
    comparison) took 2.6 minutes. IMPLEMENTATION CHOICE.

#### Verification (final)
- **The scratch copy:** EQUAL to its certification and to its before-hash after the census and at the end; `shasum -c`
  gives 5 OK.
- **Protected inputs:** 65,518 lines EQUAL before, at stop 2, after the census and at the end.
- **The scripts:** all 277 equal their SHA-256 at the launch.
- **The trees:** h is at `2fe8c438`, clean with `--ignored`, no `__pycache__`. The main checkout is at `28ebaf07`, clean.
- **The registry:** 133 runs, all finished. No lock was taken; no Ray process.

#### State handed on
- Nothing is running. Both registered runs are `done`.
- `KEPT_ON_MAC_STUDIO.txt` (`320c6310…`) lists the run directories, the pickles and the large files.
- No commit, no push. References and the sine-component measurement are the coordinator's.

## levin-phase-floor 08, Part C review, refs8: references for the calls moved past the sum — log of the refs8 agent

**Subject:** the orchestrator's step 5 (the user's word at stop 3: *"Yes, please go ahead with your proposed six steps"*):
references, by 07d refs7's method, for the census calls whose values moved past the sum of the two codes' abserrs
between 07d's census and 08's. Capture each at 08's code with 08's census harness, check it bit for bit against 08's
census, project the readings, and stop before any reading (the brief's planned stop).
**Commit:** none (records committed by the orchestrator).
**Status: DONE.** Captured and checked, projected (the planned stop), read on the coordinator's word, scored.

Run on the Mac Studio (mps026298), Python 3.13.16, from the worktree `/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43`
detached at `2fe8c438` (code `51ed6f69`, VKDH5; `AdaptiveLevin/levin_quadrature.py` `b472367d…`,
`ComputeTargets/QuadSourceIntegral.py` `9bf305e2…`, `tools/filon_reference.py` `d37e633b…`). Records:
`/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/refs8/`. Started 2026-12-04T09:59:48Z
(`state/started_utc.txt`); at the stop 10:29Z.

**Result: 07d's census UNDERSTATES ON ALL 55 CALLS; 08's is honest on all 55. Every call decided, every reading
checks.** On each of the 55 calls moved past the sum, 07d's value is off the reference by 1.68–22.4 times its own
abserr (median 3.08), while 08's is within 0.0030 of its abserr (median 1.1e-4). Every call is decided by refs7's
rule (spread / |v07d − v08| 4.8e-11 to 7.5e-5, under 0.1) and meets Part A's rule too (spread / min(e) ≤ 6.2e-4). In
each, 08's value sits on the reference (within 0.0019 |Δv|) and 07d's is off by the whole |Δv|. So the moves past
the sum are 08 correcting 07d's dishonest values, not 08 making new errors. The list holds (55 = the census
agent's, entry for entry); every capture checks (55/55); 54 integrands; 214 readings, all checked.

### What shipped (to the stop)

- `scripts/`: 08's census harness (`var/levin-phase-floor-08/census/scripts/`) copied whole, 296 files
  (`out/scripts_08_census_sha256_{source,as_copied}.txt`, equal; list `da9d41d2…`); refs7's 14 scripts in
  `scripts/from_07d_refs7/` and 08 Part A's `run_08.py`, `launch_08.py` in `scripts/from_08_measurement/`, byte for byte
  (`out/scripts_07d_refs7_sha256_*`, `out/scripts_08_measurement_sha256_*`, equal).
  - changed in the copied harness, marked "refs8": `prov.py` and `refs_common.py`, the depth assert only
    (`parents[3]` → `parents[4]`);
  - changed copies, marked "refs8": `x1_capture_refs8.py` (title), `run_refs8.py` and `launch_refs8.py` (08 Part A's,
    CWD this worktree; driver name), `refs_inputs_refs8.py`, `refs_feats_refs8.py`, `leafref_refs8.py`,
    `refs_projection_refs8.py` (refs7's: file names, set `r8`, TREE, loader module, titles);
  - new: `extract_refs8.py`, `hashes_refs8.sh`, `plan_capture_refs8.py`, `check_capture_refs8.py`, `group_refs8.py`.
- `state/`: `selection_refs8.json` (55), `rows.json` (`aa523d28…`, from 08's census), the capture's plan, purpose and
  scope, `capture/C00`–`C05`, `grouping_refs8.json`, `selection_readings_refs8.json` (54), `refs/inputs/*.pkl` (54),
  `superseded/`.
- `out/`: `commands.log`, `cmd/` (records 00–10, and the capture run's `cmd/refs8-capture/`), `census_calls_refs8.json`,
  `capture_refs8.json`, `capture_check_refs8.json`, `refs/inputs_r8.json`, `refs/refs_projection_refs8.json`,
  `hashes_{before,stop}.txt`, `run08_files_{before,stop}.txt`, `refs8-capture_results.json`.
- Registered run `levin-phase-floor-08-refs8-capture-20261204T100715`: `done`, exit 0, 1/1, 10:07:15Z–10:25:02Z
  (1,066 s against 1,000 s projected); stderr empty.

### Predictions and verdicts (to the stop)

- **The list: holds** (record 02b). Both checkpoints' SHA-256 checked; all 18,560 units done at 08; 289,482 calls
  compared (group and analytic), exact `Fraction`s of the hex values, |v08 − v07d| > e08 + e07d: **55** (18 at 1e-7, 37
  at 1e-8), all group, all converged under both codes, label and `x_span` the same at both codes; equal to the census
  agent's list (`summary.json`) entry for entry in unit, kind, index, label, `x_span`, atol, rtol, both values, both
  abserrs, both `converged`.
- **Every capture checks: holds, 55 of 55** (records 05, 06b). x1_capture's tuple (value and abserr by hex, num_regions,
  max_depth, converged, notify_label) 55/55; `check_capture_refs8.py` independently: from the blob, the same plus
  `x_span` and the knot list given (`kw["knots"]`, digested as X10 does) against the census's `n_passed` and
  `sha256_passed`; from the capture worker's own call summary, the same plus the four counts (`num_knot_checks`,
  `num_knot_values`, `num_knot_solves`, `knots_supplied`) and X10's record (supplied, n_passed, sha256_passed, n_reader,
  sha256_reader, equal, x_span_reversed); route B; unit `done`; Ray uninitialised in the check and in all six workers.
  Descriptive: each capture's whole call summary equals the census's but for `elapsed` and `knots_08.x10.reader_s`
  (timings), on all 55.
- **Grouping by integrand** (`state/grouping_refs8.json`): the SHA-256 of the worker's pickle (`harness._GroupPickler`)
  of {f, theta, x_span} is equal only for `h-1e-7-3-663` #2 and `h-1e-8-3-663` #2; they are read once (as the 1e-7
  call). Every other candidate twin has distinct digests and is read on its own: `33843` #1 and `34030` #1 at both
  rtols, `1750` #4 and `37657` #6 at both rtols, `12975` #2/#3, `13489` #2/#3. **54 integrands.**
- **Projection** (record 09; refs7's model unchanged, read from the same two files): 54 integrands, all Route B; 214
  readings in 160 commands (54 split-FCC commands at r1+r2, 106 QAWO); job wall 24,089 s (6.69 h); longest reading
  1,345 s; **three at a time x two workers (six worker processes) x 1.2: 9,636 s = 2.68 h**; with 07c's measured 0.65
  on split FCC, 2.05 h. Two QAWO r2 readings are dropped by the 30-minute rule (`h-1e-8-1-2263` #6, 3,060 s;
  `h-1e-7-1-2229` #4, 2,530 s); their split FCC r1/r2 and QAWO r1 are kept.

### Deviations from the brief (to the stop)

1. **Record 00's copy of refs7's scripts failed** (zsh did not split the list); redone under bash (00b). The harness
   copy in the same record succeeded. **UNINTENDED DRIFT.**
2. **`hashes_refs8.sh` v1 called the GNU `stat` on the PATH** (its `-f` differs); v2 calls `/usr/bin/stat` (01b). v1's
   outputs are in `state/superseded/`; its v2 comment line was added after 01b ran (comment only). **UNINTENDED DRIFT.**
3. **The depth assert in `prov.py` and `refs_common.py`** (`parents[4]`): `review/refs8/scripts` is one level deeper
   than the census's `census/scripts`; record 02 stopped on it before writing anything. **STRUCTURALLY REQUIRED.**
4. **The driver and launcher are 08 Part A's (cwd the worktree)**, renamed `run_refs8.py` and `launch_refs8.py` (the
   harness has its own `launch_08.py`); refs7's ran in the records directory. **STRUCTURALLY REQUIRED** (the brief's
   cwd rule).
5. **The capture was registered and detached** (projected past ten minutes: the k_key 1:102 worker held 19 units, 802 s
   of census unit wall); its plan's backstop was 3,600 s. refs7's capture (3 min) was not registered.
   **IMPLEMENTATION CHOICE.**
6. **`check_capture_refs8.py` v1's identity digest** used `ray.cloudpickle.dumps`, which cannot pickle the groups'
   local `lru_cache` wrapper; it stopped (record 06) before writing anything. v2 uses the worker's own pickler. **UNINTENDED DRIFT.**
7. **The independent check reads the capture worker's emitted call summary** as well as the blob, to check the knot
   counts and X10's record, which the blob does not hold; and compares the whole summary descriptively.
   **IMPLEMENTATION CHOICE.**
8. **The integrand-identity digest** is the worker's pickle of exactly what the tool reads of a call ({f, theta,
   x_span}); a different pickle of an equal integrand would only cost an extra reading, never merge two different ones.
   **IMPLEMENTATION CHOICE.**
9. **Two commands were run outside `rec.sh`** to look at the capture's record layout (read only; the first failed to
   unpickle without the scripts on the path). Nothing was written. **IMPLEMENTATION CHOICE.**

### Verification performed (to the stop)

- **Hashes before (01b) and at the stop (10), equal line for line:** the scratch copy 5/5 OK against its
  certification; 08's census run directory, all 150 files equal to `census_run_files.sha256` (checkpoint `8817b441…`);
  07d's checkpoint `529ed915…`; the modules and the tool; 08's census scripts list, `rows.json`, `summary.json`,
  `values_past_the_sum.md`, `census_run_files.sha256`, `log.md`; refs7's scripts list; the projection's two inputs;
  the worktree at `2fe8c438` with `status --short --ignored` empty; the main checkout at `28ebaf07`, clean.
- **Registry:** 133 runs all finished before the capture; the capture run `done` 1/1; checked once after launch.
- Ray uninitialised in every capture worker and in every check; no lock; at most six worker processes; no
  `__pycache__` anywhere in the records.

### Observations not acted on (to the stop)

1. Five of the 55 are refs7's calls (`h-1e-8-0-33853` #4, `h-1e-8-0-12591` #5, `h-1e-8-3-37337` #1, `h-1e-7-0-12977` #3,
   `h-1e-8-0-33699` #4), now moved past the sum again between 07d and 08; their Route B features equal refs7's to every
   digit. They are read afresh here, as the brief asks; refs7's readings of the same integrands may serve as a cross-check.
2. The 1e-7/1e-8 twins `33843` #1 and `34030` #1 have equal values and abserrs at both codes and equal knot lists, but
   distinct integrand digests; why the pickles differ was not examined.

### State handed on (at the stop)

Nothing running. No lock; no Ray. The readings are not planned or launched: on the word, `plan_refs_refs8.py` (refs7's,
with the set `r8`, TREE this worktree, `leafref_refs8.py`, label `refs8`, and a backstop to be fixed above the
projection), then `launch_refs8.py refs8 …`. `KEPT_ON_MAC_STUDIO.txt` and `COPY_BACK.txt` are written at the end.

### After the stop: the readings launched (on the coordinator's word)

- **The coordinator's word** (10:30Z): projection accepted (2.68 h at six workers; captures 55/55; 54 integrands, the
  `663` #2 pair read once on shown identity), within the user's word at stop 3 ("projected first"); plan as described,
  backstop 14,400 s, one registered detached run, slug `refs8`.
- Record 11: `plan_refs_refs8.py` (refs7's, changed only where marked "refs8") wrote `state/plan_refs.json`
  (`f8abd349…`): 160 commands over 54 integrands (54 split FCC r1+r2, 106 QAWO), two workers each, three at a time,
  longest projected first; projected job wall 24,089 s, 2.68 h at three at a time x1.2; backstop 14,400 s, divisor 3;
  the two dropped QAWO r2 readings are recorded under `qawo_dropped`. `one_reading_07d.py` copied byte for byte from
  `from_07d_refs7/` into `scripts/`.
- Record 12a: the registry, 134 runs, all finished. Record 12: `launch_refs8.py refs8 …` at 10:31:24Z: run
  `levin-phase-floor-08-refs8-20261204T103124`, `sh` pid 74871, driver pid 74876.
- Record 12b, the one check (7 s after): `running` 0/160; three commands started (`r8-h-1e-8-2-34702-g5-qawo-r2`,
  `r8-h-1e-8-1-2263-g6-qawo-r1`, `r8-h-1e-8-3-35036-g1-fccsplit`); stderr empty; the worktree's `status --short
  --ignored` empty. Nine child processes under the three commands (six pool workers; the other three taken to be the
  spawn context's resource trackers, not checked).

#### Deviations after the stop (numbered on)

10. **The readings' backstop is 14,400 s, not refs7's 7,200 s** (the coordinator's word): the projection (9,636 s)
    exceeds 7,200 s, so refs7's backstop would stop the run; (Rb) used 14,400 s for the same reason (08 Part A's
    deviation 10). **IMPLEMENTATION CHOICE.**
11. **The plan records the QAWO readings dropped by the 30-minute rule** (`qawo_dropped`), a key refs7's plan did not
    have; the rule itself is refs7's, unchanged. **IMPLEMENTATION CHOICE.**

### The readings and the scores (on the coordinator's resume)

- **The run** `levin-phase-floor-08-refs8-20261204T103124`: `done`, exit 0, 160/160, every command exit 0, stderr
  empty, 10:31:24Z–13:42:01Z (3 h 11 m against 2.68 h projected; summed command wall 34,221 s against 24,089 s
  projected; record 13). `out/references_monitor.log` has three lines (11:01–11:21Z), all for
  `r8-h-1e-8-2-34702-g5-qawo-r2`, which ran 3,372 s against 1,345 s projected; the backstop never came near (P ≤ 9,206 s).
  The longest readings were all QAWO: 34702 #5 r2 3,372 s, 2263 #6 r1 1,881 s, 2229 #4 r1 1,638 s, 37657 #6 r2
  1,617 / 1,570 s.
- **Every reading checks: holds, 214 of 214** (record 14, `score_refs8.py`, one process). Checks:
  - the tool's SHA-256 `d37e633b…` in every reading and on disk now;
  - each input's SHA-256 equal to its capture's and to the file now; each spec and `leafref_refs8.py` unchanged since;
  - QAWO's sample, unit, index, route (B) and Ray (uninitialised) as planned;
  - split FCC: one piece spanning exactly the captured `x_span` (of the read call and of every call scored on it), at
    split ratio 1.8, both resolutions;
  - each QAWO `value_30` rounds to its `value_hex`;
  - the two dropped QAWO r2 readings neither planned nor present.
- **The scores** (`out/scores.json`, `out/scores.md`): reference fccsplit-r2 on all 54 integrands; spread exact; ratios
  exact `Fraction`s (shown rounded here).
  - **Decided: 55 of 55** (spread / |Δv| 4.8e-11 to 7.5e-5); Part A's rule met on 55 of 55 (spread / min(e) 1.1e-9 to 6.2e-4).
  - **Understates: 07d on 55, 08 on none, both on none.** Ratio at 07d 1.676 (`h-1e-8-0-33699` #4) to 22.38
    (`h-1e-*-0-34030` #1), median 3.08; at 08 6.9e-8 to 0.00293 (`h-1e-8-1-35368` #4), median 1.1e-4.
  - (v07d − ref)/|Δv| is ±1 (−1.0019 to 1.0004) and (v08 − ref)/|Δv| lies within ±0.0019 on every call.
  - abserr 08 / 07d is 0.40 to 5.78: 08 is honest whether or not its abserr grew.
- **The readings agree.** As in refs7, the r1-to-r2 step sets the spread: fccsplit-r2 and QAWO-r2 agree to 2.6e-6 |Δv|
  or better (to 1.6e-7 on 49 of the 52 integrands with both; the three others are 35368 #4,
  35361 #4 and 35036 #1, at 1.0e-6 to 2.6e-6), while r1 readings sit up to 7.5e-5 |Δv| away (35361 #4, 35368 #4).
- **Equal census records read alike.** Five pairs have equal census records at both codes: 33843 #1 and 34030 #1 at
  both rtols, 12975 #2/#3, 13489 #2/#3 and 663 #2 at both rtols. For every pair the readings are equal digit for digit,
  both where the pair was read twice (four pairs, digests distinct) and where it was read once (663).
- **refs7's five calls.** For each of refs7's calls among the 55, this reference equals refs7's to all 30 digits, and so
  does the ratio at 07d. A cross-check of both runs and of the integrand: the same captured integrand at 07d's and
  08's code, and the same tool.

| # | call | group | move/sum | reference (fccsplit-r2) | spread/abs(dv) | decided | Part A | ratio 07d | ratio 08 | understates |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `h-1e-7-0-33843|g1` | G+r | 8.245 | 2.03619768293470449966e-28 | 5.13e-11 | yes | yes | 21.07 | 6.912e-08 | 07d |
| 2 | `h-1e-8-0-33843|g1` | G+r | 8.245 | 2.03619768293470449966e-28 | 5.13e-11 | yes | yes | 21.07 | 6.912e-08 | 07d |
| 3 | `h-1e-7-0-34030|g1` | G+r | 7.663 | -2.01880492586438761351e-28 | 4.78e-11 | yes | yes | 22.38 | 9.381e-08 | 07d |
| 4 | `h-1e-8-0-34030|g1` | G+r | 7.663 | -2.01880492586438761351e-28 | 4.78e-11 | yes | yes | 22.38 | 9.381e-08 | 07d |
| 5 | `h-1e-8-0-33739|g5` | G-q+r | 6.203 | -4.51465684236988675900e-24 | 1.26e-06 | yes | yes | 15.25 | 7.954e-06 | 07d |
| 6 | `h-1e-8-1-37657|g6` | G-q-r | 4.691 | -5.13164641315669764523e-26 | 2.61e-06 | yes | yes | 10.74 | 1.446e-05 | 07d |
| 7 | `h-1e-8-1-35266|g6` | G-q-r | 3.208 | -1.30827183080513410407e-25 | 8.3e-07 | yes | yes | 7.329 | 0.0009193 | 07d |
| 8 | `h-1e-8-1-10990|g4` | G+q-r | 2.536 | 1.70251510923382186848e-25 | 5.75e-07 | yes | yes | 5.241 | 0.0005877 | 07d |
| 9 | `h-1e-8-1-2263|g6` | G-q-r | 2.482 | 1.30082666262860472711e-25 | 3.8e-06 | yes | yes | 4.805 | 0.001038 | 07d |
| 10 | `h-1e-7-1-37657|g6` | G-q-r | 2.37 | -5.13164641315669764523e-26 | 2.61e-06 | yes | yes | 10.74 | 5.086e-05 | 07d |
| 11 | `h-1e-8-0-12678|g4` | G-q-r | 2.066 | 3.06758525545208470490e-25 | 2.3e-06 | yes | yes | 5.316 | 4.071e-05 | 07d |
| 12 | `h-1e-8-0-12956|g4` | G-q-r | 2.063 | 2.22092333523229100336e-25 | 2.57e-06 | yes | yes | 5.141 | 4.564e-05 | 07d |
| 13 | `h-1e-8-3-34157|g1` | G+q+r | 2.025 | -2.59061795552907926852e-26 | 4.2e-06 | yes | yes | 3.039 | 7.861e-05 | 07d |
| 14 | `h-1e-8-0-33853|g4` | G-q-r | 1.97 | -7.20063992616839375951e-25 | 3.79e-06 | yes | yes | 4.177 | 0.0007204 | 07d |
| 15 | `h-1e-7-0-12677|g4` | G+q-r | 1.969 | -1.38101639234825908213e-24 | 8.29e-07 | yes | yes | 2.762 | 0.0001149 | 07d |
| 16 | `h-1e-8-0-34020|g4` | G-q-r | 1.847 | -2.95093675119292947778e-25 | 7.95e-07 | yes | yes | 4.307 | 7.873e-05 | 07d |
| 17 | `h-1e-8-2-21780|g5` | G-q+r | 1.765 | -1.81525276885469047907e-26 | 1.33e-06 | yes | yes | 4.299 | 0.0001704 | 07d |
| 18 | `h-1e-7-1-11268|g5` | G-q+r | 1.732 | 2.72212087562671112070e-25 | 3.22e-06 | yes | yes | 3.082 | 5.513e-05 | 07d |
| 19 | `h-1e-8-1-11081|g6` | G-q-r | 1.591 | 1.53136728023741291590e-25 | 7.25e-07 | yes | yes | 3.693 | 2.057e-05 | 07d |
| 20 | `h-1e-8-2-21848|g3` | G+q+r | 1.559 | 1.03608673848297585833e-26 | 2.86e-06 | yes | yes | 2.312 | 0.0005701 | 07d |
| 21 | `h-1e-8-0-33814|g5` | G-q+r | 1.478 | -1.19457937663679043757e-23 | 4.94e-07 | yes | yes | 2.971 | 6.521e-05 | 07d |
| 22 | `h-1e-8-0-1956|g4` | G-q-r | 1.458 | -3.72377824606170792694e-24 | 3.36e-06 | yes | yes | 3.217 | 0.000122 | 07d |
| 23 | `h-1e-8-1-35361|g4` | G+q-r | 1.428 | 3.02502404561975625938e-26 | 7.54e-05 | yes | yes | 3.979 | 0.000838 | 07d |
| 24 | `h-1e-8-2-21681|g5` | G-q+r | 1.416 | -1.75796239113542988366e-26 | 3.27e-07 | yes | yes | 2.593 | 0.0004355 | 07d |
| 25 | `h-1e-8-0-12591|g5` | G-q+r | 1.4 | -1.06488546335388906642e-23 | 4.17e-06 | yes | yes | 2.872 | 4.047e-05 | 07d |
| 26 | `h-1e-7-3-34434|g1` | G+q+r | 1.397 | -1.78063986439107653408e-26 | 3.7e-06 | yes | yes | 2.825 | 0.0001737 | 07d |
| 27 | `h-1e-7-0-2006|g4` | G+q-r | 1.392 | -1.53335205965343644755e-24 | 2.97e-06 | yes | yes | 4.284 | 7.574e-05 | 07d |
| 28 | `h-1e-7-1-34520|g5` | G-q+r | 1.375 | 2.32153798147460911828e-25 | 3.06e-06 | yes | yes | 5.525 | 1.242e-05 | 07d |
| 29 | `h-1e-8-0-12975|g2` | G+q-r | 1.356 | 3.53822019743068460416e-24 | 1.87e-06 | yes | yes | 3.054 | 0.0003287 | 07d |
| 30 | `h-1e-8-0-12975|g3` | G-q+r | 1.356 | 3.53822019743068460416e-24 | 1.87e-06 | yes | yes | 3.054 | 0.0003287 | 07d |
| 31 | `h-1e-7-0-33980|g4` | G+q-r | 1.321 | 2.14775942160368989695e-24 | 2.72e-06 | yes | yes | 2.606 | 0.0001123 | 07d |
| 32 | `h-1e-8-1-35368|g4` | G+q-r | 1.312 | -6.19062832070488881637e-26 | 7.03e-05 | yes | yes | 8.909 | 0.002931 | 07d |
| 33 | `h-1e-8-3-37337|g1` | G+q+r | 1.292 | 8.32005438162387028429e-26 | 5.33e-06 | yes | yes | 2.987 | 0.0003111 | 07d |
| 34 | `h-1e-7-1-35404|g6` | G-q-r | 1.284 | 8.48598686440976185884e-26 | 2.62e-06 | yes | yes | 6.903 | 1.659e-05 | 07d |
| 35 | `h-1e-8-0-12723|g3` | G+q+r | 1.284 | 1.29073381432893734601e-23 | 1.53e-06 | yes | yes | 2.855 | 0.0001882 | 07d |
| 36 | `h-1e-7-3-34192|g4` | G-q-r | 1.271 | 2.27950642532430478446e-25 | 1.42e-06 | yes | yes | 2.463 | 1.124e-05 | 07d |
| 37 | `h-1e-7-1-11248|g5` | G-q+r | 1.255 | -1.87346369133425137609e-25 | 1.7e-06 | yes | yes | 2.99 | 0.0001922 | 07d |
| 38 | `h-1e-8-1-1750|g4` | G-q-r | 1.181 | 6.20907420027278200848e-27 | 3.83e-06 | yes | yes | 2.268 | 4.297e-05 | 07d |
| 39 | `h-1e-7-1-1750|g4` | G-q-r | 1.181 | 6.20907420027278200848e-27 | 3.83e-06 | yes | yes | 2.268 | 3.552e-05 | 07d |
| 40 | `h-1e-8-1-1849|g4` | G-q-r | 1.163 | -9.36542667578441284530e-26 | 2.03e-06 | yes | yes | 2.52 | 0.0002241 | 07d |
| 41 | `h-1e-7-3-663|g2` | G-r | 1.16 | 9.24208837605832777896e-28 | 1.1e-08 | yes | yes | 3.077 | 7.305e-06 | 07d |
| 42 | `h-1e-8-3-663|g2` | G-r | 1.16 | 9.24208837605832777896e-28 | 1.1e-08 | yes | yes | 3.077 | 7.305e-06 | 07d |
| 43 | `h-1e-7-0-12977|g3` | G+q+r | 1.146 | -2.57199697275919672685e-24 | 3.96e-07 | yes | yes | 2.348 | 0.0001487 | 07d |
| 44 | `h-1e-7-1-11119|g5` | G-q+r | 1.138 | 4.74984871893462235443e-25 | 9.08e-08 | yes | yes | 2.105 | 2.143e-05 | 07d |
| 45 | `h-1e-8-1-20691|g4` | G-q-r | 1.137 | -2.07569860876067244620e-26 | 1.49e-07 | yes | yes | 3.482 | 0.0001274 | 07d |
| 46 | `h-1e-7-1-35388|g5` | G-q+r | 1.115 | -1.57019306291446962996e-25 | 4.27e-07 | yes | yes | 2.492 | 0.0002084 | 07d |
| 47 | `h-1e-8-0-33831|g4` | G-q-r | 1.107 | 5.14756094352231302616e-25 | 1e-06 | yes | yes | 3.284 | 0.0001323 | 07d |
| 48 | `h-1e-8-3-35036|g1` | G+q+r | 1.106 | 1.74428366224578775616e-22 | 1.04e-05 | yes | yes | 2.045 | 1.229e-05 | 07d |
| 49 | `h-1e-7-1-2229|g4` | G+q-r | 1.083 | -1.86742571980612183380e-25 | 1.44e-06 | yes | yes | 3.08 | 0.0001137 | 07d |
| 50 | `h-1e-8-3-13508|g4` | G-q-r | 1.071 | -1.05106396801565416926e-24 | 2.01e-06 | yes | yes | 2.052 | 5.931e-05 | 07d |
| 51 | `h-1e-8-2-34702|g5` | G-q+r | 1.06 | -1.90489132024455214821e-26 | 3.59e-07 | yes | yes | 2.237 | 0.0001392 | 07d |
| 52 | `h-1e-8-2-21970|g5` | G-q+r | 1.031 | 1.18441457344062545359e-26 | 5.6e-07 | yes | yes | 2.957 | 0.0001153 | 07d |
| 53 | `h-1e-8-3-13489|g2` | G+q-r | 1.005 | -1.62722959048328790336e-22 | 2.72e-06 | yes | yes | 1.815 | 0.0001131 | 07d |
| 54 | `h-1e-8-3-13489|g3` | G-q+r | 1.005 | -1.62722959048328790336e-22 | 2.72e-06 | yes | yes | 1.815 | 0.0001131 | 07d |
| 55 | `h-1e-8-0-33699|g4` | G-q-r | 1.001 | 2.89105234639353169721e-26 | 1.54e-07 | yes | yes | 1.676 | 9.399e-05 | 07d |

#### Deviations after the readings (numbered on)

12. **The scorer is rewritten (`score_refs8.py`), not edited.** refs7's checks and rules are kept exactly. The codes,
    the call-to-integrand map, the dropped QAWO readings and the cross-checks differ throughout, so it is a new file
    after `score_refs7.py`; its diff is in `out/diff_score_refs8.txt`. **IMPLEMENTATION CHOICE.**
13. **Descriptive additions to the scores** (not part of any verdict): the equal-census-record pairs' readings compared,
    and refs7's references of its five calls compared with these. **IMPLEMENTATION CHOICE.**
14. **The readings ran beside another agent's work** (the coordinator's `review/sine` measurement was running at the
    capture's launch). It did not change any value (the readings are deterministic; refs7's five references are
    reproduced to 30 digits), but it may have slowed the run, which took 3 h 11 m against 2.68 h projected. **IMPLEMENTATION CHOICE**
    (the coordinator's scheduling, recorded).
15. **Hashes after** (record 16) were written by `hashes_refs8.sh` with the label `after`; the brief's "before and
    after" is records 01b and 16, with record 10 (the stop) between them. **IMPLEMENTATION CHOICE.**

### Verification performed (final)

- **Hashes before (01b), at the stop (10) and after (16): equal line for line.** This covers:
  - the scratch copy, 5/5 OK;
  - 08's census run directory, all 150 files (checkpoint `8817b441…`), and 07d's checkpoint `529ed915…`;
  - the modules `b472367d…` and `9bf305e2…`, and the tool `d37e633b…`;
  - 08's census scripts (296 files), `rows.json`, `summary.json`, `values_past_the_sum.md`, `census_run_files.sha256`
    and `log.md`;
  - refs7's scripts, and the projection's two inputs;
  - the worktree at `2fe8c438` (`status --short --ignored` empty), and the main checkout at `28ebaf07`, clean.
- **The harness copy** differs from 08's census harness in `prov.py` and `refs_common.py` alone (record 15,
  `diff -rq`), each by the one depth line; every changed copy's diff is in `out/diff_*_refs8.txt`.
- **Registry:** 135 runs, all finished (record 16b). Both refs8 runs are `done`. The capture was checked once after its
  launch and the readings once after theirs; no polling in between. No refs8 process is left, and no Ray process.
- **Ray** uninitialised in every capture worker, every check and every QAWO reading; no lock taken. The census
  workers' and the readings' processes were at most six computing at a time. Each readings command also had a
  non-computing child, taken to be the spawn context's resource tracker but not checked. Everything else ran in one process.
- **Floats** compared by `float.hex`; scores in exact `Fraction`s; spreads exact.
- No `__pycache__` in the records; nothing written in the worktree.

### Observations not acted on (final)

3. **08's change repairs every one of the 55 moves past the sum.** The moves are 07d's understatements removed: 07d
   is dishonest on all 55 (ratios 1.68–22.4), 08 honest on all 55 (≤ 0.0030). Among the 55 are refs7's five calls, which
   07d already understated (refs7 observation 1, its §3 issue). For the orchestrator's board: 50 further 07d
   understatements on converged census calls, found here; and no new dishonesty at 08 among the calls that moved.
4. **The largest 07d understatements are the fast `G+r` group** (`h-1e-*-0-33843` #1 21.1, `h-1e-*-0-34030` #1 22.4, at
   k = 3.05e7/Mpc), with relative moves of 3.7e-5, far above the others' 1.2e-8 to 1.6e-6.
5. **QAWO's cost model under-projected its longest readings.** The worst was 34702 #5 r2, 3,372 s against 1,345 s
   (2.5×), past the 30-minute cap that admitted it; the run as a whole took 1.19× its projection.
6. **The 1e-7/1e-8 twins whose pickles differ** (33843, 34030, 1750, 37657) give equal readings where their census
   records are equal; why their pickles differ was not examined (observation 2).

### State handed on (final)

- Runs `levin-phase-floor-08-refs8-capture-20261204T100715` (`done`, 1/1) and
  `levin-phase-floor-08-refs8-20261204T103124` (`done`, 160/160), both exit 0. Nothing of mine is running; no lock;
  no Ray.
- The worktree and the main checkout are unchanged.
- `KEPT_ON_MAC_STUDIO.txt` (every pickle and every file over 2 MB) and `COPY_BACK.txt` (everything else here and in the
  two run directories), each with SHA-256 and size, are written as the last record (17). `out/commands.log` and record
  17's own file are listed as volatile, without SHA-256 (refs7's deviation 13). Commit nothing.

## levin-phase-floor 08 Part C: K and Q on the f[1] leaves of the three-Bessel Y calls (§9.3.6) — log of the agent

**Naming (noted once).** The population is the leaves of the Y calls, whose amplitudes are on **f[1]** (`f[0]` is
`lambda x: 0.0`). `adaptive_levin_sincos` integrates `f[0] sin θ + f[1] cos θ`, so f[1] multiplies cos θ; the prompt,
the dispatch, the census and the issue names call it the "sine component", a misnomer the orchestrator corrects at the
records commit (the user: "Fix the naming error at the records commit"). These records name it by index.

**Subject:** the dispatch `var/levin-phase-floor-08/review/dispatch_sine_agent.md`, steps 1–3 (the population, the
strata, the seed and the seeded orders, the projection), to its first planned stop. Mac Studio (`mps026298`),
2026-12-04, from 10:00Z (`state/started_utc.txt`). **Commit:** none; records committed by the orchestrator.
**Result (stop 1): at the planned stop after step 3. No leaf solved, nothing captured.** One process only (the coordinator's word).
**Result (stop 2, 2026-12-07T01:01Z): ready to launch, not launched; launched 09:29:49Z on the user's word** — see "After stop 1" below.
**Result (after the run, 2026-12-07T11:16Z): the run ended `done`, every check holds, 207 of 480 drawn leaves scored; tables in `out/tables/tables_sine.md`** — see "After the run" below.

- **Worktree** `SecondaryGWKit-lpf08-2fe8c43` at `2fe8c438`, code `51ed6f69` (`levin_quadrature.py` `b472367d…`,
  `QuadSourceIntegral.py` `9bf305e2…`), `status --short --ignored` empty before and at the stop; nothing written there.
- **The census** `levin-phase-floor-08-census-20261202T184219`, checkpoint `8817b441…` (checked by the population script
  before it read anything), region pickles read record by record, each record's SHA-256 checked against the checkpoint.

### What shipped (all under `var/levin-phase-floor-08/review/sine/`)

- `scripts/`: `rec_sine.sh` (command recorder; refuses an empty name or command, and an existing record),
  `prov_sine.py` (provenance, after Part A's `prov08.py`), `protected_sine.py` (hash and compare the protected inputs),
  `population_sine.py` (step 1), `select_sine.py` (step 2, after Part A's `select_sample_08.py`), `cost_sine.py` (step 3).
- `out/population/`: `population_leaves.npz` (45,599 leaves: 22,487 f[1], 23,112 f[0]), `population_calls.json` (every acted
  analytic call of class f[0] or f[1], with what a capture check needs), `population_summary.{json,md}`.
- `state/seeds_sine.json` (seed `203309421`, written 10:05:25Z, mode 0444, SHA-256 `5dcf86ab…`), before the draw;
  `state/sample_sine_order.json` (the whole seeded order of all six strata with each leaf's census record, written
  10:10:31Z, mode 0444, SHA-256 `395cb4c4…`), before any solve.
- `out/projection_sine.{md,json}`; `out/protected_before.txt`, `out/protected_at_stop1.txt`; `out/cmd/00`–`10`,
  `out/commands.log`.

### Step 1 — the population (`out/population/population_summary.md`)

**The component carrying each call's knots** is read from the census's X10 record of the call
(`knots_08.x10.components`: Part A″'s `knots_add.call_knots_add`, run by the census worker on the call's own integrand,
per component f[i] its knots strictly inside the span). Over all 214,832 analytic calls (both rtols):

| rtol | label | f[1] only | f[0] only | both | none |
|---|---|---|---|---|---|
| 1e-7 | J | 0 | 21,964 | 0 | 31,744 |
| 1e-7 | Y | 21,964 | 0 | 0 | 31,744 |
| 1e-8 | J | 0 | 21,964 | 0 | 31,744 |
| 1e-8 | Y | 21,964 | 0 | 0 | 31,744 |

Acted calls: Y 9,566 / 9,568 all f[1]; J 9,663 / 9,667 all f[0]. **The census's J/Y split equals the component reading on
every call.** No call has knots on two components; none is unread.

**The population** (f[1] calls; returned, type Levin, trusted, `knots_inside_08` ≥ 1): **22,487 leaves** — 1–4 knots 16,579,
5–19 knots 5,908, none at 20 or more — exactly the census's "analytic Y" counts. V of every leaf found (route_07a,
`returned` flag); every leaf passes X9's identities (m = knots inside, declared = D + |K − Q| by hex, kind and value).
3,269 re-solved f[1] leaves were returned floor-limited (`trusted` None) and are outside it, as the census listed.

| knots | rtol | 10–20 | 20–60 | 60–10³ | ≥ 10³ (counted, not sampled) | all |
|---|---|---|---|---|---|---|
| 1–4 | 1e-7 | 500 | 208 | 3,291 | 3,623 | 7,622 |
| 1–4 | 1e-8 | 500 | 218 | 3,727 | 4,512 | 8,957 |
| 5–19 | 1e-7 | 655 | 979 | 1,091 | 214 | 2,939 |
| 5–19 | 1e-8 | 655 | 982 | 1,095 | 237 | 2,969 |

No leaf below V/π 10. **Counted, not sampled (V/π ≥ 10³): 8,586** (8,135 + 451). Beside it, the f[0] (cosine) leaves:
1–4 16,904 (10–20 1,096; 20–60 459; 60–10³ 7,093; ≥ 10³ 8,256), 5–19 6,208 (1,306; 2,130; 2,312; 460).

### Step 2 — strata, seed, orders

Six strata, knot band (1–4, 5–19) × V/π band (10–20, 20–60, 60–10³), both rtols and the four Y labels pooled. Populations:
1–4: 1,000 / 426 / 7,018; 5–19: 1,310 / 1,961 / 2,186. Order of stratum s: `default_rng([203309421, s]).permutation(n)`
over the stratum's rows in the npz's order; the whole order saved. The first 48 of each stratum: 287 distinct calls in 284
units, both rtols about evenly, all four Y labels; value kind "quarters" on every 1–4 leaf, "knots" on every 5–19 leaf.

### Step 3 — the projection (`out/projection_sine.md`)

| stratum | population | main step s/leaf (Part A f[0] proxy, mean) | ref48 on every leaf s, 48 draws | 48 draws, s |
|---|---|---|---|---|
| 1–4 \| 10–20 | 1,000 | 3.1 | 2,346 | 2,496 |
| 1–4 \| 20–60 | 426 | 3.6 | 2,359 | 2,532 |
| 1–4 \| 60–10³ | 7,018 | 1.3 | 3,027 | 3,090 |
| 5–19 \| 10–20 | 1,310 | 4.5 | 4,737 | 4,954 |
| 5–19 \| 20–60 | 1,961 | 4.5 | 4,465 | 4,679 |
| 5–19 \| 60–10³ | 2,186 | 2.3 | 5,653 | 5,764 |

Captures: at most 16 jobs × 95 s = 1,520 s. **Central (48 draws a stratum, 288 leaves): 6.95 h in one process, 1.16 h in
six.** Under the other reading of "scored" (settled and the verdict decided; Part A's decided shares 3.5 % and 7.6 % in the
60–10³ analytic strata): 1,152 and 524 draws there, **41.5 h in one process, 6.9 h in six**.

### Predictions and verdicts

The dispatch states none for steps 1–3. Its stops: projection beyond 12 h — not met at six processes in either reading;
met at **one process** in the "decided" reading (41.5 h). No capture, no re-formed K or Q yet. No Ray.

### Deviations from the prompt and the brief

1. **The component is read from the census's X10 record** (the same reader, `knots_add.call_knots_add`, on the census's
   own integrand), not on a captured integrand, since no capture is made before the stop. Step 4 re-reads it on every
   captured call and compares. IMPLEMENTATION CHOICE.
2. **V matched as Part A did** (the solve with the leaf's span whose flags carry `returned`), not as the census's X9 (first
   solve with the span); none missing. IMPLEMENTATION CHOICE.
3. **Strata pool both rtols and the four Y labels** (Part A's deviation 13); a leaf of the same call at the two rtols can be
   two population rows. IMPLEMENTATION CHOICE.
4. **The whole order of each stratum is saved**, not the first 400 (so a stratum can be exhausted). IMPLEMENTATION CHOICE.
5. **The seed was drawn by `secrets.randbelow(10**9)`** in the command that wrote it. IMPLEMENTATION CHOICE.
6. **Steps 1–3 ran in the session through `rec_sine.sh`, unregistered** (85 s, 4 min 48 s, 7 s): each under ten minutes.
   `select_sine.py` was slow because it decompressed the npz's arrays once per leaf; the tool moved the command to the
   background at 120 s and it ran to completion in the one process, untouched. IMPLEMENTATION CHOICE.
7. **`out/cmd/01` ran `git status` without `--no-optional-locks`**, which can refresh a worktree's index stat cache (inside
   `.git`, not the tree). Every later git read used `--no-optional-locks`. UNINTENDED DRIFT.
8. **The projection's per-leaf main step** is Part A's `wall_s − orders_wall_s` on its f[0] analytic leaves of the same band
   (an over-estimate: it holds the knot groups, the mid split and CC₉₃/₁₈₅); ref48 is costed on every drawn leaf at 2,048
   panels a piece, at Part A's analytic ref48 evaluation rate; captures at 16 × Part A's largest job. IMPLEMENTATION CHOICE.
9. **`out/cmd/11` wrote `KEPT_ON_MAC_STUDIO.txt` and `COPY_BACK.txt` with a `stat -f %z` the PATH's `stat` (GNU) does not
   take**; both were rewritten by `out/cmd/11b` in Python. Only my own two lists were touched. UNINTENDED DRIFT.

### Verification performed

- Protected inputs (the census run directory, `census/`, `measurement/`, `measurement-add/`, the dispatch): 62,047 files
  hashed at 10:01Z and at the stop, **EQUAL** (`out/cmd/02`, `08`, `09`); the census checkpoint `8817b441…` as the census's
  `out/census_run_files.sha256`.
- Worktree at `2fe8c438`, 0 lines of `status --short --ignored`; no `__pycache__` in the tree or here; main checkout at
  `28ebaf07`, clean. No Ray process (`out/cmd/10`).
- Registry: 133 runs finished at the start; at the stop 134, one alive, `levin-phase-floor-08-refs8-capture-20261204T100715`,
  not mine. I registered nothing.

### Observations not acted on

1. **The prompt's "sine component" multiplies cos θ.** `adaptive_levin_sincos` integrates `f[0] sin θ + f[1] cos θ`
   (its docstring; `_Basis_SinCos.eval_basis` returns `[sin, cos]`), and `QuadSourceIntegral`'s own comment calls the J
   calls "the sin component" and the Y calls "the cos component". Prompt §1.2, §9.2.2, the dispatch and the census
   (`score_08.ckind_08`) call the f[1] component (Y calls, `f[0] = lambda x: 0.0`) the "sine component". The population is
   unambiguous by index (f[1], the component Part A's reader missed) and is taken so here.
2. The 10–20 counts are equal at both rtols (500/500, 655/655), as are the f[0] counts (548/548, 653/653).

### After stop 1 (2026-12-07, on the user's answers relayed by the coordinator)

The answers: "scored" = settled **and** decided, with Part A's batch top-up; six processes; v4 and ref48 split at the
census-supplied knots (STRUCTURALLY REQUIRED); Part A's ref48 rule; no issue for the naming (issue 1 dropped). The
coordinator's later word (refs8 finished 13:42Z on 2026-12-04): write the rule and columns, plan, re-project at six
processes, and launch if within 12 hours.

- **Fixed before the run, read-only (0444):** `state/rule_ref48_and_topup_sine.md` (`29ae2979…`) and
  `state/columns_tables_sine.md` (`a341c558…`), 00:51:16Z (`out/cmd/13`).
- **Harness:** 08's census harness copied byte for byte into `scripts/harness/` (296 files, equal to the source list,
  `out/cmd/12`), `prov.py`'s depth assertion changed (marked "sine"); Part A's scripts used copied byte for byte into
  `scripts/from_partA/` (55 files). New: `plan_units_sine.py`, `capture_sine.py` (Part A's `capture_worker_08.py`,
  changed where marked "sine"), `check_sine.py`, `leaf_sine.py` (Part A's `Ctx08`/`levels` verbatim), `topup_sine.py`,
  `run_sine.py` / `launch_sine.py` (Part A's, CWD and driver marked "sine"), `plan_run_sine.py`, `cost_decided_sine.py`,
  `smoke_units_sine.py`.
- **Units:** positions 0–399 of every stratum (all the top-up can reach): 2,353 calls in 2,064 units, 16 capture specs
  (rtol × k-key); `state/batch_1.json` 288 leaves (`7e8fdf9d…`) (`out/cmd/14`).
- **Smoke (not scored), on a leaf beyond every drawable position** (`5-19|20-60#0500`, `h-1e-7-3-14488` #16, 6 knots):
  capture matched (49 s, cache build included); its replay equal to the census in all nine fields, its list SHA-256, its
  per-component reading (f[1] only, 14 knots); the leaf reproduces V_P, Q, δ1, δ2, r, V and K, Q, |K − Q|, D, the value
  and the declaration by hex; ref48 read for (k) (K vs Q undecided on v4): Q closer, the returned K "farther", bounded
  against e′₀₈ (0.0106) and against D + |K − Q| (0.698); 85.5 s, of which ref48 82 s (6,283 evaluations/s, 2.4× slower
  than Part A's analytic rate) (`out/cmd/15`–`18b`, `state/smoke/`).
- **Projection under "settled and decided", six processes** (`out/projection_decided_sine.md`, `out/cmd/19`): ref48 on
  every drawn leaf at 2,048 panels, at the smoke's slower rate. **Expected (Part A's decided shares: batch 1 in the four
  10–60 strata, batches 1–2 in the two 60–10³ strata; 480 leaves): 3.79 h** (22.7 h in one process). **The worst the
  rule allows (every stratum to position 399, 2,400 leaves): 18.79 h.** The plan's backstop stops the run at 12 h of
  projected finish (divisor 6), which acts as a wall-clock cap.
- **Plan** `state/plan_sine-run.json` (`2eb5fc27…`): 42 commands in 7 stages, each `stop_on_fail` (`out/cmd/21`).
- **Pre-launch** (`out/cmd/22`–`23b`): scratch copy equal to its certification (5 OK); protected inputs re-hashed with the
  scratch copy, its certification and `leafcc_07d.py` added (62,054 files; every line of stop 1's listing present);
  worktree clean at `2fe8c438`; registry 135 runs, all finished; no Ray process; scripts' SHA-256 at
  `state/scripts_sha256_at_launch.txt` (367 files).
- **Not launched.** At 00:58–01:01Z another project's job started on this machine: `scripts/adiabatic_subtraction.py`
  in `/Users/ds283/Documents/Code/KYLoopTransport` (pid 17387, Python 3.14, ten multiprocessing workers at 65–85 % CPU
  each), load average 13.5 on 10 cores (`out/cmd/24`). The coordinator's word assumed the machine free for six
  processes; I stop and ask rather than add six processes to it. Launch command, on the word:
  `/Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python -B scripts/launch_sine.py sine-run state/plan_sine-run.json state/purpose_sine-run.txt state/scope_sine-run.txt`
  (from this records directory's paths, cwd the worktree).

- **Launched on the user's word** ("Launch now", beside the KYLoopTransport job; the 12 h backstop applies), relayed by
  the coordinator, who is putting deviations 10 and 11 to the user: every leaf record carries all three declaration
  verdicts (against e′₀₈, e′₀₈ + |K − Q|, D + |K − Q|) with their ratios, so the tables can be read under any of them; the
  top-up's "scored" (and ref48's reason (a)) used e′₀₈ as fixed in the rule. `out/cmd/28`: run
  `levin-phase-floor-08-sine-run-20261207T092949` at 09:29:49Z; sh pid 68796, driver (Python) pid 68800; first heartbeat
  09:29:50Z "capture-cap_1e-7_2_302 started". `out/cmd/29`, one check 5 s later: `running` 0/42, six capture jobs
  started, stderr and stdout empty; load average 14.6 (the other job's ten workers and mine).

#### Deviations after stop 1 (numbered on)

10. **"Scored" is decided on the declaration verdict against e′₀₈** (08's `budget_err`, which at 08's code already holds
    D + |K − Q|), not on the literal e′ + |K − Q| (which would count |K − Q| twice); the literal form and D + |K − Q| are
    reported beside it. K against Q is tabulated on every settled leaf. IMPLEMENTATION CHOICE.
11. **The ref48 rule's (k)**: Part A's (a) screen carried over to the K-against-Q verdict. IMPLEMENTATION CHOICE.
12. **v4 and ref48 split at the census-supplied knots** (the captured `kw["knots"]`, the census's list) in place of Part
    A's `call_knots`. STRUCTURALLY REQUIRED (the user).
13. **ref48 is read inside the leaf's own record** (one pass), not in a second pass as Part A did; the rule is the same.
    IMPLEMENTATION CHOICE.
14. **Captures for positions 0–399 taken up front** (every position the top-up can reach), and all checked before batch
    1. IMPLEMENTATION CHOICE.
15. **D is formed from the region's census `abserr`** (`_check_leaf`'s `residual` is `region.abserr`), not the own solve's
    (whose dict has none); the first smoke attempt failed on that (`out/cmd/18`) and its one leaf record was deleted
    before re-running (`out/cmd/18b`); the command record is kept. UNINTENDED DRIFT.
16. **A smoke run on one leaf beyond the drawable positions**, before the launch, in the session. IMPLEMENTATION CHOICE.
17. **`protected_sine.py` gained three inputs** (the scratch copy, its certification, `leafcc_07d.py`); the smoke capture
    read the scratch copy before it was hashed here; it equals its certification (`out/cmd/20`). UNINTENDED DRIFT.
18. **`out/cmd/23` failed** (process substitution under `sh`); re-run under `bash` as `23b`. UNINTENDED DRIFT.
19. **Projection:** ref48 costed on every drawn leaf at the smoke leaf's measured rate where slower than Part A's; the
    capture cost at 95 s + 1 s a unit per job; the checks at twice the census's solve wall. IMPLEMENTATION CHOICE.

### State handed on (stop 1)

Nothing running of mine; nothing registered; no lock; no Ray. Next, on the word: step 4 (captures at 08's code, then the
leaves in the seeded order), with the table's columns and the ref48 rule written to `state/` first.

### After the run (2026-12-07, on the coordinator's relay that the run had exited)

The coordinator asked for the following, and that I recommend nothing:

- every capture's check and every leaf's K/Q re-formation checked, each holding or a stop;
- scoring;
- the table as A2 at leaf level, with the columns fixed in `state/` before the run.

Because the user has not ruled on deviations 10 and 11, two things are tabulated side by side and not chosen between:

- the value returned against its declaration, under all three declarations: e′₀₈, the literal e′₀₈ + |K − Q|, and
  D + |K − Q|;
- K against Q, with and without the noise-floor screen.

- **The run:** `levin-phase-floor-08-sine-run-20261207T092949`, `done` 42/42, every command exit 0, stderr and stdout
  empty, 09:29:49Z–11:16:04Z (1 h 46 min, beside the KYLoopTransport job; projected 3.79 h on a free machine). Its pids
  answer no more (`out/cmd/30`, one check). Stages ended:
  - captures 09:36:28Z (longest job 153 s);
  - checks 09:41:11Z (282 s);
  - batch 1 10:43:11Z (3,720 s);
  - top-up 2 10:43:13Z: 192 leaves, the two 60–10³ strata;
  - batch 2 11:15:58Z (1,964 s);
  - top-up 3 11:16:00Z: nothing drawn. 1-4|60-1e3 had 6 scored of 144 (4.2 %) and 5-19|60-1e3 14 of 144 (9.7 %),
    both below 10 %;
  - batch 3: six empty jobs.
- **The checks (each a stop in `tables_sine.py` before it writes; all hold)** (`out/cmd/33c`, T4):
  - **Captures.** 2,064 units done, every call matched; 2,353 calls captured and matched; 2,353 check rows, one for
    every captured call. In every row, all of these are equal: the blob SHA; the replay against the census in all nine
    fields (value, abserr, converged, num_regions, max_depth, the three knot counts, knots_supplied); the knots SHA; the
    per-component reading (f[1] only).
  - **Leaves.** All 480 drawn leaves: no error; reproduction (V_P, Q, δ1, δ2, r, V), the K/Q re-formation (m, K, Q) and
    the census checks (|K − Q|, D, value, declared) all equal by hex. 480 / 0 in every field.
  - **noise48_min re-formed:** equal on the 471 leaves that record it. The 9 leaves whose v4 did not settle do not
    record it; for them it is formed here by the same expression.
  - **Every verdict re-formed** in exact Fractions from the records' hex values equals the one the leaf worker
    recorded: 0 differ.
- **Scored (the rule: settled, and decided against e′₀₈):** 207 of 480. All 480 settled. Final reference by rule: v4 26,
  ref48 442, ref48 inside `one_leaf` 9, v4 where ref48 moved at 2,048 3.
- **Tables:** `out/tables/tables_sine.md` (`18de186c…`) and `.json` (`310486741927…`), written by `out/cmd/33c`.
  - T0: the accounting.
  - T1: K against Q, settled, then scored; per stratum, by knot count, and pooled; without and with the screen.
  - T2: as fixed, on the scored leaves, with the other two forms beside.
  - T2-all: each form on every settled leaf.
  - T3: the f[0]/f[1] population and Part A″'s leaves regrouped.
  - T4: the checks and the walls.
- **Protected inputs after:** 62,054 files, EQUAL to `out/protected_before_run.txt`, both after the run (`out/cmd/31`,
  `32`) and after the tables, which read Part A″'s `a2_leaves.json` (`out/cmd/34`, `35`).
- **Scripts:** against `state/scripts_sha256_at_launch.txt` the only difference is the new `tables_sine.py`
  (`out/scripts_sha256_final.txt`, 368 files; `out/cmd/36`). No `__pycache__`.

#### Deviations after the run (numbered on)

20. **Tables added beyond the fixed columns, on the coordinator's instruction:**
    - T1's screened columns, for K against Q and for the value returned against the other;
    - T2-all (each declaration form on every settled leaf, not only on the leaves scored against e′₀₈);
    - T0's rule split into its four final-reference kinds.

    The fixed columns are all present. IMPLEMENTATION CHOICE.
21. **"With the noise-floor screen" for K against Q.** Deviation 11's screen (Part A's) is applied to the verdict on the
    final reference: a leaf is "at the noise floor" iff 2 noise48_min ≥ ||te_K| − |te_Q|| + 2 eps_final; otherwise its
    verdict is the 2-eps verdict.
    - For the 9 leaves whose v4 did not settle, noise48_min is formed from their v3 σ̂ by the run's expression.
    - The declaration's "at the noise floor" count (T0, T2-all) is noise48_min ≥ |decl − |te_v|| + eps_final, per form.

    IMPLEMENTATION CHOICE.
22. **`out/cmd/33` failed before writing** (it read `units_sine.json`'s units as a list; they are a dict by uid). Fixed
    and re-run as `33b`. UNINTENDED DRIFT.
23. **`33b`'s T0 counted every undecided leaf twice** in its "undecided" column; every other table and check was
    correct. The outputs are kept under `out/tables/superseded_33b/` with a README giving their SHA-256. Fixed and re-run
    as `33c`; the diff is T0's undecided column alone. UNINTENDED DRIFT.
24. **T3 regroups every Part A stratum**, the 20–59 and 60+ knot bands included, not only 1–4 and 5–19. IMPLEMENTATION
    CHOICE.

#### Observations not acted on (after the run)

- **The 60–10³ strata are mostly undecided because the reference is too coarse to judge the declaration.** Against e′₀₈:
  - 1-4|60-1e3: 138 of 144 undecided, 137 of them with eps/decl > 10³;
  - 5-19|60-1e3: 130 of 144, all with eps/decl > 10³;
  - median eps/e′₀₈ over those undecided: 6.6 × 10¹¹ and 9.2 × 10¹⁰.

  1-4|20-60's 5 undecided are at eps/decl ≈ 4 × 10¹⁰. Part A's f[0] analytic strata at 60–10³ were the same
  (5 and 11 of 144 bounded; T3).
- **Against e′₀₈ and e′₀₈ + |K − Q|: 207 bounded, 0 understates** on every settled leaf where decided. The largest decided
  |te|/decl is 0.224 against e′₀₈ (5-19|60-1e3#0029, 6 knots).
- **Against D + |K − Q|: 186 bounded, 12 understate, 282 undecided** on the settled leaves. The largest decided |te|/decl
  is 9.16 (1-4|60-1e3#0143, 3 knots). On the scored leaves the counts are 186 / 12 / 9.
- **K against Q (settled):** 64 K closer, 101 Q closer, 315 undecided. The screen moves one leaf to "at the noise floor"
  (1-4|60-1e3, 2–4 knots); no decided verdict changes.

### State handed on (after the run)

Nothing of mine is running. The run is ended (`done`). No lock was taken; no Ray. Nothing written in the worktree;
nothing committed.

## levin-phase-floor 08, Part A (prompt section 2): the trust check's blind spot, measured — log of the measuring agent

**Subject:** prompt 08 section 2 (2.1–2.7) as dispatched by the laptop orchestrator (orchestrator note section A.2),
with the orchestrator's three messages during the run (state/orchestrator_messages_08.md).
**Commit:** none; the records are committed by the orchestrator.
**Result: at section 2.7's planned stop. No section 8 condition was met.** Every replay at 07d's code reproduces its record
bit for bit (4,294 calls, 2,619 leaves). Table 3: on the carriers, three signals catch every understating leaf; on the
whole sample none does, and the best (SKS, the leaf re-solved on its knot intervals) catches 84 of 86. Table 4: four
variants built on SKS qualify (VKR, VKR5, VKD, VKDV); VCKR qualifies with 15 calls more unconverged; VN2R does not.
Nothing is recommended here: the user chooses at the stop.

Run on the Mac Studio (mps026298), Python 3.13.16, in the worktree `/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-b97e619`
detached at the dispatch SHA `b97e6198`, whose code is 07d's (`2e6fee05`; `AdaptiveLevin/levin_quadrature.py` `90e2cd3a…`,
`tools/filon_reference.py` `d37e633b…`; `git diff --stat 2e6fee05 HEAD -- AdaptiveLevin ComputeTargets LiouvilleGreen tools`
empty). Records: `/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/` (below `R/`). Started
2026-11-30T12:12:33Z (`state/started_utc.txt`); stopped 2026-12-01T02:40Z. Ray-free (no Ray process at any time); no lock;
no store opened but A3 v2's certified scratch copy, read only. At most six computing processes at any time except as
deviation 7 says.

### What shipped

All under `R/`; nothing written in the worktree or in any protected input (verification.md).
- **`scripts/`:**
  - 07d's census harness, byte for byte (273 files; `out/scripts_07d_census_sha256_source.txt`), its `prov.py` changed only
    in its tree, marked "prompt 08" (`out/diff_prov_08.txt`); 07d Part A′'s scripts in `from_07d_a2/` (39 files), diag5's
    driver, launcher, `refs_diag5.py` and the addendum's `ref48_add.py` in `from_07d_diag5/` and `from_07d_a2_addendum/`,
    refs7's reading scripts in `from_07d_refs7/`, all byte for byte (`out/scripts_*_sha256_source.txt`);
  - changed copies, each with its diff in `out/`: `run_08.py`, `launch_08.py` (diag5's; cwd the worktree), and
    `leafref_rb08.py`, `refs_feats_rb08.py`, `refs_inputs_rb08.py`, `refs_projection_rb08.py`, `plan_refs_rb08.py` (refs7's);
  - new: `prov08.py`, `rec08.sh`, `index_census_08.py`, `extract_leaves_08.py`, `knots_worker_08.py`, `capture_worker_08.py`,
    `plan_capture_08.py`, `a2_loader_08.py`, `leaf_bm_08.py`, `make_bm_spec_08.py`, `plan_bm_08.py`, `select_sample_08.py`,
    `select_rb_08.py`, `ref48_bm_08.py`, `plan_ref48_08.py`, `score_rb_08.py`, `make_variants_08.py`, `make_sids_08.py`,
    `plan_replay_08.py`, `replay_08.py`, `tables_bc_08.py`, `tables_bm_08.py`, `tables_bs_08.py`, `tables_extra_08.py`,
    `score_variants_08.py`, `protected_08.py`, `kept_08.py`; the variants `variants_08/levin_quadrature_<V>.py`.
- **`state/`:** `seeds_08.json` (written before any draw), `sample_bm_order.json` and `selection_rb.json` (saved before any
  solve), `columns_tables.md` (fixed before any variant), `rule_ref48_and_topup_08.md` (fixed before either was read),
  `variants_08.json`, every plan, purpose and scope, the leaf specs, `census_index.json.gz`, `leaves/` and `knots/` (per
  leaf, 16 workers), `captures/` (capture1, capturerb, capture2), `orchestrator_messages_08.md`, `superseded/`.
- **`out/`:** **`tables/`** `t1_bc`, `t2_bm`, `t2b_accounting`, `t3_bs`, `t4_variants`, `t5_cost` (`.md` and `.json`);
  `bc_trusted_leaves.npz`, `bc_calls.json`, `bm_leaves.json`; `bm/` (2,620 leaf records), `bm_ref48/` (1,464), `replays/`
  (7 codes x 4,294), `refs/` ((Rb) inputs, projection, 72 reading files, `rb_refs.json`), `variants/` (diffs),
  `projection_08.md`, `protected_after.txt`, `cmd/` and `commands.log`, each run's `*_results.json`.
- **Registered runs** (`var/runs/levin-phase-floor-08-*`), all `done`, every command exit 0:

  | run | what | wall |
  |---|---|---|
  | `knots-20261130T122501` | knot pass, 18,560 units | 16 m |
  | `capture1-20261130T124653` | 1,363 calls captured | 5 m |
  | `capturerb-20261130T130257` | 30 calls | 2 m |
  | `bm1-20261130T130632` | B-M batch 1 + carriers, 1,646 leaves | 1 h 18 m |
  | `rb08-20261130T142541` | (Rb) readings, 72 commands | 2 h 07 m |
  | `ref48a-20261130T163326` | 48-point pass, 638 leaves | 2 h 41 m |
  | `capture2-20261130T191547` | 988 calls | 5 m |
  | `bm2-20261130T192043` | B-M batch 2, 974 leaves | 48 m |
  | `replay-20261130T200953` | 07d's code + 6 variants x 4,294 calls | 2 h 54 m |
  | `ref48b-20261130T230511` | 48-point pass, 826 leaves | 3 h 28 m |

- `KEPT_ON_MAC_STUDIO.txt` (every pickle and every file over 2 MB, SHA-256 and size), `verification.md`, `issues.md`.

### What the region pickles hold (section 2.2's first question)

07d's 16 `regions_*.pkl` hold, per returned leaf of every call (group `regions`, analytic `other_regions`), 07d's census
worker's `_region_arrays_06g` and `_region_arrays_07`: span, depth, type, abserr, phase_err, delta1, delta2, r, declared
resolution, trusted, value, V_P, value kind, e′ (budget_err), the floor's parts, window and guard flags; and per call
`route_07a`, every solve's span, **V** and role/flags (so V of each returned leaf is read there, matched by span and the
`returned` flag: 3,740,141 of 3,740,141 found). **They do not hold the knots.** No census replay with a leaf instrument
was needed for them: the knots were read by a capture-only pass (deviation 3), projected (27 min) and run registered
(16 min).

### The tables

#### Table 1 — B-C (`out/tables/t1_bc.md`)

- **2,021,782 trusted Levin leaves in 211,579 calls** (both rtols). Knot pass: 0 units in error, 0 unmatched, 0 leaves
  not reached. Group calls are read by production_edges on every call; analytic calls by Part A′'s analytic reader
  where it reads (cosine components) and **unread** where it cannot (the three-Bessel sine component): 272,609 leaves.
- **Group leaves by knots** (1e-7 / 1e-8): 0: 2,483 / 2,547; 1–4: 170,038 / 170,415; 5–19: 359,683 / 362,178; 20–59:
  136,960 / 131,055; **60+: 69,829 / 71,632**. No analytic leaf has 20 or more knots read.
- **Calls whose trusted Levin leaves of a band declare ≥ 0.9 of the call's abserr:** 20–59 knots 2,350 / 1,987; 60+
  1,428 / 1,298; 5–19 1,386 / 1,360.

#### Table 2 — B-M (`out/tables/t2_bm.md`; accounting `out/tables/t2b_accounting.md`)

- **Drawn:** 27 non-empty strata (knot band x kind x V/π band below 10³; the unread band its own), 48 a stratum (batch 1),
  and positions 48–143 in the 11 strata below 40 scored (batch 2); 2,270 sample leaves, plus 350 carrier leaves (every
  trusted Levin leaf of V/π < 10³ of the carrier calls at both rtols) and 07c's control leaf k22. 2,620 records in all.
- **Reproduced 2,619 of 2,619 07d leaves** (V_P, Q, δ1, δ2, r and V equal to the census by hex); the 07c leaf is measured
  without the check. Two leaves failed after reproducing, in the reference's v3 σ̂ least squares (`chebfit` SVD), not in
  any Levin solve: `0|g|60-1e3#133` (0 knots, V/π 654) and `unread|a|60-1e3#113` (unread, V/π 953).
- **Scored 1,414** (settled and the verdict of Q against e′ decided): **86 understate, 1,328 bounded**. Strata below 40
  scored, and why (t2b section 1): `0|g|20-60` (66 drawn, exhausted, 0 scored), `0|g|60-1e3` (140, exhausted, 0),
  `0|a|60-1e3` (6 of 144), `1-4|a|60-1e3` (5), `1-4|g|60-1e3` (14), `5-19|a|60-1e3` (11), `unread|a|60-1e3` (7): in each,
  nearly every unscored leaf is undecided with eps/e′ above 10, most above 10³ (the reference's own noise, not the
  leaf's error, decides). `1-4|g|60-1e3`'s scored share, 14/144 = 0.097, is below the rule's 10 %, so no batch 3 was
  drawn anywhere.
- **Where the understating leaves are:** 60+|g|60–1e3 50 (of 97 scored), carriers 16, 20–59|g|60–1e3 9, 60+|g|20–60 5,
  1–4|g|10–20 2, 5–19|g|60–1e3 2, 20–59|g|20–60 1, 0|a|60–1e3 1. Largest |te_Q|/e′ 27.6 (the analytic leaf below), else
  15.0 (12977 #3's carrying leaf).
- **The mechanism** (86 understating against 1,328 bounded, medians):
  - **the error is shared:** te_P, te_H, te_Q of one sign on 86/86 (bounded 35 %); the shared part s is 1.6 δ1
    (bounded 0.04 δ1);
  - **order:** the quarters at N − 8, N + 8, 2N leave |te_Q| at 0.99, 0.67, 0.19 of itself (bounded 1.32, 0.92, 0.80);
  - **knots:** the leaf re-solved on its knot intervals leaves 8.3 × 10⁻⁵ of |te_Q| (production route) and 3.0 × 10⁻⁴
    (Levin forced); groups of 8 intervals 0.067; **the split at the knot nearest the midpoint (07d's K) 1.00**; composite
    CC₉₃ on the intervals 8.3 × 10⁻⁵ (bounded: 0.72, 0.20, 3.1, 2.2, 0.92);
  - **another method on the whole leaf:** CC₉₃ and CC₁₈₅ do not resolve these leaves (V/π median 122);
  - **the value closest** (V_P, Q, CC₉₃): understating V_P 58, Q 25, CC₉₃ 1, undecided 2; bounded Q 520, V_P 83, CC₉₃ 36,
    undecided 689. V_P against Q: understating V_P 59 / Q 26; bounded Q 849 / V_P 99.
  - So the shared error is the collocation's failure to resolve the amplitudes' piecewise structure at the table knots:
    it moves with the order (partly), vanishes when the leaf is solved between its knots, and does not move when the
    leaf is halved at a knot.
- **The 48-point passes** (two registered runs, 1,464 leaves): of 1,464, 205 moved undecided → bounded, 4 undecided →
  understates, 5 understates → undecided, 1 understates → bounded, 72 confirmed understating, 1,154 stayed undecided;
  23 were "moving at 2,048" and kept v4 (each leaf's v4 verdict is kept beside its final one, `verdict_Q_v4`).
  **The batch-1 misses:** `0|a|60-1e3#020` (analytic, 0 knots) is bounded on ref48 (|te_Q|/e′ 0.13; it understated at 5.6
  on v4); `1-4|g|60-1e3#029` (3 knots) is undecided on ref48 (0.95, eps/e′ 1.47; 51.5 on v4).

#### Table 3 — B-S (`out/tables/t3_bs.md`)

On 1,414 scored leaves (86 understating, 1,328 bounded); a signal refuses where signal/D > 1 (D = e′); qualified = refuses
every understating leaf:

| signal | detects | false refusals | carriers | qualified |
|---|---|---|---|---|
| SK1 (any knot) | 85/86 | 1,068/1,328 | 16/16 | no |
| SK20 / SK60 / SK80 | 81 / 71 / 63 | 362 / 142 / 79 | 16 / 16 / 15 | no |
| SN32 (Q at N + 8) | 45 | 30 | 7 | no |
| SN48 (Q at 2N) | 68 | 10 | 12 | no |
| SX185 (CC₁₈₅) | 83 | 271 | 16 | no |
| **SKS** (re-solve on the knot intervals) | **84** | **11** | **16/16** | no |
| SCK (composite CC₉₃ on the knot intervals) | 84 | 54 | 16/16 | no |

- **None qualifies on the whole sample** (section 2.4: "if none qualifies, say so, with the best"): the best is SKS. Its
  two misses: `0|a|60-1e3#139` (analytic, 0 knots, V/π 327: no knot signal can be formed; |te_Q|/e′ 27.6 on v4, eps/e′
  22.9, its ref48 moving at 2,048; V_P, the halves, Q and every order agree to ~10⁻²⁷ against a claimed error of
  5.6 × 10⁻²⁴ — consistent with a reference failure, not shown) and `20-59|g|60-1e3#143` (24 knots, V/π 131, |te_Q|/e′
  1.011 on ref48, SKS ratio 0.978).
- **The smallest ratio among SKS's detections**: 1.0045 on `60+|g|20-60#014` (98 knots, V/π 55, |te_Q|/e′ 1.0043 on
  its reference: a leaf that barely understates, and K is close to the truth, so |K − Q| ≈ |te_Q|); next 1.021 and
  1.083. The smallest ratio over all understating leaves is 0.978 (the miss above).
- **On the carriers every one of SKS, SCK, SK1–SK60, SX185 detects 16/16**, so section 8's "no signal qualifies on the
  carriers" is not met.
- **Value choices** (declaration unchanged): returning K makes 84 understating leaves bounded and 6 bounded leaves
  understate (of 1,153 with K); V_P 31 and 88; CC₉₃ 1 and 461.

#### Table 4 — the variants (`out/tables/t4_variants.md`)

The variants (`state/variants_08.json`, diffs `out/variants/`), each 07d's module with marked blocks: knots arrive through a
new keyword `knots=None` of `adaptive_levin_sincos` (prompt section 1); on a trusted Levin leaf the signal is formed after
07d's test and rate rules; VKR refuse on SKS (any knot); VKR5 refuse on SKS (5+ knots); VKD declare D + |K − Q|; VKDV the
same and return K; VCKR refuse on SCK; VN2R refuse on SN48 (no knots). On calls whose knots cannot be read (1,760 of 3,499
analytic calls) the knot variants behave as 07d's code, counted.

| code | honest | dishonest | unconverged | conv lost / gained (4,294 calls) | qualifies |
|---|---|---|---|---|---|
| 07d's code | 480 | 12 | 1 | – | – |
| VKR, VKR5, VKD, VKDV | 492 | 0 | 1 | 0 / 0 | yes |
| VCKR | 478 | 0 | 15 | 16 / 0 | yes |
| VN2R | 488 | 4 | 1 | 0 / 0 | no (R2-28 at both rtols, 1.10) |

- 493 scored referenced calls: Part A′'s sets (Ra 60, Rt 60, regression 295, R2-28 4), refs7's seven at both rtols (14),
  (Rb) 30 at both rtols (60). At 07d's code the 12 dishonest are R2-28 (4, 1.10), refs7's six (the five 07d
  understates on at their census rtol, and 37337 #1 at 1e-7 too, 1.12) and (Rb)'s `h-1e-*-2-21710 #3` (1.10, both rtols); under the four SKS variants all are honest.
- **The carriers under each variant** (ratio |v − ref| / abserr): R2-28 0.0285 (VKR, VKR5), 0.515 (VKD), 0.00017 (VKDV),
  0.028 (VCKR), 1.10 (VN2R); refs7's calls 5 × 10⁻⁷–0.097 under VKR; the 07c control honest everywhere.
- **Leaf-level false refusals** (t2b section 4): VKR 11 bounded leaves of 1,328 (signal/D 1.01–1.88), VKR5 2, VCKR 54
  (signal/D up to 6 × 10⁷), VN2R 10; VKD/VKDV refuse nothing and multiply D on 1,068 bounded leaves by a median 1.022
  (90th percentile 1.38, max 2.88).

#### Table 5 — cost (`out/tables/t5_cost.md`), against 07d's code, over the 4,294 replayed calls

| variant | group calls: regions / solves / wall | analytic: wall | extra solves (g) | refusals or re-declarations (g) |
|---|---|---|---|---|
| VKR | 1.144 / 1.146 / 2.50 | 1.036 | 714,554 | 3,692 refusals of 29,163 checks |
| VKR5 | 1.094 / 1.096 / 2.32 | 1.018 | 685,326 | 2,040 of 21,295 |
| VKD | 1.004 / 1.004 / 2.21 | 1.029 | 668,949 | 26,179 re-declared |
| VKDV | 1.004 / 1.004 / 2.21 | 1.033 | 668,949 | 26,179 re-declared, values changed |
| VCKR | 2.017 / 2.033 / 5.80 | 1.118 | 852,194 | 33,249 of 50,761 |
| VN2R | 1.057 / 1.057 / 1.57 | 1.177 | 112,272 | 1,101 of 28,068 |

(Solves counted by 07d's own counter exclude the signal's: the extra solves are the `num_08_extra_solves` column.)

### Predictions and verdicts

Section 2 states no numerical prediction. The stop conditions of section 8 that apply to Part A:
- **a replay at 07d's code that does not reproduce: not met** — 4,294 of 4,294 calls (4,220 against Part A′'s V93T10
  records in `replay` and every returned leaf; 74 against 07d's census in value, abserr, converged, num_regions,
  max_depth) and 2,619 of 2,619 leaves (V_P, Q, δ1, δ2, r, V against the census arrays).
- **the projection beyond 36 hours: not met** — about 8 h projected first (out/projection_08.md), 12 h and 16 h on the two
  additions, each reported before it ran; 14.4 h taken.
- **no signal qualifies on the carriers: not met** — SKS, SCK and others detect 16/16.

### Deviations from the prompt and the brief

1. **07d's census harness copied whole into `scripts/`, its `prov.py` changed in its tree** (the census's tree `80804e7` is
   removed; the worker checks the tree's HEAD). **STRUCTURALLY REQUIRED.**
2. **My provenance module is `prov08.py`,** not `prov.py` (the harness's name); the checkpoint index was re-run after the
   rename (v1 in `state/superseded/`). Part A′'s scripts, which import their own `prov`, are loaded by `a2_loader_08.py`
   (Part A′'s `prov` in `sys.modules` for their import only). **STRUCTURALLY REQUIRED.**
3. **Knots and integrands come from capture-only passes:** each unit rebuilt as 07d's census worker does it, its compute
   run with `adaptive_levin_sincos` replaced by a stub that solves nothing; every call's span, label and atol, and the
   number of calls, matched to 07d's census (all 18,560 units and all 2,381 captured calls matched). A capture proves no
   value: every leaf and call taken from one is reproduced against the census before anything is read. A full census
   replay would have cost about 22 h. **IMPLEMENTATION CHOICE.**
4. **Every command's cwd is the worktree** (the brief); diag5's driver ran its jobs in the records directory, so
   `run_08.py` and `launch_08.py` are copies changed only there. **STRUCTURALLY REQUIRED.**
5. **`py_compile` wrote a `__pycache__` into `R/scripts/`** (five `.pyc`, my own scripts); removed at once. Nothing was
   written in the worktree. **UNINTENDED DRIFT.**
6. **The knot smoke v1 chose units with no calls** (`state/superseded/`); v2 used units with calls. **UNINTENDED DRIFT.**
7. **The cost probe ran unregistered and one worker passed ten minutes.** 13 leaves (out of 14) took 1–23 s; the sixth
   worker held 07c's control leaf k22 (ref48, 21 min in diag5) and its 0|a leaf; I stopped it by pid at 10 min
   (`out/cmd/11-probe-w5.txt`, exit 143, nothing written for it). k22 was then measured in the registered B-M run
   (1,307 s). The orchestrator: log it so, and register from the start anything that could pass ten minutes.
   **UNINTENDED DRIFT.**
8. **The probe's 13 leaves were read (v4) before the projection was reported**, to cost the B-M step; they sit in
   `state/probe/` and are not in any table (the same leaves were re-measured in the registered runs). **IMPLEMENTATION CHOICE.**
9. **refs7's scripts copied with a fault refs7 recorded** (a comment inside a call; three title lines): found by an `ast`
   parse before anything ran, fixed by moving the marker. **UNINTENDED DRIFT.**
10. **(Rb)'s plan backstop raised by hand** from refs7's 7,200 s to 14,400 s (the projection was 8,688 s; the original
    plan is in `state/superseded/`). **IMPLEMENTATION CHOICE.**
11. **The 48-point rule where v4 is undecided:** batch 1 read ref48 only where v4 did not settle (diag5's `one_leaf`); the
    prompt asks for it where v4 is undecided, so a second pass was fixed (state/rule_ref48_and_topup_08.md section 1) and
    run on both batches. It also re-read every understating leaf to confirm it (v4 can understate its own error).
    The rule's screen for leaves ref48 cannot decide excluded none (v4's eps on those leaves is set by its change term,
    not its noise). **STRUCTURALLY REQUIRED** (the prompt) / **IMPLEMENTATION CHOICE** (the confirmation and the screen).
12. **The top-up stops short of "exhausted":** batch 2 (96 more) in strata below 40, batch 3 only where 400 draws could
    plausibly reach 40 (scored share ≥ 10 %); none qualified (the nearest 9.7 %). Seven strata end below 40, two of them
    exhausted. **IMPLEMENTATION CHOICE.**
13. **Strata:** the unread knot band is a stratum of its own (analytic sine components); call kind is group/analytic;
    both rtols are pooled in a stratum. **IMPLEMENTATION CHOICE.**
14. **D is e′** (`budget_err`, what enters the call's abserr), as diag5; the trust declaration max(abserr, δ1)/(1 − r) is
    recorded beside it. **IMPLEMENTATION CHOICE.**
15. **The carriers' leaves** are every trusted Levin leaf of V/π < 10³ of the carrier calls at both rtols (350), with
    diag5's carrying leaves among them; 07c's control leaf k22 is measured at 07d's module without the census check (it
    is not a leaf of 07d's census). R:a:W2-0-12977-5's 59.4π region is not a returned trusted leaf at 07d's code (refused
    at 10π) and is represented by the call's leaves and the call. **STRUCTURALLY REQUIRED.**
16. **The signals and variants were chosen on batch 1 and the carriers,** before batch 2 and the second 48-point pass
    were read; table 3 is re-scored on everything. **IMPLEMENTATION CHOICE.**
17. **The variants' signal solves call `_adaptive_levin_subregion` directly** (07d's own solve counters untouched; the
    extra solves counted in `num_08_extra_solves`). **IMPLEMENTATION CHOICE.**
18. **Faults of my scripts, each caught before its output was used:** the batch-2 spec v1 walked every stratum and stopped
    at an uncaptured call; the replay plan v1 named a placeholder variant; `replay_08.py` v1 read hex rtol/atol as floats
    and v2 named `cap:` outputs by a path; `score_variants_08.py` v1/v2 read hex counts and walls as numbers, v3 printed
    zero convergence changes as "–". Every superseded output is in `state/superseded/`. **UNINTENDED DRIFT.**
19. **Table 2's v1 and v2** (before the 48-point passes) are kept in `state/superseded/`; the final tables are v3.
    **IMPLEMENTATION CHOICE.**

### Verification performed

See `verification.md`: the protected inputs (4,391 files, 0 differ), the worktree and main checkout, the registry, Ray,
the replays, the leaf reproductions, the module SHA-256 in every leaf and replay record, the exact arithmetic.

### Observations not acted on

1. On the four SKS variants, every scored referenced call is honest, including (Rb)'s one dishonest call at 07d's code.
2. VCKR's false refusals reach signal/D 6 × 10⁷: composite CC₉₃ on knot intervals is wrong by many orders on some leaves
   (high V between knots).
3. Analytic calls: 1,760 of 3,499 replayed carry no readable knots (`[07d-knot-readers-miss-the-three-bessel-sine-component]`).
4. Leaf references at V/π ≥ 60 on analytic and 0–4-knot strata are mostly at their own noise floor (eps/e′ ≫ 1): those
   strata cannot be scored by v4 or ref48.
5. `out/commands.log` grows with the readings' monitor lines (3.4 MB).

### State handed on

No process of mine is running; no lock; no Ray. The worktree is clean at `b97e6198`; the main checkout clean at
`28ebaf07`. Nothing is copied to the laptop. The registry holds 127 runs, all finished (117 before; 10 mine).

## levin-phase-floor 08, Part A″ (prompt §9.2.4): the hybrid scored, with every analytic component's knots — log of the measuring agent

**Subject:** prompt 08 §9.2.4 (items 1–5), as dispatched by the laptop orchestrator (time marker 2026-12-01T11:28:34Z).
**Commit:** none; the records are committed by the orchestrator.
**Result: at §9.2.4 item 5's planned stop. No stop condition was met.** On all 2,534 calls Part A's reader read (795
group, 1,739 analytic), the extended reader's knot list equals Part A's value for value. It also reads the other 1,760
analytic calls (the Y calls' sine component), none over 19 knots. VKD and VKDV reproduce Part A's records bit for bit on
all 2,534 calls compared. On Part A's 493 scored calls, VKD, VKDV, VKDH5, VKDH20 and VKDH60 are each 492 honest / 0
dishonest / 1 unconverged, change no call's convergence, and qualify. They differ in accuracy (table A2). Nothing is
recommended here: the user chooses T (or VKD, or VKDV).

Run on the Mac Studio (mps026298), Python 3.13.16, in the worktree `/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-6afe63f`,
detached at the dispatch SHA `6afe63f6`, whose code is 07d's (`2e6fee05`; `AdaptiveLevin/levin_quadrature.py` `90e2cd3a…`,
`tools/filon_reference.py` `d37e633b…`; `git diff --stat 2e6fee05 HEAD -- AdaptiveLevin ComputeTargets LiouvilleGreen tools`
empty). Records: `/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement-add/` (below, `R/`).
Started 2026-12-01T11:32:27Z (`state/started_utc.txt`); stopped 2026-12-01T13:40Z. Ray-free (no Ray process at any time);
no lock; no store opened. At most six computing processes at any time.

### What shipped

All under `R/`; nothing written in the worktree, in Part A's records or in any other protected input (verification.md).
- **`scripts/`:**
  - copied from Part A's records byte for byte (`out/scripts_partA_sha256_source.txt`): `a2_loader_08.py`,
    `variant_loader.py`, `harness.py` (07d's census harness: the capture pickles name the module `harness`), the
    directory `from_07d_a2/` (07d Part A′'s scripts, among them `leafref_v4.py` with Part A's reader `call_knots` and
    `replay_07d.py`), and, kept for reference but not run, `make_variants_08.py`, `plan_replay_08.py`,
    `score_variants_08.py`;
  - copied and changed only where marked "prompt 08 addendum", each with its diff in `out/`: `prov_add.py` (from
    `prov08.py`), `replay_add.py` (from `replay_08.py`), `run_add.py` (from `run_08.py`), `launch_add.py` (from
    `launch_08.py`), `rec_add.sh` (from `rec08.sh`);
  - new: `knots_add.py` (the extended reader; Part A's function text inside, diff in `out/diff_call_knots_add.txt`),
    `knots_pass_add.py`, `knots_table_add.py`, `make_variants_add.py`, `ast_check_add.py`, `plan_add.py`,
    `score_add.py`, `a2_leaves_add.py`, `protected_add.py`, `kept_add.py`; the hybrids `variants_add/levin_quadrature_VKDH{5,20,60}.py`.
- **`state/`:** `columns_tables_add.md` (fixed before any variant ran), `variants_add.json`, the two plans, their
  purposes and scopes, `knots/` (4,294 records, one per call), `knots_lists_add.json` (every call's list: count and
  SHA-256), `protected_before.tsv` and `protected_after.tsv`, `smoke/` (the smoke tests' inputs and outputs, in no
  table), `fn_call_knots_*.txt` (the two functions' text, for the diff).
- **`out/`:** `projection_add.md` (written before any run); **`tables/`**: `knots_add.md`, `a1_honesty.{md,json}`,
  `a2_accuracy.{md,json}`, `a2_leaves.{md,json}`, `a3_new_analytic.md`, `a4_cost.md`, `calls_add.json` (every call
  under every code); `variants/` (each hybrid's diff against VKDV, `ast_check_add.txt`); `replays/` (5 codes × 4,294);
  `cmd/` and `commands.log`; the runs' `*_results.json`.
- **Registered runs** (`var/runs/levin-phase-floor-08-add-*`), both `done`, every command exit 0:

  | run | what | wall |
  |---|---|---|
  | `add-knots-20261201T113824` | the knot pass, 4,294 calls, six parts | 7 s |
  | `add-replay-20261201T114203` | VKD, VKDV, VKDH5, VKDH20, VKDH60 × 4,294 calls, a stage a code, six parts | 1 h 51 m (projected 3.10 h) |

- `KEPT_ON_MAC_STUDIO.txt`, `verification.md`, `issues.md`.

### The tables

#### The knots (§9.2.4 item 1; `out/tables/knots_add.md`)

- **Group calls:** 795, all read by `production_edges` (unchanged); 2 have 5–19 knots inside the span, 4 have 20–59,
  and 789 have 60 or more.
- **Analytic calls:** 3,499. Part A read 1,739 (the J calls: amplitude in `f[0]`, `f[1]` is `lambda x: 0.0`); the new
  reader's list equals Part A's on all 1,739. It also reads the other **1,760** (the Y calls: `f[0]` is
  `lambda x: 0.0`, and `f[1]` is `lambda x: -Levin_f(x)`, whose closure holds `Levin_f`, whose own closure holds the
  amplitude objects). The newly read calls carry 0 knots (972 calls), 1–4 (160) or 5–19 (628); **no analytic call has
  20 or more knots inside its span** (the J calls likewise: 1,001 / 146 / 592).
- Per component: J calls f[0] direct and f[1] no closure (1,739); Y calls f[0] no closure and f[1] via `Levin_f`
  (1,760). No call has two readable components, so the union of the components' lists is the one component's list.

#### A1, honesty (`out/tables/a1_honesty.md`)

Part A's scored set, 493 calls (the rule over this addendum's codes gives the same 493: none enter, none leave).

| code | honest | dishonest | unconverged | conv lost / gained (4,294) | touched | qualifies |
|---|---|---|---|---|---|---|
| tree (07d's) | 480 | 12 | 1 | – | – | – |
| VKD | 492 | 0 | 1 | 0 / 0 | 812 | yes |
| VKDV | 492 | 0 | 1 | 0 / 0 | 1,244 | yes |
| VKDH5 | 492 | 0 | 1 | 0 / 0 | 970 | yes |
| VKDH20 | 492 | 0 | 1 | 0 / 0 | 812 | yes |
| VKDH60 | 492 | 0 | 1 | 0 / 0 | 812 | yes |
| VKD(A), VKDV(A) (Part A's) | 492 | 0 | 1 | 0 / 0 | 770 / 968 | yes |

- **Every carrier is honest under every code**; the largest carrier ratio under a hybrid is 0.00866 (R2-28 at both
  rtols under VKDH60; VKD 0.515, VKDV 0.000168, VKDH5 0.000132, VKDH20 0.00013). By set, every code is Ra 60/0/0, Rb
  60/0/0, Rt 60/0/0, refs7 14/0/0, regression 294/0/1, R2-28 4/0/0.
- **The largest |v − ref| / abserr on the scored set is 0.888 under every code** (`d:h-1e-7-1-35390|a15`, an analytic
  call no code changes).

#### A2, accuracy (`out/tables/a2_accuracy.md`, `a2_leaves.md`)

**Calls** (493 scored; same value / closer / farther / undecided, decided beyond 2 spread):

| code | against VKD: all | g (353) | a (140) | median e/e_VKD | against VKDV: all | median e/e_VKDV | > 10× the better of VKD, VKDV |
|---|---|---|---|---|---|---|---|
| tree | 472/1/19/1 | 332/1/19/1 | 140/0/0/0 | 56 | 140/103/242/8 | 6 | 158 |
| VKD | – | – | – | – | 140/106/239/8 | 5.89 | 153 |
| VKDV | 140/239/106/8 | 17/234/99/3 | 123/5/7/5 | 0.17 | – | – | 27 |
| VKDH5 | 153/247/90/3 | 17/245/88/3 | 136/2/2/0 | 0.23 | 170/148/109/66 | 0.97 | **13** |
| VKDH20 | 159/227/101/6 | 19/227/101/6 | 140/0/0/0 | 0.513 | 149/148/177/19 | 1 | 49 |
| VKDH60 | 233/130/85/45 | 93/130/85/45 | 140/0/0/0 | 0.987 | 140/110/230/13 | 2.19 | 113 |

- The calls more than 10× farther than the better of VKD and VKDV are listed per code in `a2_accuracy.md`. The largest
  such factor: VKDV 3,120 (`d:h-1e-7-2-36958|a19`, an analytic call, at 0.0049 of its abserr), then 142 (`R:a:R1-x015-7`);
  VKDH5 73.3 (`R:a:v01`, 0.00064 of its abserr); VKDH20 350 (`R:a:R2-22`, 0.00024); VKDH60 6,280 (`h-1e-7-0-33699|g4`,
  0.0062 of its abserr, where VKD returns the same value). Every listed call is honest under its code.
- **Leaves** (Part A's B-M leaves with a settled reference and a K: 1,440 sample, 350 carrier; the K-against-Q counts
  pooled equal the orchestrator's `k_vs_q_leaves.out` band by band). K closer / Q closer, sample (carriers): 1 knot 3 / 5
  (6 / 4); 2–4 11 / 26 (4 / 7); 5–19 45 / 20 (10 / 16); 20–59 84 / 18 (17 / 5); 60+ 185 / 0 (20 / 0).
  The value each code returns, closer / farther than the other value, sample: VKDV 328 / 69, **VKDH5 345 / 52**, VKDH20
  320 / 77, VKDH60 254 / 143, VKD 69 / 328. Against VKDV's declaration e′ + |K − Q|, no code's returned value
  understates on any decided leaf; the largest |te|/decl on the sample is VKDV 0.95, VKDH5, VKDH20 and VKDH60 0.743, VKD
  0.92; on the carriers VKDV 0.561, the hybrids 0.442, VKD 0.937.
- Excluded at leaf level: 589 sample leaves with 0 knots and **238 unread** (the Y calls' leaves, read by Part A's
  reader as nothing: Part A's B-M has no K for them), 1 not settled, 2 in error.

#### A3, the newly knotted analytic calls (`out/tables/a3_new_analytic.md`)

Of the 1,760, all are now given knots (none unread). 318 calls hold a trusted Levin leaf over a knot: 414 checks, each
redeclared, 1,788 extra solves under every code. Values changed: VKDV 414 leaves, VKDH5 90, VKDH20 and VKDH60 0 (no
leaf there has 20 knots). Calls touched against 07d's: VKD 42, VKDV 276, VKDH5 117, VKDH20 and VKDH60 42. **No
convergence change.** abserr on touched calls: at most 1.01× 07d's. 82 of the 1,760 are in the scored set: 82 honest
under every code.

#### A4, cost (`out/tables/a4_cost.md`)

Against 07d's code (Part A's tree walls, same host, another session): group calls regions 1.0041 and solves 1.0041 under
every code; wall VKD 2.210, VKDV 2.207, VKDH5 2.240, VKDH20 2.206, VKDH60 2.207. Analytic wall 1.054–1.066. All calls
1.918–1.946. The extra solves are the same under every code (672,377), since every code forms K on the same leaves. The
two sessions' walls compare: on the 2,534 calls reproduced, this addendum's walls are 1.002 (VKD) and 1.001 (VKDV) of
Part A's.

### Predictions and verdicts

§9.2.4 states no numerical prediction. Its stops, and §8's that apply:
- **A reproduction of VKD or VKDV that differs from Part A's record: not met.** VKD 2,534 equal / 0 differ, VKDV 2,534 /
  0 (`replay`, `extra_08`, the three solve counts, `n_knots`, `knots_supplied`, every returned leaf, `equals_record`,
  `keys_differing_from_record`), the remaining 1,760 not compared, as the prompt says. Both stages were `stop_on_fail` and
  ran before any hybrid.
- **The extended reader's list differing from Part A's reader's on a call Part A read: not met.** 2,534 of 2,534 equal by
  hex.
- **A projection beyond 12 hours: not met.** 3.10 h projected for the replay before it ran (`out/projection_add.md`); 1 h
  51 m taken.
- §8, "a replay at 07d's code that does not reproduce": 07d's code is not replayed here (deviation 6); its records are
  Part A's, which reproduced.

### Deviations from the prompt and the brief

1. **Part A's worktree (`SecondaryGWKit-lpf08-b97e619`) no longer exists,** and Part A's provenance, driver, launcher and
   recorder name it and Part A's records directory. They are copied and changed only in those paths (`prov_add.py`,
   `run_add.py`, `launch_add.py`, `rec_add.sh`; diffs in `out/`). **STRUCTURALLY REQUIRED.**
2. **`harness.py` copied** (07d's census harness, byte for byte; it is the same file as `from_07d_a2/harness.py`). The
   capture pickles name the module `harness`, which Part A's replay found beside its scripts. The first knot smoke test
   failed on it (`out/cmd/02-knots-smoke-v1-failed.txt`, nothing written) before the copy. **UNINTENDED DRIFT.**
3. **`rec_add.sh` was first made by a `sed` whose pattern failed.** It left an empty file, and my copy of `rec08.sh` had
   already been removed. It was rewritten by hand from Part A's text, with the one changed line marked (diff
   `out/diff_rec_add.txt`). Nothing else was affected. **UNINTENDED DRIFT.**
4. **The extended reader is a new module, `knots_add.py`,** holding Part A's `call_knots` text inside a loop over the
   components, rather than `leafref_v4.py` edited in place. That file is loaded beside Part A′'s own `prov` by
   `a2_loader_08`, and a copy outside `from_07d_a2/` would not import. The changed and new lines are marked; the loop's
   body is Part A's statements re-indented one level (the `objs` line is wrapped once), which a line-by-line marker
   cannot show; `out/diff_call_knots_add.txt` shows the two functions side by side. **IMPLEMENTATION CHOICE.**
5. **Several readable components:** the call's knots are the union of the components' lists, and `n_tables` is the
   largest component's count. No call has two readable components (knots table), so neither choice acts on any call
   here. **IMPLEMENTATION CHOICE.**
6. **07d's code (`tree`) is not re-run.** It takes no knots, so Part A's tree records, which reproduced 07d's census,
   are its records here. **IMPLEMENTATION CHOICE.**
7. **VKD and VKDV are Part A's own files,** read in place (path and SHA-256 checked against Part A's
   `variants_08.json`), not copies. **IMPLEMENTATION CHOICE.**
8. **The reproduction is checked inside the replay** (`replay_add.py` compares each eligible call with Part A's
   record and exits 3 on a difference), and the VKD and VKDV stages are `stop_on_fail`, run before the hybrids.
   **IMPLEMENTATION CHOICE.**
9. **The scored set is Part A's 493,** fixed in the columns before the runs. The rule applied over this addendum's codes
   gives the same 493. **IMPLEMENTATION CHOICE.**
10. **Kinds:** g / a by the label, as Part A; a split into a-read and a-new by Part A's VKDV record's
    `knots_supplied`. **IMPLEMENTATION CHOICE.**
11. **A2 at leaf level excludes the 238 unread sample leaves** (the Y calls'). Part A's B-M records hold no K for them,
    and forming one needs leaf solves that §9.2.4 does not ask for. They are counted, and an issue is proposed.
    **IMPLEMENTATION CHOICE.**
12. **Short steps ran unregistered under `rec_add.sh`,** each well under ten minutes: the protected snapshots (11 s each),
    the plans, the variant build and AST check, the knot table, the scoring (12 s) and the leaf table (1 s). Smoke tests:
    the knot pass on 25 calls and the replay on 25 calls at VKDV and VKDH5 (two processes, about 2 min), into
    `state/smoke/`, in no table. The scoring was named in the projection as unregistered if below ten minutes.
    **IMPLEMENTATION CHOICE.**
13. **The first `ray-processes` check ran inside a compound shell command** that named `/tmp/ray-sgk`, so it listed that
    shell and its pipe (as `CLAUDE.md` warns). Re-run as a command of its own, it lists nothing. **UNINTENDED DRIFT.**

### Verification performed

See `verification.md`: Part A's records, its run directories, 07d Part A′'s V93T10 records and A3 v2's scratch copy,
unchanged (39,551 files, before and after); the worktree clean at `6afe63f6`; the main checkout clean at `28ebaf07`;
no Ray process; the module SHA-256s; the variants' AST check; the reproduction; the knot lists.

### Observations not acted on

1. **VKDH20 and VKDH60 return Q on every analytic leaf** (no analytic call spans 20 knots). On the analytic calls they
   equal VKD in value and declaration. VKDH5 returns K on analytic leaves of 5–19 knots (190 leaves).
2. **Knots on the Y calls move VKDV's value away from the reference on a few analytic calls.** Against VKDV(A) (Part A's,
   no knots there), this addendum's VKDV is farther on 6 scored analytic calls and closer on none (3 undecided). All are
   honest: e.g. `R:a:R2-01` 0.0234 → 0.0250 of its abserr. VKDH20 and VKDH60 return 07d's value on all six; VKDH5
   does on four, and on `d:h-1e-*-2-1577|a18` (both rtols) it is farther still (0.00232 → 0.0036 and 0.00101 → 0.00229 of
   the abserr, against VKDV's 0.00321 and 0.0019).
3. **VKD changes the returned value on 33 of 4,294 calls,** because its wider declarations move where the driver refines
   (regions up, e.g. 16 → 43 on `h-1e-8-0-33853|g4`). On the 21 scored, it is closer to the reference than 07d's on 19,
   farther on 1 by a factor of 1.000 (`d:h-1e-8-3-38473|g1`, 0.0188 → 0.0246 of its abserr; decided beyond twice a
   very small spread), undecided on 1. §9.2.3's "VKD returns Q, 07d's value" holds leaf by leaf, not call by call.
4. **The hybrids and VKD give identical verdicts and identical abserr-driven counts** (checks, redeclarations, extra
   solves); they differ only in the values returned. Touched counts differ only through values.
5. The Y calls' amplitudes are reachable only through a closure of a closure. Under §1, `QuadSourceIntegral` supplies
   the knots directly, so this reader is a harness device only.

### State handed on

No process of mine is running; no lock; no Ray. The worktree is clean at `6afe63f6`; the main checkout clean at
`28ebaf07`. Nothing is copied to the laptop. The registry holds 129 runs, all finished (127 before; 2 mine).

## Part D: the Mac Studio record (appended by the orchestrator, 2026-12-08)

Part D ran on 2026-12-08 on the Mac Studio, by one measuring session in the worktree `SecondaryGWKit-lpf08-5034f45` at
Part D's dispatch SHA `5034f45b` (code `51ed6f69`, the orchestrator note's §D.4), dispatched on the user's word (*"Yes,
push it and dispatch Part D"*). It measured prompt §10's four questions on 08's census and stopped at §10.6's report,
**pass**: every replay at cap 20 equal to the census, no stop of §8. Its records are in `docs/levin-phase-floor/08/factfinding/`,
its log appended below with its headings moved down one level. The laptop orchestrator's §D.2 checks, with the cap unit
re-run at caps 20 and 28 on the user's word (*"Yes, run the re-runs, then copy back and write G3"*), agreed with it on
every figure (`docs/levin-phase-floor/08/factfinding_orchestrator_check/`). `VERIFICATION.md` §8.8 is the summary; the
board's §2.4 is the G3 write-up.

| | Verdict | Numbers |
|---|---|---|
| §10, every replay at cap 20 equals the census | **holds** | the cap unit's 23 calls (`d-cap20`; and the orchestrator's own re-run); D-atol's 100 units |
| §8, the cap experiment within 12 hours | **holds** | 11.5 minutes in all |
| §10.1, D-cap | **measured** | 1 call with a leaf at the cap (`h-1e-8-0-12783` #4); unconverged at caps 20–28 at 2.5723 of its request, floor-limited from cap 24; no references needed |
| §10.2, D-atol | **measured** | the length-share branch gone since 06c; `atol` decides convergence on 13,180 / 25,952 group calls, never on analytic calls; 210 referenced such calls honest |
| §10.3, D-conv | **measured** | 20 unconverged calls, all over their request, none infinite; rows false 1 / 17; `total_abserr > rtol·\|total\|` on 6,183 / 7,704 |
| §10.4, D-rtol | **measured** | $\|T_7 - T_8\|/e_7$ median 0, p99 0.278, max 26.3; 49 rows over 1, all seam rows with no Levin class; 312 referenced calls honest at both rtols |

**Part D's proposed issues** (its `issues.md`) are put to the user with G3's answers (§2.4); none is opened here.

## levin-phase-floor 08 Part D: the fact-finding for G3 (prompt §10)

**Subject:** Part D of prompt 08 (`08-trust-blind-spot-and-g3-fact-finding.md` §10): D-cap, D-atol, D-conv, D-rtol, on
Part C's census (`levin-phase-floor-08-census-20261202T184219`, checkpoint `8817b441…`).
**Commit:** none here. The records are committed by the orchestrator; this agent made no git write.
**Where:** Mac Studio, worktree `SecondaryGWKit-lpf08-5034f45` detached at `5034f45b` (code `51ed6f69`). The venv,
`var/` and the run registry are the main checkout's. Records only under `var/levin-phase-floor-08/factfinding/`.
**Started** 2026-12-08T21:37:48Z (`state/started_utc.txt`); **ended** 2026-12-08, after the second hash of the
protected inputs (`state/protected_after.txt`).
**Result: pass.** All four measurements were made. Every replay at cap 20 equals the census bit for bit: the cap-20
unit's 23 calls and D-atol's 100 units. No stop condition of prompt §8 arose. The cap runs took 11.5 minutes in all,
against a 12-hour limit.

### What shipped

All paths are under `var/levin-phase-floor-08/factfinding/`.

- **The tables (§10.6):** `out/tables/D-cap.md`, `D-atol.md`, `D-conv.md` and `D-rtol.md`, generated by
  `scripts/tables_d.py` from the analysis records named in each footer.
- **The rules,** fixed before any replay: `state/rules_d.md` (0444, sha256 `68cd6c04…`, 21:45:17Z). The seed is
  `state/seed_d.txt` (20261208, 0444, 21:48:53Z).
- **The registered runs** (runregistrykit; campaign levin-phase-floor, prompt 08; each `done`, 2/2 jobs):

  | slug | run id | units | workers | projected s | run_units_d s | compare |
  |---|---|---|---|---|---|---|
  | d-cap20 | `levin-phase-floor-08-d-cap20-20261208T214932` | 1 | 1 | 193 | 174 | equal (23/23 calls) |
  | d-atol | `levin-phase-floor-08-d-atol-20261208T214932` | 100 | 4 | 1,590 | 1,435 | equal (100/100 units) |
  | d-cap22 | `levin-phase-floor-08-d-cap22-20261208T215721` | 1 | 1 | 197 | 173 | `group\|4` only, by intent |
  | d-cap24 | `levin-phase-floor-08-d-cap24-20261208T215721` | 1 | 1 | 212 | 171 | `group\|4` only, by intent |
  | d-cap28 | `levin-phase-floor-08-d-cap28-20261208T221359` | 1 | 1 | 516 | 169 | `group\|4` only, by intent |

  The cap runs were launched only after d-cap20 had equalled the census (rules §1). Cap 28 waited for d-atol's four
  workers, to keep within six processes.
- **The harness:** `scripts/h/`, a copy of `review/refs8/scripts` (309 files; equal by
  `out/scripts_refs8_sha256_{source,as_copied}.txt`), changed only where marked "prompt 08 Part D". The cap is a
  harness variant: `worker.py` passes `depth_max_d` as `depth_max` to every `adaptive_levin_sincos` call of a unit.
  D-atol's instrument is a pass-through `max` in `levin_quadrature`'s namespace. `run_units_d.py`, `run_d.py` and
  `launch_d.py` are refs8's `run_k0.py`, `run_refs8.py` and `launch_refs8.py`, changed as marked. `prov.py` names this
  tree, and `refs_common.py` names `state/rows.json`. The worker as copied is kept as
  `state/worker_as_copied_from_refs8.py`.
- **Part D's own scripts** (`scripts/`):
  - `prov_d.py`, `protected_d.py`;
  - `index_d.py` → `state/index/`;
  - `select_d.py` → the unit lists and projections;
  - `plan_d.py`, `compare_d.py`, `other_d.py`, `post_d.py`;
  - `gather_refs_d.py` → `state/refs_d.json`;
  - `analyse_d.py` and `rows_atol_d.py` → `out/analysis/`;
  - `tables_d.py`, `kept_d.py`.

  Every output header carries the script's sha256, its inputs' sha256, the git HEAD, and the sha256 of
  `levin_quadrature.py` and `QuadSourceIntegral.py`. Every command's output is under `out/cmd/`;
  `out/commands.log` is the run driver's.
- `issues.md`, `KEPT_ON_MAC_STUDIO.txt` and this log.

### Predictions and verdicts

Prompt §10 states questions, not predictions with decision rules; §10.5 forbids recommendations. So no verdict is
scored. Each question is answered by its table:

- **D-cap: does depth beyond 20 converge the cap's calls, and is a leaf at the cap ever the only thing between a call
  and its request?** The population is one call, `h-1e-8-0-12783|group|4`, with 14 unchecked leaves at depth 20 and
  1,132 of 1,146 leaves floor-limited. It is unconverged at every cap:
  - at cap 22 it has 4 unchecked leaves at the cap;
  - at caps 24 and 28 it reaches depth 22, with no leaf at the cap and every leaf floor-limited;
  - abserr/request is 2.5723 at every cap;
  - its value moves by 1.66×10⁻⁷ of `abserr(20) + abserr(C)`, so no cap pair disagrees and no reference was drawn.

  In this census, a leaf at the cap is never the only thing between a call and its request. No call at 1e-7 has a leaf
  at the cap.
- **D-atol: is the length-share branch dead?** The per-region `local_atol` test is gone (since 06c). atol enters only
  as the larger term of each call's request.
  - Analytic calls never have it as the larger term (record level and instrument).
  - Group calls have atol as the larger term on 28,430 / 31,551 of 37,325, and it decides convergence on 13,180 /
    25,952 (1e-7 / 1e-8).
  - On the 100-unit instrumented sample, a comparison goes the other way on 128 of 289 group calls at 1e-7 and 217 of
    279 at 1e-8. Always before the end: no call has only the final budget differ.
  - The 210 referenced calls where atol decides are honest (max 0.116).
- **D-conv:**
  - **Calls.** 20 unconverged calls: one at 1e-7 (floor-limited), 19 at 1e-8 (node-limited 8, at the cap 1, stopped
    leaf 1, floor-limited 9). None is within its request, and none has an infinite declared error.
  - **Rows.** 1 row with `total_converged` False at 1e-7 and 17 at 1e-8. But `total_abserr > rtol·|total|` on 6,183
    and 7,704 rows. The rows decomposition attributes most of this to atol scaled by `1 + z_response` (R2), to
    numeric_quad (R0, R3b), and to cancellation (R3a).
  - **Honesty.** The one referenced unconverged call is honest (0.0035), and so are all the referenced converged
    calls.
- **D-rtol:** the 9,280 rows differ between rtols by d/e7 with median 0, 99th percentile 0.278 and max 26.3.
  - 49 rows have d/e7 > 1, all seam band with `cls` None; on 26 of them the row has no group call.
  - The 312 referenced calls are honest at both rtols.
  - Regions are 2.3 % fewer at 1e-7 (group regions 4.2 %), and census unit wall is 0.8 % less.

### Deviations from the prompt

1. **Two tallies were read before the rules were written** (the D-cap population, `n_at_depth_max > 0`; the
   record-level D-atol counts). Both are definitions of the prompt with no choice in them, and the rules file says
   so. `IMPLEMENTATION CHOICE`.
2. **The harness copy's changes** (worker spec keys `depth_max_d` and `instrument_d_atol`; `prov.py`'s tree;
   `refs_common.py`'s `ROWS`; the driver's `ROOT`/`CWD`). The prompt asks for the cap as a harness variant. The
   census records do not hold the request's comparisons mid-loop, so an instrument is needed. `STRUCTURALLY REQUIRED`.
3. **D-atol's question "at any accepted region"** is answered at the four sites where the call's request is formed,
   because the per-region acceptance test no longer exists (`levin_quadrature.py` 4662–4664, 6788–6793). The split
   clause's second test (line 5733) is not seen; only whether atol was the larger term there is recorded.
   `STRUCTURALLY REQUIRED`.
4. **D-atol mid-loop on a 100-unit sample** (50 per rtol, seeded) rather than the whole census. The record level
   covers every call. The final-budget comparison agrees with the record level on all 2,112 sampled calls.
   `IMPLEMENTATION CHOICE`.
5. **The units files name units `g-<rtol>-<shard>-<serial>`,** the harness's input convention (refs8's `run_k0.py`).
   The census and every record name them `h-…`. `IMPLEMENTATION CHOICE`.
6. **The rows decomposition (R0–R4)** was added to D-conv's cancelling-row rule. It explains why rows over
   `rtol·|total|` are not cancelling (the scaled atol shares; numeric_quad). The rule's own count is reported
   unchanged beside it. `IMPLEMENTATION CHOICE`.
7. **`scripts/other_d.py` was added** because `compare_d.py`'s list of calls outside the selection names calls
   without the keys that differ. At caps 22–28 every other call differs from cap 20 only in `depth_max` (the variant's
   own key), and leaf arrays are equal. `IMPLEMENTATION CHOICE`.
8. **`compare_d.py` skips `compute_time` wherever it appears,** not only in `result` as rules §0 says. The unit
   record also holds it in `stored`, a timing too. `IMPLEMENTATION CHOICE`.
9. **Superseded outputs, kept:**
   - `state/superseded_analysis_v1/`: `analyse_d`'s count of unchecked leaves included floor-limited ones
     (`trusted == −1`); fixed to `trusted == −1 and not phase_limited` before any table was made.
     `UNINTENDED DRIFT`.
   - `state/superseded_rows_atol_d_v1.json` and `_all_v1.json`: the first decomposition lacked the R3 split.
     `IMPLEMENTATION CHOICE`.
   - `state/superseded_tables_v1/`: D-cap's line on the unit's other calls listed calls differing only in
     `depth_max`; regenerated from `other_d`'s records. `UNINTENDED DRIFT`.
   - `state/superseded_KEPT_ON_MAC_STUDIO_v1.txt`: written before `state/protected_after.txt` (32.7 MB) existed;
     rewritten after it. `IMPLEMENTATION CHOICE`.
10. **Script errors caught before any output was used:**
    - `protected_d.py`'s census-list parser (three columns, not two);
    - `prov.py`'s `H_SHA`, first written by guess, then corrected to `5034f45b…` before any run;
    - `gather_refs_d.py`'s reading of x4b's `calls` (a dict);
    - `post_d.py`'s run filter (read only finished runs).

    `UNINTENDED DRIFT`, each corrected before its output was read.

### Verification performed

- **The harness against the census.** A smoke unit at an explicit cap of 20 with the instrument on
  (`state/smoke/s1_compare.json`), d-cap20 (23/23 calls) and d-atol (100/100 units, `out/compare_d-atol.json`) each
  equal Part C's census in every call summary but its timing keys, every leaf array by dtype, shape and bytes, and
  `chase_07c`. Pickle records are read at their offsets and SHA-checked.
- **The instrument.** It changes nothing: d-atol equals the census. It fails on no call (0 failures). Its final-budget
  site agrees with the record-level reading on 2,112 of 2,112 calls. The running and check sites' equal counts of
  differing comparisons follow from the code: the check pass runs only after the running e′ test passes, and it
  re-sums the same leaves.
- **The `1 + z_response` scale** taken as `WKB_Levin / Σ v_i` agrees with the label's 5 digits to 4.9×10⁻⁵ at most.
- **The protected inputs** were hashed before (`state/protected_before.txt`: 204,625 files; A3 v2's scratch copy 5/5
  against `docs/levin-phase-floor/06e/review/checks/a3v2_copy_after.sha256`; the census run directory 150/150 against
  `docs/levin-phase-floor/08/census/out/census_run_files.sha256`) and after (`state/protected_after.txt`). The
  outcome is in `verification.md`.

### Observations not acted on

All four are written up in `issues.md` as proposals:
- `[08D-atol-share-is-formed-in-unscaled-units]`
- `[08D-total-converged-does-not-speak-for-numeric-quad]`
- `[08D-numeric-quad-moves-beyond-its-declared-error-between-rtols]`
- `[08D-cap-call-is-floor-limited-past-the-cap]`

Also:
- The node-limited, stopped-leaf and NaN-resolution calls are located there.
- At caps 22–28 the row total of `0-12783` is unchanged to the bit; only its `total_abserr` moves, by 2.5×10⁻³⁴, and
  the WKB_Levin region and evaluation counts change.

### State handed on

- Five registered runs, all `done`. No Ray started (each worker reports `ray_initialized False`). No lock taken. No
  store built. No code changed. No git write.
- Records under `var/levin-phase-floor-08/factfinding/` only. Large files and pickles are listed in
  `KEPT_ON_MAC_STUDIO.txt`.
- The worktree is clean (`verification.md`).
