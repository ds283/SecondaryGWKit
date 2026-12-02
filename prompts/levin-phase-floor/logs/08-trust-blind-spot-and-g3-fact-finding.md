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
