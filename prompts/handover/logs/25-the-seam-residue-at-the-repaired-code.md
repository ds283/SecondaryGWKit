# Log 25 — The seam's residue at the repaired code

**Prompt:** [`prompts/handover/25-the-seam-residue-at-the-repaired-code.md`](../25-the-seam-residue-at-the-repaired-code.md).
Part A (§1, production's producers in the realistic fixture) and Part B (§2, B2's attribution
re-taken).
**Commits:** on branch `handover-25-residue` in the worktree `SecondaryGWKit-handover-25`, cut at the
dispatch SHA `fa91dc6a8`:
- Part A: "Give the realistic fixture production's WKB producers" (this log's Part A half; the SHA
  is the commit's own and is given in the report, not embedded here);
- Part B: "Record the seam's residue at the repaired code" (the records commit, §5; its SHA is
  given in the report).

**Model:** Claude Opus 5.5, in a fresh-context subagent on the laptop.
**Date:** 2026-12-18
**Result (Part A):** COMPLETE WITH DEVIATIONS (all classified below; none is drift). Part A stopped
once, uncommitted, at §5's "an existing test fails after Part A": three existing tests reached
into the old row objects. The user ruled on 2026-12-18 to apply the proposed changes (deviation
10).
**Result (Part B):** COMPLETE WITH DEVIATIONS (all classified below; none is drift). It stopped
once at §5's "completeness fails", and the construction check failed Part A's (a) bar at ten rungs.
The user ruled on both on 2026-12-18 (deviations 13 and 14). Acceptance items 4–9 hold. Every
§2.3 expectation holds: no exception to $A_i = B_i$, no *above* and no *undecided*, and no
dishonest or between call.

## The decision questions (Part A)

1. **Yes.** Driven offline on the realistic fixture's own background, production's repaired $T$
   producer (`TkWKBIntegration`, its task body and its shipped `store()`) reproduces the exact
   constant-$w$ $T$ to the solver's level. Over the WKB region of all eight realistic $T$ rows
   ($x$ from 19.1 or 19.6 to 1000), the worst stored error is **$3.35\times10^{-13}$ of the
   envelope** in $T$ (`b=0.2`, $k=10^4$, at $x=926$) and **$3.29\times10^{-13}$ of envelope
   $\times\,\omega$** in $T'$ (`b=0.2`, $k=10^2$, at $x=908$): within prompt 22's
   $7.6\times10^{-13}$ (its production QCD worst against its own representation) and at its
   stand-ins' $3.7\times10^{-13}$. **$G$'s producer is driven** wherever production would give a
   WKB $G$ at the response, which is **14 of the 18** cells of `test_realistic_fixtures` (not
   `T-first` at $x_{\rm resp}$ = 30 and 100, at either $b$: deviation 3). Its stored $G$ is within
   **$3.96\times10^{-13}$ of its amplitude** of `gk_exact_phase_standin.exact_G` (`b=0.2 together
   x_resp=980`, at $x_{\rm source} = 45.8$).
2. **Yes.** `TestAnalyticOracle.test_realistic_fixtures` passes at its unchanged thresholds.
   **Prompt 14's cell, `b=0.2 q-smooth x_resp=100`: Levin part $1.0395339845\times10^{-5}$ of scale** against
   `REALISTIC_LEVIN_THRESHOLD = 5e-4` (it was $1.0395340696\times10^{-5}$ at the dispatch SHA, and
   $9.032\times10^{-4}$ under prompt 14's Liouville–Green rows). Every cell moved by at most
   $2.1\times10^{-12}$ of scale in its total (`b=0 q-smooth x_resp=100`); the smooth part did
   not move in any cell (table below).

## What shipped

All under `ComputeTargets/tests/`; no production file changes.

- **`realistic_producers.py`** (new). The construction, with its route and what is still not
  production's in the module docstring.
  - `TkProducerBackground(fixture)`: `FakeModel(w, H0)` with `functions.cs_tau` the fixture's own
    table (`_TableCsTauFixture.exact_envelope_model().functions.cs_tau`, the table the realistic
    $T$ has been read against since prompt 13), `friction_F` production's table of
    $\tfrac32(1+w)/(1+z)$ on the same nodes (`tk_exact_phase_standin.with_friction`), `z_sample`
    those nodes, `m = p - 1`, `cosmology = None`.
  - `produce_T(fixture, background=None) -> TkWKBIntegration`: `tk_exact_phase_standin.run_T` at
    `z_init = fixture.crossover_z`, matched to the fixture's numeric sample there, sampled on
    `fixture.z_WKB` (production's seam).
  - `GkProducerBackground(w, k, nodes, H0=1.0)`: `FakeModel` with `functions.tau` a
    `CumulativeTable` of $1/H$ on `nodes`, shifted to the closed form at the top node; `z_sample`,
    `k`, `m`, `tau_exact`.
  - `G_seed_z(model)`, `producer_can_drive_G(k, w, z_resp, H0=1.0) -> bool`, and constants
    `G_SEED_EFOLDS_SUBH = 3.5`, `G_GRID_BOTTOM_X = 1.0e3`, `G_GRID_BOTTOM_FACTOR = 10.0`, each
    with its reason in a comment.
  - `ProducerGk(k, w, z_resp, model, z_grid, z_top)`: `BesselPhaseGk`'s shape (`phase`,
    `sin_amplitude`, `WKB_region`, `tau`, `numeric_Gk`) on one `GkWKBIntegration` per source of
    the response-anchored grid, run by `gk_exact_phase_standin.run_G`, and `GkSourceFunctions`
    built on them by production's assembly (`gk_exact_phase_standin.g_functions`). Sources above
    `z_seed` are seeded there with the exact $G$, $G'$; the others are pure WKB.
- **`test_quadsource_integral.py`** (edited, local to `Case` and the module docstring):
  - the classmethod `Case.produced_T(production_fixture)`, which builds the rows afresh for each
    `Case` (deviation 10);
  - the realistic $T$ branch: `Tq_inputs`/`Tr_inputs` are `(P.Tk_numeric, Case.produced_T(P))`
    (were `exact_Tk_inputs(P)`); `Tk_builder` reads a `TkWKBIntegration` against its own
    background (`model_proxy.get()`) and any other row against `exact_envelope_model()`, built
    when first asked for (deviation 2);
  - the realistic $G$ branch: `ProducerGk` where `producer_can_drive_G`, else `BesselPhaseGk` as
    before;
  - the module docstring's "realistic" bullet says so, and what is still not production's;
  - `TestHandOverSeam.test_LG_row_that_skips_the_switch_node_raises` and
    `test_response_below_the_LG_samples_raises` truncate the row through `_values` (deviation 10).
- **`test_quadsource_knots.py`** (edited, one line and its comment): `test_e1_group_calls` samples
  $G$'s amplitude over `case.gk.WKB_region`, the range it has data on (deviation 10).
- **`test_realistic_producers.py`** (new), six tests:
  - `TestRoute.test_T_runs_on_the_fixtures_background`,
    `TestRoute.test_G_runs_on_the_fixtures_background` — the route's check (deviation 1);
  - `TestProducerReproducesTheExactSolution.test_a_T`, `…test_a_G` — test (a);
  - `TestConsumerIsConsistent.test_b` — test (b);
  - `TestMatchingAtZInit.test_c` — test (c).

## Deviations from the prompt

### 1. The route: `FakeModel` with production's tables — STRUCTURALLY REQUIRED

§1.1 assumed the producer might run on `Case`'s `FakeModel`, and offered two fallbacks. It cannot:
`cached_exact_phase` takes its domain from `model.z_sample`, which `FakeModel` lacks, and
`exact_leading_phase` needs the leading primitive's `delta_parts` and `node_limbs`, which only
`TablePrimitive` has (no fallback, by design). Taken: **route 1, a background the producer can run
on**, and the nearest one: a `FakeModel` of the case's own $w$ and $H_0$, so $H$, $\epsilon$,
$c_s^2$ and $\tau$ are the same closed forms through the same code, given production's tables. For
$T$ the `cs_tau` table is the very one the realistic $T$ was read against before (so $z_{\rm init}$
stays off a node, unchanged); `friction_F` and `z_sample` are the stand-ins' construction of
production's. Route 2 (the stand-ins' `const_w_model` shown equal to `FakeModel`) was not needed:
route 1 makes the closed forms identical rather than equal to a precision. `TestRoute` checks it
on every row: $H$, $\epsilon$, $c_s^2$ and $\tau$ bit-identical to `FakeModel(w, H0)`'s at every
sample; the `cs_tau` table within $4.4\times10^{-16}$ (relative) of $\sqrt{w}\,\tau$ and the
friction table within $3.6\times10^{-15}$ (absolute) of $\tfrac32(1+w)\ln\frac{1+z}{1+z_{\rm
init}}$ (bar `TABLE_TOL = 1e-13`, prompt 14's for the same table); $G$'s $\tau$ table within
$6.7\times10^{-16}$.

### 2. Each row read against its own background — IMPLEMENTATION CHOICE

`TkSourceFunctions` cross-checks a row's stored `friction` against `model.functions.friction_F`.
The producer's row carries its table's friction; the fixture's own rows carry the exact envelope's.
`Tk_builder` therefore reads a `TkWKBIntegration` against `model_proxy.get()`, its own background,
as production reads a row against its own store's model, and any other row against
`exact_envelope_model()` as before. The other row is what `TestHandOverSeam` (f) and (g) swap in
(`production_seam_inputs`, `FakeTkWKB` rows): they keep working unchanged. Alternative: one
background per `Case` (refuse one or the other row kind); rejected, since it would change those two
tests. This is prompt 14's deviation 2 carried over.

### 3. $G$ driven in 14 of 18 cells — IMPLEMENTATION CHOICE

`GkWKBIntegration` refuses a sample less than three e-folds inside the horizon
($z > z_{\rm exit,e3}$), and a seeded object a sample above its anchor. In `T-first` at
$x_{\rm resp}$ = 30 and 100, $x_G(z_{\rm resp})$ is 4.3 and 14.4 at $b=0$ and 5.3 and 17.7 at
$b = 0.2$: production builds no WKB $G$ there. Those four cells keep `BesselPhaseGk`;
`producer_can_drive_G` decides, and `TestRoute.test_G_runs_on_the_fixtures_background` asserts the
set is exactly these four. The prompt says keeping $G$ is not a stop.

### 4. $G$'s seeding — IMPLEMENTATION CHOICE

`main.py` builds pure-WKB objects for sources below $\sqrt{z_{e3} z_{e4}}$ and seeds the others at
each numeric row's phase extremum in $[z_{e3}, z_{e6}]$. The fixture has no numeric $G$ solve, so
sources above `G_seed_z` (3.5 e-folds inside the horizon, the depth at which the realistic $T$
hands over: one depth for both factors) are seeded there with `compute_analytic_G` and
`compute_analytic_Gprime`; those at or below are pure WKB. Alternatives: seed at
$\sqrt{z_{e3} z_{e4}}$ (3.5 e-folds too, to the precision that matters), or at a per-source phase
extremum (needs a root-find on the exact $G$, which would change nothing the tests see). 1 to 120
sources per cell are seeded (printed by `test_a_G`).

### 5. $G$'s grid extended — STRUCTURALLY REQUIRED

The exact phase's domain is the background's `z_sample`. With nodes only down to the response, the
domain ended three nodes below $z_{\rm resp}$, just past the junction $z_{e5}$ at `T-first` 980,
and $K_c$ found no accepted interval (`KummerSolveError`). Production's grid runs to $z\approx0.1$.
The $G$ background's nodes therefore continue at the grid's own step up to the top of the source
range and down to $x_G = \max(10^3, 10\,x_G(z_{\rm resp}))$ (`G_GRID_BOTTOM_X`,
`G_GRID_BOTTOM_FACTOR`). The response remains a node, so `GkSourcePolicyData._build_phase`'s anchor
is exact as before.

### 6. Test (a) for $G$ scores $G$ only — IMPLEMENTATION CHOICE

`GkWKBValue` stores `G_WKB`, `amplitude` and `omega` at the response, not $dG/dz$, so (a) for $G$
compares the stored `G_WKB` with `exact_G(model, z_resp, z_source)[0]` per amplitude. The consumer
is also read between sources and printed (not asserted): $\le 6.8\times10^{-11}$ of amplitude, at
$b = 0.2$ where `BesselPhaseGk` read $\sim3\times10^{-12}$ by the same metric in the prototype;
this is the amplitude spline across $z_s$ on the source grid, and it is below every cell's Levin
part by six orders.

### 7. Test (b)'s phase half against the rows, not the consumer's own `omega` — IMPLEMENTATION CHOICE

The consumer's `omega` is $\sqrt{A} + \varphi'/(1+z)$, the same expression as `theta_deriv`, so
comparing them is a tautology. (b) compares `phase.theta_deriv` (in $\log(1+z)$) with the **rows'**
`omega`$(1+z)$ at the samples, and with the exact phase's reading (what the producer stores) at the
log-midpoints between them.

### 8. The bars — IMPLEMENTATION CHOICE

- (a): `A_TOL = 7.6e-12`, ten times prompt 22's worst ($7.6\times10^{-13}$) and 87 times
  `compute_analytic_T`'s own error near $x = 20$ ($8.7\times10^{-14}$, `test_tk_wkb_phase`'s
  comment), so the reference does not bind. Measured worst $3.96\times10^{-13}$ (19× inside).
- (b): bounded per row from the rows' own fourth and third differences:
  phase $h^3 \max|\Delta^4\varphi/h^4| / 4 / \min|\omega(1+z)|$; amplitude
  $(h^3 d_4\ln M/4 + h^4 d_4 g/384 + h_{\rm fd}^2 d_3\ln M/6 + \delta/h_{\rm fd}) / \min|g|$ with
  $g = (1+z)\,d\ln M/dz$, $h_{\rm fd} = 10^{-4}$, $\delta = 8\epsilon(1+\max|\ln M|)$ — prompt 14's
  test (a) bounds. The $h^3 f''''/4$ term is the end effect of a cubic through four equispaced
  points, an estimate of the right order for the not-a-knot spline, not a theorem; measured 0.73 of
  it (phase) and 0.20 (amplitude), as prompt 14 measured 0.70.
- (c): `MATCH_TOL = 1e-13`, the matching's arithmetic, as `test_tk_wkb_phase.CONTINUITY_TOL` bounds
  the same formula on two sides of a re-match. Measured $\le 1.4\times10^{-16}$.

### 9. The breakages applied by `mock.patch`, not by editing — IMPLEMENTATION CHOICE

Each breakage ran in a fresh process from an uncommitted driver
(`var/handover-25/partA/breakages.py`, gitignored), with the patch in force only around the run;
the three test files' sha256 were identical before and after (below). Breakage 1 replaces each
stored value's `omega` with `LG_amplitude`'s after the producer has run (so the phase and $M$ are
still the producer's: exactly "the rows built with a Liouville–Green `omega`"). Breakage 3 builds
the whole $T$ background at $w + 10^{-3}$ (`FakeModel`, `cs_tau` table, friction table) and drives
the producer on it.

### 10. Three existing tests adapted to production's rows, on the user's ruling — STRUCTURALLY REQUIRED

The first run of the eight roots after Part A (01:00 GMT) gave `ComputeTargets` 859 tests with
**3 errors**, all in tests that reached into the fixture's old row objects. That is §5's stop "an
existing test fails after Part A", so Part A stopped uncommitted and asked. None of the three is a
numerical failure:

1. `TestHandOverSeam.test_LG_row_that_skips_the_switch_node_raises` and
2. `TestHandOverSeam.test_response_below_the_LG_samples_raises` truncate the realistic row in
   place, `Tk_WKB.values = Tk_WKB.values[...]`. The row is now a `TkWKBIntegration`, whose
   `values` is a read-only property: `AttributeError: property 'values' of 'TkWKBIntegration'
   object has no setter`.
3. `test_quadsource_knots.TestGroupCallKnots.test_e1_group_calls` samples `G.sin_amplitude` over
   `case.GkPolicy.functions.WKB_region`. For a `mixed` $G$, `FakeGkPolicy` declares that as the
   whole span, $(z_{\rm source,max}, z_{\rm resp}) = (1.78\times10^6, 68.3)$; `BesselPhaseGk`'s
   amplitude could be evaluated anywhere, but production's is a spline over its sources, here
   $(332.3, 68.3)$: `ZSplineWrapper: evaluated sin amplitude out of bounds @ z=386.33 (max allowed
   z=332.33)`.

Proposed, tried in the worktree (all three then pass) and reverted before asking:
- (1) and (2): write the truncation through `_values` (two lines), **and** build the produced rows
  afresh for each `Case` instead of caching them on `Case` per fixture: with the cache, the two
  tests would truncate a row every later `Case` in the process shares. Before Part A each `Case`
  had fresh rows (`exact_Tk_inputs` rebuilt them), so this restores that.
- (3): sample over `case.gk.WKB_region`, the range the amplitude has data on (one line). The
  alternatives offered were to declare the mixed policy's WKB region as $(z_{\rm cross}, z_{\rm
  resp})$ in `Case` (touches every realistic case's policy, may move numbers) or to give the
  producer sources up to $z_{\rm source,max}$ (moves $G$'s spline end effects, costs more).

**The user's decision, 2026-12-18, verbatim:** "Yes, apply the three proposed changes and commit".
Applied as proposed, with a comment at each change saying why. (3)'s printed knot counts move
(below); no assertion or tolerance changed.

## Verification performed

### The Gate

Taken 2026-12-18 at about 00:20 GMT, before any edit, in the worktree, on host
`mps026088.phys.susx.ac.uk`:

```
$ git rev-parse HEAD; git status --short; echo "--status-empty--"
fa91dc6a829be502b1676b916184cd8d75112450
--status-empty--
$ git branch --show-current
handover-25-residue
$ shasum -a 256 docs/handover/b2/scripts/b2_cells.py
0a8ae0ebdf6ff0727a46d3f8b02eca14ae2aa51df329a4d266674ca04519f931  docs/handover/b2/scripts/b2_cells.py
$ (cd /Users/ds283/Documents/Code/SecondaryGWKit && ./venv/bin/python -m runregistrykit list) | tail -3
   a3-pilot-resume      unknown   -  87d 16h  (no manifest — predates the registry, or was not begun through it)
   a3-pilot             unknown   -  87d 16h  (no manifest — predates the registry, or was not begun through it)
131 run(s) under /Users/ds283/Documents/Code/SecondaryGWKit/var/runs: 129 finished, 2 unknown; 45 with no host recorded.
```

None is `running` or stale (`grep -Ei "running|stale|!!"` matched only the stage or purpose text of
finished runs); the two `unknown` predate the registry. The orchestrator's counts at the dispatch
SHA (`var/handover-25/orchestrator-baselines/baselines/summary.txt`, taken 23:51–00:19): AdaptiveLevin
171, Collocation 26, ComputeTargets 853, CosmologyModels 39, LiouvilleGreen 156 (skipped 1),
ObjectFactories 287, RunDrivers 137 (skipped 1), tools 75; all OK. **The Gate passes.**

### Tests (a), (b), (c) — run, pass

`PYTHONPATH=. ./venv/bin/python -m unittest ComputeTargets.tests.test_realistic_producers`: 6 tests,
OK, 4.0 s. Printed:

```
[25 test (b)] the consumer against the rows:
  b=0 k=100: phase 5.228e-09 at x=19.56, bound 7.131e-09 (0.73 of it; h=0.02301); d ln M/dz 5.704e-09 at x=20.02, bound 2.862e-08 (0.20)
  b=0 k=10000: phase 5.228e-09 at x=19.56, bound 7.131e-09 (0.73 of it; h=0.02301); d ln M/dz 5.701e-09 at x=20.02, bound 2.862e-08 (0.20)
  b=0 k=11000: phase 5.228e-09 at x=19.56, bound 7.131e-09 (0.73 of it; h=0.02301); d ln M/dz 5.697e-09 at x=20.02, bound 2.862e-08 (0.20)
  b=0 k=12000: phase 5.228e-09 at x=19.56, bound 7.131e-09 (0.73 of it; h=0.02301); d ln M/dz 5.699e-09 at x=20.02, bound 2.862e-08 (0.20)
  b=0.2 k=100: phase 4.267e-09 at x=19.10, bound 5.839e-09 (0.73 of it; h=0.02306); d ln M/dz 4.269e-09 at x=19.47, bound 2.161e-08 (0.20)
  b=0.2 k=10000: phase 4.267e-09 at x=19.10, bound 5.839e-09 (0.73 of it; h=0.02306); d ln M/dz 4.266e-09 at x=19.47, bound 2.161e-08 (0.20)
  b=0.2 k=11000: phase 4.267e-09 at x=19.10, bound 5.839e-09 (0.73 of it; h=0.02306); d ln M/dz 4.264e-09 at x=19.47, bound 2.161e-08 (0.20)
  b=0.2 k=12000: phase 4.267e-09 at x=19.10, bound 5.839e-09 (0.73 of it; h=0.02306); d ln M/dz 4.264e-09 at x=19.47, bound 2.161e-08 (0.20)

[25 test (c)] piece 0 at z_init:
  b=0 k=100: T -7.7959996336445713e-03 against -7.7959996336445705e-03 (1.1e-16 of the envelope); T' -2.1587744876236971e-02 against -2.1587744876236971e-02 (0.0e+00 of envelope x omega)
  b=0 k=10000: T -7.7959996336445653e-03 against -7.7959996336445661e-03 (1.1e-16 of the envelope); T' -2.1587744876237107e-04 against -2.1587744876237110e-04 (5.2e-17 of envelope x omega)
  b=0 k=11000: T -7.7959996336445653e-03 against -7.7959996336445661e-03 (1.1e-16 of the envelope); T' -1.9625222614761008e-04 against -1.9625222614761008e-04 (0.0e+00 of envelope x omega)
  b=0 k=12000: T -7.7959996336445956e-03 against -7.7959996336445956e-03 (0.0e+00 of the envelope); T' -1.7989787396863874e-04 against -1.7989787396863879e-04 (1.3e-16 of envelope x omega)
  b=0.2 k=100: T -5.9536200885363325e-03 against -5.9536200885363325e-03 (0.0e+00 of the envelope); T' +6.3605174680127861e-03 against +6.3605174680127878e-03 (6.6e-17 of envelope x omega)
  b=0.2 k=10000: T -5.9536200885363455e-03 against -5.9536200885363464e-03 (1.4e-16 of the envelope); T' +2.5321676124465867e-05 against +2.5321676124465880e-05 (1.3e-16 of envelope x omega)
  b=0.2 k=11000: T -5.9536200885363403e-03 against -5.9536200885363403e-03 (0.0e+00 of the envelope); T' +2.2585058898639927e-05 against +2.2585058898639931e-05 (3.6e-17 of envelope x omega)
  b=0.2 k=12000: T -5.9536200885363412e-03 against -5.9536200885363403e-03 (1.4e-16 of the envelope); T' +2.0345808589993826e-05 against +2.0345808589993836e-05 (1.2e-16 of envelope x omega)

[25 test (a), G] stored rows against exact_G at z_resp, worst 3.962e-13 (bar 7.6e-12):
  b=0 together x_resp=980 realistic: 168 sources (1 seeded at x_G=33.1), stored |dG|/amplitude 2.821e-13 (x_source=35.4); consumer between sources 5.213e-13
  b=0 together x_resp=100 realistic: 69 sources (1 seeded at x_G=33.1), stored |dG|/amplitude 3.156e-14 (x_source=36.2); consumer between sources 4.103e-14
  b=0 together x_resp=30 realistic: 17 sources (1 seeded at x_G=33.1), stored |dG|/amplitude 3.812e-15 (x_source=43.5); consumer between sources 3.550e-15
  b=0 T-first x_resp=980 realistic: 156 sources (92 seeded at x_G=33.1), stored |dG|/amplitude 3.209e-14 (x_source=34.8); consumer between sources 4.870e-14
  b=0 q-smooth x_resp=980 realistic: 260 sources (92 seeded at x_G=33.1), stored |dG|/amplitude 2.515e-13 (x_source=28.9); consumer between sources 5.166e-13
  b=0 q-smooth x_resp=100 realistic: 161 sources (93 seeded at x_G=33.1), stored |dG|/amplitude 2.752e-14 (x_source=37.9); consumer between sources 6.769e-14
  b=0 q-smooth x_resp=30 realistic: 108 sources (92 seeded at x_G=33.1), stored |dG|/amplitude 3.460e-15 (x_source=43.1); consumer between sources 4.190e-14
  b=0.2 together x_resp=980 realistic: 212 sources (10 seeded at x_G=39.7), stored |dG|/amplitude 3.962e-13 (x_source=45.8); consumer between sources 1.175e-11
  b=0.2 together x_resp=100 realistic: 93 sources (10 seeded at x_G=39.7), stored |dG|/amplitude 3.191e-14 (x_source=190.7); consumer between sources 5.172e-12
  b=0.2 together x_resp=30 realistic: 31 sources (10 seeded at x_G=39.7), stored |dG|/amplitude 1.693e-14 (x_source=42.2); consumer between sources 1.180e-11
  b=0.2 T-first x_resp=980 realistic: 197 sources (120 seeded at x_G=39.7), stored |dG|/amplitude 3.438e-14 (x_source=107.1); consumer between sources 3.056e-11
  b=0.2 q-smooth x_resp=980 realistic: 322 sources (120 seeded at x_G=39.7), stored |dG|/amplitude 2.668e-13 (x_source=1390.4); consumer between sources 6.801e-11
  b=0.2 q-smooth x_resp=100 realistic: 203 sources (120 seeded at x_G=39.7), stored |dG|/amplitude 6.162e-14 (x_source=54.4); consumer between sources 3.039e-11
  b=0.2 q-smooth x_resp=30 realistic: 140 sources (120 seeded at x_G=39.7), stored |dG|/amplitude 1.816e-14 (x_source=45.1); consumer between sources 3.783e-11

[25 test (a), T] stored rows against the exact T, worst 3.353e-13 (bar 7.6e-12):
  b=0 k=100: |dT|/M 1.534e-13, |dT'|/(M omega) 1.484e-13 (worst at x=708.2), over x in [19.56, 1000]
  b=0 k=10000: |dT|/M 2.224e-13, |dT'|/(M omega) 2.237e-13 (worst at x=851.3), over x in [19.56, 1000]
  b=0 k=11000: |dT|/M 2.014e-13, |dT'|/(M omega) 2.863e-13 (worst at x=955.0), over x in [19.56, 1000]
  b=0 k=12000: |dT|/M 2.426e-13, |dT'|/(M omega) 2.138e-13 (worst at x=912.1), over x in [19.56, 1000]
  b=0.2 k=100: |dT|/M 3.169e-13, |dT'|/(M omega) 3.293e-13 (worst at x=908.4), over x in [19.10, 1000]
  b=0.2 k=10000: |dT|/M 3.353e-13, |dT'|/(M omega) 2.749e-13 (worst at x=926.0), over x in [19.10, 1000]
  b=0.2 k=11000: |dT|/M 2.291e-13, |dT'|/(M omega) 2.708e-13 (worst at x=874.1), over x in [19.10, 1000]
  b=0.2 k=12000: |dT|/M 2.933e-13, |dT'|/(M omega) 3.109e-13 (worst at x=1000.0), over x in [19.10, 1000]

[25 route, G] driven in 14 of 18 cells; not driven: [('T-first', 30.0, 0.0), ('T-first', 30.0, 0.2), ('T-first', 100.0, 0.0), ('T-first', 100.0, 0.2)]; tau table against the closed form 6.7e-16 rel

[25 route, T] 
  b=0 k=100: 172 samples from z=1.9510588 below z_init=2.0197383; cs_tau table 4.4e-16 rel, friction table 1.8e-15 abs; 1 piece(s)
  b=0 k=10000: 172 samples from z=294.10588 below z_init=300.97383; cs_tau table 4.4e-16 rel, friction table 1.8e-15 abs; 1 piece(s)
  b=0 k=11000: 172 samples from z=323.61647 below z_init=331.17122; cs_tau table 4.4e-16 rel, friction table 8.9e-16 abs; 1 piece(s)
  b=0 k=12000: 172 samples from z=353.12705 below z_init=361.3686; cs_tau table 4.4e-16 rel, friction table 8.9e-16 abs; 1 piece(s)
  b=0.2 k=100: 207 samples from z=2.68086 below z_init=2.7667186; cs_tau table 4.4e-16 rel, friction table 3.6e-15 abs; 1 piece(s)
  b=0.2 k=10000: 207 samples from z=923.59022 below z_init=945.15693; cs_tau table 4.4e-16 rel, friction table 3.6e-15 abs; 1 piece(s)
  b=0.2 k=11000: 207 samples from z=1035.6222 below z_init=1059.8022; cs_tau table 4.4e-16 rel, friction table 3.6e-15 abs; 1 piece(s)
  b=0.2 k=12000: 207 samples from z=1149.7124 below z_init=1176.5536; cs_tau table 4.4e-16 rel, friction table 3.6e-15 abs; 1 piece(s)
```

### Existing tests whose numbers move

`test_realistic_fixtures`, cell by cell, the old column from the dispatch SHA's
`test_quadsource_integral.py` (`git show HEAD:`), the new from this tree, both in one process
against one exact comparator (`var/handover-25/partA/cells_old_new.py`), each per scale. Thresholds
unchanged: smooth $10^{-3}$, Levin $5\times10^{-4}$, total $1.5\times10^{-3}$.

| cell | G | smooth dev (unchanged) | Levin dev, old → new | total dev, old → new | rel(total, analytic), old → new | Δ numeric_quad / scale | Δ WKB_Levin / scale | Levin solves |
|---|---|---|---|---|---|---|---|---|
| b=0 together x_resp=980 | producer | 6.934625e-04 | 2.8216443504e-05 → 2.8216443739e-05 | 7.2167898881e-04 → 7.2167898905e-04 | 3.12182655e-03 → 3.12182655e-03 | +0.0e+00 | -2.35e-13 | 385 |
| b=0 together x_resp=100 | producer | 6.397515e-05 | 4.6355250705e-07 → 4.6355274811e-07 | 6.3511593112e-05 → 6.3511592871e-05 | 8.16485741e-05 → 8.16485738e-05 | +0.0e+00 | -2.41e-13 | 145 |
| b=0 together x_resp=30 | producer | 4.785813e-04 | 2.4121260681e-05 → 2.4121260665e-05 | 5.0270258473e-04 → 5.0270258471e-04 | 5.02702585e-04 → 5.02702585e-04 | +0.0e+00 | +1.56e-14 | 137 |
| b=0 T-first x_resp=980 | producer | 2.292315e-05 | 2.5629745173e-06 → 2.5629745670e-06 | 2.0360180004e-05 → 2.0360179954e-05 | 5.81425003e-05 → 5.81425001e-05 | +0.0e+00 | -4.97e-14 | 345 → 337 |
| b=0 T-first x_resp=100 | Bessel | 1.149337e-05 | 1.1587615580e-06 → 1.1587616319e-06 | 1.0334611448e-05 → 1.0334611374e-05 | 1.03346114e-05 → 1.03346114e-05 | +0.0e+00 | +7.39e-14 | 245 → 253 |
| b=0 T-first x_resp=30 | Bessel | 1.702651e-05 | 1.7647136676e-06 → 1.7647136700e-06 | 1.5261795487e-05 → 1.5261795484e-05 | 1.52617955e-05 → 1.52617955e-05 | +0.0e+00 | -2.44e-15 | 89 |
| b=0 q-smooth x_resp=980 | producer | 1.569041e-09 | 2.1417780282e-05 → 2.1417778880e-05 | 2.1416211182e-05 → 2.1416209780e-05 | 6.63763782e-05 → 6.63763738e-05 | +0.0e+00 | +1.40e-12 | 1173 |
| b=0 q-smooth x_resp=100 | producer | 1.189898e-11 | 2.1834946973e-05 → 2.1834944840e-05 | 2.1834935032e-05 → 2.1834932899e-05 | 3.44823238e-05 → 3.44823205e-05 | +0.0e+00 | -2.13e-12 | 269 |
| b=0 q-smooth x_resp=30 | producer | 1.231494e-09 | 1.0623226293e-05 → 1.0623226298e-05 | 1.0624457793e-05 → 1.0624457798e-05 | 2.06445314e-05 → 2.06445315e-05 | +0.0e+00 | -4.97e-15 | 141 |
| b=0.2 together x_resp=980 | producer | 6.317001e-06 | 5.0320431184e-06 → 5.0320433760e-06 | 1.2849580834e-06 → 1.2849578258e-06 | 1.81359070e-06 → 1.81359033e-06 | +0.0e+00 | +2.58e-13 | 433 → 401 |
| b=0.2 together x_resp=100 | producer | 4.060354e-05 | 2.6324756715e-06 → 2.6324763027e-06 | 3.7971066518e-05 → 3.7971065886e-05 | 5.64794089e-05 → 5.64794080e-05 | +0.0e+00 | -6.31e-13 | 233 |
| b=0.2 together x_resp=30 | producer | 4.929137e-06 | 5.1292350984e-06 → 5.1292351140e-06 | 2.0009729887e-07 → 2.0009731437e-07 | 2.96827247e-07 → 2.96827270e-07 | +0.0e+00 | +1.56e-14 | 97 |
| b=0.2 T-first x_resp=980 | producer | 1.197867e-06 | 2.7793404767e-07 → 2.7793422795e-07 | 9.1993308062e-07 → 9.1993290052e-07 | 9.19933081e-07 → 9.19932901e-07 | +0.0e+00 | +1.80e-13 | 233 → 249 |
| b=0.2 T-first x_resp=100 | Bessel | 5.462679e-08 | 5.3912765177e-07 → 5.3912765535e-07 | 5.9375444176e-07 → 5.9375444530e-07 | 5.93754442e-07 → 5.93754445e-07 | +0.0e+00 | -3.58e-15 | 129 → 121 |
| b=0.2 T-first x_resp=30 | Bessel | 7.664956e-09 | 6.1542985686e-07 → 6.1542985645e-07 | 6.2309481128e-07 → 6.2309481081e-07 | 6.23094811e-07 → 6.23094811e-07 | +0.0e+00 | +4.13e-16 | 65 |
| b=0.2 q-smooth x_resp=980 | producer | 1.567987e-09 | 1.8231073815e-05 → 1.8231073167e-05 | 1.8229505613e-05 → 1.8229504966e-05 | 4.38103580e-05 → 4.38103564e-05 | +0.0e+00 | +6.47e-13 | 1389 → 1381 |
| **b=0.2 q-smooth x_resp=100** (prompt 14's) | producer | 6.354813e-10 | 1.0395340696e-05 → 1.0395339845e-05 | 1.0394705011e-05 → 1.0394704160e-05 | 6.28480107e-05 → 6.28480056e-05 | +0.0e+00 | +8.51e-13 | 205 |
| b=0.2 q-smooth x_resp=30 | producer | 7.864000e-10 | 1.1906448103e-05 → 1.1906449535e-05 | 1.1905661727e-05 → 1.1905663159e-05 | 1.19056617e-05 → 1.19056632e-05 | +0.0e+00 | +1.43e-12 | 189 |

The old column agrees with the orchestrator's baseline run at the dispatch SHA to its printed
digits and in its solve counts, in every cell.

**Every other printed number that moved**, from a line-by-line diff of the final `ComputeTargets`
run's output against the orchestrator's baseline at the dispatch SHA (timings, wall-clock
throughputs and source line numbers in warnings set aside):
- `test_realistic_fixtures`'s printed rows: only the Levin solve counts, in six cells, as in the
  table (`b=0 T-first` 980 345 → 337 and 100 245 → 253; `b=0.2 together` 980 433 → 401;
  `b=0.2 T-first` 980 233 → 249 and 100 129 → 121; `b=0.2 q-smooth` 980 1389 → 1381). Every value
  is unchanged at the four digits printed.
- The realistic `[error bound]` block (`TestAnalyticOracle`'s `total_abserr` check, which builds the
  same Cases): worst realistic $|{\rm total}-{\rm analytic}|/{\rm abserr}$ $6.543\times10^{4}$ →
  $6.544\times10^{4}$ (`b=0 together 30`), worst abserr/|total| $6.629\times10^{-8}$ →
  $6.630\times10^{-8}$; per cell, in the fourth digit only: `b=0 T-first 100` Levin abserr
  $6.33\times10^{-18}$ → $6.32\times10^{-18}$; `b=0 q-smooth 980` abserr $4.707\times10^{-19}$ →
  $4.706\times10^{-19}$; `b=0.2 T-first 980` abserr $3.361\times10^{-19}$ → $3.366\times10^{-19}$
  (Levin $1.43\times10^{-20}$ → $1.47\times10^{-20}$, ratio $186.6$ → $186.3$); `b=0.2 T-first 100`
  $7.95\times10^{-9}$ → $7.94\times10^{-9}$ of |total|, ratio $74.73$ → $74.74$; `b=0.2 q-smooth`
  980 abserr $7.278\times10^{-20}$ → $7.280\times10^{-20}$, 100 ratio $948.1$ → $948.0$, 30 abserr
  $4.860\times10^{-18}$ → $4.862\times10^{-18}$. `0 of 36 cases report total_converged=False`,
  unchanged.
- `test_quadsource_knots`'s `[(e) group calls]`: **`7; 27; 27; 453×4` knots → `7; 29; 29; 499×4`**
  (deviation 10: the 60 amplitude samples now span $(332.3, 68.3)$, not $(1.78\times10^6, 68.3)$,
  so the stand-in spline has more knots inside the Levin intervals). Its assertion, that every
  group call is given the edges `production_edges` reads, value for value, holds.
- `[Q11] 275 modules scanned` → `277`: the import-boundary scan counts the two new modules.

### The breakages

```
=== breakage 1
FAIL  TestConsumerIsConsistent.test_b  (8 subtest(s); first: AssertionError: 1.0261927879325636e-05 not less than 7.131295914780145e-09)
pass  TestMatchingAtZInit.test_c
pass  TestProducerReproducesTheExactSolution.test_a_G
FAIL  TestProducerReproducesTheExactSolution.test_a_T  (8 subtest(s); first: AssertionError: 8.784028118063066e-06 not less than 7.6e-12)
pass  TestRoute.test_G_runs_on_the_fixtures_background
pass  TestRoute.test_T_runs_on_the_fixtures_background
=== breakage 2
pass  TestConsumerIsConsistent.test_b
FAIL  TestMatchingAtZInit.test_c  (8 subtest(s); first: AssertionError: 0.0003159093689849927 not less than 1e-13)
pass  TestProducerReproducesTheExactSolution.test_a_G
FAIL  TestProducerReproducesTheExactSolution.test_a_T  (8 subtest(s); first: AssertionError: 0.0009999972166320108 not less than 7.6e-12)
pass  TestRoute.test_G_runs_on_the_fixtures_background
pass  TestRoute.test_T_runs_on_the_fixtures_background
=== breakage 3
pass  TestConsumerIsConsistent.test_b
pass  TestMatchingAtZInit.test_c
pass  TestProducerReproducesTheExactSolution.test_a_G
FAIL  TestProducerReproducesTheExactSolution.test_a_T  (8 subtest(s); first: AssertionError: 1.9855955430597074 not less than 7.6e-12)
pass  TestRoute.test_G_runs_on_the_fixtures_background
FAIL  TestRoute.test_T_runs_on_the_fixtures_background  (8 subtest(s); first: AssertionError: 8.72289585162965 != 8.70874793151891)
```

Run on the final tree (after deviation 10's changes; the same output as on the first tree), one
process per breakage, `PYTHONPATH=. ./venv/bin/python var/handover-25/partA/breakages.py N`. Each
breakage is caught by the test the prompt names, and by no fewer:
1. Liouville–Green `omega`: **(b) fails** (phase $1.03\times10^{-5}$ against a bound of
   $7.1\times10^{-9}$), on all eight rows; (a) for $T$ fails too ($T'$ is rebuilt from the stored
   `omega`, $8.8\times10^{-6}$); (c) passes (the match does not read the stored rows).
2. Match perturbed by $10^{-3}$ rad: **(a) fails** ($1.0\times10^{-3}$ of the envelope) and
   **(c) fails** ($3.2\times10^{-4}$), all eight rows; (b) passes (the rows are consistent with
   themselves).
3. $w$ off by $10^{-3}$: **(a) fails** (1.99 of the envelope: the phase is off by $O(1)$ rad by
   $x = 1000$), all eight rows; `TestRoute` fails too (the background is not the fixture's);
   (b) and (c) pass.

File hashes (sha256) before and after the three runs, identical:
```
64ccdcf40f118840eb41f778b3f96995c085bc1164f8a978def152ff2f285e44  ComputeTargets/tests/realistic_producers.py
6b89561009db142c28ae62b3ecdf6b39f0df8b3273d550fb5ce5a2a2ff9c0fa3  ComputeTargets/tests/test_realistic_producers.py
11dba6bf2fb6fde51cd3d67672eac852620c02084bbf61fdadaeeb03d734d0b6  ComputeTargets/tests/test_quadsource_integral.py
5326e211662821abcf1980e924bc35e817f80f6f6912403bcb8e5ec8a1d5610d  ComputeTargets/tests/test_quadsource_knots.py
```

### The eight roots, serially, after

Run 01:10–01:35 GMT on 2026-12-18 on the final tree (`var/handover-25/partA/roots_final/`; the
tree record there lists the uncommitted files and their sha256, identical to the hashes above),
one root at a time:

| root | dispatch SHA (orchestrator) | after Part A |
|---|---|---|
| AdaptiveLevin | 171 OK | 171 OK |
| Collocation | 26 OK | 26 OK |
| ComputeTargets | 853 OK | **859** OK (+6: `test_realistic_producers`) |
| CosmologyModels | 39 OK | 39 OK |
| LiouvilleGreen | 156 OK (skipped 1) | 156 OK (skipped 1) |
| ObjectFactories | 287 OK | 287 OK |
| RunDrivers | 137 OK (skipped 1) | 137 OK (skipped 1) |
| tools | 75 OK | 75 OK |

No count falls; `ComputeTargets` rises by exactly the six tests added. The first run of the roots,
before deviation 10 (01:00 GMT, `var/handover-25/partA/roots/`), had the same counts with three
`ComputeTargets` errors; that run is the reason for deviation 10.

## Observations not acted on

- **B2's harness imports `Case`.** After this commit `Case(exact=False)` is Part A's fixture, so
  Part B's control "B2's `R` at the dispatch SHA" must run from a checkout of `fa91dc6a8`, not from
  this branch. Not an issue; a note for Part B.
- **`TestHandOverSeam` (f) and (g) still run on exact-envelope `FakeTkWKB` rows**
  (`production_seam_inputs`), not on the producer's. They test the seam's index arithmetic, which
  the row source does not change; left as the prompt says (`Fixture`'s functions and their tests
  stay). Not an issue.
- **The realistic $G$ consumer between sources at $b = 0.2$** reads $\sim10^{-11}$ of amplitude
  against `exact_G` ($6.8\times10^{-11}$ worst, `q-smooth` 980), about twenty times
  `BesselPhaseGk`'s at the same cells; at $b = 0$ it is $\le5\times10^{-13}$. It is the source-grid
  spline of the log-amplitude and the phase residual, prompt 29's territory (the $G$ geometry), and
  six orders below every cell's Levin part. Recorded here for Part B's `G` term; no issue opened.

## State handed to Part B

- `Case(exact=False)` now builds its $T$ rows by `realistic_producers.produce_T` and, in 14 of 18
  `test_realistic_fixtures` cells, its $G$ by `ProducerGk`. The produced $T$ is built afresh for each
  `Case` (about 0.1 s per row); a `ProducerGk` takes 1–5 s per cell.
- Part B's `R` uses the same `Case`; its $G$ term is `ProducerGk`'s wherever
  `producer_can_drive_G(k, w, z_resp)` holds, `BesselPhaseGk`'s elsewhere. Part A did not run the
  ladder's cells: at $x_{\rm resp}$ up to $10^8$ `ProducerGk`'s grid runs down to
  $x_G = 10\,x_{\rm resp}$, so its cost there should be measured on a cell before the launch.
- The control "B2's `R` at the dispatch SHA" must run at `fa91dc6a8` (above).

---

# Part B

## The decision questions (Part B)

The numbers are SEAM-RESIDUE.md §8's, from the residue run `handover-25-residue-20261218T094448`
and the references run `handover-25-refs-20261218T102718`.

3. **`f` and `Tnum` carry all of $D$ at every rung.**
   - `together`: `f` is 0.907–0.988 of $D$ and `Tnum` 0.012–0.093;
   - `T-first`: `f` is 1.106–1.126 of $D$ and `Tnum` $-0.126$ to $-0.106$;
   - `q-smooth`: `Tnum` is 0.9985–1.0001 of $D$ and `f` $\le0.0015$.

   **`f` bounds $D$ on `together` and `T-first`, and `Tnum` on `q-smooth`.** `Tphase`, `Tamp` and
   `G` are each at most $2.1\times10^{-4}$ of $D$. Every rung is additive, with interactions
   $\le4.2\times10^{-11}$ in $N$.
4. **Yes.** `Tphase` and `Tamp` are *below* `terms.md`'s level in all 64 verdicts:
   - `Tphase` at most $2.9\times10^{-10}$ of the scale, 0.0020 of $L_{\rm phase}$ (`q-smooth`
     $10^4$);
   - `Tamp` at most $4.3\times10^{-11}$, 0.0026 of $L_{\rm amp}$ (`together` $10^7$).
5. **Yes.** 8 of 8 referenced `G±q±r` calls are honest. The worst is 0.101 of its declared error
   (`G+q-r` at 980); at $10^8$ the worst is 0.024.
6. **`Tphase` is flat** ($\le2.9\times10^{-10}$ of the scale, its sign not constant on any shape).
   **`G` is not:** $A_G$ grows as $x_{\rm resp}^{0.91\text{–}1.07}$, to $-2.74\times10^{-9}$ in
   $N$ at `together` $10^8$. It tracks Part A's (a), which grows as
   $(1.8$–$4.5)\times10^{-16}x_{\rm resp}$ to $3.75\times10^{-8}$ of the envelope at $10^8$. Opened as
   `[25-the-g-term-and-the-stored-rows-grow-with-x-resp]`.

## What shipped (Part B)

No production code and no test changed: no `.py` outside `docs/handover/residue-25/scripts/`. The
records commit holds the following.
- **[`docs/handover/SEAM-RESIDUE.md`](../../../docs/handover/SEAM-RESIDUE.md) §8**, dated and
  additive; §0–§7 untouched.
- **`docs/handover/residue-25/scripts/`**, byte-identical to what ran in
  `var/handover-25/` (checked by `diff -r` and `cmp`):
  - `r25_cells.py`, the successor of B2's `b2_cells.py`: the five terms, `HybridT` with
    `segment_for`, and the 13 objects. SHA-256 `b280e560…`;
  - `r25_checks.py`, the §2.4 checks (`8070c027…`), and `run_checks.sh`;
  - `r25_driver.py` (`af2b2ce4…`) and `r25_launch.py` (`39a1d571…`), the registered run;
  - `r25_tables.py` (`bfc16b8a…`), the successor of `b2_tables.py`. It keeps Tables 1–6 and adds
    Table 7 ($A$ against $B$), Table 8 (the level) and Table 9 (the Liouville–Green term against
    `f` and `Tnum`);
  - `partA_carry.py` (`edc91222…`), Part A's (a) and (b) in the form `terms.md`'s level uses;
  - `b2r_control.py` (`220b179d…`) and `b2r_score.py` (`f176ede2…`), B2's `R` at the dispatch
    SHA, and its score;
  - `build_r25.py` (`0a439c74…`), `refs_driver.py` (`b76a92fe…`), `refs_launch.py`
    (`a09eb960…`) and `refs_score.py` (`0180fff7…`), the references and their score;
    `refs_score.py` is the successor of `score_1e8.py`;
  - `time_build.py` (`ad69dc6b…`), the cost of building a $10^8$-class cell, measured at
    $3\times10^7$;
  - `offladder/`, the scripts' tests at `together` 300. `probe_build.py`, from
    `var/handover-25/refs/`, captured the four calls' spans and edges before the references;
  - `diagnosis/knots_980.py`, the completeness failure's diagnosis;
  - `controls/run_b2r.sh`.
- **`docs/handover/residue-25/out/`:**
  - `tables.md` and `refs.md`;
  - `state/`: `terms.md`, every check's first and final outputs, the estimate and the projection,
    the hashes at `terms.md`, at the launch and at the references' launch;
  - `controls/`, `offladder/` and `diagnosis/`;
  - `run-residue/`: both runs' `manifest.json`, `status.json`, `stdout.log` and `stderr.log`
    copied from the main checkout's `var/runs/`. Also the residue run's `summary.json` and
    `checkpoint.jsonl` (1.9 MB);
  - `run-refs/`: the references run's checkpoint without its per-segment fit lists (deviation 21).
- **The boards and the index:** this log, the `handover` board, the `GkTk-remedial` and
  `source-remediation` boards, and `docs/OPEN_ISSUES.md`.
- **`docs/UNFORMATTED_RECORDS.md`** gains `docs/handover/residue-25/scripts/`. Five of its files are
  not `black`-clean: `time_build.py`, `offladder/completeness_300.py`,
  `offladder/segment_for_300.py`, `offladder/probe_build.py` and `diagnosis/knots_980.py`.

## Deviations from the prompt (Part B)

### 11. `terms.md` written before the checks that integrate at ladder rungs, not "last" — IMPLEMENTATION CHOICE

§2.4 item 6 says `state/terms.md` is written last, after the checks. The dispatch and §2.4 also say
no cell of the ladder runs before `terms.md` exists. Completeness, determinism, transparency, the
E controls and the geometry control all run ladder cells' objects at ladder rungs. So `terms.md`
was written first (mtime 02:20:01 UTC), after the scripts, their off-ladder tests and B2's `R`
controls. The checks ran after it, from 02:20:06 to 02:25:28 UTC (`out/state/checks.log`), and
the two re-runs of deviations 13 and 14 from 09:42 to 09:44 UTC. Nothing in `terms.md` depends on a check's result, and it was not edited afterwards.
`terms.md`'s own opening paragraph records the order.

### 12. `HybridT.segment_for` added — STRUCTURALLY REQUIRED

Since prompt 22, `QuadSourceIntegral._segment_of` reads an oscillatory $T$ through
`segment_for`. B2's `HybridT` forwarded unknown attributes to the real object, so through it every
$T$ delegation would have been bypassed on the oscillatory sub-intervals. Off the ladder at
`together` 300 with it removed, R − all five misses `exact_with_the_geometry_of(R)` in the 10th
figure of `WKB_Levin` (`out/offladder/segment_for_300.out`); with it, they agree bit for bit. It is
structural and in no term. §2.2 foresaw "a piece or segment accessor".

### 13. Completeness (ii): the comparator carries R's friction table, on the user's ruling — STRUCTURALLY REQUIRED

The first completeness check failed (ii) at `together` 980 by $1.5\times10^{-26}$ in `total`, 0.006
of the declared error (`out/state/check_completeness_first.*`). That is §5's stop "completeness
fails", so Part B stopped and asked. The diagnosis (`scripts/diagnosis/knots_980.py`,
`out/diagnosis/knots_980.out`):
- `_phase_group_knots` reads each $T$'s friction table `_friction_F` as Levin knots, 648 per call;
- `HybridT.__getattr__` exposes R's table, while `exact_with_the_geometry_of(R)` has none;
- so the two subdivide differently, and the difference is the knots, not a value.

Options were put to the user. **The user's decision, 2026-12-18, verbatim:** "Option (b) for ruling
1, and yes to ruling 2". Under option (b), the friction table is geometry kept from R, like the
regions and segments, so (ii)'s comparator is given R's `_friction_F`. Only `r25_checks.py`
changed. The mapping in `r25_cells.py` and `terms.md` stayed as written. The re-run holds bit for
bit in all four fields of (i) and (ii) (`out/state/check_completeness.txt`).

### 14. Construction scored on construction only; Part A's (a) recorded per rung, on the user's ruling — STRUCTURALLY REQUIRED

The construction check as first written also asserted Part A's (a) bar, $7.6\times10^{-12}$ of the
envelope, on every rung's rows. It failed that bar at the ten rungs from $10^5$ upward, with
nothing wrong in the construction (`out/state/check_construction_first.*`). (a) grows as
$(1.8$–$4.5)\times10^{-16}x_{\rm resp}$ (SEAM-RESIDUE §8.5). Ruling 2 of the same decision: construction
is scored on construction alone (208 objects built, the right classes, R's geometry kept), and (a)
is recorded per rung as a measurement. The first output is kept, and `terms.md` is left as it is,
including the level fixed from (a) on the test rows. The growth is the new issue
`[25-the-g-term-and-the-stored-rows-grow-with-x-resp]`.

### 15. The scale is `TestAnalyticOracle`'s, and the carry's basis is Part A's test rows — IMPLEMENTATION CHOICE

§2.3 asks for a level "fixed from Part A". `terms.md` takes the scale in which prompt 14's stop
number is expressed, converted to $N$. It carries Part A's (a) and (b) through a per-factor bound
with a margin of 10. Its stated assumption is that the perturbation cancels as the integral does.
(b) was measured on the eight test rows ($x\le1000$) only. The ladder's verdicts sit at
$\le0.0026$ of the level, so the choice decides nothing here. The $B$-side error bars reach 0.77 of
$L_{\rm amp}$, so a tighter level would have left $B$-side verdicts *undecided* (§8.4).

### 16. Two off-ladder rungs — IMPLEMENTATION CHOICE

The scripts were tested at `together` $x_{\rm resp}=300$ (all 13 objects, completeness, and
`segment_for`), which is not a rung. A $10^8$-class cell's build cost was measured at $3\times10^7$
(`out/offladder/time_build_together_3e7.json`), as Part A's handover asked. Neither value enters
any table.

### 17. The driver's `--offladder` mode — IMPLEMENTATION CHOICE

`r25_driver.py` takes `--offladder X` so that the off-ladder test ran the same code path as the
run, writing to `out/offladder/driver300/`. The registered run did not use it.

### 18. B2's `R` control run from a `git archive` of the dispatch SHA — IMPLEMENTATION CHOICE

B2's harness imports `Case`, which Part A changed. So the control ran from
`git archive fa91dc6a8`, extracted at `var/handover-25/dispatch-tree/` and not committed. The
wrapper `b2r_control.py` checks `b2_cells.py`'s SHA-256 (`0a8ae0eb…`) and runs it by `runpy`. It
records the file each relevant module was imported from (`out/controls/*.imports.json`): none came
from outside the tree. A worktree would have needed a branch or a detached checkout in the main
repository; the archive touches neither.

### 19. The references' edges taken from the call's own knots — IMPLEMENTATION CHOICE

`build_r25.py` captures each `G±q±r` call as R makes it. Its Filon edges are the call's own
production knots, which the probe found identical to B2-AT-HEAD's `tolerant_edges` construction:
973 edges at 980 and 3,978 at $10^8$.

### 20. All four calls referenced at 980 — IMPLEMENTATION CHOICE

B2-AT-HEAD referenced two calls at 980. §2.6 names "the four `G±q±r` calls", so all four were
taken at both rungs: eight calls, four readings each, 32 readings. The 980 readings cost 767 s.

### 21. The references' checkpoint committed without its segments — IMPLEMENTATION CHOICE

The full checkpoint is 28 MB, almost all of it each reading's per-segment fit list. As
B2-AT-HEAD did, the committed copy replaces each reading's `segments` with `segments_dropped`
(their count). Every value, error, scatter and timing is kept, and `refs.md` regenerates from it
byte for byte. The full file stays in the main checkout's `var/runs/`.

### 22. The residue run's checkpoint committed — IMPLEMENTATION CHOICE

B2 committed tables, not its checkpoint. Here the 1.9 MB `checkpoint.jsonl` is committed so that
`tables.md` and every §8 figure regenerate from the record: `r25_tables.py` on it reproduces
`tables.md` byte for byte.

### 23. A successor tables script, not B2's — STRUCTURALLY REQUIRED

B2's `b2_tables.py` knows B2's terms (`Trep`, `TLG`) and is a record that §3 says not to edit. So
`r25_tables.py` was written for the new terms, with Tables 7–9 for §2.7's new comparisons.
`refs_score.py` likewise succeeds `score_1e8.py` and scores both rungs.

### 24. Five record scripts not `black`-clean — IMPLEMENTATION CHOICE

They are records of what ran, so they are not reformatted. The directory is added to
`docs/UNFORMATTED_RECORDS.md`, as §5 directs.

## Verification performed (Part B)

- **The checks before the launch** (`out/state/check_*.txt`): construction (208 objects),
  completeness bit for bit (after deviation 13), determinism (E, E′, R), transparency, the E
  controls, the geometry control and the stationary scan (no sign change; nearest approach 0.0226).
- **`terms.md` before the manifest:** its mtime is 02:20:01 UTC and the manifest's 09:44:49 UTC.
  `hashes_at_terms.txt` and `hashes_at_launch.txt` show `r25_cells.py` unchanged between them.
- **The runs.** In `runregistrykit list` at the main checkout, both are `done` with exit code 0.
  The residue run is 208/208 `ok`, with no `not reached`; the references run is 32/32. Both stderr
  logs are empty.
- **Reproduction.** `r25_tables.py` on the committed checkpoint reproduces `out/tables.md`, and
  `refs_score.py` on the committed refs checkpoint reproduces `out/refs.md`. Both were checked with
  `cmp`.
- **§8's figures** were re-derived from the checkpoint in-process:
  - the tightest $B$-side verdict, 0.774 of $L_{\rm amp}$ at `together` $10^7$;
  - the new R's $N$ at 980 and $10^8$ against B2's `R` at the dispatch SHA, $1.06\times10^{-12}$
    and $1.47\times10^{-9}$.
- **The scripts are byte-identical to what ran** (`diff -r`, `cmp`); `black --check` lists the five
  of deviation 24.
- **The eight roots were not re-run:** Part B changes no `.py` outside its record directory.

## Observations not acted on (Part B)

- **B2's `R` control is not like for like** (SEAM-RESIDUE §8.1). At the dispatch SHA, B2's harness
  builds a consistent fixture, because since prompt 22 the fixture stores the exact `M`, `dlnM_dz`
  and `omega`. B2-AT-HEAD's references were taken for 07c's integrand. So the control's
  "dishonest" scores, $1.6\times10^4$–$9.3\times10^5$, are not a verdict on the driver.
  - `terms.md`'s "The baseline" calls that $T$ "B2's, the inconsistent one". That was written
    before the comparison showed otherwise, and is left as written.
  - The question it was to answer has no fixture to be asked of at the dispatch SHA. No issue is
    opened, since nothing is wrong in the code.
- **`terms.md` says "eleven accessors, each in exactly one term" but lists ten:** nine in terms
  and `segment_for` in none. §8.1 states the count. `terms.md` is left as written.
- **The `handover` board's §3 count is unchanged by this prompt:** one entry closed and one
  opened. Counted at the records commit, it holds nineteen before the change and after it.
- **The $B$-side of the level test is resolved by R's error bar** at `together` $10^7$, up to 0.77 of
  $L_{\rm amp}$ (§8.4). Recorded in §8.7; not an issue.
