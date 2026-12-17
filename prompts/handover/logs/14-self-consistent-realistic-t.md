# Log 14 — B2a: give the realistic $T$ production's Liouville–Green construction

> **Committed 2026-12-17 as the record of the stop, on the user's word; prompt 14 is superseded by
> prompt 25** (board preamble, "Re-planned 2026-12-17"). This log, `omega_scaling.py` and its output
> are copied unchanged from the worktree `SecondaryGWKit-handover-14` (branch `handover-14-b2a`, at
> the dispatch SHA `c9a59b066`). The uncommitted Part A edits to the two test modules are kept as
> [`docs/handover/b2a/partA-uncommitted.patch`](../../../docs/handover/b2a/partA-uncommitted.patch),
> the worktree's `git diff` at that SHA. They are against `build_and_store`, which prompt 23 deleted,
> and do not apply in meaning at today's tree. The phase repair (prompts 20–24) removed the stop's
> cause: production's $T$ no longer carries the Liouville–Green `omega`.

**Prompt:** [`prompts/handover/14-self-consistent-realistic-t.md`](../14-self-consistent-realistic-t.md).
Part A (§1, the fixture and its tests) and Part B (§2, B2's attribution re-taken).
**Commits:** on branch `handover-14-b2a` in the worktree `SecondaryGWKit-handover-14`, cut at the
dispatch SHA `c9a59b0`:
- Part A: "Give the realistic T production's Liouville-Green construction" (this log's Part A
  half; the SHA is the commit's own and is given in the report, not embedded here);
- Part B: not started.

**Model:** Claude Opus 5.5, in a fresh-context subagent on the laptop.
**Date:** 2026-12-13
**Result (Part A):** BLOCKED at a §5 stop, uncommitted: **an existing test fails after Part A.**
§1.1 is implemented by the preferred route, production's own producer driven offline, on the
fixture's `FakeModel` with its `cs_tau` a table (deviation 1). Tests (a)–(d) pass and each
breakage of §1.2 item 3 is caught. But `TestAnalyticOracle.test_realistic_fixtures` fails at one
cell, `b=0.2 q-smooth x_resp=100`: Levin part $9.032\times10^{-4}$ of scale against
`REALISTIC_LEVIN_THRESHOLD = 5e-4` (was $4.786\times10^{-5}$). The cause is measured below
(Existing tests): at $b = 0.2$ the Liouville–Green `omega` differs from the exact phase rate at
$O(x^{-2})$, and the realistic $T$ now carries the resulting frozen phase offset, $-2.84\times10^{-3}$
rad. No tolerance was changed; the seven roots were not run; the board is not updated; nothing is
committed. Part A was interrupted once by an API usage limit, after the baseline capture and
before any edit to the worktree, and resumed with the worktree clean at the dispatch SHA.
**Result (Part B):** not started.

## Gate

Taken 2026-12-13 at 09:39:51 GMT, in the worktree:

```
$ pwd; git rev-parse HEAD; git status --short; git branch --show-current
/Users/ds283/Documents/Code/SecondaryGWKit-handover-14
c9a59b066dfcdace110d51ffd343a1250e47617f
                                  (empty)
handover-14-b2a
$ shasum -a 256 docs/handover/b2/scripts/b2_cells.py
0a8ae0ebdf6ff0727a46d3f8b02eca14ae2aa51df329a4d266674ca04519f931  docs/handover/b2/scripts/b2_cells.py
$ git diff --stat 5573c5e8 c9a59b066dfcdace110d51ffd343a1250e47617f -- AdaptiveLevin ComputeTargets LiouvilleGreen Quadrature config
                                  (empty)
$ uptime
 9:39  up 19 days,  3:12, 3 users, load averages: 3.01 3.82 5.60
```

`./venv/bin/python -m runregistrykit list`, run from the main checkout: "131 run(s) under
.../var/runs: 129 finished, 2 unknown; 45 with no host recorded". None is `running` or stale; the
word "running" appears only in the stage or purpose text of finished runs. The two `unknown` are
`a3-pilot` and `a3-pilot-resume`, which predate the registry. The seven roots' counts at the
dispatch SHA came from the orchestrator (Verification, below). The Gate passes.

## What shipped (Part A)

**`ComputeTargets/tests/test_g_phase_reanchor.py`, `_TableCsTauFixture`** (:487–:514):
- new `cs_tau_primitive(self, model) -> TablePrimitive`: the table `exact_envelope_model()` built
  inline before, moved out unchanged (same nodes, integrand, order, shift and label), so that two
  models can carry it;
- `exact_envelope_model()` now calls it; its output is bit-identical (the module's 12 tests and
  every number they print are unchanged);
- new `production_model(self) -> FakeModel`: `FakeModel(self.w, self.model.H0)` with `cs_tau`
  replaced by `cs_tau_primitive(model)` and everything else, `friction_F` included, `FakeModel`'s
  own. `FakeModel` is now imported from `test_tk_source_functions`.

**`ComputeTargets/tests/test_quadsource_integral.py`:**
- module docstring: the "realistic" bullet says the Liouville–Green samples are now computed and
  stored by production's producer (phase LG-integrated, amplitude from the model's own
  `friction_F`, matched at $z_{\rm init}$), that until B2a they were exact Bessel samples read
  against LG `omega` and `dlnM_dz`, and, in what is still not production's, that $T$'s
  `friction_F` is `FakeModel`'s closed form, not a table;
- imports: `cos`, `expm1`, `sin`; `mpmath`; `TkWKBIntegration`; `Tk_omegaEff_sq_correction`;
  `RHO_GAUSS_ORDER`; `test_tk_wkb_phase` as `tk_wkb` (a module import, so that unittest does not
  collect `TestRadiationValue` a second time here) and its `STORE_ALGEBRA_REL_TOL` and
  `build_and_store`; `wkb_reference.to_redshift_array`;
- new `class ProducedTkWKB(producer, model)` (:284): the realistic `Tk_WKB`, carrying the
  producer, the model it ran on, and its `values` (a list of its own, so a test can drop samples
  from it as `TestHandOverSeam` does), `sin_coeff`, `cos_coeff` and `z_init`;
- new `production_Tk_inputs(fixture, include_z_init=False) -> (Tk_numeric, ProducedTkWKB)`
  (:307): `build_and_store(fixture.production_model(), fixture.k, z_init, z_WKB, T_exact(z_init),
  Tprime_exact(z_init))`, with a sample at $z_{\rm init}$ prepended when `include_z_init`;
- `Case.__init__`, realistic branch (:475–:507): `Tq_inputs`/`Tr_inputs` are
  `production_Tk_inputs(Pq/Pr)` (were `exact_Tk_inputs`); the builder reads each row against
  `Tk_WKB.model` when it is a `ProducedTkWKB`, and otherwise against the fixture's
  `exact_envelope_model()`, built when first asked for (deviation 2). The comment says so;
- new helpers `_wkb_abscissae(fixture)` (:1203) and `constant_w_derivative(model, k, u, quantity,
  order)` (:1218), the latter mpmath at 50 digits of $\varphi'$ or $\ln\omega$ on `FakeModel`'s
  constant-$w$ background, $C_T = c_0/(1+z)^2$ with $c_0$ read from production's
  `Tk_omegaEff_sq_correction` at $z=0$;
- new `class TestRealisticTIsProductions` (:1261), on `Case(0.0, SHAPES[0] ("together"), 100.0,
  exact=False)`, reading the $T$ objects `build_partition` gives the integral:
  - `test_a_consistency` (§1.2 (a));
  - `test_b_matching_at_z_init` (§1.2 (b));
  - `test_c_truncation_is_the_physical_one` (§1.2 (c)), with `TRUNCATION_LAW_FACTOR = 1.5`;
  - `test_d_the_producer_runs_on_the_fixtures_background`, the route's check (deviation 3).

No production file changed. `Fixture.exact_functions`, `LG_functions` and their tests are
untouched. The numeric $T$ samples, production's seam (`drop_first_WKB_sample=True`), the table
`cs_tau` with $z_{\rm init}$ off a node, and B2's $G$ are unchanged.

## Deviations from the prompt (Part A)

### 1. The route: the producer, on `FakeModel` with a table `cs_tau` — STRUCTURALLY REQUIRED

The prompt prefers production's own producer, driven offline as `build_and_store` does, and
allows two fallbacks if `Case`'s `FakeModel` cannot drive it. It cannot as it stands:
`build_and_store(Pq.model, …)` raises `AttributeError: 'ClosedFormPrimitive' object has no
attribute 'table'`, because `WKB_phase_function` reads its leading primitive's `CumulativeTable`
and node limbs (`cs_tau.table`, `delta_parts`, `node_limbs`), which `FakeModel`'s closed-form
`cs_tau` does not have. The smallest background it runs on is `FakeModel` itself with `cs_tau`
replaced by the table `_TableCsTauFixture` already gives `exact_envelope_model()`: the realistic
$T$ has been read against that table since B2, it agrees with `FakeModel`'s closed form to
$1.8\times10^{-15}$ (Tq) and $3.5\times10^{-15}$ (Tr) relative over the region (test (d)), and
`friction_F` stays `FakeModel`'s own, which is what §1.1 asks the amplitude to be built from.

So the route is the preferred one, production's code end to end (`WKB_phase_function`'s
undecorated function for the compute payload, the shipped `TkWKBIntegration.store()` for the
matching and the stored fields), on a background given the one primitive the producer needs.
That is the first fallback's background change in its smallest form, not its formula
reproduction; no formula of the producer is re-implemented, so the second fallback's agreement
check does not arise. Test (d) asserts the background is the fixture's.

### 2. Exact-envelope rows a test injects are read against `exact_envelope_model()` — IMPLEMENTATION CHOICE

`TestHandOverSeam`'s tests (f) and (g) (B1's) put exact-envelope rows (`production_seam_inputs`,
which is `exact_Tk_inputs(Fixture(…, drop_first_WKB_sample=True))`) in place of the realistic
rows and build $T$ with `case.Tk_builder`. Those rows' `friction` samples are backed out from the
exact Bessel envelope. Read against the producer's `FakeModel` they are refused by
`TkSourceFunctions`' friction cross-check (5.6e-6 against a tolerance of 1e-12), so a builder that
read every row against `production_model()` would make both tests error.

Alternatives considered: (i) read every row against the producer's model, and stop because two
existing tests then fail; (ii) remove the two tests' swaps, so they run on B2a's $T$, which
changes what two existing tests measure (test (g)'s $N+9/8$ against A2's closed cell); (iii) read
each row against the background it was produced for. (iii) is production's own rule (a row and
its background come from one store), leaves both tests bit-identical to the dispatch SHA, and
changes nothing they assert. It was taken. Since B2 the swap in (f) and (g) had been a no-op (the
swapped-in rows were the realistic rows); since B2a it is not, and those two tests now run on
exact-envelope $T$, as they did at dispatch. Whether they should move to B2a's $T$ is left to the
orchestrator (Observations, item 1).

### 3. Test (d), the route's check, added — IMPLEMENTATION CHOICE

§1.1 asks the log to say which route was taken and why; §1.2 lists three tests. The route rests on
two facts a later change could silently break: that the producer runs on the fixture's background
(not a stand-in that only happens to work) and that the row is what `store()` stores. (d) asserts
both: a `FakeModel` of the fixture's $w$ and $H_0$, read by the same object the producer ran on;
`cs_tau` a `TablePrimitive` within $10^{-13}$ relative of the closed form; `friction_F` not a
table, and every stored `friction` sample bit-identical to `friction_F(z) - friction_F(z_init)`;
a `TkWKBIntegration` at `RHO_GAUSS_ORDER`, `cos_coeff` 0, every sample carrying
`theta_residual`, on the fixture's `z_WKB`. Alternative: put this in the log only. A test was
preferred because breakage 3 shows it is the one check that names a wrong background directly.

### 4. Test (b) on a second producer row with a sample at $z_{\rm init}$ — IMPLEMENTATION CHOICE

The realistic row starts at the switch node, one grid step below $z_{\rm init}$, and its phase
spline is not defined above its first sample (`_check_WKB` and the phase's `_clamped_u` refuse
$z_{\rm init}$). So (b) runs the producer once more on $[z_{\rm init}] + z_{\rm WKB}$, asserts every
other sample of that row bit-identical to the realistic row's (`theta_div_2pi`, and the hex of
`theta_mod_2pi`, `theta_residual`, `friction`, `H_ratio`) together with `sin_coeff` and
`cos_coeff`, and evaluates that row's `TkSourceFunctions` at $z_{\rm init}$. Alternatives:
extrapolating the realistic row's spline above its first sample (not what production evaluates),
or checking `store()`'s algebra on the raw coefficients (which tests the producer, not the $T$ the
integral reads). The tolerance is the producer's own `STORE_ALGEBRA_REL_TOL = 1e-12`, the bound
`test_tk_wkb_phase` holds `store()`'s matching to.

### 5. Test (c)'s reference is measured live, and (a)'s phase bound is an end-effect estimate — IMPLEMENTATION CHOICE

(c): `TestRadiationValue`'s $x_i^{-3}$ law is applied to its own measurement at $x_i = 24$, taken
at test time by its own method (`tk_wkb.TestRadiationValue(...)._run(24.0)`, 0.3 s), rather than a
number copied into the test, so that the law and the realistic $T$ are scored by the same code on
the same tree. The factor 1.5 either way is stated in the test: `TestRadiationValue` holds the law
within its ratio bounds, $3\times10^3$ to $6\times10^3$ against $(400/24)^3 = 4630$ (0.65 to 1.30),
over a factor 16.7 in $x_i$; here it is carried over a factor 1.26 (24 to 19.12) and to $x = 10^3$
instead of $10^4$.

(a), phase half: the prompt asks for a bound from the residual spline's derivative error. A
complete cubic spline's is at most $h^3|\varphi''''|/24$ (Hall & Meyer 1976), but
`TkSourceFunctions`' spline is not-a-knot, and before the test was written the mismatch was
measured at its end sample at 4.4 times that value (interior below $10^{-2}$ of it), on this
Case at $b = 0$ (4.41) and at $b = 0.2$ (4.39). The bound taken is $h^3\max|\varphi''''|/4\,/\min|\omega(1+z)|$, the
derivative error at the end of the cubic through four equispaced samples (six times the complete
spline's), and the test prints the fraction of it used. This is an estimate of the right order for
the end effect, not a theorem for the not-a-knot spline; the docstring says so.
(a), amplitude half: $M$ and `dlnM_dz` share no spline, so their mismatch is zero by construction
and what is measured is the central difference's own error at $h_{\rm fd} = 10^{-4}$ in $u$
(chosen from a scan: $10^{-5}$ is rounding-dominated at $7.2\times10^{-11}$, $10^{-3}$
truncation-dominated at $8.7\times10^{-10}$, $10^{-4}$ gives $7.8\times10^{-12}$), bounded by
$h_{\rm fd}^2\max|(\ln M)'''|/6 + \delta/h_{\rm fd}$ with $\delta = 8\,\epsilon\,(1 + |\ln|M|| +
|F(z)| + |F(z_{\rm init})|)$.

### 6. Breakages applied at run time, not by editing the file — IMPLEMENTATION CHOICE

Each breakage is a `mock.patch` applied by a driver script around a run of
`TestRealisticTIsProductions` and removed when the run ends, so "reverted" holds by construction;
the two edited files' SHA-256 were checked unchanged after the three runs. The driver is not
committed (it is not a test, and §1.3 allows only test modules, the log and the board); its text
is reproduced under Verification.

## Verification performed (Part A)

All on the laptop, in the worktree, `PYTHONPATH=.`, no Ray, no datastore, no lock.

### The new tests

`TestRealisticTIsProductions`: 4 tests, OK, 1.1 s. What they print (both factors; Tq at
$k = 10^4$, Tr at $k = 1.2\times10^4$, $b = 0$, `together`, $x_{\rm resp} = 100$; 172 Liouville–Green
samples each, the switch node one grid step below $z_{\rm init}$):

- **(a) consistency.** Over 343 abscissae per factor (the samples and the midpoints between them):
  - phase: $\max|\theta' - \omega(1+z)|/|\omega(1+z)| = 5.7923\times10^{-9}$ for both factors, at the
    switch node ($x = 19.564$; Tq $z = 294.10588$, Tr $z = 353.12705$); bound
    $8.2589\times10^{-9}$ ($h = 0.023006$, $\max|\varphi''''| = 5.2939\times10^{-2}$), 0.70 of it.
    Both factors agree because the fixture scales with $x$;
  - amplitude: $\max|{\rm d}\ln M/{\rm d}z - {\rm FD}|/|{\rm d}\ln M/{\rm d}z| = 7.80\times10^{-12}$
    (Tq, $z = 280.84$) and $6.59\times10^{-12}$ (Tr, $z = 12.657$); bounds $2.63\times10^{-10}$ and
    $2.70\times10^{-10}$, 0.03 and 0.02 of them.

  **This is the fixture's measure of production's own mismatch**: $5.8\times10^{-9}$ relative
  between the phase the Levin driver oscillates with and the `omega` it is given, at the fixture's
  $x_T = 19.1$ on 100 samples per decade, and zero to rounding in the amplitude. B2's fixture
  had the exact Bessel phase against LG `omega`, a mismatch of $1.03\times10^{-5}$ at the same
  point (breakage 1).
- **(b) matching at $z_{\rm init}$.** Tq: $T$ $-7.7959996336445661\times10^{-3}$ against the same,
  0 of the envelope; ${\rm d}T/{\rm d}z$ $-2.1587744876237113\times10^{-4}$ against
  $-2.1587744876237110\times10^{-4}$, $5.2\times10^{-17}$ of envelope × $\omega$. Tr: $T$
  $2.1\times10^{-16}$ of the envelope, ${\rm d}T/{\rm d}z$ 0. Tolerance $10^{-12}$
  (`STORE_ALGEBRA_REL_TOL`). `sin_coeff` $2.0650444393\times10^{-3}$ (Tq), $1.8851190361\times10^{-3}$
  (Tr); $\theta(z_{\rm init}) = -1.8927136066970713$ (Tq). Every other sample of the extended row
  bit-identical to the realistic row's.
- **(c) truncation.** `TestRadiationValue` at $x_i = 24$: $3.8118\times10^{-5}$ (its own print:
  263 samples, worst at $x = 2527.4$). Both factors: $x_T = 19.1192$, max $|T - T_{\rm exact}|$/envelope
  $= 6.9357\times10^{-5}$ at $x = 758.76$ over $x \in [19.564, 1000]$; the law gives
  $3.8118\times10^{-5}\,(24/19.1192)^3 = 7.5396\times10^{-5}$; ratio **0.920**, inside $[1/1.5, 1.5]$.
  The realistic $T$ now carries the Liouville–Green truncation `[00-tk-lg-truncation-floor]` records,
  at the size the radiation law predicts for this hand-over.
- **(d) route.** Tq and Tr: 172 samples from $z = 294.10588$ (Tq) / $353.12705$ (Tr) below
  $z_{\rm init} = 300.97383$ / $361.3686$; `cs_tau` table against the closed form $1.81\times10^{-15}$ /
  $3.47\times10^{-15}$ relative; `rho_gauss_order` 4; every `friction` sample bit-identical to the
  closed form's delta.

### The breakages (§1.2 item 3)

Driver `breakages.py` (scratchpad; patches, runs the class, removes the patch):
1. `production_Tk_inputs` wrapped to replace each produced sample's `theta_div_2pi`,
   `theta_mod_2pi` and `theta_residual` with the exact fixture's (`exact_Tk_inputs`), keeping the
   producer's amplitude;
2. `atan2` in `ComputeTargets.TkWKBIntegration`'s namespace returning `atan2(a, b) + 1e-3`, so that
   `store()` forms $\Delta\theta + 10^{-3}$;
3. `_TableCsTauFixture.production_model` returning `exact_envelope_model()`, so the row is produced
   on, and read against, the exact-envelope background; and 3r, the reader alone moved: row
   produced on `production_model()`, `ProducedTkWKB.model` set to `exact_envelope_model()`.

| Breakage | Must fail | Failed | Numbers |
|---|---|---|---|
| 1 exact Bessel phase | (a) | **(a)** phase half, both factors; also (c) | phase mismatch $1.0262\times10^{-5}$ against bound $8.26\times10^{-9}$; (c) error $4.85\times10^{-6}$, ratio 0.064 (the exact phase removes most of the truncation) |
| 2 $\Delta\theta + 10^{-3}$ | (b) | **(b)**, both factors; also (c) | $T$ $3.16\times10^{-4}$ of the envelope, ${\rm d}T/{\rm d}z$ $9.16\times10^{-4}$ of envelope × $\omega$, against $10^{-12}$; (c) failed because the patch also reached its live reference ($1.04\times10^{-3}$ at $x_i = 24$), not by itself a finding |
| 3 produce and read on `exact_envelope_model()` | (a)'s amplitude half or (c) | **(a)'s amplitude half**, both factors; also (d); (c) passed | amplitude mismatch $9.79\times10^{-6}$ against bound $2.6\times10^{-10}$; (c) ratio 0.917 (the envelope change moves the error by $<0.3\%$); (d): `friction` sample hex differs from the closed form's |
| 3r read only on `exact_envelope_model()` | — | all four, in `setUpClass` | `TkSourceFunctions` refuses the row: friction samples disagree with `friction_F` by $5.6231\times10^{-6}$ (tolerance $10^{-12}$) |

So for the third breakage it is **(a)'s amplitude half** that fails, not (c). After the runs both
edited files' SHA-256 were unchanged.

### Existing tests

Before: the eight `ComputeTargets/tests` modules that build `Case(exact=False)` or
`_TableCsTauFixture`, or share their helpers, run one by one at the dispatch SHA with `-v`, output
kept; after: the same modules on the change. Diffed with timings removed.

Unchanged, every printed number identical: `test_quadsource_knots` (3), `test_g_phase_reanchor`
(12), `test_t_phase_reanchor` (10), `test_stored_phase_residual` (13), `test_phase_groups` (18),
`test_quadsource_levin_guard_counts` (1), `test_tk_source_functions` (22). Run after only, all
OK, exact flavour only: `test_kohri_terada_oracle` (9), `test_domenech_oracle` (22);
`test_tk_wkb_phase` (17) fails only `TestCost.test_wall_time_per_object`, cold 0.0637 s against
0.06, the baseline flake.

`test_quadsource_integral`: 41 → 45 tests (the four added), **FAILED (failures=1)**. The exact
flavour, `TestHandOverSeam` (f) and (g) (B1 end to end still $N+9/8 = -6.0598\times10^{-5}$), the
old-regime regression and every other print are unchanged. What moved:

`TestAnalyticOracle.test_realistic_fixtures`, Levin-part deviation / scale (threshold 5e-4), old →
new (smooth part unchanged in every cell; total thresholds 1.5e-3 all pass):

| cell | Levin old | Levin new | total old | total new |
|---|---|---|---|---|
| b=0 together 980 | 1.984e-05 | 4.365e-05 | 7.133e-04 | 7.371e-04 |
| b=0 together 100 | 3.597e-06 | 1.216e-06 | 6.038e-05 | 6.519e-05 |
| b=0 together 30 | 2.264e-05 | 8.714e-06 | 5.012e-04 | 4.699e-04 |
| b=0 T-first 980 | 4.060e-06 | 1.979e-05 | 1.886e-05 | 3.137e-06 |
| b=0 T-first 100 | 2.258e-06 | 1.098e-06 | 9.236e-06 | 1.259e-05 |
| b=0 T-first 30 | 2.965e-06 | 1.009e-06 | 1.406e-05 | 1.602e-05 |
| b=0 q-smooth 980 | 1.630e-05 | 1.042e-06 | 1.630e-05 | 1.043e-06 |
| b=0 q-smooth 100 | 1.533e-05 | 4.660e-05 | 1.533e-05 | 4.660e-05 |
| b=0 q-smooth 30 | 7.330e-06 | 1.715e-06 | 7.331e-06 | 1.714e-06 |
| b=0.2 together 980 | 3.335e-05 | 3.176e-04 | 3.967e-05 | 3.240e-04 |
| b=0.2 together 100 | 4.293e-05 | 4.602e-05 | 8.353e-05 | 8.663e-05 |
| b=0.2 together 30 | 3.215e-05 | 2.352e-05 | 3.708e-05 | 2.844e-05 |
| b=0.2 T-first 980 | 1.463e-05 | 2.021e-04 | 1.582e-05 | 2.009e-04 |
| b=0.2 T-first 100 | 1.564e-05 | 1.837e-05 | 1.559e-05 | 1.832e-05 |
| b=0.2 T-first 30 | 9.880e-06 | 1.160e-05 | 9.872e-06 | 1.161e-05 |
| b=0.2 q-smooth 980 | 4.826e-05 | 3.468e-04 | 4.826e-05 | 3.468e-04 |
| **b=0.2 q-smooth 100** | 4.786e-05 | **9.032e-04 FAIL** | 4.785e-05 | 9.032e-04 |
| b=0.2 q-smooth 30 | 9.511e-05 | 2.892e-04 | 9.511e-05 | 2.892e-04 |

Worst rel(total, analytic) 3.086e-03 → 5.461e-03. **The failing cell's margin: 9.032e-4 against
5e-4, 1.81 times the threshold.**

`TestErrorBound`: worst |total − analytic|/abserr (realistic) 6.600e+04 → 8.205e+04; worst
abserr/|total| 7.235e-08 → 6.693e-08; cases reporting `total_converged=False` 1 → 0 (b=0 q-smooth
980 now converges); `phase_limited` False at b=0.2 together 100 and 30 (was True). Passes.
Hand-over seam, realistic: |diff|/envelope 1.865e-05 → 2.011e-05 (b=0), 2.894e-05 → 6.542e-05
(b=0.2). Passes.

**Why the b = 0.2 cells moved.** The realistic $T$'s error against the exact $T$, split
(`Case(b, q-smooth, 100)`, Tr, over its Liouville–Green region):

| | $x$ = 19.6 | 61.8 | 1000 |
|---|---|---|---|
| b = 0: amplitude $|M|/M_{\rm exact} - 1$ | 2.8e-07 | −4.80e-06 | −4.85e-06 |
| b = 0: phase offset (rad) | 2.5e-06 | 6.71e-05 | 6.92e-05 |
| b = 0.2: amplitude | −1.7e-05 ($x$ = 19.1) | 4.01e-05 ($x$ = 49.9) | 5.10e-05 |
| b = 0.2: phase offset (rad) | −1.0e-04 | −1.80e-03 | −2.84e-03 |

and Liouville–Green `omega` against the exact phase rate (central difference of
`theta_exact` in $u$): at $b = 0$, $\omega_{\rm LG}/\omega_{\rm exact} - 1 = -9.4\times10^{-6}$ at
$x = 20$ falling as $x^{-4}$ (coefficient $-1.50$); at $b = 0.2$ it is $+1.26\times10^{-4}$ at
$x = 20$ falling as $x^{-2}$, coefficient $+0.0549$ (0.0504 at $x = 20$ to 0.0549 at $x = 320$).
$\int_{x_T}^\infty 0.0549\,x^{-2}\,{\rm d}x = 0.0549/18.73 = 2.9\times10^{-3}$ rad, the frozen
offset measured. So at $w\neq1/3$ the Liouville–Green frequency `Tk_omegaEff_sq` gives is
correct only to $O(x^{-2})$ on this constant-$w$ background, and a $T$ built from it carries that
truncation, at $b = 0.2$ forty times its $b = 0$ size (max $|T - T_{\rm exact}|$/envelope
$2.83\times10^{-3}$ against $6.94\times10^{-5}$). It is the size `[07-lg-derivative-truncation-at-handover]`
records for the LG closed forms at the hand-over ($1.4\times10^{-4}$ at $b = 0.25$, against
$1.26\times10^{-4}$ in $\omega$ at $x = 20$, $b = 0.2$, here). Before B2a the realistic $T$'s phase was the exact Bessel
phase and did not carry it; the test's `REALISTIC_LEVIN_THRESHOLD = 5e-4` was set then ("log
07's number").

### The seven roots

Not run: Part A stopped at the failure above before its commit.

### Formatting

`./venv/bin/python -m black ComputeTargets/tests/test_quadsource_integral.py
ComputeTargets/tests/test_g_phase_reanchor.py`: both unchanged after the last edit.

## Records at their own SHA

These import `Case` (or `exact_Tk_inputs`, `_TableCsTauFixture`) and build the realistic flavour,
so at this commit they compute B2a's $T$, not the $T$ they recorded. They are records of their own
SHA and are left as written:
`docs/handover/b2/scripts/` (B2's harness, `b2_cells.py` hash `0a8ae0eb…`; its
`construction_problems` still holds: the $T$ accessors' owner is `TkSourceFunctions` and the
phase a `PrimitivePhase` on a `TablePrimitive` with `exact_remainder`),
`docs/handover/realistic_large_x.py` (A2), `docs/levin-phase-floor/09/code/scripts/standin_hex.py`,
`docs/levin-phase-floor/noise_injection.py`, `docs/tolerance-convergence/quadsource_readonly.py`.
`docs/handover/a4/` scripts were already not importable at the dispatch SHA.

## Observations not acted on

1. **`TestHandOverSeam` (f) and (g) do not run on B2a's $T$** (deviation 2). Both put
   exact-envelope rows in place of `Case`'s own and so measure what they measured at the dispatch
   SHA; (g)'s $N+9/8 = -6.0598\times10^{-5}$ against A2's closed cell is unchanged. Whether (g)
   should be re-pointed at B2a's $T$, and its tolerance re-derived, is a decision for the
   orchestrator; B2a's Part B measures the same quantity over A2's ladder.
2. **`tools/filon_reference.production_edges` reads `f._f._friction_F._table`**, which a $T$ read
   against `FakeModel`'s closed-form `friction_F` does not have. `test_quadsource_knots` patches
   `_friction_F` with a table before calling it and is unchanged; Part B's Filon references
   (`ref_gqr`) use a tolerant copy. Noted for Part B; no change made.
3. **`ComputeTargets.tests.test_tk_wkb_phase.TestCost.test_wall_time_per_object`** fails at the
   dispatch SHA and here, cold wall time about 0.062 s against `COST_COLD_WALL_TIME_LIMIT = 0.06`
   (the orchestrator's baseline). Its limit was not changed.
4. **Test (a)'s phase mismatch against §3's criterion.** At the fixture's $x_T = 19.1$ on 100
   samples per decade the mismatch is $5.8\times10^{-9}$ (0.70 of its end-effect bound); it is an
   end effect at the switch node and scales as $h^3\varphi''''$. Production's hand-over is at
   $x_T \approx 15.5$ on its own grid, where it is not measured here.

No §3 issue is opened by Part A; items 1 and 2 are for the orchestrator's review and Part B.

## State handed to Part B

- `production_Tk_inputs(fixture, include_z_init=False)` and `ProducedTkWKB` in
  `test_quadsource_integral`; `_TableCsTauFixture.production_model()` and `cs_tau_primitive(model)`.
  The realistic $T$'s background is `Tk_WKB.model`; `Case.Tk_builder` reads it from the row.
- The exact-envelope row of the same fixture is still `exact_Tk_inputs(Case.production_fixture(F))`,
  read against `Pq.exact_envelope_model()`; B2's construction for a hybrid is therefore one row swap.
- The producer costs about 0.01 s per row; `Case(exact=False)` now runs it twice per Case.
- `Case(0.0, "together", 100.0)`: switch nodes Tq $z = 294.10587814408103$ ($z_{\rm init} =
  300.973834223185$), Tr $z = 353.12705$ ($z_{\rm init} = 361.3686$); 172 Liouville–Green samples
  each; `sin_coeff` Tq $2.0650444392637463\times10^{-3}$, `cos_coeff` 0.

## Addendum, 2026-12-13: where the $x^{-2}$ in `omega` lives (the user's measurement at the stop)

**Asked** (the user's ruling at the stop, through the orchestrator): before choosing (i) or (ii),
measure whether the $O(x^{-2})$ mismatch between Liouville–Green `omega` and the exact phase rate is
the fixture's (the new route, `FakeModel` with a `cs_tau` table) or production's. This contradicts
`[07-lg-derivative-truncation-at-handover]` (`source-remediation`), which records `omega` and
`dlnM_dz` as off by $O(x^{-4})$ at $w = 0.2$. Nothing was committed and no test or threshold was
touched; Part A's uncommitted edits are as they were at the stop.

**Script and output** (in the worktree, uncommitted, intended as Part B's records directory):
`docs/handover/b2a/measurement/omega_scaling.py` (SHA-256
`217b3dfc226ec11831de176186395492200502932490fdac95e57b2493910d83`) and its output `docs/handover/b2a/measurement/omega_scaling.out`. Run as
`PYTHONPATH=. ./venv/bin/python docs/handover/b2a/measurement/omega_scaling.py`; no Ray, no store.

**Method.** Two paths, each a `TkSourceFunctions` built from a row produced by
`TkWKBIntegration` (compute payload and `store()`, `build_and_store`) from exact initial data:
- **(a) production's path:** a constant-$w$ background whose `tau`, `cs_tau` and `friction_F` are
  all production `CumulativeTable` primitives, built from their integrands by
  `test_gk_wkb_phase._attach_tables_from_integrands` exactly as that module builds its real-table
  models; at $w = 1/3$ it is `radiation_model_with_tables`, i.e. `RadiationModel` itself. There is no
  production constant-$w$ cosmology class (production has `LambdaCDM` and `QCD_Cosmology`), so this
  is the nearest production-shaped model; `omega` and `dlnM_dz` read only `Hubble`, `epsilon`,
  `wPerturbations` and their derivatives, which are exact here;
- **(b) the fixture's path:** Part A's (`_TableCsTauFixture.production_model()`,
  `production_Tk_inputs`).

The hand-over is moved to $x_T = 8.5$ so the region covers $x = 10\ldots1000$ ($k = 1.1\times10^4$,
$H_0 = 1$). Reference: the exact solution $T = 2^\nu\Gamma(5/2+b)\,x^{-\nu}J_\nu(x)$, $\nu = 3/2+b$, in
mpmath at 40 digits, ${\rm d}\theta/{\rm d}z = 2(kc_s/H)/(\pi x(J^2+Y^2))$ and
${\rm d}\ln M/{\rm d}z = -(kc_s/H)(-\nu/x + (JJ'+YY')/(J^2+Y^2))$, at the same double $z$. Each
measurement's own error: the reference is exact to $\sim10^{-38}$; the code is evaluated in double,
a few $\varepsilon\approx10^{-15}$ relative, far below every difference quoted (the smallest,
$1.5\times10^{-12}$ at $b = 0$, $x = 1000$). The fit is least squares
$d = c_2x^{-2} + c_4x^{-4} + c_6x^{-6}$ on 41 log-spaced $x$ in $[10, 1000]$; its residual
($\le3\times10^{-9}$, from the truncated series at $x\sim10$) is the coefficients' fit error, and
the local slope is between the two largest $x$.

**Results** (relative differences code/exact − 1; (a) and (b) **bit-identical** at every point at
every $w$):

| | $x$ = 10 | 20 | 50 | 100 | 300 | 1000 | fit | slope |
|---|---|---|---|---|---|---|---|---|
| $w = 1/3$, `omega` | −1.510e-4 | −9.391e-6 | −2.401e-7 | −1.500e-8 | −1.852e-10 | −1.500e-12 | $c_2 = -1.6\times10^{-7}$ (zero to fit error), $c_4 = -1.4999$ | −4.000 |
| $w = 1/3$, `dlnM_dz` | +1.508e-4 | +9.387e-6 | +2.400e-7 | +1.500e-8 | +1.852e-10 | +1.500e-12 | $c_2 = +6.7\times10^{-7}$ (zero), $c_4 = +1.4995$ | −4.000 |
| $w = 2/9$ ($b = 0.2$), `omega` | +3.618e-4 | +1.260e-4 | +2.171e-5 | +5.482e-6 | +6.109e-7 | +5.500e-8 | $c_2 = +0.0550013$, $c_4 = -1.84$ | −2.000 |
| $w = 2/9$, `dlnM_dz` | −7.644e-5 | −5.188e-5 | −9.730e-6 | −2.483e-6 | −2.776e-7 | −2.500e-8 | $c_2 = -0.0250021$, $c_4 = +1.69$ | −2.000 |
| $w = 0.2$, `omega` | +5.060e-4 | +1.637e-4 | +2.782e-5 | +7.012e-6 | +7.810e-7 | +7.031e-8 | $c_2 = +0.0703142$, $c_4 = -1.92$ | −2.000 |
| $w = 0.2$, `dlnM_dz` | −1.339e-4 | −6.725e-5 | −1.222e-5 | −3.108e-6 | −3.470e-7 | −3.125e-8 | $c_2 = -0.0312528$, $c_4 = +1.73$ | −2.000 |

**At $w = 1/3$ both fall as $x^{-4}$; at $w \ne 1/3$ both fall as $x^{-2}$, on production's path and
the fixture's alike.** (a) against (b): largest difference in either quantity 0.0, at all three $w$.

**Where it comes from.** No term is missing. Production's correction
$C_T(1+z)^2$ (`WKB_Tk._Tk_correction_terms`, $B + C$) equals the exact constant-$w$ equation's
coefficient $-(\nu^2-\tfrac14)m^2 + (1-m^2)/4$, with $m = p-1 = (1+3w)/2$, to rounding: $-2$ at
$w = 1/3$, $-1.75694444444445$ against $-1.75694444444444$ at $w = 2/9$, $-1.71$ at $w = 0.2$. The
$(\nu^2-\tfrac14)$ term is there, and so is the change-of-variable term $(1-m^2)/4$. What is
measured is the truncation of the first-order Liouville–Green representation **in $z$**: for
$u'' + \Omega^2u = 0$ with $u = A\sin\theta$, $\theta' = A^{-2}$, the exact identity is
$\Omega^2 = \theta'^2 + \tfrac12\{\theta, z\}$ (Schwarzian), so
$\omega_{\rm LG}/\theta' - 1 \simeq \{x, z\}/(4x'^2) = (1-m^2)/(8m^2x^2)$, with $x\propto(1+z)^{-m}$.
That predicts $c_2 = 0$ at $w = 1/3$, $0.0550000$ at $w = 2/9$ and $0.0703125$ at $w = 0.2$; measured
$0.0550013$ and $0.0703142$. For the amplitude, $\ln M_{\rm LG} - \ln M_{\rm exact} =
-\tfrac12\ln(\omega_{\rm LG}/\theta')$ gives a relative error in ${\rm d}\ln M/{\rm d}z$ of
$-(m/p)\,c_2/x^2$: $-0.025000$ at $w = 2/9$ and $-0.031250$ at $w = 0.2$; measured $-0.0250021$ and
$-0.0312528$. The term vanishes in radiation only because there $x\propto1/(1+z)$, a Möbius map of
$z$, whose Schwarzian is zero, so the LG representation in $z$ coincides with the one in $x$, whose
error is $O(x^{-4})$.

So the $x^{-2}$ is **production's**: it is the first-order LG representation `Tk_omegaEff_sq` and
`TkSourceFunctions.omega`/`dlnM_dz` implement, wherever $\epsilon\neq2$. The fixture reproduces it
bit for bit, and the swapped-in `cs_tau` table plays no part (neither quantity reads `cs_tau` or
`friction_F`). The frozen phase offset it leaves on a $T$ matched at $x_T$ is
$\int_{x_T}^\infty c_2x^{-2}{\rm d}x = c_2/x_T$: $0.0550/18.73 = 2.94\times10^{-3}$ rad for the failing
cell's fixture, against $2.84\times10^{-3}$ measured at $x = 1000$ (Existing tests, above). Two
statements elsewhere are contradicted by this measurement and are left as written:
`[07-lg-derivative-truncation-at-handover]`'s "$O(x^{-4})$ at $w = 0.2$", and the same claim in
`Fixture.theta_exact`'s docstring (`test_tk_source_functions.py`: "the same O(x^-4) quantity"),
whose quoted $1.9\times10^{-4}$ at $w = 0.2$ is a single-point value consistent with
$c_2/x^2$ at $x\approx19$.
