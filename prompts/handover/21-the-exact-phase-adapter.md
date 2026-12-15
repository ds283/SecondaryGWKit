# Prompt 21 — the exact-phase adapter: `ComputeTargets/exact_phase.py`

**Campaign:** [`README.md`](README.md) · **Board item:** **21**, the second of the phase repair's prompts
(README §7 **D8**; [`docs/handover/PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md) §4) ·
**Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-15, after prompt 20 landed (`b3ec00810`) and the user had seen its result.

**Where it runs:** on the laptop, in a worktree of its own at the dispatch SHA. Orchestrated on the laptop
([`orchestrator/prompt-21.md`](orchestrator/prompt-21.md)).
**Uses:** no Ray, no lock, no datastore. Production's LambdaCDM and QCD backgrounds are built Ray-free, as prompts
17–19 built them.
**Changes:**
- a new module, `ComputeTargets/exact_phase.py`, and its tests in `ComputeTargets/tests/`;
- nothing else in production. **Nothing calls the adapter yet:** production stays on $\rho$ until prompt 22.

**Commits:** one commit, made by the orchestrator after review. It holds the code, the tests, the records, the log,
the board and `docs/OPEN_ISSUES.md`.
**Closes nothing.** It writes three of the code comments D8 requires (§2.7). With the two prompt 20 wrote, both of
`[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]`'s comments are then in place,
so the orchestrator narrows that issue as design §6 says.
**Recommended model:** **Opus**.

---

## 0. Why this exists

Prompt 20 wrote the two solvers as a library that knows nothing about cosmology: $K_c$ (`solve_collocation`) and
$K$ (`integrate_kummer`), against a problem given as five callables on $t = \ln(1+z)$. This prompt writes the
adapter that turns production's model into that problem, and carries out the decisions the user took in design §2:
- **P2:** the solve runs inside the WKB Ray task, through a per-worker cache;
- **P3:** a solve that does not pass fails the object loudly;
- **P4:** the reference setting, $n = 5$ and $\Lambda_j = 150$, as module constants.

It also settles the first item of design §3, which was not measured: how $K$ is read at an arbitrary $z$ when
every measurement read it only at the stops it was run to.

The adapter is the one place where the cosmology meets the solvers. Prompts 22 and 23 build the WKB objects on it,
and a stored pipeline stage (design §2, P2's deferred alternative) would replace its cache without touching their
callers. **What makes it right is that it reproduces prompt 19's Part 3**, the measurement option (d) was chosen
on. That is this prompt's acceptance.

### 0.1 A gap found while writing this prompt

When the junction moves (design §1.1: the first declared point $u_b$ below $z_{e5}$ spans under 150 rad), it moves
to $t_j = u_b - \sigma$. $K$ starts there and must cross $u_b$ at once, so its first segment, $[t_j, u_b - \sigma]$,
has zero length.
- Prompt 19's `hybrid.run_K` accepts a zero-length segment: it records the state and restarts across $u_b$.
- Prompt 20's `Collocation.problem.segments_between` refuses an empty segment with a `ValueError`, and
  `integrate_kummer` calls it. So `integrate_kummer(problem, t_j, …)` raises on every cell whose junction moved:
  6 ($T$) and 5 ($G$) of QCD's 50 $k$ at $n = 5$ (HYBRID-PHASE §4).

**The adapter handles it, and the package does not change.** On a moved junction it applies the package's own
`restart_across(problem, u_b, standoff, y, p, R)` to $K_c$'s state at $t_j$, and starts `integrate_kummer` at
$u_b + \sigma$. That is the arithmetic `run_K` performs on its zero-length segment, operation for operation, so it
reproduces the harness bit for bit (§2.8 checks it). If you find it cannot be done this way, that is a stop: a
change to `Collocation` is the user's decision.

### 0.2 The questions this prompt must answer

The record document's §1 answers each question in order. Each answer opens with yes, no, or a number, and names the
output it comes from.

| # | Question | Answered by | Form |
|---|---|---|---|
| Q1 | Driven as prompt 19's harness drove it, does the adapter reproduce prompt 19's Part 3 bit for bit? | §2.8, the decomposition | yes/no; $n$ of $n$ cells, $n$ of $n$ readings identical in every `float.hex`; if not, the first difference and its cause |
| Q2 | As production will call it, how far is the adapter from prompt 19's Part 3 readings, over all 200 cells at $n = 5$? | §2.8, the production comparison | the largest relative $\lvert\Delta\alpha\rvert$, $\lvert\Delta p\rvert$, $\lvert\Delta R\rvert$ (rad) and scaled $\lvert\Delta\,d\ln M/dz\rvert$, per model and sector; yes/no within §2.8's bars |
| Q3 | Does the adapter choose prompt 19's junctions, segments and partitions? | §2.8 | $n$ of 200 junctions bit for bit (and how many moved); $n$ of 200 $K_c$ segment lists identical |
| Q4 | Does every cell solve, with every interval accepted and the stricter test holding, as in prompt 19? | §2.8 | counts, beside prompt 19's |
| Q5 | Does a value depend on what else was asked, or on the cache? | §2.9's tests | yes/no for each: the stop set's values in two orders of evaluation; an off-stop value in two orders; a cached against a fresh solve |
| Q6 | What does a solve cost, against today's residual table on the same cells, and what does the cache hold? | §2.8, the cost | medians and ranges of the ratios of problem calls to integrand evaluations and of wall times, per model and sector, beside prompt 19's; one short integration's cost; bytes per cache entry, and the cap |
| Q7 | Does each refusal reach the caller, naming the model, $k$ and sector, with nothing cached? | §2.9's tests | yes/no for each of $K_c$'s two refusals and $K$'s two |
| Q8 | Does `[20-a-null-point-shifts-ks-states-above-it-by-the-standoff]` bear on this prompt? | §2.8's bars | yes/no: whether any bar here reaches $10^{-12}$ |

---

## 1. Read first

1. README §7 **D8**, and [`PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md), all of it. §1.1 is
   the algorithm. §2's P2–P4 are decisions this prompt carries out. §3's first item is the evaluation design this
   prompt settles. §5 is the comments table.
2. [`COLLOCATION-PACKAGE.md`](../../docs/handover/COLLOCATION-PACKAGE.md), §2 and §5: the package's interface, and
   what this prompt inherits. Then the package itself:
   - `Collocation/problem.py`: `KummerProblem`, `KummerSolveError`, `segments_between`, `CountingProblem`;
   - `Collocation/kummer_collocation.py`: `solve_collocation` (:410), `CollocationSolution.state` and `.locate`,
     `strict_test`, `AttemptRecord`, and `interval_operators` (:64), which prompt 20's equivalence record patched;
   - `Collocation/kummer_ivp.py`: `integrate_kummer`, `restart_across`, `KummerIVPResult`.
3. Production's split of $Q_z$: `ComputeTargets/WKB_Tk.py` (`Tk_omegaEff_sq_leading` :35, `_correction` :54) and
   `ComputeTargets/WKB_Gk.py` (`Gk_omegaEff_sq_leading` :29, `_correction` :45).
4. The break points and the standoff: `ComputeTargets/BackgroundModel.py:359` (`_cosmology_break_points`, its
   `kind`), and `Quadrature/integrators/numeric_with_phase_cut.py:159` (`BREAK_POINT_STANDOFF`).
5. The exit times: `CosmologyConcepts/wavenumber.py` (`WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS` :621,
   `_solve_horizon_exit`, and the `z_exit_subh_e{n}` attributes of `wavenumber_exit_time`).
6. The cache this one is modelled on: `ComputeTargets/phase_residual.py:345-473` (`RESIDUAL_CACHE_MAX_ENTRIES`,
   `_ResidualCacheEntry`, `phase_residual_cache_key`, `cached_phase_residual`, its module docstring's cost
   paragraph). Its caller, `Quadrature/integrators/WKB_phase_function.py:177-340`, shows what a WKB task holds:
   the model proxy, the `wavenumber_exit_time`, the anchor and the samples. Prompts 22 and 23 call the adapter from
   there.
7. The harness the adapter must reproduce, in `docs/handover/hybrid-breakpoints/scripts/`:
   - `from_18/from_17/kc_solver.py`: `Interval.__init__` (:76: the coefficients $a$, $s^2C - \tfrac14$, $C/A$ and
     the centre slope $g$), `Interval.y0` (:135: Newton's starting guess), `n_decades` (:198);
   - `from_18/hybrid.py`: `alpha_lead`, `friction_t`, `restart_state`, `k_segments`, `run_K` (:203: note the
     zero-length segment), `reading` (the formulas for $\omega$, $d\ln\omega/dz$, $d\ln M/dz$ and its scale) and
     `Joined.read`;
   - `from_18/p2_hybrid.py`: `junction` (:269) and `own_segments` (:253);
   - `from_18/from_17/p2_backgrounds.py`: `build_model` (:61), `exit_times` (:114), `segments_for` (:194),
     `model_bundle` (:633);
   - `p3_option_d.py`: `run_cell` (:91), the reading points (:109-121) and the $K$ stops (:128-133);
   - `bp_common.py`: `REF_SETTING`, `P3_SETTINGS`, `write_json`.
8. [`HYBRID-BREAKPOINTS.md`](../../docs/handover/HYBRID-BREAKPOINTS.md) §3 (the declared points, C3) and §7 (Part 3's
   readings), and `out/p3_option_d_shard{0..4}of5.json`: per cell, `junction`, and per setting `kc`, `K` and
   `reads`. These are the numbers this prompt reproduces.
9. [`HYBRID-PHASE.md`](../../docs/handover/HYBRID-PHASE.md) §1 (the 150-rad rule) and §4 (where it moves the
   junction).
10. For the tests' stand-in model: `docs/handover/hybrid-breakpoints/scripts/from_18/from_16/ep_common.py`
    (`ConstWModel`, built on production's `ModelFunctions` with tables from
    `ComputeTargets/tests/test_gk_wkb_phase._attach_tables_from_integrands`), and
    `ComputeTargets/tests/test_numeric_break_points.py:164-300` (`_JumpCosmology`, `_JumpModel`): a stand-in
    cosmology that declares a point.

**Gate:**
- `git status --short` is empty in the worktree, and `./venv/bin/python -m runregistrykit list`, run in the main
  checkout, shows nothing `running` or stale.
- The eight test roots' counts are taken at the dispatch SHA (`CLAUDE.md`), and recorded in the log.
- `ComputeTargets/exact_phase.py` does not exist, and `grep -rn "exact_phase" --include='*.py' .` outside `docs/`
  and `prompts/` finds nothing.
- `out/p3_option_d_shard{0..4}of5.json` hold 600 cells between them, 200 at $n = 5$, each with the reference setting
  `24:1e-11`. The JSON writer is `json.dumps` with no rounding, so every float there is the harness's own; check
  one reading against a live re-run of its cell (§2.8) before relying on this.

---

## 2. What to do

### 2.1 The module and its constants

Create `ComputeTargets/exact_phase.py`. Its module docstring says, briefly:
- what it is: the exact non-oscillatory phase of $T_k$ and $G_k$, per (model, $k$, sector), by `Collocation`'s
  $K_c$ below a junction and $K$ above it (design §1.1);
- that nothing in production calls it until prompt 22;
- the conventions: $t = \ln(1+z)$, $s = 1+z$, $y = \ln(\alpha/\alpha_{\rm lead})$, $p = d\ln\alpha/dt$,
  $R(t) = \int_{t_{\rm bot}}^{t} \alpha_{\rm lead}\,{\rm expm1}(y)\,dt$, and the readings of design §1.1;
- that break points come only from the cosmology's declaration, and the standoff only from
  `BREAK_POINT_STANDOFF`.

**The settings are module constants** (design §2, P4), each with its basis in a comment:
- `KC_DEGREE = 24`, `KC_TOL = 1.0e-11`, `K_TOL = 1.0e-11`: the reference setting (HYBRID-BREAKPOINTS §7);
- `JUNCTION_EFOLDS = 5`: the nominal junction $z_{e5}$;
- `JUNCTION_SPAN = 150.0`: $\Lambda_j$, in radians (HYBRID-PHASE §1, §4);
- `TOP_EFOLDS = 2`: the top of the domain, $z_{e2}$.

A function, `exact_phase_settings()`, returns them as a dict, for the WKB objects' lookup key in prompts 22 and 23.

**Sectors** use production's names, `"Tk"` and `"Gk"`, as `phase_residual.SECTORS` does. The record may map them to
the harness's `"T"` and `"G"`.

### 2.2 The problem: `SectorProblem(model, k, sector)`

A class that implements `Collocation.problem.KummerProblem` from production's split. With $z = {\rm expm1}(t)$,
$s = \exp(t)$, $A$ the sector's `*_omegaEff_sq_leading(model, k, z)` and $C$ its `*_omegaEff_sq_correction`:

| Method | Formula | The harness's |
|---|---|---|
| `alpha_lead(t)` | `exp(t) * sqrt(A)` | `hybrid.alpha_lead`, and `s * sqrt(A)` in `Interval` |
| `dln_alpha_lead(t)` | $T$: `1.0 + s * w1 / (2.0 * w) - eps`, with `w`, `w1` from `wPerturbations` and `d_wPerturbations_dz`; $G$: `1.0 - eps` | `g` in `Interval`, `rl1` in `KummerK.rates` |
| `q_rest(t)` | `s * s * C - 0.25` | `Interval.qr`; `KummerK.rates` returns `2.0 * s * s * C - 0.5`, its double bit for bit (COLLOCATION-PACKAGE §4) |
| `y_guess(t)` | with `ca = C / A`: `0.5 * log1p(ca)` if `ca > -0.75`, else `-log(2.0)` | `Interval.y0` |
| `friction(t)` | $T$: `eps - 3.0 * (1.0 + wP) - 1.0`; $G$: `eps - 1.0` | `hybrid.friction_t` |

**Form every quantity as the harness forms it,** in the same order of operations, so that §2.8's decomposition can
be bit for bit. In particular `y_guess` divides $C$ by $A$; it does not reuse `q_rest` and `alpha_lead`, which
round differently. The two constants in `y_guess` are the harness's: name them at module level, and state their
basis as prompt 17's records give it, or say that none is recorded.

The class also gives the sector's $x(t)$: $k\,c_s\tau$ ($T$, `model.functions.cs_tau`) or $k\tau$ ($G$,
`model.functions.tau`), as `p2_hybrid.junction` reads it.

### 2.3 The domain, the break points and the junction

For one (model, $k$, sector), with `k_exit` the mode's `wavenumber_exit_time` (duck-typed: `k_exit.k.k` is the
float $k$, and `k_exit.z_exit_subh_e{n}` the exit redshifts):
- **The domain** is $[t_{\rm bot}, t_{\rm top}]$: $t_{\rm bot} = $ `log1p` of the model grid's lowest node, and
  $t_{\rm top} = $ `log1p(z_exit_subh_e2)`.
- **The break points** are `_cosmology_break_points(model.cosmology, z_lo, z_hi, kind=BREAK_POINT_ALL)` over the
  grid's range, as floats in $t$, exactly as `p2_hybrid.k_setup` reads them. No point and no standoff appears as a
  literal anywhere in the module.
- **The junction**, as `p2_hybrid.junction`: with $t_{en} = $ `log1p(z_exit_subh_e5)` and $u_b$ the largest point
  in $(t_{\rm bot}, t_{en})$, if
  $2\,[x(u_b + \sigma) - x(t_{en})] < \Lambda_j$ then $t_j = u_b - \sigma$ (moved), else $t_j = t_{en}$.
- **$K_c$'s partition** is one interval per decade of $x$ over each segment, as `kc_solver.n_decades`: the
  `intervals(t_a, t_b)` callback returns `n_decades(x(t_b), x(t_a))`. Its slack (`1e-12` inside the `ceil`) is a
  named constant with its basis.

### 2.4 The solve

**Below the junction:** `solve_collocation(problem, t_bot, t_j, points=…, standoff=…, intervals=…,
degree=KC_DEGREE, tol=KC_TOL)`. It refuses by default (design §2, P3).

**Above it:** $K$, from $K_c$'s state at $t_j$ (`side="lo"`, the interval ending at $t_j$), up to $t_{\rm top}$,
with tolerance `K_TOL`, crossing every point in $(t_j, t_{\rm top})$ by the continuous restart. On a moved junction,
the first point is crossed by the adapter itself (§0.1).

**The stop set** (design §3) is fixed per (model, $k$, sector), and $K$ is integrated once over it:
- every node of the model's own grid in $(t_j, t_{\rm top})$;
- $t_j$ and $t_{\rm top}$;
- for each declared point $u$ in $(t_j, t_{\rm top})$: $u - 2\sigma$, $u - \sigma$, $u + \sigma$ and $u + 2\sigma$.
  The $\pm 2\sigma$ stops are the consumers' side samples (design §1.3).

**Fix it now, completely.** Every stop changes $K$'s step sequence, because each starts a fresh stepper. A stop added
by a later prompt would change every value of $K$ above it in its last bits, and every stored value with it. A stop
that falls inside a standoff gap is an error, raised. A grid node within $2\sigma$ of a point is reported, not
silently dropped.

### 2.5 The evaluation API

The solve returns an `ExactPhase` object, immutable once built. It holds:
- the junction (its $t$, whether it moved, $u_b$, the span), the points, the segments, the stop set;
- the $K_c$ solution and $K$'s states at the stop set;
- the diagnostics: $K_c$'s intervals, attempts, failed intervals, condition numbers and stricter-test result; $K$'s
  steps, evaluations and restarts; the problem's calls by method;
- `settings`, as `exact_phase_settings()` returns them.

**`read(z, side=None)`** returns a reading at $z$, in the same quantities and formulas as `hybrid.reading`: $z$, $t$,
$y$, $p$, $R$, $\alpha$, $\omega = \sqrt A\,e^{y}$, $d\ln\omega/dz = (p-1)/s$, $d\ln M/dz$ for the sector, and
its scale (`dlnM_scale`). Take $t$ as `log1p(z)`. Also give `read_t(t, side=None)`, for callers that hold $t$
exactly, such as the stops $u \pm \sigma$; no caller should have to recover $t$ from a $z$ near a point.
- **At or below $t_j$:** from $K_c$'s solution directly. At a join or a standoff edge, `side` chooses the interval
  below or above, as `CollocationSolution.state` does.
- **At a stop above $t_j$:** $K$'s stored state, exactly.
- **Between stops above $t_j$:** a short integration by `integrate_kummer` from the stored state at the nearest
  stop below, with no point crossed (the stop set guarantees one is never needed). **Its result is not added to the
  stop set,** so the value at any $z$ depends only on the stop set, never on which other $z$ were asked for first.
- **Inside a standoff gap, outside the domain, or at $u \pm \sigma$ without `side` where that is ambiguous:** a
  `ValueError` that names the $z$ and the gap or domain.

Prompts 22 and 23 compose the phase from these readings ($\theta_j = -[k\,x.{\rm delta}(z_{a_j}, z) + R_{a_j} -
R(z)]$, design §1.2). The adapter does not form $\theta$.

### 2.6 The cache (design §2, P2) and the refusal (P3)

**`cached_exact_phase(model, k_exit, sector, z_grid, store_id=None)`** returns `(phase, reused)`, as
`cached_phase_residual` does:
- keyed `("store", store_id, k, sector, settings)` when `store_id` is not `None`, else
  `("obj", id(model), k, sector, settings)`, with `settings` the tuple of §2.1's constants resolved at call time;
- an entry confirms it serves the model asking, by the same weak-reference guard as `_ResidualCacheEntry`;
- an LRU cap, `EXACT_PHASE_CACHE_MAX_ENTRIES`, set from the measured bytes per entry (Q6) so that it never binds in
  a production run, with that measurement and basis in its comment, as `RESIDUAL_CACHE_MAX_ENTRIES` has;
- `clear_exact_phase_cache()` and `exact_phase_cache_size()`, for tests.

An uncached `build_exact_phase(...)` does the work, and is what the cache calls. **Prompts 22 and 23 call only the
cached function**, so a stored stage could later replace it (design §2, P2).

**The refusal.** `KummerSolveError` from either solver propagates to the caller unchanged in type and reason. The
adapter adds a note (`add_note`) naming the model (its store id or type), $k$ (as `k_inv_Mpc` where available) and
the sector. Nothing catches it, and a failed solve is never cached. `refuse=False` is not exposed through the
cached function; `build_exact_phase` may expose it for the records.

### 2.7 The comments D8 requires

Write the three that fall in this module (design §5). Each is short, at the code it shapes, and names its issue by
its full slug on the board (`IMPLEMENTATION_STATE.md` §3 and §4). Check every figure against its source before
writing it.
- **At the junction** (`[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]`):
  - $K$ above the junction and $K_c$ below it, because $K_c$ fails on top segments near the hand-over: on QCD, 18 of
    50 $k$ for $T$ fail at some setting from $e^3$, and 2 still fail from $e^5$ (COLLOCATION-DOMAIN §10.1).
  - The 150-rad rule, and its basis (HYBRID-PHASE §1, §4).
- **Where $K$ crosses a point**
  (`[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`, and `[17-kc-…]` by its full
  slug):
  - R1 leaves a $2\theta$ ripple above a discontinuity, of $1.4$–$5.8\times10^{-4}$ in $\alpha$. It is accepted, and
    the consumers alias it, up to $2.4\times10^{-4}$ of the envelope (HYBRID-BREAKPOINTS §1, §5.4, §8).
  - R2, re-selecting by $K_c$ above the point, was not taken: it was available in 12 of 163 cells, and wrong in one
    where every interval was accepted (HYBRID-BREAKPOINTS §5.3).
  - The moved junction's first crossing, done here and not by the package, and why (§0.1).
- **At the junction depth**
  (`[19-the-phase-differs-across-junction-depths-where-a-break-point-changes-side]`):
  - The phase depends on the junction depth where a declared point changes side, by up to $2.16\times10^{-4}$ rad
    (HYBRID-BREAKPOINTS §7.2). $n$ is fixed at 5, so the representation is unique. For $G$ the dependence is
    unexplained.

The stop set (§2.4), the short integration (§2.5) and the cache's key and cap carry short comments too, saying why.

### 2.8 The reproduction of prompt 19's Part 3, and the cost

Write `docs/handover/exact-phase-adapter/scripts/`. Build both backgrounds as `p2_backgrounds.model_bundle` builds
them, importing the harness's copies read-only (through `bp_common`, as prompt 19's scripts do). Never edit them.
Each output names its script's SHA-256 and the git SHA it ran at.

**Write the bars, the sample and the comparison rules into `state/rules.md` before running anything that reads
prompt 19's numbers.** The log records its mtime and SHA-256.

**The decomposition (Q1), on a sample of cells.** The aim is to show that every difference between the adapter and
the harness comes from the two things that are meant to differ, and nothing else:
- **the operators:** the package's derivative matrix against the harness's Trefethen `cheb_D` and affine nodes
  (COLLOCATION-PACKAGE §4);
- **the stop set:** §2.4's against the harness's reading points and numerical samples (`p3_option_d.py:128-133`).

So, on each sampled cell:
1. Re-run the harness's cell live (`p3_option_d.run_cell`, or its pieces `hy.solve_kc` and `hy.run_K` at the
   reference setting with `restart="continuous"`). Its readings must equal the JSON's bit for bit: that is the
   control, and a failure is a stop.
2. Run the adapter with the harness's operators substituted, by patching `Collocation.kummer_collocation`'s
   operators inside the script only, as prompt 20's `harness_equivalence.py` did. Drive $K$ through the adapter's
   own problem, junction, segments and crossing, but with the harness's stop list in place of §2.4's. The module
   must expose what this needs: a solve with the stop set as an argument, used by nothing in production.
3. Every reading of step 2 must equal step 1's bit for bit, at every reading point, and so must the junction, the
   segments, $K_c$'s interval list and $K$'s step count. If one does not, find the arithmetic that differs. A
   difference in the adapter's own coefficients is a defect to fix; any other is a stop.

**The sample** is fixed in `rules.md` before any run. It includes at least:
- C1 and C2, prompt 19's controls: QCD $T$ at $k = 3.640\times10^6$ (the kink in $K$'s band) and
  $k = 2.1637\times10^8$ (the discontinuity in $K$'s band), $n = 5$;
- $G$ at the same two $k$, on QCD;
- LambdaCDM $T$ and $G$ at the same two $k$;
- for each sector, at least one QCD cell at $n = 5$ whose junction moved, chosen from the JSON by a rule stated in
  `rules.md`. This exercises §0.1's path.

**The production comparison (Q2–Q4), all 200 cells at $n = 5$.** Run the adapter as production will call it: its
own operators, its own stop set, short integrations to off-stop points. Read it at each cell's reading points, and
compare with the JSON's `reads` at `24:1e-11`.
- Rebuild each reading point's $t$ as the harness did wherever that needs no numerical run: the junction, $z_{e3}$,
  $z_{e2}$, each declared point's lower side $u - \sigma$ (with `side="lo"`), $z_{\rm eq}$ and $z = 0.1$. The two
  numerical stops come from the JSON's $z$ by `log1p`, which costs about an ulp and is harmless in $K$'s band
  (`CLAUDE.md`, "Redshift arithmetic").
- **Structural facts, which must agree exactly:** $t_j$ and `moved`; the points crossed; $K_c$'s segments and
  intervals per segment; every interval accepted; the stricter test holding. A difference in the number of $K_c$
  attempts or intervals is reported with its cell. It can only come from an acceptance decision flipped by the
  operators, and it is investigated, not waved through.
- **The bars**, which are fixed here, before any run:

  | reading | bar |
  |---|---|
  | $\alpha$, relative | $10^{-9}$ |
  | $p$, absolute | $10^{-9}$ |
  | $R$, absolute | $10^{-9}$ rad |
  | $d\ln M/dz$, over the harness's `dlnM_scale` | $10^{-9}$ |

  **Basis:** these are about 3× the largest difference prompt 19 measured between two of its own solves that differ
  only in solver arrangement, with the declared points on the same side: QCD cells with the same points in $K$'s
  band at every $n$, across junction depths, $\alpha$ at the stop $2.9\times10^{-10}$ (relative) and $R$
  $1.29\times10^{-10}$ rad ($G$: $3.8\times10^{-10}$, $1.41\times10^{-10}$; HYBRID-BREAKPOINTS §7.2). A change of
  stop set and operators is a smaller change than a change of junction. **A reading over its bar is a stop.** Do
  not loosen a bar after seeing the numbers.
- **Report beside each worst value** the same cell's difference between prompt 19's two settings, `24:1e-11` and
  `32:1e-10`, from the JSON: the solution's own self-convergence, for scale.
- The worst values are tabulated per model and sector, with the cell and the reading point of each.

**The cost (Q6).** On all 200 cells, measure both sides on the same machine under the same load, in one process
each, best of three:
- the adapter's `build_exact_phase`: wall time and the problem's calls;
- today's `cached_phase_residual` table for the same (model, $k$, sector), built fresh: wall time and integrand
  evaluations (`CumulativeTable.total_evaluations`).

Report the ratios as medians and ranges, beside prompt 19's (design §2, P2: problem calls 0.67, 0.097, 0.92, 0.74;
wall 1.54, 0.154, 1.63, 1.08). Also report:
- one short integration's cost, to an off-stop $z$ in $K$'s band;
- the bytes one cache entry holds (`tracemalloc`, as `phase_residual` measured its own), and the cap set from them.

**If a run is expected to take more than an hour, stop and ask.** It would then need the run registry. Shard as
prompt 19 did if that helps.

### 2.9 Tests

In `ComputeTargets/tests/test_exact_phase.py` (more than one module if that reads better). No Ray, no store, and the
new tests together run in under 60 s on the laptop.

**The stand-in.** A constant-$w$ model built on production's `ModelFunctions`, as `ep_common.ConstWModel` builds
it, written into the tests or into a helper module under `ComputeTargets/tests/`, with:
- a stand-in `k_exit` carrying `.k.k` and the exit redshifts $z_{e2}$, $z_{e5}$ from closed forms;
- a stand-in cosmology that declares points of the test's choosing through `integration_break_points`, as
  `_JumpCosmology` does. The point is null: it declares where nothing jumps.

The tests:
- **The problem's coefficients.** $\alpha_{\rm lead}^2 = s^2 A$ and `q_rest` $= s^2C - \tfrac14$ against the split
  functions; `dln_alpha_lead` against a centred difference of $\ln\alpha_{\rm lead}$; `friction` against the
  sector's numerical right-hand side, $a_t = (1+z)\,a_z - 1$. Each threshold has its basis in a comment.
- **End to end against the exact solution.** With no point declared, $y$ and $R$ from `read` against the stand-in's
  Bessel-modulus solution (COLLOCATION-PACKAGE §2), for both sectors, below and above the junction. Thresholds as
  prompt 20's: the measured worst with a stated margin, at least ten times the reference's own error.
- **The junction rule.** A declared point placed so that the span is above 150 rad (unmoved), and one placed so that
  it is below (moved). The second runs §0.1's path end to end. Check that $\alpha$ is continuous across the crossing
  to the rounding, and that the result equals what `restart_across` and `integrate_kummer` from $u_b + \sigma$ give.
- **A null point in $K$'s band and one below the junction** (C3's analogue): readings with and without the point
  agree, as prompt 20's Q6 found. The stop set holds $u \pm \sigma$ and $u \pm 2\sigma$. `side` works at
  $u \pm \sigma$. A read inside the gap raises.
- **The break points come from the declaration.** Changing the stand-in's declaration changes the segments and the
  stop set; a cosmology that declares nothing gives none.
- **Scheduling (Q5).**
  - Readings at a list of $z$, some at stops and some between, taken in two different orders on two fresh solves,
    are identical in every `float.hex`.
  - A short integration's result does not join the stop set.
- **The cache (Q5, Q7).**
  - A hit returns the same object.
  - A different `store_id`, $k$, sector or setting misses.
  - The weak-reference guard refuses a different model object with the same `id()` (as `phase_residual`'s tests
    do).
  - The cap evicts the least recently used.
  - A cached phase reads identically to a fresh `build_exact_phase`.
- **The refusals (Q7).** For each of `MAX_DEPTH`, `STRICT_TEST`, `STEP_CAP` and `RADAU_FAILED`, a case that reaches
  it through the adapter. Patching a solver setting inside the test is fine, as is a stand-in built to fail, such as
  `Collocation/tests/test_kummer_ivp.Blowup`'s blow-up. Each asserts:
  - the exception and its reason;
  - the note naming $k$ and the sector;
  - `exact_phase_cache_size()` unchanged.
- **The domain.** A read above $z_{e2}$ or below the grid raises, naming the domain.

**Each test is seen to fail** on a mutation of what it guards, in a scratch copy, and the log records the mutation:
for example, a short integration added to the stop set, the store id dropped from the key, a failed solve cached,
the moved-junction crossing removed.

### 2.10 The suites

All eight roots, run before and after:
- `ComputeTargets/tests` rises only by the new tests;
- every other root's count is unchanged.

`black --check` is clean on every new and changed file.

---

## 3. What to report

**`docs/handover/EXACT-PHASE-ADAPTER.md`:**
- **§1, the answers:** Q1–Q8 in order, each opening with a direct answer and its number, traced to an output.
- **§2, the adapter:** the problem, the junction, the stop set, the evaluation rules, the cache, the refusal, and
  §0.1's crossing.
- **§3, the decomposition**, cell by cell.
- **§4, the production comparison:** the structural facts, then the worst differences per model and sector against
  the bars, with each cell's self-convergence beside them.
- **§5, the cost**, with prompt 19's ratios beside it.
- **§6:** what prompt 22 inherits (the calls, the readings, the settings for the key), and anything found and not
  acted on.

**The records:**
- `docs/handover/exact-phase-adapter/scripts/` and `state/rules.md`;
- `docs/handover/exact-phase-adapter/out/`, each output naming its script's SHA-256 and the git SHA it ran at;
- `docs/handover/exact-phase-adapter/issues.md`, holding anything found and not acted on. The orchestrator opens
  issues on the board.

---

## 4. Acceptance

1. The Gate holds, and `state/rules.md` predates every output that reads prompt 19's numbers (mtime and SHA-256 in
   the log).
2. **The decomposition:** the live control equals the JSON, and the adapter with the harness's operators and stops
   equals the harness bit for bit, on every sampled cell, including at least one moved junction per sector.
3. **The production comparison:** all 200 cells at $n = 5$; every structural fact agrees; every reading within its
   bar.
4. **The stop set** is as §2.4 states, fixed per (model, $k$, sector). No off-stop read changes it, and a test shows
   it.
5. **The cache and the refusal** behave as §2.6 states, and each of their tests was seen to fail on a mutation.
6. **No break point and no standoff is a literal** in `exact_phase.py`. Every float literal there is one of §2.1's
   settings or a named constant of the method, with its basis.
7. **The three comments of §2.7 are present,** each naming its issue, and every figure in them traces to its source.
8. **Nothing in production calls the adapter:** `grep -rn "exact_phase" --include='*.py'` outside `docs/`,
   `prompts/` and `ComputeTargets/tests/` finds only the module itself.
9. **The suites:** counts as §2.10 says, every test passing (bar `CLAUDE.md`'s known wall-clock flake in
   `ComputeTargets`, re-run once if it fails). `black --check` clean.
10. **Nothing else changed.** `git diff --stat <dispatch SHA>` lists only `ComputeTargets/exact_phase.py`, the new
    test module(s) under `ComputeTargets/tests/`, `docs/handover/exact-phase-adapter/`,
    `docs/handover/EXACT-PHASE-ADAPTER.md` and the log. `Collocation/` is unchanged.

---

## 5. Stop conditions, the log, the commit

**Stop and ask if:**
- the Gate fails;
- the live control does not reproduce the JSON;
- the decomposition differs from the harness for any reason other than a defect in the adapter's own arithmetic;
- a reading of the production comparison exceeds its bar, or a structural fact differs;
- §0.1's crossing cannot be done in the adapter, or anything else needs `Collocation` changed;
- the adapter cannot be written without naming a break point or the standoff by value;
- anything needs Ray, a store or the lock, or a run is expected to take more than an hour;
- a test threshold cannot be set with the reference's own error ten times below it.

**The log:** `prompts/handover/logs/21-the-exact-phase-adapter.md`, in the form of this campaign's earlier logs.
Every deviation is classified `STRUCTURALLY REQUIRED`, `IMPLEMENTATION CHOICE` or `UNINTENDED DRIFT`. It records:
- the suite counts before and after;
- `rules.md`'s mtime and SHA-256;
- each test's mutation and its failure;
- every figure in the three comments, with its source;
- the decomposition's cells and the production comparison's worst values.

**The commit** is the orchestrator's, after review. It holds the code, the tests, the records, the log, the board's
row and item for 21, the narrowing of `[17-kc-…]` (design §6), anything `issues.md` opens, and
`docs/OPEN_ISSUES.md` to match.
