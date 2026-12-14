# Prompt 17 — the collocation phase's domain: where it can start, and whether it holds to $z = 0.1$

**Campaign:** [`README.md`](README.md) · **Board item:** **17**, outside workstreams A–E. It comes
before the production repair of `[14-…]` and `[16-…]`, and before any decision to move the
hand-over window ·
**Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-14, on the user's decisions of the same day:
- the repair is the exact non-oscillatory phase by Chebyshev collocation, $K_c$;
- the $T$ measurement comes first, and whether the hand-over window moves is decided from it.

**Where it runs:** on the laptop, in a worktree of its own at the dispatch SHA. Orchestrated on the
laptop ([`orchestrator/prompt-17.md`](orchestrator/prompt-17.md)).
**Uses:** no Ray, no lock, no datastore, and **no change to any production or test file**. It uses:
- measurement scripts, with `numpy`, `scipy` and `mpmath`;
- prompt 16's $K_c$ solver, copied;
- production's functions and background models, imported read-only.

**Commits:** one commit, made by the orchestrator after review. It holds the records, the log, the
board and `docs/OPEN_ISSUES.md`.
**Closes nothing.** It narrows
`[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]` and
`[16-the-gk-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]`, and opens what it finds.
**Recommended model:** **Opus**. This is numerical analysis on a method new to production. Its
readings are fixed before the runs that produce them.

---

## 0. Why this exists

**The choice.** Prompt 16
([`EXACT-PHASE-PROTOTYPE.md`](../../docs/handover/EXACT-PHASE-PROTOTYPE.md)) measured three
repairs of production's Liouville–Green phase, which is $O(x^{-2})$ wherever $w \ne 1/3$. The user
chose **$K_c$**: Kummer's equation for $y = \ln(\alpha/\alpha_{\rm lead})$ in $t = \ln(1+z)$, where
$\alpha = d\theta/dt$ and $\alpha_{\rm lead} = (1+z)\sqrt A$. It is solved by Newton iteration on
Chebyshev collocation with **no boundary condition**, which selects the non-oscillatory solution as
a Levin solve does. On the constant-$w$ stand-ins it was at rounding in $\omega$, `dlnM_dz` and
phase at $x = 19$ and 400.

**What production would do with it.** $\alpha$ depends only on (model, $k$, sector), like the
residual table $\rho$ it would replace (`ComputeTargets/phase_residual.py`). So production would do
one solve per (model, $k$, sector). It covers the whole span after the hand-over, from the
lowest grid node ($z = 0.1$) up to a top redshift $z_{\rm top}$ above every anchor of that $k$.
- **The phase** stays in its present form, $\theta = -[k\,\tau_s.\text{delta} + R.\text{delta}]$.
  $R = \int\alpha_{\rm lead}\,\mathrm{expm1}(y)\,dt$ replaces $\rho$; the large term is untouched.
- **The amplitude** becomes $M \propto \alpha^{-1/2}$, which is exact. `dlnM_dz` comes from $y$'s
  spectral derivative.
- **The match at the hand-over** uses $\alpha$, and **Levin's** $\theta'$ is $\alpha$.

Before that is built, four things are unknown, and this prompt measures them.

1. **Where the solve can start, for $T$.**
   - Production's $T$ hand-over is the first maximum of the numeric $T$ below $z_{e3}$, where
     $k/(aH) = e^3$ (`TkNumericIntegration`, `stop_search_window` from `z_exit_subh_e3`;
     `LiouvilleGreen/integration_tools.find_phase_extremum` walks down from it). In radiation that
     is $x_T = k\tau_s \approx e^3/\sqrt3 \approx 11.6$, plus up to one cycle. Prompt 16's "window
     $x \approx 20$–$400$" was $G$'s variable.
   - Prompt 16's $K_c$ failed on $T$ below $x = 9.415$.
   - **That floor may belong to prompt 16's domain, not to the method.** Its last interval ran from
     9.415 down to $x = 1$, with $2\omega L$ small. In radiation $T$'s normal-form coefficient is
     $1 - 2/x^2$, negative below $x = \sqrt2$, so that interval also contains a turning point.
   - A domain that stops at the hand-over has a top interval whose $2\omega L$ is set by the
     partition, not by $x$. Whether a floor exists there at all has not been measured.
2. **Whether the phase holds to $z = 0.1$.** A relative error $\delta y$ in $\alpha$ costs about
   $\int\alpha_{\rm lead}\,\delta y\,dt$ radians of phase, which grows like $x$, up to $10^{12}$ at
   production's largest $k$. Prompt 16's acceptance test was a tolerance on $y$, not on the phase.
   That it met $10^{-12}$ rad on LambdaCDM is evidence, not a guarantee.
3. **QCD.** Prompt 16 did not run the QCD background, `LambdaCDM_GenericEOS` /
   `QCD_Cosmology`. There $Q$ is built from splines segmented at the cosmology's break points.
   - Collocation intervals must be split at those points.
   - Whether $\alpha$ is continuous across them to tolerance is unknown. If it is not, production's
     representation would need re-matching at each one.
4. **The size of the repair, and its cost on production's backgrounds.** This is how far $R$ and
   $M$ move from today's $\rho$ and $M$, at production's $k$, and the cost against today's residual
   table per (model, $k$, sector).

**What hangs on the answer.**
- **The hand-over window.** It is in this campaign's scope. The user decides from these readings
  whether it stays at 3–6 e-folds.
- **The production solver's design:** its domain rule, its acceptance test in radians, and its
  treatment of break points.

Then come three steps, each a prompt of its own:
1. the collocation machinery moved out of `AdaptiveLevin` into a package that imports only the
   standard library, `numpy` and `scipy`;
2. a generic Kummer solver in that package;
3. the wiring into $T$ and $G$.

B2a (prompt 14) stays paused until the repair lands. **Recommend nothing about the hand-over
window or the solver's design; the user decides on the readings.**

---

## 1. Read first

Every path is read at the dispatch SHA.

1. [`docs/handover/EXACT-PHASE-PROTOTYPE.md`](../../docs/handover/EXACT-PHASE-PROTOTYPE.md), all of
   it, and from [`docs/handover/exact-phase/`](../../docs/handover/exact-phase/):
   - `terms.md`;
   - `scripts/ep_common.py`, `scripts/s01_references.py` and `scripts/s04_Kc.py` (the solver);
   - `scripts/s05_lcdm.py`, which builds production's LambdaCDM without Ray;
   - `out/s04_Kc.txt` (the per-interval conditioning).
2. The board's §3: `[14-…]` and `[16-…]`, with their narrowings.
3. How production forms the phase it would change:
   - `ComputeTargets/phase_residual.py`: its module docstring, `phase_residual_integrand`,
     `residual_node_range`, `cached_phase_residual`;
   - `Quadrature/integrators/WKB_phase_function.py`;
   - `ComputeTargets/TkSourceFunctions.py`: `M`, `dlnM_dz`, `omega`, and its module docstring's
     *Amplitude*;
   - for $G$, `ComputeTargets/GkSourcePolicyData.py`'s amplitude and `_build_phase`.
4. Where the hand-over is:
   - `ComputeTargets/TkNumericIntegration.py` (`_stop_search_window_*_attr`);
   - `ComputeTargets/GkNumericIntegration.py` (the same);
   - `Quadrature/integrators/numeric_with_phase_cut.py`, its `mode == "stop"` branch;
   - `LiouvilleGreen/integration_tools.find_phase_extremum`;
   - `CosmologyConcepts/wavenumber.py`, `find_horizon_exit_time` ($k/(aH) = e^{n}$);
   - `ComputeTargets/handover.py`, the switch node since B1;
   - `main.py`'s source cut at `z_exit_subh_e3` (`max_source = min(k_exit.z_exit_subh_e3, z_init)`).
5. The QCD background, and how to build it without Ray:
   - `CosmologyModels/GenericEOS/` and `ComputeTargets/BackgroundModel.py`'s
     `_cosmology_break_points`;
   - `ComputeTargets/tests/test_background_tau.py`'s `_offline_model` and its QCD fixture (:244);
   - `ComputeTargets/tests/wkb_reference.py`'s `QCDModel`;
   - [`EXACT-PHASE-PROTOTYPE.md`](../../docs/handover/EXACT-PHASE-PROTOTYPE.md) §5's table of how
     QCD supplies each function.
6. Production's $k$: `main.py`, `NUMBER_SOURCE_K_VALUES = 50`, log-spaced over $10^5$–$3\times10^8$/Mpc,
   with `--zend 0.1` as A3 v2 launched.
7. The phase-accuracy targets already in the tree:
   - `phase_residual.py`'s 5.6e-18 rad (LambdaCDM) and 3.8e-16 rad (QCD) for $\rho$ at
     `RHO_GAUSS_ORDER = 4`;
   - `prompts/GkTk-remedial/README.md` §6's $10^{-6}$ rad target.

**The Gate.**
- `HEAD` of the worktree is the dispatch SHA, and `git status --short` is empty.
- The code is unchanged since `levin-phase-floor` 09's: this is empty.
  ```bash
  git diff --stat 5573c5e8 <dispatch SHA> -- AdaptiveLevin ComputeTargets CosmologyModels LiouvilleGreen Quadrature config main.py
  ```
- `./venv/bin/python -m runregistrykit list` shows nothing running or stale.
- `docs/handover/collocation-domain/` does not exist.

---

## 2. What to measure

### 2.1 The solver, and its control

- **Copy prompt 16's solver.** Copy `ep_common.py`, `s01_references.py` and `s04_Kc.py`
  byte-identical into `docs/handover/collocation-domain/scripts/from_16/`, and record their
  SHA-256s in the log.
- **Write new scripts beside them.** Each new script imports from the copies or adapts them. Every
  change to the solver's method is stated in the log and classified: a new domain, partition,
  degree, acceptance test or break-point split.
- **The control, before anything else:** re-run prompt 16's $K_c$ cell ($T$, $w = 2/9$, both
  tolerances) from the copies. It must reproduce `out/s04_Kc.txt`'s lines for that cell exactly.

### 2.2 Part 1: where the solve can start, on the constant-$w$ stand-ins

Use prompt 16's four stand-ins ($w$ = 1/3, 2/9, 1/5, 1/9) and its `mpmath` Bessel-modulus
references, for $T$ and for $G$.

**Production's hand-over point at each $w$.** Compute where production's hand-over falls in $x$.
At constant $w$, $\tau = 2/((1+3w)aH)$:
- $x_G(e^n) = 2e^n/(1+3w)$;
- $x_T(e^n) = c_s\,x_G(e^n)$.

Give $x_T$ and $x_G$ at $e^3$, $e^4$ and $e^6$, and one cycle below $e^3$. Production's $T$ and
$G$ anchors lie between $e^3$ and that point.

**The domain.** Each solve runs over $[x_{\rm top}, x_{\rm prod}]$. $x_{\rm prod}$ is prompt 16's.
- $x_{\rm top} \in \{2, 4, 6, 8, 9.4, 10, 11.6, 13, 15, 18, 20, 25\}$, plus $x_T(e^3)$ and
  $x_G(e^3)$ at that $w$.
- **The top interval** has a length set so that $2\omega L \approx$ 10, 30, 100, 300 and 1000,
  where $\omega L$ is the phase crossed. Give the actual value of each.
- The rest of the domain is partitioned as in prompt 16.
- Use degree 24, and one other degree of your choice, stated.
- Use both tolerances.

**The readings, per cell** (sector × $w$ × $x_{\rm top}$ × top-interval $2\omega L$ × degree ×
tolerance):
1. the relative error of $\alpha$ against the reference, and the `dlnM_dz` error, at $x_{\rm top}$,
   $1.5\,x_{\rm top}$, $2\,x_{\rm top}$ and $10\,x_{\rm top}$;
2. **the phase error in production's form:** $R$ anchored at $x_{\rm top}$, against the
   reference's $\int(\alpha_{\rm ref} - \alpha_{\rm lead})\,dt$ from the same anchor, in radians.
   Read it at the same points and at $x_{\rm prod}$;
3. whether the top interval is accepted, its condition number and its Newton iterations;
4. the sign of the normal-form coefficient on the top interval, and whether it contains a turning
   point;
5. **the floor:** for each sector, $w$ and top-interval $2\omega L$, the smallest $x_{\rm top}$ at
   which reading 1 at $x_{\rm top}$ is within tolerance.

### 2.3 Part 2: production's two backgrounds, at production's $k$

**The models.** Build both without Ray or a store, on the version-2 source grid, as prompt 16's §2.6
did: 1778 nodes, $z$ from 0.1 to $2.06\times10^{16}$.
- `LambdaCDM(Planck2018)`;
- `QCD_Cosmology(Planck2018)`, as `main.py` builds it.

Use `test_background_tau._offline_model`'s route, or `wkb_reference.QCDModel`'s, and say which.
**If the QCD model cannot be built without Ray or a store, stop and ask.** QCD is the reason for
Part 2.

**The $k$.** Use all 50 of production's $k$ if the time budget allows. Otherwise use a stated subset
that includes:
- both ends of the range;
- every $k$ whose interval from $z_{e3}$ to $z_{e6}$ contains one of QCD's break points;
- the $k$ nearest to where QCD's break points fall at 1, 10 and 100 e-folds inside the horizon.

**The domain.** It runs from $z = 0.1$, the grid's lowest node, up to $z_{\rm top}$, for two values:
- $z_{\rm top} = z_{e3}$;
- $z_{\rm top} = z_{e2}$, one e-fold of margin above it.

It is split at every one of `_cosmology_break_points` inside it, and otherwise partitioned
adaptively by the trailing Chebyshev coefficients in $t$. State the rule. Run both sectors and both
tolerances, and the second degree on a stated subset of $k$.

**The readings, per (model, $k$, sector):**
1. **The hand-over facts.**
   - Give $z$, $x_T$ and $x_G$ at $z_{e3}$, $z_{e4}$ and $z_{e6}$.
   - Give the actual numeric stop $z_{\rm init}$ and $x$ there, if `numeric_with_phase_cut` can be
     run without Ray on these models. Otherwise give the first maximum estimated one cycle below
     $z_{e3}$, and say which.
   - Give $w$ and $1 - 3w$ at the stop.
2. **Self-convergence** between the two tolerances and the two degrees:
   - $\alpha$ (relative) and `dlnM_dz`, at the stop, at each break point, at $z_{\rm eq}$ and at
     $z = 0.1$;
   - $R$ anchored at the stop, in radians, at the same points.
3. **An independent check where one exists.** On LambdaCDM, $L_x$ (prompt 16's `s02`/`s05`) at
   $x \ge 10^3$, where its $O(x^{-4})$ error is below $10^{-12}$. Compare $\alpha$ and $R$. On QCD,
   say whether any independent check is available, and use it only if its own error is stated.
4. **The repair's size,** against production's present functions, which are read-only. All in
   radians or relative, at the stop, at each break point, at $z_{\rm eq}$ and at $z = 0.1$:
   - $R.\text{delta} - \rho.\text{delta}$ from the stop, where $\rho$ is `cached_phase_residual`;
   - $M_{K_c}/M_{\rm prod} - 1$;
   - the difference in `dlnM_dz`.
5. **The break points:**
   - $\alpha$'s and $\alpha'$'s jump across each break point inside the domain, against the
     tolerance;
   - for the largest jump, whether $Q$ itself (that is, `*_omegaEff_sq_leading` and `_correction`)
     is continuous there, and to what order.
6. **The phase budget.** Per interval, the a-priori phase bound
   $\int\alpha_{\rm lead}|\delta y|\,dt$, with $\delta y$ the interval's accepted Newton update.
   Its sum to $z = 0.1$, against reading 2's observed phase differences.
7. **The cost:**
   - intervals per (model, $k$, sector), and Newton iterations per interval;
   - evaluations of $Q$, and wall time;
   - against production's `cached_phase_residual` build for the same (model, $k$, sector), timed
     the same way.

### 2.4 The readings fixed before the runs

Write `docs/handover/collocation-domain/terms.md` **after the control (§2.1) holds and before any
Part 1 or Part 2 run**. It must say, in advance:
- **the two tolerances, and the phase target in radians**, with their basis in §1 item 7. Choose
  them conservatively and say why;
- what reading would count as each of the following:
  - **"$K_c$ is within tolerance at production's $T$ hand-over"**: Part 1, with
    $x_{\rm top}$ between $x_T(e^3)$ and one cycle below it;
  - **"$T$'s floor is set by the domain, not by the method"**: for example, the error at
    $x_{\rm top}$ does not grow as $x_{\rm top}$ falls from 25 toward a stated value, provided the
    top interval's $2\omega L$ is at least a stated value;
  - **"The phase does not accumulate"**: on both backgrounds, at every $k$ run, $R$'s
    self-convergence at $z = 0.1$ is within the phase target;
  - **"The break points need no re-matching"**: every jump in $\alpha$ is within tolerance;
  - **"The repair is material"**: against the scales of
    [`SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §1 and §4.3.

These are readings, not pass marks. No threshold is set on cost; cost is reported as a ratio.
Nothing in `terms.md` is changed after a run. A later thought goes in the log as a dated addendum.

---

## 3. What to report

In `docs/handover/COLLOCATION-DOMAIN.md`, written for a reader who has not seen this prompt:

1. **The control**, and what the copies are.
2. **Part 1:**
   - per sector, a table of the floor against the top interval's $2\omega L$, for each $w$;
   - the error at production's $T$ and $G$ hand-over points;
   - where the turning point sits, and how it bears on the floor.
3. **Part 2's hand-over facts:** $x_T$, $x_G$, $w$ at the stop, per $k$ and model.
4. **Part 2's accuracy:** self-convergence, the independent check, and the phase budget against
   the observed phase.
5. **The repair's size**, per $k$, model and sector.
6. **The break points:** jumps, and $Q$'s continuity.
7. **Cost**, as ratios.
8. **Each of `terms.md`'s readings, stated as it came out,** with no recommendation.

---

## 4. Acceptance

1. The Gate holds.
2. **The copies are byte-identical** to prompt 16's, and the control reproduces its cell exactly.
3. **`terms.md` predates every Part 1 and Part 2 output.** Its mtime and SHA-256 are in the log.
4. **Every reading is at both tolerances,** reported side by side.
5. **QCD was run**, or the prompt stopped and asked.
6. **Nothing outside the records changed:** `git diff --stat <dispatch SHA>` lists only
   `docs/handover/collocation-domain/`, `docs/handover/COLLOCATION-DOMAIN.md` and the log. The new
   scripts are `black`-clean; the copies under `from_16/` are left as they were.

---

## 5. Stop conditions, the log, the records

**Stop and ask if:**
- the Gate fails;
- the control does not reproduce prompt 16's cell;
- the QCD model cannot be built without Ray or a store;
- anything needs Ray, a store, the lock, or a change to a production or test file;
- the runs together look like taking more than about three hours of wall time. In that case
  propose a subset first.

**The log:** `prompts/handover/logs/17-collocation-domain-and-handover-margin.md`, in the form of
this campaign's earlier logs. Every deviation is classified `STRUCTURALLY REQUIRED`,
`IMPLEMENTATION CHOICE` or `UNINTENDED DRIFT`.

**The records:**
- `docs/handover/collocation-domain/`, holding:
  - `scripts/`, with `from_16/` inside it;
  - `out/`, each output naming its script's SHA-256;
  - `terms.md`;
- `docs/handover/COLLOCATION-DOMAIN.md`.

**`issues.md`** goes in `docs/handover/collocation-domain/`. It holds what this prompt finds and
does not act on. In particular it proposes narrowings of `[14-…]` and `[16-…]`: QCD's size of the
$x^{-2}$ term, measured by reading 4 against production. The orchestrator opens and narrows on the
board.

**The commit** is the orchestrator's, after review. It holds:
- the records and the log;
- the board's row and item for 17;
- the narrowings, and anything `issues.md` opens;
- `docs/OPEN_ISSUES.md` to match, counted.
