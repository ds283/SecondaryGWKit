# Prompt 16 — a prototype of the exact non-oscillatory phase, measured against the Liouville–Green fixes

**Campaign:** [`README.md`](README.md) · **Board item:** **16**, outside workstreams A–E. It decides
how production's Liouville–Green phase is repaired, before B2a resumes and before E1 ·
**Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-14, on the user's decision of the same day: measure an exact non-oscillatory
phase against Liouville–Green taken in the right variable, before choosing which one production
adopts.
**Where it runs:** on the laptop, in a worktree of its own at the dispatch SHA. Orchestrated on the
laptop ([`orchestrator/prompt-16.md`](orchestrator/prompt-16.md)).
**Uses:** no Ray, no lock, no datastore, and **no change to any production or test file**. A
measurement script, `numpy`, `scipy` and `mpmath`, and production's functions imported read-only.
**Commits:** one commit, made by the orchestrator after review: the records, the log, the board
and `docs/OPEN_ISSUES.md`.
**Closes nothing by itself.** It narrows
`[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]` with its control arm, and
opens what it finds.
**Recommended model:** **Opus**. This is numerical analysis with a literature method new to this
repository; its readings are fixed before the runs that produce them.

---

## 0. Why this exists

**The finding.** Prompt 14's Part A stopped on 2026-12-14. It found that production's
Liouville–Green (LG) frequency for $T_k$ differs from the exact phase rate at order $x^{-2}$
wherever $w \ne 1/3$. Prompt 14's measurement, fitted over 41 values of $x$ from 10 to 1000
against `mpmath` Bessel functions, gave:

| $w$ | `omega`, $x^{-2}$ coefficient | predicted $(1-m^2)/(8m^2)$ | `dlnM_dz`, $x^{-2}$ coefficient |
|---|---|---|---|
| 1/3 | zero; falls as $x^{-4}$, $c_4 = -1.4999$ | 0 | zero; $x^{-4}$, $c_4 = +1.4995$ |
| 2/9 ($b = 0.2$) | +0.0550013 | 0.0550000 | −0.0250021 |
| 1/5 ($b = 0.25$) | +0.0703142 | 0.0703125 | −0.0312528 |

Here $m = (1+3w)/2$, so that $x = k\tau_s \propto (1+z)^{-m}$ at constant $w$.

**The cause.** No term is missing from the equation. Production's normal-form coefficient
$Q_z = A + B + C$ (`ComputeTargets/WKB_Tk.py`) equals the exact equation's to rounding. The error
is in the approximation to its solution. Put the equation in normal form, $u'' + Q(s)\,u = 0$,
and write $u = A\cos\theta$ with $A = \theta'^{-1/2}$. The exact phase then satisfies Kummer's
equation,

$$\theta'^2 = Q - \tfrac12\{\theta, s\},$$

where $\{\cdot, s\}$ is the Schwarzian derivative. First-order LG sets $\omega^2 = Q$, dropping the
Schwarzian. How small that is depends on the variable $s$, because

$$\{\theta, s\} = x'(s)^2\{\theta, x\} + \{x, s\}.$$

- In $x = k\tau_s$ the phase runs almost uniformly, $\{\theta, x\} = O(x^{-4})$, and LG is good to
  $O(x^{-4})$.
- In $z$, the extra $\{x, z\}$ is the same order as the Bessel $(\nu^2 - \tfrac14)/x^2$ term that
  is kept. Dropping it leaves $(1-m^2)/(8m^2x^2)$ in $\omega$.
- At $w = 1/3$, $x \propto 1/(1+z)$ is a Möbius map, whose Schwarzian vanishes. That is why
  this was invisible where the code was validated.

`[07-lg-derivative-truncation-at-handover]` (on the `source-remediation` board, assigned to this
campaign) states $O(x^{-4})$ at $w = 0.2$. That premise holds only in exact radiation. So does the
5e-4 `REALISTIC_LEVIN_THRESHOLD` of `test_quadsource_integral.TestAnalyticOracle`, and the claim
in `test_tk_source_functions.Fixture.theta_exact`'s docstring. `ComputeTargets/WKB_Gk.py` forms
$G_k$'s frequency the same way, as $A + B + C$ in $z$, so $G_k$ very likely carries the same
error.

**The two repairs.**
- **LG in the right variable**, written in $z$: $\omega_z^2 = Q_z - \tfrac12\{x, z\}$ with
  $x = k\tau_s$ for $T$ (and $k\tau$ for $G$). This is first-order LG done in the variable where it
  is accurate, and restores $O(x^{-4})$ on any background. It needs $\tau_s$'s derivatives up to
  third order in $z$, that is $c_s/H$ and its first two derivatives.
- **The exact non-oscillatory phase.** Kummer's equation has, up to terms exponentially small in
  the frequency, a solution that varies on the background's scale rather than the mode's. It is
  the Milne / Ermakov–Pinney amplitude: $A'' + QA = A^{-3}$, $\theta' = A^{-2}$. Solving for it to
  a declared tolerance leaves no truncation at all. This is the "phase function" method of
  Heitman, Bremer and Rokhlin (*J. Comput. Phys.* 290, 2015, "On the existence of nonoscillatory
  phase functions for second order ordinary differential equations in the high-frequency
  regime") and Bremer (*Appl. Comput. Harmon. Anal.* 44, 2018, "On the numerical solution of
  second order ordinary differential equations in the high-frequency regime").

**What decides between them**, and what this prompt measures:
- whether the exact phase can be selected: every other solution of Kummer's equation carries an
  oscillation at twice the mode frequency, of a size set by the starting data's error, which an
  integrator would have to resolve at a cost proportional to $x$;
- whether it is exact down to the hand-over: the smooth solution exists only up to terms roughly
  $e^{-cx}$, and production hands over at $x \approx e^3$–$e^6$ (`TkNumericIntegration`'s stop
  search window, `z_exit_subh_e3` to `z_exit_subh_e6`), where $e^{-19} \approx 6\times10^{-9}$;
- what each costs, against production's present residual quadrature;
- what each needs from a real background, the QCD one included.

**What hangs on the answer.** If the exact phase holds to tolerance at the hand-over at modest cost,
it is the better repair: it removes the truncation rather than reducing it, and E1 and E2 lose
the truncation they were to tune against. If it does not, the LG repair is the answer, and this
prompt will have measured its floor. Either way B2a (prompt 14) stays paused at its Part A stop
until the repair lands; its uncommitted Part A edits wait in its worktree. **The user decides on
this prompt's readings. Recommend nothing about the choice.**

---

## 1. Read first

Every path is read at the dispatch SHA.

1. This board's §3:
   `[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]`, and
   `[07-lg-derivative-truncation-at-handover]` in
   [`prompts/source-remediation/IMPLEMENTATION_STATE.md`](../source-remediation/IMPLEMENTATION_STATE.md)
   §3, whose premise §0 contradicts.
2. `ComputeTargets/WKB_Tk.py` and `ComputeTargets/WKB_Gk.py`: the normal-form coefficient
   $Q_z = A + B + C$ in $z$, and its leading and correction parts. **The leading part fixes the
   variable:** $\sqrt{A} = kc_s/H$ for $T$, whose phase is $k\,$`cs_tau`; and $k/H$ for $G$,
   whose phase is $k\,$`tau`.
3. How production forms the phase and amplitude from them:
   - `ComputeTargets/TkWKBIntegration.py` and `ComputeTargets/GkWKBIntegration.py`: `compute()`
     and `store()`. The phase is the leading part plus a residual (`theta_residual`), and the
     residual's table has Gauss order `rho_gauss_order`. The amplitude is $1/\sqrt{\omega}$.
   - `ComputeTargets/TkSourceFunctions.py`: `omega` (:835) and `dlnM_dz` (:816), the closed-form
     derivative pieces. For $G$, their counterparts in `ComputeTargets/GkSource.py`.
4. `ComputeTargets/tests/test_gk_wkb_phase.py`, `_attach_tables_from_integrands` (:169): how a
   stand-in model is given production's `CumulativeTable`s for `tau`, `cs_tau` and `friction_F`,
   exactly as `compute_background` builds them.
5. The exact forms, for the references:
   - `ComputeTargets/tests/domenech.py`: $w = c_s^2 = (1-b)/(3(1+b))$, the repository's `b`;
   - `ComputeTargets/analytic_Gk.py`: $G$'s constant-$w$ Bessel form (`compute_analytic_G`);
   - `ComputeTargets/tests/test_tk_source_functions.py`: `Fixture.theta_exact` (:368, :615), $T$'s
     exact phase on the fixture. Its docstring's claim of $O(x^{-4})$ is the one §0 contradicts.
6. [`docs/handover/SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §1 and §4.3: the scale of
   what matters. The seam's residue $D$ reaches $3.6\times10^{-3}$ of $N$, and the LG term `TLG`
   lies between $10^{-6}$ and $1.4\times10^{-4}$ of $N$.
7. The two papers in §0, if they can be fetched. Nothing in this prompt depends on more of them
   than §0 states.

**The Gate.**
- `HEAD` of the worktree is the dispatch SHA, and `git status --short` is empty.
- The code is `levin-phase-floor` 09's:
  `git diff --stat 5573c5e8 <dispatch SHA> -- AdaptiveLevin ComputeTargets CosmologyModels LiouvilleGreen Quadrature config main.py`
  is empty.
- `./venv/bin/python -m runregistrykit list` shows nothing running or stale.
- `docs/handover/exact-phase/` does not exist.

---

## 2. What to measure

### 2.1 The models

Four constant-$w$ backgrounds, with `wBackground` = `wPerturbations` = $w$:

| $w$ | $b$ | $m = (1+3w)/2$ | predicted $c_2 = (1-m^2)/(8m^2)$ |
|---|---|---|---|
| 1/3 | 0 | 1 | 0 |
| 2/9 | 0.2 | 5/6 | 0.055 |
| 1/5 | 0.25 | 4/5 | 0.0703125 |
| 1/9 | 0.5 | 2/3 | 0.15625 |

- **Build each production-shaped.** Use production's `BackgroundModel.functions` where a
  constant-$w$ background can be expressed through them. Otherwise use a stand-in carrying the
  same function names, given production's `CumulativeTable`s by `_attach_tables_from_integrands`.
  Say which.
- **Check it before use.** `Hubble`, $w$, $\epsilon$ and every derivative an arm uses agree with
  the closed forms to rounding, at five redshifts across the range used.

### 2.2 The two sectors and their references

- **$T$** (`Tk_omegaEff_sq*`, $x = k\tau_s$) and **$G$** (`Gk_omegaEff_sq*`, $x = k\tau$).
- **The index $\nu$.** For each sector, derive $\nu$ from the code's own $Q_z$. Confirm it by
  substitution: the exact solution satisfies the code's equation, the residual evaluated at 40
  digits. Cross-check against `domenech.py` and `analytic_Gk.py`.
- **The reference.** The exact non-oscillatory phase is the Bessel modulus phase. In $x$,
  $$\alpha_x = \frac{2}{\pi x\,\big(J_\nu(x)^2 + Y_\nu(x)^2\big)},\qquad \theta(x) = \int \alpha_x\,dx,$$
  with the normal-form amplitude following from $J_\nu^2 + Y_\nu^2$ and the normal-form
  prefactor. Convert to $z$ through $x(z)$. Evaluate with `mpmath` at 40 digits, to give the
  reference $\omega$ (that is, $d\theta/dz$), $\theta$ and `dlnM_dz`.

### 2.3 The three arms

- **$L_z$, the control:** production's $\omega = \sqrt{Q_z}$ and its `dlnM_dz`, as the consumers
  form them. Fitted as in §0, it must reproduce $c_2$ to four significant figures at every
  $w \ne 1/3$, and $O(x^{-4})$ at $w = 1/3$, for $T$. For $G$ it is measured, not predicted.
- **$L_x$:** $\omega_z^2 = Q_z - \tfrac12\{x, z\}$, built in the measurement script only, with
  the matching amplitude. Expected $O(x^{-4})$. Report $c_4$ and the error at $x = 19$.
- **$K$, the exact phase:** the non-oscillatory solution of Kummer's equation, integrated from a
  start $x_s$ down to the hand-over and below.
  - **The formulation is your choice, stated and justified.** Candidates are Ermakov–Pinney for $A$,
    written as a residual against $L_x$ so that nothing large is differenced, or the
    log-derivative (Riccati) form. Integrate in $\ln(1+z)$ as production does, or say why not.
  - **Start it twice:** from $L_z$'s data at $x_s$, and from $L_x$'s.
  - **Starts** $x_s \in \{10^2, 10^3, 10^4, 10^6, x_{\rm prod}\}$, where $x_{\rm prod}$ is the
    deepest $x$ production reaches. Compute it from the LambdaCDM model `main.py` builds, for
    $k = 10^5$/Mpc at `--zend 0.1`, A3 v2's launch values. If that model cannot be built without
    Ray or a store, compute $x_{\rm prod}$ from its closed-form background, and say so.
  - **Two solver tolerances**, a decade apart, for every $K$ reading.

### 2.4 The readings

For each sector, each $w$, each arm, and for $K$ each start and each tolerance:

1. **The $\omega$ error.** The relative error of $\omega$ against the reference, on at least 41
   log-spaced $x$ from $x_s$ (or $10^3$ for $L_z$ and $L_x$) down to $x = 1$. Give the $x^{-2}$,
   $x^{-4}$ and $x^{-6}$ fit coefficients where the error is a power law.
2. **The phase error.** The accumulated error $\int(\omega - \omega_{\rm ref})\,dz$ from $x_s$, in
   radians, at $x = 400, 100, 19, 10, 5$ and $2$.
3. **The `dlnM_dz` error,** relative, at the same points.
4. **For $K$, the admixture:** the amplitude of the component of $K$'s $\omega$ error that
   oscillates at twice the phase. Set it beside the start data's error at $x_s$.
5. **For $K$, the cost:**
   - solver steps, RHS evaluations and wall time;
   - **the steps per mode cycle crossed**, since a selected smooth solution must not scale with
     the cycles.
6. **For $K$, the floor:** the largest $x$ below which $K$'s error leaves its tolerance. Set it
   beside the hand-over window, $x \approx 20$–$400$.
7. **The present cost, for comparison:** production's residual quadrature over the same span, on
   the same model, measured the same way. If the producer cannot run Ray-free on the model, time
   its quadrature step directly, and say so.

### 2.5 What a real background must supply

This is read-only inspection, with no run. For $L_x$ and $K$, list every function each needs from
`BackgroundModel.functions`. For `LambdaCDM` and `LambdaCDM_GenericEOS` (the QCD background), say:
- whether it exists (for example `d2_wPerturbations_dz2`, `d2_lnH_dz2`, `d2_epsilon_dz2`);
- how it is computed (closed form, spline derivative and its order, or table);
- whether anything about it is known to be poorly conditioned, citing the record that says so.

### 2.6 Production's own background, if it can be built

This needs the LambdaCDM model `main.py` builds without Ray or a store. If it cannot be built
that way, say so and skip §2.6: that is not a stop.

If it can be built:
- run $L_z$, $L_x$ and $K$ for $k = 10^5$ and $3\times10^8$/Mpc, from $x_{\rm prod}$ down through
  the hand-over window;
- report the pairwise differences in $\omega$ and in phase.

There is no exact reference there. $K$ at two tolerances stands as the reference only if §2.4
validates it on the constant-$w$ models. The differences between the arms across the QCD
transition and towards equality are what production's error actually is.

### 2.7 The readings fixed before the runs

Write `docs/handover/exact-phase/terms.md` **before any $K$ run**, after the references and the
control (§4 items 2 and 3) hold. It must say, in advance:
- the solver tolerances, and why;
- what reading would count as each of the following, stated against §1 item 6's scales:
  - "**$K$ is exact to tolerance at the hand-over**";
  - "**$K$ is selected**": the admixture at or below its start data's error, with steps per cycle
    falling as $x_s$ grows;
  - "**$K$ has a floor in the hand-over window**";
  - "**$L_x$ is $O(x^{-4})$**".

These are readings, not pass marks. No threshold on cost is set; cost is reported as a ratio to
the present quadrature. Nothing in `terms.md` is changed after a $K$ run. A later thought goes in
the log as a dated addendum.

---

## 3. What to report

In `docs/handover/EXACT-PHASE-PROTOTYPE.md`, written for a reader who has not seen this prompt:

1. **The control:** $L_z$'s fitted $c_2$ against $(1-m^2)/(8m^2)$, for $T$ and $G$.
2. **One table per sector:**
   - rows: $w$ × arm (and for $K$, start × tolerance);
   - columns: §2.4 readings 1–3 at $x = 400, 19, 5$;
   - for $K$, its admixture, steps per cycle and floor.
3. **Cost:** $K$ and $L_x$ against the present quadrature, as ratios.
4. **§2.5's table** of what each arm needs from the two real backgrounds.
5. **§2.6's differences,** or why there are none.
6. **Each of `terms.md`'s readings, stated as it came out,** with no recommendation.

---

## 4. Acceptance

1. The Gate holds.
2. **The references hold.** For each sector and $w$, the exact solution satisfies the code's
   equation with a residual at the 40-digit level, and $\nu$ agrees with `domenech.py` and
   `analytic_Gk.py`.
3. **The control holds:** $L_z$ reproduces §0's coefficients for $T$, to four significant figures.
4. **`terms.md` predates every $K$ run.** Its mtime and SHA-256 are in the log.
5. **Every $K$ reading is at two tolerances,** and the two are reported side by side.
6. **Nothing outside the records changed:** `git diff --stat <dispatch SHA>` lists only
   `docs/handover/exact-phase/`, `docs/handover/EXACT-PHASE-PROTOTYPE.md` and the log. The
   scripts are `black`-clean.

---

## 5. Stop conditions, the log, the records

**Stop and ask if:**
- the Gate fails;
- a reference does not satisfy the code's equation, or the index disagrees with `domenech.py` or
  `analytic_Gk.py`;
- the control does not reproduce §0's coefficients. If so, §0 is in doubt;
- anything needs Ray, a store, the lock, or a change to a production or test file;
- no formulation of $K$ converges at all after a fair attempt. In that case report what was
  tried, rather than tuning without end;
- the runs together look like taking more than about two hours of wall time.

**The log:** `prompts/handover/logs/16-exact-phase-prototype.md`, in the form of this campaign's
earlier logs, with every deviation classified `STRUCTURALLY REQUIRED`, `IMPLEMENTATION CHOICE`
or `UNINTENDED DRIFT`.

**The records:**
- `docs/handover/exact-phase/`: `scripts/`, `out/` (each output naming its script's SHA-256) and
  `terms.md`;
- `docs/handover/EXACT-PHASE-PROTOTYPE.md`.

**`issues.md`:** in `docs/handover/exact-phase/`. It holds what this prompt finds and does not
act on, in particular:
- whether $G$ carries the $x^{-2}$ error;
- the narrowing of `[14-…]` by the control.

The orchestrator opens and narrows on the board.

**The commit** is the orchestrator's, after review: the records, the log, the board's row and item
for 16, `[14-…]` narrowed, anything `issues.md` opens, and `docs/OPEN_ISSUES.md` to match,
counted.

---

## 6. Amendment, 2026-12-14: a fourth arm, $K_c$, the exact phase by collocation

Added on the user's decision the same day, after dispatch. It adds an arm and changes nothing above.

### 6.1 Why

The Levin equation $p' + ig'p = f$ has a smooth solution plus an unwanted oscillatory one,
$Ce^{-ig}$. Collocation on a smooth basis, with no boundary condition, cannot represent the
unwanted one, and so returns the smooth one.

Kummer's equation, written for $\alpha = \theta'$ in any variable $s$, has the same structure:

$$\alpha^2 = Q - \tfrac12 S[\alpha], \qquad S[\alpha] = \frac{\alpha''}{\alpha} - \frac32\Big(\frac{\alpha'}{\alpha}\Big)^2.$$

- Its non-smooth solutions differ from the smooth one by oscillations at $2\theta$.
- Linearised about the smooth solution, it is a second-order operator whose homogeneous solutions
  are $\cos 2\theta$ and $\sin 2\theta$.

So a Newton iteration on Chebyshev collocation nodes, with no boundary condition, should select
the smooth solution as a Levin solve does. If it does, it needs:
- no starting data, and so no admixture and no deep start;
- only $Q$ at the nodes, the derivatives of $\alpha$ coming spectrally from $\alpha$;
- no particular variable, since nothing is truncated.

Its expected limit is Levin's: at low frequency, when $2\omega$ times an interval's length is
small, the $2\theta$ oscillations become representable and the collocation matrix nearly singular.

### 6.2 The arm

**The solve.**
- Solve Kummer's equation for $\alpha$ in $\ln(1+z)$, as production integrates, or in $z$ if you
  say why.
- Use Chebyshev collocation on adaptive intervals, with no boundary condition, by Newton
  iteration from $\alpha_0 = \sqrt{Q}$.
- As a variant, also run the fixed-point iteration $\alpha_{n+1} = \sqrt{Q - \tfrac12 S[\alpha_n]}$
  with spectral derivatives. Report how many iterations it takes, and whether it converges or
  stalls.

**The intervals.**
- State the degree, for example 16–32, and the splitting rule.
- An interval is accepted when:
  - the Newton update and the residual are below the tolerance;
  - $\alpha$'s trailing Chebyshev coefficients have decayed below it.
- Report the intervals per decade of $x$.

**The phase.** Integrate $\alpha$ on each interval and join continuously; only a global constant
is free. Report $\alpha$'s mismatch at every interval join.

**Where it runs:** from $x_{\rm prod}$ down to $x = 1$, or as far down as it solves. It is run
for both sectors and all four $w$, at two tolerances a decade apart. §2.6 applies to it as to the
other arms.

### 6.3 Its readings

These are added to §2.4 for $K_c$:
- items 1–3: the errors in $\omega$, phase and `dlnM_dz`;
- item 4: the $2\theta$ component of its $\omega$ error, which should sit at tolerance;
- item 5: Newton steps per interval, the number of intervals, and the wall time;
- item 6: its floor;
- item 7: the comparison with the present quadrature;
- **its conditioning:** the collocation Jacobian's condition number on each interval, set beside
  $2\omega L$, where $L$ is the interval's length in the solve variable. Name the $x$ at which the
  solve fails or the condition number passes $10^{12}$.

**`terms.md`.** Its readings for $K_c$ are:
- "**$K_c$ is exact to tolerance at the hand-over**";
- "**$K_c$'s conditioning floor lies below the hand-over window**".

Both are fixed before any $K_c$ run. If `terms.md` is already written, they go in a dated addendum
to it, written before the first $K_c$ run, and the log records its mtime and SHA-256. Nothing
already in `terms.md` changes.

### 6.4 What else this changes

- **§3** reports $K_c$ beside $K$ in every table.
- **§4 item 5** covers $K_c$.
- **§5's time budget** becomes about three hours of wall time in all.
- **The orchestrator's check 5** re-runs one $K_c$ cell as well:
  $T$, $w = 2/9$, both tolerances.
- **Recommend nothing.** The comparison between $K$ and $K_c$ is reported, not judged.
