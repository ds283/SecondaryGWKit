# The phase repair in production: option (d) with R1 — design

**Status:** drafted 2026-12-15 (`91da67649`), and **§2's four decisions taken by the user the same day**. The
question left open, whether `AdaptiveLevin`'s optional `mpmath` and `seaborn`/`matplotlib` imports go (§2, P1), was
answered by the user after prompt 20 landed, also on 2026-12-15: they stay.
**Decision:** `handover` README §7 **D8** (option (d) with R1,
the ripple accepted, the reasons recorded as comments in the code). **Evidence:**
[`HYBRID-BREAKPOINTS.md`](HYBRID-BREAKPOINTS.md) (prompt 19), [`HYBRID-PHASE.md`](HYBRID-PHASE.md) (prompt 18),
[`COLLOCATION-DOMAIN.md`](COLLOCATION-DOMAIN.md) (prompt 17), [`EXACT-PHASE-PROTOTYPE.md`](EXACT-PHASE-PROTOTYPE.md)
(prompt 16). Line numbers below are at `a52817cf2`.

## 0. What changes, in one paragraph

Production's WKB representations of $T_k$ and $G_k$ use one Liouville–Green (LG) phase and one matched pair
$(B, \delta)$ per object. The repair replaces the phase and the frequency with the exact non-oscillatory solution of
Kummer's equation, solved once per (model, $k$, sector). Below a junction near $z_{e5}$ it is solved by $K_c$
(Chebyshev collocation, no boundary condition), and above it by $K$ (Kummer's equation as an initial-value
problem). The representation is re-matched at every declared break point below its anchor, so each object
carries one $(B_j, \delta_j)$ per piece between declared points. The consumers spline each piece separately.
The numerical side does not change: the hand-over stays at today's stop.

## 1. The design, as measured

Everything in this section is what prompts 17–19 ran and measured. The repair transcribes it; it does not
re-decide it.

### 1.1 The phase solution, per (model, $k$, sector)

**Variables** (prompt 18's `hybrid.py`, prompt 19's `bp_rep.py`):
- $t = \ln(1+z)$, $s = 1+z$;
- $A$ and $C$, production's split of $Q_z$ (`Tk|Gk_omegaEff_sq_leading` and `_correction`);
- $\alpha_{\rm lead} = s\sqrt A$ and $\alpha = d\theta/dt$;
- $y = \ln(\alpha/\alpha_{\rm lead})$, $p = d\ln\alpha/dt$, and $R(t) = \int \alpha_{\rm lead}\,{\rm expm1}(y)\,dt$.

$R$ replaces production's $\rho$. Where $\rho.{\rm delta}$ integrates $\omega_{\rm LG} - \sqrt A$, $R$ integrates
$\omega_{\rm exact} - \sqrt A$. The readings are:
- $\omega = \sqrt A\,e^{y}$;
- $d\ln\omega/dz = (p-1)/s$;
- $d\ln M/dz = -\epsilon/(2s) - (p-1)/(2s)$, plus $\tfrac32(1+w_P)/s$ for $T$.

**The domain** is $[z = 0.1, z_{e2}]$, split at a junction $t_j$:
- **The junction** is nominally $z_{e5}$, by production's `_solve_horizon_exit`. Prompt 18's per-$k$ rule moves it
  once: if the first declared point $u_b$ below $z_{e5}$ spans $2[x(u_b + \sigma) - x(z_{e5})] < \Lambda_j = 150$
  rad, the junction moves to $u_b - \sigma$. Here $x$ is $k\,c_s\tau$ ($T$) or $k\tau$ ($G$), and
  $\sigma = $ `BREAK_POINT_STANDOFF` $= 10^{-12}$.
- **Below the junction: $K_c$.** It solves for $y$ at degree $+1$ Lobatto nodes by undamped Newton, with at most 30
  steps.
  - Segments are cut at every declared point $u \mp \sigma$.
  - Each segment starts as one interval per decade of $x$, and an interval that fails is bisected, to depth 6.
  - An interval is accepted when Newton converges and the trailing three Chebyshev coefficients are within
    tolerance.
  - The **stricter test** is condition number $\le 10^4$ and no halved attempt spanning under 30 rad. It held in
    every cell at $n = 5$ (HYBRID-PHASE §5.1).
- **Above the junction: $K$.** It integrates $(y, p, R)$ by `scipy.integrate.Radau` with the analytic Jacobian, from
  $K_c$'s state at $t_j$ up to $z_{e2}$, with a fresh stepper per stop.
  - **At each declared point it crosses ("variant c", R1),** $\alpha$ is continuous:
    $y_{\rm hi} = y_{\rm lo} + \ln(\alpha_{\rm lead,lo}/\alpha_{\rm lead,hi})$, $p_{\rm hi} = p_{\rm lo} - \Delta a_t$,
    and $R$ is unchanged.
  - $a_t = \epsilon - 3(1+w_P) - 1$ ($T$) or $\epsilon - 1$ ($G$).
- **Settings: the reference setting** — $K_c$ degree 24, $K_c$ tolerance $10^{-11}$, $K$ tolerance $10^{-11}$ —
  at $n = 5$, $\Lambda_j = 150$.
- **Break points** come only from `_cosmology_break_points(cosmology, z_lo, z_hi, kind=BREAK_POINT_ALL)`, converted
  to a list in $t$ and passed to the solvers. No literal appears in solver code.

### 1.2 The representation, per object

- **At the anchor** $z_a$ (the numerical stop for seeded objects; $z_{\rm source}$ for pure-WKB $G$), $(B_0, \delta_0)$
  come from production's matching formula, with the exact $\omega$ and $d\ln\omega/dz$ in place of the LG ones.
- **At every declared point $u$ below the anchor**, $T$ and $T'$ are read from the piece above: its state at
  $u + \sigma$, its phase at $u$. They are matched with the lower side's $\omega$ and $d\ln\omega/dz$ at
  $u - \sigma$.
- **Each new piece** is anchored at $z(u)$, with $R_a = R(u - \sigma)$ and $H_a = H(u - \sigma)$.
- **On piece $j$:**
  - $T = B_j\sqrt{H_{a_j}/H}\,\omega^{-1/2}\,e^{F(z_{a_j}, z)}\sin(\theta_j + \delta_j)$, with
    $\theta_j = -[k\,x.{\rm delta}(z_{a_j}, z) + R_{a_j} - R(z)]$;
  - $G$ is the same without $e^F$.

### 1.3 The consumers

This is prompt 19 Part 4's construction, which handed on at most $1.2\times10^{-7}$ of the envelope on LambdaCDM,
and on QCD $1.46\times10^{-4}$ ($T$), $2.40\times10^{-4}$ ($dT/dz$) and $1.41\times10^{-4}$ ($G$), all above the
discontinuity.
- **$T$:** cubic splines in $\log(1+z)$ of $\varphi = \Theta + k\,c_s\tau.{\rm delta}(z_{\rm stop}, z)$, of the
  amplitude $M$ and of $d\ln M/dz$, split at every declared point. One extra sample sits $2\sigma$ either side of
  each point. Then $\omega = \sqrt A + \varphi'$.
- **$G$:** at each $z_R$, cubic splines in $\log(1+z_s)$ of the amplitude and of
  $\varphi_G = \Theta_R + k\tau.{\rm delta}(z_s, z_R)$, split at every declared point in $z_s$, with side samples
  the same way.

## 2. The user's decisions

Each item below was put to the user with a recommendation, and is recorded with what was decided and when. The
options not taken are kept, because they are the reasons.

**P1 — the package. DECIDED 2026-12-15: `Collocation/`, as recommended.**
- One in-repository package, `Collocation/`, importing only stdlib, numpy and scipy, holding:
  - `chebyshev.py`: Lobatto nodes, the first-derivative matrix, Clenshaw–Curtis weights, Chebyshev coefficients,
    interpolant evaluation and antiderivative. The first three **move** from `AdaptiveLevin/levin_quadrature.py`
    (`_chebyshev_base` :2279, `chebyshev_matrices` :2338, `_cc_weights_base` :2378). `AdaptiveLevin` then imports
    them, one way, and its results must stay bit-identical.
  - `kummer_collocation.py`: $K_c$.
  - `kummer_ivp.py`: $K$ and its restart rules.
- **The interface.** The problem is given as callables on $t$:
  - $\alpha_{\rm lead}$, $(\ln\alpha_{\rm lead})'$ and $Q_t - \alpha_{\rm lead}^2$;
  - an initial guess for $y$;
  - for the restart, $\alpha_{\rm lead}$ and $a_t$ either side of a point.

  Break points are a list in $t$, and the standoff is a parameter.
- **Two facts bear on this:**
  - `AdaptiveLevin` imports `utilities.format_time` (:241), the one project coupling, which goes. It also imports
    `mpmath` lazily on its Clenshaw–Curtis fallback path (:2450), and `seaborn`/`matplotlib` for diagnostics only
    (:6536). **Do those two stay, as optional third-party imports, or must they go too? DECIDED 2026-12-15, after
    prompt 20 landed: they stay.** The user: *"The lazy imports in `AdaptiveLevin` are OK."* Prompt 20 left them
    where they are, and its boundary test names them as the only third-party imports `AdaptiveLevin` keeps besides
    numpy and scipy, each lazy at its one site. `mpmath` computes the 160-bit node corrections of Levin's double-double fallback
    (`_chebyshev_base_corrections`, :2437), so removing it is a change to Levin's arithmetic and would be a prompt
    of its own.
  - Moving the derivative matrix changes $K_c$'s arithmetic by up to $8.5\times10^{-13}$ against the harness's
    Trefethen `cheb_D` (degree 24). So production's $K_c$ is checked against prompt 19's records to a stated
    tolerance, not bit for bit.
- **The name** was the user's to choose; they kept `Collocation/`.

**P2 — where the solve runs. DECIDED 2026-12-15: a per-worker cache, as recommended.** The user: *"a per-worker
cache seems fine for now. We can consider a stored pipeline stage later."*
- **Inside the WKB Ray task, through a per-worker cache**, as `cached_phase_residual` does today
  (`ComputeTargets/phase_residual.py:380-463`). It would be keyed (store id, $k$, sector, settings), with the same
  LRU cap and weakref guard.
  - The solve is deterministic, so every worker computes the same solution.
  - Its cost against today's table, at $n = 5$, is:

    | | $Q$ evaluations | wall |
    |---|---|---|
    | LambdaCDM $T$ | 0.67 | 1.54 |
    | LambdaCDM $G$ | 0.097 | 0.154 |
    | QCD $T$ | 0.92 | 1.63 |
    | QCD $G$ | 0.74 | 1.08 |
- **The alternative** is a stored target, `ExactPhase` per (model, $k$, sector), computed in a new stage after the
  background. It buys a stored, auditable phase, and an end to `[14-rhs-evaluations-depend-on-build-order]`. It
  costs a table, a stage, and a read in every WKB task. Nothing measured separates the two on correctness.
  **Deferred, not rejected:** the user may take it up later. The adapter (prompt 21) keeps the solve behind one
  function, so a stored stage would replace the cache without touching the WKB tasks' callers.

**P3 — what happens when a solve does not pass. DECIDED 2026-12-15: the object fails loudly, as recommended.**
- **The object fails loudly.** A $K_c$ interval kept at maximum depth, a stricter test that does not
  hold, or $K$ reaching its step cap raises in the WKB task. No row is stored.
- None of these happened in 600 cells (HYBRID-BREAKPOINTS §7.1; HYBRID-PHASE §5.1). Prompt 17's addendum found
  accepted solves wrong by $3.5\times10^{-4}$ rad where conditioning was bad, and that is the case the stricter
  test exists to refuse.

**P4 — the settings. DECIDED 2026-12-15: as recommended.**
- The reference setting, $n = 5$ and $\Lambda_j = 150$, as measured, as module constants of
  `ComputeTargets/exact_phase.py`. Each goes into the WKB objects' lookup key.
- The cheaper (32, $10^{-10}$, $10^{-10}$) also passed everywhere in Part 3. Choosing it would be a cost decision,
  which §0.4 of the campaign README puts after correctness.

## 3. What the repair has to design that was not measured

Each item is settled inside the prompt that owns it, which states the alternatives and measures where it says so.

- **Evaluating $K$ at an arbitrary $z$.** Every measurement read $K$ at step ends: a fresh stepper per stop. The
  objects' anchors are off-grid and differ per object ($G$ has one per seeded source).
  - **Proposed.** $K$ is integrated once per (model, $k$, sector) over a fixed stop set: the model's sample grid in
    $K$'s band, the junction, $z_{e2}$, and each declared point $\pm\sigma$ and $\pm 2\sigma$.
  - Any other $z$ is reached by a short integration from the stored state at the nearest stop below it.
  - Values at the stop set then never depend on which anchors exist, so the stored values do not depend on
    scheduling.
  - Below the junction, $K_c$'s Chebyshev interpolants are evaluated directly.
- **Storage.**
  - **Proposed:** a child table per WKB object, `TkWKBPiece` and `GkWKBPiece`, with one row per piece:
    - the piece's index, its top and bottom $z$, and its anchor $z_{a_j}$;
    - $B_j$ and $\delta_j$;
    - the piece's two end samples, at $u \pm 2\sigma$.
  - The end samples cannot be `redshift` rows: they lie $2\times10^{-12}$ apart in $t$, and a redshift row is
    identified to $10^{-7}$ relative.
  - The value rows gain the per-sample amplitude $M$, $d\ln M/dz$ and the exact $\omega$. `theta_residual` becomes
    $\varphi$, including $\delta_j$.
  - `rho_gauss_order` leaves the lookup key, and the $K_c$/$K$ settings enter it.
  - `FINGERPRINT_FORMAT` moves, with a new golden file. Schema changes are free here; there is nothing to backfill.
- **$G$'s side samples in $z_s$.** Part 4 put two extra sources $2\sigma$ either side of each declared point. In
  production those would be GkWKB objects at sources that cannot be `redshift` rows.
  - The source grid already places a straddling pair a quarter of a base interval either side of each declared
    point, and refines $\pm5$ intervals by 2 (`CosmologyConcepts/wavenumber.py:113-126`).
  - Whether that pair can end each piece in place of the $2\sigma$ samples has not been measured. **The $G$
    prompt measures both**, on the same cells as Part 4, and takes the pair only if it hands on no more than the
    side samples. The same comparison is made for $T$.
- **A recorded decision this overturns.** `ComputeTargets/tests/test_primitive_phase.py:644-754`
  (`TestBreakPointKnotsBuyWhatTheSamplesResolve`) found per-segment $\varphi$ splines 5.0 times worse than one
  spline. That was for a smooth $\varphi$. Under the repair, $\varphi$ jumps by $\Delta\delta_j$ at each re-match,
  which is the case that test's own positive control says segmenting fixes. The test is rewritten, not deleted, and
  the comment says why.
- **The Levin partition.**
  - Today declared points are only Levin knots (`QuadSourceIntegral._phase_group_knots`, :210-213), not partition
    edges (`build_partition`, :310-564).
  - With $\delta_j$ jumping, the composed phase is discontinuous at a point, and `adaptive_levin_sincos` assumes a
    smooth phase on its span.
  - **Proposed:** every declared point inside an oscillatory factor's WKB range becomes a partition edge.
  - Prompt 19 Part 2 measured knots only on windows *above* a point, so this is correct by construction, not by
    measurement. A test pins it.

## 4. The prompts

These are written in batches, each after the previous one lands. Numbering continues from 19. **Prompt 20 was
written on 2026-12-15:** [`prompts/handover/20-the-collocation-package.md`](../../prompts/handover/20-the-collocation-package.md).
**Prompt 21 was written the same day, after 20 landed:**
[`prompts/handover/21-the-exact-phase-adapter.md`](../../prompts/handover/21-the-exact-phase-adapter.md). Writing it found
that a moved junction gives $K$ a zero-length first segment, which prompt 19's `run_K` accepted and prompt 20's
`segments_between` refuses; the adapter makes that first crossing itself (prompt 21 §0.1). **Prompt 22 was written the
same day, after 21 landed:** [`prompts/handover/22-the-transfer-function-on-the-exact-phase.md`](../../prompts/handover/22-the-transfer-function-on-the-exact-phase.md).
Writing it found that $\varphi$ on a piece holds the large constant $k\,x.{\rm delta}(z_{\rm init}, z_{a_j})$, which prompt 19's
harness summed in floats; the table's `delta` is exactly additive, so production forms $\varphi$ from small terms with that
constant reduced exactly (prompt 22 §0.1). **Prompt 23 was written on 2026-12-16, after 22 landed:**
[`prompts/handover/23-the-greens-function-on-the-exact-phase.md`](../../prompts/handover/23-the-greens-function-on-the-exact-phase.md).
Writing it found that §3's side samples are, for $G$, objects at sources that cannot be `redshift` rows, needing a
numerical run where the source is seeded; so prompt 23 measures one spline, the straddling pair and the side samples
first, and stops if only the side samples will do (prompt 23 §0.1). Before dispatch, the user decided that §1.3's amplitude splines, $T$'s $M$
and $G$'s amplitude, become splines of their logarithms, since a cubic spline of a near-power is wrong by
$h^4p^4/384$ (`[22-the-consumers-cubic-spline-of-m-is-wrong-by-h4-p4-over-384]`); prompt 23 makes that change for
both sectors.

| # | Prompt | Lands | Depends on |
|---|---|---|---|
| 20 | **The package.** Move the Chebyshev primitives, with `AdaptiveLevin` bit-identical. Remove `format_time`. Write $K_c$ and $K$ against the generic interface, with an `on_attempt` callback in place of the harness's monkeypatched `LoggingInterval`. Add an `ast` import-boundary test. Unit tests on prompt 16's constant-$w$ stand-in (exact solution) and C3's null break point. | the package and its tests; nothing in production calls it | P1 |
| 21 | **The adapter.** `ComputeTargets/exact_phase.py`: sector coefficients from `WKB_Tk`/`WKB_Gk`, the junction rule, break points from the declaration, the cache (P2), the fixed stop set and the evaluation API, the refusal (P3). Reproduce prompt 19's Part 3 readings on a stated sample of cells, both models, to a stated tolerance. | the adapter; production still on $\rho$ | 20, P2–P4 |
| 22 | **$T$, end to end.** `TkWKBIntegration` from the exact phase, re-matched at every declared point. The piece table and value columns, and the factory, key and fingerprint. `TkSourceFunctions` and a segmented `PrimitivePhase`. Partition edges for $T$. Its tests on a stand-in cosmology that declares break points: none has one today. Retire the $T$ half of the $\rho$ path. | $T$ on the exact phase | 21 |
| 23 | **$G$, end to end.** The same for `GkWKBIntegration`, `GkSource` and `GkSourcePolicyData`. The side-sample measurement (§3). Partition edges for $G$. Retire `cached_phase_residual`, `phase_residual.py` and `WKB_phase_function`'s residual path. Update `main.py`'s solver label and `test_main_plumbing`'s sites. | $G$ on the exact phase; $\rho$ gone | 22 |
| 24 | **Certification.** A rehearsal pair on the Mac Studio (before and after), compared by `tools/store_value_diff.py`, which first learns to pair rows across a replaced identity leaf. Background, numerical $T$, numerical $G$ and `QuadSource` must be bit-identical. The WKB classes and their descendants are tabulated. | the certificate | 23 |

**Row 24, as written (2026-12-16):** two pairs, not one. The rehearsal scope is LambdaCDM's, which declares no point, so a second pair on QCD at three $k$ over $3.6\times10^6$–$3\times10^8$ exercises the re-match, the pieces and $G$'s partition edges. The two trees' schemas differ, so each store is read at the tree that wrote it and the readings are compared (§7). The pair also carries `GkSource`'s rectifier's removal, made after prompt 23 on the user's decision. Prompt: [`24-certify-the-phase-repair.md`](../../prompts/handover/24-certify-the-phase-repair.md).

After 24: prompt 14 (B2a) resumes, then E1 and E2.

**Why $T$ and $G$ are separate prompts and producer and consumer are not.** A producer that stores pieces its
consumer ignores is wrong on QCD at the commit between them. Each sector's producer, storage and consumers
therefore land in one commit.

## 5. The comments the code must carry

The user's requirement is in README §7 **D8**. Each comment is short, at the function it shapes, and names its issue.
The reviews check that each is present and correct.

| Where | It says | Issue |
|---|---|---|
| `Collocation/kummer_collocation.py`, the segment solver | With no boundary condition, collocation selects the non-oscillatory solution only on a segment spanning enough phase. At degree 24 prompt 17 found a floor only for a top interval of $2\omega L \ge 30$ (COLLOCATION-DOMAIN §2.3). Long top segments near the hand-over still failed, for a reason not established. Why the stricter test refuses rather than warns. | `[17-kc-with-no-boundary-condition-…]` |
| `Collocation/kummer_ivp.py`, the restart rules | Across a point, $\alpha = W/M^2$ is continuous and $p$ jumps by $-\Delta a_t$, because $T$ and $T'$ are continuous. Restarting with the same $(y, p)$ makes $\alpha$ jump. | `[18-k-restarted-…]` (closed) |
| `ComputeTargets/exact_phase.py`, the junction | $K$ above the junction and $K_c$ below it, because $K_c$ fails on top segments near the hand-over (prompt 17: on QCD, 18 of 50 $k$ for $T$ fail at some setting from $e^3$, and 2 still fail from $e^5$; COLLOCATION-DOMAIN §10.1). The 150-rad rule and its basis. | `[17-kc-…]` |
| the same, where $K$ crosses a point | R1 leaves a $2\theta$ ripple above a discontinuity, of $1.4$–$5.8\times10^{-4}$ in $\alpha$. It is accepted, and the consumers alias it (up to $2.4\times10^{-4}$ of the envelope). R2, re-selecting by $K_c$ above the point, was not taken: it was available in 12 of 163 cells, and wrong in one where every interval was accepted. | `[19-the-ripple-…]`, `[17-kc-…]` |
| the same, the junction depth | The phase depends on the junction depth where a declared point changes side, by up to $2.16\times10^{-4}$ rad. $n$ is fixed at 5, so the representation is unique. For $G$ the dependence is unexplained. | `[19-the-phase-differs-across-junction-depths-…]` |
| `TkWKBIntegration`/`GkWKBIntegration`, the re-match | The amplitude carries $\sqrt H$, so without a re-match it jumps by $\tfrac12\Delta H/H$ at a discontinuity. The re-match removes it to $2.4\times10^{-9}$. | `[18-the-representations-amplitude-jumps-…]` |
| `TkSourceFunctions`/`PrimitivePhase`, the segmented splines | Splines split per piece, because $\delta_j$ and $B_j$ jump at a re-match. Why this overrides `TestBreakPointKnotsBuyWhatTheSamplesResolve`. | `[19-the-ripple-…]` |
| `QuadSourceIntegral.build_partition` | Declared points are edges, because the composed phase jumps there. Levin's extra work above a discontinuity, up to 79 times, is open. | `[19-levins-work-…]` |

## 6. What the issues do

- **Close when 22 or 23 lands:**
  - `[14-the-lg-frequency-in-z-is-off-by-x-minus-2-…]` ($T$, 22);
  - `[16-the-gk-lg-frequency-…]` ($G$, 23);
  - `[18-the-representations-amplitude-jumps-…]` and `[18-the-exact-phase-is-not-non-oscillatory-…]`, the latter
    leaving the `[19-…]` issues (23).
- **Narrows to the top-segment question** once the comment is in: `[17-kc-…]`.
- **Moves to the index's Inert section** once its comment is in: `[19-the-ripple-…]`.
- **Stay open:**
  - `[19-the-phase-differs-across-junction-depths-…]`, for $G$'s sum;
  - `[19-levins-work-…]`, which becomes measurable in a real `QuadSourceIntegral` after 24;
  - `[06-source-spline-residual-vs-handover]`, which is E1's.

## 7. Old stores

Old stores are read at their own SHA. No reader learns the $\rho$-based schema, and nothing is backfilled.
