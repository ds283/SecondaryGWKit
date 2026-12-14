# Prompt 18 — the hybrid phase: collocation from a deep start, carried up to the hand-over by Kummer's equation

**Campaign:** [`README.md`](README.md) · **Board item:** **18**, outside workstreams A–E. It comes
before the production repair of `[14-…]` and `[16-…]` by $K_c$, and before any decision to move
the hand-over window ·
**Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-14, on the user's decision of the same day to measure option (d) of the
discussion after prompt 17's addendum 1, before any choice between it and moving the hand-over.

**Where it runs:** on the laptop, in a worktree of its own at the dispatch SHA. Orchestrated on the
laptop ([`orchestrator/prompt-18.md`](orchestrator/prompt-18.md)).
**Uses:** no Ray, no lock, no datastore, and **no change to any production or test file**. It uses:
- measurement scripts, with `numpy`, `scipy` and `mpmath`;
- prompt 16's $K$ and $K_c$ arms and prompt 17's solver and Part 2 harness, copied;
- production's functions and background models, imported read-only.

**Commits:** one commit, made by the orchestrator after review. It holds the records, the log, the
board and `docs/OPEN_ISSUES.md`.
**Closes nothing.** It narrows
`[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]`, and opens what
it finds.
**Recommended model:** **Opus**. Its readings are fixed before the runs that produce them.

---

## 0. Why this exists

**Where things stand.** The user chose $K_c$ to repair production's Liouville–Green phase: the
exact non-oscillatory phase of Kummer's equation, by Chebyshev collocation with **no boundary
condition**, for $y = \ln(\alpha/\alpha_{\rm lead})$ in $t = \ln(1+z)$, $\alpha = d\theta/dt$
([`EXACT-PHASE-PROTOTYPE.md`](../../docs/handover/EXACT-PHASE-PROTOTYPE.md)). Prompt 17
([`COLLOCATION-DOMAIN.md`](../../docs/handover/COLLOCATION-DOMAIN.md)) measured where it can start.
- **Collocation without a boundary condition needs phase.** An interval must span
  $2\omega L \gtrsim 30$ rad to be well conditioned. Halving a short interval makes it worse.
- **On LambdaCDM** it solves everything from $e^3$ to $z = 0.1$, at rounding.
- **On QCD** the domain is cut at the cosmology's break points. When one falls just below the start,
  the top segment is short and the solve fails, or is accepted ill-conditioned and wrong by up to
  $3.5\times10^{-4}$ rad (§10 of that document).
- **Starting deeper helps, but production's hand-over then has to move.** From $e^5$, with a per-$k$
  rule that sets aside any $k$ whose top segment spans under 100–150 rad, every other cell solved at
  every setting to $1.7\times10^{-11}$ rad.

**Why not simply move the hand-over.** Between horizon entry and the hand-over, production
consumes the numerical $T$ and $G$ through splines over the source grid. The phase per grid
interval grows with $x$. In $T$ it is about 0.3 rad at $e^3$, 2 rad at $e^5$ and 5 rad at $e^6$;
$G$'s is about 1.7 times that.
- Item D1 measures $G$'s consumer spline today, at up to 1.24 rad per interval, at ×631–×37,700 the
  solver's error.
- `[06-source-spline-residual-vs-handover]` is already B2's largest residue term.
- $G$'s numeric source limit, $\sqrt{z_{e3}z_{e4}}$, would have to move as well.

**Option (d): decouple the start of the collocation from the hand-over.**
1. Solve $K_c$ from a **junction** $z_j$ deep inside the horizon, nominally $z_{e5}$, down to
   $z = 0.1$. Apply prompt 17's per-$k$ rule at the junction: if a break point lies close below
   $z_{e5}$, the junction moves below it.
2. Carry $\alpha$ **up** from the junction to above the hand-over, to $z_{e2}$, by integrating
   Kummer's equation as an initial-value problem. That is prompt 16's arm $K$, started from $K_c$'s
   $(y, p)$ at the junction.
3. The hand-over stays where it is, and so do the numerical region, its splines and $G$'s source
   limit.

**Why it might work.**
- Prompt 16 found that $K$ does not select the non-oscillatory solution. It keeps its start error
  as a $2\theta$ admixture of the same size, and is otherwise within tolerance. Started from
  $K_c$'s value, that start error should be $K_c$'s own error at the junction.
- Across a break point, $Q$ jumps but $u$ and $u'$ are continuous, so $\alpha$ and $\alpha'$ are
  too. An initial-value integration carries them through. Any exact solution of Kummer's equation
  gives an exact representation $T = B\,\alpha^{-1/2}\sin(\theta + \delta)$. An admixture created
  at a jump is then not an error, but a ripple the representation must carry.

**Why it might not.**
- Prompt 16 saw $K$'s step count explode in some cells at `tol` = 1e-11: 0.52–1.66 M steps, and
  628,035 on production's LambdaCDM. Its mechanism is proposed in its log (observation 2) and not
  established.
- $K$ above a break point carries a ripple the size of $\alpha$'s jump there (up to $2\times10^{-3}$
  on QCD). Whether the matched representation still reproduces the numerical $T$ is not known.
- Between the junction and $z_{e2}$, $K$ crosses 2–3 e-folds. How its cost compares with $K_c$'s,
  and with production's residual table, is not known.

**What this prompt measures.**
1. Whether the hybrid is within tolerance at production's $T$ and $G$ hand-over points, against
   `mpmath` on the constant-$w$ stand-ins.
2. Whether it solves every $k$ on production's LambdaCDM and QCD.
3. Whether it reproduces production's own numerical $T$ between the stop and $z_{e6}$. That is
   **the first independent check on QCD.**
4. Its self-convergence in phase to $z = 0.1$, its admixture, its cost, and the repair's size.

**Recommend nothing.** Whether the hybrid, a deeper hand-over or neither becomes the production
design is the user's decision, on these readings.

---

## 1. Read first

Every path is read at the dispatch SHA.

1. [`docs/handover/COLLOCATION-DOMAIN.md`](../../docs/handover/COLLOCATION-DOMAIN.md), all of it,
   §10 especially. From [`docs/handover/collocation-domain/`](../../docs/handover/collocation-domain/):
   - `terms.md` and `issues.md`;
   - `scripts/cd_common.py`, `scripts/kc_solver.py`, `scripts/p2_backgrounds.py` and
     `scripts/a1_start_depth.py`;
   - `out/a1_tables.md`.
2. [`docs/handover/EXACT-PHASE-PROTOTYPE.md`](../../docs/handover/EXACT-PHASE-PROTOTYPE.md) §2–§4
   and §6. From [`docs/handover/exact-phase/`](../../docs/handover/exact-phase/):
   - `scripts/ep_common.py`, `scripts/s01_references.py`, `scripts/s03_K.py` (the arm $K$) and
     `scripts/s04_Kc.py`;
   - `out/s03_K.txt`;
   - prompt 16's log, observation 2 (the step-count mechanism):
     [`logs/16-exact-phase-prototype.md`](logs/16-exact-phase-prototype.md).
3. The board's §3: `[14-…]`, `[16-…]` and `[17-kc-…]`, with their narrowings. Item D1, and
   `[06-source-spline-residual-vs-handover]` in `docs/OPEN_ISSUES.md`.
4. How production forms what the hybrid would replace:
   - `ComputeTargets/phase_residual.py` (`cached_phase_residual`);
   - `ComputeTargets/TkSourceFunctions.py` (`M`, `dlnM_dz`, `omega`);
   - `ComputeTargets/GkSourcePolicyData.py`'s amplitude and `_build_phase`.
5. The numerical side, which this prompt reads and does not change:
   - `ComputeTargets/TkNumericIntegration.py` (the stop window, $[z_{e3}, z_{e6}]$);
   - `Quadrature/integrators/numeric_with_phase_cut.py`;
   - `main.py`'s sampling of numeric $T$: `source_zs`, truncated at `0.85 * z_exit_subh_e6`;
   - prompt 17's log, deviation 11: how `numeric_with_phase_cut` was run without Ray.

**The Gate.**
- `HEAD` of the worktree is the dispatch SHA, and `git status --short` is empty.
- The code is unchanged since `levin-phase-floor` 09's: this is empty.
  ```bash
  git diff --stat 5573c5e8 <dispatch SHA> -- AdaptiveLevin ComputeTargets CosmologyModels LiouvilleGreen Quadrature config main.py
  ```
- `./venv/bin/python -m runregistrykit list` shows nothing running or stale.
- `docs/handover/hybrid-phase/` does not exist.

---

## 2. What to measure

### 2.1 The copies, and two controls

**Copy before anything else.**
- Prompt 16's `ep_common.py`, `s01_references.py`, `s03_K.py` and `s04_Kc.py` go into
  `docs/handover/hybrid-phase/scripts/from_16/`.
- Prompt 17's `cd_common.py`, `kc_solver.py`, `p2_backgrounds.py` and `a1_start_depth.py` go into
  `docs/handover/hybrid-phase/scripts/from_17/`.
- Every copy is byte-identical. Record its SHA-256 in the log.
- A copy is never edited. Where a copy's own path arithmetic needs another layout, use a wrapper,
  as prompt 17's control did, and say so in the log.

**New scripts** go beside them in `scripts/`. Each imports from the copies or adapts them. Every
change to a method is stated in the log and classified.

**The controls, before anything else.** Each must reproduce its committed lines exactly:
- **C1, $K$:** prompt 16's `s03_K.py --sector T --w 2/9 --xs 1e3`, both starts and both
  tolerances. It must reproduce that cell's lines in `docs/handover/exact-phase/out/s03_K.txt`.
- **C2, $K_c$ from a deep start:** prompt 17's addendum cell `QCD k=1.1255e+08 T start=e5`,
  all four settings, through the copy of `a1_start_depth.run_cell` and `cell_line`. It must
  reproduce that cell's lines in `docs/handover/collocation-domain/out/a1_start_depth.txt`.

### 2.2 The hybrid

**The junction.** For each (model, $k$, sector) and nominal depth $n$:
- the nominal junction is $z_{en}$, where $k/(aH) = e^n$;
- **the per-$k$ rule:** if the first break point below $z_{en}$ is less than $\Lambda_j$ rad below
  it, measured as $2(x_{\rm bp} - x(z_{en}))$, the junction moves to that break point's lower side,
  $u_b - $ `BREAK_POINT_STANDOFF` in $t$;
- $\Lambda_j = 150$ rad, the more conservative of addendum 1's two thresholds. Report also which
  $k$ a 100-rad threshold would have moved.

**Below the junction.** Solve $K_c$ from $z_j$ to $z = 0.1$ exactly as prompt 17's Part 2 did:
- the partition: split at the break points, one interval per decade of $x$, halved to 6 levels;
- degrees 24 and 32, tolerances 1e-10 and 1e-11, and the acceptance test unchanged.
- **Record the stricter test** (the user's option (c)) beside each solve, without letting it
  change the solve. That is: whether every accepted interval has condition number $\le 10^4$, and
  whether any interval with $2\omega L < 30$ was attempted by halving.

**Above the junction.** Integrate prompt 16's $K$ system upward in $t$, from $t_j$ to
$t(z_{e2})$.
- The system is $(y, p, R)$ with $p = d\ln\alpha/dt$, by `Radau` with the analytic Jacobian, as in
  `s03_K.py`.
- **The start data** is $K_c$'s $y$ and its spectral $p$ at $t_j$, from the accepted interval
  whose upper end in $t$ is $t_j$.
- **At each break point crossed,** stop the stepper at $u_b - $ standoff. Restart it at
  $u_b + $ standoff with the same state. $y$, $p$ and $R$ are continuous; say so if anything is
  not.
- **Tolerances:** `rtol` = `atol` = 1e-10 and 1e-11 on $(y, p, R)$, as in prompt 16.
- **One variant may be stated in `terms.md` in advance**, with its reason, and run beside the
  others: for example, the tolerance on $p$ scaled by $1/(2\alpha)$, which prompt 16's
  observation 2 proposes as the step-count mechanism.

**The joined solution.** $\alpha$, $d\ln\alpha/dt$ and $R$ are continuous at the junction: $R$ is
$K$'s above it and $K_c$'s below it, joined there.

**Settings.** A hybrid setting is ($K_c$ degree, $K_c$ tolerance, $K$ tolerance): $2\times2\times2$
= 8 settings, and the variant if stated.

### 2.3 Part 1: the constant-$w$ stand-ins

Use prompt 16's four stand-ins ($w$ = 1/3, 2/9, 1/5, 1/9) and its `mpmath` Bessel-modulus
references, for $T$ and for $G$.
- **The junction** is $x_j \in \{x(e^4), x(e^5), x(e^6), 10^3\}$ for that sector and $w$, with
  $x(e^n)$ from $\tau = 2/((1+3w)aH)$ as prompt 17 §2.2 gives it. There is no break point.
- **$K_c$** runs from $x_j$ to $x_{\rm prod}$ with prompt 16's partition. **$K$** runs up from
  $x_j$ to $x = 2$.

**The readings, per cell** (sector × $w$ × $x_j$ × setting):
1. the relative error of $\alpha$ and the `dlnM_dz` error against the reference, at $x(e^2)$,
   $x(e^3)$, $x(e^3) + 2\pi$, $x_j$ and $x = 2$;
2. **the phase error:** $R$ against the reference's $\int(\alpha_{\rm ref} - \alpha_{\rm lead})\,dt$,
   anchored at $x(e^3)$, read at $x_j$ and $x_{\rm prod}$. Also anchored at $x_j$, read at $x(e^3)$;
3. **the junction error** $\delta_j$, $K_c$'s error in $\alpha$ at $x_j$. Beside it, **the admixture
   above it**: the $\cos 2\theta$, $\sin 2\theta$ amplitude of $K$'s $\alpha$ error, fitted as
   `s03_K.admixture` fits it;
4. $K$'s steps, cycles crossed, steps per cycle, and whether any step count exceeds 100 times the
   same cell's at 1e-10;
5. the wall time and $Q$ evaluations of the hybrid, against $K_c$ alone from $x(e^3)$ (prompt 17's
   Part 1 domain) and against the residual table as prompt 16 timed it.

### 2.4 Part 2: production's two backgrounds, at production's $k$

**The models.** As prompt 17's Part 2 built them, through the copy of `p2_backgrounds.model_bundle`:
- LambdaCDM on 1778 nodes;
- QCD on `main.py`'s 2034.

**The $k$.** All 50 of production's $k$, both sectors, nominal junctions $n$ = 4, 5 and 6. If the
time budget does not allow it, propose a subset (§5). It must include every $k$ that the per-$k$
rule moves at $n = 5$, and the $k$ of prompt 17's worst cells.

**The hand-over points.** $T$'s stop is production's own, from `numeric_with_phase_cut` run without
Ray as prompt 17 ran it. $G$'s is estimated as prompt 17 estimated it: $x_G = x_G(e^3) + 2\pi$.

**The readings, per (model, $k$, sector, $n$):**
1. **The junction.**
   - $z_j$, $x_j$, and whether the rule moved it, and from where.
   - $K_c$ below it: intervals, any not accepted (there should be none: report any), the largest
     accepted condition number, and the stricter test's outcome.
2. **$K$ above it.**
   - Its status, steps, steps per cycle, cycles crossed and wall time.
   - The break points it crossed.
   - Whether the step count exceeds 100 times the same cell's at 1e-10.
3. **Self-convergence over the eight settings**, the largest pairwise difference:
   - $\alpha$ (relative) and `dlnM_dz` at the stop;
   - $R$ anchored at the stop, read at each break point, at $z_{\rm eq}$ and at $z = 0.1$.
   - **Across junction depths:** the same quantities between $n$ = 4, 5 and 6 at one setting
     (24, 1e-11, 1e-11).
4. **Independent checks.**
   - **LambdaCDM:** against prompt 17's $K_c$ started at $z_{e3}$, which solved every LambdaCDM
     cell at rounding, re-solved here with the copied solver. Compare $\alpha$ and `dlnM_dz` at the
     stop, and $R$ from the stop to $z = 0.1$. Also against $L_x$ at $x \ge 10^3$, as prompt 17
     §2.3 reading 3 did.
   - **QCD, $K_c$:** against prompt 17's $K_c$ from $z_{e3}$, on the cells where it solved at every
     setting with every accepted condition number $\le 10^4$. Say how many cells that is.
   - **QCD and LambdaCDM, $T$: production's numerical $T$.**
     - Run `numeric_with_phase_cut` without Ray, as `TkNumericIntegration` sets it up in `"stop"`
       mode, sampling on the source grid from the stop down to $z_{e6}$.
     - Form the hybrid's representation, $T_h = B\,M\sin(\theta + \delta)$, matched to the numerical
       $T$ and $T'$ at the stop with production's own formula.
     - Read $(T_h - T_{\rm num})$ against the numerical envelope, at every sample. Read the same for
       production's present representation (today's $\rho$ and $M$), matched the same way.
     - **State the numerical solution's own error,** from a re-run at tighter tolerances, before
       reading any difference. If it cannot be run without Ray or a store, stop and ask.
   - **$G$:** say whether a numerical $G$ can be run without Ray for one source per $k$, and use it
     only if its own error is stated.
5. **The admixture above the junction.**
   - Fit the $2\theta$ component of $K$'s $\alpha$, between the junction and the first break point
     crossed (or $z_{e2}$), against the junction error.
   - Read it again above each break point crossed, against prompt 17's $K_c$ jump in $\alpha$ at
     that point (`COLLOCATION-DOMAIN.md` §6).
6. **The repair's size**, against production's present functions, as prompt 17 §2.3 reading 4:
   - $R.\text{delta} - \rho.\text{delta}$ from the stop, at each break point, at $z_{\rm eq}$ and
     at $z = 0.1$;
   - the matched $M_h/M_{\rm prod} - 1$;
   - the difference in `dlnM_dz`.
7. **The cost:**
   - the hybrid's wall time and $Q$ evaluations, $K_c$ and $K$ apart;
   - against prompt 17's $K_c$ from $z_{e3}$ and production's `cached_phase_residual`, all timed
     the same way, as ratios.

### 2.5 The readings fixed before the runs

Write `docs/handover/hybrid-phase/terms.md` **after the controls (§2.1) hold and before any Part 1
or Part 2 run.** It must say, in advance:
- **The tolerances and the phase target in radians.**
  - Take them from prompt 17's `terms.md` §1 unless there is a stated reason not to.
  - State the band $B$ for $\alpha$ and `dlnM_dz`.
  - State the bar for the numerical-$T$ check, in units of the numerical solution's own error.
- **The rule's threshold** $\Lambda_j$, and any $K$ variant, with its reason.
- **What reading would count as each of the following:**
  - **"The hybrid is within tolerance at production's hand-over"** (Part 1): reading 1 within $B$
    between $x(e^3)$ and $x(e^3) + 2\pi$, at $x_j = x(e^5)$, every $w$ and sector;
  - **"$K$ carries no more than the junction's error"**: the admixture $\le \max(\delta_j, B)$;
  - **"The hybrid solves every $k$"**: no $K_c$ interval below a junction not accepted, and no $K$
    failure, on both backgrounds at $n = 5$;
  - **"The phase does not accumulate"**: self-convergence of $R$ at $z = 0.1$ within the phase
    target at every $k$, both backgrounds, $n = 5$;
  - **"The hybrid agrees with the clean $K_c$"**: LambdaCDM's and QCD's independent checks within
    the phase target;
  - **"The hybrid reproduces production's numerical $T$"**: $|T_h - T_{\rm num}|$ within the stated
    bar from the stop to $z_{e6}$, on both backgrounds;
  - **"$K$'s cost stays bounded"**: no step-count explosion, by reading 2's test;
  - **"The repair is material"**: against the scales of
    [`SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §1 and §4.3, as prompt 17 put it.

These are readings, not pass marks. No threshold is set on cost; cost is reported as ratios.
Nothing in `terms.md` is changed after a run. A later thought goes in the log as a dated addendum.

---

## 3. What to report

In `docs/handover/HYBRID-PHASE.md`, written for a reader who has not seen this prompt:

1. **What the hybrid is,** in plain terms: where $K_c$ runs, where $K$ runs, how they join, and the
   per-$k$ rule.
2. **The copies and the controls.**
3. **Part 1:** the error at production's $T$ and $G$ hand-over points, against $x_j$, sector and
   $w$; the admixture against $\delta_j$; $K$'s cost.
4. **Part 2's junctions:** which $k$ the rule moved, at each $n$, and to where.
5. **Part 2's accuracy:**
   - self-convergence, and across junction depths;
   - the clean-$K_c$ checks;
   - the numerical-$T$ check, beside production's present representation.
6. **The admixture above the junction and above each break point $K$ crossed.**
7. **The repair's size,** per $k$, model and sector, beside prompt 17's where both exist.
8. **Cost**, as ratios.
9. **Each of `terms.md`'s readings, stated as it came out,** with no recommendation.

---

## 4. Acceptance

1. The Gate holds.
2. **The copies are byte-identical** to prompts 16's and 17's, and both controls reproduce their
   lines exactly.
3. **`terms.md` predates every Part 1 and Part 2 output.** Its mtime and SHA-256 are in the log.
4. **Every reading is at every setting,** reported side by side.
5. **QCD was run, and the numerical-$T$ check was run on it**, or the prompt stopped and asked.
6. **Nothing outside the records changed.** `git diff --stat <dispatch SHA>` lists only
   `docs/handover/hybrid-phase/`, `docs/handover/HYBRID-PHASE.md` and the log. The new scripts are
   `black`-clean; the copies are left as they were.

---

## 5. Stop conditions, the log, the records

**Stop and ask if:**
- the Gate fails;
- either control does not reproduce its lines;
- the numerical $T$ cannot be run without Ray or a store;
- anything needs Ray, a store, the lock, or a change to a production or test file;
- the runs together look like taking more than about three hours of wall time. Then propose a subset
  first. $K$'s step count at 1e-11 is the likeliest cause, so time a pilot on the cells prompt 16
  found expensive before estimating.

**The log:** `prompts/handover/logs/18-hybrid-phase-from-a-deep-start.md`, in the form of this
campaign's earlier logs. Every deviation is classified `STRUCTURALLY REQUIRED`,
`IMPLEMENTATION CHOICE` or `UNINTENDED DRIFT`.

**The records:**
- `docs/handover/hybrid-phase/`, holding:
  - `scripts/`, with `from_16/` and `from_17/` inside it;
  - `out/`, each output naming its script's SHA-256;
  - `terms.md` and `issues.md`;
- `docs/handover/HYBRID-PHASE.md`.

**`issues.md`** holds what this prompt finds and does not act on. In particular it proposes a
narrowing of `[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]`, and
of `[14-…]` and `[16-…]` if the numerical-$T$ check bears on their size. The orchestrator opens and
narrows on the board.

**The commit** is the orchestrator's, after review. It holds:
- the records and the log;
- the board's row and item for 18;
- the narrowings, and anything `issues.md` opens;
- `docs/OPEN_ISSUES.md` to match, counted.
