# Prompt 17 — the readings, fixed before any Part 1 or Part 2 run

**Written** 2026-12-14, after the control held ([`out/c00_control.txt`](out/c00_control.txt): 146 of 146 lines
identical to prompt 16's) and after the adapted solver was checked against the copy
([`out/c01_solver_equivalence.txt`](out/c01_solver_equivalence.txt): bit for bit at degree 24), and **before any
Part 1 or Part 2 run**. Nothing here changes after such a run; a later thought goes in the log,
[`prompts/handover/logs/17-collocation-domain-and-handover-margin.md`](../../../prompts/handover/logs/17-collocation-domain-and-handover-margin.md),
as a dated addendum. The prompt is
[`prompts/handover/17-collocation-domain-and-handover-margin.md`](../../../prompts/handover/17-collocation-domain-and-handover-margin.md).

These are **readings, not pass marks**. Each is reported as it comes out. None is a threshold on cost.

**Disclosure.** Before this file was written, a scratch probe (not a record) ran production's
`numeric_with_phase_cut` without Ray, on both models at $k = 10^5$ and $3\times10^8$/Mpc, to learn whether the
numeric $T$ stop can be computed offline (§2.3 reading 1 asks it if it can). It ran no $K_c$ solve and took no
reading defined below. It gave $x_T \approx 15.5$ at the stop.

## 1. What is solved

**The equation and the solver are prompt 16's $K_c$** ([`../exact-phase/terms.md`](../exact-phase/terms.md) §1).
Kummer's equation for $y = \ln(\alpha/\alpha_{\rm lead})$ in $t = \ln(1+z)$, with $\alpha = d\theta/dt$ and
$\alpha_{\rm lead} = (1+z)\sqrt A$, solved by Newton iteration on Chebyshev–Lobatto collocation with no boundary
condition.
- **The code.** [`scripts/kc_solver.py`](scripts/kc_solver.py)'s `Interval` is `from_16/s04_Kc.py`'s with the degree
  as a parameter. At degree 24 it equals the copy bit for bit on every interval of the control cell (`c01`).
- **Acceptance of an interval** (unchanged): Newton's update and the residual are both at most `tol` in max-norm within
  30 iterations, and the last three Chebyshev coefficients of $\alpha$ are at most `tol` times $\max|\alpha|$.
- **Degrees:** 24, and **32**. Degree 32 is the second degree because it tests whether degree 24's $\alpha$ has
  converged on the smooth part, and because the $2\omega L$ at which the $2\theta$ mode becomes resolvable, and the
  conditioning with it, moves with the degree. So the floor's dependence on the degree is seen.
- **The phase** $R(t) = \int\alpha_{\rm lead}\,{\rm expm1}(y)\,dt$, spectrally per interval, joined continuously.

### 1.1 Part 1's domain (constant-$w$ stand-ins)

- **The models, references and $x_{\rm prod}$** are prompt 16's: `ConstWModel` at $w$ = 1/3, 2/9, 1/5, 1/9, both
  sectors, the `mpmath` Bessel-modulus reference at 40 digits, $x_{\rm prod} = 6.1746663300\times10^7$ ($T$) and
  $1.3728009502\times10^9$ ($G$).
- **Each solve runs over $[x_{\rm top}, x_{\rm prod}]$**, with
  $x_{\rm top} \in \{2, 4, 6, 8, 9.4, 10, 11.6, 13, 15, 18, 20, 25\}$ plus $x_T(e^3)$ and $x_G(e^3)$ at that $w$.
- **The top interval** is $[x_{\rm top}, x_1]$ in $x$, with $x_1 = x_{\rm top} + \Lambda/2$ for the nominal
  $\Lambda = 2\omega L \in \{10, 30, 100, 300, 1000\}$. Here $\omega L$ is the phase crossed. On the stand-in
  $\int\alpha_{\rm lead}\,dt = \Delta x$ exactly, so $\Delta x = \Lambda/2$ is the leading part of it.
  - It is solved once and **never bisected**: whether it is accepted is a reading.
  - Its actual $2\int\alpha\,dt$ (Clenshaw–Curtis on the nodes) is reported, and so is prompt 16's
    $2\min(\alpha)\,L$.
- **The rest, $[x_1, x_{\rm prod}]$, is partitioned as in prompt 16:** $\lceil\log_{10}(x_{\rm prod}/x_1)\rceil$
  intervals uniform in $t$, and an interval that is not accepted is bisected, to at most 6 levels.

### 1.2 Part 2's domain (production's backgrounds)

- **The models,** both assembled without Ray or a store by `compute_background`'s undecorated function and a
  `BackgroundModel` populated through `values_from_payload`. This is `test_background_tau._offline_model`'s route,
  which is prompt 16's `s05` route.
  - `LambdaCDM(Planck2018)` on its version-2 source grid: 1778 nodes, $z$ 0.1 to $2.06\times10^{16}$.
  - `QCD_Cosmology(Planck2018, max_z = 1e20)`, as `config/model_list.py` builds it. Its grid is the version-2 source
    grid built for this cosmology at its own anchor $z_{\rm init} = 3.30\times10^{16}$, as `main.py` builds it:
    2034 nodes, $z$ 0.1 to $3.30\times10^{16}$. The prompt's "1778 nodes" is LambdaCDM's grid; the log classifies
    this.
- **The $k$:** all 50 of production's, `np.logspace(log10(1e5), log10(3e8), 50)` /Mpc. Degree 32 is run at all 50
  as well (the "stated subset" is all of them).
- **The domain** runs from $z = 0.1$ up to $z_{\rm top} \in \{z_{e3}, z_{e2}\}$.
  - It is split at every point `_cosmology_break_points` (kind `all`) returns inside it. Each side stops
    $10^{-12}$ short in $u = \ln(1+z)$: this is production's `BREAK_POINT_STANDOFF`, which keeps the evaluation
    of $Q$ on its own branch. The $2\times10^{-12}$ gap is bridged in $R$ by the trapezoid of the two sides'
    integrands.
  - Each segment is partitioned into $\lceil\log_{10}(x_{\rm hi}/x_{\rm lo})\rceil$ intervals (at least one),
    uniform in $t$. Here $x$ is the sector's, $k\,c_s\tau$ or $k\tau$, from the model's own tables.
  - An interval that is not accepted is bisected in $t$, to at most 6 levels, so **the partition is adaptive by
    the trailing Chebyshev coefficients in $t$**. Where depth 6 is not accepted, the interval has failed, and its
    $x$ is recorded.
- **The hand-over facts.**
  - $z_{en}$ comes from production's `_solve_horizon_exit`, and $x$ at it from the model's tables.
  - **$T$'s stop** comes from `numeric_with_phase_cut`'s undecorated function. It uses `TkNumericIntegration`'s
    `RHS`, its tolerances and break-point kind, and `main.py`'s sample set: the source grid cut at $z_{\rm suph,e5}$
    and $0.85\,z_{e6}$, started from its top node.
  - **$G$'s stop** depends on the source redshift and has no single value per $k$. It is **estimated one cycle
    below $z_{e3}$**, where $x_G = x_G(e^3) + 2\pi$. Every $G$ anchor lies between that point and $z_{e3}$.

## 2. The tolerances and the phase target, and why

**`tol` = 1e-10 and 1e-11**, a decade apart, for every reading; prompt 16's pair, so the control and this prompt
are at the same settings. The band at a tolerance is $B = 10\,$`tol`, pointwise, for relative errors in $\alpha$
and in `dlnM_dz`.
- **Against §1 item 7 and the seam's scales.**
  - `phase_residual.py`'s 5.6e-18 rad (LambdaCDM) and 3.8e-16 rad (QCD) are $\rho$'s quadrature error against its
    own Liouville–Green integrand, not an error against the exact phase. They set no floor a solver could be held
    to.
  - `prompts/GkTk-remedial/README.md` §6 targets $\rho$ at $\le 10^{-6}$ rad against a converged reference, and its
    phase floors run from $2\times10^{-9}$ rad (the exact-radiation control) to $4\times10^{-5}$ rad.
  - A relative error in $\alpha$ or `dlnM_dz`, or a phase error in radians, enters an oscillatory integrand at
    about its own size. `tol` = 1e-10 is four decades below the smallest `TLG` scale of
    [`SEAM-RESIDUE.md`](../SEAM-RESIDUE.md) §4.3 ($10^{-6}$ in $N$), and 1e-11 five.
- **The phase target is $10^{-9}$ rad.**
  - It is three decades below the README's $10^{-6}$ rad target for $\rho$, and at or below every phase floor in
    its table.
  - It is conservative for a reason. An error $\delta y$ at the tolerance, if it were systematic, would cost
    $\int\alpha_{\rm lead}\,\delta y\,dt \sim x\,\delta y$ radians: up to 100 rad at $x = 10^{12}$. A target this low
    asks whether the error actually made is far below that bound.

## 3. Reading points and error measures

### 3.1 Part 1

- **Points:** $x_{\rm top}$, $1.5\,x_{\rm top}$, $2\,x_{\rm top}$, $10\,x_{\rm top}$ and, for the phase and $\alpha$,
  $x_{\rm prod}$.
- **$e_\alpha = \alpha/\alpha_{\rm ref} - 1$.** This is prompt 16's $e_\omega$, since $\omega = \alpha/(1+z)$.
- **The `dlnM_dz` error,** as prompt 16 defines it: relative for $T$; for $G$, scaled by $\epsilon/(2(1+z))$.
- **The phase error in production's form:** $E(x) = [R(x) - R(x_{\rm top})] - [\rho_{\rm ref}(x_{\rm top}) - \rho_{\rm ref}(x)]$,
  with $\rho_{\rm ref} = \vartheta - x$ the reference's. This is prompt 16's $E$, re-anchored at $x_{\rm top}$:
  the solve's $R$ anchored at $x_{\rm top}$ against the reference's $\int(\alpha_{\rm ref} - \alpha_{\rm lead})\,dt$
  from the same anchor, in radians.
- **Within tolerance at a point:** $|e_\alpha| \le B$ and $|$`dlnM_dz` error$| \le B$.
- **The top interval:** accepted or not, Newton steps, condition number of the collocation Jacobian (row-scaled by
  $1/\alpha_{\rm lead}^2$, as solved), trailing coefficient, the actual $2\int\alpha\,dt$, and $2\min(\alpha)L$.
- **The normal-form coefficient on the top interval:** the minimum over its nodes of the code's $Q_z = A + C$, and of
  $Q_x \propto Q_z - \tfrac12\{x,z\}$. A turning point lies in the interval if either changes sign there.
- **The floor $x_f$,** per sector × $w$ × nominal $2\omega L$ × degree × tolerance, from the $x_{\rm top}$ list in
  descending order (25 first):
  - **the floor** is the smallest $x_{\rm top}$ such that it and every larger listed $x_{\rm top}$ are within
    tolerance at $x_{\rm top}$;
  - if 25 itself is not, the floor is "none in the list";
  - the smallest listed $x_{\rm top}$ that is within tolerance at all is reported beside it, where it differs.

### 3.2 Part 2

- **Points:** $T$'s stop (or $G$'s estimated stop), each break point inside the domain, $z_{\rm eq}$
  (`z_matter_radiation_equality`) and $z = 0.1$.
  - At a break point the two sides are read separately for the jumps. Every other reading is taken on its lower-$z$
    side.
- **For LambdaCDM's independent check,** also $x = 10^3, 10^4, \ldots$ in decades up to $x$ at $z = 0.1$.
- **Self-convergence.** Three pairs:
  - (degree 24, 1e-10) against (24, 1e-11);
  - (32, 1e-11) against (24, 1e-11);
  - (32, 1e-10) against (32, 1e-11).

  For each: $\alpha$ relative, `dlnM_dz` (relative for $T$, scaled by $\epsilon/(2(1+z))$ for $G$), and $R$ anchored
  at the stop, $R(z_{\rm stop}) - R(z)$, in radians.
- **The independent check (LambdaCDM).** $L_x$'s $\omega$ (prompt 16's `Lx_omega`) against $K_c$'s at
  $x \ge 10^3$, relative. $L_x$'s residual phase is integrated by Gauss–Legendre (order 12, 16 and 32 panels per
  unit $t$, as `s05`), anchored at $x = 10^4$, against $K_c$'s $R$ from the same anchor.
  - Its own error there is $O(x^{-4})$. In radiation that is $1.5/x^4 \le 1.5\times10^{-12}$ in $\omega$ at
    $x \ge 10^3$, and $1.5/(3x_a^3) = 5\times10^{-13}$ rad in phase from $x_a = 10^4$.
  - On QCD, no check whose own error is stated is available, and none is used. $L_x$ there needs the stacked splines
    $w''$ and $\epsilon'$, which are not established (prompt 16 §5).
- **The repair's size,** against production's functions, read-only:
  - $R.\text{delta} - \rho.\text{delta}$ from the stop, with $R.\text{delta}(z_s, z) = R(t_s) - R(t)$ and $\rho$
    from `cached_phase_residual` at `RHO_GAUSS_ORDER`;
  - $M_{K_c}/M_{\rm prod} - 1$, both matched at the stop by production's own matching formula
    (`TkWKBIntegration.store`, `GkWKBIntegration.store`), each with its own $\omega$ and $d\ln\omega/dz$.
    - $T$'s $(T, T')$ at the stop are the numeric stop's.
    - $G$'s are $(1, 0)$ at its estimated stop, a maximum.
    - Beside it: the matched phase offset's change, $\Delta(\delta\Theta)$, and the unmatched shape,
      $\sqrt{\omega_{\rm prod}/\omega_{K_c}} - 1$.
  - the difference in `dlnM_dz`: for $T$, relative to production's `TkSourceFunctions.dlnM_dz`; for $G$, scaled by
    $\epsilon/(2(1+z))$ against $-\epsilon/(2(1+z)) - \tfrac12$`Gk_d_ln_omegaEff_dz`.
- **The jumps at a break point:** $\alpha_{\rm hi}/\alpha_{\rm lo} - 1$ and $\alpha'_{\rm hi}/\alpha'_{\rm lo} - 1$
  ($\alpha' = d\alpha/dt$), each side's interval read at its own end, $10^{-12}$ from the point.
  - For the largest $|\alpha$ jump$|$: production's `*_omegaEff_sq_leading` and `_correction`, read at
    $u_b \pm h$ for $h = 10^{-2} \ldots 10^{-10}$. One-sided differences give the jump in the value, the first and
    the second derivative as $h \to 0$, and the order of continuity.
- **The phase budget.** Per interval, $\int\alpha_{\rm lead}|\delta y|\,dt$ (Clenshaw–Curtis), with $\delta y$ the
  accepted Newton update.
  - Its sum over the intervals from the stop's interval down to $z = 0.1$ is set beside the observed $|R|$
    self-convergence at $z = 0.1$.
- **The cost:**
  - intervals, attempts, Newton steps per interval, and $Q$ evaluations;
  - wall time, best of three;
  - against production's `cached_phase_residual` for the same (model, $k$, sector), timed the same way (best of
    three, its cache cleared before each).

## 4. The readings

1. **"$K_c$ is within tolerance at production's $T$ hand-over."** Part 1, sector $T$, every $w$, every listed
   $x_{\rm top}$ with $x_T(e^3) \le x_{\rm top} \le x_T(e^3) + 2\pi$, degree 24, both tolerances. It holds **at a
   nominal $2\omega L$** when, in every such cell:
   - $|e_\alpha| \le B$ and $|$`dlnM_dz` error$| \le B$ at $x_{\rm top}$, $1.5\,x_{\rm top}$ and $2\,x_{\rm top}$;
   - $|E| \le 10^{-9}$ rad at $1.5\,x_{\rm top}$, $2\,x_{\rm top}$, $10\,x_{\rm top}$ and $x_{\rm prod}$.

   It is reported per nominal $2\omega L$, with the worst ratio of error to band. Degree 32 is reported beside it, as
   a statement. The same is reported for $G$ at $x_G(e^3) \le x_{\rm top} \le x_G(e^3) + 2\pi$, as a statement.
2. **"$T$'s floor is set by the domain, not by the method."** Part 1, sector $T$, degree 24, both tolerances. It
   holds when there is a nominal $\Lambda^*$ in the list such that, for every listed $2\omega L \ge \Lambda^*$ and
   every $w$, the floor $x_f \le 8$.
   - That is: every listed $x_{\rm top}$ from 25 down to 8 is within tolerance at $x_{\rm top}$. 8 is the list's first
     point below prompt 16's 9.415.
   - It is reported with the smallest such $\Lambda^*$, and with $x_f$ for every $w$ and $2\omega L$. The turning
     point's position (§3.1) is reported beside it.
3. **"The phase does not accumulate."** Part 2, both models, every $k$, both sectors, both $z_{\rm top}$. It holds
   when $|R(z_{\rm stop}) - R(0.1)|$ differs by at most $10^{-9}$ rad between the two tolerances (degree 24) and
   between the two degrees (`tol` = 1e-11). It is reported per (model, $z_{\rm top}$, sector), with the count of
   $k$ at which it holds and the worst difference.
4. **"The break points need no re-matching."** Part 2, QCD, every $k$, both sectors, both $z_{\rm top}$, both
   tolerances, degree 24, every break point inside the domain. It holds when every $|\alpha$ jump$| \le B$.
   $\alpha'$'s jumps are reported beside it, and are not part of the reading.
5. **"The repair is material."** Part 2, $z_{\rm top} = z_{e3}$, degree 24, per (model, $k$, sector). The size is
   the largest of:
   - $|R.\text{delta} - \rho.\text{delta}|$ (rad);
   - $|M_{K_c}/M_{\rm prod} - 1|$ (matched);
   - the `dlnM_dz` difference;

   over the Part 2 points. It is compared with the scales of [`SEAM-RESIDUE.md`](../SEAM-RESIDUE.md): $D$ reaches
   $3.6\times10^{-3}$ in $N$ (§1), and `TLG` runs $10^{-6}$ to $1.4\times10^{-4}$ in $N$ (§4.3).
   - **Material** where the size is $\ge 10^{-6}$, the smallest `TLG` scale.
   - **Negligible** where it is $\le 10^{-8}$, two decades below that.
   - **Below `TLG`'s scale** in between.

   It is reported per model and sector, with the counts, and both tolerances side by side.

## 5. Cost

No threshold. $K_c$'s wall time and $Q$ evaluations are reported as ratios to production's `cached_phase_residual`
for the same (model, $k$, sector).
