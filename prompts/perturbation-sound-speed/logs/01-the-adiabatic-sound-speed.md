# Log 01 — the adiabatic sound speed

**Prompt:** [`01-the-adiabatic-sound-speed.md`](../01-the-adiabatic-sound-speed.md)
**Commit:** *"Give the transfer function the plasma's dp/drho"*
**Model:** Claude Opus 5.6
**Date:** 2026-12-26
**Result:** complete. `wPerturbations` on `QCD_Cosmology` is $\rho_r/(\rho_r+\rho_m)$ times $1/(3 + d\ln g_s/d\ln T)$ at every temperature. Nothing that
does not depend on $c_s^2$ moved. No consumer needed a change.

## Answers

"Before" is `b0baf4f24`, exported unmodified to a scratch folder; "after" is this commit's tree. Q1, Q2, Q3 and Q5 are
[`measure_switch.py`](../measure_switch.py), run in both (six seconds each). Q4 is `docs/one-loop-planning/accuracy_t_start.py`, run in both.

| # | Answer |
|---|---|
| Q1 | **Nothing moved that should not have: 0 of 42 arrays differ in any bit.** |
| Q2 | **0.0501 above 2 MeV**, at 0.143 GeV (0.2701 → 0.2200). **0.0635 below it**, at 0.132 MeV (0.3336 → 0.2701). Step at 0.12 GeV: **−2.2e-4 before, −1.25e-3 after** |
| Q3 | **Yes.** `cs_tau` 6.2e-15 before, **4.9e-15** after; `friction_F` 8.9e-16 before, **1.3e-15** after |
| Q4 | **Much less than before.** From 5 e-folds outside, median / largest over 50 $k$: 1.3e-3 / 3.5e-3 before, **5.4e-6 / 3.0e-5** after |
| Q5 | **By 2.0 % to 7.4 % in amplitude and 0.008 to 0.38 rad in phase**, as AUDIT.md §9.3 predicted |

**Q1.** The arrays, 1778 to 40029 values each: `LambdaCDM`'s whole background payload, its functions on 20001 redshifts and its source grid; on
`QCD_Cosmology` $H$, $\rho$, $T(z)$, `wBackground`, $\tau$ (both limbs), the three derivatives of $\ln H$ ($\epsilon$ and its derivatives), the declared break points and
production's source grid (2034 nodes, digest `21ffc126`); and `G`, `Gs` and `w` at 40029 temperatures, including those within 1e-15 of each join. The seven
arrays allowed to move are the QCD $c_s^2$, its two derivatives, `cs_tau` (two limbs) and `friction_F` in the payload, and `wPerturbations(z)`.

**Q2.** The change below 2 MeV is $e^\pm$ annihilation, which `w`'s clamp hid. It is the largest change anywhere, and follows from D2 (no clamp). The least $c_s^2$ above
2 MeV falls from 0.2503 at 0.195 GeV to 0.2171 at 0.151 GeV.

**Q3.** Over all of production's QCD grid. On the version-0 grid that `residual_convergence.py` uses, see "The convergence block" below.

**Q4.** All starts, normalised as the script does it (median / largest):

| start, e-folds outside | QCD before | QCD after | LambdaCDM, before and after |
|---|---|---|---|
| 5 | 1.3e-3 / 3.5e-3 | 5.4e-6 / 3.0e-5 | 2.5e-6 / 2.5e-6 |
| 6 | 1.7e-3 / 3.5e-3 | 3.7e-7 / 8.1e-6 | 3.4e-7 / 3.5e-7 |
| 7 | 8.3e-4 / 3.5e-3 | 8.5e-8 / 4.2e-5 | 4.6e-8 / 5.2e-8 |
| 8 | 2.7e-4 / 4.3e-3 | 1.8e-8 / 1.8e-5 | 6.2e-9 / 1.2e-8 |
| 9 | 1.6e-4 / 3.1e-3 | 6.4e-9 / 4.7e-5 | 8.3e-10 / 7.7e-9 |

The start at 11 e-folds is what the others are compared with. **This is far better than AUDIT.md §9.3 expected** (up to 1.7e-3), so it was checked with a second script that shares no code with
the first and builds no `BackgroundModel`, [`check_start_test.py`](../check_start_test.py). It finds the same, and shows why:

| start | normalised at `wBackground` | normalised at the $w$ implied by $H$ |
|---|---|---|
| 5, after | 5.5e-6 / 1.2e-5 | 2.8e-4 / 1.7e-3 |
| 8, after | 1.2e-8 / 4.8e-6 | 5.8e-5 / 1.8e-3 |
| 5, before | 1.3e-3 / 3.5e-3 | 1.1e-3 / 4.2e-3 |

§9.3's 1.7e-3 is the right-hand column: it divides out $c_*(w)$ at $w_H = \tfrac23\epsilon - 1$. `accuracy_t_start.py` uses `wBackground`. With $1+w = Ts/\rho$ and
$\rho \propto H^2$, $H^2(1+w)$ obeys $d\ln/dN = -3(1+c_s^2)$ exactly for the new $c_s^2$, whatever $g_\rho$ is. The curvature perturbation built with that $w$ then changes outside
the horizon only by $T'(w - w_H)/(1+w)$, a product of two small numbers. AUDIT.md §9.3, README §5 and the board carry a pointer to this.

**Q5.** $T$ at 0.02 GeV on the production background model, from 11 e-folds outside. The last column starts 5 e-folds outside, as production does.

| $k$ [1/Mpc] | amplitude, before/after − 1 | §9.3 predicted | phase, before − after [rad] | from 5 e-folds |
|---|---|---|---|---|
| 5e5 | −1.99e-2 | −2.0e-2 | +0.008 | −1.87e-2 |
| 1e6 | −2.57e-2 | −2.6e-2 | +0.008 | −2.39e-2 |
| 2e6 | −4.35e-2 | −4.3e-2 | +0.036 | −4.06e-2 |
| 3e6 | −6.59e-2 | −6.6e-2 | +0.037 | −6.34e-2 |
| 5e6 | −7.42e-2 | −7.4e-2 | +0.138 | −7.46e-2 |
| 1e7 | −2.78e-2 | −2.8e-2 | +0.376 | −3.12e-2 |

## What shipped

- **`GenericEOSBase`:** abstract `dlnGs_dlnT(T)`, and `cs2(T)` $= 1/(3 + d\ln g_s/d\ln T)$. The two test classes that subclass it supply a slope of zero.
- **`QCD_EOS.dlnGs_dlnT`:** analytic on each piece, with `Gs`'s own comparisons, zero where `Gs` is constant, and no clamp at 2 MeV. The literals of `Gs` below 0.12 GeV
  moved into `f_s_coeffs`, `b_s_coeffs` and `GS_LOW_*`, which both functions read.
- **`LambdaCDM_GenericEOS.wPerturbations`** calls `eos.cs2(T)`; the weighting is unchanged. `T_Z_REPRESENTATION_VERSION` is 7, with its row.
- **Recorded values:**

  | Value | Before | After |
  |---|---|---|
  | QCD at LambdaCDM's anchor | 1996 nodes, `4849552b` | 2001 nodes, `54563f76` |
  | Guarded nodes, QCD at its own anchor | 53 (34 G, 19 T) of 136453, worst band 7.716e-4 | 52 (34 G, 18 T) of 136444, worst band 7.704e-4 |
  | `T_Z_REPRESENTATION_VERSION` | 6 | 7 |

- **`wkb_reference_data.json`, `models`:** `RadiationModel` and `LambdaCDMModel` are identical. In `QCDModel`, `cs_tau_minus_top`, `friction_F_minus_top`, `rho_T`, `primitives_at_rho_anchor` and
  `reference_floor` moved, with the timings and `method`; `tau_minus_top`, `rho_G`, `rho_anchor_z`, `short_baseline`, `grid`, `z_top` and `checkpoints` did not.
- **The convergence block: its decisions are unchanged, so it was written into the fixture.** Scheme `branch`, control `branch+knots`, and $N_\tau = N_{c_s\tau} = N_F = N_\rho = 4$, as before. Every
  LambdaCDM figure is identical except the 24 timings, and so is every QCD figure for `tau` and `rho_G`. Largest relative increment error on QCD at order 4:

  | primitive | split at the break points (production) | split at the knots of $T(z)$ as well |
  |---|---|---|
  | `cs_tau` | 6.30e-14 → 7.89e-14 | 5.85e-15 → 6.36e-15 |
  | `friction_F` | 2.04e-15 → 7.85e-15 | 6.2e-16 → 9.9e-16 |

  Two entries under `decision` read differently without changing a decision: `zero_best_floor_primitives` was `['friction']` and is now empty, because friction's best floor was exactly zero and is 2.1e-16;
  and the control scheme's own order for friction is 4, where it was 8. The recorded slope jump of $c_s^2$ at 2 MeV falls from 0.995 to 6.0e-6, and its jump at 0.12 GeV grows from 7.8e-4 to 4.8e-3.
  The block was measured with the generator's own `measure_model`, its cases run in parallel processes by a scratch wrapper, so its `runtime_seconds` is not comparable with the old one. The
  environment it records moved too (Python 3.12.14 to 3.13.16, scipy 1.15.2 to 1.16.3).
- **`BackgroundModel.py`'s note on the Gauss orders** quoted 4.55e-15 and 7.53e-16, which log 02 of `GkTk-remedial` measured under `branch+knots`, as the errors of the break-point scheme. It now gives both columns above.
- **Tests:** `CosmologyModels/tests/test_sound_speed.py`, eight tests.

## Deviations from the prompt

- **IMPLEMENTATION CHOICE — two comments outside §3 item 4's list.** `CosmologyConcepts/wavenumber.py` and `main.py` quote the guarded-node counts, which are §1.3's recorded values, and would have
  been left wrong. Only comments changed. The sentence in `wavenumber.py` that the worst band is stable under shifts of `z_init` from 1e-16 to 1e-8 was measured again, and holds.
- **IMPLEMENTATION CHOICE — `docs/gktk-remedial/residual_convergence.py`.** Its label for the 2 MeV break said that it breaks $c_s^2$, and it writes that label into the fixture. The label and two comments
  were corrected. No computation changed.
- **IMPLEMENTATION CHOICE — the convergence block was measured in parallel processes,** not by the generator's own serial `main`. The measuring function and the cases are the generator's, and LambdaCDM's
  figures came out identical. An earlier serial run printed the same QCD increment errors but could not write its result, since `--json-out` needs an existing fixture-shaped file.
- **IMPLEMENTATION CHOICE — a test the prompt did not list:** an equation of state that supplies no slope cannot be constructed.
- **IMPLEMENTATION CHOICE — two scripts,** `measure_switch.py` and `check_start_test.py`, kept with the campaign's others.
- **IMPLEMENTATION CHOICE — AUDIT.md §9.3 and README §5** carry a dated pointer to Q4's result, because what they expected is not what was measured.

## Verification performed

- **All eight roots pass**, 1768 tests: AdaptiveLevin 171, Collocation 26, ComputeTargets 861, CosmologyModels 47 (39 before), LiouvilleGreen 156, ObjectFactories 295, RunDrivers 137, tools 75. Only
  `CosmologyModels` changed its count. One test each in LiouvilleGreen and RunDrivers was skipped. `ComputeTargets` was run module by module. These runs preceded the new convergence block and the last
  comment edit in `BackgroundModel.py`; the 16 `ComputeTargets` modules that use the reference fixture or its helpers, and all of `CosmologyModels/tests`, were run again after both, and pass.
- **Mutations.** Each was made in a copy of the tree, and `test_sound_speed` was run on it:

  | Mutation | Tests that failed |
  |---|---|
  | Drop one term of the slope below 0.12 GeV | differences, one-sided |
  | Drop one term of the slope above it | differences, one-sided, not-$w$ |
  | The other piece's expression just above 0.12 GeV | one-sided |
  | Clamp at 2 MeV | no plateau, radiation value, differences |
  | `cs2` returns `w` | not-$w$, no plateau, radiation value |
  | `wPerturbations` through `w` | perturbations read `cs2` |
  | `wBackground` through `cs2` | bit-identical background |
  | A default slope of zero in the base class | must supply its slope |

- The analytic slope against a five-point difference: 1.4e-10 at worst, on 600 temperatures. One-sided at 0.12 GeV: 7.1e-11 below and 4.9e-10 above, where the two slopes are 0.6846 and 0.7017.
- `cs2` across the declared temperatures, at a relative 1e-12 either side: continuous at `T_LO` and 2 MeV, −4.61e-3 relative at 0.12 GeV, +1.15e-4 at `T_HI`. No break point needs declaring.
- `black --check` is clean on every changed file.

## Observations not acted on

- **Draft addendum for spec 01 R4** (README D5; the spec was not edited):

  > **Addendum to R4, on the sound speed.** $\delta p = w\,\delta\rho$ is the closure for constant $w$. When $w$ varies, an adiabatic perturbation of a plasma in equilibrium has
  > $\delta p = (dp/d\rho)\,\delta\rho$, and $c_s^2 = dp/d\rho = w + \rho\,dw/d\rho$. With $\rho + p = Ts$ and $dp = s\,dT$ this is $c_s^2 = 1/(3 + d\ln g_s/d\ln T)$, which is 1/3 only
  > while $g_s$ is constant. R5 and R14 hold for any $c_s^2$; the step $c_s^2 \to w$ is taken only here and at R16. The code uses $dp/d\rho$ of the plasma, weighted by
  > $\rho_r/(\rho_r+\rho_m)$ (`LambdaCDM_GenericEOS.wPerturbations`), and $w_0 = p_0/\rho_0$ (`wBackground`) in the source term. The Tier 3 note "$c_s^2 = w(z)$ of the perturbed fluid" is to be read
  > as $\delta p/\delta\rho$ of that fluid.

- `plan_checks.py`, `measure_fit_mismatch.py` and `docs/handover/plan-checks-2026-12-24/turning_point.py` describe the tree before this commit. `plan_checks.py` takes `QCD_Cosmology` as "today", so run now it
  compares the switch with itself. They are records and were left.
- `docs/gktk-remedial/RESIDUAL-CONVERGENCE.md` and `docs/tolerance-convergence/ORDER-AUDIT.md` still give the figures of the old $c_s^2$.

## State handed to the next prompt

- **02 can be written.** Before is `b0baf4f24`, `T_z_representation=6`; after is this commit, `=7`. README §3's predictions stand, and Q1 supports them at the level of the background.
- The largest change in $c_s^2$ is at 0.13 MeV, below the crossover. A rehearsal that stops at `zend 250` includes it.
- `[00-the-g-rho-and-g-s-fits-disagree]`: the dependence on the start is no longer a reason for a repair. Its other effects stand: up to 9e-3 in $T$ at 0.02 GeV, and 2.5 % in $1/(1+w_0)$.
