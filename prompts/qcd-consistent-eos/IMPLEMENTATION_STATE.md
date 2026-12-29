# Status board: a consistent QCD equation of state

**Last updated:** 2026-12-29 · **4 / 5 landed.** The third cosmology exists, `main.py` builds it by default, it gives its own exact derivatives, and the exact phase accepts it at every $k$ tried. No store holds it yet. 03 measured what each difference does to $H$, $T$ and $G$, and opened one issue, on the knot spacing, since narrowed: the spacing stays at 0.1 (D11). 04 comes next: it is written, and its plan check predicts the first `QCD_Consistent` store's source integrals. The user decided D1, D2, D5, D8, D9 and D10 on 2026-12-28 and D11 on 2026-12-29 ([`README.md`](README.md) §6). It comes before `handover` 29a.

**Campaign:** [`README.md`](README.md) · **Measurements:** [`AUDIT.md`](AUDIT.md)

## 1. Prompts

| # | Prompt | Covers | Written? | Landed? | Commit | Log |
|---|---|---|---|---|---|---|
| 01 | [The consistent equation of state](01-the-consistent-equation-of-state.md) | **E1**, **E2** | ✍️ 2026-12-28 | ✅ 2026-12-28 | *"Add a consistent QCD equation of state"* | [log](logs/01-the-consistent-equation-of-state.md) |
| 02 | [The third cosmology](02-the-third-cosmology.md) | **E3** | ✍️ 2026-12-28 | ✅ 2026-12-28 | *"Add the consistent QCD cosmology"* | [log](logs/02-the-third-cosmology.md) |
| 02a | [Exact derivatives](02a-exact-derivatives.md) | **E3a** | ✍️ 2026-12-28 | ✅ 2026-12-28 | *"Give the consistent cosmology exact derivatives"* | [log](logs/02a-exact-derivatives.md) |
| 03 | [What each difference does](03-what-each-difference-does.md) | **E4** | ✍️ 2026-12-28 | ✅ 2026-12-29 | *"Measure what each difference between the QCD cosmologies does"* | [log](logs/03-what-each-difference-does.md) |
| 04 | [Certify, and compare the source integral](04-certify-and-compare-the-source-integral.md) | **E5**, **E6** | ✍️ 2026-12-29 | — | — | — |

## 2. Items

| Item | Kind | Description | Prompt | Status |
|---|---|---|---|---|
| E1 | **BUILD** | The tool that fits one pressure function to the paper's table, and its coefficients | 01 | ✅ |
| E2 | **BUILD** | `QCD_Consistent_EOS`: $g_\rho$, $g_s$, $w$ and $c_s^2$ from that function | 01 | ✅ |
| E3 | **BUILD** | `QCD_Consistent_Cosmology`, its factory and its registration | 02 | ✅ |
| E3a | **BUILD** | Exact derivatives of $H$ and $c_s^2$ on `QCD_Consistent` | 02a | ✅ |
| E4 | **MEASUREMENT** | What each of the four differences does to $H$, $T$ and $G$ | 03 | ✅ |
| E5 | **CERTIFICATE** | Rule 7: `LambdaCDM` and `QCD_Cosmology` bit-identical | 04 | ⬜ |
| E6 | **MEASUREMENT** | The source integral on the two QCD cosmologies | 04 | ⬜ |

## 3. Active and unresolved issues

- **[03-the-knot-spacing-moves-ts-amplitude-above-1e7]** *(opened 2026-12-29, by prompt 03's Q10)* — On `QCD_Consistent`, a fit with knots 0.05 or 0.2 apart in $\ln T$ at QCD, in place of 0.1, moves $T$'s amplitude by up to **3.9e-2** and **2.5e-2** for $k > 1.7\times10^7$/Mpc.
  That is as large as what the fits' disagreement and the table do together, 3.4e-2. Halving the spacing moves it no less than doubling it (1.6e-2 and 1.0e-2 rms above $10^7$), so it has not converged. At $5\times10^7$ and $8\times10^7$ all of it is there by 0.08 GeV. Below $10^7$ it is at most 1.0e-3.
  The solves are not at fault: each meets its own equation to 4.5e-6 or better. $H$ moves by at most 2.0e-4, $G$ by 1.7e-4 and $T$'s phase by 0.04 rad.
  **Impact:** at those $k$ $T$'s amplitude on `QCD_Consistent` is uncertain by a few per cent through the construction alone, and its square by twice that. The size in the source integral is not measured. **Next step:** the user's decision, whether the spacing stays; and 04 should not read a difference
  below that size at those $k$ as physical. What in $c_s^2$ drives it was not tested. Records: [`measure_chain.txt`](measure_chain.txt), "By k, at z = 1e8" and "Where the construction moves ln|T|".
  **Narrowed 2026-12-29,** with the user's decision D11: the spacing stays at 0.1. Finer knots follow corners that the table has at round temperatures, which move $g_\rho$ and $g_s$ by at most 0.04 of their quoted errors and reach $T$ through $c_s^2$ alone. They are not physical, so the 3.9e-2 is not an uncertainty of
  the cosmology. 0.1 and 0.14 agree to 5.8e-3 in $T$, and smoothing over the table's step at 0.12 GeV moves it by 4.9e-3. The $z$ grid plays no part. **What is left:** 04 states 0.6 % for the construction at $k > 10^7$/Mpc, apart from the uncertainty of the physics, and closes this. Records: [`measure_spacing.txt`](measure_spacing.txt).

- **[02-two-levin-test-modules-import-each-other]** *(opened 2026-12-28, by prompt 02's test run)* — `AdaptiveLevin/tests/test_levin_chase_stop.py` imports `cc_rule_07c` from `test_levin_cc_estimate.py`, which imports `noise` from it.
  `python -m unittest AdaptiveLevin.tests.test_levin_chase_stop` therefore fails with `ImportError`, on `2fb9931ac` too. **Impact:** none on the root's own command, whose 171 tests pass. A run split by module loses these 12 tests, and says so only as one error.
  **Next step:** move the shared helpers to a module that is not a test.

- **[02a-the-qcd-source-grid-follows-differencing-noise]** *(opened 2026-12-28, by writing prompt 02a)* — `main.py`'s `pre_grid_background_proxy` differences $H$ and $c_s^2$ at `SOURCE_GRID_CURVATURE_FD_STEP_U` = 1e-4 where a cosmology gives no
  derivative, and the grid's density takes three more derivatives of the result. The count then follows the step: on `QCD_Cosmology` 2603 nodes at 3e-5, **2034** at today's 1e-4, 1843 at 1e-3 and 1862 at 1e-2. On `QCD_Consistent` the counts fall to 1828, which is the grid from exact derivatives.
  **Impact:** about 190 of `QCD_Cosmology`'s 2034 nodes are placed by noise. The grid is denser than its criterion asks, so no stored value is less accurate for it; but its size and digest depend on a step that should not matter. `LambdaCDM` gives its own derivatives and is
  not affected. **Next step:** a larger step, or derivatives by a method that is not a plain difference, once `QCD_Cosmology` may move, which is after 04. Prompt 02a cured `QCD_Consistent`, which has 1828 nodes. Records: [`plan-checks/exact_derivatives.txt`](plan-checks/exact_derivatives.txt), "grid".

- **[03-the-recorded-steps-in-h-leave-out-the-step-in-t]** *(opened 2026-12-28, by writing prompt 03)* — The docstrings of `QCD_EOS.break_temperatures_GeV` and `discontinuity_temperatures_GeV`, and `docs/gktk-remedial/RESIDUAL-CONVERGENCE.md` §2, say that $H(z)$ on `QCD_Cosmology`
  steps by 4.4e-4 at 10 keV and 1.0e-4 at 120 MeV. Measured across each crossing it steps by **1.97e-3** and **1.38e-4**. The recorded figures are half the step in $g_\rho$. $g_s$ steps too, so entropy conservation makes $T(z)$ step, by 7.6e-4 and 1.0e-4, and $\rho_r$ goes as $T^4$.
  `handover` prompt 23's re-match term at 120 MeV, −2.370e-9, is that of 1.377e-4 and not of 1.0e-4.
  **Impact:** on the text only. Both points are declared as discontinuities, so every solver already splits there, and no value is wrong. A tolerance argued from the 10 keV figure would be 4.5 times too small. **Next step:** correct the two docstrings, and add a subsection to that
  document, in the next commit that touches `QCD_EOS.py`. Records: [`plan-checks/chain.txt`](plan-checks/chain.txt), "Across 10 keV"; the 120 MeV figure is the same difference of $\ln T$ and $\ln H$, over 2e-7 in $\ln(1+z)$.

**Assigned here:** `[00-the-g-rho-and-g-s-fits-disagree]`, which stays on
[`perturbation-sound-speed`](../perturbation-sound-speed/IMPLEMENTATION_STATE.md)'s board.

## 4. Resolved issues

- **[02-the-sound-speeds-slope-is-splined-too-coarsely-at-the-crossover]** *(opened 2026-12-28, by prompt 02's Q3; **closed 2026-12-28 by prompt 02a**)* — On `QCD_Consistent`, `BackgroundModel`'s $(1+z)\,dc_s^2/dz$ is right to 6.5e-9 at the grid's nodes and wrong by
  up to 9.2e-6 between them, for $T$ from 0.05 to 1 GeV. A cubic spline through nodes 0.023 apart in $\ln(1+z)$ does not follow it. On `QCD_Cosmology` the same spline is good to 6.4e-8. **Impact:** $T$ on the exact phase is
  off by 7.0e-8 of its envelope at $k = 3\times10^8$/Mpc, which crosses the QCD transition just after its hand-over, and by 7.2e-10 at $2.4\times10^7$. With exact derivatives it is off by 6.4e-11. $G$ does not hold $c_s^2$ and is off by 1.0e-9.
  **Next step:** none is needed at today's tolerances. If one is, the equation of state can give $dc_s^2/dT$ exactly, and `BackgroundModel` already uses a cosmology's own derivative where there is one, as on `LambdaCDM`.
  **Assigned (2026-12-28):** to this campaign's prompt 02a, by the user (D10), before 03 measures on this cosmology. Its plan check finds 3.0e-10 at worst with exact derivatives.
  Records: [`measure_cosmology.txt`](measure_cosmology.txt), "Where the difference comes from".
  **Resolution:** construction 3 gives $H$'s first three derivatives and $c_s^2$'s first two exactly, on `QCD_Consistent_Cosmology` alone, and `BackgroundModel` uses them. $T$ meets its equation to 3.0e-10 of the envelope or better at five $k$, and to 2.5e-10
  at $3\times10^8$/Mpc. `ComputeTargets/tests/test_exact_phase_consistent_qcd.py` holds that $k$, and fails with $dc_s^2/dz$ splined again. Records: [`measure_cosmology_02a.txt`](measure_cosmology_02a.txt), [`measure_derivatives.txt`](measure_derivatives.txt).

- **[02-the-exact-phase-refuses-construction-1]** *(opened 2026-12-28, by writing prompt 02; **closed 2026-12-28 by prompt 02**)* — On `QCD_Consistent_EOS` as 01 built it, `build_exact_phase` refuses 48 of the 50 production $k$ for $T$ and 4 of 50 for $G$;
  on `QCD_Cosmology` it refuses none. Two settings are at fault: the fit's degree, 6, and the junction, 5 e-folds inside the horizon. With degree 8 and 6 e-folds it refuses none of 198 cases (50 production $k$ and 49 between, both sectors); changing one alone leaves 6 or 35
  $T$ refused. **Impact:** the cosmology cannot be built. Nothing uses it yet, so no stored value is affected. **Next step:** prompt 02 §1.1 and §1.2, by the user's decisions D8 and D9 of 2026-12-28.
  Records: [`plan-checks/exact_phase_scan.txt`](plan-checks/exact_phase_scan.txt).
  **Resolution:** construction 2 fits at degree 8, and the cosmology declares a junction 6 e-folds inside. On the registered class nothing is refused in 198 cases; the deepest bisection is 4 of 6 allowed, and the largest condition number 1.2e2
  of $10^4$. `ComputeTargets/tests/test_exact_phase_consistent_qcd.py` holds four of the $k$, and fails with either setting put back.
