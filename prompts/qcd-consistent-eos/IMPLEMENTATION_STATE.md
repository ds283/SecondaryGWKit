# Status board: a consistent QCD equation of state

**Last updated:** 2026-12-31 · **6 / 6 landed. No prompt is left.** The third cosmology exists, `main.py` builds it by default, and stores hold it at high and low $k$. 04 certified that `LambdaCDM` and `QCD_Cosmology` did not move ([`CERTIFICATION.md`](CERTIFICATION.md)). The source integral differs between the two QCD cosmologies by at most 3.3 % in amplitude for
$k \ge 2\times10^6$/Mpc, and by up to 33 % between 1e3 and 1e5/Mpc, which 05's stores confirm ([`LOW_K.md`](LOW_K.md)). The `QCD_Consistent` stores agree with a direct solution. The low-$k$ `QCD_Cosmology` store is wrong by up to 4.2 % in one triangle, through a ripple that the user has accepted on that cosmology. The user decided D1, D2, D5, D8, D9 and D10 on 2026-12-28 and D11 on 2026-12-29 ([`README.md`](README.md) §6). `handover` 29a comes next.

**Campaign:** [`README.md`](README.md) · **Measurements:** [`AUDIT.md`](AUDIT.md)

## 1. Prompts

| # | Prompt | Covers | Written? | Landed? | Commit | Log |
|---|---|---|---|---|---|---|
| 01 | [The consistent equation of state](01-the-consistent-equation-of-state.md) | **E1**, **E2** | ✍️ 2026-12-28 | ✅ 2026-12-28 | *"Add a consistent QCD equation of state"* | [log](logs/01-the-consistent-equation-of-state.md) |
| 02 | [The third cosmology](02-the-third-cosmology.md) | **E3** | ✍️ 2026-12-28 | ✅ 2026-12-28 | *"Add the consistent QCD cosmology"* | [log](logs/02-the-third-cosmology.md) |
| 02a | [Exact derivatives](02a-exact-derivatives.md) | **E3a** | ✍️ 2026-12-28 | ✅ 2026-12-28 | *"Give the consistent cosmology exact derivatives"* | [log](logs/02a-exact-derivatives.md) |
| 03 | [What each difference does](03-what-each-difference-does.md) | **E4** | ✍️ 2026-12-28 | ✅ 2026-12-29 | *"Measure what each difference between the QCD cosmologies does"* | [log](logs/03-what-each-difference-does.md) |
| 04 | [Certify, and compare the source integral](04-certify-and-compare-the-source-integral.md) | **E5**, **E6** | ✍️ 2026-12-29 | ✅ 2026-12-30 | *"Certify the consistent cosmology and compare the source integral"* | [log](logs/04-certify-and-compare-the-source-integral.md) |
| 05 | [The two QCD cosmologies at low $k$](05-low-k-builds.md) | **E7** | ✍️ 2026-12-30 | ✅ 2026-12-31 | *"Build the two QCD cosmologies at low k"* | [log](logs/05-low-k-builds.md) |

## 2. Items

| Item | Kind | Description | Prompt | Status |
|---|---|---|---|---|
| E1 | **BUILD** | The tool that fits one pressure function to the paper's table, and its coefficients | 01 | ✅ |
| E2 | **BUILD** | `QCD_Consistent_EOS`: $g_\rho$, $g_s$, $w$ and $c_s^2$ from that function | 01 | ✅ |
| E3 | **BUILD** | `QCD_Consistent_Cosmology`, its factory and its registration | 02 | ✅ |
| E3a | **BUILD** | Exact derivatives of $H$ and $c_s^2$ on `QCD_Consistent` | 02a | ✅ |
| E4 | **MEASUREMENT** | What each of the four differences does to $H$, $T$ and $G$ | 03 | ✅ |
| E5 | **CERTIFICATE** | Rule 7: `LambdaCDM` and `QCD_Cosmology` bit-identical | 04 | ✅ |
| E6 | **MEASUREMENT** | The source integral on the two QCD cosmologies | 04 | ✅ |
| E7 | **MEASUREMENT** | The same for $k$ from 1e3 to 1e5/Mpc, from stores | 05 | ✅ |

## 3. Active and unresolved issues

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

- **[05-t-grows-outside-the-horizon-on-qcd-cosmology]** *(opened 2026-12-30, by writing prompt 05)* — For a mode far outside the horizon, $T$ must return to 1.0013 of its early value after electron–positron annihilation: an adiabatic $T$ follows $(1+w)/(5+3w)$. On `QCD_Consistent` it ends at 1.0014. On `QCD_Cosmology` it ends at **1.054**, because
  `wPerturbations` is the plasma's own $c_s^2$ below 10 MeV while $H$ holds the neutrinos too. **Impact:** on `QCD_Cosmology` $T$ is about 5 % too large, and the source 11 %, for modes that enter after annihilation, $k$ below about 1e3/Mpc. Modes that enter during it have part of that. The production $k$, from 1e5, are inside before it, and are not
  affected by this; what they see is the choice of $c_s^2$ inside the horizon, where neither form is exact (D2). `QCD_Cosmology` is kept as it is for comparison. **Next step:** the user's: do not use `QCD_Cosmology` below about 1e4/Mpc, or change its $c_s^2$ there. Records: [`plan-checks/low_k.txt`](plan-checks/low_k.txt), "T far outside the horizon".

- **[04-the-production-k-grid-was-chosen-for-a-pbh-spike]** *(opened 2026-12-29, by the user, on prompt 04's Q6)* — `main.py` samples source and response at the same 50 $k$, log-spaced from 1e5 to 3e8/Mpc. The comment beside them, and commits `5bc6569d0` and `50a7a97ad` (2024), say why:
  a spike of power at $k = 10^6$/Mpc, to make a solar-mass black hole. The range was not chosen for the QCD transition. The user suspects that it was meant for the lognormal bump of Domènech's review; the history does not name that model.
  **What the range covers,** on `QCD_Consistent`: $k = aH$ at 0.15 GeV is 2.1e6/Mpc (3.2 nHz), and $c_s^2$ is least for 2.3e6. So the crossover's entry is inside, 20 times above the lower end and 140 times below the upper. $k = 10^5$ enters at 8.5 MeV. Electron–positron annihilation, 0.1 to 0.5 MeV, is $k$ from 1.0e3 to 5.8e3, outside it.
  **What is not known:** (a) whether the source range is wide enough for the response at each end, since both use the same $k$, so that the response at 1e5 has no source mode below 1e5; (b) whether 14 $k$ a decade is dense enough. For $q = r = k$ the difference between the two QCD cosmologies changes sign between
  neighbouring $k$, below 3e5 and from 2e7 to 5e7, so the samples do not follow it there. What the integral over $q$ and $r$ leaves of that is not measured. **Added 2026-12-30:** the difference is large mainly in the triangles with $q=r=k$ (prompt 05 §0 item 3), so the density matters most there.
  **Impact:** on what a production store can be used for, not on any stored value. **Next step:** the user's, "at some point (not necessarily now)": choose the range and density from the spectrum that is wanted, before the next production store. The low-$k$ QCD builds that the user asked for come first. Records: [`measure_source.txt`](measure_source.txt).

`[00-the-g-rho-and-g-s-fits-disagree]`, assigned here and held on [`perturbation-sound-speed`](../perturbation-sound-speed/IMPLEMENTATION_STATE.md)'s board, was closed on 2026-12-30 by prompt 04.

## 4. Resolved issues

- **[04-the-low-k-difference-has-no-store-behind-it]** *(opened 2026-12-30, by prompt 04's Q6; **closed 2026-12-31 by prompt 05**)* — For $q=r=k$ below 4e5/Mpc the source integral's late amplitude differs between the two QCD cosmologies by 3.0 % in the median and by up to **13 %**, at $k = 10^5$. Nearly all of it is step 5, the choice of $c_s^2$ below 10 MeV (D2), and it arises around
  electron–positron annihilation, at $z$ from 2.5e9 to 4e8. Every number is from the direct solution. No QCD store holds a $k$ below 2e6/Mpc, on either cosmology; there the direct solution and the stores agree.
  **Impact:** it is the largest difference between the two cosmologies in this campaign, and the only sizeable one that D2 makes. The lowest production $k$ are in it, and it may be larger below 1e5, where a mode enters during annihilation ($k$ from 1.0e3 to 5.8e3). **Next step:** a pair of low-$k$ QCD builds, which the user asked
  for on 2026-12-29, with $k$ below 1e5 chosen from the direct solution first. Records: [`measure_source.txt`](measure_source.txt), "The same with every step" and "When the differences arise".
  **Assigned (2026-12-30):** to this campaign's prompt 05, whose plan check goes lower. For $q=r=k$ the difference reaches **−0.36** at $4\times10^4$/Mpc, −0.24 at $3.9\times10^3$ and +0.25 at $8.5\times10^4$, nearly all of it step 5. Among 25 triangles from 1e3 to 1e5, the five with $q=r=k$ differ by 0.13 to 0.33, and of the
  other 20 all but two by at most 0.030. Records: [`plan-checks/low_k.txt`](plan-checks/low_k.txt).
  **Resolution:** two stores, `QCD_Consistent` and `QCD_Cosmology` at five $k$ from 1e3 to 1e5/Mpc, give the same differences as the direct solution: for $q=r=k$, −0.138, −0.235, −0.183, −0.326 and +0.131 in $\ln A$. The difference is real, and is D2's. In three triangles with $k=r=10^5$ the `QCD_Cosmology` store is itself wrong, by up to 4.2 %,
  through `handover`'s `[29-the-ripple-of-qcds-lower-step-is-aliased-by-gs-splines]`, where it is recorded. Records: [`LOW_K.md`](LOW_K.md).

- **[03-the-knot-spacing-moves-ts-amplitude-above-1e7]** *(opened 2026-12-29, by prompt 03's Q10; **closed 2026-12-30 by prompt 04**)* — On `QCD_Consistent`, a fit with knots 0.05 or 0.2 apart in $\ln T$ at QCD, in place of 0.1, moves $T$'s amplitude by up to **3.9e-2** and **2.5e-2** for $k > 1.7\times10^7$/Mpc.
  That is as large as what the fits' disagreement and the table do together, 3.4e-2. Halving the spacing moves it no less than doubling it (1.6e-2 and 1.0e-2 rms above $10^7$), so it has not converged. At $5\times10^7$ and $8\times10^7$ all of it is there by 0.08 GeV. Below $10^7$ it is at most 1.0e-3.
  The solves are not at fault: each meets its own equation to 4.5e-6 or better. $H$ moves by at most 2.0e-4, $G$ by 1.7e-4 and $T$'s phase by 0.04 rad.
  **Impact:** at those $k$ $T$'s amplitude on `QCD_Consistent` is uncertain by a few per cent through the construction alone, and its square by twice that. The size in the source integral is not measured. **Next step:** the user's decision, whether the spacing stays; and 04 should not read a difference
  below that size at those $k$ as physical. What in $c_s^2$ drives it was not tested. Records: [`measure_chain.txt`](measure_chain.txt), "By k, at z = 1e8" and "Where the construction moves ln|T|".
  **Narrowed 2026-12-29,** with the user's decision D11: the spacing stays at 0.1. Finer knots follow corners that the table has at round temperatures, which move $g_\rho$ and $g_s$ by at most 0.04 of their quoted errors and reach $T$ through $c_s^2$ alone. They are not physical, so the 3.9e-2 is not an uncertainty of
  the cosmology. 0.1 and 0.14 agree to 5.8e-3 in $T$, and smoothing over the table's step at 0.12 GeV moves it by 4.9e-3. The $z$ grid plays no part. **What is left:** 04 states 0.6 % for the construction at $k > 10^7$/Mpc, apart from the uncertainty of the physics, and closes this. Records: [`measure_spacing.txt`](measure_spacing.txt).
  **Resolution:** in the source integral the construction is worth at most **4.1e-3** of $A$ from the spacing (0.14 for 0.1) and 1.7e-3 from the step at 0.12 GeV, over the nine modes of the stores, and at most 3.4e-3 over the 50 production $k$ with $q=r=k$. 04 states it apart from what the data is worth, up to 0.25, and names the two modes in which
  it exceeds the difference between the cosmologies. Records: [`measure_source.txt`](measure_source.txt), [`CERTIFICATION.md`](CERTIFICATION.md) Q5.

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
