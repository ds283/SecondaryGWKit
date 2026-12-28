# Status board: a consistent QCD equation of state

**Last updated:** 2026-12-28 · **3 / 5 landed,** all on 2026-12-28. The third cosmology exists, `main.py` builds it by default, it gives its own exact derivatives, and the exact phase accepts it at every $k$ tried. No store holds it yet. 03 comes next, and is not written. The user decided D1, D2, D5, D8, D9 and D10 on 2026-12-28 ([`README.md`](README.md) §6). It comes before `handover` 29a.

**Campaign:** [`README.md`](README.md) · **Measurements:** [`AUDIT.md`](AUDIT.md)

## 1. Prompts

| # | Prompt | Covers | Written? | Landed? | Commit | Log |
|---|---|---|---|---|---|---|
| 01 | [The consistent equation of state](01-the-consistent-equation-of-state.md) | **E1**, **E2** | ✍️ 2026-12-28 | ✅ 2026-12-28 | *"Add a consistent QCD equation of state"* | [log](logs/01-the-consistent-equation-of-state.md) |
| 02 | [The third cosmology](02-the-third-cosmology.md) | **E3** | ✍️ 2026-12-28 | ✅ 2026-12-28 | *"Add the consistent QCD cosmology"* | [log](logs/02-the-third-cosmology.md) |
| 02a | [Exact derivatives](02a-exact-derivatives.md) | **E3a** | ✍️ 2026-12-28 | ✅ 2026-12-28 | *"Give the consistent cosmology exact derivatives"* | [log](logs/02a-exact-derivatives.md) |
| 03 | What each difference does | **E4** | after 02a | — | — | — |
| 04 | Certify, and compare the source integral | **E5**, **E6** | after 03 | — | — | — |

## 2. Items

| Item | Kind | Description | Prompt | Status |
|---|---|---|---|---|
| E1 | **BUILD** | The tool that fits one pressure function to the paper's table, and its coefficients | 01 | ✅ |
| E2 | **BUILD** | `QCD_Consistent_EOS`: $g_\rho$, $g_s$, $w$ and $c_s^2$ from that function | 01 | ✅ |
| E3 | **BUILD** | `QCD_Consistent_Cosmology`, its factory and its registration | 02 | ✅ |
| E3a | **BUILD** | Exact derivatives of $H$ and $c_s^2$ on `QCD_Consistent` | 02a | ✅ |
| E4 | **MEASUREMENT** | What each of the four differences does to $H$, $T$ and $G$ | 03 | ⬜ |
| E5 | **CERTIFICATE** | Rule 7: `LambdaCDM` and `QCD_Cosmology` bit-identical | 04 | ⬜ |
| E6 | **MEASUREMENT** | The source integral on the two QCD cosmologies | 04 | ⬜ |

## 3. Active and unresolved issues

- **[02-two-levin-test-modules-import-each-other]** *(opened 2026-12-28, by prompt 02's test run)* — `AdaptiveLevin/tests/test_levin_chase_stop.py` imports `cc_rule_07c` from `test_levin_cc_estimate.py`, which imports `noise` from it.
  `python -m unittest AdaptiveLevin.tests.test_levin_chase_stop` therefore fails with `ImportError`, on `2fb9931ac` too. **Impact:** none on the root's own command, whose 171 tests pass. A run split by module loses these 12 tests, and says so only as one error.
  **Next step:** move the shared helpers to a module that is not a test.

- **[02a-the-qcd-source-grid-follows-differencing-noise]** *(opened 2026-12-28, by writing prompt 02a)* — `main.py`'s `pre_grid_background_proxy` differences $H$ and $c_s^2$ at `SOURCE_GRID_CURVATURE_FD_STEP_U` = 1e-4 where a cosmology gives no
  derivative, and the grid's density takes three more derivatives of the result. The count then follows the step: on `QCD_Cosmology` 2603 nodes at 3e-5, **2034** at today's 1e-4, 1843 at 1e-3 and 1862 at 1e-2. On `QCD_Consistent` the counts fall to 1828, which is the grid from exact derivatives.
  **Impact:** about 190 of `QCD_Cosmology`'s 2034 nodes are placed by noise. The grid is denser than its criterion asks, so no stored value is less accurate for it; but its size and digest depend on a step that should not matter. `LambdaCDM` gives its own derivatives and is
  not affected. **Next step:** a larger step, or derivatives by a method that is not a plain difference, once `QCD_Cosmology` may move, which is after 04. Prompt 02a cured `QCD_Consistent`, which has 1828 nodes. Records: [`plan-checks/exact_derivatives.txt`](plan-checks/exact_derivatives.txt), "grid".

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
