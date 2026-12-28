# Log 02 — the third cosmology

**Prompt:** [`02-the-third-cosmology.md`](../02-the-third-cosmology.md)
**Commit:** *"Add the consistent QCD cosmology"*
**Model:** Claude Opus 5.6
**Date:** 2026-12-28
**Result:** complete. `QCD_Consistent_Cosmology` exists and `main.py` builds it by default. Neither old cosmology moved, and the exact phase refuses nothing. No stop condition was met.

## Answers

Q1 to Q6 are from [`measure_cosmology.py`](../measure_cosmology.py), on the registered class; its output is [`measure_cosmology.txt`](../measure_cosmology.txt). Q7 is from [`measure_eos.py`](../measure_eos.py), and its output is
[`measure_eos_construction_2.txt`](../measure_eos_construction_2.txt).

| # | Answer | Prediction |
|---|---|---|
| Q1 | **Neither moved: 0 of 676,784 values differ in any bit**, against an export of `2fb9931ac` | no difference |
| Q2 | **0 of 198 refused.** Deepest bisection **4** (limit 6), largest condition number **1.2e2** (limit $10^4$). `QCD_Cosmology`: 0 of 198, 1, 9.0e1 | 0 of 198; 4; 1.2e2 |
| Q3 | Up to **1.0e-9** of the envelope at the first four $k$, and **7.0e-8** at $3\times10^8$. `QCD_Cosmology`: up to 2.1e-9. **The 7.0e-8 comes from the background's spline of $dc_s^2/dz$**, not from the solver, the hand-over or the check | 1.0e-9; 7.0e-8; 2.1e-9 |
| Q4 | **2011** nodes, `96ec9d62`, **0** guarded, least separation **7.6e-3**. `QCD_Cosmology`: 2034, `21ffc126`, 52, 2.7e-4 | the same |
| Q5 | `cs_tau` **6.9e-13** per interval and **1.1e-9 rad**; `tau` **6.1e-13** and **2.1e-9 rad**; `friction_F` 3.0e-12 and 1.2e-14. `QCD_Cosmology`: 6.1e-15 and 1.4e-9 rad; 7.9e-15 and 2.1e-9 rad; 4.1e-12 and 9.8e-15 | the same, where stated |
| Q6 | **2.5e-6** median and **2.5e-6** largest. `QCD_Cosmology`: 5.5e-6 and 1.2e-5 | the same |
| Q7 | **As firm.** Degree and knots move $w$ by up to **6.7e-4** and $c_s^2$ by up to **5.0e-3** (01, at degree 6: 6.2e-4 and 5.1e-3) | 6.7e-4; 5.0e-3 |

**Q1.** Every public function of redshift of both cosmologies at 2,000 redshifts to $10^{20}$; `QCD_EOS`'s five functions at 2,000 temperatures; the declared break points; both source grids; every stored background value and every
background function; and every stored field of $T$ and $G$ at the five $k$ of Q3, through the shipped constructors, payload functions and `store()`. Only wall times are left out. The comparison does see one ulp: moved by
one in a copy, a single friction value was reported.

**Q3, by $k$.** $T$ on the exact phase against its own equation, from the hand-over to 6 e-folds inside, in units of the envelope:

| $k$ [1/Mpc] | $10^5$ | $10^6$ | $2\times10^6$ | $2.449\times10^7$ | $3\times10^8$ |
|---|---|---|---|---|---|
| `QCD_Consistent` | 1.0e-9 | 7.6e-10 | 5.9e-10 | 7.2e-10 | **7.0e-8** |
| `QCD_Cosmology` | 1.0e-9 | 6.0e-10 | 5.3e-10 | 6.2e-10 | 2.1e-9 |

**Where the 7.0e-8 comes from.** Each candidate was changed alone, at $k = 3\times10^8$/Mpc:

| Candidate | Test | Result |
|---|---|---|
| The check's own integration | relative tolerance 1e-13 in place of 1e-11 | still 7.0e-8. **Ruled out** |
| The hand-over, and the exact phase's solver | the same hand-over and solver, with $\epsilon'$ and $(c_s^2)'$ differenced from the cosmology's own $H$ and $c_s^2$ | **6.4e-11. Ruled out** |
| The spline of $\epsilon'$ | only $(c_s^2)'$ exact | 1.5e-9 left |
| **The spline of $(c_s^2)'$** | only $\epsilon'$ exact | **6.7e-8 left** |

- `BackgroundModel` stores $dc_s^2/dz$ at the grid's nodes and joins them with a cubic spline. At the nodes $(1+z)\,dc_s^2/dz$ is right to 6.5e-9. Between them, for $T$ from 0.05 to 1 GeV, it is off by up to **9.2e-6**, of 0.23. On
  `QCD_Cosmology`, with the same spacing of 0.023 in $\ln(1+z)$, by 6.4e-8, because its fit varies more smoothly there.
- The difference is largest at 0.112 GeV. This $k$ hands over at 0.70 GeV and is 6 e-folds inside at 0.061 GeV, so it crosses the QCD transition in between. The other four hand over below it, at 0.071 GeV or less.
- The stored $T$ and $G$ carry it down to $z = 0.1$ without growth: 6.8e-8 in $T$, 1.0e-9 in $G$, which does not hold $c_s^2$.

**Q7.** The rule still chooses $\delta = 0.1$: halving 0.05, 0.1, 0.2 and 0.4 moves $w$ by 5.2e-4, 6.7e-4, 1.7e-3 and 6.2e-3. 01's Q2 to Q4 again, where they changed: `wBackground` against its own $H$ 1.2e-8 (2.4e-7 before); $T(z)$ splined to 3.6e-11
(9.2e-10); largest departure from $g_\rho$ **1.32** quoted errors, at 2.8 MeV (0.77); from the implied $w$ below 10 MeV 7.1e-5 (5.0e-5). Against Laine and Meyer no figure moved by more than about 4e-4. `QCD_EOS`: 0 of 10,000 values differ.

## What shipped

- **Construction 2.** `DEGREE = 8`, `CONSTRUCTION_VERSION = 2`, and the data file rebuilt by the tool. It moves $w$ by at most 6.7e-5 and $c_s^2$ by 3.8e-4 from construction 1.
- **The junction is the cosmology's.** `exact_phase_settings(cosmology)` reads `exact_phase_junction_efolds` where the cosmology declares it, and `JUNCTION_EFOLDS = 5` elsewhere. The solve, the cache key and the WKB lookups use it. No column is added.
- **`QCD_Consistent_Cosmology`,** which declares 6, and its factory, with `T_z_representation` and `eos_construction` in the key. It is type 2, and registered in each place of the prompt's §1.3.
- **Fingerprint format 9,** with a new golden file beside the old ones.
- **`check_cosmology`** compares the type as well as the serial, says which differs, and accepts a bare cosmology on either side.
- **15 new tests,** in `test_qcd_consistent_cosmology.py` (8), `test_exact_phase_consistent_qcd.py` (3), `test_check_cosmology.py` (3) and one in the golden module.

## Deviations from the prompt

- **STRUCTURALLY REQUIRED — three test files the prompt's table does not list changed:** `ObjectFactories/tests/test_read_path_mechanics.py`, `ComputeTargets/tests/test_gauss_order_key.py` and `ComputeTargets/tests/tk_exact_phase_standin.py`.
  Thirteen tests raised `AttributeError`, six in each of the first two and one in `test_gk_wkb_exact_phase_store`: their stand-in exit time had no `cosmology`, and the WKB lookup now asks it for one (§1.2). Every real
  `wavenumber_exit_time` has one, so the stand-ins gained it. No assertion changed. The prompt's trial registration did not include §1.2, which is why its table misses them.
- **IMPLEMENTATION CHOICE — `exact_phase_key_filter` has no default for the cosmology.** Left out, it would silently ask for another cosmology's junction. `exact_phase_settings` and `exact_phase_key_row` keep one, None, which means 5.
- **IMPLEMENTATION CHOICE — tests the prompt did not list:** the cache key holds the depth; an exit time is served only to the cosmology of its type; the depth is the only setting that depends on the cosmology.
- **IMPLEMENTATION CHOICE — a new script for Q1 to Q6.** It calls the functions of `plan-checks/third_cosmology.py` with the registered class in place of the stand-in, and adds Q1, Q2 and the explanation of Q3. The plan checks are unchanged.
- **IMPLEMENTATION CHOICE — `measure_eos.py` varies the degree by one either way of the tool's,** where it named 5 and 7. At degree 6 that is the same. Its output is a new file, and 01's stands.
- **IMPLEMENTATION CHOICE — the measured figures quoted in `test_qcd_consistent_eos.py`'s comments are construction 2's.** No limit changed.
- **Nothing to correct for §1.1 step 2:** no docstring stated the old degree.

## Verification performed

- **All eight roots pass**, 1800 tests, on the tree as committed apart from these records:

  | Root | Tests | The prompt's | New |
  |---|---|---|---|
  | AdaptiveLevin | 171 | 171 | |
  | Collocation | 26 | 26 | |
  | ComputeTargets | 864 | 861 | 3 |
  | CosmologyModels | 67 | 64 | 3 |
  | LiouvilleGreen | 156 | 156 | |
  | ObjectFactories | 304 | 295 | 9 |
  | RunDrivers | 137 | 137 | |
  | tools | 75 | 75 | |

  One test each in LiouvilleGreen and RunDrivers was skipped, as before. They ran seven at a time by module, `test_quadsource_integral` by test, the longest 6 minutes. **`AdaptiveLevin.tests.test_levin_chase_stop` failed to import in that run,** so its
  12 tests did not run there; the root was then run whole with CLAUDE.md's command, and its 171 pass. The module cannot be run alone, on `2fb9931ac` either (see the observations).
- **An earlier full run was stopped and is not counted.** It found the stand-ins above, and they were corrected while it ran.
- **Mutations.** Each was made in a copy of the tree, and only the named module was run there.

  | Test | Mutation | What failed |
  |---|---|---|
  | recovery | $h$ dropped from the fit | both functions, 0.086 and 0.14 against 1e-3 |
  | 1 | `eos_construction` out of the filter | the new construction is served the old row |
  | 1 | `T_z_representation` out of the filter | the new representation is served the old row |
  | 2 | take the first row | `MultipleResultsFound` not raised |
  | 2 | catch the database error | the caller gets another exception |
  | 3 | type 2 mapped to `QCD_Cosmology` | the exit time resolves to a cosmology without `eos_construction` |
  | 3 | the exit-time lookup ignores the type | all three types |
  | 4 | the filter ignores the cosmology | the row solved at 5 is served, for $T$ and for $G$ |
  | 4 | the settings ignore the cosmology | the declared depth, and test 5 |
  | 4 | the cache key ignores the cosmology | the cache key |
  | 5 | the junction at 5 | $T$ refused at numbers 11, 13 and 49. Number 0 and all of $G$ are accepted, and fail only on where the junction is |
  | 5 | the degree-6 file | $T$ refused at numbers 0, 11 and 13 |
  | 6 | the old `check_cosmology` | all three tests |
  | 7 | the entry dropped from the model list | the list |
  | golden | another class's digest changed in the golden file | the format-9 test and both golden comparisons |

- **Test 5 takes 6 s,** so all four $k$ are kept.
- **`build_qcd_consistent_eos.py --check` passes** on the new data file, 0.0 in $g_\rho$ and $g_s$. The download was 545,033 bytes with AUDIT's SHA-256. It is in a scratch directory, and none of its rows is in the diff.
- **Q1's first comparison reported 40 differences, all of them wall times.** The script flattened a named tuple before it looked at the field's name. It was corrected and both trees were measured again; the figure above is from that run.
- **The golden comparison** moves `QCD_Consistent_Cosmology` and `wavenumber_exit_time` alone. No old golden file changed.
- **No consumer assumes a break point.** Every call of `_cosmology_break_points` and `integration_break_points` in `main.py`, the readers, `ComputeTargets`, `Quadrature` and `RunDrivers` takes the list it is given, empty or not.
- `black --check` is clean on the code, the tests and this campaign's two measurement scripts.

## Observations not acted on

- **The spline of $dc_s^2/dz$ is too coarse at the crossover** for this cosmology (Q3). Opened as `[02-the-sound-speeds-slope-is-splined-too-coarsely-at-the-crossover]`. Nothing needs it better at today's tolerances.
- **`AdaptiveLevin.tests.test_levin_chase_stop` and `test_levin_cc_estimate` import each other,** so the first cannot be run by name; discovery imports the second first and passes. Opened as `[02-two-levin-test-modules-import-each-other]`.

## State handed to the next prompt

- **For 03: a middle variant may be refused by the exact phase,** as construction 1 was. Check each before relying on it, with `accept` in `measure_cosmology.py`. A variant declares its junction with `exact_phase_junction_efolds`; without
  it the depth is 5. The declared junctions are: `LambdaCDM` none, so 5; `QCD_Cosmology` none, so 5; `QCD_Consistent` 6. A variant that keeps `QCD_Cosmology`'s break points should keep 5, and record which depth it used.
- **For 03: two QCD cosmologies are compared to no better than 7e-8 in $T$** near $k = 3\times10^8$/Mpc, by Q3.
- **For 04: `tools/store_value_diff.py` refuses a store without the `QCD_Consistent_Cosmology` table.** Read the *before* stores with `--read` at the commit that wrote them, and then use `--compare`.
- **For 04: a full `main.py` run now builds three cosmologies.** `RunDrivers/scoped_pipeline_run.py --models` chooses; the new label is `QCD_Consistent`.
- **Raise `CONSTRUCTION_VERSION` with any new fit or formula.** The data file, the class and the key then agree, or the class refuses.
