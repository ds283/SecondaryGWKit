# Log 02a — exact derivatives on `QCD_Consistent`

**Prompt:** [`02a-exact-derivatives.md`](../02a-exact-derivatives.md)
**Commit:** *"Give the consistent cosmology exact derivatives"*
**Model:** Claude Opus 5.6
**Date:** 2026-12-28
**Result:** complete. `QCD_Consistent_Cosmology` gives its own five derivatives, and $T$ meets its equation to 3.0e-10 of the envelope at worst. Neither old cosmology moved, the exact phase refuses nothing, and the smaller source grid is fine enough. No stop condition was met.

## Answers

Q1, Q3, Q4, Q5 and Q7 are from [`measure_cosmology.py`](../measure_cosmology.py), unchanged, with its output in [`measure_cosmology_02a.txt`](../measure_cosmology_02a.txt). Q2, Q6 and Q8 are from
[`measure_derivatives.py`](../measure_derivatives.py), which is new, with its output in [`measure_derivatives.txt`](../measure_derivatives.txt).

| # | Answer | Prediction |
|---|---|---|
| Q1 | **Neither moved: 0 of 676,784 values differ in any bit**, against an export of `fef8c57ef` | no difference |
| Q2 | **They are right.** The differences converge as the fourth power of the step until rounding. At a step of 1e-3 the worst of the five derivatives is off by 2.4e-11, 1.1e-11, 9.8e-11, **1.8e-8** and 3.3e-10 in the five bands of $z$, lowest first | fourth power until rounding, or 1.8e-8 |
| Q3 | **0 of 198 refused.** Deepest bisection **4**, largest condition number **1.2e2** | 0 of 198; 4; 1.2e2 |
| Q4 | Up to **3.0e-10** of the envelope at five $k$. With the check at 1e-13: **3.4e-11** at $3\times10^8$ and **1.7e-12** at $2.449\times10^7$ | the same |
| Q5 | **1828** nodes, `5d7caae3`, **0** guarded, least separation **7.6e-3** | the same |
| Q6 | **Yes.** The largest error in a phase between nodes is **1.5e-7 rad**, in $T$ at $3\times10^8$. On the 2011-node grid it is **1.5e-7 rad** too | not measured; designed for 1e-6 rad |
| Q7 | `cs_tau` **8.0e-13** and **1.1e-9 rad**; `tau` **6.1e-13** and **2.1e-9 rad**; `friction_F` **2.7e-12** and **2.7e-14**; start **2.5e-6** and **2.5e-6** | the same |
| Q8 | **6.8e-8** in $T$ and **1.0e-9** in $G$ at $3\times10^8$, the largest of five $k$ | 6.8e-8 and 1.0e-9 |

**Q2.** The 1.8e-8 is the first derivative of $\ln H$ between $z = 10^{11}$ and $10^{14}$, and does not fall below a step of 3e-3. It is the slope of $T(z)$'s spline inside `Hubble`, as the prompt says. The second derivative of $c_s^2$ reaches 1.5e-8 in the same band,
and still falls as the fourth power there.

**Q4, by $k$.** From $10^5$ to $3\times10^8$: 2.7e-10, 2.8e-10, 2.7e-10, 3.0e-10 and 2.5e-10. On construction 2 they were 1.0e-9, 7.6e-10, 5.9e-10, 7.2e-10 and 7.0e-8.

**Q6, by $k$.** Largest error in rad half-way between nodes. Both grids are read with the exact derivatives, so that only the nodes differ:

| $k$ [1/Mpc] | $10^5$ | $10^6$ | $2\times10^6$ | $2.449\times10^7$ | $3\times10^8$ |
|---|---|---|---|---|---|
| $T$, 1828 nodes | 5.5e-10 | 1.9e-10 | 5.7e-11 | **7.4e-9** | 1.5e-7 |
| $T$, 2011 nodes | 5.5e-10 | 7.5e-11 | 4.0e-11 | 1.1e-9 | 1.5e-7 |
| $G$, 1828 nodes | 1.9e-11 | 1.9e-10 | 3.4e-10 | 6.7e-10 | 3.6e-11 |
| $G$, 2011 nodes | 1.7e-11 | 1.4e-10 | 2.7e-10 | 5.6e-10 | 4.0e-11 |

- **Where the smaller grid is worse:** in $T$ by a factor of 6.7 at $2.449\times10^7$, at $z = 4.7\times10^{11}$ (0.07 GeV), just below the hand-over; by 2.5 at $10^6$ and 1.4 at $2\times10^6$. In $G$ by at most 1.4. Every one of these is below 1e-8 rad.
- **What is compared.** A consumer reads the phase as $k$ times a table, the same call at the same redshift on either side, plus a cubic spline of the stored remainder. The spline is all that the nodes decide, so the remainder is what is compared: the consumer's own
  `PrimitivePhase` against the shipped payload solved at that redshift. Subtracting whole phases would have added the rounding of $k\tau$, about 1e-6 rad at the largest $k$, on either grid.
- **$G$ is read in its source redshift,** at a response of $z = 0.1$, as `GkSourcePolicyData` does. The rows are the worse of two parts: sources from 3 e-folds inside the horizon down, and sources above, up to the top of the grid.
- **What else a consumer splines there,** which has no limit in the prompt. New grid first, then 2011 nodes, largest of five $k$: $\ln$ of $T$'s amplitude 3.9e-7 and 3.4e-7; $\ln$ of $G$'s 9.6e-9 and 8.4e-9; $T$ itself above its hand-over 5.1e-7 and 5.1e-7. The largest
  factors are 7.5 in $T$'s amplitude at $2.449\times10^7$ (1.5e-8 against 2.0e-9) and 2.1 in $T$ at $10^6$ (4.2e-7 against 2.0e-7).

**Q8.** Both on construction 2's 2011 nodes, to $z = 0.1$, and with construction 2's hand-over. With each its own hand-over, $T$ moves by 6.5e-8 at $3\times10^8$ and by 3.4e-9 to 3.7e-8 at the other four. That comes from the numeric solve before it: with one hand-over those
four move by at most 3.3e-10. $G$ moves by at most 1.6e-10 at them.

## What shipped

- **`QCD_Consistent_EOS.cs2_slopes`,** the first two slopes of $c_s^2$ in $\ln T$, and `d2lnGs_dlnT2`.
- **Five methods of `QCD_Consistent_Cosmology`:** `d_lnH_dz`, `d2_lnH_dz2`, `d3_lnH_dz3`, `d_wPerturbations_dz` and `d2_wPerturbations_dz2`, with a comment that says why they are not on the base class. Each works out only the orders it needs, in 5 to 11 µs a call.
- **`CONSTRUCTION_VERSION = 3`,** and the data file, rebuilt from the paper's table. It differs from 2's in `"construction"` alone.
- **Five new tests,** three in `test_qcd_consistent_eos.py` and two in `test_exact_phase_consistent_qcd.py`.

## Deviations from the prompt

- **STRUCTURALLY REQUIRED — a second new method on the equation of state,** `d2lnGs_dlnT2`, where §1.1 asks for one. `d2_wPerturbations_dz2` needs $d^2\ln T/du^2$, which holds the second slope of $\ln g_s$. §1.2 does not write that term out. Test 1 covers it, with a mutation of its own.
- **IMPLEMENTATION CHOICE — a new script for Q2, Q6 and Q8.** `measure_cosmology.py` does not answer them, and prompt 02's output belongs to it as it stands.
- **IMPLEMENTATION CHOICE — Q6 compares the spline's part of the phase,** for the reason given above. It adds the amplitudes, and $T$ above its hand-over.
- **IMPLEMENTATION CHOICE — test 5 starts $T$ from $T = 1$, $dT/dz = 0$ at 3.3 e-folds inside,** and not from production's numeric solve. The equation is linear, so any start tests the phase. Its mutation then gives 2.4e-7, where the prompt expects 7.0e-8 from production's start.
- **IMPLEMENTATION CHOICE — a test class renamed:** `TestAcceptedAtProductionWavenumbers` is now `TestOnProductionsGrid`, because two more tests share its background.

## Verification performed

- **All eight roots pass**, 1805 tests, on the tree as committed apart from these records and the measurement script:

  | Root | Tests | The prompt's | New |
  |---|---|---|---|
  | AdaptiveLevin | 171 | 171 | |
  | Collocation | 26 | 26 | |
  | ComputeTargets | 866 | 864 | 2 |
  | CosmologyModels | 70 | 67 | 3 |
  | LiouvilleGreen | 156 | 156 | |
  | ObjectFactories | 304 | 304 | |
  | RunDrivers | 137 | 137 | |
  | tools | 75 | 75 | |

  One test each in LiouvilleGreen and RunDrivers was skipped, as before. They ran six at a time, `ComputeTargets` by module, `test_quadsource_integral` by test, and `AdaptiveLevin` whole; the longest took 6.5 minutes.
- **Mutations.** Each was made in a copy of the tree of its own, and the test named was run there. A copy without a mutation passes both modules.

  | Test | Mutation | What failed |
  |---|---|---|
  | 1 | $L\,q''/B$ dropped | the second slope, by 0.31 against 1e-7 |
  | 1 | the square dropped from $d^2\ln g_s/d(\ln T)^2$ | that slope, by 2.8 |
  | 2 | $dR/du = 0$ | both derivatives of `wPerturbations`, 0.083 at $z = 3410$ |
  | 2 | $1+w$ for $1+c_s^2$ | the second and third of $\ln H$, 0.20 and 1.4, in every band above $z = 10^4$ |
  | 2 | the sign in $u$ to $z$, in each of the three methods that have one | that derivative in every band; for the second of $\ln H$ the third too, as it is differenced from it |
  | 3 | each of the five renamed, one at a time | that name, each time: the model holds a spline |
  | 4 | the methods moved to the base class | all ten: five names on two classes |
  | 5 | `d_wPerturbations_dz` hidden | 2.4e-7 of the envelope against 1e-9 |

- **Test limits** are about 5 times what was measured, band by band. Test 5 measures 1.3e-10 against 1e-9.
- **An independent check of the code:** at 4,002 redshifts from $-0.15$ to $10^{20}$ the five methods agree with the plan check's own formulas to 5.8e-14 or better, times $(1+z)$ to their order.
- **`build_qcd_consistent_eos.py --check` passes** on the new data file, 0.0 in $g_\rho$ and $g_s$. The download was 545,033 bytes with AUDIT's SHA-256. It is in a scratch directory, and none of its rows is in the diff.
- **No golden file changed,** and the fixture row's literal 2 stands.
- **Construction 2 was reproduced for Q6 and Q8** by hiding the five from the shipped class. Its grid has 2011 nodes, as prompt 02 found.
- **Q6's first run is not the one recorded.** For $T$ above its hand-over it also read the two intervals below the switch node, which no consumer reads there, and gave 3.3e-6. The phases did not change.
- `black --check` is clean on the code, the tests and the new script.

## Observations not acted on

- None that is new. `QCD_Cosmology`'s source grid still follows differencing noise, as `[02a-the-qcd-source-grid-follows-differencing-noise]` says.

## State handed to the next prompt

- **For 03: a variant whose $c_s^2$ or $w$ is not `QCD_Consistent_EOS`'s own must not inherit these derivatives.** They would describe another cosmology. The plasma's $c_s^2$ below 10 MeV (D2) is one. Such a variant is splined, as `QCD_Cosmology` is, and 03 says so beside its
  numbers. A subclass hides them with a property that raises `AttributeError`, as `classes()` in `measure_derivatives.py` does; `hasattr`, which `BackgroundModel` and `main.py` ask, is then false.
- **For 03: splined and exact derivatives differ by up to 6.8e-8 in $T$** near $k = 3\times10^8$/Mpc. A step of the chain that goes from one to the other carries that, and a change of source grid.
- **For 03: `QCD_Consistent` can now be trusted to 3e-10 in $T$,** and `QCD_Cosmology` to 2.1e-9 (Q4).
- **For 04: nothing changes.** `LambdaCDM` and `QCD_Cosmology` are as they were, and no store holds construction 2.
