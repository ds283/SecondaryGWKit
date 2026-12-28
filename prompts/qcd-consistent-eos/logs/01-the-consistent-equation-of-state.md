# Log 01 — the consistent equation of state

**Prompt:** [`01-the-consistent-equation-of-state.md`](../01-the-consistent-equation-of-state.md)
**Commit:** *"Add a consistent QCD equation of state"*
**Model:** Claude Opus 5.6
**Date:** 2026-12-28
**Result:** complete. `QCD_Consistent_EOS` exists, with its coefficients and the tool that fits them. Nothing uses it yet. No stop condition was met.

## Answers

All from [`measure_eos.py`](../measure_eos.py); its whole output is [`measure_eos.txt`](../measure_eos.txt). "The steps" are the table's own, at 0.1198, 134.8 and 145.0 GeV; "away" is more than 0.15 in $\ln T$ from them.

| # | Answer |
|---|---|
| Q1 | **Nothing else moved: 0 of 10,000 values differ in any bit** (2,000 temperatures, five functions, against an export of `a828d1d57`) |
| Q2 | **Yes.** Above 10 MeV, $d\rho = T\,ds$ to **7e-16** in $w$ and 4e-16 in $c_s^2$. Against differences of its own `G` and `Gs`, 1.6e-11 in `w`, 4.9e-10 in `cs2`, 1.2e-9 in `dlnGs_dlnT`. `wBackground` against its own $H$: **2.4e-7**; `QCD_Cosmology`: 0.034 |
| Q3 | Above 10 MeV: **1.9 %** in $g_\rho$ and 1.8 % in $g_s$, both near 25 GeV; **0.32** quoted errors; **0.0014** in $w$ away from the steps, 0.0025 at the one at 0.1198 GeV. Below: **7.7e-4** and 4.3e-4, **0.77** quoted errors, **5.0e-5** in $w$ |
| Q4 | $w$ to **2.1e-4** below 10 MeV, 0.0014 to 0.1 GeV, **0.027** at 0.2 GeV, 0.0035 above 1 GeV. $c_s^2$: the table below |
| Q5 | **$\delta = 0.1$.** Degree and knots move $w$ by up to **6.2e-4** and $c_s^2$ by up to **5.1e-3**, both at the QCD crossover. $\mu = 0.1$ moves $w$ by **1.8e-3** at 50 GeV |
| Q6 | **0.46 µs** for `G` and `Gs`, 0.86 `w`, 1.13 `cs2`, 0.56 `dlnGs_dlnT`, against 2.9, 4.4, 6.4, 10.6 and 10.5 for `QCD_EOS` |

**Q2.** The differences are five-point, step 1e-3 in $\ln T$, on 6,001 temperatures from $T_c$ to $10^7$ GeV. The disagreement in the slope of $g_s$ grows as the fourth power of the step (9.3e-8 at 3e-3, 1.1e-5 at
1e-2), so it is the check's own error. `wBackground` is compared where radiation dominates, $z = 10^7$ to $10^{19}$, step 2e-3 in $\ln(1+z)$. No break point of either kind is declared. $T(z)$ is splined to 9.2e-10
at worst, against 5.6e-10 for `QCD_Cosmology`.

**Q4.** Largest difference from Laine and Meyer, at the temperatures they tabulate:

| $T$ [GeV] | $w$ | $c_s^2$ | $1/(3 + d\ln g_s/d\ln T)$ against their $c_s^2$ |
|---|---|---|---|
| 1e-5 to 2e-3 | 2.1e-4 | **0.028** at 1.4e-4 | **3.7e-4** |
| 2e-3 to 0.01 | 8.5e-5 | 5.0e-4 | 1.3e-4 |
| 0.01 to 0.1 | 1.4e-3 | 2.3e-3 | the same |
| 0.1 to 1 | **0.027** at 0.200 | **0.064** at 0.190 | the same |
| 1 to 20 | 3.5e-3 | 4.0e-3 | the same |
| 20 to 300 | 2.9e-3 | 8.6e-3 at 157 | the same |
| above 300 | 9.1e-4 | 6.1e-4 | the same |

- **Below 2 MeV their $c_s^2$ is the other form of D2,** the photon and electron plasma's own. Ours in that form agrees with theirs to 3.7e-4. So the 0.028 is the user's choice between two definitions, not an error of the fit.
- **Between 0.1 and 1 GeV the two calculations differ.** That is a difference between the two papers' treatments of the crossover, not of our fit from its table (Q3), and it is over 40 times Q5's figure for $w$.

**Q5.** The ladder, exactly the prototype's. The limit is $10^{-3}$.

| $\delta$ | Halving it moves $w$ by | at [GeV] |
|---|---|---|
| 0.05 | 5.6e-4 | 0.179 |
| **0.1** | 6.2e-4 | 0.152 |
| 0.2 | 1.5e-3 | 0.156 |
| 0.4 | 6.2e-3 | 0.174 |

The largest move away from the steps when one choice changes:

| Change | $w$ | at [GeV] | $c_s^2$ | at [GeV] |
|---|---|---|---|---|
| degree 5 | 3.6e-4 | 0.101 | 2.1e-3 | 0.204 |
| degree 7 | 2.7e-4 | 0.193 | 1.8e-3 | 0.205 |
| knots shifted by half a spacing, above 20 MeV | 2.9e-4 | 0.174 | 2.0e-3 | 0.205 |
| the same, all of them | 2.9e-4 | 0.193 | 2.0e-3 | 0.205 |
| $\delta = 0.05$ | **6.2e-4** | 0.152 | **5.1e-3** | 0.256 |
| $\delta = 0.14$ | 3.1e-4 | 0.195 | 1.9e-3 | 0.208 |
| $\delta = 0.2$, which the rule rejects | 1.5e-3 | 0.156 | 4.9e-3 | 0.172 |
| $\mu = 0.01$ | 7.3e-4 | 54.2 | 8.5e-4 | 43.2 |
| $\mu = 0.1$ | **1.8e-3** | 50.0 | 2.4e-3 | 42.3 |
| $\nu = 3\times10^{-5}$ | 1.1e-4 | 0.029 | 2.6e-4 | 0.091 |
| $\nu = 3\times10^{-4}$ | 7.1e-5 | 0.0061 | 1.1e-4 | 0.0047 |

## What shipped

- **`tools/build_qcd_consistent_eos.py`.** Refuses any file whose SHA-256 is not AUDIT's before parsing it, runs the ladder, fits, and writes the data file. `--check` repeats all of that and compares. 1.7 s.
- **`CosmologyModels/GenericEOS/qcd_consistent_eos.json`,** 6.7 kB: the two splines, $T_c$ = 2.053e-5 GeV, the constants 3.3830836 and 3.9309363, the end of the range, 9.974e16 GeV, every setting, the address and SHA-256, and `"construction": 1`.
- **`QCD_Consistent_EOS`,** type number 2, from `QCD_CONSISTENT_EOS_IDENTIFIER`. 93 polynomial pieces. Least $w$ at the QCD crossover 0.2293 at 0.180 GeV, least $c_s^2$ 0.2138 at 0.163 GeV; at $e^\pm$ annihilation 0.3000 and 0.2977.
  $c_s^2$ never exceeds 1/3 by more than 1.1e-6.
- **`CosmologyModels/tests/test_qcd_consistent_eos.py`,** 17 tests.
- **[`measure_eos.py`](../measure_eos.py)** and its output, for the answers above.

## Deviations from the prompt

- **IMPLEMENTATION CHOICE — `QCD_Consistent_EOS(units, data_file=...)`.** The optional argument is how test 8 supplies a file with another construction number, and lets 03 measure a neighbouring knot spacing or weight with the shipped class. A
  store's key would not see it, and its docstring says so.
- **IMPLEMENTATION CHOICE — `--check` also compares the settings, the constants and the source,** exactly. The prompt asked for $g_\rho$ and $g_s$ only.
- **IMPLEMENTATION CHOICE — test 4's mutation is two.** A branch at 10 MeV that uses the right formula on each side is invisible, because the two agree there to rounding. So one mutation uses the base class's formulas below 10 MeV, and
  the other puts the table's own step of 1.7e-4 there. Only the second makes the continuity test fail at 10 MeV; the first fails five other tests.
- **IMPLEMENTATION CHOICE — four tests the prompt did not list:** the type number, that the file is read once, the rule that picks $\delta$, and that the committed settings are the tool's.
- **IMPLEMENTATION CHOICE — a measurement script and its output,** kept with the campaign as `perturbation-sound-speed` did.
- **IMPLEMENTATION CHOICE — Q5's knots are shifted twice,** above 20 MeV as the prototype did, and everywhere.

## Verification performed

- **All eight roots pass**, 1785 tests: AdaptiveLevin 171, Collocation 26, ComputeTargets 861, CosmologyModels 64 (47 before), LiouvilleGreen 156, ObjectFactories 295, RunDrivers 137, tools 75. Only `CosmologyModels`
  changed its count, by this commit's 17. One test each in LiouvilleGreen and RunDrivers was skipped, as before. They ran six at a time, `ComputeTargets` by module. `test_quadsource_integral` was still running alone after 11 minutes, so it was
  stopped and its 43 tests were run in a process each: 43 pass, the longest 6 minutes.
- **Mutations.** Each was made in a copy of the tree. Those marked † rebuilt the data file there.

  | Mutation | Tests that failed |
  |---|---|
  | none | none |
  | $h$ reaches 20 MeV † | 1 (3.4e-5 against 1e-13) |
  | the base class's `w` | 2, 3, 4 (the cold limit), 6, 7 |
  | the base class's `cs2` | 2, 3 |
  | the base class's `w` and `cs2` below 10 MeV only | 2, 3, 4 (the cold limit), 6, 7 |
  | the table's step at 10 MeV | 2, 4 (continuity, at 0.01 GeV), 7 |
  | $\nu$ removed † | 5 ($c_s^2$ = 0.33383 at 3.2 MeV) |
  | $\mu$ removed † | 6 ($w$ = 0.3163 at 50 GeV), 5 (0.33353 at 215 GeV) |
  | no limit above the table | 8 |
  | construction number not checked | 8 |
  | SHA-256 not checked | 9 (refused before parsing) |
  | $h$ dropped from the fit | 9 (recovery: 0.06 and 0.14 against 1e-3) |
  | the finest settled $\delta$, not the widest | the rule |

- **`--check` passes** on the committed file: 0.0 in $g_\rho$ and $g_s$, on the same machine.
- **Every figure of Q3 and Q5 is the prototype's** to the digits it prints. The tool shares no code with it.
- The download was 545,033 bytes with AUDIT's SHA-256. It is in a scratch directory, not in the commit. The only values of the table in the diff are $T_c$, the two constants and the end of the range.
- `black --check` is clean on `CosmologyModels`, `tools` and the script.

## Observations not acted on

- **$\mu = 0.1$ takes $c_s^2$ to 1.0e-4 above 1/3,** past test 5's limit of 5e-5. If 03 uses it as its neighbouring weight, that is expected; 0.05 or 0.01 stay inside.
- The table ends at 9.974e16 GeV, not at $10^{17}$ as AUDIT rounds it. The class raises just above it.

## State handed to the next prompt

- **02's wrapper is** `LambdaCDM_GenericEOS.__init__(self, store_id, QCD_Consistent_EOS(units), units, params, max_z=max_z)`, as `_QCDConsistentCosmology` in the new test file does. It works with `LambdaCDM_GenericEOS` unchanged.
- **The key needs `CONSTRUCTION_VERSION`,** from `CosmologyModels.GenericEOS.QCD_Consistent_EOS`. The class refuses a data file with another number, so the constant and the file cannot disagree. **Raise it with any new fit or formula.**
- **Do not pass `data_file` in the wrapper:** the key would not record it.
- **It declares no break points,** so $T(z)$ is one unsegmented spline, and any test or consumer that expects a QCD cosmology to have some must not be given this one unread.
- **It raises `ValueError` above 9.974e16 GeV,** where `QCD_EOS` returns 106.75. The default `max_z` of $10^{20}$ needs about $8\times10^6$ GeV.
- With Planck2018 the cosmology's name is 141 characters, inside the 256 of the `name` column that `QCD_Cosmology`'s factory uses.
- For 03: Q5 is the construction's uncertainty, and `tool.fit(table, *tool.standard_knots(table, delta), mu=...)` gives any variant.
