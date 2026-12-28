# Prompt 02a — exact derivatives on `QCD_Consistent`

**Campaign:** [`README.md`](README.md) · **Board item:** **E3a** · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-28, at `8c5abc80a`, on the user's word that day (README §6 **D10**). Nothing is left to confirm before dispatch.
**Where it runs:** the laptop, in a worktree of its own (symlink the venv). No Ray, no production store, no lock.
**Changes production:** yes, `QCD_Consistent` only: its derivatives, its source grid, and so its $T$ and $G$. No value of `LambdaCDM` or `QCD_Cosmology` may move. **Commits:** one.
**Closes:** `[02-the-sound-speeds-slope-is-splined-too-coarsely-at-the-crossover]`.
**Comes before 03,** whose chain of variants ends on this cosmology. **Recommended model:** Opus.

---

## 0. What writing this prompt found

The plan check is [`plan-checks/exact_derivatives.py`](plan-checks/exact_derivatives.py), with its output in [`exact_derivatives.txt`](plan-checks/exact_derivatives.txt). It puts the derivatives of §1 on a subclass of the shipped cosmology and runs prompt 02's
measurements on it. It is not to be imported by production or by a test.

1. **The derivatives need no fit.** `BackgroundModel` takes five from splines: `d_lnH_dz`, `d2_lnH_dz2`, `d3_lnH_dz3`, `d_wPerturbations_dz` and `d2_wPerturbations_dz2`. On this cosmology all five follow from $w$, $c_s^2$ and the first two slopes of $c_s^2$ in $\ln T$, because its
   $H$ and its $w$ are consistent. The equation of state is polynomials, so those slopes are exact.
2. **`BackgroundModel` and `main.py` already use a cosmology's own derivative where it has one,** as on `LambdaCDM`. Neither needs a change.
3. **$T$ then meets its equation** to 3.0e-10 of the envelope or better at all five $k$, where it was 7.0e-8 at $3\times10^8$/Mpc. Most of what is left is the check's own tolerance: tightened from 1e-11 to 1e-13, it gives 3.4e-11 there.
4. **The source grid changes, from 2011 nodes to 1828, and that is a gain in accuracy, not a loss.** `main.py` sets the grid's density before there is a background, and differences $H$ and $c_s^2$ at a step of 1e-4 in $\ln(1+z)$ where the cosmology gives no derivative.
   The density needs three more derivatives of the result, so it follows the noise. On today's cosmology the count depends on that step, and at 1e-2 the grid is the exact one, digest and all:

   | Difference step | 3e-5 | **1e-4, today's** | 1e-3 | 1e-2 | none: exact |
   |---|---|---|---|---|---|
   | `QCD_Consistent` | 2577 | **2011** | 1835 | 1828 | 1828 |
   | `QCD_Cosmology` | 2603 | **2034** | 1843 | 1862 | — |

   `QCD_Cosmology`'s grid has the same noise. **It is not touched here,** because its values may not move: `[02a-the-qcd-source-grid-follows-differencing-noise]`.
5. **The junction stays at 6 e-folds (D9).** With exact derivatives and the junction at 5, $T$ is refused at 6 of 50 $k$, as it was without them.
6. **They must not go on the base class.** `QCD_Cosmology` would inherit them and move. They would also be wrong there: its $H$ does not satisfy $\rho' = 3(1+w)\rho$ with its own $w$.

---

## 1. What to build

Write $' = d/d\ln T$ and $u = \ln(1+z)$, and $r = d\ln g_\rho/d\ln T$, $q = d\ln g_s/d\ln T$, $A = 4 + r$, $B = 3 + q$.

### 1.1 The equation of state

One new method of `QCD_Consistent_EOS` returns the first two slopes of $c_s^2$ in $\ln T$. With $a = r'/A$, $b = q'/B$ and $L = a - b$, which is $d\ln(1+w)/d\ln T$:

$$1 + w = \frac{A}{B}, \qquad c_s^2 = w + \frac{L}{B}, \qquad (c_s^2)' = (1+w)L + \frac{L' - Lb}{B},$$
$$(c_s^2)'' = (1+w)(L^2 + L') + \frac{1}{B}\left[L'' - 2L'b - L\,\frac{q''}{B} + 2Lb^2\right],$$

where $L'$ and $L''$ follow from $a' = r''/A - a^2$ and $a'' = r'''/A - 3a\,r''/A + 2a^3$, and the same for $b$ with $q$ and $B$. $r'''$ holds the fourth derivative of $g_\rho$, which is continuous at degree 8. Below $T_c$ both slopes are zero.

### 1.2 The cosmology

Five methods of `QCD_Consistent_Cosmology`, with the names of §0 item 1. Entropy conservation gives $d\ln T/du = 3/B$, and so $dc_s^2/du = (c_s^2)'\,3/B$. With $\rho_r$ and $\rho_m$ from `_rho_fluid` and $\rho$ the total with $\Lambda$,

$$\frac{d\rho}{du} = 3\left[(1+w)\rho_r + \rho_m\right], \qquad \frac{d^2\rho}{du^2} = 9\left[(1+w)(1+c_s^2)\rho_r + \rho_m\right],$$
$$\frac{d^3\rho}{du^3} = 27\left[(1+w)(1+c_s^2)^2\rho_r + \rho_m\right] + 9(1+w)\,\frac{dc_s^2}{du}\,\rho_r,$$

and $\ln H = \tfrac12\ln\rho$ plus a constant. `wPerturbations` is $c_s^2 R$ with $R = \rho_r/(\rho_r+\rho_m)$ and $dR/du = 3wR(1-R)$: **differentiate the weight too.** Then turn derivatives in $u$ into derivatives in $z$.

- Put them on `QCD_Consistent_Cosmology`, not on `LambdaCDM_GenericEOS` (§0 item 6), with a short comment there that says why.
- Do not change `BackgroundModel` or `main.py`.
- Each call in the plan check works out all five and takes 11 µs, and one $k$ takes about twice as long to solve as today. Work out only what a method returns, if that keeps the code as plain.

### 1.3 The version

`CONSTRUCTION_VERSION = 3`, with a line in its table: the coefficients of 2, and exact derivatives. The key must change, because every stored background, $T$ and $G$ does. Rebuild the data file with the tool, from the paper's table: the download, its SHA-256
and "do not commit it" are as in [01](01-the-consistent-equation-of-state.md) §1.1. **The file may differ from 2's in `"construction"` alone.** The fixture row in `StoreFixtures/real_store_fixtures.py` holds a literal 2 and stays, so no golden file changes.

### 1.4 Tests

Each is seen to fail on its mutation, made in a scratch copy.

| # | Test | Mutation |
|---|---|---|
| 1 | The two slopes of $c_s^2$ against five-point differences of `cs2`, from below $T_c$ to $10^7$ GeV | drop the term $L\,q''/B$ |
| 2 | Each of the five derivatives against five-point differences of the function below it, for $z$ from 0.1 to $10^{19}$. The band below $z = 10^4$ is needed: only there do matter and $\Lambda$ count | leave out $dR/du$; put $1+w$ for $1+c_s^2$ in $d^2\rho/du^2$; one sign in the change from $u$ to $z$ |
| 3 | `BackgroundModel`'s functions return the cosmology's own five, and its stored values are theirs at the nodes | rename one method |
| 4 | `QCD_Cosmology` and `LambdaCDM_GenericEOS` have none of the five | move them to the base class |
| 5 | $T$ on the exact phase meets its own equation at $k = 3\times10^8$/Mpc, to 1e-9 of the envelope | hide `d_wPerturbations_dz` (7.0e-8) |

The first derivative of $\ln H$ agrees only to 1.8e-8 between $z = 10^{11}$ and $10^{14}$, whatever the step. That is the slope of $T(z)$'s spline inside `Hubble`, not an error of the formula. Set test 2's limits by band, from the plan check.

---

## 2. Questions this prompt must answer

The log opens with these answers, each a number. Use [`measure_cosmology.py`](measure_cosmology.py); its output goes to a new file, and prompt 02's stands. In its "Where the difference comes from", "splined" now means the shipped derivatives.

| # | Question | How | Prediction |
|---|---|---|---|
| Q1 | Did either old cosmology move? | `dump` on the parent commit and on this one, then `compare` | no difference |
| Q2 | Are the derivatives right? | Test 2's comparison, over five bands of $z$, at steps 1e-2, 3e-3 and 1e-3 | they converge as the fourth power of the step until rounding, or to 1.8e-8 for the first derivative of $\ln H$ |
| Q3 | Is it still accepted everywhere? | 02's Q2 | 0 of 198; 4; 1.2e2 |
| Q4 | Does $T$ meet its equation? | 02's Q3, at five $k$; and with the check at 1e-13 at two | up to **3.0e-10**; at 1e-13, 3.4e-11 at $3\times10^8$ and 1.7e-12 at $2.449\times10^7$ |
| Q5 | What grid does it get? | 02's Q4 | **1828** nodes, `5d7caae3`, 0 guarded, least separation 7.6e-3 |
| Q6 | **Is the smaller grid fine enough?** | The phases of $T$ and $G$ as a consumer reads them half-way between nodes, against the exact phase solved there; at five $k$, on this grid and on the 2011-node one | not measured. The grid is designed for 1e-6 rad |
| Q7 | Are the tables and $T$'s start as good? | 02's Q5 and Q6 | `cs_tau` 8.0e-13 and 1.1e-9 rad; `tau` 6.1e-13 and 2.1e-9 rad; `friction_F` 2.7e-12 and 2.7e-14; start 2.5e-6 and 2.5e-6 |
| Q8 | How far did $T$ and $G$ move from construction 2? | The same $k$, on one grid, in units of the envelope, to $z = 0.1$ | 6.8e-8 in $T$ and 1.0e-9 in $G$ at $3\times10^8$ |

---

## 3. Acceptance

1. All eight test roots pass, at no lower a count than before: AdaptiveLevin 171, Collocation 26, ComputeTargets 864, CosmologyModels 67, LiouvilleGreen 156, ObjectFactories 304, RunDrivers 137, tools 75. Run them concurrently, `ComputeTargets` split by module and
   `test_quadsource_integral` by test. Run `AdaptiveLevin` whole: `[02-two-levin-test-modules-import-each-other]`.
2. Q1 finds **no** difference, and Q3 finds **no** refusal.
3. Every new test was seen to fail on its mutation.
4. The data file differs from construction 2's in one number, and `build_qcd_consistent_eos.py --check` passes.
5. No golden file changes.
6. Q4, Q7 and Q8 are within a factor of 1.5 of the predictions, or the difference is explained. Q5 is as predicted, or the difference is explained.
7. `black --check` is clean. The table's rows are not in the diff.

## 4. Stop and ask if

- Q1 finds any difference, or Q3 any refusal;
- Q6 finds the phase between nodes off by more than 1e-6 rad on the new grid;
- a golden file would have to change;
- anything needs a change in `BackgroundModel`, `main.py`, `datastorekit`, `raypoolkit`, `Collocation` or `QCD_EOS`, or a looser tolerance anywhere.

## 5. The log and the commit

`logs/02a-exact-derivatives.md`, in README §4's format, with the answers to Q1 to Q8 first. The commit holds the code, the data file, the tests, the new measurement file, the log and the records: the board (E3a, the row for 02a, and the closed issue moved to §4), README §3's row,
`prompts/INDEX.md`, and `docs/OPEN_ISSUES.md` with its row deleted and the count corrected. AUDIT gets a new subsection; what it says of constructions 1 and 2 stays. Do not push.

**Hand to 03,** in the log's last section: a variant whose $c_s^2$ or $w$ is not `QCD_Consistent_EOS`'s own must not inherit these derivatives, because they would describe another cosmology. The plasma's $c_s^2$ below 10 MeV (D2) is one. Such a variant is splined, as
`QCD_Cosmology` is, and 03 then says so beside its numbers.
