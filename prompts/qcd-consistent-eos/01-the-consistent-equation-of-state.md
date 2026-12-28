# Prompt 01 — the consistent equation of state

**Campaign:** [`README.md`](README.md) · **Board items:** **E1**, **E2** · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-28, at `0212d5e5f`. **Decided:** README §6 D1 (the paper's table) and D2 ($dp/d\rho$ of all the radiation). Nothing is left to confirm before dispatch.
**Where it runs:** the laptop, in a worktree of its own (symlink the venv). No Ray, no store, no lock.
**Changes production:** it adds two files and a data file, and one line to `model_ids.py`. Nothing uses them until 02. **Commits:** one.
**Closes:** nothing.
**Recommended model:** Opus.

---

## 0. What writing this prompt found

Read [`AUDIT.md`](AUDIT.md) §3 to §5 and §7 first. A prototype exists: [`plan-checks/prototype_eos.py`](plan-checks/prototype_eos.py) is the fit,
[`prototype_knots.py`](plan-checks/prototype_knots.py) varies it, and [`prototype_cosmology.py`](plan-checks/prototype_cosmology.py) runs it inside `LambdaCDM_GenericEOS`. Take the
**method** from it. It is scratch code, and is not to be imported or moved.

1. **The real cosmology class takes it with no change.** It has no break points, its `wBackground` equals the $w$ its $H$ implies to 2.9e-7, and its $T(z)$ spline is as good as `QCD_Cosmology`'s
   (9.2e-10 against 5.6e-10 at worst).
2. **Fitting $g_\rho$ and $g_s$ alone is not enough, above 10 MeV or below.** The table steps by 1.7e-4 in $g_\rho$ at 10 MeV, where its treatment changes, and the fit turns that into a wiggle of up
   to 4e-4 in $w$ and a $c_s^2$ above 1/3. Also fitting the $w$ that energy conservation implies removes both (§1.1 step 5, third row).
3. **Finer knots are not better.** Below a spacing of 0.1 the fit follows the table's own interpolation noise: the turning points of $c_s^2$ go from 9 to 31.

---

## 1. What to build

### 1.1 The build tool: `tools/build_qcd_consistent_eos.py`

`build_qcd_consistent_eos.py TABLE [--output PATH] [--check]`. `TABLE` is the paper's `standardmodel2018.dat`. The user agreed on 2026-12-28 to downloading it from the address in AUDIT.
Fetch it into a new, empty scratch directory. **Do not commit it** (D3), and do not copy its rows into a test or a log beyond a handful of values.

1. **Refuse any file whose SHA-256 is not AUDIT's,** before parsing it.
2. **Variable** $x = \ln(T/{\rm GeV})$, prime $= d/dx$. **Unknowns:** a degree-6 spline $g_p(x)$, and a degree-6 spline $h(x)$ made only of B-splines whose support ends at or below 10 MeV, so that $h$ and its first five
   derivatives vanish there. Then
   $$g_\rho = g_p + \tfrac13 g_p', \qquad g_s = g_p + \tfrac14 g_p' + h.$$
3. **Exactly constant when cold.** Let $T_c$ be the last row that still holds the table's first values, $g_\rho = 3.3830836$ and $g_s = 3.9309363$ (20.5 keV). Hold fixed every coefficient whose B-spline is non-zero at $T_c$, so that
   both functions are constant there with all their derivatives.
4. **Knot spacing in $x$:** 0.25 from $T_c$ to 0.8 MeV; 0.35 to 20 MeV; 0.4 to 80 MeV; $\delta$ to 0.5 GeV; 0.4 to 20 GeV; $2\delta$ to 400 GeV; 0.6 to $10^4$ GeV; 2.5 to the end of the table. $h$ uses 0.25 to 0.8 MeV and 0.35 to 10 MeV.
5. **Linear least squares,** over the table's rows from $T_c$ up, on residuals divided by these tolerances:

   | Rows | Quantity | Tolerance |
   |---|---|---|
   | all | $g_\rho$; $g_s$ | the table's quoted error of each |
   | above 10 MeV | $g_p' = 12(g_\rho - g_s)$ | $\mu g_\rho$, $\mu = 0.03$ (D7) |
   | below 10 MeV | $g_\rho'/g_\rho^{\rm t} - (1 + w^{\rm t})\,g_s'/g_s^{\rm t} = 3(1 + w^{\rm t}) - 4$ | $3\nu$, $\nu = 10^{-4}$, which is $\nu$ in $w$ |

   A superscript t is the table's value, and $w^{\rm t} = (4 + g_\rho'/g_\rho)/(3 + g_s'/g_s) - 1$ is differenced from its rows, **one-sided at 10 MeV**.
6. **Choose $\delta$ by this rule, not by eye.** On the ladder 0.05, 0.1, 0.2, 0.4, take the widest $\delta$ for which halving it moves $w$ by less than $10^{-3}$ everywhere above 10 MeV, except within 0.15 in $x$ of the table's steps
   at 0.1198, 134.8 and 145.0 GeV. The limit is a thirtieth of the defect being repaired (0.032), and below the 1.4e-3 by which the fit departs from the table's own $w$. **The prototype gives 0.1:** the moves are 5.6e-4, 6.2e-4, 1.5e-3 and 6.2e-3. The tool prints the ladder.
7. **Write** `CosmologyModels/GenericEOS/qcd_consistent_eos.json`: the knots and coefficients of $g_p$ and $h$ at full precision, $T_c$ and the two constants, the ends of the range, every setting above, the table's address and SHA-256, and
   `"construction": 1`. `--check` refits and compares with the committed file to $10^{-9}$ relative in $g_\rho$ and $g_s$, and writes nothing.

### 1.2 The class: `CosmologyModels/GenericEOS/QCD_Consistent_EOS.py`

`QCD_Consistent_EOS(GenericEOSBase)`, with type number 2 from a new `QCD_CONSISTENT_EOS_IDENTIFIER` in `CosmologyModels/model_ids.py`.

1. **It reads the data file once per process,** and fails clearly if it is missing or its `construction` is not the class's `CONSTRUCTION_VERSION`. 02 puts that number in the store's key.
2. **`G`, `Gs`, `dlnGs_dlnT`** come from the two splines. **`w` and `cs2` override the base class,** whose formulas are false below 10 MeV:
   $$w = \frac{4 + g_\rho'/g_\rho}{3 + g_s'/g_s} - 1, \qquad c_s^2 = w + \frac{w'}{4 + g_\rho'/g_\rho}.$$
   Every derivative is analytic. There is one formula for the whole range: **no branch at 10 MeV.**
3. **Below $T_c$** return the two constants, a slope of exactly 0, and exactly `1.0 / 3.0` for `w` and `cs2`.
4. **Above the table's last temperature raise,** naming $T$ and the limit. `QCD_EOS` returns 106.75 there, which is a jump. $z = 10^{20}$ needs about $8\times10^6$ GeV and the table ends at $10^{17}$.
5. **It declares no break points and no discontinuities,** by inheriting the base's empty tuples.
6. **Speed.** `G` and `Gs` are called at every evaluation of $H$. Do not call scipy per point: turn both into one polynomial per knot interval when the file is read, and use `bisect` and Horner's rule. The prototype takes 1.0 µs for `G`
   and 2.1 µs for `cs2`, against 3.8 and 13 µs for `QCD_EOS`.
7. **Comments at the code, short, each naming its source:** why one pressure function; why the implied $w$ and $g_\rho - g_s$ are fitted as well (AUDIT §4, §7); why `w` and `cs2` are not the base class's; that $c_s^2$ is $dp/d\rho$ of all the radiation as one fluid by
   the user's decision (D2), and is not exact once neutrinos stream freely; and that `QCD_EOS` is kept as it is for comparison with published work.

### 1.3 Tests

`CosmologyModels/tests/test_qcd_consistent_eos.py`, with no table, no Ray and no store. Each is seen to fail on its mutation, made in a scratch copy.

| # | Test | Mutation |
|---|---|---|
| 1 | $d\rho = T\,ds$ above 10 MeV: `w` equals $4g_s/3g_\rho - 1$ and `cs2` equals $1/(3 + d\ln g_s/d\ln T)$, to 1e-13 | let $h$ reach 20 MeV |
| 2 | Energy conservation everywhere: `w`, `cs2` and `dlnGs_dlnT` against five-point differences of the class's own `G` and `Gs`, from $T_c$ to $10^7$ GeV | the base class's `w` |
| 3 | Below 10 MeV the base class's two formulas are **wrong**: at 0.16 MeV `w` is near 0.300 and theirs near 0.403 | the same |
| 4 | Exact constants, zero slope and exact 1/3 below $T_c$; continuous across $T_c$, across 10 MeV and at every knot, in `G`, `Gs`, `w` and `cs2` | a branch at 10 MeV |
| 5 | `cs2` positive and at most $1/3 + 5\times10^{-5}$ from today to $10^7$ GeV | $\nu$ removed from the fit |
| 6 | Independent values: Laine and Meyer's $w$ at 0.1 MeV (0.31064), 0.16 MeV (0.29980) and 2 MeV (0.33236) to 5e-4, and near 50 GeV (0.3211) to 3e-3 | $\mu$ removed from the fit |
| 7 | Inside `LambdaCDM_GenericEOS`, with a stand-in for the wrapper 02 will write: no break points of either kind, and `wBackground` equal to the $w$ from differences of `Hubble` at radiation-dominated $z$ | the base class's `w` |
| 8 | It raises above the table's end, and on a data file with another construction number | — |
| 9 | The tool: a file with the wrong SHA-256 is refused before it is parsed; and a synthetic table made from a known smooth $g_p$ and $h$ is recovered | drop the $h$ term |

---

## 2. Questions this prompt must answer

The log opens with these answers, each a number.

| # | Question | How | The prototype |
|---|---|---|---|
| Q1 | Did anything else move? | `QCD_EOS`'s `G`, `Gs`, `w`, `cs2` and `dlnGs_dlnT` bit for bit on 2,000 temperatures, against the parent commit | — |
| Q2 | Is it consistent? | The largest residual of tests 1 and 2, and of `wBackground` against $H$ | 4e-16; 2.9e-7 |
| Q3 | How close is it to the table? | The largest departure in $g_\rho$ and $g_s$, relative and in quoted errors, above and below 10 MeV; and in $w$, away from the three steps | above: 1.9 %, 0.32 errors, 0.0014 in $w$; below: 7.7e-4, 0.77 errors, 5.0e-5 in $w$ |
| Q4 | How close is it to an independent calculation? | $w$ and $c_s^2$ against Laine and Meyer's table, in ChamPBH (read only), by region | $w$ to 2e-4 below 10 MeV; 0.027 at 0.2 GeV, where the two calculations differ |
| Q5 | Which $\delta$ does the rule choose, and how firm are $w$ and $c_s^2$? | The ladder of step 6; then the largest move of each for degrees 5 and 7, knots shifted by half a spacing, and $\mu$ and $\nu$ up and down by a factor of about 3 | 0.1; degree and knots move $w$ by up to 6e-4 and $c_s^2$ by up to 5e-3, both near the QCD crossover; $\mu = 0.1$ moves $w$ by about 2e-3 near 50 GeV |
| Q6 | What does it cost? | Time per call of the four functions, against `QCD_EOS` | §1.2 item 6 |

**Q5 is the uncertainty of the construction,** and 03 carries it into $T$ and $G$. Report it even if it is larger than here.

---

## 3. Acceptance

1. All eight test roots pass, at no lower a count than before. Run them concurrently, and `ComputeTargets` split by module.
2. Q1 finds **no** difference.
3. Every new test with a mutation was seen to fail on it.
4. Q3 and Q5 are within a factor of 1.5 of the prototype, or the difference is explained.
5. `--check` passes on the committed data file.
6. `black --check` is clean, and the diff holds only the tool, the class, the data file, the line in `model_ids.py`, the test and this campaign's records. The table's rows are not in it.

## 4. Stop and ask if

- the download's SHA-256 is not AUDIT's;
- the rule chooses a $\delta$ other than 0.1, or chooses none;
- $c_s^2$ exceeds test 5's limit, or Q2 fails anywhere;
- `LambdaCDM_GenericEOS` or any consumer needs a change.

## 5. The log and the commit

`logs/01-the-consistent-equation-of-state.md`, in README §4's format, with the answers to Q1 to Q6 first. The commit holds the code, the data file, the tests, the log and the board (E1, E2 and the row for 01).
`docs/OPEN_ISSUES.md` changes only if an issue is opened, and in its line for this campaign. Do not push.
