# A consistent QCD equation of state

**Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md) · **Measurements:** [`AUDIT.md`](AUDIT.md)
**Planned:** 2026-12-28, at `3045f526c`, with the user.

## 1. Why this exists

`QCD_Cosmology` takes $g_\rho$ and $g_s$ from two separate fits that do not satisfy $d\rho = T\,ds$ together (`[00-the-g-rho-and-g-s-fits-disagree]`). Its `wBackground`
is off the $w$ its own $H$ implies by up to 0.032 at the QCD crossover, and by up to 0.034 below 2 MeV, where our own clamp removes the $e^\pm$ dip.

**The user's decision, 2026-12-28:** keep `QCD_Cosmology` as it is, so that published predictions built on Saikawa and Shirai's fits can still be compared with, and add a
second QCD cosmology that is consistent. The project then follows three: `LambdaCDM`, `QCD_Cosmology` and `QCD_Consistent`.

**The construction** (AUDIT §4, §5). One smooth pressure function, fitted to the paper's own table, from which $g_\rho$, $g_s$, $w$ and $c_s^2$ all follow. Above
10 MeV it obeys $d\rho = T\,ds$ exactly. Below, where the neutrinos have decoupled and that relation is false, it obeys conservation of energy and of entropy instead. It takes
no slope from a fit that was not made to supply one, which was the user's reservation about rebuilding $\rho$ from $g_s$.

## 2. Scope

**In scope:** the new equation of state and its build tool; the cosmology, its factory and its registration; Ray-free measurements of what each difference does; a certificate
that the other two cosmologies have not moved.

**Out of scope**
- **Any change to `QCD_Cosmology` or `QCD_EOS`,** their joins (`[00-eos-branch-joins-do-not-match]`) and clamp included. They are kept for comparison.
- The matter weighting of $c_s^2$ (`[00-the-matter-weighting-of-cs2-is-p-over-rho]`). The new cosmology inherits it.
- A cosmology with a published paper's $c_s^2$ (D6), and any change in ChamPBH.
- `handover` 29a and later.

## 3. The prompts

| # | Prompt | Where | What it delivers | Written? |
|---|---|---|---|---|
| 01 | The equation of state | laptop, worktree, Ray-free | the build tool, the coefficients, the class and its tests. Nothing is registered, so no store can change | after D1–D3 |
| 02 | The third cosmology | laptop, worktree, Ray-free | the wrapper, its factory and table, and its registration everywhere a cosmology is named | after 01 |
| 03 | What each difference does | laptop, Ray-free | $H$, exit times, $T$ and $G$ for a chain of variants from `QCD_Cosmology` to `QCD_Consistent` | after 02 |
| 04 | Certify, and compare the source integral | Mac Studio, under the lock, about 15 h | rule 7 for the two old cosmologies; the first `QCD_Consistent` store; the source integral against `QCD_Cosmology` | after 03 |

**01, in brief.**
- `tools/build_qcd_consistent_eos.py` takes the path of the downloaded table, **refuses it unless its SHA-256 is AUDIT's**, and writes the spline coefficients as a data file.
- `QCD_Consistent_EOS(GenericEOSBase)` reads the coefficients and overrides `G`, `Gs`, `dlnGs_dlnT`, `w` and `cs2`. It declares no break point. The base class's `w` and `cs2` are not used: both
  are false below 10 MeV.
- $g_\rho$ and $g_s$ must be **exactly** constant below a stated temperature, so that $w = c_s^2 = 1/3$ there. The prototype only comes within 5e-6.
- **The weights** are D7's. **The knots are chosen by a rule, not by eye:** the widest spacing at which halving it moves $w$ and $c_s^2$ by less than a stated amount away from the table's three steps,
  with $g_\rho$ and $g_s$ within half the table's quoted uncertainty above 10 MeV and within 3e-4 of it below. The prompt fixes the amount before the fit is run. The range to
  cover is today to $z = 10^{20}$, about $8\times10^6$ GeV.
- Tests: $d\rho = T\,ds$ above 10 MeV; `w` and `cs2` against differences of the class's own $\rho$ and $s$ over the whole range; no steps; the values today; Laine and Meyer's $w$ at a few pinned temperatures.

**02, in brief.**
- A type number, 2, in `CosmologyModels/model_ids.py`, and a class and table `QCD_Consistent_Cosmology`, apart from `QCD_Cosmology`'s.
- **Its key holds the number of the equation of state's construction,** beside `T_z_representation`. Without it a later change of knots would be served rows computed with the old ones.
- It is named in `ObjectFactories/cosmology_types.py`, `config/datastore.py`, `config/sharding.py`, `config/model_list.py`, `config/fingerprint.py` (format 9, with a new golden file),
  `tools/inventory_report.py` and `StoreFixtures/`. 22 test modules name the QCD cosmology or its equation of state; the prompt lists which must learn of the new one.
- `BackgroundModel`'s tables, the source grid and $T$'s start are checked on it, Ray-free, as they were on `QCD_Cosmology`.

**03, in brief.** It answers the user's question, what the inconsistency does. The chain changes one thing at a time:
`QCD_Cosmology` → the value of $g_s$ today → the fits made consistent → the table for the fits → the treatment below 10 MeV. The middle variants live in the measurement script and are never
registered. It also measures both forms of $c_s^2$ below 10 MeV (D2), a neighbouring knot spacing and weight, and Abe, Tada and Ueda's $c_s^2$ on `QCD_Cosmology`.

**04, in brief.**
- The *before* side already exists: `sound-speed-02-lcdm-after` and `sound-speed-02-qcd-after`, on the Mac Studio. 04 first checks their recorded SHA-256, and that nothing but this campaign changed
  the code between. So it needs three builds, not five: LambdaCDM (33 min), `QCD_Cosmology` (6 h 54 min) and `QCD_Consistent` (about as long).
- **Prediction, fixed now:** LambdaCDM and `QCD_Cosmology` are bit-identical in every value. The new cosmology's row, and the scheduling key `reused` in `GkWKBIntegration`, are the only exceptions.
- The comparison across cosmologies needs a small reader: `tools/store_value_diff.py` pairs rows of one cosmology. The source grids may differ, so it compares only at redshifts both stores hold.

## 4. Rules

[`CLAUDE.md`](../../CLAUDE.md)'s campaign conventions apply unchanged. Also:
- **Break points come from the equation of state's declaration,** never from a literal in a solver. The new one declares none, and no code may assume that a QCD cosmology has some.
- **The table is third-party data and is not committed** (D3). Its address and SHA-256 are.
- **Log format:** front matter (Prompt, Commit, Model, Date, Result), then `## What shipped`, `## Answers`, `## Deviations from the prompt`, `## Verification performed`,
  `## Observations not acted on`, `## State handed to the next prompt`.

## 5. Acceptance

1. On `QCD_Consistent`, `wBackground` equals the $w$ its own $H$ implies, and `wPerturbations` the $c_s^2$ of D2, at every temperature, to the accuracy of the check.
2. `LambdaCDM` and `QCD_Cosmology` are bit-identical before and after (04).
3. The part each of the four differences plays in $H$, $T$ and $G$ is tabulated (03), and the source integral on the two QCD cosmologies is compared (04). **Neither is a pass condition.**
4. All eight test roots pass.

## 6. Decisions

| # | Question | State |
|---|---|---|
| D1 | The source of the new equation of state | **Open; needed before 01.** Recommended: the paper's table. It is the authors' own calculation, and was made to be used. The alternative, the two fits made consistent (AUDIT §4), stays within 0.84 % of `QCD_Cosmology`'s $g_\rho$ and $g_s$, but inherits the fits' errors, up to 4.4 % against the table. 03 uses it as a variant either way. |
| D2 | $c_s^2$ below 10 MeV | **Open; needed before 01.** Recommended: $dp/d\rho$ of all the radiation, the only form consistent with the one-fluid equation the code solves. `QCD_Cosmology` uses $1/(3 + d\ln g_s/d\ln T)$, the plasma's own, by the user's decision of 2026-12-26. Neither is exact once neutrinos stream freely. At $k = 10^6$/Mpc they differ by 0.02 rad at $z = 10^{10}$ and 31 rad at $10^8$. |
| D3 | The table and this public repository | **Recommended, and followed unless the user objects:** arXiv holds the paper under its non-exclusive licence, which gives us no right to redistribute the file. Commit our fitted coefficients, the address and the SHA-256, not the table. |
| D4 | Whether `main.py` builds all three by default | **Recommended:** yes. `config/model_list.py` names all three, and a scoped run chooses with `--models`. A full production build then costs one more QCD build. |
| D5 | Which QCD cosmology `handover` 29a and later measure on | **Open; needed before 29a, not before 01.** Recommended: `QCD_Consistent` for every depth and tolerance that is chosen, with `QCD_Cosmology` checked at the choice. |
| D6 | A published paper's own $c_s^2$ | **Deferred** until there is a particular paper to compare with. 03 measures how much it matters. |
| D7 | How far the trace anomaly is trusted over $g_\rho$ and $g_s$ | **Recommended, and followed unless the user objects:** $\mu = 0.03$ (AUDIT §4). It decides only 5 to 300 GeV, where it moves $g_\rho$ by at most a third of its quoted uncertainty and brings $w$ to within 0.0017 of the table. |

## 7. After this campaign

`handover` 29a (D5). `[00-the-g-rho-and-g-s-fits-disagree]` closes when 04 lands: `QCD_Cosmology` keeps the mismatch by decision, and the science runs on a cosmology without it.
