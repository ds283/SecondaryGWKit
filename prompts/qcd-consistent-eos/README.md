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
| 01 | [The consistent equation of state](01-the-consistent-equation-of-state.md) | laptop, worktree, Ray-free | the build tool, the coefficients, the class and its tests. Nothing is registered, so no store can change | ✍️ yes |
| 02 | [The third cosmology](02-the-third-cosmology.md) | laptop, worktree, Ray-free | construction 2 of the fit and a junction of its own (D8, D9), the wrapper, its factory and table, and its registration everywhere a cosmology is named | ✅ landed 2026-12-28 ([log](logs/02-the-third-cosmology.md)) |
| 02a | [Exact derivatives](02a-exact-derivatives.md) | laptop, worktree, Ray-free | `QCD_Consistent` gives its own derivatives of $H$ and $c_s^2$ in place of splines of them (D10) | ✅ landed 2026-12-28 ([log](logs/02a-exact-derivatives.md)) |
| 03 | [What each difference does](03-what-each-difference-does.md) | laptop, worktree, Ray-free | $H$, exit times, $T$ and $G$ for a chain of variants from `QCD_Cosmology` to `QCD_Consistent` | ✅ landed 2026-12-29 ([log](logs/03-what-each-difference-does.md)) |
| 04 | [Certify, and compare the source integral](04-certify-and-compare-the-source-integral.md) | Part A on the Mac Studio, under the lock, about 15 h; Part B on the laptop, Ray-free | rule 7 for the two old cosmologies; the first `QCD_Consistent` store; the source integral against `QCD_Cosmology` | ✅ landed 2026-12-30 ([log](logs/04-certify-and-compare-the-source-integral.md), [certificate](CERTIFICATION.md)) |
| 05 | [The two QCD cosmologies at low $k$](05-low-k-builds.md) | two builds on the Mac Studio, under the lock; the rest on the laptop | whether production gives the large differences that the direct solution finds for $k$ from 1e3 to 1e5/Mpc | ✅ landed 2026-12-31 |

**01, in brief.** Written 2026-12-28.
- `tools/build_qcd_consistent_eos.py` takes the downloaded table, **refuses it unless its SHA-256 is AUDIT's**, and writes the spline coefficients as a data file.
- `QCD_Consistent_EOS` reads them and overrides `w` and `cs2` as well as `G`, `Gs` and `dlnGs_dlnT`: the base class's two formulas are false below 10 MeV. It declares no break point.
- The fit's settings are fixed in the prompt. One of them, the knot spacing, is chosen by a rule stated there.

**02, in brief.** Written 2026-12-28.
- **Writing it found that the exact phase refuses 01's construction** at 48 of the 50 production $k$ for $T$. The fit's degree goes from 6 to 8 (D8), and the cosmology declares its own junction depth, 6 e-folds (D9).
- A type number, 2, in `CosmologyModels/model_ids.py`, and a class and table `QCD_Consistent_Cosmology`, apart from `QCD_Cosmology`'s.
- **Its key holds the number of the equation of state's construction,** beside `T_z_representation`. Without it a later change of knots would be served rows computed with the old ones.
- It is named in `ObjectFactories/cosmology_types.py`, `config/datastore.py`, `config/sharding.py`, `config/model_list.py`, `config/fingerprint.py` (format 9, with a new golden file),
  `tools/inventory_report.py` and `StoreFixtures/`. 22 test modules name the QCD cosmology or its equation of state; the prompt lists which must learn of the new one.
- `BackgroundModel`'s tables, the source grid and $T$'s start are checked on it, Ray-free, as they were on `QCD_Cosmology`.

**02a, in brief.** Written 2026-12-28, after 02 found that a spline puts $T$ off by 7.0e-8 of its envelope at $k = 3\times10^8$/Mpc.
- The five derivatives that `BackgroundModel` splines follow exactly from this equation of state, and `BackgroundModel` and `main.py` already use a cosmology's own. The change is on `QCD_Consistent` alone, so 04's bit-identity stands.
- **Writing it found that the source grid follows differencing noise:** with exact derivatives it has 1828 nodes in place of 2011. `QCD_Cosmology`'s has the same noise and is left (`[02a-the-qcd-source-grid-follows-differencing-noise]`).
- It comes before 03, whose chain ends on this cosmology.

**03, in brief.** Written 2026-12-28. It answers the user's question, what the inconsistency does. The chain changes one thing at a time:
`QCD_Cosmology` → the value of $g_s$ today → the fits made consistent → the table for the fits → the treatment below 10 MeV. The middle variants live in the measurement script and are never
registered. It also measures both forms of $c_s^2$ below 10 MeV (D2), a neighbouring knot spacing and weight, and Abe, Tada and Ueda's $c_s^2$ on `QCD_Cosmology`.
A middle variant may be refused by the exact phase, as construction 1 was: 03 checks that before it relies on one.
- **Writing it split two of the steps,** since each changed two things: today's $g_s$ and today's $g_\rho$, which act on opposite sides of 10 keV; and below 10 MeV $w$, which only the source sees, and $c_s^2$. The exact phase refuses none of the variants at the 50 production $k$.
- **The largest change to $T$ is D2's.** With $dp/d\rho$ below 10 MeV its amplitude ends 7.5 % lower, which is $\sqrt{g_\rho/g_s}$ today. D2 was decided on the phase alone.
- **How much belongs to "the fits made consistent" and how much to "the table" is partly a choice;** only their sum is fixed. 03 measures it both ways.

**04, in brief.** Written 2026-12-29.
- The *before* side already exists: `sound-speed-02-lcdm-after` and `sound-speed-02-qcd-after`, on the Mac Studio. 04 first checks their recorded SHA-256, and that nothing but this campaign changed
  the code between. So it needs three builds, not five: LambdaCDM (33 min), `QCD_Cosmology` (6 h 54 min) and `QCD_Consistent` (about as long).
- **Prediction, fixed now:** LambdaCDM and `QCD_Cosmology` are bit-identical in every value. The new cosmology's row, and the scheduling key `reused` in `GkWKBIntegration`, are the only exceptions.
- The comparison across cosmologies needs a reader of its own: `tools/store_value_diff.py` pairs rows of one cosmology.
- **Writing it found that the two QCD stores share one response redshift, $z = 250$,** so they cannot be compared row by row. Late in time the source integral is a free wave, with one amplitude and one phase for each $(k, q, r)$, and those are compared.
- **It also found that the source integral can be solved directly, without Ray,** in agreement with the kept `QCD_Cosmology` store. That predicts the new store before it is built: the amplitude differs from `QCD_Cosmology`'s by between −3.2 % and +2.0 % over the nine modes.
- **Landed 2026-12-30.** The two old cosmologies are bit-identical, and the store has those nine differences. For $k < 4\times10^5$/Mpc, where there is no store, the direct solution gives up to 13 %, from D2.

**05, in brief.** Written 2026-12-30.
- 04's largest difference, 13 %, is at the lowest production $k$ and has no store behind it. **Writing 05 found that it grows below that,** to 36 % at $4\times10^4$/Mpc for $q=r=k$, from $c_s^2$ below 10 MeV (D2).
- **It also found that `QCD_Cosmology`'s $T$ grows by 5 % outside the horizon through annihilation,** where it should not change. `QCD_Consistent`'s does not.
- Five $k$ from 1e3 to 1e5/Mpc, on both QCD cosmologies, 25 triangles each, with every difference predicted.
- **Landed 2026-12-31.** The stores confirm the differences, up to 33 %, and the `QCD_Consistent` store is right. The `QCD_Cosmology` store is wrong by up to 4.2 % in three triangles below its step at 10 keV, through a ripple in $G$ already accepted on that cosmology. The user: record it, and leave it ([`LOW_K.md`](LOW_K.md)).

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
| D1 | The source of the new equation of state | **Decided 2026-12-28:** the paper's table. It is the authors' own calculation, and was made to be used. The alternative, the two fits made consistent (AUDIT §4), stays within 0.84 % of `QCD_Cosmology`'s $g_\rho$ and $g_s$, but inherits the fits' errors, up to 4.4 % against the table. 03 uses it as a variant either way. |
| D2 | $c_s^2$ below 10 MeV | **Decided 2026-12-28:** $dp/d\rho$ of all the radiation, the only form consistent with the one-fluid equation the code solves. `QCD_Cosmology` uses $1/(3 + d\ln g_s/d\ln T)$, the plasma's own, by the user's decision of 2026-12-26. Neither is exact once neutrinos stream freely. **2026-12-30:** outside the horizon only $dp/d\rho$ keeps $T$ constant through annihilation (05 §0 item 2). At $k = 10^6$/Mpc the sound phase differs by 0.01 rad at $z = 10^{10}$ and 31 rad at $10^8$. |
| D3 | The table and this public repository | **Recommended, and followed unless the user objects:** arXiv holds the paper under its non-exclusive licence, which gives us no right to redistribute the file. Commit our fitted coefficients, the address and the SHA-256, not the table. |
| D4 | Whether `main.py` builds all three by default | **Recommended:** yes. `config/model_list.py` names all three, and a scoped run chooses with `--models`. A full production build then costs one more QCD build. |
| D5 | Which QCD cosmology `handover` 29a and later measure on | **Decided 2026-12-28:** `QCD_Consistent` for every depth and tolerance that is chosen, with `QCD_Cosmology` checked at the choice. `handover` 29a is written to that. |
| D6 | A published paper's own $c_s^2$ | **Deferred** until there is a particular paper to compare with. 03 measures how much it matters. |
| D7 | How far the trace anomaly is trusted over $g_\rho$ and $g_s$ | **Recommended, and followed unless the user objects:** $\mu = 0.03$ (AUDIT §4). It decides only 5 to 300 GeV, where it moves $g_\rho$ by at most a third of its quoted uncertainty and brings $w$ to within 0.0017 of the table. Below 10 MeV the $w$ implied by energy conservation is trusted in the same way, to $10^{-4}$ (AUDIT §7). |
| D8 | The degree of the fit | **Decided 2026-12-28:** 8, as construction 2. At degree 6 the exact phase refuses the cosmology almost everywhere, because $c_s^2$ is too rough at the knots. Degree 8 moves $w$ by at most 6.7e-5. Degree 7 is also accepted, with less in hand ([02](02-the-third-cosmology.md) §0). |
| D9 | Where the exact phase's junction sits on it | **Decided 2026-12-28:** 6 e-folds inside, declared by the cosmology, with 5 kept for the other two. `handover` D8 fixed 5 because of `QCD_Cosmology`'s break points, and the new one has none. The alternative was 6 for all three: one number in place of a declaration, but it moves the stored phases of the other two, so 04 could not show them bit-identical. |
| D10 | Whether `QCD_Consistent`'s derivatives are splined or exact | **Decided 2026-12-28:** exact, for $c_s^2$ and for $H$, in a prompt of its own before 03. They are on this cosmology alone. A finer grid or a better spline for every cosmology would have moved `QCD_Cosmology`. |
| D11 | The knot spacing of the fit at QCD | **Decided 2026-12-29:** 0.1 stays. Finer knots follow corners of the table that lie at round temperatures and are far inside its quoted errors. 0.14 gives the same $T$ to 0.6 % and 0.2 is too coarse (AUDIT §11.1). |

## 7. After this campaign

`handover` 29a (D5), whose cosmology is now certified. `[00-the-g-rho-and-g-s-fits-disagree]` closed when 04 landed, on 2026-12-30: `QCD_Cosmology` keeps the mismatch by decision, and the science runs on a cosmology without it.

**Done, at the user's word of 2026-12-29:** a pair of QCD builds at low $k$, from 1e3 to 1e5/Mpc ([prompt 05](05-low-k-builds.md), 2026-12-31). No prompt is left here. **Later:** the range and density of the production $k$ (`[04-the-production-k-grid-was-chosen-for-a-pbh-spike]`).
