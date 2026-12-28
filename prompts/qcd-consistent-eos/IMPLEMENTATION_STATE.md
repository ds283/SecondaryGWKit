# Status board: a consistent QCD equation of state

**Last updated:** 2026-12-28 · **1 / 4 landed.** Prompt 01 landed on 2026-12-28: the equation of state exists, and nothing uses it yet. 02 is written and ready to dispatch. The exact phase refuses the new cosmology as 01 built it, and 02 cures that. The user decided D1, D2, D5, D8 and D9 on 2026-12-28 ([`README.md`](README.md) §6). It comes before `handover` 29a.

**Campaign:** [`README.md`](README.md) · **Measurements:** [`AUDIT.md`](AUDIT.md)

## 1. Prompts

| # | Prompt | Covers | Written? | Landed? | Commit | Log |
|---|---|---|---|---|---|---|
| 01 | [The consistent equation of state](01-the-consistent-equation-of-state.md) | **E1**, **E2** | ✍️ 2026-12-28 | ✅ 2026-12-28 | *"Add a consistent QCD equation of state"* | [log](logs/01-the-consistent-equation-of-state.md) |
| 02 | [The third cosmology](02-the-third-cosmology.md) | **E3** | ✍️ 2026-12-28 | — | — | — |
| 03 | What each difference does | **E4** | after 02 | — | — | — |
| 04 | Certify, and compare the source integral | **E5**, **E6** | after 03 | — | — | — |

## 2. Items

| Item | Kind | Description | Prompt | Status |
|---|---|---|---|---|
| E1 | **BUILD** | The tool that fits one pressure function to the paper's table, and its coefficients | 01 | ✅ |
| E2 | **BUILD** | `QCD_Consistent_EOS`: $g_\rho$, $g_s$, $w$ and $c_s^2$ from that function | 01 | ✅ |
| E3 | **BUILD** | `QCD_Consistent_Cosmology`, its factory and its registration | 02 | ⬜ |
| E4 | **MEASUREMENT** | What each of the four differences does to $H$, $T$ and $G$ | 03 | ⬜ |
| E5 | **CERTIFICATE** | Rule 7: `LambdaCDM` and `QCD_Cosmology` bit-identical | 04 | ⬜ |
| E6 | **MEASUREMENT** | The source integral on the two QCD cosmologies | 04 | ⬜ |

## 3. Active and unresolved issues

- **[02-the-exact-phase-refuses-construction-1]** *(opened 2026-12-28, by writing prompt 02)* — On `QCD_Consistent_EOS` as 01 built it, `build_exact_phase` refuses 48 of the 50 production $k$ for $T$ and 4 of 50 for $G$;
  on `QCD_Cosmology` it refuses none. Two settings are at fault: the fit's degree, 6, and the junction, 5 e-folds inside the horizon. With degree 8 and 6 e-folds it refuses none of 198 cases (50 production $k$ and 49 between, both sectors); changing one alone leaves 6 or 35
  $T$ refused. **Impact:** the cosmology cannot be built. Nothing uses it yet, so no stored value is affected. **Next step:** prompt 02 §1.1 and §1.2, by the user's decisions D8 and D9 of 2026-12-28.
  Records: [`plan-checks/exact_phase_scan.txt`](plan-checks/exact_phase_scan.txt).

**Assigned here:** `[00-the-g-rho-and-g-s-fits-disagree]`, which stays on
[`perturbation-sound-speed`](../perturbation-sound-speed/IMPLEMENTATION_STATE.md)'s board.

## 4. Resolved issues

None.
