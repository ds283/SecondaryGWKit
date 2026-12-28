# Status board: a consistent QCD equation of state

**Last updated:** 2026-12-28 · **1 / 4 landed.** Prompt 01 landed on 2026-12-28: the equation of state exists, and nothing uses it yet. 02 is next, and is to be written. The user decided D1, D2 and D5 on 2026-12-28 ([`README.md`](README.md) §6). It comes before `handover` 29a.

**Campaign:** [`README.md`](README.md) · **Measurements:** [`AUDIT.md`](AUDIT.md)

## 1. Prompts

| # | Prompt | Covers | Written? | Landed? | Commit | Log |
|---|---|---|---|---|---|---|
| 01 | [The consistent equation of state](01-the-consistent-equation-of-state.md) | **E1**, **E2** | ✍️ 2026-12-28 | ✅ 2026-12-28 | *"Add a consistent QCD equation of state"* | [log](logs/01-the-consistent-equation-of-state.md) |
| 02 | The third cosmology | **E3** | after 01 | — | — | — |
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

None of its own. **Assigned here:** `[00-the-g-rho-and-g-s-fits-disagree]`, which stays on
[`perturbation-sound-speed`](../perturbation-sound-speed/IMPLEMENTATION_STATE.md)'s board.

## 4. Resolved issues

None.
