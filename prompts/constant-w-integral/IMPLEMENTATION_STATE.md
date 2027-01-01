# Status board: the constant-$w$ source integral as an object of its own

**Last updated:** 2027-01-01 · **0 / 3 landed.** Planned, with all three prompts written. 01 is next.

**Campaign:** [`README.md`](README.md) · **Planning check:** [`plan-checks/`](plan-checks/)

## 1. Prompts

| # | Prompt | Covers | Written? | Landed? | Commit | Log |
|---|---|---|---|---|---|---|
| 01 | [The new object](01-the-new-object.md) | **C1**, **C2** | ✍️ 2027-01-01 | ⬜ | — | — |
| 02 | [Remove the old column](02-remove-the-old-column.md) | **C3**, **C4** | ✍️ 2027-01-01 | ⬜ | — | — |
| 03 | [Certify with four stores](03-certify-with-four-stores.md) | **C5** | ✍️ 2027-01-01 | ⬜ | — | — |

## 2. Items

| Item | Kind | Description | Prompt | Status |
|---|---|---|---|---|
| C1 | **BUILD** | `ConstantWSourceIntegral`: class, factory, tables, stage and flag | 01 | ⬜ |
| C2 | **TEST** | Its value against the old column, and against Domènech's formula at $b = 0$ and $0.2$ | 01 | ⬜ |
| C3 | **REMOVE** | `b`, `analytic_rad`, `analytic_compute_time` and `metadata["analytic"]` from `QuadSourceIntegral`, and the Bessel phases from its payload | 02 | ⬜ |
| C4 | **BUILD** | The extract script reads the new rows, and draws no curve without them | 02 | ⬜ |
| C5 | **CERTIFICATE** | Rule 7: new rows equal the old column; everything else equals the stores of `phase-arrays` | 03 | ⬜ |

## 3. Active and unresolved issues

None.

## 4. Resolved issues

None.

## 5. Standing notes

- **D4 and D5 in README §7 are proposals,** not the user's rulings. D1 to D3 are decided.
- **The *before* stores of 03 are those of `phase-arrays` 02.** They serve only while no other production code lands before 01 (README §4).
- **Two issues on other boards concern this quantity,** and stay there: `qsi-phase-groups`' `[06-analytic-rad-is-computed-at-the-callers-tolerance]`, which 02 narrows, and `handover`'s `[15-analytic-rad-is-unconverged-where-the-seam-band-disagrees]`.
