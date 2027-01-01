# Status board: the constant-$w$ source integral as an object of its own

**Last updated:** 2027-01-01 · **2 / 3 landed.** 01 made the object, and 02 took the old column out of `QuadSourceIntegral`. 03 is next, once `handover` 29a has finished on the Mac Studio.

**Campaign:** [`README.md`](README.md) · **Planning check:** [`plan-checks/`](plan-checks/)

## 1. Prompts

| # | Prompt | Covers | Written? | Landed? | Commit | Log |
|---|---|---|---|---|---|---|
| 01 | [The new object](01-the-new-object.md) | **C1**, **C2** | ✍️ 2027-01-01 | ✅ 2027-01-01 | *"Make the constant-w source integral an object"* | [log](logs/01-the-new-object.md) |
| 02 | [Remove the old column](02-remove-the-old-column.md) | **C3**, **C4** | ✍️ 2027-01-01, rewritten after 01 | ✅ 2027-01-01 | *"Take the constant-w integral out of QuadSourceIntegral"* | [log](logs/02-remove-the-old-column.md) |
| 03 | [Certify with four stores](03-certify-with-four-stores.md) | **C5** | ✍️ 2027-01-01, updated after 02 | ⬜ | — | — |

## 2. Items

| Item | Kind | Description | Prompt | Status |
|---|---|---|---|---|
| C1 | **BUILD** | `ConstantWSourceIntegral`: class, factory, tables, stage and flag | 01 | ✅ The stage has not run under Ray; 03 does that |
| C2 | **TEST** | Its value against the old column, and against Domènech's formula at $b = 0$ and $0.2$ | 01 | ✅ 18 of 18 bit-identical; within 6.11e-13 and 6.72e-13 of Domènech |
| C3 | **REMOVE** | `b`, `analytic_rad`, `analytic_compute_time` and `metadata["analytic"]` from `QuadSourceIntegral`, and the Bessel phases from its payload | 02 | ✅ Everything a row keeps is bit-identical on 36 of 36 cases |
| C4 | **BUILD** | The extract script reads the new rows, and draws no curve without them | 02 | ✅ Not run under Ray; 03 does that |
| C5 | **CERTIFICATE** | Rule 7: new rows equal the old column; everything else equals the stores of `phase-arrays` | 03 | ⬜ |

## 3. Active and unresolved issues

None.

## 4. Resolved issues

None.

## 5. Standing notes

- **D4 and D5 in README §7 are proposals,** not the user's rulings. D1 to D3 are decided.
- **The *before* stores of 03 are those of `phase-arrays` 02.** They serve only while no other production code lands before 01 (README §4).
- **Two issues on other boards concern this quantity,** and stay there: `qsi-phase-groups`' `[06-analytic-rad-is-computed-at-the-callers-tolerance]`, which 02 narrowed, and `handover`'s `[15-analytic-rad-is-unconverged-where-the-seam-band-disagrees]`.
