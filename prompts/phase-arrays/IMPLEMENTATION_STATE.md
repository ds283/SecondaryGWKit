# Status board: arrays for the Levin solver's phases and amplitudes

**Last updated:** 2026-12-30 · **0 / 2 landed.** Planned. No production code has changed. A prototype recomputes ten stored source integrals bit for bit in about a quarter of the time ([`README.md`](README.md) §1).

**Campaign:** [`README.md`](README.md) · **Measurements:** [`plan-checks/`](plan-checks/)

## 1. Prompts

| # | Prompt | Covers | Written? | Landed? | Commit | Log |
|---|---|---|---|---|---|---|
| 01 | [Functions that take arrays](01-functions-that-take-arrays.md) | **A1**, **A2**, **A3** | ✍️ 2026-12-30 | — | — | — |
| 02 | [Certify with three stores](02-certify-with-three-stores.md) | **A4** | ✍️ 2026-12-30 | — | — | — |

## 2. Items

| Item | Kind | Description | Prompt | Status |
|---|---|---|---|---|
| A1 | **BUILD** | $H$, $w$, $c_s^2$, the cumulative tables, the splines, the phases and the phase groups accept arrays | 01 | ⬜ |
| A2 | **BUILD** | The Clenshaw–Curtis branch asks for the basis on its whole grid | 01 | ⬜ |
| A3 | **TEST** | Tests that arrays give the same bits, and that they are used | 01 | ⬜ |
| A4 | **CERTIFICATE** | Rule 7: three stores bit-identical, and the time saved | 02 | ⬜ |

## 3. Active and unresolved issues

None.

## 4. Resolved issues

None.

## 5. Standing notes

- 01 narrows `levin-phase-floor`'s `[06h-builtin-sum-is-compensated-on-scalars]`, which stays on that board.
- The prototype in `plan-checks/prototype.patch` is a record and a starting point. It is not production code and nothing imports it.
