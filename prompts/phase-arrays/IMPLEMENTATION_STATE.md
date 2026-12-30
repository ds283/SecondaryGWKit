# Status board: arrays for the Levin solver's phases and amplitudes

**Last updated:** 2026-12-30 · **1 / 3 landed.** The functions accept arrays. Ten stored source integrals are recomputed bit for bit in 146.5 s, against 610.7 s stored ([log 01](logs/01-functions-that-take-arrays.md)). Next is prompt 01a, on the laptop. Prompt 02 follows it, and also waits for the Mac Studio.

**Campaign:** [`README.md`](README.md) · **Measurements:** [`plan-checks/`](plan-checks/), taken on the prototype; [`measurements/`](measurements/), on the finished code

## 1. Prompts

| # | Prompt | Covers | Written? | Landed? | Commit | Log |
|---|---|---|---|---|---|---|
| 01 | [Functions that take arrays](01-functions-that-take-arrays.md) | **A1**, **A2**, **A3** | ✍️ 2026-12-30 | ✅ 2026-12-30 | *"Let the phases and amplitudes accept arrays"* | [log](logs/01-functions-that-take-arrays.md) |
| 01a | [Share values between the groups](01a-share-values-between-the-groups.md) | **A5** | ✍️ 2026-12-30 | — | — | — |
| 02 | [Certify with three stores](02-certify-with-three-stores.md) | **A4** | ✍️ 2026-12-30 | — | — | — |

## 2. Items

| Item | Kind | Description | Prompt | Status |
|---|---|---|---|---|
| A1 | **BUILD** | $H$, $w$, $c_s^2$, the cumulative tables, the splines, the phases and the phase groups accept arrays | 01 | ✅ |
| A2 | **BUILD** | The Clenshaw–Curtis branch asks for the basis on its whole grid | 01 | ✅ |
| A3 | **TEST** | Tests that arrays give the same bits, and that they are used | 01 | ✅ 18 tests, T1–T7 |
| A5 | **BUILD** | The four phase groups of a row share the values they compute | 01a | ⬜ |
| A4 | **CERTIFICATE** | Rule 7: three stores bit-identical, and the time saved | 02 | ⬜ |

## 3. Active and unresolved issues

None.

## 4. Resolved issues

None.

## 5. Standing notes

- 01 narrowed `levin-phase-floor`'s `[06h-builtin-sum-is-compensated-on-scalars]`, which stays on that board.
- The prototype in `plan-checks/prototype.patch` is a record and a starting point. It is not production code and nothing imports it.
