# levin-phase-floor 09, Part A — issues found

Each item is a finding for the board, with what was measured and where. None is acted on here; nothing is recommended.
Tables are in `out/tables_09.md`.

## A-1. `numeric_quad`'s declared error does not bound its error on many seam rows

- **Measured (C-ref, table 4):** each `numeric_quad` sub-interval re-integrated to a reference
  (R1 = `quad` at `epsrel` 1e-13 with `limit` 10000; R2 = composite Gauss–Legendre; see `rules_09.md` §5).
  Honest means |V − s·Σref| ≤ E, the row's scaled `numeric_quad` abserr.

  | Group | Usable rows | Honest at 1e-7 | Honest at 1e-8 |
  |---|---|---|---|
  | mover R0 (no group call) | 23 | 7 | 13 |
  | mover with a group call | 23 | 0 | 22 |
  | control R0 | 26 | 21 | 21 |
  | control with a group call | 23 | 14 | 14 |

  The controls' two rtols give the same value, so each control scores the same at both.
- **Largest err/E:** 17.9 at 1e-7 (`2-33322`); 58.6 at 1e-8 (`3-983`); 14.4 and 11.3 on the controls (`3-195`,
  `0-10673`).
- **`quad` reported almost nothing on these rows.** No C-ref sub-interval reached `quad`'s limit at production
  settings. One returned a message: `1-10797` at 1e-8 reported roundoff, and is honest there (err/E 0.22). F2
  therefore cannot catch the rows that are not honest.
- **The 1e-8 value is nearer the reference** on 20 of 23 usable mover R0 rows and 23 of 23 mover rows with a group
  call. The 1e-7 value is nearer on the other three R0 rows (`1-20472`, `2-21469`, `2-33440`), where 1e-8's err/E is
  7–14.
- **At row level (B-rec, table 3.2):** every referenced row is R0, in B6 or B7. Of the 49:
  - 21 at 1e-7 and 15 at 1e-8 have `total_converged` true but are not honest;
  - every candidate flag F1–F5 marks the same rows true, except F3b/F4b, which mark 2 of them false at 1e-8.

## A-2. The prompt's premise "C_sum bounds it" is false on 64 cancelling rows

- **Measured (B-rec and the remedy, tables 3.4–3.5):** for the R3a rows, F_need = te / (rtol·|T|) is the factor by
  which the calls' rtol would have to tighten for the row to meet rtol·|total|. Prompt §2.3 says C_sum bounds it. It
  does not on:
  - 26 of 400 rows at 1e-7;
  - 38 of 264 at 1e-8.

  | rtol | Rows | B2 | B4 | B5 | B6 | B7 | Largest F_need |
  |---|---|---|---|---|---|---|---|
  | 1e-7 | 26 | 1 | 2 | 3 | 16 | 4 | 2.4×10⁴ |
  | 1e-8 | 38 | 0 | 1 | 8 | 25 | 4 | 2.4×10⁵ |

  The largest is row `1-20566` (B7, C_sum 4.84) at both rtols.
- **What sets their error** (each call's part of te is s·eᵢ; "atol-decided" means a call whose atol share
  exceeds rtol·|vᵢ|):

  | | 1e-7 (26 rows) | 1e-8 (38 rows) |
  |---|---|---|
  | atol-decided calls give more than half of te | 22 | 35 |
  | atol-decided calls give at least 99 % of te | 18 | 24 |
  | `numeric_quad` gives more than half of te | 21 | 31 |
  | No `numeric_quad` sub-interval (the group calls give all of te) | 4 | 5 |

  The excess over C_sum is the atol-decided part: a call within its rtol request adds at most rtol·s·|vᵢ| to te,
  which C_sum bounds. One row has no atol-decided part: `3-782` at 1e-8, where `numeric_quad` gives 99.5 % of te
  and `quad` reported roundoff (A-4).
- **The remedy (rtol / C_sum, the user's decision; tables 3.4–3.5):** on these rows it does not reach rtol·|total|.
  - 0 of 26 rows meet at 1e-7, and 1 of 38 at 1e-8: `3-782`, the row with no atol-decided part, where te fell to
    0.08× and the row meets at 0.66·rtol·|T|.
  - On 19 of the 26 and 28 of the 37 rows that still fail, te did not change at all, which is what an atol-decided
    error does when only rtol moves.
  - The largest te/(rtol·|T|) is still 2.4×10⁴ (1e-7) and 2.4×10⁵ (1e-8), at `1-20566`.

## A-3. Three C-ref rows have no usable reference (at the stop limit, not over it)

- `0-10639`, `0-33599` and `3-814`, all mover R0 rows in the seam.
- On each, |R1 − R2| exceeds the 1e-8 declared error, and R1 itself reported roundoff ("The occurrence of roundoff
  error is detected").
- They are reported, not scored at 1e-8. The stop condition, as fixed in `rules_09.md` §5 and the brief, is more
  than three such rows; exactly three were found.

## A-4. `quad` reached its limit or reported roundoff at production settings, and the row does not record it

The F2 replay with `full_output`, at 1e-8 only (none at 1e-7):

| Unit | D-conv class | last | neval | Message |
|---|---|---|---|---|
| `h-1e-8-3-914` | R3a | 100 | 4179 | maximum number of subdivisions (100) |
| `h-1e-8-3-782` | R3a | 51 | 2121 | roundoff |
| `h-1e-8-3-785` | R3b | 49 | 2037 | roundoff |
| `h-1e-8-0-33623` | R0 | 49 | 2037 | roundoff |
| `h-1e-8-1-10797` | R0 | 77 | 3213 | roundoff |
| `h-1e-8-1-10861` | R3a | 78 | 3255 | roundoff |

Production calls `quad` without `full_output`, so the census row holds neither message. These six sub-intervals
are F2's whole difference from F1 at 1e-8: 23 rows false against 17.

## A-5. A tightened request leaves some group calls unconverged

- **(b) and (c) on the A-run sample:** nine group calls that converged at 08's settings do not converge under (b)
  or (c). Eight fail under both, and one (`h-1e-8-0-12896` group 6, B3, R2) under (c) only.

  | Unit | Call | Band | Class | Max depth (08 → variant) | Regions (08 → variant) |
  |---|---|---|---|---|---|
  | `h-1e-7-1-11216` | group 6 | B4 | R3a | 11 → 17 | 74 → 551 |
  | `h-1e-7-1-35450` | group 4 | B3 | R3a | 12 → 13 | 72 → 301 |
  | `h-1e-7-3-13471` | group 2 | B2 | R2 | 12 → 12 | 49 → 221 |
  | `h-1e-8-0-12635` | group 4 | B4 | R2 | 8 → 15 | 31 → 668 |
  | `h-1e-8-0-12896` | group 6 | B3 | R2 | 14 → 14 (c) | 54 → 54 (c) |
  | `h-1e-8-1-11216` | group 6 | B4 | R3a | 11 → 17 | 74 → 551 |
  | `h-1e-8-1-35450` | group 4 | B3 | R3a | 12 → 17 | 72 → 718 |
  | `h-1e-8-1-14049` | group 4 | B2 | R3a | 11 → 13 | 78 → 214 |
  | `h-1e-8-2-21840` | group 2 | B5 | R2 | 6 → 20 | 22 → 2,884 |
- **No call went from unconverged to converged.**
- **References:** every referenced call in the sample stays honest under both candidates (23 + 1 at 1e-7, 20 + 2 at
  1e-8). Only one referenced call moved at all (`1-1750` group 4, at both rtols, still honest).

## A-6. Dividing rtol by C_sum does not reach rtol·|total| on many rows that C_sum does bound

- **Measured (the remedy, tables 3.4–3.4‴):** the R3a rows with F_need ≤ C_sum, re-run at rtol / C_sum and 08's atol.
  None met rtol·|total| before.

  | rtol | Rows | Meet after | Fail after | Median te/(rtol·\|T\|) on those failing | Largest |
  |---|---|---|---|---|---|
  | 1e-7 | 374 | 263 | 111 | 2.25 | 63.9 |
  | 1e-8 | 226 | 156 | 70 | 1.26 | 449 |

  Failing rows are in every band from B1 to B6 (table 3.4′).
- **Why they fail:** te fell by less than C_sum. (te after / te before)·C_sum has median 3.00 (1e-7) and 1.42 (1e-8)
  on the failing rows, against 1.15 and 1.08 on the rows that meet. Few of them are atol-decided: an atol-decided share
  above ½ on 4 of 111 and 0 of 70; `numeric_quad` above ½ on 6 and 2. So the calls' declared errors do not fall in
  proportion to their rtol request. Reading "F_need ≤ C_sum" as "rtol / C_sum is enough" assumes they do.
- **The total moved by more than its declared error** on five rows: |T after − T before| / te before is 1.16
  (`0-10675`), 1.89 (`3-860`), 1.29 (`3-829`) and 1.51 (`3-983`) at 1e-7, and 36.4 (`3-983`) at 1e-8. Each
  meets after. `3-983` is also C-ref's largest err/E (A-1).
- **Totals that stop converging:** 20 rows whose total converged at 08's settings do not after: 2 at 1e-7 and 18 at
  1e-8, all with F_need ≤ C_sum, with 1 to 4 calls each not converged (table 3.4‴). 18 of them meet rtol·|total|
  anyway. `h-1e-8-0-1885` and `h-1e-8-0-2056` (B2) do not.
- **New `quad` messages after:** the subdivision limit at `3-914`, at 1e-7 as well as 1e-8, and roundoff at
  `1-10861` (1e-8), as at 08's settings (A-4).
- **Cost:** wall time 1.15× the base replay at 1e-7 and 1.24× at 1e-8. The run took 10,254 s against 9,686 s
  projected.

