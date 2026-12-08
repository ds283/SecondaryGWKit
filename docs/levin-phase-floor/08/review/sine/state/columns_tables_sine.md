# levin-phase-floor 08 Part C, the f[1] leaves (the Y calls): the tables' columns — fixed before the run

Written 2026-12-07, before any capture or leaf solve of the run; read-only (0444). Verdicts and "scored" as
`state/rule_ref48_and_topup_sine.md`. Exact `Fraction`s; floats by `float.hex` in the JSON. Written by `tables_sine.py`
to `out/tables/` (`.md` and `.json`); it refuses to overwrite.

## T0 — the accounting, per stratum and batch (every drawn leaf)

| stratum | batch | drawn | not reproduced | K/Q differ | error | not settled | settled | rule v4 / ref48 | undecided (eps/decl > 10, > 10³, at the noise floor) | scored | bounded | understates |

## T1 — A2 at leaf level: K against Q, per stratum (settled leaves; then scored leaves)

| stratum | knots | settled | K closer | Q closer | undecided | value returned (K at ≥ 5, Q at 1–4) | same / closer / farther / undecided (the returned value against the other) |

And by knot count within the band (1, 2–4; 5–9, 10–19), as A2's rows.

## T2 — the value returned against its declaration, per stratum (scored leaves)

| stratum | scored | bounded | understates | largest decided |te|/decl (leaf id, knots) | median |te|/decl | beside: against e′₀₈ + |K − Q| (bounded / understates / undecided; largest) | beside: against D + |K − Q| (bounded / understates / undecided; largest) |

## T3 — beside it, for comparison (read from existing records, no new solve)

- **The census's f[0] (cosine, J calls) leaves:** counts by knot band × V/π band × rtol (`out/population/`), and the
  f[1] counts, including the 8,586 f[1] leaves at V/π ≥ 10³ counted and not sampled.
- **Part A's B-M results by the same bands:** from Part A″'s `out/tables/a2_leaves.json` rows (K against Q, and the value
  each code returns against e′ + |K − Q|, sample group), regrouped by Part A's stratum's kind (g, and a = the f[0]
  analytic leaves) × knot band (1–4, 5–19) × V/π band (10–20, 20–60, 60–10³); its J/Y leaves of Part A's `unread|a|*`
  strata have no K (counted).

## T4 — the reproduction and checks

Captures: units, calls, matched, replay equal (each field), knots SHA equal, f[1]-only reading equal. Leaves: V_P, Q, δ1,
δ2, r, V, K, Q (census K/Q fields), |K − Q|, D, value: equal / differ counts. Wall per leaf (main, v4, ref48).
