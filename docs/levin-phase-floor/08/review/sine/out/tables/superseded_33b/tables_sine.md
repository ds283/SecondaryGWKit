# levin-phase-floor 08 Part C, the f[1] leaves (the Y calls; the prompt's "sine component"): the tables

Written 2026-12-07T11:22:07Z by `scripts/tables_sine.py` from the run `levin-phase-floor-08-sine-run-20261207T092949`'s records (480 leaf records, 16 capture manifests, 6 check records); columns as `state/columns_tables_sine.md` (SHA-256 a341c558…), verdicts as `state/rule_ref48_and_topup_sine.md` (29ae2979…). Every verdict re-formed here in exact `Fraction`s from the records' hex values and found equal to the one the leaf worker recorded. Ratios printed to 3 significant figures; exact in the JSON.

**Two readings not yet ruled on are tabulated side by side, not chosen between:** the declaration the value returned is held to (deviation 10: e′₀₈, the census's `budget_err`, which the rule scores; the literal e′₀₈ + |K − Q|; and D + |K − Q|, the census's `declared_resolution`), and K against Q with and without the noise-floor screen (deviation 11's screen, Part A's, applied to the verdict on the final reference: "at the noise floor" iff 2 noise48_min ≥ ||te_K| − |te_Q|| + 2 eps). "Scored" is the rule's: settled and decided against e′₀₈; T2-all gives each form on every settled leaf, so a reading under another form does not depend on the e′₀₈ scoring.

## T0 — the accounting, per stratum and batch (every drawn leaf)

Undecided = settled and the declaration verdict (against e′₀₈) undecided; of them, eps/decl above 10 and 10³, and at the noise floor (noise48_min ≥ |decl − |te_v|| + eps). Rule: the final reference (v4 / ref48 / ref48 inside `one_leaf` where v4 did not settle / v4 where ref48 moved at 2,048).

| stratum | batch | drawn | not reproduced | K/Q differ | error | not settled | settled | rule v4 / ref48 / ref48 in one_leaf / v4 (ref48 moving) | undecided (eps/decl > 10, > 10³, at the noise floor) | scored | bounded | understates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1-4|10-20 | 1 | 48 | 0 | 0 | 0 | 0 | 48 | 9 / 38 / 1 / 0 | 0 (0, 0, 0) | 48 | 48 | 0 |
| 1-4|20-60 | 1 | 48 | 0 | 0 | 0 | 0 | 48 | 4 / 41 / 2 / 1 | 10 (5, 5, 0) | 43 | 43 | 0 |
| 1-4|60-1e3 | 1 | 48 | 0 | 0 | 0 | 0 | 48 | 0 / 46 / 2 / 0 | 92 (46, 46, 0) | 2 | 2 | 0 |
| 1-4|60-1e3 | 2 | 96 | 0 | 0 | 0 | 0 | 96 | 0 / 94 / 1 / 1 | 184 (91, 91, 0) | 4 | 4 | 0 |
| 1-4|60-1e3 | all | 144 | 0 | 0 | 0 | 0 | 144 | 0 / 140 / 3 / 1 | 276 (137, 137, 0) | 6 | 6 | 0 |
| 5-19|10-20 | 1 | 48 | 0 | 0 | 0 | 0 | 48 | 12 / 35 / 0 / 1 | 0 (0, 0, 0) | 48 | 48 | 0 |
| 5-19|20-60 | 1 | 48 | 0 | 0 | 0 | 0 | 48 | 1 / 46 / 1 / 0 | 0 (0, 0, 0) | 48 | 48 | 0 |
| 5-19|60-1e3 | 1 | 48 | 0 | 0 | 0 | 0 | 48 | 0 / 48 / 0 / 0 | 84 (42, 42, 0) | 6 | 6 | 0 |
| 5-19|60-1e3 | 2 | 96 | 0 | 0 | 0 | 0 | 96 | 0 / 94 / 2 / 0 | 176 (88, 88, 0) | 8 | 8 | 0 |
| 5-19|60-1e3 | all | 144 | 0 | 0 | 0 | 0 | 144 | 0 / 142 / 2 / 0 | 260 (130, 130, 0) | 14 | 14 | 0 |
| all | 1 | 288 | 0 | 0 | 0 | 0 | 288 | 26 / 254 / 6 / 2 | 186 (93, 93, 0) | 195 | 195 | 0 |
| all | 2 | 192 | 0 | 0 | 0 | 0 | 192 | 0 / 188 / 3 / 1 | 360 (179, 179, 0) | 12 | 12 | 0 |
| all | all | 480 | 0 | 0 | 0 | 0 | 480 | 26 / 442 / 9 / 3 | 546 (272, 272, 0) | 207 | 207 | 0 |

Batches by the rule's top-up (`state/batch_2.json`, `state/batch_3.json`, decided inside the run): batch 2 drawn for 1-4|60-1e3 (2 scored of 48) and 5-19|60-1e3 (6 of 48); 1-4|20-60 had 43 scored of 48 and was not topped up. Batch 3 drew nothing: after batch 2, 1-4|60-1e3 had 6 scored of 144 (4.2 %) and 5-19|60-1e3 14 of 144 (9.7 %), both below 10 %. Both strata end below 40 scored (reported here with their counts, as the rule says).

## T1 — A2 at leaf level: K against Q, settled leaves

Without the screen: decided where the two errors differ by more than 2 eps (A2). With the screen: "at the noise floor" where 2 noise48_min ≥ ||te_K| − |te_Q|| + 2 eps, else as without. The value returned is K at m ≥ 5, Q at 1–4 (VKDH5).

| stratum | knots | n | K closer / Q closer / undecided | screened: K closer / Q closer / undecided / at the noise floor | value returned | returned against the other: same / closer / farther / undecided | screened: same / closer / farther / undecided / at the noise floor |
|---|---|---|---|---|---|---|---|
| 1-4|10-20 | all | 48 | 14 / 28 / 6 | 14 / 28 / 6 / 0 | Q | 0 / 28 / 14 / 6 | 0 / 28 / 14 / 6 / 0 |
| 1-4|10-20 | 1 | 2 | 1 / 1 / 0 | 1 / 1 / 0 / 0 | Q | 0 / 1 / 1 / 0 | 0 / 1 / 1 / 0 / 0 |
| 1-4|10-20 | 2-4 | 46 | 13 / 27 / 6 | 13 / 27 / 6 / 0 | Q | 0 / 27 / 13 / 6 | 0 / 27 / 13 / 6 / 0 |
| 1-4|20-60 | all | 48 | 11 / 18 / 19 | 11 / 18 / 19 / 0 | Q | 0 / 18 / 11 / 19 | 0 / 18 / 11 / 19 / 0 |
| 1-4|20-60 | 2-4 | 48 | 11 / 18 / 19 | 11 / 18 / 19 / 0 | Q | 0 / 18 / 11 / 19 | 0 / 18 / 11 / 19 / 0 |
| 1-4|60-1e3 | all | 144 | 0 / 0 / 144 | 0 / 0 / 143 / 1 | Q | 2 / 0 / 0 / 142 | 2 / 0 / 0 / 141 / 1 |
| 1-4|60-1e3 | 1 | 20 | 0 / 0 / 20 | 0 / 0 / 20 / 0 | Q | 0 / 0 / 0 / 20 | 0 / 0 / 0 / 20 / 0 |
| 1-4|60-1e3 | 2-4 | 124 | 0 / 0 / 124 | 0 / 0 / 123 / 1 | Q | 2 / 0 / 0 / 122 | 2 / 0 / 0 / 121 / 1 |
| 5-19|10-20 | all | 48 | 22 / 23 / 3 | 22 / 23 / 3 / 0 | K | 0 / 22 / 23 / 3 | 0 / 22 / 23 / 3 / 0 |
| 5-19|10-20 | 5-9 | 38 | 21 / 15 / 2 | 21 / 15 / 2 / 0 | K | 0 / 21 / 15 / 2 | 0 / 21 / 15 / 2 / 0 |
| 5-19|10-20 | 10-19 | 10 | 1 / 8 / 1 | 1 / 8 / 1 / 0 | K | 0 / 1 / 8 / 1 | 0 / 1 / 8 / 1 / 0 |
| 5-19|20-60 | all | 48 | 16 / 23 / 9 | 16 / 23 / 9 / 0 | K | 0 / 16 / 23 / 9 | 0 / 16 / 23 / 9 / 0 |
| 5-19|20-60 | 5-9 | 47 | 15 / 23 / 9 | 15 / 23 / 9 / 0 | K | 0 / 15 / 23 / 9 | 0 / 15 / 23 / 9 / 0 |
| 5-19|20-60 | 10-19 | 1 | 1 / 0 / 0 | 1 / 0 / 0 / 0 | K | 0 / 1 / 0 / 0 | 0 / 1 / 0 / 0 / 0 |
| 5-19|60-1e3 | all | 144 | 1 / 9 / 134 | 1 / 9 / 134 / 0 | K | 0 / 1 / 9 / 134 | 0 / 1 / 9 / 134 / 0 |
| 5-19|60-1e3 | 5-9 | 144 | 1 / 9 / 134 | 1 / 9 / 134 / 0 | K | 0 / 1 / 9 / 134 | 0 / 1 / 9 / 134 / 0 |

By knot count, the strata pooled (A2's rows; the strata are sampled unequally, so these pool unweighted draws):

| strata | knots | n | K closer / Q closer / undecided | screened: K closer / Q closer / undecided / at the noise floor | value returned | returned against the other | screened |
|---|---|---|---|---|---|---|---|
| pooled | 1 | 22 | 1 / 1 / 20 | 1 / 1 / 20 / 0 | Q | 0 / 1 / 1 / 20 | 0 / 1 / 1 / 20 / 0 |
| pooled | 2-4 | 218 | 24 / 45 / 149 | 24 / 45 / 148 / 1 | Q | 2 / 45 / 24 / 147 | 2 / 45 / 24 / 146 / 1 |
| pooled | 5-9 | 229 | 37 / 47 / 145 | 37 / 47 / 145 / 0 | K | 0 / 37 / 47 / 145 | 0 / 37 / 47 / 145 / 0 |
| pooled | 10-19 | 11 | 2 / 8 / 1 | 2 / 8 / 1 / 0 | K | 0 / 2 / 8 / 1 | 0 / 2 / 8 / 1 / 0 |
| pooled | all | 480 | 64 / 101 / 315 | 64 / 101 / 314 / 1 | K 240, Q 240 | 2 / 85 / 80 / 313 | 2 / 85 / 80 / 312 / 1 |

## T1 — A2 at leaf level: K against Q, scored leaves (against e′₀₈)

Without the screen: decided where the two errors differ by more than 2 eps (A2). With the screen: "at the noise floor" where 2 noise48_min ≥ ||te_K| − |te_Q|| + 2 eps, else as without. The value returned is K at m ≥ 5, Q at 1–4 (VKDH5).

| stratum | knots | n | K closer / Q closer / undecided | screened: K closer / Q closer / undecided / at the noise floor | value returned | returned against the other: same / closer / farther / undecided | screened: same / closer / farther / undecided / at the noise floor |
|---|---|---|---|---|---|---|---|
| 1-4|10-20 | all | 48 | 14 / 28 / 6 | 14 / 28 / 6 / 0 | Q | 0 / 28 / 14 / 6 | 0 / 28 / 14 / 6 / 0 |
| 1-4|10-20 | 1 | 2 | 1 / 1 / 0 | 1 / 1 / 0 / 0 | Q | 0 / 1 / 1 / 0 | 0 / 1 / 1 / 0 / 0 |
| 1-4|10-20 | 2-4 | 46 | 13 / 27 / 6 | 13 / 27 / 6 / 0 | Q | 0 / 27 / 13 / 6 | 0 / 27 / 13 / 6 / 0 |
| 1-4|20-60 | all | 43 | 11 / 18 / 14 | 11 / 18 / 14 / 0 | Q | 0 / 18 / 11 / 14 | 0 / 18 / 11 / 14 / 0 |
| 1-4|20-60 | 2-4 | 43 | 11 / 18 / 14 | 11 / 18 / 14 / 0 | Q | 0 / 18 / 11 / 14 | 0 / 18 / 11 / 14 / 0 |
| 1-4|60-1e3 | all | 6 | 0 / 0 / 6 | 0 / 0 / 5 / 1 | Q | 0 / 0 / 0 / 6 | 0 / 0 / 0 / 5 / 1 |
| 1-4|60-1e3 | 2-4 | 6 | 0 / 0 / 6 | 0 / 0 / 5 / 1 | Q | 0 / 0 / 0 / 6 | 0 / 0 / 0 / 5 / 1 |
| 5-19|10-20 | all | 48 | 22 / 23 / 3 | 22 / 23 / 3 / 0 | K | 0 / 22 / 23 / 3 | 0 / 22 / 23 / 3 / 0 |
| 5-19|10-20 | 5-9 | 38 | 21 / 15 / 2 | 21 / 15 / 2 / 0 | K | 0 / 21 / 15 / 2 | 0 / 21 / 15 / 2 / 0 |
| 5-19|10-20 | 10-19 | 10 | 1 / 8 / 1 | 1 / 8 / 1 / 0 | K | 0 / 1 / 8 / 1 | 0 / 1 / 8 / 1 / 0 |
| 5-19|20-60 | all | 48 | 16 / 23 / 9 | 16 / 23 / 9 / 0 | K | 0 / 16 / 23 / 9 | 0 / 16 / 23 / 9 / 0 |
| 5-19|20-60 | 5-9 | 47 | 15 / 23 / 9 | 15 / 23 / 9 / 0 | K | 0 / 15 / 23 / 9 | 0 / 15 / 23 / 9 / 0 |
| 5-19|20-60 | 10-19 | 1 | 1 / 0 / 0 | 1 / 0 / 0 / 0 | K | 0 / 1 / 0 / 0 | 0 / 1 / 0 / 0 / 0 |
| 5-19|60-1e3 | all | 14 | 1 / 9 / 4 | 1 / 9 / 4 / 0 | K | 0 / 1 / 9 / 4 | 0 / 1 / 9 / 4 / 0 |
| 5-19|60-1e3 | 5-9 | 14 | 1 / 9 / 4 | 1 / 9 / 4 / 0 | K | 0 / 1 / 9 / 4 | 0 / 1 / 9 / 4 / 0 |

By knot count, the strata pooled (A2's rows; the strata are sampled unequally, so these pool unweighted draws):

| strata | knots | n | K closer / Q closer / undecided | screened: K closer / Q closer / undecided / at the noise floor | value returned | returned against the other | screened |
|---|---|---|---|---|---|---|---|
| pooled | 1 | 2 | 1 / 1 / 0 | 1 / 1 / 0 / 0 | Q | 0 / 1 / 1 / 0 | 0 / 1 / 1 / 0 / 0 |
| pooled | 2-4 | 95 | 24 / 45 / 26 | 24 / 45 / 25 / 1 | Q | 0 / 45 / 24 / 26 | 0 / 45 / 24 / 25 / 1 |
| pooled | 5-9 | 99 | 37 / 47 / 15 | 37 / 47 / 15 / 0 | K | 0 / 37 / 47 / 15 | 0 / 37 / 47 / 15 / 0 |
| pooled | 10-19 | 11 | 2 / 8 / 1 | 2 / 8 / 1 / 0 | K | 0 / 2 / 8 / 1 | 0 / 2 / 8 / 1 / 0 |
| pooled | all | 207 | 64 / 101 / 42 | 64 / 101 / 41 / 1 | K 110, Q 97 | 0 / 85 / 80 / 42 | 0 / 85 / 80 / 41 / 1 |

## T2 — the value returned against its declaration, per stratum (scored leaves, as fixed)

| stratum | scored | bounded | understates | largest decided |te|/decl (leaf, knots) | median |te|/decl | beside: against e′₀₈ + |K − Q| (bounded / understates / undecided; largest) | beside: against D + |K − Q| (bounded / understates / undecided; largest) |
|---|---|---|---|---|---|---|---|---|
| 1-4|10-20 | 48 | 48 | 0 | 0.0967 (1-4|10-20#0003, 2) | 0.00583 | 48 / 0 / 0; 0.0905 | 47 / 1 / 0; 1.11 |
| 1-4|20-60 | 43 | 43 | 0 | 0.143 (1-4|20-60#0031, 2) | 0.0167 | 43 / 0 / 0; 0.141 | 39 / 1 / 3; 3.63 |
| 1-4|60-1e3 | 6 | 6 | 0 | 0.152 (1-4|60-1e3#0143, 3) | 0.0585 | 6 / 0 / 0; 0.15 | 0 / 2 / 4; 9.16 |
| 5-19|10-20 | 48 | 48 | 0 | 0.0457 (5-19|10-20#0032, 5) | 0.00573 | 48 / 0 / 0; 0.0425 | 48 / 0 / 0; 0.471 |
| 5-19|20-60 | 48 | 48 | 0 | 0.0723 (5-19|20-60#0010, 6) | 0.0239 | 48 / 0 / 0; 0.0711 | 45 / 2 / 1; 3.51 |
| 5-19|60-1e3 | 14 | 14 | 0 | 0.224 (5-19|60-1e3#0029, 6) | 0.0487 | 14 / 0 / 0; 0.193 | 7 / 6 / 1; 2.67 |
| all | 207 | 207 | 0 | 0.224 (5-19|60-1e3#0029, 6) | 0.0112 | 207 / 0 / 0; 0.193 | 186 / 12 / 9; 9.16 |

## T2-all — the same, every settled leaf, each declaration on its own (not one of the fixed tables; added so that no form's reading depends on the e′₀₈ scoring)

Per form: bounded / understates / undecided (of the undecided: eps/decl > 10, > 10³, at the noise floor); the largest decided |te|/decl (leaf, knots); the median over the decided.

| stratum | settled | against e'08 | against e'08 + |K-Q| | against D + |K-Q| |
|---|---|---|---|---|
| 1-4|10-20 | 48 | 48 / 0 / 0 (0, 0, 0); 0.0967 (1-4|10-20#0003, 2); median 0.00583 | 48 / 0 / 0 (0, 0, 0); 0.0905 (1-4|10-20#0003, 2); median 0.00564 | 47 / 1 / 0 (0, 0, 0); 1.11 (1-4|10-20#0040, 3); median 0.0401 |
| 1-4|20-60 | 48 | 43 / 0 / 5 (5, 5, 0); 0.143 (1-4|20-60#0031, 2); median 0.0167 | 43 / 0 / 5 (5, 5, 0); 0.141 (1-4|20-60#0031, 2); median 0.0161 | 39 / 1 / 8 (6, 5, 0); 3.63 (1-4|20-60#0003, 3); median 0.182 |
| 1-4|60-1e3 | 144 | 6 / 0 / 138 (137, 137, 0); 0.152 (1-4|60-1e3#0143, 3); median 0.0585 | 6 / 0 / 138 (137, 137, 0); 0.15 (1-4|60-1e3#0143, 3); median 0.0577 | 0 / 2 / 142 (139, 137, 1); 9.16 (1-4|60-1e3#0143, 3); median 6.2 |
| 5-19|10-20 | 48 | 48 / 0 / 0 (0, 0, 0); 0.0457 (5-19|10-20#0032, 5); median 0.00573 | 48 / 0 / 0 (0, 0, 0); 0.0425 (5-19|10-20#0032, 5); median 0.00564 | 48 / 0 / 0 (0, 0, 0); 0.471 (5-19|10-20#0018, 5); median 0.0434 |
| 5-19|20-60 | 48 | 48 / 0 / 0 (0, 0, 0); 0.0723 (5-19|20-60#0010, 6); median 0.0239 | 48 / 0 / 0 (0, 0, 0); 0.0711 (5-19|20-60#0010, 6); median 0.0229 | 45 / 2 / 1 (0, 0, 0); 3.51 (5-19|20-60#0044, 6); median 0.132 |
| 5-19|60-1e3 | 144 | 14 / 0 / 130 (130, 130, 0); 0.224 (5-19|60-1e3#0029, 6); median 0.0487 | 14 / 0 / 130 (130, 130, 0); 0.193 (5-19|60-1e3#0029, 6); median 0.047 | 7 / 6 / 131 (130, 130, 0); 2.67 (5-19|60-1e3#0130, 6); median 0.514 |
| all | 480 | 207 / 0 / 273 (272, 272, 0); 0.224 (5-19|60-1e3#0029, 6); median 0.0112 | 207 / 0 / 273 (272, 272, 0); 0.193 (5-19|60-1e3#0029, 6); median 0.0109 | 186 / 12 / 282 (275, 272, 1); 9.16 (1-4|60-1e3#0143, 3); median 0.103 |

## T3 — beside it, for comparison (existing records; no new solve)

### The population: returned trusted Levin leaves over ≥ 1 knot, f[0] (J calls) against f[1] (Y calls), both rtols (`out/population/population_summary.json`)

| knots | V/π | f[0] 1e-7 | f[0] 1e-8 | f[0] both | f[1] 1e-7 | f[1] 1e-8 | f[1] both | f[1] drawn here |
|---|---|---|---|---|---|---|---|---|
| 1-4 | 10-20 | 548 | 548 | 1,096 | 500 | 500 | 1,000 | 48 |
| 1-4 | 20-60 | 224 | 235 | 459 | 208 | 218 | 426 | 48 |
| 1-4 | 60-1e3 | 3,325 | 3,768 | 7,093 | 3,291 | 3,727 | 7,018 | 144 |
| 1-4 | >=1e3 | 3,721 | 4,535 | 8,256 | 3,623 | 4,512 | 8,135 | not sampled |
| 5-19 | 10-20 | 653 | 653 | 1,306 | 655 | 655 | 1,310 | 48 |
| 5-19 | 20-60 | 1,065 | 1,065 | 2,130 | 979 | 982 | 1,961 | 48 |
| 5-19 | 60-1e3 | 1,152 | 1,160 | 2,312 | 1,091 | 1,095 | 2,186 | 144 |
| 5-19 | >=1e3 | 218 | 242 | 460 | 214 | 237 | 451 | not sampled |

f[1] leaves at V/π ≥ 10³, counted and not sampled: 8,586.

### Part A's B-M results by the same bands (Part A″'s `out/tables/a2_leaves.json`, sample group; read only)

Regrouped by Part A's stratum (knot band | kind | V/π band; g = generic, a = the f[0] analytic leaves). K against Q as Part A″'s A2 (2 eps, no screen); the value each code returns against Part A″'s e′ + |K − Q| (07d's e′), bounded / understates / undecided. Part A's leaves without K are not in its leaf list: sample|no K (0 knots) 589, sample|no K (unread) 238, sample|reference not settled 1, sample|error or no reference 2 (the J/Y leaves of its `unread|a|*` strata among "no K (unread)").

| Part A stratum | n | K closer / Q closer / undecided | VKDV (T=1) | VKDH5 | VKDH20 | VKDH60 | VKD (Q) |
|---|---|---|---|---|---|---|---|
| 1-4|a|10-20 | 48 | 4 / 3 / 41 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 |
| 1-4|a|20-60 | 48 | 0 / 8 / 40 | 44 / 0 / 4 | 44 / 0 / 4 | 44 / 0 / 4 | 44 / 0 / 4 | 44 / 0 / 4 |
| 1-4|a|60-1e3 | 144 | 0 / 0 / 144 | 5 / 0 / 139 | 5 / 0 / 139 | 5 / 0 / 139 | 5 / 0 / 139 | 5 / 0 / 139 |
| 1-4|g|10-20 | 48 | 7 / 7 / 34 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 |
| 1-4|g|20-60 | 48 | 0 / 6 / 42 | 41 / 0 / 7 | 44 / 0 / 4 | 44 / 0 / 4 | 44 / 0 / 4 | 44 / 0 / 4 |
| 1-4|g|60-1e3 | 144 | 3 / 7 / 134 | 23 / 0 / 121 | 41 / 0 / 103 | 41 / 0 / 103 | 41 / 0 / 103 | 41 / 0 / 103 |
| 5-19|a|10-20 | 48 | 10 / 4 / 34 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 |
| 5-19|a|20-60 | 48 | 1 / 0 / 47 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 |
| 5-19|a|60-1e3 | 144 | 0 / 0 / 144 | 11 / 0 / 133 | 11 / 0 / 133 | 11 / 0 / 133 | 11 / 0 / 133 | 11 / 0 / 133 |
| 5-19|g|10-20 | 48 | 4 / 11 / 33 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 |
| 5-19|g|20-60 | 48 | 8 / 3 / 37 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 |
| 5-19|g|60-1e3 | 144 | 22 / 2 / 120 | 79 / 0 / 65 | 79 / 0 / 65 | 84 / 0 / 60 | 84 / 0 / 60 | 84 / 0 / 60 |
| 20-59|g|10-20 | 48 | 15 / 8 / 25 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 |
| 20-59|g|20-60 | 48 | 13 / 7 / 28 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 |
| 20-59|g|60-1e3 | 144 | 56 / 3 / 85 | 102 / 0 / 42 | 102 / 0 / 42 | 102 / 0 / 42 | 102 / 0 / 42 | 102 / 0 / 42 |
| 60+|g|10-20 | 48 | 46 / 0 / 2 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 |
| 60+|g|20-60 | 48 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 |
| 60+|g|60-1e3 | 144 | 91 / 0 / 53 | 100 / 0 / 44 | 100 / 0 / 44 | 100 / 0 / 44 | 100 / 0 / 44 | 98 / 0 / 46 |

## T4 — the reproduction and checks

Captures: 2064 units (2064 done with every call matched); 2353 calls captured, 2353 matched. Check rows: 2353 (every captured call); blob SHA equal 2353, knots SHA equal 2353, components equal 2353, f[1] only 2353, ok 2353. Replay equal to the census, per field: abserr 2353, converged 2353, knots_supplied 2353, max_depth 2353, num_knot_checks 2353, num_knot_solves 2353, num_knot_values 2353, num_regions 2353, value 2353.

Leaves (480): equal / differ per field — K_Q_check.K 480 / 0, K_Q_check.Q 480 / 0, K_Q_check.m 480 / 0, census_check.D 480 / 0, census_check.declared 480 / 0, census_check.term 480 / 0, census_check.value 480 / 0, reproduction.Q 480 / 0, reproduction.V 480 / 0, reproduction.V_P 480 / 0, reproduction.delta1 480 / 0, reproduction.delta2 480 / 0, reproduction.r 480 / 0.

noise48_min re-formed here against the leaf's record: {'recorded, equal': 471, 'recorded, differ': 0, 'not recorded (v4 unsettled), formed here': 9}. Verdicts re-formed in Fractions against the recorded: 0 differ.

Wall per leaf, seconds (mean / median / max): main = leaf − v4 − ref48 (the levels and the knot re-solve); v4 includes ref48 read inside `one_leaf` where v4 did not settle; ref48 = the rule's read.

| stratum | leaves | main | v4 | ref48 | leaf |
|---|---|---|---|---|---|
| 1-4|10-20 | 48 | 0.4 / 0.4 / 1.0 | 4.4 / 2.7 / 73.5 | 46.4 / 54.1 / 75.4 | 51.2 / 56.7 / 80.5 |
| 1-4|20-60 | 48 | 0.3 / 0.3 / 0.7 | 6.8 / 3.2 / 126.9 | 52.5 / 57.9 / 85.1 | 59.6 / 61.3 / 127.2 |
| 1-4|60-1e3 | 144 | 0.1 / 0.0 / 0.4 | 2.6 / 1.4 / 74.8 | 35.4 / 34.6 / 70.9 | 38.1 / 37.1 / 74.8 |
| 5-19|10-20 | 48 | 0.5 / 0.5 / 0.7 | 4.1 / 4.1 / 7.0 | 91.2 / 90.2 / 365.7 | 95.9 / 95.5 / 370.2 |
| 5-19|20-60 | 48 | 0.4 / 0.4 / 0.6 | 6.6 / 4.4 / 103.2 | 105.1 / 103.3 / 202.6 | 112.1 / 107.8 / 205.2 |
| 5-19|60-1e3 | 144 | 0.1 / 0.1 / 0.8 | 3.5 / 2.0 / 96.5 | 75.6 / 72.7 / 142.7 | 79.2 / 75.4 / 148.4 |

