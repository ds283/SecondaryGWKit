# Prompt 02 — remove the old column

**Campaign:** [`README.md`](README.md) · **Board items:** **C3**, **C4** · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2027-01-01, at `d008e9732`, before 01.
**Where it runs:** the laptop, after 01. No Ray, no lock.
**Changes production:** yes. **`total`, its error, its flags and everything else a row keeps may not change, not in the last bit.** **Commits:** one.
**Recommended model:** Opus.

With 01 landed, the constant-$w$ integral is an object of its own. This prompt takes it out of `QuadSourceIntegral`, and makes the extract script read it from its new place.

## 0. What writing this prompt found

Line numbers are at `d008e9732`; 01 moves them.

1. **`total` depends on neither `b` nor the Bessel phases.** In `evaluate_QuadSource_integral` they reach only `_check_bessel_order` (828), `analytic_integral` (968) and the returned `b`. So all three arguments go.
2. **`b` is a NOT NULL column that no lookup uses,** and it is not in `inventory_spec()`. So the spec, its digest and the golden fingerprint do not change, and **`FINGERPRINT_FORMAT` stays at 10.** If the golden changes, something else did.
3. **`main.py` builds the Bessel phases for every run** (1252–1297). Afterwards only the new stage needs them.
4. **The tests use the analytic value as an oracle for `total`,** mostly in `test_quadsource_integral.py`, through `Case.run`. That comparison is the strongest check `total` has on those fixtures and must be kept. **Have `Case.run` compute it with `analytic_integral` and put it beside the result,** so that the tests stay as they are.
5. **`compute_time` will fall.** It is taken round the whole calculation, the analytic part included.
6. **One live script reads `analytic_rad` from a store:** `extract_QuadSourceIntegral_data.py`, at 254 (the plot) and 344 (the CSV). Every other `analytic_rad` in the extract scripts is a different quantity, $T$'s, $G$'s or the source's, and stays.

## 1. What to change

**1.1 `QuadSourceIntegral`.** Remove `b`, `analytic_rad`, `analytic_compute_time` and `metadata["analytic"]` from the calculation, the class, `REQUIRED_PAYLOAD_KEYS`, the table, `VOLATILE_COLUMNS`, `build`, `store` and `read_batch`; and `b`, `Bessel_0pt5` and `Bessel_2pt5` from the payload and from `build_QuadSourceIntegral_payload`. Correct the comments and docstrings that describe them, `config/defaults.py:191` included. **Leave nothing that says what used to be here:** the history is in git.

**1.2 `main.py`.** The Bessel phases are built inside the new stage, once, when it has something to compute. Without the flag they are not built.

**1.3 The extract script.** For each $(k, q, r)$ it reads the `ConstantWSourceIntegral` rows at $b = 0$, at the same tolerances and run label.
- **Match by the two redshifts' `store_id`,** `z_response` and `z_source_max` both. The integral depends on both, so a row with another `z_source_max` is not a match. Never match by the value of $z$.
- **No rows: no curve, no legend entry, and empty CSV columns.** The script says so once for each model, not for each plot.
- **Some rows missing:** the curve has the points there are.
- **More than one row for a pair is refused,** as `refuse_ambiguous_QuadSourceIntegrals` does.
- The CSV keeps its column `analytic_rad`, and gains `analytic_abserr` and `analytic_converged`. The plot's label says what it is: *"Constant $w=1/3$"*, not *"Analytic"*.
- The matching is a function at module level, which a test can load as `test_quadsource_integral_parent_main.py` loads the script's others.

**1.4 Fixtures and tests** that name the removed columns.

**Out of scope.** The record scripts under `docs/` and `prompts/`. Any change to how the source integral is computed.

## 2. Tests

**Make each mutation, see its test fail, undo it, and log it.**

| # | Test | Mutation |
|---|---|---|
| R1 | `QuadSourceIntegral`'s table, class and payload hold none of the four names; its calculation takes no `b` and no Bessel phase | one left in the table |
| R2 | The golden fingerprint of 01 still holds | none: it guards §0 item 2 |
| R3 | The extract script's matching: all rows, none, some missing, a row with another `z_source_max`, and a duplicate | the match on `z_source_max` left out |
| R4 | Without the flag, `main.py` builds no Bessel phase | the build put back at the top |

## 3. Questions the log answers first, with numbers

| # | Question |
|---|---|
| Q1 | On the eighteen exact cases and the realistic ones of `test_quadsource_integral`, is every value a row keeps bit-identical before and after? Run one script at 01's commit and at this one, and compare. |
| Q2 | Did any test lose its comparison with the constant-$w$ value? List each test that used `analytic_rad`, and where it now gets it. |
| Q3 | Do all eight roots pass, and how many tests were run, beside 01's count? |

**Predictions.** Q1: all identical, `compute_time` apart. Q2: none.

## 4. Acceptance

Q1 and Q2 as predicted; R1 to R4 pass; the eight roots pass; `black --check` is clean; `git grep -n "analytic_rad"` in `ComputeTargets/`, `ObjectFactories/`, `main.py` and `config/` finds only `QuadSource.py`'s own variables and the tests' oracle.

## 5. Stop and ask if

- Any value in Q1 differs.
- The golden fingerprint changes.
- Something else reads the old column from a store.

## 6. The log and the commit

Log to `logs/02-remove-the-old-column.md`, in README §5's format. The same commit updates the board and the campaign's row in [`prompts/INDEX.md`](../INDEX.md).

**One issue moves with the code.** `qsi-phase-groups`' `[06-analytic-rad-is-computed-at-the-callers-tolerance]` is about a column that no longer exists. Narrow it on that board and in [`docs/OPEN_ISSUES.md`](../../docs/OPEN_ISSUES.md): the quantity is now `ConstantWSourceIntegral.value`; its tolerances are in its own key, so rows at different tolerances are no longer mistaken for one another; what is left is to choose a fixed pair (README §6). It stays open. In `handover`'s `[15-analytic-rad-is-unconverged-where-the-seam-band-disagrees]` add a line saying where the flag now is.

Subject: *"Take the constant-w integral out of QuadSourceIntegral"*.
