# Log 02 — remove the old column

**Prompt:** [`02-remove-the-old-column.md`](../02-remove-the-old-column.md) · **Commit:** *"Take the constant-w integral out of QuadSourceIntegral"* · **Model:** Claude Opus 5.6 · **Date:** 2027-01-01
**Result:** complete. `QuadSourceIntegral` no longer computes or stores the constant-$w$ integral. Nothing else in a row moved.

## Answers

| # | Question | Answer |
|---|---|---|
| Q1 | Is every value a row keeps bit-identical, and does `Case.constant_w` give what the old row held? | **Yes, on 36 of 36 cases,** in all 6,444 fields compared. `Case.constant_w` gives the old value, `abserr` and `converged` bit for bit, also on 36 of 36. As predicted. |
| Q2 | Did any test lose its comparison with the constant-$w$ value? | **None but `TestSameValueAsTheOldColumn`,** whose subject is gone. As predicted. The rest are listed below. |
| Q3 | Do the eight roots pass, how many tests ran, and how long did the slowest units take? | **Yes: 1,863 tests,** which is what discovery finds, beside 01's 1,853: three removed and 13 added. One is skipped in LiouvilleGreen, as before. The three slowest units took **186 s, 179 s and 77 s,** beside 266 s, 227 s and 156 s. All eight roots took 188 s. |

**Q2, test by test.** All are in `test_quadsource_integral.py`, and each now takes the value from `Case.constant_w()["value"]`, which calls `evaluate_constant_w_source_integral`:

| Test | What it used |
|---|---|
| `TestAnalyticOracle.test_exact_ingredients` | `analytic_rad` |
| `TestAnalyticOracle.test_realistic_fixtures` | `analytic_rad` |
| `TestPartition.test_GkSourcePolicyData_types` (two of its types) | `analytic_rad` |
| `TestPartition.test_equal_wavenumbers` | `analytic_rad` |
| `TestErrorBound.test_abserr_is_positive_sums_the_parts_and_is_small` | `analytic_rad` |

Both `TestBesselOrderGuard` tests now go through `Case.constant_w` too. They test the guard on the Bessel phases, not the value.

## What shipped

- **`ComputeTargets/QuadSourceIntegral.py` and its factory:** `b`, the two Bessel phases, `analytic_rad`, `analytic_compute_time` and `metadata["analytic"]` are gone from the calculation, the payload, the class and the table.
- **`main.py`:** the source-integral payload loses three arguments. The Bessel phases are built inside the `--constant-w-integral-queue` stage, so a run without the flag builds none.
- **`config/defaults.py`:** `DEFAULT_CONSTANT_W_B = 0.0`, read by `main.py` and by the extract script, because `b` is part of the key.
- **`extract_QuadSourceIntegral_data.py`:** reads `ConstantWSourceIntegral` once per $k$, matches by both redshifts, and draws no curve where there are no rows. The CSV keeps its `analytic_rad` column and gains `analytic_abserr` and `analytic_converged`.
- **Tests:** R1, R3, R4 and R5 are new, 12 tests. R2 existed.
- **`docs/TOLERANCE-PROVENANCE.md`:** the entry for `DEFAULT_QUADRATURE_ATOL` names the new object.

## Deviations from the prompt

1. **IMPLEMENTATION CHOICE. Two stale pointers in `QuadSourceIntegral.py` were dropped,** "the three-Bessel machinery below" and "`_three_bessel_Levin` below". 01 moved that code to another file, and the prompt does not name them.
2. **IMPLEMENTATION CHOICE. One test was added that the prompt does not name,** `TestCompute.test_it_holds_what_the_task_returned`. 01's T1 also checked in passing that the object keeps the label, both conformal times and the flag. Removing T1 would have lost that.
3. **IMPLEMENTATION CHOICE. Small edits for text that had become false:** a docstring in `test_kohri_terada_oracle.py` and a comment in `ConstantWSourceIntegral.py`.

No unintended drift.

## Verification performed

**Q1.** One script recorded every returned field, floats as `float.hex`, in `git archive 725b7b96c` and in the working tree: 18 exact and 18 realistic cases, half at $b = 0$ and half at $0.2$. A second script compared them. Left out: the wall-clock fields and, on the old side, the four removed names.

**The mutations.** Each was made in a copy of the tree. Each failed the test named, and the unmutated tree passes.

| Test | Mutation | What failed |
|---|---|---|
| R1 | `analytic_rad` left in the table | `test_the_table_has_no_column_for_it` |
| R3 | the match on `z_source_max` left out | `test_a_row_with_another_z_source_max_is_not_a_match` |
| R4 | the build put back at the top | `test_every_call_is_inside_the_stage` |
| R5 | `k_exit` in place of `k_exit.k` | `test_the_constant_w_read_names_its_key` |

**R2.** The golden fingerprint of 01 holds: 11 tests pass, the format is still 10, and no golden file was touched.

**The plotting function** was run once, without Ray, on stand-in rows with all, some and none of the constant-$w$ rows present. The curve and its legend entry appear, appear, and are absent. The CSV's cells are filled, partly empty, and empty. This is not in the suite.

**The old column has no other reader.** The acceptance `git grep` finds only `QuadSource.py`'s own variables and R1. `RunDrivers/` and `tools/` read none of the removed names.

**The roots** ran as 193 separate processes, eight at a time, with ComputeTargets split by module and its longest modules by class. The slowest were `TestErrorBound` (186 s), `TestAnalyticOracle` (179 s), the whole of `tools` (77 s) and the whole of `LiouvilleGreen` (77 s). 01 ran six at a time, so the times are a guide, not a comparison. `tools` and `RunDrivers` scan the repository's files, so they were run again on the final tree with this log and the boards staged; both pass.

`black --check` and `git diff --cached --check` are clean.

**Not done:** neither the stage nor the extract script has run under Ray. 03 does both.

## Observations not acted on

- **`compute_time` in a `QuadSourceIntegral` row now times less.** It used to include the constant-$w$ calculation. The column is volatile, so no fingerprint or value comparison sees it, but timings are not comparable with an older store's.
- **Two dated documents still describe `analytic_rad` as computed inside `evaluate_QuadSource_integral`:** `docs/TOLERANCE-PROVENANCE.md` standing note 27 and `docs/TOLERANCE-CONVERGENCE.md`. Both record measurements that were correct for their tree.
- **Record scripts that import the moved names from `ComputeTargets.QuadSourceIntegral` no longer run on this tree,** for example this campaign's `plan-checks/r14_vs_domenech.py`. Each runs at the commit it was written for.
- **`lookup_constants` in `test_main_plumbing.py` has a duplicated line,** `class_name = _first_argument_name(node)`. It is harmless.

## State handed to the next prompt

- A store built by this tree has no `b`, `analytic_rad` or `analytic_compute_time` in `QuadSourceIntegral`. 03's comparison has to take the old column from a store built before this commit.
- The constant-$w$ rows exist only where `--constant-w-integral-queue` was given. Without them the extract script says so, once per model, and draws no curve.
- `b` is `DEFAULT_CONSTANT_W_B`, and the tolerances are the source integrals' pair.
