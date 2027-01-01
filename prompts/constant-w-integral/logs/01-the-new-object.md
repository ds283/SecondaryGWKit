# Log 01 — the new object

**Prompt:** [`01-the-new-object.md`](../01-the-new-object.md) · **Commit:** *"Make the constant-w source integral an object"* · **Model:** Claude Opus 5.6 · **Date:** 2027-01-01
**Result:** complete. `ConstantWSourceIntegral` is computed, stored and found by itself. No existing value moved.

## Answers

| # | Question | Answer |
|---|---|---|
| Q1 | How many of T1's eighteen cases are bit-identical to the old column? | **18 of 18,** in the value, `abserr` and `converged`. As predicted. |
| Q2 | What is the largest relative difference from Domènech? | **6.11e-13 at $b = 0$, 6.72e-13 at $b = 0.2$.** As predicted. All eighteen are within the sum of the two sides' own bounds. |
| Q3 | Do the eight roots pass, and how many tests ran? | **Yes: 1,853 tests,** which is what discovery finds, with one skipped in LiouvilleGreen. 23 of them are new. |

## What shipped

- **`ComputeTargets/ConstantWSourceIntegral.py`**: the eight moved items (`BESSEL_ORDER_CHECK_TOL`, `BesselPhaseProxy`, `_check_bessel_order`, the four `_three_bessel_*` and `analytic_integral`), the Ray task and the class. `QuadSourceIntegral.py` imports the three names it still needs.
- **`ObjectFactories/ConstantWSourceIntegral.py`** with its tag table, registered in `config/datastore.py`, `config/sharding.py`, `tools/inventory_report.py` and the store fixture.
- **The stage in `main.py`,** `--constant-w-integral-queue`, off by default. `source_integral_work_items` holds the product and the triangle filter, and both stages call it.
- **Fingerprint format 10,** with its `SPEC_DIGESTS` entry (generated) and `full_store_fingerprint_constant-w-integral-01.json`. The old golden files are untouched, and a test shows that nothing but the new class moved.
- **Three new test modules,** and the existing tests pointed at the new module.
- **Three lines of `docs/spec/`** name the new file.

## Deviations from the prompt

1. **STRUCTURALLY REQUIRED. `test_quadsource_integral_parent_main` pinned the text of the work list** that §1.3 moves into a function. It now pins the call, still just before the line that `quadsource_atol_sweep.py` replaces. T5 tests the list's content, which the old pin did not.
2. **STRUCTURALLY REQUIRED. Guards that the prompt does not name** had to learn the class: `test_value_reads_parent_key` (every `read_batch` has a round trip), `test_main_plumbing`'s table of `main.py`'s constants, both inventory-report tests, and the class count in `test_store_value_diff`.
3. **IMPLEMENTATION CHOICE. Three comments differ from the moved text or its source,** because they said "above" or "this module" of code that is now in another file. One is inside `_three_bessel_Levin`. No code differs: the syntax trees of all seven functions and classes are equal.
4. **IMPLEMENTATION CHOICE. README §1.1's text is the module's docstring,** and the class's docstring points to it. It explains the functions as much as the class.
5. **IMPLEMENTATION CHOICE. `one_or_none`, not `scalar_one_or_none`:** the lookup selects nine columns. A duplicate raises either way, and a test shows it.
6. **IMPLEMENTATION CHOICE. T1 and T3 are each two tests, one per $b$,** so that they can be run at the same time.
7. **IMPLEMENTATION CHOICE. A docstring in `test_bessel_compatibility.py`** that gave `BesselPhaseProxy`'s file was corrected.

No unintended drift.

## Verification performed

**The mutations.** Each was made in a copy of the tree, one at a time. Each failed the test named, and the unmutated tree passes.

| Test | Mutation | What failed |
|---|---|---|
| T1 | `analytic_integral` given `b=0.0` | 0 of 9 cases identical at $b = 0.2$ |
| T2 | `eta_response` left out of `read_batch` | `test_by_read_batch` |
| T3 | the sign of `J_factor`'s term | 9 of 9 cases at $b = 0$; largest difference 21.5 |
| T4 | `b` left out of `build`'s filter | `test_each_part_tells_two_rows_apart`, for both other values of $b$ |
| T4 | `b` left out of `read_batch`'s filter | `test_read_batch_reads_one_b_and_one_pair_of_tolerances` |
| T5 | the triangle filter left out of the new stage | `test_they_are_the_source_integral_stages` |
| T6 | `default=True` | `test_nothing_is_looked_up_without_it` |
| — | the stage computes what is already stored | `test_what_is_stored_is_not_computed_again` |

**The move changed no value of `QuadSourceIntegral`.** Everything `evaluate_QuadSource_integral` returns was recorded before the first edit and again at the end, on 18 exact and 18 realistic cases. All of it is bit-identical but the wall-clock fields: the numeric part's four times and the Levin part's `elapsed`. Other keys whose name contains "time" or "elapsed" were left out of the recording.

**The move is a move.** In `git diff --color-moved`, the only removed lines with no match are one import and the comments of deviation 3.

**Through a real pool.** On the full-store fixture, a `ShardedPool` with stand-in actors found both fixture rows by their `b`, missed a third, stored it, and read it back by `object_get` and by `object_read_batch`. This was a script run once; it is not in the suite.

**The roots** ran as separate processes, six at a time, with ComputeTargets split by module and its largest modules by class. `black --check` is clean.

**Not done:** the stage has not run under Ray. 03 does that.

## Observations not acted on

- **Record scripts import from the old module.** [`plan-checks/r14_vs_domenech.py`](../plan-checks/r14_vs_domenech.py) and some scripts under `docs/` import `analytic_integral` or `BesselPhaseProxy` from `ComputeTargets.QuadSourceIntegral`. They work until 02 removes those imports. They are records of the trees they ran on, so this needs no issue.
- **`docs/TOLERANCE-PROVENANCE.md` describes `CHEBYSHEV_ORDER`** as one constant in `QuadSourceIntegral.py`. There are now two, with one value, and each has a comment naming the other.

## State handed to the next prompt

- **No other production code has landed since `d4f58fffb`,** so the *before* stores of 03 still serve.
- **T1 compares with the column that 02 removes.** It goes with the column. T3 is what remains.
- D4 and D5 were run as proposed: the key holds wavenumbers.
