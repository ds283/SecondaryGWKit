# Prompt 02 — remove the old column

**Campaign:** [`README.md`](README.md) · **Board items:** **C3**, **C4** · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2027-01-01, before 01; **rewritten the same day at `725b7b96c`,** after 01 landed.
**Where it runs:** the laptop, on the branch that holds `725b7b96c`. No Ray, no lock.
**Changes production:** yes. **`total`, its error, its flags and everything else a row keeps may not change, not in the last bit.** **Commits:** one.
**Recommended model:** Opus.

Each `QuadSourceIntegral` row still computes the constant-$w$ source integral beside its own, as `analytic_rad`. Since 01 that integral is also an object, `ConstantWSourceIntegral`, with its own table and a stage that is off by default. This prompt takes it out of `QuadSourceIntegral`, and makes the extract script read it from its new place.

Read first: README §1.1, §3 and §5, and [log 01](logs/01-the-new-object.md).

## 0. What writing this prompt found

Line numbers are at `725b7b96c`.

1. **`total` depends on neither `b` nor the Bessel phases.** In `evaluate_QuadSource_integral` (682) they reach only `_check_bessel_order` (723), `analytic_integral` (863) and the returned `b`. So all three arguments go.
2. **The fingerprint does not move.** `b` is in neither the lookup nor `inventory_spec()`. With the three columns deleted from the table in a scratch copy, `test_store_fingerprint_golden` passed. **`FINGERPRINT_FORMAT` stays at 10 and the golden file is not captured again.** That test passes whether or not the fixtures still state `b`, so it will not show one left behind.
3. **The Bessel phases cost 4 ms,** whatever their range. `main.py` builds them for every run (1292–1336), and afterwards only the new stage uses them. They move because nothing else needs them, not to save time.
4. **The constant-$w$ value is 82 to 88 % of the time of `Case.run` on the exact cases,** and 49 to 57 % on the realistic ones. Of its 19 calls in the tests, six use the value, and one of those goes (§1.4).
5. **`object_read_batch` puts the shard key into the payload,** over any `k` passed beside it. `ConstantWSourceIntegral` is keyed on **wavenumbers**. Given an exit time, its `read_batch` would filter on the exit time's serial, and return nothing, or another $k$'s rows, without an error.
6. **One live script reads the column:** `extract_QuadSourceIntegral_data.py`, at 254 (plot) and 344 (CSV). Every other `analytic_rad` in the extract scripts is a different quantity, $T$'s, $G$'s or the source's, and stays. Nothing in `RunDrivers/` or `tools/` names it.

## 1. What to change

### 1.1 `QuadSourceIntegral`

Remove `b`, `analytic_rad`, `analytic_compute_time` and `metadata["analytic"]`, and the `b`, `Bessel_0pt5` and `Bessel_2pt5` that produce them, from:
- **the class's module:** the calculation, the Ray task, the constructor, the properties, `REQUIRED_PAYLOAD_KEYS`, `compute`, `store`, and the import at 9;
- **the factory:** the table, `VOLATILE_COLUMNS`, `build`, `store` and `read_batch`;
- **`build_QuadSourceIntegral_payload`** in `main.py`, and its call (4112).

`eta_source_max` and `eta_response` stay: they are the row's own.

**Correct the comments that describe them:**
- in the class's module, at 708, 893, 905, 914 and 1458–1467;
- `config/defaults.py:190`;
- `ComputeTargets/ConstantWSourceIntegral.py:640`, which still says the tolerances are the `QuadSourceIntegral` row's. They are this object's own, and in its key;
- the entry for `DEFAULT_QUADRATURE_ATOL` in [`docs/TOLERANCE-PROVENANCE.md`](../../docs/TOLERANCE-PROVENANCE.md) (217).

**In the code, leave nothing that says what used to be here.** The history is in git.

### 1.2 `main.py`

- **Build the two phases inside `if args.constant_w_integral_queue:`,** before its work pool. The argument range and the accuracy requested do not change, and the comment that explains them moves too. Without the flag they are not built.
- **Put the value of $b$ in `config/defaults.py`,** as `DEFAULT_CONSTANT_W_B = 0.0`, and use it for `b_value` and in the extract script. It is part of the key, so a reader with a value of its own would find nothing and report no error.
- Keep the name `qsi_work_items` and the line that builds `qsi_work_batches` exactly as they are: `RunDrivers/quadsource_atol_sweep.py` replaces that line by its text.

### 1.3 The extract script

- **Read the rows once for each $k$ of the sample,** before the plots are queued, with `q` and `r` left out: `b` from `config.defaults`, `quad_atol`, `quad_rtol`, the run's tags, and `shard_key={"k": k_exit.k}`, **the wavenumber** (§0 item 5). Hand each plot the rows of its $(q, r)$.
- **Match by the `store_id` of both redshifts,** `z_response` and `z_source_max`. The integral depends on both. Never match by the value of $z$.
- **No rows for a model:** no curve, no legend entry, empty CSV cells, and **one** printed line for the model. `zip(*points)` raises on an empty list.
- **Some missing:** the curve has the points there are, and the other CSV cells are empty.
- **Two rows for one pair of redshifts are refused,** with a message that names them, as `refuse_ambiguous_QuadSourceIntegrals` does.
- **The CSV** keeps its column `analytic_rad`, and gains `analytic_abserr` and `analytic_converged` after it.
- **The curve's label** says what it is, *"Constant $w=1/3$"*, not *"Analytic"*.
- The matching is a function at module level, which a test can load as `test_quadsource_integral_parent_main.py` loads the script's others.

### 1.4 The tests

**The comparison with the constant-$w$ value is the strongest check `total` has on these fixtures. Keep every one of them.** But `Case.run` should no longer compute the value for the callers that ignore it.

Give `Case` a method `constant_w(atol=1e-25, rtol=1e-8)`. It calls `evaluate_constant_w_source_integral`, **not `analytic_integral`, which skips the check on the Bessel order,** with `bessel_phase_data()`, and returns what that returns. In `test_quadsource_integral.py` these use it:

| Test | At |
|---|---|
| `TestAnalyticOracle.test_exact_ingredients`, `test_realistic_fixtures` | 681, 708 |
| the two $G$ types, and `test_equal_wavenumbers` | 842, 853 |
| `TestErrorBound.test_abserr_is_positive_sums_the_parts_and_is_small` | 1615 |

The comparator at 707 and every other caller need only `run`.

- **`TestBesselOrderGuard` (2258)** is about that check, so both its tests call `constant_w`.
- **`TestSameValueAsTheOldColumn`,** in `test_constant_w_source_integral.py`, compares with the column that goes, so it goes too. Q1 makes the same comparison once more, and 03 makes it on whole stores.
- **Payloads, stand-ins and pins that name what goes:** `test_quadsource_integral.py` (1573, 1643, 2787, 2856), `test_quadsource_row_flags.py` (16, 290, 305), `test_quadsource_integral_parent_main.py` (139, 199), `test_main_plumbing.py` (183–231), `test_constant_w_source_integral_main.py` (151–156: the stage now builds the phases); in `ObjectFactories/tests/`, `test_quadsource_integral_parent_key.py`, `test_quadsource_policy_key.py`, `test_quadsource_policy_foreign_key.py` and `test_quadsource_row_flag_columns.py`; and the three `QuadSourceIntegral` rows of `StoreFixtures/real_store_fixtures.py` (895, 920, 1139).

**Out of scope.** The record scripts under `docs/` and `prompts/`, some of which import these names from the old module: they belong to the trees they ran on. Any change to how either integral is computed. Reading stores written before this commit.

## 2. Tests to add

**Make each mutation, in a copy of the tree, see its test fail, and log it.**

| # | Test | Mutation |
|---|---|---|
| R1 | `QuadSourceIntegral`'s table and class hold none of `b`, `analytic_rad`, `analytic_compute_time`; its calculation returns none of them, has no `analytic` in `metadata`, and takes no `b` and no Bessel phase | `analytic_rad` left in the table |
| R2 | The golden fingerprint of 01 still holds. It exists already | none: it guards §0 item 2 |
| R3 | The script's matching: all rows; none; some missing; a row with another `z_source_max`; a duplicate | the match on `z_source_max` left out |
| R4 | Every call of `bessel_phase` in `main.py` is inside the new stage, and the stage passes the phases it built, at the stage's $b$, to the payload | the build put back at the top |
| R5 | The script's read of `ConstantWSourceIntegral` passes `k_exit.k` as its shard key and the two tolerances it reads the source integrals with. Read with `ast`, as `test_quadrature_tolerance_pin.py` does | `k_exit` in place of `k_exit.k` |

## 3. Questions the log answers first, with numbers

| # | Question |
|---|---|
| Q1 | On the 18 exact and 18 realistic cases of `test_quadsource_integral`, is every value a row keeps bit-identical before and after? And does `Case.constant_w` give, bit for bit, the value, `abserr` and `converged` that the old row held? |
| Q2 | Did any test lose its comparison with the constant-$w$ value? List each test that used `analytic_rad`, and where it now gets it. |
| Q3 | Do all eight roots pass? How many tests ran, beside 01's 1,853, and how long did the three slowest units take, beside 01's 266 s, 227 s and 156 s? |

**How to answer Q1.** One script, run in `git archive 725b7b96c` unpacked in a scratch directory and in the working tree, each with its own `Case`. It writes every returned field, floats as `float.hex`, and a second script compares. Leave out only the wall-clock fields (`VOLATILE_COLUMNS` lists them) and, on the old side, the four names removed. Run exact and realistic, $b = 0$ and $0.2$, as four processes at once: each takes under a minute.

**Predictions, fixed now.** Q1: every field identical, on 36 of 36. Q2: none but `TestSameValueAsTheOldColumn`, whose subject is gone. Q3: all pass, and the first two units are faster.

## 4. Acceptance

- Q1 and Q2 as predicted; R1 to R5 pass and each mutation fails its test.
- The eight roots pass, run as README §5 says; the count equals what discovery finds.
- `black --check` is clean on the files changed, and `git diff --cached --check` is clean.
- `git grep -n "analytic_rad\|analytic_compute_time"` in `ComputeTargets/`, `ObjectFactories/`, `StoreFixtures/`, `main.py` and `config/` finds only `ComputeTargets/QuadSource.py`'s own variables, R1, and comments or issue names that are still true.

**Not checked here:** neither the stage nor the extract script runs under Ray. 03 does both. Say so in the log.

## 5. Stop and ask if

- Any value in Q1 differs.
- The golden fingerprint changes.
- Something else turns out to read the old column from a store.

## 6. The log and the commit

Log to `logs/02-remove-the-old-column.md`, in README §5's format. The same commit updates the board (its row, C3, C4, and the "Last updated" line) and the campaign's row in [`prompts/INDEX.md`](../INDEX.md).

**Two issues on other boards change with the code,** in the same commit. Both stay open, so the count in [`docs/OPEN_ISSUES.md`](../../docs/OPEN_ISSUES.md) does not change.
- **`qsi-phase-groups`' `[06-analytic-rad-is-computed-at-the-callers-tolerance]`: narrow it,** on that board and in the index. The quantity is now `ConstantWSourceIntegral.value`. Its tolerances are in its own key, so rows at different tolerances are no longer mistaken for one another. What is left is to choose a fixed pair (README §6).
- **`handover`'s `[15-analytic-rad-is-unconverged-where-the-seam-band-disagrees]`: add a line** that says where the value and its flag now are, and correct its row in the index if that names the old column.

Commit subject: *"Take the constant-w integral out of QuadSourceIntegral"*. Do not push.
