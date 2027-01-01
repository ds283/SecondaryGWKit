# Prompt 01 — the new object

**Campaign:** [`README.md`](README.md) · **Board items:** **C1**, **C2** · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2027-01-01, at `d008e9732`.
**Where it runs:** the laptop. No Ray, no lock, no store but the fixtures'.
**Changes production:** yes: a class, two tables, a stage. **No existing value may change, and `QuadSourceIntegral` keeps its columns.** **Commits:** one.
**Recommended model:** Opus.

Make the constant-$w$ source integral an object that is computed, stored and found by itself. README §1.1 says what it is and §3 gives the design. The old column stays until 02, so that 03 can build a store holding both.

## 0. What writing this prompt found

Line numbers are at `d008e9732`.

1. **What moves.** From `ComputeTargets/QuadSourceIntegral.py`: `_three_bessel_knots` (229), `BesselPhaseProxy`, `_check_bessel_order` (738) with `BESSEL_ORDER_CHECK_TOL`, `_three_bessel_integrals` (1224), `_three_bessel_Levin` (1355), `_three_bessel_quad` (1611) and `analytic_integral` (1680).
2. **The import goes one way.** `QuadSourceIntegral.py` needs `analytic_integral`, `_check_bessel_order` and `BesselPhaseProxy` until 02, so the new module must not import from it.
3. **`CHEBYSHEV_ORDER = 24` is used by both sides,** in eight calls here and one there. The new module gets its own constant with the same value. The comment on the old one records a measurement of both: keep it there and point to it.
4. **Tests that reach into the old module:**
   - `test_quadsource_integral.py` imports `analytic_integral` and `BESSEL_ORDER_CHECK_TOL`, patches `qsi_module._three_bessel_integrals`, spies on the Levin calls, and uses `qsi_module.BesselPhaseGroup`. **A patch on the old module no longer reaches the moved code. It must be made on the new one,** or the test passes without testing.
   - `test_quadsource_knots.py` calls `QSI._three_bessel_Levin`; `LiouvilleGreen/tests/test_three_bessel.py` imports `_three_bessel_integrals`.
   - `test_quadsource_row_flags.py` replaces `analytic_integral` and `_check_bessel_order` in the old module's namespace. That still works while the old module imports them by name.
5. **`docs/spec/` names the file:** `02-greens-function.md:82`, `04-source-integral.md:75` and `:387` say that `analytic_integral` is in `ComputeTargets/QuadSourceIntegral.py`.
6. **A new class changes the fingerprint.** `config/fingerprint.py`'s rule: `FINGERPRINT_FORMAT` goes from 9 to 10, with a new entry in `SPEC_DIGESTS`, a line in the history comment and a new golden file beside the old ones. `8c5abc80a`, which added `QCD_Consistent_Cosmology`, shows everything a new class touches.
7. **The value agrees with Domènech's formula** to 7e-13 at $b = 0$ and $b = 0.2$ ([`plan-checks/r14_vs_domenech.py`](plan-checks/r14_vs_domenech.py), 40 s), and no test says so.

## 1. What to build

**1.1 The class,** `ComputeTargets/ConstantWSourceIntegral.py`: the moved code, a Ray task that calls `analytic_integral`, and `ConstantWSourceIntegral(DatastoreObject)` with `compute`, `store`, `available` and the properties of README §3. Follow `QuadSourceIntegral`'s shape where it has one, without the parents.
- **The task checks both Bessel orders first,** as `evaluate_QuadSource_integral` does.
- **`compute` takes the background and the two Bessel proxies.** It raises if $b$ is not the object's own.
- The class docstring says what README §1.1 says, in a few lines, with R14's reference. It names the test of T3.

**1.2 The factory,** `ObjectFactories/ConstantWSourceIntegral.py`, with its tag table.
- **`b` is matched by equality,** as identity lookups are ([`datastore-integrity`](../datastore-integrity/README.md) prompt 03). Two values that differ are two calculations. `scalar_one_or_none`, so that a duplicate raises.
- `build`, `store`, `read_batch` and `inventory_spec`. `read_batch` takes `z_response=None` and `z_source_max=None` for "all of them", as `QuadSourceIntegral`'s does, and returns redshift objects with their `store_id`.
- `compute_time` and `label` are volatile. `metadata` keeps the two entries `0pt5` and `2pt5` of today; their times are volatile too.

**1.3 The stage,** in `main.py`, just after the source integrals:
- `--constant-w-integral-queue`, a `BooleanOptionalAction` with **`default=False`** (D2).
- **The same work items:** $(k, q, r)$ that close a triangle, and the same response redshifts. Put the product and the filter of the source-integral stage in one function that both call.
- The same `z_source_integral_max_z`, `quad_atol`, `quad_rtol` and `b_value`.
- It looks for what is stored, and computes what is not. It asks for nothing from the $T$, $G$ or source stages, so it also runs on a store that is otherwise finished.

**1.4 Registration:** `config/datastore.py` (`factories`, `serial_batch_sizes`, and a `drop_groups` entry `constant-w-integral`), `config/sharding.py`, `config/fingerprint.py` (§0 item 6), `tools/inventory_report.py`, `ComputeTargets/__init__.py`, and two rows in `StoreFixtures/real_store_fixtures.py` that differ in `b` alone.

**1.5 The three lines of `docs/spec/`** (§0 item 5) get the new path. Nothing else there changes.

**Out of scope.** Anything in `QuadSourceIntegral` but the imports. The extract script. The tolerances.

## 2. Tests

**Make each mutation, see its test fail, undo it, and log it.**

| # | Test | Mutation |
|---|---|---|
| T1 | The object's value, `abserr` and `converged` equal, bit for bit, `evaluate_QuadSource_integral`'s `analytic_rad` and `metadata["analytic"]`, on the nine exact cases at $b = 0$ and the nine at $b = 0.2$ | `b` not passed on |
| T2 | Stored and read back through the real factory, every value returns bit for bit, by `build` and by `read_batch` | one column left out of `read_batch` |
| T3 | The value agrees with `domenech.total_from_I_rev` on the same eighteen cases, within the sum of both sides' own bounds and within 1e-11 | the sign of `J_factor`'s term |
| T4 | Two requests that differ only in $b$, or only in one tolerance, or only in `z_source_max`, find two rows; one repeated finds its own | `b` left out of the filter |
| T5 | The stage's work items are the source-integral stage's | the triangle filter left out of one |
| T6 | Without the flag, no `ConstantWSourceIntegral` lookup is made | `default=True` |

Also: `test_main_plumbing` learns the class, with `("quad_atol", "quad_rtol")` and two sites; the column guards in `test_factory_select_columns` learn the factory; a new golden fingerprint.

## 3. Questions the log answers first, with numbers

| # | Question |
|---|---|
| Q1 | T1: how many of the eighteen cases are bit-identical? |
| Q2 | T3: what is the largest difference from Domènech, at each $b$? |
| Q3 | Do all eight roots pass, and how many tests were run? |

**Predictions.** Q1: all. Q2: 6.1e-13 at $b = 0$ and 6.7e-13 at $b = 0.2$.

## 4. Acceptance

1. Q1 and Q2 as predicted; T1 to T6 pass and each mutation fails its test.
2. `git diff --color-moved` shows the moved functions unchanged.
3. The eight roots pass; `black --check` is clean.
4. The old golden fingerprints are untouched.

## 5. Stop and ask if

- Any bit differs in T1.
- The new class needs something from `datastorekit` that it does not offer.
- Production code other than this campaign's has landed since `d4f58fffb` (README §4). Say what, and go on: it changes 03, not this prompt.

## 6. The log and the commit

Log to `logs/01-the-new-object.md`, in README §5's format. The same commit updates the board and the campaign's row in [`prompts/INDEX.md`](../INDEX.md).
Subject: *"Make the constant-w source integral an object"*.
