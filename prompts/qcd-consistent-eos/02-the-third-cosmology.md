# Prompt 02 — the third cosmology

**Campaign:** [`README.md`](README.md) · **Board item:** **E3** · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-28, at `7c5bc232b`. **To confirm before dispatch:** README §6 **D8** and **D9**. This prompt is written to the recommended answers, and §1.1 and §1.2 change if either is answered otherwise.
**Where it runs:** the laptop, in a worktree of its own (symlink the venv). No Ray, no production store, no lock.
**Changes production:** yes. A third cosmology exists and `main.py` builds it by default (D4). No value of `LambdaCDM` or `QCD_Cosmology` may move. **Commits:** one.
**Closes:** `[02-the-exact-phase-refuses-construction-1]`.
**Recommended model:** Opus.

---

## 0. What writing this prompt found

The plan checks are [`plan-checks/exact_phase_scan.py`](plan-checks/exact_phase_scan.py) and [`plan-checks/third_cosmology.py`](plan-checks/third_cosmology.py), each with its output beside it. They run
production's own functions on the new cosmology before it is registered. Neither is to be imported by production or by a test.

1. **Registered as 01 left it, the cosmology could not be built.** The exact phase refuses 48 of the 50 production $k$ for $T$ and 4 of 50 for $G$. It refuses none on `QCD_Cosmology`. Two settings are at fault, and
   moving either alone is not enough:

   | Degree of the fit | $T$ refused, junction at 5 e-folds (today's) | $T$ refused, junction at 6 | Deepest bisection at 6 (limit 6) | Largest condition number at 6 (limit $10^4$) |
   |---|---|---|---|---|
   | 6, as committed | 48 of 50 | 35 of 50 | 6 | 1.9e9 |
   | 7 | 25 | 0 | 5 | 1.1e3 |
   | **8** | 6 | **0** | 4 | 1.2e2 |
   | 9 | 4 | 0 | 3 | 4.8e1 |
   | 10 | 3 | 0 | 3 | 2.5e2 |

   $G$ is refused at 5 e-folds for degrees 6 (4 of 50) and 7 (3), and nowhere at 6 e-folds. At the 49 $k$ half-way between the production ones, degrees 7, 8 and 9 with the junction at 6 are refused nowhere.
2. **Why the degree matters (inferred from the scan, not proved).** $c_s^2$ holds the third derivative of $g_p$, and $K_c$'s equation holds $dc_s^2/dz$. From a degree-6 spline that is only once differentiable at each knot, and a
   degree-24 collocation cannot resolve the kink to $10^{-11}$. Each extra degree adds a derivative.
3. **Why the junction matters.** At the four largest $k$ the refused intervals lie just below $z_{e5}$, at $\ln(1+z)$ from 27.1 to 27.8, where $T$ is 0.085 to 0.15 GeV: the cold side of the QCD crossover. The depth was fixed at 5 for `QCD_Cosmology`, because there the phase depends on the depth where a declared break point changes side
   (`handover` D8). **The new cosmology declares no break point, so that reason does not reach it.**
4. **Degree 8 is as good a fit.** It moves $w$ by 6.7e-5 and $c_s^2$ by 3.8e-4 at most (to $10^7$ GeV, away from the table's steps), which is less than 01's Q5 gives for the construction's own uncertainty (6.2e-4 and 5.1e-3). The rule still chooses $\delta = 0.1$, and $c_s^2$ stays
   within 3.1e-6 of 1/3. The price is the largest departure from $g_\rho$ in quoted errors: 1.32, at 2.8 MeV, against 0.77.
5. **One of 01's tests fails at degree 8, and the test is what is wrong.** `test_a_known_equation_of_state_is_recovered` finds 9.2e-3 against its limit of 1e-3, near 50 keV. Its made-up curve climbs 3 % by $2T_c$, where the real
   table climbs 0.11 %. On the real table the error below 1 MeV is 2.1e-4. Finer knots there do not improve it. §1.1 step 3 gives a curve with the electrons' own $e^{-m/T}$, which degree 8 recovers to 3.3e-4 with the limit unchanged.
6. **The background tables are less accurate than `QCD_Cosmology`'s, and it does not matter.** Per interval `cs_tau` is good to 6.9e-13 at degree 8, against 6.1e-15 with splits at declared points. Accumulated, that is 1.1e-9 rad at $k = 3\times10^8$/Mpc. At
   degree 6 it was 1.3e-6 rad. **Do not copy the 1e-14 limits of `test_background_tau.py` and `test_background_cs_tau_friction.py` to this cosmology.**
7. **`check_cosmology` does not check the cosmology.** It compares `store_id` alone, and every cosmology's table starts at serial 1, so a mix of two cosmologies passes. It has a slip too: `B if isinstance(A, BaseCosmology)`. A third table makes a mix likelier.

---

## 1. What to build

### 1.1 Construction 2 (D8)

1. `DEGREE = 8` in `tools/build_qcd_consistent_eos.py`; every other setting unchanged. `CONSTRUCTION_VERSION = 2`. Rebuild the data file with the tool, from the paper's table: the download, its SHA-256 and "do not commit it" are as in
   [01](01-the-consistent-equation-of-state.md) §1.1. A comment at `DEGREE` says why it is 8 (§0 items 1 and 2).
2. Correct any docstring that states the old degree or how many derivatives vanish at a join.
3. **The recovery test.** Replace the first step of the synthetic curve and its $h$ by
   $g_p \ni 7e^{-m/T}$ and $h = 0.55\,(1 - e^{-m/T})\,[1 - S(\ln(T/10^{-4})/\ln 100)]$, with $m = 3.9\times10^{-4}$, $T$ in GeV and $S$ the test's own smooth step. Keep `RECOVERY_RTOL` at 1e-3. Its mutation (drop $h$) must still fail.

### 1.2 The junction belongs to the cosmology (D9)

The user's principle for the hand-over (`handover` D10) is that each cosmology declares its depth and the store records it. Do the same here.

1. A cosmology may declare `exact_phase_junction_efolds`. `exact_phase_settings(cosmology)` uses the declaration, or `JUNCTION_EFOLDS = 5` where there is none. Only the new cosmology declares one: 6.
2. `build_exact_phase` and the cache key pass the model's cosmology. In `ObjectFactories/exact_phase_key.py` the filter and the row take a cosmology; the functions that need only names or types do not. The `TkWKBIntegration` and `GkWKBIntegration` factories have one at every call, from the exit time's `cosmology`.
3. **No column is added.** `ep_junction_efolds` is already in both WKB tables and their keys, so each row records the depth it was solved at, and a change of the declaration is a miss.
4. A short comment at the declaration gives §0 item 3's two reasons.

### 1.3 The cosmology and its table

1. `CosmologyModels/GenericEOS/QCD_Consistent_Cosmology.py`: a wrapper like `QCD_Cosmology`, on `QCD_Consistent_EOS(units)`. It takes no `data_file`, since the key would not record it.
2. `ObjectFactories/QCD_Consistent_Cosmology.py`, `sqla_QCDConsistentCosmology_factory`, modelled on `QCD_Cosmology`'s. **Key:** the same seven values, `T_z_representation`, and a new column `eos_construction` (integer, indexed, not null) holding `CONSTRUCTION_VERSION`. Both constants are read at the call, and both are in the inventory's record.
3. **Register it** in each of these places:

   | File | What |
   |---|---|
   | `ObjectFactories/cosmology_types.py` | type 2 → the new table |
   | `config/datastore.py` | the factory, after `QCD_Cosmology`, and its batch size, 5 |
   | `config/sharding.py` | a replicated table |
   | `config/model_list.py` | a third entry, label `QCD_Consistent`, `max_z=1e20` |
   | `config/fingerprint.py` | `FINGERPRINT_FORMAT = 9`, the new `SPEC_DIGESTS` pin, and a line in the history |
   | `tools/inventory_report.py` | the category list near line 93 |
   | `StoreFixtures/real_store_fixtures.py` | one row of the cosmology, one `wavenumber_exit_time` row of type 2, and the entries in `_COSMOLOGY_TABLES` and `FULL_REPLICATED_ROWS` |

   The fixture rows are needed: an empty class has no tag sets, and the golden test's shape check then fails.
4. The comment on `T_Z_REPRESENTATION_VERSION` in `LambdaCDM_GenericEOS.py` names one factory. Name both.
5. **`check_cosmology`:** compare `type_id` as well as `store_id`, say in the message which differs, and correct the slip.

### 1.4 Tests

**Existing tests that must learn of it.** A trial registration in a scratch copy failed exactly these in the `ObjectFactories`, `tools` and `RunDrivers` roots. If another fails, find out why before changing it.

| Test module | What changes |
|---|---|
| `ObjectFactories/tests/test_factory_select_columns.py` | `KNOWN_UNCHECKED_INSERTS`; and the code text it expects at the exact-phase filter, if §1.2 changes it |
| `ObjectFactories/tests/test_fingerprint_format_guard.py` | the format-9 pin |
| `ObjectFactories/tests/test_store_fingerprint_golden.py` | format 9 and a new golden file **beside** the old ones, with a test that only `QCD_Consistent_Cosmology` and `wavenumber_exit_time` moved from format 8 |
| `tools/tests/test_inventory_report.py` | `INVENTORY_CLASSES`, and the report renders three cosmology types |
| `tools/tests/test_store_value_diff.py` | 21 classes become 22 |

**New tests.** Each is seen to fail on its mutation, made in a scratch copy.

| # | Test | Mutation |
|---|---|---|
| 1 | A change of `CONSTRUCTION_VERSION`, or of `T_Z_REPRESENTATION_VERSION`, gives a new serial and never serves the old row (as `test_cosmology_representation_key.py`) | leave `eos_construction` out of the filter |
| 2 | Two rows with one key raise (as `test_exact_identity_lookups.py`), and a database error reaches the caller (as `test_database_errors_reach_the_caller.py`) | take the first row; catch the error |
| 3 | An exit time of type 2 is read back with the new cosmology's table | map type 2 to `QCD_Cosmology`'s |
| 4 | `exact_phase_settings` gives 5 for the two old cosmologies and for a model with none, and 6 for the new one; the WKB lookup misses a row stored at 5 when the cosmology declares 6 | ignore the cosmology in the filter |
| 5 | The exact phase accepts $T$ and $G$ on the new cosmology at the production $k$ numbered 0, 11, 13 and 49 (from 0; about $10^5$, $6.0\times10^5$, $8.4\times10^5$ and $3\times10^8$/Mpc) | the junction at 5; and, separately, the degree-6 file |
| 6 | `check_cosmology` refuses two cosmologies with one `store_id` and different types, and accepts a bare cosmology on either side | today's code |
| 7 | `build_model_list` returns the three cosmologies, with distinct labels and type numbers | drop the entry |

Test 5 needs a background, not a store. If it takes more than about 20 s, keep numbers 11 and 49 and say so.

---

## 2. Questions this prompt must answer

The log opens with these answers, each a number. Q3 to Q6 are measured **on both QCD cosmologies**, by the same code. The two plan-check scripts already measure most of them on a stand-in: run them on the registered class.

| # | Question | How | Prediction |
|---|---|---|---|
| Q1 | Did either old cosmology move? | Against the parent commit, bit for bit: every function of both on 2,000 redshifts; their source grids; and every stored field of the $T$ and $G$ WKB payloads at 5 $k$ | no difference |
| Q2 | Is it accepted everywhere? | The exact phase at the 50 production $k$ and the 49 between, in both sectors: refusals, deepest bisection, largest condition number | 0 of 198; 4; 1.2e2 |
| Q3 | Is what it accepts right? | $T$ on the exact phase against its own equation, integrated separately, at $k = 10^5$, $10^6$, $2\times10^6$, $2.449\times10^7$ and $3\times10^8$ | up to 1.0e-9 of the envelope, and 7.0e-8 at $3\times10^8$; `QCD_Cosmology` up to 2.1e-9 |
| Q4 | What grid does it get? | Nodes, digest, guarded nodes, least separation | 2011, `96ec9d62`, 0, 7.6e-3; `QCD_Cosmology` 2034, `21ffc126`, 52, 2.7e-4 |
| Q5 | How good are the background tables? | `tau`, `cs_tau`, `friction_F` against 20-point Gauss: per interval, and accumulated, in rad at $3\times10^8$/Mpc for the first two | `cs_tau` 6.9e-13 and 1.1e-9 rad; `tau` 6.1e-13 and 2.1e-9 rad |
| Q6 | Is $T$'s start deep enough? | $T$ at horizon crossing from 5 e-folds outside against 11, median and largest over 50 $k$ | 2.5e-6 and 2.5e-6; `QCD_Cosmology` 5.5e-6 and 1.2e-5 |
| Q7 | Is degree 8 as firm as degree 6? | 01's Q2 to Q5 again, with [`measure_eos.py`](measure_eos.py) | degree and knots move $w$ by up to 6.7e-4 and $c_s^2$ by up to 5.0e-3 |

**Explain Q3's 7.0e-8.** It is 70 times the largest of the other four, and nobody has looked at why. Say whether it comes from the exact phase, from the hand-over or from the check's own integration. It is not a failure by itself.

---

## 3. Acceptance

1. All eight test roots pass, at no lower a count than before: AdaptiveLevin 171, Collocation 26, ComputeTargets 861, CosmologyModels 64, LiouvilleGreen 156, ObjectFactories 295, RunDrivers 137, tools 75. Run them concurrently, and `ComputeTargets` split by module.
2. Q1 finds **no** difference, and Q2 finds **no** refusal.
3. Every new test was seen to fail on its mutation.
4. `build_qcd_consistent_eos.py --check` passes on the new data file, and its rule still chooses 0.1.
5. The golden comparison shows only the two classes of §1.4 moving.
6. Q4 to Q7 are within a factor of 1.5 of the predictions, or the difference is explained.
7. `black --check` is clean. The table's rows are not in the diff.

## 4. Stop and ask if

- D8 or D9 has not been answered;
- Q1 finds any difference, or Q2 any refusal;
- an old golden file would have to change;
- anything needs a change in `datastorekit`, `raypoolkit`, `Collocation` or `QCD_EOS`, or a looser tolerance anywhere;
- a consumer turns out to assume that a QCD cosmology declares break points.

## 5. The log and the commit

`logs/02-the-third-cosmology.md`, in README §4's format, with the answers to Q1 to Q7 first. The commit holds the code, the data file, the tests, the golden file, the log and the records: the board (E3, the row for 02, and
`[02-the-exact-phase-refuses-construction-1]` moved to §4), README §3's row, `prompts/INDEX.md`, and `docs/OPEN_ISSUES.md` with its row deleted and the count corrected. AUDIT gets a new subsection for construction 2; what it says of degree 6 stays.

**Hand to 03 and 04,** in the log's last section: the variants between the two cosmologies in 03 may be refused by the exact phase as well, and what each declared junction was; and that `tools/store_value_diff.py` refuses a store
without the new table, so 04 reads the *before* stores with `--read` at the commit that wrote them, then uses `--compare`. Do not push.
