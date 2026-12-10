# levin-phase-floor 09, Part A — verification

Each check: what was checked, what it showed, where it is recorded. The commands' output is under `out/cmd/` (numbered in
the order run) and, for registered runs, in the run directory under `var/runs/`.

## 1. Before any run

| Check | Result | Record |
|---|---|---|
| 08's census run directory (150 files) equal to `docs/levin-phase-floor/08/census/out/census_run_files.sha256` | equal (Part 0's gate) | `../copy_records/out/00_gate_census_rundir.txt` |
| The store read is 09's certified copy, read only | certified by Part 0's check 2 | `../copy_records/log.md` |
| `scripts/h/` copied from Part D's records; every file's SHA-256 equal to Part D's but the six marked "prompt 09" | all 332 equal as copied (the two lists are byte-equal); then six changed, each change marked: `launch_d.py`, `prov.py`, `refs_common.py`, `run_d.py`, `run_units_d.py`, `worker.py`; the other 326 still equal | `state/scripts_h_partD_sha256_source.txt`, `state/scripts_h_sha256_as_copied.txt`, `out/harness_diffs/*.diff` |
| The rules fixed before any draw, run or reading | `state/rules_09.md`, 0444, written 2026-12-09 before the first draw | `state/rules_09.md` |
| Seeds written before each draw | A-run 20261209, C-ref 20261210, both written 20:00:32Z | `state/seed_arun_09.txt`, `state/seed_cref_09.txt` |
| Selections saved (0444) before any solve | `selection_cref_09.json` 5a14bbe8…, `units_nq_09.json` 9178313a…, `sample_arun_09.json` 8bf78ec0…, `units_remedy_09.json` 208d0441…, `remedy_div_09.json` c9d7e5aa… | `out/cmd/01_select_nq.txt`, `06_select_arun.txt`, `10_select_remedy.txt` |
| The census scan read every unit and SHA-checked each pickle record | 18,560 units; 6,960 with a `numeric_quad` sub-interval | `out/cmd/01_select_nq.txt` |

## 2. Smoke tests (unregistered, a few units each)

| Test | Result | Record |
|---|---|---|
| s1: one unit at 08's settings, then (b), then (c) | base equal to the census (`compare_09.py`); (b) and (c) ran, exit 0 | `out/smoke/s1_*` |
| s2: the F2 replay on 4 units | 4 of 4 equal to the census by hex | `out/smoke/s2_nq.txt` |
| s3: the F2 replay on one worker group, for its cost | 6 units equal; first rebuild 46 s, then about 0.2 s per unit | `out/cmd/02_smoke_s3.txt` |

## 3. The F2 replay and C-ref references (run `levin-phase-floor-09-a-nq-20261209T200514`)

| Check | Result | Record |
|---|---|---|
| Every replayed `numeric_quad` sub-interval and row `numeric_quad` equal to the census by hex (stop condition) | **6,960 of 6,960 units equal**; exit 0; wall 438 s (projected 1,200 s) | `out/cmd/a-nq/nq_replay_09.txt`, `out/runs/a-nq/units.jsonl` 18bd6e5f… |
| The 1e-8 unit integrates the same function as the 1e-7 unit for each C-ref sub-interval | matched by (a, b) and the nine-point fingerprint, all by hex, in `cref_09.py` (it raises on a mismatch) | `out/cmd/05_cref.txt` |
| C-ref rows whose two rules disagree beyond the declared error (stop if more than 3) | 3: `0-10639`, `0-33599`, `3-814`; **no stop** | `out/analysis/cref_09.json` |

## 4. A-rec and B-rec against the prompt's and Part D's numbers

| Quantity | Prompt / Part D | Part A | Record |
|---|---|---|---|
| Group calls where atol is the larger term, 1e-7 | 28,430 of 37,325 | 28,430 of 37,325 | table 1.1′ |
| Rows with `total_abserr > rtol·|total|` | 6,183 (1e-7), 7,704 (1e-8) | 9,280 − 3,097 = 6,183; 9,280 − 1,576 = 7,704 | table 1.1, 1.2 |
| D-conv classes R2 / R3a | 4,308 / 400 (1e-7); 5,193 / 264 (1e-8) | same | table 3 |
| (c)'s refine count against D-atol's "atol decides convergence" (13,180 at 1e-7; 25,952 at 1e-8) | — | 13,181 and 25,955: D-atol's count plus the group calls not within even their (a) request (1 and 3), checked by a direct pass over `calls.jsonl` | this section |
| `numeric_quad`'s atol share as passed, summing with the group shares to the row's atol | — | used as passed (the F2 replay's record); A_row(a) = s·Σ shares | `rules_09.md` §2 |

## 5. The A-run (run `levin-phase-floor-09-a-run-20261209T201343`)

| Check | Result | Record |
|---|---|---|
| The sample at 08's settings equal to the census before any variant (stop condition; `stop_on_fail`) | **858 of 858 units equal** | `out/compare_a-run-base.json` 245a96f3…, `out/cmd/a-run/compare_base.txt` |
| Every stage exit 0 | base 10,168 s, compare 30 s, (b) 8,777 s, (c) 10,971 s; run status `done` | `out/a-run_results.json`, run dir `checkpoint.jsonl` |
| `arun_09.py` checks every base call against Part D's `calls.jsonl` (it raises on a difference) | passed | `out/cmd/11_arun.txt` |
| Units over 300 s or over budget | 0 in every run | table 2.5 |

`arun_09.py` was first run with its cwd in the records directory, against the rule that every command runs from the
worktree. It was re-run from the worktree and its output overwritten. The two outputs differ only in the header's
`script` field: relative in the first, absolute in the second. The calls file is byte-equal (31aab387…).

## 6. The remedy (run `levin-phase-floor-09-a-remedy-20261210T043616`)

| Check | Result | Record |
|---|---|---|
| Projection before launch | 9,686 s nominal, 19,372 s pessimistic (the A-run base's makespan over the 664 units, 6,457 s, × 1.5 and × 3) | `out/cmd/12_project_remedy.txt`, `out/analysis/project_remedy_09.json` |
| Each unit's divisor equal to its C_sum (`remedy_09.py` raises otherwise) | 664 of 664 equal; `remedy_09.py` exit 0 | `out/cmd/15_remedy.txt` |
| The run | state done, exit 0, 1 of 1 command; 10,254 s wall (projection 9,686 s nominal, backstop 29,058 s); 664 of 664 units `done` | `var/runs/levin-phase-floor-09-a-remedy-20261210T043616/status.json`, `checkpoint.jsonl`, `out/a-remedy_results.json` |
| `remedy_09.py` on the run | `out/analysis/remedy_09.json` ec063e02…, 599,121 bytes | `out/cmd/15_remedy.txt` |
| `remedy_detail_09.py` (the failing and non-converged rows) | `out/analysis/remedy_detail_09.json` 6b9a18e2…, 9,712 bytes | `out/cmd/16_remedy_detail.txt` |
| The tables | `out/tables_09.md` 36518e76…, 55,096 bytes | `out/cmd/17_tables.txt` |
| Tallies cross-checked: per rtol, the F_need > C_sum and ≤ C_sum subsets sum to "all" | 26 + 374 = 400 and 38 + 226 = 264 rows; meets after 0 + 263 = 263 and 1 + 156 = 157; total_converged after 26 + 372 = 398 and 38 + 208 = 246, matching the 2 + 18 rows of table 3.4‴ | table 3.4 |
| `remedy_09.py` dry-run on the A-run base as a stand-in, in a scratch directory, before the run ended | ran; field names and arithmetic checked; nothing written under the records | — |

## 7. The copy, after Part A

The five sqlite files re-hashed at 2026-12-10T07:30:52Z, after the remedy and every other Part A read
(`out/cmd/18_copy_rehash.txt`): **all five equal** `../copy_records/state/copy_sha256_built.txt`, with their sizes
and modification times (2026-12-09 19:43:36–37) unchanged. The manifest `handover-A3-v2-lambdacdm.manifest.json`,
written by `store create` at 19:46:06 (`../copy_records/out/06_store_create.txt`) and not hashed then, has SHA-256
`d4005f0f0daab8f81a3afde0eca689d38b7ad26fec7db0069bd7ae7a3ad30b32` (10,772 bytes), its modification time unchanged.
The copy stays registered and is not retired. Also appended to Part 0's `verification.md` §4.
