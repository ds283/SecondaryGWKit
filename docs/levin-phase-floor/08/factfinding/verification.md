# levin-phase-floor 08 Part D: verification

Mac Studio (mps026298), 2026-12-08. Every check's command output is under `out/cmd/`.

## 1. The protected inputs, before and after

`scripts/protected_d.py`, six processes, over:
- A3 v2 and its scratch copy;
- R29–R34's stores;
- the census run directories of 07a–08;
- `var/levin-phase-floor-07/` to `-07d/`;
- `var/levin-phase-floor-08/{measurement,measurement-add,rehearsal,census,review}/`.

| | file | files | sha256 of the list | scratch copy | 08 census run directory |
|---|---|---|---|---|---|
| before, 21:39Z | `state/protected_before.txt` | 204,625 | `d3592b5ac890a50b565832dcf9da090cf544e940aab142918ff3a7bc24109f23` | 5 of 5 OK | 150 of 150 OK |
| after, 22:18Z | `state/protected_after.txt` | 204,625 | `d3592b5ac890a50b565832dcf9da090cf544e940aab142918ff3a7bc24109f23` | 5 of 5 OK | 150 of 150 OK |

The two lists are byte-identical (`out/cmd/01_protected_before.out`, `out/cmd/18_protected_after.out`). The scratch
copy is checked against `docs/levin-phase-floor/06e/review/checks/a3v2_copy_after.sha256`, and the census run
directory against `docs/levin-phase-floor/08/census/out/census_run_files.sha256`.

## 2. The harness against Part C's census (prompt §10: every replay at cap 20 equal bit for bit)

| replay | units | calls | result | compare file |
|---|---|---|---|---|
| smoke s1 (explicit cap 20, instrument on) | 1 | 3 / 3 | equal | `state/smoke/s1_compare.json` |
| d-cap20 | 1 | 23 / 23 | equal | `out/compare_d-cap20.json` (`05638cee…`) |
| d-atol (instrument on) | 100 | every call | 100 / 100 equal | `out/compare_d-atol.json` (`78149d91…`) |

"Equal" is rules §0:
- every call summary in every key but the timing keys;
- the unit's `result` but `compute_time`;
- every returned leaf's arrays by dtype, shape and bytes;
- `chase_07c`.

Each pickle record is read at its offset and its SHA-256 checked.

At caps 22, 24 and 28 (`out/post/other_cap{22,24,28}.json`), against the cap-20 run:
- `group|4` is the only call that differs in any key but `depth_max`, or in any leaf array.
- The other 22 calls differ in `depth_max` alone, the variant's own key.

## 3. The D-atol instrument

- It returns the builtin's result unchanged; the replay equals the census.
- It records 0 failures over 2,112 calls.
- It finds the four request lines by text, once each, or refuses to run (`worker.py` `_d_atol_sites`).
- At the final budget, a comparison differs on exactly the calls where the record-level reading
  (`rtol·|v| < abserr ≤ atol`) says atol decides: 2,112 of 2,112.

## 4. Ray, the lock, the registry, the trees

- **Ray:** every worker of every run reports `ray_initialized False` (20 of 20). `rehearsal_lock ray-processes` lists
  none (`out/cmd/20_ray_processes.out`).
- **The lock:** free, never taken (`out/cmd/21_lock_status.out`).
- **The registry:** Part D's five runs are `done`, 2/2 jobs each. No run is `running` or stale.
- **This worktree:** `git --no-optional-locks status --short --ignored` is empty, at
  `5034f45b95a75ef40f44f542b3b9deac62550dfd`.
- **The main checkout:** `status --short` is empty, at `28ebaf07`.
- No git write was made, and no store was built or opened for writing.
