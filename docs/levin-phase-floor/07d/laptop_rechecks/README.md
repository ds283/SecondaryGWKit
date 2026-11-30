# 07d Part C — the laptop orchestrator's re-checks (§C.4)

Run on the laptop from 2026-11-26 to 2026-11-30, read-only, against the copied records and committed records the agents
did not write. `VERIFICATION.md` §7d.6 is the summary. The scripts are left out of `black` and are as they ran. Two of
them read files from the session scratchpad
`/private/tmp/claude-35086/-Users-ds283-Documents-Code-SecondaryGWKit/cff1227b-41d0-4487-a706-efd137a71485/scratchpad/cb07d/`,
which is not kept: `ck_lines.jsonl` (kept on the laptop in `var/levin-phase-floor-07d/laptop_rechecks/`, SHA-256
`6141a480…`) and `rows_read.out` (here).

| file | what it is | result |
|---|---|---|
| `copy_back_1.lst`, `copy_back_1.sha256` | the first copy-back, 727 records and 19 run files, hashed on the Mac Studio; `shasum -a 256 -c` on the laptop | 746 of 746 OK |
| `copy_back_2.lst`, `copy_back_2.sha256` | the second, refs7, diag5 and the review's addendum, 1,437 records and 15 run files | 1,452 of 1,452 OK |
| `recheck_z4z6.py` → `recheck_z4z6.out` | Z4 on (Rt) `d:h-1e-7-1-35390\|a15` and (Ra) `d:h-1e-7-2-1701\|a17` against Part A's committed references; Z6 on `b-1e-7-3-37351` #1 and `b-1e-7-2-14345` #3 against 06b's committed $S_{10}$; exact Fractions, from four census records read on the Mac Studio by `grep` on the checkpoint | every ratio, value and abserr equal to the agents' |
| `rows_read.py` → `rows_read.out` | two rows' totals read from R32's and R33's stores on the Mac Studio, `sqlite` with `immutable=1`, run as `ssh macstudio-tunnel '<venv python> -I - <R32> <R33>' < rows_read.py` | — |
| `recheck_rows.py` → `recheck_rows.out` | the untouched row against 07a's committed R30, and the most-moved row against 07c's committed R32, its three ratios exact | equal |
| `rows_vs_sum.py` → `rows_vs_sum.out` | the 14 rows past 07c's `total_abserr`, against the sum of the two codes', from the Mac Studio review's extracts, run as `rows_read.py` was | none past the sum (largest 0.146) |
| `seven_history.py` → `seven_history.json`, `seven_history.out` | the seven calls moved past the sum in the 07, 07a, 07b, 07c and 07d censuses, read on the Mac Studio; tabulated on the laptop | 07a–07c one value, 07d the other (07's units are named otherwise, so absent) |
