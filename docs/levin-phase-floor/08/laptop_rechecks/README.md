# 08 Part C — the laptop orchestrator's copy-back and re-checks (note §C.4)

Run on the laptop on 2026-12-08, read-only on the Mac Studio, against the copied records and committed records the agents
did not write. The scripts are left out of `black` and are as they ran. `recheck_x4x6.py` reads census records kept on the
laptop in `var/levin-phase-floor-08/laptop_rechecks/ck_lines.jsonl` (4 lines read by `grep` on the census checkpoint,
SHA-256 `525d9410…`, gitignored).

| file | what it is | result |
|---|---|---|
| `copyback/inventory.py`, `copyback/classify.py` | every file of `var/levin-phase-floor-08/{rehearsal,census,review}/` and of Part C's run directories hashed on the Mac Studio (SHA-256, bytes, git blob id; 6,380 files with 9 symbolic links), then classified against the agents' `KEPT_ON_MAC_STUDIO.txt` lists (rehearsal, census, review, review/sine, review/refs8) | no kept file differs from its list; no pickle or file over 2 MB left unlisted |
| `copy_back.sha256` | the copy: 1,749 files by `rsync --files-from`, then 15 more (R34's, its replay's and K0's run directories and R34's launch log, which the agents' lists keep, copied to the laptop's `var/runs/` as 07d's were); records under `docs/levin-phase-floor/08/{rehearsal,census,review}/`, run files in the laptop's `var/runs/` | 1,764 of 1,764 equal after the copy and again after placing |
| `DUPLICATES_IN_GIT.txt` | files git already holds byte for byte, not copied | 914 files |
| `KEPT_GROUPS_ON_MAC_STUDIO.txt` | the rehearsal's `extract/`, `state/capture/` and `state/inputs/`, which its list keeps by directory, listed file by file | 3,282 files |
| `recheck_x4x6.py` → `recheck_x4x6.out` | X4 on R2-28 against 07d Part A's committed reference and on (Rb) `h-1e-7-2-21710` #3 against 08 Part A's committed `rb_refs.json`; X6 on `b-1e-7-0-35070` #4 and `b-1e-7-3-38538` #3 against 06b's committed $S_{10}$; exact Fractions | every value, abserr and ratio equal to the census agent's; R2-28 equal to prompt §9.3.5's value and abserr |
| `rows_read.py` → `rows_read.out` | two rows read from R33's and R34's stores on the Mac Studio, `sqlite` with `immutable=1` (07d's script, the rows changed) | — |
| `recheck_rows.py` → `recheck_rows.out` | the untouched row against 07d's committed R33 table and the rehearsal agent's table; the most-moved row (largest S3 ratio) likewise, its three ratios exact | equal |
