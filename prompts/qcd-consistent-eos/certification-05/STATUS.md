# qcd-consistent-eos prompt 05, Part A, on mps026298

Checkout `consistent-eos-03` at `5bc255c841e1cffa8a5e38306d674134b623b62f` (not moved). Worktree
`/Users/ds283/Documents/Code/SecondaryGWKit-ce05`, detached at the same commit.

## Before the lock (2026-12-30, from 09:26)

- Registry: 175 runs, all finished. Disk: 128 GB free. Lock: free (`status`, exit 0).
- Worktree made, `venv` linked from the checkout; `git status --short` empty;
  `git diff --stat da59a7a78 HEAD -- . ':!prompts' ':!docs'` empty. No before side (prompt §2).
- Direct solution: `low_k.py modes <out> 1e3 1e5 5` in the worktree, exit 0, 229 s: `out/direct.txt`. Identical, line for
  line but for the elapsed time (and the blank line that ends the block), to the `modes` block of `plan-checks/low_k.txt`
  (`out/direct.expected`).

## Lock steps (output in `runs/lock.log`)

| Time | Step | Exit |
|---|---|---|
| 09:32 | `acquire` | 0 |
| 09:32 | `set-pid 20909` (CL) | 0 |
| 14:19 | `set-pid 44500` (QL) | 0 |
| 31st 16:01 | `set-pid 69288` (readers) | 0 |
| 31st 16:11 | `ray-processes --ray-temp-dir` (listed nothing) | 0 |
| 31st 16:11 | `release` | 0 |
| 31st 16:11 | `status` (free) | 0 |

## Launches

### CL — launched 2026-12-30 09:32:12 +0000, pid 20909

Command line, cwd and pid: `runs/CL.launch.txt`. Run `var/runs/qcd-consistent-eos-05-CL-20261230T093212`; manifest
`git_head` `5bc255c84…`, `git_dirty` false. Checked once after launch: pid alive, registry `running`, past the transfer
functions and the source terms, in the numerical tensor Green functions.
- CL ended: registry `done`, exit 0, `problems: {}`; heartbeat 14:17:59, seen gone 14:18:34. Fingerprint `9ccfa374…afea02`.
  4 h 45 m 47 s (17147 s), 5.531 s per source integral; the source-integral stage 4 h 38 m (`out/times_CL.txt`).
  SHA-256 of its five files: `out/sha256_at_end_of_build_CL.txt`. Reading `readings/CL.jsonl.gz` (185 MB, exit 0,
  `out/read_CL.txt`).
  **P1 held on CL** (`out/shape_CL.txt`): 1493 source redshifts, 125 response redshifts (124 carry source integrals),
  3100 source integrals. Row flags: 10 not converged, 780 not within the request, 1237 phase-limited.
  `stderr.log`: no traceback; 4 `IntegrationWarning`s of roundoff (`Quadrature/simple_quadrature.py:117`).
- QL's projected end, before its launch: 9 h 29 m at CL's rate (30th, about 23:50); 26 h 49 m if QL costs 2.83 times as
  much for each source integral as CL, as Q did against C in 04 (31st, about 17:10). Both inside 36 h: launched.

### QL — launched 2026-12-30 14:19:50 +0000, pid 44500

Command line, cwd and pid: `runs/QL.launch.txt`. Run `var/runs/qcd-consistent-eos-05-QL-20261230T141950`; manifest
`git_head` `5bc255c84…`, `git_dirty` false. Checked once after launch: pid alive, registry `running`, past the transfer
functions and the source terms, in the numerical tensor Green functions.
- QL ended: registry `done`, exit 0, `problems: {}`; heartbeat 2026-12-31 15:56:40, seen gone 15:56:55. Fingerprint
  `e88e96b9…6bb587`. 25 h 36 m 50 s (92210 s), 14.933 s per source integral; the source-integral stage 25 h 06 m.
  SHA-256 of its five files: `out/sha256_at_end_of_build_QL.txt`. Reading `readings/QL.jsonl.gz` (686 MB, exit 0,
  `out/read_QL.txt`).
  **P1 held on QL** (`out/shape_QL.txt`): 2900 source redshifts, 248 response redshifts (247 carry source integrals),
  6175 source integrals. Row flags: 1411 not converged, 1475 not within the request, 1979 phase-limited.
  `stderr.log`: no traceback; 6 `IntegrationWarning`s of roundoff (`Quadrature/simple_quadrature.py:117`).

## Prompt section 2, the checks on both stores (2026-12-31, from 15:57)

| Step | Output |
|---|---|
| Fingerprints: both stores, `problems: none`, each equal to its run's | `out/fingerprint_compare.txt`, `out/fingerprint_{CL,QL}.txt` |
| Six readers on CL and QL: 12 of 12 exit 0, store files identical before and after, no journal, no Ray process after | `out/readers_{CL,QL}.txt`, `out/readers_status.txt` |
| Q5: wall and stage times; per-row times, summed (CL against QL: two cosmologies, not a before and after) | `out/times.txt`, `out/row_times.txt` |
| Q4: rows not converged, not within the request, phase-limited | `out/shape_{CL,QL}.txt` |
| All 10 files of the two stores match their hashes at the end of their builds | `out/sha256_at_end_of_work.txt` |
| Registry at end: both runs `done`, 177 runs, all finished | `out/registry_list_at_end.txt` |
| Worktree removed (`venv` link first, then `git worktree remove`); checkout still `consistent-eos-03` at `5bc255c84`, clean | |
| Lists | `KEPT_ON_MAC_STUDIO.txt`, `COPY_BACK_SHA256.txt` |

Not done here, and left to the laptop: Q1 to Q3, predictions P2 to P4, the record and the commit.

## Deviations from the prompt

| # | What | Class |
|---|---|---|
| 1 | Scripts beyond copies of 04's with paths and names changed: `shape.py` (04's `p2_check.py` with the row flags and response-redshift counts) and `times.py` (04's `q7_cost.py` for two runs, with the wall time per source integral). Per-row sums by perturbation-sound-speed's `q5_row_times.py`, unchanged | IMPLEMENTATION CHOICE |
| 2 | `times.py` failed once (exit 1): the source-integral stage of QL is printed with days, which the pattern taken from `q7_cost.py` does not read. Corrected, with the model's name taken out of the stage names so the two runs line up, and rerun | IMPLEMENTATION CHOICE |
| 3 | `out/times_CL.txt`, CL alone, was written by the first form of `times.py`; `out/times.txt` is from the corrected one | IMPLEMENTATION CHOICE |
