# qcd-consistent-eos prompt 04, Part A, on mps026298

Checkout `consistent-eos-03` at `6fec29e7331f195332d87fa68aad34b22e2fb345` (not moved). Worktree
`/Users/ds283/Documents/Code/SecondaryGWKit-ce04`, detached at the same commit.

## Section 2.1 (2026-12-29, 21:21 onwards, all before the lock)

- Registry: 172 runs, all finished. Disk: 127 GB free. Lock: free (`status`, exit 0).
- Worktree made; `git status --short` empty; `git diff --stat da59a7a78 HEAD -- . ':!prompts' ':!docs'` empty;
  `venv` symlinked from the checkout.
- Before side: the 12 files (ten of the two kept stores, `L-a.jsonl.gz`, `Q-a.jsonl.gz`) match
  `KEPT_ON_MAC_STUDIO.txt`: `out/before_side_check.txt`, exit 0.
- Direct solution: run in the worktree, exit 0, 67 s: `out/direct.txt`. Identical, line for line but for the
  elapsed time, to the `direct FOLDER` block of `plan-checks/source_integral.txt`
  (`out/direct.expected`, `diff` exit 0).

## Lock steps (output in `runs/lock.log`)

| Time | Step | Exit |
|---|---|---|
| 21:23 | `acquire` | 0 |
| 21:23 | `set-pid 55699` (L) | 0 |
| 21:57 | `set-pid 59139` (Q) | 0 |
| 30th 04:53 | `set-pid 91739` (C) | 0 |
| 30th 07:16 | `ray-processes --ray-temp-dir` (listed nothing) | 0 |
| 30th 07:16 | `release` | 0 |
| 30th 07:16 | `status` (free) | 0 |

## Launches

### L — launched 2026-12-29 21:23:37 +0000, pid 55699

Command line, cwd and pid: `runs/L.launch.txt`. Run `var/runs/qcd-consistent-eos-04-L-20261229T212338`;
manifest `git_head` `6fec29e73…`, `git_dirty` false. Checked once after launch: pid alive, registry `running`,
pipeline past `GkNumeric`.
- L ended: registry `done`, exit 0, `problems: {}`; seen gone 2026-12-29 21:56:44. Fingerprint `f9285384…cbe69` (in the run's `status.json`).
  SHA-256 of its five files: `out/sha256_at_end_of_build_L.txt`. Reading `readings/L.jsonl.gz` (21:56:49 to 21:57:04, exit 0).
  Comparison with `L-a` (no `--pair`): text exit 1, JSON exit 1, stderr empty: `out/compare_L.{txt,json}`, by class `out/p1_lcdm.txt`.
  **P1 held on pair L:** 371,418 identical, 24 differ (`GkWKBIntegration.metadata`, key `reused` alone), 0 only in A,
  1 only in B (`QCD_Consistent_Cosmology`), 0 unmatched; the rest differs only in declared volatile columns.

### Q — launched 2026-12-29 21:57:49 +0000, pid 59139

Command line, cwd and pid: `runs/Q.launch.txt`. Run `var/runs/qcd-consistent-eos-04-Q-20261229T215749`; manifest `git_head`
`6fec29e73…`, `git_dirty` false. Checked once after launch: pid alive, registry `running`, in the pipeline.
- Q ended: registry `done`, exit 0, `problems: {}`; heartbeat 2026-12-30 04:51:58. Fingerprint `a86a03cf…c46126`.
  SHA-256 of its five files: `out/sha256_at_end_of_build_Q.txt`. Reading `readings/Q.jsonl.gz`, exit 0.
  Comparison with `Q-a` (no `--pair`): text exit 1, JSON exit 1, stderr empty: `out/compare_Q.{txt,json}`, by class `out/p1_qcd.txt`.
  **P1 held on pair Q:** 624,337 identical, 34 differ (`GkWKBIntegration.metadata`, key `reused` alone), 0 only in A,
  1 only in B (`QCD_Consistent_Cosmology`), 0 unmatched; the rest differs only in declared volatile columns.
  The driver's `stderr.log` has the same numbers of quad warnings as `Q-a`'s (6 subdivision, 1 roundoff, 1 spill line).

### C — launched 2026-12-30 04:53:52 +0000, pid 91739

Command line, cwd and pid: `runs/C.launch.txt`. Run `var/runs/qcd-consistent-eos-04-C-20261230T045352`; manifest `git_head`
`6fec29e73…`, `git_dirty` false. Checked once after launch: pid alive, registry `running`, in the pipeline.
- C ended: registry `done`, exit 0, `problems: {}`; heartbeat 2026-12-30 07:07:52, 2 h 14 min against about 7 h expected.
  Fingerprint `0df36d03…460e30`. SHA-256 of its five files: `out/sha256_at_end_of_build_C.txt`. Reading `readings/C.jsonl.gz`.

## Sections 2.4 to 2.6 (2026-12-30, 07:08 onwards)

| Step | Output |
|---|---|
| P2 (held) | `out/p2_shape.txt`, `out/p2_counts.txt` |
| Q3, Q4, row flags, P3 (held), P4 (missed in two phases) | `out/stores.txt` (the plan check's reader), `out/q34.txt` |
| Fingerprints: three new stores, `problems: none`, each equal to its run's | `out/fingerprint_compare.txt`, `out/fingerprint_{L,Q,C}.txt` |
| Six readers on Q and C: 12 of 12 exit 0, store files identical before and after | `out/readers_{Q,C}.txt`, `out/readers_status.txt` |
| Q7 | `out/q7_cost.txt`, `out/q7_row_times_{lcdm,qcd,q_c}.txt` |
| All 25 files of the five stores match (new: as at end of build; kept: as listed) | `out/sha256_at_end_of_work.txt` |
| Registry at end: the three runs `done`, 175 runs, all finished | `out/registry_list_at_end.txt` |
| Worktree removed (`venv` link first, then `git worktree remove`); checkout still `consistent-eos-03` at `6fec29e73`, clean | |
| Lists | `KEPT_ON_MAC_STUDIO.txt`, `COPY_BACK_SHA256.txt` |

`black --check` would reformat `scripts/p2_check.py` and `scripts/q7_cost.py`; they are left as they ran.
`readers/` is left here and is in neither list's copy set.

## Deviations from the prompt

| # | What | Class |
|---|---|---|
| 1 | Scripts the earlier certification did not have: `p1_report.py` (from its `p1p2_report.py`), `p2_check.py`, `q34_report.py` (what §2.4 items 3 and 4 and P4 ask beyond the plan check's output), `fingerprint_new.sh`, `q7_cost.py`, `make_lists.py` | IMPLEMENTATION CHOICE |
| 2 | §2.5's fingerprint was taken on the three new stores, not on the two kept ones (no run at this tree records a digest for those); their files were re-hashed | IMPLEMENTATION CHOICE |
| 3 | No `set-pid` for the readers: the owner file held C's finished driver pid while they ran, as in the earlier certification | UNINTENDED DRIFT |
| 4 | Build L's start was looked at with two commands, not one (the driver's log goes to the run directory, so the first showed nothing of the pipeline) | UNINTENDED DRIFT |
| 5 | `q34_report.py` failed once (exit 1) while parsing `stores.txt`, was corrected and rerun; `out/q34.txt` is from the corrected script | IMPLEMENTATION CHOICE |
