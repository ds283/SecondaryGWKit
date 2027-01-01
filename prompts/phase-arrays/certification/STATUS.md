# phase-arrays prompt 02, the Mac Studio part, on mps026298

Checkout `handover-remedial` at `d4f58fffb48d7b8be5561a4c25710e161b5bc3a5` (not moved, nothing committed, clean at the
end). Worktree `/Users/ds283/Documents/Code/SecondaryGWKit-pa02`, detached at the same commit, removed at the end.
All times are +0000. Every path below without a folder is under `var/phase-arrays-02/`.

## Result

| | C (`QCD_Consistent`) | L (`LambdaCDM`) | Q (`QCD_Cosmology`) |
|---|---|---|---|
| **P1** (values) | held | held | held |
| rows identical / differing | 544,317 / 28 | 371,415 / 28 | 624,340 / 32 |
| only in A, only in B, unmatched | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| what differs | `GkWKBIntegration.metadata`, key `reused` alone | the same | the same |
| **P2** evaluations, regions (before = after, no row differs) | 685,628; 86,256 | 448,201; 56,436 | 1,687,245; 218,307 |
| summed `compute_time`, s, before → after | 46,534.2 → 6,486.0 (**7.18×**, P3 held) | 10,821.0 → 3,055.3 (3.54×) | 145,639.1 → 42,886.9 (3.40×) |
| summed `WKB_Levin_elapsed`, s | 43,386.3 → 4,096.6 (10.59×) | 8,137.3 → 1,193.7 (6.82×) | 141,890.2 → 39,986.5 (3.55×) |
| summed `analytic_compute_time`, s | 3,001.4 → 2,225.6 (1.35×) | 2,662.1 → 1,837.8 (1.45×) | 3,303.0 → 2,441.4 (1.35×) |
| share after: Levin / analytic / rest | 63.2 / 34.3 / 2.5 % | 39.1 / 60.2 / 0.8 % | 93.2 / 5.7 / 1.1 % |
| wall, before → after | 2 h 14 m → 22 m 55 s (5.85×) | 32 m 35 s → 10 m 53 s (2.99×) | 6 h 54 m → 2 h 06 m (3.29×) |
| source-integral stage, s | 7,813 → 1,132 | 1,826 → 525.3 | 24,560 → 7,273 |
| rows slower than before | 250 of 1,062 | 192 of 864 | 239 of 1,161 |
| — with a Levin part | 0 | 0 | 0 |
| — summed excess; largest, s | 4.12; 0.19 | 0.34; 0.006 | 3.78; 0.12 |
| — longest of those rows, before → after, s | 0.158 → 0.313 (maxima of each column) | 0.020 → 0.023 | 0.409 → 0.495 |
| fingerprint (= run's, = before build's by its leading digits) | `0df36d03…460e30` | `f9285384…cbe69` | `a86a03cf…c46126` |

Sources: `out/p1_{C,L,Q}.txt`, `out/cost_{C,L,Q}.txt` (every slower row, how `compute_time` divides, row ratios),
`out/times.txt` (wall and every stage), `out/slower_rows.txt`, `out/fingerprint_compare.txt`.

**Q3:** every slower row is one with no Levin part, all under 0.5 s in both builds. The cause was not looked for.

**Worker memory** (`out/memory.txt`; `ps` rss, once a minute, every descendant of the driver): the largest of the six
source-integral workers was 683 MB on C, 428 MB on L and **618 MB on Q** (MB = 10⁶ bytes). rss is the whole process,
shared object-store pages included, and is sampled, so it is neither the private memory of a row nor a true maximum. It
does not compare directly with 01a's estimate of 270 to 380 MB for the longest row. Ray's spill and restore workers
reached 907 MB on Q and 1,206 MB on C.

## Set-up (2026-12-31, from 23:12:06)

- Registry: 177 runs, all finished. Disk: 122 GB free. Lock free (`status`, exit 0). `out/setup_checks.txt`.
- Worktree: `git worktree add --detach ../SecondaryGWKit-pa02 d4f58fffb`; `venv` symlinked; `git status --short` empty
  (no `info/exclude` line was needed).
- `git diff --name-only 6fec29e73 HEAD` and `… 6fec29e73 d24535667` (both outside `prompts`, `docs`) list the same
  16 files. `d24535667..HEAD` changes a comment in `GkSourcePolicyData.py` and a docstring in `GenericEOS.py` only.
  Code commits in `6fec29e73..d24535667`: `5cf1b486c`, `d24535667`. `out/diff_names_base_head.txt`,
  `out/diff_names_base_01a.txt`, `out/diff_01a_head.patch`, `out/code_commits_base_01a.txt`.
- Before side: 15 store files and 3 readings match `KEPT_ON_MAC_STUDIO.txt`: `out/before_side_check.txt`, exit 0.

## Lock steps (output in `runs/lock.log`, which has no times of its own)

| Time | Step | Exit |
|---|---|---|
| about 23:13 | `acquire` | 0 |
| about 23:13 | `set-pid 7565` (C) | 0 |
| about 23:39 | `set-pid 11033` (L) | 0 |
| about 23:52 | `set-pid 12270` (Q) | 0 |
| 01-01 about 02:00 | `ray-processes --ray-temp-dir /tmp/ray-sgk` (listed nothing) | 0 |
| 01-01 02:00 | `release` | 0 |
| 01-01 02:00 | `status` (free) | 0 |

## Builds

Command line, cwd and pid of each: `runs/{C,L,Q}.launch.txt`. Each manifest: `git_head` `d4f58fffb…`, `git_dirty` false.
Each was checked once, about 90 s after launch (pid alive, registry `running`, in the pipeline), then waited for by
one background `scripts/wait_and_watch.sh PID SLUG`. No traceback in any driver log.

| Slug | Run | pid | Launched | Last heartbeat | State, exit | Reading, comparison |
|---|---|---|---|---|---|---|
| C | `phase-arrays-02-C-20261231T231314` | 7565 | 12-31 23:13:14 | 23:36:09 | `done`, 0 | read exit 0 (23:37:21); text 1, JSON 1, stderr empty |
| L | `phase-arrays-02-L-20261231T233844` | 11033 | 12-31 23:38:44 | 23:49:37 | `done`, 0 | read exit 0 (23:50:47); text 1, JSON 1, stderr empty |
| Q | `phase-arrays-02-Q-20261231T235128` | 12270 | 12-31 23:51:28 | 01-01 01:57:30 | `done`, 0 | read exit 0 (01:58:52); text 1, JSON 1, stderr empty |

L was launched after C's comparison and P2 sums, Q after L's. Fingerprint `problems: {}` in each run's status.

## After the builds

| Step | Output |
|---|---|
| Fingerprints without `--write`, three new stores: `problems: none`, each equal to its run's | `out/fingerprint_{C,L,Q}.txt`, `out/fingerprint_compare.txt` |
| The 15 new store files equal their end-of-build SHA-256; the 18 kept files still match | `out/sha256_at_end_of_work.txt`, both exit 0 |
| Registry at end: 180 runs, all finished; the three runs `done` | `out/registry_list_at_end.txt` |
| Worktree removed (`venv` link first, then `git worktree remove`), exit 0 | |
| Lists | `KEPT_ON_MAC_STUDIO.txt`, `COPY_BACK_SHA256.txt` |

## Things noticed, not followed up

- **Log counts of `IntegrationWarning`** (`out/stderr_counts.txt`): C 12 lines before, 8 after; L 0, 0; Q 14, 14. On
  C the new log carries Ray's `[repeated 3x across cluster]` de-duplication and the old one does not; the two counts
  were not reconciled warning by warning.
- **Object spilling:** the new C build spilled 2,069 MiB (the old C log has no spill line); Q spilled before (one line)
  and after (one line).
- The stores have no registry sidecar (`<store>.manifest.json`), so `store fingerprint` reports `recorded: none`.
  The comparison above is with the digest in each run's `status.json`.

## Not done

- The six `extract_*.py` readers of `qcd-consistent-eos` 04 §2.5 were not run on the new stores (the dispatch did not
  ask for them). The direct solution of its §2.1 was not run.
- No value was checked beyond `tools.store_value_diff`: the columns and keys the factories declare volatile were not
  compared, and neither was anything no store holds (`OneLoopIntegral` has no row).
- Timings are one build each, on a machine that also serves a website's object store.

## Deviations from the prompt

| # | What | Class |
|---|---|---|
| 1 | Scripts the earlier certification did not have: `cost_report.py` (P2, P3, Q2 to Q4), `times_report.py` (from its `q7_cost.py`), `memory_report.py`, `wait_and_watch.sh`; run through `black` before use, `wait_and_watch.sh` and the other shell scripts excepted | IMPLEMENTATION CHOICE |
| 2 | Memory was noted on all three builds, not on Q alone, and over every descendant of the driver | IMPLEMENTATION CHOICE |
| 3 | No `set-pid` for the readings and fingerprints (no Ray): the owner file held Q's finished pid while they ran | IMPLEMENTATION CHOICE |
