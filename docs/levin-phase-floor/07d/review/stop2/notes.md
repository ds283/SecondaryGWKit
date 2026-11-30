# 07d Part C — orchestrator's checks at planned stop 2 (2026-11-25, ~10:45 UTC)

1. **The k0 run** `levin-phase-floor-07d-k0-20261125T100420`: `done`, exit 0, 11 of 11, 10:04:20Z–10:27:22Z, stderr empty;
   waited on pid 80350 by one background `kill -0` loop. The registry records `git_head` 28ebaf07 (the driver's cwd is
   under the main checkout's `var/`), as 07c's k0 and the R33 replay do; the workers' hello records carry h's head
   80804e75 with an empty status (agent's deviation 11).
2. **Re-runs** (`../stop2_reruns.sh`, `../stop2_reruns.out`; the census agent's harness, run by me with outputs here;
   10:33:58Z–10:37:42Z; worktree `status --short --ignored` empty after; nothing written outside `review/`):
   - two K0 units at the parent, chosen by me and not the agent's: `h-1e-7-3-1040` (18 Levin calls) and
     `h-1e-8-0-12617` (23). Each equals 07c's census unit (`ck07c_lines.jsonl`, grepped read-only from checkpoint
     `33d94ce2…`) in every Levin call's value and abserr (hex), `converged`, `num_regions`, `max_depth`, and in `total` and
     `total_abserr`; the four counts are absent at the parent (not 0) and absent in 07c's records;
   - one unit where the change acts, `h-1e-8-0-13772` (one of K0's eight newly converged group calls), run twice at h
     in fresh workers: identical in every call and both totals; equal also to the agent's K0-at-h record of the unit
     (my first grep used the wrong unit prefix and found nothing; corrected, both outputs kept). 17 of its 21 calls act,
     4 are untouched, and the 4 equal 07c's census. Against 07c, 9 calls move: group #1 unconverged at 125 regions,
     depth 20 → converged at 76, depth 16; analytic #7/#9 keep their value to 3 ulp while abserr falls from 0x1.78p-61
     to 0x1.c0p-77.
   - Reader: `scripts/compare_stop2.py` (my own, adapted from 07c's); results `compare_stop2.txt`.
3. **The predictions** (`census/state/predictions.md`, `4a79e565…`, mode 0444): mtime 10:30:34.44Z, after the latest Z0
   output (`out/z0c4/compare_det.json`, 10:27:21Z) and before any census run (none exists). Its four verbatim blocks
   (§6 lines 736–761, §9.4.5 1162–1199, §9.4.7 1236–1240, §8 782–786) each equal the prompt's lines exactly
   (`predictions_verbatim.txt`, `scripts/check_predictions_verbatim.py`). Its part 5 readings were read: they follow the
   prompt (Z1 untouched iff `num_cc_solves` is 0; Z4 holds except R2-28 as §9.4.5 says; Z8 on V93T10's records).
4. **The projection** (agent: 81,345 s central, 86,663 s highest, from K0 at h): my rough check from the K0 walls alone,
   h over parent 2.133 (2,046.8 s / 959.5 s), gives 43,080 × 2.133 = 91,896 s (25.5 h); the worst unit ratio, 2.77,
   would give 33 h. All are within 48 h (`projection_sanity.txt`).
5. **Protected files at stop 2** (`checks/protected_stop2_*`, `checks/extra_stop2.sha256`, 10:33–11:02Z): the 4,379 recorded inputs all OK (R32, 07c's census run directory 149 files, the scratch copy, V93T10's 4,220); the 80,983 further files (R29–R31, A3 v2, 07a's and 07b's census run directories, 07d's `measurement/` and `measurement-a2/`) byte-identical to the before-list; no `-wal`/`-shm`. Lock free; registry 113 runs, all finished.

## The user's ruling at stop 2 (relayed by the laptop orchestrator, 2026-11-25)

The user's words, verbatim: "Yes, accept the Z0(3) reading and launch the census".

Z0(3) is recorded as the agent has it: the quiet unit is `h-1e-7-2-1634`, the K0 unit with the most
untouched calls (20 analytic untouched, 3 group acted); no unit in 07c's census is untouched in every
call. The agent's deviation 4, STRUCTURALLY REQUIRED, accepted by the user. The census agent is resumed
to launch the census as dispatched.
