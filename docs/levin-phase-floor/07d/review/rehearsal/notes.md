# 07d Part C — orchestrator's review of the rest of the rehearsal (S3, S1, S2, S4, the replay, readers, release)

2026-11-25, ~09:50 UTC. The user's word past stop 1, relayed by the laptop: *"Yes, continue the rehearsal agent through
S1–S4 and release"*.

1. **The replay** `levin-phase-floor-07d-r33-replay-20261125T085632`: `done`, exit 0, 8 of 8, 08:56:32Z–09:32:37Z,
   stderr empty; waited on pid 66603 by one background `kill -0` loop.
2. **My check of the replay against R33's store** (`replay_check_own.txt`, `scripts/replay_check_own.py` b849b65d… then
   439b50f7… after adding the group label to break twin-group ties): 864 units, all `done`, keys equal to the store's
   rows, every unit at tree head 80804e75 with an empty status. Row total, total_abserr, analytic_rad and
   total_converged equal R33's in float.hex: 864 of 864. Group records: 3,105 of 3,105 matched by exactly one call on
   (1+z)·value, (1+z)·abserr, converged, phase_limited, regions (710 had a twin call equal in every field, decided by the
   group label). Analytic blocks: 10,072 of 10,072 matched (abserr, converged, phase_limited, regions), none ambiguous.
3. **The counts**, summed over the matched calls, equal the agent's table: group 568,477 CC solves (3,091 calls), 89,036
   gate route changes (2,830), 513,022 noise set (3,085), 0 resampled; analytic 78,415 (9,808), 13,149 (8,040), 4,256
   (3,282), 0.
4. **My exact re-score** (`s1234_exact.txt`, `scripts/s1234_exact.py` d0245a67…, Fractions):
   - S3 rows: 864 finite in both, 571 moved, 0 violations, 229 smaller declarations, largest 0.0368689309 at
     (1e6, 1e5, 1e6; z 2284.25). S3 group records: 3,105, 3,089 values moved, 0 violations, 1,453 smaller, largest
     0.737152091 (316228, 1e6, 1e6; z 3.65e7, subinterval 1, G−q−r).
   - S1: 12 of 12 converged, located, honest (worst 0.0586253, w06), each value and abserr equal to R33's stored group
     record ×(1+z); references equal 06g's V1 `fcc_r2`; none equal to R32.
   - S2: 0.0185882 and 0.166822, both located; references equal 07c's and appear in 07's `p1_row{1,2}.json`; each value
     matches one R33 group record (G+q+r).
   - S4: 4 of 4 located, no guarded region, converged, abserr/converged/regions equal R33's store; ratios 1.31433e-4,
     4.12209e-4, 2.20624e-5, 4.69492e-4; references equal 07c's and appear in R29's block-reference files.
   All agree with the agent's figures to every printed digit.
5. **Lock and Ray**: `status` free (`checks/lock_after_rehearsal.txt`), `ray-processes` empty
   (`checks/ray_processes_after_rehearsal.txt`).
6. **Integrity** (`integrity.txt`): R32's five files OK against the recorded list; R33 equal to its post-build hashes; no
   wal/shm/journal; worktree clean at 80804e75; registry 112 runs, all finished; nothing newer than the dispatch marker
   outside the 07d rehearsal/review paths, R33's store and R33's run directories.

**Accepted:** the agent's deviations 1–21 as classified (1 is my dispatch error; 3 and 13 are UNINTENDED DRIFT, redone,
harmless). Its issues 1–5 go to the records commit; none is a stop.
