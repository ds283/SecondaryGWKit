# 07d Part C — orchestrator's checks at planned stop 1 (2026-11-25, ~03:35 UTC)

Mac Studio orchestrator, own readers. Marker `review/MARKER_dispatch` touched 02:11:42Z (made in the session scratchpad,
copied here with `cp -p` once the user approved `review/`, relayed by the laptop: *"Yes, it can write its review
records there"*).

**Before dispatch** (`checks/protected_before_*`): the 4,379 recorded input files — R32's five store files, 07c's census
run directory (149 files), the scratch copy (5), V93T10's replay records (4,220) — all OK against their recorded lists;
149 files in the run directory and 4,220 replay files on disk; 80,983 further files hashed (`checks/extra_before.sha256`:
R29, R30, R31, A3 v2, 07a's and 07b's census run directories, 07d's `measurement/` and `measurement-a2/`, 07c's
`compare_census_calls.calls.jsonl`); no `-wal`/`-shm`. Lock free, no Ray process, registry 110 runs all finished,
load 21 from Spotlight indexing (`mdworker_shared`), no other project's run.

1. **R33** `levin-phase-floor-07d-r33-07d-20261125T024452`: `done`, exit 0, 02:44:51Z–03:12:43Z. The argv equals R32's
   (`RunDrivers/quadsource_atol_sweep.py --build --rehearsal … --atol 1e-32 --rtol 1e-7 --cpus 6`) except `--database`,
   `--job-name levin-phase-floor-07d`, `--register r33-07d`, `--purpose` and `--prompt 07d`; `git_head` 80804e75,
   `git_dirty` false. My dispatch named `scoped_pipeline_run.py`; that was my error, and the agent's deviation 1
   (STRUCTURALLY REQUIRED) is accepted.
2. **Fingerprint**, re-run without `--write` (`fingerprint_r33.txt`):
   `1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`, problems none; R33's files hash the same before
   and after (`r33_files_before_fp.sha256`).
3. **S0′**: `git diff --stat 67b5af74 ca1d8cfa -- . ':!docs' ':!prompts'` lists only `CLAUDE.md` (re-run myself);
   `ca1d8cfa..2e6fee05` touches `levin_quadrature.py` (90e2cd3a…, equal in the worktree) and `AdaptiveLevin/tests/`
   only; `2e6fee05..80804e75` outside docs/prompts is empty.
4. **`tools.store_value_diff` R32 R33 --json**, re-run: exit 1 (differences), byte-identical to the agent's
   (`27e70d02…`).
5. **Outside `QuadSourceIntegral`** (`outside_qsi.txt`, `scripts/outside_qsi_read.py`, my own reading): no row in one
   store only, no unmatched row, no column in one store only, no unresolvable column. Every value table identical:
   360,462 rows, 0 differing. Differences only in timing columns, `label`, `GkSource.parents_digest` (291) and
   `GkWKBIntegration` `metadata` (`rho_evals`, `rho_reused`) with `stage_1_RHS_evaluations` (32 rows; 26 at 07c).
   §9.4.5's "outside nothing moves" holds.
6. **Inside `QuadSourceIntegral`** (`qsi_compare.txt`, `scripts/qsi_compare_07c.py`, 07c's orchestrator's stop-1 reader
   copied unchanged; its labels "R29"/"R30" mean A = R32, B = R33): 864 rows, keys equal; 205 identical, 659 moved;
   `total` 571, `total_abserr` 573, `analytic_rad` 593, `WKB_Levin_num_regions` 563, max depth 462,
   `total_phase_limited` 28; `total_converged` up 2, down 0 (862 → 864); record flips: 2 group records False → True;
   largest |Δtotal| 0.0696 of abserr₃₂ and 0.0784 of abserr₃₃, at k = 1e6, z = 2284.25; no row and no Levin record
   with |Δ| beyond the sum of the two abserrs (S3's quantity, not scored here); guard counts: located points unchanged
   (44 group, 400 analytic, 202 rows), window pieces 562 → 273 (group) and 2,515 → 1,902 (analytic), 0 guarded regions
   in both; summed regions over Levin records 211,594 → 183,569; two group records with bit-equal value and abserr up
   1.515× and 2.83× (one region each, no location). All agree with the agent's figures.
7. **Lock and Ray** (`lock_status.txt`, `ray_processes.txt`, each a command of its own): lock HELD by SecondaryGWKit
   with R33's purpose, owner pid 49111 not alive; `ray-processes` lists none.
8. **Integrity**: R32 equal to its recorded hashes; R32 and R33 unchanged by my readers; no journal or sidecar. Worktree
   at 80804e75, `status --short --ignored` empty. `find var -newer MARKER_dispatch` lists only R33's five store files,
   `var/levin-phase-floor-07d/rehearsal/` (71), `review/` (16), R33's run directory (4) and its launch log.

**Cost:** R33's QSI stage 25m41s against R32's 11m19s (2.27×), with 0.868× the summed Levin regions; §9.4.4 measured
2.32× wall on Part A′'s calls.
