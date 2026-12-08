# 08 Part C — orchestrator's checks at planned stop 1 (2026-12-02, ~14:00 UTC)

Mac Studio orchestrator, own readers (`scripts/outside_qsi_read.py` and `scripts/qsi_compare_07c.py`, 07d's stop-1
readers copied unchanged; the latter's labels "R29"/"R30" mean A = R33, B = R34). Marker `review/MARKER_dispatch`
touched 10:27:46Z.

**Before dispatch** (`checks/protected_before_summary.txt`): the 4,458 recorded inputs (R33's 5 store files, 07d's census
run directory 149, its K0 run directory 5, the scratch copy 5, VKDH5's replays 4,294) all OK; 61,913 further files hashed
(`checks/extra_before.sha256`: R29–R32, A3 v2, 07's–07c's census run directories, refs7's and diag5's run directories, 08's
`measurement/` and `measurement-add/`); no `-wal`/`-shm`. Lock free, no Ray process, registry 129 runs all finished,
load ~19 from Spotlight and WindowServer. Part A″'s worktree `SecondaryGWKit-lpf08-6afe63f` still exists (§C.0 says
removed at dispatch); not touched.

The rehearsal agent stopped once on a usage limit after R34 finished; it was resumed and found only the end-of-run
check done. The laptop relayed the user's "Try again".

1. **R34** `levin-phase-floor-08-r34-08-20261202T103054`: `done`, exit 0, 10:30:54Z–11:26:13Z. Argv equals R33's except
   `--database`, `--job-name levin-phase-floor-08`, `--register r34-08`, `--purpose`, `--prompt 08`
   (agent's `out/launch_r34_argv.diff`); git_head 2fe8c438, git_dirty false.
2. **Fingerprint**, re-run without `--write` (`fingerprint_r34.txt`): `1b332ffa…`, problems none. R34's files hash the
   same before and after (`r34_files_before_fp.sha256`).
3. **S0′**: `git diff --stat 2e6fee05 d4056584 -- . ':!docs' ':!prompts'` lists only `CLAUDE.md` (re-run myself).
   `levin_quadrature.py` `b472367d…`, `QuadSourceIntegral.py` `9bf305e2…` in the worktree.
4. **`tools.store_value_diff` R33 R34 --json**, re-run: exit 1 (differences), byte-identical to the agent's (`73bf2e08…`).
5. **Outside `QuadSourceIntegral`** (`outside_qsi.txt`): no row in one store only, no unmatched row, no column in one
   store only, no unresolvable column. Every value table identical: 360,462 rows, 0 differing. Differences only in timing
   columns, `label`, `GkSource.parents_digest` (291) and `GkWKBIntegration` `metadata` (`rho_evals`, `rho_reused`) with
   `stage_1_RHS_evaluations` (24 rows; 32 at 07d). §9.3.4's "outside nothing moves" holds.
6. **Inside `QuadSourceIntegral`** (`qsi_compare.txt`): 864 rows, keys equal; 328 identical, 536 moved; `total` 528,
   `total_abserr` 528, `analytic_rad` 203, `WKB_Levin_num_regions` 61, max depth 1, `total_phase_limited` 1 row (3 group
   records False → True); `total_converged` up 0, down 0 (864 → 864); no record `converged` flip; largest |Δtotal| 0.0920
   of abserr₃₃ and 0.0868 of abserr₃₄, at k = 1e6, z = 47846.4; no row with |Δ| beyond the sum of the two abserrs. **Four
   group records** move past the sum of their two abserrs: 1.145, 1.088, 1.065, 1.019 (k 1e6 or 3.16e5, rtol 1e-7, regions
   up in each). Guard counts unchanged. Summed regions over Levin records 183,569 → 183,938. Levin records differing:
   2,081 group, 247 analytic. All agree with the agent's figures.
7. **Lock and Ray** (`lock_status.txt`, `ray_processes.txt`, each a command of its own): lock HELD by SecondaryGWKit with
   R34's purpose, owner pid 81525 not alive; `ray-processes` lists none.
8. **Integrity**: R33 and R34 unchanged by my readers (`r33_r34_before_svd.sha256`). Worktree at 2fe8c438,
   `status --short --ignored` empty. `find var -newer MARKER_dispatch` lists only R34's five store files, its run
   directory (4) and launch log, `var/levin-phase-floor-08/rehearsal/` (78) and `review/`.

**Undecided at stop 1:** §9.3.4's "a row moves only if one of its calls has `num_knot_checks` above 0" — the store does not
hold the counts; it needs the replay of R34's records.

**Cost:** R34's QSI stage 53m 4s against R33's 25m 41s (2.07×), with 1.002× the summed Levin regions.
2026-12-02: laptop relayed the user's word at stop 1: "Yes, please continue". Part A″'s worktree SecondaryGWKit-lpf08-6afe63f was removed from the laptop on the user's word after my pre-dispatch check (laptop's correction).
