# levin-phase-floor 08 Part B — the laptop orchestrator's dispatch and review

Records of the laptop orchestrator's own work around Part B's code commit `51ed6f69`, not the code agent's. The
scripts are left as they ran (`CLAUDE.md`'s `black` list).

- **`brief_part_b.md`** — the brief the code agent was dispatched with on 2026-12-01, as it read it (SHA-256
  `fe9fc65a…`, taken at dispatch). The agent stopped on a usage limit midway and was resumed on 2026-12-02 with a
  message naming the same brief.
- **`baselines/`** — the seven roots at the dispatch SHA `d4056584`, run serially before dispatch, with `uptime` before
  and after: AdaptiveLevin 151, ComputeTargets 781 with the known wall-clock flake failing (0.062 s, and 0.063 s
  alone in `ComputeTargets_flake_rerun.txt`, under other processes' load), CosmologyModels 39, LiouvilleGreen 156 (1
  skipped), ObjectFactories 280, RunDrivers 127, tools 64. A first pass kept only each run's last six lines and
  lost five counts; RunDrivers' and tools' files here are from it, the other five re-run with full output.
- **`review/`** — note §B's review of `51ed6f69`, on the laptop, 2026-12-02:
  - `ast_check.py` / `.out`: the module's top-level names compared by AST, docstrings removed, against the dispatch
    SHA (`git show d4056584:AdaptiveLevin/levin_quadrature.py`). Only `_adaptive_levin` and `adaptive_levin_sincos`
    changed, and the two constants were added; everything note §B names as unchanged is unchanged.
  - `new_modules.txt`: the two new test modules, verbose, 15 tests, OK.
  - `replay_mine.txt`: the agent's `replay_review_08.py` re-run at the commit with a clean tree, from the hashed
    captures of prompt §9.3.5's six calls: 6 of 6 equal to VKDH5's records, every list equal to the readers' and its
    recorded SHA-256; R2-28 0.000132, `h-1e-8-0-33853` #4 0.00072, `d:h-1e-7-2-1577|a18` 0.0036, all honest. The
    values agree with §9.3.5's table, which was written from Part A″'s records before Part B.
  - `breakages/`: breakages (i), (ii), (iii), (vi) and (vii) at thresholds 6 and 1, applied by the orchestrator, each
    module run, each file restored with `git checkout` and the tree clean after: failing 5, 3, 8, 8 (7 and an error),
    2 and 3 tests, each caught by the test §3 names.
  - `roots/`: the seven roots at the commit, serially: 163, 784, 39, 156 (1 skipped), 280, 127 and 64, all OK; the
    flake passed at 0.053 s.
- **`c0/`** — note §C.0's inputs, checked read-only on the Mac Studio on 2026-12-02 for §C.5:
  `build_manifest.py` makes `manifest.tsv` (4,458 files) from the lists in git; `check_inputs.py` hashes each on the
  Mac Studio from stdin; `check_inputs.out`: R33's five store files, 07d's census run directory (149 files, 149 on
  disk), its K0 run directory (5), the scratch copy (5) and VKDH5's 4,294 replay records, all equal; no `-wal` or
  `-shm` beside R33.
