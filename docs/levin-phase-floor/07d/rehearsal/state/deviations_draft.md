# Deviations, drafted as they arise (classified before each report)

1. **The launcher.** The dispatch names `RunDrivers/scoped_pipeline_run.py` for R33, "as 07c's R32 was launched".
   R32 was launched by `RunDrivers/quadsource_atol_sweep.py --build --rehearsal` (its manifest argv; 07c's
   `out/commands.log`), which loads `RunDrivers/scoped_pipeline_run.py` by path and runs `main.py` under its
   machinery; the rehearsal scope (3 k over 1e5-1e6/Mpc, zend 250) exists only behind `--build --rehearsal`, and
   07 section 5 asks for "06m's command line", the chain's. R33 was launched with R32's command line, changed only
   in `--database`, `--job-name`, `--register`, `--purpose` and `--prompt`. **STRUCTURALLY REQUIRED** (the
   fingerprint and the comparison against R32 need R32's build; `scoped_pipeline_run.py` alone has no rehearsal
   scope). Reported to the orchestrator at the launch.
2. **02-stores-before's two comparisons** were loosely posed (07c's `state/stores_sha256_final.txt` holds R29-R31
   only, so its diff printed R32's five lines; the grep of 07c's KEPT caught a directory header line). Both were
   re-made exactly in `out/02b-stores-before-recheck.txt`, which passes; the first output is kept as written.
   **IMPLEMENTATION CHOICE.**
   (Deviation 1 accepted by the orchestrator at stop 1's resumption as STRUCTURALLY REQUIRED: the dispatch named the
   wrong launcher.)
3. **The classifier's first run on the normalised JSON named a wrong path** (`..._r32_r33_labels_normalised.json`
   for `..._r32_r33.labels_normalised.json`, a typing slip in a shell loop): FileNotFoundError, exit 1, no
   classification. It was re-run alone with the right path; the failed run's output and stderr files were
   overwritten (their content, a header, a traceback and `exit 1`, is in `out/commands.log`). **UNINTENDED DRIFT.**
4. **The tabulation carries no `num_cc_*` counts.** QuadSourceIntegral (unchanged at 80804e75) does not write the
   four counts into the store, so section 9.4.5's "a row past its bound is reported with its calls' three counts"
   and section 5 item 4's route changes and estimates can come only from a replay of R33's records, after stop 1.
   **STRUCTURALLY REQUIRED.**
5. **S3's scorer was run twice.** The first version (a2cacabd) added (a) the smaller declarations and (b) every Levin
   record; (b) found the analytic blocks carry no stored value. The generator was rewritten to add (c), the analytic sum
   (analytic_rad against analytic.abserr), and re-run (79c63608). The row-level verdict is identical in both; the first
   run's outputs are kept as `out/s3_scores.first_run.*`. **IMPLEMENTATION CHOICE.**
6. **S3 is scored with 07c's scorer, generated with the tags shifted**, 07c's section 9.5 named row removed (07d's
   section 9 names none) and three descriptive additions marked "prompt 07d". **IMPLEMENTATION CHOICE.**
7. **The replay covers every R33 row (864) and checks every Levin record (13,177)**, where 07c's covered 203 rows (the
   located rows, P1, the w rows, the block rows and the row of interest). The counts are wanted on every call, and the
   full check certifies the replay against the whole store. An analytic block matched by more than one call of its name,
   each equal to the record in every compared field, is counted as reproduced and reported. **IMPLEMENTATION CHOICE.**
8. **The capture harness is 07c's on-disk copy**, `prov.py` pointed at the tree and R33, `worker.py` with `cc_07d` and
   route_07a's threshold at `CC_GATE_PHASE_VARIATION` (the copy read `LQ.SIX_PI`, which 2e6fee05 removed), each marked
   "prompt 07d r33"; `replay07d_r33.py` generated from 07c's driver (81 tag shifts). **STRUCTURALLY REQUIRED** (the
   threshold), otherwise **IMPLEMENTATION CHOICE.**
9. **Block pass 1 (the pilot) ran in session** (70.9 s), as 07c's did, and checked the harness on 2e6fee05 before the
   long run. **IMPLEMENTATION CHOICE.**
10. **The replay runs as a registered run** (slug `r33-replay`) by 07c's `run_06j.py` (unchanged) and a `launch_r33.py`
    from 07c's `launch_r32.py`; `run_06j.py` appends each command's output to `out/commands.log`. **IMPLEMENTATION CHOICE.**
