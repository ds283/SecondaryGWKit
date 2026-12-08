## Part C §5: rehearsal R34 on the Mac Studio

**Subject:** levin-phase-floor prompt 08, Part C, §5 — rehearsal R34 at the code commit `51ed6f69` (variant VKDH5),
against the parent rehearsal R33. Mac Studio (mps026298), worktree `SecondaryGWKit-lpf08-2fe8c43` detached at the
dispatch SHA `2fe8c438`. Records committed by the orchestrator; this agent committed nothing.

**Result:** every check of §5 holds.
- S0′ holds, R34 gives `1b332ffa…`, and nothing outside `QuadSourceIntegral` moves beyond the four volatile kinds.
- §9.3.4's prediction holds: a row moves only if one of its calls has `num_knot_checks` above 0.
- S3, S1, S2 and S4 hold. The readers exit 0 and leave the store unchanged.
- The replay reproduces all 13,177 Levin records and all 864 rows of R34 bit for bit.
- The lock is released.

Dispatch: `var/levin-phase-floor-08/review/dispatch_rehearsal_agent.md` (the orchestrator's). Every command is in
[`out/commands.log`](out/commands.log). The turns were:
1. the gate and R34's launch;
2. planned stop 1, after R34's comparison with R33;
3. after the user's "Yes, please continue": S3, the replay's launch, then S1, S2, S4, the knot scoring, the readers
   and the release.

### What shipped

Nothing in the repository. Everything is under `var/levin-phase-floor-08/rehearsal/`, as listed below. The store and the
run directories are listed in [`KEPT_ON_MAC_STUDIO.txt`](KEPT_ON_MAC_STUDIO.txt).

- **R34**, run `levin-phase-floor-08-r34-08-20261202T103054`.
  - Launched 10:30:53Z with R33's command line, with only the five names changed
    ([`out/launch_r34_argv.diff`](out/launch_r34_argv.diff)): driver pid 81525, `sh` pid 81521.
  - Finished `done`, exit 0, at 11:26:13Z: 55.3 min, against R33's 27.9.
  - `QuadSourceIntegral`'s stage took 53 m 4.0 s, against R33's 25 m 41.4 s. Every other stage was within 3 s
    ([`out/stage_timings_r33_r34.diff`](out/stage_timings_r33_r34.diff)).
  - Fingerprint `1b332ffa…`. Store primary `2ea1c439…`.
- **The replay**, run `levin-phase-floor-08-r34-replay-20261202T135335`: 8 of 8 commands exit 0, 3692.6 s for the
  replay stage. It is 07d's harness, changed where marked "prompt 08 r34" ([`out/harness_edits_08.diff`](out/harness_edits_08.diff)).
  - Each call records `knot_08`: the four counts of §1.4, the length of its knot list and whether its span is reversed.
  - The check writes, for every row, the counts summed over every call of its unit (`rows_knot_08` in
    `out/replay_calls.checks.json`).
- **Scripts** ([`scripts/`](scripts/)), each with its diff against 07d's copy in `out/`.
  - Generated from 07d's by `scripts/gen/*.py`, with asserted replacements: `s0prime.py`, `normalise_jobname_labels.py`,
    `tabulate_qsi_r33_r34.py`, `qsi_summary_r33_r34.py`, `s3_score.py`, `capture/replay08_r34.py`, `launch_r34.py`,
    `s1_score_r34.py`, `s2_score_r34.py` and `block_score_r34.py`.
  - Copied unchanged: `classify_non_qsi.py`, `run_06j.py`, `block_reference_r30.py` and `run_readers_worktree.sh`.
  - New: `knot_counts_r34.py`, `pilot_look_blocks1.py` and `replay_row_totals_look.py`.

### Predictions and verdicts

| Rule (prompt 08 §5, §8, §9.3.4, §9.4; 07d §5 items 1–6 with R33 for R32 and R34 for R33) | Measured | Verdict |
|---|---|---|
| **S0′.** `git diff --stat 2e6fee05 d4056584 -- . ':!docs' ':!prompts'` lists nothing the build imports | `CLAUDE.md` only ([`out/s0prime.json`](out/s0prime.json)) | **holds** |
| R34's fingerprint is `1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7` | It is, in `status.json` and in my own re-run without `--write`. Its 21 classes equal R33's | **holds** |
| **Outside `QuadSourceIntegral`:** every value table identical, every other difference of the four volatile kinds, no row in one store only (§9.3.4: "nothing moves", no provider changes) | 360,462 value-table rows identical; 0 unclassified. The differences are timing, label (job-name prefix normalised in a copy), `rho_reuse` (24 GkWKBIntegration rows) and `parents_digest` (291) ([`out/classify_non_qsi_r33_r34_labels_normalised.txt`](out/classify_non_qsi_r33_r34_labels_normalised.txt)) | **holds** |
| **Inside it,** every moved row tabulated, with the `total_converged` changes in each direction | 328 rows unmoved and 536 moved: `total` in 528, `total_abserr` in 528, `analytic_rad` in 203 (8 rows in that only). Regions 121,084 → 121,453; maximum depth changed in 1 row (6 → 7); no row at depth 20 in either. **`total_converged`: 0 up, 0 down**, and no record's `converged` changed ([`out/qsi_tabulation_r33_r34.txt`](out/qsi_tabulation_r33_r34.txt), [`out/qsi_summary_r33_r34.txt`](out/qsi_summary_r33_r34.txt)) | tabulated |
| **§9.3.4:** a row may move only if one of its calls has `num_knot_checks` above 0; every other row equals R33's | Moved with a call with a check: 536. Moved with none: **0**. Unmoved with a call with a check: 25. Unmoved with none: 303 ([`out/knot_counts.txt`](out/knot_counts.txt)). The same holds at record level: 0 records differ whose call had no check | **holds** |
| **S3.** \|t34 − t33\| ≤ e33 + e34 on every row with finite abserr in both, evaluated exactly | 864 scored, 0 violations; largest 0.0447, at (1e6, 1e5, 1e6; z 47846.43) ([`out/s3_scores.txt`](out/s3_scores.txt)) | **holds** |
| §5: every row whose new declaration is smaller and fails S3, reported with its calls' refusals and counts | 21 rows have e34 < e33; **none fails** (largest 0.0105). The counts of all 21 are in `out/knot_counts.txt` | none to report |
| §9.3.4: a row past its bound, reported with its calls' `num_knot_checks` | None past its bound | none to report |
| §9.4: a call given knots over a reversed span is listed | 0 of 13,177 calls. All 13,177 were given knots; 5,360 analytic calls got an empty list | none |
| **S1.** V1's twelve locate z ≈ 10211 and are honest against 06g's references | 12 of 12 locate (within 8.52e-6 of z = 10211.3179; spacing ≥ 31.0); 12 of 12 honest, largest 0.0477 (w10); 0 of 12 equal to R33's ([`out/s1_scores.txt`](out/s1_scores.txt)) | **holds** |
| **S2.** P1's two rows locate within one spacing and are honest against `p1_references` | \|x − x_s\| 7.09e-9 and 5.56e-9 against 4.12e-3; ratios 5.66e-5 and 1.57e-4 (R33: 0.0186 and 0.167) ([`out/s2_scores.txt`](out/s2_scores.txt)) | **holds** |
| **S4.** R29's four guarded 2pt5 J4/Y4 blocks each locate their root, guard no leaf, and are honest against R29's block references | 4 of 4 locate the reference root bit for bit; 0 guarded; ratios 1.31e-4, 4.12e-4, 2.21e-5 and 4.69e-4. Each block equals R33's; the integrand is bit-identical to R29's capture. Each block was given 7 knots and none was checked ([`out/block_scores.txt`](out/block_scores.txt)) | **holds** |
| **The readers** on R34 exit 0, with the store byte-identical before and after | 6 of 6 exit 0; R34 identical in hashes, sizes and mtimes, with no journal ([`out/readers_check.txt`](out/readers_check.txt)) | **holds** |
| **The lock** is released and `ray-processes` lists nothing | Released 15:04:10Z; free; nothing listed ([`state/lock.log`](state/lock.log)) | **holds** |
| R33 and R34 kept; R29–R33 and A3 v2 unchanged | All equal to their before-hashes; R33 equal to 07d's KEPT ([`out/final_check.txt`](out/final_check.txt)) | **holds** |

**The replay** ([`out/cmd/r34-replay/`](out/cmd/r34-replay/)):
- 13,177 of 13,177 Levin records reproduce R34 bit for bit, and so do 864 of 864 rows' `total`, `total_abserr` and
  `analytic_rad` ([`out/replay_row_totals_look.txt`](out/replay_row_totals_look.txt)). Ray was never initialised.
- **Knot counts, group calls:** 3,105 calls; 2,081 with a check, all returning K on some leaf. 60,882 checks, 47,567
  values (leaves returning K) and 1,329,496 interval solves.
- **Knot counts, analytic calls:** 10,072 calls; 1,713 with a check, 763 returning K. 2,005 checks, 832 values and
  11,542 solves.
- **The four group records past the sum of their abserrs** (S3's descriptive (b), 1.019–1.145, each in a row that holds
  S3) were captured and checked against R34 ([`out/refcap.json`](out/refcap.json)). Each call had knot checks:

  | record | knot checks / values / solves | knots given | R34's declaration smaller? |
  |---|---|---|---|
  | (3.16e5, 1e5, 3.16e5; z 755.69) groups[3] G−q−r | 41 / 35 / 1,178 | 1,269 | no |
  | (1e6, 3.16e5, 1e6; z 755.69) groups[3] G−q−r | 48 / 39 / 1,548 | 1,369 | yes |
  | (1e6, 3.16e5, 1e6; z 1313.84) groups[1] G+q−r | 37 / 35 / 1,054 | 1,321 | no |
  | (1e6, 3.16e5, 1e6; z 760071.6) groups[1] G+q−r | 19 / 18 / 833 | 769 | yes |

### Deviations from the prompt

1. **`s0prime.py`'s tree checks were rewritten for 08's commits**, marked "prompt 08" ([`out/s0prime.diff`](out/s0prime.diff)).
   - 07d's version required the code commit to touch only `levin_quadrature.py` and its tests, the dispatch to equal the
     code commit, and nothing to change between R32's tree and the dispatch under ComputeTargets.
   - 08's code commit also touches `QuadSourceIntegral.py` and its tests, and `2fe8c438` changes `CLAUDE.md`, so those
     checks would fail on a tree the dispatch describes correctly. They now state the dispatch's facts.
   - S0′'s own logic is unchanged. **STRUCTURALLY REQUIRED.**
2. **The protected listing leaves out `var/levin-phase-floor-08/review/`**, the orchestrator's directory, which may change
   during the rehearsal. This agent never wrote there. **IMPLEMENTATION CHOICE.**
3. **`02-stores-before`'s first comparison was loosely posed.** 07d's `stores_sha256_final.txt` holds R29–R32 only, so
   R33's five lines showed as extra. It was made exact in `02b`, and no check was skipped. **UNINTENDED DRIFT**
   (corrected).
4. **The classifier's exit line goes to each run's `.stderr`**, where 07d's normalised run had it in the `.txt`. No output
   changes. **IMPLEMENTATION CHOICE.**
5. **The blocks1 pilot's look is a script file** (`scripts/pilot_look_blocks1.py`), where 07d used an inline command. It
   is read-only and makes the same checks plus the knot counts. **IMPLEMENTATION CHOICE.**
6. **The replay records more than 07d's**, marked "prompt 08 r34": `knot_08` per call, the per-row sums over every call
   of a unit, and the lists of calls given no knots and of calls with a reversed span. The store does not keep the knot
   counts, so §9.3.4's row prediction cannot be scored without them. **STRUCTURALLY REQUIRED.**
7. **`block_score_r34.py` compares the S4 calls' keyword arguments with R29's capture without `knots`**, marked "prompt 08
   r34".
   - `51ed6f69`'s `QuadSourceIntegral` passes knots (7 on each S4 block). R29's code had no such argument.
   - 07d's comparison would have read every block as differing in its keyword arguments, and failed S4 for that alone.
   - `x_span`, the other keyword arguments and the integrand at 1001 samples are still compared bit for bit, and the
     knot list's length is recorded. **STRUCTURALLY REQUIRED.**
8. **`knot_counts_r34.py` and `replay_row_totals_look.py` are new scripts**, where 07d had `cc_counts_r33.py` and an inline
   command. They score the knot prediction in every direction and check the row totals. **IMPLEMENTATION CHOICE.**

No deviation changes a verdict.

### Verification performed

- **Gate:** S0′; tree hashes; registry 129 finished; lock free, no Ray process. R29–R33, R33's run directory and A3 v2
  equal to 07d's records ([`out/00-gate.txt`](out/00-gate.txt), [`out/02-stores-before.txt`](out/02-stores-before.txt),
  [`out/02b-stores-before-recheck.txt`](out/02b-stores-before-recheck.txt)).
- **Launch:** checked once after it started ([`out/r34_launch_check.txt`](out/r34_launch_check.txt)). End checked
  ([`out/r34_end_check.txt`](out/r34_end_check.txt)). Fingerprint re-derived read-only
  ([`out/r34_fingerprint_own.txt`](out/r34_fingerprint_own.txt)).
- **Comparison:** `tools.store_value_diff --json` (exit 1, differences: 73bf2e08); the classifier on the raw and the
  normalised JSON; the QuadSourceIntegral tabulation and its summary.
- **Copied and generated scripts:** every tag shift was audited (each shifted token a store tag:
  [`out/tabulate_qsi_r33_r34_shift_audit.txt`](out/tabulate_qsi_r33_r34_shift_audit.txt) and the `make_*.txt` outputs),
  and each script parses.
- **Pilot:** two block rows replayed, both equal to R34 ([`out/blocks1_pilot_look.txt`](out/blocks1_pilot_look.txt)).
- **Stores read-only:** R33 and R34 hashed before and after the comparisons (byte-identical) and around the readers.
- **Nothing outside the brief's paths written:** the protected listing (198,733 lines) is identical before, at stop 1
  and at the end. The worktree stayed clean throughout (`status --short --ignored` empty, nothing newer than the launch
  marker), and the main checkout stayed clean at `28ebaf07`.
- **No residue:** no `__pycache__` in the records. No Ray or harness process is left, and `~/.raypoolkit` is empty.

### Observations not acted on

1. **QuadSourceIntegral's stage took 2.07× R33's**: 53 m 4 s against 25 m 41 s, with regions up only 0.3%. The replay
   took 1.82× 07d's (3692.6 s against 2033.4 s). The extra work counted is the 1,341,038 knot-interval solves (`route_07a`
   records them as "called from `_check_leaf`"). This is a cost fact only (README §5 rule 4); §6's X0 projection is the
   census's own check.
2. **Some analytic calls re-solve leaves on their knots and yet leave their stored abserr bit-identical to R33's.**
   - 1,466 analytic calls had a knot check; 719 of them return K on some leaf.
   - 25 rows did not move although an analytic call in each had a check (each of those calls with `num_knot_values` 0).
   - §9.3.4 allows rows with checks to stay unmoved, so this is not a failure. The mechanism is not verified here: either
     |K − Q| falls below the resolution of the call's abserr, or the stored block abserr is not the call's own.
   - Proposed as an issue in [`issues.md`](issues.md).
3. **48 group records declare a smaller abserr in R34**, down to 0.451 of R33's, although the fix only adds |K − Q| to a
   trusted leaf's declaration. Two of the four records past e33 + e34 are among them.
   - This is §9.3.6's fold into `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`: wider declarations move where
     the driver refines.
   - 21 rows declare less, and none fails S3.
4. **S1 and S2 moved towards their references.**
   - S1: every V1 call changed (0 of 12 equal R33). 11 of 12 ratios fell. w02 rose, 2.2e-5 → 2.7e-4, and w10 is nearly
     unchanged (0.0478 → 0.0477).
   - S2: 0.0186 → 5.7e-5 and 0.167 → 1.6e-4.
   - Each call has 31–67 knot checks.
5. **07d's six `UserWarning`s from `extract_GkWKB_data`'s `plot_Gk` did not recur.** The six shard-count warnings and two
   Matplotlib deprecation warnings did ([`out/readers_warnings.txt`](out/readers_warnings.txt)). The GkWKB value tables
   are bit-identical to R33's.

### State handed on

- **R34** `var/datastores/levin-phase-floor-08-r34*` (5 files, primary `2ea1c439…`, fingerprint `1b332ffa…`) is kept, with
  its run directory, the replay's run directory and the launch log.
- **R33** is unchanged and kept.
- **The lock** is released and free; no Ray process is left.
- **No run** is `running`: 131 runs, all finished.
- The worktree `SecondaryGWKit-lpf08-2fe8c43` is clean at `2fe8c438`, and the main checkout is clean at `28ebaf07`.
- Nothing is committed. The records' copy-back is the orchestrator's; the pickles, files over 2 MB, `state/capture/`,
  `state/inputs/` and `extract/` stay here, as listed in `KEPT_ON_MAC_STUDIO.txt`.
- §6's census is not started by this agent.
