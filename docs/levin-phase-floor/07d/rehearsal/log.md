## Part C §5: rehearsal R33 on the Mac Studio

**Prompt:** [`07d-six-pi-gate-and-cc-estimate.md`](../07d-six-pi-gate-and-cc-estimate.md) §5 ("as 07c §5", which is "as 07b §5"
and "as 07a §5"), with §8 and §9.4 (§9.4.5's additions to §5, §9.4.7's stops). It ran under Part C's dispatch
(`80804e75`). The user's word at stop 1: *"Yes, continue the rehearsal agent through S1–S4 and release"*.

**What was measured:** the code commit `2e6fee05`, variant V93T10.
- **The change:** the Clenshaw–Curtis fallback returns ${\rm CC}_{4N-3}$ with the nested estimate
  $|{\rm CC}_{185} - {\rm CC}_{93}|$ plus a noise term, and the gate moves from $6\pi$ to
  `CC_GATE_PHASE_VARIATION` $= 10\pi$. The name `SIX_PI` is removed.
- **The parent:** the code commit's parent is `ca1d8cfa`. The parent rehearsal is R32
  (`levin-phase-floor-07c-r32-07c-20261119T140417`), built at `cc3368ce`, whose code is `67b5af74`'s.

**Host and trees:** mps026298.
- Every build, replay, score and reader ran in the worktree `SecondaryGWKit-lpf07d-80804e7`, detached at `80804e75`.
  - `levin_quadrature.py` is `90e2cd3a`.
  - These four are R32's tree's: `QuadSourceIntegral.py` `33cb161e`, the launcher `b0135218`, `main.py` `a5d47f5f`,
    `store_value_diff.py` `7997af85`.
- Nothing was written in the worktree. `status --short --ignored` was empty at every check.
- The main checkout stayed at `28ebaf07`, clean.

**Model:** Claude Opus 5.5, the rehearsal subagent, in three turns:
1. the gate and R33's launch;
2. the end check, the comparisons, and stop 1;
3. S3, the replay, S1, S2, S4, the readers, the count table, the release, and these records.

**Date:** 2026-11-25, 02:42–09:41 UTC. **Commit:** none; the laptop commits these records.

**Result:** COMPLETE. Every check of §5 holds.
- **R33 is `done` with `1b332ffa…`, and S0′ holds.**
- **Outside `QuadSourceIntegral` every value table equals R32's** (360,462 rows; 0 unclassified).
- **Inside it, 659 of 864 rows moved** — every row that holds a Levin call. The 205 unmoved rows hold none.
  - `total_converged` went up in 2 rows and down in none. The two are 07c's two unconverged rows.
  - Summed regions went 144,531 → 121,084 (0.838). The rows at depth 20 went 5 → 0.
- **S3 holds.** 0 violations; the largest ratio is 0.0369. Of the 229 rows whose declaration fell, none fails.
- **S1, S2 and S4 hold.**
- **The replay of all 864 rows reproduces R33 bit for bit:** 13,177 of 13,177 Levin records, every row's total, and the
  blocks and the two records of interest.
- **The readers** exit 0 with the store unchanged. **The lock is released.**

### What shipped

No code. The records under `var/levin-phase-floor-07d/rehearsal/` (committed by the laptop as
`docs/levin-phase-floor/07d/rehearsal/`): `log.md`, `verification.md`, `issues.md`, `KEPT_ON_MAC_STUDIO.txt`, and:
- **`scripts/`:**
  - adapted from 07c's rehearsal (each with a diff in `out/`):
    - `rec.sh` (`de6e5b04`), `protected_listing.sh` and `s0prime.py` (`06e90fbf`);
    - `normalise_jobname_labels.py` (`b3c03bb0`);
    - `tabulate_qsi_r32_r33.py` (`986e27b5`) and `qsi_summary_r32_r33.py` (`ddeef93f`);
    - `s3_score.py` (`79c63608`);
    - `s1_score_r33.py` (`d91c180b`), `s2_score_r33.py` (`d3686f96`) and `block_score_r33.py` (`cfb752b5`);
    - `block_reference_r30.py` (`f5ec8773`; one change, marked "prompt 07d r33");
    - `run_block_reference_r33.sh` and `launch_r33.py` (`0f4e8fad`);
  - unchanged copies:
    - `classify_non_qsi.py` (`26690e61`, 05's);
    - `run_readers_worktree.sh` (`ec96cf09`);
    - `run_06j.py` (`6227aea4`, 07b Part A's plan driver);
  - new: `cc_counts_r33.py` (`cdc3897a`), the S3 count table;
  - **`gen/`**, the generators that made the adapted scripts: `make_tabulate_qsi_r32_r33.py` (`2dccbfe6`),
    `make_qsi_summary_r32_r33.py` (`a2fe739b`), `make_s3_score.py` (`b5e0b252`), `make_scores_07d.py`,
    `make_replay07d_r33.py` (`541c590e`) and `edit_harness_07d.py` (`f15b5b12`);
  - **`capture/`**, 07c's rehearsal's on-disk harness (hashes in `state/capture_harness_r32_sha256.txt`):
    - `prov.py` (`2ad0f6e7`) and `worker.py` (`856ff14d`), changed where marked "prompt 07d r33";
    - `replay07d_r33.py` (`62484f62`), generated from 07c's `replay07c_r32.py`.
- **`out/`:**
  - `commands.log`;
  - the gate, launch, end, stop-1, replay-launch, readers and final checks;
  - `r33_status.json`, `r33-replay_status.json` and `r33_fingerprint_own.txt`;
  - the classifier outputs, the QSI tabulation, its CSVs and its summary;
  - `s0prime.*`, `s1_scores.*`–`s3_scores.*` (with `s3_scores.first_run.*`), `block_scores.*`, `block_reference/`;
  - the replay's outputs: `cmd/r33-replay/`, `replay_calls.csv`, `replay_calls.checks.json`, `blocks.json`,
    `refcap.json`, `replay_row_totals_look.txt`;
  - `cc_counts.txt` and `cc_counts_rows.csv`; `readers.txt` and `readers_warnings.txt`.
- **`state/`:** `lock.log`, `deviations_draft.md`, the launch lines, markers and command files, every store-hash file,
  the protected paths, the replay's rows, specs and plan, and `stores/r33/` (symbolic links).
- **Not for copying back:** see `KEPT_ON_MAC_STUDIO.txt`. It lists the pickles, the files over 2 MB (among them the two
  diff JSONs, the checks JSON and the replay's emit files), the protected listings, `state/capture/`, `state/inputs/` and
  `extract/`.
- **The store is kept:** `var/datastores/levin-phase-floor-07d-r33*`.

### Predictions and verdicts

| Rule (prompt 07d §5, as 07c §5; §9.4.5) | Scored on | Verdict |
|---|---|---|
| 1. S0′: `git diff --stat 67b5af74 ca1d8cfa -- . ':!docs' ':!prompts'` lists nothing the build imports | `CLAUDE.md` only; no `.py`, `.toml`, `requirements.txt` or `config/` | **holds** |
| R33 with R32's command line (slug `r33-07d`, `--prompt 07d`, `--job-name levin-phase-floor-07d`, `--cpus 6`) gives `1b332ffa…` | `done`, exit 0, `1b332ffa…` in `status.json` and again by `runregistrykit store fingerprint` (read only); `classes` equal R32's; about 27.9 min | **holds** |
| 2. The lock: `acquire`, `set-pid` at the launch, `release` after the readers, each a shell command of its own | acquired 02:44:31Z; `set-pid` 49111 (R33), then 66603 (the replay); released 09:39:23Z after `ray-processes` listed nothing; eleven commands, `>>` | **holds** |
| 3. Outside `QuadSourceIntegral`: every value table identical; every other difference of the four volatile kinds; no row in one store only. §9.4.5: nothing moves (no provider changes) | 360,462 value-table rows identical; 0 unclassified on the normalised copy (timing, `label` 6,012, `parents_digest` 291, `rho_reuse` 32) | **holds** |
| 3. Inside it: every moved row tabulated, with the rows whose `total_converged` changes in each direction. §9.4.5: every row with a call that makes a CC solve may move | 659 rows (`out/qsi_rows_r32_r33.csv`); 9,088 Levin records; `total_converged` 2 up, 0 down; every moved row has a call with a CC solve, and no unmoved row has a Levin call | tabulated |
| 4. S3: \|t33 − t32\| ≤ e32 + e33 on every row with finite `total_abserr` in both, or one §9 predicts to move further (§9.4.5: none) | 864 scored exactly (Fractions); 0 violations; largest 0.0369 at (1e6, 1e5, 1e6; z 2284.25) | **holds** |
| 4. A row whose new declaration is smaller and fails S3 is reported with its calls' route changes and estimates | 229 rows with e33 < e32; 0 fail. None to report | **holds** (none) |
| §9.4.5: a row past its bound is reported with its calls' three counts | no row past its bound; the counts on every moved row are tabulated (`out/cc_counts.txt`) | none past |
| 5. S1: V1's twelve locate z ≈ 10211 and are honest against 06g's references | 12 of 12 locate (within 8.52e-6; spacing ≥ 31.0); 12 of 12 honest, largest 0.0586 (w06); 0 of 12 equal R32 | **holds** |
| 5. S2: P1's two rows locate within one spacing and are honest against `p1_references` | \|x − x_s\| 7.09e-9 and 5.56e-9 against 4.12e-3; ratios 0.0186 (R32 0.0202) and 0.167 (R32 0.111) | **holds** |
| 5. S4: R29's four blocks each locate their root, guard no leaf, and are honest against R29's block references | 4 of 4: root bit-equal, 0 guarded, 1.31e-4, 4.12e-4, 2.21e-5, 4.69e-4; integrand bit-identical to R29's capture at 1,001 points | **holds** |
| 6. The readers on R33 exit 0, store byte-identical; lock released, `ray-processes` empty; R32 and R33 kept | 6 of 6 exit 0; identical; free; nothing listed; R32 equal to its KEPT hashes before and after | **holds** |

**The inside-QSI tabulation** (`out/qsi_tabulation_r32_r33.txt`, `out/qsi_summary_r32_r33.txt`):
- **Rows:** 205 unmoved, 659 moved. `total` moved in 571, `total_abserr` in 573, `analytic_rad` in 593. 24 moved rows
  changed only in counters, window counts or `phase_limited`.
- **Largest changes:**
  - \|Δtotal\| is at most 0.0696 of R32's abserr and 0.0784 of R33's, at (1e6, 1e5, 1e6), z 2284.25. The median over the
    571 is 1.5e-3 of R32's.
  - \|Δanalytic_rad\| is at most 1.24e-3 of `analytic.abserr`.
  - **Group records:** 3,089 values moved. 12 exceed R32's abserr alone (largest 5.02) and 13 R33's alone (largest 4.62);
    **none exceeds e32 + e33** (largest 0.737).
  - **Declarations:** the group records' abserr33/abserr32 runs 0.025–10.1, median 1.008; 1,453 smaller, 1,638 larger.
- **Regions:**
  - Over the moved rows, regions fell in 540, rose in 23, and were equal in 10. The per-row ratio where changed runs
    0.500–1.214, median 0.831.
  - Maximum depth changed in 462 rows. The rows at depth 20 went from 5 to 0.
  - Group-record regions went 144,384 → 120,937, and analytic-block regions 39,197 → 34,619.
  - QuadSourceIntegral's stage took 25 m 41.4 s against R32's 11 m 19 s (2.27×).
- **Convergence:**
  - `total_converged` went 862 → 864: (3.162e5)³ at z 573.11 and (1e6, 3.162e5, 1e6) at z 434.65, each G−q−r. They are
    07c's rehearsal's two unconverged rows (its `issues.md` item 1).
  - Unconverged group calls went 2 → 0. No analytic block's `converged` changed.
- **Location:** located points unchanged (group 44, analytic 400; 202 rows). Window pieces fell: group 562 → 273,
  analytic 2,515 → 1,902, in 192 rows. No guarded region in either store.

**The replay** (`out/cmd/r33-replay/`; run `levin-phase-floor-07d-r33-replay-20261125T085632`, 36 min):
- **Reproduction:**
  - **13,177 of 13,177 records reproduce R33 bit for bit** (3,105 group, 10,072 analytic), with Ray uninitialised in all
    864 workers. No record was matched by more than one call.
  - Every row's total, total_abserr and analytic_rad equal R33's in `float.hex`, 864 of 864
    (`out/replay_row_totals_look.txt`).
  - The four blocks reproduce in passes 1 and 2. The two records of interest (converged changed) reproduce, and their
    captures carry the same counts as the replay.
- **The Clenshaw–Curtis counts (descriptive, §9.4.5; `out/cc_counts.txt`):**

  | calls | with a CC solve | `num_cc_solves` | `num_cc_gate_route_changes` (calls) | `num_cc_noise_set` (calls) | `num_cc_resampled` |
  |---|---|---|---|---|---|
  | group, 3,105 | 3,091 | 568,477 | 89,036 (2,830) | 513,022 (3,085) | 0 |
  | analytic, 10,072 | 9,808 | 78,415 | 13,149 (8,040) | 4,256 (3,282) | 0 |

  - Every call belongs to a moved row; the 205 unmoved rows hold no Levin call. 84 moved rows hold a call with no CC
    solve as well as calls with one.
  - The two rows that converged: (3.162e5)³ z 573.11, group calls 1,192 CC solves, 194 route changes, 938 noise set;
    (1e6, 3.162e5, 1e6) z 434.65, 1,541 / 209 / 1,383.
  - The 229 rows with a smaller declaration: group 229,808 solves, 35,809 route changes, 207,750 noise set; analytic
    28,812 / 5,113 / 1,652.
- **Over the 13,177 replayed calls, also:** range-rule refusals 1,781 in 1,123 group calls and 20,431 in 8,039 analytic
  calls, the edge rule refusing nothing; chase stops 409 in 393 group calls and 765 in 763 analytic calls; 26 calls with a
  phase skipped (`zero_rate`, q−r groups), each with no point and no guard.

### Deviations from the prompt

1. **The launcher.** The dispatch named `RunDrivers/scoped_pipeline_run.py`, "as 07c's R32 was launched". R32 was launched
   by `RunDrivers/quadsource_atol_sweep.py --build --rehearsal`, which runs `main.py` through `scoped_pipeline_run.py`'s
   machinery; the rehearsal scope exists only behind `--build --rehearsal`. R33 was launched with R32's command line,
   changed only in `--database`, `--job-name`, `--register`, `--purpose` and `--prompt`. STRUCTURALLY REQUIRED, accepted
   by the orchestrator (its dispatch error).
2. **Two of `02-stores-before`'s comparisons were loosely posed** (07c's `stores_sha256_final.txt` holds R29–R31 only;
   the KEPT grep caught a directory header). Both were re-made exactly in `out/02b-stores-before-recheck.txt`, which
   passes. IMPLEMENTATION CHOICE.
3. **The classifier's first run on the normalised JSON named a wrong path** (a typing slip), raised FileNotFoundError
   and exited 1. It was re-run alone with the right path; the failed run's files were overwritten, and their content is
   quoted in `out/commands.log`. UNINTENDED DRIFT.
4. **The tabulation carries no `num_cc_*` counts.** `QuadSourceIntegral` does not write them into the store, so they
   come from the replay. STRUCTURALLY REQUIRED.
5. **S3's scorer ran twice.** The second version adds the analytic sum; the row verdict is the same in both, and the first
   run is kept as `out/s3_scores.first_run.*`. IMPLEMENTATION CHOICE.
6. **S3 is 07c's scorer, generated** with the tags shifted, 07c's §9.5 named row removed (07d's §9 names none), and three
   descriptive additions marked "prompt 07d" (smaller declarations; every Levin record; the analytic sum). IMPLEMENTATION
   CHOICE.
7. **The replay covers every row (864) and checks every Levin record (13,177)**, where 07c's covered 203 rows, so that
   every call's counts are known and the replay is checked against the whole store. An analytic block matched by more
   than one call would have been accepted and reported; none was. IMPLEMENTATION CHOICE.
8. **The capture harness is 07c's on-disk copy**, with `prov.py` pointed at the tree and R33 and `worker.py` recording
   `cc_07d`, each marked "prompt 07d r33". `route_07a`'s threshold reads `CC_GATE_PHASE_VARIATION`: the copy read
   `LQ.SIX_PI`, which 2e6fee05 removed — STRUCTURALLY REQUIRED. The rest is IMPLEMENTATION CHOICE.
9. **Block pass 1 (the pilot) ran in session** (70.9 s), as 07c's did, and tested the harness on 2e6fee05 before the
   long run. IMPLEMENTATION CHOICE.
10. **The replay ran as a registered run** (slug `r33-replay`) by 07c's `run_06j.py` (unchanged) and a `launch_r33.py`
    from 07c's `launch_r32.py`; `run_06j.py` appends each command's output to `out/commands.log`. IMPLEMENTATION CHOICE.
11. **S1, S2 and S4 are 07c's scripts, generated with the tags shifted** (`gen/make_scores_07d.py`). The parent's numbers
    are read from 07c's score files; R33's block serials are used (0-259, 1-20026); each call's `cc_07d` is recorded; S4's
    integrand is still compared with R29's capture, on which the references were taken. IMPLEMENTATION CHOICE.
12. **`block_reference_r30.py`'s `--reference` branch reads `CC_GATE_PHASE_VARIATION`** where the module has it (marked).
    It ran without `--reference`, so the branch was not reached. STRUCTURALLY REQUIRED (the dispatch's rule for any copy
    that reads `LQ.SIX_PI`).
13. **A zsh loop meant to save the scorers' diffs failed** (no word splitting in zsh) and left an empty `out/.diff`. It was
    removed and the diffs re-made. UNINTENDED DRIFT, harmless.
14. **A read-only check of every replayed row's total, total_abserr and analytic_rad** was added
    (`out/replay_row_totals_look.txt`), because the record check compares a row's totals only inside its records loop and
    205 rows hold no Levin record. IMPLEMENTATION CHOICE.
15. **The S3 count table is a new `cc_counts_r33.py`**, reading the replay's checks; every check reproduces, so each count
    belongs to a call equal to its stored record. IMPLEMENTATION CHOICE.
16. **The readers ran in session** (132.9 s), not registered, as 07c's did. IMPLEMENTATION CHOICE.
17. **Mechanics carried from 07c's rehearsal:** `rec.sh`, `s0prime.py` and `protected_listing.sh` adapted by sed or
    asserted replacements; the lock commands run from the worktree with `PYTHONPATH`, each with an `echo` header and
    output `>>` into `state/lock.log`; the fingerprint re-derived read-only; the stage timings diffed; a protected listing
    taken before, at stop 1 and at the end (its only change, 12 lines under the orchestrator's `07d/review/`).
    IMPLEMENTATION CHOICE.
18. **The classifier ran on the raw and the normalised JSON.** The raw gives 5,148 UNCLASSIFIED, every one a `label` whose
    job-name prefix differs; the verdict is the normalised copy's. STRUCTURALLY REQUIRED.
19. **`tabulate_qsi_r32_r33.py` and `qsi_summary_r32_r33.py` are generated from 07c's** (72 and 161 tag shifts, each
    audited), the verbatim reader asserted unchanged. The summary's "record-level S3 form" is float and descriptive; S3
    is the exact `s3_score.py`. IMPLEMENTATION CHOICE.
20. **The classifier prints no provenance header,** so the shell wrote one. IMPLEMENTATION CHOICE.
21. **Stdlib-only scripts ran with `-B` and `PYTHONPATH`, cwd the worktree, not `-I`;** the generators ran with `-I`.
    None imports tree code. IMPLEMENTATION CHOICE.

### Verification performed

- **Gate** (`out/00-gate.txt`, `out/s0prime.*`, `out/01-registry-list.txt`, `out/02-stores-before.txt`,
  `out/02b-stores-before-recheck.txt`, `state/lock.log`):
  - the worktree at `80804e75`, clean with `--ignored`; the main checkout at `28ebaf07`, clean;
  - `2e6fee05^` = `ca1d8cfa`; `2e6fee05..80804e75` outside docs and prompts is empty;
  - `cc3368ce..80804e75` is empty under every path the build imports outside `AdaptiveLevin/`;
  - 110 runs, all finished; the lock free; no Ray process; `auth_token` mode 600;
  - R29, R30 and R31 equal to 07c's final hashes, R32 equal to its KEPT list, and R32's run directory too.
- **R33** (`out/r33_launch_check.txt`, `out/r33_end_check.txt`, `out/r33_fingerprint_own.txt`):
  - launched 02:44:51Z (sh 49107, driver 49111);
  - `done` by 03:12:43Z; no Traceback, WARNING or ERROR.
- **Stores:**
  - R29, R30, R31, R32, R32's run directory and A3 v2 byte-identical throughout (`state/stores_sha256_final.txt`);
  - R33 unchanged after its build, across the fingerprint, the comparisons, the replay, the scoring and the readers.
- **The replay:** 13,177 of 13,177 records and 864 of 864 row totals reproduce R33 bit for bit; the blocks and the record
  captures reproduce.
- **The lock:** eleven commands, each exit 0, ending free with nothing listed.
- **Final** (`out/final_check.txt`):
  - 112 runs, all finished; `~/.raypoolkit` empty; no Ray or harness process;
  - both trees clean and unmoved, nothing newer in the worktree;
  - the protected listing differs only under the orchestrator's `var/levin-phase-floor-07d/review/`;
  - no `__pycache__` in the records.

### Observations not acted on

1. **QuadSourceIntegral's stage took 2.27× R32's** while its regions fell by 16% (`issues.md` item 1).
2. **The noise term sets the declaration on most group CC solves:** 513,022 of 568,477, in 3,085 of 3,091 calls; on the
   analytic blocks 4,256 of 78,415 (`issues.md` item 2).
3. **The readers printed a warning not seen in 07–07c's:** six `UserWarning`s from `extract_GkWKB_data`'s plotting
   (`issues.md` item 3).
4. **07c's two unconverged rows converge in R33** (`issues.md` item 4).
5. **Window pieces fell** (group 562 → 273, analytic 2,515 → 1,902) with the located points unchanged; and two group
   records changed only in abserr, each one region with no located point (`issues.md` item 5).
6. **Capture blobs are not byte-identical across trees** (07c's `issues.md` item 2, unchanged): `blocks.json` reports
   `capture_equals_r32: False` for all four; S4 compares the integrand at 1,001 samples.
7. **The host's macOS release moved** 27.0.0 (R32's manifest) → 27.2.0 (R33's). Nothing moved outside
   `QuadSourceIntegral`.
8. **`out/commands.log` holds the plan driver's appended command outputs** (deviation 10).

### State handed on

- **R33:** `levin-phase-floor-07d-r33-07d-20261125T024452`, `done`, `1b332ffa…`. Its store is kept.
- **The replay run:** `levin-phase-floor-07d-r33-replay-20261125T085632`, `done`, exit 0.
- **R32, R31, R30 and R29** are unchanged and kept.
- **The lock is released.** Nothing of this agent runs. Both trees are clean and unmoved.
- §6, the census, was not touched.
