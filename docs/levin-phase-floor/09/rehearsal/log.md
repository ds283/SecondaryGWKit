## Part C: rehearsal R35 against R34 on the Mac Studio

**Subject:** levin-phase-floor prompt 09, Part C (§4, §8.3, §8.5): rehearsal R35 at Part B's code commit `5573c5e8`,
against 08's rehearsal R34, by physical identity (`CLAUDE.md` rule 7). Mac Studio (mps026298), worktree
`SecondaryGWKit-lpf09-9ac989a` detached at the dispatch SHA `9ac989ae`. Records committed by the orchestrator; this agent
committed nothing.

**Result: PASS.** Every check of §8.3 in §8.5's forms holds.
- S0′ holds in its AST form. R34 gives `1b332ffa…`, and so does R35.
- P2: nothing outside `QuadSourceIntegral` differs beyond the four volatile kinds.
- P3: every column and metadata entry R34 has is bit-identical in R35, but for timing and the job-name label.
- P4: the only other differences are the two new columns and the new metadata keys, each equal to its definition on
  864 of 864 rows. `A_row` lies within 2 ulps of fl((1+z)·1e-32), and within 1.60 ulps of the exact product.
- P5: `total_converged` is True on 864 of 864 rows.
- The readers exit 0 and leave R35 unchanged. The lock is released.

Brief: `prompts/levin-phase-floor/orchestrator/prompt-09.md`, "Addendum: Part C's dispatch, 2026-12-12", steps 1–6,
relayed by the laptop orchestrator session. Every command is in [`out/commands.log`](out/commands.log). The turns were:
1. the gate, the lock, R35's launch and its one check;
2. after the background `kill -0` loop ended: the end check, the comparison, P2–P5, the readers, the release and the
   records.

### What shipped

Nothing in the repository. Everything is under `var/levin-phase-floor-09/rehearsal/`. The store, the run directory and
the files kept here are listed in [`KEPT_ON_MAC_STUDIO.txt`](KEPT_ON_MAC_STUDIO.txt), and every file of the records is
listed in `SHA256SUMS`.

- **R35**, run `levin-phase-floor-09-r35-09-20261212T204046`.
  - Launched 20:40:45Z with R34's command line, with only the five names changed
    ([`out/launch_r35_argv.diff`](out/launch_r35_argv.diff): `--database`, `--job-name`, `--register`, `--purpose`,
    `--prompt`). Driver pid 60040, `sh` pid 60037.
  - Finished `done`, exit 0, heartbeat 21:34:11Z: 53.4 min from its manifest, against R34's 55.3.
  - `QuadSourceIntegral`'s stage took 51 m 15.2 s, against R34's 53 m 4.0 s.
  - Fingerprint `1b332ffa…`, its 21 classes equal to R34's. Store primary `8e811dad…`.
- **The comparison:**
  - `tools.store_value_diff --json` R34 → R35 (exit 1, `86c65052`);
  - the label-normalised copy (`aae41220`) and 05's classifier on both;
  - `qsi_p3_p4_r34_r35.py`'s P3, P4, P5 and the band table ([`out/r35_flags_by_band.md`](out/r35_flags_by_band.md)).
- **The readers:** six of six on R35 ([`out/readers.txt`](out/readers.txt)). Their outputs are in `extract/`.
- **Scripts** ([`scripts/`](scripts/)), each with its diff against 08's copy in `out/`:
  - `s0prime.py`, rewritten for §8.5 ([`out/s0prime.diff`](out/s0prime.diff));
  - `qsi_p3_p4_r34_r35.py`, new on `tabulate_qsi_r33_r34.py`'s verbatim reader
    ([`out/qsi_p3_p4_r34_r35.diff`](out/qsi_p3_p4_r34_r35.diff), [`out/qsi_p3_p4_verbatim_check.txt`](out/qsi_p3_p4_verbatim_check.txt));
  - `normalise_jobname_labels.py`, prefixes changed ([`out/normalise_jobname_labels.diff`](out/normalise_jobname_labels.diff));
  - `rec.sh`, path changed ([`out/rec_sh.diff`](out/rec_sh.diff)).
  - `classify_non_qsi.py` and `run_readers_worktree.sh` were copied unchanged. `state/readers_check_cmd.txt` was taken
    from 08's by `sed` ([`out/readers_check_cmd.diff`](out/readers_check_cmd.diff)).
  - Every change is marked "prompt 09".

### Predictions and verdicts

| Rule (prompt 09 §8.3, in §8.5's forms) | Measured | Verdict |
|---|---|---|
| **Gate.** R34 is `var/datastores/levin-phase-floor-08-r34*`, with fingerprint `1b332ffa…`; nothing of 09's rehearsal yet; registry, lock and load | R34's five files equal 08's KEPT. `1b332ffa…` in its status and re-derived read-only (deviation 1). 144 runs, all finished. Lock free, no Ray process. No `rehearsal/`, no 09 store. Load 5.17 at 20:37Z and 2.09 at acquire, with no compute job; munki's `managedsoftwareupdate` was running | **holds** |
| **P1, S0′.** The `git diff --stat 2fe8c438 0f4f04df -- . ':!docs' ':!prompts'` lists §8.5's five files. Without docstrings, three Python files are equal, and `levin_quadrature.py` is equal with strings masked, its differing strings only in `ValueError` and `_logger.warning` arguments | The five files. Three equal. `levin_quadrature.py` equal masked, with 18 differing strings: 7 in `ValueError`, 11 in `_logger.warning`, 0 elsewhere ([`out/s0prime.json`](out/s0prime.json)) | **holds** |
| **P2.** `tools/store_value_diff.py` finds every value in every table outside `QuadSourceIntegral` bit-identical | 360,462 value-table rows identical; 0 unclassified; 0 only in one store, 0 unmatched. Differences: timing, `label`, `rho_reuse` (27 rows), `parents_digest` (291) ([`out/classify_non_qsi_r34_r35_labels_normalised.txt`](out/classify_non_qsi_r34_r35_labels_normalised.txt)) | **holds** |
| **P3.** In `QuadSourceIntegral`, every column R34 has is bit-identical in R35, metadata included, except item 2's keys and the four volatile kinds | 864 rows; tolerances equal. Only timing (every row) and label (every row) differ, among the values. Every existing metadata leaf, `total`, `total_abserr`, `total_converged`, `numeric_quad`, `WKB_Levin` and `analytic_rad` are identical on 864 of 864 ([`out/qsi_p3_p4_r34_r35.txt`](out/qsi_p3_p4_r34_r35.txt)) | **holds** |
| **P4.** The only differences are the two new columns and the new metadata keys | Columns only in R35: the two. New leaves: `A_row` (864 rows) and `quad_message` (on the sub-intervals of the 396 rows with `numeric_quad`). Nothing else on any row | **holds** |
| **P4 (a).** `total_within_request` equals `total_abserr <= max(rtol·\|total\|, A_row)`, exact, on every row | 0 of 864 disagree; the bound is `rtol·|total|` on 722 rows and `A_row` on 142; no row within 16 ulps of the boundary | **holds** |
| **P4 (b).** `numeric_quad_converged` is the AND of `quad_message is None`, True with none, on every row | 0 of 864 disagree; no message recorded on any sub-interval | **holds** |
| **P4 (c).** `A_row` within a few ulps of (1+z)·`DEFAULT_QUADRATURE_ATOL`; >16 ulps listed | From fl((1.0+z)·1e-32): 0 ulps 647, 1 ulp 202, 2 ulps 15. From the exact product: max 1.60, median 0.33. None beyond 16 | **holds** |
| **P5.** `total_converged` 864 of 864, as at R34 | 864 and 864 | **holds** |
| **Record (§8.3).** R35's False counts by band, beside Part A's census | `numeric_quad_converged` False 0 of 864 (census 0 of 9,280 at 1e-7). `total_within_request` False 310 of 864: B2 30, B3 75, B4 125, B5 75, B6 5, B7 0 (census F3a 938) ([`out/r35_flags_by_band.md`](out/r35_flags_by_band.md)) | recorded |
| **The tool and the new columns (§8.3)** | It read R34 without the two columns its files lack, reported them in `columns_only_in_b`, compared every other column, and exited 1. The new metadata keys appear as differing JSON keys ([`out/qsi_tool_json_keys_rows.txt`](out/qsi_tool_json_keys_rows.txt)) | recorded |
| **The readers** on R35 exit 0 and leave it unchanged (§8.5) | 6 of 6 exit 0 in 134.0 s. R35 is byte-identical before and after, and equal to its after-build hashes. 0 Tracebacks ([`out/readers_check.txt`](out/readers_check.txt)) | **holds** |
| **The lock** is released once `ray-processes` lists nothing | Nothing listed at 21:38:43Z. Released 21:38:49Z; free ([`state/lock.log`](state/lock.log)) | **holds** |
| R34 read-only; no other store touched | R34 equal to its gate hashes and to 08's KEPT, and so are its run directory and launch log. `var/datastores` differs only by R35's five files ([`out/final_check.txt`](out/final_check.txt)) | **holds** |

§8.5: S1–S4 are not re-scored, because P3's bit-identity with R34 carries R34's verdicts.

### Deviations from the prompt

1. **R34's fingerprint was re-derived at Part A's tree, not at the dispatch tree.**
   - At `9ac989ae` the store layer declares the two new columns. So `runregistrykit store fingerprint` refuses R34,
     whose files lack them ([`out/r34_fingerprint_at_partB_code_refused.txt`](out/r34_fingerprint_at_partB_code_refused.txt)).
   - Part A's worktree `SecondaryGWKit-lpf09-9380f80` holds `0f4f04df`'s code; it differs only in `CLAUDE.md`. It was
     read, never written; its status is empty before and after.
   - Two attempts with `PYTHONPATH` alone still loaded the dispatch tree's code, and are kept:
     - `python -m` puts the cwd first on the path;
     - `runregistrykit` loads the fingerprinter from the client root, which it finds from the cwd.
   - The attempt that read it used `python -B -P` with `runregistrykit --client-root <Part A's tree>`, with the cwd
     still in the dispatch worktree. It gave `1b332ffa…` with no `--write`, and R34 was unchanged.
   - **STRUCTURALLY REQUIRED.**
2. **`s0prime.py` was rewritten for §8.5's AST form and 09's commits**, marked "prompt 09".
   - 08's version scored a stat listing as "nothing the build imports". §8.5's S0′ lists four imported Python
     files, and is scored by AST equality. Its tree clauses name 09's commits.
   - **STRUCTURALLY REQUIRED.**
3. **P3–P5 are scored by a new script, `qsi_p3_p4_r34_r35.py`, in place of 08's moved-row tabulation and its summary.**
   It keeps `tabulate_qsi_r33_r34.py`'s verbatim store reader and field classification, checked equal. The rest is new,
   because 09 predicts no moved row, and adds fields 08's script asserted absent. The S1–S4 scorers, the knot counts and
   the replay were not run (§8.5). **IMPLEMENTATION CHOICE.**
4. **P3 counts the store-local identity columns apart.** `serial`, `*_serial` and `timestamp` differ between two builds
   as serials do: `serial` 862, `data_serial` 828, `atol_serial` and `rtol_serial` 864, and `timestamp` 864.
   - 08's classification (06g's `col_kind`) treats them as `identity`, not values.
   - The tool compares every row and reference by identity, and matched all 864 rows with 0 unresolvable columns.
   - **IMPLEMENTATION CHOICE.**
5. **The gate and final checks hash R34, and list `var/datastores` by name, size and mtime.** 08 re-hashed
   R29–R33 and A3 v2, and kept a protected listing of earlier campaigns' directories. The brief names R34 alone as the
   comparison store, and the listing shows that no other store changed. **IMPLEMENTATION CHOICE.**
6. **The readers' check was first run after three of six readers.**
   - The background wait for the readers' end tested `^exit [0-9]`, which matched the first reader's
     `exit 0; wall …` line.
   - The check is read-only, so nothing was disturbed. Its output was renamed
     `out/readers_check_premature_3_of_6.txt`, with `state/r35_store_sha256_after_reads_premature.txt`.
   - It was re-run after the readers' own task ended: [`out/readers_check.txt`](out/readers_check.txt), 6 of 6.
   - **UNINTENDED DRIFT** (corrected; no verdict rests on the premature run).
7. **`KEPT_ON_MAC_STUDIO.txt`'s first write took its sizes from a GNU `stat` earlier on `PATH`**, which read `-f`
   as "file system". This is the trap `run_readers_worktree.sh` notes. It was rewritten at once with `/usr/bin/stat`,
   before anything read it. **UNINTENDED DRIFT** (corrected).

No deviation changes a verdict.

### Verification performed

- **Gate:**
  - [`out/01-registry-list.txt`](out/01-registry-list.txt) and [`state/lock.log`](state/lock.log) locks 1–2;
  - [`out/02-r34-before.txt`](out/02-r34-before.txt), and R34's fingerprint (deviation 1);
  - [`out/s0prime.txt`](out/s0prime.txt);
  - the survey in `commands.log`.
- **Launch:** checked once after it started ([`out/r35_launch_check.txt`](out/r35_launch_check.txt)). Then one background
  `kill -0` loop on pid 60040, with no polling. End checked ([`out/r35_end_check.txt`](out/r35_end_check.txt)).
- **Comparison:** R34 and R35 hashed before and after the tool, and unchanged. The tool's QSI counts and its differing
  columns and keys were cross-checked inside `qsi_p3_p4_r34_r35.py`. Its per-row key counts are in
  [`out/qsi_tool_json_keys_rows.txt`](out/qsi_tool_json_keys_rows.txt).
- **P4 (a)** in `fractions.Fraction`. `rtol` and `atol` are `pow(10.0, log10_tol)`, as `MetadataConcepts/tolerance.py`
  forms them; that equals `1e-7` and `1e-32` exactly, which was checked.
- **Readers:** R35 hashed before and after each reader by the script, and around all six by the check.
- **Nothing outside the brief's paths written:**
  - the worktree's `status --short --ignored` empty throughout, and nothing newer than the launch or readers marker;
  - the main checkout clean at `48b93a2c`;
  - Part A's worktree clean;
  - no `__pycache__` in the records.
- **The final state:** [`out/final_check.txt`](out/final_check.txt) shows no Ray process and `~/.raypoolkit` empty.

### Observations not acted on

1. **A store from before `5573c5e8` can be fingerprinted only from an older tree**
   ([`issues.md`](issues.md) item 1). This is by design (§8.2: no reader of an old store is taught to do without the
   columns).
2. **`total_within_request` is False on 310 of R35's 864 rows**, against 938 of the census's 9,280. In B2–B5 the shares
   are about 3.5× the census's. The rehearsal's scope differs from the census's, so this is a record
   ([`issues.md`](issues.md) item 2).
3. **`rho_reuse` touched 27 GkWKBIntegration rows** (24 at R33 → R34), one of the volatile kinds, with every value
   table identical.
4. **The readers' file counts differ from R34's run** (Gk 414 against 522, GkSource 164 against 152, QSI 77 against 74;
   181 MB, 3,151 files against 186 MB, 3,244). `extract_Gk_data.py`, `extract_GkSource_data.py` and
   `extract_QuadSourceIntegral_data.py` draw unseeded `random.sample` subsamples. The six `extract_*.py` are unchanged
   between `2fe8c438` and `9ac989ae`.
5. **`QuadSourceIntegral`'s stage took 51 m 15 s, against R34's 53 m 4 s**, with the values identical. This is a
   cost fact only.

### State handed on

- **R35:** `var/datastores/levin-phase-floor-09-r35*` (5 files, primary `8e811dad…`, fingerprint `1b332ffa…`), kept with
  its run directory and launch log.
- **R34:** unchanged and kept.
- **The lock** is released and free, and no Ray process is left.
- **No run** is `running`: 145 runs, all finished.
- The worktree `SecondaryGWKit-lpf09-9ac989a` is clean at `9ac989ae`, and the main checkout is clean at `48b93a2c`.
  Part A's worktree is clean at `9380f808`.
- Nothing is committed. The copy-back is the orchestrator's, checked against `SHA256SUMS`. The two store-diff JSONs
  over 2 MB and `extract/` stay here, as `KEPT_ON_MAC_STUDIO.txt` lists them.
