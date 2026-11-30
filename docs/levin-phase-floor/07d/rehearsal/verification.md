### §7d — Part C §5: rehearsal R33 against R32 (Mac Studio, 2026-11-25)

Records: [`07d/rehearsal/`](07d/rehearsal/). Log: [`07d/rehearsal/log.md`](07d/rehearsal/log.md).

**The tree.** `SecondaryGWKit-lpf07d-80804e7`, detached at Part C's dispatch SHA `80804e75`. Its code is the code commit
`2e6fee05`, variant V93T10, whose parent is `ca1d8cfa`. The main checkout stayed at `28ebaf07`, and nothing was written in
either tree.

**R33.** Run `levin-phase-floor-07d-r33-07d-20261125T024452`, on host mps026298.
- Launched 02:44:51Z with R32's command line (`RunDrivers/quadsource_atol_sweep.py --build --rehearsal`): driver pid 49111,
  `sh` pid 49107, Ray address `local`, `/tmp/ray-sgk`, 6 cpus.
- Finished `done`, exit 0: about 27.9 min, against R32's 13.8. `QuadSourceIntegral`'s stage took 25 m 41.4 s, against
  11 m 19 s.
- Fingerprint `1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`, taken at `80804e75` with `git_dirty`
  false.
  - Re-derived read-only by `runregistrykit store fingerprint`.
  - Its `classes` equal R32's.
- Store primary `e23f46b7…`; see [`KEPT_ON_MAC_STUDIO.txt`](07d/rehearsal/KEPT_ON_MAC_STUDIO.txt).
- Records: [`out/r33_end_check.txt`](07d/rehearsal/out/r33_end_check.txt),
  [`out/r33_status.json`](07d/rehearsal/out/r33_status.json) and
  [`out/r33_fingerprint_own.txt`](07d/rehearsal/out/r33_fingerprint_own.txt).

| Check (prompt 07d §5, §9.4.5) | Measured | Verdict |
|---|---|---|
| S0′: `git diff --stat 67b5af74 ca1d8cfa -- . ':!docs' ':!prompts'` lists nothing the build imports ([`out/s0prime.json`](07d/rehearsal/out/s0prime.json), [`out/00-gate.txt`](07d/rehearsal/out/00-gate.txt)) | `CLAUDE.md` only | **holds** |
| R33 gives `1b332ffa…` | `1b332ffa…` twice; `classes` equal R32's | **holds** |
| Outside `QuadSourceIntegral`: every value table identical; every other difference one of the four volatile kinds; no row in one store only ([`out/classify_non_qsi_r32_r33_labels_normalised.txt`](07d/rehearsal/out/classify_non_qsi_r32_r33_labels_normalised.txt)) | 360,462 value-table rows identical; 0 unclassified; the differences are timing, `label` (job-name prefix normalised in a copy), `parents_digest` 291 and `rho_reuse` 32 | **holds** |
| Inside it, every moved row tabulated, with the `total_converged` changes each way ([`out/qsi_tabulation_r32_r33.txt`](07d/rehearsal/out/qsi_tabulation_r32_r33.txt), [`out/qsi_rows_r32_r33.csv`](07d/rehearsal/out/qsi_rows_r32_r33.csv), [`out/qsi_records_r32_r33.csv`](07d/rehearsal/out/qsi_records_r32_r33.csv), [`out/qsi_summary_r32_r33.txt`](07d/rehearsal/out/qsi_summary_r32_r33.txt)) | 659 of 864 rows moved, every one holding a Levin call: `total` in 571, `total_abserr` in 573, `analytic_rad` in 593. Largest \|Δtotal\| is 0.0696 of R32's abserr and 0.0784 of R33's. Regions 144,531 → 121,084; rows at depth 20 5 → 0. `total_converged`: 2 up, 0 down | tabulated |
| S3: \|t33 − t32\| ≤ e32 + e33 on every row with finite abserr in both, evaluated exactly ([`out/s3_scores.txt`](07d/rehearsal/out/s3_scores.txt)) | 864 scored; 0 violations; largest 0.0369. 229 rows with a smaller declaration, none failing. Descriptive: 3,105 group records, none beyond e32 + e33 (largest 0.737); 864 analytic sums, none beyond (largest 5.5e-4) | **holds** |
| S1: V1's twelve locate z ≈ 10211 and are honest against 06g's references ([`out/s1_scores.txt`](07d/rehearsal/out/s1_scores.txt)) | 12 of 12 locate (within 8.52e-6; spacing ≥ 31.0); 12 of 12 honest, largest 0.0586 (w06); none equal R32 | **holds** |
| S2: P1's two rows locate within one spacing and are honest against `p1_references` ([`out/s2_scores.txt`](07d/rehearsal/out/s2_scores.txt)) | \|x − x_s\| 7.09e-9 and 5.56e-9 against 4.12e-3; ratios 0.0186 (R32 0.0202) and 0.167 (R32 0.111) | **holds** |
| S4: R29's four guarded 2pt5 J4/Y4 blocks each locate their root, guard no leaf, and are honest against R29's block references ([`out/block_scores.txt`](07d/rehearsal/out/block_scores.txt)) | 4 of 4 locate one root at the reference root, bit for bit; 0 guarded; ratios 1.31e-4, 4.12e-4, 2.21e-5 and 4.69e-4; integrand bit-identical to R29's capture | **holds** |
| The readers on R33: exit 0, store byte-identical ([`out/readers_check.txt`](07d/rehearsal/out/readers_check.txt)) | 6 of 6 exit 0; R33 identical before and after | **holds** |
| The lock released; `ray-processes` lists nothing ([`state/lock.log`](07d/rehearsal/state/lock.log)) | released 09:39:23Z; free; nothing listed | **holds** |
| R32 and R33 kept; R29–R32 unchanged ([`state/stores_sha256_final.txt`](07d/rehearsal/state/stores_sha256_final.txt)) | R29, R30, R31 and R32 equal to their before-hashes, and R32 to 07c's KEPT; R33 equal to its post-build hashes | **holds** |

**The replay behind S1, S2, S4 and the counts** ([`out/cmd/r33-replay/`](07d/rehearsal/out/cmd/r33-replay/),
[`out/replay_calls.checks.json`](07d/rehearsal/out/replay_calls.checks.json),
[`out/blocks.json`](07d/rehearsal/out/blocks.json), [`out/refcap.json`](07d/rehearsal/out/refcap.json),
[`out/replay_row_totals_look.txt`](07d/rehearsal/out/replay_row_totals_look.txt)).
- 07c's rehearsal capture harness was run at the tree, Ray-free, under the lock, as the registered run
  `levin-phase-floor-07d-r33-replay-20261125T085632` (36 min). Every R33 row, 864.
- **13,177 of 13,177 Levin records reproduce R33 bit for bit**, and every row's total, total_abserr and analytic_rad.
- **The Clenshaw–Curtis counts** ([`out/cc_counts.txt`](07d/rehearsal/out/cc_counts.txt)), descriptive:
  - group calls, 3,105: 3,091 with a CC solve; 568,477 solves; 89,036 gate route changes in 2,830 calls; the noise term
    set on 513,022 solves in 3,085 calls; 0 resampled;
  - analytic calls, 10,072: 9,808 with a CC solve; 78,415 solves; 13,149 route changes in 8,040 calls; noise set 4,256 in
    3,282 calls; 0 resampled;
  - every call is in a moved row, and the 205 unmoved rows hold none. No row is past S3's bound, so none needs its counts
    reported.
- **The two rows that converge** are 07c's rehearsal's two unconverged rows, (3.162e5)³ at z 573.11 and
  (1e6, 3.162e5, 1e6) at z 434.65, each G−q−r: regions 272 → 264 and 430 → 366, maximum depth 20 → 14 and 20 → 13, within
  S3's bound at 3.9e-3 and 1.7e-3. Both captures reproduce R33's records.
