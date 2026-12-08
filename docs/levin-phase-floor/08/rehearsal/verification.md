### §8 — Part C §5: rehearsal R34 against R33 (Mac Studio, 2026-12-02)

Records: [`08/rehearsal/`](08/rehearsal/). Log: [`08/rehearsal/log.md`](08/rehearsal/log.md).

**The tree.** `SecondaryGWKit-lpf08-2fe8c43`, detached at Part C's dispatch SHA `2fe8c438`. Its code is the code commit
`51ed6f69`, variant VKDH5, whose parent is `d4056584`. The main checkout stayed at `28ebaf07`, and nothing was written in
either tree.

**R34.** Run `levin-phase-floor-08-r34-08-20261202T103054`, on host mps026298.
- Launched 10:30:53Z with R33's command line (`RunDrivers/quadsource_atol_sweep.py --build --rehearsal`), with only the
  five names changed: driver pid 81525, `sh` pid 81521, Ray address `local`, `/tmp/ray-sgk`, 6 cpus.
- Finished `done`, exit 0: 55.3 min, against R33's 27.9. `QuadSourceIntegral`'s stage took 53 m 4.0 s, against
  25 m 41.4 s.
- Fingerprint `1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`, taken at `2fe8c438` with `git_dirty`
  false.
  - Re-derived read-only by `runregistrykit store fingerprint`.
  - Its `classes` equal R33's.
- Store primary `2ea1c439…`; see [`KEPT_ON_MAC_STUDIO.txt`](08/rehearsal/KEPT_ON_MAC_STUDIO.txt).
- Records: [`out/r34_end_check.txt`](08/rehearsal/out/r34_end_check.txt),
  [`out/r34_status.json`](08/rehearsal/out/r34_status.json) and
  [`out/r34_fingerprint_own.txt`](08/rehearsal/out/r34_fingerprint_own.txt).

| Check (prompt 08 §5, §9.3.4, §9.4) | Measured | Verdict |
|---|---|---|
| S0′: `git diff --stat 2e6fee05 d4056584 -- . ':!docs' ':!prompts'` lists nothing the build imports ([`out/s0prime.json`](08/rehearsal/out/s0prime.json), [`out/00-gate.txt`](08/rehearsal/out/00-gate.txt)) | `CLAUDE.md` only | **holds** |
| R34 gives `1b332ffa…` | `1b332ffa…` twice; `classes` equal R33's | **holds** |
| Outside `QuadSourceIntegral`: every value table identical; every other difference one of the four volatile kinds; no row in one store only ([`out/classify_non_qsi_r33_r34_labels_normalised.txt`](08/rehearsal/out/classify_non_qsi_r33_r34_labels_normalised.txt)) | 360,462 value-table rows identical; 0 unclassified; the differences are timing, `label` (job-name prefix normalised in a copy), `parents_digest` 291 and `rho_reuse` 24 | **holds** |
| Inside it, every moved row tabulated, with the `total_converged` changes each way ([`out/qsi_tabulation_r33_r34.txt`](08/rehearsal/out/qsi_tabulation_r33_r34.txt), [`out/qsi_rows_r33_r34.csv`](08/rehearsal/out/qsi_rows_r33_r34.csv), [`out/qsi_records_r33_r34.csv`](08/rehearsal/out/qsi_records_r33_r34.csv), [`out/qsi_summary_r33_r34.txt`](08/rehearsal/out/qsi_summary_r33_r34.txt)) | 536 of 864 rows moved: `total` in 528, `total_abserr` in 528, `analytic_rad` in 203. Largest \|Δtotal\| is 0.092 of R33's abserr and 0.087 of R34's. Regions 121,084 → 121,453; no row at depth 20. `total_converged`: 0 up, 0 down | tabulated |
| §9.3.4: a row moves only if one of its calls has `num_knot_checks` > 0 ([`out/knot_counts.txt`](08/rehearsal/out/knot_counts.txt)) | Moved and acted 536; **moved and not acted 0**; unmoved and acted 25; unmoved and not acted 303. At record level, 0 differing records whose call had no check | **holds** |
| S3: \|t34 − t33\| ≤ e33 + e34 on every row with finite abserr in both, evaluated exactly ([`out/s3_scores.txt`](08/rehearsal/out/s3_scores.txt)) | 864 scored; 0 violations; largest 0.0447. 21 rows with a smaller declaration, none failing. Descriptive: 3,105 group records, 4 beyond e33 + e34 (1.019–1.145; knot checks 19–48 each); 864 analytic sums, none beyond (largest 4.5e-4) | **holds** |
| §9.4: no call given knots over a reversed span; every call given knots ([`out/cmd/r34-replay/02_replay_check.txt`](08/rehearsal/out/cmd/r34-replay/02_replay_check.txt)) | 0 reversed; 13,177 of 13,177 given knots (5,360 analytic calls an empty list) | **holds** |
| S1: V1's twelve locate z ≈ 10211 and are honest against 06g's references ([`out/s1_scores.txt`](08/rehearsal/out/s1_scores.txt)) | 12 of 12 locate (within 8.52e-6; spacing ≥ 31.0); 12 of 12 honest, largest 0.0477 (w10); none equal R33 | **holds** |
| S2: P1's two rows locate within one spacing and are honest against `p1_references` ([`out/s2_scores.txt`](08/rehearsal/out/s2_scores.txt)) | \|x − x_s\| 7.09e-9 and 5.56e-9 against 4.12e-3; ratios 5.66e-5 (R33 0.0186) and 1.57e-4 (R33 0.167) | **holds** |
| S4: R29's four guarded 2pt5 J4/Y4 blocks each locate their root, guard no leaf, and are honest against R29's block references ([`out/block_scores.txt`](08/rehearsal/out/block_scores.txt)) | 4 of 4 locate one root at the reference root, bit for bit; 0 guarded; ratios 1.31e-4, 4.12e-4, 2.21e-5 and 4.69e-4, each equal to R33's; integrand bit-identical to R29's capture; keyword arguments equal but for the new `knots` (log, deviation 7) | **holds** |
| The readers on R34: exit 0, store byte-identical ([`out/readers_check.txt`](08/rehearsal/out/readers_check.txt)) | 6 of 6 exit 0; R34 identical before and after | **holds** |
| The lock released; `ray-processes` lists nothing ([`state/lock.log`](08/rehearsal/state/lock.log)) | released 15:04:10Z; free; nothing listed | **holds** |
| R33 and R34 kept; R29–R33 unchanged ([`out/final_check.txt`](08/rehearsal/out/final_check.txt)) | R29–R33 equal to their before-hashes, and R33 to 07d's KEPT; R34 equal to its post-build hashes | **holds** |

**The replay behind S1, S2, S4 and the knot counts** ([`out/cmd/r34-replay/`](08/rehearsal/out/cmd/r34-replay/),
[`out/replay_calls.checks.json`](08/rehearsal/out/replay_calls.checks.json),
[`out/blocks.json`](08/rehearsal/out/blocks.json), [`out/refcap.json`](08/rehearsal/out/refcap.json),
[`out/replay_row_totals_look.txt`](08/rehearsal/out/replay_row_totals_look.txt)).
- Run `levin-phase-floor-08-r34-replay-20261202T135335`, `done`, 8 of 8, Ray never initialised.
- **Reproduction:** 13,177 of 13,177 Levin records and 864 of 864 rows reproduce R34 bit for bit.
- **Knot counts, group calls:** 2,081 of 3,105 with a check; 60,882 checks, 47,567 leaves returning K, 1,329,496
  interval solves.
- **Knot counts, analytic calls:** 1,713 of 10,072 with a check; 2,005 checks, 832 returning K, 11,542 solves.
- **The four group records past e33 + e34:** captured and checked against R34, 4 of 4.
