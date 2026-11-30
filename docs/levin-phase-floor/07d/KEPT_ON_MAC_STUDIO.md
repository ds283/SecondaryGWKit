# Files of prompt 07d kept outside this directory

These stay in the Mac Studio's main checkout, `/Users/ds283/Documents/Code/SecondaryGWKit/`.

## Parts A and A′

Recorded with those parts: Part A's [`measurement/KEPT_ON_MAC_STUDIO.txt`](measurement/KEPT_ON_MAC_STUDIO.txt), and
Part A′'s [`measurement-a2/KEPT_ON_MAC_STUDIO.txt`](measurement-a2/KEPT_ON_MAC_STUDIO.txt) with its replay listing in
`measurement-a2/KEPT_REPLAYS_ON_MAC_STUDIO/`. V93T10's 4,220 replay records, which Part C's Z8 read, are among them.

## Part C, refs7 and diag5

The copy-back was made in two batches, each from a list written on the Mac Studio before anything was copied, every
file re-hashed on the laptop (the lists are [`laptop_rechecks/copy_back_1.sha256`](laptop_rechecks/copy_back_1.sha256)
and [`laptop_rechecks/copy_back_2.sha256`](laptop_rechecks/copy_back_2.sha256)):
1. **2026-11-26:** 727 record files from `var/levin-phase-floor-07d/{rehearsal,census,review}/` into this directory's
   `rehearsal/`, `census/` and `review/`, and 19 run-directory files into the laptop's `var/runs/` (R33's, the R33
   replay's and K0's run directories, R33's launch log, and the census run directory's `manifest.json`, `status.json`,
   `stdout.log` and `stderr.log`);
2. **2026-11-30:** 1,437 record files from `refs7/`, `diag5/` and the review's refs7 addendum (`review/review.md`,
   `review/refs7/`), of which 1,436 are in this directory's `refs7/`, `diag5/` and `review/`, and 15 run-directory files
   (refs7's run and diag5's two).

Every copied file matches the Mac Studio's SHA-256; the records are here byte for byte.

**Left out by the agents' lists.** Each list, with SHA-256 and size, is the agent's `KEPT_ON_MAC_STUDIO.txt`:

| List | Entries | SHA-256 |
|---|---|---|
| [`rehearsal/`](rehearsal/KEPT_ON_MAC_STUDIO.txt) (R33) | 51 | `dda432a2…` |
| [`census/`](census/KEPT_ON_MAC_STUDIO.txt) | 253 | `fb9924d1…` |
| [`review/`](review/KEPT_ON_MAC_STUDIO.txt) | 26 | `0d5c96c0…` |
| [`refs7/`](refs7/KEPT_ON_MAC_STUDIO.txt) | 12 | `08128ee7…` |
| [`diag5/`](diag5/KEPT_ON_MAC_STUDIO.txt) | 0 | `9eb200ee…` |

- **The rehearsal's:** the pickles, the files over 2 MB (the two value-diff JSONs, the checks JSON, the replay's emit
  files), the protected listings, `state/capture/`, `state/inputs/` and the readers' `extract/`.
- **The census's:** the census run directory (149 files) and K0's (5, also in the laptop's `var/runs/`), each
  by file; Z0's and the smoke runs' pickles
  and raw worker streams; and stop 3's comparisons by call.
- **The review's:** its byte index and extract of the census checkpoint (`final/extract_07d.jsonl`, 197 MB), its re-run
  of R33's value diff (`stop1/svd_r32_r33.json`, 43 MB), three identical listings of the further protected files
  (`checks/extra_*.sha256`, 15 MB each) and stop 2's raw re-runs.
- **refs7's:** 11 capture and reference-input pickles, and `state/rows.json` (7.8 MB).

**Left out by the laptop orchestrator (7 files):**

| File | Bytes | SHA-256 | Why |
|---|---|---|---|
| `review/checks/protected_before_check.txt` | 577,176 | `e33eac8803d9628d70afacb5727318e432e2021b867af727987b5550587c80cd` | byte-identical to `protected_stop3_check.txt`, which is kept |
| `review/checks/protected_stop2_check.txt` | 577,176 | `e33eac8803d9628d70afacb5727318e432e2021b867af727987b5550587c80cd` | the same |
| `review/checks/protected_expected_abs.sha256` | 848,674 | `2daa947c716cc3ae444fdd3d6fffcd5201ab01affc29af4918d22843324ac575` | `protected_expected.sha256` (kept) with absolute paths, equal line for line once the prefix is removed |
| `rehearsal/out/s3_scores.first_run.json` | 1,373,624 | `805fd6180dfe2da0cf6a445eaf3463b85312ce29934eb402451a18f3192497e1` | the S3 scorer's superseded first run (rehearsal deviation 5); its summary `s3_scores.first_run.txt` is kept |
| `review/copy_back_draft.txt` | 80,429 | `8d23660a44ea86b870119812d5f8b3c477d9c72003a1ed7597eef79e3990fb56` | the review's draft list, regenerated after refs7; this directory's lists replace it |
| `census/state/variants/levin_quadrature_parent.py` | 349,803 | `d141a80bf0484058a0d7f625926b2e283a4bb64114bc84ccfd81339a6f249be6` | `git show ca1d8cfa:AdaptiveLevin/levin_quadrature.py` byte for byte |
| `diag5/state/variants/levin_quadrature_07c.py` | 349,803 | `d141a80bf0484058a0d7f625926b2e283a4bb64114bc84ccfd81339a6f249be6` | the same |

**Kept on the laptop only:** `var/levin-phase-floor-07d/laptop_rechecks/ck_lines.jsonl` (1,098,463 bytes,
`6141a4805c31954be842219f90e6718cf993197bac5e525a2b535932aab3287c`), four census records read from the census
checkpoint for the Z4 and Z6 re-checks, which can be read again from it.

**Kept on the Mac Studio only:**
- **The R33 store,** `var/datastores/levin-phase-floor-07d-r33*.sqlite`, five files, primary `e23f46b7…`, fingerprint
  `1b332ffa…`, listed in the rehearsal's list.
- **07d's census run directory,** `var/runs/levin-phase-floor-07d-census-20261125T131837/`, 149 files, 9.3 GB,
  checkpoint `529ed915…`; its four small files are also on the laptop. **It is prompt 08's "before".** The census's
  list gives every file.

**Also kept, from earlier prompts,** until the user says otherwise: R29's, R30's, R31's and R32's stores; 07a's, 07b's
and 07c's census run directories; A3 v2's scratch copy `var/levin-phase-floor-06/wider/state/a3v2_copy/`, for 08.
