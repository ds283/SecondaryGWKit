# Issues found by handover prompt 24, Part B (draft for the orchestrator)

Written 2026-12-17 on the Mac Studio. None is a stop. Each is for the orchestrator to open, narrow or drop; this session
edits no board and no `docs/OPEN_ISSUES.md`.

## 1. R35's store was retired, so the prompt's B-R35 and its KEPT list were stale

- `var/datastores/levin-phase-floor-09-r35.manifest.json` records `retire` at 2026-12-13T08:27:33Z
  (`files_present_only: false`). Only the sidecar remains. No copy of R35's store exists on the host (a `find /` for
  `levin-phase-floor-09-r35*` found only the sidecar, its run directory and docs copies).
- `docs/levin-phase-floor/09/rehearsal/KEPT_ON_MAC_STUDIO.txt` still lists the five store files.
- **Handled** on the user's word (relayed by the orchestrator): a fifth build, `handover-24-r35-rebuild`, at `9ac989ae`
  with R35's own driver and argv. Its fingerprint equals R35's `1b332ffa…`, and B-R35 was made against it.
- **Open:** that file's "kept" status should be corrected where the orchestrator sees fit. B-R35 certifies prompts 20–21
  at the store level for a *rebuild of R35*, not for R35 itself.

## 2. Prediction exceedances in "inside" classes (P3), all reported in `CERTIFICATION.md` §2–§3

None is a stop (the classes are inside). In order of size:
1. `QuadSourceIntegral.total` and `WKB_Levin`: 37 of 864 LambdaCDM rows move by more than `max(1.5e-4, …)`; 26 of 1161
   QCD rows move by more than `1.6e-2`. 30 of 37 and 26 of 26 are `total_phase_limited` rows with totals of
   $10^{-19}$–$10^{-30}$. On QCD 13 of the 26 are within the rows' own `total_abserr`; on LambdaCDM none is.
   Worst relative moves 0.24 (LambdaCDM) and 0.63 (QCD). (`out/qsi_beyond_*.txt`, `out/qsi_worst_*.txt`.)
2. QCD `GkSourcePolicyData` `Levin_z_dtheta_dlogz`: largest absolute move $2.05\times10^{-3}$ (k = 3e8), against an
   estimate of $\lesssim10^{-3}$. `Levin_z` itself did not move in any of 390 rows.
3. QCD `GkWKBValue.G_WKB`: $2.32\times10^{-3}$ of the amplitude at $k = 3.3048\times10^7$, against $1.7\times10^{-3}$.
   The wrapped phase move there, $1.63\times10^{-3}$ rad, is 2% over $1.6\times10^{-3}$. This $k$ is not on prompt 19's
   50-point grid. Not investigated further.
4. LambdaCDM `GkSourceValue.theta_div_2pi`: 80,125 of 147,642 rows moved (up to 4 cycles), where `GkWKBValue.theta_div_2pi`
   moved in none. That is the rectifier's removal alone. P3 expected it only "wherever the rectifier shifted a count";
   prompt 23's own LambdaCDM figure was 0 of 124, at index 22 only.

## 3. Cost observations beyond prompt 23's Q10 estimate (see §6 of `CERTIFICATION.md`)

- QCD's WKB stage for $T$ took 1.08 s before and 6.06 s after (5.6×), against "about 2×".
- `QuadSourceIntegral` took *less* time after the repair: 0.60× on LambdaCDM and 0.33× on QCD. Three before-tree
  LambdaCDM builds agree (3,075, 3,114, 3,204 s), so the saving is not noise. Nothing predicted it.
- QCD's before build took 16 h 41 min, far outside any estimate in the prompt (the orchestrator note guessed 2–4 h).

## 4. Tool observation (not acted on)

`--compare --json` writes every differing value row. For the QCD pair it is 2.3 GB (1.3 GB for LambdaCDM), and loading it
takes about 6.5 GB. The text report is 378 KB. A summary-only JSON mode would make a review cheaper. The classification
here (`scripts/classify_diff.py`) loads the whole JSON.

## 5. A progress line that misleads

During `CALCULATE QUADRATIC SOURCE INTEGRALS` the registry and the stdout log say "100.00% (0 of 2 work items
remaining)" from the first minutes, for hours. The two items are batches. The real counters are on the next line
("inflight … compute", "completed … compute"). `runregistrykit list` therefore shows no honest fraction, and the run
looked stale after 15 minutes of silence. Not a defect in this repository's code.
