# Log 02 — certify the switch with rehearsal pairs

**Prompt:** [`02-certify-the-switch-with-rehearsal-pairs.md`](../02-certify-the-switch-with-rehearsal-pairs.md)
**Commit:** *"Certify the sound-speed switch with rehearsal pairs"*, made on the laptop; the Mac Studio session committed nothing
**Model:** Claude Sonnet 5.6 on the Mac Studio; Claude Opus 5.6 for the laptop's check and the commit
**Date:** 2026-12-28
**Result:** certified. P1 and P2 hold on both pairs; P3 holds in every entry; Q1 to Q5 are answered in [`CERTIFICATION.md`](../CERTIFICATION.md).

## What shipped

Records only. No production file, test or tool was changed, and nothing was committed or pushed.
- `CERTIFICATION.md`.
- `certification/`: the scripts as they ran, the text and summary outputs, and each run's manifest, status and logs.
- This log.
- `certification/KEPT_ON_MAC_STUDIO.txt`: the four stores and every file over 2 MB. `certification/COPY_BACK_SHA256.txt`: the Mac Studio's list of what was copied.
- `certification/laptop_recheck/`: the laptop's recomputation.

## Answers

| # | Answer |
|---|---|
| Q1 | **Yes on both pairs.** Outside the change's reach the only differences are `GkWKBIntegration.metadata.reused` (24 rows LambdaCDM, 36 QCD), one unpaired `QCD_Cosmology` row a side, and declared volatile columns |
| Q2 | **Every row pairs except §1's list,** and all of that list is unpaired: `QCD_Cosmology` 1/1 in both pairs; on QCD also `TkWKBValue` 1/0 and `QuadSourceValue` 0/2 |
| Q3 | **Yes.** Every entry of P3's tables; each store agrees with its own tree's Ray-free dump |
| Q4 | 445 converged, not phase-limited rows: relative median 3.6e-3, 90th 0.20, largest 10.3; against the peak median 2.3e-4, 90th 5.6e-3, largest 4.7e-2; 382 moved by more than the two `total_abserr` |
| Q5 | LambdaCDM 32 min 21 s → 32 min 30 s; QCD 5 h 40 min 39 s → 6 h 54 min 29 s, nearly all in the source integrals |

## Deviations from the prompt

| # | Deviation | Class |
|---|---|---|
| 1 | §2.1 asks that the user say until when the Mac Studio is free. No end time was given, and the dispatch said to treat the window as open | IMPLEMENTATION CHOICE |
| 2 | Scripts the prompt does not name were written for §2.3 to §2.5 (`p1p2_report.py`, `q3_dumps.py`, `q3_tables.py`, `q3_columns.py`, `q4_source_integral.py`, `q5_cost.py`), adapted from `handover` 24's | IMPLEMENTATION CHOICE |
| 3 | Q5 also gives sums over the `QuadSourceIntegral` rows of the times and Levin counts they record (`q5_row_times.py`), which §0.1 does not ask for | IMPLEMENTATION CHOICE |
| 4 | Beyond §2: the earlier stores were hashed again after later builds, and Ray processes were listed between Q-b and Q-a | IMPLEMENTATION CHOICE |
| 5 | The laptop repeated both comparisons, not one, and recomputed Q4 and Q5's sums with a script of its own | IMPLEMENTATION CHOICE |
| 6 | The laptop edited the drafts of this log and of `CERTIFICATION.md`: paths, the laptop's check, the spread of Q5's extra time, the 38 rows whose `total` did not move, and the two new issues. No number of the session's was changed | IMPLEMENTATION CHOICE |
| 7 | A second issue is opened, for Q5's longer time per evaluation. §3 names only the one for `reused` | IMPLEMENTATION CHOICE |

The dispatch asked for no heavy work beside a build. The reduction scripts were written and tried during L-a's build on `handover` 24's LambdaCDM
readings. L-a's per-row times are within 0.6 % of L-b's. Nothing else was run beside a build but the one-off checks and the waits.

## Verification performed

### Before the builds (2026-12-27)
- `runregistrykit list`: every run finished; none running or stale. Free disk 132 GB. Lock free, no `~/ScienceData/.rehearsal-lock`.
  `AutomaticallyInstallMacOSUpdates` 0. `~/.ray/auth_token` mode 600.
- Checkout clean at `b57f6bf1364ac22a8c17aaa6637778425f9fcd1b`, equal to `origin/handover-remedial`.
- Worktrees `../SecondaryGWKit-ss02-before` (`b0baf4f24740fdef351401b1b1919cb10073c0af`) and `../SecondaryGWKit-ss02-after`
  (`cf34a7deb07703283c3382e633873e3c436763da`), detached, `venv` symlinked, `git status --short` empty.
- Python 3.13.16, ray 2.59.0, SQLAlchemy 2.0.55, numpy 2.2.4, scipy 1.16.3, datastorekit `f47b9a2`, raypoolkit `67a75b9`, runregistrykit `0bae3a3`.
- **The prediction, repeated:** `predict_rehearsal.py dump` in each worktree and `compare`, exit 0 each. It agrees with §1 to every digit given.
  The copies were removed. Dumps: `before.npz` sha256 `ec168ed4f688865aafd5f14246a5758b695b8a0a9a90ee5bde121fb8dbc153d8`, `after.npz`
  `c1f2941e998de499e050d2a726d94a64c4d618f7d2f33d51629ca6a63fe711f9`.

### Lock steps
`certification/runs/lock.log` holds the module's output. Each command was a shell command of its own.

| When (UTC) | Command | Exit |
|---|---|---|
| 2026-12-27 20:43:01 | `acquire --project SecondaryGWKit --ray-temp-dir /tmp/ray-sgk --ray-address in-process` | 0 |
| 2026-12-27 20:43:09 | `set-pid … 12846` | 0 |
| 2026-12-27 21:16:04 | `set-pid … 17584` | 0 |
| 2026-12-27 21:48:49 | `set-pid … 20272` | 0 |
| 2026-12-28 (before Q-a) | `ray-processes --ray-temp-dir /tmp/ray-sgk` (nothing listed) | 0 |
| 2026-12-28 03:30:34 | `set-pid … 48289` | 0 |
| 2026-12-28 about 10:36 | `ray-processes --ray-temp-dir /tmp/ray-sgk`, after the readers (nothing listed) | 0 |
| 2026-12-28 about 10:36 | `release --project SecondaryGWKit --ray-temp-dir /tmp/ray-sgk` | 0 |
| 2026-12-28 10:36 | `status`: free | 0 |

### The builds
Each was launched from its own worktree, detached (`nohup`), by `certification/scripts/launch_build.sh`. One check that it started, then one background wait on
its pid with `kill -0`. Full command lines are in `certification/runs/<slug>.launch.txt`; all four are

```
PYTHONPATH=. ./venv/bin/python RunDrivers/scoped_pipeline_run.py --k-min KMIN --k-max KMAX --k-count 3 --cpus 6 --models MODEL \
  --register SLUG --purpose "…" --campaign perturbation-sound-speed --prompt 02 \
  -- --database /Users/ds283/Documents/Code/SecondaryGWKit/var/datastores/STORE.sqlite --job-name sound-speed-02-SLUG --shards 4 --zend 250 --source-samples-log10z 100
```

| Slug | Tree | `STORE` (`sound-speed-02-…`) | `MODEL`, `KMIN`, `KMAX` | pid | Launched (UTC) | Last heartbeat (UTC) | Run id (`perturbation-sound-speed-02-…`) | State, exit |
|---|---|---|---|---|---|---|---|---|
| L-b | before | `lcdm-before` | `LambdaCDM`, `1e5`, `1e6` | 12846 | 12-27 20:43:07 | 12-27 21:15:28 | `L-b-20261227T204307` | done, 0 |
| L-a | after | `lcdm-after` | `LambdaCDM`, `1e5`, `1e6` | 17584 | 12-27 21:16:03 | 12-27 21:48:33 | `L-a-20261227T211603` | done, 0 |
| Q-b | before | `qcd-before` | `QCD_Cosmology`, `2e6`, `3e8` | 20272 | 12-27 21:48:47 | 12-28 03:29:26 | `Q-b-20261227T214847` | done, 0 |
| Q-a | after | `qcd-after` | `QCD_Cosmology`, `2e6`, `3e8` | 48289 | 12-28 03:30:32 | 12-28 10:25:01 | `Q-a-20261228T033032` | done, 0 |

No traceback in any run's logs. Each run's fingerprint has `problems: {}`.

### Readings and comparisons (§2.3)
- SHA-256 of all 20 store files at the end of each build: `certification/out/sha256_at_end_of_build_*.txt`.
- Each store read in the worktree that wrote it (`certification/out/read_*.txt`), exit 0 each. LambdaCDM 7,500 rows and 363,942 values each. QCD 9,464 rows each,
  614,906 values before and 614,907 after.
- Both pairs compared in the after worktree, text and `--json-summary`: **exit 1** all four times. LambdaCDM with no `--pair`; QCD with
  `--pair 'row:QCD_Cosmology:T_z_representation=6->T_z_representation=7'`, which paired 622,867 rows.

### The after stores (§2.6)
- `runregistrykit store fingerprint` on each store in its own worktree (`certification/out/fingerprint_*.txt`): exit 0, `problems: none`, each digest equal
  to the one its build's run recorded.
- The six readers on L-a and Q-a in the after worktree (`certification/out/readers_*.txt`, `certification/out/readers_status.txt`), 10:30:57 to 10:35:46 UTC: twelve runs,
  all exit 0, every file of each store identical before and after, no journal. Their output files (410 MB, none over 2 MB) are in
  `var/perturbation-sound-speed-02/readers/` and are not part of the record.
- All 20 store files at the end of the work equal their end-of-build SHA-256 (`certification/out/sha256_at_end_of_work.txt`).

### Release (§2.7)
The lock was released with no Ray process left. `runregistrykit list` afterwards (`certification/out/registry_list_at_end.txt`): 172 runs, 159 done,
8 failed, 5 killed, none running or stale; the four of this prompt are `done`. Both worktrees were removed (each `venv` symlink unlinked first,
then `git worktree remove`, exit 0), and `git worktree list` shows the checkout alone, still clean at `b57f6bf13`.

### The laptop's check (2026-12-28)
What was repeated and what it showed is in [`CERTIFICATION.md`](../CERTIFICATION.md), "Checked again from the laptop". Every hash, comparison and recomputed number agreed.

## Observations not acted on

1. **`GkWKBIntegration.metadata.reused` differs between two builds that agree in every value** (24 rows on the LambdaCDM pair, which is in effect a
   pair of the same code). §2.3 item 4's expected list is confirmed. The factories should declare the key volatile: `[02-gkwkb-metadata-reused-is-not-declared-volatile]`.
2. **`IntegrationWarning`s from `Quadrature/simple_quadrature.py:117`** in the source-integral workers of both QCD builds, and in neither LambdaCDM
   build: 14 printed lines each, the same count before and after. Ray may suppress repeats, so this counts lines, not events. Earlier builds print it too (`handover` 06's log, `dk-and-rpk-migration` 05's and 08's), so no issue is opened.
3. **Q-a's source integrals took 23 % longer in the Levin stage for 3 % more evaluations,** while the analytic integrals of the same rows took the same
   time. The cause is not shown. §2.2's expected 5.5 h was exceeded by 1 h 25 min: `[02-qcd-levin-integrals-take-longer-per-evaluation]`.
4. `fingerprint_sidecar: not written … (there is none)` in every run's status: the stores are new and were given no sidecar.

## State handed to the next prompt

- The four stores are kept on the Mac Studio under `var/datastores/` (`certification/KEPT_ON_MAC_STUDIO.txt`). The two "after" stores are fingerprinted, read by
  all six readers, and unchanged.
- `[00-perturbation-sound-speed-is-p-over-rho-not-dp-drho]` is closed (board §4). Both prompts of the campaign have landed.
- Next is the user's decision on `[00-the-g-rho-and-g-s-fits-disagree]`, before `handover` 29a (README §6). A repair changes $H$, and these stores could not then
  serve as its "before" without checking that no production code had changed since `cf34a7deb`.
