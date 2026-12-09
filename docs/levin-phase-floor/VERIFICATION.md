# levin-phase-floor — verification

Each prompt of [`prompts/levin-phase-floor`](../../prompts/levin-phase-floor/README.md) writes its
own section here and nothing else (campaign README §4.1). Its records are in `NN/` beside this
file. **The records are additive:** a later re-run adds a subsection, and does not rewrite one.

**§1 was corrected on committing** by the laptop orchestrator, on the user's decision of
2026-10-25 (review check 9). The script's SHA-256 is now the final run's. The paths are links
relative to this file. The text is otherwise the agent's.

## 1. The phase-group census

**Prompt 01, run 2026-10-25 on the Mac Studio** at `757ef01` (`handover-remedial`, clean), with
no Ray, no lock and no store write. It read A3 v2 (`var/datastores/handover-A3-v2-lambdacdm.sqlite`
and four shards, SQLite `mode=ro`), fingerprint
`0e32f24a2dc2f4c9ac34f7522f9c228da790096c068b8c3109d58416f8b21d56`.

- **Script:** [`scripts/group_census.py`](01/scripts/group_census.py), SHA-256 `aac0b4ed…` in the header of every final output. *(Corrected on committing: the agent's text gave `068ce023…`, the header of the superseded run 2 in `state/superseded_run2/`; review check 9.)* It imports
  $\eta(z)$ and $\varepsilon$ from [`docs/handover/a3-v2/findings/depth20_floor.py`](../handover/a3-v2/findings/depth20_floor.py) (SHA-256
  `c82f72b0…`) and does not copy them.
- **Outputs:**
  - [`out/census_01.txt`](01/out/census_01.txt), which holds T1–T5 and (d);
  - `out/groups_01.csv`, with 37,325 group records, 12.9 MB. It is **not committed**: this checkout's `.git/info/exclude` excludes every `*.csv`. It stays at `var/levin-phase-floor-01/out/` on the Mac Studio;
  - [`out/candidates_01.txt`](01/out/candidates_01.txt);
  - [`out/recon_check_01.txt`](01/out/recon_check_01.txt) and [`out/recon_diff_01.txt`](01/out/recon_diff_01.txt), for step 5.
- **The store** was byte-identical before and after ([`before`](01/state/store_files_before.txt), [`after`](01/state/store_files_after.txt)).
  `store fingerprint`, run without `--write`, matches the sidecar ([`out/fingerprint_01.txt`](01/out/fingerprint_01.txt)).

### 1.1 Population and records

**Rows.** There are 9280 `QuadSourceIntegral` rows at `(1e-32, 1e-7)`, 2320 per shard, and none at
any other pair. Every row's `metadata` parses and has a `WKB_Levin` key.
- 6791 rows have at least one Levin sub-interval, and 2489 have none.
- 2265 rows are at depth 20, and every one of them has group records.

**Geometry.**
- `r == k` with $q<r$: 4060 rows.
- `q == r == k`: 1160.
- Other: 4060.
- There are **no** `q == k` rows with $r \ne k$, and no `r == k` rows with $q > r$.

**Records.**
- **Labels.** `G` 6368, `G±r` 2965 each, the four `G±q±r` 6053 each, `q±r` 392 each, and `r` 31.
- **Records without $G$.** There are 815: the `qr` and `r` regimes, in the seam band. They are in
  neither class, and none sits on a depth-20 row.

**The $\eta$ check.** Against the stored `eta_response`, `depth20_floor.py`'s $\eta(z_{\rm response})$
is 1.0009–1.0012 in the low band and 1.0012–1.0015 in the mid band. That is findings §2.1's
0.09–0.13 %.
- **Above $z \approx 10^{12}$ the ratio departs from 1.** `depth20_floor.py` integrates only up to
  $z = 10^{15}$, so above that its $\eta$ is negative ([`out/eta_check_01.txt`](01/out/eta_check_01.txt)).
- **No group record is affected.** Those rows have no Levin sub-interval, and no record in
  `groups_01.csv` has $F \le 0$.

### 1.2 T1 — cost by (regime, label)

The depth-20 rows hold 13,115 records, 285.65 CPU-hours and 145,104,757 regions. (All rows: 285.96
CPU-hours.)

| regime | label | CPU-hr | share | regions | share | records |
|---|---|---|---|---|---|---|
| Gr | G+r | 149.835 | 52.5 % | 71,933,987 | 49.6 % | 903 |
| Gr | G−r | 94.978 | 33.2 % | 45,337,612 | 31.2 % | 903 |
| G | G | 18.329 | 6.4 % | 20,808,506 | 14.3 % | 2265 |
| Gqr | G+q+r | 10.370 | 3.6 % | 3,226,384 | 2.2 % | 2261 |
| Gqr | G−q+r | 4.765 | 1.7 % | 1,490,398 | 1.0 % | 2261 |
| Gqr | G−q−r | 3.945 | 1.4 % | 1,235,658 | 0.9 % | 2261 |
| Gqr | G+q−r | 3.430 | 1.2 % | 1,072,212 | 0.7 % | 2261 |

The all-rows column is in `census_01.txt`. It differs from this one by 0.31 CPU-hours.

### 1.3 T2 — the most expensive group of each depth-20 row

| geometry | regime | label | rows | cancelling |
|---|---|---|---|---|
| other | Gqr | G+q+r | 781 | no |
| r==k, q<r | Gr | G+r | 665 | yes |
| q==r==k | Gqr | G+q+r | 241 | yes |
| r==k, q<r | Gr | G−r | 163 | no |
| other | G | G | 116 | no |
| other | Gqr | G−q−r | 93 | no |
| r==k, q<r | Gqr | G+q+r | 50 | yes |
| q==r==k | G | G | 47 | no |
| other | Gqr | G−q+r / G+q−r | 32 / 30 | no |
| q==r==k | Gqr | G−q−r | 21 | no |
| r==k, q<r | G | G | 14 | no |
| r==k, q<r | Gqr | G−q+r / G+q−r / G−q−r | 7 / 3 / 1 | yes / no / no |
| q==r==k | Gqr | G+q−r | 1 | yes |

- **By class:** the top group is non-cancelling in 1301 rows and cancelling in 964. By row count
  the cheap rows dominate, which is why `other`/`G+q+r` leads.
- **The top group's share** of its row's Levin `elapsed`:
  - median 0.485, with 10th and 90th percentiles 0.293 and 0.786;
  - 0.548 on rows over 60 s, and 0.541 on rows over 100 s.

### 1.4 T3 — depth-20 cost by band and by $k$

**By band:**
- **low:** 726 rows, 249.03 CPU-hr. `G+r` 52.1 %, `G−r` 33.2 %, `G` 6.7 %, `Gqr` 7.9 %.
- **mid:** 945 rows, 36.53 CPU-hr. `G+r` 54.8 %, `G−r` 33.4 %, `G` 4.4 %, `Gqr` 7.4 %.
- **seam:** 594 rows, 0.086 CPU-hr.

**By $k$** (CPU-hr; the share of `G+r`, `G−r` and `G`):

| $k$ (/Mpc) | rows | CPU-hr | G+r | G−r | G |
|---|---|---|---|---|---|
| 1.00e5 | 379 | 0.124 | — | — | 56.6 % |
| 3.14e5 | 396 | 0.639 | 9.6 % | 6.2 % | 33.8 % |
| 9.85e5 | 465 | 8.087 | 24.5 % | 19.9 % | 23.2 % |
| 3.09e6 | 340 | 43.280 | 36.4 % | 34.7 % | 9.7 % |
| 9.70e6 | 300 | 110.307 | 47.7 % | 37.1 % | 7.4 % |
| 3.05e7 | 225 | 107.646 | 62.1 % | 32.1 % | 3.4 % |
| 9.56e7 | 158 | 15.566 | 80.8 % | 18.0 % | 0.6 % |
| 3.00e8 | 2 | 0.002 | 99.3 % | 0.1 % | 0.4 % |

**Descriptive only:** `G+r`'s share of the cost rises with $k$, and `G−r`'s does not.

### 1.5 T4 — the P1–P3 statistics

- **P1.** $S$ = **0.4385**: 125.27 of 285.65 depth-20 CPU-hours are on non-cancelling records.
  - No depth-20 record lacks $G$.
  - Within the low band $S$ = 0.444, and within the mid band 0.399.
- **P2.** The depth-20 records in the mid and low bands with $e_g$ finite and non-zero. The fit is
  $\log_{10} e_g$ on $\log_{10} F$, over $\log_{10} F \in [-9.9, -3.2]$:

  | class | n | slope | median $e_g/F$ | 10th | 90th |
  |---|---|---|---|---|---|
  | cancelling | 2946 | 0.968 | 2.117 | 0.257 | 13.52 |
  | non-cancelling | 6943 | 0.822 | 1.489 | 0.148 | 20.42 |

  - The ratio of the two medians is 1.42.
  - Ten records were excluded for a zero or non-finite $e_g$: 6 cancelling and 4 non-cancelling.
  - **Descriptive, by band** (slope / median $e_g/F$):
    - cancelling: low 1.289 / 1.87, mid 0.891 / 2.19;
    - non-cancelling: low 1.237 / 0.70, mid 0.760 / 2.61.
  - **Descriptive, by label:**
    - the lone `G`: slope 0.649, median 0.34;
    - `G−q+r` (non-cancelling): slope 0.447, median 0.72;
    - `G+r`: slope 0.715, median 1.25;
    - `G−r`: slope 0.656, median 1.91.
- **P3.** The share of `elapsed` on records with $F > 10^{-7}$:
  - non-cancelling: **0.9991** (125.16 of 125.27 CPU-hr);
  - cancelling: **0.9997** (160.34 of 160.38).

### 1.6 T5 — where in source time the top group's sub-interval sits

These are the quartiles of $\log(1+z)$ for the top group's sub-interval.
- **`Gr` (`G±r`).** The sub-intervals sit at $\log(1+z_{\max}) \approx 24.7$–$28.1$ and
  $\log(1+z_{\min}) \approx 21.3$–$24.7$, i.e. $z' \sim 10^{9}$–$10^{12}$, deep in radiation
  domination. That holds in every band, although $z_{\rm response}$ is below 9 in the low band.
- **The lone `G`.** Its sub-intervals are at $\log(1+z) \approx 23.6$–$37.3$, before T's hand-over.
- **`Gqr`.** Its sub-intervals reach down to $z_{\rm response}$: in the low band
  $\log(1+z_{\min})$ has median 0.3–0.8, and in the mid band 3.8–6.8.

The full table is in `census_01.txt`. It is descriptive and scores nothing.

### 1.7 Findings §2.5, confirmed on the store

**Item 1, recomputed on the store and reproduced exactly:**
- 1086 depth-20 rows are flagged `total_converged = 1`;
- 257 of them have `total_abserr/|total|` > 1e-6, 197 > 1e-5 and 132 > 1e-4;
- the largest is **5.03e-2**;
- 1179 depth-20 rows are unconverged, and none has a zero `total`.

**At group level.** These are the records flagged `converged` with $e_g > 10^{-6}$ and with
$e_g > 10^{-4}$:
- **depth-20 rows:** 8408 converged of 13,115 records. 2541 exceed 1e-6 and 1004 exceed 1e-4. The
  largest finite $e_g$ is 0.95. By class:
  - cancelling: 827 and 380;
  - non-cancelling: 1714 and 624.
- **all rows:** 30,580 converged of 37,325. 15,560 exceed 1e-6 and 7635 exceed 1e-4. The largest
  is 37.7.

**Item 2: non-finite `total_abserr`.** This **reaches far more than the five rows findings §2.5
counted.**
- **558 rows** store `total_abserr` = +inf: **5 at depth 20** and **553 at depth 1–19**.
  - By band: 392 in the seam, 44 in the mid band and 122 in the low band.
  - All 558 are `total_converged = 0` and `total_phase_limited = 0`.
- **How SQLite returns them.** `typeof` is `real` and `cast(... as text)` gives `Inf`. Python reads
  `inf`. The `metadata` JSON holds the literal `Infinity`. `numeric_quad.abserr` is finite on all
  558, and `WKB_Levin.abserr` is `inf`.
- **The five depth-20 rows** are those of findings §2.5, all with $q = r = 9.56\times10^7$ and
  under 2 s each: (0, 14201), (1, 2368), (1, 14572), (1, 14578) and (3, 34990).
- **The groups that carry it.** 803 group records have `abserr = inf`. Each has a finite non-zero
  `value`, `converged = False` and `phase_limited = False`. 631 of them have `regions = 1`.
  - `qr`/`q−r`: 392, every one in the seam band. On $q = r$ the $q-r$ phase is identically zero.
  - `Gqr`: `G−q+r` 149, `G+q−r` 130, `G+q+r` 89 and `G−q−r` 43.
  - 708 of the 803 are on $q = r$ rows. Of all 6822 `G+q−r`/`G−q+r` records on $q = r$ rows, 234
    are inf.
- Every row is listed one by one, with its sub-interval and groups, in `census_01.txt` (d).

### 1.8 The reconnaissance, re-derived

[`scripts/recon_check.py`](01/scripts/recon_check.py) re-derives [`measure/out/recon_groups.txt`](../../prompts/levin-phase-floor/measure/out/recon_groups.txt) from `groups_01.csv`, on the
same population: depth-20 rows over 100 s.
- **It reproduces the reconnaissance line for line**, apart from the header ([`out/recon_diff_01.txt`](01/out/recon_diff_01.txt)
  is empty):
  - 629 rows and 282.93 CPU-hr;
  - per-group `elapsed` of 282.88 CPU-hr;
  - `G+r` 52.7 %, `G−r` 33.5 %, `G` 6.3 % and `Gqr` 7.6 %;
  - the same top-group table and band table.
- **README §0.2's prose disagrees with that output on one point.** It says *"229.7 of the 282.9
  CPU-hours"* are in the low band. The recon output's own low-band lines sum to **247.88**.

### 1.9 Verdicts

| | H-cancel | H-anchor |
|---|---|---|
| **P1** ($S$ = 0.4385) | **fails** ($S \ge 0.25$) | **holds**: no prediction on $S$, and it holds because P2 holds |
| **P2** (slopes 0.968 / 0.822; medians 2.117 / 1.489; ratio 1.42; n = 2946 / 6943) | **fails**: the non-cancelling class meets the conditions too | **holds** |
| **P3** (shares 0.9991 / 0.9997) | descriptive | **holds** |

`log.md` "Predictions and verdicts" gives each rule's words. It also gives the caveats on how
strongly P3 and P2 discriminate, and the code reading on how far `G+r` actually cancels.

### 1.10 Candidates for 03

[`out/candidates_01.txt`](01/out/candidates_01.txt) lists at least two rows per class, each with its per-group records:

| class | rows listed | picked from |
|---|---|---|
| `G+r` top on `r == k` | 8 | 67 mid-band rows of 100–800 s |
| `G−r` top on `r == k` | 8 | 14 such rows |
| lone `G` top | 3 | all 3 such rows |
| a `Gqr` group top | 8 | 15 such rows |

The `G+r`, `G−r` and `Gqr` lists were thinned to spread over $k$. Every class had mid-band rows, so
no class needed the low-band fallback.

## 2. Phase-noise injection — stopped at the probe

**Prompt 02, run 2026-10-25 on the laptop** (mps026088) from dispatch SHA `3f75bbf`, with no Ray,
no lock and no store. **The sweep was never run.** The prompt stopped at its step 3, and the user
decided the same day that it is superseded by prompt 03.

- **Script:** [`noise_injection.py`](noise_injection.py), SHA-256
  `6ddaaeca85976b2d5f58af12d03ed703d02caa91784fd976d568da8f042656a7`. Every probe record carries
  this hash. The script was uncommitted when the probe ran, so every record says `git_dirty: true`
  at HEAD `3f28791`, the HEAD at launch; another session had committed it while 02 worked.
- **The run:** `levin-phase-floor-02-noise-probe-20261025T183809`, registered and detached.
  - It began at 18:38:09Z.
  - It ended **`killed`, exit 143**, at 19:47:59Z, after 16 of its 19 units, stopped by SIGTERM
    on the user's decision.
  - Its records are copied to [`02/state/`](02/state/) (`checkpoint.jsonl`, `manifest.json`,
    `status.json`, `stdout.log`, `stderr.log`). The run directory stays in `var/runs/`.
- **The report:** [`02/out/probe_02.txt`](02/out/probe_02.txt), written by `--probe-report` from
  the copied ledger alone (SHA-256 `37e01a26…`).
- **Load:** the one-minute load average was 27.8–30.3 during the δ = 0 cells, on 10 cores.

### 2.1 Step 2: the wrapper at δ = 0 is bit-identical to no wrapper

Each of the eight cases was run twice at δ = 0:
- once **unwrapped**;
- once **wrapped**: through the noising wrapper on `QSI.build_phase_groups`, white noise at
  δ = 0, and the pass-through observer on `QSI.adaptive_levin_sincos`.

The cases are {`exact`, `realistic`} × {`together`, `q-smooth`} × $x_{\rm resp}$ ∈ {980, 1e4},
with b = 0 and the seam closed, at atol 1e-45 and rtol `DEFAULT_QUADRATURE_RTOL`.

**On all eight cases the two runs agree exactly**, by `repr` of every float, in:
- `total`, `total_abserr`, `numeric_quad`, `WKB_Levin` and `analytic_rad`;
- `max_depth`, `num_regions`, `num_simple_regions` and `evaluations`;
- `total_converged` and `total_phase_limited`;
- every per-group record of every Levin sub-interval except its wall-clock `elapsed`. That is 48
  group records over 22 sub-intervals.

Two checks made this, and they agree:
- the script's own comparison, in `probe_02.txt`;
- a field-by-field re-check read from the checkpoint while writing this section.

**No δ = 0 cell reached the cap.** `max_depth` was 0–2 in the exact flavour and 6–8 in the
realistic one, so the §5 stop on the baseline did not fire.

**The δ = 1e-4 check never ran.** It was the probe's last unit, so the evidence that the injection
changes `total` was never taken.

### 2.2 Step 3: the timing probe, and why the sweep is infeasible

The first noised cell was `exact`/`together`/980 with white noise at δ = 1e-5. Its δ = 0 cell
takes 0.4 s, with 7 regions.
- It had run **about 69 minutes**, from the last recorded unit at 18:38:39Z to the SIGTERM at
  19:47:59Z, with CPU about equal to wall, without finishing.
- An earlier scratch timing of the same cell had also not finished in 540 s.
- The realistic timing cell and the δ = 1e-4 cell never started.
- There is therefore no projection in `probe_02.txt`.

**The user's reading, on stopping it.** The noise is width-independent and larger than `rtol`, so
no region can pass the driver's per-region relative test. Every Levin call therefore bisects the
full depth-20 tree. On the order of a hundred noised cells, each at that cost, put the sweep at
weeks to months on either machine.

### 2.3 Superseded by 03

The user decided on 2026-10-25 that 02's injection sweep is not run in any form. Prompt 03 (§3)
measured the mechanism directly on seven A3 v2 rows:
- it found the jitter in every scored group, cancelling or not;
- it found a discrepancy that is flat with depth;
- it found the discrepancy at round-off once the jitter is removed.

The prompt's predictions now stand as follows:
- **N1 and N3** are answered by 03 on real rows.
- **N4** moves to prompt 04, whose jitter-removed re-run gives a reference `total` per row.
- **N2's original form** is not tested. The user judged that this does not matter.

## 3. Seven rows, instrumented

**Prompt 03, run 2026-10-25 on the Mac Studio** at `98e68d3` (`handover-remedial`, clean), with no store write.

**Route (a).** A3 v2 was read through a real `datastorekit` `ShardedPool(read_only=True)` whose actors were stood in by `StoreFixtures.standin_pool`.
- `ray.put`, `compute_QuadSource_integral.remote` and the stand-in's serialisation were patched to `ray.cloudpickle` equivalents inside the harness.
- Ray was never initialised, and no lock was taken.
- The route was first proven on a `real_store_fixtures` store ([`state/fixture_proof_final.txt`](03/state/fixture_proof_final.txt)).

**The run.** The seven rows were re-run in-process by the registered, detached run `levin-phase-floor-03-instrument-20261025T194950`, which ended `done`, 7/7, exit 0. Its pickles stay in that run directory on the Mac Studio. The store was fingerprint `0e32f24a2dc2f4c9ac34f7522f9c228da790096c068b8c3109d58416f8b21d56` before and after.

- **Scripts** (all in [`scripts/`](03/scripts/)):
  - [`rebuild.py`](03/scripts/rebuild.py): step 4, `main.py`'s lookups by the same keys and tags;
  - [`run_instrument.py`](03/scripts/run_instrument.py): the wrappers, M0 and the pickles;
  - [`harness.py`](03/scripts/harness.py): route (a), and the pickler;
  - [`launch.py`](03/scripts/launch.py): the registered launch;
  - [`analyse.py`](03/scripts/analyse.py): step 7.

  Each output's header records the SHA-256 of the script that wrote it.
- **Outputs:**
  - [`out/m0_03.txt`](03/out/m0_03.txt): M0, field by field;
  - [`out/instrument_03.txt`](03/out/instrument_03.txt): every group, then M1–M5;
  - [`out/fingerprint_03.txt`](03/out/fingerprint_03.txt).
- **The store** was byte-identical at step 2, at launch, after the run and after the fingerprint: [`before`](03/state/store_files_before.txt), [`after`](03/state/store_files_after.txt). `store fingerprint`, run without `--write`, matches the sidecar.

### 3.1 M0 — the re-runs are production

On all seven rows, everything step 5 lists equals the stored row bit for bit, under `==` and by IEEE-754 bit pattern:
- `total`, `total_abserr`, `total_converged`;
- `WKB_Levin`, `numeric_quad`;
- `WKB_Levin_data.max_depth` and `num_regions`;
- every field of every group record, and of every sub-interval record, in `metadata["WKB_Levin"]["subintervals"]`.

`analytic_rad` is equal too, on every row. The one field not gated is each group record's `elapsed`, a wall-clock time (all 45 differ; the re-run took 0.76–0.96 of the stored time, median 0.83).

The inputs were rebuilt as `main.py` builds them:
- the grid tags came out as `SourceRedshiftGrid_1740_8d1d43b6` and `ResponseRedshiftGrid_145_c51d43ac`;
- every rebuilt z equals the stored z;
- the six parents equal the stored row's;
- the existence query returns each row by its serial.

The wrappers on `adaptive_levin_sincos` and `build_phase_groups` are transparent. Each Levin call was matched to its `PhaseGroup` by the label parsed from `notify_label` and confirmed by object identity.

**Fidelity of the analysis.** From the pickles alone, the driver's own single-region routine reproduces the recorded `abserr` and type of all 580 sampled depth-20 regions exactly.

### 3.2 What the bisection looks like

**Every depth-20 region is a Clenshaw–Curtis fallback region**: 189,196 of 189,196 in the 29 scored groups (at least 10 regions at depth ≥ 18). None of the 45 groups has a Levin region at depth 20.

| row | top group | F | scored groups | median σ_θ/F | median D/σ_θ | slope (real) | slope (control) | D₂₀ real/control |
|---|---|---|---|---|---|---|---|---|
| R1 | `G+r` | 1.69e-6 | 5 | 0.28–0.29 | 0.112 | 0.059 | 0.068 | 3.1e6 |
| R2 | `G+r` | 4.60e-6 | 3 | 0.31–0.32 | 0.093 | 0.067 | −0.020 | 8.8e6 |
| R3 | `G+r` | 9.19e-5 | 2 | 0.26–0.29 | 0.078 | 0.089 | 0.069 | 2.4e8 |
| R4 | `G−r` | 2.60e-6 | 5 | 0.25–0.26 | 0.099 | 0.054 | 0.148 | 5.8e6 |
| R5 | `G−r` | 6.49e-6 | 4 | 0.22–0.23 | 0.100 | 0.051 | −0.002 | 1.1e7 |
| R6 | lone `G` | 1.96e-6 | 5 | 0.34 | 0.113 | 0.027 | 0.023 | 2.0e7 |
| R7 | `G+q+r` | 2.60e-6 | 5 | 0.26 | 0.106 | 0.049 | −0.017 | 1.0e7 |

How to read the table:
- σ_θ/F is the range over the row's scored groups. D/σ_θ, the slopes and the ratio are medians over the row's scored groups.
- The slopes are of ln D on ln h over depths 12–20, from 20 sampled depth-20 regions per group.
- In the control, `theta_mod_2pi` is replaced on each depth-10 span by a degree-12 polynomial fit to it, and nothing else changes.

**The composed phase carries non-smooth jitter at about 0.2–0.35 F**, in every scored group:
- cancelling or not: the class medians are 0.270 (cancelling, 18 groups) against 0.262 (non-cancelling, 11), a ratio of 1.03;
- `G±r`, the lone `G`, and all four `Gqr` signs alike.

**The discrepancy that drives the bisection does not fall with refinement.** D is flat from depth 10 to 20 (slopes −0.005 to 0.17), at about 0.1 σ_θ.

**Remove the jitter and it is gone.** The depth-20 discrepancy falls by 3e6 to 2e8, to the round-off of the nested pair (D ≈ 1e-16 to 1e-13). In the control it is already at that level at depth 10, so it cannot fall further with h.

**The driver cannot see the floor.** `phase_err` reaches `abserr` in 0.85 % of the depth-20 regions (pooled; 0.26–2.1 % by row).

**How far `G+r` cancels.** On R1–R5, |θ'_{G+r}|/|θ'_{G−r}| is 0.26795–0.26885 at five abscissae of the `Gr` sub-interval. The prediction (1−c_s)/(1+c_s) is 0.267949, with c_s² = 0.333333. That is agreement within 0.34 %, so `G+r` oscillates at about 0.27 of `G−r`'s rate and is not stationary. R6 and R7 have no `Gr` sub-interval.

### 3.3 Verdicts

| | Number | Verdict |
|---|---|---|
| **M0** | 7/7 rows bit-identical | **holds** |
| **M1** | 29/29 scored groups in [0.1, 10]; 0.224–0.342 | **holds** |
| **M2** | both parts on 7/7 rows (slopes 0.027–0.089; D/σ_θ 0.078–0.113) | **holds** |
| **M3** | control slope ≥ 2 on 0/7 rows (−0.020 to 0.148); ratio ≥ 100 on 7/7 rows (3.1e6 to 2.4e8) | **fails**, on the slope clause; the clause is **badly posed**, recorded as such and not re-posed (03's `issues.md` I1) |
| **M4** | 1611/189,196 = 0.0085 < 0.1; Clenshaw–Curtis share 1.000 | **holds** |
| **M5** | R1–R5 within 0.34 %; inapplicable on R7 (no `Gr`) | **holds** on R1–R5 |

**The mechanism**, "a non-smooth phase floor, invisible to the driver, drives the bisection to the cap", holds if M1–M4 hold.
- **As written, it does not hold, because M3 fails.** The prompt's clause "M2 holds and M3 fails ⇒ refuted" fires by its letter.
- **What M3 measured points the other way.** Removing the jitter, and nothing else, removes the discrepancy by six to eight orders of magnitude. The slope clause cannot be met by a discrepancy that is already at round-off from depth 10.
- That reading is the user's to make at G1. 03's `log.md` note (a) gives it in full.

**H-anchor holds.** M1 and M2 hold in `G−r` on R4 and R5, in the lone `G` on R6, and in `G+r`; indeed in every scored group.

**H-cancel's condition is met** in the cancelling groups. But the non-cancelling groups carry the same floor at the same level and the same depth, so **it does not account for them**. As in §1, it fails as the whole account.

**For §2.7 layer 2.** The regions at the cap are all in the Clenshaw–Curtis branch (03's `issues.md` I2), and that branch's acceptance test is the one a declared phase floor must reach.

## 4. The floor removed

**Prompt 04, run 2026-10-25 on the Mac Studio.** The code ran from a git worktree at `98e68d3`, the tree 03 ran at. The records are in the main checkout at `c8ca155` (`handover-remedial`, clean). There was no store write, no Ray and no lock (route (a), as in §3).

**The run.** `levin-phase-floor-04-remove-20261025T231110` ended `done`, 28/28 units, exit 0. Its checkpoints and pickles stay in that run directory on the Mac Studio.

**The store** was byte-identical at every check: step 2, the stop, the resume, before launch, after the run, and after the fingerprint ([`before`](04/state/store_files_before.txt), [`after`](04/state/store_files_after.txt)). `store fingerprint`, run without `--write`, gives `0e32f24a2dc2f4c9ac34f7522f9c228da790096c068b8c3109d58416f8b21d56` and `problems: none` ([`out/fingerprint_04.txt`](04/out/fingerprint_04.txt)).

**A stop, and an amendment.** The first dispatch stopped at step 5, where E1 (c) and E2 failed at round-off: 4e-16 to 6.5e-14 rad, against an F of 1.7e-6 to 9.2e-5 ([`out/phases_04_first.txt`](04/out/phases_04_first.txt)).
- The bounds left out two round-off terms.
  - The first is the abscissa's own rounding, z = expm1(x), at about ε|dθ/du|. Predicted alone, it matches X's residual with a correlation of 0.94–1.00 ([`out/diag_abscissa_rounding_04.txt`](04/out/diag_abscissa_rounding_04.txt)).
  - The second is the ulp of arm A's unreduced remainder.
- The user amended the two gates (prompt §8, commit `d170e6d`). The scored predictions were left unchanged, and nothing had been re-run.

- **Scripts** (all in [`scripts/`](04/scripts/)):
  - [`phases.py`](04/scripts/phases.py): the arms P, A and X as one dispatcher at `PrimitivePhase.theta_mod_2pi`, with Δ^ext in mpmath at 512 bits, Φ^arm and F^arm;
  - [`check_phases.py`](04/scripts/check_phases.py): step 5, the gates E1 and E2;
  - [`run_remove.py`](04/scripts/run_remove.py) and [`launch.py`](04/scripts/launch.py): the registered run;
  - [`analyse.py`](04/scripts/analyse.py): step 8, from the checkpoints;
  - [`harness.py`](04/scripts/harness.py), [`rebuild.py`](04/scripts/rebuild.py) and [`prov.py`](04/scripts/prov.py): 03's route (a), with both trees' provenance.

  Each output's header records the SHA-256 of the script that wrote it, and both trees' `HEAD`s.
- **Outputs:**
  - [`out/phases_04.txt`](04/out/phases_04.txt): E1, E2, the reproduction of 03, F^arm per group, A1's coverage, σ_φ and the modulus;
  - [`out/remove_04.txt`](04/out/remove_04.txt): every unit, every group, and the scores.
- **Predictions** were fixed in [`state/predictions.md`](04/state/predictions.md) at 23:10:41Z, before the 23:11:10Z launch.

### 4.1 The gates

| | Number | Verdict |
|---|---|---|
| **E1 (a)** | worst \|float(Δ^ext) − delta()\| / 2 ulp = 1.000, over 80,000 abscissae | holds |
| **E1 (b)** | worst \|wrap(ρ^X − ρ^P)\| / (4εΦ^P + 1e-15) = 0.870 | holds |
| **E1 (c)**, amended | worst \|wrap(ρ^A − ρ^X)\| / (4εΦ^A + 4·2⁻⁴⁹) = 0.379 | holds |
| **E2**, amended | 29/29 scored groups; σ_θ / bound 0.22–0.34 (P), 0.10–0.77 (A), 0.05–0.20 (X); X's σ_θ ≤ 6.5e-14 ≪ 1e-2 F | holds |
| **M0** | P bit-identical to the stored row on 7/7 rows (`analytic_rad` too; only `elapsed` differs) | holds |

- **ρ^X is exact.** It equals the correctly rounded exact remainder at all 80,000 E1 abscissae (checked with `fractions`).
- **P reproduces 03.** It reproduces 03's printed medians of σ_θ and σ_θ/F in all 29 groups, to 03's digits.

### 4.2 What removing the floor does

| row | P regions | X regions (1e-7) | X/P | P wall | X wall | most at depth ≥ 18 in a scored group, X | A = X? |
|---|---|---|---|---|---|---|---|
| R1 | 34,147 | 133 | 0.0039 | 181.8 s | 1.5 s | 0 | yes |
| R2 | 29,782 | 89 | 0.0030 | 196.9 s | 1.2 s | 0 | yes |
| R3 | 33,314 | 66 | 0.0020 | 219.7 s | 0.8 s | 0 | yes |
| R4 | 52,909 | 167 | 0.0032 | 321.6 s | 2.1 s | 2 | yes |
| R5 | 26,273 | 130 | 0.0049 | 181.0 s | 1.9 s | 3 | yes |
| R6 | 22,147 | 89 | 0.0040 | 124.3 s | 1.4 s | 3 | yes |
| R7 | 23,338 | 88 | 0.0038 | 136.5 s | 1.4 s | 3 | yes |

**With the jitter gone, the cap goes.**
- No group under X or A at rtol 1e-7 reaches depth 20.
- The few regions at depth 18–19 are in `Gqr` groups on R4–R7.
- No X or A unit came near its budget: 0.4–3.0 s, against budgets of 373–965 s.

**Layer 1(a) alone does what the exact limit does, on these rows.** A, which takes kτ_R out of G's phase and leaves T's remainders as production forms them, gives the same region count as X on every row, group by group. The totals agree to ≤ 1.2e-12 relative. That includes the `Gqr` groups, whose predicted F^A_g (a maximum over the sub-interval) is 1.1–1.3 F (04's `issues.md` I7).

**At rtol 1e-8**, X reaches depth 20 in a single short chain: 2 regions at depth 20 per affected group, 4–10 per row, on R1 and R4–R7 (04's `issues.md` I6).

**The phase that is left** ([`out/phases_04.txt`](04/out/phases_04.txt), descriptive). These errors are smooth, and P, A and X share them:
- **The modulus error of G** is 0.175 F on every row.
- **G's residual φ is noisy.** In the stored samples it carries noise at 0.15–0.21 F (median), rebuilt in mpmath from the stored div/mod. Production's quantised φ_G reaches 0.46–0.78 F in its worst windows.
- So X is the jitter-free limit, not the truth (04's `issues.md` I2).

### 4.3 Verdicts

| | Rule | Number | Verdict |
|---|---|---|---|
| **R1** | under X at 1e-7, every scored group < 10 regions at depth ≥ 18, and regions ≤ P/10; on ≥ 6 of 7 rows | 7/7 rows; X/P 0.0020–0.0049; at most 3 regions at depth ≥ 18 | **holds** |
| **A1** | under A at 1e-7, every scored group with F^A_g ≤ 1e-8 has < 10 regions at depth ≥ 18 | 14 covered groups (every scored lone `G` and `G±r`); 0 at depth ≥ 18 in all 14 | **holds** |
| **N4** | \|total_P − total_X(1e-8)\| ≤ total_abserr_P on all seven | ratio 0.440, 0.0795, **1.161**, 0.245, 0.445, **1.533**, **1.942** (R1–R7) | **fails** on R3, R6, R7 |
| **R2** | \|total_X(1e-7) − total_X(1e-8)\| ≤ total_abserr_X(1e-7) on all seven | ratio 0.405, 2.1e-4, 0, 0.305, 8.9e-7, 0.474, 2.5e-3 | **holds** |

**Q5's number,** \|total_X(1e-7) − total_X(1e-8)\| / \|total_X(1e-8)\|, beside the 2026-09 sweep's 1.9e-6 (mid band), 2.84e-6 (low) and 8.3e-7 (seam):

| R1 | R2 | R3 | R4 | R5 | R6 | R7 |
|---|---|---|---|---|---|---|
| 5.36e-7 | 3.16e-9 | 0 | 6.73e-6 | 1.41e-11 | 8.21e-8 | 3.04e-10 |

**Findings §2.6 item 3 is answered.** Its refutation clause, "item 3 leaves the depth at 20", does not fire: the depth falls from 20 to at most 19, and the region count to under 0.5 % of P's.

**Its second prediction, that `total` moves by less than the row's old declared error, holds on four rows only.** That prediction is N4's rule.
- It holds on R1, R2, R4 and R5.
- It fails on R3, R6 and R7, where the stored `total_abserr` understates the jitter's effect by 1.16–1.94×. In relative terms that is 2.7e-4 (R3, a cancelling total of 7.0e-29) and 6.6–7.3e-7 (R6, R7).

**Q5 measures self-consistency.** With the floor gone, the cost of `rtol = 1e-7` against `1e-8` is at most 6.7e-6 relative (R4), and below 1e-6 on six rows. It does not bound the shared φ error.

## 5. Layer 1(a)

**Prompt 05, 2026-10-26, in three parts.** The code and the comparison tool were written on the
laptop; R9 and R10 and the wider re-measurement ran on the Mac Studio.

- **The code** is `120fdfe`. $G$'s phase remainder is now formed node by node:
  - for each table node, a constant formed exactly from the node limbs and $k$, reduced against
    $2\pi$ itself at 256 bits, and memoised;
  - plus a small part, formed in double and reduced with `WKB_mod_2pi`.

  No double of size $k\tau_R$ is formed on the way. $T$'s remainder, `raw_theta` and `theta_deriv`
  are unchanged. The tests and the four breakages are in `prompts/levin-phase-floor/logs/05-reanchor-g-phase.md`.
  On the test fixture, σ_θ falls from 0.297 $F$ to 8.8e-10 $F$.
- **The comparison tool** is `tools/store_value_diff.py`, also in `120fdfe`. It compares two closed
  stores' values, matched by physical identity, never by serial (`CLAUDE.md`, campaign conventions
  rule 7).
- **Its first use** is R9 (the parent) against R10 (the code), in §5.1.
  - Every value table of every class is bit-identical.
  - Outside `QuadSourceIntegral`, row columns differ only in timings, timestamped labels, the
    serial-derived `GkSource.parents_digest`, and GkWKB work counters in 25 rows. The user ruled
    that the prompt was wrongly worded in counting those (`[05-store-value-diff-compares-volatile-columns]`).
  - In `QuadSourceIntegral`, 542 of 864 totals move, by a median 8.7e-5 of the declared error. One
    row moves by 28×.
- **The wider re-measurement** is §5.2, on 39 A3 v2 rows. On the 11 depth-20 rows still capped
  under the parent, the change removes the cap on every one: 644 s → 4.4 s. L1, L1q and L3 fail as
  written, but only on rows that `handover` B1 had already uncapped, and on R5's short chain. L2
  holds. B1 by itself moves 36 of the 39 stored totals beyond their stored error
  (`[05-b1-moves-stored-a3v2-totals-beyond-their-error]`).

**Records** are in [`05/`](05/):
- `rehearsal/` and `wider/`, each holding `out/`, `scripts/`, `state/`, the agent's `log.md`,
  `verification.md` as first written, and `issues.md`;
- the Mac Studio orchestrator's [`review.md`](05/review.md) and its `review/` outputs and scratch
  scripts.

The scripts are byte-identical to the runs and are left unformatted (`CLAUDE.md`).

**Set in on committing** by the laptop orchestrator, from the two agents' `verification.md`:
- the subsections are numbered 5.1 and 5.2;
- three links to files kept on the Mac Studio only are made plain text.

The text is otherwise the agents'.

**The laptop's re-checks** (orchestrator note §B.4), read-only over SSH:
- the 28× row reads the tabulated totals bit for bit in both stores;
- on `low-G-r-2`, `QuadSource` recomputed at the parent equals A3 v2's stored values at all 666
  nodes and 9 columns, and adds B1's 3 nodes;
- A3 v2 is unchanged.

### 5.1 Rehearsals R9 and R10, and the value comparison (prompt §5)

**Prompt 05 §5, run 2026-10-26, 01:46–02:10 UTC, on the Mac Studio (mps026298, arm64, Darwin
27.0.0).** The records were written in the main checkout at `53084dc` (`handover-remedial`, clean
throughout). Its code is the code commit `120fdfe`'s. Python 3.13.16 from the main checkout's
venv: `ray` 2.59.0, `SQLAlchemy` 2.0.55, `datastorekit` 0.5.0, `raypoolkit` 0.3.0, `runregistrykit`
0.2.0. The load average was about 5–7 on 10 cores.

**Records** are in [`05/rehearsal/`](05/rehearsal/): `out/`, `scripts/` and `state/`, the agent's
`log.md`, this section as first written, and `issues.md`. Every command is in
[`out/commands.log`](05/rehearsal/out/commands.log). The scripts' SHA-256 are in
[`out/script_sha256.txt`](05/rehearsal/out/script_sha256.txt). The readers' `extract/` was not
copied back.

#### The two trees

| | R9 (before) | R10 (after) |
|---|---|---|
| tree | worktree `SecondaryGWKit-lpf05-e648951`, detached at `e648951` (the code commit's parent) | main checkout at `53084dc` (code = `120fdfe`) |
| how it ran | cwd and `PYTHONPATH` the worktree; the main checkout's venv python by absolute path; `PYTHONDONTWRITEBYTECODE=1` | R8's launch as written: `PYTHONPATH=.`, `./venv/bin/python` |
| run | `levin-phase-floor-05-r9-parent-20261026T014729` | `levin-phase-floor-05-r10-reanchor-20261026T015120` |
| `sh` / driver pid | 47763 / 47770 | 49749 / 49752 |
| wall | 01:47:29 → 01:50:23 | 01:51:20 → 01:54:10 |
| manifest | `git_head` `e6489519…`, `git_dirty` false, cwd the worktree | `git_head` `53084dcb…`, `git_dirty` false, cwd the main checkout |
| launcher SHA-256 | `5b984c75…` (R8's) | `5b984c75…` |
| end | `done`, exit 0, no Traceback, `stderr.log` empty | `done`, exit 0, no Traceback, `stderr.log` empty |
| store | `var/datastores/levin-phase-floor-05-r9.sqlite` + 4 shards | `var/datastores/levin-phase-floor-05-r10.sqlite` + 4 shards |

Both builds were R8's rehearsal scope: 3 k over 1e5–1e6/Mpc, zend 250, atol 1e-32, rtol 1e-7, 6
CPUs, the same `--job-name levin-phase-floor-05`, and `--campaign levin-phase-floor --prompt 05`.

At R9's launch, `lsof` showed the cwd of the driver and of a Ray `Datastore` actor to be the
worktree ([`out/r9_launch_check.txt`](05/rehearsal/out/r9_launch_check.txt)). After both runs, the
worktree's `git status --short --ignored` was empty, and `find -newer` listed nothing in it.

#### The lock

[`out/lock.log`](05/rehearsal/out/lock.log). Each command was a shell command of its own, output by `>>`.

| # | command | output | exit |
|---|---|---|---|
| 1 | `acquire --project SecondaryGWKit --purpose "levin-phase-floor prompt 05, rehearsals R9 … and R10 …" --ray-temp-dir /tmp/ray-sgk --ray-address in-process` | acquired | 0 |
| 2 | `set-pid … 47770` (R9) | recorded | 0 |
| 3 | `ray-processes --ray-temp-dir /tmp/ray-sgk` (after R9) | nothing | 0 |
| 4 | `set-pid … 49752` (R10) | recorded | 0 |
| 5 | `status --ray-temp-dir /tmp/ray-sgk` (while stopped for the question below) | HELD; owner 49752 not alive; no Ray processes | 0 |
| 6 | `ray-processes --ray-temp-dir /tmp/ray-sgk` (after the readers) | nothing | 0 |
| 7 | `release --project SecondaryGWKit --ray-temp-dir /tmp/ray-sgk` | released | 0 |
| 8 | `status --ray-temp-dir /tmp/ray-sgk` | free; no Ray processes | 0 |

#### The fingerprints

| | digest | problems | per-class |
|---|---|---|---|
| R8 (reference, `handover-12-r8-reference-20261025T210551`) | `1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7` | none | 21 classes |
| **R9** | **`1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`** | none | all 21 digests equal R8's |
| **R10** | **`1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`** | none | all 21 equal R8's; the whole `classes` object equals R9's |

The fingerprints are the ones the launcher took at the end of each build, read from `status.json`
([`out/r9_end_check.txt`](05/rehearsal/out/r9_end_check.txt),
[`out/r10_end_check.txt`](05/rehearsal/out/r10_end_check.txt)). There is no sidecar: `--build`
writes none.

#### The value comparison (prompt §5.4)

`PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff var/datastores/levin-phase-floor-05-r9.sqlite var/datastores/levin-phase-floor-05-r10.sqlite --json`,
run in the main checkout at `53084dc`. It exited **1** in 16 s. The text form, `--max-rows 1000000`,
also exited 1. Outputs: `out/store_value_diff.json` (41 MB, on the Mac Studio only),
`out/store_value_diff.txt` (10 MB, on the Mac Studio only),
[`out/store_value_diff_summary.txt`](05/rehearsal/out/store_value_diff_summary.txt).

- **Structure.** 21 classes were compared, and `not_compared` is empty. In every class, 0 rows are
  in one store only, 0 rows cannot be matched by identity and 0 columns are unresolvable.
- **Every value table of every class is bit-identical between R9 and R10**, as the tool's JSON
  shows:

  | value table | rows identical | differ / only in one / unmatched |
  |---|---|---|
  | BackgroundModelValue | 1159 | 0 / 0 / 0 |
  | TkNumericValue | 1478 | 0 / 0 / 0 |
  | TkWKBValue | 2209 | 0 / 0 / 0 |
  | GkNumericValue | 35874 | 0 / 0 / 0 |
  | GkWKBValue | 147642 | 0 / 0 / 0 |
  | GkSourceValue | 169653 | 0 / 0 / 0 |
  | QuadSourceValue | 2447 | 0 / 0 / 0 |

- **Row columns outside `QuadSourceIntegral`.** 12 classes are reported value-identical. They are
  `version`, `store_tag`, `redshift`, `wavenumber`, `tolerance`, `LambdaCDM`, `QCD_Cosmology`,
  `IntegrationSolver`, `GkSourcePolicy`, `QuadSourcePolicy`, `GkSourcePolicyData` and
  `OneLoopIntegral`, which has no rows. Eight are reported not value-identical, in their row
  columns only. [`scripts/classify_non_qsi.py`](05/rehearsal/scripts/classify_non_qsi.py) assigns
  every one of their differing columns to one of four kinds, and **0 are left unclassified**
  ([`out/classify_non_qsi.txt`](05/rehearsal/out/classify_non_qsi.txt)):

  | kind | columns | classes (rows) |
  |---|---|---|
  | wall-clock timing | `compute_time`, `stage_1_compute_time`, `{min,mean,max}_RHS_time` | wavenumber_exit_time (3), BackgroundModel (1), TkNumericIntegration (3), TkWKBIntegration (3), GkNumericIntegration (1368), GkWKBIntegration (3474), QuadSource (6) |
  | `label` | `<job>-…-<datetime.now()>`; equal once the trailing timestamp is removed | TkNumeric (3), TkWKB (3), GkNumeric (1368), GkWKB (3477), GkSource (291), QuadSource (6) |
  | `GkSource.parents_digest` | see below | GkSource (291 of 291) |
  | GkWKB work counters | `metadata` keys `rho_evals`, `rho_reused`, and `stage_1_RHS_evaluations` | GkWKBIntegration (25 of 3477) |

  **`parents_digest`.** It is the SHA-256 (hex) of the compact JSON
  (`json.dumps(…, separators=(",", ":"))`) of the GkSource's parent set. That set is the list of
  triples (z_source **serial**, GkNumericIntegration **serial** or None, GkWKBIntegration
  **serial** or None), sorted by z_source serial (`ObjectFactories/GkSource.py`
  `GkSource_parents_digest`; `ComputeTargets/GkSource.py` `GkSource_parent_set`). It is a function
  of row serials, and of nothing else.
  [`scripts/parent_serials.py`](05/rehearsal/scripts/parent_serials.py)
  ([`out/parent_serials.txt`](05/rehearsal/out/parent_serials.txt)) checks this on the stores:
  - the redshift serials are the same in both stores (0 of 1159 differ);
  - the GkNumericIntegration serials differ in 1346 of 1368 rows, and the GkWKBIntegration serials
    in 3466 of 3477. Rows were paired by label without its timestamp;
  - in each store, recomputing the digest from that GkSource's own `GkSource_parents` rows
    reproduces the stored column for 291 of 291 rows.

  The tool matched every GkSource row by identity, so the parent sets agree by identity, and only
  the serials differ.

  **The GkWKB work counters**
  ([`scripts/gkwkb_reuse_rows.py`](05/rehearsal/scripts/gkwkb_reuse_rows.py),
  [`out/gkwkb_reuse_rows.txt`](05/rehearsal/out/gkwkb_reuse_rows.txt)). In each of the 25 rows,
  one store reused the per-process residual table (`rho_reused` true, `rho_evals` 0 or 4) and the
  other built it (`rho_evals` 4632–4636). The swaps go both ways within every $k$: 11 rows were
  reused in R9 only, and 14 in R10 only. No other metadata key differs in those rows. Every
  `GkWKBValue` row, and every other GkWKB value column (`sin_coeff`, `cos_coeff`, `G_init`, …), is
  identical.

- **The user's decision (2026-10-26), relayed:** "Those columns cannot be expected to be identical.
  So I think that's just an incorrectly-worded prompt." The four kinds above are therefore not
  prompt §8's stop. A difference outside `QuadSourceIntegral` of any other kind would still be a
  stop, and there is none.

#### `QuadSourceIntegral`, tabulated per row

[`scripts/tabulate_qsi.py`](05/rehearsal/scripts/tabulate_qsi.py) reads both stores (`mode=ro`) and
the tool's JSON. Its outputs are [`out/qsi_tabulation.txt`](05/rehearsal/out/qsi_tabulation.txt)
and one row per integral in `out/qsi_rows.csv` (on the Mac Studio only). A = R9 (parent),
B = R10 (code).

- Rows were paired by physical (k, q, r, z_response), giving 864 = 864. The pairing has the same
  key set as the tool's 864 identity-matched rows, and gives 0 mismatches in `total`'s `float.hex`
  against the tool.
- All 864 rows differ in some column. Wall-clock columns differ in every row, and `label` in
  every row.

| | rows |
|---|---|
| `total` differs | **542** of 864 (322 bit-identical) |
| `WKB_Levin` differs | 542, exactly the rows where `total` differs |
| `numeric_quad` / `analytic_rad` differ | **0** / **0** |
| `total_abserr` differs | 544 |
| rows with no `WKB_Levin` part (`max_depth` None) | 291, none of which differs in `total` |

Over the 542 rows whose `total` differs:

| statistic | median | 90 % | max |
|---|---|---|---|
| $\lvert\Delta{\rm total}\rvert/\lvert{\rm total}_A\rvert$ | 1.43e-11 | 7.02e-09 | 4.03e-05 |
| $\lvert\Delta{\rm total}\rvert/$`total_abserr`$_A$ | 8.71e-05 | 3.62e-02 | 28.2 |
| $\lvert\Delta{\rm total}\rvert/$`total_abserr`$_B$ | 8.71e-05 | 3.66e-02 | 29.4 |

- Rows with $\lvert\Delta{\rm total}\rvert/$`total_abserr`$_A$ > 0.1: 22. Above 1: **one**, at
  $(k,q,r,z_{\rm resp}) = (10^6, 3.162\times10^5, 10^6, 329.64)$. There the ratio is 28.2, the
  relative change 4.0e-5, the depth 6 → 7, the regions 36 → 39, and `total_converged` is 0 in both.
- **`total_converged`:** no row changes (0→0: 355, 1→1: 509). **`total_phase_limited`:** no row
  changes (0→0: 833, 1→1: 31).
- **`WKB_Levin_max_depth`:** 15 rows change: 6→7 ×5, 7→6 ×3, 8→7 ×5, 8→6 ×1, 14→12 ×1. No row
  is at depth ≥ 15 in either store.
- **`WKB_Levin_num_regions`:** 42 rows change, with the total going from 13,726 to 13,652. The
  largest falls are on $(10^6, 10^5, 10^6)$: 79 → 55, 67 → 50, 63 → 56 and 60 → 53.
- **By depth under A**, the median $\lvert\Delta{\rm total}\rvert/$`total_abserr`$_A$ rises with
  depth: 3e-5 to 9e-5 at depths 5–7, 4.8e-4 at depth 8, and 1.2e-2 to 6.4e-2 at depths 10–14.
- **Metadata.** The non-wall-clock keys that differ are the `WKB_Levin` `value`/`abserr` tree:
  `WKB_Levin.abserr` in 544 rows, `subintervals[i].value` and `.abserr`, and
  `subintervals[i].groups[j].value` and `.abserr`. In a few rows `groups[j].regions`,
  `.simple_regions` and `.evaluations` also differ. There are 41 distinct keys, in 546 rows. In the
  other 318 rows only wall-clock keys (`…elapsed`, `…compute_time`) differ.

These are recorded, not judged. Prompt §6 scores the effect on the depth-20 rows of A3 v2.

#### The readers (prompt §5.5)

`bash docs/dk-and-rpk-migration/rehearsal/run_readers.sh var/datastores/levin-phase-floor-05-r10.sqlite var/levin-phase-floor-05/rehearsal/extract`,
with the lock held, from 02:06:12 to 02:08:36 UTC ([`out/readers.txt`](05/rehearsal/out/readers.txt)).
Overall exit **0**.

| reader | exit | wall | lookups | files written (R8) | store files after |
|---|---|---|---|---|---|
| `extract_Gk_data.py` | 0 | 26 s | 116 | 450 (531) | identical |
| `extract_GkWKB_data.py` | 0 | 48 s | 348 | 2436 (2436) | identical |
| `extract_GkSource_data.py` | 0 | 19 s | 10 | 142 (160) | identical |
| `extract_TkWKB_data.py` | 0 | 16 s | 3 | 27 (27) | identical |
| `extract_tensor_source_data.py` | 0 | 14 s | 6 | 27 (27) | identical |
| `extract_QuadSourceIntegral_data.py` | 0 | 15 s | 24 | 74 (76) | identical |

- The lookups equal R8's.
- File counts differ only where a reader draws an unseeded subsample
  (`[10-the-readers-draw-their-work-lists-unseeded]`).
- After each reader, 0 Ray processes of this venv were left, and no reader log has a Traceback.

**R10's store, before and after the readers**
([`state/r10_store_sha256_before_reads.txt`](05/rehearsal/state/r10_store_sha256_before_reads.txt),
[`state/r10_store_sha256_after_reads.txt`](05/rehearsal/state/r10_store_sha256_after_reads.txt);
`diff` empty; no `-journal`, `-wal` or `-shm` file):

```
557066beae8bf5e5416947f07687cd33771e126c31407fef2016ec826afb50cc  levin-phase-floor-05-r10.sqlite            36864
ee4552a062a0adbd7c192ffc79a0d9e33527df8a6acd6e2405054d891173062e  levin-phase-floor-05-r10-shard0000.sqlite  24076288
83c0e9b27b76d479495a19388f23dc65d864254fd28aa3a8966432666cb7cadb  levin-phase-floor-05-r10-shard0001.sqlite  24289280
5b80e1bda653a68e1c3e5d1b1f877e9f5d0c723f8555cee52892a8b6e9a96689  levin-phase-floor-05-r10-shard0002.sqlite   1077248
9b90fb154fd8051e0b3ffe2cd07fa0a484d436deb496808a400929c171a8f8d6  levin-phase-floor-05-r10-shard0003.sqlite  23543808
```

**Both stores**, all ten files, are byte-identical from before the comparison to the end
([`state/store_sha256_before_diff.txt`](05/rehearsal/state/store_sha256_before_diff.txt),
[`state/stores_sha256_final.txt`](05/rehearsal/state/stores_sha256_final.txt)). R9's equal its
hashes taken just after its build
([`state/r9_store_sha256_after_build.txt`](05/rehearsal/state/r9_store_sha256_after_build.txt)).
R9's primary is `cfba7ac4c218b7c25f0fef9114537b556530b5f71c6b96c6699818cc5fb7d2de`.

#### Against prompt §7.2

- R9 and R10 both end `done` with fingerprint `1b332ffa…`: **yes**.
- Every non-`QuadSourceIntegral` value is identical: **yes, on the user's reading.** Every value
  table is bit-identical. The row-column differences are only wall-clock timings, timestamped
  labels, the serial-derived `parents_digest`, and the GkWKB residual-reuse counters.
- The `QuadSourceIntegral` differences are tabulated: **yes**. 542 of 864 `total`s moved, all
  through `WKB_Levin`, with `numeric_quad` and `analytic_rad` untouched. R9 and R10 are not
  value-identical in `QuadSourceIntegral`, so each tree ran the code it names.
- The readers exit 0: **yes**, and the store is byte-identical.
- The lock is released: **yes**.

### 5.2 The wider re-measurement (prompt 05 §6)

**Prompt 05 §6, run 2026-10-26 on the Mac Studio (mps026298).** There was no Ray, no lock and no
store write (route (a), as in §3 and §4). Two trees took part:
- $p$, the code commit's parent `e648951` (B1's code without 05's change), in the git worktree
  `SecondaryGWKit-lpf05-e648951`;
- $c$, the code commit `120fdfe`, in the main checkout at `53084dc`, which adds only records.

Each worker loaded its packages from its own tree only. The `hello` records in
[`state/L0/ledger.jsonl`](05/wider/state/L0/ledger.jsonl) and the run's `worker_*_hello.json` show
it. Under $c$, every $G$ phase had `exact_remainder=True` and every $T$ phase `False`.

**The run.** `levin-phase-floor-05-wider-20261026T020005` ended `done`, 109/109 units, exit 0, in
12 minutes. Its checkpoints and region pickles stay in that run directory on the Mac Studio.
- Every record carries `run_wider.py`'s SHA-256 (`491d2608…`), and its tree's `HEAD` and empty
  `git status --short`.
- No unit went over budget, and none raised.

**The store** was byte-identical before, before launch, after the run and after the fingerprint
([`before`](05/wider/state/store_files_before.txt),
[`after`](05/wider/state/store_files_after_fingerprint.txt)). No journal, `-wal` or `-shm` file
appeared. `store fingerprint`, run without `--write`, gives
`0e32f24a2dc2f4c9ac34f7522f9c228da790096c068b8c3109d58416f8b21d56` and `problems: none`
([`out/fingerprint_05_wider.txt`](05/wider/out/fingerprint_05_wider.txt)).

**The rows** ([`state/sample.md`](05/wider/state/sample.md), fixed before any row ran;
[`out/sample.txt`](05/wider/out/sample.txt)). There are 39:
- 24 depth-20 rows, 3 per cell of {`G+r`, `G−r`, lone `G`, `Gqr`} × {low, mid}, the cheapest at
  distinct $k$ with stored `compute_time` ≤ 900 s;
- 03's R1–R7;
- 8 controls: two per band with depth < 20 and a group containing $G$, and two with `NULL` depth.

The `NULL` controls come from the store (read-only), because the census holds no `NULL` rows. The
rule prefers cheap rows.

**`QuadSource` is recomputed in-process**, as `main.py` computes it at this tree. The read-back is
formed as the factory forms it, with no production change
([`scripts/rebuild.py`](05/wider/scripts/rebuild.py)).

**Scripts** ([`scripts/`](05/wider/scripts/)):
- `worker.py`, `harness.py`, `rebuild.py` and `dispatch.py` are 04's harness, adapted;
- `run_wider.py` and `launch.py` are the registered run;
- `l0.py` is gate L0;
- `analyse.py` scores the run.

**Outputs:**
- [`out/L0.txt`](05/wider/out/L0.txt) and [`out/L0_final.txt`](05/wider/out/L0_final.txt);
- [`out/wider_05.txt`](05/wider/out/wider_05.txt), which holds every unit, every group and the
  scores;
- [`out/cmd/`](05/wider/out/cmd/), every command with its output.

#### Gate L0

Taken on `low-G+r-1` (2, 38302) and `ctrl-low-1` (2, 2095), under $p$. Everything was compared by
`==` and `float.hex`.

| | Number | Verdict |
|---|---|---|
| **(a)** `QuadSource` at $p$ against the stored row | 360 of 360 stored nodes bit-identical in all nine value columns; 3 nodes added, the switch node and its 2 overlap nodes, which is exactly B1's; none removed. The same holds in all 109 units of the run | holds |
| **(b)** two in-process runs of the same unit | the result, every group call and every region array (by bytes) identical, on both rows | holds |

L0 was re-run with the final scripts after one fix to the worker's bookkeeping, and gave an
identical body ([`out/L0_final.txt`](05/wider/out/L0_final.txt)).
[`state/predictions.md`](05/wider/state/predictions.md) was written at 01:57:36Z, after L0 held and
before the 02:00:05Z launch.

#### Verdicts, scored as written

| | Rule | Number | Verdict |
|---|---|---|---|
| **L1** | every depth-20 row of the sample topped by `G+r`, `G−r` or lone `G`: under $c$ at 1e-7, $p$'s scored groups each < 10 regions at depth ≥ 18, and regions ≤ $p$'s / 10 | 9 of 24 rows. Clause 1 holds on all 24. Clause 2 fails on 15: 14 rows not capped under $p$, where $c/p$ is 0.73–1.09, and R5 at 0.345 | **fails** |
| **L1q** | the same, on the `Gqr`-topped rows | 1 of 7 (R7, $c/p$ = 0.0016). The 6 failures are the drawn `Gqr` rows, none capped under $p$: $c/p$ 1.00–1.35. None has a region at depth ≥ 18 under $c$ or $p$ | **fails** |
| **L2** | every control: $\lvert{\rm total}_c - {\rm total}_p\rvert \le$ `total_abserr`$_p$ | 8 of 8; largest ratio 0.652 (`ctrl-low-2`); the two `NULL` controls bit-identical | **holds** |
| **L3** | every depth-20 row with both $c$ units in budget: $\lvert c(10^{-7}) - c(10^{-8})\rvert \le$ `total_abserr`$_c(10^{-7})$ | 29 of 31; fails on `mid-G-r-3` (1.29) and `mid-G-3` (1.70), neither capped under $p$; holds on all 11 rows capped under $p$ (largest 0.166) | **fails** |

No unit went over budget.

#### The rows capped under $p$ (not scored; the reading the user asked for)

$p$ is B1's code without 05's change. 11 of the 31 depth-20 rows are still at depth 20 under it.
The other 20 are not capped under $p$, R2 among them (05's `issues.md` W2).

| row | class | band | $p$: depth, regions | $c$ 1e-7: depth, regions | $c/p$ | $p$'s scored groups (regions at depth ≥ 18, $p$ → $c$) | L1 clause 1 | clause 2 |
|---|---|---|---|---|---|---|---|---|
| `low-G+r-3` | `G+r` | low | 20, 1340 | 8, 33 | 0.0246 | `G` 1199 → 0 | holds | holds |
| `low-G-r-2` | `G−r` | low | 20, 15068 | 7, 42 | 0.0028 | `G` 11741 → 0 | holds | holds |
| `low-G-r-3` | `G−r` | low | 20, 6822 | 8, 40 | 0.0059 | `G` 1671 → 0; `G−r` 4840 → 0 | holds | holds |
| `low-G-1` | `G` | low | 20, 3902 | 11, 34 | 0.0087 | `G` 3676 → 0 | holds | holds |
| `low-G-3` | `G` | low | 20, 831 | 7, 39 | 0.0469 | `G` 689 → 0 | holds | holds |
| R1 | `G+r` | mid | 20, 22852 | 8, 63 | 0.0028 | `G` 8908, `G+r` 6597, `G−r` 6075 → 0 | holds | holds |
| R3 | `G+r` | mid | 20, 10457 | 5, 18 | 0.0017 | `G+r` 9635 → 0 | holds | holds |
| R4 | `G−r` | mid | 20, 42830 | 8, 83 | 0.0019 | `G` 7545, `G+r` 15539, `G−r` 17307 → 0 | holds | holds |
| R5 | `G−r` | mid | 20, 55 | 5, 19 | 0.345 | none (`G+r` has 7) | holds | **fails** |
| R6 | `G` | mid | 20, 5130 | 8, 28 | 0.0055 | `G` 3115, `G+q+r` 1725 → 0 | holds | holds |
| R7 | `Gqr` | mid | 20, 16660 | 8, 27 | 0.0016 | `G` 11393, `G+q+r` 4647 → 0 | holds | holds |

**On these rows, the change removes the cap everywhere.**
- No group of any capped row keeps a region at depth ≥ 18 under $c$, at 1e-7.
- The maximum depth under $c$ is 5–11 at 1e-7, and 5–11 at 1e-8.
- L1's rule holds on 9 of 10 and L1q's on 1 of 1. R5 misses the tenfold clause because its cap
  under $p$ was one chain of about 50 regions (05's `issues.md` W4).
- L3's rule holds on all 11.

**Cost on these rows.** The $p$ wall time is 0.4–262 s per row, 644 s in all; under $c$ it is
0.2–0.55 s per row, 4.4 s in all. The budgets were never approached.

#### Descriptive

- **$\lvert{\rm total}_c - {\rm total}_p\rvert$ / `total_abserr`$_p$** (04's N4, wider, now with the
  modulus correction too):
  - on the capped rows: 0.0225–0.634, and 2.48 on `low-G-3` (05's `issues.md` W6);
  - on the uncapped rows: ≤ 0.932.
  - At $p$, R3, R6 and R7 are within their error: 0.406, 0.403 and 0.17. At the pre-B1 tree, 04
    found 1.16, 1.53 and 1.94.
- **By band:**

  | Rows | Capped under $p$ | Regions, $p$ → $c$ | Wall, $p$ → $c$ |
  |---|---|---|---|
  | Low band, drawn | 5 of 12 | 28,054 → 288 | 101 s → 4.5 s |
  | Mid band, drawn | 0 of 12 | 352 → 321 | 3.7 s → 3.5 s |
  | R1–R7 (mid) | 6 of 7 | 97,999 → 250 | 545 s → 2.4 s |

  The controls are unchanged: 42 regions under both trees.
- **`total_converged`:**
  - On the depth-20 rows it is False under $c$ on 21 of 31 at 1e-7 and 19 of 31 at 1e-8.
  - On the capped rows, 9 of 11 stay unconverged although the cap is gone (05's `issues.md` W7).
  - 3 rows have an infinite `total_abserr` under both trees.
- **B1 against the stored rows** (05's `issues.md` W1): $\lvert{\rm total}_p - {\rm total}_{\rm stored}\rvert$
  exceeds the stored `total_abserr` on 36 of 39 rows. The ratios are 5.2 to 1.5e5. The three rows
  within error are `low-Gqr-3` (stored error infinite) and the two `NULL` controls (bit-identical).

## 5a. Layer 1(a) for $T$

**Prompt 05a, 2026-10-26, in three parts**, as 05 ran. The code was written on the laptop; R11 and
R12 and the re-measurement of 05's 39 rows ran on the Mac Studio.

- **The code** is `1fc349c`. `TkSourceFunctions` gains the keyword `exact_remainder`, default on,
  passed to its WKB phase's `PrimitivePhase`. So $T$'s remainder is formed node by node and reduced
  against $2\pi$, by the construction 05 built for $G$. $T$'s anchor `z_init` is a root, so the
  anchor's end partial is non-zero in production for the first time. `raw_theta`, `theta_deriv`
  and $G$'s phase are unchanged, and `primitive_phase.py`'s code did not move. The tests and the
  four breakages are in `prompts/levin-phase-floor/logs/05a-reanchor-t-phase.md`.
  - On the test fixture, σ_θ sampled in $z$ at a table node falls from 0.24 to
    $4.8\times10^{-8}\,\varepsilon|\theta_T|$.
  - `bd38e50` corrected three comments the code commit left stale.
- **T1 was amended before §6 ran** (prompt §9, `2db3f9e`, the user's decision). The code's tests
  showed that a probe window of relative width $10^{-6}$ is not resolved by its 65 samples at
  large $|\theta_T|$, and that between table nodes the remainder keeps $\varepsilon k|p_z|$. §9
  narrows each window until it is resolved, and admits $\varepsilon(k\max|p_z| + 2\pi)$ in the bound
  under $t$.
- **R11 against R12** is §5a.1.
  - Both give `1b332ffa…`, and every value table of every class is bit-identical.
  - Outside `QuadSourceIntegral`, only the four volatile kinds of
    `[05-store-value-diff-compares-volatile-columns]` differ.
  - 424 of 864 totals move, by at most $2.9\times10^{-11}$ relative and $8.8\times10^{-5}$ of the
    declared error. No depth, region count or convergence flag changes.
- **The re-measurement** is §5a.2.
  - T0 holds: all 39 of 05a's $c$ units equal 05's $c$ units bit for bit.
  - **T1 holds by the true step** (70 of 70 windows; under $t$, σ_θ is at most
    $1.3\times10^{-5}\,\varepsilon|\theta_T|$, against 0.20–0.37 under $c$). Read literally it
    fails in 36, all aliased.
  - T2 and T3 hold. $T$'s two errors moved a total by at most $4.7\times10^{-6}$ of its declared
    error, and changed no Levin call's regions, depth or flag.
  - T4 fails on the two rows on which 05's L3 failed, at the same ratios.
  - Sampled in $u$, as production calls it, the rounding of $z = {\rm expm1}(u)$ remains: 0.14–0.29
    of $\varepsilon\tfrac{z}{1+z}|d\theta_T/du|$ (`[05a-t-phase-abscissa-rounding-remains]`).

**T1's reading, and when it was decided.** §9's rule "the largest step of the unwrapped samples"
was meant as the phase's true step per sample. Read literally, it is the folded step, which admits
aliased windows. The re-measurement agent fixed both readings in `predictions.md` at 12:30:03Z,
before the run, with the literal one to be scored, and asked which §9 meant. Both were scored at
12:35:49Z. The question reached the laptop while the run was reported as going, and the laptop
told the user that no T1 number existed yet. That was wrong. The user chose the true step, without
having seen either number, and the ruling reached the Mac Studio at about 13:23Z. After the laptop
corrected the record of the timing, the user confirmed the true step as T1's verdict of record.
The literal reading's 36 failures stay beside it.

**The issues.** On the user's word, `[05-t-remainder-keeps-the-anchoring-floor]` and `[04-g-phase-is-reduced-against-the-double-two-pi]`
are closed. §B.4 of the orchestrator note asks the user first whenever T1 or T4 fails, and T4 fails.
That failure is 05's, unchanged by $T$.

**Records** are in [`05a/`](05a/):
- `rehearsal/` and `wider/`, each holding `out/`, `scripts/`, `state/`, the agent's `log.md`,
  `verification.md` as first written, and `issues.md`;
- the Mac Studio orchestrator's [`review.md`](05a/review.md), with its scratch readers reproduced
  in full.

The scripts are byte-identical to the runs and are left unformatted (`CLAUDE.md`). The readers'
`extract/`, the pickles, the CSVs and the tool's 41 MB and 10 MB outputs stay on the Mac Studio.

**Set in on committing** by the laptop orchestrator, from the two agents' `verification.md`:
- the subsections are numbered 5a.1 and 5a.2;
- three links to files kept on the Mac Studio only are made plain text.

The text is otherwise the agents'.

**The laptop's re-checks** (orchestrator note §B.4), read-only over SSH:
- on the row of largest $|\Delta{\rm total}|/$`total_abserr` ($k = q = r = 3.162\times10^5$,
  $z_{\rm response} = 6904.72$), R11 and R12 read the tabulated totals bit for bit
  (`0x1.2b4c92b9fb462p-60`, `0x1.2b4c92b9ffc9cp-60`);
- on `low-G-r-2`, 05a's $c$ unit at `1e-7` equals 05's $c$ unit in all 16 fields by bit pattern;
- A3 v2's five files hash as they did before the run.

### 5a.1 Rehearsals R11 and R12, and the value comparison (prompt 05a §5)

**Prompt 05a §5, run 2026-10-26, 12:20–12:33 UTC, on the Mac Studio** (mps026298, arm64, Darwin
27.0.0).
- **The checkout.** The records were written in the main checkout at `149c393`
  (`handover-remedial`, clean throughout). Its code is the code commit `1fc349c`'s, up to
  `bd38e50`'s comment-only changes.
- **The software.** Python 3.13.16 from the main checkout's venv: `ray` 2.59.0, `SQLAlchemy`
  2.0.55, `datastorekit` 0.5.0, `raypoolkit` 0.3.0, `runregistrykit` 0.2.0.
- **The load** was about 5–6 on 10 cores. Prompt §6's Ray-free re-measurement ran beside the
  readers, from 12:30:47.

**Records** are in [`05a/rehearsal/`](05a/rehearsal/): `out/`, `scripts/` and `state/`, the
agent's `log.md`, this section as first written, and `issues.md`.
- Every command is in [`out/commands.log`](05a/rehearsal/out/commands.log).
- The scripts' SHA-256 are in [`out/script_sha256.txt`](05a/rehearsal/out/script_sha256.txt). All
  four (`classify_non_qsi.py`, `tabulate_qsi.py`, `tools/store_value_diff.py`, `run_readers.sh`)
  equal 05's.
- The readers' `extract/` was not copied back.

#### The two trees

| | R11 (before) | R12 (after) |
|---|---|---|
| tree | worktree `SecondaryGWKit-lpf05a-c4eaefd`, detached at `c4eaefd` (the code commit's parent) | main checkout at `149c393` (code = `1fc349c`) |
| how it ran | cwd and `PYTHONPATH` the worktree; the main checkout's venv python by absolute path; `PYTHONDONTWRITEBYTECODE=1` | R10's launch: `PYTHONPATH=.`, `./venv/bin/python` |
| run | `levin-phase-floor-05a-r11-parent-20261026T122041` | `levin-phase-floor-05a-r12-reanchor-t-20261026T122434` |
| `sh` / driver pid | 22677 / 22684 | 24894 / 24897 |
| wall | 12:20:41 → 12:23:39 | 12:24:34 → 12:27:25 |
| manifest | `git_head` `c4eaefda…`, `git_dirty` false, cwd the worktree | `git_head` `149c3938…`, `git_dirty` false, cwd the main checkout |
| launcher SHA-256 | `5b984c75…` (R8's) | `5b984c75…` |
| end | `done`, exit 0, no Traceback, `stderr.log` empty | `done`, exit 0, no Traceback, `stderr.log` empty |
| store | `var/datastores/levin-phase-floor-05a-r11.sqlite` + 4 shards | `var/datastores/levin-phase-floor-05a-r12.sqlite` + 4 shards |

**The scope.** Both builds were R8's rehearsal scope:
- 3 k over 1e5–1e6/Mpc, zend 250;
- atol 1e-32, rtol 1e-7, 6 CPUs;
- the same `--job-name levin-phase-floor-05a`, and `--campaign levin-phase-floor --prompt 05a`.

**The worktree.** At R11's launch, `lsof` showed that the driver's cwd, and that of the Ray
`Datastore` actor 22808, was the worktree
([`out/r11_launch_check.txt`](05a/rehearsal/out/r11_launch_check.txt)). After both runs, the
worktree's `git status --short --ignored` was empty, and `find -newer` listed nothing in it.

#### The lock

[`out/lock.log`](05a/rehearsal/out/lock.log). Each command was a shell command of its own, output by
`>>`.

| # | command | output | exit |
|---|---|---|---|
| 1 | `acquire --project SecondaryGWKit --purpose "levin-phase-floor prompt 05a, rehearsals R11 … and R12 …" --ray-temp-dir /tmp/ray-sgk --ray-address in-process` | acquired | 0 |
| 2 | `set-pid … 22684` (R11) | recorded | 0 |
| 3 | `ray-processes --ray-temp-dir /tmp/ray-sgk` (after R11) | nothing | 0 |
| 4 | `set-pid … 24897` (R12) | recorded | 0 |
| 5 | `ray-processes --ray-temp-dir /tmp/ray-sgk` (after the readers) | nothing | 0 |
| 6 | `release --project SecondaryGWKit --ray-temp-dir /tmp/ray-sgk` | released | 0 |
| 7 | `status --ray-temp-dir /tmp/ray-sgk` | free; no Ray processes | 0 |
| 8 | `ray-processes --ray-temp-dir /tmp/ray-sgk` | nothing | 0 |

#### The fingerprints

| | digest | problems | per-class |
|---|---|---|---|
| R8 (reference, `handover-12-r8-reference-20261025T210551`) | `1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7` | none | 21 classes |
| **R11** | **`1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`** | none | all 21 digests equal R8's |
| **R12** | **`1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`** | none | all 21 equal R8's; the whole `classes` object equals R11's |

The fingerprints are the ones the launcher took at the end of each build, read from `status.json`
([`out/r11_end_check.txt`](05a/rehearsal/out/r11_end_check.txt),
[`out/r12_end_check.txt`](05a/rehearsal/out/r12_end_check.txt); the files themselves are
[`out/r11_status.json`](05a/rehearsal/out/r11_status.json) and
[`out/r12_status.json`](05a/rehearsal/out/r12_status.json)). There is no sidecar, because
`--build` writes none.

#### The value comparison (prompt §5.4)

`PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff var/datastores/levin-phase-floor-05a-r11.sqlite var/datastores/levin-phase-floor-05a-r12.sqlite --json`,
run in the main checkout at `149c393`. It exited **1**, as expected, in 17 s. The text form, with
`--max-rows 1000000`, also exited 1.

Outputs:
- `out/store_value_diff.json` (41 MB, on the Mac Studio only);
- `out/store_value_diff.txt` (10 MB, on the Mac Studio only);
- [`out/store_value_diff_summary.txt`](05a/rehearsal/out/store_value_diff_summary.txt);
- [`out/store_value_diff.meta.txt`](05a/rehearsal/out/store_value_diff.meta.txt).

- **Structure.** 21 classes were compared, and `not_compared` is empty. In every class:
  - 0 rows are in one store only;
  - 0 rows cannot be matched by identity;
  - 0 columns are unresolvable.
- **Every value table of every class is bit-identical between R11 and R12**, as the tool's JSON
  shows:

  | value table | rows identical | differ / only in one / unmatched |
  |---|---|---|
  | BackgroundModelValue | 1159 | 0 / 0 / 0 |
  | TkNumericValue | 1478 | 0 / 0 / 0 |
  | TkWKBValue | 2209 | 0 / 0 / 0 |
  | GkNumericValue | 35874 | 0 / 0 / 0 |
  | GkWKBValue | 147642 | 0 / 0 / 0 |
  | GkSourceValue | 169653 | 0 / 0 / 0 |
  | QuadSourceValue | 2447 | 0 / 0 / 0 |

- **Row columns outside `QuadSourceIntegral`.** As in 05, 12 classes are reported value-identical:
  `version`, `store_tag`, `redshift`, `wavenumber`, `tolerance`, `LambdaCDM`, `QCD_Cosmology`,
  `IntegrationSolver`, `GkSourcePolicy`, `QuadSourcePolicy`, `GkSourcePolicyData`, and
  `OneLoopIntegral`, which has no rows.
- **Eight classes differ, in row columns only.** 05's
  [`scripts/classify_non_qsi.py`](05a/rehearsal/scripts/classify_non_qsi.py), copied unchanged
  (`26690e61…`), assigns every differing column to one of the four volatile kinds of
  `[05-store-value-diff-compares-volatile-columns]`. **0 are left unclassified**
  ([`out/classify_non_qsi.txt`](05a/rehearsal/out/classify_non_qsi.txt)):

  | kind | columns | classes (rows) | column-differences |
  |---|---|---|---|
  | wall-clock timing | `compute_time`, `stage_1_compute_time`, `{min,mean,max}_RHS_time` | wavenumber_exit_time (3), BackgroundModel (1), TkNumericIntegration (3), TkWKBIntegration (3), GkNumericIntegration (1368), GkWKBIntegration (3474), QuadSource (6) | 8607 |
  | `label` | equal once the trailing `datetime.now()` stamp is removed | TkNumeric (3), TkWKB (3), GkNumeric (1368), GkWKB (3477), GkSource (291), QuadSource (6) | 5148 |
  | `GkSource.parents_digest` | the SHA-256 of the parents' serials (05 §5.x) | GkSource (291 of 291) | 291 |
  | GkWKB work counters | `metadata` keys `rho_evals`, `rho_reused`; `stage_1_RHS_evaluations` | GkWKBIntegration (31 of 3477) | 62 |

  Nothing outside `QuadSourceIntegral` differs in any other way, so prompt §8's stop does not fire.

#### `QuadSourceIntegral`, tabulated per row

05's [`scripts/tabulate_qsi.py`](05a/rehearsal/scripts/tabulate_qsi.py), copied unchanged
(`b7508351…`), reads both stores (`mode=ro`) and the tool's JSON. Its docstring still names R9 and
R10; **here A = R11 (parent `c4eaefd`) and B = R12 (code `1fc349c`)**. Its outputs are
[`out/qsi_tabulation.txt`](05a/rehearsal/out/qsi_tabulation.txt), with one row per integral in
`out/qsi_rows.csv` (on the Mac Studio only). Further counts from the CSV are in
[`out/qsi_extra_counts.txt`](05a/rehearsal/out/qsi_extra_counts.txt).

- **The pairing.** Rows were paired by physical (k, q, r, z_response), giving 864 = 864, with one
  atol and one rtol, (−32, −7). The pairing has the same key set as the tool's 864 identity-matched
  rows, and 0 mismatches in `total`'s `float.hex` against the tool.
- **All 864 rows differ in some column.** Wall-clock columns and `label` differ in every row, and
  so does `metadata` (below).

| | rows |
|---|---|
| `total` differs | **424** of 864 (440 bit-identical) |
| `WKB_Levin` differs | 435. Every row whose `total` differs is among them; in 11 more, the change rounds away in `total` |
| `numeric_quad` / `analytic_rad` differ | **0** / **0** |
| `total_abserr` differs | 476 |
| rows with no `WKB_Levin` part (`max_depth` None) | 291, none of which differs in `total` |

Over the 424 rows whose `total` differs:

| statistic | median | 90 % | max |
|---|---|---|---|
| $\lvert\Delta{\rm total}\rvert/\lvert{\rm total}_A\rvert$ | 1.38e-15 | 2.84e-14 | 2.92e-11 |
| $\lvert\Delta{\rm total}\rvert/$`total_abserr`$_A$ | 8.25e-09 | 4.36e-08 | 8.81e-05 |
| $\lvert\Delta{\rm total}\rvert/$`total_abserr`$_B$ | 8.25e-09 | 4.36e-08 | 8.81e-05 |

- Rows with $\lvert\Delta{\rm total}\rvert/$`total_abserr` > 0.1: **0** (and so 0 above 1).
- **The largest ratio** is at $(k,q,r,z_{\rm resp}) = (3.162\times10^5, 3.162\times10^5,
  3.162\times10^5, 6904.72)$. There the ratio is 8.8e-5 and the relative change 3.5e-12, at depth
  11, with 32 regions and `total_converged` 0 in both stores. The 15 largest ratios are all on the
  equal-$k$ diagonals $k = q = r = 10^5$ and $3.162\times10^5$, at depths 10–12.
- **`total_converged`:** no row changes (0→0: 355, 1→1: 509). **`total_phase_limited`:** no row
  changes (0→0: 833, 1→1: 31).
- **`WKB_Levin_max_depth`:** no row changes. **`WKB_Levin_num_regions`:** no row changes, with
  13,652 regions in both stores.
- **By depth under A,** the median $\lvert\Delta{\rm total}\rvert/$`total_abserr`$_A$ is:
  - 2e-9 to 1.1e-8 at depths 2–8;
  - 1.5e-6 to 1.7e-5 at depths 10–14;
  - the maximum anywhere is 8.8e-5, at depth 11.
- **`total_abserr` = inf in both stores:** 26 rows, at depths 0–8. 12 of their `total`s differ, by
  1.1e-16 to 1.0e-15 relative, and the tabulation prints their ratio as 0. This is the open issue
  `[04-roundoff-floor-can-be-infinite]`.
- **Metadata.** The non-wall-clock keys that differ, 29 distinct, are two families:
  - `partition.handover.T{q,r}.handover_continuity[i].d{T,Tprime}_rel`, **in every one of the 864
    rows**. This is expected (§B.5). The diagnostic takes $\sin$ and $\cos$ of $T$'s
    `theta_mod_2pi`, which is what this prompt changes. In 292 rows these are the only
    non-wall-clock keys that differ: the 291 rows with no WKB part, and one at depth 0;
  - the `WKB_Levin` `value`/`abserr` tree (`WKB_Levin.abserr` in 476 rows, `subintervals[i]`, and
    `subintervals[i].groups[j]`), in 572 rows. No `regions`, `simple_regions` or `evaluations` key
    differs.
- **R11 and R12 are not value-identical in `QuadSourceIntegral`.** So each tree ran the code it
  names.

These are recorded, not judged. Prompt §6 scores the effect on A3 v2's rows.

**Beside 05's R9/R10, for orientation only.** 05 changed $G$'s phase, and moved 542 `total`s by up
to 4.0e-5 relative and 28× `total_abserr`. It changed 15 depths and 42 region counts. This prompt
changes $T$'s phase, and moves 424 `total`s by at most 2.9e-11 relative and 8.8e-5 ×
`total_abserr`. It changes no depth, region count or convergence flag.

#### The readers (prompt §5.5)

`bash docs/dk-and-rpk-migration/rehearsal/run_readers.sh var/datastores/levin-phase-floor-05a-r12.sqlite var/levin-phase-floor-05a/rehearsal/extract`,
with the lock held, from 12:29:51 to 12:32:26 UTC
([`out/readers.txt`](05a/rehearsal/out/readers.txt)). Overall exit **0**.

| reader | exit | wall | lookups | files written (05's R10) | store files after |
|---|---|---|---|---|---|
| `extract_Gk_data.py` | 0 | 28 s | 116 | 387 (450) | identical |
| `extract_GkWKB_data.py` | 0 | 57 s | 348 | 2436 (2436) | identical |
| `extract_GkSource_data.py` | 0 | 20 s | 10 | 162 (142) | identical |
| `extract_TkWKB_data.py` | 0 | 15 s | 3 | 27 (27) | identical |
| `extract_tensor_source_data.py` | 0 | 14 s | 6 | 27 (27) | identical |
| `extract_QuadSourceIntegral_data.py` | 0 | 17 s | 24 | 73 (74) | identical |

- The lookups equal 05's and R8's.
- File counts differ only where a reader draws an unseeded subsample
  (`[10-the-readers-draw-their-work-lists-unseeded]`).
- After each reader, 0 Ray processes of this venv were left, and no reader log has a Traceback.

**R12's store, before and after the readers.** The `diff` is empty, and there is no `-journal`,
`-wal` or `-shm` file
([`state/r12_store_sha256_before_reads.txt`](05a/rehearsal/state/r12_store_sha256_before_reads.txt),
[`state/r12_store_sha256_after_reads.txt`](05a/rehearsal/state/r12_store_sha256_after_reads.txt)):

```
94dae1cca60ef5d58e9ef298d8fdd4fbf937a7eebbdd3f1495e9ca0b6300c749  levin-phase-floor-05a-r12.sqlite            36864
b42aa513f7d75b563ed196e4e8d6065c20606e8357565ebec912d36dbacb4e04  levin-phase-floor-05a-r12-shard0000.sqlite  24076288
a5d54bbbe8d6b1a64c47ea252f5b11be1dad640e2d061746493276e55254a73f  levin-phase-floor-05a-r12-shard0001.sqlite  24203264
af01699e932eeda9b24d8e4661fb284c3bec8ad1f0531f6c4f8bcb4d4897b273  levin-phase-floor-05a-r12-shard0002.sqlite   1077248
5b249c8510b5bd91ece9cb67bc060e17cd12bbac475c71246836bb861835c9da  levin-phase-floor-05a-r12-shard0003.sqlite  23560192
```

**Both stores, all ten files, are byte-identical from before the comparison to the end**
([`state/store_sha256_before_diff.txt`](05a/rehearsal/state/store_sha256_before_diff.txt),
[`state/stores_sha256_final.txt`](05a/rehearsal/state/stores_sha256_final.txt)). R11's files equal
the hashes taken just after its build
([`state/r11_store_sha256_after_build.txt`](05a/rehearsal/state/r11_store_sha256_after_build.txt)).
R11's primary is `8553800554d70f69d0fd90655899ed819bb5bf2456d62456da293f660e1a7cb8`.

#### Against prompt §7.2

- R11 and R12 both end `done` with fingerprint `1b332ffa…`: **yes**.
- Every value table outside `QuadSourceIntegral` is identical, and every other difference there is
  of the four kinds: **yes**.
  - All 7 value tables are bit-identical: 360,462 rows.
  - 0 differences are unclassified, and 0 rows are in one store only.
- The `QuadSourceIntegral` differences are tabulated: **yes**.
  - 424 of 864 `total`s moved, all through `WKB_Levin`, by at most 2.9e-11 relative and 8.8e-5 ×
    `total_abserr`.
  - No depth, region count or convergence flag changed.
  - `handover_continuity` moved in every row.
- The readers exit 0: **yes**, and the store is byte-identical.
- The lock is released: **yes**.

### 5a.2 The wider re-measurement for $T$ (prompt 05a §6, with §9's T1)

**Prompt 05a §6, with T1 as amended by §9, run 2026-10-26 on the Mac Studio (mps026298).** There
was no Ray, no lock and no store write (route (a), as in §3–§5). Two trees took part:
- $c$, the code commit's parent `c4eaefd`, whose code is 05's $c$: $G$ node-anchored, $T$ not. It
  ran from the git worktree `SecondaryGWKit-lpf05a-c4eaefd`.
- $t$, the code commit `1fc349c`: $T$'s remainder node-anchored and reduced against $2\pi$. It ran
  from the main checkout at `149c393`, whose code is `1fc349c`'s up to `bd38e50`'s comments.

The rows are 05's 39, from 05's `sample.json` copied unchanged
([`state/sample.json`](05a/wider/state/sample.json), SHA-256 `73aa7876…`, equal to the
`sample_sha256` 05's run recorded). The harness is 05's
([`scripts/`](05a/wider/scripts/); its diff against 05's copy is
[`out/scripts_diff_against_05_final.txt`](05a/wider/out/scripts_diff_against_05_final.txt)).
Its trees are renamed $c$/$t$, and it adds the phase probe ([`scripts/probe.py`](05a/wider/scripts/probe.py)).

Each worker loaded its packages from its own tree only, as recorded per unit. Under $c$, every $T$
phase had `exact_remainder` False and every $G$ phase True. Under $t$, both were True.

**The run.** `levin-phase-floor-05a-wider-20261026T123047` ended `done`, 109/109 units, exit 0,
in under two minutes. Its checkpoints and pickles stay in that run directory on the Mac Studio.
- The units ran in order: $c$@1e-7 on all 39 rows, $t$@1e-7 on all 39, and $t$@1e-8 on the 31
  depth-20 rows. The budget of the $t$ units was 3× the row's $c$ wall time.
- Every record carries `run_wider.py`'s SHA-256 (`af656ad4…`) and its tree's `HEAD` and empty
  `git status --short`.
- No unit went over budget (the largest wall/budget is 0.861), none raised, and the probe raised
  nowhere.

**The store** was byte-identical before, before the launch, after the run and after the
fingerprint ([`before`](05a/wider/state/store_files_before.txt),
[`after`](05a/wider/state/store_files_after_fingerprint.txt)). No journal, `-wal` or `-shm` file
appeared. `store fingerprint`, run without `--write`, gives
`0e32f24a2dc2f4c9ac34f7522f9c228da790096c068b8c3109d58416f8b21d56` and `problems: none`
([`out/fingerprint_05a_wider.txt`](05a/wider/out/fingerprint_05a_wider.txt)).

**The phase probe** reads phase objects only and runs no quadrature.
- **Where.** It covers every Levin sub-interval of every row with an oscillatory $T$ factor, and
  every such factor: 91 windows on 37 rows. Each window starts at the sub-interval's low-$z$ end
  $z_{\min}$ and is $[z_{\min}, z_{\min}(1+w)]$ with $w = 10^{-6}/2^n$.
- **What each tree computes at every level** until its 65 samples stop being distinct doubles:
  - $\sigma_\theta$ of `theta_mod_2pi` sampled in $z$, as §3 test 3 computes it;
  - the same sampled in $u$;
  - the largest unwrapped step;
  - $\max|p_z|$, from `cs_tau.end_partial`.
- **The level used** is the first at which both trees' largest unwrapped step is below $\pi/2$.
  No window with $\varepsilon|\theta_T| \ge 10^{-11}$ was unresolved.
- **Where it is kept.** Every level of both ladders, and the samples as `float.hex` at the level
  used, are in [`state/probe_windows.json`](05a/wider/state/probe_windows.json).
  [`scripts/rescore_t1.py`](05a/wider/scripts/rescore_t1.py) re-scores T1 from that file alone,
  recomputing every $\sigma$ from the samples, and agrees in every window
  ([`out/cmd/24_rescore_t1.txt`](05a/wider/out/cmd/24_rescore_t1.txt)).

**Outputs:**
- [`out/T0.txt`](05a/wider/out/T0.txt);
- [`out/wider_05a.txt`](05a/wider/out/wider_05a.txt): every unit, every group, every probe window
  under both readings, and the scores;
- [`out/convergence_kinds_t.txt`](05a/wider/out/convergence_kinds_t.txt);
- [`out/commands.log`](05a/wider/out/commands.log), which has every command with its output.

#### Gate T0

| | Number | Verdict |
|---|---|---|
| **(a)** `git diff --stat 120fdfe c4eaefd -- . ':!docs' ':!prompts'` | `CLAUDE.md` alone | holds |
| **(b)** $c$@1e-7 against 05's $c$ unit, on `low-G+r-1` and `ctrl-low-1` | `total`, `total_abserr`, and all 7 calls' value and abserr: 16 doubles per row, identical by `==` and `float.hex`. So are the whole result summary, the call summaries and every region array of 05's pickles | holds |
| **(c)** two in-process runs of the same $t$ unit, on both rows | result, calls, regions, probe summaries and every probe sample bit-identical | holds |

[`state/predictions.md`](05a/wider/state/predictions.md) was written at 12:30:03Z, after T0 held
(12:28:33Z) and before the 12:30:47Z launch. It quotes §6's predictions with §9's T1 in place of
§6's, and fixes how each rule is read.

#### Verdicts, scored as written

*(T1's scored verdict was later taken by the true step, by the user's decision: it holds. See
below the table. The T1 row here is the literal reading, kept beside it.)*

| | Rule | Number | Verdict |
|---|---|---|---|
| **T1** (§9) | in every resolved window with $\varepsilon\lvert\theta_T\rvert \ge 10^{-11}$ rad, sampled in $z$: $\sigma_c \ge 0.1\,\varepsilon\lvert\theta_T\rvert$ and $\sigma_t \le \max(10^{-3}\varepsilon\lvert\theta_T\rvert,\ \varepsilon(k\max\lvert p_z\rvert+2\pi),\ 10^{-13})$ | 70 scored windows, 0 unresolved. The $c$ clause holds in all 70: $\sigma_c$ = 0.196–0.374 $\varepsilon\lvert\theta_T\rvert$. The $t$ clause holds in 34 ($\sigma_t \le 1.3\times10^{-5}\,\varepsilon\lvert\theta_T\rvert$) and fails in 36 ($\sigma_t$ 0.016–0.23 $\varepsilon\lvert\theta_T\rvert$). Those 36 are exactly the windows the literal step rule accepts while the phase steps 4.9–352 rad per sample (below) | **fails** |
| **T2** | every row (39), $t$@1e-7: no group has a region at depth ≥ 18 | 39 of 39; largest depth 11 | **holds** |
| **T3** | every row (39): $\lvert{\rm total}_t - {\rm total}_c\rvert \le$ `total_abserr`$_c$ at 1e-7 | 39 of 39; largest ratio $4.66\times10^{-6}$ (`low-G-1`); largest relative change $3.6\times10^{-12}$ (R4); 13 totals bit-identical | **holds** |
| **T4** | every depth-20 row (31) with both $t$ units in budget: $\lvert t(10^{-7}) - t(10^{-8})\rvert \le$ `total_abserr`$_t(10^{-7})$ | 29 of 31; fails on `mid-G-r-3` (1.29) and `mid-G-3` (1.70), the same rows and ratios as 05's L3 under $c$; holds on all 11 rows capped under B1 (largest 0.166) | **fails** |

**T1's failure is the probe's step rule, not the phase.**
- §9 halves a window while "the largest step of the unwrapped samples" is $\pi/2$ or more. Read
  as written, that is the folded step, which can be small while the samples advance by many cycles.
- On those windows, `numpy.unwrap` removes whole cycles per index. The rounding of the abscissae
  then reads as jitter of $0.13$–$0.30\,\varepsilon z|d\theta_T/dz|$, whatever the remainder.
- **By the true step** (unscored; both readings were fixed before the run, and both are kept), the
  same rule holds in **70 of 70** windows:
  - $\sigma_t$ is $4.4\times10^{-10}$–$1.31\times10^{-5}\,\varepsilon|\theta_T|$, at most 0.013 of
    its bound;
  - $\sigma_c$ is 0.198–0.374.
  - The reading by the true step means the first level at which $|d\theta_T/dz|(b-a)/64 < \pi/2$
    also holds in both trees.
- The question of which reading §9 means is the user's (05a's `issues.md` X1).

**T1's scored verdict, by the user's decision after the run: holds.**
- The coordinator relayed the decision to the Mac Studio session at about 13:23Z. The user chose
  "True step (Recommended)": *"T1 is scored on windows whose true step |dθ/dz|(b−a)/64 is below
  π/2, narrowing further where it isn't. This is what §9 meant by 'resolved'. The literal
  unwrapped-step reading is reported beside it, unscored."*

| | Rule | Number | Verdict |
|---|---|---|---|
| **T1** (§9, scored by the true step) | as above, on windows resolved by $\lvert d\theta_T/dz\rvert(b-a)/64 < \pi/2$ under both $c$ and $t$ | 91 windows, 70 with $\varepsilon\lvert\theta_T\rvert \ge 10^{-11}$, 0 unresolved, true in 70. $\sigma_c$ 0.198–0.374 $\varepsilon\lvert\theta_T\rvert$; $\sigma_t$ $4.4\times10^{-10}$–$1.31\times10^{-5}\,\varepsilon\lvert\theta_T\rvert$, at most 0.0131 of its bound ([`out/cmd/26_T1_true_step_scored.txt`](05a/wider/out/cmd/26_T1_true_step_scored.txt)) | **holds** |
| T1 (§9, literal step; now unscored) | the table above | 36 of 70 false, all aliased | (fails) |

- **No re-probe was needed.** The kept levels resolve every window by the true step, and the level
  chosen by the true step alone is, in all 91 windows, the level whose samples were saved.
- **The timing, as the files show it,** is in
  [`state/predictions_note_T1_reading.md`](05a/wider/state/predictions_note_T1_reading.md):
  - `predictions.md` fixed both readings at 12:30:03Z;
  - both were first scored at 12:35:49Z;
  - the decision reached the Mac Studio session at about 13:23Z.

**§9's unscored items.**
- The term $\varepsilon(k\max|p_z| + 2\pi)$ is the largest of the three in **0** windows: the
  windows sit at or near table nodes, with $k\max|p_z| \le 10^{-6}|\theta_T|$.
- **Sampled in $u$**, as production calls the phase, $\sigma_t$ is 0.14–0.29 of the abscissa term
  $\varepsilon\tfrac{z}{1+z}|d\theta_T/du|$ everywhere.
  - It exceeds $0.1\,\varepsilon|\theta_T|$ in 14 windows at $z \gg 1$, at 0.10–0.22.
  - Under $c$ it is 0.21–0.40.
  - At $z < 1$ it falls to 0.0025–0.0096 under $t$.
  - This is §0.1's prediction: for $T$ the abscissa term is the size of the removed floor wherever
    $z \gg 1$. An issue is proposed (X2).

#### Descriptive

- **$t$ against $c$:**
  - all 219 Levin group calls are the same sequence, with the same region count, maximum depth and
    convergence flag. That includes the 140 `Gqr` groups and the regions at each sub-interval's
    low-$z$ end;
  - `total_converged` is unchanged on every row;
  - the totals move by at most $4.7\times10^{-6}$ of `total_abserr`$_c$.

  On these rows, $T$'s two errors were never what the integrator saw.
- **Cost:** the regions are unchanged (low band 288, mid band 321, R1–R7 250, the 11 capped rows
  426 at 1e-7). The wall times are 0.06–1.15 s per unit and carry the host's load.
- **The kinds of non-convergence** under $t$ ([`out/convergence_kinds_t.txt`](05a/wider/out/convergence_kinds_t.txt);
  `convergence_kinds.py` unchanged, SHA-256 `49c83a72…`):

  | | resolution | bound only | phase-limited |
  |---|---|---|---|
  | 1e-7 | 18 | 32 | 17 |
  | 1e-8 | 21 | 24 | 27 |

  These equal 05's $c$ (`prompts/levin-phase-floor/measure/out/convergence_kinds.txt`).

## 6. The stored phase

**Prompt 06, 2026-10-26 and 27, in three parts**, as 05 and 05a ran. The code was written on the
laptop; R13 and R14 and the re-measurement of 05's 39 rows ran on the Mac Studio; finding P1 was
investigated from the laptop afterwards, on the Mac Studio's stores.

- **The code** is `dc9d28c`. Each `GkWKBIntegration` and `TkWKBIntegration` value stores its
  residual $r = \Delta\theta - \rho.\delta$, formed from those two small terms, in a new
  `theta_residual` column (on `GkSourceValue` too). Its `theta_mod_2pi` and `theta_div_2pi` are
  the exact remainder and cycle count of the true phase against $2\pi$, formed in integer
  arithmetic from the table's limbs and partials. The consumers build $\varphi$ from $r$:
  $\varphi_T = r$, and $\varphi_G = r + k\,\tau.\delta(z_s, z_{\rm init})$, unwrapped in
  `_build_phase` and checked against the rectifier's shifts. The tests and the five breakages are
  in `prompts/levin-phase-floor/logs/06-producers-store-the-residual.md`.
  - On the test geometry every stored remainder is within 0.500 ulp($2\pi$) of the exact one at
    $k$ up to $3\times10^8$, and the consumers' $\varphi$ has window RMS at most
    $1.8\times10^{-10}\,{\rm ulp}(\theta)$, against 0.37–3.9 for the old construction.
- **The prompt was amended before and during dispatch** (its §9, points 1–6). Points 1–4 and 6
  were the user's decisions; S1 is scored on pure-WKB windows only.
- **R13 against R14** is §6.1. Both give `1b332ffa…`. Outside the five classes 06 changes, every
  value table is identical. Inside them, `theta_div_2pi` changes in no row and the remainder by a
  median 0.3 $\varepsilon|\theta|$; 554 of 864 `QuadSourceIntegral` totals move, by a median
  $2.8\times10^{-11}$ relative. Two totals at $z_{\rm response} = 250$ move by $1.8\times10^4$ and
  484 times R13's declared error: that is P1, §6.3. No disagreement warning; the readers exit 0.
- **The re-measurement** is §6.2. U0 holds. **S1 holds**: in all 6,700 pure-WKB $G$ windows on
  R1–R7, $\varphi_G$'s noise falls from production's quantised value to at most
  $8.8\times10^{-14}F$. S3 holds (largest depth 11). S2 fails in 2,115 of 12,862 $T$ windows, all
  at $z \ge 1.75\times10^7$, where the metric measures $\varphi_T$'s own shape equally under both
  trees. S4 fails on 5 of 39 rows and S5 on 3 of 31, both as findings about the declared error.
- **P1** is §6.3: a defect of `AdaptiveLevin`, not of 06.

**The decisions, each the user's.** Route (B) for reading A3 v2 under the new code; S1's reading
(I), `z_init == z_source`, ruled with no S1 number in existence; check 4 passed with the 185
`UNCLASSIFIED` all inside the five classes. On 2026-10-27,
`[02-consumer-phi-below-the-storage-granularity]` was closed on S1 and S3, with S2's failure read
as the metric's (W4); P1 was opened as an `AdaptiveLevin` defect for this campaign, to be fixed
generically; R13, R14 and the scratch copy of A3 v2 are kept.

**Records** are in [`06/`](06/):
- `rehearsal/` and `wider/`, each holding `out/`, `scripts/`, `state/`, the agent's `log.md`,
  `verification.md` as first written, and `issues.md`;
- the Mac Studio orchestrator's [`review.md`](06/review.md), with its scratch readers in `review/`;
- `p1/`, the investigation of P1: [`report.md`](06/p1/report.md), `scripts/` and `out/`;
- `laptop_rechecks/`, the laptop's two re-checks;
- [`KEPT_ON_MAC_STUDIO.md`](06/KEPT_ON_MAC_STUDIO.md), the SHA-256 of every file left on the Mac
  Studio for size.

The scripts are byte-identical to the runs and are left unformatted (`CLAUDE.md`).

**Set in on committing** by the laptop orchestrator, from the two agents' `verification.md`: the
subsections are numbered 6.1 and 6.2. The text is otherwise the agents'. §6.3 is the laptop's.

**The laptop's re-checks** (orchestrator note §B.4), read-only over SSH:
- on the changed `GkWKBValue` of largest $|\theta|$, each store holds exactly one row with the
  tabulated cycle count and remainder (`-0x1.8cf0843e97b54p+1` and `-0x1.8cf083e8164e1p+1`), and
  $|\Delta{\rm mod}| = 0.237\,\varepsilon|\theta|$
  ([`recheck4.txt`](06/laptop_rechecks/recheck4.txt));
- on `mid-G-1`, the $t_5$ unit at `1e-7` equals 05a's $t$ unit in total, `total_abserr` and all
  five calls, by bit pattern ([`recheck6.txt`](06/laptop_rechecks/recheck6.txt)).

### 6.1 Rehearsals R13 and R14, and the value comparison (prompt 06 §5)

**Prompt 06 §5, run 2026-10-26, 21:55–22:15 UTC, on the Mac Studio** (mps026298, arm64, Darwin
27.0.0).
- **The trees.** Both builds ran from git worktrees, so that the main checkout did not move:
  - R13 ran in `SecondaryGWKit-lpf06-9f66622`, detached at `9f66622`, the parent of the code commit
    `dc9d28c`;
  - R14 ran in `SecondaryGWKit-lpf06-f5cee4c`, detached at Part B's dispatch SHA `f5cee4c`. Its code
    is `dc9d28c`'s; `dc9d28c..f5cee4c` touches only `prompts/`.
- **The main checkout** stayed at `28ebaf0` and clean throughout. It holds the venv, the stores,
  the registry and these records.
- **The software.** Python 3.13.16 from the main checkout's venv: `ray` 2.59.0, `SQLAlchemy`
  2.0.55, `datastorekit` 0.5.0, `raypoolkit` 0.3.0, `runregistrykit` 0.2.0, `numpy` 2.2.4 and
  `scipy` 1.16.3.
- **The load** was about 5–10 on 10 cores. Prompt §6's Ray-free re-measurement ran beside these
  builds.

**Records** are in [`06/rehearsal/`](06/rehearsal/): `out/`, `scripts/` and `state/`, the agent's
`log.md`, this section as first written, and `issues.md`.
- Every command is in [`out/commands.log`](06/rehearsal/out/commands.log).
- The scripts' SHA-256 are in [`out/script_sha256.txt`](06/rehearsal/out/script_sha256.txt):
  - `classify_non_qsi.py` (`26690e61…`) and `tabulate_qsi.py` (`b7508351…`) are 05's, copied
    unchanged and byte-identical (`cmp`);
  - `run_readers.sh` (`7c63a5ba…`) and the launcher (`5b984c75…`) equal 05's;
  - `tools/store_value_diff.py` is `7997af85…` in the code worktree. That is the code commit's
    §1.5 extension. The parent worktree and the main checkout still hold 05's `5c92d8e3…`.
- The readers' `extract/` (176 MB) was not copied back, and neither was the 1.09 GB
  `out/store_value_diff.json` (see the log's observations).

#### The two builds

| | R13 (before) | R14 (after) |
|---|---|---|
| tree | worktree at `9f66622` (parent of `dc9d28c`) | worktree at `f5cee4c` (code `dc9d28c`) |
| how it ran | cwd and `PYTHONPATH` the worktree; the main checkout's venv python by absolute path; `PYTHONDONTWRITEBYTECODE=1` | the same, in its own worktree |
| run | `levin-phase-floor-06-r13-parent-20261026T215550` | `levin-phase-floor-06-r14-residual-20261026T215945` |
| `sh` / driver pid | 97736 / 97740 | 99934 / 99938 |
| wall | 21:55:50 → 21:58:44 (heartbeat) | 21:59:45 → 22:02:40 (heartbeat) |
| manifest | `git_head` `9f66622d…`, `git_dirty` false, cwd the parent worktree | `git_head` `f5cee4c7…`, `git_dirty` false, cwd the code worktree |
| cwd of the driver and of the `Datastore` actor (`lsof`) | the parent worktree (97740, 97834) | the code worktree (99938, 133) |
| end | `done`, exit 0; no Traceback; `stderr.log` empty | `done`, exit 0; no Traceback; `stderr.log` empty |
| store | `var/datastores/levin-phase-floor-06-r13.sqlite` + 4 shards | `var/datastores/levin-phase-floor-06-r14.sqlite` + 4 shards |

**The scope.** Both builds were R8's rehearsal scope, launched as 05a launched R11:
- 3 k over 1e5–1e6/Mpc, zend 250;
- atol 1e-32, rtol 1e-7, 6 CPUs;
- `--job-name levin-phase-floor-06` and `--campaign levin-phase-floor --prompt 06`.

**The worktrees were not written.** After both builds, after the readers, and at the end, each
worktree's `git status --short --ignored` was empty, and `find -newer` the pre-R13 marker listed
nothing in either ([`out/r13_end_check.txt`](06/rehearsal/out/r13_end_check.txt),
[`out/r14_end_check.txt`](06/rehearsal/out/r14_end_check.txt),
[`out/final_check.txt`](06/rehearsal/out/final_check.txt)).

#### The repairs' agreement, and `_check_phase_sign` (prompt §0.2, §8; dispatch §B.5)

**R14 printed no `!! WARNING (GkSourcePolicyData` line.** It printed no other `!! WARNING` line
either, and `_check_phase_sign` did not raise.
- The count is 0 in R14's launch log, `stdout.log` and `stderr.log`, for each of these patterns:
  `!! WARNING (GkSourcePolicyData`, any `!! WARNING`, `_check_phase_sign`, `Error`, `Exception`
  and `Traceback`.
- **Ray's own worker logs.** Only the `Datastore` actor's output reaches the launch log, so the
  same patterns were also searched in Ray's worker logs for both sessions: 12 `worker-*.out` and 12
  `worker-*.err` each, under `/tmp/ray-sgk/session_*_97740` and `…_99938`. Every count is 0
  ([`out/ray_worker_logs_check.txt`](06/rehearsal/out/ray_worker_logs_check.txt)).
- Those logs record the same tasks in both builds: 291 `apply_GkSource_policy`, 291
  `assemble_GkSource_values`, 3480 `WKB_phase_function`, 1371 `numeric_with_phase_cut`, 864
  `compute_QuadSource_integral`, 6 `compute_quad_source`, 3 `find_horizon_exit_time` and 1
  `compute_background`.

#### The lock

[`out/lock.log`](06/rehearsal/out/lock.log). Each lock command was a shell command of its own, with
its output appended by `>>`.

| # | command | output | exit |
|---|---|---|---|
| 1 | `acquire --project SecondaryGWKit --purpose "levin-phase-floor prompt 06 section 5, rehearsals R13 … and R14 …" --ray-temp-dir /tmp/ray-sgk --ray-address in-process` | acquired | 0 |
| 2 | `set-pid … 97740` (R13) | recorded | 0 |
| 3 | `ray-processes --ray-temp-dir /tmp/ray-sgk` (after R13) | nothing | 0 |
| 4 | `set-pid … 99938` (R14) | recorded | 0 |
| 5 | `ray-processes` (after R14) | nothing | 0 |
| 6 | `ray-processes` (after the readers) | nothing | 0 |
| 7 | `release --project SecondaryGWKit --ray-temp-dir /tmp/ray-sgk` | released | 0 |
| 8 | `status --ray-temp-dir /tmp/ray-sgk` | free; no Ray processes | 0 |
| 9 | `ray-processes --ray-temp-dir /tmp/ray-sgk` | nothing | 0 |

#### The fingerprints (prompt §5.2, §5.3)

| | digest | problems | per-class |
|---|---|---|---|
| R8 (reference, `handover-12-r8-reference-20261025T210551`) | `1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7` | none | 21 classes |
| **R13** | **`1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`** | none | all 21 digests equal R8's |
| **R14** | **`1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`** | none | all 21 equal R8's; the whole `classes` object equals R13's |

The fingerprints are the ones the launcher took at the end of each build, read from `status.json`
(fingerprint format 6, encoding format 1;
[`out/r13_status.json`](06/rehearsal/out/r13_status.json),
[`out/r14_status.json`](06/rehearsal/out/r14_status.json)). There is no sidecar, because `--build`
writes none. As §5.3 says, the added column does not enter the fingerprint.

#### The value comparison (prompt §5.4)

The comparison was run from the code worktree, so that `-m` imports that tree's tool:

```
cd <code worktree> && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<code worktree> <main>/venv/bin/python -B -m tools.store_value_diff <main>/var/datastores/levin-phase-floor-06-r13.sqlite <main>/var/datastores/levin-phase-floor-06-r14.sqlite --json
```

It exited **1**, as the addendum expects, in 29 s, and wrote 1.09 GB of JSON
(`out/store_value_diff.json`, SHA-256 `7e42eadc…`).
- The summary is [`out/store_value_diff_summary.txt`](06/rehearsal/out/store_value_diff_summary.txt),
  from [`scripts/summarise_diff.py`](06/rehearsal/scripts/summarise_diff.py).
- The exit status is in [`out/store_value_diff.meta.txt`](06/rehearsal/out/store_value_diff.meta.txt).
- R13 was read without `theta_residual`. The tool reports that column under `columns_only_in_b` in
  `GkWKBValue`, `TkWKBValue` and `GkSourceValue`, and in no other table.

**Structure.** 21 classes were compared, and `not_compared` is empty. In every class:
- 0 rows are in one store only;
- 0 rows cannot be matched by identity;
- 0 columns are unresolvable.

The value tables:

| value table | class | rows identical | differ | only in one / unmatched | column in one store only |
|---|---|---|---|---|---|
| BackgroundModelValue | outside | 1159 | 0 | 0 / 0 | — |
| TkNumericValue | outside | 1478 | 0 | 0 / 0 | — |
| GkNumericValue | outside | 35874 | 0 | 0 / 0 | — |
| QuadSourceValue | outside | 2447 | 0 | 0 / 0 | — |
| TkWKBValue | **inside** | 47 | 2162 | 0 / 0 | `theta_residual` (R14) |
| GkWKBValue | **inside** | 1391 | 146251 | 0 / 0 | `theta_residual` (R14) |
| GkSourceValue | **inside** | 23402 | 146251 | 0 / 0 | `theta_residual` (R14) |

There are 360,462 value rows in all. **R13 and R14 are not value-identical in `GkWKBIntegration`'s
values**, so the dispatch's stop does not fire: each tree ran its own code.

##### Outside the five classes

- **Every value table is bit-identical:** `BackgroundModelValue`, `TkNumericValue`,
  `GkNumericValue` and `QuadSourceValue`, 40,958 rows.
- **10 classes are value-identical:** `version`, `store_tag`, `redshift`, `wavenumber`,
  `tolerance`, `LambdaCDM`, `QCD_Cosmology`, `IntegrationSolver`, `GkSourcePolicy` and
  `QuadSourcePolicy`. `OneLoopIntegral` has no rows.
- **Five classes differ in row columns only.** 05's
  [`scripts/classify_non_qsi.py`](06/rehearsal/scripts/classify_non_qsi.py), copied unchanged,
  sorts each of their differences into one of the volatile kinds
  ([`out/classify_non_qsi.txt`](06/rehearsal/out/classify_non_qsi.txt)). **0 are unclassified:**

  | class | rows | columns (kind) |
  |---|---|---|
  | wavenumber_exit_time | 3 | `compute_time` (timing) |
  | BackgroundModel | 1 | `compute_time`, `{min,mean,max}_RHS_time` (timing) |
  | TkNumericIntegration | 3 | `compute_time`, `*_RHS_time` (timing); `label` |
  | GkNumericIntegration | 1368 | `compute_time`, `*_RHS_time` (timing; `min_RHS_time` in 1047); `label` |
  | QuadSource | 6 | `compute_time` (timing); `label` |

  Nothing outside the five classes differs in any other way, so prompt §8's stop does not fire.
- **The script exits 1, reporting 185 problems.** All 185 are inside the five classes, because it
  exempts only `QuadSourceIntegral` (log, deviation 6):
  - 3 are the value tables of `TkWKBIntegration`, `GkWKBIntegration` and `GkSource`;
  - 182 are `GkSourcePolicyData` rows whose `metadata` differs.
- **Its row-column kinds inside the five classes** are the same volatile kinds as before:
  - `TkWKBIntegration`: 3 `label` and 3 `stage_1_compute_time`;
  - `GkWKBIntegration`: 3477 `label`, 3474 `stage_1_compute_time`, and 25 rows with the
    residual-memo counters `rho_evals`, `rho_reused` and `stage_1_RHS_evaluations`;
  - `GkSource`: 291 `label` and 291 `parents_digest`.

##### Inside the five classes, tabulated per class

The new script is [`scripts/tabulate_phase_classes.py`](06/rehearsal/scripts/tabulate_phase_classes.py)
(`81effdbb…`).
- **How it reads.** It pairs rows with the code worktree's own `tools.store_value_diff.read_store`,
  which is the tool's identity matching, and so has every column of both sides.
- **The cross-check.** Its differing-row counts per column equal the tool's JSON for all three
  value tables.
- **Outputs:** [`out/phase_classes_tabulation.txt`](06/rehearsal/out/phase_classes_tabulation.txt),
  with one row per value row in `out/phase_classes_rows.csv`.
- **The outliers** come from [`scripts/examine_outliers.py`](06/rehearsal/scripts/examine_outliers.py),
  in [`out/examine_outliers.txt`](06/rehearsal/out/examine_outliers.txt).
- **Notation:** $\varepsilon = 2^{-52}$, and $|\theta| = |{\rm div}\cdot2\pi + {\rm mod}|$ from
  R14's stored cycle count and remainder.

**`theta_residual`, present in R14 only:**
- `GkWKBValue`: non-null in all 147,642 rows; max $|r|$ 1.571.
- `TkWKBValue`: non-null in all 2,209 rows; max $|r|$ 1.764.
- `GkSourceValue`: non-null in all 147,642 rows with a WKB phase; max $|r|$ 1.571.
- In no table is $|r|$ greater than $\pi + 2\times10^{-3}$.
- In every table, R14's `theta_mod_2pi` lies in $(-2\pi, 0]$.

**`theta_mod_2pi`: $|\Delta|$ against $\varepsilon|\theta|$**, over the rows whose cycle count did
not change, which is every row:

| table | rows | bit-identical | $\lvert\theta\rvert$ median / max | $\lvert\Delta\rvert$ max (rad) | $\lvert\Delta\rvert/\varepsilon\lvert\theta\rvert$ median / 90 % / 99 % / max | > 1 | > 4 |
|---|---|---|---|---|---|---|---|
| GkWKBValue | 147642 | 1391 | 7.65e5 / 7.67e8 | 2.28e-7 | 0.324 / 0.790 / 1.26 / 272 | 5442 | 52 |
| TkWKBValue | 2209 | 47 | 7.01e4 / 2.11e8 | 5.29e-8 | 0.395 / 0.877 / 1.43 / 8.41 | 120 | 2 |
| GkSourceValue | 147642 | 1391 | 7.65e5 / 7.67e8 | 2.28e-7 | 0.309 / 0.766 / 1.19 / 7.18 | 4553 | 2 |

- **All 54 producer rows above 4** (52 $G$, 2 $T$) have $|\theta| < 1$ rad, and
  $|\Delta| \le 8.9\times10^{-16}$, which is one ulp of $2\pi$.
- **Where they lie.** These are samples close to the producer's own anchor. There $\varepsilon
  |\theta|$ is smaller than the granularity of the remainder itself, and smaller than the error of
  the old cancelling sum $k\,L.\delta$, whose terms are of size $k\tau$.
- **Against `GkSource`'s rectified cycle count.** The same remainders sit at $|\theta|$ of 0.09–26
  rad there. Against that, every ratio is at most 7.2.
- This is recorded, not judged (log, observations).

**`theta_div_2pi` changes: none.**
- There are 0 in `GkWKBValue`, 0 in `TkWKBValue` and 0 in `GkSourceValue`, and 0 changes of
  `GkSourceValue.raw_theta_div_2pi`.
- So no change needs to be tested against the $4\varepsilon|\theta|$ bound of §5.4 (§9 point 3),
  and none is listed on its own.

**`G_WKB` and `T_WKB`.** Here $A = \sqrt{H_{\rm ratio}/\omega}\,{\rm hypot}(s, c)$, times
$e^{\rm friction}$ for $T$, is the Liouville–Green amplitude.

| column | rows differ | $\lvert\Delta\rvert/\lvert a\rvert$ median / 90 % / 99 % / max | $\lvert\Delta\rvert/(A\,\lvert\Delta\theta_{\rm mod}\rvert)$ median / 90 % / max |
|---|---|---|---|
| GkWKBValue.G_WKB | 145772 | 3.7e-11 / 1.1e-8 / 2.0e-7 / 3.6e-4 | 0.70 / 0.99 / 2.73 |
| TkWKBValue.T_WKB | 2154 | 5.0e-12 / 3.2e-9 / 8.0e-8 / 7.7e-6 | 0.72 / 0.99 / 1.08 |
| GkSourceValue.G_WKB | 145772 | as GkWKBValue | as GkWKBValue |
| GkSourceValue.new_G_WKB | 145772 | as GkWKBValue | as GkWKBValue |

- The largest relative changes are where $G$ is near a zero of its oscillation.
- **Exceeding $A|\Delta\theta_{\rm mod}|$.** 615 `GkWKBValue` rows and 14 `TkWKBValue` rows exceed
  it. Every one is within $A|\Delta\theta| + 4\varepsilon A$: that excess is the rounding of $G$
  itself, and most of these rows have $|\Delta\theta| \le 10^{-14}$. So every change to `G_WKB`
  and `T_WKB` is accounted for by the change of the remainder.
- No other value column of the three tables differs.

**`GkSourcePolicyData`'s changed fields:**
- `Levin_z`, `crossover_z`, `type` and `quality` are unchanged in all 291 rows.
- Only `metadata` differs, in 182 rows, and only in its key `Levin_z_dtheta_dlogz`:
  - $|\Delta|$ has median 3.0e-10 and max 4.0e-6;
  - $|\Delta|/|a|$ has median 2.0e-10 and max 2.6e-6;
  - no value goes to or from null.

##### `QuadSourceIntegral`, tabulated per row

05's [`scripts/tabulate_qsi.py`](06/rehearsal/scripts/tabulate_qsi.py), copied unchanged, reads both
stores (`mode=ro`) and the tool's JSON. Its docstring still names R9 and R10; **here A = R13
(parent `9f66622`) and B = R14 (code `dc9d28c`)**.
- Its output is [`out/qsi_tabulation.txt`](06/rehearsal/out/qsi_tabulation.txt), with one row per
  integral in `out/qsi_rows.csv`.
- Further counts are in [`out/qsi_extra_counts.txt`](06/rehearsal/out/qsi_extra_counts.txt).

**The pairing.** Rows were paired by physical (k, q, r, z_response): 864 = 864, with one atol and
one rtol, (−32, −7). It has the same key set as the tool's, with 0 mismatches in `total`'s
`float.hex` against the tool.

| | rows |
|---|---|
| `total` differs | **554** of 864 (310 bit-identical) |
| `WKB_Levin` differs | 568. Every row whose `total` differs is among them |
| `numeric_quad` / `analytic_rad` differ | **0** / **0** |
| rows with no `WKB_Levin` part (`max_depth` None) | 291, none of which differs in `total` |

Over the 554 rows whose `total` differs:

| statistic | median | 90 % | max |
|---|---|---|---|
| $\lvert\Delta{\rm total}\rvert/\lvert{\rm total}_A\rvert$ | 2.79e-11 | 1.37e-08 | 1.57e-03 |
| $\lvert\Delta{\rm total}\rvert/$`total_abserr`$_A$ | 1.90e-04 | 9.82e-02 | 1.82e+04 |
| $\lvert\Delta{\rm total}\rvert/$`total_abserr`$_B$ | 1.90e-04 | 9.58e-02 | 1.28e+04 |

- **Above `total_abserr`.** 4 rows exceed $\lvert\Delta{\rm total}\rvert/$`total_abserr`$_A$ > 1,
  and 2 exceed it against `total_abserr`$_B$. 55 rows exceed 0.1 against $A$, and 54 against $B$.
- **The two largest are at $z_{\rm resp} = 250$, the end of the range:**

  | $(k, q, r)$ | rel. change | $/$`total_abserr`$_A$ | depth | regions |
  |---|---|---|---|---|
  | $(3.162\times10^5, 3.162\times10^5, 3.162\times10^5)$ | 1.6e-3 | 1.8e4 | 12 → 6 | 31 → 14 |
  | $(10^5, 3.162\times10^5, 3.162\times10^5)$ | 2.8e-5 | 484 | 14 → 6 | 30 → 15 |

  Both rows have `total_converged` 0 in both stores. The other two rows above 1 are at
  $k = q = r = 10^6$: $z_{\rm resp}$ 755.7 at 1.25, and 996.4 at 1.02. Both are below 1 against
  `total_abserr`$_B$.
- **`WKB_Levin_max_depth`:** 3 rows change (12 → 6, 14 → 6 and 4 → 3).
- **`WKB_Levin_num_regions`:** 59 rows change, and the total falls from 13,652 to 13,495.
- **`total_converged`:** no row changes (0→0: 355, 1→1: 509).
- **`total_phase_limited`:** 13 rows change (4 0→1, 9 1→0).
- **By depth under A,** the median $\lvert\Delta\rvert/$`total_abserr`$_A$ is:
  - 1e-5 to 2.4e-4 at depths 5–8;
  - 0.04 to 0.13 at depths 10–12.
- **`total_abserr` = inf in both stores:** 26 rows. 9 of their `total`s differ. This is the open
  issue `[04-roundoff-floor-can-be-infinite]`.
- **Metadata.** 60 distinct non-wall-clock keys differ, and every row has at least one. They form
  two families:
  - `partition.handover.T{q,r}.handover_continuity[i].d{T,Tprime}_rel`, from $T$'s changed
    remainder, as in 05a;
  - the `WKB_Levin` `value`/`abserr` tree.

These are recorded, not judged. Prompt §6 scores the effect on A3 v2's rows.

#### The readers (prompt §5.5)

**Why they did not run from `run_readers.sh` itself.** The script changes directory to its own
tree and calls `./venv/bin/python`. The code worktree has no venv, and the main checkout's copy
would run the main checkout's code (`28ebaf0`), not the code commit's.
- So they ran through [`scripts/run_readers_worktree.sh`](06/rehearsal/scripts/run_readers_worktree.sh),
  a copy changed in three lines only ([`out/run_readers_worktree.diff`](06/rehearsal/out/run_readers_worktree.diff)).
- Each reader's cwd was the code worktree, run with the main venv's python, `PYTHONPATH=.` and
  `PYTHONDONTWRITEBYTECODE=1`.
- The lock was held, from 22:12:15 to 22:14:35 UTC
  ([`out/readers.txt`](06/rehearsal/out/readers.txt)). Overall exit **0**.

| reader | exit | wall | lookups | files written (05a's R12) | store files after |
|---|---|---|---|---|---|
| `extract_Gk_data.py` | 0 | 25 s | 116 | 396 (387) | identical |
| `extract_GkWKB_data.py` | 0 | 47 s | 348 | 2436 (2436) | identical |
| `extract_GkSource_data.py` | 0 | 19 s | 10 | 176 (162) | identical |
| `extract_TkWKB_data.py` | 0 | 14 s | 3 | 27 (27) | identical |
| `extract_tensor_source_data.py` | 0 | 14 s | 6 | 27 (27) | identical |
| `extract_QuadSourceIntegral_data.py` | 0 | 16 s | 24 | 70 (73) | identical |

- The lookups equal 05's and 05a's.
- File counts differ only where a reader draws an unseeded subsample
  (`[10-the-readers-draw-their-work-lists-unseeded]`).
- After each reader, 0 Ray processes of the venv were left.
- No reader log has a Traceback. Each has one line `!! WARNING: number of shards read from
  database (=N) does not match specified number of shards (=N)`, the readers' own note on the shard
  count.

**R14's store, before and after the readers.** The `diff` is empty, and there is no `-journal`,
`-wal` or `-shm` file
([`state/r14_store_sha256_before_reads.txt`](06/rehearsal/state/r14_store_sha256_before_reads.txt),
[`state/r14_store_sha256_after_reads.txt`](06/rehearsal/state/r14_store_sha256_after_reads.txt)):

```
1c0f3cf63cc95208c53e558d152255f34fa6b17c9b82f9270a2b43f2f126f7da  levin-phase-floor-06-r14-shard0000.sqlite  25038848
866511b7ef81f27da9bcf5306bd9a6efa9c367475f3c7959a23a78d07c943fcd  levin-phase-floor-06-r14-shard0001.sqlite  25255936
dfaad9499d3d7f7364532cd5cb8091b1f32a51d1fed0a1a43f10213fdaff656b  levin-phase-floor-06-r14-shard0002.sqlite   1077248
410bf34b370512c5426428f1c6f3c6ea6008e3bd9b0d371f60e08bbce9d12a57  levin-phase-floor-06-r14-shard0003.sqlite  24485888
fff6cf7fac9106897efba04547710ec99ce051f4f2457108dc8cdb6fd9689acd  levin-phase-floor-06-r14.sqlite              36864
```

**Both stores, all ten files, are byte-identical from before the comparison to the end**
([`state/store_sha256_before_diff.txt`](06/rehearsal/state/store_sha256_before_diff.txt),
[`state/stores_sha256_final.txt`](06/rehearsal/state/stores_sha256_final.txt)). R13's files equal
the hashes taken just after its build
([`state/r13_store_sha256_after_build.txt`](06/rehearsal/state/r13_store_sha256_after_build.txt)).
R13's primary is `766839d657e7f943f2e3ef1f3058268544b42ffcfeb1d8f753a68d9c768989c9`.

#### Against prompt §7.2

- **R13 and R14 both end `done` with fingerprint `1b332ffa…`: yes.** Each has 21/21 class digests
  equal to R8's.
- **Outside the classes of §0.3, every value table is identical and every other difference is of
  the volatile kinds: yes.**
  - The 4 value tables there are bit-identical: 40,958 rows.
  - 0 differences there are unclassified.
  - 0 rows are in one store only, and no column is in one store only.
- **Inside them, the differences are tabulated: yes.**
  - `theta_residual` is in R14 only, and non-null wherever a remainder is stored.
  - `theta_mod_2pi` moved in 146,251 $G$ and 2,162 $T$ rows. The 99th percentile of the move is
    1.2–1.4 $\varepsilon|\theta|$.
  - `theta_div_2pi`: no change.
  - `G_WKB` and `T_WKB` moved by the remainder's change only.
  - `GkSourcePolicyData`: only `Levin_z_dtheta_dlogz`, by at most 2.6e-6 relative.
  - `QuadSourceIntegral`: 554/864 `total`s moved, two by $10^2$–$10^4$ × `total_abserr`$_A$, with
    their depth halved.
- **The repairs agree in R14:** 0 `!! WARNING (GkSourcePolicyData` lines, and
  `_check_phase_sign` did not raise.
- **The readers exit 0: yes,** and the store is byte-identical.
- **The lock is released: yes.**

### 6.2 The re-measurement on A3 v2, with the producers re-run in-process (prompt 06 §6)

Run `levin-phase-floor-06-wider-20261026T223634` on the Mac Studio (mps026298), Ray-free, no lock,
22:36:34Z–23:23:16Z: `done`, 109/109, exit 0, no unit over budget, no error. Two trees, both
worktrees: **t5** = `9f66622` (05a's t; its consumers and A3 v2's stored producer samples) and
**s** = `f5cee4c` (code `dc9d28c`; its producers re-run on every `GkWKBIntegration` and
`TkWKBIntegration` each row uses, the `GkSource` re-assembled and the `GkSourcePolicyData`
recomputed from them, and its consumers). Records: [`06/wider/`](06/wider/).

**Route (B), the user's decision.** `s` cannot open A3 v2 (its factories declare `theta_residual`,
which A3 v2 lacks: [`06/wider/out/cmd/06_dev_smoke_s.txt`](06/wider/out/cmd/06_dev_smoke_s.txt)). It
read, read-only, an unregistered copy of A3 v2 with the three nullable columns added, all NULL:
every one of 3,411,578 rows identical by bit pattern, schema differing only by those columns
([`06/wider/out/cmd/12_certify_copy_rerun.txt`](06/wider/out/cmd/12_certify_copy_rerun.txt)),
fingerprint `0e32f24a…`, problems none
([`06/wider/out/cmd/15_fingerprint_copy_at_s_rerun.txt`](06/wider/out/cmd/15_fingerprint_copy_at_s_rerun.txt)).
t5 read A3 v2 itself.

**Gate U0** ([`06/wider/out/U0_a.txt`](06/wider/out/U0_a.txt), [`06/wider/out/U0.txt`](06/wider/out/U0.txt)): holds.

| Clause | Result | |
|---|---|---|
| (a) | `git diff --stat 1fc349c 9f66622 -- . ':!docs' ':!prompts'`: `CLAUDE.md`, `primitive_phase.py`, `test_g_phase_reanchor.py`; both ASTs without docstrings equal `1fc349c`'s | holds |
| (b) | t5@1e-7 on `low-G+r-1`, `ctrl-low-1` against 05a's `t-1e-7-*`: total, abserr, every call, the whole result summary and region arrays bit-identical | holds |
| (c) | producers re-run at the parent on A3 v2 (3,156 G objects, 241,146 values; 4 T objects, 5,172 values): `theta_div_2pi`, `theta_mod_2pi`, `G_WKB`, `T_WKB` and every coefficient bit-identical; beyond the clause the re-assembled GkSource, the recomputed GkSourcePolicyData and each unit's result and regions reproduce the stored-input unit bit for bit | holds |
| (d) | two in-process `s` runs per row: result, calls, regions, the re-run's record, the policy, the probe and every `deltaTheta` bit-identical | holds |

**Predictions** ([`06/wider/state/predictions.md`](06/wider/state/predictions.md); §6 as amended,
quoted unchanged, written after U0 and before the launch; the pure-WKB tag read two ways in a
section added before the launch, the user ruling for (I) with no S1 number in existence):

| | Number | Verdict |
|---|---|---|
| **S1**, reading (I) of record (`z_init == z_source`) | 6,700 pure-WKB G windows on R1–R7, all matched, true in 6,700. `sigma_t5` is exactly 0 in all 6,700 (production's `phi_G` quantised to zero); `sigma_s` ≤ 8.8e-14 F (median 5.7e-16 F); largest `sigma_s`/bound 8.8e-8 | **holds** |
| (S1, reading (L), unscored) | no window has a null `z_init` (A3 v2 stores none) | (undecided) |
| **S2** | 12,862 T windows, all matched; true in 10,747, **false in 2,115**, all at z ≥ 1.75e7 with `\|theta_T\|` 0.05–1.5e3 rad, where `sigma_s/sigma_t5` = 0.952–1.04 and `sigma` = 5–1.5e7 `eps\|theta\|`: `phi_T`'s own structure, not storage noise. Elsewhere `sigma_s/F` median 7e-10 | **fails** |
| **S3** | 39 of 39; largest depth under s@1e-7 is 11 (11 on the rows capped under B1) | **holds** |
| **S4** | 34 of 39; false on `low-G-3` 10.8, `ctrl-low-1` 3.90, `ctrl-low-2` 3.57, `mid-G-2` 1.62, `R2` 1.49 (× `total_abserr_t5`); median ratio 0.29, median relative change 1.3e-6; bit-identical on the two NULL controls | **fails** |
| **S5** | 28 of 31, none excluded; false on `mid-G-3` 1.57, `mid-G-r-3` 1.32, `mid-G-1` 1.31; true on all 11 capped under B1 (largest 0.823). 05a's T4 under t5: 29 of 31 | **fails** |

**Numerically seeded G windows (not scored):** 3,594; `sigma_s` 2.1e-4 F at the median (max 1.2e-3
F) against `sigma_t5` 0.27 F (max 0.78 F); the re-run `deltaTheta`'s window RMS is 2.8e-5 F at the
median, about 1/8 of `sigma_s`.

**Descriptive:**
- No unit over budget; largest s wall/budget 0.715 (`s-1e-8-R2`). No `!! WARNING
  (GkSourcePolicyData` line in any unit.
- Regions 901 (t5) → 742 (s@1e-7), 1,053 at 1e-8; R1–R7 250 → 200; the 11 capped 426 → 336. 48 of
  219 group calls change regions, depth or convergence. Unconverged: 21 → 20 at 1e-7, 19 at 1e-8.
- `theta_deriv` (log) at the window centres: T relative change ≤ 4.6e-14; G median 3.7e-14, up to
  4.9 in seeded windows.
- `Levin_z` changes on one row (`low-G+r-1`); type, quality and crossover on none.
- `convergence_kinds.py` under s ([`06/wider/out/convergence_kinds_s.txt`](06/wider/out/convergence_kinds_s.txt)):
  1e-7 resolution 14, bound only 32, phase-limited 23; 1e-8 20, 25, 32 (05a's t: 18, 32, 17 and 21, 24, 27).
- The re-run values against A3 v2: 17 G cycle changes, each one cycle at a remainder within
  `4 eps|theta|` of a boundary; none for T.

**The stores.** A3 v2's six files: SHA-256, size and mtime identical before, before the launch,
after the run and after the fingerprint; no journal, `-wal` or `-shm`; fingerprint `0e32f24a…`,
problems none, matching the one taken at `b90752d`
([`06/wider/out/cmd/36_fingerprint_A3v2.txt`](06/wider/out/cmd/36_fingerprint_A3v2.txt)). The copy's
five files are identical from certification to the end, and its fingerprint is again `0e32f24a…`.

### 6.3 P1: a stationary point inside one Levin region

**Investigated 2026-10-27** by a laptop subagent, on the Mac Studio, Ray-free and read-only on the
R13/R14 stores (their SHA-256 unchanged). Report: [`06/p1/report.md`](06/p1/report.md).

- **The rows.** $(k, q, r) = (3.162\times10^5)^3$ and $(10^5, 3.162\times10^5, 3.162\times10^5)$
  /Mpc at $z_{\rm response} = 250$. Each tree rebuilt both from its own store and reproduced every
  stored value bit for bit (54 items per row).
- **Where they differ.** Only the group G+q+r on $z \in [250, 5.42\times10^9]$; every other group
  agrees to about $10^{-8}$. R13 took it in 18 and 16 regions, converged; R14 accepted it as a
  single region of 3 evaluations.
- **Why.** The group's phase has one interior stationary point: $z_* = 10211.3$, where
  $c_s = 1/2$, and $z_* = 275.0$, where $2qc_s = k$. A single Levin region misses that point's
  contribution, and so do its two halves, so the step-(4) residual cannot see it. R14's estimate
  misses by exactly the leading stationary-phase term, to $10^{-5}$ and $5\times10^{-5}$. R13's
  noisier phase lifted the root's residual over rtol, by factors 2.05 and 1.008, through the
  unrelated high-$z$ half; the bisection then found the point.
- **The reference.** Forced subdivision (up to $2^{12}$ pieces) and a Gauss–Legendre window around
  $z_*$ with Levin outside agree, good to about $10^{-12}$ relative, in both trees.
  - **R13's totals are right:** within 0.0095 and 0.0089 of their declared error.
  - **R14's are wrong:** $1.28\times10^4$ and 555 times their declared error away (the group by
    $6.8\times10^{-3}$ and $1.2\times10^{-3}$).
  - Under R14 row 1 stays wrong at rtol $10^{-9}$ and $10^{-11}$: the root is then accepted as
    round-off-limited.
- **06's integrand is the more accurate.** The amplitudes are bit-identical in both trees, and the
  phases differ by 1–2 ulp of $k\tau$, R13 being the noisy side. Integrated correctly, the trees
  agree to $7\times10^{-9}$ and $4\times10^{-11}$ relative.

**What it means.** `AdaptiveLevin`'s error control is not valid for a Levin region that contains an
interior stationary point. The C2 fix gates only regions whose total phase variation is below
$6\pi$, and its regression case puts the stationary point at the first bisection point. In this
pipeline almost every resonant triangle has such a point; it is the Kohri–Terada resonance.
Opened as `[06-levin-accepts-a-region-across-a-stationary-point]`, for G2's layer 3.

## 6a. The depth census

*Prompt 06a, on the Mac Studio, 2026-10-27, Ray-free, no lock. The records are under
[`06a/`](06a/). The pickles, the run directory and every file over 2 MB stay on the Mac Studio.*

**What was measured.** Every `QuadSourceIntegral` row of A3 v2, 9,280 of them, was re-run
in-process at the current code, at `rtol = 1e-7` and at `1e-8` (`atol` 1e-32), and each Levin
call's depth was recorded.
- **The tree:** $h$, the worktree at the dispatch SHA `e05c34f`. Its code outside `docs/` and
  `prompts/` is 06's $s$ tree's (`f5cee4c`), byte for byte.
- **The store:** 06's certified scratch copy of A3 v2, opened read-only.
- **The method:** 06's harness, with each producer re-run once per worker instead of once per row
  ([`06a/scripts/`](06a/scripts/); diff against 06's in
  [`06a/out/scripts_diff_against_06_final.txt`](06a/out/scripts_diff_against_06_final.txt)).
- **The run:** `levin-phase-floor-06a-census-20261027T023143`, 02:31:43Z–03:17:10Z (45.5 min). It
  ended `done`, 18,560 of 18,560 units, exit 0. No unit went over budget (300 s) or errored, and
  `stderr.log` is empty. The run directory is 220 MB.

### 6a.1 Gate C0 (before the launch): holds

| | | Evidence |
|---|---|---|
| (a) | The code is 06's: `git diff --stat f5cee4c e05c34f -- . ':!docs' ':!prompts'` shows `CLAUDE.md` alone | [`out/cmd/07`](06a/out/cmd/07_gate_diff_stat.txt) |
| (b) | The copy's five files equal `copy_files_certified.txt`; `fingerprint_copy.py` at $h$ gives `0e32f24a…` with no problems | [`02`](06a/out/cmd/02_copy_vs_certified.txt), [`15`](06a/out/cmd/15_C0b_fingerprint_copy_at_h.txt) |
| (c) | Census units bit-identical to 06's `s` units: `low-G+r-1` at 1e-7 and at 1e-8, `ctrl-low-1` at 1e-7 (total, total_abserr, every call's value and abserr, the region arrays) | [`18`](06a/out/cmd/18_C0_check_rerun.txt) |
| (d) | `low-G+r-1` run first in a fresh worker, and run last after the seven other rows of its block, is identical in every computed value; so are the seven | [`18`](06a/out/cmd/18_C0_check_rerun.txt) |
| (e) | No session directory appeared under `/tmp/ray-sgk` (59 entries before and after, here and for the run); no worker initialised Ray | [`18`](06a/out/cmd/18_C0_check_rerun.txt), [`44`](06a/out/cmd/44_final_state.txt) |

**The pilot** ([`19`](06a/out/cmd/19_pilot_run.txt), [`20`](06a/out/cmd/20_pilot_projection.txt)):
three blocks of k = 9.70e6/Mpc, at both rtols, in one worker. It projected 0.84 h of wall time and
266 MB. The run took 0.76 h and 220 MB.

**The predictions** were written to [`state/predictions.md`](06a/state/predictions.md):
sha256 `3ad9b43d…`, mtime 02:28:40Z, byte-equal to the prompt's §4, before the launch at 02:31:43Z.

### 6a.2 Predictions and verdicts

| | Rule (prompt §4) | Number | Verdict |
|---|---|---|---|
| **C1** | at `1e-7`, no row has a region at depth ≥ 18 | 0 of 9,280 rows; largest row depth 12; no unit over budget, none errored | **holds** |
| **C2** | the same at `1e-8` | 0 of 9,280; largest row depth 13; none over budget, none errored | **holds** |
| **C3** | at each rtol, no row's depth exceeds 11 | 19 rows at 1e-7 (all at depth 12); 29 at 1e-8 (28 at 12, one at 13) | **fails** |
| **C4** | 05's 39 rows at `1e-7`, and its 31 depth-20 rows at `1e-8`, bit-identical to 06's `s` units | 70 of 70 | **holds** |

C3's failure is characterised in [`06a/issues.md`](06a/issues.md) X1:
- every one of the 48 deeper rows holds an interior stationary point;
- their regions at depth ≥ 11 lie within 1–3.5 grid spacings of it;
- every region at depth ≥ 12 is in a `Gqr` call.

### 6a.3 Descriptive (§5), from [`out/census_summary.txt`](06a/out/census_summary.txt)

1. **Row depth.** 2,489 rows have no Levin call.

   | depth | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
   | 1e-7 | 291 | 530 | 1,786 | 654 | 99 | 96 | 511 | 2,010 | 732 | 29 | 3 | 31 | 19 | 0 |
   | 1e-8 | 284 | 516 | 1,790 | 567 | 69 | 91 | 396 | 529 | 1,565 | 923 | 8 | 24 | 28 | 1 |

   - The 2,265 rows stored at depth 20 fall to depths 1–12 at 1e-7; 1,248 of them are at depth 7.
   - The largest depth by band is low 12, mid 12, seam 9 at 1e-7; low 12, mid 13, seam 10 at 1e-8.
2. **Depth ≥ 12 by branch** (Levin / Clenshaw–Curtis): 13 / 25 at 1e-7; 17 / 42, plus 0 / 2 at
   depth 13, at 1e-8. All are in `Gqr` calls.
3. **The deepest rows:** listed in the summary with every call. They are mostly equilateral
   q = r = k at k = 1e5 and 3.14e5/Mpc, mid band, class `Gqr`.
4. **Regions.** 108,879 at 1e-7 and 157,229 at 1e-8, against 145,313,734 stored.
5. **Convergence.**
   - `total_converged` is False on 2,578 rows at 1e-7 and 2,638 at 1e-8 (2,262 in the store).
   - Kinds of unconverged call: bound only 4,014 / 3,745; resolution 1,737 / 2,182; phase-limited
     1,213 / 1,720; capped 0 / 0.
   - 634 rows have `total_abserr = +inf` at both rtols (558 in the store).
6. **Totals against A3 v2 at 1e-7.**
   - The change exceeds the stored error on 6,187 of 8,722 rows: 5,677 beyond 10× and 4,818 beyond
     100×; median 286×.
   - `Levin_z` differs on 22 of 1,160 `GkSourcePolicyData`; type and quality on none.
7. **Stationary points (1e-7).**
   - 720 rows, in 720 calls (all `Gqr`/`G+q+r`), hold an interior stationary point. In every one a
     region was accepted across it: 623 of them at depth 0 (the whole call accepted as one region),
     677 Levin, 238 phase-limited.
   - The grid spacing h runs from 1.7e-5 to 7.1e-3 (median 2.5e-3). A pair closer than h is not
     seen.
8. **Cost.** Levin wall sums 0.67 h at 1e-7 and 0.77 h at 1e-8; the median unit takes 0.25 s and
   0.27 s. Each k's producer re-run takes 53–58 s. A3 v2 stored 286 h of compute time.
9. **Disagreement warnings:** 0 (unit counters, the 2,320 assemblies, and a grep of the logs).

### 6a.4 The stores

A3 v2's six files and the copy's five keep the same SHA-256, size and mtime at every check: before
the gate, before the launch, after the run and after the fingerprints
([`38`](06a/out/cmd/38_closing_compare.txt)). No journal, `-wal` or `-shm` file appeared.
- `store fingerprint` on A3 v2 gives `0e32f24a…`, problems none
  ([`34`](06a/out/cmd/34_fingerprint_A3v2.txt)).
- `fingerprint_copy.py` on the copy gives `0e32f24a…`, problems none
  ([`35`](06a/out/cmd/35_fingerprint_copy_after.txt)).

The worktree and the main checkout are clean at the end ([`44`](06a/out/cmd/44_final_state.txt)).

### 6a.5 The review, and the user's ruling

The Mac Studio orchestrator's review ([`06a/review.md`](06a/review.md)) passed nine of its ten
checks and stopped on check 9 alone. `out/cmd/17_C0_check.txt` records a `c0.py` SHA-256,
`b33229d8…`, that no kept file has. It was the first `c0.py`, superseded under deviation 15. C0's
verdict rests on [`18`](06a/out/cmd/18_C0_check_rerun.txt), whose `c0.py` (`2c1b8067…`) is the file
in `scripts/`. **The user ruled on 2026-10-27 that the record is accepted as it stands**: no number
depends on the superseded check, and re-stamping it would falsify it.

The laptop re-checked two more of 05's rows against 06's units, `mid-G-3` at `1e-7` and `R4` at
`1e-8`, and one line of `census_rows.csv.gz`, `0-1971` at `1e-8`, against its checkpoint record.
All agree in `float.hex` ([`06a/laptop_rechecks/`](06a/laptop_rechecks/)).

## 6b. The round-off-limited exit

*Prompt 06b, 2026-10-28: the code on the laptop, the rehearsals and the census on the Mac Studio.
The records are under [`06b/`](06b/). The pickles, the census's run directory and every file over
2 MB stay on the Mac Studio ([`06b/KEPT_ON_MAC_STUDIO.md`](06b/KEPT_ON_MAC_STUDIO.md)).*

### 6b.1 The code

`_adaptive_levin` accepts a region as round-off-limited only if its halves' eq. (151) floors sum to
at least $\rho = \tfrac12$ of its own (`_LEVIN_ROUNDOFF_EXIT_MIN_FLOOR_RATIO`,
`_roundoff_exit_premise_holds`), on both branches, checked only where the exit would otherwise
fire. Code commit `4ddc3c2`, reviewed on the laptop against eight checks. The tests, the three
breakages and the 20 seeded LiouvilleGreen draws are in the log,
[`logs/06b-roundoff-exit-premise.md`](../../prompts/levin-phase-floor/logs/06b-roundoff-exit-premise.md),
with the draws' records in [`06b/calibration/`](06b/calibration/).

### 6b.2 Rehearsals R15 and R16, and the value comparison (prompt 06b §4)

**Prompt 06b §4, run 2026-10-28, 13:52–14:12 UTC, on the Mac Studio** (mps026298, Darwin 27.0.0).
- **The trees.** Both builds ran from git worktrees, so the main checkout did not move:
  - **R15** ran in `SecondaryGWKit-lpf06b-da5c24d`, detached at `da5c24d`, the parent of the code
    commit `4ddc3c2`;
  - **R16** ran in `SecondaryGWKit-lpf06b-92bc62f`, detached at Part B's dispatch SHA `92bc62f`.
    Its code is `4ddc3c2`'s: `4ddc3c2..92bc62f` is empty outside `docs/` and `prompts/`.
  - **On code paths,** `da5c24d..92bc62f` touches only `AdaptiveLevin/levin_quadrature.py` and
    `AdaptiveLevin/tests/test_levin_roundoff_exit.py`.
- **The main checkout** stayed at `28ebaf0` and clean. It holds the venv, the stores, the registry
  and these records.
- **The software.** Python 3.13.16 from the main checkout's venv: `ray` 2.59.0, `SQLAlchemy`
  2.0.55, `datastorekit` 0.5.0, `raypoolkit` 0.3.0 and `runregistrykit` 0.2.0.
- **The load** was about 9 on 10 cores, all of it macOS and desktop processes.

**Records** are in [`06b/rehearsal/`](06b/rehearsal/): `out/`, `scripts/`, `state/`, the agent's
`log.md`, this section as first written, and `issues.md`.
- **Commands.** Every command is in [`out/commands.log`](06b/rehearsal/out/commands.log).
- **Scripts, by SHA-256** (from [`out/final_check.txt`](06b/rehearsal/out/final_check.txt)):
  - `classify_non_qsi.py` is `26690e61…`. It is 05's, copied unchanged, and byte-identical to 05's
    and 06's copies;
  - `run_readers_worktree.sh` is `ec96cf09…`, 06's, copied unchanged;
  - `run_readers.sh` is `7c63a5ba…`;
  - the launcher is `5b984c75…` in both worktrees and in the main checkout;
  - `tools/store_value_diff.py` is `7997af85…` in both worktrees;
  - the new `tabulate_qsi_phase_limited.py` is `ecde056d…`. Its failed first attempt is kept as
    `state/tabulate_qsi_phase_limited.attempt1.py`, `03176ba4…`.
- **Not copied back:** the readers' `extract/` (180 MB).

#### The two builds

| | R15 (before) | R16 (after) |
|---|---|---|
| tree | worktree at `da5c24d` (parent of `4ddc3c2`) | worktree at `92bc62f` (code `4ddc3c2`) |
| how it ran | cwd and `PYTHONPATH` the worktree; the main checkout's venv python by absolute path; `-B -u` and `PYTHONDONTWRITEBYTECODE=1`; `nohup sh -c`, detached | the same, in its own worktree |
| run | `levin-phase-floor-06b-r15-parent-20261028T135349` | `levin-phase-floor-06b-r16-premise-20261028T135745` |
| `sh` / driver pid | 96490 / 96498 | 97356 / 97360 |
| wall | 13:53:48 launch → 13:56:59 last heartbeat; driver gone 13:57:07 | 13:57:43 → 14:01:04; driver gone 14:01:13 |
| manifest | `git_head` `da5c24de…`, `git_dirty` false, cwd the parent worktree, script SHA `5b984c75…` | `git_head` `92bc62f0…`, `git_dirty` false, cwd the code worktree, script SHA `5b984c75…` |
| cwd of the driver (`lsof`) | the parent worktree | the code worktree |
| end | `done`, exit 0; no Traceback; `stderr.log` empty; no `!! WARNING` in the launch log | the same |
| store | `var/datastores/levin-phase-floor-06b-r15.sqlite` + 4 shards | `var/datastores/levin-phase-floor-06b-r16.sqlite` + 4 shards |

**The scope** was R8's rehearsal scope, launched as R13 and R14 were:
- 3 k over 1e5–1e6/Mpc, zend 250;
- atol 1e-32, rtol 1e-7, 6 CPUs;
- `--job-name levin-phase-floor-06b`, `--register r15-parent` / `r16-premise`, and
  `--campaign levin-phase-floor --prompt 06b`.

**The worktrees were not written.** After each build, after the readers and at the end, each
worktree's `git status --short --ignored` was empty, and `find -newer` the pre-R15 marker listed
nothing in either.

#### The lock

[`state/lock.log`](06b/rehearsal/state/lock.log). Each lock command was a shell command of its
own, with its output appended by `>>`.

| # | command | output | exit |
|---|---|---|---|
| 1 | `ray-processes --ray-temp-dir /tmp/ray-sgk` (before) | nothing | 0 |
| 2 | `acquire --project SecondaryGWKit --purpose "levin-phase-floor prompt 06b section 4, rehearsals R15 … and R16 …" --ray-temp-dir /tmp/ray-sgk --ray-address in-process` | acquired | 0 |
| 3 | `set-pid … 96498` (R15) | recorded | 0 |
| 4 | `ray-processes` (after R15) | nothing | 0 |
| 5 | `set-pid … 97360` (R16) | recorded | 0 |
| 6 | `ray-processes` (after R16) | nothing | 0 |
| 7 | `ray-processes` (after the readers) | nothing | 0 |
| 8 | `release --project SecondaryGWKit --ray-temp-dir /tmp/ray-sgk` | released | 0 |
| 9 | `status --ray-temp-dir /tmp/ray-sgk` | free; no Ray processes | 0 |
| 10 | `ray-processes --ray-temp-dir /tmp/ray-sgk` | nothing | 0 |

#### The fingerprints (prompt §4.2)

| | digest | problems | per-class |
|---|---|---|---|
| R8 (reference, `handover-12-r8-reference-20261025T210551`) | `1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7` | none | 21 classes |
| **R15** | **`1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`** | none | `classes` equals R8's |
| **R16** | **`1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`** | none | `classes` equals R8's and R15's |

These are the fingerprints the launcher took at the end of each build, read from `status.json`:
[`out/r15_status.json`](06b/rehearsal/out/r15_status.json) and
[`out/r16_status.json`](06b/rehearsal/out/r16_status.json). R15's was taken at `da5c24d` and
R16's at `92bc62f`, both with `git_dirty` false. There is no sidecar, because `--build` writes
none.

#### The value comparison (prompt §4.3)

The comparison was run from the code worktree, so that `-m` imports that tree's tool:

```
cd <code worktree> && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<code worktree> <main>/venv/bin/python -B -m tools.store_value_diff <main>/var/datastores/levin-phase-floor-06b-r15.sqlite <main>/var/datastores/levin-phase-floor-06b-r16.sqlite --json
```

- **The run.** It exited **1**, in 18 s, and wrote 40.3 MB of JSON (`out/store_value_diff.json`,
  SHA-256 `51b9b94a…`; [`out/store_value_diff.meta.txt`](06b/rehearsal/out/store_value_diff.meta.txt)).
- **The structure.** `not_compared` is empty. Every class has 0 rows in one store only, 0 rows
  that cannot be matched and 0 unresolvable columns.
- **The stores did not change.** Both stores' ten files are byte-identical before and after it
  ([`state/store_sha256_before_diff.txt`](06b/rehearsal/state/store_sha256_before_diff.txt),
  [`state/store_sha256_after_diff.txt`](06b/rehearsal/state/store_sha256_after_diff.txt)).

##### Outside `QuadSourceIntegral`

The source is 05's [`scripts/classify_non_qsi.py`](06b/rehearsal/scripts/classify_non_qsi.py),
unchanged, with output in [`out/classify_non_qsi.txt`](06b/rehearsal/out/classify_non_qsi.txt). It
exits 0 and reports **0 unclassified differences or structural problems**.

- **Every value table is bit-identical:** 7 tables, 360,462 rows.

  | value table | rows identical | differ |
  |---|---|---|
  | BackgroundModelValue | 1,159 | 0 |
  | TkNumericValue | 1,478 | 0 |
  | TkWKBValue | 2,209 | 0 |
  | GkNumericValue | 35,874 | 0 |
  | GkWKBValue | 147,642 | 0 |
  | GkSourceValue | 169,653 | 0 |
  | QuadSourceValue | 2,447 | 0 |

- **11 classes are row-identical:** `version`, `store_tag`, `redshift`, `wavenumber`,
  `tolerance`, `LambdaCDM`, `QCD_Cosmology`, `IntegrationSolver`, `GkSourcePolicy`,
  `QuadSourcePolicy` and `GkSourcePolicyData`. `OneLoopIntegral` has no rows.
- **Eight classes differ in row columns of the volatile kinds only:**

  | class | rows | columns (kind) |
  |---|---|---|
  | wavenumber_exit_time | 3 | `compute_time` (timing) |
  | BackgroundModel | 1 | `compute_time`, `{min,mean,max}_RHS_time` (timing) |
  | TkNumericIntegration | 3 | `compute_time`, `*_RHS_time` (timing); `label` |
  | TkWKBIntegration | 3 | `stage_1_compute_time` (timing); `label` |
  | GkNumericIntegration | 1368 | `compute_time`, `*_RHS_time` (timing; `min_RHS_time` in 1022); `label` |
  | GkWKBIntegration | 3477 | `stage_1_compute_time` (timing, 3474); `label`; `metadata` (`rho_evals`/`rho_reused` only) and `stage_1_RHS_evaluations` in 23 rows (the residual-memo work counter) |
  | GkSource | 291 | `label`; `parents_digest` |
  | QuadSource | 6 | `compute_time` (timing); `label` |

##### Inside `QuadSourceIntegral`: where the phase-limited flags are stored

The flags were established from `ComputeTargets/QuadSourceIntegral.py` and
`ObjectFactories/QuadSourceIntegral.py` at `92bc62f`, and confirmed on the stores. All three live
in the shard table `QuadSourceIntegral`.

| flag | column | encoding | set by |
|---|---|---|---|
| **(a)** `total_phase_limited` | `total_phase_limited` | SQLAlchemy `Boolean`, nullable. Stored as SQLite `integer` 0/1: `typeof` is `integer` on all 864 rows of both stores | `evaluate_QuadSource_integral`: the OR of (b) over every Levin sub-interval |
| **(b)** each group record's flag | `metadata` (a JSON string, `json.dumps` / `json.loads`), key `WKB_Levin.subintervals[i].groups[j].phase_limited` | JSON `true`/`false` | `phase_group_Levin_integral`: one record per phase group, holding `label`, `value`, `abserr`, `converged`, `phase_limited`, `regions`, `simple_regions`, `evaluations` and `elapsed` |
| **(c)** each analytic block's flag | `metadata`, key `analytic.{0pt5,2pt5}.{J,Y}{1..4}_data.phase_limited` (three-Bessel integral all Levin) or `analytic.{0pt5,2pt5}.Levin.{J,Y}{1..4}_data.phase_limited` (split quad + Levin) | JSON `true`/`false` | `_three_bessel_Levin`: one record per block, holding `elapsed`, `regions`, `abserr`, `converged` and `phase_limited` |

- **The ORs of (b)** are `WKB_Levin.phase_limited` and `WKB_Levin.subintervals[i].phase_limited`.
  The tabulation asserts, on every row of both stores, that each is the OR of its groups and that
  (a) is the OR of all (b).
- **The ORs of (c)** are not stored.
- **No other** metadata leaf named `phase_limited` exists.
- **"Phase-limited in R15"** is (a) or any (b) or any (c), on R15's row.

##### Inside `QuadSourceIntegral`: per row

The new script is
[`scripts/tabulate_qsi_phase_limited.py`](06b/rehearsal/scripts/tabulate_qsi_phase_limited.py).
- **How it reads.** It opens every store file with sqlite `mode=ro`, and pairs rows by physical
  $(k, q, r, z_{\rm resp})$.
- **The cross-checks.** The pairing gives the tool's key set, and `total`'s `float.hex` agrees with
  the tool on all 864 rows. Both stores have one tolerance pair, (atol, rtol) = (1e-32, 1e-7), and
  their metadata key sets are equal on every row.
- **Outputs:** [`out/qsi_tabulation.txt`](06b/rehearsal/out/qsi_tabulation.txt), with one line per
  row in `out/qsi_rows.csv`.
- **Bit-identity** is by `float.hex` for floats, and by type and `==` otherwise.

**Field kinds:**
- **Not compared:**
  - timings: columns ending `compute_time`, `RHS_time` or `elapsed`, and metadata leaves `elapsed`
    and `compute_time`;
  - `label`;
  - store identities: `serial`, every `*_serial`, and `timestamp`.
- **Work counters,** compared and reported separately:
  - the columns `WKB_Levin_{num_regions, evaluations, simple_regions, SVD_errors, order_changes,
    chebyshev_min_order, max_depth}`, `numeric_quad_compute_steps` and
    `numeric_quad_RHS_evaluations`;
  - the metadata leaves `regions`, `simple_regions` and `evaluations`.
- **Values:** everything else, every metadata leaf included.

**The counts:**

| | R15 | R16 |
|---|---|---|
| rows phase-limited (any flag) | **82** of 864 | **0** |
| (a) `total_phase_limited` true | 26 | 0 |
| rows with any (b) | 26 | 0 |
| (b) flags set, of 3,105 group records | 48 | 0 |
| rows with any (c) | 70 | 0 |
| (c) flags set, of 10,072 analytic blocks | 143 | 0 |

Of the 82 rows, 12 are (a/b) only, 56 are (c) only and 14 are both.

**The rule: a row with no phase-limited flag in R15 is bit-identical.** It holds on all 782 such
rows:
- **The named set:** 0 rows differ in `total`, `total_abserr`, `analytic_rad`, any `analytic`
  metadata leaf or any field of any group record.
- **Every value field** of the row, columns and metadata: 0 rows differ.
- **Every work counter:** 0 rows differ.

**The other 82 rows are tabulated in full** in [`out/qsi_tabulation.txt`](06b/rehearsal/out/qsi_tabulation.txt).
- **`total`** moved in exactly the 26 rows with a (b) flag in R15, and in no other
  ([`out/qsi_set_check.txt`](06b/rehearsal/out/qsi_set_check.txt)).
- **`analytic_rad`** moved in exactly the 70 rows with a (c) flag.
- **The 56 (c)-only rows** keep `total` and `total_abserr` bit for bit.

The 26 rows whose total moved:

| (k, q, r) /Mpc | z_resp | flags R15 a/b/c | `total_abserr` R15 → R16 | R16/R15 | \|ΔT\|/err15 | \|ΔT\|/err16 | Levin regions | max depth | converged |
|---|---|---|---|---|---|---|---|---|---|
| (1e5, 1e5, 1e5) | 755.687 | 1/1/0 | 3.561e-25 → 3.507e-25 | 0.985 | 0.00182 | 0.00185 | 27 → 29 | 11 → 11 | 0 → 0 |
| (1e5, 3.16e5, 3.16e5) | 755.687 | 1/2/0 | 5.089e-26 → 4.608e-26 | 0.905 | 0.0642 | 0.0709 | 15 → 17 | 6 → 6 | 0 → 0 |
| (1e5, 3.16e5, 3.16e5) | 36286.8 | 1/1/0 | 2.174e-24 → 2.200e-24 | 1.012 | 0.00661 | 0.00653 | 23 → 28 | 7 → 7 | 0 → 0 |
| (1e5, 3.16e5, 3.16e5) | 83186 | 1/1/0 | 5.036e-24 → 5.044e-24 | 1.002 | 0.0048 | 0.0048 | 21 → 24 | 7 → 7 | 0 → 0 |
| (1e5, 1e6, 1e6) | 434.651 | 1/2/3 | 3.054e-27 → 2.579e-27 | 0.844 | 0.0492 | 0.0582 | 15 → 17 | 6 → 6 | 0 → 1 |
| (1e5, 1e6, 1e6) | 755.687 | 1/1/3 | 5.664e-27 → 5.336e-27 | 0.942 | 0.024 | 0.0255 | 14 → 15 | 6 → 6 | 0 → 0 |
| (1e5, 1e6, 1e6) | 1313.84 | 1/2/3 | 8.130e-27 → 7.024e-27 | 0.864 | 0.0435 | 0.0503 | 10 → 12 | 3 → 3 | 0 → 1 |
| (1e5, 1e6, 1e6) | 3011.93 | 1/2/2 | 1.517e-26 → 1.349e-26 | 0.889 | 0.0399 | 0.0448 | 15 → 17 | 6 → 6 | 0 → 1 |
| (1e5, 1e6, 1e6) | 9104.3 | 1/1/1 | 4.172e-26 → 4.057e-26 | 0.973 | 0.000935 | 0.000962 | 15 → 17 | 6 → 6 | 0 → 0 |
| (3.16e5, 3.16e5, 3.16e5) | 329.64 | 1/3/0 | 3.248e-27 → 1.653e-27 | 0.509 | 0.0439 | 0.0863 | 32 → 35 | 12 → 12 | 0 → 1 |
| (3.16e5, 3.16e5, 3.16e5) | 1732.38 | 1/1/0 | 1.504e-26 → 1.425e-26 | 0.947 | 0.00699 | 0.00738 | 33 → 34 | 12 → 12 | 0 → 0 |
| (3.16e5, 3.16e5, 3.16e5) | 2284.25 | 1/1/0 | 1.828e-26 → 1.735e-26 | 0.949 | 0.00127 | 0.00134 | 32 → 35 | 12 → 12 | 0 → 0 |
| (3.16e5, 3.16e5, 3.16e5) | 3011.93 | 1/1/0 | 2.345e-26 → 2.246e-26 | 0.958 | 0.00356 | 0.00372 | 30 → 32 | 12 → 12 | 0 → 0 |
| (3.16e5, 1e6, 1e6) | 250 | 1/2/2 | 8.930e-28 → 5.711e-28 | 0.640 | 0.36 | 0.563 | 12 → 14 | 6 → 6 | 0 → 0 |
| (3.16e5, 1e6, 1e6) | 573.115 | 1/1/1 | 1.454e-27 → 1.408e-27 | 0.968 | 0.0351 | 0.0362 | 14 → 15 | 7 → 7 | 0 → 0 |
| (3.16e5, 1e6, 1e6) | 755.687 | 1/3/3 | 2.362e-27 → 1.882e-27 | 0.797 | 0.124 | 0.155 | 14 → 17 | 7 → 7 | 0 → 0 |
| (3.16e5, 1e6, 1e6) | 1732.38 | 1/4/1 | 4.007e-27 → 2.921e-27 | 0.729 | 0.152 | 0.208 | 12 → 20 | 6 → 6 | 0 → 1 |
| (3.16e5, 1e6, 1e6) | 2284.25 | 1/4/0 | 4.882e-27 → 3.653e-27 | 0.748 | 0.107 | 0.143 | 12 → 18 | 6 → 6 | 0 → 1 |
| (3.16e5, 1e6, 1e6) | 3011.93 | 1/4/1 | 6.076e-27 → 4.916e-27 | 0.809 | 0.0896 | 0.111 | 12 → 16 | 6 → 6 | 0 → 1 |
| (3.16e5, 1e6, 1e6) | 15828.8 | 1/2/0 | 3.035e-26 → 2.953e-26 | 0.973 | 0.00275 | 0.00283 | 20 → 25 | 6 → 6 | 0 → 0 |
| (1e6, 3.16e5, 1e6) | 250 | 1/1/3 | 5.501e-28 → 3.678e-28 | 0.668 | 0.046 | 0.0688 | 35 → 36 | 7 → 7 | 0 → 0 |
| (1e6, 3.16e5, 1e6) | 329.64 | 1/1/1 | 6.076e-28 → 4.110e-28 | 0.677 | 0.0249 | 0.0367 | 39 → 40 | 7 → 7 | 0 → 0 |
| (1e6, 3.16e5, 1e6) | 573.115 | 1/1/2 | 1.153e-27 → 9.348e-28 | 0.811 | 0.0405 | 0.05 | 31 → 32 | 6 → 6 | 0 → 0 |
| (1e6, 1e6, 1e6) | 329.64 | 1/3/1 | 5.416e-28 → 1.310e-28 | 0.242 | 0.144 | 0.597 | 16 → 27 | 7 → 7 | 0 → 0 |
| (1e6, 1e6, 1e6) | 755.687 | 1/1/0 | 8.133e-28 → 5.230e-28 | 0.643 | 0.333 | 0.517 | 14 → 15 | 7 → 7 | 0 → 0 |
| (1e6, 1e6, 1e6) | 20871.2 | 1/2/0 | 6.169e-27 → 6.072e-27 | 0.984 | 0.0138 | 0.014 | 17 → 25 | 8 → 8 | 0 → 0 |

**Summaries of the 82 flagged rows:**
- **The 26 rows whose total moved:**
  - $|\Delta T|$ is at most 0.36 × `total_abserr`$_{R15}$ and at most 0.597 ×
    `total_abserr`$_{R16}$;
  - `total_abserr` fell in 24, by a factor of 0.242–0.985, and rose in 2, by a factor of 1.002 and
    1.012;
  - `WKB_Levin_max_depth` did not change in any of them;
  - their Levin regions rose from 530 to 612, and their `WKB_Levin_evaluations` from 1314 to 1638;
  - `total_converged` went 0 → 1 in 7, and stayed 0 in 19.
- **The 70 rows whose `analytic_rad` moved:** $|\Delta$`analytic_rad`$|$ against R15's analytic
  `abserr` has a median of 0.058 and a maximum of 0.748. Their analytic-block regions rose from
  2203 to 2355.
- **Over all 82:** `total_converged` is 0 → 0 in 71, 0 → 1 in 7 and 1 → 1 in 4.

#### The readers (prompt §4.4)

- **Where they ran.** On R16 from the code worktree, with the lock held, through 06's
  `run_readers_worktree.sh`. That script is `run_readers.sh` with only its tree and its python
  changed ([`out/run_readers_worktree.diff`](06b/rehearsal/out/run_readers_worktree.diff), equal
  to 06's).
- **The results** are in [`out/readers.txt`](06b/rehearsal/out/readers.txt) and
  [`out/readers_check.txt`](06b/rehearsal/out/readers_check.txt).

| reader | exit | wall | files | store before = after |
|---|---|---|---|---|
| extract_Gk_data | 0 | 27 s | 468 | yes |
| extract_GkWKB_data | 0 | 50 s | 2436 | yes |
| extract_GkSource_data | 0 | 20 s | 180 | yes |
| extract_TkWKB_data | 0 | 15 s | 27 | yes |
| extract_tensor_source_data | 0 | 14 s | 27 | yes |
| extract_QuadSourceIntegral_data | 0 | 18 s | 76 | yes |

- **The outcome:** 0 Tracebacks, and no Ray process left after any reader.
- **The warning.** Each reader prints one
  `!! WARNING: number of shards read from database (=4) does not match specified number of shards
  (=10)`, as in 06.
- **The store.** R16's five files are byte-identical before and after the readers
  ([`state/r16_store_sha256_before_reads.txt`](06b/rehearsal/state/r16_store_sha256_before_reads.txt),
  [`state/r16_store_sha256_after_reads.txt`](06b/rehearsal/state/r16_store_sha256_after_reads.txt)),
  and equal to the hashes taken before the comparison.
- **The file counts** differ from 06's run on R14. The readers draw their subsample with unseeded
  `random.sample`.

#### At the end

- **The stores** are kept; their ten files' final hashes are
  [`state/stores_sha256_final.txt`](06b/rehearsal/state/stores_sha256_final.txt), equal to those
  before the comparison.
- **The registry** holds 27 runs, all finished.
- **The lock** is free, and `ray-processes` lists nothing.
- **The trees:** the main checkout is at `28ebaf0` and clean, and both worktrees are clean.

**§6.2 acceptance holds:**
- R15 and R16 are `done` with `1b332ffa…`;
- outside `QuadSourceIntegral`, every value table is identical;
- inside it, every row with no phase-limited flag in R15 is bit-identical, and the other 82 are
  tabulated;
- the readers exit 0, and the lock is released.

### 6b.3 The census: 06a's census re-run at the code commit (Mac Studio, 2026-10-28)

**What was run.** Run `levin-phase-floor-06b-census-20261028T161212` re-ran every A3 v2
`QuadSourceIntegral` row (9,280) at `rtol` 1e-7 and 1e-8, in-process and Ray-free.
- **Tree:** $b$, the worktree at `92bc62f`, whose code is `4ddc3c2`'s.
- **Store:** 06's certified scratch copy of A3 v2, read-only.
- **Comparison:** against 06a's run `levin-phase-floor-06a-census-20261027T023143`.
- **Outcome:** 18,560 of 18,560 units `done`, none over budget, none in error. 16:12–17:03Z.
- **Harness:** 06a's, changed as the log's deviations 1–8 say. The diff is
  [`06b/census/out/scripts_diff_against_06a_final.txt`](06b/census/out/scripts_diff_against_06a_final.txt).

**Gate W0 holds** ([`06b/census/out/cmd/14`](06b/census/out/cmd/14_W0_check_rerun.txt),
[`15`](06b/census/out/cmd/15_W0_clause1.txt)):
1. **The parent's code is 06a's.** `e05c34f..da5c24d` changes:
   - `CLAUDE.md`;
   - three files whose ASTs without docstrings are equal: `primitive_phase.py`, `main.py` and
     `test_primitive_phase.py`;
   - four test modules that the harness does not import.
2. **The harness reproduces 06a.** At `da5c24d`, `low-G+r-1` and `ctrl-low-1` at 1e-7, and `0-1971`
   at 1e-8, are identical to 06a's units in every computed value.
3. **The new code is deterministic.** `b-1e-7-1-34599` is identical in two fresh workers.

**The predictions.** [`06b/census/state/predictions.md`](06b/census/state/predictions.md), sha256
`8df51796…`, was written at 14:13:55Z, before the launch. Part A is the prompt's W1–W4 byte for
byte. Part B fixes W2's selection rule and the readings, including the analytic-block reading the
user accepted.

| | Measured | Verdict |
|---|---|---|
| **W1** | 36,112 / 35,605 group calls (1e-7 / 1e-8) not phase-limited in 06a: all equal to 06a's bit for bit (value, abserr, regions, depth). 6,777 / 6,177 rows all of whose calls are such: all equal in `total` and `total_abserr`. | **holds** |
| **W2** | 24 calls (12 low, 12 mid). Every re-run from the saved inputs reproduces b. $\|S_9-S_{10}\| \le 0.0066$ `abserr`$_b$, so none is dropped. $\|{\rm value}_b - S_{10}\| \le$ `abserr`$_b$ on 7 and fails on 17, by up to 19.7×. | **fails** |
| **W3** | 44 regions accepted as phase-limited at 1e-7, all in analytic-block calls. Recomputed floors: own equals stored on all 44. Halves' sum / own is 0.504–0.891. 0 violate the rule. | **holds** |
| **W4** | Three moved analytic-block calls at 1e-8 reach depth 20 (up to 31,885 regions; unit wall up to 159 s). 0 units over budget. | **fails** |

**The store.** The copy's five files equal `copy_files_certified.txt` before W0, before the launch,
after the run and after the fingerprint, with no journal file. It gives `0e32f24a…` before and
after.

**What W2's failure means** ([`out/cmd/38`](06b/census/out/cmd/38_w2_crosscheck.txt),
[`39`](06b/census/out/cmd/39_w2_request.txt)):
- **The reference holds up.** $S_{11}$ agrees with $S_{10}$. On one call the adaptive driver at
  `rtol` 1e-11 agrees too.
- **On two others the driver at `rtol` 1e-11 returns b's value unchanged,** with the same regions.
  Their residuals and floors sit well below the true error.
- **b's values are better than 06a's, but its error is understated.** Against the request, b's
  error exceeds it on 4 of 24 calls and 06a's on 23 of 24. b's declared `abserr` is below its true
  error on 17 of 24.

**Descriptive items** ([`out/cmd/37`](06b/census/out/cmd/37_analyse06b_report_rerun.txt)):
- **Phase-limited group calls** fall from 1,213 (on 585 rows) to 0 at 1e-7, and from 1,720 (745)
  to 0 at 1e-8. Every one of 06a's phase-limited regions fails the premise.
- **Analytic blocks:** 12,633 / 17,722 of their calls reached the old exit under 06a. 32 / 800 are
  still phase-limited under b.
- **Row depth:** largest 14 under b, against 12 / 13 under 06a; with the analytic blocks, 18 / 20.
- **`total_converged` false:** 2,578 → 2,349 rows at 1e-7, and 2,638 → 2,388 at 1e-8.
- **Wall time:** 51 min against 45.5.

**Records:**
- [`06b/census/log.md`](06b/census/log.md) and [`06b/census/issues.md`](06b/census/issues.md)
  (C1–C4);
- W3's per-region floors: [`06b/census/out/w3_regions.csv`](06b/census/out/w3_regions.csv);
- W2's sample: [`06b/census/state/w2_selection.json`](06b/census/state/w2_selection.json);
- W2's references: [`06b/census/out/w2_reference.json`](06b/census/out/w2_reference.json).

The checkpoint, the region pickles and the 975 captured calls' inputs stay on the Mac Studio, in
`var/runs/levin-phase-floor-06b-census-20261028T161212/` (checkpoint sha256 `f934ea24…`).

### 6b.4 The review, and the user's rulings

The Mac Studio orchestrator's review ([`06b/review.md`](06b/review.md)) passed checks 1–9, re-scoring
W1–W4 from both checkpoints with its own readers, and stopped on check 10 alone: the census log has
no **What shipped** section, and its deviation 19 is unclassified. The laptop re-checked, over
`ssh macstudio-tunnel` with readers of its own:
- **one more moved rehearsal row,** $(k, q, r) = (10^6, 3.162\times10^5, 10^6)$ at
  $z_{\rm response} = 573.1$: `total` is `0x1.7ee4bd7f61ebap-69` in R15 (shard 1, serial 20087)
  and `0x1.7ee4bdf5de672p-69` in R16 (serial 20139), as tabulated;
- **one census unit against 06a's,** `1e-8-2-32862`: its 82 compared leaves differ only in
  provenance (script hashes, pickle hash and length, rebuild time, the unit label) and in the
  fields 06b added; every computed value is bit-identical.

**The user's rulings, 2026-10-28:**
- **Check 10:** *"If the only issue is that the agent didn't say whether anything went over budget,
  then I don't care. Just accept it."*
- **The header issue** `[07-roundoff-exit-assumes-bisection-cannot-help]` stays open: *"seems that
  we should keep it open until we've fixed W2 at least."*
- **W2's failure** is opened as `[06b-moved-calls-declare-less-than-their-error]`. W4's three calls
  narrow `[06b-premise-check-can-chase-a-flat-residual-to-depth-max]` rather than opening a
  duplicate. The agents' other proposals (C3, C4, N1, N2) are not opened.

## 6c. Global error control, with 06d's Clenshaw–Curtis floor

*Prompts 06c and 06d: the code on the laptop (06c `ad9a5f4`, 06d `3d70db9`), the rehearsals and
the census on the Mac Studio on 2026-10-29, on the two together (06c's orchestrator note §B.6). The
records are under [`06c/`](06c/); what stays on the Mac Studio is in
[`06c/KEPT_ON_MAC_STUDIO.md`](06c/KEPT_ON_MAC_STUDIO.md).*

### 6c.1 The code

06c: `_adaptive_levin` keeps every leaf of its partition and stops when
$\sum e_i \le \max(\texttt{atol}, \texttt{rtol}|\sum v_i|)$, bisecting the refinable leaf with the
largest error, with a trust check one level down when the budget passes. 06d: the Clenshaw–Curtis
fallback's round-off floor is derived from the rule, $\phi_{\rm CC}$ = sum, argument and node terms,
with no $1/\theta'$, and the depth-18 log is guarded. The tests, breakages and LiouvilleGreen draws
are in [`logs/06c-global-error-control.md`](../../prompts/levin-phase-floor/logs/06c-global-error-control.md)
and [`logs/06d-cc-roundoff-floor.md`](../../prompts/levin-phase-floor/logs/06d-cc-roundoff-floor.md),
with the draws' records in [`06c/calibration/`](06c/calibration/) and
[`06d/calibration/`](06d/calibration/).

### 6c.2 Rehearsals R17 and R18 (prompt 06c §4)

R17 `levin-phase-floor-06c-r17-parent-20261029T123720` at `fef401c` (06b's code) and R18
`levin-phase-floor-06c-r18-global-20261029T124058` at `e5764a6`, both `done`, both fingerprinted
`1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`. Outside `QuadSourceIntegral`, 7
value tables, 360,462 rows, bit-identical. Inside, of 864 rows, `total` is bit-identical in 295;
`total_converged` 516 → 863; regions 13,577 → 34,892; maximum row depth 12 → 20.
- **Y1 fails** on 30 of 838 rows. The 12 worst, all equilateral, hold a stationary point of
  `G+q+r` at $z \approx 10211$ ($c_s = 1/2$), where one code or the other is wrong by
  $4.5\times10^3$–$1.6\times10^6$× its declared error while reporting converged; 07's. On the other
  18, against the orchestrator's references, R18 is within its error (0.006–0.37) and R17 is not
  (1.5–68×) ([`06c/y1-references/`](06c/y1-references/)).
- The agent's full record: [`06c/rehearsal/verification.md`](06c/rehearsal/verification.md).

### 6c.3 The census: 06b's census re-run at the code (prompt 06c §5)

`levin-phase-floor-06c-census-20261029T130214`: 18,560 of 18,560 units `done`, none in error, in
2 h 30 min against 06b's 51 min; nine units ran past 300 s unmarked.
- **X0 holds** (06b's units reproduced bit for bit at the parent; $g$ deterministic). **X3 holds.**
- **X1 fails:** 22 of 23 calls within their error; `g-1e-7-0-14127` call 3 at 1.375×, a 7-leaf
  answer the trust check passed, its error reachable by refinement.
- **X2 fails:** 53 of 20,425 and 127 of 22,442 of 06b's budget misses stay unconverged, most at
  depth 20.
- **X4 fails:** 263 and 302 of 8,092 rows. On the four worst rows' calls, referenced, 06b's error
  is 116–445× its declared error, 06c's 0.11–0.61×.
- **X5 fails:** 109 and 153 moved calls reach depth 20. On their last five levels the residual
  dominates and sits a median $2\times10^4$ above the floor.
- The agent's full record: [`06c/census/verification.md`](06c/census/verification.md).

### 6c.4 The depth-20 calls: the Chebyshev end nodes (2026-10-29)

On the Mac Studio, a check of X5's 262 depth-20 calls ([`06c/depth20-tiling/results.md`](06c/depth20-tiling/results.md),
its orchestrator's re-check in [`orchestrator_check/`](06c/depth20-tiling/orchestrator_check/)):
over their last five levels, 1,179 of the 1,222 Levin levels whose residual exceeds 10× its floor
have end nodes that do not tile, against a base rate of 93% over all levels. On 30 sampled calls,
pinning only the end nodes to the span brings 127 of 138 flagged levels within 10× of the floor;
maximum depth 20 → 1–7 on 29, regions 10,181 → 274, converged 1 → 29. Honesty after pinning is
shown on one call (0.998 of its declared error); sample 25's references do not settle at the pinned
error. This is prompt 06e's case (`[06c-chebyshev-end-nodes-miss-the-span]`).

### 6c.5 The review, and the user's rulings

The Mac Studio orchestrator's review ([`06c/review.md`](06c/review.md)) passed all ten checks,
re-scoring Y1 and X1–X5 with its own readers. It corrected the census agent's reading of X1. The
user, 2026-10-30, on closing the four header issues of 06c and 06d despite the failed predictions:
*"If there's a real, substantive reason to keep them open, I don't mind. If this is just an
argument about words, I don't care."* None of the failures is any of the four (the board's
Decisions, **06c Part B lands**), and they close:
`[07-per-region-acceptance-misses-a-cancelling-total]`,
`[06b-resolved-region-keeps-a-floor-bisection-would-cut]`,
`[07-cc-solves-use-the-levin-roundoff-floor]` and `[07-depth18-diagnostic-divides-by-zero]`.

## 6e. Exact end nodes, and a node term that measures the displacement

*Prompt 06e: the code on the laptop (`f4d8e17`), the rehearsals, the census and Z3's references on
the Mac Studio on 2026-10-30 and 2026-10-31. The records are under [`06e/`](06e/); what stays on
the Mac Studio is in [`06e/KEPT_ON_MAC_STUDIO.md`](06e/KEPT_ON_MAC_STUDIO.md).*

### 6e.1 The code

`chebyshev_matrices` sets x[0] := b and x[−1] := a, so a parent's ends and its halves' tile. The
Clenshaw–Curtis node term becomes $\phi_{\rm node} = |E| + R_g + R_2 + R_c$, with
$E = \sum_k w_k\,g'(\hat x_k)\,\Delta_k$ from the exact per-node displacements, computed by
error-free transformations against 160-bit base corrections. The tests, breakages and
LiouvilleGreen draws are in
[`logs/06e-exact-end-nodes.md`](../../prompts/levin-phase-floor/logs/06e-exact-end-nodes.md), with
the draws' records in [`06e/calibration/`](06e/calibration/). P1 holds: the median of 06d's term
over $\phi_{\rm node}$ on 90 window cells is 848.

### 6e.2 Rehearsals R19 and R20 (prompt 06e §4)

R19 `levin-phase-floor-06e-r19-parent-20261030T074440` at `50277f3` (06d's code) and R20
`levin-phase-floor-06e-r20-endnodes-20261030T075034` at `6d81fad`, both `done`, both fingerprinted
`1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`. Outside `QuadSourceIntegral`
every value table is identical. Inside, of 864 rows, `total` is bit-identical in 361;
`total_converged` 863 → 864; regions 34,892 → 31,216; rows at depth ≥ 12 46 → 11.
- **Z1 holds:** 864 rows, no violation; the largest $|\Delta T|/(e_{19} + e_{20})$ is 0.00312.
- The agent's full record: [`06e/rehearsal/verification.md`](06e/rehearsal/verification.md).

### 6e.3 The census: 06c's census re-run at the code (prompt 06e §5)

`levin-phase-floor-06e-census-20261030T081318`: 18,560 of 18,560 units `done`, none in error or
over budget, in about 1 h 47 min against 06c's 2 h 30 min. Unit wall falls ×0.711 at `1e-7` and
×0.515 at `1e-8`; calls at depth 20 fall 109 → 11 and 153 → 18, and outside 06a's 720
stationary-point rows 84 → 0 and 133 → 1.
- **Z0 holds** (06c's units reproduced bit for bit at the parent; $g$ deterministic). **Z4 holds**
  (8,560 rows at each rtol, no violation).
- **Z2 and Z5 fail** on one call, `g-1e-8-0-33995` call 5, unconverged at depth 20 with 8,706
  regions. Its floor, $1.33\times10^{-33}$ against atol $6.7\times10^{-34}$, is 06e's node term
  summed in absolute value over 8,600 Clenshaw–Curtis leaves; the sum does not fall under
  splitting.
- **Z3 fails** on one of six counted references: sample 3 at 1.245× its declared error (06c's code
  1.197×). The others are at 0.78–0.9995.
- The agent's full record: [`06e/census/verification.md`](06e/census/verification.md).

### 6e.4 The references, and the trusted leaf's value (2026-10-31)

Z3's references for samples 3 and 15 ran in `levin-phase-floor-06e-references-20261030T192730`, 9 h
35 min; the short eight ran 10:02–19:25 UTC on 2026-10-30, 2–3.5× the prompt's estimates. The Mac
Studio review re-ran sample 2's reference at P = 96 with 80/112 nodes and agreed to
$2.3\times10^{-6}$ of the error.

On the laptop the orchestrator broke down the near-1 ratios of samples 2, 8 and 9
([`06e/investigations/d3-leaf-values/`](06e/investigations/d3-leaf-values/)): in each, one trusted
leaf with $r \le 0.0014$ carries the error, and the trust check returns that leaf's own value while
declaring $\max(\epsilon_P, \Delta_1)/(1-r)$, which is that value's true error to within $r$. Its
quarters sum, already computed, is 650–2,200× closer. Sample 3's leaf has $r = 0.507$, and its
quarters sum is itself $1.7\times10^{-34}$ off: the error falls more slowly than the extrapolation
assumes.

### 6e.5 The review, and the user's rulings

The Mac Studio orchestrator's review ([`06e/review.md`](06e/review.md)) passed, re-scoring Z1–Z5
with its own readers and re-fingerprinting both stores. The user, 2026-10-31: *"OK. Close both
header issues. We need to open a new issue for D4."* None of the failures is either header issue
(the board's Decisions, **06e Part B lands**), and they close:
`[06c-chebyshev-end-nodes-miss-the-span]` and `[06d-cc-node-term-is-pessimistic]`. Three issues
open: `[06e-trusted-leaf-returns-its-coarsest-value]`,
`[06e-cc-declared-phase-term-is-a-crude-proxy]` and `[06e-node-errors-add-in-absolute-value]`.

## 6f. How two Clenshaw–Curtis floor terms add up across a call's leaves

*Prompt 06f, a measurement. It ran on the Mac Studio on 2026-10-31, Ray-free, with no lock, no
store built and no code changed. The records are under [`06f/`](06f/). What stays on the Mac Studio
is listed in [`06f/KEPT_ON_MAC_STUDIO.txt`](06f/KEPT_ON_MAC_STUDIO.txt).*

### 6f.1 The harness and Gate F0

**The setup:**
- The tree was the worktree at `f4770d13`, whose code is 06e's `f4d8e17`. It was clean throughout,
  and no bytecode was written in it.
- The store was the certified scratch copy of A3 v2, opened read-only. Its fingerprint at the tree
  is `0e32f24a…`, and its five files were EQUAL to their certification by SHA-256 before and after
  ([`06f/out/cmd/15`](06f/out/cmd/15_copy_vs_certified.txt), `18`,
  [`41`](06f/out/cmd/41_copy_after_run_vs_certified.txt)).

**The sample** (seed 20261031, [`06f/out/sample/`](06f/out/sample/)) was drawn from 06e's census
checkpoint `a0dc4d7f…`. The draw reproduced 06e's per-call counts exactly: 491 / 1,323
node-dominated and 2,493 / 2,785 declared-dominated calls.
- **M1** is Z2's call plus 20 node-dominated calls. At `1e-7` only four eligible calls have 100 or
  more Clenshaw–Curtis leaves, and all four were taken.
- **M2** is 20 declared-dominated analytic-block calls spread over J1–Y4.

**The run:** registered run `levin-phase-floor-06f-measure-20261031T204803`, done, 44 of 44 units.
- It captured each call with 06e's `x1_capture.py`.
- It replayed each call in its own process, with pass-throughs at `_adaptive_levin_subregion`,
  `_cc_node_term_parts`, `_cc_roundoff_floor` and `_declared_endpoint_phase_err`.

**F0 holds, with no replacement** ([`06f/out/f0.csv`](06f/out/f0.csv)):
- All 41 captures and replays equal 06e's census records bit for bit: value, abserr, regions,
  maximum depth and converged.
- Every returned leaf's floor is rebuilt from its captured terms in the code's order.
- The summed terms over each call's Clenshaw–Curtis leaves equal the checkpoint's `cc_floor` sums.
- Z2's call, replayed twice in fresh processes, gave the same digest, the same per-leaf table and
  the same $E$ for every one of its Clenshaw–Curtis solves.

### 6f.2 M1: the node errors

On Z2's call (`g-1e-8-0-33995` call 5, 8,600 Clenshaw–Curtis leaves):
- $\sum|E| = 1.312\times10^{-33}$ and $|\sum E| = 2.43\times10^{-35}$, a ratio of 54.
- The call's error with the node errors combined signed is $1.76\times10^{-34}$, against a request
  of $6.69\times10^{-34}$ and a declared $1.33\times10^{-33}$. The leaves' floors without their
  $|E|$ are summed as the code max's them, and $|\sum E|$ is added once.
- Combining within sibling pairs gives $1.11\times10^{-33}$: the cancellation is not local.
- The signs run: 3,129 runs against 4,289 for independent signs, $z = -25$.

Over the 11 sampled node-dominated calls with $N_{\rm CC}\ge100$, the median of
$\sum|E|/|\sum E|$ is 20.8 (range 7.2–80).

**F1, F2 and F3 hold.** F2 is a statement about the returned partition. The driver was not re-run
under another combination.

### 6f.3 M2: the declared phase error

The phase error was measured against `atan2(J, −Y)` from mpmath at 30 digits.
- **The method check passes** ([`06f/out/cmd/31`](06f/out/cmd/31_method_check.txt)): ν = 1/2
  reproduces the 1.11e-16 phase-pair error that `bessel_phase.py` documents.
- **F4 fails.** 49 of 1,177 nodes violate, up to 148×. All of them are on the tail Levin leaves of
  two calls, and the rounding of the group's product $K\eta$ explains each violation to within 0.27
  of `theta_abserr` ([`06f/out/cmd/44`](06f/out/cmd/44_f4_attribution.txt)).
- **F5 fails.** The median of $D/\max_s|\delta I|$ is 6.0. $\delta I$ is converged to $2\times10^{-7}$
  under doubling.
- **F6 fails.** The median of $\sum_\ell|\delta I_\ell|/\max_s|\delta I|$ is 1.0: 18 of the 20 calls
  have one or two Clenshaw–Curtis leaves.

Where the excess lies:
- **The proxy's own slack is small.** Its median over the honest $\sum|w||f|$ is 1.05.
- **The factor of about 6 is cancellation within a leaf.**
- **The declaration is about 2,000× the error the phase actually commits** (median
  $|\delta I_{\rm meas}|/|\delta I|$ is $4.8\times10^{-4}$), except where it under-declares (F4).
- **The term never binds.** Across 06e's census, the declared term over floor-attributed
  Clenshaw–Curtis leaves reaches the request on no call
  ([`06f/out/cmd/45`](06f/out/cmd/45_declared_vs_request.txt)).

The full results, and what a remedy for each term would have to do, are in
[`06f/out/results.md`](06f/out/results.md).

### 6f.4 The review and the laptop's re-checks

**The Mac Studio review passed all six checks** of the orchestrator note's §B.3
([`06f/review/dispatch.md`](06f/review/dispatch.md) is the dispatch record;
[`06f/review.md`](06f/review.md) is the review):
- **Scope:** nothing under `var/` newer than the marker outside 06f's directory and run. The scratch
  copy and 06e's checkpoint were unchanged by SHA-256, and both trees were clean.
- **F0:** the orchestrator replayed Z2's call itself, with nothing wrapped. All 8,706 regions equal
  06e's region pickle in every field.
- **M1:** re-scored with its own reader on three calls. Σ|E| over Z2's returned leaves equals the
  checkpoint's `abs_E` bit for bit.
- **M2:**
  - δθ at five nodes was recomputed by another formula, `arg H⁽¹⁾_ν + π/2` at 30 and 50 digits,
    and agrees.
  - δI on two calls was recomputed with the Levin driver itself, to $4.5\times10^{-9}$ and
    $8\times10^{-16}$ relative.
- **The predictions:** copied verbatim before any number; re-scored, with the same six verdicts.
- **The records:** 17 deviations, each classified.

The review adds two observations:
- **F4 does not depend on the reference's convention.** With the exact $e^u$ in place of
  `np.exp(u)` the three worst nodes still violate, at 246×, 17.9× and 29.2×.
- **F3 counts one physical call twice.** `g-1e-7-1-11219` #2 and `g-1e-8-1-11219` #2 are
  bit-identical, because atol binds at both rtols. Counted once, the median is 19.19. F3 holds on
  every reading.

**The laptop's re-checks, 2026-10-31.**
- **F2–F6 from the copied tables.** F2, F3, F4, F5 and F6 were recomputed from
  [`06f/out/m1_calls.csv`](06f/out/m1_calls.csv) and [`06f/out/m2_calls.csv`](06f/out/m2_calls.csv):
  - F3: 11 calls, median 20.836;
  - F2: $1.7589\times10^{-34}$ against $6.6894\times10^{-34}$;
  - F4: 49 of 1,177 nodes, maximum ratio 147.98;
  - F5: median 6.0065;
  - F6: median 1.0.
- **Z2 against the census checkpoint, over SSH.** Z2's kept `leaves.json.gz` and
  `solves_cc.json.gz` were read with the laptop's own reader. Over the 8,600 returned
  Clenshaw–Curtis leaves, Σ|E| = `0x1.b4186452c4a69p-110` equals the census checkpoint's
  `cc_floor.sums_all_cc_leaves.abs_E` for `g-1e-8-0-33995` call 5 bit for bit, and
  |ΣE| = `0x1.028b75b5aee8cp-115`, a ratio of 53.975.

**Issues.**
- **Opened:** `[06f-theta-abserr-omits-the-product-rounding]` (F4).
- **Narrowed:** `[06e-node-errors-add-in-absolute-value]` (M1) and
  `[06e-cc-declared-phase-term-is-a-crude-proxy]` (M2).
- **Closed:** nothing. Whether either term's remedy joins 06g is the user's to decide.

## 6h. The group phase's rounding

*Prompt 06h: the code on the laptop (`7172a8f`, and `ac1c6f4`, tests only), the rehearsals, the
census and the phase re-measurement on the Mac Studio on 2026-11-01. The records are under
[`06h/`](06h/); what stays on the Mac Studio is in
[`06h/KEPT_ON_MAC_STUDIO.md`](06h/KEPT_ON_MAC_STUDIO.md).*

### 6h.1 The code

`BesselPhaseGroup.sin_cos` carries the product's rounding $p_{\rm lo} = \hat K\hat x - {\rm
fl}(\hat K\hat x)$ (TwoProduct: `math.fma` on scalars, Dekker on arrays, bit-identical) and the
coefficient sum's, $K_{\rm lo}\hat x$ (`K_lo` by `fsum`), exactly in its small angle.
`theta_abserr` declares what remains: the constituents' errors, the abscissa's rounding
$\varepsilon_{\exp}[(|\hat K|+|K_{\rm lo}|)\hat x + 2\sum|r'_i|]$, and the group's own evaluation
$\phi_{\rm eval}$. $\varepsilon_{\exp} = 2.23\times10^{-16}$ is twice the measured worst of
`np.exp`, $1.1146\times10^{-16}$, equal on the laptop and the Mac Studio. The tests, breakages and
LiouvilleGreen draws are in
[`logs/06h-group-phase-rounding.md`](../../prompts/levin-phase-floor/logs/06h-group-phase-rounding.md),
with the draws' records in [`06h/calibration/`](06h/calibration/). Following the user's ruling on
deviation 10, the declaration is asserted on `theta_mod_2pi`, the phase it declares: the worst
point is at 0.4135 of it under 06h, and the parent fails by up to $2.4\times10^9$.

### 6h.2 Rehearsals R21 and R22 (prompt 06h §4)

R21 `levin-phase-floor-06h-r21-parent-20261101T001852` at `2c325f5` (06e's code) and R22
`levin-phase-floor-06h-r22-groupphase-20261101T002423` at `c1ec3b2`, both `done`, both fingerprinted
`1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`. Outside `QuadSourceIntegral`
every value table is identical. Inside, `total` and `total_abserr` are bit-identical in all 864
rows: 06h reaches only the analytic oracle.
- **H0 holds**, trivially on `total`. On the oracle's value against its declared error, it holds
  too: 464 rows move, the worst at $2.5\times10^{-5}$ of the bound.
- The agent's full record: [`06h/rehearsal/verification.md`](06h/rehearsal/verification.md).

### 6h.3 The census: 06e's census re-run at the code (prompt 06h §5)

`levin-phase-floor-06h-census-20261101T005037`: 18,560 of 18,560 units `done`, none in error or
over budget. Unit wall ×0.974 and ×0.981 of 06e's; analytic-block regions ×0.876 and ×0.870; group
calls unchanged.
- **Gate H holds:** three units at the parent equal 06e's census, and $h$ is deterministic.
- **H3 holds** on `total` (bit-identical) and on the oracle: 8,560 rows at each rtol, no violation,
  worst 0.0756 and $1.35\times10^{-4}$.
- **H4 fails** on one call of $2\times129{,}621$: `g-1e-8-3-1072` #13, analytic J1. The declared
  term ($4.14\times10^{-27}$, mostly the abscissa's) raised the root's floor from
  $1.94\times10^{-26}$ to $2.36\times10^{-26}$ against a request of $1.63\times10^{-26}$. The round-off
  exit's premise then held at the root and the call stopped unconverged at depth 0. Under 06e it
  split once and both halves converged.
- The agent's full record: [`06h/census/verification.md`](06h/census/verification.md).

### 6h.4 The phase re-measurement: 06f's M2 repeated (prompt 06h §5)

`levin-phase-floor-06h-phase-20261101T033514`, 84 of 84 units, on 06f's 20 calls captured afresh at
$h$ and at the parent. The reference is taken at the exact $e^u$.
- **H1 holds:** 21,177 points (1,177 nodes and 20,000 dense), no violation, worst 0.4933 of
  `theta_abserr` at `g-1e-7-0-12689` #19, recomputed by the review in `mpmath` at 30 and 50 digits.
  The parent violates on 561 points, worst 376.5.
- **H2 holds:** on 27 returned leaves the response to the measured phase error is at most 0.268 of
  the declared term. The parent violates on 2, worst 41.6.
- The agent's full record: [`06h/phase/verification.md`](06h/phase/verification.md).

### 6h.5 The review, and the user's rulings

The Mac Studio orchestrator's review ([`06h/review.md`](06h/review.md)) passed all ten checks,
re-scoring Gate H, H0–H4 and the descriptive counts with its own readers and re-fingerprinting both
stores. The user, 2026-11-01, ruled that H4 counts as failing, and that the header issue
`[06f-theta-abserr-omits-the-product-rounding]` closes: its condition, §2's tests and §5's H1 and
H2, is met. H4's call narrows `[07-roundoff-exit-assumes-bisection-cannot-help]`; the doubled count
of declared-dominated Clenshaw–Curtis calls narrows `[06e-cc-declared-phase-term-is-a-crude-proxy]`.

## 6g. The trusted leaf's value, the node errors signed, and the round-off exit's premise

*Prompt 06g: the code on the laptop (`3ae6f3a`); the rehearsals, the census and the references on
the Mac Studio, 2026-11-01 to 2026-11-03, with the references' tool fixed twice on the laptop
(`ff3e8394`, `b5626ecb`) and 32 readings made there. The records are under [`06g/`](06g/); what
stays on the Mac Studio is in [`06g/KEPT_ON_MAC_STUDIO.md`](06g/KEPT_ON_MAC_STUDIO.md).*

### 6g.1 The code

These are the changes to `_adaptive_levin`, with tests 1–8, the breakages and 20 LiouvilleGreen
draws in [`logs/06g-leaf-values-and-node-sum.md`](../../prompts/levin-phase-floor/logs/06g-leaf-values-and-node-sum.md):
- **(a)** a trusted leaf returns its quarters sum $Q$;
- **(b)** a leaf is trusted iff $r < 1/4$, or $r < 1$ with $\Delta_1 \le \phi_P$;
- **(c)** the node errors are carried as a running signed sum, with a `node_limited` stop;
- **(d)** the round-off exit's halving test is on the floors less the declared term, with a budget
  clause;
- **(e)** `tools/filon_reference.py`.

### 6g.2 Rehearsals R23 and R24, and Gate V (prompt 06g §4)

R23 at `4f4f9ed` (06h's code) and R24 at `1c5336e`, both `done`, both fingerprinted `1b332ffa…`.
Outside `QuadSourceIntegral` every value table is identical.
- **V1 fails on `total`** in 12 of 864 rows, worst 13,101.5 of the summed errors. Each move is
  confined to sub-interval 1's `G+q+r` call, and all 12 calls hold a stationary point of the phase.
  The references (§6g.4) show R23 wrong on all 12, by 4.5e3–6.0e5 of its abserr, and R24 within its
  abserr on all 12 (at most 0.942). V1 holds on the oracle, worst 0.4986.
- **Gate V holds:** the parent reproduces 06h's census, the diff is confined to `AdaptiveLevin/`,
  `tools/`, tests and `CLAUDE.md`, and $g$ is deterministic.

### 6g.3 The census: 06h's census re-run at the code (prompt 06g §5)

`levin-phase-floor-06g-census-20261101T114315`: 18,560 of 18,560 units `done`, in 5 h 40 min against
06h's 2 h 33 min. Unit wall rose ×3.43 and ×2.96, and group-call regions ×4.95 and ×3.81. The counts
below are outside the 720 stationary-point rows.
- **V2 fails:** 5 rows at each rtol move by more than both errors, worst 2.164, all in the `G+r`
  call. The oracle holds.
- **V5 fails:** 966 and 996 group calls reach `depth_max`, against 0 and 1 under 06h.
- **V6 fails:** Z2's call ends `node_limited`, but at depth 20.
- **V7 holds:** H4's call converges at depth 1.
- **V8 fails**, which is the note's §5 stop: 801 calls in 470 rows at `1e-7`, and 830 in 476 at
  `1e-8`, lose convergence.
  - **The cause:** all but three are (b)'s slow leaves, refined to depth 20 and returned untrusted.
  - **The lost calls:** every one meets its request on abserr.
  - **The slow leaves:** their $r$ clusters at 1/2, at a median of 2 points per call, none at its
    ends.

### 6g.4 The references (prompt 06g §5)

**The references.** QAWO and FCC at two resolutions, on Z3's 30 calls, 60 drawn, V1's 12 (captured
at R24's tree) and 12 of V8's lost calls. The tool reproduces 06i's 13.

**The tool defects.** On 14 samples, a stationary point inside one Route B segment made the tool
invert a two-valued map. `ff3e8394` and `b5626ecb` fix it (the board's §4,
`[06g-filon-route-b-inverts-through-a-stationary-point]`). After both fixes, the four readings of
each of the 14 agree, and readings on monotone calls are bit-identical across both fixes and both
hosts.

**V3:**
- **Holds as written:** 66 of 90 count, with no violation.
- **Fails on z12 alone,** under either broader reading. z12 is a stationary-point row, reported
  converged at depth 18 and 1,681× its abserr from a reference on the same integrand as z00, which
  is 0.018 from it at `1e-7`. The next largest ratio is 0.58.

**V4 holds:** 0.00121, 2.1e-7, 1.44e-4 and 0.00121.

**V8's sample:** $g$ is within its abserr on 11 of 12, and 06h on 9.

### 6g.5 The review, and the user's rulings

The Mac Studio orchestrator's review ([`06g/review.md`](06g/review.md)) passed all ten checks. The
rulings it records are in [`06g/review/rulings_log.md`](06g/review/rulings_log.md).
- **z12 and V1's 12 are stationary-point calls**, recorded as cases for prompt 07. The user: *"What
  needs to be true is that z12 works after 07."*
- **Opened:** V5, V6 and V8's common cause, rule (b)'s slow leaves outside the stationary points,
  and V2.
- **Not yet decided by the user:** whether 06g's header issues close.

## 6i. Filon references for Z3's calls

*Prompt 06i, a measurement. It ran on the laptop on 2026-11-01, Ray-free, with no store and no code
changed. The records are under [`06i/`](06i/); Z3's 13 captured inputs stay in the laptop's
`var/levin-phase-floor-06i/inputs/` and on the Mac Studio, their SHA-256 in
[`06i/inputs_SHA256SUMS.txt`](06i/inputs_SHA256SUMS.txt).*

### 6i.1 The method

Each reference integrates the call's amplitude against an exactly integrated oscillation, so its
rounding is of the size of the answer, not of $\int|{\rm integrand}|$, and its cost does not grow
with the number of oscillations.
- **Route A, the analytic Bessel blocks** (samples 8, 9, 10, 22, 23, 25, 27): in $\eta$, where the
  phase is $K\eta + C + R(\eta)$ with $K$ taken exactly from the group's coefficients.
- **Route B, the cosmological groups** (samples 1, 2, 3, 13, 14, 15): the phase itself as the
  variable, through a continuous least-squares smooth phase fitted segment by segment between the
  integrand's knots. Its 1σ fit-noise bound is below $1/100$ of the minimum abserr on every sample.
- **Two implementations:** QUADPACK's QAWO, with every internal product made exact, and a
  Filon–Clenshaw–Curtis rule with moments in `mpmath`; each at two resolutions.

The integrand was loaded at 06e's census tree `6d81fad`. The captured `BesselPhaseGroup` objects
predate 06h, and Route A does not use their `sin_cos`.

### 6i.2 The results

| | Verdict | |
|---|---|---|
| R0, the method check | fails as written: the integrand rule was badly posed (prompt §9) | closed forms met by both implementations, worst 0.087 of tolerance; Route A's integrand within 0.061 of `theta_abserr` once the three roundings 06h names are removed; Route B's within its jitter |
| R1, Filon reproduces Gauss–Legendre where it resolved | **holds**, both routes | samples 8, 9 (A) and 2, 3, 14, 15 (B); worst 0.22 of the allowance |
| R2, Filon resolves where Gauss–Legendre did not | **holds**, both routes | samples 10, 22, 23, 25, 27 (A) and 1, 13 (B); scatter at most $4.5\times10^{-3}$ of the minimum abserr |
| R3, Z3 re-scored on 13 counted references | **fails** on sample 3 alone | $|v_{06e} - {\rm ref}|/{\rm abserr}_{06e} = 1.2410$ (06c's code 1.1932) |
| R4, cost | **holds** | slowest reading 203 s; Gauss–Legendre took 40 s to 4 h per resolution |

- **Sample 3** is Levin's own error, its slowly converging leaf ($r = 0.507$, 06e's D3). The jitter's
  contribution is $2.6$–$4.9\times10^{-39}$, against an excess of $8.5\times10^{-35}$.
- **The calls Gauss–Legendre could not settle are honest:** samples 1, 13 and 25 at 0.33, 0.084 and
  0.029 under 06e, where Gauss–Legendre had read 0.63, 10.4 and 9.2 within its own scatter.
- **Six calls sit just under 1** under 06e: samples 2/14 (0.9985), 8 (0.99998), 9 (0.9995), 10
  (0.9925), 23 (0.9822) and 27 (0.9762). On 2, 8 and 9 the cause is the trusted leaf's coarsest
  value (06e's D3); on 10, 23 and 27 it is not yet checked. 06g's census re-scores all 13.
- **The closed form.** Samples 8, 10, 22, 23 and 25 have all orders ½, so their phase is exactly
  $K\eta$ and the integral is $s_f A[{\rm Ci}(|K|\eta_b) - {\rm Ci}(|K|\eta_a)]$. Every reading is within
  1.07 of its own scatter of it, and at most $6.8\times10^{-4}$ of the minimum abserr.
- **Sample 8's two implementations** differ by $3.5\times10^{-25}$, 5.1× the larger one's own scatter
  but $1.3\times10^{-8}$ of the minimum abserr, with the closed form between them. The user accepted
  the reference.
- **The phase jitter** in the cosmological groups is in $G$'s phase as well as $T$'s, and it is why
  Gauss–Legendre dropped samples 1 and 13. It narrows `[05a-t-phase-abscissa-rounding-remains]`.

### 6i.3 The review

The orchestrator's checks, on the laptop:
- **Scope:** no commit and no code change; the inputs, 07's stashes and `wip/` unchanged by
  SHA-256; the integrand worktree clean; the predictions copied at 01:12:45Z, before anything ran.
- **R0** re-checked on two cells, $\omega = 10^6$ and $10^9$ at $10^5$ wavelengths, against the
  orchestrator's own antiderivative: every implementation's error as the agent recorded it, at
  most 0.072 of tolerance.
- **Sample 8's closed form** re-derived from the captured inputs (constant amplitude, $R \equiv 0$,
  $C = 0$, $K$ exact): all four readings within $3\times10^{-25}$ of it; 06e's ratio 0.99998.
- **Determinism:** sample 9's FCC reading re-run in a fresh process, value bit-identical.
- **R1–R4** re-scored by the orchestrator's own reader from the 52 readings and 06e's
  `z3_scores.json`: the same verdicts and numbers.

**Issues.** Narrowed: `[05a-t-phase-abscissa-rounding-remains]`. Opened and closed: none.


## 6j. Where 06g's slow leaves come from, and which code is right on V2's rows

*Prompt 06j, a measurement. It ran on the Mac Studio on 2026-11-03, Ray-free, with no lock, no
store built and no code changed. The records are under [`06j/`](06j/). What was kept on the Mac
Studio, and its removal, is in [`06j/KEPT_ON_MAC_STUDIO.md`](06j/KEPT_ON_MAC_STUDIO.md).*

### 6j.1 The harness and Gate J0

**The setup:**
- The tree was the worktree at `dfa19d98`. Its production code is 06g's (`1c5336e`, code
  `3ae6f3a`), and its `tools/filon_reference.py` is `b5626ecb`'s. It was clean throughout, with
  `--ignored`, and no bytecode was written in it.
- The store was the certified scratch copy of A3 v2, opened read-only, with fingerprint `0e32f24a…`.
  Its five files were EQUAL to their certification by SHA-256 before and after.
- 06g's census checkpoint (`03adcbba…`), its 16 region pickles, 06h's (`3104c18e…`), and
  `v8_calls.json` and `v8_slow_leaves.json` were unchanged.

**The samples** were drawn by `draw_06j.py`, seed 20261103, after the rules and the predictions were
written (`06j/state/predictions_and_rules_20261103T0905Z.md`, read-only, `b41740de…`):
- **Part S:** 24 of V8's lost calls, 12 at each rtol, over the four `G±q±r` groups and three strata
  of cluster count, one call per row. They hold 142 scoped slow leaves.
- **Part W:**
  - W-5 is the five V2 rows at each rtol, call index 1 (`G+r`). The 1e-8 calls share their 1e-7
    twins' references: the integrands are equal by 06g's criterion and a 65-point check.
  - W-12 is 12 calls of the call-level set at evenly spaced quantiles of the ratio.

**The runs:**
- `levin-phase-floor-06j-run1-20261103T091504` did the captures, J0, Part S and Part W's
  preparation: 76 of 76, 11 minutes.
- `levin-phase-floor-06j-readings-20261103T093537` did the 68 reference readings: 68 of 68 in
  2 h 38 min, none stopped. The longest was c04 QAWO r2 at 3,538 s. The orchestrator checked the
  readings plan before launch, under 06g's backstop rules.

**J0 holds, with no replacement:**
- All 46 captures and replays equal 06g's census bit for bit: value, abserr, regions, region arrays
  and checked leaves.
- 06g's r51 QAWO r1 re-read at the tree is bit-identical.
- s00, replayed twice in fresh processes, gives identical checked and returned leaves.

### 6j.2 Part S: the slow leaves

| | Rule | Numbers | Verdict |
|---|---|---|---|
| **S1** | ≥ 80 % hold a seam, and ≥ 5× the null | 1 of 142 (0.70 %); null 0.119 % | **fails** |
| **S2** | ≥ 80 % of seam leaves keep $r \in [0.4, 0.6]$ at depths 21–24 on the seam branch | s07 alone: 0.494, 0.152, 0.571, 0.078 | **fails** (n = 1) |
| **S3** | ≥ 80 % have $\Delta_1$ > 10× the larger scatter | 0 of 142; median ratio 0.039, max 1.81 | **fails** |
| **S4** | ≥ 80 % of seam leaves trusted on both sides of the split | s07: $r$ = 20.4 and 2.42, neither trusted | **fails** (n = 1) |

**The reading: explanation (N), not (J).** The slow leaves are rounding committed per node that
scales with the leaf's width.
- **Seams.** 141 of 142 hold no representation seam, at a median of 206 leaf widths from the
  nearest. The calls' trusted deep leaves hold one at 1.7 % against a null of 1.6 %.
- **Depths 21–24.** $r$ has a median of 0.49–0.52 on both branches, wandering widely (p10–p90 0.16–1.5).
- **Scatter.** A few-ulp perturbation of the nodes or of the integrand's inputs moves $V_P$ by
  0.34–795× $\Delta_1$.
- **s07's seam.** It is a table node of `tau`, `cs_tau` and `friction_F` coinciding with spline
  knots. The integrand has no jump there, and `theta_mod_2pi` steps by about $10^{-12}$ rad, below
  the stencil noise (the board's note to the slow-leaves issue).

**Two populations, measured after the scoring** (`06j/out/partS_nodes.json`):
- **75 leaves with $\Delta_1/\phi_P < 2$.**
  - $\Delta_1 = |E_P - (E_L + E_R)|$ to 0.6 %, the difference of three solves' node errors.
  - Correcting each solve by $-E$ removes 99.8 % of it.
  - $r$ is 0.489–0.506, and $\phi_P$ is 99.9 % node term.
  - Rule (b)'s noise clause compares $\Delta_1$ with $\phi_P$, which carries only $|E_P|$.
- **67 leaves with $\Delta_1/\phi_P \ge 2$.** The node errors explain about half of $\Delta_1$, and
  the rest is inside the integrand's input sensitivity at the nodes.

### 6j.3 Part W: V2's rows

| | Rule | Numbers | Verdict |
|---|---|---|---|
| **W1** | every call's four readings within min$(e_g, e_{06h})/100$ | 22 of 22; spread/tolerance at most $8.2\times10^{-3}$ | **holds** |
| **W2** | every W-5 call within $e_g$ | 10 of 10; worst 0.0463 | **holds** |
| **W3** | every W-5 call outside $e_{06h}$ | 10 of 10; 10.6–20.3 | **holds** |
| **W4** | W-12: $g$ within on ≥ 11, 06h outside on ≥ 6 | 12 of 12 and 12 of 12 (06h 2.40–18.4) | **holds** |

Every reading is Route B, `all_monotone`, with no direct segment.

**Where 06h's error sits.** 06h's leaf values were rebuilt exactly (summed in the code's order they
give 06h's value bit for bit on all 22 calls).
- On every call one 06h leaf carries 97.6–100 % of $v_g - v_{06h}$; on c06 it carries 116.7 %,
  offset by its other cells.
- On the `G+r` calls it is the depth-1 leaf $[23.539, 25.255]$, carrying $7.04$–$7.21\times10^{-33}$.
  06g's 11–13 trusted leaves inside it sum to the reference within $1.3\times10^{-35}$.
- 06h trusted each carrying leaf at $0.258 \le r \le 0.671$ with $\Delta_1/\phi_P$ from 5.8 to
  $1.2\times10^7$, and 06g's rule (b) would trust none of them.
- This is `[06c-budget-can-stop-on-a-pre-asymptotic-residual]`'s mechanism under 06h's $r < 1$
  test, corrected by 06g.

### 6j.4 The review

**The Mac Studio review** (`06j/review.md`) passed checks 1–6:
- **scope:** nothing outside `var/levin-phase-floor-06j/` and the two runs; the copy and the inputs
  unchanged; no Ray;
- **J0, with s17 re-run by the orchestrator:** value, abserr, 172 regions and one depth-20 leaf's
  $r$ equal;
- **the samples:** drawn before any probe;
- **Part S:** three leaves' seams recomputed, and s07's leaf, S-b halvings and S-d split re-run;
- **Part W:** f01, f06 and c04 re-scored from the readings and both checkpoints, and every reading
  usable;
- **the predictions:** verbatim and before the numbers, and re-scored.

It stopped on check 7 alone, on three record findings that change no number or verdict:
- provenance missing on 44 Part W preparation files;
- the readings' header line naming 06g;
- deviation 19 overstating its evidence.

The user accepted them as they stand. They are the log's deviations 21–23.

**On the laptop:**
- The 961 files copied back match by SHA-256.
- S1, S3 and W1–W4 were re-scored from `partS_leaves.csv` and `w_calls.csv` by the orchestrator's
  own reader, with the same verdicts and numbers.

**Issues:**
- Closed: `[06g-g-plus-r-rows-move-past-both-errors]`.
- Narrowed: `[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]` and
  `[06c-budget-can-stop-on-a-pre-asymptotic-residual]`.
- Opened: none.

## 6k. Three ways to stop refining the slow leaves

*Prompt 06k, a measurement. It ran on the Mac Studio on 2026-11-04 and 2026-11-05, Ray-free, with no
lock, no store built and no change to the tree. The records are under [`06k/`](06k/). What is kept
on the Mac Studio is in [`06k/KEPT_ON_MAC_STUDIO.md`](06k/KEPT_ON_MAC_STUDIO.md).*

### 6k.1 The routes, the harness and Gate K0

**The routes.** Each is a scratch variant of `AdaptiveLevin/levin_quadrature.py` under
`06k/scripts/variants/`, loaded in place of the tree's module. AST checks, the agent's and the
orchestrator's, show that each differs from the tree only inside `_adaptive_levin`.
- **Route 1:** the noise clause of rule (b) compares $\Delta_1$ with
  $\nu_1 = \phi_P + \phi_L + \phi_R$ in place of $\phi_P$.
- **Route 2, as built:** where rule (b) finds a leaf untrusted, the rule is applied again to values
  corrected by $-E$ ($\Delta_{1c}$, $\Delta_{2c}$, $r_c$). A firing declares
  $\max({\rm res}, \Delta_{1c})/(1 - r_c)$.
- **Route 2, literal:** every checked leaf is decided and declared on the corrected values, so trust
  at $r < 1/4$ can be withdrawn. It was added on the user's ruling at planned stop 1 (*"We had better
  run that fourth census."*).
- **Route 3:** at each stop test, the longest prefix of untrusted refinable leaves, ranked by their
  declarations $D$, whose $D$ sum to at most $\eta = 10^{-3}$ of the call's request, is left
  unrefined. It stays as built, on the user's ruling (*"stick with what has been built."*).

**The setup:**
- The tree was the worktree `SecondaryGWKit-lpf06k-8937060` at `89370609`. Its production code is
  06g's (`1c5336e`, code `3ae6f3a`). It was clean throughout, with `--ignored`.
- The store was the certified scratch copy of A3 v2, opened read-only, fingerprint `0e32f24a…`. It
  was EQUAL to its certification before and after.
- 06g's census checkpoint (`03adcbba…`), its 16 region pickles, 06h's (`3104c18e…`) and
  `v8_calls.json` were unchanged.

**Gate K0 holds.** On 100 units (06j's 46 calls' units and 54 drawn, seeded, by a rule written
before any unit ran), compared with 06g's census on every key with floats by bit pattern:
- the tree's own module and the identity variant: 100 of 100 equal;
- each route on its calls with no firing: route 1's 1,855, route 2's 1,837, route 2 literal's 1,032
  and route 3's 683, all equal.

The Mac Studio orchestrator re-ran two units under the identity variant and route 2, and found them
equal.

### 6k.2 Part L: the leaves, and the LiouvilleGreen draws

Each route's rule was probed in isolation on each leaf's own span, in 06g's code. The probes
reproduce the census's $\Delta_1$, $\Delta_2$, $r$ and $\phi_P$ on every leaf.

| | 06h's carrying leaves trusted or left (17 distinct, 22 evaluations) | 06j's slow leaves trusted or left (of 142) | 06g-trusted leaves whose decision changes (of 1,882) |
|---|---|---|---|
| route 1 | 0 | 114 (80.3 %) | 0 |
| route 2 | 0 | 57 (40.1 %) | 0 |
| route 2 literal | 0 | 57 (40.1 %) | 326 withdrawn (265 at $r < 1/4$) |
| route 3 | 1 (c01) | 142 (all left) | 0 |

- **c01 under route 3.** It is 06h's carrying leaf on `2-33416` #6: depth 0, $r = 0.55$,
  $\Delta_1/\phi_P = 1.26\times10^4$. It is left because its call's request is set by atol, far
  above the call's error, so its $D$ is $1.7\times10^{-4}$ of $\eta$ times the request.
- **Route 2 literal's withdrawals.** 300 of the 326 have $r_c \ge 1$: with $-E$ removed,
  $\Delta_{1c}$ is tiny.

**The LiouvilleGreen draws** (06g's 20 seeded draws). Every test passes under every variant, and the
identity variant equals the tree on all 4,320 Levin calls.
- **Route 1:** 2 calls gain convergence, and no honesty changes.
- **Route 2:** 6 near-singular cases go from dishonest to honest.
- **Route 2 literal:** 10 near-singular cases go from dishonest to honest, and 2 from honest to
  dishonest (true over reported error 1.05 and 1.09).
- **Route 3:** 2 calls lose convergence, and 1 near-singular case goes from honest to dishonest
  (2.21, flagged converged).

### 6k.3 Part C: a census per route

Each census re-ran 06g's census at the variant. Each finished `done`, 18,560 of 18,560 units, exit 0,
and every call matched its 06g call.

| | run | census wall | unit wall against 06g | calls at `depth_max` outside the 720 (1e-7 / 1e-8) |
|---|---|---|---|---|
| 06g | `levin-phase-floor-06g-census-20261101T114315` | 20,361 s | 1 | 966 / 996 |
| 06h | — | 9,193 s | 0.32 | 0 / 1 |
| route 1 | `levin-phase-floor-06k-census-route1-20261104T103009` | 16,758 s | 0.78 | 14 / 16 |
| route 2 | `levin-phase-floor-06k-census-route2-20261104T151120` | 13,621 s | 0.60 | 2 / 2 |
| route 2 literal | `levin-phase-floor-06k-census-route2lit-20261104T185927` | 13,968 s | 0.62 | 42 / 43 |
| route 3 | `levin-phase-floor-06k-census-route3-20261104T225339` | 7,626 s | 0.30 | 0 / 0 |

**The references.** 124 are matched to census calls (06g's 102 and 06j's 22), 115 of them outside the
720. 06g's own ratio is reproduced on all 124. **V1's 12 are not scored:** they are calls of 06g's
rehearsal store R24, not of A3 v2's census, and listing them in the prompt was the prompt's error.
The user: *"(a) as recommended, please"* (log deviation 24).

### 6k.4 The predictions

| | Rule | route 1 | route 2 | route 2 literal | route 3 |
|---|---|---|---|---|---|
| **L1** | none of 06h's 17 carrying leaves trusted or left | **holds** | **holds** | **holds** | **fails** (c01) |
| **L2** | ≥ 80 % of the 142 slow leaves trusted or left | **holds** (80.3 %) | **fails** (40.1 %) | **fails** (40.1 %) | **holds** (100 %) |
| **C1** | ≥ 90 % of V8's lost calls outside the 720 converge, at each rtol | **holds** (792/801, 818/830) | **holds** (801/801, 828/830) | **holds** (794/801, 821/830) | **holds** (801/801, 829/830) |
| **C2** | no call outside the 720 that 06g converges is lost | **fails** (7, all 1e-8, `node_limited`) | **fails** (5, `node_limited`) | **fails** (53: 51 untrusted leaf, 2 `node_limited`) | **fails** (1, `node_limited`) |
| **H1** | every referenced call outside the 720 at ≤ max(1, 06g's ratio) | **holds** (worst v03 1.185, 06g 1.203) | **holds** (1.202) | **holds** (1.200) | **fails** (c01 3.935, 06g 0.0014; r56 1.492, 06g 0.0059) |
| **S1** | no call outside the 720 moves past $e_{\rm route} + e_g$ | **holds** (0) | **fails** (10 calls in 5 rows, worst 1.323) | **fails** (the same 10) | **fails** (46 calls in 22 rows, worst 1.645) |
| **K1** | every trust firing at $\Delta_1/\phi_P < 5.8$ | **fails** (89,171 of 229,338; max $1.1\times10^4$) | **fails** (82,565 of 167,281; max $3.7\times10^5$) | **fails** (88,186 of 191,623) | not scored |

A route passes as a candidate remedy if L1, C2, H1 and S1 hold, and K1 for routes 1 and 2. **None
does.** Route 1 fails only C2 and K1.

**What the failures are:**
- **C2 under routes 1, 2 and 3** is the node-limited stop: in each lost call $\sum e'$ meets the
  request while $|\sum E|$ holds the call above it. Route 1's 7 have abserr 1.00–1.08× 06g's.
- **K1 under route 1:** when a Levin parent's halves are Clenshaw–Curtis solves, $\phi_L + \phi_R$ can
  be hundreds of times $\phi_P$. So $\nu_1$ passes leaves far above the parent's noise level, though
  no value moves past both errors and no reference is worse.
- **S1 under routes 2 and 2 literal:** a leaf trusted on $r_c$ returns $Q$ uncorrected, while its
  declaration, built on $\Delta_{1c}$, leaves out the node error by which $Q$ differs from $V_P$.
  Eight of the 10 movers are single-region analytic J1, Y1 and J2 calls.
- **S1 and H1 under route 3:** each mover is carried by one depth-0 or depth-1 leaf left at
  $D \le \eta$ times the request, where 06g refined the span into 7–200 leaves. $D$ understated that
  leaf's error by $10^3$ or more. In the 720, z00 goes from 0.018 to 1,681× its error.

### 6k.5 The review

**The Mac Studio review** (`06k/review.md`) passed all seven checks:
- **scope:** nothing outside 06k's directory and runs; the copy and 06g's census unchanged; no Ray;
  nothing new in `var/datastores/`;
- **the variants and K0:** its own AST comparison, and two K0 units re-run;
- **the predictions:** verbatim and before the first number;
- **Part L:** every route's decision recomputed on five leaves (three slow, c01 and c07), the parents'
  numbers matched to 06g's census by hex;
- **Part C:** C1, C2 and S1 re-counted from the raw checkpoints by its own reader, and one recovered
  call (`g-1e-7-3-825` #0, route 1) re-run bit-equal to its census record;
- **the references:** eight ratios recomputed from each reference's source, equal to $10^{-12}$;
- **the records.**

It recorded three observations that change no verdict: S1's "rows" in the agent's records are census
units (5, 5 and 22 shard-serial rows, not 10, 10 and 44); the four `out/partC/<route>.json` carry no
header of their own; and its check 4 did not re-solve the children. The first two are the log's
deviations 29 and 30.

**On the laptop:**
- The 1,154 files copied back, and the run directories' 31 small files, match by SHA-256.
- Every verdict was re-scored by the orchestrator's own reader from the copied tables, with the same
  verdicts and numbers. L1 and L2 were scored by recomputing each route's decision from the leaf's
  numbers on all 2,046 Part L leaves. H1's 06g ratios were checked against 06g's and 06j's committed
  references.

**Issues:**
- Narrowed: `[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]`.
- Opened: none. The two the agent proposed describe variants not in the tree, and are recorded under
  the slow-leaves issue as constraints on a remedy.

## 6l. The trust yardstick with the halves' node errors signed

*Prompt 06l, a measurement. It ran on the Mac Studio on 2026-11-05, Ray-free, with no lock, no store
built and no change to the tree. The records are under [`06l/`](06l/). What is kept on the Mac
Studio is in [`06l/KEPT_ON_MAC_STUDIO.md`](06l/KEPT_ON_MAC_STUDIO.md).*

### 6l.1 Route B, the harness and Gate K0

**Route B** is a scratch variant of `AdaptiveLevin/levin_quadrature.py`,
`06l/scripts/variants/levin_quadrature_routeB.py` (`5aa6178a…`). It changes only rule (b)'s noise
clause. A checked leaf is trusted if $r < 1/4$, or if $r < 1$ and $\Delta_1 \le \nu_B$, where
$$\nu_B = \phi_P + \sum_{\rm Levin\ halves}\phi_h + \sum_{\rm CC\ halves}\phi^-_h
+ \Big|\sum_{\rm CC\ halves} E_h\Big|,$$
$\phi^-_h$ is a Clenshaw–Curtis half's `phase_err_less_node` and $E_h$ its `node_error_signed`. On a
Levin parent a Clenshaw–Curtis half contributes nothing (the user's modification, A). The agent's
and the orchestrator's AST checks both show that the variant differs from the tree only inside
`_adaptive_levin`: `_check_leaf`'s trust statement, B's firing record and one new return key,
`route_06l`. The identity variant is the tree's file byte for byte.

**The setup.** The tree was the worktree `SecondaryGWKit-lpf06l-af4c4dc` at `af4c4dc1`. Its
production code is 06g's (`1c5336e`). It was clean throughout, with `--ignored`. The store was the
certified scratch copy of A3 v2, read-only, fingerprint `0e32f24a…`, EQUAL to its certification
before and after. 06g's census (`03adcbba…`) and route 1's (`36e3dd4c…`) were unchanged.

**Gate K0 holds**, on 06k's 100 units:
- the identity variant: 100 of 100 equal to 06g's census on every key;
- route B on its 1,862 calls with no firing: all equal. B fires in 248 of 2,110 calls, and withdraws
  trust from no leaf 06g trusts.

The Mac Studio orchestrator re-ran two units under the identity variant and under B, and found them
equal.

**Gate L3 holds** on all 2,046 Part L leaves: $\nu_B \le \nu_1(1 + 10^{-12})$, the largest
$\nu_B/\nu_1$ being $1 + 2.2\times10^{-16}$, and B trusts no leaf route 1 does not.

**A failed run.** The first run, `levin-phase-floor-06l-k0partL-20261105T091942`, ended `failed`: its
capture check refused all 46 captures on one harness-script hash (`run_census.py`, 06k's edited
copy), though every capture equalled 06g's census. K0 and the draws were scored from it; the check,
slicing and probes were re-run as `levin-phase-floor-06l-partL-20261105T095407`, 48 of 48 (log
deviation 11).

### 6l.2 Part L: the leaves, and the LiouvilleGreen draws

The probes reproduce 06g's census on all 46 captures and on every leaf. Every one of 06k's 42 columns
equals 06k's committed table on all 2,046 rows.

| | 06h's carrying leaves trusted (17 distinct, 22 evaluations) | slow leaves trusted (of 142) | first population, $\Delta_1/\phi_P < 2$ (of 75) | second population (of 67) | slow leaves trusted at $\Delta_1/\phi_P \ge 5.8$ | 06g-trusted leaves whose decision changes (of 1,882) |
|---|---|---|---|---|---|---|
| route 1 (06k) | 0 | 114 | 63 | 51 | 30 | 0 |
| route B | 0 | 85 | 63 | 22 | 7 | 0 |

- **The 12 first-population leaves B does not trust** are the 12 route 1 does not trust. All are
  Clenshaw–Curtis over Clenshaw–Curtis, with $r$ 0.491–0.501, and B misses them by $\Delta_1/\nu_B$
  1.0004–1.0041. On each, $E_P$ and $E_L + E_R$ have opposite signs, so the triangle inequality of
  prompt §0.2 is tight. $\Delta_1$ exceeds $|E_P - (E_L+E_R)|$ by 0.20–0.61 %, which no floor
  declares. §0.2's guarantee holds to first order only.
- **The second population.** B trusts 22 of 67. On them $\Delta_1/\nu_B$ is 0.22–0.986, where route
  1's $\Delta_1/\nu_1$ is 0.002–0.037.
- **The orchestrator's estimate** from 06k's table was 85 trusted, 7 of them at $\Delta_1/\phi_P \ge
  5.8$. Both match; its split, 75 and 10, does not.

**The LiouvilleGreen draws** (06g's 20 seeded draws, 240 units). Every test passes under both
variants, and the identity variant equals the tree on all 4,320 Levin calls. Under B, 122 calls fire
and no convergence or honesty changes.

### 6l.3 Part C: the census under B

| | run | census wall | unit wall / group-call regions against 06g | calls at `depth_max` outside the 720 (1e-7 / 1e-8) |
|---|---|---|---|---|
| 06g | `levin-phase-floor-06g-census-20261101T114315` | 20,361 s | 1 / 1 | 966 / 996 |
| route 1 | `levin-phase-floor-06k-census-route1-20261104T103009` | 16,758 s | 0.78 / 0.78 | 14 / 16 |
| route B | `levin-phase-floor-06l-census-routeB-20261105T100126` | 18,340 s | 0.86 / 0.84 | 72 / 76 |

The census finished `done`, 18,560 of 18,560 units, exit 0. Its projection was 17,347 s. The host was
loaded (an identity run on K0 took 1.11× 06g's walls on the same units), so the region ratio is the
better measure of cost.

**Against route 1:** route 1 converges 43 calls at 1e-7 and 48 at 1e-8 outside the 720 that B does
not; B converges 6 at 1e-8 that route 1 does not (route 1's `node_limited`). No call moves by more
than $e_B + e_{\rm route\,1}$.
- B's 91 are held by 87 untrusted leaves at `depth_max`, all Clenshaw–Curtis over Clenshaw–Curtis at
  depth 20, most with $r \ge 1$. Route 1 trusted an ancestor of each and never made them.
- **A, inferred from route 1's census** (no census of A was run): of the 91, route 1 recovered 14 only
  through Levin parents with a Clenshaw–Curtis half, which A removes; 2 only through Clenshaw–Curtis
  parents; and 75 through both. So A recovers at most 77 of them.

### 6l.4 The predictions

| | Rule | route B |
|---|---|---|
| **L1** | of the 17 06h carrying leaves, B trusts none | **holds** (0) |
| **L2** | B trusts all 75 first-population slow leaves | **fails** (63; route 1 trusts the same 63) |
| **C1** | ≥ 90 % of V8's lost calls outside the 720 converge, at each rtol | **holds** (749/801, 93.5 %; 773/830, 93.1 %) |
| **C2** | every call outside the 720 that 06g converges and B does not ends `node_limited` | **holds** (4, all 1e-8, abserr 1.001–1.032× 06g's) |
| **H1** | on the 115 matched references outside the 720, $\|v_B - {\rm ref}\|/e_B \le \max(1, {\rm 06g's})$ | **holds** (115 of 115; worst v03 1.182, 06g 1.203) |
| **S1** | no call outside the 720 moves by more than $e_B + e_g$ | **holds** (0 calls, 0 rows) |
| **K1** | every trust firing on a Levin parent outside the 720 has $\Delta_1/\phi_P < 5.8$ | **holds** (9,839 firings, max 2.85) |

B passes as a candidate remedy if L1, L2, C2, H1, S1 and K1 hold. **It does not, on L2 alone.**

**L2 was wrong when it was written.** 06k's committed table already had route 1 trusting 63 of the
75, and Gate L3 makes B's trust a subset of route 1's. So no yardstick at most $\nu_1$ could pass L2.
The error is the orchestrator's (log, "Recorded by the orchestrator"). L2 does not separate B from
route 1 or A.

**Descriptive.** On Clenshaw–Curtis parents outside the 720, B fires 222,948 times; 64,869 of them are
at $\Delta_1/\phi_P \ge 5.8$, up to 862. On the Clenshaw–Curtis-over-Clenshaw–Curtis firings,
$\Delta_1 \le |E_P| + |E_L + E_R|$ on 69 %, and within 1 % of it on 92 %.

### 6l.5 The review

**The Mac Studio review** (`06l/review/review.md`) passed all seven checks:
- **scope:** nothing outside 06l's directory and runs; the copy, 06g's census and route 1's census
  unchanged; no Ray; nothing new in `var/datastores/`;
- **the variant and K0:** its own AST comparison, and two K0 units re-run under the identity variant
  and B;
- **the predictions:** verbatim and before the first number;
- **Part L:** the seven solves of six leaves re-made from the captured calls, with $\nu_B$ formed in
  exact arithmetic and every decision equal to the agent's;
- **Part C:** C1, C2, S1, K1 and the comparison with route 1 re-counted from the three raw
  checkpoints by its own reader, and one recovered call (`g-1e-8-3-825` #0) re-run under B, equal to
  its census record;
- **the references:** five ratios recomputed from each reference's source, equal to $10^{-12}$;
- **the records:** every §5.1 heading; 21 deviations, each classified once; 338 kept files checked.

It recorded two observations that change no verdict: twelve harness outputs carry no provenance
header of their own (the log's deviation 22), and the agent's final report miscounted its deviations
by class, which no record carries.

**On the laptop:**
- The 824 files copied back, and the run directories' 143 small files, match by SHA-256.
- L1, L2 and L3 were re-scored by recomputing $\nu_B$ and B's decision from each leaf's numbers on all
  2,046 Part L leaves, with no disagreement. H1 was re-scored from `h1_calls.csv`. C1, C2, S1 and K1
  agree with `out/partC/summary.json` and with the review's count from the raw checkpoints. Every
  verdict and number is the same.

**Issues:**
- Narrowed: `[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]`.
- Opened: none.

## 6m. The signed trust yardstick in the driver

*Prompt 06m: the code on the laptop (`48cf87c0`); the rehearsals and the census on the Mac Studio on
2026-11-06, through an orchestrator session there, from the worktrees `SecondaryGWKit-lpf06m-5ff8a5e`
(R25) and `SecondaryGWKit-lpf06m-38f6a82` (R26, K0 and the census). The records are under
[`06m/`](06m/). What stays on the Mac Studio is in
[`06m/KEPT_ON_MAC_STUDIO.md`](06m/KEPT_ON_MAC_STUDIO.md).*

### 6m.1 The code

Route B (§6l) in the driver. `_trust_noise_yardstick` returns
$$\nu_B = \phi_P + \sum_{\rm Levin\ halves}\phi_h
+ \Big[\text{CC parent only:}\ \sum_{\rm CC\ halves}\phi^-_h + \Big|\sum_{\rm CC\ halves}E_h\Big|\Big]$$
in 06l's arithmetic and order, and `_check_leaf` trusts a checked leaf iff $r < 1/4$, or $r < 1$ and
$\Delta_1 \le \nu_B$. Nothing else in the driver changes. The tests, the breakages and the
LiouvilleGreen draws are in
[`logs/06m-signed-yardstick-in-the-driver.md`](../../prompts/levin-phase-floor/logs/06m-signed-yardstick-in-the-driver.md),
and the calibration records in [`06m/calibration/`](06m/calibration/):
- **the commit is 06l's variant bit for bit**: on nine cells, with firings on both parent kinds,
  and on the 20 LiouvilleGreen draws, all 4,320 Levin calls;
- tests 1–5 (`AdaptiveLevin/tests/test_levin_trust_yardstick.py`, 9 tests) and breakages (i)–(v)
  caught; no existing assertion changed; AdaptiveLevin 82 → 91, the other six roots equal.

The laptop orchestrator's review passed nine checks (the orchestrator note's §A.5), with test 2
re-made on cells of its own.

### 6m.2 Rehearsals R25 and R26 (prompt 06m §4)

The agent's record is [`06m/rehearsal/verification.md`](06m/rehearsal/verification.md).
- **The runs.** R25 `levin-phase-floor-06m-r25-parent-20261106T092420` at `5ff8a5e4` (R24's
  production code) and R26 `levin-phase-floor-06m-r26-signedyardstick-20261106T093937` at
  `38f6a828` (`48cf87c0`'s code), both `done`, both fingerprinted `1b332ffa…`.
- **R25 equals R24 in every value:** the seven value tables (360,462 rows), and all 864
  `QuadSourceIntegral` rows in every value field (118,776) and counter field (27,163). The
  rehearsal is reproducible. The two runs' job names differ, so 05's classifier read every label
  difference as unclassified. All 6,012 differ only by that prefix and the stamp (the rehearsal
  log's deviation 1).
- **Outside `QuadSourceIntegral`, R26 equals R25:** the seven value tables identical, 0 differences
  unclassified, no row in one store only.
- **Inside it:**

  | | R25 | R26 |
  |---|---|---|
  | rows `total_converged` | 797 | 845 |
  | WKB Levin calls unconverged (of 3,105) | 97 | 20 |
  | rows at `WKB_Levin_max_depth` = 20 | 76 | 23 |
  | `WKB_Levin_num_regions`, summed | 134,011 | 114,826 |

  48 rows go from unconverged to converged, all at depth 20 under R25, and none goes the other way.
  Regions fall in 442 rows and rise in none; the maximum depth falls in 275 and rises in none.
  `total` is bit-identical in 413 rows, and `total_abserr` moves by at most 0.14 % in any row.

**R1 holds** on 864 rows each, none of them a stationary-point row, none with a non-finite error:

| | violations | largest $\lvert\Delta\rvert/(e_{25}+e_{26})$ |
|---|---|---|
| `total` against `total_abserr` | 0 | $4.93\times10^{-6}$ |
| `analytic_rad` against `analytic.abserr` | 0 | $6.68\times10^{-8}$ |

The readers ran on R26 (six of six exit 0, the store unchanged), and the lock was released with no
Ray process left. The stores are kept.

### 6m.3 The census: route B's census re-run at the code (prompt 06m §5)

The agent's record is [`06m/census/verification.md`](06m/census/verification.md). 06l's harness ran
with no variant installed, on 06's certified scratch copy of A3 v2, read-only. Gates M0 and M were
copied into [`06m/census/predictions.md`](06m/census/predictions.md) before the first unit ran.
- **Gate M0 holds.** `levin-phase-floor-06m-k0-20261106T101118`: all 100 of 06k's K0 units equal
  route B's census, 2,110 calls with 0 differences, among them the 248 calls in which route B fired.
- **Gate M holds.** `levin-phase-floor-06m-census-20261106T102153`, checkpoint `ea5bc3ab…`: 18,560 of
  18,560 units `done`, none in error or over budget. Every unit equals route B's census: 289,482
  calls (74,650 group, 214,832 analytic) with 0 differences, among them the 21,264 calls in which
  route B fired. The comparison is every key of every call and region record, floats by
  `float.hex`; it excludes only route B's instrument `route_06l`, timing and provenance. Of the
  excluded keys, `cache_built` lists the same producer builds in another order in 7 units.
- **So 06l's verdicts are the code's,** by identity and not re-scored (§6l.4): L1, C1, C2, H1, S1
  and K1 hold, and L2 fails as scored.

**Descriptive.** The cost:

| | census wall | unit wall | group-call regions |
|---|---|---|---|
| 06m | 18,465 s | 51,040 s | 1,993,637 |
| route B | 18,340 s | 50,495 s | 1,993,637 |
| 06g | 20,361 s | 58,535 s | 2,380,310 |

The host was loaded by system services (a load average of 25–37 at the end), so the regions, route
B's exactly and 0.838 of 06g's, are the measure of cost.

**The flag's cost.** Every unconverged call, with its `abserr` against its request
$\max(\texttt{atol}, \texttt{rtol}\,|v|)$ and its share of its unit's `total_abserr`. No analytic
call is unconverged in either census.

| census | rows | unconverged group calls (units) | within their request | `node_limited` | worst over the request | largest share |
|---|---|---|---|---|---|---|
| 06m | outside the 720 | 114 (84) | 104 | 10 | 1.048× | 4.73 % |
| 06m | in the 720 | 311 (285) | 309 | 2 | 1.004× | 53.0 % |
| 06g | outside the 720 | 1,632 (946) | 1,628 | 4 | 1.071× | 34.2 % |
| 06g | in the 720 | 679 (461) | 677 | 2 | 1.000× | 53.0 % |

Each of 06m's 104 calls within their request outside the 720 holds an untrusted leaf at
`depth_max`, and none is `node_limited`. The 10 over their request are all `node_limited`.

**Levin leaves with $\Delta_1/\phi_P > 10$** (for
`[06m-levin-floor-misses-node-rounding-far-from-the-origin]`): outside the 720, none is trusted on
the noise clause and none is returned untrusted. All 471,378 with $1/4 \le r < 1$ were refined. The
records cannot separate node rounding from resolution, so the issue is left to 07's census.

**Read only and unchanged**, hashed before and after: the scratch copy, R23's and R24's stores and
run directories, route B's census and 06g's census.

### 6m.4 The review, and the user's rulings

**The Mac Studio orchestrator** held each agent at three planned stops and checked each one with
readers of its own ([`06m/review/stop1.md`](06m/review/stop1.md),
[`stop2.md`](06m/review/stop2.md), [`stop3.md`](06m/review/stop3.md)):
- **stop 1:** R25 against R24 by its own whole-row comparison, 143,831 fields, 0 differing; R26
  outside `QuadSourceIntegral` by 05's classifier; R1 re-scored in exact rational arithmetic, with
  the agent's figures;
- **stop 2:** two K0 units in which route B fired heavily (`g-1e-7-3-34738`, 257 firings, and
  `g-1e-8-2-34906`, 81, on both parent kinds) re-run at the tree. These, and the agent's whole K0
  output, were compared with route B's census by its own comparator (`gate_m_orchestrator.py`),
  with 0 differences;
- **stop 3:** the census `done`, 18,560 of 18,560, before Gate M was scored. Gate M was re-scored
  by the same comparator over every unit, call and region record, and the flag-cost table by its own
  reader, with the agent's figures.

The rehearsal agent logged 8 deviations and the census agent 15, each classified and accepted. The
unintended drifts had no effect: a file read in two parts, a `sh` re-run, a name-only `ls` of
`var/levin-phase-floor-07*`, a broken line caught by `ast.parse` before launch, three log times, and
a descriptive script changed after its first run, its first output kept in
`06m/census/state/superseded/` and everything recomputed.

**On the laptop:** the 393 files copied back, and the K0, R25 and R26 run directories, match by
SHA-256. R1 was re-scored in exact arithmetic from `rehearsal/out/qsi_rows.csv`'s hex columns: 0 of
864 on both, largest ratios $4.93\times10^{-6}$ and $6.68\times10^{-8}$, 48 rows converged and none
lost. The flag-cost table's lines outside the 720 were re-counted exactly from
`census/out/descriptive/unconverged_outside_720_{m,06g}.csv`: every figure the same.

**The user's rulings** (the board's Decisions, **06m results**):
- `[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]` closes;
- `[06m-calls-flagged-unconverged-within-their-request]` is opened and assigned to prompt 08, with
  its question of what `total_converged` means.

## 7. The stationary-point guard

*Prompt 07: the code on the laptop (`ad732887`, and Rule A's amendment `adffa21b`, prompt §10); the
rehearsals, the census and V4's references on the Mac Studio, 2026-11-08 to 2026-11-10, through an
orchestrator session there, from the worktrees `SecondaryGWKit-lpf07-91472db` (R27 and V0's K0 run
at the parent), `SecondaryGWKit-lpf07-7460035` (R28) and `SecondaryGWKit-lpf07-e182bc7` (R29, the
census and the references). The records are under [`07/`](07/). What stays on the Mac Studio is in
[`07/KEPT_ON_MAC_STUDIO.md`](07/KEPT_ON_MAC_STUDIO.md).*

### 7.1 The code

`_adaptive_levin` locates each phase's stationary points before integrating: a 4,097-point scan of
the basis's closed-form rates, roots by sign change and nearly coalescing minima by their Airy
parameter $\lambda < \Lambda_c$. A window of phase half-width $\Phi_w$ round each is cut into
Clenshaw–Curtis pieces of at most $2\pi$, the rest goes to Levin as before, and a nodal sign-change
guard is the safety net, with the floor-limited exit barred in window pieces and guarded regions.
§1.3 counts QUADPACK's `iroff1` per window, stopping a window at six and returning its leaves
floor-limited. `QuadSourceIntegral` stores four counts per Levin record. §2's fixed rules, re-run at
rtol $10^{-9}$, set **$\Phi_w = 2\pi$ and $\Lambda_c = 4$**; all 14 real calls are honest and
converged there, z12 at 0.718 of its error (1,681 at the parent). **Rule A** (§10, `adffa21b`): a
phase whose total variation on the scan is below `SIX_PI` is not located, and is reported under
`location_skipped_phases`; §2 re-run on it is bit-identical to run 2. The tests, the breakages and
§2's records are in
[`logs/07-stationary-point-guard.md`](../../prompts/levin-phase-floor/logs/07-stationary-point-guard.md)
and [`07/calibration/`](07/calibration/): `test_levin_stationary` (16 tests with 13 (a)–(d)) and
test 11; breakages (i)–(xi) caught; AdaptiveLevin 91 → 107 and ComputeTargets 780 → 781, the other
five roots equal. The laptop orchestrator reviewed Part A in eleven checks and the amendment in five
(the orchestrator note's §A.3 and §B.6).

### 7.2 Rehearsals R27 and R28 (prompt 07 §5)

The agent's record is [`07/rehearsal/verification.md`](07/rehearsal/verification.md).
- **The runs.** R27 `levin-phase-floor-07-r27-parent-20261108T000634` at `91472dbe` (06m's code)
  and R28 `levin-phase-floor-07-r28-guard-20261108T001916` at `74600350` (`ad732887`'s code), both
  `done`, both fingerprinted `1b332ffa…`, with 06m's command line under the lock.
- **S0 holds: R27 equals R26** in the seven value tables (360,462 rows) and in all 864
  `QuadSourceIntegral` rows, every value field (118,776) and counter field (27,163) bit-identical.
  The labels differ only by the job-name prefix and the stamp, normalised in a copy as 06m did.
- **R28 against R27.** Outside `QuadSourceIntegral` the value tables are identical, 0 differences
  unclassified. Inside it, 640 rows locate nothing and are bit-identical; 224 are tabulated
  ([`qsi_rows.csv`](07/rehearsal/out/qsi_rows.csv)). A replay of those rows at R28's tree reproduced
  all 470 touched records bit for bit and gave each located point's kind and $z$: 44 `G+q+r` roots
  at $z = 10211.32$ (42) and $275.009$ (2), 400 analytic J4/Y4 roots, and 26 `q-r` calls with
  $q = r$ locating 4,097 points each, every scan sample of a rate identically zero. 17 rows gain
  convergence, none loses it; summed regions 114,826 → 227,883, almost all in the 26.
- **The `q-r` references** (the user's addition at stop 1): on three of the 26, the worst included,
  R28 is 0.179, 0 and 0.069 of its abserr and R27 0.0021, 0.0014 and 0.0006. On the worst, R28's
  verdict rests on the Gauss–Legendre sequence (agreeing to $5.9\times10^{-39}$), not on the
  reference's stated error, which QAGS sets.
- **S1 holds:** each of V1's twelve locates one root at $z = 10211.3179 \pm 9\times10^{-6}$ and is
  honest against 06g's reference, the worst 0.218 (w11).
- **S2 holds:** P1's two rows locate their points within $7.1\times10^{-9}$ and $5.6\times10^{-9}$
  (spacing 0.0041) and are 0.020 and 0.263 of their abserr from four agreeing readings
  (`levin-phase-floor-07-p1-references-20261108T103132`); R27 is $5.6\times10^5$ and
  $4.1\times10^4$ out, P1's failure reproduced.

The readers ran on R28 (six of six exit 0, the store unchanged), and the lock was released with no
Ray process left. The zero-rate case held Part B before the census and led to Rule A
(`[07-location-on-an-identically-zero-rate]`, closed).

### 7.3 Rehearsal R29, at Rule A's code (prompt 07 §10)

The agent's record is [`07/rehearsal/r29/verification.md`](07/rehearsal/r29/verification.md).
- **The run.** R29 `levin-phase-floor-07-r29-guard-rule-a-20261108T123429` at `e182bc7a`
  (`adffa21b`'s code), `done`, `1b332ffa…`, R28's command line, 9.6 min.
- **R29 against R28,** record by record over 13,177 Levin records: 13,087 bit-identical, the counts
  included; 90 changed, every one located at R28 and skipped by Rule A at R29. 86 equal R27 bit for
  bit (the 26 `q-r` calls and 60 analytic `2pt5` J4/Y4 blocks). **4 do not:** in the `2pt5` J4 and
  Y4 blocks at $(3.162\times10^5)^3$, $z = 1.329\times10^9$, and $(10^6)^3$, $z = 4.018\times10^9$,
  Rule A skips the phase while the C2 gate's estimate on the root leaf exceeds `SIX_PI`, so the root
  leaf goes to the Levin solve and the nodal guard catches its root (O9's case). Outside
  `QuadSourceIntegral` every value table is identical; the 54 rows that differ have `total` and
  `total_abserr` equal to R27's.
- **The four blocks** (the user's addition), each replayed at all three trees and referenced by
  composite Gauss–Legendre split at the root, with QAGS as a second rule:

  | block | $V$ (scan) | gate's estimate on the root leaf | R27 | R28 | R29 |
  |---|---|---|---|---|---|
  | $(3.162\times10^5)^3$ J4 | 15.113 | 19.160 | $7.4\times10^{-5}$ | $4.4\times10^{-5}$ | $1.5\times10^{-6}$ |
  | $(3.162\times10^5)^3$ Y4 | 15.113 | 19.160 | $1.6\times10^{-5}$ | $5.8\times10^{-4}$ | $3.7\times10^{-4}$ |
  | $(10^6)^3$ J4 | 15.896 | 20.196 | $1.0\times10^{-4}$ | $2.1\times10^{-4}$ | $3.1\times10^{-6}$ |
  | $(10^6)^3$ Y4 | 15.896 | 20.196 | 0 | $6.2\times10^{-4}$ | $5.1\times10^{-5}$ |

  The entries are $|v - {\rm ref}|/\text{abserr}$; every reference's stated error is at least
  1,990× below every abserr, so all three stores are honest on all four outright. R29's J4
  declarations are 19× and 11× R27's. `SIX_PI` is 18.850.
- **R29 against R27:** 692 rows untouched and bit-identical; 172 tabulated
  ([`qsi_rows_r27_r29.csv`](07/rehearsal/r29/out/qsi_rows_r27_r29.csv)); the largest move
  $7.38\times10^4$ of R27's `total_abserr`, at $(10^6)^3$, $z = 2284.25$; `total_converged`
  845 → 862, 17 rows gained and none lost. Summed regions: R27 114,826, R28 227,883, **R29 114,460**.
- **The replay** reproduced all 470 records bit for bit (384 with a nonzero count: 44 `G+q+r` roots,
  336 analytic roots, the 4 guarded blocks). **S1 and S2 hold on R29**, each call equal to R28's bit
  for bit. The readers exit 0 and leave R29 unchanged; the lock was released.

### 7.4 The census: 06m's census re-run at the code (prompt 07 §6)

The agent's record is [`07/census/verification.md`](07/census/verification.md). 06m's harness ran
from the worktree at `e182bc7a`, no variant installed, on 06's certified scratch copy of A3 v2,
read-only; the "before" is 06m's census (checkpoint `ea5bc3ab…`). The predictions were copied into
[`07/census/state/predictions.md`](07/census/state/predictions.md) after Gate V0 and before the
census, with V4's 24 calls.
- **Gate V0 holds.** (a) `git diff --stat 48cf87c0 91472dbe` touches a test module and `CLAUDE.md`,
  none of the 102 files the K0 workers loaded; (b) `levin-phase-floor-07-k0-20261108T135240`
  reproduces 06m's census on 100 of 100 K0 units at the parent (2,110 calls, 32,518 leaves, 0
  differing); (c) `g-1e-8-1-2174` run twice at $g$ is identical.
- **The census.** `levin-phase-floor-07-census-20261108T171137`: 18,560 of 18,560 units `done`,
  none in error or over budget, 22,708 s (06m 18,465 s), checkpoint `03dfe786…`.

| | Rule | Verdict | Numbers |
|---|---|---|---|
| V1 | every call that locates and guards nothing equals 06m's; so do the rows made only of them | **holds** | 284,514 calls (142,257 per rtol) and 16,104 units, `total` and `total_abserr` equal in hex |
| V2 | no returned Levin leaf holds a sign change of $\theta'$ | **holds** | 182,066 calls scanned (37,325 group calls per rtol, 107,416 analytic at `1e-7`); 0 |
| V3 | each sign change has a located root within one spacing, and each root a sign change | **holds** | 0 violations in 170,582 calls; set aside under §10, 11,484 calls with a skipped phase, 168 of them with a sign change (14 guarded) |
| V4 | honest where referenced | **fails** | 28 of 33: z00 and z12 0.718, Z3's seven $\le 0.0021$, 19 of the 24; v08 3.16, v09 2.21, v12 3.08, v17 2.38, v22 2.53 |
| V5 | no leaf at `depth_max` in a call that locates or guards | **fails, as written** | 23 `G+q+r` calls with 2–54 leaves at depth 20 (10 at `1e-7`, 13 at `1e-8`), 3 converged; 0 units over budget |

- **V4's references.** `levin-phase-floor-07-references-20261109T005328`: 74 readings by
  `tools/filon_reference.py`, about 25.6 h, all usable, on the user's subset at planned stop 4 (four
  readings on 13 calls, FCC at both resolutions on 11). Every call's readings agree, the widest
  spread 0.0039 of the tolerance. z00, z12 and Z3's seven are scored on 06g's readings.
- **V4's five failures** are each a converged `G+q+r` call, maximum depth 6–14 and no leaf at
  `depth_max`, whose one window was stopped by §1.3's `iroff1` at 6 while 4–13 of its leaves were
  still falling (`max_depth_at_stop` 5–6). 06m is 497–30,400× its abserr on the same calls
  (`[07-iroff1-window-stop-can-leave-a-call-dishonest]`).
- **The stationary-point calls before:** 06m is honest on 17 of the 33 (v00–v03, v06, v11, v16,
  v21, v23, z00 and Z3's seven) and 356–$5.2\times10^5$× out on the other 16, z12 at 1,681×.
- **V5's premise was stale** (the log's verdict, and the board's Decisions **G2 L2, reopened**):
  calls outside the stationary points had reached the cap since 06g, and in the 720, 62 of 07's 64
  unconverged group calls carry the same signature (an untrusted leaf at the cap, the error within
  the request).

**Descriptive.**

| | rows at depth 20, $g$ / 06m | in the 720 | group-call regions, $g$ / 06m | unit walls, $g$ / 06m |
|---|---|---|---|---|
| `1e-7` | 77 / 192 | 24 / 139 | 952,275 / 939,882 | 24,203 / 23,970 s |
| `1e-8` | 83 / 213 | 27 / 157 | 1,065,288 / 1,053,755 | 27,479 / 27,070 s |

- **Locations:** 2,470 calls per rtol locate a point: 720 `G+q+r` roots, 2,404 minima in 236
  lone-`G` calls (λ $1.6\times10^{-7}$–$2.3\times10^{-6}$, all converged), and 1,514 analytic roots
  (757 J4, 757 Y4). 28 analytic calls guard a leaf without locating, O9's
  (`[07-c2-gate-threshold-was-never-measured]`): J4 and Y4 in 7 rows at both rtols, $V$
  15.60–18.58, all converged; a further 154 at `1e-7` with a skipped phase and a sign change went to
  Clenshaw–Curtis unguarded.
- **§1.3's firings:** 1,157 of 2,470 windows stopped at `1e-7` and 1,195 at `1e-8`; 1,153 and 1,192
  with a leaf still falling, in calls of which 1,146 and 1,183 converged.
- **Convergence:** 262 located calls went from unconverged at 06m to converged, 15 the other way. In
  the 720, 64 group calls are unconverged (06m 311): 62 within their request, each with an
  untrusted leaf at `depth_max`, and 2 `node_limited` at most 1.0038× over. Outside the 720, 114,
  identical to 06m's. No analytic call is unconverged.
- **Totals in the 720:** 643 of 1,440 row totals move by more than 06m's `total_abserr`, the
  largest by $2.6\times10^5$ of it, at most 0.86 % relative.

**Read only and unchanged**, hashed before and after: the scratch copy and 06m's census run
directory.

### 7.5 The cross-check (beyond §6, the user's request at stop 4)

The rule ([`07/census/state/xcheck_rule_20261109.md`](07/census/state/xcheck_rule_20261109.md),
`e06a1058…`) was fixed before any result; the tables are
[`07/census/out/xcheck/report.md`](07/census/out/xcheck/report.md).
- **The cross-rtol check** on the 4,968 calls that locate or guard, 2,484 pairs, all paired:
  $r_g = |v_g(10^{-7}) - v_g(10^{-8})|/e_g(10^{-7}) \le 1$ in 2,482 pairs and $r_{06m} \le 1$ in
  2,432. The two exceptions at $g$ are `3-14501` (1.39) and `3-35006` (1.08), both converged
  `G+q+r` calls at $k = 10^5$, class (e).
- **The disagreement list,** $|v_g - v_{06m}| > \max(e_g, e_{06m})$: 843 calls, all `G+q+r`. Class
  (a), settled for 07, 31; (b) 0; **(c), undecided, 786** (396 rows; 390 at `1e-7`, 396 at
  `1e-8`); (d) 0; (e) 26. All five of V4's failures and 3-38439 are class (c).
- **The cost of referencing (c):** one capture per row, all 396 reproducing the census bit for bit;
  $4.47\times10^6$ s by FCC alone, 145 rows at 30 minutes or less.

### 7.6 The review

**The Mac Studio orchestrator** held the agents at planned stops 1, 1′, 2, 3 and 4 and checked each
with readers of its own ([`07/review/`](07/review/): `stop1.md`, `hold_before_census.md`,
`stop1p/notes.md`, `stop2.md`, `stop3.md`, `stop4.md`, `xcheck/notes.md`), then reviewed Part B in
the nine checks of the note's §B.3, **all passing** ([`07/review.md`](07/review.md)):
- `tools.store_value_diff` on R27 and R29 re-run, byte-identical to the agent's JSON (`c511b582…`);
  692 untouched rows bit-identical by its own reader, the agent's 172 tabulated rows equal in hex;
- the three fingerprints `1b332ffa…`; the 181 protected files unchanged; every lock transcript
  complete;
- V1 by its own comparator over every unit, call and region record; V2, V3 and V5 by its own scan
  reader; V4 in exact Fractions from the readings' 30-digit values, every verdict and ratio equal to
  the agent's; the cross-check recounted call by call;
- the predictions verbatim, later than V0's outputs and earlier than the census's manifest; the
  harness diff matching the census log's deviations;
- the records: the rehearsal agent's deviations 1–15 and 16–24 and the census agent's 1–40, each
  classified and accepted.

Its one observation, an mtime change on the main checkout's `.git` during the census agent's step
10 with no git state changed, has no identified cause.

### 7.7 The laptop's re-checks (2026-11-10)

By the laptop orchestrator, from the copied records and, for V4, from the two census checkpoints
read on the Mac Studio:
- **The copy.** The 4,309 files copied back and the 29 run-directory files matched the Mac Studio's
  SHA-256 lists. The 4,309 included R29's readers' extract (3,126 files), copied by mistake, which
  was then removed from the laptop's copy; it stays on the Mac Studio (`07/KEPT_ON_MAC_STUDIO.md`).
  The other 1,183 files are in [`07/`](07/) byte for byte.
- **S1,** recomputed exactly from
  [`rehearsal/out/s1_scores.json`](07/rehearsal/out/s1_scores.json): 12 of 12 honest, the worst
  0.217573 (w11), every ratio equal to the record; R29's twelve equal R28's. All twelve `ref_30`
  strings appear verbatim in 06g's committed V1
  ([`06g/references/out/scores_addendum6/scores.json`](06g/references/out/scores_addendum6/scores.json)).
- **V4,** re-scored in exact Fractions with the census values read straight from both checkpoints
  (07 `03dfe786…`, 06m `ea5bc3ab…`):

  | call | ratio, 07 | ratio, 06m | spread / tolerance |
  |---|---|---|---|
  | v00 | 0.0196667 | 0.00054827 | 0.001166 |
  | v08 | 3.1596 | 30,433.3 | 0.003882 |
  | z12 (06g's final four readings, addendum 6) | 0.7181095 | 1,681.299 | 0.0004703 |

  Each equals the agent's and the Mac Studio orchestrator's.
- **Two rehearsal rows,** read from the R27 and R29 stores (sqlite read-only, keyed by physical
  $k, q, r, z$):
  - the moved row $(10^5)^3$ at $z = 2284.251956909201$: R27 `total` `-0x1.c1a4165d3c990p-57`,
    `total_abserr` `0x1.8b3e83d833f62p-80`; R29 `-0x1.c1a4165b73c51p-57`,
    `0x1.76b24c03d0ee4p-80`; equal to
    [`rehearsal/r29/out/qsi_rows_r27_r29.csv`](07/rehearsal/r29/out/qsi_rows_r27_r29.csv);
  - an untouched row $(10^5)^3$ at $z = 49531657077.16097$, equal in both stores
    (`-0x1.65d2ee7128994p-36`, `0x1.2ea6d00a12143p-74`); and all 692 untouched rows equal in `total`
    and `total_abserr`.

### 7.8 The user's rulings

The board's Decisions **07 stop 1′**, **07 Part B stops 2–4**, **07 results** and **G2 L2,
reopened**:
- R29's four guarded blocks are findings, and the census goes ahead;
- V4 is stratified over all eight $k$; its references are FCC at both resolutions on all 24, with
  QAWO where projected at 30 minutes or less;
- the cross-check is run, and a sample of references for its undecided calls chosen later; the 786
  are attributed to 06m's errors for the time being, on V4's evidence;
- `[06-levin-accepts-a-region-across-a-stationary-point]` closes, on V2;
- `[07-iroff1-window-stop-can-leave-a-call-dishonest]` is opened, and with O9 of
  `[07-c2-gate-threshold-was-never-measured]` assigned to prompt 07a;
- V5 is scored fails as written, and G2's L2 is reopened as one question for 08, with the depth-cap
  experiment.

## 7a. The window's early stop, and the phase variation the C2 gate routes on

*Prompt 07a: Part A's measurement on the Mac Studio at 07's code (`f93aafd0`), 2026-11-10 to 2026-11-12; the code
on the laptop (`1ec734d7`, amended at its stop by prompt §10); R30, the census and two references on the Mac Studio,
2026-11-12, through an orchestrator session there, from the worktree `SecondaryGWKit-lpf07a-4bf50d3` at Part C's
dispatch SHA `4bf50d34`. The records are under [`07a/`](07a/). What stays on the Mac Studio is in
[`07a/KEPT_ON_MAC_STUDIO.md`](07a/KEPT_ON_MAC_STUDIO.md).*

### 7a.1 Part A and the code

**Part A** replayed V4's 25 captures, the cross-check's two pairs and the 396 class-(c) captures at 07's code and at
seven variants of the window's stop ([`07a/measurement/`](07a/measurement/)). Every replay at 07's code reproduces
07's census, 430 of 430. No variant moves V4's five failures. Their whole excess is in one Levin leaf beside the
window, its true error 2.66–7.44× its $e'$ (`[07a-levin-leaf-beside-a-window-understates-its-error]`). The stop is
made `dqage`'s count defensively, on the user's word.

**The code** ([`logs/07a-window-stop-and-phase-variation.md`](../../prompts/levin-phase-floor/logs/07a-window-stop-and-phase-variation.md),
[`07a/code/`](07a/code/)):
- **§1.1 (O9).** A phase is located unless its rate is zero at every finite scan sample. The C2 gate, the LU choice
  and `phase_span` take $V = |\theta(b) - \theta(a)|$ from the raw phase where $\theta'$ has no strict sign change on
  the region's nodes, and the node-partition sum where it has.
- **§1.2.** A window's bisections are counted as `dqage` counts `iroff1`: the skip on dqk21's resasc, raw error
  estimates, and the value test at $\min(10^{-5}, {\rm rtol})$. It is bit-identical to Part A's variant (d) on eight
  window problems. `converged` is unchanged by a stop.
- **§10.** LiouvilleGreen's raw-phase test is narrowed to its purpose, as
  `test_the_raw_phase_enters_no_value_or_error` ($\theta + C$, $C = 10^6 + 0.5$).
- The seven roots 116, 781, 39, 156 (1 skipped), 280, 127 and 64; breakages (i)–(x) caught; z12 and v08 replayed at
  the commit bit-identical to 07's census.

### 7a.2 Rehearsal R30 against R29 (prompt 07a §5, Mac Studio, 2026-11-12)

Records: [`07a/rehearsal/`](07a/rehearsal/). Log: [`07a/rehearsal/log.md`](07a/rehearsal/log.md).

**The tree.** `SecondaryGWKit-lpf07a-4bf50d3`, detached at Part C's dispatch SHA `4bf50d34`. Its code is the code commit
`1ec734d7`, whose parent is `dadd63a0`. The main checkout stayed at `28ebaf07`, and nothing was written in either tree.

**R30.** Run `levin-phase-floor-07a-r30-07a-20261112T113806`, on host mps026298.
- Launched 11:38:06Z: driver pid 75161, `sh` pid 75153, Ray address `local`, `/tmp/ray-sgk`, 6 cpus.
- Finished `done` with exit 0 at 11:47:48Z, about 9.7 min.
- Fingerprint `1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`, taken at 4bf50d34 with `git_dirty`
  false. Its `classes` equal R29's.
- Store primary `e5f8b443…`; see [`KEPT_ON_MAC_STUDIO.txt`](07a/rehearsal/KEPT_ON_MAC_STUDIO.txt).
- Records: [`out/r30_end_check.txt`](07a/rehearsal/out/r30_end_check.txt) and
  [`out/r30_status.json`](07a/rehearsal/out/r30_status.json).

| Check (prompt 07a §5) | Measured | Verdict |
|---|---|---|
| S0′: `git diff --stat e182bc7a dadd63a0 -- . ':!docs' ':!prompts'` lists nothing the build imports ([`out/00-gate.txt`](07a/rehearsal/out/00-gate.txt)) | `CLAUDE.md` only | **holds** |
| R30 gives `1b332ffa…` | `1b332ffa…`; `classes` equal R29's | **holds** |
| Outside `QuadSourceIntegral`: every value table identical; every other difference one of the four volatile kinds; no row in one store only ([`out/classify_non_qsi_r29_r30_labels_normalised.txt`](07a/rehearsal/out/classify_non_qsi_r29_r30_labels_normalised.txt)) | 360,462 value-table rows identical; 0 unclassified; differences are timing, `label` (job-name prefix normalised in a copy), `parents_digest` 291 and `rho_reuse` 19 | **holds** |
| Inside it, every moved row tabulated ([`out/qsi_tabulation_r29_r30.txt`](07a/rehearsal/out/qsi_tabulation_r29_r30.txt), [`out/qsi_rows_r29_r30.csv`](07a/rehearsal/out/qsi_rows_r29_r30.csv), [`out/qsi_records_r29_r30.csv`](07a/rehearsal/out/qsi_records_r29_r30.csv), [`out/qsi_summary_r29_r30.txt`](07a/rehearsal/out/qsi_summary_r29_r30.txt)) | 380 of 864 rows moved: `total` in 25, `total_abserr` in 60, `analytic_rad` in 168. Largest \|Δtotal\| is 0.0470 of R29's abserr and 0.0745 of R30's. `total_converged` changes: 0 each way | tabulated |
| S3: \|t30 − t29\| ≤ e29 + e30 on every row with finite abserr in both, evaluated exactly ([`out/s3_scores.txt`](07a/rehearsal/out/s3_scores.txt)) | 864 scored; 0 violations; largest 0.0288 | **holds** |
| S1: V1's twelve locate z ≈ 10211 and are honest against 06g's references ([`out/s1_scores.txt`](07a/rehearsal/out/s1_scores.txt)) | 12 of 12 locate a root at z 10211.31789, within 8.5e-6 (spacing ≥ 31); 12 of 12 honest, largest 0.2176 (w11). Equal to R29 bit for bit | **holds** |
| S2: P1's two rows locate within one spacing and are honest against `p1_references` ([`out/s2_scores.txt`](07a/rehearsal/out/s2_scores.txt)) | \|x − x_s\| 7.1e-9 and 5.6e-9 against 4.1e-3; ratios 0.0202 and 0.263. Equal to R28 and R29 | **holds** |
| S4: R29's four guarded 2pt5 J4/Y4 blocks each locate their root, guard no leaf, and are honest against R29's block references ([`out/block_scores.txt`](07a/rehearsal/out/block_scores.txt)) | 4 of 4 locate one root at the reference root, bit for bit; 0 guarded; ratios 4.37e-5, 5.81e-4, 2.06e-4 and 6.17e-4; reference errors ≤ 5.0e-4 of abserr30. Equal to R28's values bit for bit | **holds** |
| The readers on R30: exit 0, store byte-identical ([`out/readers_check.txt`](07a/rehearsal/out/readers_check.txt)) | 6 of 6 exit 0; R30 identical before and after | **holds** |
| The lock released; `ray-processes` lists nothing ([`state/lock.log`](07a/rehearsal/state/lock.log)) | released; free; nothing listed | **holds** |
| R29 and R30 kept; R29 unchanged ([`state/stores_sha256_final.txt`](07a/rehearsal/state/stores_sha256_final.txt)) | R29 equal to 07's `r29/KEPT_ON_MAC_STUDIO.txt`; R30 equal to its post-build hashes | **holds** |

**The replay behind S1, S2 and S4** ([`out/replay_check.txt`](07a/rehearsal/out/replay_check.txt),
[`out/blockcheck.txt`](07a/rehearsal/out/blockcheck.txt)).
- R29's capture harness was run at h, Ray-free and under the lock.
- The rows: 223 in all, covering 202 located rows, P1, the w rows, the block rows, and the rows of the 49 records whose
  abserr moved with no change to value, regions or location.
- **493 of 493 records reproduce R30 bit for bit.** Every one of the 223 workers had Ray uninitialised.
- Each located record holds exactly one root: 44 group (G+q+r), 200 J4 and 200 Y4 at 2pt5. None is guarded.
- The 4 S4 block calls reproduce R30 in pass 1 and pass 2.
- Their captures are not byte-identical to R29's. They differ only in the unit id, the tree tag and the call's own
  result ([`out/capture_compare.txt`](07a/rehearsal/out/capture_compare.txt)). Their integrands equal R29's bit for bit
  at 1001 points, with equal `x_span` and `kw`.
- The trust reading of `issues.md` item 1 is in [`out/trust_reading.txt`](07a/rehearsal/out/trust_reading.txt).

**Float values in hex** (from [`out/block_scores.txt`](07a/rehearsal/out/block_scores.txt)):

| Block | value30 | abserr30 | reference | regions |
|---|---|---|---|---|
| (3.162e5)³, z 1.329e9, J4 | `-0x1.9017c8e4681f6p-30` | `0x1.65dacd1543ce8p-66` | `-0x1.9017c8e4681f2p-30` | 14 |
| (3.162e5)³, z 1.329e9, Y4 | `0x1.2018ed31b447ep-27` | `0x1.78af331f037f8p-66` | `0x1.2018ed31b4477p-27` | 4 |
| (1e6)³, z 4.018e9, J4 | `-0x1.e6f859d2f7c72p-33` | `0x1.ff3cae87aca98p-69` | `-0x1.e6f859d2f7c57p-33` | 6 |
| (1e6)³, z 4.018e9, Y4 | `0x1.9714e016a7982p-30` | `0x1.faa21d2682f6bp-69` | `0x1.9714e016a7978p-30` | 13 |

### 7a.3 The census: 07's census re-run at the code (prompt 07a §6)

On the Mac Studio (mps026298), 2026-11-12, by Part C's census agent. The log is
[`07a/census/log.md`](07a/census/log.md).
- **Tree and store:** the census ran from the worktree `SecondaryGWKit-lpf07a-4bf50d3`, at Part C's dispatch SHA
  `4bf50d34`, code `1ec734d7`'s (`AdaptiveLevin/levin_quadrature.py` `4ea1948b…`).
  - Gate W0's K0 run ran in the same tree with the parent's module (`dadd63a0`'s, `4e5da371…`, byte-identical to 07's
    census tree `e182bc7a`'s) installed in place of h's by `variant_loader.py`.
  - Both read 06's certified scratch copy of A3 v2, read-only.
- **Constraints:** Ray-free, no lock, no store built, nothing written in a tree.

#### The Gate and the inputs

Commands and outputs are `07a/census/out/cmd/00`–`10`.
- **The harness:** 07's census `scripts/`, byte-identical to the copy that ran on the Mac Studio (`out/cmd/00`).
- **The trees:** h is clean with `--ignored`. The main checkout is at `28ebaf07`, clean.
  - `git diff --stat e182bc7a dadd63a0` (outside docs and prompts) lists `CLAUDE.md` only.
  - `1ec734d7..4bf50d34` lists nothing.
- **The parent's module** (`out/cmd/08`): `git show dadd63a0` gives `4e5da371…`, blob `9ea30e2b…`, equal at `e182bc7a`.
- **The LiouvilleGreen modules:** AST-equal without docstrings between `dadd63a0` and h
  ([`07a/census/out/w0/w0a_ast_lg.txt`](07a/census/out/w0/w0a_ast_lg.txt)).
- **The registry:** 74 runs, all finished.
- **The scratch copy:** EQUAL to `copy_files_certified.txt`, and OK against 06e's after-hashes.
- **07's census:** 150 of 150 files equal its `KEPT_ON_MAC_STUDIO.txt`, checkpoint `03dfe786…`. Its 850 working-record files
  are hashed ([`07a/census/out/runs_hashed_before.txt`](07a/census/out/runs_hashed_before.txt)).

#### The harness

07's census `scripts/`, copied, changed where marked "prompt 07a" (diff:
[`07a/census/out/scripts_diff_at_end.txt`](07a/census/out/scripts_diff_at_end.txt)).
- **The tree:** h, with the parent as a variant.
- **The diagnostics `route_07a`:** every subregion solve of every Levin call, with:
  - h's V and 07's estimate on the same nodes;
  - the C2 route and LU choice under each;
  - the solve's role (own, trust-check quarter, comparison half, fallback half);
  - the node-partition sum;
  - Clenshaw–Curtis regions with a half sent to Levin.
- **The comparison:** 07's diff, with 07a's keys set aside. Each differing path is put in a category (`call`, `location`,
  `harness`).
- **V4's re-scoring:** on 07's readings.

#### Gate W0 — holds

- **(1)** The K0 workers loaded no file that S0′'s diff lists. Of the parent→h diff they loaded only the two AST-equal
  LiouvilleGreen modules, and never h's `levin_quadrature.py`
  ([`07a/census/out/w0/w0a_imports.txt`](07a/census/out/w0/w0a_imports.txt)).
- **(2)** Run `levin-phase-floor-07a-k0-20261112T130135`: 100 of 100 K0 units at the parent equal 07's census bit for bit.
  That is 2,110 calls and 32,956 leaves ([`07a/census/out/k0/compare_w0b.json`](07a/census/out/k0/compare_w0b.json)).
- **(3)** `h-1e-8-1-2174` (a window) and `h-1e-7-1-11214` (an own C2 route change), diagnostics on and off: identical
  ([`07a/census/out/w0c3/compare_instr.json`](07a/census/out/w0c3/compare_instr.json)).
- **(4)** `h-1e-8-1-2174` twice: identical ([`07a/census/out/w0c4/compare_det.json`](07a/census/out/w0c4/compare_det.json)).

#### The predictions and the rulings

- [`07a/census/state/predictions.md`](07a/census/state/predictions.md), written 2026-11-12T13:16:44Z, after W0 and before the
  launch, SHA-256 `3ec7b53d…`.
- The user's rulings at STOP 2 (Q1: reading A; Q2: the call's outputs) are in
  [`07a/census/state/ruling_stop2.md`](07a/census/state/ruling_stop2.md).

#### The census

Run `levin-phase-floor-07a-census-20261112T132744`: `done`, 18,560 of 18,560, exit 0, 0 errors, 0 over budget.
- Wall 23,284 s against a projection of 23,353 s. Checkpoint `461df2ec…`.
- All 16 workers used `4ea1948b…`, with no variant and no Ray.

#### W1–W7

[`07a/census/out/scores/summary.json`](07a/census/out/scores/summary.json),
[`07a/census/out/stop3/compare_census_calls.json`](07a/census/out/stop3/compare_census_calls.json),
[`07a/census/out/scores/w4_report.md`](07a/census/out/scores/w4_report.md),
[`07a/census/out/xcheck/`](07a/census/out/xcheck/).
- **W1 holds** (reading A; the call's outputs):
  - 258,824 untouched calls, 0 differing in the call's outputs;
  - 13,382 differ only in the skipped-phase record;
  - 9,726 rows made only of untouched calls have `total` and `total_abserr` equal.
- **W2 holds:** 0 Levin leaves listed.
- **W3 holds:** 0 violations. The 784 skipped phases are all `zero_rate`.
- **W4 fails, as predicted:** v08 3.16, v09 2.21, v12 3.08, v17 2.38, v22 2.53. All 33 calls are bit-identical to 07's.
- **W5 holds** (gated solves, by the user's ruling, [`07a/census/state/ruling_w5.md`](07a/census/state/ruling_w5.md)):
  0 node-partition sums, 0 Clenshaw–Curtis regions with a Levin half, 0 guarded regions.
  - Descriptive: 18,236 forced solves took the node-partition sum, within the root-located calls (4,416 of 4,804).
- **W6 fails, as predicted:** `3-14501` r_g 1.39 and `3-35006` r_g 1.08. The other 2,482 pairs are ≤ 1.
- **W7 fails:** 25 lone-`G` minima-window calls at 1e-8 move by 0.0066–0.145 of abserr_07, beyond 1e-5. At 1e-7 the largest
  move is 1.80e-7.

#### The user's references (findings, not W verdicts)

On the user's word at the W5 stop: rows `3-678` and `1-34599`, group calls 2 and 3, at 1e-7 and 1e-8, by 07's V4 method. The
results are in [`07a/census/out/refs/report.md`](07a/census/out/refs/report.md).
- **The captures:**
  - 8 of 8 h captures reproduce 07a's census bit for bit;
  - 8 of 8 captures with the parent's module reproduce 07's census;
  - the integrands are equal by bit pattern between the two captures and across the rtols.
- **The run:** `levin-phase-floor-07a-references-20261112T203555`: 16 of 16 readings, all usable. FCC r2 is the reference.
- **The stated error** (the readings' spread) is 1.3e-6 (`1-34599`) and 9.2e-8 (`3-678`) of the smaller abserr, so every call
  is scored.
- **`1-34599`:** h honest at 0.020 (1e-7) and 0.015 (1e-8) of its abserr; 07 not honest, at 4.03.
- **`3-678`:** h honest at 0.491 of its abserr, which is 11× smaller than 07's; 07 at 0.135.

#### After

- **The scratch copy:** EQUAL to its certification after the census and at the end, and equal to its before
  (`out/cmd/41`–`43`, `60`–`62`).
- **07's census:** all 1,000 files (run directory and working records) equal before, after the census and at the end
  (`out/cmd/44`–`45`, `63`–`64`).
- **After the references run:** the scratch copy is again EQUAL to its certification, and 07's census is equal to its before (`out/cmd/83`–`87`).
- **Trees:** h is clean with `--ignored`; the main checkout is clean at `28ebaf07`.
- **The registry:** 77 runs, all finished.

### 7a.4 The review

**The Mac Studio orchestrator** held the agents at planned stops 1, 2 and 3 and at scoring on W5's wording, and checked
each with readers of its own ([`07a/review/`](07a/review/): `stop1/`, `stop2/`, `stop3/` and `final/`, each with its
notes). It then reviewed Part C in the note's §C.2 checks, **all passing** ([`07a/review/review.md`](07a/review/review.md)):
- scope: 13,596 protected files unchanged by hash at each stop and at the end; the worktree clean with `--ignored`;
- the runs: 77 in the registry, all finished; R30's fingerprint re-run, `1b332ffa…`;
- `tools.store_value_diff` on R29 and R30 re-run, byte-identical to the agent's JSON (`f6de2ef1…`); S3 and S4 by its
  own readers;
- W0–W7 re-scored from the two checkpoints (07 `03dfe786…`, 07a `461df2ec…`) through its own indices, every line
  checked by SHA-256: every verdict and figure equal to the agents';
- the references, re-scored: equal to the census agent's;
- the predictions verbatim, later than W0's outputs and earlier than the census's manifest; the harness diff matching
  the census log's deviations;
- the records: the rehearsal agent's 21 deviations and the census agent's 29, each classified and accepted.

It did not re-check the route-change tallies by solve role, the aux_only abserr ratios, the disagreement list
against 06m, or the references' projection. One slip of its own: two fingerprint attempts ran with the cwd in the
main checkout, whose code refused the store's schema; they read and wrote nothing.

### 7a.5 The laptop's re-checks (2026-11-13)

By the laptop orchestrator, from the copied records, against committed records the agents did not write:
- **The copy.** The copy-back list was made on the Mac Studio first: 781 record files into the laptop's
  `var/levin-phase-floor-07a/` and 15 run-directory files into `var/runs/`, all matching the Mac Studio's SHA-256. The
  3,219 files left out agree with the agents' `KEPT_ON_MAC_STUDIO.txt` lists. The 781 are in [`07a/`](07a/) byte for
  byte.
- **W4,** from the census's W4 scores against 07's committed census: z12, v08 and v12 equal 07's values bit for bit,
  at 0.7181, 3.16 and 3.08.
- **S1,** w03, w07 and w11 at 0.0726277, 0.00297081 and 0.217573. Their `ref_30` strings are identical to 06g's
  committed stage-3 `scores.json` entries, found by `wid`.
- **Two rehearsal rows,** read from the copied tables:
  - an untouched row, $k = 10^5$, $z = 250$: R29 and R30 equal in hex, and R29 equal to 07's committed R29;
  - the most-moved row, $k = 3.162\times10^5$, $z = 1.918\times10^8$: $|\Delta|$ 0.04703 of R29's abserr and 0.02883
    of the two abserrs summed, R29 equal to 07's committed R29.

### 7a.6 The user's rulings

The board's Decisions **07a Part C**:
- W1 on reading A, every solve counted, and "bit for bit" on the call's outputs; W5 on gated solves; references for
  `1-34599` and `3-678`;
- `[07-iroff1-window-stop-can-leave-a-call-dishonest]` stays open, narrowed to W7's 25 calls;
- `[07-c2-gate-threshold-was-never-measured]` loses O9 and gains the census's route changes and `1-34599`;
- `[07a-trust-check-auxiliary-route-moves-the-declared-error]` is opened;
- `[07a-levin-leaf-beside-a-window-understates-its-error]` stands, W4 and W6 reproduced;
- R29 and R30 are kept, with 07's and 07a's census run directories and A3 v2's scratch copy.

## 7b. The Levin leaf beside a window, and how honest the census is

*Prompt 07b: Part A's measurement and its extension on the Mac Studio at 07a's code (`436ed5d4`), 2026-11-13 to
2026-11-16; the code on the laptop (`5e19c4b6`, variant (h), resumed at its stop on prompt §10); R31, the census and
the references for R31's seven records on the Mac Studio, 2026-11-16 to 2026-11-18, through an orchestrator session
there, from the worktree `SecondaryGWKit-lpf07b-0a103b5` at Part C's dispatch SHA `0a103b5a`. The records are under
[`07b/`](07b/). What stays on the Mac Studio is in [`07b/KEPT_ON_MAC_STUDIO.md`](07b/KEPT_ON_MAC_STUDIO.md).*

### 7b.1 Part A and the code

**Part A** ([`07b/measurement/`](07b/measurement/), its log [`07b/measurement/log.md`](07b/measurement/log.md))
replayed 187 census calls at 07a's code: V4's 25, R1 (30 class-(c) rows, both rtols), R2 (30 calls drawn at random
from the census, both rtols), R3 (targeted calls for W7, auxiliary routes, own route changes and the pairs), item 3 and
the pairs. Every replay reproduces 07a's census, 187 of 187. References were read for each by `tools.filon_reference`.
- **The mechanism:** a trusted Levin leaf carries an error common to itself, its halves and its quarters, which the
  trust check cannot see. Beside a window (v08, v12, v17) the depth-0 leaf's first spacing is 285–1010 rate lengths
  at the edge. Away from windows the leaf spans a wide range of $|\theta'|$: every dishonest scored leaf spans an
  end-to-end ratio of at least 49.
- **Honesty at 07a's code:** R1 9 of 30 rows converged and dishonest at both rtols (1.19–10.8); R2 none in 30
  (largest 0.805).
- **The extension (§2.7)** scored the candidate fixes against the tree's 32 converged-and-dishonest calls on the 187.
  Three leave none dishonest; the user chose **(h)** (3 unconverged, 1.89× the regions), and the chase it leaves was
  opened as `[07b-rate-range-rule-chases-noise-leaves-beyond-the-window-stop]`.

**The code** ([`logs/07b-levin-leaf-beside-a-window.md`](../../prompts/levin-phase-floor/logs/07b-levin-leaf-beside-a-window.md),
[`07b/code/`](07b/code/)): `_leaf_rate_rule` in `AdaptiveLevin/levin_quadrature.py`, applied after the trust test to a
non-direct Levin leaf.
- **The edge rule:** at a window edge, refused if $|\theta'|$ at the edge node and its grid neighbour differ by more
  than `_LEVIN_EDGE_RATE_RATIO_MAX = 2.0`.
- **The range rule:** touching no window, refused if $|\theta'|$ ranges more than `_LEVIN_LEAF_RATE_RANGE_MAX = 10.0`
  over its nodes.
- `converged` is unchanged; the result gains `num_edge_rule_refusals` and `num_range_rule_refusals`.
- Equal to (h) bit for bit on 22 test calls, the stop's five rungs and 4,320 LiouvilleGreen draw calls. 13 new tests;
  breakages (i)–(vi) caught. The seven roots 129, 781, 39, 156 (1 skipped), 280, 127 and 64.
- **The LiouvilleGreen draws:** no test newly failing; 509 untouched calls bit-identical; the range rule acts in 3,811
  of 4,320 calls and the edge rule in none; no `converged` change; regions 1.92×.

### 7b.2 Rehearsal R31 against R30 (prompt 07b §5, Mac Studio, 2026-11-16)

Records: [`07b/rehearsal/`](07b/rehearsal/). Log: [`07b/rehearsal/log.md`](07b/rehearsal/log.md).

**The tree.** `SecondaryGWKit-lpf07b-0a103b5`, detached at Part C's dispatch SHA `0a103b5a`. Its code is the code commit
`5e19c4b6`, variant (h), whose parent is `7b82a0cd`. The main checkout stayed at `28ebaf07`, and nothing was written in
either tree.

**R31.** Run `levin-phase-floor-07b-r31-07b-20261116T191849`, on host mps026298.
- Launched 19:18:48Z: driver pid 10624, `sh` pid 10620, Ray address `local`, `/tmp/ray-sgk`, 6 cpus.
- Finished `done`, exit 0, at 19:32:27Z: about 13.6 min, against R30's 9.7. `QuadSourceIntegral`'s stage took 1.52×.
- Fingerprint `1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`, taken at `0a103b5a` with `git_dirty`
  false.
  - Re-derived read-only by `runregistrykit store fingerprint`.
  - Its `classes` equal R30's.
- Store primary `5981563b…`; see [`KEPT_ON_MAC_STUDIO.txt`](07b/rehearsal/KEPT_ON_MAC_STUDIO.txt).
- Records: [`out/r31_end_check.txt`](07b/rehearsal/out/r31_end_check.txt),
  [`out/r31_status.json`](07b/rehearsal/out/r31_status.json) and
  [`out/r31_fingerprint_own.txt`](07b/rehearsal/out/r31_fingerprint_own.txt).

| Check (prompt 07b §5) | Measured | Verdict |
|---|---|---|
| S0′: `git diff --stat 1ec734d7 7b82a0cd -- . ':!docs' ':!prompts'` lists only `CLAUDE.md` and 89c368f2's four files, each AST-equal with docstrings removed ([`out/s0prime.json`](07b/rehearsal/out/s0prime.json), [`out/00-gate.txt`](07b/rehearsal/out/00-gate.txt)) | those five; the four AST-equal | **holds** |
| R31 gives `1b332ffa…` | `1b332ffa…` twice; `classes` equal R30's | **holds** |
| Outside `QuadSourceIntegral`: every value table identical; every other difference one of the four volatile kinds; no row in one store only ([`out/classify_non_qsi_r30_r31_labels_normalised.txt`](07b/rehearsal/out/classify_non_qsi_r30_r31_labels_normalised.txt)) | 360,462 value-table rows identical; 0 unclassified; differences are timing, `label` (job-name prefix normalised in a copy), `parents_digest` 291 and `rho_reuse` 23 | **holds** |
| Inside it, every moved row tabulated, with the `total_converged` changes each way ([`out/qsi_tabulation_r30_r31.txt`](07b/rehearsal/out/qsi_tabulation_r30_r31.txt), [`out/qsi_rows_r30_r31.csv`](07b/rehearsal/out/qsi_rows_r30_r31.csv), `out/qsi_records_r30_r31.csv` (kept on the Mac Studio), [`out/qsi_summary_r30_r31.txt`](07b/rehearsal/out/qsi_summary_r30_r31.txt)) | 569 of 864 rows moved: `total` in 379, `total_abserr` in 386, `analytic_rad` in 548. Largest \|Δtotal\| is 0.278 of R30's abserr. Regions 114,245 → 152,117. `total_converged`: 0 up, 1 down | tabulated |
| S3: \|t31 − t30\| ≤ e30 + e31 on every row with finite abserr in both, evaluated exactly ([`out/s3_scores.txt`](07b/rehearsal/out/s3_scores.txt)) | 864 scored; 0 violations; largest 0.128 | **holds** |
| S1: V1's twelve locate z ≈ 10211 and are honest against 06g's references ([`out/s1_scores.txt`](07b/rehearsal/out/s1_scores.txt)) | 12 of 12 locate (within 8.5e-6; spacing ≥ 31); 12 of 12 honest, largest 0.0670 (w06); 6 equal R30, 6 moved (range refusals) and more accurate | **holds** |
| S2: P1's two rows locate within one spacing and are honest against `p1_references` ([`out/s2_scores.txt`](07b/rehearsal/out/s2_scores.txt)) | \|x − x_s\| 7.1e-9 and 5.6e-9 against 4.1e-3; ratios 0.0202 (= R30) and 0.111 (R30 0.263) | **holds** |
| S4: R29's four guarded 2pt5 J4/Y4 blocks each locate their root, guard no leaf, and are honest against R29's block references ([`out/block_scores.txt`](07b/rehearsal/out/block_scores.txt)) | 4 of 4 locate one root at the reference root, bit for bit; 0 guarded; ratios 4.37e-5, 5.81e-4, 2.06e-4 and 6.17e-4; each equal to R30 and R28 bit for bit | **holds** |
| The readers on R31: exit 0, store byte-identical ([`out/readers_check.txt`](07b/rehearsal/out/readers_check.txt)) | 6 of 6 exit 0; R31 identical before and after | **holds** |
| The lock released; `ray-processes` lists nothing ([`state/lock.log`](07b/rehearsal/state/lock.log)) | released 20:04:53Z; free; nothing listed | **holds** |
| R30 and R31 kept; R29 and R30 unchanged ([`state/stores_sha256_final.txt`](07b/rehearsal/state/stores_sha256_final.txt)) | R29 and R30 equal to their KEPT hashes; R31 equal to its post-build hashes | **holds** |

**The replay behind S1, S2 and S4, and the refusals** ([`out/cmd/r31-replay/`](07b/rehearsal/out/cmd/r31-replay/),
[`out/replay_calls.checks.json`](07b/rehearsal/out/replay_calls.checks.json),
[`out/blocks.json`](07b/rehearsal/out/blocks.json)).
- R30's capture harness was run at the tree, Ray-free, under the lock, as the registered run
  `levin-phase-floor-07b-r31-replay-20261116T195034`.
- 208 rows: the 202 located rows, P1, the w rows, the block rows, and the 8 records of interest.
- **452 of 452 records reproduce R31 bit for bit.**
- **The refusals over the 4,295 replayed calls:**
  - range rule: 591 in 373 of 967 group calls, and 6,733 in 2,667 of 3,328 analytic calls;
  - edge rule: none.
- No row is beyond S3's bound, so §9.5's addition names none.

**Which store understates** (the user's word at stop 1; descriptive, not scored against any rule;
[`out/refs/understates.txt`](07b/rehearsal/out/refs/understates.txt)).
- **The records:** the 7 group records whose \|v31 − v30\| exceeds e30 + e31.
- **The captures** were made from R31 ([`out/refcap.json`](07b/rehearsal/out/refcap.json)). Each reproduces R31 at the tree
  and R30 at 07a's module bit for bit ([`out/refs/refcap_replay_h.json`](07b/rehearsal/out/refs/refcap_replay_h.json),
  [`out/refs/refcap_replay_a07.json`](07b/rehearsal/out/refs/refcap_replay_a07.json)).
- **The readings:** read by `tools/filon_reference.py` (`d37e633b`), four readings each (run
  `levin-phase-floor-07b-r31-refs-20261116T201120`, 15 min).
- **The rule** was fixed in [`state/refs_plan_r31.md`](07b/rehearsal/state/refs_plan_r31.md) before any reading.

| Record (k, q, r; z) | label | ref (FCC r2) | R30 v / e → \|v−ref\|/e | R31 v / e → \|v−ref\|/e | s / min(e) | answer |
|---|---|---|---|---|---|---|
| (1e6, 1e5, 1e6; 329.64) | G−q+r | `0x1.5632c898e5fb4p-82` | `0x1.5632cafb0fb4cp-82` / `0x1.494e3de357011p-111` → **59.29** | `0x1.5632c89648947p-82` / `0x1.d79fe909f16f2p-106` → 0.0055 | 5.9e-4 | R30 understates |
| (3.162e5, 1e5, 3.162e5; 996.42) | G−q−r | `0x1.23787817e63bap-78` | `0x1.23787936ea1b6p-78` / `0x1.01f48d18f2a15p-107` → **35.60** | `0x1.2378781644174p-78` / `0x1.d1ff6e16c79edp-103` → 0.0070 | 7.7e-5 | R30 understates |
| (3.162e5, 1e5, 3.162e5; 6.945e6) | G−q−r | `0x1.713988d6e71e3p-78` | `0x1.71398a46846f0p-78` / `0x1.3f94350ebc856p-105` → **9.20** | `0x1.7139887db5cfep-78` / `0x1.2ae23c1b2f3d1p-102` → 0.298 | 4.4e-5 | R30 understates |
| (1e6, 3.162e5, 1e6; 1.918e8) | G−q−r | `0x1.1fa14d5bf27f8p-83` | `0x1.1fa14e8a6665dp-83` / `0x1.ae9ef5b803440p-110` → **5.62** | `0x1.1fa14d5ef3244p-83` / `0x1.8fe6aae4f450bp-108` → 0.0150 | 3.5e-5 | R30 understates |
| (1e6, 1e6, 1e6; 36286.8) | G−q−r | `-0x1.2842349c30c56p-88` | `-0x1.28423f2458f0ep-88` / `0x1.35355dc8dcb99p-111` → **4.36** | `-0x1.284234a1dbe00p-88` / `0x1.1c1352bde5bcfp-110` → 0.0050 | 2.2e-5 | R30 understates |
| (1e6, 1e6, 1e6; 331553) | G−q−r | `-0x1.96e8eccadfe18p-87` | `-0x1.96e8e80d54444p-87` / `0x1.39d49df69c224p-111` → **3.87** | `-0x1.96e8ecc9c3340p-87` / `0x1.853df17bc4f6bp-110` → 0.0014 | 2.5e-5 | R30 understates |
| (1e6, 1e5, 1e6; 36286.8) | G−q+r | `-0x1.8f8a08c933cd0p-82` | `-0x1.8f8a0ad2a0c70p-82` / `0x1.66266a174d12dp-107` → **2.91** | `-0x1.8f8a08ca38b19p-82` / `0x1.c5533eaecb7e0p-107` → 0.0045 | 3.4e-5 | R30 understates |

Values and abserrs are the calls' own, unscaled by (1 + z). Every R30 and R31 record here is converged.

### 7b.3 The census: 07a's census re-run at the code (prompt 07b §6)

This ran on the Mac Studio (mps026298), 2026-11-16 to 2026-11-18, by Part C's census agent. The log is
[`07b/census/log.md`](07b/census/log.md).
- **Tree and store:** the census ran from the worktree `SecondaryGWKit-lpf07b-0a103b5`, at Part C's dispatch SHA
  `0a103b5a`, whose code is `5e19c4b6`'s (`AdaptiveLevin/levin_quadrature.py` `8956c7b6…`).
  - Gate U0's K0 run at the parent ran in the same tree with the parent's module installed in place of h's by
    `variant_loader.py`. That module is `7b82a0cd`'s, `4ea1948b…`, blob `0701d2a6`, byte-identical to `1ec734d7`'s and 07a's
    census tree's.
  - Both read 06's certified scratch copy of A3 v2, read-only.
- **Constraints:** Ray-free, no lock, no store built, nothing written in a tree.

#### The Gate and the inputs

Commands and outputs are `07b/census/out/cmd/00`–`10`.
- **The harness:** 07a's census `scripts/`. h's docs copy, 07a's Mac Studio copy and this copy before any change hash
  alike (214 files, list `b284121e…`; `out/cmd/00`).
- **The trees:** h is clean with `--ignored`. The main checkout is at `28ebaf07`, clean.
  - `git diff --stat 1ec734d7 7b82a0cd` (outside docs and prompts) lists `CLAUDE.md` and 89c368f2's four files.
  - `5e19c4b6..0a103b5a` lists nothing.
- **AST check:** 89c368f2's four files are AST-equal without docstrings between `1ec734d7` and `7b82a0cd`
  ([`07b/census/out/u0/u0a_ast.txt`](07b/census/out/u0/u0a_ast.txt)).
- **The files the K0 workers loaded**
  ([`07b/census/out/u0/u0a_imports.txt`](07b/census/out/u0/u0a_imports.txt)):
  - nothing changed between the parent and h;
  - of the 07a-tree → h diff, only the two AST-equal LiouvilleGreen modules;
  - h's own `levin_quadrature.py` was never loaded.
- **The registry:** 84 runs, all finished, before k0.
- **The scratch copy:** EQUAL to `copy_files_certified.txt`, and OK against 06e's `a3v2_copy_after.sha256`
  (`out/cmd/04b`, `05b`, `06`).
- **07a's census:** 149 of 149 files equal 07a's `KEPT_ON_MAC_STUDIO.txt`, checkpoint `461df2ec…`. Its 653 working-record
  files and Part A's 7,645 files are hashed
  ([`07b/census/out/runs_hashed_before.txt`](07b/census/out/runs_hashed_before.txt)).

#### Gate U0 and the projection

The k0 run is `levin-phase-floor-07b-k0-20261116T204402`, 11 of 11 commands, all exit 0.

| clause | result | record |
|---|---|---|
| (1) the parent's code is 07a's | holds | [`out/u0/`](07b/census/out/u0/) |
| (2) 07a's census reproduced at the parent | 100 of 100 K0 units bit-identical; 2,110 calls; 07b's new keys set aside, none in 07a's records | [`out/k0/compare_u0b.json`](07b/census/out/k0/compare_u0b.json) |
| (3) the instrument changes nothing | `h-1e-8-3-14501` (the fix acts) and `h-1e-7-1-20582` (untouched) IDENTICAL on and off | [`out/u0c3/compare_instr.json`](07b/census/out/u0c3/compare_instr.json) |
| (4) deterministic | `h-1e-8-3-14501` twice: IDENTICAL | [`out/u0c4/compare_det.json`](07b/census/out/u0c4/compare_det.json) |

- **The projection:** 37,616 s central; widest margin 65,989 s; no unit over budget
  ([`out/census_projection.json`](07b/census/out/census_projection.json)).
- **The predictions:** `state/predictions.md` (`0c6055ac…`), written 2026-11-16T21:03:31Z, before the launch. Its blocks
  are copied by text and checked by substring (`out/cmd/25`).

#### The census

- **The run:** `levin-phase-floor-07b-census-20261117T010200`, `done`:
  - 18,560 of 18,560 units, 0 in error, 0 over budget;
  - exit 0, stderr empty;
  - wall 45,016 s;
  - checkpoint `396784bc…`.
- **Every unit's module evidence holds:**
  - `levin_quadrature.py` is the tree's 8956c7b6, with no variant;
  - nothing foreign was loaded and Ray was never initialised;
  - all 16 workers' evidence holds.
- **Stop 3:**
  - U1's 60,160 untouched calls all equal 07a's in the five outputs
    (`out/stop3/compare_census_calls.json`, kept on the Mac Studio);
  - U8's 187 calls all equal (h)'s replay records ([`out/stop3/u8.json`](07b/census/out/stop3/u8.json)).
- **The scores:**
  - [`out/scores/summary.json`](07b/census/out/scores/summary.json);
  - [`out/scores/u4_v4_report.md`](07b/census/out/scores/u4_v4_report.md);
  - [`out/scores/u4_u6_scores.json`](07b/census/out/scores/u4_u6_scores.json);
  - `out/xcheck/u7_vs_07a_pop07/xcheck.json` (kept on the Mac Studio).
- **U1–U8 all hold** (the log's table).

#### After the census and at the end

- **The scratch copy:** EQUAL to its certification and to its before-hash after the census and at the end
  (`out/cmd/41`–`43b`, `60`–`62`). There are no journal, `-wal` or `-shm` files.
- **07a's census, its working records and Part A's records:** byte-identical before, after and at the end
  (`out/cmd/45`, `64`, EQUAL).
- **The trees:** h is at `0a103b5a`, clean with `--ignored`, with no `__pycache__`. The main checkout is at `28ebaf07`,
  clean.
- **The registry:** 86 runs, all finished. No lock was taken.

### 7b.4 The review

**The Mac Studio orchestrator** held the agents at planned stops 1, 2 and 3, checked each with readers of its own
([`07b/review/`](07b/review/): `stop1/`, `stop2/`, `stop3/`, `final/` and `checks/`), and reviewed Part C in the note's
§C.2 checks, **all passing** ([`07b/review/review.md`](07b/review/review.md)):
- scope: the protected files (R30's store, 07a's census run directory and the scratch copy, 159 files; Part A's
  `measurement/`, 7,645; R29, 5) unchanged by hash at each stop and at the end; the worktree clean with `--ignored`;
  nothing written outside §C.1's paths;
- the runs: 86 in the registry, all finished; R31's fingerprint re-run, `1b332ffa…`; R31's five store files equal the
  rehearsal's list;
- `tools.store_value_diff` on R30 and R31 re-run, byte-identical to the agent's JSON (`b7d508c1…`); S3, S1, S2 and S4
  and the seven records by its own readers;
- U0 by its own runs (two parent units equal 07a's census in every value; an edge-rule unit at h deterministic);
- U1–U8 re-scored from the two checkpoints (07a `461df2ec…`, 07b `396784bc…`; U7's population from 07's `03dfe786…`)
  through its own indices, every line checked by SHA-256: every verdict and scored figure equal to the agents';
- the predictions (`0c6055ac…`) verbatim, later than every U0 output and earlier than the census's manifest;
- the records: the rehearsal agent's 26 deviations and the census agent's 23, each classified and accepted.

**One descriptive figure differs from its wording, and is recorded, not repaired:** the census agent's 605 group calls
"moved beyond both codes' abserrs" count calls that moved by more than each abserr separately. Moves beyond the sum of
the two abserrs are 326, 324 of them converged under both codes ([`07b/review/final/moves.txt`](07b/review/final/moves.txt)).
Only for those does one of the two declarations fail to bound its error.

It did not re-check the edge rule's depths, $q$ and analytic-window tests, the depth-20 descent analysis of the 198
newly unconverged calls, or the band, $k$ and class breakdowns.

**Also recorded, not repaired:** the rehearsal log's Result line gives R30's understatement on the seven records as
"3.87 to 59.3"; its own table, `out/refs/understates.txt` and the review give 2.91–59.3.

### 7b.5 The laptop's re-checks (2026-11-18)

By the laptop orchestrator, from the copied records, against committed records the agents did not write:
- **The copy.** The copy-back list was made on the Mac Studio first: 763 record files into the laptop's
  `var/levin-phase-floor-07b/` and 20 run-directory files into `var/runs/`, all matching the Mac Studio's SHA-256. The
  3,302 files left out agree with the agents' `KEPT_ON_MAC_STUDIO.txt` lists. The 763 are in [`07b/`](07b/) byte for
  byte.
- **U4 on v08:** 07b's value and abserr equal Part A's replay of (h) (`07b/measurement/out/ext/replays/h/v08.json`) in
  hex; 07a's equal 07a's committed W4 scores; the readings equal 07's committed V4 readings. The ratio, recomputed
  exactly, is 0.0323052 (07a 3.1596), within $2\times10^{-11}$ of the agent's.
- **U4 on R2-03, R2-22 and R2-28:** 07b's value, abserr and `converged` equal Part A's (h) replays, and 07a's equal
  Part A's capture of 07a's census. Each reference is a committed reading of Part A's to its printed 20 digits (FCC r2
  for R2-03; FCCsplit r2 for R2-22 and R2-28). Ratios recomputed exactly, within the reference's own spread of the
  agent's: R2-03 $3.94\times10^{-5}$ (07a $9.06\times10^{-7}$), R2-22 $4.29\times10^{-5}$ (equal at both codes),
  R2-28 1.107 at 07b, unconverged (07a $5.55\times10^{-5}$ in one region).
- **U6 on two calls,** from 06b's committed $S_{10}$
  ([`06b/census/out/w2_reference.json`](06b/census/out/w2_reference.json)): `b-1e-7-2-14345` #3 at 0.828 (07a 6.01, 06b
  5.68) and `b-1e-7-2-34473` #3 at 0.000143 (07a 1.39, 06b 0.483), each equal to the agent's.
- **Two rehearsal rows,** read from the copied tables:
  - a row unmoved in total, abserr and radiation term, $k = 10^5$, $q = r = 3.162\times10^5$, $z = 7.60\times10^5$: R30
    and R31 equal in hex, and R30 equal to 07a's committed R30;
  - the most-moved row, $k = 10^5$, $q = r = 3.162\times10^5$, $z = 12004.58$: 0.27804 of R30's abserr and S3 0.128372,
    recomputed exactly from the hex. Its R30 value is not in a committed table (07a did not move it), so it was not
    traced further.
- **The 324 calls moved beyond both errors,** read read-only from the census's kept comparison on the Mac Studio: 18 are
  referenced (Part A's R1 and V4, 06b's `0-12977` #5). On all 18 07b is honest (at most 0.054) and 07a not (1.37–10.8).
  The largest move against 07b's abserr, `0-14199` #1 at 75×, is R1-x015: 07b at 0.0007, 07a at 2.47.

### 7b.6 The user's rulings

The board's Decisions **07b Part C**:
- Part C dispatched, *"Yes, dispatch Part C"*; at stop 1 *"Yes, continue, and settle which store understates"*; at
  stop 2 *"Yes, launch the census"*; at stop 3 *"Yes, score U1–U7"*;
- `[07a-levin-leaf-beside-a-window-understates-its-error]`, `[06b-moved-calls-declare-less-than-their-error]`,
  `[07-iroff1-window-stop-can-leave-a-call-dishonest]` and `[07a-trust-check-auxiliary-route-moves-the-declared-error]`
  close;
- `[07b-rate-range-rule-chases-noise-leaves-beyond-the-window-stop]` is narrowed and assigned to a 07c, with a sharper
  Clenshaw–Curtis estimate (`[06d-cc-nested-estimate-measures-the-coarse-rule]`) as a candidate; the $6\pi$ threshold
  (`[07-c2-gate-threshold-was-never-measured]`) to a 07d before 08;
- the 324 calls are recorded, not opened, with a reference sample from the 306 unreferenced ones in the next census;
- `[09-abserr-does-not-bound-phase-spline-floor]` (levin-refactor) is narrowed with the draws' 434 results;
- `[07b-large-raw-phase-calls-can-be-marginally-dishonest]` is opened;
- R29, R30 and R31 are kept, with 07a's and 07b's census run directories and A3 v2's scratch copy.

## 7c. The chase below a refused leaf, and the Clenshaw–Curtis estimate

*Prompt 07c: Part A's measurement and its extension on R2-28 on the Mac Studio at 07b's code (`2fd979fd`), 2026-11-18
to 2026-11-19; the code on the laptop (`67b5af74`, variant (S)); R32 and the census on the Mac Studio, 2026-11-19 to
2026-11-20, through an orchestrator session there, from the worktree `SecondaryGWKit-lpf07c-cc3368c` at Part C's
dispatch SHA `cc3368ce`. The records are under [`07c/`](07c/). What stays on the Mac Studio is in
[`07c/KEPT_ON_MAC_STUDIO.md`](07c/KEPT_ON_MAC_STUDIO.md).*

### 7c.1 Part A and the code

**Part A** ([`07c/measurement/`](07c/measurement/), its log [`07c/measurement/log.md`](07c/measurement/log.md))
replayed 454 census calls at 07b's code, every one reproducing its census record.
- **D1, the chase:** 192 of 07b's 198 newly unconverged calls end with every depth-20 leaf below a refused leaf. Below
  refused leaves there are 24,109 bisections, 15,445 Levin and 8,664 Clenshaw–Curtis, the latter at the noise level
  ($\delta_1/\nu_B$ median 0.65–0.96) and untrusted mostly by the $r \ge 1$ clause.
- **D2, the Clenshaw–Curtis estimate:** the fallback's pair is CC₂₄/CC₄₇, and no candidate estimate bounds CC₄₇'s true
  error on every sampled leaf (minimum ratios: the pair 0.0199, the third nested rule 0.00408, the coefficient tails
  0.199 and 0.118).
- **The variants** were scored on 299 referenced calls. The user chose **(S)**, a stop at the noise level below a
  refused leaf ($C = 4$, limit 6), and opened R2-28 as an issue of its own: one depth-4 trusted Levin leaf carries an
  error common to every 07b-lineage code, 1.25 of its $e'$ (`[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`).

**The code** ([`logs/07c-chase-below-a-refused-leaf.md`](../../prompts/levin-phase-floor/logs/07c-chase-below-a-refused-leaf.md),
[`07c/code/`](07c/code/)): `_chase_at_noise_level`, `_LEVIN_CHASE_NOISE_FACTOR = 4.0` and `_LEVIN_CHASE_STOP_LIMIT = 6`
in `AdaptiveLevin/levin_quadrature.py`. Below a leaf a rate rule refused, a leaf whose trust check runs at the noise
level is counted, and after six such checks the leaves are returned as at `depth_max`.
- `converged` is unchanged; the result gains `num_chase_stops`, `num_chase_stopped_leaves` and
  `num_chase_noise_bisections`.
- Equal to (S) bit for bit, counts included, on 29 test calls and 4,320 LiouvilleGreen draw calls. 12 new tests;
  breakages (i)–(vii) caught. The seven roots 141, 781, 39, 156, 280, 127 and 64.
- **The LiouvilleGreen draws:** no test newly failing; 26 calls converged → unconverged, each on its budget with no
  depth-20 leaf, carried by stopped leaves' declarations (overstatements, not errors).

### 7c.2 Rehearsal R32 against R31 (prompt 07c §5, Mac Studio, 2026-11-19)

Records: [`07c/rehearsal/`](07c/rehearsal/). Log: [`07c/rehearsal/log.md`](07c/rehearsal/log.md).
- **The tree:** `SecondaryGWKit-lpf07c-cc3368c`, detached at `cc3368ce`, whose code is `67b5af74`, parent `cff4237f`.
  **S0′ holds:** `git diff --stat 5e19c4b6 cff4237f` lists `CLAUDE.md` alone, so R31 is the parent.
- **The run:** `levin-phase-floor-07c-r32-07c-20261119T140417`, 14:04–14:18Z, fingerprint `1b332ffa…`, store primary
  `4dd39837…`. The lock was acquired, `set-pid` at the launch and released after the readers at 14:49:20Z.
- **R32 against R31:** outside `QuadSourceIntegral` 360,462 rows identical, the rest timing, `label`,
  `GkSource.parents_digest` (291) and rho-reuse metadata (26). Inside it 305 of 864 rows moved, the largest by
  $1.05\times10^{-5}$ of R31's abserr; `total_converged` 861 → 862, none lost; Levin-record regions 219,776 → 211,594;
  two group records flipped `phase_limited` False → True, both still converged.
- **S3 holds,** scored exactly: 0 violations in 864 rows, the largest $|t_{32}-t_{31}|/(e_{31}+e_{32})$ $5.25\times10^{-6}$.
  §9.5's named record (`G+q+r`, $(10^5, 10^6, 10^6)$, $z = 144627.7$) converged at 86 regions (R31: 143, unconverged),
  honest at 0.0533, equal to (S)'s replay.
- **S1** 12 of 12 converged, located and honest, worst 0.0670; **S2** 0.0202 and 0.111; **S4** 4 of 4 located,
  guarding nothing, honest at $4.4\times10^{-5}$–$6.2\times10^{-4}$, equal to R31's.
- **The replay** reproduces R32 on 445 of 445 records; the six readers exit 0 and leave R32 unchanged.

### 7c.3 The census: 07b's census re-run at the code (prompt 07c §6)

This ran on the Mac Studio, 2026-11-19 to 2026-11-20, by Part C's census agent, from the same tree, Ray-free, with no
lock and no store built, on 06's certified scratch copy of A3 v2. The log is [`07c/census/log.md`](07c/census/log.md).

**Gate Y0** ([`07c/census/out/`](07c/census/out/)): the parent's code is 07b's (`levin_quadrature.py` at `cff4237f`
is `5e19c4b6`'s, `8956c7b6…`); 100 of 100 K0 units (2,110 calls) bit-identical to 07b's census at the parent; the
instrument changes nothing (`h-1e-8-0-33929`, where the fix acts, and `h-1e-8-3-14505`); the code is deterministic.
**The projection:** 43,312 s central, 51,833 s with 07b's shortfall applied, within 48 h. **The predictions:**
`state/predictions.md` (`cad4fd7f…`), written after the last Y0 output and before the census, its quoted blocks equal
to the prompt's.

**The census:** `levin-phase-floor-07c-census-20261119T201419`, checkpoint `33d94ce2…`, 18,560 of 18,560 units in
43,080 s (0.957 of 07b's), none over budget or in error. It is 07d's "before".

| | Verdict | Numbers |
|---|---|---|
| Y1 | holds | 207,310 untouched calls equal 07b's in hex value, abserr, `converged`, `num_regions` and maximum depth; 8,508 units untouched in every call equal in both totals |
| Y2 | holds | 0 returned Levin leaves hold a sign change in 182,066 calls |
| Y3 | holds | 0 violations; 784 skipped phases, all `zero_rate` |
| Y4 | holds, as §9.5 predicted | 312 scorings on 306 calls; converged and dishonest only R2-28, 1.1434 at both rtols, reported against its issue; unconverged v04, `c-1e-8-3-13490-2` and `c-1e-8-3-13615-3`; largest other converged ratio 0.805; R4 58 of 60 converged (07b 2), R5 60 of 60 honest |
| Y5 | holds | 0, 0 and 0 on gated solves; 18,238 forced node-partition sums (= 07b) |
| Y6 | holds | 24 of 24 converged and honest against $S_{10}$, $1.6\times10^{-5}$–0.828 |
| Y7 | holds | $r_g \le 1$ on all 2,484 pairs, the largest 0.467 |
| Y8 | holds | 453 of 453 ids equal (S)'s replay records |
| Y9 | holds, on the user's reading | 178 calls unconverged, all group; 167 have depth-20 leaves (714, all Clenshaw–Curtis), none below a refused leaf; 11 have none. Of 07b's 198 newly unconverged calls 193 converge and exactly §9.5's five stay unconverged, untouched. A call with no depth-20 leaf does not have "every depth-20 leaf below a refused leaf" (the census's `predictions.md`; the user's word) |

**Descriptive:**
- **Where the stop acts:** 82,172 of 289,482 calls (28.4 %): 57,659 analytic, 24,513 group; 90,176 stops, 977,289
  stopped leaves, 64.5 % of them Levin leaves (mostly at depths 3–4), the Clenshaw–Curtis ones mostly at depths 11–13.
- **Convergence:** against 07b, 193 group calls newly converged and none newly unconverged; 136 rows gained
  `total_converged`, none lost it. Against 07a, §9.5's five lost and 07b's five gained; unconverged 82 + 96, as at 07a.
- **abserr:** a stopped untrusted leaf's $\max(\text{residual}, \delta_1)/(1-r)$ can raise a call's abserr far above
  07b's: `h-1e-7-1-14470` analytic #7 at 242×, still honest; 24 acted analytic calls at `1e-7` above 2×.
- **Values:** none moved past the sum of 07c's and 07b's abserrs; against 07a, 328 group calls past the sum (07b 326),
  item 6's population, left to 07d.
- **Cost:** regions 0.917 of 07b's; wall 0.995 of the central projection.

### 7c.4 The review

**The Mac Studio orchestrator** held the agents at planned stops 1, 2 and 3, checked each with readers of its own
([`07c/review/`](07c/review/): `stop1/`, `stop2/`, `stop3/`, `final/`, `checks/` and `scripts/`), and reviewed Part C in
the note's §C.2 checks, **all passing** ([`07c/review/review.md`](07c/review/review.md)):
- scope: the 160 recorded inputs (R31's store, 07b's census run directory, the scratch copy) and 17,277 further
  protected files unchanged by hash before dispatch, at stop 2 and at stop 3; the worktree clean with `--ignored`;
- R32's fingerprint re-taken; `tools.store_value_diff` on R31 and R32 re-run, byte-identical to the agent's JSON
  (`c42c6d77…`); S3 exactly, S1, S2 and S4 by its own readers;
- Y0 by its own runs (two parent units equal 07b's census; the acting unit identical twice and equal to (S)'s replays);
- Y1–Y9 re-scored from the checkpoints (07c `33d94ce2…`, 07b `396784bc…`, 07a `461df2ec…`; Y7's population from 07's
  `03dfe786…`) by a second reviewer's readers, every line checked by SHA-256: every verdict and scored figure equal to
  the agents';
- the records: the rehearsal agent's 28 deviations and the census agent's 23, each classified and accepted.

It reported the Y9 reading for the user's ruling, and did not re-check the descriptive breakdowns by band, $k$ and
class.

### 7c.5 The laptop's re-checks (2026-11-20)

By the laptop orchestrator, from the copied records, against committed records the agents did not write:
- **The copy.** The copy-back list was made on the Mac Studio first: 688 record files into the laptop's
  `var/levin-phase-floor-07c/` and 15 run-directory files into `var/runs/`, all matching the Mac Studio's SHA-256. The
  3,311 files left out are the agents' `KEPT_ON_MAC_STUDIO.txt` lists, whose 325 hashes were re-checked, and four the
  orchestrator left out (three duplicate listings and a module git holds). The 688 are in [`07c/`](07c/) byte for byte.
- **Y4 on R2-28** at both rtols: the census's value, abserr and `converged` (`07c/census/out/stop3/y8.json`) equal Part
  A's committed (S) replays (`07c/measurement/out/replays/S/`) in hex; against Part A's committed reference, recomputed
  exactly, 1.1434372 at `1e-8` and 1.1434356 at `1e-7`, equal to the agent's.
- **Y4 on R4 and R5,** the same way: `c-1e-7-0-12688-1`, unconverged at 07b, converged and honest at 0.38047;
  `c-1e-8-3-13490-2` unconverged (0.0086), as (S) predicted; `m-1e-7-0-1784-g6` honest at 0.0186.
- **Y6 on two calls,** from 06b's committed $S_{10}$ ([`06b/census/out/w2_reference.json`](06b/census/out/w2_reference.json)):
  `b-1e-7-2-14345` #3 at 0.82821 (07b's committed U6 0.82827; 57 regions against 68) and `b-1e-7-2-34473` #3 at
  0.000143, equal to 07b's committed U6 in hex.
- **Two rehearsal rows,** read from the copied tables:
  - a row unmoved in total and abserr, $k = q = r = 10^5$, $z = 20871.23$: R31 and R32 equal in hex, and R31 equal to
    07b's committed R31;
  - the most-moved row, $k = 10^6$, $q = 10^5$, $r = 10^6$, $z = 437173.17$: $1.0500831\times10^{-5}$ of R31's abserr
    and S3 $5.2505098\times10^{-6}$, recomputed exactly from the hex; its R31 equals 07b's committed R31.

### 7c.6 The user's rulings

The board's Decisions **07c Part C**:
- Part C dispatched, *"Yes, dispatch Part C"*; at stop 1 *"Yes, continue the rehearsal agent"*; at stop 2 *"Yes,
  launch the census"*; at stop 3 *"Yes, score Y1–Y9 and run the review"*; after the review *"Yes, accept the Y9 reading
  and start the copy-back"*;
- `[07b-rate-range-rule-chases-noise-leaves-beyond-the-window-stop]` closes;
- `[06d-cc-nested-estimate-measures-the-coarse-rule]` is narrowed by D2, and `[07-c2-gate-threshold-was-never-measured]`
  by §2.3's table by phase variation;
- `[07c-chase-stop-acts-on-unreferenced-analytic-calls]`, `[07c-stopped-leaf-declaration-overstates]` and
  `[07c-integrand-noise-above-the-cc-floor]` are opened, not assigned;
- R29, R30, R31 and R32 are kept, with 07a's, 07b's and 07c's census run directories and A3 v2's scratch copy.

## 7d. The $6\pi$ gate, the Clenshaw–Curtis estimate and the integrand's noise

*Prompt 07d: Part A's measurement on the Mac Studio at 07c's code (`67b5af74`), 2026-11-22; Part A′'s second
measurement there, 2026-11-23, with an addendum on 2026-11-24; the code on the laptop (`2e6fee05`, variant V93T10);
R33 and the census on the Mac Studio, 2026-11-25 to 2026-11-26, through an orchestrator session there, from the worktree
`SecondaryGWKit-lpf07d-80804e7` at Part C's dispatch SHA `80804e75`; then, on the user's word, references for seven
census calls (refs7, 2026-11-26) and a leaf-level diagnosis of five of them (diag5, 2026-11-30). The records are under
[`07d/`](07d/). What stays on the Mac Studio is in [`07d/KEPT_ON_MAC_STUDIO.md`](07d/KEPT_ON_MAC_STUDIO.md).*

### 7d.1 Parts A and A′ and the code

**Part A** ([`07d/measurement/`](07d/measurement/), its log [`07d/measurement/log.md`](07d/measurement/log.md))
replayed its calls at 07c's code, every one reproducing 07c's census.
- **D-N, the noise:** the group integrands' scatter is `theta_mod_2pi`'s, node-independent ($\sigma/|g|$ median
  $2.75\times10^{-12}$; analytic $5.6\times10^{-15}$), and undeclared.
- **D-E, the estimate:** the tree's pair understates on 114 of 928 scored leaves (68 by knots, 46 by noise); nest3N4,
  $|{\rm CC}_{93} - {\rm CC}_{47}| + 4 s_{\rm own}$ with $\sigma_{\rm own}$ from the leaf's own coefficient plateau,
  on none.
- **D-T, the threshold:** the Levin route understated in every band, so no $T < 20\pi$ was bounded on both sides. The
  orchestrator's checks found the v3 leaf reference understating on knotted leaves and D-T's Levin halves run without
  the gate; no choice was made, and Part A′ was written.

**Part A′** ([`07d/measurement-a2/`](07d/measurement-a2/)): its reproduction of `_check_leaf` matched the tree on 488
of 488 leaves. pair93, $\max(|{\rm CC}_{185}-{\rm CC}_{93}|, \text{floor}_{93}) + 4 s_{\rm own,93}$, understates on no
settled leaf (the tree's ${\rm CC}_{47}$ declaration on 74 of 899); table 4 at $10\pi$ has no understating leaf on either
side; on 417 scored calls V93T8 and V93T10 qualify, the four dishonest being R2-28's. Its addendum found the trust
check's blind spot on `R:a:W2-0-12977-5`: a region whose $V_P$, halves and quarters share an error is trusted once one
quarter goes to ${\rm CC}_{93}$, seen at $12\pi$. The user chose V93T10 and put the blind spot in 08.

**The code** ([`logs/07d-six-pi-gate-and-cc-estimate.md`](../../prompts/levin-phase-floor/logs/07d-six-pi-gate-and-cc-estimate.md),
[`07d/code/`](07d/code/)): in `AdaptiveLevin/levin_quadrature.py` the Clenshaw–Curtis rule returns ${\rm CC}_{4N-3}$ and
declares $|{\rm CC}_{8N-7} - {\rm CC}_{4N-3}|$ plus $4 s_{\rm own}$ on its estimate and both floors;
`CC_GATE_PHASE_VARIATION = 10π` replaces `SIX_PI`; the result gains `num_cc_solves`, `num_cc_gate_route_changes`,
`num_cc_noise_set` and `num_cc_resampled`.
- Equal to V93T10 bit for bit, counts included, on 35 driver calls, 14 single solves and 4,320 LiouvilleGreen draw
  calls. 10 new tests; breakages (i)–(vi) caught. The seven roots 151, 781, 39, 156, 280, 127 and 64.
- **The LiouvilleGreen draws:** no test newly failing; 73 calls converged → unconverged at rtol $10^{-10}$, all budget
  misses, and 35 the reverse; the three-Bessel draws' converged-and-dishonest results 422 → 533, their errors unchanged.

### 7d.2 Rehearsal R33 against R32 (prompt 07d §5, Mac Studio, 2026-11-25)

Records: [`07d/rehearsal/`](07d/rehearsal/). Log: [`07d/rehearsal/log.md`](07d/rehearsal/log.md).
- **The tree:** `SecondaryGWKit-lpf07d-80804e7`, detached at `80804e75`, whose code is `2e6fee05`, parent `ca1d8cfa`.
  **S0′ holds:** `git diff --stat 67b5af74 ca1d8cfa` lists `CLAUDE.md` alone, so R32 is the parent.
- **The run:** `levin-phase-floor-07d-r33-07d-20261125T024452`, launched with R32's command line, the names changed
  (the dispatch named the wrong launcher; the rehearsal agent's deviation 1). Fingerprint `1b332ffa…`. The lock was
  acquired at 02:44:31Z, `set-pid` at R33's launch and the replay's, and released after the readers at 09:39:23Z.
- **R33 against R32:** outside `QuadSourceIntegral` 360,462 value-table rows identical, 0 unclassified differences.
  Inside it 659 of 864 rows moved, every row with a Levin call; `total_converged` 862 → 864 (07c's two unconverged
  rows), none lost; regions 144,531 → 121,084; rows at depth 20, 5 → 0. The stage took 2.27× R32's.
- **S3 holds,** scored exactly: 0 violations in 864 rows, the largest 0.0369; group records 0 past $e_{32}+e_{33}$
  (largest 0.737).
- **S1** 12 of 12 located and honest, worst 0.0586; **S2** 0.0186 and 0.167; **S4** 4 of 4 located, guarding nothing,
  honest at $2.2\times10^{-5}$–$4.7\times10^{-4}$.
- **The replay** reproduces R33 on 13,177 of 13,177 Levin records and 864 of 864 row totals; it carries the four counts
  (group 568,477 Clenshaw–Curtis solves, 89,036 route changes, 513,022 with the noise term setting the declaration;
  analytic 78,415, 13,149 and 4,256), which `QuadSourceIntegral` does not store. The six readers exit 0 and leave R33
  unchanged.

### 7d.3 The census: 07c's census re-run at the code (prompt 07d §6)

This ran on the Mac Studio, 2026-11-25 to 2026-11-26, by Part C's census agent, from the same tree, Ray-free, with no
lock and no store built, on 06's certified scratch copy of A3 v2. The log is [`07d/census/log.md`](07d/census/log.md).

**Gate Z0** ([`07d/census/out/`](07d/census/out/)): the parent's code is 07c's; 100 of 100 K0 units (2,110 calls)
bit-identical to 07c's census at the parent, the four counts absent; the instrument changes nothing
(`h-1e-7-0-12851`, where the change acts, and `h-1e-7-2-1634`, the K0 unit with the most untouched calls, since no unit
with a Levin call is untouched in every call: the user's reading); the code is deterministic. **The projection:**
81,345 s central, 86,663 s at the highest margin, within 48 h. **The predictions:** `state/predictions.md`
(`4a79e565…`), written after the last Z0 output and before the census, its quoted blocks equal to the prompt's.

**The census:** `levin-phase-floor-07d-census-20261125T131837`, checkpoint `529ed915…`, 18,560 of 18,560 units in
79,457 s (0.977 of the central projection, 1.84× 07c's), none over budget or in error. It is 08's "before".

| | Verdict | Numbers |
|---|---|---|
| Z1 | holds | 67,497 untouched calls equal 07c's in hex value, abserr, `converged`, `num_regions` and maximum depth; 4,430 units untouched in every call equal in both totals |
| Z2 | holds | 0 returned Levin leaves hold a sign change |
| Z3 | holds | 0 violations; 784 skipped phases, all `zero_rate` |
| Z4 | holds, as §9.4.5 predicted | 432 scorings on 426 calls; converged and dishonest only R2-28, 1.1001 at both rtols, reported against its issue; unconverged `c-1e-8-3-13490-2`; largest other converged ratio 0.964 (07c 0.805); (Rt)/(Ra) 120 of 120 honest; `R:a:W2-0-12977-5` honest at 0.0498 |
| Z5 | holds at $10\pi$ | 0, 0 and 0 on gated solves; 16,340 forced node-partition sums (07c 18,238) |
| Z6 | holds | 24 of 24 converged and honest against $S_{10}$, the largest 0.964 (07c 0.828) |
| Z7 | holds | $r_g \le 1$ on all 2,484 pairs, the largest 0.433 |
| Z8 | holds | 4,204 census calls equal V93T10's replay records |

**Descriptive:**
- **Where the change acts:** 221,985 of 289,482 calls (76.7 %); 13,698,101 Clenshaw–Curtis solves, the noise term
  setting 84.8 %; 2,343,980 regions in 194,400 calls changed route, all Levin → Clenshaw–Curtis.
- **Convergence:** against 07c, 172 group calls newly converged and 10 newly unconverged, unconverged calls 178 → 16;
  rows 124 gained `total_converged`, 10 lost it. The ten: six floor-limited under the noise term, one chase-stopped
  Clenshaw–Curtis leaf at $r = 0.99974$, three node-limited stops.
- **abserr:** acted group calls median 1.02× 07c's, p99 41, maximum 57,180×; the noise term overstates where the leaf's
  coefficients show structure or no plateau.
- **Values:** 7 group calls moved past the sum of the two codes' abserrs, all converged at both (§7d.5); 14 rows past
  07c's `total_abserr`, none past the sum.
- **Cost:** regions 0.904 of 07c's.

### 7d.4 The review

**The Mac Studio orchestrator** held the agents at planned stops 1, 2 and 3, checked each with readers of its own
([`07d/review/`](07d/review/): `stop1/`, `stop2/`, `final/`, `checks/`, `rehearsal/` and `scripts/`), and reviewed Part C
in the note's §C.2 checks, **all passing** ([`07d/review/review.md`](07d/review/review.md)):
- scope: the 4,379 recorded inputs (R32's store, 07c's census run directory, the scratch copy and V93T10's 4,220 replay
  records) and 80,983 further protected files unchanged by hash before dispatch, at stop 2 and at stop 3; the worktree
  clean with `--ignored`;
- R33's replay against its store; S3 exactly, S1, S2 and S4 by its own readers;
- Z0 by its own runs (two parent units equal 07c's census; `h-1e-8-0-13772` twice identical and equal to the agent's
  K0 record);
- Z1–Z8 re-scored from its own index and extract of the checkpoint by its own readers: every verdict and scored figure
  equal to the agents';
- the records: the rehearsal agent's 21 deviations and the census agent's 22, each classified and accepted.

It reported the Z0 (3) reading for the user's ruling, and broke down the ten newly unconverged calls on the laptop's
request ([`07d/review/final/newly_unconverged.md`](07d/review/final/newly_unconverged.md)).

### 7d.5 The seven calls: references (refs7) and the diagnosis (diag5)

**refs7** ([`07d/refs7/`](07d/refs7/); `levin-phase-floor-07d-refs7-20261126T132734`, 17 min, Ray-free): seven
captures at the code, each equal to 07d's census record; 28 readings; the reference split FCC at r2, its spread at most
$5.3\times10^{-6}$ of $|v_{07c} - v_{07d}|$. The agent's scorer and the orchestrator's own
([`07d/review/refs7/`](07d/review/refs7/)) agree: 07d understates on five calls converged at both codes,
`h-1e-8-0-33853` #4 (4.18), `h-1e-8-3-37337` #1 (2.99), `h-1e-8-0-12591` #5 (2.87), `h-1e-7-0-12977` #3 (2.35) and
`h-1e-8-0-33699` #4 (1.68), where 07c is honest; 07c understates on `h-1e-8-3-13905` #2 and #3 (3.79), where 07d is
honest. So the expectation of §9.4.5 that calls not replayed rest on Part A′'s finding fails on these five.

**diag5** ([`07d/diag5/`](07d/diag5/); `levin-phase-floor-07d-diag5-20261130T102346`, `failed`, and
`levin-phase-floor-07d-diag5-20261130T105407`, `done`): the five and the 13905 control replayed at both codes, each
equal to its census record; all 841 returned leaves referenced.
- **On each of the five, one trusted coarse Levin leaf carries the call's error:** depth 1–4, $V/\pi$ 58–344, 79–137
  table knots inside, $|{\rm te}|/D$ 2.6–15. Its solve, halves and quarters share the error, so $\delta_1$ and
  $\delta_2$ keep $r$ small and $D \approx \delta_1$. Every Levin sub-solve involved is bit-identical at the two codes.
- **07d's change alters which calls expose the leaf:** where 07d's other leaves meet the request sooner it is not
  bisected; where its last quarter ($V = 9.20\pi$, $9.95\pi$) now goes to ${\rm CC}_{93}$, the accurate quarter lets the
  check trust it. The control is the mirror image (07c's leaf over 178 knots, 9.9×).
- **Cleared:** the 80 route-changed Clenshaw–Curtis leaves (at most $5.4\times10^{-5}$ of any call's error, all
  bounded) and the assembly (each call rebuilt exactly from its leaves).
- **Not shown:** that the knots cause it (all 7 understating Levin leaves hold 60 or more knots, none of 249 with fewer
  than 20; no knot-split solve was run); the full per-leaf sum on 37337, 12977 and the control, whose high-$V$ leaves
  v4 cannot reference.
- **The orchestrator's check** ([`07d/diag5/orchestrator_check/`](07d/diag5/orchestrator_check/)), from the two census
  records alone: each carrying leaf holds 1.0000–1.0013 of the move between the codes, at the agent's ratios.

### 7d.6 The laptop's re-checks (2026-11-26 to 2026-11-30)

By the laptop orchestrator, from the copied records, against committed records the agents did not write
([`07d/laptop_rechecks/`](07d/laptop_rechecks/)):
- **The copy.** Each copy-back list was made on the Mac Studio first and re-hashed there: 727 records from Part C and
  19 run files, then 1,437 records from refs7, diag5 and the review's addendum and 15 run files, all matching the Mac
  Studio's SHA-256 on the laptop (`copy_back_1.sha256`, `copy_back_2.sha256`). Left out, besides the agents'
  `KEPT_ON_MAC_STUDIO.txt` lists: two protected-file listings byte-identical to the third, the absolute-path copy of a
  listing, the S3 scorer's superseded first JSON (its summary kept), the stale draft list, and two copies of 07c's
  module (`ca1d8cfa:AdaptiveLevin/levin_quadrature.py`, which git holds). The records are in [`07d/`](07d/) byte for
  byte.
- **Z4 on one (Rt) and one (Ra) call,** from four census records read from the checkpoint (`ck_lines.jsonl`,
  `6141a480…`, kept on the laptop) against Part A's committed references: `d:h-1e-7-1-35390|a15` at 0.8878191275786466
  and `d:h-1e-7-2-1701|a17` at 0.42263142561884104, value and abserr equal to the agent's in hex
  (`recheck_z4z6.out`).
- **Z6 on two calls,** against 06b's committed $S_{10}$: `b-1e-7-3-37351` #1 at 0.9636913238050835 and
  `b-1e-7-2-14345` #3 at 0.8416090206237642, equal to the agent's.
- **Two rehearsal rows,** read from R32's and R33's stores with `immutable=1` (`rows_read.out`): the untouched row
  $k = q = r = 10^5$, $z = 1.75\times10^9$, equal in hex in R32, R33 and 07a's committed R30; the most-moved row
  $(10^6, 10^5, 10^6)$, $z = 2284.25$, its R32 equal to 07c's committed R32 and its three ratios (0.0696, 0.0784,
  0.0369) recomputed exactly (`recheck_rows.out`).
- **The 14 rows** past 07c's `total_abserr`: none past the sum of the two codes' (at most 0.146; `rows_vs_sum.out`).
- **The seven calls in five censuses:** 07a, 07b and 07c give one value on each, 07d the other (`seven_history.out`).

### 7d.7 The user's rulings

The board's Decisions **07d Part C**:
- Part C dispatched, *"The Mac Studio is free; dispatch Part C"*; at stop 1 *"Yes, continue the rehearsal agent through
  S1–S4 and release"*; at stop 2 *"Yes, accept the Z0(3) reading and launch the census"*; at stop 3 *"Yes, go ahead with
  Z1 and Z8, then scoring"*; after the review *"Yes, go ahead with §C.4"*; on the seven calls *"Yes, if it's short, take
  references for the seven calls now"*; on refs7 *"Yes, please diagnose the five calls before the records commit"*; on
  the proposals after diag5 *"Yes, those rulings can stand"*;
- no revert, and V93T10 unchanged;
- `[07-c2-gate-threshold-was-never-measured]`, `[06d-cc-nested-estimate-measures-the-coarse-rule]` and
  `[07c-chase-stop-acts-on-unreferenced-analytic-calls]` close;
- `[07c-integrand-noise-above-the-cc-floor]` narrows to the declared phase error that is to replace the sampled term;
- `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]` (08's) gains diag5's census cases;
  `[07c-stopped-leaf-declaration-overstates]` and `[06g-node-limited-stop-can-end-a-call-refinement-would-converge]`
  gain their newly unconverged calls;
- `[07d-v4-cannot-reference-high-v-levin-leaves]` opens, not assigned;
- R29–R33 are kept, with 07a's, 07b's, 07c's and 07d's census run directories and A3 v2's scratch copy.

## 8. The trust check's blind spot (prompt 08, Parts A to C)

*Prompt 08: Part A's measurement on the Mac Studio at 07d's code (`2e6fee05`), 2026-11-30 to 2026-12-01; Part A″, a
hybrid scored with every analytic component's knots, 2026-12-01; the code on the laptop (`51ed6f69`, variant VKDH5);
R34 and the census on the Mac Studio, 2026-12-02 to 2026-12-04, through an orchestrator session there, from the
worktree `SecondaryGWKit-lpf08-2fe8c43` at Part C's dispatch SHA `2fe8c438`; then, on the user's word, references for
the 55 calls that moved past the sum of the two codes' abserrs (refs8, 2026-12-04) and K and Q measured on the f[1]
leaves of the three-Bessel Y calls (2026-12-07). Part D, the fact-finding for G3, follows. The records are under
[`08/`](08/). What stays on the Mac Studio is in [`08/KEPT_ON_MAC_STUDIO.md`](08/KEPT_ON_MAC_STUDIO.md).*

**On the name "sine component."** `adaptive_levin_sincos` integrates $f_0 \sin\theta + f_1 \cos\theta$. The prompt and
its issues call the three-Bessel calls whose amplitudes are on `f[1]` (the Y calls, `f[0]` the constant 0) the "sine
component"; that component multiplies $\cos\theta$. The issue identifiers keep the name; the text here says f[1].

### 8.1 Parts A and A″ and the code

**Part A** ([`08/measurement/`](08/measurement/)) replayed its calls at 07d's code, every one reproducing 07d's census.
- **B-C, the count:** 2,021,782 trusted Levin leaves in 211,579 calls of 07d's census; group leaves over 60+ table knots
  69,829 / 71,632 (`1e-7` / `1e-8`).
- **B-M, the mechanism:** of 1,414 scored sample leaves, 86 understate, concentrated over 60+ knots at $V/\pi$
  60–$10^3$; on all 86 $V_P$, the halves and $Q$ share a sign. Order barely helps ($2N$ leaves 0.19 of the error); the
  leaf re-solved on its knot intervals, $K$, leaves $8.3\times10^{-5}$. The collocation does not resolve the amplitude
  tables' piecewise structure.
- **The variants** on 493 scored referenced calls: 07d's code 480 honest / 12 dishonest / 1 unconverged; the knot
  variants 492 / 0 / 1.

**Part A″** ([`08/measurement-add/`](08/measurement-add/)): $K$ is less accurate than $Q$ on few-knot leaves, so hybrids
returning $K$ only at $T$ or more knots were scored, with every analytic component's knots (`f[1]` read on the Y calls).
Every code is 492 / 0 / 1. Against the reference, VKDH5 ($T = 5$) is closer than VKD on 247 calls and farther on 90,
closer than VKDH20 on 162 and farther on 99, and more than 10× farther than the better of VKD and VKDV on 13 calls, the
fewest. The user chose VKDH5.

**The code** ([`logs/08-trust-blind-spot-and-g3-fact-finding.md`](../../prompts/levin-phase-floor/logs/08-trust-blind-spot-and-g3-fact-finding.md),
[`08/code/`](08/code/)): in `AdaptiveLevin/levin_quadrature.py`, with `knots` given, a trusted Levin leaf over at least
one knot is re-solved as $K$ on its knot intervals, declares $D + |K-Q|$, and returns $K$ at five or more knots, $Q$
otherwise (negated on a reversed span, on the user's ruling); the result gains `num_knot_checks`, `num_knot_values`,
`num_knot_solves` and `knots_supplied`. `ComputeTargets/QuadSourceIntegral.py` supplies every call's knots from the
objects it holds, equal to the readers'.
- Equal to VKDH5 bit for bit, counts included, on 15 driver calls and the six review calls of §9.3.5, every leaf
  included. 15 new tests; breakages (i)–(viii) caught. The seven roots 163, 784, 39, 156, 280, 127 and 64.
- **The LiouvilleGreen draws:** 4,320 of 4,320 calls bit-identical to the parent; none is given knots.

### 8.2 Rehearsal R34 against R33 (prompt 08 §5, Mac Studio, 2026-12-02)

Records: [`08/rehearsal/`](08/rehearsal/). Log: [`08/rehearsal/log.md`](08/rehearsal/log.md).
- **The tree:** `SecondaryGWKit-lpf08-2fe8c43`, detached at `2fe8c438`, whose code is `51ed6f69`, parent `d4056584`.
  **S0′ holds:** `git diff --stat 2e6fee05 d4056584` lists `CLAUDE.md` alone, so R33 is the parent.
- **The run:** `levin-phase-floor-08-r34-08-20261202T103054`, launched with R33's command line, the names changed.
  Fingerprint `1b332ffa…`. The lock was held through the replay and the readers and released at 15:04:10Z.
- **R34 against R33:** outside `QuadSourceIntegral` 360,462 value-table rows identical, 0 unclassified differences.
  Inside it 536 of 864 rows moved, each with a call with a knot check, and none moved without one; `total_converged`
  864 → 864; no record's `converged` flipped. The stage took 2.07× R33's.
- **S3 holds,** scored exactly: 0 violations in 864 rows, the largest 0.0447; 21 rows declare less, none fails.
- **S1** 12 of 12 located and honest, worst 0.0477; **S2** $5.66\times10^{-5}$ and $1.57\times10^{-4}$; **S4** 4 of 4
  located, guarding nothing, honest at $2.2\times10^{-5}$–$4.7\times10^{-4}$.
- **The replay** reproduces R34 on 13,177 of 13,177 Levin records and 864 of 864 row totals, with the knot counts. The
  six readers exit 0 and leave R34 unchanged.

### 8.3 The census: 07d's census re-run at the code (prompt 08 §6)

This ran on the Mac Studio, 2026-12-02 to 2026-12-04, by Part C's census agent, from the same tree, Ray-free, with no
lock and no store built, on 06's certified scratch copy of A3 v2. The log is [`08/census/log.md`](08/census/log.md).

**Gate X0:** the parent's code is 07d's; 100 of 100 K0 units (2,110 calls) bit-identical to 07d's census at the parent,
the knot counts absent; the instrument changes nothing (`h-1e-8-0-33853`, where the fix acts, and `h-1e-8-1-14543`, the
K0 unit with the most untouched calls: the user's reading); the code is deterministic. **The projection:** 132,046 s
central, 148,666 s at the highest margin, within 48 h. **The predictions:** `state/predictions.md` (`aea91290…`),
written before the census, its quoted blocks equal to the prompt's.

**The census:** `levin-phase-floor-08-census-20261202T184219`, checkpoint `8817b441…`, 18,560 of 18,560 units in
137,200 s (1.039 of the central projection, 1.73× 07d's), none over budget or in error. It is Part D's "before".

| | Verdict | Numbers |
|---|---|---|
| X10 | holds | 289,482 calls each given the readers' knot list, by hex; 0 given none; 0 reversed spans |
| X1 | holds | 194,859 untouched calls equal 07d's in hex value, abserr, `converged`, `num_regions` and maximum depth; 5,242 untouched rows equal in both totals |
| X8 | holds | 4,293 replay records over 4,278 census calls equal VKDH5's, counts and list SHA-256 included; `R:r31` set aside |
| X2, X3, X5 | hold | 0 Levin leaves with a sign change; 0 violations, 784 skipped phases, all `zero_rate`; 0 gated-solve faults, 16,340 forced partitions |
| X4 | holds, as §9.3.4 predicted | 930 scorings on 508 calls, 0 converged and dishonest; R2-28 0.000132 and 0.000133 (07d 1.10); Part A″'s 493: 492 honest, 1 unconverged (07d 480 / 12 / 1); largest converged ratio 0.888 |
| X6 | holds | 24 of 24 converged and honest against $S_{10}$, at most 0.00137 (07d up to 0.964) |
| X7 | holds | $r_g \le 1$ on all 2,484 pairs, the largest 0.110 |
| X9 | holds | 1,520,517 returned trusted Levin leaves over a knot, each re-solved and declaring $D + \|K-Q\|$ with its value kind |
| `converged` changes, none predicted | fails, descriptively | 7 group calls at `1e-8` newly unconverged at 1.00003–1.0047 of their request; 3 newly converged |

**Descriptive:**
- **Where the fix acts:** group calls 28,140 / 28,019 of 37,325; J calls 9,663 / 9,667 and Y calls 9,566 / 9,568 of
  53,708 each; about 20 million knot-interval solves per rtol on group calls.
- **abserr:** acted group calls median 1.006× 07d's, from 0.235 to 22.5; 35,801 of 38,464 acted analytic calls
  bit-identical.
- **Values:** 55 group calls moved past the sum of the two codes' abserrs, all converged at both (§8.5).
- **Cost:** regions 1.0011× 07d's; unit wall 2.085×.

### 8.4 The review

**The Mac Studio orchestrator** held the agents at planned stops 1, 2 and 3, checked each with readers of its own, and
reviewed Part C in the note's §C.2 checks, **all passing** ([`08/review/review.md`](08/review/review.md)):
- scope: the 4,458 recorded inputs (R33's store, 07d's census and K0 run directories, the scratch copy and VKDH5's
  4,294 replay records) and 61,913 further protected files unchanged by hash before dispatch, at stops 2 and 3 and at
  the end; the worktree clean with `--ignored`;
- S3 exactly, S1, S2 and S4 by its own readers;
- X0 by its own runs (two parent units equal 07d's census; `h-1e-8-0-34019` twice identical and equal to the agent's);
- X1–X10 re-scored from its own index and extract of the checkpoint by an independent review reader, and X10 by an
  independent draw of 24 calls re-read from captured integrands: every verdict and figure equal to the agents';
- the records: every agent's deviations, each classified and accepted.

### 8.5 The 55 calls (refs8) and the f[1] leaves

**refs8** ([`08/review/refs8/`](08/review/refs8/); `levin-phase-floor-08-refs8-20261204T103124`, 3 h 11 m, Ray-free):
55 captures at the code, each equal to 08's census; split FCC at r1 and r2 on all, QAWO where projected within 30
minutes; the reference split FCC at r2, its spread at most $7.5\times10^{-5}$ of each move. The agent's scorer and the
orchestrator's own ([`08/review/refs8_check/`](08/review/refs8_check/)) agree: **07d understates on all 55** (1.676 to
22.38 times its abserr, median 3.08), **08 is honest on all 55** (at most 0.00293). Five are refs7's; 50 are 07d
understatements on converged census calls not referenced before.

**The f[1] leaves** ([`08/review/sine/`](08/review/sine/); `levin-phase-floor-08-sine-run-20261207T092949`, 1 h 46 m,
Ray-free): Part A's leaf measurement on 480 trusted Levin leaves of the Y calls, drawn with a seed written first, every
capture and re-formed $K$, $Q$ and $m$ equal to the census; all settled, 207 scored. The orchestrator's own re-score
([`08/review/sine_check/`](08/review/sine_check/)) equals every cell.
- **Against the leaf's declaration** ($e'_{08}$, its `budget_err`): 207 bounded, 0 understate, the largest 0.224.
- **Against $D + |K-Q|$ alone:** 12 understate, 1.11–9.16, each bounded by `budget_err`'s other terms.
- **$K$ against $Q$:** at 5–19 knots, where $K$ is returned, $K$ is closer on 39 leaves and $Q$ on 55; at 1–4 knots 25
  and 46. On Part A's group and f[0] leaves at 5–19 knots $K$ was closer more often.

### 8.6 The laptop's re-checks (2026-12-08)

By the laptop orchestrator, from the copied records, against committed records the agents did not write
([`08/laptop_rechecks/`](08/laptop_rechecks/)):
- **The copy.** An inventory of every file of Part C's records and run directories was taken on the Mac Studio and
  classified against the agents' kept lists before anything was copied: 1,749 records and 15 run files, all matching
  the Mac Studio's SHA-256 on the laptop after the copy and after placing (`copy_back.sha256`); 914 files git already
  holds, listed; the rehearsal's three directories kept whole, listed file by file.
- **X4** on R2-28 at 0.000132010633471213, equal to §9.3.5's value and abserr, and on (Rb) `h-1e-7-2-21710` #3 at
  $6.3558\times10^{-5}$, from census records read from the checkpoint (`ck_lines.jsonl`, `525d9410…`, kept on the laptop)
  against Part A's committed references, each equal to the agent's (`recheck_x4x6.out`).
- **X6** on `b-1e-7-0-35070` #4 and `b-1e-7-3-38538` #3 against 06b's committed $S_{10}$, equal to the agent's.
- **Two rehearsal rows,** read from R33's and R34's stores with `immutable=1` (`rows_read.out`): the untouched row
  $(3.16\times10^5, 10^5, 3.16\times10^5)$, $z = 1.75\times10^9$, equal in hex in both stores and both committed
  tables; the most-moved row $(10^6, 10^5, 10^6)$, $z = 47846.4$, its three ratios (0.0920, 0.0868, 0.0447) recomputed
  exactly (`recheck_rows.out`).

### 8.7 The user's rulings

The board's Decisions **08 Part A stop** to **08 Part C**:
- the fix is VKDH5, with $K$'s own error not added, knots on every analytic component, $K$ negated on a reversed span,
  and X10 added;
- at stop 1 *"Yes, please continue"*; at stop 2 *"Yes, please accept these readings and launch the census"*; at stop 3
  *"Yes, please go ahead with your proposed six steps"*; on the f[1] measurement *"Yes, please send those answers, as you
  recommend. Fix the naming error at the records commit."*; after the review *"Yes, accept both and start the
  copy-back"*; on the issues *"Yes, go ahead with the issue rulings as recommended"*;
- `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`, `[07d-trusted-q-beats-cc93-on-knotted-group-leaves]` and
  `[08-addendum-k-unmeasured-on-sine-component-leaves]` close;
- `[08-k-loses-to-q-on-three-bessel-cos-component-leaves]`, `[08-analytic-knot-redeclaration-leaves-abserr-unchanged]`,
  `[08-knot-redeclared-leaves-outside-x9]` and `[08-quadsource-knots-read-through-private-attributes]` open;
  `[07d-knot-readers-miss-the-three-bessel-sine-component]` narrows;
- R29–R34 are kept, with the census run directories of 07a–08 and A3 v2's scratch copy, for Part D.

### 8.8 The fact-finding for G3 (prompt 08 Part D, Mac Studio, 2026-12-08)

Records: [`08/factfinding/`](08/factfinding/). Log: [`08/factfinding/log.md`](08/factfinding/log.md). By one measuring
session in the worktree `SecondaryGWKit-lpf08-5034f45` at Part D's dispatch SHA `5034f45b` (code `51ed6f69`), Ray-free,
with no lock and no store built, on 08's census as its "before"; five registered runs (`d-cap20`, `d-cap22`, `d-cap24`,
`d-cap28`, `d-atol`), 11.5 minutes of cap runs against the 12-hour stop. Every replay at cap 20 equals the census bit for
bit (the cap unit's 23 calls; D-atol's 100 units). Ten deviations, each classified. The rules were fixed before any
replay (`state/rules_d.md`).
- **D-cap:** one census call has a leaf at `depth_max`, `h-1e-8-0-12783` group #4 (14 unchecked leaves at depth 20);
  at caps 22, 24 and 28 it stays unconverged at 2.5723 of its request, from cap 24 at depth 22 with no leaf at the cap and
  every leaf floor-limited; its value moves by $1.7\times10^{-7}$ of the summed abserrs.
- **D-atol:** the per-region length-share `local_atol` test is gone (since 06c); `atol` enters only as the larger term
  of each call's request, a share formed before the $1+z$ scaling. Group calls: the larger term on 28,430 / 31,551 of
  37,325 (`1e-7` / `1e-8`), deciding convergence on 13,180 / 25,952; never on analytic calls. The 210 referenced calls
  where it decides are honest.
- **D-conv:** 20 unconverged calls, all over their request (`1e-7`: 1 floor-limited; `1e-8`: 8 node-limited, 1 at the
  cap, 1 stopped leaf, 9 floor-limited); none within it, none infinite. Rows: `total_converged` false on 1 / 17;
  `total_abserr > rtol·|total|` on 6,183 / 7,704, mostly where the scaled `atol` shares (4,308 / 5,193) or
  `numeric_quad` set the error; cancelling with every call within its request on 400 / 264.
- **D-rtol:** over 9,280 rows $|T_7 - T_8|/e_7$ has median 0, p99 0.278, maximum 26.3; the 49 rows over 1 are all seam
  rows with no Levin class (26 `numeric_quad` alone); 312 referenced calls honest at both rtols; `1e-7` 2.3 % fewer
  regions, 0.8 % less wall.

**The laptop orchestrator's checks** (note §D.2; [`08/factfinding_orchestrator_check/`](08/factfinding_orchestrator_check/)):
scope clean; the D-cap population and the agent's cap records read from the checkpoint; the cap unit re-run at caps 20
and 28 (on the user's word), all 23 calls equal to the census and to the agent's cap-28 run; the D-atol code reading and
all record-level counts; D-conv's 20 calls, row counts and classes (five classed by hand); D-rtol's distribution, 20
rows recomputed exactly and 213 referenced pairs re-scored — every figure equal to the agent's. The copy-back
(`08/laptop_rechecks/partD/`): 204 files, each equal to its SHA-256. The board's §2.4 is the G3 write-up.

### 8.9 Gate G3, answered (2026-12-08)

The board's §2.4 and Decisions **G3**. On the orchestrator's recommendation, as given: L2 closed (layer 2 not needed);
`DEFAULT_LEVIN_MAX_DEPTH = 20` kept as a cost guard; the `local_atol` question closed, and what absolute bound a row
requests opened (`[08D-atol-share-is-formed-in-unscaled-units]`); `total_converged` documented as meaning that every
Levin call met its own request, a row-level definition after the `atol` question (`[08D-total-converged-does-not-speak-for-numeric-quad]`
opened; `[06m-calls-flagged-unconverged-within-their-request]` closed; `[07c-stopped-leaf-declaration-overstates]` and
`[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]` narrowed); `rtol = 1e-7` kept
(`[08D-numeric-quad-moves-beyond-its-declared-error-between-rtols]` opened). The constant's comment and
`total_converged`'s documentation are for a short prompt of their own.
