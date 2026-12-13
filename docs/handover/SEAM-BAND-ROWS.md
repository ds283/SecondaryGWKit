# The seam-band rows the oracle disagrees with, at A3 v2's code and at today's

**Measured:** 2026-12-13, 09:10–09:30 UTC, on the Mac Studio (`mps026298`; Python 3.13.16).
- The checkout `handover-remedial` was at the dispatch SHA `c9a59b066dfcdace110d51ffd343a1250e47617f`, clean at the
  start and at the end.
- Read-only throughout: no Ray, no lock, no store write, no pipeline code.

**Campaign:** [`prompts/handover`](../../prompts/handover/README.md), board item **15**, prompt 15. It answers the open
question in `[11-seam-band-rows-deviate-from-the-oracle-by-up-to-two-orders]`.

**Records:**
- [`a3-v2/seam-rows/`](a3-v2/seam-rows/) holds `out/`, `scripts/` and `state/`, with `issues.md`.
- A path `var/handover-15/…` below is that directory on the Mac Studio.
- `tmp/joined_15.jsonl` (19.5 MB, SHA-256 `e05a9320…`) stays there. It is the join, by hex, and `join_15.py`
  regenerates it.

**Inputs:**
- **A3 v2** (`var/datastores/handover-A3-v2-lambdacdm*`, fingerprint `0e32f24a…`), opened `mode=ro`.
- **`levin-phase-floor` 08's census**:
  - its checkpoint `var/runs/levin-phase-floor-08-census-20261202T184219/checkpoint.jsonl` (`8817b441…`, 3.78 GB,
    streamed one line at a time);
  - its worker pickles, read at the checkpoint's pointers for 77 rows only;
  - Part D's index `var/levin-phase-floor-08/factfinding/state/index/rows.jsonl` (`5e608395…`).

**The three trees.**
- **A** is A3 v2 as stored, before B1 and before every `levin-phase-floor` change.
- **H7** is the census at `rtol = 1e-7`, at 08's code (`51ed6f69`).
- **H8** is the census at `rtol = 1e-8`.
- **"Today's code" means 08's.** That 08's code computes what today's does is prompt 15 §0's premise, from `levin-phase-floor`
  09's `CLAUDE.md` rule 7 pair (R35 against R34). This prompt did not re-check it.

---

## 0. Result

**Complete, with no stop.**
- **The Gate held**, and the census's scope is stated from its records (§2).
- **The join holds** for all 9280 rows at both `rtol`s. Every stored `total` in the census's checkpoint equals A3 v2's
  bit for bit (§3).
- **`state/rules.md` was written before any listing**, at 09:19:33 UTC, SHA-256 `5f154949…`. Every bound in it names
  its source (§4).
- **A3 v2, its sidecar, the census's run directory and Part D's index are byte-identical before and after**: 160 files,
  by SHA-256, size and mtime (§9).

**What was found, stated:**
- **The listing.** 824 seam-band rows are listed: those with $\rho > 0.1$ at A or at H7, together with the 20 largest
  $\sigma$ at A and at H7. The top-20 sets add no row of their own.
- **At A:** 677 N, 116 D and 31 U.
- **At H7:** 748 N, 41 D and 35 U.
- **At H8:** every listed row keeps its H7 class.
- **One more D row at H7** lies outside the listing: 42 D in all over the whole seam band.
- **The 96.9 row is D at A and N at H7.** At today's code its $\rho$ is $7.2\times10^{-2}$ and its $\sigma$ is
  $3.2\times10^{-5}$.
- **The 20.5 row is N at A and N at H7.** Its $\rho$ at H7 is $8.9\times10^{-3}$.
- **The 17.8 row is the seam band's largest $\rho$ at H7**, 20.17. It is N at A and at H7, with $\sigma = 2.8\times10^{-2}$
  against $\tau = 3.2\times10^{-2}$.
- **Every D row at H7 is a row where the oracle reports itself unconverged.**
  - All 42 are D at A, H7 and H8.
  - All 42 are at $z_{\rm response}$ $1.1\times10^{10}$–$1.1\times10^{11}$.
  - In 41 of them $k = r$ is one of the two largest $k$, and $q$ is one of the three smallest.
  - For each, `analytic_rad`'s own `converged` flag is False at A and in the census.
  - In 40 of the 42, $\delta$ at H7 is within the oracle's own declared `abserr`.
  - `total` is converged, its `total_abserr` is $\le1.6\times10^{-2}\,\delta$, and no row moves from H7 to H8 beyond the
    two `total_abserr`s.
- **Of the 308 listed rows with $\rho > 0.1$ at H7**, 307 have the oracle's own `converged` flag False. The one that
  does not is N, with the oracle at $4\times10^{-4}$ of its envelope.
- **In the oracle-limited decades** $10^5$–$10^9$, the bound is 7.9–9.6, read off the population it judges (§4). There,
  N and U say little about whether `total` is right (§8).

---

## 1. The Gate ([`gate_15.txt`](a3-v2/seam-rows/out/gate_15.txt))

| Item | Found |
|---|---|
| Dispatch commit on `origin/handover-remedial` | `git branch -r --contains c9a59b06` lists `origin/handover-remedial`; `git ls-remote origin refs/heads/handover-remedial` returns `c9a59b06…`; the local ref `origin/handover-remedial` is `c9a59b06…`. Checked without fetching |
| Checkout at it | `HEAD` = `c9a59b066dfcdace110d51ffd343a1250e47617f` |
| `git status --short` | empty |
| `runregistrykit list` | 145 runs, 145 finished; nothing `running` or stale |
| `runregistrykit store show` A3 v2 | kind `registry`, problems none, fingerprint `0e32f24a2dc2f4c9ac34f7522f9c228da790096c068b8c3109d58416f8b21d56`, the one run naming it `handover-07-a3-v2-20261022T211155` (`done`) |
| `rows.jsonl` | `5e608395e02671be979097c7f7d17c4ee3de67513f8a2a24cf64bcce9b1ac9f4`, 18,560 lines |
| `header.json` | names the checkpoint `…/levin-phase-floor-08-census-20261202T184219/checkpoint.jsonl` at `8817b441…`; the checkpoint hashes `8817b441023af67303b99e2bddd43ddd44a857dea3372df6f3bccfc5324d5d22` |
| No `var/handover-15/` | absent at 09:10:55 UTC, recorded before it was made ([`gate_absent_before_mkdir.txt`](a3-v2/seam-rows/out/gate_absent_before_mkdir.txt)) |

**Disk:** 59 GiB free (94 % used). The prompt wrote about 25 MB.

**A3 v2's files** hash as `A3-V2-VERIFICATION.md` §5.2 records them (`state/protected_before.txt`).

---

## 2. What the census rebuilt, and what it read ([`state/census_scope.md`](a3-v2/seam-rows/state/census_scope.md))

The scope was established from the scripts the census ran and from one unit's checkpoint record.
- **The scripts.** `harness.py`, `rebuild.py`, `rerun.py` and `worker.py` are byte-identical to the committed copies
  under `docs/levin-phase-floor/07d/census/scripts/` and `08/census/scripts/`. Every unit records their SHA-256.
- **The unit record.** The checkpoint's line 0, unit `h-1e-7-2-32862`.
- `census_scope.md` quotes the lines it relies on.

**In three lines:**
1. **Rebuilt in-process at 08's code** (tree h `2fe8c438`, code `51ed6f69`; every one of the 18,560 units records that
   `tree_head`, clean):
   - `QuadSourceIntegral`'s whole evaluation: its partition, groups, `total` and `analytic_rad`;
   - `QuadSource`;
   - the WKB producers `GkWKBIntegration` and `TkWKBIntegration`, re-run from their stored initial data;
   - `GkSource` and `GkSourcePolicyData`;
   - the transfer functions' consumers, `TkSourceFunctions` and `GkSourceFunctions`;
   - the Bessel phase objects.
2. **Read as stored**, from 06's certified read-only scratch copy of A3 v2 (route (B); the census's own verification
   finds the copy EQUAL to its certification at every check):
   - the numeric $T_k$ rows (`TkNumericIntegration`) and the numeric $G_k$ values (`GkNumericValue`);
   - the WKB producers' starting data;
   - the background model, the exit times, the source and response grids, the tolerances, the solvers and the tags;
   - the stored `QuadSourceIntegral` row, kept only for comparison.
3. **The partition at 08's code is not in the checkpoint.**
   - The checkpoint's `result` is `_slim_result`, which holds the totals and `analytic_rad`. Every key named
     `partition` in the checkpoint is a Levin route counter (`route_07a.partition`), not the integral's partition
     ([`step3_partition_key.txt`](a3-v2/seam-rows/out/step3_partition_key.txt)).
   - The partition is in the worker pickles' `result_full` (`worker.py` 3679). This prompt read it there for the 77 rows
     of §6 (each pickle record's SHA-256 checked first), with a restricted unpickler that admits numpy's array globals
     only ([`pickle_globals_15.txt`](a3-v2/seam-rows/out/pickle_globals_15.txt)).
   - In those 77 rows, at H7 and at H8, the partition holds a `handover` record and no clamp gap: 190 sub-intervals,
     every `clamp_gaps_log1pz` empty ([`checks_doc_15.txt`](a3-v2/seam-rows/out/checks_doc_15.txt)). No A3 v2
     partition holds a `handover` record.

**What "today's code" therefore covers.** It covers everything downstream of the stored numeric $T_k$ and $G_k$ rows
and the stored grids. An error in those stored numeric rows is common to A, H7 and H8, and this prompt cannot see it.

---

## 3. The join ([`join_15.txt`](a3-v2/seam-rows/out/join_15.txt), script [`join_15.py`](a3-v2/seam-rows/scripts/join_15.py))

Every check holds.
- **A3 v2:** 9280 `QuadSourceIntegral` rows at $(10^{-32}, 10^{-7})$, none at any other pair. Every partition and
  `analytic` block parses.
- **The index:** 18,560 lines, 9280 at each `rtol`, every one `done`, and each joined to exactly one A3 v2 row on
  `<shard>-<serial>`, one to one.
- **The checkpoint:** 18,560 unit records, exactly one per unit, every one `done`, at `tree_head` `2fe8c438`, clean,
  with `rebuild_checks_all_hold`. Streaming it re-derives its SHA-256 as `8817b441…`.
- **Bit for bit:**
  - For every unit at both `rtol`s, the checkpoint's stored-row `total` equals A3 v2's `total` (`float.hex`). So do
    `total_abserr` and `total_converged`.
  - The index's seven result fields equal the checkpoint's `result`.
- **The census's `analytic_rad` against A3 v2's.**
  - **At `1e-7`:** it differs in bit pattern on 6749 of 9280 rows. $|{\rm census}/{\rm A}-1|$ has median
    $6.7\times10^{-9}$ and maximum $2.0\times10^{-3}$, and exceeds $10^{-6}$ on 672 rows.
  - **At `1e-8`:** it differs on 7297 rows, with maximum $0.68$, exceeding $10^{-6}$ on 977.
  - $E$ and $\sigma$ are therefore taken per tree, as §2 of the prompt directs.

---

## 4. The bounds ([`state/rules.md`](a3-v2/seam-rows/state/rules.md))

**When `rules.md` was written.**
- SHA-256 `5f1549498fd0fe1216c36c232e60d771871022ad2693ac7b5a3141fb8cc1a41f`, mtime 2026-12-13 09:19:33 UTC.
- It was written after the join and the decade distributions
  ([`distributions_15.txt`](a3-v2/seam-rows/out/distributions_15.txt), [`tau_15.txt`](a3-v2/seam-rows/out/tau_15.txt)).
- It was written before `listing_15.py` first ran (09:20:37). `listing_15.py` prints the hash it read.

$\tau = 10\times\max(\tau_{\rm seam}, \tau_{\rm oracle})$.

**$\tau_{\rm seam} = 3.623\times10^{-3}/(9/8) = 3.2204\times10^{-3}$.**
- $3.623\times10^{-3}$ is [SEAM-RESIDUE.md](SEAM-RESIDUE.md) §1's largest $|D|$ over every shape and rung, `together`
  at 980. It is in units of $N = -\tfrac98\,{\rm total}/{\rm predicted}$ ([HANDOVER-B1.md](HANDOVER-B1.md) §2).

**$\tau_{\rm oracle}$** is the decade's p99 of $\rho$ at A over its rows with no Levin sub-interval. Where there are
fewer than 20 such rows, it is the p99 of $\sigma$ at A over all the decade's seam rows, and the decade is marked `*`.
- The no-Levin counts reproduce §5.6's: 12, 85, 204, 460, 512, 512, 576 and 128 at $10^9$–$10^{16}$, and 0 below.
- So do the seam band's median and maximum of $\rho$: $5.314\times10^{-4}$ and 96.94 over 6080 rows.

| decade | rows | no-Levin | $\tau_{\rm oracle}$ (source) | $\tau$ |
|---|---:|---:|---|---:|
| $10^5$* | 576 | 0 | 0.9251 (p99 $\sigma_A$, all) | **9.25** |
| $10^6$* | 512 | 0 | 0.8303 (p99 $\sigma_A$, all) | **8.30** |
| $10^7$* | 512 | 0 | 0.8124 (p99 $\sigma_A$, all) | **8.12** |
| $10^8$* | 576 | 0 | 0.9591 (p99 $\sigma_A$, all) | **9.59** |
| $10^9$* | 512 | 12 | 0.7890 (p99 $\sigma_A$, all) | **7.89** |
| $10^{10}$ | 576 | 85 | $3.23\times10^{-4}$ (p99 $\rho_A$, no-Levin) | **$3.22\times10^{-2}$** (seam) |
| $10^{11}$ | 512 | 204 | $1.54\times10^{-4}$ | **$3.22\times10^{-2}$** (seam) |
| $10^{12}$ | 576 | 460 | $8.21\times10^{-4}$ | **$3.22\times10^{-2}$** (seam) |
| $10^{13}$–$10^{16}$ | 1728 | 1728 | $5.3\times10^{-6}$–$1.2\times10^{-5}$ | **$3.22\times10^{-2}$** (seam) |

**In the `*` decades the bound is not a bound on `total`'s error.** It is read off the population it judges, as §2 of
the prompt says, and it admits $\delta$ up to eight to ten times the local envelope. `rules.md` says so before the
listing.

**How the definitions were applied** (`rules.md` §1).
- A triple's list is all 145 of its rows, every band.
- It is ordered by the stored `redshift.z` of the `z_response_serial`, and matched by serials.
- In the seam band 5952 rows have 4 neighbours, 64 have 3 and 64 have 2.
- A sign change counts over the same window as $E$. The adjacent-only test is recorded beside it.

---

## 5. Counts by decade ([`seam_rows_15.txt`](a3-v2/seam-rows/out/seam_rows_15.txt) item 3, [`rows_15.csv`](a3-v2/seam-rows/out/rows_15.csv))

Listed rows and their classes N / D / U:

| decade | listed | A: N / D / U | H7: N / D / U | H8: N / D / U |
|---|---:|---|---|---|
| $10^5$* | 150 | 147 / 0 / 3 | 147 / 0 / 3 | 147 / 0 / 3 |
| $10^6$* | 114 | 105 / 0 / 9 | 105 / 0 / 9 | 105 / 0 / 9 |
| $10^7$* | 126 | 118 / 0 / 8 | 118 / 0 / 8 | 118 / 0 / 8 |
| $10^8$* | 151 | 140 / 0 / 11 | 140 / 0 / 11 | 140 / 0 / 11 |
| $10^9$* | 126 | 126 / 0 / 0 | 126 / 0 / 0 | 126 / 0 / 0 |
| $10^{10}$ | 103 | 20 / 83 / 0 | 65 / 38 / 0 | 65 / 38 / 0 |
| $10^{11}$ | 36 | 12 / 24 / 0 | 30 / 3 / 3 | 30 / 3 / 3 |
| $10^{12}$ | 18 | 9 / 9 / 0 | 17 / 0 / 1 | 17 / 0 / 1 |
| $10^{13}$–$10^{16}$ | 0 | – | – | – |
| **all** | **824** | **677 / 116 / 31** | **748 / 41 / 35** | **748 / 41 / 35** |

- **From A to H7:** D→D 41, D→N 71, D→U 4, N→N 677, U→U 31.
- **From H7 to H8,** every listed row keeps its class.
- **Over every seam-band row, listed or not** ([`class_all_15.txt`](a3-v2/seam-rows/out/class_all_15.txt)): D is 172 at
  A, 42 at H7 and 42 at H8. The one D row at H7 outside the listing is `3-809`, with $\sigma = 3.31\times10^{-2}$
  against $\tau = 3.22\times10^{-2}$.
- **Which test makes a listed row N at H7.** A sign change in the window is enough for 617 of the 748. Both tests hold
  for 126, and $|{\tt analytic\_rad}| \le E/10$ alone holds for 5.
  - Over the listed rows, a sign change occurs within the window in 782 of 824.
  - With the adjacent nodes only, it occurs in 630.

---

## 6. Every row with $\rho > 1$ at A ([`seam_rows_15.txt`](a3-v2/seam-rows/out/seam_rows_15.txt) item 4)

**249 rows.** By decade they are $10^5$ 46, $10^6$ 35, $10^7$ 41, $10^8$ 52, $10^9$ 39, $10^{10}$ 34 and $10^{11}$ 2.
- **From A to H7:** D→D 27, D→N 3, N→N 205, U→U 14.
- **At H7,** 217 of them still have $\rho > 1$ and 28 have $\rho \le 0.1$.
- **The oracle's flag at A:** False on 224 of the 249.

The named ones:

| row | $z_{\rm response}$ | $k$, $q$, $r$ (/Mpc) | $\rho_A$ | class, $\sigma$ at A | $\rho_{H7}$ | class, $\sigma$ at H7 | $\tau$ |
|---|---:|---|---:|---|---:|---|---:|
| `0-33627` (the 96.9) | 1.104e10 | 3.045e7, 3.092e6, 3.045e7 | 96.94 | **D**, 4.22e-02 | 7.24e-02 | **N**, 3.16e-05 | 3.22e-02 |
| `1-10932` (the 20.5) | 2.304e8 | 9.558e7, 9.851e5, 9.558e7 | 20.52 | **N**, 6.40e-02 | 8.93e-03 | **N**, 2.79e-05 | 9.59* |
| `2-21499` (the 17.8) | 3.964e10 | 3.000e8, 9.851e5, 3.000e8 | 17.77 | **N**, 2.49e-02 | 20.17 | **N**, 2.83e-02 | 3.22e-02 |

**The 96.9.**
- **At A,** `total` is $+8.59\times10^{-20}$ against `analytic_rad` $-8.95\times10^{-22}$, with $E = 2.05\times10^{-18}$.
  So $\delta_A = 4.2\%$ of $E$, against a stored `total_abserr` of $7.2\times10^{-24}$.
- **At H7,** `total` is $-8.30\times10^{-22}$.
- The oracle is converged at both, at $4\times10^{-4}$ of its envelope.

**The 20.5.**
- **At A,** `total` is $-1.35\times10^{-22}$ against `analytic_rad` $+6.89\times10^{-24}$ and
  $E = 2.21\times10^{-21}$ (`total_abserr` $1.2\times10^{-25}$).
- **At H7,** `total` is $+6.95\times10^{-24}$.
- The oracle is converged.

**The 17.8.** The oracle is unconverged. Its declared `abserr`, $3.8\times10^{-19}$, exceeds $E = 1.36\times10^{-19}$.

The full 249-row table, with $\sigma$ at H8 and the near-zero tests, is item 4 of
[`seam_rows_15.txt`](a3-v2/seam-rows/out/seam_rows_15.txt).

---

## 7. Every D row at H7, with its records (item 5; full records [`records_15.txt`](a3-v2/seam-rows/out/records_15.txt))

**42 rows**: 39 at $10^{10}$ and 3 at $10^{11}$. The records that bear on them:

| record | over the 42 |
|---|---|
| class at A / H8 | D / D, all 42 |
| $(k, q, r)$ | $k = r = 3\times10^8$ with $q \in \{10^5, 3.14\times10^5, 9.85\times10^5\}$: 29; $k = r = 9.56\times10^7$ with $q \in \{10^5, 3.14\times10^5\}$: 12; $(10^5, 3\times10^8, 3\times10^8)$: 1 (`3-809`) |
| `total_converged` at H7 and H8 | True, all 42 |
| `total_abserr` at H7 against $\delta_{H7}$ | at most $1.65\times10^{-2}\,\delta$ |
| the move from H7 to H8 against the two `total_abserr`s | within them in 42 of 42: no row is quadrature-limited |
| `analytic`'s `converged` at A, and the census's at H7 | **False, all 42** |
| `analytic`'s `abserr` at A, against $\lvert{\tt analytic\_rad}\rvert$ | $6.3\times10^{-2}$ to $3.4\times10^{2}$ |
| $\delta_{H7}$ against the oracle's declared `abserr` at H7 | within it in 40 of 42; above it in `1-10806` (1.78×) and `1-10841` (1.66×) ([`d_rows_oracle_15.txt`](a3-v2/seam-rows/out/d_rows_oracle_15.txt)) |
| oscillatory factors in A's last Levin sub-interval | 2 in 40 rows, 3 in 2 |
| A's largest clamp gap | $1.48\times10^{-2}$ or $2.26\times10^{-2}$ in $\log(1+z)$ |
| H7 group calls' largest `max_depth` (from the checkpoint's `calls`) | 4–14, against `depth_max` 20; no leaf at `depth_max`, and every group call converged ([`checks_doc_15.txt`](a3-v2/seam-rows/out/checks_doc_15.txt)) |
| H7 partition's `handover` record (pickle `result_full`) | present in all 42, `Tq`/`Tr` with `z_init`, `z_switch` and `handover_continuity` |

One line per row: item 5a of [`seam_rows_15.txt`](a3-v2/seam-rows/out/seam_rows_15.txt). **The 35 listed U rows at
H7** carry the same records in item 5b and in [`records_15.txt`](a3-v2/seam-rows/out/records_15.txt).
- 21 of them have the oracle unconverged at A.
- None moves from H7 to H8 beyond its `total_abserr`s.
- All have `total_converged`.

---

## 8. Beside verification §5.6 (item 6)

| seam band, 6080 rows | median $\rho$ | max $\rho$ | no-Levin rows (2489): median $\rho$, max |
|---|---:|---:|---|
| §5.6, as published (A) | 5.314e-04 | 96.94 | 4.98e-06, 6.43e-03 |
| A, re-taken | 5.314e-04 | 96.94 (`0-33627`) | 4.983e-06, 6.431e-03 |
| **H7** | **1.017e-05** | **20.17** (`2-21499`) | **4.983e-06**, 7.527e-03 |
| H8 | 1.019e-05 | 20.17 (`2-21499`) | 4.984e-06, 7.527e-03 |

- **Stratum 0 at H7 and H8** is taken by A's partition. The census's own partition is not in its checkpoint.
- **The medians by decade fall from A to H7** at $10^5$–$10^{11}$, from $3.1\times10^{-4}$–$9.5\times10^{-3}$ to
  $6.4\times10^{-6}$–$3.6\times10^{-3}$. They are unchanged at $10^{12}$ and above.

**How far `total` moved from A to H7** ([`a_vs_h7_15.txt`](a3-v2/seam-rows/out/a_vs_h7_15.txt)).
- Over the seam band, 3165 of 6080 rows moved by more than the sum of the two `total_abserr`s, up to 27 % of $E$.
- 2377 rows are bit-identical, every row at $10^{13}$ and above among them.
- Of the 71 listed rows that go from D at A to N at H7, every one moved beyond the two `total_abserr`s. The median
  move is $6.6\times10^{-2}\,E$.

---

## 9. The store and the census's records, before and after

[`state/protected_before.txt`](a3-v2/seam-rows/state/protected_before.txt) (09:11),
[`state/protected_after.txt`](a3-v2/seam-rows/state/protected_after.txt) (09:26) and
[`state/protected_final.txt`](a3-v2/seam-rows/state/protected_final.txt) (09:31, after the last read) are identical
(`diff` rc 0). Each lists SHA-256, size and mtime of 160 files:
- A3 v2's primary, its four shards and its sidecar;
- every file of the census's run directory: the checkpoint, the 16 worker pickles, specs, logs and events, 150 files;
- every file of Part D's index, including `rows.jsonl` and `header.json`.

No `-wal` or `-shm` file appeared. `git status --short` was empty at the start and at the end, and `HEAD` was
`c9a59b06…` throughout ([`end_checks_15.txt`](a3-v2/seam-rows/out/end_checks_15.txt)).

---

## 10. What this settles, and what it does not

**Settled, by measurement on these records:**
- **The census pairs each A3 v2 row with its own re-evaluation.** Its stored totals are A3 v2's bit for bit, at both
  `rtol`s.
- **The tail of 11's statistic at A is not present at today's code in the same form.**
  - The seam band's maximum $\rho$ falls from 96.94 to 20.17.
  - The median falls from $5.3\times10^{-4}$ to $1.0\times10^{-5}$.
  - The 96.9 and 20.5 rows have $\rho_{H7} = 7.2\times10^{-2}$ and $8.9\times10^{-3}$, and $\sigma_{H7}$ of order
    $10^{-5}$.
  - Their stored `total`s at A were off by 4.2 % and 6.4 % of the local envelope, far beyond the stored
    `total_abserr`. Each is a converged-oracle row.
- **At today's code, a large disagreement with the oracle is, with one exception, a row where the oracle reports itself
  unconverged.**
  - Of the 308 listed rows with $\rho > 0.1$ at H7, 307 have `analytic`'s `converged` False.
  - The exception, `3-914`, has the oracle at $4\times10^{-4}$ of its envelope.
  - Every row with $\rho > 1$ at H7 (217) has the oracle unconverged.
- **All 42 D rows at H7 are rows where the oracle reports itself unconverged.**
  - In 40 of them the oracle's declared error covers $\delta$.
  - `total` is converged, and its declared error is $\le1.65\times10^{-2}\,\delta$.
  - H7 and H8 agree within their declared errors.
  - These records do not show the quadrature as the source of $\delta$. They do not show the oracle as its source
    either: an unconverged oracle's `abserr` is not a bound.
- **No row at H7 is D where the oracle is converged.** At $10^{10}$ and above, 3291 seam-band rows have the oracle's
  flag True at H7. Their largest $\sigma$ is $5.7\times10^{-4}$, below $\tau_{\rm seam}$ itself, and their largest
  $\rho$ is the 96.9 row's $7.2\times10^{-2}$ ([`checks_doc_15.txt`](a3-v2/seam-rows/out/checks_doc_15.txt)). The
  oracle's flag is False on 605 of the 6080 seam-band rows at H7, and on 938 at A.

**Not settled:**
- **Whether the 42 D rows' `total`s are right.** Neither the oracle nor the bound can say.
  - The oracle is unconverged at every one of them.
  - In `1-10806` and `1-10841`, $\delta$ exceeds even its declared error.
  - Settling them needs a reference that converges there. This prompt has none.
- **The 35 listed U rows at H7.** They are reported with their numbers and not argued into N or D.
- **The oracle-limited decades** $10^5$–$10^9$ (667 listed rows).
  - $\tau$ there is 7.9–9.6, read off the population it judges. 229 rows classed N at H7 have
    $\sigma > 3.22\times10^{-2}$, up to $\sigma = 1.13$.
  - The N there is mostly decided by a sign change of `analytic_rad` within two response nodes. That is common at
    these $k$: 782 of the 824 listed rows have one.
  - **An N in a `*` decade is not evidence that `total` is accurate.**
- **Errors common to A, H7 and H8.** The census read the numeric $T_k$ and $G_k$ rows, the grids and the background as
  stored. Any error in them is in all three trees, and an oracle comparison of the same rows cannot see it.
- **Whether 08's code is today's.** This rests on prompt 15 §0's premise (09's rule-7 pair) and was not re-checked here.
- **Whether the seam-band rows' `total`s are accurate to the $10^{-4}$–$10^{-3}$ of $N$ that E1 and E2 tune against.**
  - $\sigma$ is measured against the local envelope of an oracle with its own deficit, not against $N$.
  - The classes are statements against $\tau = 3.22\times10^{-2}$, ten times the seam's known residue, not against
    $10^{-4}$.
  - The largest $\sigma$ of any N row at $10^{10}$ and above is $2.8\times10^{-2}$ (`2-21499`, whose oracle is
    unconverged).
  - Where the oracle is converged there, the largest $\sigma$ is $5.7\times10^{-4}$.

This document recommends nothing about the production build.
