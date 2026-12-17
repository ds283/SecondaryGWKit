# The phase repair, certified at store level (`handover` prompt 24)

**Written:** 2026-12-17, on the Mac Studio, by the executing Part B session; reviewed on the laptop by the
orchestrator, whose checks, explanations and additions are §8 (Part B's text is otherwise as it wrote it, but for
pointers to §8). **Verdict: both pairs certify.** P1, P2 and P4 hold; every P3 move beyond its prediction is located and
explained (§8.2). Every number traces to a file under `certification/out/`, named in brackets. Each such
file names its trees, stores and reading SHA-256 in [`certification/out/PROVENANCE.md`](certification/out/PROVENANCE.md).

**The pairs (CLAUDE.md rule 7: before and after, compared by physical identity with `tools/store_value_diff.py`):**
- **L**, LambdaCDM: L-b (tree `261f53eb0`) against L-a (tree `3329c5da7`); 3 $k$ over $10^5$–$10^6$, `zend 250`.
- **Q**, QCD: Q-b against Q-a; 3 $k$: $3.6405\times10^6$, $3.3048\times10^7$ and $3\times10^8$ /Mpc, `zend 250`.
- **B-R35**: a rebuild of R35 at `9ac989ae` against L-b, no `--pair`. **R35 itself no longer exists** (retired
  2026-12-13); see [`certification/issues.md`](certification/issues.md) §1 and §5 below.

Both pairs were compared with `predictions.md` §P2's three `--pair` specs, verbatim. Exit codes: **L 1, Q 1, B-R35 1**
(1 = not value-identical, as predicted: the repair's classes differ, and every pair differs in timing and `label`).
The four paired builds and the rebuild ran under one hold of the rehearsal lock.

---

## 1. The answers

**Q1. Is everything outside the phase repair's classes bit-identical? Yes, in both pairs: no outside class differs in
any column but the volatile kinds, and no outside row is unpaired but the two solver rows P2 predicts.**
([`out/L.classified.txt`, `out/Q.classified.txt`](certification/out/))

| outside class | L: rows (value rows) compared | Q: rows (value rows) compared |
|---|---|---|
| `version`, `store_tag`, `tolerance`, `wavenumber` | 1, 10, 7, 3 | 1, 10, 7, 3 |
| `redshift` | 1,159 | 1,468 |
| `LambdaCDM`, `QCD_Cosmology`, `GkSourcePolicy`, `QuadSourcePolicy` | 1, 1, 2, 2 | 1, 1, 2, 2 |
| `IntegrationSolver` | 6 identical; 1 only in A, 1 only in B (P2) | the same |
| `wavenumber_exit_time` | 3 (timing only) | 3 (timing only) |
| `BackgroundModel` (+ values) | 1 (1,159) | 1 (1,468) |
| `TkNumericIntegration` (+ values) | 3 (1,478) | 3 (1,568) |
| `GkNumericIntegration` (+ values) | 1,368 (35,874) | 1,565 (52,453) |
| `QuadSource` (+ values) | 6 (2,447) | 6 (2,728) |

- **Volatile kinds excluded** (prompt §2.5), and only these, in outside classes: `compute_time`, `*_RHS_time`,
  `label`. The classifier (`scripts/classify_diff.py`) flags any other differing column or unpaired row as `OTHER`: none
  in an outside class. Every value table of an outside class has 0 differing and 0 unpaired rows.
- **`QuadSource` is outside**, as `dependencies.md` says (it reads numerical $T$ only): all 6 rows and 2,447 / 2,728
  value rows bit-identical, against G record §7's wording.

**Q2. Does every row pair? Yes. The only unpaired rows are the predicted ones, and no unpredicted row exists.**

| | L | Q |
|---|---|---|
| `IntegrationSolver` only in before / only in after | 1 / 1 | 1 / 1 |
| `TkWKBPiece` only in after (table only in after) | 3 | 10 |
| `GkWKBPiece` only in after | 3,477 | 9,743 |
| every other class and value table: only in A / only in B / unmatched | 0 / 0 / 0 | 0 / 0 / 0 |

- Every WKB object, `GkSource` row and `QuadSourceIntegral` row pairs: `TkWKBIntegration` 3 / 3, `GkWKBIntegration`
  3,477 / 4,404, `GkSource` 291 / 390, `GkSourcePolicyData` 291 / 390, `QuadSourceIntegral` 864 / 1,161. Their value rows
  pair one for one.
- Columns in one store only: `raw_theta_div_2pi` (before only, on `GkSourceValue`); `M`, `dlnM_dz`, `omega`,
  `piece_index` (`TkWKBValue`), `amplitude`, `omega`, `piece_index` (`GkWKBValue`, `GkSourceValue`), and the piece
  tables' columns (after only). All as `dependencies.md` §2 lists them.
- The three specs paired: key specs 3 + 3,477 and 3 + 4,404 WKB records; row spec the same records' solver
  references; the descendants through them ([`out/L.json`, `out/Q.json`](certification/out/), `pairings`).

**Q3. How far did the WKB classes and their descendants move?** Inside the predicted bounds, with the exceptions in
§2 and §3, each explained in §8.2. Headline numbers (full tables by $k$ and by piece in `out/q3_L.txt`, `out/q3_Q.txt`):

| quantity | L: largest move | prediction | Q: largest move | prediction |
|---|---|---|---|---|
| $T$ phase `theta_mod_2pi`, wrapped | $1.40\times10^{-4}$ rad | $\lesssim1.5\times10^{-4}$ | $1.51\times10^{-3}$ rad | $\lesssim1.6\times10^{-2}$ |
| `T_WKB` / $\lvert M_B\rvert$ | $1.41\times10^{-4}$ | $\lesssim1.5\times10^{-4}$ | $1.97\times10^{-3}$ | $\lesssim1.6\times10^{-2}$ |
| `TkWKBIntegration.sin_coeff`, relative | $1.21\times10^{-5}$ | $\lesssim1.2\times10^{-5}$ | $2.65\times10^{-4}$ | $\lesssim5.6\times10^{-3}$ |
| $G$ phase `theta_mod_2pi`, wrapped | $1.02\times10^{-8}$ rad | $\lesssim2\times10^{-8}$ | **$1.63\times10^{-3}$ rad** | $\lesssim1.6\times10^{-3}$ |
| `G_WKB` / $\lvert{\rm amplitude}_B\rvert$ | $1.02\times10^{-8}$ | $\lesssim2\times10^{-8}$ | **$2.32\times10^{-3}$** | $\lesssim1.7\times10^{-3}$ |
| `GkWKBIntegration.sin_coeff`, relative | $5.6\times10^{-13}$ | $\lesssim10^{-8}$ | $1.87\times10^{-4}$ | $\lesssim2.4\times10^{-4}$ |
| `numeric_quad` and its counts | 0 (864 rows) | 0 | 0 (1,161 rows) | 0 expected |
| `GkSourcePolicyData` `Levin_z`, `type`, `quality`, `crossover_z` | 0 | 0 | 0 | 0 |
| `Levin_z_dtheta_dlogz`, absolute | $2.5\times10^{-12}$ | $\lesssim10^{-8}$ | **$2.05\times10^{-3}$** | $\lesssim10^{-3}$ |

- **Unmoved by construction, and unmoved:** `H_ratio`, `omega_WKB_sq`, `WKB_criterion`, the four `analytic_*` columns
  (and `friction` on $T$): 0 differing in every WKB value table, both pairs. `cos_coeff`, `*_init`, the violation
  columns: 0 differing. `abs_G_WKB_err` and `rel_G_WKB_err`: equal before and after (both 0.0 where set), a stronger
  result than P3's "$\lesssim10^{-15}$ before".
- **`theta_div_2pi`:**
  - `GkWKBValue`: 0 differing on piece 0 in both pairs; on piece $\ge1$ every row differs by whole cycles: up to
    522,056 on QCD piece 3, and 2,047–57,505 (the commonest values) on piece 2. LambdaCDM: 0 of 147,642.
  - `TkWKBValue`: 0 differing on piece 0; QCD pieces $\ge1$ by 12–301,504 cycles.
  - `GkSourceValue`: the rectifier's removal moved the count on piece 0 as well, by up to 4 cycles (LambdaCDM 80,125 of
    147,642 rows; QCD piece 0 17,782 of 68,278).
- **`raw_theta_div_2pi`** exists in the before readings only; no other column vanishes.
- **`QuadSourceIntegral`** (`out/q3_*.txt`, `out/qsi_*.txt`): `WKB_Levin` and `total` differ in 573 of 864 (L) and 829
  of 1,161 (Q) rows; `numeric_quad`, `analytic_rad`, `b`, `eta_*` in none.
  - Median relative move: L $1.3\times10^{-5}$, Q $6.2\times10^{-4}$ (of the largest component).
  - Rows beyond P3's bar: L 37 of 864 (bar $1.5\times10^{-4}$), Q 26 of 1,161 (bar $1.6\times10^{-2}$). Of these, 30
    (L) and 26 (Q) are `total_phase_limited`, with totals of $10^{-19}$–$10^{-30}$; the worst relative moves are 0.24
    and 0.63.

**Q4. On QCD, did the re-match reach the store? Yes.** ([`out/q4_Q.txt`](certification/out/q4_Q.txt))
- **$T$:** 3 objects, 10 pieces: 3 (k = $3.64\times10^6$), 3 ($3.30\times10^7$) and 4 ($3\times10^8$). Each is $1 +$ the
  declared points strictly inside its WKB range: 2, 2, 3 of QCD's three points. Values per piece 368, 719, 1,320, 531.
- **$G$:** 4,404 objects, 9,743 pieces: 1,593 with 1 piece, 774 with 2, 1,546 with 3, 491 with 4; each is $1 + n$
  (0, 1, 2 and 3 points inside). Values per piece 68,278, 81,265, 83,955, 23,077 = 256,575.
- **Partitions:** `QuadSourceIntegral` rows have {1: 332, 2: 489, 3: 335, 4: 5} regions before and {1: 332, 2: 36,
  3: 72, 4: 209, 5: 371, 6: 141} after. 769 of 1,161 rows gain edges: 1,822 in all, of which 1,806 are at a point $G$
  declares, 16 at a point only $T_q$ or $T_r$ declare, 0 elsewhere. No before edge is lost. LambdaCDM: 864 rows, regions
  equal before and after, no `declared_points`.

**Q5. Did prompts 20–21 move any stored value? No, for a rebuild of R35 against L-b.** B-R35 (exit 1): every class
differs only in the volatile kinds (timing, `label`, `parents_digest`, `rho_reuse`: `GkWKBIntegration`'s `metadata`
keys `rho_evals`/`rho_reused` in 23 rows and `stage_1_RHS_evaluations` in 23), and no row is unpaired.
([`out/B-R35.classified.txt`](certification/out/B-R35.classified.txt)) **Qualification:** R35's store was gone, so this
compares a rebuild at `9ac989ae` with R35's driver and argv. The rebuild's fingerprint (format 6, own tree) is
`1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`, equal to R35's; that checks the scope and
certifies no value. L-b's fingerprint is that too.

**Q6. What did it cost?** (`out/q6_cost.txt`; wall = run created to last heartbeat)

| stage | L-b | L-a | Q-b | Q-a |
|---|---|---|---|---|
| numerical $T$ | 0.99 s | 1.04 s | 1.55 s | 1.51 s |
| WKB $T$ | 0.32 s | 0.34 s | 1.08 s | **6.06 s** |
| quadratic source terms | 1.05 s | 1.09 s | 1.15 s | 1.06 s |
| numerical $G$ | 22.1 s | 21.7 s | 55.6 s | 54.9 s |
| WKB $G$ | 62.9 s | 60.4 s | 152.4 s | 147.1 s |
| $G$ at source redshift (`GkSource`) | 22.6 s | 23.2 s | 39.5 s | 43.2 s |
| `GkSource` policies | 8.6 s | 8.9 s | 14.9 s | 15.6 s |
| `QuadSourceIntegral` | 53 m 24 s | 31 m 57 s | 16 h 36 m | 5 h 26 m |
| **whole build** | **55 m 35 s** | **34 m 9 s** | **16 h 41 m** | **5 h 31 m** |

- Against prompt 23's Q10: WKB $T$ is 1.06× on LambdaCDM and **5.6×** on QCD (estimate about 2×); WKB $G$ is 0.96× and
  0.97× (estimate 1.3–1.5×). The "first-of-$k$ solve up to 3.6 s" is not visible in a stage total.
- `QuadSourceIntegral`, 98% of every build, was **faster** after: 0.60× (L) and 0.33× (Q). Three LambdaCDM builds at the
  before tree agree (L-b 3,204 s, the R35 rebuild 3,114 s, R35 3,075 s); the after build is 1,917 s. Not predicted.
- The R35 rebuild took 54 m 2 s (R35: 53 m 25 s).
- **Orchestrator's qualification (§8.3):** on LambdaCDM the saving is in the work itself (Levin evaluations 0.46×); on
  QCD the evaluations are 1.03× and the saving is per evaluation, which this record cannot separate from the machine's
  load during Q-b.

---

## 2. The predictions against the outcome

- **P1 — held.** Both pairs and B-R35: no outside class differs in anything but the volatile kinds.
- **P2 — held.** Unpaired rows: the two solver rows and the piece tables (3 / 3,477 on L, as predicted; 10 / 9,743 on Q).
  None other.
- **P3 — held, with exceedances in inside classes** (reported, not stops): QCD `G_WKB` $2.32\times10^{-3}$ of the
  amplitude against $1.7\times10^{-3}$ (×1.37) and wrapped phase $1.63\times10^{-3}$ against $1.6\times10^{-3}$, both at
  $k = 3.3048\times10^7$, which is off prompt 19's grid; `Levin_z_dtheta_dlogz` $2.05\times10^{-3}$ against
  $\lesssim10^{-3}$ at $k = 3\times10^8$; `QuadSourceIntegral` rows beyond the bar (37 of 864 L, 26 of 1,161 Q, mostly
  phase-limited near-zero totals); LambdaCDM `GkSourceValue.theta_div_2pi` moved in 80,125 rows by the rectifier's
  removal alone. Each is located and explained in §8.2 (the orchestrator's review; the off-grid $k$ is not the
  explanation). Everything else in §1's table is within its prediction.
- **P4 — held.** LambdaCDM: every object has one piece (3 $T$, 3,477 $G$). QCD: every object has $1 + n$ pieces
  (10 $T$, 9,743 $G$), 0 objects off.

## 3. Tables of Q3

`certification/out/q3_L.txt` and `q3_Q.txt`: per value table (`TkWKBValue`, `GkWKBValue`, `GkSourceValue`), per column,
for all rows, per $k$ and per piece of the after store: the pairs found (by $(k, z_{\rm source}, z)$, independently of
`--compare`'s identity pairing: both found 0 unpaired), the count that differ, $\max\lvert\Delta\rvert$,
$\max\lvert\Delta\rvert/\lvert a\rvert$, $\max\lvert\Delta\rvert$ over the envelope ($\lvert M_B\rvert$ for $T$,
$\lvert\text{amplitude}_B\rvert$ for $G$), and the phase move wrapped to $(-\pi,\pi]$. The same files hold the object
rows (`sin_coeff`, step counts), `GkSourcePolicyData` and `QuadSourceIntegral`, by $k$.

Where the QCD maxima lie (wrapped phase / envelope):

| QCD | piece 0 | piece 1 | piece 2 | piece 3 |
|---|---|---|---|---|
| $T$ phase (rad) | $1.51\times10^{-3}$ | $1.31\times10^{-3}$ | $1.05\times10^{-3}$ | $4.6\times10^{-4}$ |
| `T_WKB` / env | $1.2\times10^{-3}$ | $1.3\times10^{-3}$ | $2.0\times10^{-3}$ | $7.0\times10^{-4}$ |
| $G$ phase (rad) | $6.7\times10^{-4}$ | $1.06\times10^{-3}$ | $1.63\times10^{-3}$ | $1.35\times10^{-3}$ |
| `G_WKB` / env | $6.7\times10^{-4}$ | $2.0\times10^{-3}$ | $2.2\times10^{-3}$ | $2.3\times10^{-3}$ |

The $G$ moves grow with piece index, and by $k$: $G_{\rm WKB}$/env is $1.98\times10^{-3}$ at $3.64\times10^6$,
$2.32\times10^{-3}$ at $3.30\times10^7$ and $2.06\times10^{-3}$ at $3\times10^8$.

## 4. QCD's pieces and partitions

See Q4 and `certification/out/q4_Q.txt` (pieces per $k$: $G$ at $3.64\times10^6$ has 531 objects of 1 piece, 258 of 2,
679 of 3; at $3.30\times10^7$ 531, 258, 664, 15 of 4; at $3\times10^8$ 531, 258, 203, 476).

## 5. Prompts 20–21

Q5 above. The comparison is of a rebuild, made at R35's tree with R35's driver and argv, and checked only by
fingerprint.

## 6. The cost

Q6 above and `certification/out/q6_cost.txt`. The machine was not otherwise idle: `uptime` showed a load average of 6.38 at 18:07 UTC on 16 December, before any build of
this session had started, with 6 users logged in. The five run directories (manifest, status, stdout, stderr) are under `certification/runs/`.

## 7. What the certificate covers and does not

- **Covers:** values at 3 $k$ per model: LambdaCDM $10^5$–$10^6$, QCD $3.6\times10^6$–$3\times10^8$, `zend 250`,
  `atol 1e-32`, `rtol 1e-7`, with prompts 22–23 and the rectifier's removal at `3329c5da7` (production code the same as
  `b99d38bdb`'s) against `261f53eb0`.
- **Does not cover:**
  - the production scope's `zend 0.1`, nor $k$ outside the two scopes (QCD below $3.6\times10^6$, LambdaCDM above
    $10^6$);
  - the 50-point production $k$ grid; the middle QCD $k$ is off prompt 19's grid;
  - R35 itself (see §5);
  - any value of a class whose rows were not built (`OneLoopIntegral` has no rows).
- **A store fingerprint certifies identities and counts, not values.** The values are certified by the comparisons
  above, and by nothing else.

---

## 8. The orchestrator's review (laptop, 2026-12-17)

Part B's `var/handover-24/` was copied back by `rsync --max-size=2m`. Every copied file matches Part B's `SHA256SUMS`
(SHA-256 `b4d80fa6…`): 7,074 of its 7,082 entries, the other eight being the files over 2 MB that
[`certification/KEPT_ON_MAC_STUDIO.txt`](certification/KEPT_ON_MAC_STUDIO.txt) lists. The review's scripts and outputs
are under [`certification/review/`](certification/review/), its scripts byte-identical to what ran on the Mac Studio.
**Not committed:** the readers' outputs (`readers/`, 6,948 files, 407 MB) and `SHA256SUMS`, which stay under
`var/handover-24/` on both machines.

### 8.1 The seven checks of the orchestrator note

1. **The lock and the registry.** Every lock step is in the log with its time. On the Mac Studio, `runregistrykit list`
   shows 150 runs, all finished, the five `handover-24-*` runs `done` with exit 0; `rehearsal_lock status` says free;
   `ray-processes` lists nothing. The checkout is clean at `3329c5da7`, with no worktree but the main one.
2. **The argv.** `main.py`'s argv in all five builds equals R35's (`--shards 4 --zend 250 --source-samples-log10z 100`)
   but for `--database` and `--job-name`, and each pair's halves are equal but for those and the tree. Each manifest
   records its tree as `git_head`, `git_dirty` false; `scoped_pipeline_run.py` is `7ce24a33…` at both trees and in all
   four manifests, and the rebuild's `quadsource_atol_sweep.py` is `b0135218…`, R35's.
3. **P1, recomputed.** L's comparison re-run on the Mac Studio from the two readings, with the three specs copied from
   `predictions.md`: exit 1, and the report byte-identical to `out/L.txt` (SHA-256 `0baede1f…`). An independent parse of
   `out/L.txt`, `out/Q.txt` and `out/B-R35.txt` finds no outside class with a differing column other than
   `compute_time`, `*_RHS_time` and `label`, and no outside value table with a differing or unpaired row.
4. **P2.** Across the three reports the unpaired rows are `IntegrationSolver` 1 / 1 (L and Q), and `TkWKBPiece` 3 and 10
   and `GkWKBPiece` 3,477 and 9,743 in the after store only. None in B-R35. Nothing else.
5. **P3 and P4.** An independent reading of the readings, pairing by physical key
   ([`review/scripts/review_moves.py`](certification/review/scripts/review_moves.py)), reproduces every headline
   maximum: L $T$ phase $1.404\times10^{-4}$ ($k=10^5$, piece 0), $G$ $1.016\times10^{-8}$; Q $T$ phase
   $1.511\times10^{-3}$ ($k=3\times10^8$, piece 0), `T_WKB`/env $1.97\times10^{-3}$ ($k=3.64\times10^6$, piece 2), $G$
   phase $1.632\times10^{-3}$ ($k=3.30\times10^7$, piece 2), `G_WKB`/env $2.322\times10^{-3}$ ($k=3.30\times10^7$,
   piece 3); `QuadSourceIntegral` largest relative moves 0.2227 (L) and 0.6325 (Q). **Q4 recounted from Q-a's shards**
   (read-only `sqlite3`) at $k = 3\times10^8$: 1,468 $G$ objects with {1: 531, 2: 258, 3: 203, 4: 476} pieces, 3,560 in
   all; every object has $1 +$ the declared points strictly inside its range, with `piece_index` $0,\dots,n-1$
   ([`review/out/q4_k3e8_pieces.txt`](certification/review/out/q4_k3e8_pieces.txt)). Equal to §4.
6. **The readers and the stores.** The 25 store files' SHA-256 on the Mac Studio today equal the `KEPT` list's;
   `stores_sha256_before_readings.txt` and `stores_sha256_after_readers.txt` are equal; the 12 readers exited 0 with
   each store unchanged and no traceback in their logs. R35's store was retired on 2026-12-13, so there is nothing of
   it to hash; its sidecar's SHA-256, `5c09a997…`, is unchanged.
7. **Provenance.** `out/PROVENANCE.md` names each output's trees, stores and reading SHA-256, and the readings on the
   Mac Studio have those SHA-256. `scripts/store_value_diff.py` is `f3d8276b…`, Part A's commit's; the two drivers equal
   their trees' and their manifests' hashes.

### 8.2 The P3 exceedances, explained

1. **`QuadSourceIntegral` rows beyond the bar.** Against $\lvert{\rm total}_A\rvert$ the bar is crossed in 37 (L) and 26
   (Q) rows. Against the largest term before cancellation — the largest of $\lvert$`numeric_quad`$\rvert$,
   $\lvert$`analytic_rad`$\rvert$ and every Levin sub-interval's and group's value — it is crossed in 9 (L) and 0 (Q)
   ([`review/out/qsi_groupnorm_L.txt`, `_Q.txt`](certification/review/out/)). P3 allowed "more where the integral
   cancels", and this is where.
   - The worst row, L at $(k, q, r) = (10^6, 3.16\times10^5, 10^6)$, $z_{\rm resp} = 1.33\times10^9$, moves 22% and is
     not phase-limited. Its sub-intervals, $-3.86\times10^{-15}$, $+3.77\times10^{-15}$ and $+9.2\times10^{-17}$, cancel
     to $-6.4\times10^{-19}$; no group moves by more than $1.3\times10^{-19}$, $2.7\times10^{-5}$ of the largest group
     ([`review/out/qsi_explain_L.txt`](certification/review/out/qsi_explain_L.txt)).
   - The 9 L rows left lie between $1.5\times10^{-4}$ and $2.86\times10^{-4}$ of their largest term, seven of them
     phase-limited. P3's bar took one $T$'s move; the integrand carries two, $T_q$ and $T_r$, each moved by up to
     $1.40\times10^{-4}$, so the bound is $2.8\times10^{-4}$. The largest, $2.864\times10^{-4}$, is at
     $(10^6, 10^5, 10^6)$, where both $T$ are moved.
   - A move larger than a row's own `total_abserr` is no contradiction: `total_abserr` bounds the quadrature of one
     integrand, and the two trees integrate different ones.
2. **QCD `G_WKB`, $2.32\times10^{-3}$ of the amplitude, and its phase, $1.632\times10^{-3}$.** Split into phase and
   amplitude ([`review/out/g_decompose_Q.txt`](certification/review/out/g_decompose_Q.txt); after,
   `G_WKB` $=$ `amplitude`$\cdot\sin\theta$ exactly; before, the amplitude recovered as `G_WKB`$/\sin\theta$ where
   $\lvert\sin\theta\rvert > 0.5$):
   - **piece 0:** amplitude $\le 1.21\times10^{-4}$ and phase $\le 6.72\times10^{-4}$, inside prompt 19's
     $\epsilon_M = 2.35\times10^{-4}$ and $\epsilon_\theta = 1.39\times10^{-3}$;
   - **pieces $\ge1$:** amplitude up to $2.14\times10^{-3}$ and phase up to $1.63\times10^{-3}$. At the maximum
     ($k = 3.30\times10^7$, $z_s = 1.12\times10^{12}$, $z = 3{,}873$, piece 3) the phase moves $1.03\times10^{-3}$ and
     the amplitude $2.08\times10^{-3}$.

   The excess is below a declared point only, and the same at all three $k$ (`G_WKB`/env $1.98$, $2.32$ and
   $2.06\times10^{-3}$), so it is not the off-grid $k$. Prompt 23 measured the after tree's QCD $G$, as production hands
   it on, within $1.423\times10^{-4}$ of the envelope of the tight reference ([`G-ON-THE-EXACT-PHASE.md`](G-ON-THE-EXACT-PHASE.md)
   Q2). A move of $2.3\times10^{-3}$ is therefore almost all the before tree's error below a point, where it carried one
   WKB solution across each point without re-matching, which is what prompts 22–23 replaced. Prompt 19's $\epsilon$,
   which P3 took, did not price that.
3. **`Levin_z_dtheta_dlogz`, $2.05\times10^{-3}$ absolute.** Its relative move is $1.36\times10^{-3}$, inside QCD $G$'s
   $\epsilon_\theta + \epsilon_M$, and `Levin_z`, the quantity it decides, moved in none of 390 rows. The prediction was
   an absolute estimate.
4. **`GkSourceValue.theta_div_2pi`, moved in 80,125 LambdaCDM rows.** On every piece-0 row that holds a count, the
   after tree's count equals the before tree's `raw_theta_div_2pi`: L, all 147,642 (80,125 moved, 67,517 not; 22,011
   rows hold none); Q piece 0, all 68,278 (17,782 moved). The moves are exactly the rectifier's removal
   ([`review/out/gks_raw_L.txt`, `_Q.txt`](certification/review/out/)).

### 8.3 What the review adds

- **QCD's `total_converged` flips in 92 rows** — a column the draft's §1 did not tabulate. From before to after: 65
  True→False, 27 False→True, 11 False→False, 1,058 True→True; LambdaCDM none (864 True→True). **Every flip is in a row
  whose partition gained sub-intervals at the declared points** (769 rows), none among the 392 whose partition did not
  change. In the 65 that lost it, new groups fail to converge — one in 56 rows, two in 8, four in 1 — where none failed
  before ([`review/out/qsi_flips_Q.txt`](certification/review/out/qsi_flips_Q.txt)). `total_within_request` moves less
  and the other way on net: Q 10 False→True and 5 True→False, L 65 False→True and 6 True→False
  ([`review/out/moves_*.txt`](certification/review/out/)). P3 expected "a flag may flip in a marginal row"; 92 of 1,161
  is more than that, so it is an issue opened on the board, `[24-qcds-re-match-edges-leave-65-quadsource-rows-unconverged]`.
- **Where Q6's saving comes from** ([`review/out/qsi_work.txt`](certification/review/out/qsi_work.txt); counts do
  not depend on load):

  | | Levin evaluations, after/before | Levin regions | Levin elapsed |
  |---|---|---|---|
  | L | 448,201 / 968,362 = 0.463 | 0.465 | 0.524 |
  | Q | $1.5103\times10^6$ / $1.4613\times10^6$ = 1.034 | 1.029 | 0.316 |
  | B-R35 (rebuild / L-b) | 1.000 | 1.000 | 0.973 |

  On LambdaCDM the exact phase halves Levin's work. On QCD the work is 3% more, and the saving is per evaluation:
  0.242 s before, 0.074 s after, where LambdaCDM's is 0.017 s and 0.019 s. Whether the before tree's QCD phase was
  that costly to evaluate, or the machine's load during Q-b made it so (6.38 at 18:07 on 16 December with six users;
  the Part B session saw hourly rates swing threefold), this record cannot say. Q-b's 16 h 41 m is not a cost to plan
  by.
- **Issues** (the board's §3): `[24-qcds-re-match-edges-leave-65-quadsource-rows-unconverged]`,
  `[24-store-value-diffs-json-report-writes-every-differing-value-row]` and
  `[24-the-registry-reads-100-percent-while-quadsource-integrals-run-for-hours]`, the last two from Part B's
  [`issues.md`](certification/issues.md) §4–§5. Its §1 (R35 retired, so `levin-phase-floor` 09's `KEPT` list names
  files that are gone) is recorded here and opened as no issue: that list was right for its tree, and the sidecar
  records the retirement. Its §2–§3 are §8.2 and the paragraph above.
