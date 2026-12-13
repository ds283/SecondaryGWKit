# handover prompt 15 — the rules, fixed before any row is listed

Written 2026-12-13 on the Mac Studio, after the join (`out/join_15.txt`) and the decade distributions
(`out/distributions_15.txt`, `out/tau_15.txt`), and **before any listing, ranking or class was computed**. Nothing below
was changed after the listing. `listing_15.py` reads the bounds from the JSON block at the end and prints this file's
SHA-256.

## 1. Definitions (prompt 15 §2, copied)

For a seam-band row ($z_{\rm response} > 10^5$) at one tree, with that tree's `total` and `analytic_rad`:
- $\rho = |{\rm total}/{\tt analytic\_rad} - 1|$, 11's statistic, kept for continuity;
- $\delta = |{\rm total} - {\tt analytic\_rad}|$;
- **the local envelope** $E$: the largest $|{\tt analytic\_rad}|$ among the row and the rows of the same $(k, q, r)$ at
  the two $z_{\rm response}$ nodes on each side of it, by position in that triple's list ordered by $z_{\rm response}$
  (fewer at the ends; the count is recorded). $E$ is from the same tree. Matching is by stored identity (serials), never
  by comparing floats recovered from $\log(1+z)$;
- $\sigma = \delta / E$.

**The trees.**
- **A** is A3 v2 as stored.
- **H7** is levin-phase-floor 08's census at `rtol` `1e-7`, from Part D's `rows.jsonl`.
- **H8** is the same census at `1e-8`.

**How the definitions are applied.** These are implementation choices, recorded in the log.
- **A triple's list** is every A3 v2 row with the same three stored `wavenumber_exit_time` serials
  (`k_wavenumber_exit_serial`, `q_…`, `r_…`). There are 64 triples, of 145 rows each. The list covers every band, so a
  row at the bottom of the seam band can have neighbours in the mid band.
- **The ordering** is by the stored `redshift.z` of each row's `z_response_serial`. No float is recovered from
  $\log(1+z)$. The rows of a triple have distinct `z_response_serial`s and distinct $z$; `metrics_15.windows` checks
  this.
- **The window count.** In the seam band, 5952 rows have 4 neighbours, 64 have 3 and 64 have 2
  (`out/distributions_15.txt`).
- **A sign change** means that `analytic_rad` at the same tree has the opposite sign at the row and at one of the same
  window's neighbours, the rows $E$ is taken over. The narrower test, with the adjacent nodes only (one on each side),
  is recorded beside it as `sign_change_adjacent` and is not used in the class.
- **Decade** is $\lfloor\log_{10} z_{\rm response}\rfloor$, as in `seam_census.py`. Decade $10^5$ is
  $10^5 < z < 10^6$.
- **"No Levin sub-interval"** (verification §5.6, stratum 0) means that no sub-interval of the row's A partition
  (`metadata["partition"]["subintervals"]`) has method `Levin`.
- **Percentiles** are `numpy.percentile`'s default, linear interpolation.

## 2. The listing (prompt 15 §2, copied)

Every seam-band row with $\rho > 0.1$ at A or at H7, and the 20 largest $\sigma$ at A and at H7. One list, the union,
each row reported at A, H7 and H8.

## 3. The bound $\tau$, per decade of $z_{\rm response}$

$$\tau = 10\times\max\big(\tau_{\rm seam},\ \tau_{\rm oracle}({\rm decade})\big).$$

### 3.1 $\tau_{\rm seam} = 3.2204\times10^{-3}$, from `docs/handover/SEAM-RESIDUE.md` §1

- **The largest $|D|$ over every shape and rung of §1 is `together` at $x_{\rm resp} = 980$: $D = +3.623\times10^{-3}$**
  (±3e-08 declared).
  - §1's headline table gives each shape's range: `together` $-1.090\times10^{-3}$ … $+3.623\times10^{-3}$; `T-first`
    $-6.04\times10^{-5}$ … $-8.18\times10^{-6}$; `q-smooth` $-9.08\times10^{-5}$ … $+7.5\times10^{-7}$.
  - §3 Table 2 gives the 16 rungs one by one. Its largest $|D|$ is `together` 980's $+3.623\times10^{-3}$; the next is
    `together` $10^7$'s $-1.090\times10^{-3}$.
- **$D$ is in units of $N$**, with $N = -\tfrac98\,{\rm total}/{\rm predicted}$.
  - `docs/handover/HANDOVER-B1.md` §2: "`N + 9/8` is $-\tfrac98\,\text{total}/\text{predicted} + \tfrac98$".
  - SEAM-RESIDUE.md §3 Table 1 is "N + 9/8 per object and rung".
  - So $|N| = 9/8$ where `total` equals the prediction, and $|D|/|N|$ is the relative error of `total` that $D$ carries.
- **$\tau_{\rm seam} = 3.623\times10^{-3} / (9/8) = 3.220444\times10^{-3}$** (`out/tau_15.txt`). It is the seam's
  whole residue on the realistic fixture, the largest error the seam is known to carry.
- **The source holds what prompt 15 §2 says it does.** §1's largest is `together` 980's $3.623\times10^{-3}$, and
  $|N| = 9/8$.
- **Caveat, from SEAM-RESIDUE.md §0 and §7.** This is a statement about that fixture, at $b = 0$ and on the uniform
  grid, not about a production row. It is used as prompt 15 directs.

### 3.2 $\tau_{\rm oracle}$, per decade, from `out/distributions_15.txt` (script `distributions_15.py`)

- **The source holds what prompt 15 §2 says.** The decades' counts of rows with no Levin sub-interval are §5.6's own.
  - §5.6 gives 12, 85, 204, 460, 512, 512, 576 and 128 at $10^9$–$10^{16}$.
  - `distributions_15.py` gives 12, 85, 204, 460, 512, 512, 576 and 128, and 0 at $10^5$–$10^8$.
  - The seam band's $\rho$ at A has median $5.3141\times10^{-4}$ and maximum $96.937$ over 6080 rows, as §5.6 gives
    ($5.314\times10^{-4}$, 96.94).
- **Where a decade has at least 20 such rows** ($10^{10}$–$10^{16}$), $\tau_{\rm oracle}$ is the 99th percentile of
  $\rho$ at A over those rows.
- **Where it has fewer than 20** ($10^5$–$10^9$), $\tau_{\rm oracle}$ is the 99th percentile of $\sigma$ at A over
  **all** the decade's seam-band rows, and the decade is marked `*`, **oracle-limited**.

| decade | seam rows | no-Levin rows $n_0$ | $\tau_{\rm oracle}$ | its source | $\max(\tau_{\rm seam}, \tau_{\rm oracle})$ from | **$\tau$** |
|---|---:|---:|---:|---|---|---:|
| 1e5* | 576 | 0 | 9.2513e-01 | p99 $\sigma_A$, all 576 rows | oracle | **9.2513** |
| 1e6* | 512 | 0 | 8.3026e-01 | p99 $\sigma_A$, all 512 rows | oracle | **8.3026** |
| 1e7* | 512 | 0 | 8.1238e-01 | p99 $\sigma_A$, all 512 rows | oracle | **8.1238** |
| 1e8* | 576 | 0 | 9.5913e-01 | p99 $\sigma_A$, all 576 rows | oracle | **9.5913** |
| 1e9* | 512 | 12 | 7.8902e-01 | p99 $\sigma_A$, all 512 rows | oracle | **7.8902** |
| 1e10 | 576 | 85 | 3.2286e-04 | p99 $\rho_A$, 85 no-Levin rows | seam | **3.2204e-02** |
| 1e11 | 512 | 204 | 1.5414e-04 | p99 $\rho_A$, 204 no-Levin rows | seam | **3.2204e-02** |
| 1e12 | 576 | 460 | 8.2138e-04 | p99 $\rho_A$, 460 no-Levin rows | seam | **3.2204e-02** |
| 1e13 | 512 | 512 | 7.7936e-06 | p99 $\rho_A$, 512 no-Levin rows | seam | **3.2204e-02** |
| 1e14 | 512 | 512 | 5.2934e-06 | p99 $\rho_A$, 512 no-Levin rows | seam | **3.2204e-02** |
| 1e15 | 576 | 576 | 5.2755e-06 | p99 $\rho_A$, 576 no-Levin rows | seam | **3.2204e-02** |
| 1e16 | 128 | 128 | 1.2042e-05 | p99 $\rho_A$, 128 no-Levin rows | seam | **3.2204e-02** |

**What the oracle-limited bound means, stated before the listing.** In decades $10^5$–$10^9$, the 99th percentile of
$\sigma$ at A over all rows is 0.79–0.96, so $\tau$ is 7.9–9.6. There, a row is D only if $|{\rm total} - {\tt
analytic\_rad}|$ exceeds about eight to ten times the largest $|{\tt analytic\_rad}|$ within two nodes. This bound is
read off the population it judges (prompt 15 §2), and it is far weaker than the $3.22\times10^{-2}$ that holds from
$10^{10}$ up. **In those decades an N or U class says little about whether `total` is right.** The tables say so at each
`*` decade.

**The factor 10** is prompt 15's stated margin. It is not tuned.

## 4. The classes (prompt 15 §2, copied), at each tree

- **N, near a zero of the oracle:** $\sigma \le \tau$, and either $|{\tt analytic\_rad}| \le E/10$ or `analytic_rad`
  changes sign between the row and a neighbour. `total` is fine; only the ratio is large.
- **D, a deviation:** $\sigma > \tau$. `total` is further from the oracle than the seam and the oracle explain.
- **U, unresolved:** neither. It is reported with its numbers, not argued into N or D.

The decade's $\tau$ is the same at A, H7 and H8. The bounds are taken from A, before the listing, and are not re-taken
at H7 or H8.

## 5. Machine-readable bounds (read by `listing_15.py`)

```json
{"tau_seam": 0.003220444444444444,
 "tau": {"5": 9.251336901754252, "6": 8.302577872581804, "7": 8.123762197338497, "8": 9.591324697820237,
         "9": 7.890157221998325, "10": 0.03220444444444444, "11": 0.03220444444444444, "12": 0.03220444444444444,
         "13": 0.03220444444444444, "14": 0.03220444444444444, "15": 0.03220444444444444, "16": 0.03220444444444444},
 "oracle_limited": [5, 6, 7, 8, 9],
 "rho_list_threshold": 0.1, "top_sigma_n": 20, "near_zero_fraction": 0.1}
```
