# Certification — the perturbation sound speed, `cf34a7deb`

**Prompt:** [`02-certify-the-switch-with-rehearsal-pairs.md`](02-certify-the-switch-with-rehearsal-pairs.md) · **Log:** [`logs/02-certify-the-switch-with-rehearsal-pairs.md`](logs/02-certify-the-switch-with-rehearsal-pairs.md)
**Taken:** 2026-12-27 to 2026-12-28 (UTC), on the Mac Studio. **Before** `b0baf4f24`, **after** `cf34a7deb`. Scripts and outputs: [`certification/`](certification/).

**P1 and P2 hold on both pairs.** Everything the change should not reach is bit-identical, and the unpaired rows are exactly the ones listed in advance.

| Pair | Before | After | $k$ [1/Mpc] | `zend` |
|---|---|---|---|---|
| LambdaCDM | `sound-speed-02-lcdm-before` (L-b) | `sound-speed-02-lcdm-after` (L-a) | 1e5, 3.162e5, 1e6 | 250 |
| QCD | `sound-speed-02-qcd-before` (Q-b) | `sound-speed-02-qcd-after` (Q-a) | 2e6, 2.449e7, 3e8 | 250 |

## Answers

| # | Question | Answer |
|---|---|---|
| Q1 | Is everything outside the change's reach bit-identical? | **Yes, on both pairs.** The only differences outside are the declared volatile columns, one unused `QCD_Cosmology` row a side, and the key `reused` in `GkWKBIntegration`'s metadata (prompt §0, items 2 and 4) |
| Q2 | Does every row pair? | **All but the rows on P2's list, and every row on that list is unpaired** |
| Q3 | Did $T$ and what is built on it move as predicted? | **Yes.** Every number in P3's two tables is reproduced to the digits given |
| Q4 | How far does the source integral move on QCD? | Over the 445 rows converged and not phase-limited: relative median **3.6e-3**, 90th percentile **0.20**, largest **10.3**; against the peak median **2.3e-4**, 90th percentile **5.6e-3**, largest **4.7e-2** |
| Q5 | What did it cost? | LambdaCDM 32 min 21 s → 32 min 30 s. QCD **5 h 40 min 39 s → 6 h 54 min 29 s** (+22 %), nearly all in the source-integral stage |

### Q1 — outside the change's reach

`certification/out/lcdm.txt` and `certification/out/qcd.txt` are the comparisons, `certification/out/p1p2_*.txt` the tables by class. Both comparisons exit 1, as expected.

Rows compared (identical / differing):

| Class or table | LambdaCDM | QCD |
|---|---|---|
| `version`, `store_tag`, `redshift`, `wavenumber` | 1, 10, 1159, 3 — all identical | 1, 10, 1468, 3 — all identical |
| `tolerance`, `IntegrationSolver`, `LambdaCDM`, `GkSourcePolicy`, `QuadSourcePolicy` | 7, 7, 1, 2, 2 — all identical | 7, 7, 1, 2, 2 — all identical |
| `wavenumber_exit_time` | 3 identical | 3 identical |
| `BackgroundModel` / its values | 1 / 1159 identical | inside (below) |
| `TkNumericIntegration` / values | 3 / 1478 identical | inside |
| `TkWKBIntegration` / pieces / values | 3 / 3 / 2209 identical | inside |
| `GkNumericIntegration` / values | 1368 / 35874 identical | 1601 / 54198 identical |
| `GkWKBIntegration` | 3453 identical, **24 differ** | 4368 identical, **36 differ** |
| `GkWKBPiece` / `GkWKBValue` | 3477 / 147642 identical | 9728 / 254056 identical |
| `GkSource` / values | 291 / 169653 identical | 390 / 288210 identical |
| `GkSourcePolicyData` | 291 identical | 390 identical |
| `QuadSource` / values | 6 / 2447 identical | inside |
| `QuadSourceIntegral` | 864 identical | inside |
| `OneLoopIntegral` | no rows | no rows |

**Every difference outside,** other than the volatile columns:
- `GkWKBIntegration.metadata`, key `reused` and no other: 24 rows on LambdaCDM, 36 on QCD (§0 item 4).
- `QCD_Cosmology`: one row unpaired on each side, in both pairs (§0 item 2, and the row the `--pair` spec replaces).

On LambdaCDM, which is in effect a pair of the same code, `GkWKBIntegration.metadata.reused` is the only column or key that differs and is
not declared volatile.

**Inside the classes allowed to move, the columns that must not move did not:**
- `BackgroundModelValue` (1,468 rows): `Hubble_GeV`, `rho_GeV`, `T_photon_GeV`, `T_photon_Kelvin`, `wBackground`, `tau_Mpc`, `tau_lo_Mpc`, `d_lnH_dz`, `d2_lnH_dz2`, `d3_lnH_dz3`: 0 differ;
- `TkNumericValue` (1,565) and `TkWKBValue` (2,902): `analytic_T_rad`, `analytic_Tprime_rad`: 0 differ;
- `QuadSourceValue` (2,768): `analytic_source_rad`, `analytic_undiff_rad`, `analytic_diff_rad`: 0 differ;
- `QuadSourceIntegral` (1,161): `analytic_rad`, `eta_response`, `eta_source_max`: 0 differ.

### Q2 — pairing

| Pair | Class or table | Only before | Only after | Where |
|---|---|---|---|---|
| LambdaCDM | `QCD_Cosmology` | 1 | 1 | `T_z_representation` 6 and 7 |
| QCD | `QCD_Cosmology` | 1 | 1 | the same two rows |
| QCD | `TkWKBValue` | 1 | 0 | $k = 2.449\times10^7$, $z = 4.879177\times10^{11}$: between the hand-overs 4.78306e11 and 4.88265e11 |
| QCD | `QuadSourceValue` | 0 | 2 | $z = 4.553499\times10^{11}$, in $(q,r) = (2\times10^6, 2.449\times10^7)$ and $(2.449\times10^7, 2.449\times10^7)$ |

No other row of any class or value table is unpaired, and no row is unmatched by identity. (`certification/out/p2_unpaired_value_rows.txt`.)

### Q3 — $T$ against the prediction

**The prediction repeated on the Mac Studio, without Ray, agreed with §1 before the lock was taken** (`certification/out/predict_*.txt`).

**Each store against its own tree's dump** (`certification/out/q3_dumps_*.txt`). Every row matched by $k$ and $z$, none in one only. Largest difference over all $k$
(absolute; relative):

| Store | numerical $T$ | $M$ | `theta_residual` | `T_WKB` |
|---|---|---|---|---|
| L-b and L-a (the same figures) | 3.7e-13; 2.1e-6 | 4.5e-17; 3.8e-15 | 3.1e-15; 1.8e-15 | 4.5e-17; 2.2e-10 |
| Q-b | 3.3e-9; 1.1e-8 | 2.1e-11; 2.1e-9 | 9.0e-13; 5.3e-13 | 2.1e-11; 3.6e-7 |
| Q-a | 3.5e-11; 4.6e-8 | 8.0e-14; 6.8e-12 | 2.9e-14; 1.7e-14 | 8.2e-14; 4.0e-10 |

`z_init` is bit-equal on LambdaCDM. On QCD it differs from the dump by at most 2.9e-12 relative (21.9 in $z = 7.58\times10^{12}$, Q-b at $k = 3\times10^8$).

**P3's tables from the two QCD readings** (`certification/out/q3_tables.txt`). The grid has 1,468 nodes in both, at the same $z$. $T$ has 10 pieces (3, 3, 4) in both.
`TkNumericValue` 1,565 → 1,565, `TkWKBValue` 2,903 → 2,902, `QuadSourceValue` 2,768 → 2,770.

| $k$ [1/Mpc] | hand-over $z$, before → after | `TkWKBValue` rows | largest change in numerical $T$ |
|---|---|---|---|
| $2\times10^6$ | 3.76345e10 → 3.74964e10 | 845 → 845 | 1.77e-2 at $z = 4.06\times10^{11}$ |
| $2.449\times10^7$ | 4.88265e11 → 4.78306e11 | 961 → 960 | 9.63e-3 at $z = 2.13\times10^{12}$ |
| $3\times10^8$ | 7.58119e12 → 7.59230e12 | 1097 → 1097 | 3.25e-3 at $z = 9.52\times10^{14}$ |

Amplitude (`M`), after/before − 1, and phase, after − before [rad], at the node nearest each temperature:

| $k$ | first shared node | 20 MeV | 2 MeV | 0.1 MeV | 10 keV | $z = 250$ |
|---|---|---|---|---|---|---|
| $2\times10^6$ | +3.215e-2, +0.0568 | above the hand-over | +3.396e-2, +0.0927 | +0.2368, +85.03 | +0.2208, +143.3 | +0.2249, +1.5136e5 |
| $2.449\times10^7$ | +1.703e-2, +0.307 | +3.053e-2, +0.631 | +3.079e-2, +1.418 | +0.2330, +1041.7 | +0.2198, +1755.8 | +0.2239, +1.8537e6 |
| $3\times10^8$ | −3.987e-3, −0.0208 | +3.514e-2, +14.01 | +3.541e-2, +17.36 | +0.2386, +1.2758e4 | +0.2228, +2.1504e4 | +0.2270, +2.2703e7 |

**The largest change in every other inside column** is in `certification/out/q3_columns_qcd.txt`. The largest in $c_s^2$ and what is integrated from it:
`wPerturbations` 0.0635 (19 %) at $z = 6.43\times10^8$; `cs_tau_Mpc` 7.1 % at worst, at $z = 3.87\times10^8$; `friction_F` 0.21 at $z = 250$.

### Q4 — the source integral on QCD

All 1,161 rows pair. (`certification/out/q4_source_integral.txt`.) $\Delta$ is after less before in `total`. *Relative* is $|\Delta|/|{\rm total}_{\rm before}|$;
*against the peak* is $|\Delta|$ over the largest $|{\rm total}_{\rm before}|$ at any $z_{\rm response}$ for the same $(k,q,r)$.

| Group | Rows | relative: median, 90th, largest | against the peak: median, 90th, largest | moved by more than the two `total_abserr` summed |
|---|---|---|---|---|
| Converged and not phase-limited in both | 445 | 3.62e-3, 1.97e-1, 10.3 | 2.27e-4, 5.58e-3, 4.72e-2 | 382 |
| Phase-limited in either | 716 | 1.86e-2, 4.37e-1, 91.6 | 1.25e-8, 7.24e-5, 9.88e-3 | 586 |
| The rest | 0 | — | — | — |

**The first group, by $(k, q, r)$:**

| $k$ | $q$ | $r$ | rows | relative: median, 90th, largest | against the peak: median, 90th, largest |
|---|---|---|---|---|---|
| 2e6 | 2e6 | 2e6 | 55 | 3.48e-3, 7.64e-2, 4.88e-1 | 7.66e-6, 1.37e-2, 4.30e-2 |
| 2e6 | 2.449e7 | 2.449e7 | 55 | 3.98e-3, 9.62e-3, 1.71e-2 | 1.06e-4, 2.23e-3, 6.32e-3 |
| 2e6 | 3e8 | 3e8 | 51 | 3.01e-3, 8.05e-3, 1.11e-2 | 2.86e-4, 3.35e-3, 4.80e-3 |
| 2.449e7 | 2e6 | 2.449e7 | 50 | 2.29e-3, 4.99e-1, 10.3 | 1.40e-4, 1.85e-2, 4.72e-2 |
| 2.449e7 | 2.449e7 | 2.449e7 | 52 | 7.07e-3, 7.22e-2, 1.41 | 4.82e-4, 5.58e-3, 1.59e-2 |
| 2.449e7 | 3e8 | 3e8 | 45 | 2.56e-3, 7.37e-3, 2.71e-2 | 8.32e-5, 1.26e-3, 1.80e-3 |
| 3e8 | 2e6 | 3e8 | 48 | 2.76e-3, 1.27, 5.05 | 4.73e-4, 1.01e-2, 1.70e-2 |
| 3e8 | 2.449e7 | 3e8 | 45 | 5.49e-3, 4.42e-1, 1.65 | 3.27e-4, 3.83e-3, 8.47e-3 |
| 3e8 | 3e8 | 3e8 | 44 | 4.75e-3, 2.50e-1, 8.34e-1 | 7.36e-4, 3.87e-3, 1.07e-2 |

**The first group, by decade of $z_{\rm response}$:**

| $z_{\rm response}$ | rows | relative: median, 90th, largest | against the peak: median, 90th, largest |
|---|---|---|---|
| 1e16–1e17 | 36 | 3.95e-5, 1.69e-4, 2.79e-4 | 1.12e-11, 4.07e-9, 2.22e-8 |
| 1e15–1e16 | 72 | 4.67e-4, 2.96e-3, 4.77e-3 | 2.96e-8, 5.20e-6, 4.69e-5 |
| 1e14–1e15 | 81 | 2.52e-3, 5.69e-3, 8.40e-3 | 1.29e-5, 4.15e-4, 4.03e-3 |
| 1e13–1e14 | 72 | 3.88e-3, 1.34e-2, 3.02 | 6.78e-4, 2.61e-3, 5.92e-3 |
| 1e12–1e13 | 81 | 8.49e-3, 3.25e-1, 5.05 | 1.42e-3, 1.07e-2, 2.92e-2 |
| 1e11–1e12 | 86 | 4.62e-2, 8.95e-1, 10.3 | 2.99e-3, 1.72e-2, 4.72e-2 |
| 1e10–1e11 | 17 | 2.48e-2, 1.87e-1, 4.88e-1 | 5.40e-4, 1.06e-2, 1.72e-2 |

**The ten rows of the first group with the largest move against the peak:**

| $k$, $q$, $r$ | $z_{\rm response}$ | `total` before (`abserr`) | `total` after (`abserr`) | relative | against the peak |
|---|---|---|---|---|---|
| 2.449e7, 2e6, 2.449e7 | 8.0049e11 | 9.262442e-18 (4.6e-21) | −8.647753e-17 (7.4e-22) | 10.3 | 4.72e-2 |
| 2e6, 2e6, 2e6 | 2.90628e11 | −2.331693e-13 (1.5e-20) | −2.439663e-13 (1.3e-20) | 4.63e-2 | 4.30e-2 |
| 2e6, 2e6, 2e6 | 2.33525e11 | −1.456936e-13 (5.9e-21) | −1.552704e-13 (1.0e-20) | 6.57e-2 | 3.82e-2 |
| 2.449e7, 2e6, 2.449e7 | 8.59444e11 | −2.841165e-16 (5.1e-21) | −3.576857e-16 (5.0e-21) | 0.259 | 3.63e-2 |
| 2.449e7, 2e6, 2.449e7 | 8.69512e11 | −3.129489e-16 (5.5e-21) | −3.774309e-16 (5.0e-21) | 0.206 | 3.18e-2 |
| 2e6, 2e6, 2e6 | 3.70119e11 | −2.508647e-13 (8.9e-21) | −2.586703e-13 (9.1e-21) | 3.11e-2 | 3.11e-2 |
| 2.449e7, 2e6, 2.449e7 | 6.43209e11 | 1.939757e-17 (1.3e-21) | 7.977997e-17 (4.6e-21) | 3.11 | 2.98e-2 |
| 2.449e7, 2e6, 2.449e7 | 1.09235e12 | −3.495840e-17 (2.0e-22) | 2.426509e-17 (3.7e-22) | 1.69 | 2.92e-2 |
| 2e6, 2e6, 2e6 | 1.01933e11 | −6.706678e-14 (5.1e-21) | −7.233873e-14 (4.2e-21) | 7.86e-2 | 2.10e-2 |
| 2.449e7, 2e6, 2.449e7 | 8.98169e11 | −3.560957e-16 (4.4e-21) | −3.912014e-16 (3.9e-21) | 9.86e-2 | 1.73e-2 |

**Flags, over all 1,161 rows:**

| Flag | False → True | True → False | True before → after |
|---|---|---|---|
| `total_converged` | 18 | 24 | 1040 → 1034 |
| `total_within_request` | 15 | 1 | 1091 → 1105 |
| `total_phase_limited` | 13 | 16 | 703 → 700 |

`total` is bit-identical in 38 rows, all at $z_{\rm response} > 3.2\times10^{14}$. No cause is named for any row's move: none has been shown.

### Q5 — cost

(`certification/out/q5_cost.txt`, `certification/out/q5_row_times_*.txt`.) `--cpus 6`, one build at a time, under the rehearsal lock.

| | L-b | L-a | Q-b | Q-a |
|---|---|---|---|---|
| Wall, launch to last heartbeat | 0 h 32 m 21 s | 0 h 32 m 30 s | 5 h 40 m 39 s | 6 h 54 m 29 s |
| Transfer function, numerical [s] | 1.03 | 0.989 | 1.55 | 1.65 |
| Transfer function, WKB [s] | 0.338 | 0.329 | 6.19 | 10.1 |
| Quadratic source terms [s] | 1.02 | 0.99 | 1.10 | 1.13 |
| Green's function, numerical [s] | 21.2 | 21.2 | 56.3 | 61.0 |
| Green's function, WKB [s] | 59.9 | 59.9 | 144 | 149 |
| Green's functions for source redshift [s] | 23.5 | 23.3 | 41.4 | 43.1 |
| `GkSource` policies [s] | 8.86 | 8.73 | 15.2 | 16.6 |
| Source integrals [s] | 1810 | 1821 | 20156 | 24569 |

Summed over the `QuadSourceIntegral` rows, from what the rows themselves record (QCD):

| Column | Q-b | Q-a | ratio |
|---|---|---|---|
| `compute_time` [s] | 119454 | 146234 | 1.224 |
| `WKB_Levin_elapsed` [s] | 115764 | 142458 | 1.231 |
| `WKB_Levin_evaluations` | 1.631e6 | 1.687e6 | 1.034 |
| `WKB_Levin_num_regions` | 210966 | 218307 | 1.035 |
| `analytic_compute_time` [s] | 3311 | 3323 | 1.004 |

So the Levin integrals took 23 % longer in all, for 3 % more evaluations. The analytic integrals of the same rows, whose values do not move, took the
same time. The extra time is spread widely: 718 rows took longer and 108 less, and the 50 rows with the largest increase hold 30 % of it. Over the
826 rows with a Levin part, the time per evaluation rose by 15 % in the median. **The cause of the longer time per evaluation has not been shown**
(`[02-qcd-levin-integrals-take-longer-per-evaluation]`). On LambdaCDM the same sums agree to 0.6 % and the evaluation and region
counts are equal.

## The predictions

| | | Verdict |
|---|---|---|
| **P1** | Outside the change's reach nothing differs but the volatile columns, the unused `QCD_Cosmology` row and `reused` | **Held** on both pairs |
| **P2** | The unpaired rows are those listed and no others | **Held** on both pairs |
| **P3** | $T$ on QCD moves as tabulated | **Held**, every entry |
| **P4** | No size was predicted for `total` | Nothing to hold or fail; measured above |

## The after stores can be used

- **Fingerprints** (`certification/out/fingerprint_*.txt`), each taken in its own tree, `problems: none`, and equal to the one the build's run recorded:

  | Store | Digest |
  |---|---|
  | L-b | `8d0feb91dfd0c60fa43ce203632fe0c5f9ab535e955ae91f6b05982359fe0dc4` |
  | L-a | `26b8e2656dbd1dd734ca0e287ef2b01f7254283d6435aa72b9371739813ad07a` |
  | Q-b | `3a4fb81cd75a5d54ca76c2c2ff5513307e27a619f77a064a6bd06fcc83053ed1` |
  | Q-a | `4499c1a81b83279417e3afeb7b6566e21263d833084c63511690b9e3d64847b9` |

- **Readers.** The six `extract_*.py` readers of `handover` 24 ran on L-a and Q-a in the after worktree: all twelve runs exit 0, and each left every file of its store identical in SHA-256, mtime and size, with no journal (`certification/out/readers_*.txt`).
- **Unchanged.** All 20 files of the four stores have at the end of the work the SHA-256 they had at the end of their builds (`certification/out/sha256_at_end_of_work.txt`).

## Checked again from the laptop

On 2026-12-28, after the session on the Mac Studio had finished (`certification/laptop_recheck/`):
- **Both comparisons were repeated** over SSH from the kept readings. The LambdaCDM and the QCD text output are each identical to `certification/out/`'s, line for line.
- **P1 and P2 were read from that output,** class by class and column by column, not from the session's own tables.
- **Q4's group table and flag counts, and Q5's sums, were recomputed** by a script that shares no code with the session's
  ([`recompute_q4.py`](certification/laptop_recheck/recompute_q4.py)). Every number agrees.
- All 20 store files had their end-of-build SHA-256, and all 88 copied files the SHA-256 the Mac Studio recorded (`certification/COPY_BACK_SHA256.txt`).
- The four manifests name the right commits, clean trees, one driver script (`ad3573a6…`) and the arguments of the prompt's §2.2. The lock was free and the four runs `done`.

## What this certificate does not cover

- **The production `zend` of 0.1.** All four stores stop at $z = 250$.
- **The 50-point $k$ grid.** Three $k$ per model: $10^5$ to $10^6$/Mpc on LambdaCDM, $2\times10^6$ to $3\times10^8$/Mpc on QCD. In particular not
  $3.6405\times10^6$/Mpc, where prompt 01 moves a grid node (§0 item 5), so no comparison was made where the grid itself changes.
- **The accuracy of the new values.** Two builds compared show what moved, not what is right. Prompt 01's tests and its start test are the evidence for that.
- **The phase-limited rows' accuracy:** 716 of the 1,161 QCD source-integral rows are phase-limited in one store or both.
- **`OneLoopIntegral`,** which no store holds.
