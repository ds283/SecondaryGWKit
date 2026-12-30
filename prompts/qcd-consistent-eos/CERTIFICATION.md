# Certification — the consistent QCD cosmology, `6fec29e73`

**Prompt:** [`04-certify-and-compare-the-source-integral.md`](04-certify-and-compare-the-source-integral.md) · **Log:** [`logs/04-certify-and-compare-the-source-integral.md`](logs/04-certify-and-compare-the-source-integral.md)
**Taken:** 2026-12-29 and 2026-12-30 (UTC). Part A on the Mac Studio, Part B on the laptop. Scripts and outputs: [`certification/`](certification/), [`measure_source.txt`](measure_source.txt).

**This campaign did not move the two old cosmologies: every value is bit-identical. The first `QCD_Consistent` store agrees with an independent direct solution. For $k \ge 2\times10^6$/Mpc its source integral differs from `QCD_Cosmology`'s
by at most 3.3 % in amplitude, in every triangle measured. For $k < 4\times10^5$/Mpc the direct solution alone gives up to 13 %, and no store has tested that.**

| Store | Model | Commit | $k$ [1/Mpc] | `zend` |
|---|---|---|---|---|
| L-a, `sound-speed-02-lcdm-after` (before) and L, `consistent-eos-04-lcdm` (after) | LambdaCDM | `cf34a7deb`, `6fec29e73` | 1e5, 3.162e5, 1e6 | 250 |
| Q-a, `sound-speed-02-qcd-after` (before) and Q, `consistent-eos-04-qcd` (after) | `QCD_Cosmology` | `cf34a7deb`, `6fec29e73` | 2e6, 2.449e7, 3e8 | 250 |
| C, `consistent-eos-04-consistent` | `QCD_Consistent` | `6fec29e73` | 2e6, 2.449e7, 3e8 | 250 |

## Answers

| # | Question | Answer |
|---|---|---|
| Q1 | Is `LambdaCDM` bit-identical? | **Yes.** 371,418 rows identical and paired. The only differences are P1's: `reused` in 24 `GkWKBIntegration` rows, and the new cosmology's own row ([`p1_lcdm.txt`](certification/out/p1_lcdm.txt)) |
| Q2 | Is `QCD_Cosmology` bit-identical? | **Yes.** 624,337 rows identical and paired; `reused` in 34 rows, and the new cosmology's row ([`p1_qcd.txt`](certification/out/p1_qcd.txt)) |
| Q3 | Is the `QCD_Consistent` store right? | **Yes, against the direct solution:** `total` agrees to **9.4e-6** up to $k(1+z)/H = 10$, and to **2.6e-4** from there to $10^5$. `QCD_Cosmology`'s figures are 9.4e-5 and 4.9e-3 (table below) |
| Q4 | How far does the source integral differ between the two QCD cosmologies? | $\ln A$: **−3.2 %** at $k=q=r=3\times10^8$, **+2.0 %** and **+1.2 %** at $k = 2.449\times10^7$, **−1.1 %** at $2\times10^6$ with $q=r=2.449\times10^7$; the other five at most 0.17 %. Phase: at most **0.036 rad** (table below) |
| Q5 | How much is the construction, and how much each step? | **The construction is worth at most 0.41 %** (spacing) and 0.17 % (smoothing) in $A$. It exceeds the difference in two modes, which are therefore not results. The rest comes from the fits made to agree (step 2) and the table (step 3), which largely cancel: at $(3\times10^8)^3$, +22 % and −25 % |
| Q6 | How does it go over the production $k$, with $q=r=k$? | **Above 10 keV, as asked:** 26 of the 50 $k$ can be read, from $5.0\times10^6$ up: median **0.64 %**, largest **−3.3 %** at $3\times10^8$. The other 24, 1e5 to $4.287\times10^6$, are left out. **Read later, at $z$ from 1e6 to 1e7,** those give a median of 3.0 % and up to **+13 %** (at 1e5) below $4\times10^5$, and at most 0.27 % above it |
| Q7 | What did it cost? | LambdaCDM 32 min 35 s, `QCD_Cosmology` 6 h 54 min 9 s, **`QCD_Consistent` 2 h 14 min**. The two repeated builds took the same time as before to 0.3 % and 0.1 % |

### Q3 — the store against the direct solution

Largest difference of `total` over the local envelope, by $k(1+z)/H$ ([`q34.txt`](certification/out/q34.txt), "Q3"; by mode in [`stores.txt`](certification/out/stores.txt)):

| Store | Modes | < 0.1 | 0.1–1 | 1–10 | 10–100 | 100–1e5 | > 1e5 |
|---|---|---|---|---|---|---|---|
| **`QCD_Consistent`** | $k \le 2.449\times10^7$ (6) | 9.4e-6 | 5.0e-6 | 8.5e-6 | 2.6e-4 | 4.9e-5 | 1.8e-3 |
| | $k = 3\times10^8$ (3) | 1.6e-6 | 2.9e-6 | 2.0e-6 | 2.4e-4 | 7.0e-5 | 6.4e-3 |
| `QCD_Cosmology` | $k \le 2.449\times10^7$ (6) | 2.2e-5 | 1.1e-5 | 9.4e-5 | 6.2e-4 | 1.8e-4 | 5.1e-3 |
| | $k = 3\times10^8$ (3) | 2.3e-6 | 2.4e-6 | 5.6e-6 | 3.5e-4 | 4.9e-3 | 4.4e-3 |

Past $10^5$ the direct solution's own phase drifts, as the prompt says (§0 item 7).

| `QuadSourceIntegral` rows | all | not converged | not within request | phase-limited |
|---|---|---|---|---|
| `QCD_Consistent` | 1062 | **0** | 31 | 615 |
| `QCD_Cosmology` | 1161 | 127 | 56 | 700 |

### Q4 — the two cosmologies, from the stores

$A$ and $\varphi$ of `total`$/(1+z) = A\sin(k\tau+\varphi)$, fitted at $240 \le z_{\rm response} < 5000$: 12 rows a mode on Q and 11 on C. *Can resolve* is the largest of the two fits' residuals and the two stores' `total_abserr`, over $A$. *Construction* is Q5's, the larger of the two.
([`q34.txt`](certification/out/q34.txt), "Q4"; repeated from the stores' files by separate code, [`recompute_q4.txt`](certification/laptop_recheck/recompute_q4.txt).)

| $k$, $q$, $r$ [1/Mpc] | $A$ on `QCD_Cosmology` | on `QCD_Consistent` [Mpc²] | **$\ln$ ratio** | **$\Delta\varphi$ [rad]** | can resolve | construction: $\ln A$, $\varphi$ | A result? |
|---|---|---|---|---|---|---|---|
| 2e6, 2e6, 2e6 | 1.045172e-24 | 1.044850e-24 | −0.0003 | +0.0014 | 1.4e-7 | 5.9e-5, 3e-5 | too small to tell (below) |
| 2e6, 2.449e7, 2.449e7 | 1.882043e-26 | 1.861612e-26 | **−0.0109** | −0.0060 | 3.2e-7 | 4.2e-4, 6e-4 | yes |
| 2e6, 3e8, 3e8 | 2.568058e-28 | 2.572360e-28 | +0.0017 | +0.0032 | 1.6e-5 | 4.7e-5, 1e-5 | yes |
| 2.449e7, 2e6, 2.449e7 | 2.354847e-28 | 2.402464e-28 | **+0.0200** | +0.0128 | 1.8e-5 | 1.7e-3, 4.0e-3 | yes |
| 2.449e7, 2.449e7, 2.449e7 | 5.617068e-28 | 5.682691e-28 | **+0.0116** | −0.0359 | 7.9e-6 | 7.6e-4, 8e-4 | yes |
| 2.449e7, 3e8, 3e8 | 9.664265e-30 | 9.676882e-30 | +0.0013 | −0.0035 | 1.3e-4 | 9.0e-5, 9e-5 | yes |
| 3e8, 2e6, 3e8 | 1.175496e-31 | 1.177151e-31 | not resolved | not resolved | 1.2e-2 | **4.1e-3, 8.4e-3** | **no** |
| 3e8, 2.449e7, 3e8 | 1.190900e-31 | 1.189172e-31 | not resolved | −0.0140 | 6.8e-3 | **2.1e-3**, 4.8e-3 | **no** in $A$ |
| 3e8, 3e8, 3e8 | 2.481135e-31 | 2.402681e-31 | **−0.0321** | −0.0147 | 2.0e-3 | 8.6e-4, 7e-4 | yes |

**At $(2\times10^6)^3$ the ratio, −3.1e-4, is resolved by the stores but means little.** `QCD_Cosmology`'s step in $H$ at 10 keV moves $A$ by up to 2.3e-3, and where $T$ starts moves the ratio by up to 3.2e-4 (prompt §0 item 8).

### Q5 — which step, and what the construction is worth

Changes of $\ln A$ above 10 keV, in units of $10^{-3}$, from the direct solution ([`measure_source.txt`](measure_source.txt), "Change of ln A, above 10 keV"; the phases and the lowest decade are there too).

| $k$, $q$, $r$ | C less Q | 1a $g_s$ today | 2 the fits agree | 3 the table | 4 and 5, below 10 MeV | construction: 0.14 | smoothed | the data: fits for table |
|---|---|---|---|---|---|---|---|---|
| 2e6, 2e6, 2e6 | −0.99 | −1.37 | +0.70 | −0.08 | −0.23 | +0.06 | 0.00 | +0.03 |
| 2e6, 2.449e7, 2.449e7 | −11.0 | −1.57 | +6.57 | −16.0 | 0.00 | +0.19 | +0.42 | +16.0 |
| 2e6, 3e8, 3e8 | +1.17 | −1.53 | +2.18 | +0.52 | 0.00 | −0.05 | +0.01 | −0.52 |
| 2.449e7, 2e6, 2.449e7 | +22.3 | −2.29 | +26.9 | −2.16 | −0.20 | −1.41 | +1.73 | +2.32 |
| 2.449e7, 2.449e7, 2.449e7 | +10.3 | −1.31 | +32.6 | −21.0 | −0.01 | −0.76 | −0.35 | +21.0 |
| 2.449e7, 3e8, 3e8 | +1.37 | −1.53 | +7.62 | −4.73 | 0.00 | −0.09 | −0.02 | +4.73 |
| 3e8, 2e6, 3e8 | −1.46 | −1.83 | +1.41 | −0.97 | −0.07 | **+4.12** | −1.00 | +1.15 |
| 3e8, 2.449e7, 3e8 | +0.86 | −1.60 | +0.27 | +2.17 | +0.03 | **+2.13** | −0.29 | −2.20 |
| 3e8, 3e8, 3e8 | −32.5 | −1.03 | **+221** | **−252** | 0.00 | +0.04 | +0.86 | **+252** |

- **The steps sum to the whole** in every mode. Step 1b acts only after 10 keV and is 0 here.
- **The construction and the data are two different things** (D11). The construction, another knot spacing or the table's step smoothed over, is worth at most 4.1e-3; the prompt allowed 1.2 %. The data, the published fits made consistent in place of the table, is worth up to 0.25.
- **That 0.25 is not an uncertainty of the physics as such.** It is what one choice of input for the other does to $k=q=r$ at $3\times10^8$, the mode that is most sensitive to it among the nine.
- **The 14 % drop is absent, as expected.** Step 5, which lowers $T^2$ by 14 % after 50 keV, moves these nine by at most 3.2e-4.

### Q6 — over the production $k$, $q=r=k$

$\lvert\Delta\ln A\rvert$, C less Q ([`measure_source.txt`](measure_source.txt), "The same with every step"). The $k$ below $5\times10^6$ are read at $z$ from 1e6 to 1e7, because their source has not died away by 10 keV. The rest are read above 10 keV.

| $k$ [1/Mpc] | $k$ in it | median | largest | mostly from | construction, largest |
|---|---|---|---|---|---|
| below 4e5 | 9 | **3.0e-2** | **+0.13** at 1e5 | step 5, $c_s^2$ below 10 MeV | 7.8e-5 |
| 4e5 to 5e6 | 15 | 8.2e-4 | 2.7e-3 at 4.3e6 | several, all small | 9.4e-5 |
| 5e6 to 2e7 | 9 | 6.3e-3 | 1.2e-2 at 7.0e6 | steps 2 and 3 | 6.5e-4 |
| above 2e7 | 17 | 7.0e-3 | −3.2e-2 at 3.0e8 | steps 2 and 3, up to 0.26 each at 2.2e8 | 3.4e-3 |

- **The six lowest $k$,** 1e5 to 2.3e5: +0.13, −0.060, −0.098, +0.016, +0.041, −0.030. The sign changes between neighbours, so the 50 $k$ do not follow it.
- **It arises at $z$ from about 2.5e9 to 4e8** at $k=10^5$ ("When the differences arise"). That is around electron–positron annihilation, where $c_s^2$ has its least value below 10 MeV: 0.270 on `QCD_Cosmology` and 0.298 on `QCD_Consistent`.
- **At two $k$, 8.4e5 and 1.2e6, the later reading's difference is below its own residual.**
- **No store has tested the direct solution below $k = 2\times10^6$/Mpc on either QCD cosmology.** `[04-the-low-k-difference-has-no-store-behind-it]`.

### Q7 — cost

([`q7_cost.txt`](certification/out/q7_cost.txt), `certification/out/q7_row_times_*.txt`.) `--cpus 6`, one build at a time.

| | L-a | L | Q-a | Q | C |
|---|---|---|---|---|---|
| Wall, launch to last heartbeat | 32 m 30 s | 32 m 35 s | 6 h 54 m 29 s | 6 h 54 m 9 s | **2 h 14 m 0 s** |
| Transfer function, numerical and WKB [s] | 1.3 | 1.3 | 11.8 | 11.5 | 3.9 |
| Green's function, numerical and WKB [s] | 81 | 82 | 210 | 199 | 158 |
| Green's functions for source redshift [s] | 23.3 | 23.1 | 43.1 | 41.7 | 36.0 |
| Source integrals [s] | 1821 | 1826 | 24570 | 24560 | **7813** |

| Sum over the `QuadSourceIntegral` rows | Q-a | Q | C | Q / Q-a | C / Q |
|---|---|---|---|---|---|
| rows | 1161 | 1161 | 1062 | | 0.91 |
| `compute_time` [s] | 146234 | 145639 | 46534 | 0.996 | 0.320 |
| `WKB_Levin_elapsed` [s] | 142458 | 141890 | 43386 | 0.996 | 0.306 |
| `WKB_Levin_evaluations` | 1.687e6 | 1.687e6 | 6.856e5 | 1.000 | 0.406 |
| `analytic_compute_time` [s] | 3323 | 3303 | 3001 | 0.994 | 0.909 |

**`QCD_Consistent` costs a third as much:** fewer evaluations (0.41), each of them quicker (0.75). It has no break point and 4,251 `GkWKBPiece` rows, against 3 and 9,728. Which of these is the cause was not tested.
**A build's time repeats to 0.4 % or better** on this machine, on both models.

## The predictions

| | | Verdict |
|---|---|---|
| **P1** | The two old cosmologies are bit-identical but for the volatile columns, `reused` and one new row | **Held** on both pairs |
| **P2** | The shape of store C | **Held:** 1417 source redshifts, 119 response redshifts (118 of them with source integrals, on Q 129 of 130), 1062 source integrals, no break point, `ep_junction_efolds` 6 in every WKB row and 5 in L's and Q's ([`p2_shape.txt`](certification/out/p2_shape.txt), [`p2_counts.txt`](certification/out/p2_counts.txt)) |
| **P3** | C agrees with the direct solution to 2e-4, 1e-3 and, at $3\times10^8$, 1e-2 | **Held:** 9.4e-6, 2.6e-4 and 6.4e-3 |
| **P4** | The nine differences | **Failed in two phases of 27 numbers.** At (2.449e7, 2e6, 2.449e7) and (2.449e7)³, $\Delta\varphi$ is 1.19e-3 and 1.21e-3 rad from the prediction, which claimed 1e-3. Every $\ln$ ratio is within 3.9e-4 and every $A$ within 4.3e-4 ([`q34.txt`](certification/out/q34.txt), "P4") |

**P4's miss is the prediction's, not the store's.** The prediction took $\varphi$ on `QCD_Consistent` from the direct solution, whose steps are too long for its phase at these two modes. With two and four times as many steps per radian, the store's phase differs from it by

| Mode | as predicted | twice the steps | four times |
|---|---|---|---|
| 2.449e7, 2e6, 2.449e7 | +1.17e-3 | +6.1e-5 | −8.6e-6 |
| 2.449e7, 2.449e7, 2.449e7 | +1.27e-3 | +1.4e-4 | +7.2e-5 |

and $A$ moves by at most 4.1e-5 ([`step_size.txt`](certification/laptop_recheck/step_size.txt)). The prompt's claim of 1e-3 for $\varphi$ was too narrow. Q5's and Q6's differences are not affected: each compares two solutions with the same steps.

## The stores can be used

- **Fingerprints,** `problems: none`, each equal to its run's ([`fingerprint_compare.txt`](certification/out/fingerprint_compare.txt)):

  | Store | Digest |
  |---|---|
  | L | `f9285384e003891c4f4d47a9c3315d4ba12373efbc7624008e06010b335cbe69` |
  | Q | `a86a03cff91586fef4d4c796d7250fc5154d5bad924d8566941ec99295c46126` |
  | C | `0df36d0390e5cdc68fa903f01a16057b0dffc2b8fa43a06203dfa826fd460e30` |

- **Readers.** The six `extract_*.py` ran on Q and C: all twelve exit 0 and leave every file of the store identical, with no journal (`certification/out/readers_*.txt`).
- **Unchanged.** All 25 files of the five stores have the SHA-256 they had at the end of their builds ([`sha256_at_end_of_work.txt`](certification/out/sha256_at_end_of_work.txt)).

## Checked again from the laptop

On 2026-12-30, after Part A had finished:
- **Both comparisons were repeated** over SSH from the readings. Each JSON report is byte-identical to `certification/out/`'s, and P1 was read from it class by class.
- **Q4, the flags and Q7's sums were recomputed from the stores' own files** by code that shares nothing with Part A's ([`recompute_q4.py`](certification/laptop_recheck/recompute_q4.py)). The flags and sums are equal. $\ln$ of the ratio agrees to 3e-6 and $\Delta\varphi$ to 6e-6 rad.
- All 86 copied files have the SHA-256 the Mac Studio recorded ([`COPY_BACK_SHA256.txt`](certification/COPY_BACK_SHA256.txt)), and so do the three new stores and readings there. The runs are `done`, the lock is free, no Ray process is left and the worktree is gone.
- The solver was checked at three modes: twice the steps moves $A$ by at most 3.7e-5, half the spacing of its tables by 1.2e-7. The prompt allowed 1e-4.

## What this certificate does not cover

- **Any QCD store below $k = 2\times10^6$/Mpc.** Q6's largest number, 13 %, rests on the direct solution alone.
- **The production `zend` of 0.1.** All five stores stop at $z = 250$.
- **The 50-point $k$ grid.** Three $k$ per model.
- **What the integral over $q$ and $r$ makes of these differences.** `OneLoopIntegral` holds no rows in any store.
- **Which equation of state is right.** Q4 to Q6 say how far two choices differ. Nor is either $c_s^2$ below 10 MeV exact once neutrinos stream freely (D2).
- **The accuracy of the 615 phase-limited rows of C** beyond the comparison above.
