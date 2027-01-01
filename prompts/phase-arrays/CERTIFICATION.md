# Certification — arrays and shared values, `d4f58fffb`

**Prompt:** [`02-certify-with-three-stores.md`](02-certify-with-three-stores.md) · **Log:** [`logs/02-certify-with-three-stores.md`](logs/02-certify-with-three-stores.md)
**Taken:** 2026-12-31 and 2027-01-01 (UTC), on the Mac Studio. Scripts, outputs and run directories: [`certification/`](certification/).

**01 and 01a changed no stored value: three whole stores are bit-identical to the ones that the old code built. The source integrals take 7.2 times less time on `QCD_Consistent`, 3.5 on LambdaCDM and 3.4 on `QCD_Cosmology`. Later builds can run on this code.**

| Store, before → after | Model | $k$ [1/Mpc] | Rows of `QuadSourceIntegral` |
|---|---|---|---|
| C: `consistent-eos-04-consistent` → `phase-arrays-02-consistent` | `QCD_Consistent` | 2e6, 2.449e7, 3e8 | 1,062 |
| L: `consistent-eos-04-lcdm` → `phase-arrays-02-lcdm` | LambdaCDM | 1e5, 3.162e5, 1e6 | 864 |
| Q: `consistent-eos-04-qcd` → `phase-arrays-02-qcd` | `QCD_Cosmology` | 2e6, 2.449e7, 3e8 | 1,161 |

Before is `6fec29e73`, after is `d4f58fffb`. Everything else is the same, the six workers included.

## Answers

| # | Question | Answer |
|---|---|---|
| Q1 | Is every value bit-identical? | **Yes, in every class and every value table of all three stores.** Identical rows: 544,317 on C, 371,415 on L, 624,340 on Q. The only differences are the key `reused` in `GkWKBIntegration`'s metadata, in 28, 28 and 32 rows, as P1 allows. No row is on one side only |
| Q2 | What time was saved? | **Summed `compute_time`: 7.2 times less on C, 3.5 on L, 3.4 on Q. Wall time: 2 h 14 min → 23 min, 33 → 11 min, 6 h 54 min → 2 h 6 min** (table below) |
| Q3 | Is any row slower? | **No row with a Levin part is.** Of the 319, 291 and 335 rows without one, 250, 192 and 239 are slower: by at most **0.19 s**, and by 4.1, 0.3 and 3.8 s in all. Each of them takes under 0.5 s in both builds. Together the rows without a Levin part still take less time than before |
| Q4 | What does the time now consist of? | C: Levin **63 %**, analytic check 34 %, the rest 3 %. L: 39 %, **60 %**, 1 %. Q: **93 %**, 6 %, 1 % |

### Q2 and Q4 — the times

Sums over the rows of `QuadSourceIntegral`, in seconds ([`cost_C.txt`](certification/out/cost_C.txt), [`cost_L.txt`](certification/out/cost_L.txt), [`cost_Q.txt`](certification/out/cost_Q.txt), [`times.txt`](certification/out/times.txt)).

| | C, `QCD_Consistent` | L, LambdaCDM | Q, `QCD_Cosmology` |
|---|---|---|---|
| `compute_time` | 46,534 → 6,486 (**7.17**) | 10,821 → 3,055 (**3.54**) | 145,639 → 42,887 (**3.40**) |
| `WKB_Levin_elapsed` | 43,386 → 4,097 (10.6) | 8,137 → 1,194 (6.8) | 141,890 → 39,986 (3.5) |
| `analytic_compute_time` | 3,001 → 2,226 (1.35) | 2,662 → 1,838 (1.45) | 3,303 → 2,441 (1.35) |
| the rest | 146 → 164 | 22 → 24 | 446 → 459 |
| longest row | 114.8 → 16.5 | 30.5 → 9.2 | 667.2 → 209.7 |
| rows with a Levin part, before over after: least, median, most | 1.6, 7.2, 11.1 | 1.7, 3.6, 5.3 | 1.2, 3.5, 4.8 |
| the stage of the source integrals, elapsed | 7,813 → 1,132 | 1,826 → 525 | 24,560 → 7,273 |
| wall time of the build | 2 h 14 min 0 s → **22 min 55 s** (5.8) | 32 min 35 s → **10 min 53 s** (3.0) | 6 h 54 min 9 s → **2 h 6 min 2 s** (3.3) |

- **C gains most because its $H$, $w$ and $c_s^2$ take arrays. Q gains least in the Levin part:** the fits behind `QCD_Cosmology` still answer one point at a time, by the campaign's design (README §2, D2).
- **On L the analytic check is now the largest part,** and on C a third.
- Every other stage that takes more than a second takes the same time as before, to within 8 %.
- One build each, on a machine that also serves a website.

## The predictions

| | Predicted | Found |
|---|---|---|
| **P1** | no computed value differs; only `reused`; no class on one side only | **held**, on all three. `--compare` ended with exit 1 each time, as expected, with no `--pair` |
| **P2** | the same sums of Levin evaluations and regions | **held**: C 685,628 and 86,256; L 448,201 and 56,436; Q 1,687,245 and 218,307. No single row differs either |
| **P3** | C's summed `compute_time` falls by a factor of 6 to 9 | **held: 7.17**. 01a's ten rows gave 7.6, and about 25 min for the build, which took 22 min 55 s |

## How the values were compared

1. **`tools/store_value_diff.py`**, on the kept reading of each old store and a new reading of each new one: [`p1_C.txt`](certification/out/p1_C.txt), [`p1_L.txt`](certification/out/p1_L.txt), [`p1_Q.txt`](certification/out/p1_Q.txt), by class and value table. I ran the three comparisons again afterwards, and the output is the same byte for byte.
2. **Separate code that shares nothing with that tool,** plain SQL on the stores' own files: [`recompare_stores.py`](certification/recheck/recompare_stores.py). It compares each table as a collection of rows, every float by all its bits. In all three pairs, **no row of any table is on one side only** ([C](certification/recheck/recompare_C.txt), [L](certification/recheck/recompare_L.txt), [Q](certification/recheck/recompare_Q.txt)). It gives the same sums as the table above.

**Both leave out** times, labels, time stamps and `GkSource`'s digest of its parents. The second also leaves out the serials that name neither a redshift, a wavenumber nor a parent. `OneLoopIntegral` has no rows, so nothing is shown about it.

**01 and 01a are the only changes of behaviour between the sides.** The code outside `prompts/` and `docs/` differs in 16 files, the same 16 as at 01a's commit. After that commit only a comment in `GkSourcePolicyData.py` and a docstring in `GenericEOS.py` changed ([`diff_01a_head.patch`](certification/out/diff_01a_head.patch)).

## Memory

The values that 01a keeps for a row were estimated at 270 to 380 MB for the longest row on `QCD_Cosmology`, and not measured. In build Q the largest source-integral worker reached **618 MB**, the whole process, read once a minute ([`memory.txt`](certification/out/memory.txt)). That figure includes Python, its libraries and memory shared with Ray's object store, so it does not test the estimate. The whole worker is under the 1 GB that 01a allowed for a row. On C the largest was 683 MB, on L 428 MB.

## Kept

The three new stores and their readings are on the Mac Studio, with SHA-256 in [`KEPT_ON_MAC_STUDIO.txt`](certification/KEPT_ON_MAC_STUDIO.txt). The old ones are kept too.
