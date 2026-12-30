# Log 01a — share values between the four phase groups

**Prompt:** [`01a-share-values-between-the-groups.md`](../01a-share-values-between-the-groups.md)
**Commit:** *"Share values between the phase groups"*
**Model:** Claude Opus 5.6
**Date:** 2026-12-30
**Result:** complete. **The ten stored source integrals are recomputed bit for bit in 80.1 s, against 147.7 s with 01 and 610.7 s stored.** All eight test roots pass. No issue opened.

## Answers

**Q1. Are the ten rows bit-identical to the store?** Yes: 0 differences in each ([`rows.txt`](../measurements/01a/rows.txt)). [`memory.py`](../measurements/01a/memory.py) also compares every group's counts of regions and evaluations and the row's other columns: 0 differences, on these rows and on the store's busiest ([`memory.txt`](../measurements/01a/memory.txt)).

**Q2. How long does each take?** Between 1.2 and 2.1 times less than with 01, and 4.4 to 9.5 times less than stored. No row is slower.

| $k, q, r$ (1/Mpc) | $z_{\rm response}$ | stored (s) | 01 (s) | now (s) | now, repeated (s) |
|---|---|---|---|---|---|
| 2e6, 2e6, 2e6 | 9.09e6 | 90.8 | 21.9 | 11.4 | 11.3 |
| 3e8, 3e8, 3e8 | 1.44e8 | 97.5 | 23.7 | 13.0 | 13.0 |
| 2e6, 2.449e7, 2.449e7 | 9.2e6 | 88.3 | 19.8 | 9.8 | 9.8 |
| 2.449e7, 2e6, 2.449e7 | 1.2e7 | 55.7 | 14.4 | 8.2 | 8.2 |
| 3e8, 2.449e7, 3e8 | 1.44e8 | 54.1 | 13.4 | 7.0 | 6.9 |
| 2e6, 3e8, 3e8 | 1e7 | 78.2 | 18.8 | 8.8 | 9.1 |
| 2.449e7, 3e8, 3e8 | 1e9 | 77.1 | 16.8 | 8.1 | 7.9 |
| 3e8, 2e6, 3e8 | 1e9 | 31.1 | 8.3 | 5.3 | 5.3 |
| 2e6, 2e6, 2e6 | 1e10 | 18.5 | 5.4 | 4.2 | 4.2 |
| 2.449e7, 2.449e7, 2.449e7 | 1e11 | 19.4 | 5.2 | 4.3 | 4.1 |
| **all ten** | | **610.7** | **147.7** | **80.1** | **79.8** |

01's column is 01's code timed again beside this one, on the laptop, with the three passes interleaved. The prompt predicted about 11 and 12 s for the first two.

**Q3. How much memory does a row take, and does it add up?** At most 53 MB for the ten rows, and 60 MB for the store's busiest row, each in a process of its own. **It does not add up.**
- The busiest row, run six times in one process, adds 51 MB the first time and nothing after that: 336, 332, 329, 330, 331, 331 MB.
- The ten rows in turn go from 286 to 337 MB. The first adds 37 MB, which the process keeps and uses again; the other nine add 14 MB between them. With 01's code those nine add 13 MB too (290 to 303 MB), so that part is not the shared values.
- **The limit.** Of one quantity a row keeps at most 8,350 grids, on the busiest row, with 2,387 solver evaluations. That is 3.5 to 5 grids an evaluation on rows of more than 1,000 evaluations, and up to 10 on the shortest, which keep under 1,000 grids. The longest `QCD_Cosmology` row has 10,670 evaluations, so up to about 53,000 grids: **65,536 stands.** In proportion that row would take 270 to 380 MB, which is under the 1 GB of prompt §5. This was not measured: no such row was run.

**Q4. Do all eight roots pass?** All pass: 1,830 tests, 2 of them skipped. ComputeTargets, run module by module and `test_quadsource_integral` class by class, has 887: 01's 880 and the 7 new ones.

## What shipped

- **`phase_groups._remembered`**: a function of `log_z` that keeps its answers, for whole grids by their bytes and for single numbers by value, and hands out arrays that cannot be written to. `terms_at` is now one of these, in place of its own two caches.
- **`_OscillatoryT` and `_OscillatoryG`** remember the phase and the phase mod $2\pi$, and $\omega$ (for $T$) or $d\theta/d\log(1+z)$ (for $G$). The composed phases call these. `factor.phase` is still the plain phase, and `tools/filon_reference.py` is untouched.
- **`GRID_CACHE_SIZE`** is 65,536, with the reason beside it.
- **`CumulativeTable.end_partial`** keeps its answer for the last array it was given.
- **Tests**: [`test_shared_values.py`](../../../ComputeTargets/tests/test_shared_values.py), 7 tests, about 3 s.
- Prompt 02's P3 and its wall time for `QCD_Consistent` are restated: a factor of 6 to 9, and about 25 minutes.

## Deviations from the prompt

1. **A single number is remembered by its type as well as its value.** IMPLEMENTATION CHOICE. `sum()` compensates for rounding on a `float` and not on an equal `np.float64`, so an answer computed for one could carry other bits than the other would get. No such difference was seen; this rules it out. It has a test of its own.
2. **S2 also counts $M$ and $d\ln M/dz$**, in place of the amplitudes themselves, which are formed inside `build_phase_groups`. IMPLEMENTATION CHOICE.
3. **The busiest stored row was run as well as the ten**, for Q3. IMPLEMENTATION CHOICE.

## Verification performed

**Each mutation was seen to fail its test**, in a scratch copy of the tree that was thrown away. The copy without a mutation passes.

| Test | Mutation | Failed |
|---|---|---|
| S1 | the key leaves out the last abscissa | S1, S2 |
| S2 | a memory for each group | S2 |
| S2 | a limit of 8 grids | S2, S4 |
| S3 | the read-only flag removed, in the groups | S3 |
| S3 | the same, in the table | S3 |
| S4 | the memory at module level | S4, S6 |
| S4 | $\omega$ remembered through `self`, which makes a reference cycle | S4 |
| S5 | lengths compared in place of bytes | S1, S2, S5 |
| S6 | the table stores its grid before it has the answer | S6 |
| type | the type left out of the key | its own test |

- **S4 runs the solver on the four groups with the garbage collector off,** so it shows that neither the groups nor the solver keeps the memory in a reference cycle.
- The store's five files match the SHA-256 in [`KEPT_ON_MAC_STUDIO.txt`](../../qcd-consistent-eos/certification/KEPT_ON_MAC_STUDIO.txt). They were copied to the laptop and only read.
- `black --check` is clean.
- **Not done here:** no store was built. That is prompt 02.

## Observations not acted on

- Of each row, 1.5 to 5.7 s is now spent outside the phase groups' integrals: a fifth to three quarters of its time. The store records 2.8 s a row for the analytic check, so that is most of it, as README §6 item 3 foresaw.

## State handed to the next prompt

- Prompt 02 runs at this commit and certifies 01 and 01a together. It still waits for the Mac Studio.
- **On `QCD_Cosmology`, watch the memory of the workers.** The estimate for the longest row is 270 to 380 MB in a worker, there are six workers, and nothing here measured it.
