# Prompt 01a — share values between the four phase groups

**Campaign:** [`README.md`](README.md) · **Board item:** **A5** · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-30, at `f117b30bd`, after 01. **It lands before 02,** so that one set of stores certifies both.
**Where it runs:** the laptop, in the worktree that holds `one-loop-reference`. No Ray, no lock. It reads a copy of one store.
**Changes production:** yes, in how often values are computed. **No value may change, not in its last bit.** **Commits:** one.
**Recommended model:** Opus.

Where $G$, $q$ and $r$ all oscillate, a source integral is four Levin integrals, one after another: $G+q+r$, $G+q-r$, $G-q+r$, $G-q-r$. They ask for the same phases, frequencies and amplitudes, mostly on the same grids, and today each computes them again. **Remembering them takes the four integrals from 17.4 to 6.8 s, 18.1 to 6.9 s and 10.4 to 4.3 s on three stored rows, with every value and error estimate bit-identical.**

## 0. What writing this prompt found

[`designs.py`](measurements/designs.py) runs the four integrals of a row with each design, one design a process ([`designs.txt`](measurements/designs.txt)):

| Design | Row 1 (s) | Row 2 (s) | Row 3 (s) | Memory |
|---|---|---|---|---|
| today | 17.4 | 18.1 | 10.4 | 7 to 10 MB |
| whole grids, the last 1,024 of each quantity | 16.1 | 16.8 | 8.0 | 13 to 23 MB |
| whole grids, all of them | 8.9 | 9.4 | 5.9 | 28 to 56 MB |
| … and single points | 8.2 | 8.3 | 5.2 | 30 to 53 MB |
| **… and the table's last grid** | **6.8** | **6.9** | **4.3** | **30 to 54 MB** |
| single abscissae in place of grids | 9.8 | 10.0 | 6.3 | 162 to 259 MB |

*Rows: $k=q=r=2\times10^6$ at $z=9.09\times10^6$; $k=q=r=3\times10^8$ at $1.44\times10^8$; $k=r=2.449\times10^7$, $q=2\times10^6$ at $1.2\times10^7$.*

1. **The mechanism is already in the code, and does not work.** `build_phase_groups` remembers the amplitudes of the last 1,024 grids, and all four groups read that memory. But one group asks for more than 1,024, so by the time the next group comes back to a grid it has been dropped: on row 1, 8,781 grids are computed for 17,568 requests, which is $f_\sin$ and $f_\cos$ sharing and nothing more. With all grids kept, 4,300 are.
2. **Remember whole grids, not single abscissae.** That is faster, needs a fifth of the memory, and is what the code does now.
3. **The table's last grid.** $\theta_q$ and $\theta_r$ come from the same cumulative table, and are asked for on the same grid one after the other. A table that keeps its answer for the last grid it was given answers the second for nothing.
4. **`tools/filon_reference.py` looks inside the phase groups.** `production_edges` reads the factors through `theta.__closure__[0]` and `terms_at.__wrapped__`, then `factor.phase`, `factor._f` and `factor._Gk`. Leave those as they are.
5. **What patching costs.** `reuse.py` replaced methods on the phases and tables themselves. Production must not: those objects outlive the row.

## 1. What to build

**1.1 The memory of the groups,** in `ComputeTargets/phase_groups.py`. It belongs to one `build_phase_groups` call: made there, reached only through the groups it returns, gone when they are gone.
- It covers the phase $\theta$, $\theta$ mod $2\pi$ and $d\theta/d\log(1+z)$ of each oscillating factor, and the amplitudes. For $q$ and $r$ remember $\omega$ rather than $\theta'$: the amplitudes use it too.
- **One small helper** that wraps a function of `log_z`, remembers its answers for grids by their bytes and for single numbers by value, and returns arrays that cannot be written to. `terms_at` uses it as well, in place of its own two caches, and keeps `__wrapped__`.
- **Put it on the factor adapters** (`_OscillatoryT`, `_OscillatoryG`) as methods that the composed phases call. `factor.phase` stays the plain phase (§0 item 4).

**1.2 The limit,** `GRID_CACHE_SIZE`. It must exceed what a row asks for, or the memory does nothing (§0 item 1). Row 1 keeps at most 6,544 grids of one quantity, in 1,659 solver evaluations, about 4 for each. The largest stored row of `QCD_Consistent` has 2,387 evaluations, and of `QCD_Cosmology` 10,670. That suggests 65,536. At 1.3 kB an entry the busiest row would then use about 325 MB in a worker. **Measure it** (Q3) and state the reason for the number in its comment. A row that passes the limit is slower, never wrong.

**1.3 The table's last grid,** in `CumulativeTable`: the array form of `end_partial` keeps the bytes of the last grid and its answer, read-only. One grid, no more. `shifted()` builds a new table, which starts without one: its nodes are the same, but do not rely on it. The scalar path does not change.

**Out of scope.** Recognising that $q=r$ makes two groups the same integral: with the memory, the second already costs 0.5 s. Sharing between rows, and longer arrays (README §6). The solver: `AdaptiveLevin` is not touched.

## 2. Tests

Add to `ComputeTargets/tests/test_array_arguments.py`, or a module beside it. **Make each mutation, see its test fail, undo it, and log it.**

| # | Test | Mutation |
|---|---|---|
| S1 | T3 of prompt 01 again with the memory warm: ask each callable of all four groups for the same grids twice, in a mixed order, and compare with fresh scalar calls | the key leaves out the last abscissa |
| S2 | Run the solver on the four groups of the realistic case. **Count what the phases, $\omega$ and the amplitudes are asked underneath:** no grid twice for one quantity | a memory for each group in place of one for all |
| S3 | Whatever a group returns cannot be written to, or is a new array | the read-only flag removed |
| S4 | The memory goes with the groups: a weak reference to a remembered array dies when they do, without a call to `gc.collect()` | the memory kept at module level |
| S5 | A table asked for grid A, then B, then A gives each its own answer; so does the same array object after its contents change; so do two tables in turn | the comparison of bytes replaced by one of length |
| S6 | An error is not remembered: an array out of range raises the same error twice, and a good grid after it is right | none; it guards a way of writing the helper |

T1 to T7 and `test_quadsource_knots` must pass unchanged.

## 3. Questions the log answers first, with numbers

| # | Question |
|---|---|
| Q1 | Are the ten rows of README §1 bit-identical to the store, all columns but the volatile ones? |
| Q2 | How long does each take, beside the stored time and 01's? |
| Q3 | How much does the resident memory of a process grow over a row, for the ten rows? And over ten rows run in turn in one process: does it come back, or add up? |
| Q4 | Do all eight roots pass? |

**The rows.** `profile_levin.py STORE time K Q R Z`, three at a time with `OMP_NUM_THREADS=1`; about a minute for all ten. The list is in [`rows.txt`](measurements/rows.txt). The store is `consistent-eos-04-consistent`, five files on the Mac Studio, checked against [`KEPT_ON_MAC_STUDIO.txt`](../qcd-consistent-eos/certification/KEPT_ON_MAC_STUDIO.txt). `profile_levin.py`'s mode `capture` saves the calls that `designs.py` reads.

**Predictions.** Q1: 0 differences. Q2: a row takes 01's time less about 6 to 11 s where all three oscillate for long, so the first two take about 11 and 12 s, not 21 and 24. Q3: under 100 MB a row, and it does not add up.

## 4. Acceptance

1. Q1: 0 differences.
2. S1 to S6 pass, and each mutation of S1 to S5 fails its test.
3. No row is slower than with 01, beyond the scatter of a repeated run.
4. The memory does not add up from row to row.
5. The eight roots pass, ComputeTargets by module; `black --check` is clean.

## 5. Stop and ask if

- Any bit differs. A remembered value is the value, so there is no harmless cause.
- A row needs more than 1 GB, or the memory cannot be made to go with the groups.
- An existing test needs a change.

## 6. The log and the commit

Log to `logs/01a-share-values-between-the-groups.md`, in README §5's format. The same commit updates the board and the campaign's row in [`prompts/INDEX.md`](../INDEX.md), and **restates 02's P3 and its expected wall time** from Q2, before any store is built. The new outputs go in `measurements/01a/`; 01's stay as they are.
Subject: *"Share values between the phase groups"*.
