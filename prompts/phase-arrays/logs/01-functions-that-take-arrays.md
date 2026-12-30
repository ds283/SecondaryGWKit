# Log 01 — let the phases and amplitudes accept arrays

**Prompt:** [`01-functions-that-take-arrays.md`](../01-functions-that-take-arrays.md)
**Commit:** *"Let the phases and amplitudes accept arrays"*
**Model:** Claude Opus 5.6
**Date:** 2026-12-30
**Result:** complete. **Ten stored source integrals are recomputed bit for bit in 146.5 s, against 610.7 s stored.** All eight test roots pass. No issue opened.

## Answers

**Q1. Are the ten rows bit-identical to the store?** Yes: 0 differences in each ([`rows.txt`](../measurements/rows.txt)).

**Q2. How long does each take?** Between 3.4 and 4.6 times less than stored. No row takes more than half its stored time.

| $k, q, r$ (1/Mpc) | $z_{\rm response}$ | stored (s) | now (s) | ratio |
|---|---|---|---|---|
| 2e6, 2e6, 2e6 | 9.09e6 | 90.8 | 21.2 | 4.3 |
| 3e8, 3e8, 3e8 | 1.44e8 | 97.5 | 23.7 | 4.1 |
| 2e6, 2.449e7, 2.449e7 | 9.2e6 | 88.3 | 19.9 | 4.4 |
| 2.449e7, 2e6, 2.449e7 | 1.2e7 | 55.7 | 14.4 | 3.9 |
| 3e8, 2.449e7, 3e8 | 1.44e8 | 54.1 | 13.3 | 4.1 |
| 2e6, 3e8, 3e8 | 1e7 | 78.2 | 18.3 | 4.3 |
| 2.449e7, 3e8, 3e8 | 1e9 | 77.1 | 16.8 | 4.6 |
| 3e8, 2e6, 3e8 | 1e9 | 31.1 | 8.3 | 3.7 |
| 2e6, 2e6, 2e6 | 1e10 | 18.5 | 5.4 | 3.4 |
| 2.449e7, 2.449e7, 2.449e7 | 1e11 | 19.4 | 5.2 | 3.7 |

The stored times are the Mac Studio's, and these are the laptop's with three rows at once. On the laptop the old code took 86.6 and 90.3 s for the first two (measured at planning, not repeated), so the machines are close enough for the ratio to mean something.

**Q3. Does every callable pass the solver's check, with the same bits?** Yes: 50 callables (ten phase groups, five each), 1,702 points each, 0 differences ([`leaf_bits.txt`](../measurements/leaf_bits.txt)).

**Q4. Do all eight roots pass, and is any slower?** All pass: 1,823 tests. Old and new code side by side on the same machine: `TestErrorBound`, the slowest class, takes 280 s against 510 s, and `tools` takes 69 s on both. The other roots were not timed on the old code; none of them took more than 73 s.

## What shipped

- **`CosmologyModels`**: $H$, $w$ and $c_s^2$ of the three cosmologies accept arrays. `GenericEOSBase.accepts_arrays` says whether an equation of state does. `QCD_Consistent_EOS` says yes. `QCD_EOS` says no and is called point by point, because it uses `pow`.
- **`ComputeTargets`**: `CumulativeTable.end_partial` and `delta`, `TablePrimitive`, `ZSplineWrapper`, `_ExpSplineWrapper`, `PrimitivePhase`, `TkSourceFunctions` and the phase groups, under their existing names. `SegmentedPrimitivePhase` is unchanged, as the prompt says.
- **`phase_groups._signed_sum`** reproduces Python's compensated `sum()` on arrays. The amplitudes have a second memory, of whole grids, and what it returns cannot be written to.
- **`AdaptiveLevin`**: a basis may offer `basis_on_grid`, and the Clenshaw–Curtis branch then asks once for its whole grid. A basis without it is asked point by point, as before. The docstring of `_sample_vectorized` no longer says that production's callables do not take arrays, and warns about `sum()` and `**`.
- **Tests**: [`CosmologyModels/tests/test_array_arguments.py`](../../../CosmologyModels/tests/test_array_arguments.py) (4) and [`ComputeTargets/tests/test_array_arguments.py`](../../../ComputeTargets/tests/test_array_arguments.py) (14). They take about 5 s together.
- [`measurements/`](../measurements/): the planning scripts run again on the finished code.

**An array that holds a number out of range raises that number's own error.** The array path finds the first offending entry and hands it to the scalar path, so there is one message, written once.

## Deviations from the prompt

1. **`QCD_Consistent_EOS.cs2`'s last lines moved into a helper, `_cs2`, that both paths call.** IMPLEMENTATION CHOICE. README §5 says the code for a single number is not edited. The alternative was to write the formula twice. The bits are unchanged: T1, and the ten rows.
2. **T3 reads its stand-in background's $H$ point by point.** STRUCTURALLY REQUIRED. The stand-in, `FakeModel`, has $H = (1+z)^p$ written with `**`, one of the two constructs that differ on arrays. The test first failed at one point in 709 for this reason. I traced it: with $H$ and the table integrand built from it read point by point, 0 of 700,000 values differ. T1 tests the real cosmologies' $H$. No existing file was changed for this.
3. **T5 found a fault in my first version.** IMPLEMENTATION CHOICE, corrected before the commit. `PrimitivePhase.raw_theta` consulted the table before checking its own range, so an array raised the table's message and a number raised the phase's. The check now comes first. Values were never affected.

## Verification performed

**Each test was seen to fail with its mutation**, made in a scratch copy of the tree and thrown away.

| Test | Mutation | Failed |
|---|---|---|
| T1 | `side="left"` for the temperature's segments | 2 tests |
| T1 | `side="left"` for the equation of state's knots | 1 |
| T2 | `np.sum` for `fsum` in the table | 3 |
| T3 | the built-in `sum()` in the phase sums | 3 |
| T4 | `omega` made to accept numbers only | 3 |
| T5 | one end's check removed, in `ZSplineWrapper`, `PrimitivePhase`, `CumulativeTable`, `TemperatureRepresentation` and `QCD_Consistent_EOS` | 1 each |
| T6 | the point-by-point loop removed from `_sample_basis` | 3, in `test_levin_stationary` |
| T7 | the read-only flag removed | 1 |

- **T4 accounts for the single points that remain.** The solver asks each callable for two when it checks whether arrays are accepted. It asks `theta_mod_2pi` for two more in each region it solves, at the region's ends (`build_Levin_data`). It asks `theta_deriv` for a few while looking for roots. For the eight large groups of the first two rows, the region ends are 1,230 to 2,660 points a group and 0.14 to 0.31 s. Left as it is.
- **Eight roots**, 1,823 tests, all pass: AdaptiveLevin 171, Collocation 26, ComputeTargets 880, CosmologyModels 74, LiouvilleGreen 156, ObjectFactories 304, RunDrivers 137, tools 75. ComputeTargets was run module by module, and `test_quadsource_integral` class by class.
- $H$, $w$, $c_s^2$: 0 of 20,000 differ on each cosmology ([`cosmologies.txt`](../measurements/cosmologies.txt)).
- `black --check` is clean.
- **Not done here:** no store was built. That is prompt 02.

## Observations not acted on

- `test_levin_knots.test_b3`'s phase is now `1.0e3 * ((x - 0.5) * (x - 0.5))`, as prompt 01 §0 item 4 allows. Any other test phase written with `**` keeps passing, but its result may depend on the grouping of points.
- The solver itself is now 0.2 to 0.4 s of a group's 2.6 to 5.4 s ([`where_the_time_goes.txt`](../measurements/where_the_time_goes.txt)). What remains is the phases and amplitudes, and it is mostly the cost of calling numpy on short arrays.

## State handed to the next prompt

- Prompt 02 needs the Mac Studio. `qcd-consistent-eos` prompt 05's low-$k$ builds are running there now, from their own worktree at `5bc255c84`, which does not have this change. 02 waits for them.
- 02's prediction stands: every stored value is bit-identical.
