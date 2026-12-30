# Prompt 01 — functions that take arrays

**Campaign:** [`README.md`](README.md) · **Board items:** **A1**, **A2**, **A3** · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-30, at `a03a4b189`.
**Where it runs:** the laptop, in a worktree (symlink the venv). No Ray, no lock. It reads a copy of one store.
**Changes production:** yes, in how values are computed. **No value may change, not in its last bit.** **Commits:** one.
**Narrows:** `levin-phase-floor`'s `[06h-builtin-sum-is-compensated-on-scalars]`. **Recommended model:** Opus.

## 0. What writing this prompt found

README §3 has the measurements. For the work itself:

1. **[`prototype.patch`](plan-checks/prototype.patch) does all of §1** and gives the ten rows of README §1. Start from it, but do not ship it as it is: it has no docstrings, no tests, and some lines that are hard to read. Its design is what this prompt asks for.
2. **`tools/filon_reference.py` looks inside the phase groups.** `production_edges` reads the closure of `terms_at` through `terms_at.__wrapped__`, which `lru_cache` used to supply. `terms_at` must still have it, or `test_quadsource_knots` fails in 7 places.
3. **A basis with several phases has only the point-by-point method.** The two-phase bases in `test_levin_stationary` are examples. The solver must go back to the loop for them.
4. **One existing test must change.** `test_levin_knots.test_b3` compares the solver bit for bit with a frozen copy of it, on a phase written `1.0e3 * (x - 0.5) ** 2`. The new solver evaluates that phase on arrays and the frozen one does not, and `**` does not give the same bits (README §3 item 2): the value agrees, `abserr` differs in its ninth digit. Written `(x - 0.5) * (x - 0.5)` the test passes.
   With the prototype's basis put back to the loop it passes unchanged, so the phase's form is the only cause.
5. **`python -m unittest AdaptiveLevin.tests.test_levin_chase_stop` fails on today's tree too** (`[02-two-levin-test-modules-import-each-other]`). Run that root by its own command.

## 1. What to change

**Everywhere:** a branch at the top on `isinstance(x, np.ndarray)`; the code for a single number untouched. An array outside a function's range raises the same error, with the same text, as the offending number does. The simplest way is to hand that number to the scalar path.

### 1.1 The cosmologies

- `QCD_Consistent_EOS.G`, `w`, `cs2`: the coefficients are also held as arrays; a knot is found with `searchsorted(side="right")`, as the scalar path's `bisect_right` does; the same Horner helpers do both.
- `TemperatureRepresentation.__call__`: the range checks at the two ends, the clamps, and the segment of each point.
- `LambdaCDM_GenericEOS`: `rho`, `Hubble`, `wBackground`, `wPerturbations`. An equation of state says whether it takes arrays; one that does not, `QCD_EOS`, is called point by point. `GenericEOSBase` holds the default, *no*.
- `LambdaCDM`: only the square root in `Hubble` needs a change.

### 1.2 Tables, splines and phases

- `CumulativeTable`: `end_partial` and `delta` for an array of redshifts and one anchor. All the Gauss abscissae go to the integrand in one call. **Each point's sum stays `fsum`.** A panel that holds a break point goes to the scalar `_integral`.
- `ZSplineWrapper`, `_ExpSplineWrapper`, and `TablePrimitive`, which passes the two table methods on.
- `PrimitivePhase`: `raw_theta`, `theta_mod_2pi` (both the exact-remainder form and the other), `theta_deriv`, `phi_deriv`. `SegmentedPrimitivePhase` is left alone: a Levin sub-interval is handed one segment.
- `TkSourceFunctions` and `TkSourceSegment`: `T`, `dT_dz`, `omega`, the amplitude and its slope, the sound-horizon rate, and the check of the WKB range.

### 1.3 The phase groups

- `terms_at` has a second cache, keyed on the grid's bytes, so that a group's sine and cosine amplitudes share one evaluation, as they do now for a number. **The arrays in it are read-only,** because the solver is handed the cached object itself. Keep `__wrapped__` (§0 item 2).
- **The three sums over a group's phases do on arrays what `sum()` does on floats:** Neumaier's compensated sum, written out. Say why in a comment there. A plain sum on both sides would be simpler, but would change stored values.

### 1.4 The solver

- In `_adaptive_levin_subregion_cc`, five places build the basis point by point. They call one helper instead, which uses a basis's grid method if it has one and otherwise loops as now. `_Basis_SinCos` gets the method, through `_sample_vectorized` and the run's own cache.
- **Correct `_sample_vectorized`'s docstring,** which says production's callables do not take arrays, and add the rule a caller needs: no `sum()` and no `**` in a callable that takes arrays, and the two-point check does not find them.

## 2. Tests

Each needs no Ray and no store. For each, make the mutation, see the test fail, undo it, and record both in the log.

| # | What must hold | Mutation that must fail it |
|---|---|---|
| T1 | $H$, $w$, $c_s^2$ on the three cosmologies: an array gives each number's bits, on a spread of redshifts, at every break point and one step to each side, in the clamped strips at both ends | `side="left"` in the segment or knot search |
| T2 | The table's two array methods give `end_partial`'s and `delta`'s bits: at nodes, between them, in a panel with a break point, at both ends | `np.sum` for `fsum` |
| T3 | Every callable of every phase group of `test_quadsource_knots`' realistic case gives the same bits on arrays, at its ends and knots too | the built-in `sum()` in one phase sum |
| T4 | **Arrays are used.** Each of those callables passes `_detect_vectorized`, and in a run of the solver on one group no callable is asked for more single points than the check, the ends and the root finding explain | one callable made to accept numbers only |
| T5 | Out of range, an array and its offending number raise the same error, for each class of §1 that checks a range | the check at one end removed |
| T6 | A basis without the grid method gives the same result as before | *covered by `test_levin_stationary`; confirm that it fails if the helper has no loop* |
| T7 | The arrays that `terms_at` returns cannot be written to | the read-only flag removed |

`theta_mod_2pi` is still asked for single points, once for each region that the solver examines: 1,230 to 2,660 a group, 0.15 to 0.3 s ([`where_the_time_goes.txt`](plan-checks/where_the_time_goes.txt)). T4 must allow for that. Leave it as it is, and say in the log where it comes from.

## 3. Questions the log answers first, with numbers

| # | Question |
|---|---|
| Q1 | Are the ten rows of README §1 bit-identical to the store, all columns but the volatile ones? |
| Q2 | How long does each take, beside the stored time, and today's code on the same machine for the first two? |
| Q3 | Does every callable of the first two rows pass the solver's check, and give the same bits at the points of [`leaf_bits.py`](plan-checks/leaf_bits.py)? |
| Q4 | Do all eight roots pass, and has any become slower? |

**The rows.** Copy the five files of `consistent-eos-04-consistent` from the Mac Studio to a scratch folder, check them against [`KEPT_ON_MAC_STUDIO.txt`](../qcd-consistent-eos/certification/KEPT_ON_MAC_STUDIO.txt), and run
`profile_levin.py STORE time K Q R Z` ([`docs/one-loop-planning/levin-profile/`](../../docs/one-loop-planning/levin-profile/)), three at a time with `OMP_NUM_THREADS=1`. It takes about a minute. The scripts in `plan-checks/` run on the finished code as they ran on the prototype. Commit the new outputs as `measurements/`, beside `plan-checks/`, not over it.

## 4. Acceptance

1. Q1: 0 differences in ten rows. Q3: 0 differences.
2. T1 to T7 pass, and each mutation fails its test.
3. The eight roots pass. Run ComputeTargets by module, a few at a time.
4. No row takes more than half its stored time. The prototype's worst ratio is 0.29.
5. `black --check` is clean on what changed.

## 5. Stop and ask if

- Any bit differs and the cause is not one of README §3's two constructs.
- A stored value would have to change to make the code simpler.
- Any change to the solver's error estimates, stopping rules or choice of regions seems needed.
- Another existing test needs a change besides §0 item 4's.

## 6. The log and the commit

Log to `logs/01-functions-that-take-arrays.md`, in README §5's format. The same commit updates the board; adds to `[06h-builtin-sum-is-compensated-on-scalars]`, on `levin-phase-floor`'s board, that the phase groups also sum with `sum()` and what was done; and brings that issue's row in `docs/OPEN_ISSUES.md` into step.
Subject: *"Let the phases and amplitudes accept arrays"*.
