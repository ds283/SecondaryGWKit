# Arrays for the Levin solver's phases and amplitudes

**Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md) · **Measurements:** [`plan-checks/`](plan-checks/)
**Planned:** 2026-12-30, at `a03a4b189`, on the user's word, after [`LEVIN-PROFILE.md`](../../docs/one-loop-planning/levin-profile/LEVIN-PROFILE.md).

## 1. Why this exists

A source integral on `QCD_Consistent` takes up to 98 s, nearly all of it in the Levin integration. The solver is not what is slow. It asks for the phase and
the amplitude at a grid of 12 to 176 points, and production's functions answer one point at a time, in Python.

**If the same functions accept the whole grid, a source integral takes about a quarter of the time, and no stored value changes, not even in its last bit.** Ten stored rows, recomputed on a prototype:

| $k$, $q$, $r$ [1/Mpc] | $z_{\rm response}$ | stored [s] | with arrays [s] | values that differ |
|---|---|---|---|---|
| 2e6, 2e6, 2e6 | 9.09e6 | 90.8 | **20.8** | 0 |
| 3e8, 3e8, 3e8 | 1.44e8 | 97.5 | **23.4** | 0 |
| 2e6, 2.449e7, 2.449e7 | 9.2e6 | 88.3 | 19.4 | 0 |
| 2.449e7, 2e6, 2.449e7 | 1.2e7 | 55.7 | 14.2 | 0 |
| 3e8, 2.449e7, 3e8 | 1.44e8 | 54.1 | 13.2 | 0 |
| 2e6, 3e8, 3e8 | 1e7 | 78.2 | 18.1 | 0 |
| 2.449e7, 3e8, 3e8 | 1e9 | 77.1 | 16.8 | 0 |
| 3e8, 2e6, 3e8 | 1e9 | 31.1 | 8.3 | 0 |
| 2e6, 2e6, 2e6 | 1e10 | 18.5 | 5.4 | 0 |
| 2.449e7, 2.449e7, 2.449e7 | 1e11 | 19.4 | 5.3 | 0 |
| **all ten** | | **610.7** | **144.9** | **0** |

The stored times are the Mac Studio's, with six workers; the others are the laptop's, with three rows at once ([`rows.txt`](plan-checks/rows.txt)). On the laptop today's code takes 86.6 s and 90.3 s for the first two rows, so the machines are comparable.

**This is not the 20 to 25 times that `LEVIN-PROFILE.md` found.** That was with interpolation tables, which cost the solver almost nothing per point. Arrays make each point 4 to 13 times cheaper; the Levin part is still about 17 s for the first two rows, of which the solver's own work is 1.4 s. Section 6 says what arrays make possible next.

## 2. Scope

**In scope**
- The functions on the path from the solver to the cosmology: the phase groups, the phases, the cumulative tables, the spline wrappers, $T$'s and $G$'s source functions, and $H$, $w$ and $c_s^2$ on the three cosmologies.
- One change in `AdaptiveLevin`: the Clenshaw–Curtis branch asks for the basis on its whole grid. Its error estimates, its stopping rules and its choice of regions do not change.
- A comparison of three whole stores, before and after (`CLAUDE.md` rule 7).

**Out of scope**
- **Interpolation tables.** They change values, by about 1e-11 here, and must declare that to the solver (§6).
- **`QCD_EOS`,** the fits behind `QCD_Cosmology`. They stay point by point. They use `pow`, which does not give the same bits on arrays (§3), and that cosmology is kept only for comparison.
- The analytic check (3 to 4 s a row), the root finding for stationary points, and evaluating the four phase groups together (§6).

## 3. What the planning checks showed

Each is a script and its output in [`plan-checks/`](plan-checks/). All but the first need the prototype, [`prototype.patch`](plan-checks/prototype.patch), applied at `a03a4b189`.

1. **numpy gives the same bits as `math`** for `exp`, `log`, `log1p`, `expm1`, `sqrt`, `sin`, `cos` and `fmod`: 0 of 200,000 numbers differ, for each. True on the laptop and the Mac Studio, with numpy 2.2.4 on arm64. **It is a fact about this platform, not a guarantee.** ([`library_functions.txt`](plan-checks/library_functions.txt))
2. **Two ordinary Python constructs do not.** Both were found because a comparison failed:
   - **`sum()`.** On floats Python has compensated for rounding since 3.12; on arrays it adds plainly. 43,813 of 200,000 three-term sums differ. The phase groups add their phases this way, and without a remedy the first two rows differed from the store in 9 and 8 places. `levin-phase-floor`'s `[06h-builtin-sum-is-compensated-on-scalars]` had seen this for the Bessel phases.
   - **`x**2`.** On a float it calls `pow`; on an array it multiplies. 281 of 200,000 differ. No function on this path uses it, except in `QCD_EOS`.
3. **The solver's own check does not catch either reliably.** `_detect_vectorized` compares two points. A function that differs in one point of 700 passes it.
4. **If a function cannot take an array, the solver says nothing and goes back to the slow loop.** Values stay right and the gain is lost without a sign. So the tests must assert that arrays are used.
5. **Every function the solver is given agrees at every point tested:** ten phase groups from the first two rows, 1,702 points each, with the ends and the knots ([`leaf_bits.txt`](plan-checks/leaf_bits.txt)). So do $H$, $w$ and $c_s^2$ on all three cosmologies, at 20,000 redshifts and both sides of every break point ([`cosmologies.txt`](plan-checks/cosmologies.txt)).
6. **The gain differs by cosmology.** $H$ becomes 12 times cheaper on `QCD_Consistent`, 9 times on `LambdaCDM`, but only 2 times on `QCD_Cosmology`. No row of the last two was recomputed: 02 measures them.
7. **All eight test roots pass on the prototype,** with one test's phase rewritten (prompt 01 §0 item 4). Two other failures on the way were cured in the prototype: a tool that reads the phase groups' internals, and bases with several phases (items 2 and 3 there).
   After the prototype's last changes, `AdaptiveLevin`, `tools` and 44 of the 57 ComputeTargets modules were run again. The rest ran only before them.

## 4. The prompts

| # | Prompt | Where | What it does | Written? |
|---|---|---|---|---|
| 01 | [Functions that take arrays](01-functions-that-take-arrays.md) | laptop, worktree, no Ray | the change, its tests, and the ten rows of §1 again | ✍️ yes |
| 02 | [Certify with three stores](02-certify-with-three-stores.md) | Mac Studio, under the lock | rule 7: three whole stores, every value the same; the time saved on each cosmology | ✍️ yes |

02 is written now because its prediction does not depend on how 01 is done: **every value is bit-identical.** Its *before* stores exist, and production code has not changed since they were built, at `6fec29e73`.

## 5. Rules and acceptance

[`CLAUDE.md`](../../CLAUDE.md)'s campaign conventions apply: one commit per prompt; a log in `logs/` that classifies every deviation; the board, and [`docs/OPEN_ISSUES.md`](../../docs/OPEN_ISSUES.md) when an issue moves, in the same commit; nothing fixed that the prompt did not ask for. Also:

- **One function, not two.** A function that accepts a number accepts an array under the same name. The branch for arrays is taken at the top, and **the code for a single number is not edited.** Callables are handed from one object to another here, so a second name would have to be threaded through every one of them.
- **`AdaptiveLevin` learns nothing about this project.**
- **A bit that differs is a stop, not a tolerance.** Nothing here is accepted as "close".

**Log format:** front matter (Prompt, Commit, Model, Date, Result), then `## Answers`, `## What shipped`, `## Deviations from the prompt`, `## Verification performed`, `## Observations not acted on`, `## State handed to the next prompt`.

**The campaign is complete when** 01's ten rows and 02's three stores are bit-identical to what is stored, all eight test roots pass, and the time saved on each cosmology is recorded, whatever it is.

## 6. After this campaign

In order of what they would gain. None is planned here.

1. **Tables built from the arrays.** Building them is now cheap: 0.4 to 0.5 s for a row's four large groups, after which the solver needs 2.5 s, against 17 s with arrays alone ([`tables.txt`](plan-checks/tables.txt)). Values move by up to 1.5e-11. A production version must declare the tables' error to the solver, and needs a certificate that measures differences in place of one that finds none. The natural place is the kernel stage of `OneLoopIntegral`, where a kernel is new and has no stored value to match.
2. **Evaluating the four groups together.** They ask for the same $G$, $q$ and $r$ phases at mostly different points. When $q = r$, two of the four are the same integral, computed twice.
3. **The analytic check,** 3 to 4 s a row. It is now about a fifth of the cost of a row.

**The estimate for the kernel stage changes.** `LEVIN-PROFILE.md` assumed about 3 s a kernel, which needs item 1. With arrays alone it is about 17 s.

## 7. Decisions

| # | Question | State |
|---|---|---|
| D1 | Arrays or tables first | **Decided 2026-12-30:** arrays, on the user's word. They change no value, and tables are built from them. |
| D2 | `QCD_EOS` point by point | **Proposed:** yes (§2). |
| D3 | 02 before or after `qcd-consistent-eos` 05's low-$k$ builds | **Open; the user's.** 01 would make those builds shorter. But 02's stores and 05's need the same machine, and 05 must then run on code that 02 has certified. |
