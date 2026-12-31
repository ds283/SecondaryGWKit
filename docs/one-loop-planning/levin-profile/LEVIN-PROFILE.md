# Where a source integral spends its time

**Date:** 2026-12-30 · **Branch:** `one-loop-reference` · **Author:** Claude Opus 5.6 · **Status:** measurement. No production file changed.

Two stored `QCD_Consistent` integrals were run again in-process on the laptop, without Ray, from a copy of the store `consistent-eos-04-consistent` whose
SHA-256 matches the record. Both come out **bit-identical** to the stored rows, so this is production's own work: $k=q=r=2\times10^6$/Mpc at
$z = 9.1\times10^6$, and $k=q=r=3\times10^8$/Mpc at $z = 1.4\times10^8$.

## The answers

**1. Is the Levin solver slow?** **No. What it integrates is slow to evaluate.** Of about 85 s a row, the solver's own work is about 3 s. The rest is the phases and amplitudes,
computed one point at a time in Python.

**2. Can that be removed without touching the solver or its error estimate?** **Yes, in these two rows.** With the phases and amplitudes read from tables, the
unchanged solver takes **3.5 s and 3.1 s** where it took 81 s and 82 s. Its values agree with production's to $1.5\times10^{-11}$ or better, and its declared errors are the same to 8 %.
Building the tables with today's Python took another 13 and 17 s. That was done afresh for each phase group, though the groups share most of it.

**3. Is the late-time form of `source_lateness.py` as accurate as Levin?** **No.** On the same integrals its treatment of the slowest, resonant group agrees with Levin to
$1\times10^{-9}$ to $2\times10^{-8}$ of the total at its finest step, but its shortcut for the other three groups is wrong by $1.5\times10^{-4}$ to $4\times10^{-3}$ of the total. It has no error estimate.

## 1. The profile

[`profile_levin.py`](profile_levin.py); [`calls.txt`](calls.txt), [`profile.txt`](profile.txt) (first row; the profiler itself makes it 2.3 times slower).

| quantity, first row | |
|---|---|
| Levin calls | one with $G$ alone oscillating, then four phase groups |
| subregion solves in them | 1,700 |
| evaluations of one constituent's phase | 1.44 million |
| evaluations of the amplitudes | 0.5 million |
| calls to a scipy spline, one point each, for the equation of state | 20.6 million |

- **Why one phase costs so much.** Between two table nodes, the phase's leading term is a Gauss–Legendre integral of $c_s/H$ or $1/H$, computed at every call. Each of its points
  asks the cosmology for $\rho$, $w$ and $c_s^2$ in Python, and each of those is a scalar spline call. This is the `exact_remainder` route of `PrimitivePhase` over `CumulativeTable`.
- **The solver already takes arrays** (`_sample_vectorized`), but production's callables accept only single points. Its Clenshaw–Curtis branch asks for the phase point by point in any case (`eval_basis_and_arguments`).
- **With $q = r$ two of the four groups are the same integral,** and are computed twice.
- **The error estimate costs solves, not much time.** Checking each region against its halves and quarters makes about eight solves for each region kept.

## 2. The solver on tables

[`tabulated.py`](tabulated.py), [`tabulated.txt`](tabulated.txt). Each callable is sampled at 12 Chebyshev points between each pair of the solver's own knots, some 8,700 to 14,100 points a call. In each
interval the phase is kept as its remainder and a whole number of cycles, so that no large phase is formed.

| row | production's groups | solver on tables | building the tables | values differ by | table error: phase, amplitude |
|---|---|---|---|---|---|
| $2\times10^6$ | 81 s | 3.5 s | 12.9 s | $\le 1.5\times10^{-11}$ | $4\times10^{-10}$ rad, $10^{-13}$ |
| $3\times10^8$ | 82 s | 3.1 s | 17.1 s | $\le 2.8\times10^{-12}$ | $2\times10^{-9}$ rad, $9\times10^{-14}$ |

**What this does not show.** Two rows, both with $q=r=k$, at $x = k/(aH) \approx 10^5$ and $10^6$. The phase error grows with the phase, so later times and the history of the phase floor (`levin-phase-floor`) need their own test. A production
version has to declare the tables' error to the solver (`theta_abserr`), which this experiment did not. The alternative, making production's own callables accept arrays, adds no interpolation error; it was not tried here. **Since done**, in [`prompts/phase-arrays/`](../../../prompts/phase-arrays/README.md): values bit-identical, and a late integral takes 7 to 13 s.

## 3. The scan's late-time form

[`scan_form.py`](scan_form.py), [`scan_form.txt`](scan_form.txt). Both methods over the same range, where the other groups turn faster than a given rate; differences over Levin's total.

| row | rate per e-fold | slowest group, step 3e-4 / 1e-4 / 3e-5 | three other groups |
|---|---|---|---|
| $2\times10^6$ | 100 | −2.0e-7 / −1.3e-8 / −1.2e-9 | −3.4e-3 |
| | 300 | −1.1e-6 / +6.8e-9 / +1.2e-9 | −3.7e-3 |
| | 1000 | −9.0e-7 / −4.4e-8 / −3.7e-9 | +1.5e-4 |
| $3\times10^8$ | 100 | +6.2e-6 / −4.7e-7 / +2.1e-8 | −2.3e-3 |
| | 300 | −2.5e-5 / +3.1e-6 / +3.6e-9 | −9.9e-4 |
| | 1000 | −5.4e-5 / +8.9e-6 / −7.6e-9 | −1.9e-4 |

- **The weak part is the leading end-point term,** used for the three groups that turn quickly. Later terms of the same series would improve it.
- **The two methods confirm each other** on the slowest group: they share the tables but not the integration rule.
- **The scan's kernels were checked otherwise too:** against exact radiation, $2\times10^{-5}$ or better in nine shapes at its tightest settings
  ([`kernels.txt`](../lateness/kernels.txt)). That is a comparison, not an estimate that goes with each value.

## 4. What it means for the kernel stage

At 3.3 s an integral and two integrals a kernel, the first case of [`SOURCE-LATENESS.md`](../SOURCE-LATENESS.md) §5a, 8,330 kernels, needs about 15 core-hours for one $k$, not 350. The harder one, with
68,000, needs about 125, not 2,900. These leave out the tables, which can be shared: $G$'s serve every kernel of one $k$, and $T$'s every kernel that uses the same $p$. They also take these two rows as typical.

## Run it again

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/levin-profile/profile_levin.py STORE.sqlite time 2e6 2e6 2e6 9.2e6
```
