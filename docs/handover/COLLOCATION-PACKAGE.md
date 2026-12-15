# The Collocation package: K_c and K as a library (`handover` prompt 20)

**Prompt:** [`prompts/handover/20-the-collocation-package.md`](../../prompts/handover/20-the-collocation-package.md).
**Log:** [`prompts/handover/logs/20-the-collocation-package.md`](../../prompts/handover/logs/20-the-collocation-package.md).
**Records:**
- [`collocation-package/scripts/`](collocation-package/scripts/);
- [`collocation-package/out/`](collocation-package/out/);
- [`collocation-package/issues.md`](collocation-package/issues.md).

**Where and when.** Taken at the dispatch SHA `d867763e`, on 2026-12-15, in the worktree. The tree was dirty with
this prompt's own files, and every output says so.

**What this is.** A new in-repository package, [`Collocation/`](../../Collocation/), that holds:
- the Chebyshev primitives, moved out of `AdaptiveLevin`;
- the two solvers of Kummer's equation that prompts 16–19 ran as measurement scripts.

Nothing in production calls the solvers yet; prompt 21 writes the adapter.

"The reference setting" is degree 24, with the $K_c$ and $K$ tolerances both $10^{-11}$.

---

## 1. The answers

**Q1. Is `AdaptiveLevin` bit-identical after the move? Yes: 23 of 23 calls are identical in every `float.hex`.**
- **The record.** [`out/levin_before.json`](collocation-package/out/levin_before.json) and
  [`out/levin_after.json`](collocation-package/out/levin_after.json) are byte-identical. Both have SHA-256
  `5040bdb84a671395592c29bf7f3e65e41ed7c3fece35cba096b72b85125b6f8f`, and each was taken in a fresh process.
- **Every path of §2.1 is reached**, counted in calls:
  - plain: 4;
  - declared knots: 2;
  - a stationary point: 9;
  - Clenshaw–Curtis: 18;
  - double-double (`_chebyshev_base_corrections`): 18.
- **`AdaptiveLevin/tests`:** 163 tests before, 170 after, all passing. The seven added are the import-boundary test's
  4 and `_format_time`'s 3.

**Q2. Does `Collocation` import only the standard library, numpy and scipy? Yes. Does `AdaptiveLevin` import no
project module? Yes: its one project import is `Collocation`, which §2.5 allows.**

From the two boundary tests, `Collocation/tests/test_import_boundary.py` and
`AdaptiveLevin/tests/test_levin_import_boundary.py`. Both pass, and both were seen to fail on a forbidden import
(log). What each module imports:

| module | standard library | third party | in-package |
|---|---|---|---|
| `Collocation/__init__.py` | `importlib` | — | lazy re-exports by name |
| `Collocation/chebyshev.py` | `functools`, `math`, `typing` | `numpy`, `numpy.polynomial`, `scipy.linalg` | — |
| `Collocation/problem.py` | `typing` | — | — |
| `Collocation/kummer_collocation.py` | `dataclasses`, `math`, `typing` | `numpy` | `.chebyshev`, `.problem` |
| `Collocation/kummer_ivp.py` | `dataclasses`, `math`, `typing` | `numpy`, `scipy.integrate` | `.problem` |
| `AdaptiveLevin/__init__.py` | — | — | `.levin_quadrature` |
| `AdaptiveLevin/levin_quadrature.py` | `datetime`, `functools`, `heapq`, `json`, `logging`, `math`, `pathlib`, `time`, `typing`, `uuid` | `numpy`, `numpy.linalg`; lazily `scipy.optimize` in `_locate_stationary_points`, `mpmath` in `_chebyshev_base_corrections`, `seaborn` and `matplotlib` in `_write_progress_data` | `Collocation.chebyshev` |

`AdaptiveLevin` no longer imports `utilities`.

**Q3. How far does the package's K_c differ from prompt 19's on the stand-ins? At most |Δy| = 1.9e-15 and
|ΔR| = 9.9e-16 rad. Is all of the difference the derivative matrix and the end nodes? Yes.**
- **The runs** ([`out/harness_equivalence.txt`](collocation-package/out/harness_equivalence.txt) §2): 32 of them,
  covering $T$ and $G$, $w$ ∈ {1/3, 2/9, 1/5, 1/9}, degrees 24 and 32, tolerance $10^{-11}$, and the domain with and
  without a null point.
- **The substituted run.** With the harness's `cheb_D`, affine nodes, $D^2$ and weights substituted, the package
  reproduces the harness bit for bit in 32 of 32 runs. That covers every state, every interval field, every
  attempt record and the stricter test.

**Q4. Does the package's K reproduce prompt 19's `run_K` with the continuous restart? Yes, bit for bit: 1,328 of
1,328 states, in 32 of 32 runs.**
- **The runs** (out §3): $T$ and $G$, $w$ ∈ {1/3, 2/9, 1/5, 1/9}, tolerances $10^{-10}$ and $10^{-11}$, with and
  without C3's null point.
- **The counters agree in every run too:** steps, function evaluations, Jacobians and LU decompositions.

**Q5. How accurate are the package's K_c and K against the exact solution, at the reference setting? K_c: y within
4.7e-15 and R within 2.5e-15 rad of the 40-digit reference. K: y within 1.31e-13 and R within 9.2e-14 rad.**

The figures come from out §4 (the worst over $T$ and $G$ at $w$ = 1/3 and 2/9). The tests read their errors against
`scipy.special`, whose own error is measured against prompt 16's 40-digit `Reference.at_x` at the same points:

| solver | quantity | worst error vs `scipy.special` | worst vs 40-digit | `scipy.special`'s own error (worst) | test threshold | threshold ÷ scipy's own error (smallest) |
|---|---|---|---|---|---|---|
| $K_c$ (x = 1000 .. $e^3$, 401 points) | $y$ | 9.44e-14 | 4.69e-15 | 9.14e-14 | 1e-12 | 11 |
| $K_c$ | $R$ (rad) | 1.48e-13 | 2.47e-15 | 1.48e-13 | 2e-12 | 14 |
| $K$ (x = $e^5$ .. $e^2$, 41 states) | $y$ | 1.36e-13 | 1.31e-13 | 8.12e-14 | 2e-12 | 25 |
| $K$ | $R$ (rad) | 1.12e-13 | 9.22e-14 | 3.68e-14 | 2e-12 | 54 |

For $K_c$ the tests' figure is mostly `scipy.special`'s own error ([`issues.md`](collocation-package/issues.md)
item 4).

**Q6. Does a null break point cost anything? No.**
- **$K_c$, with and without the point:** the two solutions differ by at most 9.9e-15 in α (relative), 9.9e-15 in
  $y$ and 3.5e-15 rad in $R$.
- **$K$:** α's jump across the restart is at most 2.2e-16. The states above the point differ by at most 1.95e-12 in
  $y$ and 1.05e-12 rad in $R$, which is the standoff's own size (issues item 2).

The figures come from out §5 and the tests (C3's analogue). For $K_c$, the jump across the gap is −1.66e-12 at $T$,
$w = 2/9$. That is inside C3's 1.6–1.8e-12, and it equals the exact solution's own change over the $2\sigma$ gap to
1.44e-15 (issues item 1).

**Q7. Does each of the three failures refuse, by name? Yes, yes, yes.**

Each raises `KummerSolveError` with the reason in its message, and `refuse=False` returns the diagnostics instead
(out §6; `Collocation/tests`):
- **An interval kept at maximum depth:** "interval not accepted at maximum depth", with 64 of 64 intervals at depth 6.
- **The stricter test not holding:** "stricter test does not hold", with the largest accepted condition number
  2.52e4 > 1e4.
- **$K$'s step cap:** "step cap reached", lowered to 25 by the `step_cap` keyword.

---

## 2. The package

**What it holds.** [`Collocation/`](../../Collocation/), which imports only the standard library, numpy and scipy:
- **`chebyshev.py`**:
  - `lobatto_base(N)`, `lobatto_matrices(x_span, N)`, `cc_weights_base(N)` and `cc_weights(x_span, N)`, the four
    moved functions under public names;
  - `chebyshev_coefficients(values)`, which is prompt 16's `cheb_coeffs`;
  - `chebyshev_interpolant(values, t_a, t_b)`, a `numpy.polynomial.chebyshev.Chebyshev` on `[t_a, t_b]`.
- **`problem.py`**:
  - `KummerProblem`, the interface;
  - `KummerSolveError`;
  - `segments_between(t_lo, t_hi, points, standoff)`;
  - `CountingProblem`, which counts calls per method.
- **`kummer_collocation.py`**: $K_c$, with `solve_collocation`, `solve_segments`, `strict_test`, `AttemptRecord` and
  `CollocationSolution`.
- **`kummer_ivp.py`**: $K$, with `integrate_kummer`, `restart_across` and `KummerIVPResult`.
- **`__init__.py`**: the package docstring and lazy re-exports (PEP 562). They are lazy so that importing
  `AdaptiveLevin` does not load `scipy.integrate`.

**The interface.** A problem is any object with five methods of a float $t$ = ln(1+z), each returning a float:

| method | what it is |
|---|---|
| `alpha_lead(t)` | the leading frequency |
| `dln_alpha_lead(t)` | (ln α_lead)′ |
| `q_rest(t)` | $Q_t - \alpha_{\rm lead}^2$ |
| `y_guess(t)` | $K_c$'s Newton start, in $y = \ln(\alpha/\alpha_{\rm lead})$ |
| `friction(t)` | $a_t$, used only by $K$'s restart |

The package names no break point and no standoff. Both arrive as arguments, `points` (a list of floats in $t$) and
`standoff`.

**The two solvers.**

$K_c$ is `solve_collocation(problem, t_lo, t_hi, *, points, standoff, intervals, degree, tol, ...)`. It is prompt
17's `kc_solver` line for line, except for the Chebyshev operators, plus `hybrid.strict_test`:
- `intervals(t_a, t_b)` is the caller's rule for $n_0$;
- `solve_segments(problem, segments, ...)` takes the segments as given;
- `on_attempt` receives one `AttemptRecord` per attempt;
- the solution evaluates $y$, $p$ and $R$ with `side="lo"`/`"hi"` at a join or gap;
- `STRICT_COND = 1e4` and `STRICT_SPAN = 30` are module constants, each with its basis.

$K$ is `integrate_kummer(problem, t0, state0, t_top, *, points, standoff, tol, stops=())`. It is `s03_K`'s
right-hand side and Jacobian, and `hybrid.run_K` with `restart="continuous"`:
- Radau with `rtol = atol = tol` and the analytic Jacobian;
- a fresh stepper per stop, with states keyed by the exact $t$ requested;
- `STEP_CAP = 200_000`, which the `step_cap` keyword overrides.

Both solvers run under a local `np.errstate`, and never touch numpy's global error state (tested). Both refuse by
default with `KummerSolveError(reason, where)`, and `refuse=False` returns the result with its diagnostics. Its
`.reason` is one of four:
- `MAX_DEPTH`;
- `STRICT_TEST`;
- `RADAU_FAILED`;
- `STEP_CAP`.

**The conventions, from `chebyshev.py`'s docstring.**
- `lobatto_base(N)` takes a node count $N$; the harness's `cheb_D(n)` took a degree $n = N - 1$.
- The nodes descend: node 0 is $+1$.
- `lobatto_matrices` sets its two end nodes to the span's ends exactly, which the harness's affine map did not.
- The cached arrays are read-only, and shared between `AdaptiveLevin` and the package.

**D8's comments.** The two §2.6 comments are written:
- at `solve_segments`, naming `[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]`;
- at `restart_across`, naming `[18-k-restarted-with-the-same-state-at-a-break-point-is-not-the-continued-solution]`.

The log traces every figure in them to its source.

---

## 3. The move

**What moved.** Four functions moved from `AdaptiveLevin/levin_quadrature.py:2278-2434` into `Collocation/chebyshev.py`:
`_chebyshev_base`, `chebyshev_matrices`, `_cc_weights_base` and `_cc_weights`.
- **Kept unchanged:** their code, their `lru_cache(maxsize=32)` decorators and their read-only flags.
- **What differs** (the log has the diff):
  - the four `def` names;
  - two internal calls, renamed with them;
  - docstring phrases that named `AdaptiveLevin`'s internals.

**How `AdaptiveLevin` binds them.** One `from Collocation.chebyshev import ...`, then four assignments under the old
names, with a comment saying where the functions went and why the names are kept. `AdaptiveLevin`'s code and tests
run unchanged; no existing test file was edited. Two imports had no user left after the move, and went with it:
`scipy.linalg.toeplitz` and `math.floor`.

**What stayed, and why.**
- **`_chebyshev_base_corrections`**, the 160-bit node corrections behind the double-double path. It is Levin's own,
  and its lazy `mpmath` import stays where the user's open question P1 left it.
- **`utilities.format_time`.** `AdaptiveLevin`'s one project import, `from utilities import format_time`, is replaced
  by a private copy, `_format_time`, with its three constants. `AdaptiveLevin/tests/test_levin_format_time.py`
  checks it against `utilities.format_time` over 26 intervals that cross every branch and both sides of each
  threshold. `utilities.format_time` stays, because other modules use it.

**The identity record.** [`scripts/levin_identity.py`](collocation-package/scripts/levin_identity.py) runs 23
`adaptive_levin_sincos` problems taken from `AdaptiveLevin/tests`' fixtures. It writes:
- every returned float as `float.hex`;
- every region's attributes;
- the counters.

It leaves out `elapsed`, the wall-clock time. The before record predates every edit outside `docs/`. The after
record was taken after the move. They are byte-identical (Q1).

---

## 4. The equivalence with the harness

All figures come from [`out/harness_equivalence.txt`](collocation-package/out/harness_equivalence.txt), written by
[`scripts/harness_equivalence.py`](collocation-package/scripts/harness_equivalence.py). The script imports the
harness copies in `docs/handover/hybrid-breakpoints/scripts/from_18/` read-only, through prompt 19's `bp_common.py`.
Their SHA-256s are in the output's header, unchanged at the end.

**The stand-in check.** The tests' closed-form problem (`Collocation/tests/standin.py`) was checked against
`ConstWModel` through production's `Tk|Gk_omegaEff_sq_leading` and `_correction`, at the 50 nodes of one $K_c$ solve
per cell (8 cells), giving these largest differences:
- α_lead: 2.0e-15, relative;
- (ln α_lead)′: 0;
- q_rest: 4.4e-16;
- y_guess: 1e-17;
- $a_t$: 0.

The stand-in's $\nu$ equals `nu_from_code_Qz`'s to within 3 ulp.

**$K_c$.** The two operators differ only in the derivative matrix:

| degree | max\|D_package − D_Trefethen\| | max\|D\| | nodes vs cos | CC weights |
|---|---|---|---|---|
| 24 | 8.53e-13 | 233.8 | ≤ 2.8e-16 | bit-identical |
| 32 | 5.91e-12 | 415.3 | ≤ 2.2e-16 | bit-identical |

- **The end nodes.** On these segments the harness's affine map put both end nodes on the ends in 64 of 64 final
  intervals. The package sets them exactly by construction.
- **The difference in the solutions.** With the package's own operators, the largest |Δy| was 1.9e-15 and |ΔR|
  9.9e-16 rad, over 401 points and the harness's nodes per run. This compares solver with solver, so no reference
  enters it. For scale, `scipy.special`'s own error over the tests' domain is 4.8e-15 to 9.1e-14 in $y$ (Q5).
- **The substituted run** reproduces the harness bit for bit in 32 of 32 runs (Q3).

**$K$.** Bit for bit in 32 of 32 runs, with 1,328 of 1,328 states identical (Q4). The bit-identity holds because the
package forms every quantity as the harness does:
- `2*q_rest(t)`, with `q_rest = s*s*C - 0.25`, is bitwise the harness's `2.0*s*s*C - 0.5`;
- the stops, segments and restart follow `run_K`'s sequence.

**The reference's own error** is in the table under Q5. Against the 40-digit `Reference.at_x`, `scipy.special`'s
error at the points the tests read is:
- $y$: at most 9.1e-14;
- $R$: at most 1.5e-13 rad.

Every threshold is at least 11× that.

---

## 5. What prompt 21 inherits, and what was not acted on

**Prompt 21 inherits:**
- **The calls.** `solve_collocation` and `integrate_kummer`, each with the problem, the points and the standoff as
  arguments. `integrate_kummer` from a stored state serves the short integration to an anchor (design §3).
- **The adapter's work.** Turn production's model into a `KummerProblem`; choose the junction, the partition rule
  `intervals`, the settings and the cache. None of these is in the package.
- **The refusal.** `KummerSolveError` by default. Its `.reason` is one of the four constants, and its `.result`
  holds the diagnostics.
- **The Chebyshev caches** (32 entries each) are shared with `AdaptiveLevin` in one process (issues item 7).

**Not acted on,** in [`collocation-package/issues.md`](collocation-package/issues.md):
1. C3's 1.6–1.8e-12 is α's own change across the gap, not a disagreement between the solves.
2. With a null point, $K$'s states above it shift by O(σ), about 2e-12.
3. The Gate's grep finds two lines, one of them in a test.
4. The tests' $K_c$ accuracy is limited by `scipy.special`.
5. On the tests' segments the harness's end nodes were exact, so Q3's end-node half is not exercised.
6. The Radau-failure refusal has no test.
7. The Chebyshev caches are shared.
