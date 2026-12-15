# Prompt 20 — the `Collocation` package: Chebyshev primitives, $K_c$ and $K$

**Campaign:** [`README.md`](README.md) · **Board item:** **20**, the first of the phase repair's prompts
(README §7 **D8**; [`docs/handover/PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md) §4) ·
**Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-15, after the user took the design's four decisions (design §2).

**Where it runs:** on the laptop, in a worktree of its own at the dispatch SHA. Orchestrated on the laptop
([`orchestrator/prompt-20.md`](orchestrator/prompt-20.md)).
**Uses:** no Ray, no lock, no datastore.
**Changes:**
- a new in-repository package, `Collocation/`, with its tests;
- `AdaptiveLevin/levin_quadrature.py`, which loses three Chebyshev functions to the package and its one import of
  project code, and must give bit-identical results;
- `CLAUDE.md`'s list of test roots.

**Nothing in production calls the new solvers yet.** Prompt 21 writes the adapter that does.
**Commits:** one commit, made by the orchestrator after review. It holds the code, the tests, the records, the log,
the board and `docs/OPEN_ISSUES.md`.
**Closes nothing.** It writes two of the code comments D8 requires (§2.6).
**Recommended model:** **Opus**.

---

## 0. Why this exists

The user chose option (d) with R1 (README §7 **D8**). In production the phase of $T_k$ and $G_k$ becomes the exact
non-oscillatory solution of Kummer's equation:
- below a junction, by $K_c$: Chebyshev collocation, with no boundary condition;
- above it, by $K$: Kummer's equation as an initial-value problem.

Prompts 16–19 ran both solvers as measurement scripts, in `docs/handover/hybrid-breakpoints/scripts/from_18/`.
Those scripts read production's model directly, monkeypatch each other's classes, and set numpy's global error
state. This prompt writes the two solvers as a library that knows nothing about cosmology. The user decided
(design §2, P1):
- one in-repository package, `Collocation/`;
- it imports only the standard library, `numpy` and `scipy`, so that it can later be extracted;
- the Chebyshev primitives that `AdaptiveLevin` already holds **move** into it, and `AdaptiveLevin` imports them
  from there, one way.

`AdaptiveLevin` stays extractable too. Its one import of project code, `from utilities import format_time`
(`levin_quadrature.py:241`), goes.

### 0.1 The questions this prompt must answer

The record document's §1 answers each question in order. Each answer opens with yes, no, or a number, and names the
output it comes from.

| # | Question | Answered by | Form |
|---|---|---|---|
| Q1 | Is `AdaptiveLevin` bit-identical after the move? | §2.1's identity record, before and after; `AdaptiveLevin/tests` | yes/no; $n$ of $n$ calls identical in every `float.hex`; the suite's counts before and after |
| Q2 | Does `Collocation` import only the standard library, `numpy` and `scipy`? Does `AdaptiveLevin` import no project module? | §2.5's boundary tests | yes/no for each, with what each module imports |
| Q3 | How far does the package's $K_c$ differ from prompt 19's on the stand-ins? Is all of the difference the derivative matrix and the end nodes? | §2.7's equivalence record | the largest $\lvert\Delta y\rvert$ and $\lvert\Delta R\rvert$ (rad); yes/no, by a run with the harness's matrix substituted |
| Q4 | Does the package's $K$ reproduce prompt 19's `run_K` with the continuous restart? | §2.7's equivalence record | bit for bit: yes/no, $n$ of $n$ states; if no, the largest difference and its cause |
| Q5 | How accurate are the package's $K_c$ and $K$ against the exact solution, at the reference setting? | §2.4's tests and §2.7's record | the largest error in $y$ and in $R$ (rad), with the reference's own error beside each |
| Q6 | Does a null break point cost anything? | §2.4's tests (C3's analogue) | the largest difference with and without it |
| Q7 | Does each of the three failures refuse, by name? | §2.4's tests | yes/no for each of: an interval kept at maximum depth; the stricter test not holding; $K$'s step cap |

---

## 1. Read first

1. README §7 **D8**, and [`PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md), all of it.
   §1.1 is the algorithm. §2's P1 and P3 are decisions this prompt carries out. §5 is the comments table.
2. `AdaptiveLevin/levin_quadrature.py`:
   - the imports (`:225-241`);
   - `_chebyshev_base` (`:2279`), `chebyshev_matrices` (`:2338`), `_cc_weights_base` (`:2378`) and `_cc_weights`
     (`:2426`), which move;
   - `_chebyshev_base_corrections` (`:2437`), which stays: it holds the lazy `mpmath` import;
   - the two `format_time` calls (`:6471-6481`), and the lazy `seaborn`/`matplotlib` import (`:6536`), which stays;
   - every other use of the four moved names: `grep -n '_chebyshev_base\b\|chebyshev_matrices\|_cc_weights' AdaptiveLevin/`.
   `AdaptiveLevin/tests` calls `lq._chebyshev_base`, `lq.chebyshev_matrices`, `lq._cc_weights` and
   `lq._cc_weights_base` by those names.
3. `utilities.py:25` onwards: `format_time` and the constants it uses.
4. The solvers as measured, in `docs/handover/hybrid-breakpoints/scripts/from_18/`:
   - `from_17/kc_solver.py`: `Interval`, `solve_segments` and `Solution`. This is $K_c$.
   - `from_16/s04_Kc.py`: `cheb_D` (Trefethen's matrix) and `cheb_coeffs`.
   - `hybrid.py`: `LoggingInterval` and `solve_kc` (the monkeypatch this prompt replaces); `strict_test`;
     `restart_state` with `rule="continuous"`; `k_segments`; and `run_K`. This is $K$.
   - `from_16/s03_K.py`: `KummerK.rates`, `rhs` and `jac`.
   - `from_16/ep_common.py`: `ConstWModel`, `nu_from_code_Qz` and `Reference`, the constant-$w$ stand-in and its
     exact solution.
5. `docs/handover/hybrid-breakpoints/scripts/c00_controls.py`, C3: the null break point.
6. [`HYBRID-BREAKPOINTS.md`](../../docs/handover/HYBRID-BREAKPOINTS.md) §3 (C3's numbers), and
   [`HYBRID-PHASE.md`](../../docs/handover/HYBRID-PHASE.md) §5.1 (the stricter test).
7. [`EXACT-PHASE-PROTOTYPE.md`](../../docs/handover/EXACT-PHASE-PROTOTYPE.md)'s $K_c$ rows on the stand-ins: the
   accuracy the harness reached against the exact solution.
8. The `ast` walk in `ComputeTargets/tests/test_stored_phase_residual.py:1038-1088`, a pattern for §2.5.

**Gate:**
- `git status --short` is empty in the worktree, and `./venv/bin/python -m runregistrykit list`, run in the main
  checkout, shows nothing `running` or stale.
- The seven test roots' counts are taken at the dispatch SHA (`CLAUDE.md`), and recorded in the log.
- `grep -rn '^from utilities\|^import utilities' AdaptiveLevin/` finds exactly one line, `:241`.
- No directory or module named `Collocation` or `collocation` exists at the repository root.
- **§2.1's "before" record is taken before any file is edited.**

---

## 2. What to do

### 2.1 `AdaptiveLevin`'s identity record, taken first

Write `docs/handover/collocation-package/scripts/levin_identity.py`. It calls `adaptive_levin_sincos` on a fixed list
of at least 20 problems, and writes every returned float as `float.hex`, with the partition and the counters, to a
JSON file named on its command line.

The problems must between them reach:
- the plain path;
- declared knots;
- a stationary point;
- the Clenshaw–Curtis fallback;
- the double-double path that calls `_chebyshev_base_corrections`.

Take them from `AdaptiveLevin/tests`' own fixtures where you can, and say in the script which test each comes from.
Show that each path is reached by a counter or flag the call returns, not by assertion.

**Run it before editing anything**, writing `out/levin_before.json`. After the move, run it again, writing
`out/levin_after.json`, and compare the two files: they must be equal byte for byte. Run in a fresh process each
time, so that no cache carries over.

### 2.2 The package and the move

Create `Collocation/` at the repository root, with `__init__.py`, `chebyshev.py`, `kummer_collocation.py`,
`kummer_ivp.py`, and `tests/` with its own `__init__.py`.

**`chebyshev.py`** receives `_chebyshev_base`, `chebyshev_matrices`, `_cc_weights_base` and `_cc_weights`:
- **moved, not copied.** Their code, their `lru_cache(maxsize=32)` decorators and their read-only flags are
  unchanged. Their docstrings move with them, edited only where they name `AdaptiveLevin`'s internals.
- **Public names** in the package: `lobatto_base`, `lobatto_matrices`, `cc_weights_base` and `cc_weights`.
- **In `AdaptiveLevin`**, one `from Collocation.chebyshev import …` binds the old names to the moved functions:
  `_chebyshev_base = lobatto_base`, and the same for the other three. `AdaptiveLevin`'s own code and its tests
  then run unchanged. Do not edit an existing `AdaptiveLevin` test file.
- A short comment at that import says where the functions went and why the old names are kept.
- `_chebyshev_base_corrections` stays in `AdaptiveLevin`.

**`chebyshev.py` also gains:**
- `chebyshev_coefficients(values)`: the coefficients of the interpolant through values on the descending Lobatto
  nodes. This is `s04_Kc.cheb_coeffs`, moved into the package.
- What $K_c$ needs to evaluate and integrate an interpolant on $[t_a, t_b]$. Use
  `numpy.polynomial.chebyshev.Chebyshev(coef, domain=[t_a, t_b])`, as `kc_solver.Interval.interp` does, and state
  the node order it assumes.

**Conventions to state in the module docstring:**
- `lobatto_base(N)` takes a node count $N$; the harness's `cheb_D(n)` takes a degree $n = N - 1$.
- The nodes descend: node 0 is $+1$. `lobatto_matrices` sets its two end nodes to the span's ends exactly, which
  the harness's affine map did not.
- The cached arrays are read-only and shared, between `AdaptiveLevin` and the package now. Nothing may write to
  them.

**`format_time`.** Replace `AdaptiveLevin`'s import with a private `_format_time` in `levin_quadrature.py`, copied
with the constants it uses, so that the log messages are unchanged character for character. Add a test that
compares it with `utilities.format_time` over a range of intervals that crosses each branch. That test may import
`utilities`, because a test is not part of the library. Leave `utilities.format_time` where it is: other modules use
it.

### 2.3 The interface

The package knows nothing about $T$, $G$, $z$ or a cosmology. A problem is an object with five methods, each taking
a float $t$ and returning a float:

| Method | Returns | In prompt 19's harness |
|---|---|---|
| `alpha_lead(t)` | $\alpha_{\rm lead} > 0$ | `s * sqrt(A)` |
| `dln_alpha_lead(t)` | $(\ln\alpha_{\rm lead})'$ | `rl1` in `KummerK.rates`, and `g` in `Interval` |
| `q_rest(t)` | $Q_t - \alpha_{\rm lead}^2$, with $Q_t$ the normal-form coefficient in $t$ | `qr` in `Interval`, $= s^2C - \tfrac14$; `KummerK.rates` returns twice it |
| `y_guess(t)` | Newton's starting $y$ at a node | `Interval.y0` |
| `friction(t)` | $a_t$, the coefficient of $dv/dt$ in the sector's equation in $t$; used only to restart $K$ at a point | `hybrid.friction_t` |

Write it as a `typing.Protocol`, with these definitions in its docstring.

**Break points** reach the solvers as a list of floats in $t$, and the standoff $\sigma$ is a parameter. No point
and no standoff is a literal anywhere in the package. A helper, `segments_between(t_lo, t_hi, points, standoff)`,
cuts $[t_{\rm lo}, t_{\rm hi}]$ at every point strictly inside it, at $u \mp \sigma$. It serves both solvers, in
place of `k_segments` and the harness's own segment lists.

**Counting.** Each solver counts the problem's method calls and reports the count. This is the harness's
`q_evals`, generalised.

**Numerical error state.** The harness calls `np.seterr(all="ignore")` at import. The package must not change
numpy's global state. Use `np.errstate` locally, where the harness relied on the global setting.

### 2.4 $K_c$ and $K$

**`kummer_collocation.py`: $K_c$.** It ports `kc_solver.Interval`, `solve_segments` and `Solution`, with
`hybrid.strict_test`. Use the package's `lobatto_matrices(span, degree + 1)` for the nodes and $D$, and $D^2 = D\,D$.
- **Kept from the harness:**
  - the residual and Jacobian arithmetic;
  - the line subtracted from $\ln\alpha_{\rm lead}$ with the slope at the interval's centre;
  - undamped Newton, at most 30 steps;
  - acceptance: Newton converged and the trailing three coefficients of $\alpha$ within the tolerance;
  - bisection of an interval that is not accepted, to depth 6;
  - the condition number of every final Jacobian;
  - $R$ joined continuously, with a gap between standoffs bridged by the trapezoid of the two sides' integrands.
- **The partition is the caller's.** A segment is `(t_a, t_b, n0)`, split uniformly in $t$ into `n0` intervals.
  The adapter computes `n0` as one interval per decade of the sector's $x$. The harness's never-bisected top
  interval is not ported.
- **The stricter test:** every accepted condition number $\le 10^4$, and no halved attempt spanning a leading phase
  $2\int\alpha_{\rm lead}\,dt$ under 30 rad. It is a reading of every solution, as `hybrid.strict_test` returns it.
  `STRICT_COND` and `STRICT_SPAN` are module constants, with their basis in a comment (HYBRID-PHASE §5.1).
- **`on_attempt`**, an optional callback, receives one record per attempt: $t_a$, $t_b$, depth, leading span,
  phase crossed, accepted, condition number. It replaces `LoggingInterval` and the monkeypatch. The stricter test
  must not depend on whether a callback is passed.
- **The solution** evaluates $y$, $p = d\ln\alpha/dt$ and $R$ at any $t$ in its domain. At a join or a standoff
  gap, `side="lo"` or `"hi"` chooses the interval below or above, as `Solution.locate` does.

**`kummer_ivp.py`: $K$.** It ports `KummerK.rhs` and `jac`, in $(y, p, R)$, and `run_K` with
`restart="continuous"`.
- `scipy.integrate.Radau` with `rtol = atol = tol` and the analytic Jacobian.
- **A fresh stepper for each requested stop**, so that every returned state is the solver's own, never
  interpolated. States are returned keyed by the exact $t$ requested.
- **At each point crossed:** stop at $u - \sigma$, restart at $u + \sigma$ with
  $y_{\rm hi} = y_{\rm lo} + \ln(\alpha_{\rm lead}(u-\sigma)/\alpha_{\rm lead}(u+\sigma))$,
  $p_{\rm hi} = p_{\rm lo} - [a_t(u+\sigma) - a_t(u-\sigma)]$, and $R$ unchanged.
- **The step cap** of 200 000 accepted steps, as a module constant.
- **Not ported:** the same-state restart, which prompt 18 measured making $\alpha$ jump
  (`[18-k-restarted-with-the-same-state-at-a-break-point-is-not-the-continued-solution]`); the
  $(y, q, R)$ variant; and the step recording, except as an option the tests use.
- `integrate_kummer(problem, t0, state0, t_top, *, points, standoff, tol, stops=())`. One call serves both a run
  from the junction and a short integration from a stored state. Prompt 21 uses the second to reach an anchor
  between stops (design §3).

**The refusal (design §2, P3).** One exception class, `KummerSolveError`, in the package. Its message names the
reason and the interval or $t$ at which it arose. It is raised by default:
- by $K_c$, if any interval is kept at maximum depth without being accepted, or if the stricter test does not hold;
- by $K$, if Radau fails or the step cap is reached.

A keyword `refuse=False` returns the result with its diagnostics instead, for the tests and the records. No other
path lets a failed solve return silently.

### 2.5 The import boundary

Add `ast` tests that read each module's source and walk every `Import` and `ImportFrom`, including those inside
functions. Classify each name's top-level package by `sys.stdlib_module_names`.
- **In `Collocation/tests/`:** every module under `Collocation/`, tests excluded, imports only the standard library,
  `numpy`, `scipy` and `Collocation` itself. It does not import `AdaptiveLevin`.
- **In `AdaptiveLevin/tests/`:** `AdaptiveLevin/`, tests excluded, imports only the standard library, `numpy`,
  `scipy`, `Collocation`, and the three lazy imports named by their sites: `mpmath` in
  `_chebyshev_base_corrections`, and `seaborn` and `matplotlib` in the diagnostics writer. It imports no other
  module of this repository.

Whether those three lazy imports stay is a question the user has not yet answered (design §2, P1). They stay in this
prompt.
- **Each test fails** when a forbidden import is added, and the log records that you checked this: add an import to
  a scratch copy, show that the test fails, and remove it.

### 2.6 The comments D8 requires

D8 asks for the reasons to be written into the code, at the functions they shape, for a reader who never opens the
board. Write the two that fall in this package (design §5), each short and naming its issue:
- **At $K_c$'s segment solver** (`[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]`):
  - With no boundary condition, collocation picks out the non-oscillatory solution only on a segment that spans
    enough phase.
  - At degree 24, prompt 17 found a floor only for a top interval with $2\omega L \ge 30$ (COLLOCATION-DOMAIN §2.3).
  - Long top segments near the hand-over still failed, for a reason that was not established.
  - The stricter test refuses rather than warns, because prompt 17's addendum found accepted solves wrong by
    $3.5\times10^{-4}$ rad where the conditioning was bad.
- **At $K$'s restart** (`[18-k-restarted-with-the-same-state-at-a-break-point-is-not-the-continued-solution]`,
  closed):
  - Across a point, $T$ and $T'$ are continuous, so $\alpha = W/M^2$ is continuous and $p$ jumps by $-\Delta a_t$.
  - Restarting with the same $(y, p)$ makes $\alpha$ jump with $\alpha_{\rm lead}$. Prompt 18 measured
    $1.7$–$4.1\times10^{-4}$ against the numerical $T$ on QCD that way.

Check every figure against its source before writing it. Name the issues by their full slugs on the board
(`IMPLEMENTATION_STATE.md` §3 and §4).

The module docstring of `Collocation/__init__.py` says:
- what the package is;
- that it imports only the standard library, `numpy` and `scipy`, and why (extractability, enforced by §2.5's
  test);
- that cosmology-specific choices belong to its callers: the problem, the junction, the break points, the settings
  and the cache.

### 2.7 Tests, and the equivalence record

**Unit tests in `Collocation/tests/`.** They need no Ray, no store and no project module, and the root runs in
under 60 s.
- **Chebyshev:**
  - $D$ differentiates every polynomial of degree $\le N - 1$ exactly, to a stated multiple of the rounding;
  - the Clenshaw–Curtis weights integrate them;
  - `chebyshev_coefficients` round-trips through `Chebyshev`;
  - the antiderivative matches a closed form.
- **The constant-$w$ stand-in, written into the tests from closed forms** (not `ConstWModel`, which needs
  production's `ModelFunctions`). With $x \propto s^{-m}$, $m = \tfrac32(1+w) - 1$:
  - $\alpha_{\rm lead} = m\,x$, $(\ln\alpha_{\rm lead})' = -m$, and $Q_t - \alpha_{\rm lead}^2 = c_0 - \tfrac14$;
  - $c_0$ and $\nu$ are as in `ep_common.nu_from_code_Qz`, for $T$ and for $G$;
  - the exact $y$ is $\ln\alpha_x$, with $\alpha_x = 2/(\pi x\,[J_\nu^2 + Y_\nu^2])$, from `scipy.special`.

  Derive these in the test's docstring from `nu_from_code_Qz`'s, and check them in the record (below) against
  `ConstWModel` through production's `Tk|Gk_omegaEff_sq_leading` and `_correction`.
- **Accuracy (Q5).** $K_c$ over a stand-in domain, and $K$ from an exact state upward. The error in $y$ and in $R$
  against the exact solution, at the reference setting (degree 24, both tolerances $10^{-11}$), for $T$ and $G$ at
  $w = 1/3$ and $2/9$.
  - Each assertion's threshold is the measured worst error with a stated margin, and the margin's basis is in a
    comment.
  - The $x$ range keeps `scipy.special`'s own error at least ten times below the threshold. The record measures that
    error against prompt 16's 40-digit `Reference` at a few $x$.
- **A null break point (Q6), C3's analogue.** One synthetic point, passed in the list, halfway in $t$ across the
  domain, for each solver, with and without it. Assert the agreement C3 measured, with its margin:
  - $\alpha$ differs by about $1.6$–$1.8\times10^{-12}$ between two separate $K_c$ solves;
  - $\alpha$'s jump across $K$'s restart is at the rounding.
- **The restart rule.** On a problem whose $\alpha_{\rm lead}$ and $a_t$ step at a point, the returned states obey
  §2.4's formulas, and $\alpha_{\rm lead}e^{y}$ is continuous to the rounding.
- **The refusals (Q7).** One test for each reason, each asserting `KummerSolveError` and the reason named in its
  message:
  - a problem $K_c$ cannot solve at maximum depth;
  - one where the stricter test fails;
  - one that hits a step cap lowered for the test, through a keyword, not by editing the constant.

  Each test also checks that `refuse=False` returns the diagnostics.
- **`on_attempt`** is called once per attempt, and the stricter test's result is the same with and without it.

**The equivalence record:** `docs/handover/collocation-package/scripts/harness_equivalence.py`. It imports the
harness copies from `docs/handover/hybrid-breakpoints/scripts/from_18/`, read-only, and never edits them.
- **The stand-in check.** The tests' closed-form problem against `ConstWModel` through production's functions, at
  the nodes of one solve.
- **$K_c$ (Q3).** The package against `kc_solver.solve_segments`, on the same segments, for $T$ and $G$ at
  $w \in \{1/3, 2/9, 1/5, 1/9\}$, at degree 24 and 32, tolerance $10^{-11}$:
  - the largest $\lvert\Delta y\rvert$ and $\lvert\Delta R\rvert$;
  - $\max\lvert D_{\rm package} - D_{\rm Trefethen}\rvert$ at both degrees, and the end-node offsets.
  - Then the run again, with the harness's `cheb_D` and affine nodes substituted into the package by patching
    inside this script only. **It must give the harness's numbers bit for bit**, which shows the difference is the
    matrix and the nodes and nothing else. If it does not, that is a stop.
- **$K$ (Q4).** The package against `hybrid.run_K(restart="continuous")`, from the same state, with the same stops,
  with and without C3's null point. It should be bit for bit. If it is not, find the arithmetic that differs, and
  report it and the largest difference.
- **The reference's own error.** `scipy.special`'s $\alpha_x$ against `Reference.at_x`, at the $x$ the tests use.

**The suites.** All seven roots, plus the new eighth, `Collocation/tests`, run before and after:
- `AdaptiveLevin/tests` rises only by the tests added there (the boundary test and `_format_time`'s);
- every other root's count is unchanged.

Add `Collocation/tests`' command to `CLAUDE.md`'s list, which then names eight roots.

---

## 3. What to report

**`docs/handover/COLLOCATION-PACKAGE.md`:**
- **§1, the answers:** Q1–Q7 in order, each opening with a direct answer and its number, traced to an output.
- **§2, the package:** what it holds, its interface, and its conventions.
- **§3, the move:** what moved, what stayed and why, and the identity record.
- **§4, the equivalence with the harness,** with the reference's own error beside each figure.
- **§5:** what prompt 21 inherits, and anything this prompt found and did not act on.

**The records:**
- `docs/handover/collocation-package/scripts/`;
- `docs/handover/collocation-package/out/`, each output naming its script's SHA-256 and the git SHA it ran at;
- `docs/handover/collocation-package/issues.md`, holding anything found and not acted on. The orchestrator opens
  issues on the board.

---

## 4. Acceptance

1. The Gate holds, and `out/levin_before.json` predates every edit outside `docs/` (its mtime and SHA-256 are in the
   log).
2. **`out/levin_before.json` and `out/levin_after.json` are byte-identical**, and every path of §2.1 is reached.
3. **The four Chebyshev functions exist once,** in `Collocation/chebyshev.py`. `AdaptiveLevin` binds the old names
   to them, and no existing `AdaptiveLevin` test file changed.
4. **Both boundary tests pass, and each was seen to fail** on a forbidden import.
5. **$K_c$ with the harness's matrix and nodes substituted reproduces the harness bit for bit**, and $K$ reproduces
   `run_K(restart="continuous")` bit for bit, or the difference is explained to its arithmetic.
6. **Each of the three refusals raises `KummerSolveError`,** naming its reason.
7. **The two comments of §2.6 are present,** each naming its issue, and every figure in them traces to its source.
8. **No break point and no standoff is a literal** in the package, and no package module touches numpy's global
   error state.
9. **The suites:** counts as §2.7 says, every test passing (bar `CLAUDE.md`'s known wall-clock flake in
   `ComputeTargets`, which is re-run once if it fails). `black --check` is clean on every new and changed file.
10. **Nothing else changed.** `git diff --stat <dispatch SHA>` lists only `Collocation/`,
    `AdaptiveLevin/levin_quadrature.py`, the new `AdaptiveLevin/tests` module(s), `CLAUDE.md`,
    `docs/handover/collocation-package/`, `docs/handover/COLLOCATION-PACKAGE.md` and the log.

---

## 5. Stop conditions, the log, the commit

**Stop and ask if:**
- the Gate fails;
- `levin_after.json` differs from `levin_before.json` in any byte, and the cause is not one you can remove inside
  the move;
- an existing `AdaptiveLevin` test cannot pass without being edited;
- the substituted-matrix run of §2.7 does not reproduce the harness bit for bit;
- the package cannot be written without importing project code, or without naming a break point by value;
- anything needs Ray, a store or the lock;
- a test threshold cannot be set with the reference's own error ten times below it.

**The log:** `prompts/handover/logs/20-the-collocation-package.md`, in the form of this campaign's earlier logs.
Every deviation is classified `STRUCTURALLY REQUIRED`, `IMPLEMENTATION CHOICE` or `UNINTENDED DRIFT`. It records:
- the suite counts before and after;
- the identity record's SHA-256s;
- the boundary tests' failure check;
- every figure in the two comments, with its source.

**The commit** is the orchestrator's, after review. It holds the code, the tests, the records, the log, `CLAUDE.md`,
the board's row and item for 20, anything `issues.md` opens, and `docs/OPEN_ISSUES.md` to match.
