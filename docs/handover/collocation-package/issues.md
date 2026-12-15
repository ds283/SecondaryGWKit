# Prompt 20: findings not acted on

These are proposals only. The orchestrator writes the board's §3 and `docs/OPEN_ISSUES.md`.

Every number comes from [`out/harness_equivalence.txt`](out/harness_equivalence.txt) (with its `.json`) or from
[`out/levin_before.json`](out/levin_before.json). None of these items blocks prompt 20's acceptance. None proposes
closing or narrowing a board issue.

## 1. C3's "1.6–1.8e-12 between two separate K_c solves" is α's own change across the gap

**What prompt 19 recorded.** Control C3 (`HYBRID-BREAKPOINTS.md` §3) puts a null point halfway in $t$. It reads α as
differing by about 1.6–1.8e-12 between the two separate $K_c$ solves either side of it.

**What prompt 20 measured.** The same control on the tests' stand-in domain (out/ §5).
- **The jump has the exact solution's size.** The package's jump across the gap,
  $\alpha_{\rm hi}(u+\sigma)/\alpha_{\rm lo}(u-\sigma) - 1$, equals the exact solution's own change over the same
  $2\sigma$ to within 1.44e-15. Measured jumps: −2.00e-12 at $w = 1/3$, −1.66e-12 at $w = 2/9$.
- **That change is $2\sigma\,d\ln\alpha/dt$.** With $\sigma$ = 1e-12, $d\ln\alpha/dt \to -m$, which is $-1$ at
  $w = 1/3$ and $-5/6$ at $w = 2/9$.
- **The two solves agree with each other.** Away from the gap they agree with a single solve to at most 9.9e-15 in α.

**Proposal.** When prompt 21 or a later prompt reads C3's figure as a bound on $K_c$'s disagreement across a point,
read it as α's change over $2\sigma$ instead. The solves themselves agree to about 1e-14. This is a record note, not a
defect.

## 2. With a null point, K's continuous restart shifts the states above it by O(σ)

**The restart rule.** It carries α unchanged from $u-\sigma$ to $u+\sigma$, while the true α moves by
$2\sigma\,d\ln\alpha/dt$ over that gap.

**The size of the shift.** With a null point at production's standoff (1e-12), the states above the point differ
from those of an uninterrupted run (out/ §5):
- $y$ by 1.61–1.95e-12;
- $R$ by 0.83–1.05e-12 rad.

That is the standoff's own size, below the tolerance (1e-11) and below every bar prompts 18–19 used.

**What the tests assert, and the open choice.** The tests assert the shift with a ×10 margin. Two alternatives
would remove it, at the cost of not matching prompts 18–19 bit for bit:
- shrink the standoff;
- add $2\sigma$ times the mean slope to $y_{\rm hi}$.

Neither is done. If prompt 21's anchors or bars ever reach 1e-12, the choice is the user's.

## 3. The Gate's grep finds two lines, not one

The Gate says `grep -rn '^from utilities\|^import utilities' AdaptiveLevin/` finds exactly one line, `:241`. At the
dispatch SHA it finds two:
- `AdaptiveLevin/levin_quadrature.py:241`;
- `AdaptiveLevin/tests/test_levin_quadrature.py:21`, a test, which uses `format_time` only in progress prints.

**Why this did not stop the prompt.** Tests are outside the library boundary in §2.5, and §2.2 lets a test import
`utilities`. The prompt forbids editing an existing `AdaptiveLevin` test, so the test's import stays.

**Proposal.**
- Read the Gate as "one line outside `tests/`".
- Note that extracting `AdaptiveLevin` with its tests would need that test's import replaced, for example by
  `levin_quadrature._format_time`.

## 4. The tests' accuracy figures for K_c measure scipy.special as much as K_c

At the reference setting, $K_c$'s error against `scipy.special`'s exact solution (out/ §4) is:
- $y$: 4.8e-15 to 9.4e-14;
- $R$: 1.1e-13 to 1.5e-13 rad.

Against prompt 16's 40-digit `Reference`, the same solutions are within:
- $y$: 4.0e-16 to 4.7e-15;
- $R$: 2.7e-16 to 2.5e-15 rad.

**What this means for the tests.** Most of the figure the tests read is scipy's own error, which the record
measures:
- $y$: 4.8e-15 to 9.1e-14;
- $R$: 1.1e-13 to 1.5e-13 rad.

The thresholds hold scipy's error at least 11× below them (the smallest ratio, $K_c$ $y$ at $G$, $w = 2/9$), so they
satisfy §2.7. They cannot see a $K_c$ regression smaller than about 1e-13.

**What would make them sharper.** The `Collocation` tests would need a reference better than `scipy.special`, such as
mpmath, a third-party module the package itself must not import. Not done.

## 5. On the tests' segments the harness's end nodes were exact, so Q3's "end nodes" half is not exercised

**The count.** The harness maps its nodes affinely, `ta + (XI+1)*L/2`, and does not set the two end nodes exactly.
On the 64 final intervals of the equivalence runs (x = 1000 .. e^3, one interval per decade), not one end node was
off.

**What the difference is, then.** The own-operator difference (largest |Δy| 1.9e-15, |ΔR| 9.9e-16 rad) comes from
the derivative matrix alone. max|D_package − D_Trefethen| is:
- 8.53e-13 at degree 24;
- 5.91e-12 at degree 32.

The substituted run replaces nodes and matrix together, and reproduces the harness bit for bit in 32 of 32 runs, so
Q3's answer stands. Segments with other ends would exercise the end nodes. Not done: §2.7 asks for "the same
segments", which these are.

## 6. K's fourth refusal reason, a Radau failure, has no test

The prompt asks for three refusal tests, and they exist. `integrate_kummer` also refuses when Radau fails
(`KummerSolveError.RADAU_FAILED`), as §2.4 requires. No test reaches that branch: on these problems Radau does not
fail. A test would need a problem built to make the stepper fail. Not written.

## 7. The Chebyshev caches are now shared between AdaptiveLevin and the solvers

`lobatto_base` and `cc_weights_base` keep `lru_cache(maxsize=32)`. In one process, Levin's node counts and the
solvers' (25 and 33 at degrees 24 and 32) now share those 32 entries. The arrays are read-only and deterministic, so
eviction can cost time and never change a value. The prompt's acceptance asks for bit-identity, which
`levin_after.json` shows. Recorded for prompt 21, whose adapter will run both in one worker.
