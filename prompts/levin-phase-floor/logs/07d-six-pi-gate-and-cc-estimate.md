# levin-phase-floor 07d — the $6\pi$ gate, the Clenshaw–Curtis estimate and the integrand's noise

> **Part B, §1, §3 and §4** (the code, its tests and these records), written by the executing agent on the laptop, on
> the prompt as amended by its §9.4 (2026-11-24). **Part A, §2** and **Part A′, §9.2** (the measurements, on the Mac
> Studio) are recorded in `docs/levin-phase-floor/07d/measurement/` and `docs/levin-phase-floor/07d/measurement-a2/`;
> prompt §9 holds the rulings. **Part C, §5 and §6** (R33 and the census) runs later on the Mac Studio; the orchestrator
> appends its record.

**Subject:** prompt 07d §1, §3 and §4, as amended by §9.4 (Part B), on the laptop, in the main checkout
`/Users/ds283/Documents/Code/SecondaryGWKit`, branch `handover-remedial`.
- **Dispatch SHA:** `ca1d8cfa` (pushed), the amendment at Part A′'s stop. The parent module is
  `ca1d8cfa:AdaptiveLevin/levin_quadrature.py` (SHA-256 `d141a80b…`, 6,459 lines), 07c's code. The parent was run from
  a temporary detached worktree at `ca1d8cfa` in the session scratchpad, the main checkout's `venv` symlinked into it;
  V93T10 from a second such worktree with the variant copied over its module. Both were removed afterwards.
- The reference implementation is V93T10, `docs/levin-phase-floor/07d/measurement-a2/scripts/variants/
  levin_quadrature_a2_V93T10.py` (SHA-256 `f85976fc…`, checked before each use), with its diff `out/variants/V93T10.diff`
  (`a2cb1c85…`).
- `git log --oneline ca1d8cfa..HEAD` was empty at the start and before staging.
- `runregistrykit list` at the start: 98 runs, 96 finished, 2 `unknown` (pre-registry), nothing `running` or stale. No
  Ray was started, no store was opened, no run was registered, nothing was written under `var/`, and nothing ran on
  the Mac Studio.

**Commit:** the code commit of this log (one commit, not pushed), on `ca1d8cfa`.

**Result:**
- **§1 as amended is in `AdaptiveLevin/levin_quadrature.py`:** the Clenshaw–Curtis rule returns ${\rm CC}_{4N-3}$,
  declares $|{\rm CC}_{8N-7} - {\rm CC}_{4N-3}|$ plus $\kappa s_{\rm own}$ on its estimate and on both floors, with its
  floor, node term, declared term and `resasc` on the $(4N-3)$-point grid; `SIX_PI` is `CC_GATE_PHASE_VARIATION =
  10.0 * np.pi`; the constants `_CC_OWN_NOISE_KAPPA = 4.0`, `_CC_STANDARD_CHOP_TOL = 2.0**-52`,
  `_CC_OWN_NOISE_TAIL_FALLBACK = 8`, `_CC_GATE_FORMER_PHASE_VARIATION = 6.0 * np.pi`; the result dict gains
  `num_cc_solves`, `num_cc_gate_route_changes`, `num_cc_noise_set` and (deviation 2) `num_cc_resampled`. The variant's
  knot machinery and its `adaptive_levin_sincos` wrapper do not ship. **It equals V93T10 bit for bit**, the counts
  equal to the variant's, on every call compared on the laptop: 35 driver calls, 14 single Clenshaw–Curtis solves and
  4,320 LiouvilleGreen draw calls (Verification 3 and 4).
- **§3:** a new module `AdaptiveLevin/tests/test_levin_cc_estimate.py`, 10 tests: (a) one (four integrands at two
  orders, as subtests), (b) three, (c) three, (d), (e), (f). **Every breakage caught**, (i)–(vi), each by the test §3
  names for it.
- **Existing assertions:** 30 tests in 11 modules changed, and comments in a twelfth, listed below with why; the harness of most of them now runs
  07c's Clenshaw–Curtis rule through `cc_rule_07c()` (deviation 4), their assertions unchanged. **One test's call goes
  from converged to unconverged** (`test_levin_trust_yardstick` test 2's noisy(A=512) cell), honest at both codes; none
  the other way.
- **The seven roots:** AdaptiveLevin 141 → 151, the rise equal to the 10 tests added; ComputeTargets 781 (the wall-clock flake did not fire), CosmologyModels 39, LiouvilleGreen 156 (skipped 1), ObjectFactories 280, RunDrivers 127 and tools 64, each equal to its baseline.
- **The LiouvilleGreen draws:** no test newly failing (80 of 80 units pass under the parent, the commit and V93T10); the 42 calls in which the fix does not act are bit-identical to the parent; it acts in 4,278 of 4,320; every call equals V93T10's bit for bit, counts included. **73 calls converged at the parent are unconverged at the commit, and 35 the reverse** (07c's 26 newly unconverged calls all converged again; Observations 4). The three-Bessel results where the fix acts go from 654 to 547 honest, their errors unchanged and their declarations smaller (Observations 2).

## What shipped

### §1, the code (`AdaptiveLevin/levin_quadrature.py`, line numbers at the commit; 6,805 lines)

1. **§1.1, the rule.** `_adaptive_levin_subregion_cc` (line 3555) samples the integrand on the $(2N-1)$-point grid,
   reuses those samples as the $(4N-3)$-point grid's even nodes and evaluates its odd nodes, and the $(4N-3)$-point
   samples as the $(8N-7)$-point grid's even nodes (nesting checked by `np.array_equal(grid[::2], coarse)`, as the
   variant checks it; a grid that does not nest is sampled afresh and counted, which no call did). It returns
   ${\rm CC}_{4N-3}$; `abserr_direct` is $|{\rm CC}_{8N-7} - {\rm CC}_{4N-3}| + \kappa s_{\rm own}$; `round_off_err` and
   `round_off_err_less_node` are `_cc_roundoff_floor` on the $(4N-3)$-point grid, each plus $\kappa s_{\rm own}$; the node
   term ($E$, the node bound), `_declared_endpoint_phase_err`'s term (from the $(4N-3)$-point $f_{\rm scale}$) and
   `resasc` are on that grid. $\theta'$ on the $(2N-1)$-point grid is formed as before (`theta_prime_on_fine_grid` with
   $M = N$) and is the coarse sample of the $(4N-3)$-point grid's (with $M = 2N-1$). ${\rm CC}_N$ and ${\rm CC}_{2N-1}$
   are no longer formed. Every evaluation, and every floating-point operation that reaches an output, is in V93T10's
   order and association (the floor's node term is `abs(E) + node_bound`, as the variant has it, not 07c's
   `abs(E) + R_g + R_2 + R_c`).
2. **§1.1, the noise term:** `_cc_own_noise(g, w)` (line 3535) $= \sigma_{\rm own}\sqrt{(n-1)/2}\sqrt{\sum w_j^2}$, with
   `_cc_chebyshev_coefficients` (line 3470; the variant's `_a2_coeffs`, its cosine rows cached by $n$ in
   `_cc_coefficient_cosines`, line 3458, each row formed as the variant forms it) and `_cc_standard_chop` (line 3492;
   the variant's `_a2_standard_chop`, transcribed statement for statement). Times `_CC_OWN_NOISE_KAPPA`.
3. **§1.2, the constants** (lines 295–370): `CC_GATE_PHASE_VARIATION = 10.0 * np.pi` under a comment giving §9.4.3's
   basis, margin and the four places it does not reach; `_CC_GATE_FORMER_PHASE_VARIATION = 6.0 * np.pi`, commented as
   read only by the route-change count; `_CC_OWN_NOISE_KAPPA = 4.0`, `_CC_STANDARD_CHOP_TOL = 2.0**-52` and
   `_CC_OWN_NOISE_TAIL_FALLBACK = 8` under one comment with $\kappa$'s basis (`kappa93.md`) and where it does not reach.
4. **§1.2, the gate** (line 3151): `if phase_span < CC_GATE_PHASE_VARIATION:`; the solve's dict is marked
   `cc_gate_route_changed = phase_span >= _CC_GATE_FORMER_PHASE_VARIATION`. Its one reader in code; Rule A reads none.
5. **§1.3:** `converged` and every Levin-route declaration unchanged; the round-off exit, the window's count, the chase
   stop's stopped leaves and floor-limited leaves read the new declarations through the dict as before.
6. **§1.4, the counts:** the Clenshaw–Curtis dict carries `cc_noise_set` ($\kappa s_{\rm own} > \max({\rm estimate},
   {\rm floor}_{4N-3})$, the floor before the noise term) and `cc_num_resampled`; `_adaptive_levin`'s `_solve` (line
   4923) counts, for every solve whose dict is `is_direct`, `num_cc_solves`, `num_cc_gate_route_changes`,
   `num_cc_noise_set` and `num_cc_resampled` (initialised at line 4880), returned as ints beside 07c's counts (line
   6154). `adaptive_levin_sincos`'s body is unchanged.
7. **§1.5 and §1.2, the docstrings and comments rewritten** (line numbers at the commit):
   - the module docstring's gate item (lines 106–134) and its Rule A sentence (line 169, "the gate's 6 pi of the
     time");
   - `SIX_PI`'s comment block, as `CC_GATE_PHASE_VARIATION`'s (lines 295–339);
   - the order-sweep comment at 279 ("the Levin/fallback boundary of the time, 6 pi");
   - `_LEVIN_DIRECT_SOLVE_PHASE_SPAN`'s comment (line 616, "see CC_GATE_PHASE_VARIATION");
   - 07c's chase comment (lines 758–760, a sentence on 07d's rule added) and the window-count comment (lines
     774–777, what the count reads);
   - `_DQK21_SATURATION_FACTOR`'s comment (lines 814–823);
   - `_cc_node_term_parts`'s and `_cc_roundoff_floor`'s docstrings ("the returned rule's weights", "n samples");
   - `_cc_leaf_unresolved`'s docstring (lines 1306–1313);
   - `used_interval`'s comments on abserr (around line 1636), the value (line 1682) and `resasc` (line 1712), and the
     `resasc` and `abserr_fallback` accessors;
   - `_levin_leaf`'s docstring ("CC_{4N-3} on the Clenshaw-Curtis fallback");
   - `build_Levin_data`'s docstring (V's rounding "against the gate's 10 pi"; "see CC_GATE_PHASE_VARIATION's comment");
   - `theta_prime_on_fine_grid`'s docstring, made generic in $M$ and naming its two calls;
   - `_adaptive_levin_subregion_impl`'s docstring (the gate paragraph, `force_direct`) and the gate's comment
     (formerly line 3033, "SIX_PI is unchanged, and unmeasured");
   - `_adaptive_levin_subregion_cc`'s docstring and its comments (node reuse, floor, `resasc`, noise, estimate);
   - `_nodal_guard`'s docstring (Rule A, "the gate's 6 pi of the time");
   - `_oriented_cc`'s docstring ("the nested Clenshaw-Curtis pair" → the rule, with its estimate);
   - `_locate_stationary_points`'s Rule A sentence (lines 4088–4094, 6 pi of the time);
   - `_adaptive_levin`'s docstring: Rule A in item 1, the guard's "below CC_GATE_PHASE_VARIATION" in item 4, and a
     paragraph on the rule and the four counts (lines 4575–4589); the leaf comment at the fallback branch
     ("|CC_{8N-7} - CC_{4N-3}| plus its noise term"); the trust check's docstring ("CC_{4N-3} on the fallback");
   - `adaptive_levin_sincos`'s docstring: the fallback paragraph, the four counts (line 6728), and Rule A twice
     ("the C2 gate's 6 pi of the time").
   Comments that say what 6π did at the time (07's Rule A, 07a's estimate, the order sweep) keep "6 pi" as the number
   then in force; those that describe the gate now name `CC_GATE_PHASE_VARIATION`. The phrase "nested pair" is kept
   where it describes the rule generically, since the estimate is still a nested pair.

### §3, the tests (`AdaptiveLevin/tests/test_levin_cc_estimate.py`, new, 10 tests)

All without Ray or a datastore. The module also holds `load_parent_07d()` (`ca1d8cfa`'s module by `git show`, as the
other modules read their parents) and `cc_rule_07c()`, a context manager that patches this module's
`_adaptive_levin_subregion_cc` with the parent's and `CC_GATE_PHASE_VARIATION` with the parent's `SIX_PI`: 07c's code
path, bit-identical to the parent on all 35 driver calls compared (Verification 3). The pseudo-noise is 07c's `noise()`
(a hash of the double's bits, imported from `test_levin_chase_stop`). References: mpmath at 40 digits split at the
integrand's breaks, the 30-digit difference as their error.

| §3 | test | what it asserts |
|---|---|---|
| (a) | `TestEstimate.test_a_estimate_directly` (subtests: N = 24 and 16 × smooth, kink, tent, noise) | below |
| (b) | `TestNoiseTerm` b1, b2, b3 | below |
| (c) | `TestThreshold` c1, c2, c3 | below |
| (d) | `TestNotTouched.test_d_untouched_call_bit_identical` | below |
| (e) | `TestWindowCount.test_e_count_reads_the_returned_estimate` | below |
| (f) | `TestCounts.test_f_counts` | below |

- **(a)** On `_adaptive_levin_subregion_cc` directly, $\theta = 3x$ on $[0, 1]$, at $N = 24$ and $N = 16$:
  smooth $(e^{-x}, \cos x)$; a kink $(|x - 0.37|, 0)$; a tent of half-width half the local spacing at an odd node of
  the $(8N-7)$-point grid, between two $(4N-3)$-point nodes, added to $e^{-x}$ (derivative jumps neither
  ${\rm CC}_{2N-1}$ nor ${\rm CC}_{4N-3}$ sees, the shape of an error the two share); and $\cos x + \eta n(x)$,
  $\eta = 10^{-9}$. On each the value equals ${\rm CC}_{4N-3}$ computed in the test (Trefethen's `clencurt` weights,
  written out, at the module's nodes) within $10^{-14}$; on the kink it differs from ${\rm CC}_{2N-1}$ by more than
  $10^{-6}$; on the noise case the noise's shift of ${\rm CC}_{4N-3}$ is positive and at most $\eta$ (measured
  $5.1\times10^{-11}$); and $\max(\text{abserr\_direct}, \text{round\_off\_err}) \ge |{\rm value} - {\rm ref}| +
  \epsilon_{\rm ref}$. Measured at $N = 24$: kink true $1.06\times10^{-5}$ against $1.41\times10^{-4}$; tent
  $4.26\times10^{-3}$ against $8.53\times10^{-3}$; noise $1.0\times10^{-12}$ against $2.2\times10^{-10}$.
- **(b1)** $\theta = 0$, $f = (0, p)$, $p$ of degree 10: $\kappa s_{\rm own} > 0$, at most the floor without it
  ($3.2\times10^{-15}$ against $1.1\times10^{-14}$ at $N = 24$), `cc_noise_set` false.
- **(b2)** $\theta = 0$, $f = (0, e^{-x} + \eta n(x))$, $\eta = 10^{-9}, 10^{-12}$: $s_{\rm own}/(\sigma\sqrt{\sum w^2})$
  with $\sigma = \eta/\sqrt3$ in $[0.5, 2]$ (basis: Part A′'s 5th percentile 0.838 and median 1.01 on 1,089 group
  leaves, and a single draw's scatter of about 11%; measured 0.773, 0.935 at $N = 24$ and 0.814, 1.004 at $N = 16$);
  `cc_noise_set` at $\eta = 10^{-9}$.
- **(b3)** On (a)'s four integrands, (b1)'s polynomial and a scatter case, both orders: `abserr_direct`,
  `phase_err_roundoff` and `phase_err_less_node` each equal the same solve's at $\kappa = 0$ plus $4 s_{\rm own}$, bit
  for bit, $s_{\rm own}$ recorded from `_cc_own_noise` through the module attribute and the 4 a literal (§1.2); the
  value is unchanged by $\kappa$; `cc_noise_set` is $4 s_{\rm own} > \max({\rm estimate}, {\rm floor})$ at $\kappa = 0$.
- **(c1)** `CC_GATE_PHASE_VARIATION == 10π`; a region of $V = 0.999 \times 10\pi$ is direct, one of
  $1.001 \times 10\pi$ is Levin (`_adaptive_levin_subregion`). **(c2)** Calls with root $V = 8\pi$ and $9.99\pi$
  converge in one region with 7 Clenshaw–Curtis solves and `num_cc_gate_route_changes` 1; $V = 5\pi$, 0. **(c3)**
  Rule A: on $\theta = 16\pi(x - 1/2)^2$ ($V = 8\pi$, a root at 1/2) the located points, windows and skipped phases are
  the same with the gate patched to $6\pi$ and to $100\pi$.
- **(d)** 07c's (f1), $\theta = 10^3 x$: no Clenshaw–Curtis solve (four Levin leaves of $79.6\pi$, their quarters
  $19.9\pi$), no window, no guard, all four 07d counts 0, and bit-identical to `ca1d8cfa` in value, abserr,
  `converged`, `num_regions`, `max_depth` and 22 region fields.
- **(e)** $\theta = 10^3(x - 1/2)^2$, $f = (e^{-x}, \cos x)(1 + \eta n)$, $\eta = 0$ and $10^{-13}$, rtol $10^{-8}$,
  `depth_max` 12: every `_cc_leaf_unresolved(abserr, resasc)` call the window's count makes is fed a pair
  (`abserr_direct`, `resasc`) some Clenshaw–Curtis solve returned in the call, that `resasc` within $10^{-10}$ of the
  $(4N-3)$-point resasc the test computes on the solve's span and away from the $(2N-1)$-point one.
- **(f)** On (e)'s calls: `num_cc_solves` equals the calls to `_adaptive_levin_subregion_cc` (wrapper);
  `num_cc_gate_route_changes` those not under `_oriented_cc` with $V \ge 6\pi$; `num_cc_noise_set` those with
  $4 s_{\rm own} > \max({\rm estimate}, {\rm floor})$, each re-solved at $\kappa = 0$; `num_cc_resampled` 0; at
  $\eta = 10^{-13}$ (142 solves, 16 route changes, 61 set) all positive and the set count below the solves.

### Existing assertions changed (§3, "Existing assertions")

The fix acts on every Clenshaw–Curtis solve, so 30 existing tests in 11 modules failed at the commit before these
changes (87 failures and 3 errors, counting subtests). Each is listed with what changed and why. Two kinds of change:
- **P1, the new code:** a test of the rule's own floor, or of a property of the call at the shipped code, stays on the
  new code; a number it pins is re-measured and updated, the old value kept in a comment.
- **P2, 07c's code path:** a test that certifies a mechanism other than the Clenshaw–Curtis rule (the chase stop, the
  trust yardstick, the signed node sum, the round-off exit's premise, the window's stop, the rate rules, the slow-leaf
  trust test) on a construction made of 07c's rule, or that pins the hex of an older module or variant, runs its
  commit-side call inside `cc_rule_07c()`, its assertions unchanged. Where it compares with a parent or variant it
  loads, only the commit's call is patched. The path is bit-identical to `ca1d8cfa` (Verification 3), so the test
  still certifies the mechanism; the new code's numbers on the same call are given beside it.
Every changed test's docstring gains a paragraph beginning "Since prompts/levin-phase-floor/07d-…".

**`test_levin_phase_variation.py`** (§1.2's list):
1. Tests 2 and 3 (lines 169, 171, 202, 203 of the tree) compare 07a's variation $V$ and 07's estimate with $6\pi$:
   they test 07a's variation estimate at the number $6\pi$, not the gate, so they now read `SIX_PI_07A = 6.0 * math.pi`,
   a literal with a comment saying why. Both still pass on the new code: test 2's $V = 18.47$ is below $10\pi$ too, and
   test 3's bump has $V = 10\pi$ exactly over $[0, 1]$, not below the new gate, so $[0,1]$ still goes to the Levin solve
   and its halves ($5\pi$) to the rule. The module docstring names the new constant.

**`test_levin_quadrature.py`** (§1.2's list; comments only, no assertion changes):
2. Line 111 (the two-phase basis "comfortably above SIX_PI"): describes the gate; now names `CC_GATE_PHASE_VARIATION`
   and records that this file's smallest span with that basis is 36.75 rad, measured at the commit (above $10\pi$; the
   fallback is still not exercised by it).
3. Line 305 (`GRZIntegral(10)`'s assertion message, "below SIX_PI ~= 18.8 rad"): the gate; now names
   `CC_GATE_PHASE_VARIATION` ≈ 31.4 rad. The assertion (every region a fallback region) is unchanged and passes.
4. Line 314 (06c's comment on `GRZIntegral(100)`, "below the SIX_PI gate (102 leaves …)"): a measurement at 6π; now "the
   gate's 6 pi of the time", with 07d's 10 leaves added.
5. Line 747 ("phase span >> SIX_PI"): the gate; now `CC_GATE_PHASE_VARIATION`.

**`test_levin_chase_stop.py`** (07c's module; P2 for all but (f1), which makes no Clenshaw–Curtis solve and is
unchanged):
6. `_b_call()` (feeding (b), (c1), (c2), (d), (e)) runs both its commit call and its parent path (stop limit infinite)
   inside `cc_rule_07c()`; `_nu_B()`'s three leaf solves too, since they are compared bit for bit with the 07c-path
   regions; (c3) and (f2) run their call inside it. Why: they certify 07c's stop, unchanged by 07d, on constructions of
   07c's rule; at the new code the chase in (b) does not arise (0 stops, 3 noise-level bisections; counts 158, 18, 158,
   0) and (f2)'s counted bisection does not occur. New code, against the clean reference: (b) converged, 26 regions,
   abserr $6.79\times10^{-13}$, error $9.1\times10^{-15}$; (c3) converged, 11 regions (32 at 07c), abserr
   $5.29\times10^{-13}$, error $8.3\times10^{-15}$; (f2) converged, 4 regions, error $8.3\times10^{-17}$. No `converged`
   change. (b)'s and (c3)'s new abserrs are below the module's `NOISE_BOUND` ($1.774\times10^{-12}$), the worst-case
   margin its honesty assertion adds (Observations 3).

**`test_levin_trust_yardstick.py`** (P2 for tests 2–5; test 1 unchanged):
7. Test 2 (`test_bit_identical_to_the_variant`): the commit's two calls per cell run inside `cc_rule_07c()`; the key
   set admits `CC_KEYS_07D` (the four counts), left out of the compared records as 07c's are; **two assertions added
   per cell** on the 07c path: `num_cc_gate_route_changes == 0` and `num_cc_noise_set == 0`. Why: it certifies the
   yardstick by bit identity with 06l's variant and 06g's parent, which carry 07c's rule.
8. Tests 3, 4, 5 (`test_trusted_on_cancelling_node_errors`, `test_levin_parent_keeps_cc_halves_out`,
   `test_levin_over_levin_far_above_noise_stays_untrusted`): `_leaf()` and `leaf_solves()` run the commit inside
   `cc_rule_07c()`. Why: their leaves are made of 07c's Clenshaw–Curtis halves; at the new code test 3's leaf is never
   made, test 4's is a floor-limited Clenshaw–Curtis leaf (r = 0.199), and test 5's is untrusted (r = 197).
   Test 2's cells at the new code: three make no Clenshaw–Curtis solve and are identical; sqrt_fallback 5 → 4 regions,
   runge_fallback 11 → 5, sinc_12b 17 → 10, noisy(A=128) 17 → 20, far(3e5) 107 → 25, each value within 0.021 of the
   sum of the two abserrs. **noisy(A=512, k=60) goes from converged to unconverged** (abserr $9.08\times10^{-13}$ →
   $2.16\times10^{-12}$ against a request of $10^{-12}$; 81 regions; counts 331, 55, 40, 0). The test has no reference;
   one was computed for the noise-free integrand (mpmath, 25 against 35 digits agreeing to $1.4\times10^{-23}$):
   honest at both codes, error $1.05\times10^{-15}$ (0.001 of abserr) at 07c and $4.99\times10^{-15}$ (0.002) at 07d.

**`test_levin_end_nodes.py`** (P1):
9. Test 4 (`test_node_term_bounds_node_error`, 43 subtests failing): `N_VALUE = 2 * N_FINE - 1` added and the true
   node error taken on the $(4N-3)$-point grid, the grid the rule's node term is now formed on. Assertions unchanged.
   The 43 failures were the grid mismatch, not the bound (e.g. "T3 level 0 leaf" compared the 47-point rule's node
   error, $2.109\times10^{-17}$, with the 93-point rule's $\phi_{\rm node}$, $2.095\times10^{-17}$). On 122 cells the
   largest true error / $\phi_{\rm node}$ is 0.992 (0.997 at the parent on its grid), every cell honest.
10. `test_supplied_theta_prime_within_eta`: θ′ compared at the $(4N-3)$-point grid's nodes (the old grid paired
    values with the wrong nodes, worst 860 u); now worst 0.998 u against the unchanged bound 4 u.

**`test_levin_node_sum.py`** (P2):
11. Tests 4, 5, 6 (`test_signed_node_sum`, `test_node_limited_stop`, `test_floor_limited_keeps_own_node_error`): the
    commit's call inside `cc_rule_07c()`; test 4's comparison with 06g's parent stays outside. Why: constructions of
    07c's rule (238 fallback leaves; a node-limited stop on 5 leaves; a floor-limited root leaf) certifying the signed
    node sum. New code: GRZ(1000) unconverged, 34 regions (parent unconverged, 238); test 5 unconverged, 1 phase-limited
    leaf, not node-limited (parent unconverged, node-limited), honest; test 6 unconverged, 2 leaves (parent
    unconverged, 1), honest. No `converged` change.

**`test_levin_cc_floor.py`** (P2 for one branch):
12. Test 6 (`test_nothing_else_moves`): the branch asserting bit identity on problems with no fallback leaf at the
    parent runs both its commit call and the in-process 06c parent (`parent_floor()`) inside `cc_rule_07c()`;
    `_parent_cc()` gained a `rule=` keyword (default as before) so the in-process parent wraps the rule in force. The
    honesty branch stays on the new code. Why: at $10\pi$ `input_validation_order_clamp` has fallback leaves, so the
    branch's premise no longer held, and the in-process parent wrapped the new rule. New code: every problem keeps the
    parent's `converged` and is honest; `input_validation_order_clamp` is converged, 6 regions, its abserr
    $1.7\times10^{-14}$ → $1.13\times10^{-8}$ (Observations 6).

**`test_levin_roundoff_exit.py`** (P2):
13. Test 4 (`test_nothing_else_moves`): both calls, with and without the premise bypass, inside `cc_rule_07c()`. Why:
    "bit-identical across the bypass" was a property of 07c's rule; at the new code GRZ(10), GRZ(100), GRZ(1000) and
    `input_validation_order_clamp` differ across it (e.g. GRZ(10) abserr $1.1\times10^{-14}$ against
    $1.55\times10^{-8}$ under the bypass). New code against the parent on every problem: `converged` unchanged, every
    one honest; regions SincIntegral 17 → 10, GRZ(10) 12 → 2, GRZ(100) 100 → 10, GRZ(1000) 238 → 34,
    `input_validation_order_clamp` 1 → 6, `stationary_phase` 513 → 231.
14. `test_exit_against_its_premise_fallback_branch`: the body inside `cc_rule_07c()`. Why: (a) and (b) are
    constructions of 07c's rule (2 and 4 fallback regions); at the new code each is one leaf at depth 0. New code: (a)
    converged, honest; (b) unconverged, honest (both as at the parent).

**`test_levin_rate_rules.py`** (07b's module):
15. (b) `test_b_leaf_beside_a_window`, P2 for its "rule refusing nothing" call only (it pins 07a's hex): inside
    `cc_rule_07c()`. The main call is unchanged: converged, 16 regions, honest at 0.00444. At the new code the
    refuse-nothing call is still 7.62 times its abserr from the reference, the carrier present.
16. (d) `test_d_refused_at_depth_max`, P2 for the parent hex, P1 for the last assertion: the parent-path call inside
    `cc_rule_07c()`; the "same declaration with the rule refusing nothing" assertion now compares with a new-code call
    refusing nothing (asserted converged), whose abserr equals the main call's, `0x1.8075b9a053779p-33` (07c's
    `…aba2113acp-33`). Unconverged at both codes, 2 untrusted leaves.
17. (e2) `test_e2_clenshaw_curtis_leaves_untested`, P1 and P2 as two subtests: the non-hex assertions (rule never
    called, both counts 0, every leaf direct, the trusted wide leaf [0, 3]) at the new code and on the 07c path; the
    parent hex on the 07c path only. New code: 2 regions (6), converged at both.

**`test_levin_stationary.py`:**
18. Test 10b (`test_10b_untrusted_leaves_at_noise_stop`), P2, the call inside `cc_rule_07c()`. Why: it certifies the
    window's stop at the integrand's noise, a construction of 07c's rule; at the new code the noise term declares the
    noise, the window does not stop (count 4), and the call converges in 70 regions (145 at 07c), abserr
    $3.58\times10^{-14}$ ($1.435\times10^{-12}$). Honest against the unquantised closed form ($9.4\times10^{-16}$, 0.026
    of abserr), but below the quantisation's bound $2^{-40}$ that its honesty assertion adds (Observations 3).
19. Test 14b (`test_14b_unresolved`), P1 (§3 (e)'s concern): `resasc` recomputed on the $(4N-3)$-point grid; the peak
    moved from node 13 of the $(2N-1)$-point grid, width $10^{-3}$, to node 13 (odd) of the $(8N-7)$-point grid, width
    $5\times10^{-3}$, so the returned rule misses it while the estimate sees it. At the old peak the noise term reads the
    peak as a plateau and abserr exceeds resasc (1.70×), so the case no longer showed the factor 200 at work. New: the
    smooth leaf resolved (200 abserr $7.0\times10^{-13}$ of resasc), the peak unresolved (200 abserr/resasc 120,
    abserr/resasc 0.60).
20. Test 14d (`test_14d_value_test_against_the_request`), P1: `stopped_after_split` 22 → 49 and `num_regions` 32 → 55,
    old values in comments; the rest unchanged. Unconverged and honest at both codes (0.0206 and 0.0126 of abserr).
    Tests 13 (b) and (c), which route on $V$ near $6\pi$, test the location and pass unchanged: it reads no threshold.

**`test_levin_leaf_values.py`** (P2):
21. `test_slow_leaf_untrusted_and_refined`: the commit's call and the `trust_test()` loop inside `cc_rule_07c()`, the
    06g parent outside. Why: 06g's slow leaf ($r = 0.9107$) is formed from 07c's rule; at the new code its halves go to
    the rule and $r = 1.028$. New code: converged, 10 regions (17), error $1.4\times10^{-15}$.
22. `test_noise_leaf_trusted`: the call inside `cc_rule_07c()` (at the new code no region has $1/4 \le r < 1$ with
    $\delta_1$ within its floor; 3 at the parent).

**`test_levin_global_budget.py`:**
23. Test 12b (`test_trust_check_before_resolution`), P1 and P2: at the new code converged, honest, every region trusted
    with $r < 1$, and the phase-limited count 0 (was 1); the original assertions, the count 1 among them, on the 07c path.

No other test changed. Calls whose `converged` changes, parent → commit, among the existing tests' calls: only item 8's
noisy(A=512) (converged → unconverged, honest at both).

### Records (`docs/levin-phase-floor/07d/code/`)

- `compare_v93t10_07d.py`, `out/compare_v93t10_07d.{txt,json}`: the commit against V93T10 and the parent on 35 driver
  calls and 14 single solves, and 07c's code path (`cc_rule_07c()`) against the parent.
- `breakages_07d.py`, `out/breakages_summary.txt`, `out/breakages/`.
- `lg_draws_07d.py` (07c's harness copied, changed where marked "prompt 07d": the four counts recorded, V93T10's read
  from its module dict `_A2_C`, and left out of the result digest; three trees, the parent, the commit and V93T10; the
  report by whether the fix acts, the converged changes listed with 07a's three calls and 07c's 26 named),
  `out/parent/`, `out/commit/`, `out/V93T10/`, `out/lg_draws_report.{txt,json}`.
- Each script is `black`-formatted before its recorded run, and its outputs record its SHA-256; no `CLAUDE.md` change
  is needed.

## Predictions and verdicts

### Part B's acceptance (§7 item 2)

| Rule | Number | Verdict |
|---|---|---|
| §1 as amended | §1.1–§1.5; equal to V93T10 with equal counts on 35 driver calls, 14 single solves and 4,320 draw calls | holds |
| every test of §3 passing | the seven roots (Verification 1) | holds |
| every breakage caught | (i)–(vi), each by the test §3 names (Verification 2) | holds |
| every changed existing assertion listed | 30 tests in 11 modules, and comments in a twelfth (above) | holds |
| the seven roots rising only by the tests added | AdaptiveLevin +10 = tests added; the other six equal | holds |
| the LiouvilleGreen draws with no new failure | 0 of 80 units newly failing; 42 of 42 untouched calls bit-identical | holds |

### §5's and §6's predictions, copied before they run — not yet scored (Part C)

*Copied word for word from the prompt, §5 and §6, their headings demoted two levels.*

#### 5. Rehearsal R33 — on the Mac Studio, after the code commit is pushed

As 07c §5, with:
- records under `var/levin-phase-floor-07d/rehearsal/`;
- slug `r33-07d`, `--prompt 07d`, `--job-name levin-phase-floor-07d`, and the fingerprint `1b332ffa…`.

**The parent rehearsal is R32** (`levin-phase-floor-07c-r32-07c-20261119T140417`,
`var/datastores/levin-phase-floor-07c-r32*`, kept). It was built at `cc3368ce`, whose code is
`67b5af74`'s.
1. **S0′ — R32 is the parent.** `git diff --stat 67b5af74 <code commit's parent> -- . ':!docs'
   ':!prompts'` lists nothing the build imports. **Holds** if so; if not, the agent stops and asks.
2. **The lock:** `acquire`, `set-pid` at the launch, and `release` after the readers, each a shell
   command of its own.
3. **R33 against R32,** by `tools.store_value_diff` with `--json` and 05's `classify_non_qsi.py` (job
   names normalised in a copy):
   - **outside `QuadSourceIntegral`,** every value table identical, every other difference of the four
     volatile kinds, and no row in one store only. If §9 changes an integrand provider, it states what
     moves here instead;
   - **inside it,** every moved row tabulated, with the rows whose `total_converged` changes in each
     direction.
4. **S3 — consistency.** Every row with finite `total_abserr` in both has
   $|{\rm total}_{33} - {\rm total}_{32}| \le {\rm total\_abserr}_{32} + {\rm total\_abserr}_{33}$, or is
   one §9 predicts to move further, listed. A row whose new declaration is smaller and fails this is
   reported with its calls' route changes and estimates.
5. **S1, S2 and S4** are re-scored on R33 as in 07c §5.
6. **The readers** run on R33 and exit 0, and the store is byte-identical before and after. **The lock**
   is released, and `ray-processes` lists nothing. **R32 and R33 are kept.**

#### 6. The census — on the Mac Studio, Ray-free, on A3 v2's scratch copy

07c's census harness (`docs/levin-phase-floor/07c/census/scripts/`) is copied, changed where marked
"prompt 07d", and re-run at the code commit. The "before" is 07c's census
(`levin-phase-floor-07c-census-20261119T201419`, checkpoint `33d94ce2…`). Diagnostics are as §9 sets
them, and record on every call whether the change acted, and where.

**Gate Z0, before the run:**
- **The parent's code is 07c's:** as S0′.
- **The harness reproduces 07c's census at the parent,** bit for bit, on 06k's 100 K0 units: one
  registered run, slug `k0`.
- **The instrument changes nothing:** a unit where the change acts and one where it does not, at the new
  code, with and without it, are bit-identical.
- **The new code is deterministic:** two runs of one unit where the change acts are bit-identical.
- **The projection** comes from K0 at the new code. Beyond 48 hours is a stop, with what would be cut.

**Predictions, fixed before the run** (README §5 rule 3), copied unchanged into `state/predictions.md`
with §9's additions:
- **Z1 — nothing else moves.** Every call in which the change does not act (§9 names the counts) equals
  07c's call bit for bit in value, abserr, `converged`, `num_regions` and maximum depth. Every row all of
  whose calls are such equals 07c's in `total` and `total_abserr`. **Holds** if true at both rtols.
- **Z2 — no Levin leaf is returned across a stationary point** (07a's W2).
- **Z3 — every phase with something to locate is located** (07a's W3), at the threshold Rule A reads.
- **Z4 — honest where it is referenced.** Every call referenced in 07b (U4's 190), in 07c's Part A (R4,
  R5 and R2-28) and in this prompt's Part A ((Rt) and (Ra)) is scored from the census against its
  reference by 07's rule. **Holds** if every one is honest or unconverged. R2-28 is reported against its
  own issue, as §9 predicts it.
- **Z5 — the gate is consistent, and the guard is a backstop** (07a's W5), at the new threshold.
- **Z6 — 06b's 24 are honest,** against $S_{10}$ by 06b's rule, or unconverged.
- **Z7 — the pairs:** $r_g$ over all 2,484 pairs. Every pair has $r_g \le 1$, or a member unconverged.
- **Z8 — the code is the chosen variant:** every census call Part A replayed equals the variant's replay
  record bit for bit in value, abserr, `converged`, regions and maximum depth.

**Descriptive, not scored:**
- where the change acts, by class, band, $k$ and rtol;
- regions whose route changed, in each direction;
- `converged` changes against 07c's and against 07b's, in each direction;
- rows at depth 20;
- the abserr ratio against 07c's;
- values moved past the sum of the two codes' abserrs (**the sum**, not each separately);
- window stops and chase stops against 07c's;
- regions and cost against 07c's.

### §9.4.5's additions to §5's and §6's predictions, copied before they run — not yet scored (Part C)

*Copied word for word from the prompt, §9.4.5.*

#### 9.4.5 Additions to §5's and §6's predictions

- **Z1** counts a call untouched if `num_cc_solves` is 0. It compares value, abserr, `converged`,
  `num_regions` and the maximum depth. On Part A′'s 4,220 replays, 595 are untouched and every one is
  bit-identical to the tree.
- **Z4, on the user's ruling.** R2-28 is predicted converged and dishonest at 1.10 of its abserr at
  both rtols, as its census calls `c-1e-7-0-13757-5` and `c-1e-8-0-13757-5`. Its error is the
  blind spot's, which is 08's. **Z4 holds** if every other referenced call is honest or unconverged.
  `R:a:W2-0-12977-5` is predicted honest at 0.0498. R2-28 is reported with its ratio against
  `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`.
- **Z5** is scored at `CC_GATE_PHASE_VARIATION`. **Z3** is unchanged: Rule A reads no threshold.
- **Z6 and Z7 are predicted to hold.** No call Part A′ replayed is newly converged and dishonest under
  V93T10. The calls not replayed rest on that.
- **Z8 — the code is V93T10.** Every census call that Part A′ replayed under V93T10 (4,205 distinct
  calls; 4,220 records at both rtols) equals its replay record bit for bit in value, abserr,
  `converged`, regions and maximum depth. **Holds** if all do.
- **§5, R33 against R32.**
  - **Outside `QuadSourceIntegral`,** nothing moves (no provider changes).
  - **Inside it,** every row with a call that makes a Clenshaw–Curtis solve may move.
  - **S3** is scored as written. A row past its bound is reported with its calls' three counts.
- **Descriptive, added:**
  - the three counts by class, band, $k$ and rtol;
  - route changes in each direction (only Levin → Clenshaw–Curtis is possible);
  - `converged` changes against 07c's in each direction, with the calls listed;
  - chase stops, stopped leaves and their declarations, against 07c's;
  - window stops against 07c's.

**Part B's review** replays these calls from copies of their captures at the code commit, each equal
to V93T10's replay record in `float.hex`:

| call | why | value | abserr | regions | depth | converged |
|---|---|---|---|---|---|---|
| R2-28 (`c-1e-7-0-13757-5`) | the blind spot | `-0x1.654fbbd97572cp-96` | `0x1.1c6301b316e32p-122` | 92 | 12 | yes |
| `R:a:W2-0-12977-5` | route-changed; the call $12\pi$ broke | `-0x1.f3e1629c3c030p-80` | `0x1.d4c8e49cd7d44p-104` | 30 | 8 | yes |
| `d:h-1e-7-0-12851\|a20` | (Ra), route-changed | `0x1.a32bb1c43505ep-39` | `0x1.9e1a8b9a9eda6p-76` | 7 | 3 | yes |
| `d:h-1e-7-0-12661\|a11` | untouched, and equal to 07c's census | `0x1.e15ce4f5719b9p-46` | `0x1.4bd325169a900p-82` | 8 | 3 | yes |

The second and third are also scored against their references.

## Deviations from the prompt

1. **`IMPLEMENTATION CHOICE`** — the names §1 leaves to the agent: `_cc_own_noise`, `_cc_chebyshev_coefficients`,
   `_cc_coefficient_cosines` and `_cc_standard_chop` for the variant's `_a2_s_own`, `_a2_coeffs` and
   `_a2_standard_chop`; the dict keys `cc_noise_set`, `cc_num_resampled` and `cc_gate_route_changed` through which a
   solve reports to `_adaptive_levin`'s counts; `cc_rule_07c()` and `load_parent_07d()` in the test module. The
   coefficient sums are formed as the variant forms them, row by row, the rows' cosines cached by $n$; `standardChop`'s
   `max(int(np.argmin(cc)) + 1 - 1, 1)` is written `max(int(np.argmin(cc)), 1)`, the same integer.
2. **`IMPLEMENTATION CHOICE`** — a fourth count, `num_cc_resampled`. §1.1 says a span whose grids do not nest is
   "resampled and counted" (the variant's `num_a2_resampled`), and §1.4 lists three counts. The count is kept, beside
   the three, so that §1.1's count exists; it is 0 on every call run here, as in all of Part A′'s replays. The resampled
   branch is the variant's: it samples the finer grid afresh and, as the variant does, still hands the
   $(2N-1)$-point grid's θ′ to the $(4N-3)$-point node term (Observations 5).
3. **`IMPLEMENTATION CHOICE`** — the counts are carried by the solve's dict and summed in `_adaptive_levin`'s `_solve`,
   for every solve whose dict is `is_direct`, in place of the variant's module counter. Every Clenshaw–Curtis solve
   of a call goes through `_solve` (one per call to `_adaptive_levin_subregion_cc`, which (f) checks). The variant also
   counted the re-solves `_write_progress_data` makes under `emit_diagnostics=True`, which production never sets and
   which change no value; the commit does not count them.
4. **`IMPLEMENTATION CHOICE`** — the existing tests that certify mechanisms other than the rule on constructions of
   07c's rule run their commit-side calls on 07c's code path, `cc_rule_07c()` (the parent's
   `_adaptive_levin_subregion_cc` patched in and the gate at $6\pi$), their assertions unchanged, as 07c's tests ran the
   parent's path by patching `_LEVIN_CHASE_STOP_LIMIT`; the path is checked bit-identical to the parent's module on all
   35 compared calls. §3 says each changed assertion is listed with why; it does not say how. The alternative,
   re-pinning every number to the new code, would have turned those tests into records of 07d's numbers, certifying
   nothing about the mechanisms, whose constructions mostly no longer arise at the new code. The new code's numbers on
   each such call are in the list above.
5. **`IMPLEMENTATION CHOICE`** — the existing-test changes were made by three forked agents of this session, one per
   group of modules, under one written policy (P1/P2 above), each module run and its numbers measured by the fork; the
   agent reviewed the diffs, re-ran the seven roots, and added a blank line to one docstring (test 14d).
6. **`IMPLEMENTATION CHOICE`** — the non-finite checks. The variant checks $f$ and θ′ only on the $(2N-1)$-point grid,
   as the tree does; the commit also raises the tree's `ValueError` (with its warning) on a non-finite $f$ sample of
   the $(4N-3)$- or $(8N-7)$-point grid or a non-finite θ′ on the $(4N-3)$-point grid, where the variant would return
   a non-finite value or declaration. No finite input is affected.
7. **`IMPLEMENTATION CHOICE`** — (a)'s "derivative jump" is two cases: a kink, which tells ${\rm CC}_{4N-3}$ from
   ${\rm CC}_{2N-1}$ (breakage (iv)); and a tent at an odd node of the $(8N-7)$-point grid, which neither
   ${\rm CC}_{2N-1}$ nor ${\rm CC}_{4N-3}$ samples, the only shape on which the restored pair understates (breakage
   (iii)): on the kink $|{\rm CC}_{4N-3} - {\rm CC}_{2N-1}|$ overstates ${\rm CC}_{4N-3}$'s error, so it cannot catch
   (iii). The tent stands for the error ${\rm CC}_{2N-1}$ and ${\rm CC}_{4N-3}$ share, which Part A′ found on 19 leaves.
8. **`IMPLEMENTATION CHOICE`** — (a)'s noise case scores against the noise-free integral with the noise's shift in the
   returned value, and checks that shift against the stated bound $\eta\,(b - a)$ separately. Adding the worst-case
   bound to the true error, as 07c's module does with its `NOISE_BOUND`, would compare the declaration with a number
   ($10^{-9}$) the rule's answer is not off by ($10^{-12}$).
9. **`IMPLEMENTATION CHOICE`** — (b)'s "exactly $\kappa s_{\rm own}$" is tested by comparison with the same solve at
   $\kappa = 0$ (patched), with $s_{\rm own}$ recorded from `_cc_own_noise` through its module attribute and $\kappa$ the
   literal 4 of §1.2, so that breakage (i) fails it. (b)'s band is $[0.5, 2]$, with its basis in the module.
10. **`STRUCTURALLY REQUIRED`** — the breakages are reverted by writing the module's original bytes back, not by
    `git checkout -- <file>`, which would have restored `ca1d8cfa`'s module and discarded the change under test; after
    each the module's SHA-256 (`90e2cd3a…`) and `git status --short` are checked equal to their values at the start.
11. **`IMPLEMENTATION CHOICE`** — records beside the draws' harness: the comparison with V93T10 and the parent, and the
    breakages, as 07c kept them.
12. **`IMPLEMENTATION CHOICE`** — §1.5's list is extended to every comment that names the fallback's estimate, its grid
    or the gate (item 7 of §1 above), as §1 item 6 asks; "nested pair" is kept where it describes the rule generically.

The review replays of §9.4.5 (R2-28, `R:a:W2-0-12977-5`, `d:h-1e-7-0-12851|a20`, `d:h-1e-7-0-12661|a11`) need their
captures, which are on the Mac Studio; they are the orchestrator's, as 07c's were.

## Verification performed

1. **The seven roots at the commit, serially** (the commit's working tree; `levin_quadrature.py` SHA-256 `90e2cd3a…`):

| root | baseline (dispatch SHA) | at the commit |
|---|---|---|
| AdaptiveLevin | 141 OK | 151 OK (+10, the tests added) |
| ComputeTargets | 781, 1 failure (the wall-clock flake) | 781 OK (the flake did not fire) |
| CosmologyModels | 39 OK | 39 OK |
| LiouvilleGreen | 156 OK, skipped 1 | 156 OK, skipped 1 |
| ObjectFactories | 280 OK | 280 OK |
| RunDrivers | 127 OK | 127 OK |
| tools | 64 OK | 64 OK |

   Only the log and the board changed after that.

2. **The breakages** (`breakages_07d.py`, `out/breakages_summary.txt`, `out/breakages/`), each applied as text
   replacements, `test_levin_cc_estimate` run, the module's bytes written back (SHA-256 `90e2cd3a…` and
   `git status --short` as at the start, after each):

| breakage | caught by (tests failing) | named in §3 |
|---|---|---|
| (i) $\kappa = 0$ | (a) kink at both orders, noise at N = 16; (b1), (b2) at $\eta = 10^{-9}$, (b3) all twelve; (f) at $\eta = 10^{-13}$ | (a)'s noise case or (b) |
| (ii) noise term in `abserr_direct` only | (b3), all twelve | (b) |
| (iii) the pair $|{\rm CC}_{4N-3} - {\rm CC}_{2N-1}|$ as the estimate | (a) tent at both orders; also (c2) at $9.99\pi$ | (a)'s jump case |
| (iv) ${\rm CC}_{2N-1}$ returned | (a) kink and noise at both orders; also (c2) at $9.99\pi$, (e) at $\eta = 10^{-13}$ | (a) |
| (v) the gate at $6\pi$ | (c1), (c2) at $8\pi$ and $9.99\pi$; also (f) at $\eta = 10^{-13}$ | (c) |
| (vi) the window's count fed $|{\rm CC}_{2N-1} - {\rm CC}_N|$ and the $(2N-1)$-point `resasc` | (e) at both $\eta$ | (e) |

   (vi) puts the $(2N-1)$-point `resasc` in the solve's dict and the old pair in a key of its own, which the count
   reads from the parent's halves' solves. A first run of the script applied (vi) through a leaf attribute that is
   `None` outside `build_p_sample`, and (e) and (f) raised rather than failed; the script was corrected and the
   recorded run is the second, all six re-run.

3. **The comparison with V93T10** (`compare_v93t10_07d.py`): 35 driver calls (the new module's (c2) three, (c3), (d),
   (e)/(f) two; 07c's chase calls (b), (c3), (f1), (f2); 07b's rate-rule calls (b)–(e2); the nine yardstick cells; the
   seven leaf-value cells; the round-off exit's test 1; the global budget's tests 1 and 3): **35 of 35 identical to
   V93T10** in every result key but `elapsed` and the counts and in every region field by field, with V93T10's counts
   (`num_a2_cc93`, `num_a2_route_changed`, `num_a2_resampled`) equal to the commit's; the fix acts in 22; **the 13 where
   it does not are identical to the parent**; **07c's code path (`cc_rule_07c()`) identical to the parent on 35 of
   35**. One `converged` change, the yardstick's noisy(A=512) cell (above). 14 single Clenshaw–Curtis solves of (a) and
   (b), at both orders: every key of the commit's dict but the three 07d flags identical to V93T10's
   `_adaptive_levin_subregion_cc`. The four review calls of §9.4.5 need captures on the Mac Studio, and are the
   orchestrator's.

4. **The LiouvilleGreen draws:** `lg_draws_07d.py` over seeds 0–19, the four default tests of
   `test_3bessel_analytic.py`, 80 units under each of the three trees, `--jobs 6` (`out/lg_draws_report.txt`):
   - test outcomes, parent → commit and parent → V93T10: pass → pass 80, **newly failing 0**;
   - 4,320 Levin calls paired, none unpaired. **The fix does not act in 42: all bit-identical to the parent.** It acts
     in 4,278 (114,871 Clenshaw–Curtis solves; 10,804 gate route changes in 4,242 calls; the noise term sets 26,107
     solves in 4,256 calls; 0 resampled); every one moves; `converged` (parent, commit): (True, True) 3,686,
     (False, False) 484, **(True, False) 73, (False, True) 35** (Observations 4; every one listed in the report);
     abserr commit/parent min $3.3\times10^{-7}$, median 0.199, max $7.3\times10^3$; regions 140,896 → 96,191; no call at
     depth 20 under either; chase stops 4,819 → 4,005;
   - 07a's three calls: seed 3 `test_YJJ` call 4 and seed 8 `test_JJJ` call 4 unconverged at both; seed 17 `test_JJJ`
     call 11 unconverged → converged. 07c's 26: unconverged at the parent, **converged at the commit, all 26**;
   - **V93T10 against the commit: 4,320 of 4,320 identical**, counts equal;
   - the three-Bessel results where the fix acts (1,080): honest 654 → 547, converged 857 → 884, converged and
     dishonest 422 → 533 (Observations 2); none where it does not act;
   - wall summed over units: parent 1,180.1 s, commit 964.8 s, V93T10 1,078.8 s (not comparable run to run: the laptop
     carried other work).

5. **black** on every Python file changed or added; `--check` clean on `AdaptiveLevin/` and
   `docs/levin-phase-floor/07d/code/`. `git log --oneline ca1d8cfa..HEAD` empty before staging; `git status --short`
   lists only the dispatch's paths.

## Observations not acted on

1. **On a kink, $|{\rm CC}_{8N-7} - {\rm CC}_{4N-3}|$ alone understates ${\rm CC}_{4N-3}$'s error, and the noise term
   carries the declaration.** (a)'s kink $|x - 0.37|\sin 3x$ at $N = 24$: true error $1.06\times10^{-5}$, the pair alone
   $6.07\times10^{-6}$ (0.57), the declaration $1.41\times10^{-4}$; at $c = 0.618$ the pair is 0.78 of the error, and at
   $N = 16$, $c = 0.37$, 0.79. Where the error falls as $h^2$ the pair is about $3/4$ of it. The declaration bounds the
   error because `standardChop` finds no plateau in the slowly decaying coefficients and the last eight's rms enters as
   "noise". Part A′ found pair93 understating on no settled leaf of production's integrands, whose spline knots jump in
   a higher derivative; a jump in a value or a first derivative inside a production leaf would rest on the same
   accident. Not acted on: §1 is fixed.
2. **The three-Bessel results' honesty falls in the LiouvilleGreen draws, with their errors unchanged.** Over the 1,080
   results the fix acts in: honest 654 → 547, converged 857 → 884, converged and dishonest 422 → 533, the worst
   $|v - {\rm analytic}|/{\rm abserr}$ $4.9\times10^6$ → $2.1\times10^9$. 119 results become dishonest (all converged;
   114 of them `test_YJJ_log_singularity`, 117 `quad_YJJ`) and 12 honest. On the 119 the error against the analytic
   value is the parent's to within 0.998–1.006; their abserr fell to a median 0.0012 of the parent's (at most 0.86). So
   the value did not get worse: the Levin calls' declarations shrank (median 0.199 over all acted calls), and an error
   of the result that the Levin calls do not carry, which the larger declarations covered by accident, is now exposed.
   Where that error comes from (the evaluator's other parts, or an error the Levin calls share) was not measured. Not a
   §8 stop: no test fails, and the code equals V93T10.
3. **Worst-case noise margins in two existing tests no longer fit under the new declarations.** 07c's
   `test_levin_chase_stop` adds `NOISE_BOUND` ($1.774\times10^{-12}$) to the true error, and `test_levin_stationary`
   10b adds the quantisation's $2^{-40}$; at the new code (b), (c3) and 10b declare $6.8\times10^{-13}$,
   $5.3\times10^{-13}$ and $3.6\times10^{-14}$, below those margins, while their errors against the clean references
   are 0.013, 0.016 and 0.026 of abserr. The margins bound the noise's shift of the integral; whether each call is
   honest against its noisy integrand's own integral is not measured. Those tests run on 07c's path (P2).
4. **`converged` in the LiouvilleGreen draws:** 108 calls change, 73 converged → unconverged and 35 unconverged →
   converged. The 73 are all at rtol $10^{-10}$, each a budget miss (abserr 1.009–4.82 times its request, median 1.19;
   abserr 1.07–9.5 times the parent's), no untrusted leaf, maximum depth 7. Of the 35, 26 are 07c's 26 (all converged
   again) and one is 07a's seed 17 `test_JJJ` call 11; 07a's other two stay unconverged. Regions 140,896 → 96,191;
   chase stops 4,819 → 4,005, stopped leaves 38,080 → 28,084; no call at depth 20 under either.
5. **The resampled branch** (grids that do not nest, which no span has been found to have) is the variant's: it samples
   $f$ and the basis afresh on the finer grid but still takes the $(2N-1)$-point grid's θ′ as the even nodes of the
   $(4N-3)$-point grid's θ′. Kept for bit identity with V93T10; unreachable on every call run.
6. **A declaration can rise by orders of magnitude.** `input_validation_order_clamp` (test_levin_quadrature) goes from
   one Levin region at abserr $1.7\times10^{-14}$ to six fallback leaves at $1.13\times10^{-8}$, converged and honest
   (error $8.9\times10^{-16}$), the noise term set on 6 solves; in the draws the abserr ratio reaches $7.3\times10^3$.
   The noise term reads a slowly decaying coefficient tail as noise (as in item 1), where an interpolant has not
   converged; this is overstatement, cost and the budget, not honesty.
7. **The census harness reads `SIX_PI`.** 07c's `docs/levin-phase-floor/07c/census/scripts/worker.py` line 2510
   (`SIX_07A = float(LQ.SIX_PI)`) reads a name the module no longer has; Part C's copy must read
   `CC_GATE_PHASE_VARIATION` or the literal, as it intends ("prompt 07d").
8. **Repeated phase evaluations.** Where no `theta_deriv` is supplied and `theta_mod_2pi` is, θ′ on the
   $(2N-1)$-point grid evaluates the raw phase at its $2N-1$ nodes and θ′ on the $(4N-3)$-point grid evaluates it again
   at all $4N-3$, the $2N-1$ shared nodes twice. Kept for bit identity; `QuadSourceIntegral` supplies `theta_deriv`.

## State handed on

- The code commit (not pushed). Part C (§5 R33, §6 the census) runs on the Mac Studio after it is pushed; §9.4.5's
  review replays are the orchestrator's.
- No issue moves in this commit (§4); `docs/OPEN_ISSUES.md` is not touched.
- The scratch worktrees are removed and pruned; nothing is running.

## Part C: the Mac Studio record (appended by the orchestrator, 2026-11-30)

Part C ran from 2026-11-25 to 2026-11-30 on the Mac Studio (`mps026298`), through an orchestrator session there, from
the worktree `SecondaryGWKit-lpf07d-80804e7` at Part C's dispatch SHA `80804e75`, whose code is the code commit
`2e6fee05`'s (the orchestrator note's §C.5). The Mac Studio orchestrator dispatched a rehearsal agent (R33), then a
census agent, and held them at the note's planned stops 1, 2 and 3. It checked each stop with readers of its own, then
reviewed Part C in the note's §C.2 checks, **all passing**. After the review, on the user's word, it took references for
the seven census calls that moved past the sum of the two codes' abserrs (refs7), and then diagnosed, leaf by leaf, the
five on which 07d understates (diag5). The records are in `docs/levin-phase-floor/07d/`:
- `rehearsal/` and `census/`: each agent's log, verification, issues, scripts and outputs;
- `review/`: the Mac Studio orchestrator's stop records, scripts and hashes, its review (`review/review.md`, with the
  refs7 addendum) and its own scorer for refs7 (`review/refs7/`);
- `refs7/` and `diag5/`: each agent's log, scripts and outputs; `diag5/orchestrator_check/` is the Mac Studio
  orchestrator's own check of diag5;
- `laptop_rechecks/`: the laptop orchestrator's re-checks at §C.4 and its copy-back lists.

The four agents' logs are appended below as written on the Mac Studio, refs7's and diag5's with their headings moved
down one level; Part A's and Part A′'s logs follow them, also moved down one level. What stays on the Mac Studio is in
`07d/KEPT_ON_MAC_STUDIO.md`. `VERIFICATION.md` §7d is the summary.

**The verdicts on the predictions** (§5 as 07c §5; §6; §9.4.5 and §9.4.7):

| | Verdict | Numbers |
|---|---|---|
| Part B's review (§9.4.5) | **holds** | R2-28, `R:a:W2-0-12977-5`, `d:h-1e-7-0-12851\|a20` and `d:h-1e-7-0-12661\|a11` replayed at `2e6fee05` from hashed copies of their captures, each equal to V93T10's replay record in `float.hex`, counts included (Decisions, **07d Part B lands**) |
| §5, S0′ | **holds** | `git diff --stat 67b5af74 ca1d8cfa -- . ':!docs' ':!prompts'` lists `CLAUDE.md` alone; R32 is the parent |
| §5, the fingerprint | **holds** | R33 `levin-phase-floor-07d-r33-07d-20261125T024452` gives `1b332ffa…`, re-taken read-only; R33's files hash the same before and after |
| §5, the lock | **holds** | acquired 02:44:31Z, `set-pid` at R33's launch and at the replay's, released 09:39:23Z after `ray-processes` listed nothing; each command its own shell |
| §5, R33 against R32 | **holds, and tabulated** | outside `QuadSourceIntegral` 360,462 value-table rows identical, 0 unclassified differences; inside it 659 of 864 rows moved (every row with a Levin call), `total_converged` 862 → 864 (07c's two unconverged rows), none lost; regions 144,531 → 121,084; rows at depth 20, 5 → 0 |
| §5, S3 | **holds** | 0 violations in 864 rows, scored exactly; the largest $\|t_{33}-t_{32}\|/(e_{32}+e_{33})$ 0.0369; of the 229 rows whose declaration fell, none fails; group records 0 past $e_{32}+e_{33}$ (largest 0.737) |
| §5, S1, S2, S4 | **hold** | S1 12 of 12 located and honest, worst 0.0586 (w06); S2 0.0186 and 0.167; S4 4 of 4 located, guarding nothing, honest at $2.2\times10^{-5}$–$4.7\times10^{-4}$ |
| §5, the replay and the readers | **hold** | 13,177 of 13,177 Levin records (3,105 group, 10,072 analytic) and 864 of 864 row totals reproduce R33 bit for bit; 6 of 6 readers exit 0, R33 unchanged; R32 and R33 kept |
| §6, Gate Z0 | **holds, on the user's reading of (3)** | the parent's code is 07c's; 100 of 100 K0 units (2,110 calls) at the parent equal 07c's census; the instrument changes nothing (`h-1e-7-0-12851`, where the change acts, and `h-1e-7-2-1634`, the K0 unit with the most untouched calls: no unit with a Levin call is untouched in every call; the census agent's deviation 4); the code is deterministic |
| §9.4.4, the projection | **holds** | central 81,345 s, 86,663 s at the highest margin, within 48 h; measured 79,457 s (0.977) |
| §6, Z1 | **holds** | 67,497 untouched calls equal 07c's in hex value, abserr, `converged`, `num_regions` and maximum depth; 4,430 units untouched in every call, none with a Levin call, equal in both totals |
| §6, Z2 | **holds** | 0 returned Levin leaves hold a sign change; 3,122 calls with one, all at Clenshaw–Curtis leaves |
| §6, Z3 | **holds** | 0 violations; 784 skipped phases, all `zero_rate` |
| §6 and §9.4.5, Z4 | **holds, as §9.4.5 predicted** | 432 scorings on 426 calls (07b's U4 190; 07c Part A's R4, R5 and R2-28 122; Part A's (Rt) and (Ra) 120). Converged and dishonest: only R2-28, 1.1001226 at `1e-7` and 1.1001241 at `1e-8`, reported against `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`. Unconverged: `c-1e-8-3-13490-2` (0.0035). Largest other converged ratio 0.964 (`R2-08~o`; 07c 0.805). (Rt)/(Ra) 120 of 120 honest, largest 0.888. `R:a:W2-0-12977-5` honest at 0.0498, as predicted |
| §6, Z5 | **holds at $10\pi$** | 0 Clenshaw–Curtis solves with a Levin half, 0 unforced partitions, 0 guarded regions; 16,340 forced partitions (07c 18,238) |
| §6 and §9.4.5, Z6 | **holds** | 24 of 24 converged and honest against $S_{10}$, the largest 0.964 (`b-1e-7-3-37351` #1; 07c 0.828) |
| §6 and §9.4.5, Z7 | **holds** | $r_g \le 1$ on all 2,484 pairs, the largest 0.433 (07c 0.467) |
| §9.4.5, Z8 | **holds** | 4,219 replay records over 4,204 census calls equal the census in all five outputs; `R:r31` names a rehearsal call and is set aside |
| §9.4.5, "the calls not replayed rest on" Part A′'s finding that no replayed call turns converged and dishonest | **fails** | refs7: five unreferenced census calls, converged at both codes, are honest at 07c and dishonest at 07d (1.68–4.18); two are the reverse (3.79 at 07c). diag5: the cause is a trusted coarse Levin leaf whose declaration misses an error shared by its solve, halves and quarters, every Levin sub-solve bit-identical at both codes; 07d's change alters which calls expose it, not the leaf. Z4, Z6 and Z7 do not cover these calls and hold as written |

**R33.** `levin-phase-floor-07d-r33-07d-20261125T024452`, 02:44–03:12Z, fingerprint `1b332ffa…`. `QuadSourceIntegral`'s
stage took 25 m 41.4 s against R32's 11 m 19 s (2.27×) while its regions fell to 0.838. The Clenshaw–Curtis counts
(the replay; `QuadSourceIntegral` does not store them): group calls 568,477 solves, 89,036 route changes, 513,022 with the
noise term setting the declaration; analytic 78,415, 13,149 and 4,256; none resampled.

**The census.** `levin-phase-floor-07d-census-20261125T131837`, checkpoint `529ed915…`, 18,560 of 18,560 units in
79,457 s (1.84× 07c's), none over budget or in error. It is 08's "before".
- **Where the change acts:** in 221,985 of 289,482 calls (76.7 %); 13,698,101 Clenshaw–Curtis solves, the noise term
  setting the declaration on 11,610,586 (84.8 %); 2,343,980 regions in 194,400 calls changed route, all Levin →
  Clenshaw–Curtis; none resampled.
- **Convergence against 07c:** 172 group calls newly converged and 10 newly unconverged (1 at `1e-7`, 9 at `1e-8`), so
  unconverged calls 178 → 16; no analytic call changed; rows: 124 gained `total_converged`, 10 lost it. The ten
  (`review/final/newly_unconverged.md`), all unreferenced: six with every leaf floor-limited under the noise term
  (declarations on unchanged Clenshaw–Curtis intervals up 3.5–8.5×); `h-1e-8-1-11248` #4, one chase-stopped
  Clenshaw–Curtis leaf at $r = 0.99974$ (`[07c-stopped-leaf-declaration-overstates]`); three node-limited stops at
  1.0002–1.0006 of the request (`[06g-node-limited-stop-can-end-a-call-refinement-would-converge]`).
- **abserr against 07c:** acted group calls median 1.02, p99 41, maximum 57,180× (`h-1e-7-2-33388` #0); 38 calls above
  1,000×, all converged at both codes; acted analytic calls median 1.00, maximum 2,555.
- **Values:** 7 group calls moved past the sum of the two codes' abserrs (1.02–2.21×), all converged at both; refs7
  and diag5 below. 14 rows moved past 07c's `total_abserr` (at most 1.11×); none past the sum of the two codes' (at
  most 0.146), 07d declaring 6–100× more on them (`laptop_rechecks/rows_vs_sum.out`).
- **Cost:** regions 0.904 of 07c's; wall 0.977 of the central projection and 1.84× 07c's.

**refs7: references for the seven calls** (the user: *"Yes, if it's short, take references for the seven calls now."*).
`levin-phase-floor-07d-refs7-20261126T132734`, by a refs7 agent, Ray-free, 17 min 14 s against 18 min projected, 21 of 21
commands exit 0: seven captures at the code, each equal to 07d's census record bit for bit; 28 readings (split FCC and
QAWO at r1 and r2); the reference split FCC at r2, its spread at most $5.3\times10^{-6}$ of $|v_{07c} - v_{07d}|$, so all
seven decided. The agent's scorer and the Mac Studio orchestrator's own (`review/refs7/`) agree on every number:

| call | 07c | 07d | understates | regions 07c → 07d |
|---|---|---|---|---|
| `h-1e-8-3-13905` #2 and #3 | 3.785 | 0.00092 | 07c | 39 → 67 |
| `h-1e-8-0-33853` #4 | 0.00018 | **4.177** | 07d | 41 → 16 |
| `h-1e-8-0-12591` #5 | 0.105 | **2.872** | 07d | 124 → 52 |
| `h-1e-8-3-37337` #1 | 0.00033 | **2.987** | 07d | 87 → 55 |
| `h-1e-7-0-12977` #3 | 0.000027 | **2.348** | 07d | 189 → 132 |
| `h-1e-8-0-33699` #4 | 0.045 | **1.676** | 07d | 24 → 15 |

07a, 07b and 07c give the same value on all seven (bit for bit on five), so the earlier censuses are one code's answer,
not independent support (`laptop_rechecks/seven_history.out`).

**diag5: why 07d understates on the five** (the user: *"Yes, please diagnose the five calls before the records
commit"*). A diag5 agent replayed the five and the 13905 control from refs7's captures at both codes (12 replays, each
equal to its code's census record bit for bit), recorded every leaf, and referenced all 841 returned leaves (826 by
Part A′'s v4, 15 by its 48-point rule).
- **On each of the five, one trusted Levin leaf carries the call's error:** depth 1–4, $V/\pi$ 58–344, 79–137
  amplitude-table knots inside, $r$ 0.03–0.20, $|{\rm te}|/D$ 2.6–15, a share of the call's error 0.967–1.004. 07c's
  tree covers the same span with 5–22 leaves at depths 3–10. The control is the mirror image: 07c's leaf k22 (depth 3,
  $V/\pi$ 450, 178 knots) understates 9.9×, and 07d bisected that span.
- **The trust check's blind spot:** the leaf's solve, its halves and its quarters carry errors of about one size and
  mostly one sign, so $\delta_1$ and $\delta_2$, 10–15× smaller than the shared error, keep $r$ small and the leaf
  trusted at $D \approx \delta_1$. Every Levin sub-solve involved is bit-identical at the two codes.
- **Why 07c split the leaf and 07d did not:** on 33853, 12591 and 33699, 07c's running $\Sigma e'$ was still above the
  request when the leaf was its largest, and 07d's was not. On 37337 and 12977 the leaf's last quarter has
  $V = 9.20\pi$ and $9.95\pi$: 07c sent it to Levin, whose large error made the trust check refuse the leaf; 07d sends it
  to ${\rm CC}_{93}$, which is accurate, and the check passes. Part A′'s addendum saw this at $12\pi$ and §9.4.5 said
  $10\pi$ did not reproduce it; the census shows it does.
- **What is cleared:** 07d's Clenshaw–Curtis leaves (the 80 that changed route carry at most $5.4\times10^{-5}$ of any
  call's error, all bounded, worst $|{\rm te}|/D$ 0.62; 160 of 163 Clenshaw–Curtis leaves bounded); the assembly (each
  call's value and abserr rebuild exactly from its leaves, by `float.hex`).
- **Where the evidence stops:** the knots are a correlation, not a demonstration: all 7 Levin leaves that clearly
  understate, across both codes, hold 60 or more knots, and none of 249 with fewer than 20 does; no solve split at the
  knots was run. The full per-leaf sum closes on 33853, 12591 and 33699 only: on 37337, 12977 and the control the
  leaves of $V/\pi \sim 10^3$–$1.6\times10^8$, identical at both codes, cannot be referenced tightly. The comparison of
  the leaves that differ between the codes closes on all six.
- **The Mac Studio orchestrator's check** (`diag5/orchestrator_check/`), from the two census records alone and no
  reference: each carrying leaf against the exact sum of the other code's leaves tiling its span carries 1.0000–1.0013
  of the move between the codes, at $|{\rm move}|/D$ 11.1, 6.6, 8.88, 15.0, 2.61 and 9.91, equal to the agent's.

**The laptop's re-checks** (2026-11-26 to 2026-11-30), from the copies, against committed records the agents did not
write (`VERIFICATION.md` §7d.6; `laptop_rechecks/`): the copy-back (2,163 records, 34 run files) by SHA-256; Z4 on
(Rt) `d:h-1e-7-1-35390|a15` and (Ra) `d:h-1e-7-2-1701|a17` against Part A's committed references, from the census
checkpoint; Z6 on `b-1e-7-3-37351` #1 and `b-1e-7-2-14345` #3 against 06b's committed $S_{10}$; an untouched rehearsal
row equal in hex in R32, R33 and 07a's committed R30; the most-moved row's R32 equal to 07c's committed R32 and its
ratios recomputed exactly; the 14 rows against the sum of the two codes' abserrs; the seven calls in all five censuses.
Every figure equals the agents'.

**Deviations in Part C.** The rehearsal agent logged 21 (number 1 was the dispatch's error, the launcher it named;
3 and 13 `UNINTENDED DRIFT`, redone, harmless). The census agent logged 22 (4 and 11 `STRUCTURALLY REQUIRED`, 14
`UNINTENDED DRIFT`: two failed attempts, re-run). The refs7 agent logged 13 (1 `STRUCTURALLY REQUIRED`: Part A's
worktree was gone; 8 and 13 `UNINTENDED DRIFT`, fixed before any output was used). The diag5 agent logged 15 (two
`STRUCTURALLY REQUIRED`: 07d's census worker cannot be imported, and v4 cannot reference Levin leaves of
$V/\pi \gtrsim 10^3$; `UNINTENDED DRIFT`: its reference step overran its projection (3.3 min projected, about 35 taken),
12 minutes of it ran unregistered, and registered run `levin-phase-floor-07d-diag5-20261130T102346` ended `failed` when
one command refused to overwrite a leaf the unregistered pass had written; the 29 affected readings were re-run in
`levin-phase-floor-07d-diag5-20261130T105407`, `done`, equal by hex; two of its own first passes were wrong and
superseded). The Mac Studio orchestrator accepted each.

**The user's rulings** (relayed by the laptop orchestrator):
- dispatch: *"The Mac Studio is free; dispatch Part C"*; the review's records: *"Yes, it can write its review records
  there"*;
- stop 1: *"Yes, continue the rehearsal agent through S1–S4 and release"*;
- stop 2: *"Yes, accept the Z0(3) reading and launch the census"*;
- stop 3: *"Yes, go ahead with Z1 and Z8, then scoring"*;
- after the review: *"Yes, go ahead with §C.4"*, with the question whether the noise term models error in the integrand
  not captured otherwise (it does: Part A's item 3, `theta_mod_2pi`'s undeclared scatter, read from the leaf's own
  coefficient plateau, which also reads structure or a truncation tail where there is no plateau);
- on the seven calls: *"Yes, if it's short, take references for the seven calls now. Otherwise those issue rulings look
  good."*; on refs7's result: *"Yes, please diagnose the five calls before the records commit"*;
- on the orchestrator's proposals after diag5: *"Yes, those rulings can stand. Please proceed as you describe."* So:
  1. no revert and no change to V93T10;
  2. `[07-c2-gate-threshold-was-never-measured]` closes: §2.4's measurement and Part A′'s table 4 chose $10\pi$, and Z5
     holds at it;
  3. `[06d-cc-nested-estimate-measures-the-coarse-rule]` closes: ${\rm CC}_{93}$ is returned with an estimate against
     ${\rm CC}_{185}$, and Z4 and Z6 hold;
  4. `[07c-chase-stop-acts-on-unreferenced-analytic-calls]` closes on its condition: every referenced (Ra) call is
     honest at 07c's code and in 07d's census (60 of 60 each), 43 of the 46 (Ra)/(Rt) Route A readings resting on FCC
     alone (`[07d-route-a-qawo-cost-scales-with-k-and-span]`);
  5. `[07c-integrand-noise-above-the-cc-floor]` narrows: the declarations are honest; a declared phase error is still
     to replace the sampled term, which overstates (group median 1.02, p99 41, maximum 57,180×) and leaves six calls
     unconverged;
  6. `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]` (08's) gains the five calls and the control as census cases,
     the quarter at $9.20\pi$ and $9.95\pi$, and the knot correlation; 08 also counts the census calls that carry a
     trusted knot-dense Levin leaf. diag5's proposed `[07d-levin-trust-blind-to-shared-error]` and
     `[07d-cc-quarter-flips-levin-trust]` are folded into it, not opened;
  7. `[07c-stopped-leaf-declaration-overstates]` gains `h-1e-8-1-11248` #4, and
     `[06g-node-limited-stop-can-end-a-call-refinement-would-converge]` the three node-limited calls;
  8. `[07d-v4-cannot-reference-high-v-levin-leaves]` opens, not assigned (diag5's proposed issue 3);
  9. the issue proposed for the seven calls is not opened: refs7 and diag5 answer it.

  R29, R30, R31, R32 and R33 are kept, with 07a's, 07b's, 07c's and 07d's census run directories and A3 v2's scratch
  copy.

**Observations not acted on, and not opened as issues** (the agents' `issues.md`, Part B's log):
- **The census agent's items:** 3 (the ten newly unconverged, accounted for above), 4 (the largest honest ratios rose
  toward 1, Z4 0.805 → 0.964 and Z6 0.828 → 0.964: for 08, beside the blind spot), 5 (with a change acting in most
  calls, a unit-level clause such as Z1's rows or Z0 (3)'s quiet unit is vacuous: a note for writing 08's prompt), and
  6 (`route_07a.min_margin_6pi_same` now carries the gate's $10\pi$ under a $6\pi$ name; the next harness renames it or
  records the threshold beside it).
- **The rehearsal agent's items:** the stage's 2.27× wall against 0.838 of the regions; `QuadSourceIntegral` does not
  store the four `num_cc_*` counts, so they come from replays; six `UserWarning`s from `extract_GkWKB_data`'s plotting
  worker (exit 0, store unchanged, likely its random subsample); 07c's two unconverged rows converge; window pieces fell
  with the located points unchanged; two group records changed only in abserr; and `phase_limited` flips in moved rows.
- **refs7's:** the earlier censuses agree with one another, not independently; the reference's spread is dominated by
  resolution, not method.
- **diag5's:** 07d's Clenshaw–Curtis declarations are honest and generous (one non-route-changed leaf understates 1.34×
  at a share of $3\times10^{-6}$); 12591's 07c error is a leaf shared by both codes (1.42×); the registry records the
  first diag5 run `failed` though every reading it wrote is valid, and is not amended; its reference projection did not
  cost the 48-point rule (proposed issue 4, recorded here).
- **From Part B** (put to the user at Part B's review): about thirty existing tests certify their mechanisms on 07c's
  rule through `cc_rule_07c()`; the three-Bessel draws' converged-and-dishonest results rise 422 → 533 with their
  errors unchanged, under `[09-abserr-does-not-bound-phase-spline-floor]`; 73 draw calls converged → unconverged at
  rtol $10^{-10}$, all budget misses at 1.009–4.82× the request, and 35 the reverse.

## State handed on (Part C)

- The records commit, which this section is part of. No code changed in Part C.
- On the Mac Studio: the R33 store and 07d's census run directory, kept; refs7's pickles and `state/rows.json`; the
  worktree `SecondaryGWKit-lpf07d-80804e7`, clean at `80804e75`; the registry 117 runs, all finished, one of them
  `failed` (diag5's first, above); the lock free; no Ray process.
- 08's "before" is 07d's census. 08 holds the trust check's blind spot with its census-scale cases.

## Part C §5: rehearsal R33 on the Mac Studio

**Prompt:** [`07d-six-pi-gate-and-cc-estimate.md`](../07d-six-pi-gate-and-cc-estimate.md) §5 ("as 07c §5", which is "as 07b §5"
and "as 07a §5"), with §8 and §9.4 (§9.4.5's additions to §5, §9.4.7's stops). It ran under Part C's dispatch
(`80804e75`). The user's word at stop 1: *"Yes, continue the rehearsal agent through S1–S4 and release"*.

**What was measured:** the code commit `2e6fee05`, variant V93T10.
- **The change:** the Clenshaw–Curtis fallback returns ${\rm CC}_{4N-3}$ with the nested estimate
  $|{\rm CC}_{185} - {\rm CC}_{93}|$ plus a noise term, and the gate moves from $6\pi$ to
  `CC_GATE_PHASE_VARIATION` $= 10\pi$. The name `SIX_PI` is removed.
- **The parent:** the code commit's parent is `ca1d8cfa`. The parent rehearsal is R32
  (`levin-phase-floor-07c-r32-07c-20261119T140417`), built at `cc3368ce`, whose code is `67b5af74`'s.

**Host and trees:** mps026298.
- Every build, replay, score and reader ran in the worktree `SecondaryGWKit-lpf07d-80804e7`, detached at `80804e75`.
  - `levin_quadrature.py` is `90e2cd3a`.
  - These four are R32's tree's: `QuadSourceIntegral.py` `33cb161e`, the launcher `b0135218`, `main.py` `a5d47f5f`,
    `store_value_diff.py` `7997af85`.
- Nothing was written in the worktree. `status --short --ignored` was empty at every check.
- The main checkout stayed at `28ebaf07`, clean.

**Model:** Claude Opus 5.5, the rehearsal subagent, in three turns:
1. the gate and R33's launch;
2. the end check, the comparisons, and stop 1;
3. S3, the replay, S1, S2, S4, the readers, the count table, the release, and these records.

**Date:** 2026-11-25, 02:42–09:41 UTC. **Commit:** none; the laptop commits these records.

**Result:** COMPLETE. Every check of §5 holds.
- **R33 is `done` with `1b332ffa…`, and S0′ holds.**
- **Outside `QuadSourceIntegral` every value table equals R32's** (360,462 rows; 0 unclassified).
- **Inside it, 659 of 864 rows moved** — every row that holds a Levin call. The 205 unmoved rows hold none.
  - `total_converged` went up in 2 rows and down in none. The two are 07c's two unconverged rows.
  - Summed regions went 144,531 → 121,084 (0.838). The rows at depth 20 went 5 → 0.
- **S3 holds.** 0 violations; the largest ratio is 0.0369. Of the 229 rows whose declaration fell, none fails.
- **S1, S2 and S4 hold.**
- **The replay of all 864 rows reproduces R33 bit for bit:** 13,177 of 13,177 Levin records, every row's total, and the
  blocks and the two records of interest.
- **The readers** exit 0 with the store unchanged. **The lock is released.**

### What shipped

No code. The records under `var/levin-phase-floor-07d/rehearsal/` (committed by the laptop as
`docs/levin-phase-floor/07d/rehearsal/`): `log.md`, `verification.md`, `issues.md`, `KEPT_ON_MAC_STUDIO.txt`, and:
- **`scripts/`:**
  - adapted from 07c's rehearsal (each with a diff in `out/`):
    - `rec.sh` (`de6e5b04`), `protected_listing.sh` and `s0prime.py` (`06e90fbf`);
    - `normalise_jobname_labels.py` (`b3c03bb0`);
    - `tabulate_qsi_r32_r33.py` (`986e27b5`) and `qsi_summary_r32_r33.py` (`ddeef93f`);
    - `s3_score.py` (`79c63608`);
    - `s1_score_r33.py` (`d91c180b`), `s2_score_r33.py` (`d3686f96`) and `block_score_r33.py` (`cfb752b5`);
    - `block_reference_r30.py` (`f5ec8773`; one change, marked "prompt 07d r33");
    - `run_block_reference_r33.sh` and `launch_r33.py` (`0f4e8fad`);
  - unchanged copies:
    - `classify_non_qsi.py` (`26690e61`, 05's);
    - `run_readers_worktree.sh` (`ec96cf09`);
    - `run_06j.py` (`6227aea4`, 07b Part A's plan driver);
  - new: `cc_counts_r33.py` (`cdc3897a`), the S3 count table;
  - **`gen/`**, the generators that made the adapted scripts: `make_tabulate_qsi_r32_r33.py` (`2dccbfe6`),
    `make_qsi_summary_r32_r33.py` (`a2fe739b`), `make_s3_score.py` (`b5e0b252`), `make_scores_07d.py`,
    `make_replay07d_r33.py` (`541c590e`) and `edit_harness_07d.py` (`f15b5b12`);
  - **`capture/`**, 07c's rehearsal's on-disk harness (hashes in `state/capture_harness_r32_sha256.txt`):
    - `prov.py` (`2ad0f6e7`) and `worker.py` (`856ff14d`), changed where marked "prompt 07d r33";
    - `replay07d_r33.py` (`62484f62`), generated from 07c's `replay07c_r32.py`.
- **`out/`:**
  - `commands.log`;
  - the gate, launch, end, stop-1, replay-launch, readers and final checks;
  - `r33_status.json`, `r33-replay_status.json` and `r33_fingerprint_own.txt`;
  - the classifier outputs, the QSI tabulation, its CSVs and its summary;
  - `s0prime.*`, `s1_scores.*`–`s3_scores.*` (with `s3_scores.first_run.*`), `block_scores.*`, `block_reference/`;
  - the replay's outputs: `cmd/r33-replay/`, `replay_calls.csv`, `replay_calls.checks.json`, `blocks.json`,
    `refcap.json`, `replay_row_totals_look.txt`;
  - `cc_counts.txt` and `cc_counts_rows.csv`; `readers.txt` and `readers_warnings.txt`.
- **`state/`:** `lock.log`, `deviations_draft.md`, the launch lines, markers and command files, every store-hash file,
  the protected paths, the replay's rows, specs and plan, and `stores/r33/` (symbolic links).
- **Not for copying back:** see `KEPT_ON_MAC_STUDIO.txt`. It lists the pickles, the files over 2 MB (among them the two
  diff JSONs, the checks JSON and the replay's emit files), the protected listings, `state/capture/`, `state/inputs/` and
  `extract/`.
- **The store is kept:** `var/datastores/levin-phase-floor-07d-r33*`.

### Predictions and verdicts

| Rule (prompt 07d §5, as 07c §5; §9.4.5) | Scored on | Verdict |
|---|---|---|
| 1. S0′: `git diff --stat 67b5af74 ca1d8cfa -- . ':!docs' ':!prompts'` lists nothing the build imports | `CLAUDE.md` only; no `.py`, `.toml`, `requirements.txt` or `config/` | **holds** |
| R33 with R32's command line (slug `r33-07d`, `--prompt 07d`, `--job-name levin-phase-floor-07d`, `--cpus 6`) gives `1b332ffa…` | `done`, exit 0, `1b332ffa…` in `status.json` and again by `runregistrykit store fingerprint` (read only); `classes` equal R32's; about 27.9 min | **holds** |
| 2. The lock: `acquire`, `set-pid` at the launch, `release` after the readers, each a shell command of its own | acquired 02:44:31Z; `set-pid` 49111 (R33), then 66603 (the replay); released 09:39:23Z after `ray-processes` listed nothing; eleven commands, `>>` | **holds** |
| 3. Outside `QuadSourceIntegral`: every value table identical; every other difference of the four volatile kinds; no row in one store only. §9.4.5: nothing moves (no provider changes) | 360,462 value-table rows identical; 0 unclassified on the normalised copy (timing, `label` 6,012, `parents_digest` 291, `rho_reuse` 32) | **holds** |
| 3. Inside it: every moved row tabulated, with the rows whose `total_converged` changes in each direction. §9.4.5: every row with a call that makes a CC solve may move | 659 rows (`out/qsi_rows_r32_r33.csv`); 9,088 Levin records; `total_converged` 2 up, 0 down; every moved row has a call with a CC solve, and no unmoved row has a Levin call | tabulated |
| 4. S3: \|t33 − t32\| ≤ e32 + e33 on every row with finite `total_abserr` in both, or one §9 predicts to move further (§9.4.5: none) | 864 scored exactly (Fractions); 0 violations; largest 0.0369 at (1e6, 1e5, 1e6; z 2284.25) | **holds** |
| 4. A row whose new declaration is smaller and fails S3 is reported with its calls' route changes and estimates | 229 rows with e33 < e32; 0 fail. None to report | **holds** (none) |
| §9.4.5: a row past its bound is reported with its calls' three counts | no row past its bound; the counts on every moved row are tabulated (`out/cc_counts.txt`) | none past |
| 5. S1: V1's twelve locate z ≈ 10211 and are honest against 06g's references | 12 of 12 locate (within 8.52e-6; spacing ≥ 31.0); 12 of 12 honest, largest 0.0586 (w06); 0 of 12 equal R32 | **holds** |
| 5. S2: P1's two rows locate within one spacing and are honest against `p1_references` | \|x − x_s\| 7.09e-9 and 5.56e-9 against 4.12e-3; ratios 0.0186 (R32 0.0202) and 0.167 (R32 0.111) | **holds** |
| 5. S4: R29's four blocks each locate their root, guard no leaf, and are honest against R29's block references | 4 of 4: root bit-equal, 0 guarded, 1.31e-4, 4.12e-4, 2.21e-5, 4.69e-4; integrand bit-identical to R29's capture at 1,001 points | **holds** |
| 6. The readers on R33 exit 0, store byte-identical; lock released, `ray-processes` empty; R32 and R33 kept | 6 of 6 exit 0; identical; free; nothing listed; R32 equal to its KEPT hashes before and after | **holds** |

**The inside-QSI tabulation** (`out/qsi_tabulation_r32_r33.txt`, `out/qsi_summary_r32_r33.txt`):
- **Rows:** 205 unmoved, 659 moved. `total` moved in 571, `total_abserr` in 573, `analytic_rad` in 593. 24 moved rows
  changed only in counters, window counts or `phase_limited`.
- **Largest changes:**
  - \|Δtotal\| is at most 0.0696 of R32's abserr and 0.0784 of R33's, at (1e6, 1e5, 1e6), z 2284.25. The median over the
    571 is 1.5e-3 of R32's.
  - \|Δanalytic_rad\| is at most 1.24e-3 of `analytic.abserr`.
  - **Group records:** 3,089 values moved. 12 exceed R32's abserr alone (largest 5.02) and 13 R33's alone (largest 4.62);
    **none exceeds e32 + e33** (largest 0.737).
  - **Declarations:** the group records' abserr33/abserr32 runs 0.025–10.1, median 1.008; 1,453 smaller, 1,638 larger.
- **Regions:**
  - Over the moved rows, regions fell in 540, rose in 23, and were equal in 10. The per-row ratio where changed runs
    0.500–1.214, median 0.831.
  - Maximum depth changed in 462 rows. The rows at depth 20 went from 5 to 0.
  - Group-record regions went 144,384 → 120,937, and analytic-block regions 39,197 → 34,619.
  - QuadSourceIntegral's stage took 25 m 41.4 s against R32's 11 m 19 s (2.27×).
- **Convergence:**
  - `total_converged` went 862 → 864: (3.162e5)³ at z 573.11 and (1e6, 3.162e5, 1e6) at z 434.65, each G−q−r. They are
    07c's rehearsal's two unconverged rows (its `issues.md` item 1).
  - Unconverged group calls went 2 → 0. No analytic block's `converged` changed.
- **Location:** located points unchanged (group 44, analytic 400; 202 rows). Window pieces fell: group 562 → 273,
  analytic 2,515 → 1,902, in 192 rows. No guarded region in either store.

**The replay** (`out/cmd/r33-replay/`; run `levin-phase-floor-07d-r33-replay-20261125T085632`, 36 min):
- **Reproduction:**
  - **13,177 of 13,177 records reproduce R33 bit for bit** (3,105 group, 10,072 analytic), with Ray uninitialised in all
    864 workers. No record was matched by more than one call.
  - Every row's total, total_abserr and analytic_rad equal R33's in `float.hex`, 864 of 864
    (`out/replay_row_totals_look.txt`).
  - The four blocks reproduce in passes 1 and 2. The two records of interest (converged changed) reproduce, and their
    captures carry the same counts as the replay.
- **The Clenshaw–Curtis counts (descriptive, §9.4.5; `out/cc_counts.txt`):**

  | calls | with a CC solve | `num_cc_solves` | `num_cc_gate_route_changes` (calls) | `num_cc_noise_set` (calls) | `num_cc_resampled` |
  |---|---|---|---|---|---|
  | group, 3,105 | 3,091 | 568,477 | 89,036 (2,830) | 513,022 (3,085) | 0 |
  | analytic, 10,072 | 9,808 | 78,415 | 13,149 (8,040) | 4,256 (3,282) | 0 |

  - Every call belongs to a moved row; the 205 unmoved rows hold no Levin call. 84 moved rows hold a call with no CC
    solve as well as calls with one.
  - The two rows that converged: (3.162e5)³ z 573.11, group calls 1,192 CC solves, 194 route changes, 938 noise set;
    (1e6, 3.162e5, 1e6) z 434.65, 1,541 / 209 / 1,383.
  - The 229 rows with a smaller declaration: group 229,808 solves, 35,809 route changes, 207,750 noise set; analytic
    28,812 / 5,113 / 1,652.
- **Over the 13,177 replayed calls, also:** range-rule refusals 1,781 in 1,123 group calls and 20,431 in 8,039 analytic
  calls, the edge rule refusing nothing; chase stops 409 in 393 group calls and 765 in 763 analytic calls; 26 calls with a
  phase skipped (`zero_rate`, q−r groups), each with no point and no guard.

### Deviations from the prompt

1. **The launcher.** The dispatch named `RunDrivers/scoped_pipeline_run.py`, "as 07c's R32 was launched". R32 was launched
   by `RunDrivers/quadsource_atol_sweep.py --build --rehearsal`, which runs `main.py` through `scoped_pipeline_run.py`'s
   machinery; the rehearsal scope exists only behind `--build --rehearsal`. R33 was launched with R32's command line,
   changed only in `--database`, `--job-name`, `--register`, `--purpose` and `--prompt`. STRUCTURALLY REQUIRED, accepted
   by the orchestrator (its dispatch error).
2. **Two of `02-stores-before`'s comparisons were loosely posed** (07c's `stores_sha256_final.txt` holds R29–R31 only;
   the KEPT grep caught a directory header). Both were re-made exactly in `out/02b-stores-before-recheck.txt`, which
   passes. IMPLEMENTATION CHOICE.
3. **The classifier's first run on the normalised JSON named a wrong path** (a typing slip), raised FileNotFoundError
   and exited 1. It was re-run alone with the right path; the failed run's files were overwritten, and their content is
   quoted in `out/commands.log`. UNINTENDED DRIFT.
4. **The tabulation carries no `num_cc_*` counts.** `QuadSourceIntegral` does not write them into the store, so they
   come from the replay. STRUCTURALLY REQUIRED.
5. **S3's scorer ran twice.** The second version adds the analytic sum; the row verdict is the same in both, and the first
   run is kept as `out/s3_scores.first_run.*`. IMPLEMENTATION CHOICE.
6. **S3 is 07c's scorer, generated** with the tags shifted, 07c's §9.5 named row removed (07d's §9 names none), and three
   descriptive additions marked "prompt 07d" (smaller declarations; every Levin record; the analytic sum). IMPLEMENTATION
   CHOICE.
7. **The replay covers every row (864) and checks every Levin record (13,177)**, where 07c's covered 203 rows, so that
   every call's counts are known and the replay is checked against the whole store. An analytic block matched by more
   than one call would have been accepted and reported; none was. IMPLEMENTATION CHOICE.
8. **The capture harness is 07c's on-disk copy**, with `prov.py` pointed at the tree and R33 and `worker.py` recording
   `cc_07d`, each marked "prompt 07d r33". `route_07a`'s threshold reads `CC_GATE_PHASE_VARIATION`: the copy read
   `LQ.SIX_PI`, which 2e6fee05 removed — STRUCTURALLY REQUIRED. The rest is IMPLEMENTATION CHOICE.
9. **Block pass 1 (the pilot) ran in session** (70.9 s), as 07c's did, and tested the harness on 2e6fee05 before the
   long run. IMPLEMENTATION CHOICE.
10. **The replay ran as a registered run** (slug `r33-replay`) by 07c's `run_06j.py` (unchanged) and a `launch_r33.py`
    from 07c's `launch_r32.py`; `run_06j.py` appends each command's output to `out/commands.log`. IMPLEMENTATION CHOICE.
11. **S1, S2 and S4 are 07c's scripts, generated with the tags shifted** (`gen/make_scores_07d.py`). The parent's numbers
    are read from 07c's score files; R33's block serials are used (0-259, 1-20026); each call's `cc_07d` is recorded; S4's
    integrand is still compared with R29's capture, on which the references were taken. IMPLEMENTATION CHOICE.
12. **`block_reference_r30.py`'s `--reference` branch reads `CC_GATE_PHASE_VARIATION`** where the module has it (marked).
    It ran without `--reference`, so the branch was not reached. STRUCTURALLY REQUIRED (the dispatch's rule for any copy
    that reads `LQ.SIX_PI`).
13. **A zsh loop meant to save the scorers' diffs failed** (no word splitting in zsh) and left an empty `out/.diff`. It was
    removed and the diffs re-made. UNINTENDED DRIFT, harmless.
14. **A read-only check of every replayed row's total, total_abserr and analytic_rad** was added
    (`out/replay_row_totals_look.txt`), because the record check compares a row's totals only inside its records loop and
    205 rows hold no Levin record. IMPLEMENTATION CHOICE.
15. **The S3 count table is a new `cc_counts_r33.py`**, reading the replay's checks; every check reproduces, so each count
    belongs to a call equal to its stored record. IMPLEMENTATION CHOICE.
16. **The readers ran in session** (132.9 s), not registered, as 07c's did. IMPLEMENTATION CHOICE.
17. **Mechanics carried from 07c's rehearsal:** `rec.sh`, `s0prime.py` and `protected_listing.sh` adapted by sed or
    asserted replacements; the lock commands run from the worktree with `PYTHONPATH`, each with an `echo` header and
    output `>>` into `state/lock.log`; the fingerprint re-derived read-only; the stage timings diffed; a protected listing
    taken before, at stop 1 and at the end (its only change, 12 lines under the orchestrator's `07d/review/`).
    IMPLEMENTATION CHOICE.
18. **The classifier ran on the raw and the normalised JSON.** The raw gives 5,148 UNCLASSIFIED, every one a `label` whose
    job-name prefix differs; the verdict is the normalised copy's. STRUCTURALLY REQUIRED.
19. **`tabulate_qsi_r32_r33.py` and `qsi_summary_r32_r33.py` are generated from 07c's** (72 and 161 tag shifts, each
    audited), the verbatim reader asserted unchanged. The summary's "record-level S3 form" is float and descriptive; S3
    is the exact `s3_score.py`. IMPLEMENTATION CHOICE.
20. **The classifier prints no provenance header,** so the shell wrote one. IMPLEMENTATION CHOICE.
21. **Stdlib-only scripts ran with `-B` and `PYTHONPATH`, cwd the worktree, not `-I`;** the generators ran with `-I`.
    None imports tree code. IMPLEMENTATION CHOICE.

### Verification performed

- **Gate** (`out/00-gate.txt`, `out/s0prime.*`, `out/01-registry-list.txt`, `out/02-stores-before.txt`,
  `out/02b-stores-before-recheck.txt`, `state/lock.log`):
  - the worktree at `80804e75`, clean with `--ignored`; the main checkout at `28ebaf07`, clean;
  - `2e6fee05^` = `ca1d8cfa`; `2e6fee05..80804e75` outside docs and prompts is empty;
  - `cc3368ce..80804e75` is empty under every path the build imports outside `AdaptiveLevin/`;
  - 110 runs, all finished; the lock free; no Ray process; `auth_token` mode 600;
  - R29, R30 and R31 equal to 07c's final hashes, R32 equal to its KEPT list, and R32's run directory too.
- **R33** (`out/r33_launch_check.txt`, `out/r33_end_check.txt`, `out/r33_fingerprint_own.txt`):
  - launched 02:44:51Z (sh 49107, driver 49111);
  - `done` by 03:12:43Z; no Traceback, WARNING or ERROR.
- **Stores:**
  - R29, R30, R31, R32, R32's run directory and A3 v2 byte-identical throughout (`state/stores_sha256_final.txt`);
  - R33 unchanged after its build, across the fingerprint, the comparisons, the replay, the scoring and the readers.
- **The replay:** 13,177 of 13,177 records and 864 of 864 row totals reproduce R33 bit for bit; the blocks and the record
  captures reproduce.
- **The lock:** eleven commands, each exit 0, ending free with nothing listed.
- **Final** (`out/final_check.txt`):
  - 112 runs, all finished; `~/.raypoolkit` empty; no Ray or harness process;
  - both trees clean and unmoved, nothing newer in the worktree;
  - the protected listing differs only under the orchestrator's `var/levin-phase-floor-07d/review/`;
  - no `__pycache__` in the records.

### Observations not acted on

1. **QuadSourceIntegral's stage took 2.27× R32's** while its regions fell by 16% (`issues.md` item 1).
2. **The noise term sets the declaration on most group CC solves:** 513,022 of 568,477, in 3,085 of 3,091 calls; on the
   analytic blocks 4,256 of 78,415 (`issues.md` item 2).
3. **The readers printed a warning not seen in 07–07c's:** six `UserWarning`s from `extract_GkWKB_data`'s plotting
   (`issues.md` item 3).
4. **07c's two unconverged rows converge in R33** (`issues.md` item 4).
5. **Window pieces fell** (group 562 → 273, analytic 2,515 → 1,902) with the located points unchanged; and two group
   records changed only in abserr, each one region with no located point (`issues.md` item 5).
6. **Capture blobs are not byte-identical across trees** (07c's `issues.md` item 2, unchanged): `blocks.json` reports
   `capture_equals_r32: False` for all four; S4 compares the integrand at 1,001 samples.
7. **The host's macOS release moved** 27.0.0 (R32's manifest) → 27.2.0 (R33's). Nothing moved outside
   `QuadSourceIntegral`.
8. **`out/commands.log` holds the plan driver's appended command outputs** (deviation 10).

### State handed on

- **R33:** `levin-phase-floor-07d-r33-07d-20261125T024452`, `done`, `1b332ffa…`. Its store is kept.
- **The replay run:** `levin-phase-floor-07d-r33-replay-20261125T085632`, `done`, exit 0.
- **R32, R31, R30 and R29** are unchanged and kept.
- **The lock is released.** Nothing of this agent runs. Both trees are clean and unmoved.
- §6, the census, was not touched.

## Part C §6: the census at 07d's code (Mac Studio), the census agent

**Subject:** prompt 07d §6, as amended by §9.4 (§9.4.4, §9.4.5, §9.4.7). The census is re-run at the code commit `2e6fee05`
(variant V93T10: ${\rm CC}_{4N-3}$ returned with $|{\rm CC}_{8N-7}-{\rm CC}_{4N-3}|$ plus a noise term, the gate at
$10\pi$), with 07c's census as the "before". Mac Studio (`mps026298`), 2026-11-25 to 2026-11-26, by Part C's census agent.
Ray-free, no lock, no store built. The sections below are in the order the work was done; each stop's section is kept as written then.
- **The tree h:** the worktree `SecondaryGWKit-lpf07d-80804e7`, detached at Part C's dispatch SHA `80804e75`.
  - Its code is `2e6fee05`'s: `AdaptiveLevin/levin_quadrature.py` `90e2cd3a…` (`git diff --stat 2e6fee05 80804e75 -- .
    ':!docs' ':!prompts'` is empty; `out/cmd/01`).
  - Clean with `--ignored`, no `__pycache__` (`out/cmd/01`, `20`). The main checkout is at `28ebaf07`, clean.
- **The parent:** no parent worktree. Z0's K0 run at the parent runs in h with the parent's module installed by
  `variant_loader.py`: `state/variants/levin_quadrature_parent.py`, `git show ca1d8cfa`, `d141a80b…`, blob `0c4d1b30`, the
  same as 07c's code commit `67b5af74` and 07c's census tree `cc3368ce`, and 07c's census workers' module (`out/cmd/03`).
- **The "before":** 07c's census `levin-phase-floor-07c-census-20261119T201419`, checkpoint `33d94ce2…`, read only.
- **The store:** 06's certified scratch copy of A3 v2, read only.

**Commit:** none here. The orchestrator commits these records from the laptop as `docs/levin-phase-floor/07d/census/`.

**The user's rulings, relayed by the coordinator:**
- At stop 2: *"Yes, accept the Z0(3) reading and launch the census"*.
- At the census's end: *"Yes, go ahead with Z1 and Z8, then scoring"*.

**Result:**
- **Gate Z0 holds**, all five clauses. Clause (3) holds on the reading the user accepted (deviation 4).
- **The projection** was 81,345 s central and 86,663 s at its highest margin, within 48 h.
- **The census** is `levin-phase-floor-07d-census-20261125T131837`, `done`:
  - 18,560 of 18,560 units, 0 in error, 0 over budget;
  - wall 79,457 s (22.07 h), 0.977 of the central projection;
  - 1.844× 07c's census; §9.4.4's central figure was about 28 h.
- **The stop checks pass:**
  - Z1: all 67,497 untouched calls (`num_cc_solves` 0) equal 07c's in the five outputs;
  - Z8: all 4,219 census records of V93T10's replays (4,204 distinct calls) equal the census.
- **Z1–Z8 all hold.** Z4 holds with R2-28 converged and dishonest at 1.1001 of its abserr at both rtols, as §9.4.5
  predicted. `R:a:W2-0-12977-5` is honest at 0.04976 (predicted 0.0498).
- **`converged` against 07c's census:** 10 group calls newly unconverged (1 at 1e-7, 9 at 1e-8), each listed with its
  abserr against its request and its four counts; 172 group calls newly converged. Unconverged calls fall from 178 to 16.
- **Read only and unchanged** before, at stop 2, after the census and at the end:
  - the scratch copy;
  - 07c's census, K0 runs and records;
  - the V93T10 replays;
  - 07d's Part A, Part A′ and rehearsal records.

### What shipped

No code. The records are in `var/levin-phase-floor-07d/census/`.
- **`scripts/`:** 07c's census harness (251 files, byte-identical to 07c's Mac Studio copy), changed where marked
  "prompt 07d". The diffs against 07c's copy are:
  - `out/scripts_diff_before_k0.txt`;
  - `out/scripts_diff_at_stop2.txt`;
  - `out/scripts_diff_at_end.txt` (`22edab56…`).
  - **Changed:**
    - `prov.py`;
    - `worker.py`: the four counts on every call; the 07d tree evidence; `SIX_07A`;
    - `run_k0.py`;
    - `run_census.py` (its docstring only).
  - **New:**
    - Z0: `ast_check_07d.py`, `z0a_imports_07d.py`, `hash_runs_07d.py`, `index_07c_07d.py`, `compare_07d.py`,
      `select_quiet_07d.py`, `quiet_calls_07d.py`, `select_z0_units_07d.py`, `launch_07d.py`,
      `census_projection_07d.py`;
    - the predictions: `write_predictions_07d.py`;
    - the census: `launch_census_07d.py`;
    - the stop checks: `score_z8_07d.py`, `stop3_07d.py`;
    - the scoring: `score_07d.py`, `score_v4_07d.py`, `score_refs_07d.py`, `score_refs_partA_07d.py`,
      `score_refs_rtra_07d.py`, `xcheck_07d.py`, `summarise_07d.py`;
    - the records: `kept_list_07d.py`.
- **`state/`:**
  - `predictions.md` (`4a79e565…`, 0444);
  - the parent module `variants/levin_quadrature_parent.py`;
  - `rows.json`;
  - `index_07c.json`;
  - the K0, Z0 (3)/(4) and smoke runs;
  - `score_07d_units.json`;
  - `scripts_sha256_at_census_launch.txt`.
- **`out/`:** every command and its output (`out/cmd/`, `out/commands.log`), with:
  - Z0's outputs;
  - `census_projection.json`;
  - `stop3/` (Z1, Z8, the descriptive stop list);
  - `scores/` (Z4, Z6, `summary.json`);
  - `xcheck/` (Z7);
  - the hash lists.
- **Two registered runs, `done`:**
  - `levin-phase-floor-07d-k0-20261125T100420`, 11/11;
  - `levin-phase-floor-07d-census-20261125T131837`, 18,560/18,560.

### Done so far (to the k0 launch)

| Check | Result | Record |
|---|---|---|
| The harness is 07c's | the tree's `docs/levin-phase-floor/07c/census/scripts/`, 07c's Mac Studio copy and this copy before any change: 251 files each, `diff -r` rc 0, list hash `05ead1aa…` for all three | `out/cmd/00` |
| **Z0 (1), S0′** | `git diff --stat 67b5af74 ca1d8cfa -- . ':!docs' ':!prompts'` lists `CLAUDE.md` alone (12 lines). `levin_quadrature.py` at `ca1d8cfa` = `67b5af74` = `cc3368ce` (`d141a80b…`). The AST check holds: the 15 files differing between 07c's census tree `cc3368ce` and h are the module, 13 test modules and `CLAUDE.md` | `out/cmd/01`, `09`; `out/z0/z0a_ast.txt` |
| The registry | 112 runs, all finished; nothing running or stale | `out/cmd/02`, `21` |
| The scratch copy | EQUAL to its certification; `shasum -c` against 06e's after-hashes: 5 OK; no `-wal`/`-shm` | `out/cmd/04`–`06` |
| 07c's census, K0 and records; Part A′'s V93T10 replays | census run dir 149 of 149 files equal to 07c's KEPT list, checkpoint `33d94ce2…` EQUAL, 16 pickles; K0 run dir 5 of 5; 07c's working records 95 of 95 kept files equal (`out/stop3/compare_census_calls.calls.jsonl` among them); V93T10's replays 4,220 of 4,220 equal to `KEPT_REPLAYS_ON_MAC_STUDIO/V93T10.txt`, none unlisted. 07d's measurement (37,742 files), measurement-a2 (42,920) and rehearsal (3,369) hashed for before/after | `out/cmd/07`; `out/runs_hashed_before.txt` |
| The 07d census path | `var/levin-phase-floor-07d/census/` did not exist before this agent made it | (shell, before `out/` existed) |
| rows.json | copied from 07c's `state/rows.json`, `aa523d28…`, read only | `out/cmd/08` |
| The index of 07c's checkpoint | 18,560 units, all `done` | `out/cmd/10`; `state/index_07c.json` |
| Smoke (not scored) | `h-1e-7-0-12851` at h, at the parent and at h with the instruments off. The parent's record equals 07c's census whole (four new keys set aside). At h the change acts in all 21 calls; call #20 (`d:h-1e-7-0-12851|a20`) is `0x1.a32bb1c43505ep-39`, abserr `0x1.9e1a8b9a9eda6p-76`, 7 regions, depth 3, converged, as Part B's review table; on/off IDENTICAL; the K0 import check holds on the parent smoke. Unit wall at h 19.7 s against 6.2 s at the parent and 5.79 s in 07c's census | `out/cmd/13`–`19` |

**The k0 run** (Z0 (2)–(4) and the projection's input) is `levin-phase-floor-07d-k0-20261125T100420`, launched
2026-11-25T10:04:20Z: `sh` pid 80345, driver pid 80350; 11 commands (`out/cmd/22`, `23`).

### Deviations from the prompt (so far)

1. **The harness changes** (`out/scripts_diff_before_k0.txt`), each marked "prompt 07d": `prov.py` (the tree, the
   parent's module, 07c's census and K0 runs, Part A′'s V93T10 replays); `worker.py` (the four counts on every call,
   None where the module has none; the 07d tree evidence; `SIX_07A` reads `CC_GATE_PHASE_VARIATION` where the module has
   it, `SIX_PI` where not); `run_k0.py` (the parent variant 07d's); `run_census.py` (its docstring only).
   STRUCTURALLY REQUIRED.
2. **The parent ran as a variant from `state/variants/` in h**, as the dispatch directs. STRUCTURALLY REQUIRED.
3. **New scripts:** `ast_check_07d.py`, `z0a_imports_07d.py`, `hash_runs_07d.py`, `index_07c_07d.py`, `compare_07d.py`,
   `select_quiet_07d.py`, `quiet_calls_07d.py`, `select_z0_units_07d.py`, `launch_07d.py`. IMPLEMENTATION CHOICE.
4. **Z0 (3)'s unit "where the change does not act" cannot be a unit untouched in every call.** 07d acts in a call iff it
   makes a Clenshaw–Curtis solve. Read from 07c's records:
   - 368 of the 2,110 K0 calls are predicted untouched, and no K0 unit is untouched in every call;
   - no unit of 07c's census passes even the necessary pre-filter in every Levin call (`out/cmd/11`: 0 candidates of
     18,560; `out/cmd/12`: the best units pass 20 of 23 calls; 4,430 units have no Levin call).

   So `select_z0_units_07d.py`'s rule, fixed before the run, takes a unit untouched in every call if K0 at h has one, and
   otherwise the K0 unit with the most untouched calls; clause 3 is then read on that unit whole and on its untouched
   calls. STRUCTURALLY REQUIRED.
5. **Z0 (3)/(4)'s unit where the change acts** is `h-1e-7-0-12851`, fixed by name: it holds `d:h-1e-7-0-12851|a20`, a
   route-changed call of Part B's review, and is the cheapest unit holding one of the four review calls at 07c (5.79 s).
   IMPLEMENTATION CHOICE.
6. **Smoke runs ran in the session** (`state/smoke/`, `out/cmd/13`–`19`), not scored; `13` and `14` ran concurrently (two
   workers). IMPLEMENTATION CHOICE.
7. **07d's rehearsal records were hashed** with Part A's and Part A′'s for before/after, though the rehearsal agent was
   still writing there (3,360 files at 09:52, 3,369 at the hash). A difference there is reported, not a verdict.
   IMPLEMENTATION CHOICE.

### Gate Z0 and the predictions (at planned stop 2)

**The k0 run** `levin-phase-floor-07d-k0-20261125T100420` is `done`: 11 of 11 commands, exit 0, `stderr.log` empty,
10:04:20Z to 10:27:22Z (the parent pass 488 s, the pass at h 707 s, six workers each). Its outputs are under `out/k0/`,
`out/z0c3/`, `out/z0c4/` and `out/cmd/k0/`.

| Clause | Verdict | The numbers it was scored on |
|---|---|---|
| **Z0 (1)** the parent's code is 07c's (S0′) | **holds** | S0′ lists `CLAUDE.md` alone (`out/cmd/01`, `09`). The K0 workers at the parent loaded 101 files of h, none differing between `ca1d8cfa` and h or between 07c's census tree `cc3368ce` and h; h's own `levin_quadrature.py` was not loaded; the variant was the parent's `d141a80b…` (`out/z0/z0a_imports.txt`, `out/cmd/24`) |
| **Z0 (2)** the harness reproduces 07c's census at the parent | **holds** | 100 of 100 K0 units bit-identical to 07c's census: 2,110 calls (566 group), 51,687 returned regions. Only the four new count keys were set aside (None at the parent on every call; 0 of them in 07c's records); 15 workers' evidence all holds, module `d141a80b…` (`out/k0/compare_z0b.json`) |
| **Z0 (3)** the instrument changes nothing | **holds** (reading of deviation 4, provisional) | `h-1e-7-0-12851` (the change acts in all 21 calls; 7 calls route-changed by 07a's tally) and `h-1e-7-2-1634` (23 calls: the change acts in its 3 group calls, #0–#2, and not in its 20 analytic calls, #3–#22, `num_cc_solves` 0) are IDENTICAL with the instruments on and off, whole; so each of the 20 untouched calls is identical too. The four counts are equal in both runs. 07a's, 07b's and 07c's instruments on every call of the run ON (07c's counts equal the result's), on none of the run OFF (`out/z0c3/compare_instr.json`) |
| **Z0 (4)** the new code is deterministic | **holds** | `h-1e-7-0-12851`, run twice in two fresh workers, identical on every key (`out/z0c4/compare_det.json`) |
| **Z0 (5)** the projection within 48 h | **holds** | Central 81,345 s (22.6 h; schedule model, ρ by rtol and the 720). Highest margin 86,663 s (24.1 h; overhead scaled, bootstrap 97.5th percentile). No unit projected over 300 s (largest K0 unit wall at h 50.9 s; largest unit ratio 2.77). 07c's shortfall 0.995 is below 1 and not applied. Conditions factor 1.004 (`out/census_projection.json`) |

**The projection's basis** (`scripts/census_projection_07d.py`, `out/cmd/25`):
- A unit's time t is `wall_s` plus its post-section records (07b's definition). Over the 100 K0 units: 07c's census
  1,516.2 s, K0 at the parent 1,522.1 s, K0 at h 2,917.2 s.
  - h over the parent: 1.917. h over 07c's census: 1.924.
  - On `wall_s` alone: h over 07c's census 2.133, the parent over 07c's census 1.000.
- **The conditions factor** (K0 at the parent over 07c's census, the same units, the same code) is 1.004 overall (1e-7
  0.988, 1e-8 1.023). Corrected for it, the central figure is 81,029 s. The verdict reads the uncorrected figures.
- ρ by class (rtol, in the 720): 1e-7 1.84 / 1.77, 1e-8 2.05 / 2.02. The machine load average was 6–13 during the K0
  run; the parent pass and the pass at h ran one after the other under it.
- §9.4.4's central figure was about 28 h (2.32× on Part A′'s 4,220 calls). The census-weighted K0 figure is lower
  because the post-section records and the rebuild do not scale.

**Descriptive, from K0 at h** (`out/k0/compare_k0_h_calls.json`, `.calls.jsonl`; not a prediction):

| rtol, kind | calls | acted (`num_cc_solves` > 0) | CC solves | calls with a route change / route changes | calls with the noise set / noise-set solves | resampled | acted calls equal to 07c in the five | regions h / 07c |
|---|---|---|---|---|---|---|---|---|
| 1e-7 analytic | 792 | 606 | 4,129 | 550 / 879 | 248 / 322 | 0 | 241 | 8,063 / 8,284 |
| 1e-7 group | 293 | 287 | 58,014 | 271 / 9,942 | 287 / 52,948 | 0 | 0 | 13,618 / 16,722 |
| 1e-8 analytic | 752 | 580 | 4,771 | 536 / 841 | 239 / 323 | 0 | 219 | 8,665 / 8,914 |
| 1e-8 group | 273 | 269 | 63,460 | 253 / 9,507 | 269 / 57,188 | 0 | 0 | 14,227 / 17,767 |
| **all** | **2,110** | **1,742** | **130,374** | **1,610 / 21,169** | **1,043 / 110,781** | **0** | **460** | **44,573 / 51,687 (0.862)** |

- **Untouched calls:** 368, the same count the prediction from 07c's records gave. All 368 equal 07c's in Z1's five
  outputs. Each whole record differs from 07c's in exactly two paths, `route_07a.min_margin_6pi_same.margin` (`.hex`,
  `.repr`). That is 07a's diagnostic, whose margin is now taken from the gate's threshold ($10\pi$, `SIX_07A`); it is not
  a call output.
- **`converged` against 07c's:** none newly unconverged. 8 group calls newly converged, in 5 units:
  - `h-1e-7-1-37614` #2, #3;
  - `h-1e-7-2-35010` #4;
  - `h-1e-7-3-34738` #2, #3;
  - `h-1e-8-0-13772` #1;
  - `h-1e-8-0-38451` #2, #3.

  Each has 121–625 CC solves. Unconverged K0 calls: 07c 8, h 0.
- **Units:** 3 K0 units have no Levin call. No unit with a Levin call is untouched in every call.

**The predictions:** `state/predictions.md`, SHA-256 `4a79e565b7f491f58d21bb46395e88464330daa31197667bd669f00bcb16778c`, mode
0444, mtime 2026-11-25T10:30:34.442466Z (`out/cmd/26`, `27`). It was written after the last Z0 output (10:27:21Z) and
before any census run.
- Parts 1–4 are the prompt's text, copied unchanged by line range and checked as substrings of the prompt and the file:
  - §6's predictions and descriptive items, lines 736–761;
  - §9.4.5, lines 1162–1199, with the review table;
  - §9.4.7, lines 1236–1240;
  - §8's Part C stops, lines 782–786.
- Part 5 is this agent's reading of each rule, labelled as such. Part 6 states Z0 and the projection as they stood.

**Provenance of the k0 run.** The registry's manifest records `git_head` `28ebaf07` (`git_dirty` false), the main
checkout's HEAD, because the driver's cwd is under `var/` in the main checkout. 07c's k0 run and the rehearsal's replay
carry the same. The tree the computation ran in is recorded by the workers:
- each of the 36 worker hellos (`state/k0/*/*/emit.jsonl`, `state/z0c3/*/*/emit.jsonl`, `state/z0c4/*/*/emit.jsonl`)
  records `head` = `expected_sha` = `80804e750add…`, `status_short` empty and `all_in_tree` true;
- the module is `90e2cd3a…` (`CC_GATE_PHASE_VARIATION` 31.4159…) at h and `d141a80b…` at the parent;
- compare_07d.py checks this on every worker (`worker_evidence_all_hold` true in `out/k0/compare_z0b.json`,
  `out/k0/compare_k0_h_calls.json`, `out/z0c3/compare_instr.json` and `out/z0c4/compare_det.json`);
- every compare and select output's header records h's HEAD `80804e75`, clean.

`out/cmd/28` lists the manifest's fields and the hellos.

**Read only and unchanged at stop 2:**
- The scratch copy is EQUAL to its before-hash and its certification (`out/cmd/29`–`29c`).
- 07c's census, K0 runs and records, the V93T10 replays and 07d's measurement, measurement-a2 and rehearsal records all
  hold, EQUAL before and at stop 2. The rehearsal records also did not change (`out/cmd/30`, `30b`).
- h is clean with `--ignored`, with no `__pycache__`. The main checkout is at `28ebaf07`, clean.
- The registry holds 113 runs, all finished (`out/cmd/31`).
- Disk: 110 GB free.

**Scripts at stop 2:** `out/scripts_diff_at_stop2.txt` (`6ef1d681…`, `out/cmd/32b`), against 07c's copy.
`launch_census_07d.py` is written and not run.

### Deviations (continued from 7)

8. **`census_projection_07d.py`** is 07c's model re-based on 07c's census. 07c's own shortfall (0.995) is below 1. It is
   reported and applied as max(1, it), so it never shrinks the figure. The conditions factor and the corrected central
   figure are added, as the coordinator asked. IMPLEMENTATION CHOICE.
9. **07a's route tally reads the gate's threshold** (deviation 1's `SIX_07A`). So on untouched calls the harness's own
   diagnostic `route_07a.min_margin_6pi_same.margin` differs from 07c's, and only that. It is reported under Z1 as
   descriptive, not as a call output. STRUCTURALLY REQUIRED (the module has no `SIX_PI`; the dispatch directs the read).
10. **`predictions.md` is copied by line range**, each range checked against its first and last lines (07c copied by
    opening and closing strings), and adds §9.4.7's and §8's Part C blocks and parts 5–6. IMPLEMENTATION CHOICE.
11. **The registry's `git_head` for the k0 run is the main checkout's (`28ebaf07`), not h's.** runregistrykit takes the
    head of the driver's cwd, which is under the main checkout's `var/`. The workers' hello evidence proves h at
    `80804e75`. STRUCTURALLY REQUIRED (the registry has no field for another tree; the records must live in `var/`).
12. **Stop 2's checks ran in the session through `rec.sh`**, not as registered runs. The longest (the hashes) took about
    1 minute. IMPLEMENTATION CHOICE.
13. **`KEPT_ON_MAC_STUDIO.txt` is not yet written.** It is written at the end, over the census's records too.
    IMPLEMENTATION CHOICE.

### Observations not acted on (so far)

1. **The change acts in 1,742 of 2,110 K0 calls (83%)**, and in every K0 unit that has a Levin call. On group calls it
   acts in 556 of 566, with 52–57 thousand noise-set solves at each rtol. No acted group call equals 07c's in Z1's five
   outputs.
2. **The noise term sets the declaration on most group Clenshaw–Curtis solves.** On group calls it sets 110,136 of
   121,474 CC solves (91%); on analytic calls 645 of 8,900 (7%).
3. **`num_cc_resampled` is 0 on every K0 call**, as R33's replay found.

### State handed on (at stop 2)

- **Nothing is running.** The k0 run is `done`. No lock was taken.
- **The census is not launched.** It waits on the user's word, and on the user's ruling on deviation 4 (Z0 (3)'s quiet
  unit). The launch command: `scripts/launch_census_07d.py 81345 86663`.

### The launch (after stop 2)

- **The user's word at stop 2**, relayed by the coordinator: *"Yes, accept the Z0(3) reading and launch the census"*.
- **Deviation 4 is accepted** (STRUCTURALLY REQUIRED). Z0 (3)'s quiet unit is `h-1e-7-2-1634`, the K0 unit with the most
  untouched calls (20 of 23), because no unit in 07c's census is untouched in every Levin call.
- `out/cmd/33`: the registry before the launch holds 113 runs, all finished.
- `out/cmd/34`: `scripts/launch_census_07d.py 81345 86663` at 2026-11-25T13:18:37Z.
  - The run is `levin-phase-floor-07d-census-20261125T131837`; `sh` pid 80378; driver pid 80383.
  - `run_census.py` `ecc4ac66…`; the module `90e2cd3a…`, no variant; 18,560 units expected.
  - The scripts' SHA-256 at the launch are in `state/scripts_sha256_at_census_launch.txt`.
- `out/cmd/35`: one check, 4 s after the launch.
  - `state` is running; pid 80383; heartbeat 2026-11-25T13:18:37Z, stage "started worker 1e-7-k2_302 (1160 units)".
  - Six 1e-7 workers have started (pids 80387–80392); `stderr.log` is empty.
  - No checkpoint line yet.
  - The worktree's `status --short --ignored` has 0 lines.

### The census's end, and the stop checks (on the coordinator's resume)

**The run.** `levin-phase-floor-07d-census-20261125T131837` is `done`, exit 0 (`out/cmd/40`):
- 18,560 of 18,560 units, 0 in error, 0 over budget; all 16 workers exited 0;
- `stderr.log` empty; checkpoint 3,414,675,409 bytes, 18,560 lines, SHA-256 `529ed915…` (`out/census_run_files.sha256`,
  `out/cmd/45b`);
- wall 79,457 s (22.07 h), from the manifest's `created` (2026-11-25T13:18:37Z) to the last heartbeat
  (2026-11-26T11:22:54Z).

**Z1's stop check** (`out/stop3/compare_census_calls.json`, `.calls.jsonl`; `out/cmd/46`). Every untouched call equals
07c's call in all five outputs. No stop.

| rtol, kind | untouched (`num_cc_solves` 0) | of these equal to 07c's in the five | acted | acted but equal in the five |
|---|---|---|---|---|
| 1e-7 analytic | 31,182 | 31,182 | 76,234 | 31,256 |
| 1e-7 group | 2,574 | 2,574 | 34,751 | 0 |
| 1e-8 analytic | 31,182 | 31,182 | 76,234 | 30,976 |
| 1e-8 group | 2,559 | 2,559 | 34,766 | 0 |
| **all** | **67,497** | **67,497** | **221,985** | **62,232** |

- Every untouched call's whole record differs from 07c's in exactly two paths,
  `route_07a.min_margin_6pi_same.margin` (`.hex`, `.repr`). That is 07a's diagnostic, whose margin now reads the gate's
  threshold (deviation 9); it is not a call output.
- 0 calls lack the counts. All 18,560 units: module `90e2cd3a` from the tree, no variant, h clean at its SHA, no
  foreign module. All 16 workers' evidence holds.
- The units all of whose Levin calls are untouched are 2,215 at each rtol. None has a Levin call. All 4,430 equal 07c's
  in `total` and `total_abserr`, and whole.

**Z8's stop check** (`out/stop3/z8.json`; `out/cmd/47`).
- 4,220 replay files, each equal to its SHA-256 and size in `KEPT_REPLAYS_ON_MAC_STUDIO/V93T10.txt`.
- `R:r31` is set aside: R31's rehearsal row, `r32:h-1e-7-3-122`, not a census call. That leaves 4,219 records naming
  4,204 distinct census calls.
- Every record's mapping is confirmed: its `census` field equals 07c's census call so named.
- 4,219 of 4,219 equal the census call in value and abserr (hex), `converged`, `num_regions` and max depth.
- The change acts in 3,624 of them and not in 595. Part A′ found 3,625 and 595; its 3,625 count `R:r31`. No stop.

**Descriptive at the stop check** (`out/stop3/stop3.json`, `out/stop3/newly_unconverged.md`; `out/cmd/48`).
- `converged` against 07c's census, newly unconverged: **10 group calls**. Each is a budget miss: no untrusted leaf, no
  leaf at depth 20, and the change acts in it.

  | call | abserr / request | CC solves / route changes / noise set / resampled | regions 07d / 07c | depth 07d / 07c |
  |---|---|---|---|---|
  | `h-1e-7-0-14051` group #6 (G-q-r) | 1.9137 | 1928 / 216 / 1668 / 0 | 592 / 371 | 15 / 15 |
  | `h-1e-8-0-14051` group #6 (G-q-r) | 1.9132 | 1928 / 216 / 1668 / 0 | 591 / 371 | 15 / 15 |
  | `h-1e-8-0-12660` group #0 (G) | 1.5400 | 753 / 1 / 433 / 0 | 166 / 78 | 12 / 7 |
  | `h-1e-8-0-12720` group #4 (G+q-r) | 1.0006 | 582 / 72 / 479 / 0 | 103 / 167 | 12 / 14 |
  | `h-1e-8-0-12858` group #0 (G) | 1.4971 | 737 / 1 / 430 / 0 | 162 / 79 | 9 / 7 |
  | `h-1e-8-0-14312` group #5 (G-q+r) | 1.2555 | 3483 / 267 / 2896 / 0 | 688 / 293 | 16 / 17 |
  | `h-1e-8-0-33925` group #0 (G) | 1.6607 | 757 / 1 / 433 / 0 | 167 / 79 | 9 / 7 |
  | `h-1e-8-1-10926` group #6 (G-q-r) | 1.0003 | 162 / 28 / 159 / 0 | 26 / 42 | 5 / 10 |
  | `h-1e-8-1-11248` group #4 (G+q-r) | 5.4610 | 1891 / 222 / 1618 / 0 | 576 / 109 | 16 / 13 |
  | `h-1e-8-3-38017` group #4 (G-q-r) | 1.0002 | 370 / 51 / 337 / 0 | 83 / 94 | 12 / 13 |

  `h-1e-8-1-11248` #4 carries a stopped trusted Clenshaw–Curtis leaf at depth 9 (r 1.0, share 0.899). The other nine
  have no stopped leaf.
- **Newly converged:** 172 group calls (82 at 1e-7, 90 at 1e-8). No analytic call is unconverged under either code.
- **Read only and unchanged after the census** (`out/cmd/41`–`45`):
  - the scratch copy is EQUAL to its certification and to its before-hash; `shasum -c` gives 5 OK;
  - 07c's census and K0 runs and records, the V93T10 replays, and 07d's Part A, Part A′ and rehearsal records all hold,
    EQUAL before and after.

### Z1–Z8 scored (on the user's word)

State: `state/predictions.md` (`4a79e565…`, unchanged since 2026-11-25T10:30:34Z; `out/cmd/66`). Each verdict is against
its rule as written there (part 5's reading) and in the prompt. The summary is `out/scores/summary.json`
(`out/cmd/55b`).

| Prediction | Verdict | The numbers it was scored on |
|---|---|---|
| **Z1** nothing else moves | **holds** | 67,497 untouched calls (`num_cc_solves` 0): 33,756 at 1e-7 (31,182 analytic, 2,574 group) and 33,741 at 1e-8 (31,182, 2,559). All equal 07c's in value, abserr, `converged`, `num_regions` and max depth (hex). The 2,215 + 2,215 units untouched in every call have no Levin call; all equal 07c's in both totals. 0 calls lack the counts. Coverage 23.3% of calls |
| **Z2** no Levin leaf across a stationary point | **holds** | 0 Levin leaves listed. Window leaves listed: 1,682 (analytic, 1e-7), 526 (group, each rtol), as at 07c |
| **Z3** every phase with something to locate is located | **holds** | 30,318 calls scored, 0 violations. 784 set aside (392 group calls per rtol), each `zero_rate` with no sign change |
| **Z4** honest where referenced | **holds** (R2-28 as §9.4.5 predicted) | 432 scorings: 421 honest, 1 unconverged, 6 reported and not scored, 4 converged and dishonest, all four R2-28. **(a)** 07b's U4's 190: 181 honest; 6 not scored (R2-27, R2-29, R3a-0-33666-a13, each at both rtols; stated error at most 0.107 of the abserr, above the 1/100 the rule allows); R2-28 and R2-28~o converged and dishonest at **1.1001**. **(b)** 07c Part A's 122: R4 59 honest and 1 unconverged (`c-1e-8-3-13490-2`, 0.0035); R5 60 honest; R2-28's census call at both rtols converged and dishonest at **1.1001** (`c-1e-7-0-13757-5`, `c-1e-8-0-13757-5`; 07c 1.1434). **(c)** 07d Part A's (Rt) and (Ra): 120 of 120 honest (Rt, Rt~o, Ra, Ra~o 30 each); the change acts in 98 of them, 94 route-changed; largest ratio 0.888. No other converged dishonest call. Largest honest ratio 0.964 (`R2-08~o`, 07c 0.805). `R:a:W2-0-12977-5` honest at **0.04976** (predicted 0.0498) |
| **Z5** the gate is consistent; the guard a backstop (gated solves, at $10\pi$) | **holds** | 0 node-partition sums on gated solves, 0 Clenshaw–Curtis regions with a Levin half, 0 guarded regions. Descriptive: 16,340 forced solves took the node-partition sum (07c: 18,238) |
| **Z6** 06b's 24 honest or unconverged | **holds** (as predicted) | 24 of 24 honest and converged; ratios 1.81×10⁻⁵–0.964 (07c: 1.58×10⁻⁵–0.828). The largest is `b-1e-7-3-37351` #1, 0.964 (07c 0.731) |
| **Z7** the pairs | **holds** (as predicted) | 2,484 of 2,484 pairs have r_g ≤ 1, 0 unpaired; largest 0.433 (07c 0.467). `3-14501` 0.00059, `3-35006` 0.00059 (07c 0.00046, 0.00057). 3 pairs have an unconverged member (07c: 11) |
| **Z8** the code is V93T10 | **holds** | 4,219 of 4,219 census records of V93T10's replays (4,204 distinct census calls; `R:r31` set aside, not a census call) equal the census in all five outputs. The change acts in 3,624 of them |

#### Descriptive (§6 and §9.4.5; not scored)

- **Where the change acts** (`num_cc_solves` > 0): 221,985 of 289,482 calls (76.7%).

  | rtol, kind | calls | acted | route-changed calls / regions | noise-set calls | resampled |
  |---|---|---|---|---|---|
  | 1e-7 analytic | 107,416 | 76,234 | 65,828 / 102,904 | 31,295 | 0 |
  | 1e-7 group | 37,325 | 34,751 | 31,364 / 1,065,166 | 34,751 | 0 |
  | 1e-8 analytic | 107,416 | 76,234 | 65,828 / 102,904 | 31,295 | 0 |
  | 1e-8 group | 37,325 | 34,766 | 31,380 / 1,073,006 | 34,766 | 0 |

  - **Clenshaw–Curtis solves:** 13,698,101. The noise term sets the declaration on 11,610,586 of them (84.8%).
    `num_cc_resampled` is 0 on every call.
  - **By band:** seam 117,234 of 149,482 calls (78%), mid 68,822 of 92,400 (74%), low 35,929 of 47,600 (75%).
  - **By k:** from 58% of calls (k = 3×10⁸) to 86% (k ≈ 3.1×10⁶).
  - **By 07c's class of the call** (its stop): untouched at 07c, 163,746 of 207,310; acted at 07c, 58,239 of 82,172.
  - **Windows:** all 7,300 calls with a window are acted. **The 720:** 29,182 of 30,240.
  - Tables by rtol × kind × band and rtol × kind × k are in `out/scores/summary.json` `where_the_change_acts`.
- **Route changes:** Levin → Clenshaw–Curtis in 2,343,980 regions of 194,400 calls (`num_cc_gate_route_changes`). The
  other direction is not possible: the gate's threshold rose, and nothing counts it.
- **`converged` against 07c's:**
  - newly unconverged 10 (listed above);
  - newly converged 172, all group calls the change acts in;
  - unconverged under both 6 (1e-8 group).
- **`converged` against 07b's:** newly unconverged 10 (the same ten); newly converged 365 (179 at 1e-7, 186 at 1e-8).
- **Unconverged calls:** 07d 1 + 15 (1e-7 + 1e-8), all group; 07c 82 + 96.
- **Rows with a leaf at depth 20:** 0 at 1e-7 and 1 at 1e-8 (07c: 77 and 83).
- **Rows' `total_converged`:** 124 false → true, 10 true → false.
- **Row totals against 07c's:** 13,582 rows differ. Their move over 07c's `total_abserr` has median 0.0029, p99 0.66
  and maximum 1.11; 14 rows move by more than it.
- **abserr against 07c's:**
  - untouched calls: equal.
  - acted analytic calls: median 1.00, p10 0.20–0.24, p99 7.1–7.2, maximum 2,555.
  - acted group calls: median 1.02, p01 0.19, p99 41, maximum 57,180 (1e-7) and 27,133 (1e-8).
  - 38 calls exceed 1,000×, every one converged under both codes. The largest is `h-1e-7-2-33388` #0, abserr
    1.05×10⁻³⁴ against 1.9×10⁻³⁹.
- **Values moved past the sum** of the two codes' abserrs:
  - against 07c's: **7 group calls**, all converged under both, move over the sum 1.02–2.21:
    - `h-1e-8-3-13905` #2 and #3;
    - `h-1e-8-0-33853` #4;
    - `h-1e-8-0-12591` #5;
    - `h-1e-8-3-37337` #1;
    - `h-1e-7-0-12977` #3;
    - `h-1e-8-0-33699` #4.
  - against 07b's: 7.
- **Chase stops against 07c's** (the result's counts; the stopped leaves' e′ as returned from the stop instrument in
  both codes' pickles):

  | | 07c | 07d |
  |---|---|---|
  | stops | 90,176 | 87,498 |
  | stopped leaves | 977,289 | 918,461 |
  | bisections counted | 1,281,813 | 1,226,765 |
  | sum of stopped leaves' e′ | 7.00×10⁻¹⁸ | 3.42×10⁻¹⁹ |

- **Window stops against 07c's** (`guard_07.n_windows_stopped`): 2,483 → 314. Group: 796 → 29 at 1e-7 and 785 → 31 at
  1e-8. Analytic: 451 → 127 at each rtol. 2,321 calls have a different count.
- **Cost** (`out/stop3/stop3.json`; §9.4.4):

  | | 07d | 07c | ratio |
  |---|---|---|---|
  | census wall | 79,457 s (22.07 h) | 43,080 s | 1.844 |
  | against the projection | 0.977 of the central 81,345 s; 0.917 of the highest margin 86,663 s | | |
  | against §9.4.4 | about 28 h central (2.32× on Part A′'s sample) | | 0.79 of it |
  | unit wall, 1e-7 | 105,027 s | 49,405 s | 2.126 |
  | unit wall, 1e-8 | 109,477 s | 49,325 s | 2.219 |
  | unit time with post sections, 1e-7 / 1e-8 | 169,279 / 144,006 s | 94,103 / 71,032 s | 1.80 / 2.03 |
  | largest unit wall | 74.8 s | 40.0 s | |
  | regions, all calls | 5,006,551 | 5,536,209 | 0.904 |
  | regions by rtol and kind | 1e-7 analytic 0.973, 1e-7 group 0.868, 1e-8 analytic 0.971, 1e-8 group 0.859 | | |

  0 units were over budget.

#### Deviations since stop 2 (numbered on from 13)

14. **Two failed attempts, each re-run.** UNINTENDED DRIFT (failed attempts).
    - The first Z1 comparison was written with `PYTHONPATH=$T:scripts`; zsh read `:s` as a modifier ("bad
      substitution"), as 07c's deviation 13 records. It never ran and left no record. It was re-run with the path in
      a quoted variable as `out/cmd/46`.
    - The first `summarise_07d.py` built a set inside a per-unit loop and ran quadratically. It was stopped after
      about 3 minutes with nothing written (`out/cmd/55_summarise_aborted.txt`), fixed, and re-run as `out/cmd/55b`.
15. **Z8's population** is the 4,220 files less `R:r31` (R31's rehearsal row, captured from R32, not a census call): 4,219
    records naming 4,204 distinct census calls. The dispatch's "4,205 calls" counts `R:r31`. As fixed in predictions
    part 5. IMPLEMENTATION CHOICE.
16. **Z8's mapping** is Part A's manifests (`calls_07d*.json`), the ones Part A′'s replays read. It is confirmed on
    every record by its `census` field against 07c's census. IMPLEMENTATION CHOICE.
17. **Z4 (c)** is the 120 entries of sets Rt, Rt~o, Ra and Ra~o of Part A's `out/tables/scores_07d.json`, on Part A's
    references.
    - Part A's whole referenced population (424 census entries) is scored beside it, descriptively. It agrees: only
      R2-28's four entries are converged and dishonest; one call is unconverged.
    - `R:a:W2-0-12977-5`'s verdict is read from it.

    IMPLEMENTATION CHOICE.
18. **Z4 (b)'s R5 rule** keeps 07a's abserr in the minimum, as 07c's form did, with 07c's census as the other code.
    IMPLEMENTATION CHOICE.
19. **Scorers, each copied from 07c's census harness and changed where marked "prompt 07d":**
    - `score_07d.py` adds `r07d`: the four counts, window stops and chase stops at both codes, and the stopped leaves'
      e′ from both codes' pickles;
    - `score_v4_07d.py`, `score_refs_07d.py`, `score_refs_partA_07d.py`, `xcheck_07d.py`, `stop3_07d.py` and
      `kept_list_07d.py`.

    New: `score_z8_07d.py`, `score_refs_rtra_07d.py` and `summarise_07d.py`. The summariser keeps 07c's Z2/Z3/Z5
    extraction unchanged. It drops 07c's Y9, which has no Z counterpart. IMPLEMENTATION CHOICE.
20. **"Class" in the descriptive tables** is read as 07c's class of the call (its stop counts), beside kind, window, the
    720, band and k. IMPLEMENTATION CHOICE.
21. **The stop checks and the scoring ran in the session through `rec.sh`**, not as registered runs. The longest (Z1's
    comparison) took 3.5 minutes. IMPLEMENTATION CHOICE.
22. **`KEPT_ON_MAC_STUDIO.txt` keeps, by judgment and not by size, the raw worker streams and unit records** of the Z0
    and smoke runs (`emit.jsonl`, `units.jsonl` under `state/`). Their verdicts are in `out/`. IMPLEMENTATION CHOICE.

#### Verification performed (final)

`verification.md` has the account. In brief:
- **The trees:** h is at `80804e75`, clean with `--ignored` (0 lines) and no `__pycache__`, at every check and at the
  end. The main checkout is at `28ebaf07`, clean (`out/cmd/66`).
- **Every census worker:** module `90e2cd3a` from the tree, no variant, h clean at its SHA, no Ray, no foreign module
  (18,560 of 18,560 units' evidence; 16 workers).
- **The census's scripts:** all 255 equal their SHA-256 at the launch (`out/cmd/67b`).
- **The scratch copy:** EQUAL to its certification and to its before-hash, after the census and at the end. `shasum -c`
  against 06e's after-hashes OK (5).
- **07c's census and K0 runs and records, the V93T10 replays, and 07d's Part A, Part A′ and rehearsal records:**
  before, at stop 2, after the census and at the end, every hash EQUAL (`out/runs_hashed_{before,stop2,after,end}.txt`).
- **The registry:** 114 runs, all finished (`out/cmd/65`). No lock was taken.

#### Observations not acted on (final; proposed in `issues.md`)

1. **The noise term raises many acted calls' declarations, some by orders of magnitude.**
   - It sets 84.8% of the census's 13.7 million Clenshaw–Curtis declarations.
   - The acted group calls' abserr has p99 41× 07c's.
   - 38 calls exceed 1,000×, the largest 57,180×. All are converged under both codes, with abserr near 10⁻³⁴–10⁻³⁰.
   - This is accuracy claimed, not honesty.
2. **Seven group calls move past the sum of 07c's and 07d's abserrs**, converged under both (move over the sum
   1.02–2.21).
   - So one code's declaration understates on each.
   - None is referenced.
   - `h-1e-7-0-12977` #3 is in the W2 call's unit.
3. **Ten group calls are newly unconverged.** All are budget misses at 1.0002–5.46 of the request, with no untrusted
   leaf and no leaf at depth 20. Nine have no stopped leaf.
4. **The largest honest ratios rose toward 1** (not attributed, per the dispatch):
   - Z6's largest: 0.828 → 0.964;
   - Z4's largest: 0.805 → 0.964.
5. **No unit with a Levin call is untouched in every call**, so Z1's row clause is vacuous here (deviation 4's cause).
   A later census's "nothing else moves" clause at unit level needs another reading.
6. **07a's diagnostic `route_07a.min_margin_6pi_same` now reads the 10π gate.** Its name and its 07c values are 6π's. A
   reader comparing the two codes' margins compares different thresholds.

#### State handed on

- **Nothing is running.** Both registered runs are `done`:
  - `levin-phase-floor-07d-k0-20261125T100420` (11/11);
  - `levin-phase-floor-07d-census-20261125T131837` (18,560/18,560).

  No lock was taken.
- **Kept on the Mac Studio** (`KEPT_ON_MAC_STUDIO.txt`):
  - the census run directory in full: **prompt 08's "before"**;
  - the k0 run directory;
  - every pickle, every file over 2 MB, and the raw worker streams under `census/`.
- **Read only and unchanged:** the scratch copy, 07c's census and K0 runs and records, the V93T10 replays, and 07d's Part
  A, Part A′ and rehearsal records, by hash.
- **Issues:** proposed in `issues.md`, for the laptop and the user.
- **No commit, no push.**

## levin-phase-floor 07d, refs7: references for seven census calls — log of the refs7 agent

**Subject:** the seven converged group calls whose values moved between 07c's census and 07d's census by more than the
sum of both codes' abserrs (the brief's table). Capture each at 07d's code, check it bit for bit against 07d's census, take
07d Part A's reference readings of it (split FCC r1/r2, QAWO r1/r2 where projected at 30 min or less), and score both codes.

Run on the Mac Studio (mps026298), Python 3.13.16, from the worktree `/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7`
detached at `80804e75` (07d's code `2e6fee05`, `AdaptiveLevin/levin_quadrature.py` `90e2cd3a…`, `tools/filon_reference.py`
`d37e633b…`, the file 07d Part A recorded). Records: `/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/refs7/`.
Started 2026-11-26T13:19:08Z (`state/started_utc.txt`); scored 13:46:31Z.
**Commit:** none (records committed by the orchestrator).

**Result: 07d UNDERSTATES ON FIVE OF THE SEVEN CALLS, ALL CONVERGED, ALL DECIDED.** On `h-1e-8-0-33853` #4,
`h-1e-8-0-12591` #5, `h-1e-8-3-37337` #1, `h-1e-7-0-12977` #3 and `h-1e-8-0-33699` #4, 07d's value is off the reference by
1.68–4.18 times its own abserr, while 07c's is within 0.11 of its abserr (four within 0.045). On the other two calls,
`h-1e-8-3-13905` #2 and #3 (one integrand: every reading equal digit for digit), 07c understates (3.79) and 07d is honest
(0.00092). Every call is decided: the spread is 1.5e-7 to 5.3e-6 of |v07c − v07d|, under the 0.1 required. 07d's change
made these five converged calls dishonest.

### What shipped

Records only; no production code changed, nothing written in the worktree.
- `scripts/`: 07d's census harness (`var/levin-phase-floor-07d/census/scripts/`) copied whole, byte for byte
  (`out/scripts_07d_census_sha256_{source,as_copied}.txt`, equal); 07d Part A's scripts used here copied unchanged into
  `scripts/from_07d_measurement/` (`out/scripts_07d_measurement_sha256_{source,as_copied}.txt`, equal); and refs7's own:
  - new: `extract_refs7.py` (the seven calls from both checkpoints), `check_capture_refs7.py` (an independent check of the
    captures), `hashes_refs7.sh` (the read-only inputs before and after), `score_refs7.py` (the readings' checks and the
    scores);
  - copied from Part A, changed only where marked "refs7", each diff in `out/diff_*_refs7.txt`: `x1_capture_refs7.py`,
    `leafref_refs7.py`, `refs_feats_refs7.py`, `refs_inputs_refs7.py`, `refs_projection_refs7.py`, `plan_refs_refs7.py`,
    `launch_refs7.py`;
  - copied from Part A unchanged: `one_reading_07d.py`, `run_07d.py`.
- `state/`: `selection_refs7.json`, the captures (`capture/C00`, `capture/C01`), `rows.json` (copied from 07d's census,
  `aa523d28…`), the readings' inputs (`refs/inputs/*.pkl`) and specs (`refs/specs/*.json`), `plan_refs.json`, purpose and scope.
- `out/`: `commands.log` and `cmd/` (records 01–11, and the run's 21 commands under `cmd/refs7/`),
  `census_calls_refs7.json`, `capture_refs7.json`, `capture_check_refs7.json`, `refs/inputs_r7.json`,
  `refs/refs_projection_refs7.json`, `refs/readings/` (21 files, 28 readings), `refs7_results.json`, **`scores.json`** and
  **`scores.md`**.
- `KEPT_ON_MAC_STUDIO.txt` (every pickle and every file over 2 MB) and `COPY_BACK.txt` (everything else under this directory,
  and the run directory's records), each file with SHA-256 and size.
- Registered run `levin-phase-floor-07d-refs7-20261126T132734`: `done`, 21/21 commands exit 0, 13:27:34Z–13:44:48Z (17 min
  14 s against 18 min projected).

### Predictions and verdicts

- **The premises: hold.** From both checkpoints (SHA-256 checked before reading; record 02, `out/census_calls_refs7.json`):
  all six units are `done` at both codes; all seven calls are converged at both; each call's `notify_label` and `x_span`
  (hex) are the same at 07c and 07d; each `group` is the brief's; each ratio |v07c − v07d| / (e07c + e07d), recomputed
  exactly, is the brief's to the digits given (2.2079, 2.2079, 2.1213, 1.4717, 1.3539, 1.1409, 1.0247).
- **Each capture checks: holds, 7 of 7** (record 03): at h, no variant, two census workers (one per `k_key`, as the census
  ran), 3 min 05 s. `float.hex` of value and abserr, `converged`, `num_regions`, `max_depth` and `notify_label` equal 07d's
  census record. `check_capture_refs7.py` (record 04b) re-reads each blob (SHA-256 checked) and finds the same, plus the
  captured `x_span` equal to the census's, the tool's route `B` for each, and Ray uninitialised.
- **Projection: 0.30 h ≤ 2 h, holds** (record 06b). Part A's model, unchanged and read from the same files: 28 readings
  (21 commands), job wall 2,726 s, longest reading 419 s; three at a time × 1.2 gives 1,090 s. No QAWO reading was dropped.
  The run took 17 min 14 s.
- **Every reading checks: holds, 28 of 28** (record 09, `score_refs7.py`). Run `done`, exit 0; all 21 commands exit 0; the
  tool's SHA-256 `d37e633b…` in every reading and on disk now; each input's SHA-256 equal to its capture's and to the file
  now; each split-FCC spec and `leafref_refs7.py` unchanged since; QAWO's sid, unit, index, route (B) and Ray (uninitialised)
  as planned; split FCC one piece spanning exactly the captured `x_span`, at split ratio 1.8 (0 split edges added: no
  segment's rate varies by more than 1.8), both resolutions; each QAWO `value_30` rounds to its `value_hex`.
- **The scores** (`out/scores.json`, `out/scores.md`; reference = fccsplit-r2; ratios exact `Fraction`s, shown rounded):

| call | group | reference (fccsplit-r2) | spread | spread / abs(dv) | decided | ratio 07c | ratio 07d | understates |
|---|---|---|---|---|---|---|---|---|
| `h-1e-8-3-13905` #2 | G+q-r | 1.01025815691426918614e-22 | 1.37e-35 | 3.75e-6 | yes | 3.785 | 0.000917 | 07c |
| `h-1e-8-3-13905` #3 | G-q+r | 1.01025815691426918614e-22 | 1.37e-35 | 3.75e-6 | yes | 3.785 | 0.000917 | 07c |
| `h-1e-8-0-33853` #4 | G-q-r | -7.20063992616839375951e-25 | 1.0e-37 | 3.79e-6 | yes | 0.000180 | 4.177 | **07d** |
| `h-1e-8-0-12591` #5 | G-q+r | -1.06488546335388906642e-23 | 1.14e-36 | 4.31e-6 | yes | 0.1054 | 2.872 | **07d** |
| `h-1e-8-3-37337` #1 | G+q+r | 8.32005438162387028429e-26 | 1.54e-38 | 5.33e-6 | yes | 0.000326 | 2.987 | **07d** |
| `h-1e-7-0-12977` #3 | G+q+r | -2.57199697275919672685e-24 | 1.76e-37 | 3.96e-7 | yes | 0.0000273 | 2.348 | **07d** |
| `h-1e-8-0-33699` #4 | G-q-r | 2.89105234639353169721e-26 | 1.21e-40 | 1.51e-7 | yes | 0.04486 | 1.676 | **07d** |

  In each case one code's value sits on the reference (within 0.034 |Δv|, four of the seven within 2e-4) and the other is off by
  essentially the whole |Δv|. The abserrs barely moved between the codes (e07c/e07d 0.67–1.40). Every call also meets
  Part A's own "scored" rule (spread ≤ min(e)/100; spread/min(e) is 3.9e-7 to 2.0e-5).
- **The readings agree.** Every call's four readings lie within 5.3e-6 |Δv| of one another (and within 2.0e-5 of min(e)).
  They pair by resolution, not by method: fccsplit-r1 and QAWO-r1 agree to 1.4e-7 |Δv| or better, and fccsplit-r2 and
  QAWO-r2 to 1.6e-7 |Δv| or better, on all seven. So the spread is the r1-to-r2 step, and both methods' r2 readings
  give the same answer. None disagrees.
- **#2 and #3 of `h-1e-8-3-13905`:** all four readings are equal digit for digit (30 digits), and the census values and
  abserrs are equal at both codes. I did not show the integrands identical (deviation 12); the readings are consistent with
  their being so.

### Deviations from the brief

1. **Part A's worktree (`-lpf07d-49ce964`) has been removed**, so `leafref_refs7.py`'s and `plan_refs_refs7.py`'s `TREE` is
   this worktree. Its `tools/filon_reference.py` is the same file (`d37e633b…`, checked by `leafref_refs7.py` itself, by
   records 01 and 10, and in every reading). **STRUCTURALLY REQUIRED.**
2. **The harness is 07d's census's, not Part A's.** Part A's scripts directory holds 07c's census worker (it captured at
   07c's code). A capture here must reproduce 07d's census, so `scripts/` is 07d's census harness byte for byte, with its
   `prov.py` (tree h = this worktree), and Part A's capture and reading scripts are added beside it. **IMPLEMENTATION CHOICE.**
3. **Renamed copies.** Part A's `launch_07d.py` and `score_07d.py` share names with different census files, and its
   `leafref_07d.py` and `plan_refs_07d.py` had to change (deviation 1); so each changed script is a `*_refs7.py` copy, changed
   only where marked "refs7", with its diff in `out/`. `refs_feats_refs7.py` imports `split_steep` from `leafref_refs7` (the
   function unchanged). **IMPLEMENTATION CHOICE.**
4. **The captures come from `out/capture_refs7.json`,** not a replay manifest (Part A captured through `replay_07d.py`'s
   manifest; there is no replay here). `refs_inputs_refs7.py` and `plan_refs_refs7.py` read each call's pickle, offset,
   length and SHA-256 from it, the SHA-256 checked on read as before. **IMPLEMENTATION CHOICE.**
5. **The run's backstop was 7,200 s** (the brief's 2 h), where Part A's was its start + 34.5 h less now. It did not fire.
   Everything else in the plan is Part A's. **IMPLEMENTATION CHOICE.**
6. **An independent capture check was added** (`check_capture_refs7.py`), beyond `x1_capture`'s own tuple: the `x_span` and
   the tool's route too. **IMPLEMENTATION CHOICE.**
7. **Scripts of the brief's list not run:** `make_capture.py` (06b's W2 capture-list writer; the selection here is
   `extract_refs7.py`'s), `check_captures.py` (the region-array check against a census; the brief's tuple and deviation 6's
   check are used instead), `refs_costA_07d.py` (Route A's cost; all seven are Route B, and its output was read from Part
   A), `run_refs.py` and `launch_refs.py` (06g's driver; Part A's refs run used `launch_07d.py` and `run_07d.py`), and Part
   A's `score_07d.py` (deviation 10). **IMPLEMENTATION CHOICE.**
8. **Three faults of my own scripts, each corrected before any output was used:**
   - `check_capture_refs7.py` v1 read value and abserr as floats; the capture records them as hex strings. It stopped
     (record 04, exit 1) before writing anything; v2 (record 04b) reads both forms.
   - `refs_projection_refs7.py` v1 had a comment inside its title call (a syntax error; record 06, exit 1, nothing
     written); v2 is record 06b.
   - `refs_inputs_refs7.py` had the same fault, found by an `ast` parse before it ran.
   **UNINTENDED DRIFT.**
9. **The capture was not registered:** it took 3 min 05 s, under the brief's ~10 minutes. **IMPLEMENTATION CHOICE.**
10. **The scorer is new (`score_refs7.py`), not Part A's `score_07d.py`.** Part A's scores codes over its own sets; its
    reference rule is kept exactly (fccsplit-r2, else fcc-r2; spread = max − min over every reading). Two differences:
    - **The readings are checked** (tool, input, call, route, Ray, `value_30` against `value_hex`). Part A's `my_refs` read
      the values without checking them; the coordinator asked for the checks.
    - **The spread is computed exactly** from the 30-digit strings (Decimal, 60 digits), and the "decided" test is made on
      it as a `Fraction`. Part A's `float(max − min)` (mpmath at 40 digits) is recorded beside it as `spread_partA_float`.
    **IMPLEMENTATION CHOICE.**
11. **No smoke readings were taken** before the launch (Part A took two, its deviation 17); the run's first commands served.
    **IMPLEMENTATION CHOICE.**
12. **#3 of `h-1e-8-3-13905` was read although its integrand may equal #2's.** The brief allowed skipping it only on a
    shown identity, which was not shown; it cost one extra fccsplit and two QAWO readings. **IMPLEMENTATION CHOICE.**

13. **The copy-back lists were written twice.** v1 (record 12) hashed `out/commands.log` before `rec.sh` appended that
    command's own record, so its line for the log was stale at once. v2 (record 12b) lists `out/commands.log` and its
    own record without SHA-256 or size, as volatile; v1's lists are kept in `state/superseded/`. **UNINTENDED DRIFT.**

### Verification performed

- **Before (record 01) and after (record 10), identical but for times:** the scratch copy checks against
  `docs/levin-phase-floor/06e/review/checks/a3v2_copy_after.sha256` (5 of 5 OK; `shasum` warns of one line not in its format,
  the file's last line, the text "scratch copy: identical to preflight", and exits 0); 07d's census checkpoint `529ed915…`
  and 07c's `33d94ce2…`; the module `90e2cd3a…` and the tool `d37e633b…`; the worktree at `80804e75` with
  `status --short --ignored` empty; the main checkout at `28ebaf07` on `handover-remedial`, clean.
- **Captures:** 7 of 7 bit for bit (records 03, 04b); Ray uninitialised in both capture workers and in the check.
- **Readings:** 28 of 28 check (record 09); Ray uninitialised in every QAWO reading.
- **Registry:** before the launch, 114 runs, all finished (record 08a); after, 115, all finished, refs7 `done` 21/21
  (record 11). One check after the launch, none during the run. No Ray process and no run process left after it.
- **Process limit:** three readings at a time with two workers each; nothing else of mine computed during the run.
- **Floats** compared by `float.hex`; scores in exact `Fraction`s.

### Observations not acted on

1. **07d's change makes five converged census calls dishonest** (ratios 1.68–4.18), each of which 07c gets right. Each 07d
   value moves by 2.5e-8 to 1.7e-7 relative while its abserr stays within a factor 1.5 of 07c's. This is the finding the
   brief asked to flag; it should become a §3 issue on 07d's board (the orchestrator's to open).
2. **07c understates on `h-1e-8-3-13905` #2/#3** (ratio 3.79), and 07d fixes it. So the seven split 2 for 07d, 5 against it.
3. **`h-1e-7-0-12977` #3's relative move is 1.73e-7, not about 3–4e-8.** The brief's "about 3–4e-8" holds for the six 1e-8
   calls (2.5e-8 to 3.7e-8); this one is at rtol 1e-7.
4. **The two resolutions differ by more than the two methods do:** fccsplit and QAWO agree at each resolution to about 1.5e-7
   |Δv|, while r1 and r2 differ by about 4e-6 |Δv| (about 1.3e-13 relative). The spread is dominated by resolution, not
   method.

### State handed on

- Run `levin-phase-floor-07d-refs7-20261126T132734`: `done`, exit 0, 21/21. No run of mine is live; no lock was taken; no Ray
  was started.
- The worktree is unchanged (`status --short --ignored` empty at record 12a, the last check before the lists); the main
  checkout is unchanged.
- `KEPT_ON_MAC_STUDIO.txt` lists the 11 pickles and `state/rows.json` (over 2 MB); `COPY_BACK.txt` lists the rest
  (record 12b), `out/commands.log` and record 12b's own file as volatile, without SHA-256.

## levin-phase-floor 07d, diag5: why 07d understates on five converged census calls — log of the diag5 agent

**Subject:** the brief `state/brief_orchestrator.md` (the Mac Studio orchestrator's, 2026-11-30): replay the five calls
07d's census gets wrong and the control at both codes, dissect each leaf, reference the leaves, and classify.

Run on the Mac Studio (mps026298), Python 3.13.16, from the worktree `/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7`
detached at `80804e75` (07d's code `2e6fee05`, `AdaptiveLevin/levin_quadrature.py` `90e2cd3a…`, `tools/filon_reference.py`
`d37e633b…`); 07c's module `d141a80b…` from `git --no-optional-locks show ca1d8cfa:…` into `state/variants/`. Records:
`/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/diag5/`. Started 2026-11-30T10:02:42Z
(`state/started_utc.txt`). Ray-free; no lock taken. **Commit:** none.

**Result: NO STOP. In each of the five calls one coarse, trusted Levin leaf carries the whole error (shares 0.967–1.004),
its declaration max(abserr, δ1)/(1 − r) understating 2.6–15 times; no CC leaf is at fault.** The leaf's solve, halves
and quarters are bit-identical at the two codes and share one error that δ1 and δ2 cannot see (each span holds 79–137
table knots). 07c bisected the leaf only because its budget was still open (33853, 12591, 33699) or because a quarter
of V 9.2π / 9.95π, Levin at 07c and CC₉₃ at 07d, made 07c's trust check fail (37337, 12977). The control is the mirror
image (07c's leaf, V/π 450, 178 knots, ×9.9; 07d bisected it with Σe' 0.4% over its request). Class (b) on all five;
not (a), not (c). Details: `out/classification.md`.

### What shipped

Records only; no production code changed; nothing written in the worktree or the main checkout's tracked files.
- `scripts/`: copies, byte for byte (`out/scripts_sha256_{source,as_copied}.txt`, 27 pairs, equal):
  `from_07d_a2/` (Part A′'s replay_07d, replay_a2, variant_loader, leafref_v4, prov, leaf_a2, decl93_a2, probe_v4_cost,
  checkrepro_a2), `from_07d_a2_addendum/` (ref48_add, probe_cost_add, dissect_b, check_b_region, quarter_b),
  `from_07d_census/` (07d's census worker.py, prov.py, harness.py), `from_07d_review/` (newly_unconverged.py),
  `from_refs7/` (rec.sh, hashes_refs7.sh, x1_capture_refs7, check_capture_refs7, launch_refs7, run_07d), and `rec.sh`,
  `run_07d.py` and `launch_diag5.py` (= launch_refs7.py, renamed only) used as they are. Changed copy: `hashes_diag5.sh`
  (from hashes_refs7.sh, lines marked "diag5", diff `out/diff_hashes_diag5.txt`). New: `copy_scripts_diag5.sh`,
  `replay_diag5.py`, `census_arrays_diag5.py`, `refs_diag5.py`, `trajectory_diag5.py`, `tables_diag5.py`,
  `culprits_diag5.py`, `recheck_diag5.py`, `kept_diag5.py`. No script of the source directories was edited.
- `state/`: the 07c module copy, the reference plans (`plan_refs_diag5*.json`), the run plans and purpose/scope texts,
  `superseded/` (culprits v1).
- `out/`: `replays/{07d,07c}/` (12), `trajectory/{07d,07c}/` (12), `refs/{07d,07c}/` (841 leaf references),
  `refs_recheck/` (29), `tables_diag5.json`, **`calls_diag5.md`** (per-call table), **`leaves_<call>.md`** and
  **`leaves_diag5.json`** (leaf tables), **`culprits_diag5.{md,json}`**, **`classification.md`**, `recheck_diag5.json`,
  projections and probes, `cmd/` and `commands.log`, `diag5_results*.json`.
- Registered runs `levin-phase-floor-07d-diag5-20261130T102346` (`failed`, see deviation 7) and
  `levin-phase-floor-07d-diag5-20261130T105407` (`done`, 6 of 6 commands exit 0, 10:54:07Z–11:15Z).
- `KEPT_ON_MAC_STUDIO.txt`, `COPY_BACK.txt`.

### Steps and verdicts

1. **Replays (records 02c, 02d): 12 of 12 reproduce bit for bit.** Each of the six captures replayed in process at
   07d's code and at 07c's (variant loader, SHA-256 checked), and compared with its own code's census record (read
   through the index, each line's and pickle record's SHA-256 checked): value, abserr (hex), converged, num_regions,
   max_depth, the 26 region-array keys the census stored (dtype, shape, bytes), and at 07d the four counts. The
   instrument: pass-through wrappers of `_adaptive_levin_subregion` (every solve) and, at 07d, `_cc_standard_chop`, plus
   a `sys.monitoring` reader of `_adaptive_levin_subregion_cc`'s locals at return (estimate, noise, floor,
   floor_less_node, declared_err, value) — reads only. The instrument's own counts equal the result's four counts on all
   six (e.g. 33853: 110, 7, 108, 0). Each call's value is the plain ascending sum of its leaf values, and its abserr
   Σ budget_err + |fsum E|, by hex, at both codes. Each solve the instrument read gives back fl(estimate + noise) =
   abserr_direct and fl(fl(floor_less_node + noise) + declared) = phase_err_less_node by hex (0 failures).
2. **Per leaf** (`out/leaves_*.md`): span, V/π (the leaf's own solve's phase_span), depth, value and kind, route,
   route change, D = budget_err and which term set it, plateau/fallback, knots, ref, eps_ref, te, |te|/D, verdict,
   share, map. **Route-change count:** `num_cc_gate_route_changes` counts every CC solve the gate sent there with
   6π ≤ V < 10π, returned or not; the returned route-changed CC leaves account for 6/7, 30/49, 5/54, 26/104, 5/14 and
   9/60 (33853, 12591, 37337, 12977, 33699, control); the rest are halves and quarters solved for trust checks and
   bisections (the instrument's flagged solves equal the count on all six).
3. **Map 07d → 07c:** from the census region arrays (equal to the replays' spans on all 12); relation per leaf
   ("07c finer", "same", "07c coarser"). Each carrying leaf is "07c finer" (22, 10, 9, 17, 5 leaves).
4. **References: 841 of 841 leaves** (337 at 07d, 504 at 07c), v4 on 826, ref48 on 15 where v4 did not settle.
   Projection (record 04, `out/projection_refs_diag5.json`): 3.3 min typical at six workers, 44 min worst; it took
   about 35 min (deviation 7). The sum check, verdicts and the dissection are in `out/classification.md`: the full
   leaf sum closes on 33853, 12591, 33699 at both codes; on 37337, 12977 and the control it is **not informative**
   (shared Levin leaves of V/π 10³–1.6×10⁸ have v4/ref48 references dominated by noise, eps_ref up to 4e-23). The
   dissection (shared leaves cancel) closes on all six within the differing leaves' Σeps_ref.
5. **Trajectory (records 09a, 09b): 12 of 12 reproduce** (census and diag5's replays) with a read-only `sys.monitoring`
   reader on `_pop_candidate`; it shows when each code popped the carrying span (classification.md).
6. **Classification:** `out/classification.md`.

### Deviations from the brief

1. **07d's census worker cannot be imported from diag5's scripts** (its prov.py asserts the census directory depth;
   records 02a, 02b exit 1 before any replay). `census_arrays_diag5.py` reads the worker's text with `ast` and executes
   only the seven region-array definitions it needs, unchanged. **STRUCTURALLY REQUIRED.**
2. **`harness.py` was copied after the first copy** (the captures unpickle through it); appended to the SHA-256 lists.
   **STRUCTURALLY REQUIRED.**
3. **The 07c replays' region arrays were built by 07d's worker's functions;** 07c's census worker's are the same text
   (07d's worker differs from 07c's only by additions). **IMPLEMENTATION CHOICE.**
4. **The leaf instrument is pass-through wrappers plus a `sys.monitoring` reader,** not an instrumented module copy;
   the CC terms are read from the solve's locals, so none is recomputed. **IMPLEMENTATION CHOICE.**
5. **Two analyses beyond the brief's list:** the budget trajectory (records 09) and the carrying leaf's halves and
   quarters against the other code's referenced leaves (`culprits_diag5.py`, truth = exact sum of the other code's leaf
   references). Both read only. **IMPLEMENTATION CHOICE.**
6. **References for 07c's leaves too** (the brief left it to me), at 07d's module: the integrand's code
   (`_Basis_SinCos`, `_sample_vectorized`, `_detect_vectorized`) is checked equal between the codes by AST with
   docstrings removed. v1 of that check compared source text, failed on 07d's docstring edits and stopped every worker
   before any leaf (records 05, renamed `05-*-v1-failed.txt` after the fact). **UNINTENDED DRIFT** (the renaming too).
7. **The reference step ran past 10 minutes partly unregistered, and the first registered run ended `failed`.** The
   projection (3.3 min typical) missed the ref48 leaves (7.5 s a piece). Record 06 (six workers, unregistered) ran 12 min;
   I stopped its three slow workers by pid (SIGTERM; records 06 w1, w3, w5 exit 143, 28 leaves written, none partly) and
   launched the remaining 392 leaves as `levin-phase-floor-07d-diag5-20261130T102346`. Its `refs-rest-w0` held the
   179-piece control leaf (07c k22) for 21 min with 64 leaves queued behind it, so I ran those 64 in an unregistered
   supplementary pass (record 08, five workers, all exit 0; six processes with w0). When w0 finished k22 (written whole)
   its next leaf's output already existed and `refs_diag5.py` refused to overwrite it: **`refs-rest-w0` exited 1, and
   the run is `failed` ("some command failed") for that reason alone**; its other five commands exited 0
   (`out/diag5_results_run20261130T102346.json`). **UNINTENDED DRIFT.**
8. **Readings from commands that did not exit 0:** 29 of the 841 (14 + 14 from records 06 w1/w3, stopped by me; 1, the
   control's 07c k22, from `refs-rest-w0`). To meet "every reading from a command that exited 0", the 29 were re-derived
   in a second registered run, `levin-phase-floor-07d-diag5-20261130T105407`, into `out/refs_recheck/`, and compared by
   hex (`out/recheck_diag5.json`, record 14): **29 of 29 equal** (rule, ref, eps_ref, sigma_hat, v4's ref/eps/settled,
   ref48's level and value). So every reading used either came from a command that exited 0 (812) or equals, bit for
   bit, a reading re-derived by one (29). The tables use the first readings, which are those values. **IMPLEMENTATION CHOICE.**
9. **Culprit selection v1** took the largest |te| over all leaves and picked noisy high-V leaves; v2 takes it among
   leaves with eps_ref < |te|/10. v1's outputs are in `state/superseded/`. **UNINTENDED DRIFT.**
10. **The sum check is reported twice:** the full leaf sum (asked for) and the dissection (shared leaves cancel), since
    v4 and ref48 cannot reference Levin leaves of V/π ≳ 10³. **STRUCTURALLY REQUIRED.**
11. **D is budget_err** (the leaf's e'_i, what enters the call's abserr); the verdict on total_err is recorded beside
    it. "Which term" is read from the region and the solve's locals; "/(1-r)" marks a trust-widened resolution term.
    **IMPLEMENTATION CHOICE.**
12. **`tables_diag5.py` was developed on partial references** into `state/dev/` (deleted before the final run, record
    10). **IMPLEMENTATION CHOICE.**
13. Copied but not run, as precedents: replay_a2, leaf_a2, decl93_a2, probe_v4_cost, checkrepro_a2, dissect_b,
    check_b_region, quarter_b, probe_cost_add, x1_capture_refs7, check_capture_refs7. **IMPLEMENTATION CHOICE.**

### Verification performed

- **Inputs before (record 01) and after (record 12): identical** but for times: the A3 v2 scratch copy (5 of 5 OK),
  both census checkpoints (`529ed915…`, `33d94ce2…`), the six units' region pickles of both runs, both indexes, refs7's
  captures, capture records and scores and readings, the v4 and ref48 rules, Part A′'s and the census's sources, the
  module and the tool; the worktree at `80804e75` with `status --short --ignored` empty; the main checkout at
  `28ebaf07` on `handover-remedial`, clean. Record 15, after the recheck run, is identical to record 01 too.
- 07c's module copy `d141a80b…` as expected (`out/variant_07c_sha256.txt`), checked again by the loader at each use.
- Replays 12/12 and trajectories 12/12 bit for bit; Ray uninitialised in every replay.
- Registry: 115 runs before (record 07a), all finished; 116 before the recheck (record 13a), all finished; 117 after,
  all finished; the two diag5 runs launched with manifest first, stdout/stderr
  in the run directory, pid recorded; one check after each launch, then a background `kill -0` wait.
- At most six computing processes at any time.
- Floats compared by `float.hex`; te, shares, sums and ratios in exact `Fraction`s.

### Observations not acted on

1. On every call, 07d's CC declarations are honest and generous: 160 of 163 returned CC leaves bounded, the noise term
   setting 160 of them, max |te|/D 0.62 on the route-changed ones; one non-route-changed CC leaf (12977 k48) understates
   by 1.34 at a share of 3e-6.
2. 12591's 07c error (ratio 0.105) is a shared Levin leaf (k44 at 07d, V/π 409, 104 knots) understating 1.42× at both
   codes.
3. Across both codes, the 7 distinct Levin leaves whose reference decides an understatement all hold ≥ 60 knots;
   none of 249 with < 20 knots understates.
4. The registry records the first run as `failed` though every reading it wrote is valid; the status is not amended.
5. rec.sh's comments still name 06a (copied unchanged).

### Proposed issues

1. **[07d-levin-trust-blind-to-shared-error]** A trusted coarse Levin leaf over a span with many table knots declares
   max(abserr, δ1)/(1 − r) 2.6–15× below its error, the error being common to its solve, halves and quarters. It makes
   all five of 07d's dishonest calls and 07c's control dishonest. Next step: a measured fix (knot-aware trust refusal or
   splitting at knots), scored on these six calls.
2. **[07d-cc-quarter-flips-levin-trust]** A trust-check quarter rerouted to CC₉₃ (V 9.2π, 9.95π) shrinks δ2 and turns a
   leaf trusted (37337, 12977): a better quarter makes a wrong declaration pass.
3. **[diag5-v4-cannot-reference-high-V-levin]** v4/ref48 references of Levin leaves with V/π ≳ 10³ are noise
   (eps_ref ≫ call errors); a leaf-level sum check there needs `tools.filon_reference` per leaf (the addendum's A.3).
4. **[diag5-projection-misses-ref48]** The reference projection ignored ref48's cost; the step overran.

### State handed on

No process of mine is running; no lock; no Ray. The worktree and the main checkout are unchanged. Nothing is copied to
the laptop.

## levin-phase-floor 07d, Part A (section 2): the measurement — log of the measuring agent

**Subject:** prompt 07d Part A, the 6π gate and the Clenshaw–Curtis estimate. It covers:
- section 2.1's calls;
- section 2.2's D-N, the integrand's noise;
- section 2.3's D-E, candidate estimates of CC_{2N-1}'s error;
- section 2.4's D-T, the routes against the phase variation;
- section 2.5's variants and section 2.6's references (Ra) and (Rt);
- section 2.7's tables.

Run on the Mac Studio (mps026298), Python 3.13.16. The worktree is `/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-49ce964`,
detached at the dispatch SHA `49ce96429da797efe55f546d65a23ebcd0099f33`. Its code is 07c's (`67b5af74`;
`AdaptiveLevin/levin_quadrature.py` `d141a80b…`; `tools/filon_reference.py` `d37e633b…`). Records are in
`/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/measurement/`. Part A started at 09:04:13Z on
2026-11-22 (`state/started_utc.txt`) and reached its stop at about 13:30Z.
**Commit:** none. The orchestrator commits the records, on the laptop.
**Result: the planned stop of section 2.8.** No condition of section 8 arose.
- Every replay reproduced 07c's census record, and every capture checked.
- The projection was 1.6 h against the 36 h limit.
- No error class invisible to the leaf's own samples was found.

### What shipped

Records only; no production code changed (README §5, rules 01–04). `scripts/` holds every script that ran, `state/` every
draw, seed, selection, rule and plan, `out/` every output (each with the SHA-256 of its script and inputs), and
`out/cmd/` with `out/commands.log` every command and its output by record number (01–56). The tables:

| table | file |
|---|---|
| 1 (D-N) | `out/tables/d_n.{md,json}` |
| 2 (D-E) | `out/tables/d_e.{md,json}`, `out/tables/causes.{md,json}`, `out/tables/trunc176.{md,json}` |
| 3 (D-T) | `out/tables/d_t.{md,json}` (first form `d_t_v1.*`) |
| 4 and 5, qualification, (Ra) at 07c | `out/tables/scores_07d.{md,json}` |
| the variants' replays | `out/tables/variants_replay.{md,json}` |
| v2 → v3 reference transitions | `out/tables/v2_v3_transitions.{md,json}` |

Registered runs, all ended `done`:

| run id | what |
|---|---|
| `levin-phase-floor-07d-capture-calls-20261122T091357` | 306 calls captured |
| `levin-phase-floor-07d-leaves-20261122T094441` | the leaf fill, reference v2 |
| `levin-phase-floor-07d-leaves-repair-20261122T095605` | 510 leaves re-measured |
| `levin-phase-floor-07d-leaves-v3-20261122T095839` | the fill re-measured, reference v3 |
| `levin-phase-floor-07d-capture-r1x-ra-20261122T100747` | the analytic top-up and (Ra) captured |
| `levin-phase-floor-07d-variants-20261122T103630` | six variants × 4,220 calls |
| `levin-phase-floor-07d-refs-20261122T120706` | 175 reference readings |

### Predictions and verdicts

The prompt's rules, each scored:

- **The gate (section 2.0): holds.** At `d141a80b`, by `ast`, `SIX_PI`'s only code reader is the gate (line 3055).
  The trees, the code diff, the inputs and the scratch copy match the brief. This is record 01; record 55 re-runs it at the
  end and is identical but for times and load.
- **Section 2.1, replays reproduce 07c's census record: holds,** 4,220 of 4,220 at the tree.
  - The 4,220 are the stratified class draw, 306 calls at both rtols; the analytic top-up with ride-along, 1,559 at both
    rtols; 07c Part A's 454; R31's record; and (Ra) at both rtols.
  - Captures check: 306/306, 1,559/1,559 and 30/30.
  - The stop instrument recorded all 16,047 stopped leaves, with none unrecorded.
- **Section 2.2 (D-N): measured.**
  - **Size:** σ/|g| has median 2.75e-12 on group leaves and 5.6e-15 on analytic leaves. Window pieces have median
    3.3e-10, p90 6e-8.
  - **Source:** `theta_mod_2pi`'s scatter. Its phase-predicted share over σ_g is 1.42 ≈ √2, and the amplitude share
    is ~1e-3 of it. The raw phase's rounding (0.7 u|θ|) is not the source.
  - **Structure:** independent node to node, lag-1 autocorrelation −0.016. The plateau at 47 nodes over the
    least-squares fit has group median 0.98, p05 0.69, p01 0.54. Leaves with 5+ knots show structure (issues.md item 5).
  - **Declared:** group calls declare nothing. The analytic blocks' `theta_abserr` overpredicts by a median 4.1×.
- **Section 2.3 (D-E): measured.** 928 leaves scored in 24 Clenshaw–Curtis strata, every stratum at 40 except
  `chase|analytic|1e-8`, exhausted at 8 (the census holds 80 analytic Ccc calls).
  - The tree's declaration understates on 114, all group. **nest3N4** understates on none (ratio min 0.95), and
    **pairDecl** on none (analytic only). Both qualify.
  - pairN4 understates on 6, pairN3 on 7, and tail4N4, chopN4 and pairtailN4 on 5 each. Every such leaf has 59–82 knots.
  - **Causes** (`out/tables/causes.md`; knots first, then noise): knots 68, noise 46 (32 of the 46 window pieces),
    unexplained 0.
  - **07c's 176 truncation-dominated chase leaves** (`out/tables/trunc176.md`), all of them reproduced:
    - The tree is bounded on 28, understates on 22 and is undecided on 126.
    - Causes: knot 8, noise 4, noise at 3–4 s_CC 10.
    - nest3N4 understates on none; pairN4, pairN3, tail4N4, chopN4 and pairtailN4 on 4 each.
- **Section 2.4 (D-T): no threshold below 20π is bounded on both sides.**
  - The Levin route's own declaration understates on about a fifth of the leaves in every band up to 20π: 408 band
    leaves, all group, 348 with knots. True error over declaration has median 1.22, p90 72, p99 326. With the trust
    check, 5–40 per band still understate.
  - The tree's Clenshaw–Curtis declaration understates below every T; nest3N4's understates on none up to 20π.
  - At 20π the Levin side is empty: no sample leaf lies above it, so "bounded" there is vacuous.
  - Rule A changes nothing at any T, by construction (deviation 2).
- **Section 2.5 (variants): six built; at most eight allowed.** Each replayed all 4,220 calls with rc 0. Every call a
  variant leaves untouched reproduces 07c's census bit for bit: Eg 972, Ea 813, ET20 407, ET12 533, Ep 813 and T20 720
  (`out/tables/variants_replay.md`).
- **Section 2.6 (references): read.**
  - **Projection** (`out/refs/refs_projection_07d.json`), reported to the orchestrator before any reading: 189 readings
    (175 commands), 1.59 h elapsed. The run took 50 min (12:07–12:56Z), with all 175 at exit 0.
  - **Scored:** 425 referenced calls, of which 417 are scored. The 8 unscored are R2-27, R2-29, R3a-0-33666-a13 and
    c-2-1375-4, each at both rtols: under some code their min(abserr)/100 falls below the reference's spread.
- **Section 2.7 (qualification):** only **ET20** qualifies, and vacuously on its threshold.
  - **Eg and Ea** fail on threshold (6π).
  - **ET12** fails on threshold, and makes `R:a:W2-0-12977-5` converged and dishonest at ratio 3.25.
  - **Ep** fails on estimate (pairN4) and threshold.
  - **T20** fails on estimate (tree) and threshold, and makes `R:a:R2-08~o` converged and dishonest at 1.12.
- **(Ra) at 07c's code:** 60 of 60 scored, and all converged and honest. The largest ratio is 0.42.

### Deviations from the prompt

1. The script copies were made with the shell's cwd in the source and records directories, not the worktree. They are
   07c's census harness into `scripts/`, 07c Part A's scripts into `scripts/from_07c_measurement/`, and their SHA-256
   lists. The copies used `cd` for `find`, `shasum` and `cp`. One `find` listing was written to `/tmp/x` by mistake,
   read once and deleted at once (09:04Z). No Python ran there and nothing was written in the worktree. **UNINTENDED DRIFT.**
2. **Rule A reads no threshold at 07c's code.** The orchestrator note's section A.0 ("Rule A reads `SIX_PI` at `:3806`")
   and prompt section 2.4 ("Rule A reads `SIX_PI` by name") are not so at `d141a80b`. By `ast`, `SIX_PI` is loaded as
   code only by the gate (line 3055; record 01). Line 3806 is a docstring describing prompt 07's Rule A, which 07a
   replaced. So "what Rule A does at T" is nothing, by construction, at every T, and no skips are counted. The laptop
   orchestrator confirmed it by its own AST walk and ruled it a deviation, not a stop; the prompt and the note are
   corrected in section 9's amendment. **STRUCTURALLY REQUIRED.**
3. **The stratum "guarded leaves at the cap" is empty.** 07c's census has no call with `num_guard_at_depth_max` positive
   (0 of 289,482; `out/census_index_07d_summary.json`), so no class draws for it. This is the prompt's "if any", confirmed
   by the orchestrator. **STRUCTURALLY REQUIRED.**
4. **make_calls_07d.py v1 compared R31's record with refcap.json's store-scale `R32` entry,** whose value is 2¹⁷ times
   the call's. v2 compares with the call-level record, which its agent showed reproduces R32's store, and adds the refusal
   and chase counts to the comparison. The v1 manifest is in `state/superseded/`, and no table reads its smoke output.
   **UNINTENDED DRIFT.**
5. **The leaf reference was amended to v2 after six test leaves, before any leaf of the sample was read.** v1's single
   global least-squares fit shared a knotted leaf's knot error. v2 fits each knot interval. Also corrected then:
   - phase fits on θ − θ(mid);
   - an exact unwrap of `theta_mod_2pi`;
   - Gauss–Legendre end pieces for shifted spans;
   - an analytic block's knots read from its Bessel objects.
   v1 and the test outputs are kept; no table reads them. **IMPLEMENTATION CHOICE.**
6. **The fill's first registered run lost 510 leaves to a defect of the shift test, repaired before v3.** The shifted
   spans left the call's span: T_k above its WKB region, and a Bessel amplitude below its minimum argument. Shifts are now
   reflected inside the span, and a leaf's failure is recorded without ending its spec. The repair run re-measured all 510.
   **UNINTENDED DRIFT.**
7. **The leaf reference became v3 after v2's complete reading of the fill, and every leaf was re-measured under v3.**
   - **Why:** v2's stated error on the analytic band leaves was about 1,000 times both routes' errors, so none of the 88
     could be decided.
   - **What changed:** v3 raises the fit degree only on the reference's own convergence. It never raises it on agreement
     with any value scored. It keeps v2's check and stated error's form; the orchestrator accepted it on those conditions.
   - **Timing:**
     - v2's verdicts were written at 09:50:55Z, 09:54:52Z and 09:57:49Z, and read at 09:54:52Z and about 09:56Z.
     - v3's rule was written at 09:58:15Z (`6fcce794`, with v2 moved to `state/superseded/`).
     - The re-measurement launched at 09:58:39Z.
   - **Transitions** (`out/tables/v2_v3_transitions.md`): 0 leaves moved between bounded and understates in either
     direction. **IMPLEMENTATION CHOICE.**
8. **The analytic strata were topped up, with the drawn units' other analytic calls riding along.** Round 1 drew 99
   analytic G, L and Ccc calls (seed + 1000). The other 1,460 analytic calls of their units were captured with them,
   since a capture re-runs its whole unit, and are marked as ride-along. Their leaves are appended after each stratum's
   existing order, so no filled prefix changed. **IMPLEMENTATION CHOICE.**
9. **The variants carry the noise term as the candidates were scored: added to the floor-limited declaration too.** The
   scored form is max(E, floor) + κs. Patching κs into E alone gives max(E + κs, floor), which understates on 4 scored
   leaves. So κs is also added to `round_off_err` and `round_off_err_less_node`. The cross-check finds each variant's
   abserr equal to leafcc's within 9e-4 relative. **IMPLEMENTATION CHOICE.**
10. **Table 3 gained a column after its first form:** `levin_tc`, the Levin declaration after the trust check. The first
    form is kept (`d_t_v1.*`), and no verdict of it changed. **IMPLEMENTATION CHOICE.**
11. **A seventh process, briefly.** Draw and summary scripts, each under about 10 s and reading JSON and pickles, ran
    while a registered run held six worker processes: draw_calls_07d.py round 1, ridealong_07d.py,
    variants_summary_07d.py's first run and draw_rt_07d.py. **UNINTENDED DRIFT.**
12. **The driver runs its jobs with cwd in the records directory.** run_07d.py is 07c's run_06j.py v2 byte for byte
    (07c's deviation 22). Every job names its scripts by absolute path with PYTHONPATH the worktree first, and nothing
    imports from the cwd. **IMPLEMENTATION CHOICE.**
13. **x1_capture_07d.py groups units by `k_key`, 20 units a worker,** so that units sharing a k's tables load them once.
    Captures and checks are unchanged. **IMPLEMENTATION CHOICE.**
14. **(Rt)'s population and strata.**
    - "Own-class calls" is read as this Part's own drawn integrands (`d:` entries), each counted once over both rtols.
    - The 18 (Ra) integrands whose route changes are left out, since their references are read anyway.
    - The direction stratum holds only Levin → Clenshaw–Curtis: every (T) and (ET) variant raises the threshold, so the
      reverse is empty by construction.
    - 30 of 1,517 integrands were drawn, in 16 strata of kind × k band × rtol. **IMPLEMENTATION CHOICE.**
15. **Route A's projection has no 07c model, so its cost per panel was timed, no value kept.** `refs_costA_07d.py` timed
    the tool's chunk functions; the projection uses the largest per-panel wall × 1.5. The first refs_inputs_07d.py run
    listed every QAWO panel, 4e8 at |K| ~1e8, and was stopped after 10 minutes with no output (record 42). The count is now
    computed by `dyadic_tiling`'s own arithmetic without the list, checked equal to the list's length at three |K|.
    **IMPLEMENTATION CHOICE.**
16. **07d copies of 07c's reading scripts.** `leafref_07c.py` names 07c's removed worktree, and `one_reading.py` and
    `refs_projection_07c.py` import `refs_common`, whose location check fails one level deeper. The copies are
    `leafref_07d.py` and `one_reading_07d.py`, changed only where marked "prompt 07d", and `refs_feats_07d.py`, which
    holds the feature functions verbatim, checked by diff. The tool is the same file. **STRUCTURALLY REQUIRED.**
17. **Two smoke readings** were taken after the projection was sent and before the launch, kept in `out/refs/smoke/` and
    read by no table. The run's readings of the same integrands equal them in every value field. **IMPLEMENTATION CHOICE.**
18. **Table 2's cause rule was written out after it was applied.** The rule: knots if the split at the knots leaves under
    half the true error, else noise if the true error is at most 4 s_CC. The agent applied it reading `d_e.json` at about
    10:31Z; `causes_07d.py` writes it down unchanged and reproduces the same counts, 68 and 46. It follows the prompt's
    order, knots then noise. **IMPLEMENTATION CHOICE.**

19. **The variants' cross-check first ran unrecorded.** At 10:36Z the comparison of Ea's leaf declarations with leafcc's
    nest3 + 4 s_own ran as an inline command, outside `rec.sh`. Its inputs and leafcc's output were kept in
    `out/replays_test/xcheck_*.json`. Record 56 (`variant_xcheck_07d.py`) recomputes the comparison from those files and
    gives the same numbers: 4 leaves, largest relative difference 9.0e-4. The check covers Ea only; Eg, ET20 and ET12 share
    its estimate block, but were not checked separately. **UNINTENDED DRIFT.**

### Verification performed

`verification.md` (this Part's section of VERIFICATION.md §7d). In short:
- **Gate:** before and after are identical (records 01 and 55).
- **Worktree:** `git --no-optional-locks status --short --ignored` was empty at every check, the last at about 13:25Z.
  The main checkout stayed at `28ebaf07`, clean.
- **Replays and captures:** 4,220 of 4,220 replays at the tree reproduce bit for bit. Every capture checks against its
  census record.
- **Variants:** every untouched call reproduces bit for bit under each variant. Ea's declaration was cross-checked against leafcc's
  estimate (record 56).
- **Readings:** all 175 exited 0 with Ray uninitialised. Both smoke readings are reproduced.
- **Process limit:** at most six worker processes, deviation 11 aside. No Ray, no lock, and no store opened but A3 v2's
  scratch copy, read only.

### Observations not acted on

See `issues.md` (proposals; nothing opened). In brief:
1. The Levin route's own declaration understates in every band up to 20π.
2. The fallback's declaration understates on 114 of 928 scored leaves.
3. The noise source is `theta_mod_2pi`, and group calls declare nothing.
4. Window pieces carry the largest noise.
5. Label G and 5+-knot leaves show structure.
6. Analytic leaves show step structure at θ's wraps.
7. Route A QAWO is infeasible at large |K|.
8. D-N's "common" flag is too loose.
9. The Rule A description is wrong (deviation 2).

Also, table 4's measurements:
- ET20 and T20 leave 32 and 43 scored calls unconverged, against the tree's 3.
- R2-28 is converged and dishonest at ratio 1.13–1.14 under the tree, Eg, Ea and Ep, as in 07c.
- Table 5: T20 costs 5.8× the tree's wall and 8.8× its regions.

### State handed on

- The records directory above. `KEPT_ON_MAC_STUDIO.txt` lists every pickle and every file over 2 MB, with SHA-256, size
  and path.
- No run is live and the rehearsal lock is free. The worktree is unchanged; the orchestrator may remove it.

## levin-phase-floor 07d, Part A′ (section 9.2): the second measurement — log of the measuring agent

**Subject:** prompt 07d section 9.2 items 0–6 and section 9.3's tables 1–7. **Commit:** none; the records are
committed by the orchestrator. **Result:** at section 9.3's stop, with every table written and no stop condition met.
- **Variants that qualify (section 9.3):** V93T8 and V93T10, and no other.
- **Every understatement of a returned leaf on the Levin side is a failure of v4's reference.** The second reference
  shows it. On the second reference, no returned leaf understates on the Levin side at any T.

Run on the Mac Studio (mps026298), Python 3.13.16, in the worktree `/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-c2c57a3`,
detached at the amendment's SHA `c2c57a36`, whose code is 07c's (`67b5af74`; `levin_quadrature.py` `d141a80b…`).
Records are in `var/levin-phase-floor-07d/measurement-a2/` (below, `R/`). Started 2026-11-23T02:13:36Z
(`state/started_utc.txt`); stopped about 05:45Z. No Ray, no lock, and no store opened. Part A's records were read only.

### What shipped

All of it is under `R/`. Nothing was written in a tree or in Part A's records.
- **The gate:**
  - `out/cmd/01_gate.txt`, at the start: GATE HOLDS.
  - `out/cmd/99_gate_end.txt`, at the end: GATE HOLDS. It is identical to the start except the registry's run count,
    103 → 107, which are this Part's four runs.
- **v4's rule:** `state/refs_rule_leaf_v4.txt`, with the seeds in `state/seeds_a2.json` (BANDS2 707501, RT2 707502,
  BANDS2V 707503). Both were written before any draw.
- **The projection,** in `out/projection/`, and the orchestrator's go-ahead and second message, in substance, in
  `state/goahead_orchestrator_20261123.md`.
- **Nine variants** in `scripts/variants/`. Each has its diff in `out/variants/*.diff` and its registry entry in
  `out/variants/variants.json`; each is specified in `state/variants_a2.json` before it was built.
  - I6, the instrument;
  - P0, a plumbing check;
  - V93, V93tail, V93T8, V93T10, V93T12, K, G and KT.
- **Four registered runs** (`var/runs/levin-phase-floor-07d-a2-*`), all done, all exit 0:

  | run | what it ran | result | time |
  |---|---|---|---|
  | `a2-instrument-20261123T022323` | I6 on 4,220 calls | all equal the tree | 295 s |
  | `a2-leaves-20261123T023302` | 1,803 leaf specs | 0 errors | 1,499 s |
  | `a2-variants1-20261123T030234` | seven variants × 4,220 calls | all written | 1 h 47 m |
  | `a2-variants2-20261123T045048` | KT × 4,220 calls | all written | 9 m |

- **Tables** in `out/tables/`:
  - `t1_v4_v3`, `kappa93`, `t2_de_v4`, `t3_cc93`, `t4_dt`, `t4b_routes_by_kind_knots`, `t5_knots`, `t6_cost`;
  - `t7_scores` (section 9.3 table 7 and the qualification);
  - `strata_K_KT`;
  - `understate_ref2`.
- **Checks** in `out/repro/`:
  - `verify_repro_a2` (488/488);
  - `check_cc93_a2` (125/125);
  - `decl93_V93` and `decl93_V93tail`;
  - `second_ref_a2`;
  - `midjump_a2`;
  - `unknown_knots_a2`.
- Every script is in `scripts/` with its SHA-256 in each output's header. Every command's output is in `out/cmd/`.

### Predictions and verdicts

The prompt makes no numerical prediction for Part A′. Section 9.3's tables and verdicts follow.

#### Table 1 — v4 against v3 (`out/tables/t1_v4_v3.md`)

- **Settling:** 3,673 leaves measured, 3,642 settled. No stratum has more than a tenth unsettled; the worst is 5 of
  100, `band_20_32v|analytic`. So the section 9.3 stop on settling is not met.
- **Equality checks, all equal:**
  - CC₄₇ against Part A's, 2,873;
  - σ̂, 2,873;
  - s_own, 2,873;
  - Part A's D, 10,542 of 10,542;
  - v3's verdicts re-derived, 0 mismatches.
- **Verdict changes, v3 → v4:**
  - table 2's tree: bounded→undecided 180, undecided→bounded 247, undecided→understates 3, understates→undecided 54;
  - table 3's: bounded→undecided 150, undecided→bounded 199, undecided→understates 19, understates→bounded 1,
    understates→undecided 172.
- **Where the references disagree:** v4 and v3 differ beyond both errors most on group leaves with 5+ knots,
  128 of 593.

#### The unknown-knot leaves (the go-ahead's item 3)

- **What they are:** 706 leaves, all analytic, about 48 % of the 1,464 analytic leaves measured. They spread over every
  analytic stratum:
  - 12–37 a stratum in the gate, chase and window families;
  - 20–30 in each returned band, and 49–55 in each 20–32π stratum;
  - 6 in `chase|analytic|1e-8`.

  By call: Y1 125, Y2 217, Y3 173, Y4 191 (`out/repro/unknown_knots_a2.json`).
- **Why neither reader finds their knots:**
  - Every one is the sine component of a three-Bessel J call, `f=[lambda x: 0.0, lambda x: -Levin_f(x)]`
    (`ComputeTargets/QuadSourceIntegral.py`, `_three_bessel_Levin`).
  - Both readers walk `f[0]`'s closure: `production_edges` takes `f[0].__closure__[2]`, and Part A's analytic reader
    takes `f[0].__closure__`.
  - `f[0]` here is the zero lambda, which has no closure, so `production_edges` raises
    `TypeError("'NoneType' object is not subscriptable")` and the analytic reader raises
    `TypeError("'NoneType' object is not iterable")`.
  - The knots are in `f[1]`'s `Levin_f`, which neither reader looks at. This is a reader failure, not a knot-free
    integrand.
- **v4 on them:**
  - It splits nothing, taking the whole leaf, as the rule says where no knots are known.
  - Settled 694, unsettled 12 (1.7 %). The other leaves: settled 2,948, unsettled 19 (0.6 %).
  - Ten of table 1's verdict changes fall on them.
- **Does the class decide any verdict? No.**
  - None of table 2's or table 3's understatements is on an unknown-knot leaf.
  - Table 4's one analytic Levin understatement (`band_20_32|analytic|1e-8#21`) has known knots (0), and is a v4 failure
    (below).
  - Neither V93's nor V93tail's own declaration understates on any leaf.
  - On `band_20_32v`, the tree's own Levin declaration at making understates on 2–3 of the 98 unknown-knot leaves.
    These are rows of their own, not a qualification input.

#### κ₉₃ (`out/tables/kappa93.md`)

- κ₉₃ = 4.
- The group ratio σ_own,93/σ̂ has p05 0.838 and median 1.01, over 1,089 leaves.
- The analytic ratio has p05 1.05 and median 1.81, over 909 leaves.

#### Table 2 — Part A's CC₄₇ candidates on v4 (`out/tables/t2_de_v4.md`)

- **Sample:** 1,682 settled leaves drawn, 899 scored.
- **Understatements:**

  | candidate | understates |
  |---|---|
  | tree max(pair, floor) | 74 |
  | pairN4 | 6 |
  | pairN3 | 8 |
  | tail4N4, chopN4, pairtailN4 | 5 each |
  | nest3N4 | 0 (min D/te 1.38) |
  | pairDecl | 0 |

- **Qualify:** nest3N4 and pairDecl.
- **The tree's 74, by cause:** knots 55, and an error common to CC₂₄ and CC₄₇ 19.
- **On the second reference all 74 still understate.** The references disagree on 3 of them, with the verdict
  unchanged (`out/tables/understate_ref2.md`).

#### Table 3 — the CC₉₃ candidates (`out/tables/t3_cc93.md`)

- **All five qualify,** on the returned strata and with `band_20_32v`: nest3N4, pair93, chop93, nest93, tail93.
- **Median D/te:**

  | candidate | cc strata, group | band, group |
  |---|---|---|
  | pair93 | 5.85 | 34.8 |
  | nest93 | 5.96 | |
  | tail93 | 6.55 | 45.9 |
  | nest3N4 | 7.23 | |
  | chop93 | 1,970 | |

- **CC₉₃ against CC₄₇:** CC₉₃ is closer than CC₄₇ mostly on knotted and band leaves.
- **dot against fsum (the go-ahead's item 2):** the largest |dot − fsum|/|CC₉₃| on the scored leaves is 4.89 × 10⁻¹³.
- **Table 3 used the 47-point floor; the variants use the 93-point floor (deviation 10).** Each variant's own declaration
  was checked on all 3,642 settled leaves (`out/repro/decl93_*.json`):
  - V93 (pair93): bounded 3,636, undecided 6, understates 0;
  - V93tail (tail93): bounded 3,640, undecided 2, understates 0;
  - both against table 3's formula: 3 undecided → bounded each;
  - their values equal the record's CC₉₃ bit for bit, 3,642 of 3,642;
  - D_variant/D_table3: median 1.00, range 0.57–1.52.

#### Table 4 — D-T as the tree runs it (`out/tables/t4_dt.md`, returned leaves)

- **Under the CC₉₃ fallback and each CC₉₃ declaration:**

  | T | group, Levin side | group, CC side | analytic, Levin side | analytic, CC side |
  |---|---|---|---|---|
  | 4π, 6π | fails (2 understate) | bounded | bounded | bounded |
  | 8π–12π | bounded | bounded | bounded | bounded |
  | 16π, 20π | bounded | bounded | fails (1 leaf) | bounded |

- **Under the tree's own CC₄₇ declaration** the CC side fails for group calls at every T, with 34–52 understating.
- **Hence V93-T = {8, 10, 12}π** (state/variants_a2.json).
- **The causes of the Levin-side understatements (`out/tables/understate_ref2.md`).** Thirteen rows, five leaves.
  - Four of the five are returned leaves:
    - `band_20_32|group|1e-7#63`, `band_20_32|group|1e-8#52` and `band_6_8|group|1e-8#40`, which make 4π and 6π
      fail;
    - `band_20_32|analytic|1e-8#21`, which makes 16π and 20π fail.
  - **On those four, v4 and the second reference disagree by 1.17–1.28 eps_v4.** The second reference is
    48-point Gauss–Legendre, 256 and 512 panels a piece.
  - **Every value agrees with the second reference far better than with v4.** Errors against v4 and the second
    reference:

    | leaf | V_P error, v4 | V_P error, second ref | CC₁₈₅ error, v4 | CC₁₈₅ error, second ref |
    |---|---|---|---|---|
    | #63 | 7.3e−42 | 8.5e−44 | 1.2e−41 | 4.7e−42 |
    | #21 | 7.0e−27 | 3.2e−29 | 7.2e−27 | 1.5e−28 |

  - **On the second reference all four are undecided or bounded, at every T, under both fallbacks.**
  - **The fifth leaf is a genuine understatement:** `band_20_32v|group|1e-7#79`, visited, not returned.
    - The references agree to 0.03 eps.
    - It understates at 8π under the CC₄₇ fallback only: D/te 0.91.
    - Under the CC₉₃ fallback at 8π it is untrusted, with r = 7.3.
    - It is kept out of the pooled rows, as the go-ahead requires.
- **The new band's population (`out/leaves_a2/new_band_population.json`).** 3,938 Levin regions with
  V ∈ [20π, 32π) made on the `d:` calls, by fate in the tree:

  | fate | group | analytic | all |
  |---|---|---|---|
  | returned | 1,723 | 508 | 2,231 |
  | untrusted | 1,388 | 32 | 1,420 |
  | rate rule | 9 | 228 | 237 |
  | bisected unchecked (depth or forced) | 46 | 0 | 46 |
  | trusted but bisected | 4 | 0 | 4 |

  - The table's rows for `band_20_32v` score Levin on the tree's own solve's declaration, with the floor ("Levin own
    decl").
  - Where the tree took the check, they also score it as `_check_leaf` returned it.
- **"Made" (the go-ahead's item 1), as read:** every region `_make_leaf` built and solved by Levin with V in the band,
  whatever followed. Its depth and fate are recorded. The visited set is these less the ones returned. I believe this is
  the orchestrator's reading. The one difference from "solved by Levin and then bisected": the 46 "bisected unchecked"
  were bisected without a trust check, and they are included.

#### Table 4b and table 5 — knots (`out/tables/t4b_routes_by_kind_knots.md`, `t5_knots.md`)

- **Table 4b, on group leaves with 5+ knots:** CC₉₃ is closer than V_P on 515 of 516, but Q is closer than CC₉₃ on 310
  against 37.
- **Table 5, the jumps at each kind of knot:**
  - The phase-spline, G-spline and table-node knots coincide. They carry a third-derivative jump in f₀ and f₁: median
    1.3 × 10³ and 2.2 × 10³ times the control, above 10× on 92–95 %.
  - The nearest-node midpoints carry a value jump: median 3.75 and 2.97 times the control, above 10× on 26–33 %.
  - Splitting at the knots lowers CC₄₇'s true error on about 76 % and V_P's on 70–73 %.
  - No declared break lies inside any leaf.
- **The midpoint jump's size (the orchestrator's second message; `out/repro/midjump_a2.json`).** On 16 group leaves,
  82 midpoints:
  - f₀'s direct step across the midpoint, d = |f(x+u) − f(x−u)|, has median 2.9 × 10⁻¹⁵ of |f| and max 1.6 × 10⁻¹⁴.
  - It is flat from 1 to 64 ulps: median 3.4 × 10⁻¹⁵ at 4 ulps, 3.2 × 10⁻¹⁵ at 64.
  - At the control points the step is 9.5 × 10⁻¹⁶ (1 ulp) and 6.3 × 10⁻¹⁶ (64 ulps).
  - Item 4's fit-based jump agrees: median 1.9 × 10⁻¹⁵ of |f|.
  - f₁'s step is no larger than its own slope over the step, at knots and controls alike (median 7.3 × 10⁻¹⁵ against
    7.2 × 10⁻¹⁵ at 1 ulp, both growing linearly). No f₁ jump is resolved by this measure; the fit gives a median of
    3.1 × 10⁻¹⁵.

#### Table 6 — cost (`out/tables/t6_cost.md`)

Median per leaf:
- CC₄₇ solve 3.5–7 ms;
- CC₉₃ 3.8–12 ms;
- CC₁₈₅ 7.6–19 ms;
- one Levin solve 0.55–2.1 ms;
- a trust check 9–21 ms (7 solves, 4–6 of them CC sub-solves).

#### Table 7 — honesty, convergence and qualification (`out/tables/t7_scores.md`)

- **Honesty, on 417 referenced and scored calls:**

  | code | honest | dishonest | unconverged |
  |---|---|---|---|
  | tree | 410 | 4 | 3 |
  | V93, V93tail, V93T8, V93T10 | 412 | 4 | 1 |
  | V93T12 | 411 | 5 | 1 |
  | K, KT | 413 | 3 | 1 |
  | G | 416 | 0 | 1 |

  - The tree's 4 dishonest calls are R2-28's, at ratio 1.14, and stay dishonest under the V93 family (1.10–1.13).
  - K and KT make them honest (0.053). G makes them honest (5 × 10⁻⁸).
- **New converged-dishonest calls:**
  - V93T12: `R:a:W2-0-12977-5`, ratio 2.79 (tree 0.0485).
  - K: `R:c-1e-7-1-1759-5` and `R:c-1e-8-1-1759-5` (1.19 each), and `R:m-1e-8-3-35006-g4` (1.56).
  - KT: the same three (1.19, 1.19, 1.24).
- **Convergence, reach and cost, over all 4,220 calls (against the tree):**

  | variant | touched | conv lost / gained | regions | solves | wall | route changes (calls) | knot breaks or gates (calls) |
  |---|---|---|---|---|---|---|---|
  | V93 | 3,397 | 0 / 7 | 0.912 | 0.908 | 2.03 | 0 | – |
  | V93tail | 3,397 | 1 / 7 | 0.992 | 0.966 | 1.52 | 0 | – |
  | V93T8 | 3,513 | 0 / 7 | 0.921 | 0.916 | 2.23 | 22,490 (2,388) | – |
  | V93T10 | 3,625 | 0 / 7 | 0.907 | 0.901 | 2.32 | 37,574 (3,158) | – |
  | V93T12 | 3,687 | 0 / 7 | 0.888 | 0.884 | 2.27 | 48,669 (3,328) | – |
  | K | 3,406 | 0 / 7 | 0.789 | 0.789 | 1.57 | 0 | breaks 220,326 (721) |
  | G | 3,406 | 0 / 7 | 4.519 | 4.550 | 10.35 | 0 | gates 305,221 (686) |
  | KT | 3,522 | 0 / 7 | 0.791 | 0.788 | 1.68 | 17,010 (2,379) | breaks 218,166 (721) |

  - The tree has 9 calls unconverged. Every variant has 2, except V93tail and KT, which have 3.
- **Qualification (section 9.3: (a) no new converged-dishonest call, (b) the declaration qualifies, (c) the threshold
  bounded on both sides):**

  | variant | qualifies | why not |
  |---|---|---|
  | V93T8 | yes | |
  | V93T10 | yes | |
  | V93, V93tail | no | (c) at 6π |
  | V93T12 | no | (a), one call |
  | K | no | (a), three calls, and (c) at 6π |
  | KT | no | (a), the same three calls |
  | G | no | (c) at 6π only |

  - Every (c) failure at 6π rests on the v4 failures of table 4. On the second reference the 6π Levin side has no
    understating leaf, only undecided ones.
- **K's and KT's changed calls by (Rt) stratum (the orchestrator's second message; `out/tables/strata_K_KT.md`).**
  - **K against V93:** every changed `d:` call is "layout changed, routes unchanged", 315 calls in 8 group strata.
    Each stratum has 2–4 referenced calls from Part A's (Rt).
  - **KT against V93T8:**
    - Its 270 Levin→CC calls fall in 8 strata, each with 2–4 referenced (Rt) calls.
    - 41 "layout changed, routes unchanged" calls fall in 8 strata (9, 9, 1, 2, 2, 2, 8, 8), **none referenced**.
  - **The regression set:** 401 changed calls, 253 of them referenced.
  - **No qualification verdict depends on KT's empty strata.** KT does not qualify on (a), on referenced calls, and
    calls referenced in those strata cannot remove that. So no projection was sent and no reference was read.
  - Direction is judged against the tree's 6π gate (`num_a2_route_changed`); "changed" against the variant's base.

### Deviations from the prompt

1. **The gate's first record misread the registry.**
   - `gate_a2.py` v1 matched "running" inside a killed run's description (`levin-phase-floor-07c-refs-20261118T112553`,
     status `killed`), and wrote GATE FAILS.
   - v2 reads the status column; its record (`out/cmd/01_gate.txt`) holds.
   - v1's output is kept as `out/cmd/01_gate_v1_status_parse_defect.txt`.

   **UNINTENDED DRIFT.**
2. **Part A's `scripts/harness.py` is copied byte for byte** into `scripts/` (`out/cmd/02_harness_copy_sha256.txt`). The
   group captures unpickle objects of module `harness`. **STRUCTURALLY REQUIRED.**
3. **v4 splits an analytic leaf at the knots Part A's v3 analytic reader finds:** near-region interpolant breakpoints and
   x_star crossings. `production_edges` raises on analytic blocks. The prompt's "the whole leaf where none are known" is
   kept where neither reader reads one; that is the 706 sine-component leaves above. **IMPLEMENTATION CHOICE.**
4. **v4's settling rule reads "two successive doublings agree" as both of the last two doublings agreeing** within 3×
   their combined noise (state/refs_rule_leaf_v4.txt item 4), so one accidental agreement does not settle a piece.
   **IMPLEMENTATION CHOICE.**
5. **v4's noise term takes σ̂ from Part A's v3 least squares,** re-run by the same code on the same pieces and checked
   equal to Part A's σ̂ on 2,873 of 2,873 leaves. The prompt does not say where the noise comes from.
   **IMPLEMENTATION CHOICE.**
6. **The new band's first draw rested on a misreading.**
   - I told the orchestrator that no returned leaf has V ≥ 20π. In fact Part A's `population.json` leaves out
     out-of-band leaves by construction.
   - The band was redrawn from the returned leaves (section 2.4's construction) as `band_20_32`.
   - The approved "visited, not returned" set was kept apart as `band_20_32v`.
   - The first, mixed draw (`state/superseded/`, `out/leaves_a2/superseded/`) was superseded before any solve.

   **UNINTENDED DRIFT.**
7. **The first reproduction differed from I6 on one field, 80 of 488 leaves.**
   - The cause: I6 records the rate rule only where it refuses, and the reproduction recorded the rule it applied.
   - The fix: the reproduction now records `rule` only where it refuses, and `rule_applied` beside it. After that, 488 of
     488 are equal.
   - v1 is kept (`out/repro/verify_repro_a2_v1_rule_field.json`).

   **UNINTENDED DRIFT** (a comparison convention; no value differed).
8. **CC₉₃ is computed by `np.dot(w₉₃, g₉₃)`** in item 1 and in the V93 family, and the largest |dot − fsum|/|CC₉₃| is
   recorded. **IMPLEMENTATION CHOICE**, approved (go-ahead, item 2).
9. **Tables 1–6 score every leaf of Part A's that this Part measured,** not only Part A's scored prefix.
   **IMPLEMENTATION CHOICE.**
10. **Table 3 scored each CC₉₃ candidate with the 47-point floor,** max(E, floor₄₇) + κ s₉₃, where the V93 family
    declares with its floor and node term on the 93-point grid (go-ahead, item 2).
    - `decl93_a2.py` then scored V93's and V93tail's own declarations on all 3,642 settled leaves: none understates.
    - Table 3's verdicts move only undecided → bounded, 3 leaves each.
    - Its other candidates (nest3N4, nest93, chop93) were not built and are not re-checked.

    **UNINTENDED DRIFT.**
11. **Item 4 measures the jumps on f₀, f₁ and θ_raw as the integrand receives them,** not per table ingredient.
    **IMPLEMENTATION CHOICE.**
12. **V93tail (tail93) is my choice:** the second built V93 declaration, beside pair93. It gives the CC₉₃ family a
    declaration that needs no second rule. **IMPLEMENTATION CHOICE.**
13. **A seventh process, briefly.**
    - While batch 1 held six workers, two reader commands ran, about a second each:
      - one read Part A's census index's first row;
      - one gave a first look at item 4's midpoint-jump records.
    - Neither wrote anything.
    - Earlier, while the leaf run held six workers, only `ps` and `ls` ran.

    **UNINTENDED DRIFT**, as Part A's deviation 11.
14. **The patch to `make_variants_a2.py` was truncated** by a nested triple quote, and repaired before any build. No
    variant was affected; each diff is saved. **UNINTENDED DRIFT.**
15. **G's basis text was first written with unchecked figures,** and recomputed and corrected before G was built:
    - n = 516;
    - CC₉₃ closer than V_P on 515;
    - Q closer than CC₉₃ on 310 against 37.

    **UNINTENDED DRIFT.**
16. **(K), (KT) and (G) take a call's knots from `leaf_a2.typed_knots`** (production_edges' walk), supplied by the
    harness. On analytic calls the walk raises and no knots are supplied, so those calls bisect and gate as the tree
    does. **STRUCTURALLY REQUIRED.**
17. **`midjump_a2.py`'s first run failed after measuring,** while writing its header: it passed a directory as an input.
    - The header now lists the leaf files it read, and it was re-run; the measurement is unchanged.
    - The failed run's output is kept as `out/cmd/midjump_a2_v1_header_defect.txt`.
    - Likewise, `gate_a2.py` was first called at the end without its output argument. It wrote nothing, and its stdout
      file was removed before the correct call.

    **UNINTENDED DRIFT.**
18. **Each new check's selection was fixed in its docstring before it ran:** second reference, midpoint jumps, own
    declarations and unknown-knot reader. Two are measurements the prompt does not name:
    - the re-scoring on the second reference (`rescore_ref2_a2.py`);
    - the unknown-knot diagnosis (`unknown_knots_a2.py`).

    They answer the go-ahead's item 3 and the "causes of any understatement". **IMPLEMENTATION CHOICE.**

### Verification performed

See `verification.md`. In short:
- the gate held at the start and the end;
- I6 equals the tree on 4,220 of 4,220 calls;
- P0 equals the tree on 211 of 211;
- the `_check_leaf` reproduction equals I6 on 488 of 488 checked leaves (338 group, 150 analytic);
- V93's CC₉₃ equals item 1's on 125 of 125, and on 3,642 of 3,642 in the declaration check;
- every registered run exited 0 and wrote every output;
- the worktree's `git --no-optional-locks status --short --ignored` is empty, and the main checkout's status is empty.

### Observations not acted on

- **The second reference disagrees with v4 on 7 of 84 leaves checked** (8 %), by 1.11–2.29 eps_v4. On all seven, v4's
  stated error eps_v4 is 0.44–0.90 of its own error measured against the second reference. Proposed in `issues.md`.
- **The knot readers see only `f[0]`.** About half the analytic leaves (the sine components) therefore read as knotless
  (`issues.md`).
- **On the visited band, the tree's own Levin declaration at making understates on many regions:**
  - group, 5+ knots: 36–44 of about 100 at every T;
  - analytic: 2–5.

  These regions were untrusted and bisected, so the declaration is not returned. Recorded only.
- **On group leaves with 5+ knots, Q beats CC₉₃** (310 against 37) though CC₉₃ beats V_P (515 of 516). Recorded only.
- **G is the only variant that makes every referenced call honest,** at 10.35× the tree's wall and 4.5× its regions.
  Recorded only.

### State handed on

- **Nothing is running.** The registry lists 107 runs, all finished; no run is running or stale.
- No lock was taken. No Ray was started.
- `KEPT_ON_MAC_STUDIO.txt`, written last, lists every pickle and every file over 2 MB in `R/` and in this Part's run
  directories. Everything else in `R/` is for the orchestrator to copy back.

### Addendum (2026-11-24): settling the near-edge leaves (A) and dissecting V93T12's new dishonest call (B)

**Subject:** the orchestrator's addendum, recorded in substance in `addendum/state/orchestrator_addendum_20261124.md`.
**Records:** `addendum/` (its own `scripts/`, `state/`, `out/`), committed by the orchestrator. **Result:** A and B done,
no stop condition met.
- **A:** on the references below no near-edge check of the CC₉₃ fallback understates on a returned leaf. One returned leaf
  understates under the CC₄₇ fallback, and 77 checks stay undecided.
- **B:** V93T12's understatement is carried by one region trusted through a change in its trust check's sub-solves, not
  by a CC₉₃ leaf.

Nothing else in `R/` was written. I recommend nothing.

#### What ran

- **The selection** (`addendum/state/selection_add.json`, by `scripts/select_add.py`) was fixed before any reading:
  - every trusted Levin-side check at T ∈ {6, 8, 10, 12}π, under both fallbacks, undecided on v4;
  - every undecided CC-side pair93 and tail93 verdict of table 4 at those T.

  That is 461 checks on 154 leaves (returned group 100, returned analytic 38, visited group 16; 320 pieces).

  | | Levin, CC₄₇ fallback | Levin, CC₉₃ fallback | CC side, pair93 and tail93 |
  |---|---|---|---|
  | returned | 235 | 177 | 24 (3 a T each) |
  | visited | 16 | 9 | 0 (no visited leaf has V < 12π) |

- **The rules** (`addendum/state/rule_ref48_add.md`) were fixed before any reference was read.
- **A.2, ref48:**
  - The rule: 48-point Gauss–Legendre at 512 and 1,024 panels a piece, and 2,048 where |I₁₀₂₄ − I₅₁₂| exceeds the
    noise term 2σ̂√Σw².
  - The run: registered, `levin-phase-floor-07d-add-ref48-20261124T103141`, six workers, 7 min, all exit 0, 154 of
    154 leaves. The projection, 4–10 min, is in `addendum/out/projection_ref48.json`.
  - **The noise term dominates the stated error on all 154 leaves.** One leaf needed 2,048 panels; none still moves at
    2,048.
- **A.3, the smooth-phase reference:**
  - The tool: `tools/filon_reference.reference` on the call with the leaf's span: route B for group leaves, edges at the
    leaf's knots; route A for analytic leaves.
  - Its stated error: the four readings' scatter + 2 × FCC resolution 2's fit-noise 1σ.
  - Where it ran: on the 27 leaves (55 checks) where the noise term decides the verdict, that is, undecided on eps48 and
    decided on the change alone.
  - Its cost was projected first: 3 leaves in 8.5 s, so about 80 s for all, far under two hours. The probe's three
    values equal the run's bit for bit.
- **A supplementary pass, not in the fixed rule** (addendum deviation 3): the same smooth-phase reference on the 17 other
  leaves with a check still undecided.

#### A — tables (`addendum/out/tables_add.md`, `tables_add_supp.md`, `edge_vp_add.json`)

**Final verdicts** (the last reference taken on each leaf: ref48, or the smooth-phase reference where taken):

| set | fallback | T | bounded | undecided | understates |
|---|---|---|---|---|---|
| returned | CC₄₇ | 6π | 64 | 29 | 1 |
| returned | CC₄₇ | 8π | 46 | 13 | 1 |
| returned | CC₄₇ | 10π | 44 | 12 | 0 |
| returned | CC₄₇ | 12π | 23 | 2 | 0 |
| returned | CC₉₃ | 6π | 53 | 14 | 0 |
| returned | CC₉₃ | 8π | 41 | 2 | 0 |
| returned | CC₉₃ | 10π | 42 | 3 | 0 |
| returned | CC₉₃ | 12π | 21 | 1 | 0 |
| returned | CC side, pair93 and tail93 | each T | 6 | 0 | 0 |
| visited | CC₄₇ | 8–12π | 15 | 1 | 0 |
| visited | CC₉₃ | 6–12π | 8 | 0 | 1 |

- **The CC side:** all 24 are bounded on ref48, under table 4's formula. Under the variants' own declarations
  (`decl93_*`) they are bounded too.
- **The returned understatement, `band_8_10|group|1e-8#23`** (V = 9.9π, 1 knot):
  - Under the CC₄₇ fallback at 6π and 8π: D = 1.65e-43 against te = 3.25e-43 on the smooth-phase reference (D/te 0.51),
    eps_s 1.15e-43. ref48 agrees with the smooth-phase reference to 2.3e-44.
  - Under the CC₉₃ fallback the same leaf's check is untrusted (r = 1.37), so it is bisected.
  - v4 could not see it (eps_v4 1.8e-42).
- **The visited understatement, `band_20_32v|group|1e-7#43`:** at 12π under the CC₉₃ fallback, on ref48 (D/te 0.76).
- **What stays undecided: 77 checks,** every one with the smooth-phase reference taken (`tables_add_supp.md`). Two kinds.
  - **(i) 49 checks with D/te in [0.95, 1.05], at the edge by construction** (`edge_vp_add.json`):
    - V_P is closer to the reference than Q on all 49, with |V_P error|/|Q error| of median 0.028.
    - Q's error equals the halves' error (median ratio 1.07).
    - D ≈ δ₁ = |V_P − halves| (median D/δ₁ 1.10).
    - So the check's declaration measures the very error its returned value shares with the halves. D sits on te within
      the (1 − r) factor, and |D − te| is below the reference's stated error.
    - This class includes every edge leaf the orchestrator named:

      | leaf | T | D | te_s | eps_s |
      |---|---|---|---|---|
      | `band_10_12|group|1e-7#7`, `…1e-8#24` | 6, 8, 10π | 6.73e-41 | 6.77e-41 | 6.0e-42 |
      | `band_16_20|group|1e-8#32` | 10, 12π | 4.03e-42 / 4.94e-42 | 3.86e-42 / 4.79e-42 | 3.1e-43 |
      | `band_6_8|group|1e-7#40`, `…1e-8#59` | 6π | 3.90e-45 | 3.89e-45 | 8.8e-47 |

    - `band_6_8|group|1e-8#8` at 6π became bounded on the smooth-phase reference: D 1.21e-42, te 1.18e-42, eps 2.8e-44.
  - **(ii) 28 checks where the reference's own stated error exceeds |D − te|:**
    - Most are `band_20_32` group leaves at 6π, where the smooth-phase reference's four readings scatter by more than te.
      For example, `band_20_32|group|1e-7#94`: D 3.85e-48, te_s 7.8e-47, eps_s 1.3e-46, D/te 0.05.
    - On these, D/te ranges from 0.05 to 4.0. No reference taken here can decide them.
- **"At the noise floor" (A.4) is not informative as I defined it.** The rule I fixed beforehand labels a check when
  2 s₄₇ ≥ |D − te|. Every undecided check meets it, with 2 s₄₇/|D − te| of at least 38, so the label separates nothing.
  The table reports both numbers, and I force no verdict (addendum deviation 4).
- **v4 against ref48:** the two disagree beyond both errors on 8 leaves (34 checks).
- **The orchestrator's 31-leaf check:** its checks (trusted, CC₉₃ fallback, undecided on v4, T ∈ {6, 8, 10, 12}π)
  are a subset of this selection. On my references none of them on a returned leaf understates; one visited check of this selection does
  (`band_20_32v|group|1e-7#43`, 12π).

#### B — `R:a:W2-0-12977-5` (`addendum/out/dissect_b.md`, `check_b_region.json`, `quarter_b_tree.json`, `quarter_b_variant.json`)

- **The call:** an analytic Gqr call, group G−q+r, k = 3.14×10⁵/Mpc. Part A's reference is −1.6152007252×10⁻²⁴.

  | code | ratio |v − ref|/abserr | regions returned | differ from the others |
  |---|---|---|---|
  | tree | 0.0485 | 36 | 21 |
  | V93T8 | 0.0538 | 32 | 17 |
  | V93T10 | 0.0498 | 30 | 15 |
  | V93T12 | 2.79 | 21 | 6 |

  - 15 regions are common to all four codes.
  - Every differing region was measured on ref48 by a registered run, `levin-phase-floor-07d-add-dissect-b-20261124T105107`:
    six workers, 29 regions, 14 min.
- **What carries it.** Under V93T12 one Levin region carries the whole understatement:
  - span `[0x1.3744465540140p+4, 0x1.45b4e8df10b9ep+4]`, depth 4, V = 59.4π;
  - returned trusted, declared total_err 4.46e-32 against a true error of −3.62e-31 (decl/true 0.12);
  - the call's error is −3.58e-31.

  Under the tree, V93T8 and V93T10 the same span is not trusted, and is bisected to depths 7–9.
- **Why it is trusted at 12π only** (`check_b_region.json`, the reproduction that is bit for bit with I6):
  - **The check:** V_P, the halves and the four quarters.
    - At 6, 8 and 10π all six sub-solves are Levin, r = 4.98, untrusted.
    - At 12π the sixth sub-solve, the right half's right quarter (V = 10.26π), takes the CC₉₃ route, and r falls to
      0.048 (δ₁ 4.3e-32, δ₂ 2.1e-33), so the region is trusted.
  - **The quarters** (`quarter_b_*.json`):

    | quarter | V | Levin error | CC₉₃ error | CC₉₃ declared (V93T12) |
    |---|---|---|---|---|
    | sixth, the right half's right quarter | 10.26π | +2.13e-31 (its own solve's max(abserr, phase_err) is 3.5e-37) | −9.5e-35 | 4.1e-33, bounded |
    | fifth, its sibling | 12.85π, so still Levin | −1.44e-31 | −6.2e-35 | |

  - **On the region:**
    - V_P, the halves' sum and Q all carry nearly the same error: −4.03e-31, −3.60e-31, and −1.49e-31 at T ≤ 10π
      (−3.62e-31 at 12π).
    - At T ≤ 10π the sixth quarter's Levin error, +2.13e-31, made Q disagree with the halves, and the check refused.
    - At 12π the accurate CC₉₃ value removes that disagreement. Q then agrees with the halves, both carrying the error
      common to the region's Levin solves, and the check trusts it.
- **So the mechanism is a change in a trust check's sub-solves.**
  - The CC₉₃ sub-solve is the accurate one, and its pair93 declaration bounds its error (43×).
  - What fails is the check: it sees only differences between Levin estimates that share an error. An inaccurate quarter
    had been hiding that agreement.
  - No CC₉₃ leaf with V in [10, 12)π is returned by V93T12 on this call.
- **Is the mechanism present below budget under V93T10 or V93T8?** Not on this call.
  - Under both, the same region's check refuses (r = 4.98).
  - Every differing region they return is bounded, with decl/true of 3.2 to 2.1×10⁴. That includes the CC leaves with V
    in [8, 10)π under V93T10: 436 and 2.07×10⁴.
  - The exceptions are three Levin regions with V = 662π, 701π and 1,530π, returned under all four codes, the tree
    included. Their decl/true is 0.0096–0.51, but their errors (≤ 2.7e-36) are about 10⁵ below the call's budget. That
    is a different mechanism: high-V Levin leaves understating on their own.
  - I measured only this call. Whether the sub-solve mechanism occurs below budget on other calls under V93T8 or V93T10
    is not measured here.

#### Addendum deviations

1. **`dissect_b.py` first ran as an unregistered background command** and passed ten minutes.
   - I stopped it at about 12 min, with no output written.
   - It was restructured into `measure I N` and `combine` modes, the same rule, and rerun as the registered run above.
   - Its first stdout is kept as `addendum/out/cmd/09_dissect_b_v1_killed_over_10min.txt`.

   **UNINTENDED DRIFT.**
2. **`check_b_region.py`'s first version** would have re-measured the region's reference, about 14 min unregistered. I
   stopped it within a minute, before any output, and rewrote it to read the region's ref48 from the registered run. Its
   stdout is kept as `addendum/out/cmd/11_check_b_region_v1_stopped.txt`. **UNINTENDED DRIFT.**
3. **The supplementary smooth-phase pass** (`addendum/state/supplementary_pass_add.json`) was written after the A.4
   tables were read.
   - The reason: on those 17 leaves the last doubling's change itself exceeds |D − te₄₈|, so the fixed rule's "noise
     decides" test excludes them although ref48 cannot resolve them.
   - Its results are reported apart, in `tables_add_supp.md`, and change no fixed-pass verdict: all its checks stay
     undecided.
   - `smooth_add.py` gained a `--list` option for it; each output records the script's SHA-256.

   **IMPLEMENTATION CHOICE.**
4. **The "noise floor" proxy, 2 s₄₇,** was fixed before reading and turned out uninformative (above). It is reported, not
   relied on. **IMPLEMENTATION CHOICE.**
5. **Two quarters that are sub-solves, not returned regions, were measured for B.2** (`quarter_b.py`, registered run
   `levin-phase-floor-07d-add-quarter-b-20261124T110740`, two processes, 5 min). They go beyond "the differing leaves",
   to say which value carries the error. **IMPLEMENTATION CHOICE.**
6. **The driver and launcher are copied byte for byte into `addendum/scripts/`** (`out/cmd/02_driver_copy_sha256.txt`),
   so that the runs' records land under `addendum/`. **STRUCTURALLY REQUIRED.**

#### Addendum verification

- **Four registered runs,** all done and exit 0. Nothing is running: the registry lists 110 runs, all finished.
  - add-ref48: 6 of 6 commands;
  - add-dissect-b: 7 of 7;
  - add-quarter-b: 2 of 2.
- **Processes:** at most six at once. No Python ran while add-ref48 or add-dissect-b held six workers; the scoring and
  supplementary readers ran while add-quarter-b held two.
- **Checks:**
  - the smooth probe equals the run on 3 of 3 leaves;
  - the selection's D equals table 4's D on every Levin check, which `select_add.py` asserts;
  - the trust-check reproduction is the one verified bit for bit (488 of 488).
- **Files:** no file in `addendum/` is over 2 MB and none is a pickle. `addendum/KEPT_ON_MAC_STUDIO.txt` lists the run
  directories' large files, if any.
- The worktree's `git --no-optional-locks status --short --ignored` is empty.
