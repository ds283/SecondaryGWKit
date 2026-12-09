# levin-phase-floor 08c — the remaining stale text found by 08b

**Subject:** prompt 08c §1–§5, on the laptop, in the main checkout `/Users/ds283/Documents/Code/SecondaryGWKit`, branch
`handover-remedial`, by a fresh-context subagent.
- **Dispatch SHA:** `2768cf14c72cb13076da046b718bef169f2857ed` (`2768cf14c`). `HEAD` was the same at the start and
  before staging. The code is 08b's: `git diff --stat 619c6820 2768cf14c -- '*.py'` is empty. Dispatch blobs:
  `AdaptiveLevin/levin_quadrature.py` `2cd3d2d9…`, `ComputeTargets/QuadSourceIntegral.py` `f7ebea82…`,
  `ComputeTargets/phase_groups.py` `6988375e…`.
- **Gate:** `git status --short` empty; `runregistrykit list` at the start, 127 runs, 125 finished, 2 `unknown`
  (pre-registry), nothing `running` or stale; the seven roots taken at the dispatch `HEAD` (below). No Ray was started,
  no store was opened, no run was registered, nothing was written under `var/`.

**Commit:** `659558a6`, the one commit of this log, on `2768cf14c`. Reviewed by the orchestrator and pushed
2026-12-09; the user accepted deviation 1 (`prompts/levin-phase-floor/orchestrator/prompt-08c.md` §A.5).

**Result:** text only. `total_converged`'s docstring says that False means some Levin call did not converge, and names
the window stop beside the chase stop. `_adaptive_levin`'s step 1 no longer calls a call that stops there converged: it
is converged unless it returns an untrusted leaf, or a guarded leaf re-solved, at `depth_max`. The depth-cap warning's
second line gives its advice only if `abserr_total` exceeds `requested`. `phase_groups.py`'s module docstring and
`PhaseGroup.levin_theta`'s docstring name what does each job at `HEAD`, with no line numbers. "np.-inf" is "-np.inf" in
fourteen strings (seven warnings, seven `ValueError` messages). §3's check: all three files **EQUAL**; the three
breakages caught. The seven roots equal their baselines. No issue opened, closed or narrowed.

## What shipped

Line numbers are at the commit.

- **`AdaptiveLevin/levin_quadrature.py`**
  - `_adaptive_levin`'s docstring, step 1 of the step list (line 4552; §1.2). Step 4 and the comment above
    `budget_met` are unchanged.
  - The string constant of the depth-cap warning's second `_logger.warning` (line 6254; §1.3). The call has no
    arguments before or after.
  - "np.-inf" → "-np.inf" in fourteen string constants (§1.5): the `_logger.warning` / `raise ValueError` pairs at
    2841/2846 and 2890/2895 (`_Basis_SinCos.build_Levin_data`), 3255/3260, 3289/3295 and 3415/3420
    (`_adaptive_levin_subregion_impl`), 3727/3732 (`_adaptive_levin_subregion_cc._check_f`) and 3738/3743
    (`_adaptive_levin_subregion_cc._check_theta_prime`). None is in `_adaptive_levin`.
- **`ComputeTargets/QuadSourceIntegral.py`** — `QuadSourceIntegral.total_converged`'s docstring, one sentence and one
  parenthesis of the paragraph that follows it (line 2043; §1.1).
- **`ComputeTargets/phase_groups.py`** — the module docstring (lines 10–11, 19, 103–104, 120–121, 125–128) and
  `PhaseGroup.levin_theta`'s docstring (lines 197–198; §1.4).
- **Records**, `docs/levin-phase-floor/08c/`:
  - `scripts/ast_check.py` (`black`-formatted; SHA-256 `6aaeb946efd9dc39291a356fa33d8036a65942b9660f216865d9a2648af7f071`),
    begun as a copy of 08b's, which is not edited;
  - `ast_check.out` (`8a5e2488…`), the run on the tree committed;
  - `breakage_run1_depth21.out` (`8cbf1a43…`), `breakage_run2_valueerror_word.out` (`c262758e…`) and
    `breakage_run3_warning_word.out` (`e7c54d89…`), with `breakage_run1_reverted.out`, `breakage_run2_reverted.out`
    and `breakage_run3_reverted.out` (each `8a5e2488…`, byte-identical to `ast_check.out`).

### The texts, before and after

**§1.1, `total_converged`'s docstring.** Before:

```
        So a consumer reads total_abserr against |total| and its own absolute tolerance, for what
        the row actually met. False means what it always has: some Levin call did not meet its
        request. adaptive_levin_sincos's docstring gives the ways ("converged", "node_limited",
        "num_untrusted_regions", "num_chase_stops"): every leaf still holding error back is at
        depth_max or floor-limited (the chase stop's stopped leaves are returned floor-limited),
        or the call stopped node-limited; or, by separate terms of "converged" and not budget
        misses, an untrusted leaf at depth_max, or a guarded leaf re-solved there, is returned.
```

After:

```
        So a consumer reads total_abserr against |total| and its own absolute tolerance, for what
        the row actually met. False means that some Levin call did not converge.
        adaptive_levin_sincos's docstring gives the ways ("converged", "node_limited",
        "num_untrusted_regions", "num_chase_stops"): every leaf still holding error back is at
        depth_max or floor-limited (the window and chase stops return their stopped leaves
        floor-limited), or the call stopped node-limited; or, by separate terms of "converged"
        and not budget misses, an untrusted leaf at depth_max, or a guarded leaf re-solved there,
        is returned.
```

The rest of the docstring is unchanged.

**§1.2, `_adaptive_levin`'s step 1.** Before:

```
      1. If E_call meets the request, stop: converged.
```

After:

```
      1. If E_call meets the request, stop. The call is converged unless it returns an untrusted
         leaf, or a guarded leaf re-solved, at depth_max (the trust check one level down and the
         stationary-point guard, below).
```

The docstring's trust-check paragraph says it for the untrusted leaf ("the call is not converged while one is
returned", line 4616) and the guard's item 4 for the guarded one (line 4764). Step 4 ("stop: unconverged") is
unchanged.

**§1.3, the depth-cap warning's second line**, verbatim as the AST holds it (implicit concatenation joined;
`ast_check.out`, string 15). Before: `'   -- consider relaxing atol/rtol, or check that the phase function is accurate
enough to support the requested tolerance'`. After: `'   -- if abserr_total exceeds requested (the not-converged warning
above), consider relaxing atol/rtol, or check that the phase function is accurate enough to support the requested
tolerance'`.

It is true of every call that logs it. The budget is `budget_met = abserr_total <= requested_total` (line 6154), so
"abserr_total exceeds requested" is the budget unmet, in the words 08b's not-node-limited branch uses. A call whose
budget is unmet is not converged (6155–6157), so the not-converged warning (6184–6194), which prints both figures, is
logged before the depth-cap warning (6240) whenever the condition holds.

**§1.4, `phase_groups.py`.** Before and after, each reference:

1. Module docstring, the prefactor. Before: "(`QuadSourceIntegral` applies it to the integral, as the existing code does
   at `QuadSourceIntegral.py:975/:1045/:1167`)". After: "(`QuadSourceIntegral` applies it to the integral:
   `phase_group_Levin_integral` and `numeric_quad_integral` multiply value and abserr by it after their calls)". At
   `HEAD` these are the two sites (`QuadSourceIntegral.py` 1086–1089 and 1786–1789); the three lines cited were, at
   `f06f587a`'s parent, `numeric_quad_integral`, `WKB_quad_integral` and `WKB_Levin_integral`.
2. Module docstring, the bundle. Before: "bundle that one `adaptive_levin_sincos` call needs
   (`AdaptiveLevin/levin_quadrature.py:2707`)". After: "… needs (in `AdaptiveLevin/levin_quadrature.py`)".
3. Module docstring, the constant-phase group. Before: "-- the integrand the existing `WKB_Levin_integral` uses
   (`QuadSourceIntegral.py:1099-1105`)." After: "-- the integrand `phase_group_Levin_integral` hands to the driver on a
   sub-interval where G alone is oscillatory." (`phase_group_Levin_integral` builds its groups with
   `build_phase_groups(regime, …)` and hands `group.f_sin`, `group.f_cos` to `adaptive_levin_sincos`, 1058–1083.)
4. Module docstring, `theta_mod_2pi`. Before: "It is what `_three_bessel_Levin` does (`QuadSourceIntegral.py:514-528`)."
   After: "This module forms it in `_composed_theta_mod_2pi`." (Deviation 2.)
5. Module docstring, `theta_deriv`. Before: "…`log_derivative=True)`, as `WKB_Levin_integral.Levin_deriv` defines it
   (`QuadSourceIntegral.py:1113-1120`). Provided always; whether it is passed to the driver is the caller's decision
   (see the comment at `QuadSourceIntegral.py:1128-1145`)." After: "…`log_derivative=True)`, the phase spline's
   derivative with respect to log(1 + z'). Provided always; whether it is passed to the driver is the caller's
   decision: `phase_group_Levin_integral` passes it iff `LEVIN_USE_THETA_DERIV` (see the comment on that constant)."
   Nothing in `QuadSourceIntegral.py` defines the Green's function's log-derivative at `HEAD`; this module does
   (`_OscillatoryG.theta_deriv`, line 437), so the reference is replaced by what it is. The comment once at 1128–1145
   (the disabled `theta_deriv`) is succeeded by the comment on `LEVIN_USE_THETA_DERIV` (`QuadSourceIntegral.py` 96–103),
   and `phase_group_Levin_integral` passes `group.levin_theta(include_deriv=LEVIN_USE_THETA_DERIV)` (1076).
6. `PhaseGroup.levin_theta`'s docstring. Before: "`include_deriv=False` omits "theta_deriv", reproducing what
   `WKB_Levin_integral` currently passes (`QuadSourceIntegral.py:1122-1145`)." After: "`include_deriv=False` omits
   "theta_deriv"; `phase_group_Levin_integral` passes `include_deriv=LEVIN_USE_THETA_DERIV`."

"The existing code" (item 1), "the existing `WKB_Levin_integral`" (item 3) and "currently" (item 6) are gone with
their references. Every other sentence of the two docstrings is unchanged.

**§1.5, the typo.** 14 instances, the seven and seven the prompt expected; 0 left in the file
(`ast_check.out`). Example, the `ValueError` at line 3260: before `"sampled amplitude f contains non-numeric values
(np.nan, np.inf, or np.-inf)"`, after `"sampled amplitude f contains non-numeric values (np.nan, np.inf, or
-np.inf)"`.

## Predictions and verdicts

08c has none: it changes no computed value, no default, no rule, no flag and no condition. Its acceptance is §3's check
and the seven roots, under Verification.

## Deviations from the prompt

1. **§2's search found two tests that assert a substring of a §1.5 message, and it was not taken as a stop.** §2:
   "search the seven test roots for any test that matches the messages' text: `assertLogs`, `assertRaisesRegex`, or a
   substring of a message, including "non-numeric". If one does, stop (§4)." `AdaptiveLevin/tests/
   test_levin_quadrature.py` `test_nan_amplitude_raises` (line 343) and `test_all_nan_amplitude_raises` (line 353)
   assert `self.assertIn("amplitude", str(ctx.exception))`. Run at the dispatch SHA, both calls raise from
   `_adaptive_levin_subregion_impl`, line 3259 (`raise ValueError("sampled amplitude f contains non-numeric values
   (np.nan, np.inf, or np.-inf)")`), one of §1.5's fourteen. The edit changes only "np.-inf" in that string; the word
   "amplitude" is in it before and after, so the assertion cannot be affected, and both tests pass after the edit
   (AdaptiveLevin, 163, OK). I read §2's stop as a test that pins the text being changed, as 08b read its own §2 (its
   log: the `"!! WARNING"` checks match a prefix that "is unchanged"). No test matches "np.-inf", "non-numeric",
   "consider relaxing", "accurate enough" or "requested tolerance". `IMPLEMENTATION CHOICE`; the orchestrator may read
   §2 otherwise, and the commit then reverts cleanly.
2. **§1.4's `_three_bessel_Levin` reference is stale in what it claims, not only in its line number.** §1.4: "They also
   cite line numbers in `QuadSourceIntegral.py` and `levin_quadrature.py` that no longer point at what they name." The
   sentence "It is what `_three_bessel_Levin` does" is no longer true of the function: since `prompts/qsi-phase-groups`
   prompt 01 it builds its four groups as `BesselPhaseGroup` (`QuadSourceIntegral.py` 1335–1338), whose
   `theta_mod_2pi` is the atan2 of a split pair in (-pi, pi], and its comment says the signed sum "this replaced" and
   that `phase_groups.py` "is deliberately not used here" (1321–1331). Nothing at `HEAD` but this module forms a signed
   sum of `theta_mod_2pi` remainders, so §1.4's second branch applies: the reference is replaced by a sentence saying
   what the module does, naming its own `_composed_theta_mod_2pi` (`phase_groups.py` 543–551), which forms the sum and
   does not re-reduce it. The bullet's claim, that the sum is not "sum raw_theta and reduce", is unchanged.
   `IMPLEMENTATION CHOICE`.

No `UNINTENDED DRIFT`. Every other statement of §1 matched the code: step 1's budget stop can return an untrusted leaf
at `depth_max` (it needs only `untrusted_refinable` empty, line 5879, and a leaf at `depth_max` is not refinable,
`_refinable`, 5293–5294) or a guarded leaf re-solved there (marked checked and finite, so it does not hold the stop
open); the depth-cap second line is one `_logger.warning` with one string constant and no arguments (6253–6257); the
typo count was seven and seven, none in `_adaptive_levin`. The orchestrator's line numbers matched within a line or
two (its raise lines are the `raise` statements; the strings are one line below).

## Verification performed

**§2's search, before editing §1.3 and §1.5.** The seven roots' `assertLogs` uses are `AdaptiveLevin/tests/
test_levin_cc_floor.py:475` (INFO, "improvement=not defined") and `AdaptiveLevin/tests/test_levin_quadrature.py:406`
(WARNING, "clamp"); neither matches. `assertRaisesRegex` appears in `ComputeTargets/tests/test_g_phase_reanchor.py:648`
("end_partial"), `test_stored_phase_residual.py:929, 937` ("theta_residual", `RuntimeError`) and
`test_t_phase_reanchor.py:354`; none matches. `assertIn` on an exception's text: the two "amplitude" assertions of
deviation 1, and none other on these messages. A search for "non-numeric", "np.-inf", "consider relaxing", "phase
function is accurate", "accurate enough", "requested tolerance", "relaxing atol", "did not meet its" and "np.nan,
np.inf" found nothing in a test (the `-np.inf` hits are `np.nextafter` and `np.log` arguments). `git grep "np\.-inf"`
outside `docs/` and `prompts/` found only `levin_quadrature.py`.

**§3's check** (`docs/levin-phase-floor/08c/scripts/ast_check.py`, SHA-256 `6aaeb946…`), base `2768cf14c`. Per file:
docstrings removed; every string constant inside an argument of a `_logger.warning` call, or of a `ValueError(...)`
that is raised, replaced by a placeholder; `ast.dump(…, include_attributes=False)` compared; then every differing
string constant matched node for node and allowed only by the depth-cap rule (inside the second `_logger.warning`
statement of `if max_depth >= depth_max:` in the module-level `_adaptive_levin`) or the typo rule (masked, and
`old.replace("np.-inf", "-np.inf") == new`).

| run | `levin_quadrature.py` | `QuadSourceIntegral.py` | `phase_groups.py` | exit |
|---|---|---|---|---|
| the tree committed (`ast_check.out`) | `a8944e8c…` EQUAL: 15 strings changed, 14 by the typo rule, 1 by the depth-cap rule, 0 not allowed | `2dcbd42e…` EQUAL | `a704b013…` EQUAL | 0 |
| breakage 1: `DEFAULT_LEVIN_MAX_DEPTH = 21` | **UNEQUAL** (masked ASTs differ) | EQUAL | EQUAL | 1 |
| reverted | EQUAL (byte-identical output) | EQUAL | EQUAL | 0 |
| breakage 2: the `ValueError` at 3260 loses "sampled" | **UNEQUAL** (masked ASTs equal; string 6 not allowed) | EQUAL | EQUAL | 1 |
| reverted | EQUAL (byte-identical output) | EQUAL | EQUAL | 0 |
| breakage 3: the `_logger.warning` at 3255 (`_adaptive_levin_subregion_impl`) loses "sampled" | **UNEQUAL** (masked ASTs equal; string 5 not allowed) | EQUAL | EQUAL | 1 |
| reverted | EQUAL (byte-identical output) | EQUAL | EQUAL | 0 |

`_logger.warning` calls in `levin_quadrature.py`: 21 at base and in the tree; raised `ValueError` calls 14, 2 and 3 in
the three files, unchanged. Docstrings changed, by qualified name: `_adaptive_levin`; `QuadSourceIntegral.total_converged`;
`<module>` and `PhaseGroup.levin_theta` of `phase_groups.py`. "np.-inf" fixes: 14; left in the source: 0. After each
breakage the file was restored from a copy and checked byte for byte (`cmp`). `black` on the three `.py` files and
`ast_check.py`: unchanged.

**The seven roots**, before (at `2768cf14c`, the tree clean) and after (the tree committed):

| root | before | after |
|---|---|---|
| AdaptiveLevin | 163, OK | 163, OK |
| ComputeTargets | 784, OK | 784, OK |
| CosmologyModels | 39, OK | 39, OK |
| LiouvilleGreen | 156, OK (skipped=1) | 156, OK (skipped=1) |
| ObjectFactories | 280, OK | 280, OK |
| RunDrivers | 127, OK | 127, OK |
| tools | 64, OK | 64, OK |

Every count equals the orchestrator's baselines. The known wall-clock flake (`test_tk_wkb_phase … test_wall_time_per_object`) did not fail in either run, so it was not re-run.

**`git diff --stat`** names only `AdaptiveLevin/levin_quadrature.py`, `ComputeTargets/QuadSourceIntegral.py` and
`ComputeTargets/phase_groups.py`, with the records `docs/levin-phase-floor/08c/`, this log and the board's 08c row.

## Observations not acted on

1. **The rounding edge** stays an observation, as the prompt directs: step 4 of `_adaptive_levin`'s step list ("If no
   leaf is refinable, stop: unconverged", line 4560) and the comment above `budget_met` (6145–6152).
2. **`_adaptive_levin`'s docstring, a later paragraph** (lines 4683–4684): "So the loop stops on exactly the quantity
   the call reports as "abserr", and "converged" keeps its formula, abserr <= max(atol, rtol*|value|), with no
   untrusted leaf returned." It omits the guard term, which the same docstring's item 4 states. Stale text of 08c's
   kind outside its sites.
3. **`phase_groups.py`'s module docstring cites two more line numbers, in other files** (line 62):
   "(`GkSourcePolicyData.py:676`, `GkWKBIntegration.py:409`)", for the Green's function's cosine amplitude being
   identically zero. At `HEAD` 676 is in `GkSourcePolicyData.crossover_z` and 409 a comment on the phase's tables;
   `GkWKBIntegration` sets `self._cos_coeff = 0.0` at line 509. §1.4 names only `QuadSourceIntegral.py` and
   `levin_quadrature.py`, so left.
4. **`_three_bessel_Levin`'s comment cites stale line numbers in `levin_quadrature.py`** (`QuadSourceIntegral.py`
   1313–1325): ":1038, :1090", ":2360", ":1103-1105, :1120-1121". At `HEAD` those lines are a docstring, a `:param`,
   a `return float("inf")`, a parameter list and a docstring's opening. Outside 08c's paths.
5. **The "(adaptive_levin_subregion, %s)" label** in the warnings of `_Basis_SinCos.build_Levin_data` and
   `_adaptive_levin_subregion_cc` names a function they are not in. It still identifies the subregion solve; noted
   only.

## State handed on

- 08b's observations 1, 2, 4, 5 and 6 are corrected in the code text. No computed value, default, rule, flag or
  condition changed. The rounding edge stays an observation.
- No issue moved; `docs/OPEN_ISSUES.md` unchanged.
