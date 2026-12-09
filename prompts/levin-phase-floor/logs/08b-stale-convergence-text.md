# levin-phase-floor 08b — stale text about convergence and `atol`, left by 08a

**Subject:** prompt 08b §1–§5, on the laptop, in the main checkout `/Users/ds283/Documents/Code/SecondaryGWKit`, branch
`handover-remedial`, by a fresh-context subagent.
- **Dispatch SHA:** `dac8ac474e910d9d75690620aa39720166c7aac7` (`dac8ac47`). `HEAD` was the same at the start and
  before staging. The code is 08a's: `git diff --stat 6cd4257f dac8ac47 -- '*.py'` is empty. Dispatch blobs:
  `AdaptiveLevin/levin_quadrature.py` `d51660e4…`, `ComputeTargets/QuadSourceIntegral.py` `205f5fcd…`,
  `ComputeTargets/tests/test_phase_groups.py` `edeecec3…`.
- **Gate:** `git status --short` empty; `runregistrykit list` at the start, 127 runs, 125 finished, 2 `unknown`
  (pre-registry), nothing `running` or stale; the seven roots taken at the dispatch `HEAD` (below). No Ray was started,
  no store was opened, no run was registered, nothing was written under `var/`.

**Commit:** `619c6820`, the one commit of this log, on `dac8ac47`. Reviewed by the orchestrator and pushed
2026-12-09 (`prompts/levin-phase-floor/orchestrator/prompt-08b.md` §A.5).

**Result:** text only. The driver's `"converged"` docstring entry and the comment on the returned key give the
expression's three terms and the ways it is False, budget misses apart from the untrusted and guard terms, which need
not hold the stop open. The three warnings no longer claim that the error exceeds the request, that no leaf could be
refined, that a larger `depth_max` helps, or that reaching the cap means the budget was unmet. The `atol_sub` comment
and `phase_group_Levin_integral`'s `atol` paragraph say what the shares sum to, in unscaled units, and point to
`total_converged`'s docstring. A test docstring names `phase_group_Levin_integral`. §3's check: all three files
**EQUAL**; both breakages, and a third, caught. The seven roots equal their baselines. No issue opened, closed or
narrowed.

## What shipped

Line numbers are at the commit.

- **`AdaptiveLevin/levin_quadrature.py`**
  - `adaptive_levin_sincos`'s `"converged"` entry (line 6897; §1.1).
  - `_adaptive_levin`'s comment on the returned `"converged"` key (line 6310; §1.2).
  - The string constants of three `_logger.warning` calls in `_adaptive_levin` (§1.3): the not-converged warning (line
    6184), its branch that is not node-limited (line 6204), and the depth-cap warning (line 6240). Their calls,
    arguments and argument order are unchanged (§3).
  - The health-check comment above the depth-cap warning gains one sentence (line 6226; deviation 1).
- **`ComputeTargets/QuadSourceIntegral.py`**
  - The `atol_sub` comment in `evaluate_QuadSource_integral` (line 814; §1.4): its first sentence is replaced, the rest
    kept.
  - `phase_group_Levin_integral`'s `atol` paragraph (line 1040; §1.5). The `:return:` is unchanged.
- **`ComputeTargets/tests/test_phase_groups.py`** — the docstring of
  `TestStructure.test_G_only_regime_is_the_current_Levin_integrand` (line 808; §1.6). The test's code is unchanged.
- **Records**, `docs/levin-phase-floor/08b/`:
  - `scripts/ast_check.py` (`black`-formatted; SHA-256 `3eba75a5078b1b80c4131cfa1ce19ce67446e92edfe773851f5e01748bb22a65`),
    begun as a copy of 08a's;
  - `ast_check.out` (`1225ec19…`), the run on the tree committed;
  - `breakage_run1_depth21.out` (`f8dc33b4…`), `breakage_run1_reverted.out` (`1225ec19…`),
    `breakage_run2_converged_key.out` (`0187c8a5…`), `breakage_run2_reverted.out` (`1225ec19…`) and
    `breakage_run3_other_warning.out` (`98881cb9…`; deviation 4).

### The texts, before and after

**§1.1, `adaptive_levin_sincos`'s `"converged"` entry.** Before:

```
          * "converged" -- True if "abserr" <= max(atol, rtol*|value|), i.e. whether the request
            was met in aggregate, and no subinterval returned failed the trust check. The driver
            refines until both hold, so False means no subinterval could be refined further:
            every one still holding error back is at depth_max or floor-limited, or one at
            depth_max is untrusted; or the call stopped node-limited (see "node_limited").
```

After:

```
          * "converged" -- True iff its three terms hold: "abserr" <= max(atol, rtol*|value|)
            (the call's budget), no subinterval returned is untrusted ("num_untrusted_regions"),
            and none returned is guarded and re-solved at depth_max ("num_guard_at_depth_max").
            The budget is missed only by a call that stopped with no subinterval refinable (each
            at depth_max or floor-limited; the window and chase stops return their stopped ones
            floor-limited) or node-limited (see "node_limited"). An untrusted or re-solved guarded
            subinterval at depth_max is a term of its own, not a budget miss: it is not refined,
            so it does not hold the stop open, and a call can stop with its budget met and be
            False by it alone. See DEFAULT_LEVIN_MAX_DEPTH's comment for the rule at the cap.
```

**§1.2, the comment on the returned key.** Before:

```
        # True if the aggregate abserr meets max(atol, rtol*|value|) -- the call's budget, which
        # the loop refines until it is met or no leaf is refinable (06c) -- and no leaf returned is
        # untrusted. False means every leaf still holding error back is at depth_max or
        # floor-limited, or a leaf at depth_max failed the trust check one level down.
```

After:

```
        # True iff the aggregate abserr meets max(atol, rtol*|value|) -- the call's budget (06c)
        # -- and no leaf returned is untrusted or a guarded leaf re-solved at depth_max: the three
        # terms of converged above. The budget is missed only by a call that stopped node-limited
        # or with no leaf refinable (each at depth_max or floor-limited). An untrusted or guarded
        # leaf at depth_max makes it False by its own term and does not hold the stop open. See
        # adaptive_levin_sincos's docstring.
```

**§1.3, the three warnings**, verbatim as the AST holds them (implicit concatenations joined;
`docs/levin-phase-floor/08b/ast_check.out`):

1. The not-converged warning. Before: `'!! WARNING (adaptive_levin, %s): the aggregate error estimate exceeds what was
   requested | abserr_total=%.3g > requested=%.3g (atol=%.3g, rtol=%.3g)'`. After: `'!! WARNING (adaptive_levin, %s):
   the call is not converged | abserr_total=%.3g, requested=%.3g (atol=%.3g, rtol=%.3g) | converged needs abserr_total
   <= requested, no leaf returned untrusted, and no guarded leaf returned re-solved at depth_max'`.
2. The branch that is not node-limited. Before: `'   -- no leaf of the partition could be refined further: of %d
   leaves, %d are at depth_max (%d of them with an error estimate that failed the trust check one level down) and %d
   are limited by the round-off floor (Chen et al. eq. 151); consider a looser atol/rtol, a larger depth_max, or a
   smaller chebyshev_order'`. After: `'   -- of %d leaves returned, %d are at depth_max (%d of them with an error
   estimate that failed the trust check one level down) and %d are limited by the round-off floor (Chen et al. eq.
   151); none of these is refined further. If abserr_total exceeds requested, consider a looser atol/rtol, or a
   smaller chebyshev_order where floor-limited leaves hold it back'` (deviation 2).
3. The depth-cap warning. Before: `"!! WARNING (adaptive_levin, %s): bisection reached the maximum depth %d while the
   call's error budget was unmet | %d subintervals (%d direct), %d Levin solves | atol=%.3g, rtol=%.3g"`. After: `"!!
   WARNING (adaptive_levin, %s): bisection reached the maximum depth %d, which alone does not mean the call's error
   budget was unmet | %d subintervals (%d direct), %d Levin solves | atol=%.3g, rtol=%.3g"`.

The health-check comment's added sentence (deviation 1): "Reaching the limit does not by itself mean the budget was
unmet: an untrusted leaf, or a guarded one, is refined whatever the budget says and can be chased to depth_max, and a
call can return such a leaf at depth_max, or a leaf trusted there, with its budget met. "converged" and the warnings
above say whether it was."

**§1.4, the `atol_sub` comment.** Before, its first sentence: "the caller's atol bounds the whole integral; each
sub-interval gets its share by length in log(1+z') (prompts/levin-refactor prompt 05, audit C3)." After: "each
sub-interval gets a share of the row's atol by its length in log(1+z') (prompts/levin-refactor prompt 05, audit C3).
The shares sum to atol over every sub-interval, numeric_quad's included, and are in the integral's unscaled units:
numeric_quad_integral and phase_group_Levin_integral multiply value and abserr by (1 + z_response) after their calls.
For the bound the row then meets, see QuadSourceIntegral.total_converged's docstring." The rest ("This once matched …
[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]") is unchanged: it is still true.

**§1.5, `phase_group_Levin_integral`'s `atol` paragraph.** Before: "atol is the absolute tolerance for this
sub-interval; each group receives atol / n_groups so that the linear sum of the groups' error bounds is bounded by
atol. rtol is passed to every group unchanged (a relative tolerance has no additive share)." After: "atol is the
absolute tolerance for this sub-interval, in the integral's unscaled units; each group receives atol / n_groups, so
the groups' shares sum to atol. rtol is passed to every group unchanged (a relative tolerance has no additive share).
A group's request is the larger of its share and rtol times its own unscaled value, so the groups' errors are not
bounded by atol alone; and the returned "abserr", like "value", is scaled by (1 + z_response). See
QuadSourceIntegral.total_converged for the bound a row meets."

**§1.6, the test docstring.** Before: "With both T smooth the single group must be f_sin = A_G f / H^2, f_cos = 0, the
integrand WKB_Levin_integral hands to the driver today (QuadSourceIntegral.py:1099-1105)." After: "With both T smooth
the single group must be f_sin = A_G f / H^2, f_cos = 0, the integrand phase_group_Levin_integral
(QuadSourceIntegral.py) hands to the driver for a sub-interval in this regime."

## Predictions and verdicts

08b has none: it changes no computed value, no default, no rule, no flag and no condition. Its acceptance is §3's check
and the seven roots, under Verification.

## Deviations from the prompt

1. **The health-check comment is amended by one sentence.** §1.3: "The health-check comment above it may be corrected
   in the same way, if it makes the same claim." The comment (lines 6220–6224 at the dispatch SHA) does not say in
   words that the budget was unmet; it gives an unattainable request as the reason "the bisection runs to the depth
   limit", which is the warning's rationale, and so carries the claim the warning made. Its sentences are kept, and
   one is added saying that reaching the limit does not by itself mean the budget was unmet, from the code: an
   untrusted leaf is chosen first and refined whatever the budget says (`_push_candidate`, lines 5294–5308; the stop
   needs `untrusted_refinable` empty, 5877), a guarded leaf below `depth_max` has an infinite error (comment at
   5103–5106), and a leaf at `depth_max` is checked and may be trusted there (`_check_leaf`, 5577–5579, 5586–5591).
   `IMPLEMENTATION CHOICE`.
2. **The not-node-limited branch keeps its other advice, made conditional.** §1.3: "It may keep the other advice, if
   that advice is still sound." "A looser atol/rtol" is sound only where the budget is unmet, and "a smaller
   chebyshev_order" only where floor-limited leaves hold it back (it lowers eq. (151)'s floor; the second health
   check's comment, lines 6251–6259 at the dispatch SHA). The branch is also reached by a call unconverged only by
   the untrusted or guard term, where neither helps. So the advice is kept under "If abserr_total exceeds requested",
   with the order "where floor-limited leaves hold it back". "A larger depth_max" is dropped, as §1.3 requires.
   `IMPLEMENTATION CHOICE`.
3. **§1.1's guard term is pointed at `"num_guard_at_depth_max"`, which is counted where it is made, not where it is
   returned.** §1.1 asks for "all three of its terms" as "the `converged` expression has" them; the third is
   `num_guard_at_depth_max_returned == 0` (lines 6136–6138, 6153–6155 at the dispatch SHA), which is not a returned
   key. The returned key is `"num_guard_at_depth_max"` (6422), counted in `_make_leaf` when a guarded leaf is
   re-solved at `depth_max` (5112–5114). The two are equal: a leaf at `depth_max` is not refinable (`_refinable`,
   5291–5292) and so is never bisected; it is returned. The entry states the term ("none returned is guarded and
   re-solved at depth_max") and names the key as where it is counted. And the budget-miss clause names the window
   stop beside 08a's chase stop: a stopped window's leaves are returned floor-limited too (`_add_leaf`, 5286–5288;
   `_floor_limit_stopped_window_leaf`, 5659–5684). Neither changes what the entry concludes. `IMPLEMENTATION CHOICE`.
4. **A third breakage, and a reverted run after each.** §3 asks for two breakages, each reverted and the check run
   again. Each has its reverted run recorded (`breakage_run1_reverted.out`, `breakage_run2_reverted.out`, both
   byte-identical to `ast_check.out`). A third, beyond §3, exercises the rule that a changed log string must lie in
   `_adaptive_levin`: a string constant in two `_logger.warning` calls outside it (`np.-inf` → `-np.inf`, lines 2841
   and 3738) is reported, the masked ASTs equal but both strings not allowed, and the file UNEQUAL. `IMPLEMENTATION
   CHOICE`.

No `UNINTENDED DRIFT`. No difference was found between the prompt's account of a mechanism and the code: the terms of
`converged`, the stops, which terms need not hold the stop open, how the `atol` shares are formed and where
$1+z_{\rm response}$ falls are as §1 says. Every line number the orchestrator gave matched the dispatch SHA.

## Verification performed

**Each §1 statement against the code at `dac8ac47`** (line numbers at that SHA):
- `_refinable` (5291–5292): `leaf.depth < depth_max and not leaf.region._phase_limited`. `_push_candidate`
  (5294–5308) keeps a leaf in `untrusted_refinable` only if it is refinable.
- Step 1 (comment 5840–5857, code 5858–5882): the budget `break` (5880) needs every leaf checked or floor-limited
  (5867–5876) and `untrusted_refinable` empty (5877); `node_limited` is set there when `check_eprime` meets the
  request and `check_eprime + |check_node|` does not (5878–5879). Step 3: `_pop_candidate()` None, `break`
  (5886–5888). So `budget_met` False comes only from a step-3 stop (no refinable leaf: each at `depth_max` or
  floor-limited) or the node-limited stop: a budget stop meets it by the same arithmetic, `_sum_leaves_ascending`
  over the same leaves (5862–5866 against 6094–6098, 6151–6152).
- `converged = budget_met and num_untrusted == 0 and num_guard_at_depth_max_returned == 0` (6153–6155).
- An untrusted leaf returned is at `depth_max`: a floor-limited leaf has `_trusted` reset to `None`
  (`_exempt_floor_limited`, 5617–5622; `_floor_limit_stopped_window_leaf`, 5680), and both stops leave no refinable
  untrusted leaf. A guarded leaf at `depth_max` is re-solved by the nested pair and marked checked (5109–5116,
  5236–5239); it is not refinable, and its error is finite, so it does not hold the stop open.
- The depth-cap warning fires on `max_depth >= depth_max` (6233), `max_depth` the deepest leaf made (`_make_leaf`,
  5074–5075), whatever the budget.
- `ComputeTargets/QuadSourceIntegral.py`: `total_log_width` over every sub-interval (795); `atol_sub` (821) passed to
  `numeric_quad_integral` (834) and `phase_group_Levin_integral` (862); `atol_group = atol / len(groups)` (1061),
  passed with `rtol` to each `adaptive_levin_sincos` (1066–1076), whose request is `max(atol, rtol*|val|)` on its own
  value; `scale = 1.0 + z_resp` applied to value and abserr after the calls (1079–1082), and likewise in
  `numeric_quad_integral` (1779–1782).
- The test's regime `(True, False, False)`: `phase_group_Levin_integral` builds its groups with
  `build_phase_groups(regime, Gk=Gk_f, …)` (1051–1058) and hands `group.f_sin`, `group.f_cos` to the driver (1066–1068);
  no `WKB_Levin_integral` exists in the module.
- 08a's texts, `DEFAULT_LEVIN_MAX_DEPTH`'s comment (283–303) and `total_converged`'s docstring (1993–2047), read
  against the same lines: no contradiction of the code (but see Observations, item 1).

**§2's search, before editing §1.3.** The seven roots have two `assertLogs` uses:
`AdaptiveLevin/tests/test_levin_cc_floor.py:475` (`_log_depth_history`, INFO, "improvement=not defined") and
`AdaptiveLevin/tests/test_levin_quadrature.py:406` (WARNING, a message containing "clamp"). Neither matches the three
messages, and no new text contains either substring. A search of the seven roots for substrings of the three messages
("aggregate error estimate", "exceeds what was", "refined further", "larger depth_max", "maximum depth", "budget was
unmet", "bisection reached", "no leaf of the partition", "looser atol", "WARNING (adaptive_levin") found nothing. The
`"!! WARNING"` checks in `ComputeTargets/tests/test_stored_phase_residual.py` read printed output, and the prefix is
unchanged. Outside `docs/` and `prompts/`, `git grep` finds the messages' text only in `levin_quadrature.py`.

**§3's check** (`docs/levin-phase-floor/08b/scripts/ast_check.py`, SHA-256 `3eba75a5…`), base `dac8ac47`. Per file:
docstrings removed, every string constant inside an argument of a `_logger.warning` call replaced by a placeholder,
`ast.dump(…, include_attributes=False)` compared; then every differing string constant matched node for node and
checked to lie in a `_logger.warning` call in the module-level `_adaptive_levin`.

| run | `levin_quadrature.py` (blob) | verdict | `QuadSourceIntegral.py` | `test_phase_groups.py` | exit |
|---|---|---|---|---|---|
| the tree committed (`ast_check.out`) | `2cd3d2d9…` | EQUAL, 3 log strings changed, 0 outside the allowed calls | `f7ebea82…` EQUAL | `74d0065c…` EQUAL | 0 |
| breakage 1: `DEFAULT_LEVIN_MAX_DEPTH = 21` | `8aae7b5f…` | **UNEQUAL** (masked ASTs differ) | EQUAL | EQUAL | 1 |
| reverted | `2cd3d2d9…` | EQUAL | EQUAL | EQUAL | 0 |
| breakage 2: the returned key `"converged"` → `"converged_"` | `45800128…` | **UNEQUAL** (masked ASTs differ) | EQUAL | EQUAL | 1 |
| reverted | `2cd3d2d9…` | EQUAL | EQUAL | EQUAL | 0 |
| breakage 3 (deviation 4): `np.-inf` → `-np.inf` in two warnings outside `_adaptive_levin` | `709e70e4…` | **UNEQUAL** (masked ASTs equal; 5 strings changed, 2 not allowed) | EQUAL | EQUAL | 1 |

`_logger.warning` calls: 21 in `levin_quadrature.py` at base and in the tree; 0 in the other two files. Docstrings
changed, by qualified name: `adaptive_levin_sincos`; `phase_group_Levin_integral`;
`TestStructure.test_G_only_regime_is_the_current_Levin_integrand`. Log strings changed: the three of §1.3, all in
`_adaptive_levin` (lines 6184, 6204, 6240 in the tree). Both reverted runs' outputs are byte-identical to
`ast_check.out`; after breakage 3 the file was restored byte for byte before the final run. `black --check` on the
three `.py` files and `ast_check.py`: unchanged.

**The seven roots**, before (at `dac8ac47`, the tree clean) and after (the tree committed):

| root | before | after |
|---|---|---|
| AdaptiveLevin | 163, OK | 163, OK |
| ComputeTargets | 784, OK | 784, OK |
| CosmologyModels | 39, OK | 39, OK |
| LiouvilleGreen | 156, OK (skipped=1) | 156, OK (skipped=1) |
| ObjectFactories | 280, OK | 280, OK |
| RunDrivers | 127, OK | 127, OK |
| tools | 64, OK | 64, OK |

Every count equals the orchestrator's baselines at `6cd4257f`. The known wall-clock flake (`test_tk_wkb_phase … test_wall_time_per_object`) did not fail in either run, so it was not re-run. A first after-run, and a first set of §3's runs, were taken on a draft whose §1.1 entry named only the chase stop; the after-runs were stopped, the entry gained the window stop (deviation 3), and every run recorded here, §3's included, was taken again on the tree committed.

**`git diff --stat`** names only `AdaptiveLevin/levin_quadrature.py`, `ComputeTargets/QuadSourceIntegral.py` and
`ComputeTargets/tests/test_phase_groups.py`, with the records `docs/levin-phase-floor/08b/`, this log and the board's
08b row.

## Observations not acted on

1. **08a's `total_converged` docstring says "False means what it always has: some Levin call did not meet its
   request"** (`ComputeTargets/QuadSourceIntegral.py` line 2036 at the dispatch SHA, 2043 at the commit). A call that
   is False only by the untrusted or guard term met its budget. The next sentence lists those terms "by separate terms
   of "converged" and not budget misses", so the docstring does not contradict the code, and "request" can be read as
   the whole of `"converged"`; but read with §1.1's split it is loose. Not edited: 08a's text, §1.7. A later text
   prompt could say "some Levin call did not converge".
2. **`_adaptive_levin`'s own docstring, its step list** (lines 4552–4561): "1. If E_call meets the request, stop:
   converged." A call that stops there with an untrusted leaf, or a guarded leaf re-solved, at `depth_max` is not
   converged (the same docstring says so for the untrusted leaf at 4610–4614). And "4. If no leaf is refinable, stop:
   unconverged" is the rounding edge's claim (item 3). Stale text of the same kind as 08b's, outside its sites.
3. **The rounding edge** (08a's item 4) stays an observation, as the prompt directs. Its claim is also in the comment
   above `budget_met` (lines 6143–6150): a call "that stopped because no leaf was refinable does not" meet the budget.
4. **The depth-cap warning's second line** (a separate `_logger.warning`, lines 6246–6249 at the dispatch SHA, 6251–6254
   at the commit): "consider relaxing atol/rtol, or check that the phase function is accurate enough to support the
   requested tolerance". It is not one of §1.3's three; its advice presumes the budget unmet, which the first line no
   longer claims. Left as it is.
5. **`ComputeTargets/phase_groups.py` carries 08a item 7's stale reference three times**: its module docstring (line
   103, "the integrand the existing `WKB_Levin_integral` uses (`QuadSourceIntegral.py:1099-1105`)"; lines 124–125,
   "`WKB_Levin_integral.Levin_deriv` … (`QuadSourceIntegral.py:1113-1120`)") and `levin_theta`'s docstring (lines
   196–197, "what `WKB_Levin_integral` currently passes (`QuadSourceIntegral.py:1122-1145`)"). Outside 08b's paths.
   (`ComputeTargets/tests/test_quadsource_integral.py` lines 1402 and 1464 name `WKB_Levin_integral` in the pre-commit
   file at `PRE_COMMIT_SHA`, which is correct.)
6. **A typo in two warnings**, `levin_quadrature.py` lines 2841 and 3738: "np.-inf" for `-np.inf`. Not convergence
   text; used only as breakage 3, and reverted.

## State handed on

- 08a's observations 1–3 and 5–7 are corrected in the code text, with the depth-cap warning. No computed value,
  default, rule, flag or condition changed. Item 4, the rounding edge, stays an observation.
- No issue moved; `docs/OPEN_ISSUES.md` unchanged.
