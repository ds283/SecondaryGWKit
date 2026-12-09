# levin-phase-floor 08a — the depth cap's basis, and what `total_converged` means

**Subject:** prompt 08a §1–§5, as amended by §6 and §6a (2026-12-09), on the laptop, in the main checkout
`/Users/ds283/Documents/Code/SecondaryGWKit`, branch `handover-remedial`, by a fresh-context subagent (the third
dispatch; the first two stopped under §4 with nothing written).
- **Dispatch SHA:** `c1e4503981f4e7e543da49e20f915aa8943a705b` (`c1e45039`), the second amendment. `HEAD` was the same
  at the start and before staging. The code is unchanged since `ba43c47f` (`git diff --stat ba43c47f c1e45039` names
  only prompt and board files). Dispatch blobs: `AdaptiveLevin/levin_quadrature.py` `d1a30308…` (7,003 lines),
  `ComputeTargets/QuadSourceIntegral.py` `ab5ec769…` (2,338 lines).
- **Gate:** `git status --short` empty; `runregistrykit list` at the start, 127 runs, 125 finished, 2 `unknown`
  (pre-registry), nothing `running` or stale; the seven roots taken at the dispatch `HEAD` (below). No Ray was started,
  no store was opened, no run was registered, nothing was written under `var/`.

**Commit:** `6cd4257f`, the one commit of this log, on `c1e45039`. Reviewed by the orchestrator and pushed
2026-12-09, through the merge `f915e65c` (`prompts/levin-phase-floor/orchestrator/prompt-08a.md` §A.7).

**Result:** text only. `DEFAULT_LEVIN_MAX_DEPTH`'s comment states that it is a cost guard, the rule at the cap as the
code has it, and its basis on 08's census and Part D's D-cap. `QuadSourceIntegral.total_converged`'s docstring states
what it ANDs, that each call's request is its own (with the row bound the code implies), that it speaks neither for
`numeric_quad` nor for the row's total against `rtol`, and what a consumer reads instead, naming the three open issues.
§3's AST check: both files **EQUAL** with docstrings removed; the breakage (`DEFAULT_LEVIN_MAX_DEPTH = 21`) caught.
The seven roots equal their baselines. No issue opened, closed or narrowed.

## What shipped

Line numbers are at the commit.

- **`AdaptiveLevin/levin_quadrature.py`** — the one-line comment above `DEFAULT_LEVIN_MAX_DEPTH = 20` (line 304) is
  replaced by 21 lines in the style of `DEFAULT_LEVIN_CHEBSHEV_ORDER`'s:
  1. what it is: the maximum bisection depth of a leaf; a leaf at depth $d$ spans at most $2^{-d}$ of the call's span,
     exactly $2^{-d}$ of its depth-0 leaf, a windowed call being seeded with several (§6a 6(b)); $2^{-20}\approx10^{-6}$
     kept;
  2. a cost guard, not an accuracy setting (G3 Q4 (iii), 2026-12-08; the board's Decisions **G3** and §2.4);
  3. the rule at the cap, as §6 point 1 with §6a 6(c) states it, naming `_refinable()`, step 1 of the loop and the
     `"converged"` expression; it states the stop's rule and the expression's terms and draws no conclusion past them
     (the rounding edge, §6 point 1);
  4. the basis: the census `levin-phase-floor-08-census-20261202T184219` (code `51ed6f69`; 289,482 Levin calls,
     144,741 in 9,280 rows at each `rtol`), Part D by path (`docs/levin-phase-floor/08/factfinding/`,
     `out/tables/D-cap.md`), none at the cap at `1e-7`, `h-1e-8-0-12783` group #4 at `1e-8`, 2.5723 at caps 22/24/28,
     depth 22 from cap 24 with every leaf floor-limited, $1.7\times10^{-7}$ of the summed errors; "raising the cap
     changes no call's convergence" (§6a 6(d));
  5. that the basis holds for 08's code on A3 v2's rows, and a census at another configuration may reopen it.
- **`ComputeTargets/QuadSourceIntegral.py`**:
  - `QuadSourceIntegral.total_converged` (line 1992): the one-line docstring is replaced by §1.2's statement, points
    1–7 with §6 point 3 and §6a 6(a): the AND over the `adaptive_levin_sincos` calls `phase_group_Levin_integral` made;
    the analytic calls not in it ("eight for each Bessel order that takes the Levin path",
    `metadata["analytic"]["converged"]`); each call's `atol` share (log-width over every sub-interval, then
    `/ n_groups`), formed before the $1+z_{\rm response}$ scaling, and the bound
    `WKB_Levin abserr <= sum_i max((1 + z_response) * atol_i, rtol * |V_i|)` with its absolute part at most
    $(1+z_{\rm response})\,$`atol`; `numeric_quad` carries no flag, a row with no Levin sub-interval True by
    construction; not a test of the row's total, with D-conv's 6,183 / 7,704 of 9,280; what a consumer reads instead
    and the ways False happens; the ingredients by reference to `total_abserr`; its basis, G3 Q4 (v) (a). Issues named:
    `[08D-atol-share-is-formed-in-unscaled-units]`, `[08D-total-converged-does-not-speak-for-numeric-quad]`,
    `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`, `[09-abserr-is-a-quadrature-bound]`.
  - `QuadSourceIntegral.total_abserr` (line 1971): one sentence added, pointing to `total_converged`'s docstring.
  - The comment block "The persisted columns keep their names…" (line 912): its `total_converged` line now reads "the
    AND of the Levin calls' own "converged" flags, the phase-group calls' (not the analytic calls'); see
    QuadSourceIntegral.total_converged" (deviations 1 and 2).
  - `phase_group_Levin_integral`'s `:return:` (line 1043): `"converged"` is "the AND over its groups' calls, each
    against atol / n_groups and the full rtol".
  - The `atol_sub` comment (line 821 at the dispatch SHA) is unchanged: it does not contradict §1.2 (Observations).
- **Records**, `docs/levin-phase-floor/08a/`:
  - `scripts/ast_check.py` (`black`-formatted; SHA-256 `db20ca14c870a16cd59576d3b2f0edb512dc5c6669d8a010f4313601f9018aaa`);
  - `ast_check.out` (`d7174325…`), the run on the tree committed;
  - `breakage_run1_depth21.out` (`de1374ff…`) and `breakage_run2_reverted.out` (`d7174325…`, byte-identical to
    `ast_check.out`).

## Predictions and verdicts

08a has none: it changes no computed value, no default, no rule and no flag. Its acceptance is §3's check and the seven
roots, under Verification.

## Deviations from the prompt

1. **The comment block's line is split.** §1.2 asks that the block "changes its `total_converged` line". At the
   dispatch SHA one line held three names (`total_abserr, total_converged, total_phase_limited -- the bound above and
   the Levin driver's flags, aggregated over every group of every sub-interval`). It is split into three entries, so
   that only `total_converged`'s meaning changes; `total_abserr` keeps "the bound above" and `total_phase_limited`
   "the Levin driver's flag, aggregated over every group of every sub-interval". `STRUCTURALLY REQUIRED`.
2. **"the Levin calls'" in the comment block, narrowed (§6a point 7).** §1.2 gives the line's text as "the AND of the
   Levin calls' own `converged` flags; see `QuadSourceIntegral.total_converged`". The analytic calls are Levin calls
   too (`_three_bessel_Levin`, `ComputeTargets/QuadSourceIntegral.py` lines 1345–1427 at the dispatch SHA), and do not
   enter it: `total_converged` is `WKB_Levin_converged` (line 924), set True at line 806 and ANDed only with
   `phase_group_Levin_integral`'s `payload["converged"]` (line 867); the analytic flag goes to
   `metadata["analytic"]["converged"]` (line 948). The line reads "the AND of the Levin calls' own "converged" flags,
   the phase-group calls' (not the analytic calls'); see QuadSourceIntegral.total_converged". What it concludes, the AND
   of the phase-group calls' flags, is §6 point 3's. `IMPLEMENTATION CHOICE`.
3. **§1.2 point 5's classes, as the driver's docstring has them (§6a point 7).** §1.2 point 5 reads "The
   node-limited, floor-limited, stopped-leaf and capped classes are the ways that happens (the driver's docstring)".
   `adaptive_levin_sincos`'s `"converged"` entry (`AdaptiveLevin/levin_quadrature.py` lines 6870–6874 at the dispatch
   SHA) lists: every subinterval still holding error back at `depth_max` or floor-limited, an untrusted one at
   `depth_max`, or node-limited. It has no stopped-leaf class: the chase stop returns its stopped leaves floor-limited
   (`phase_limited`; the `"num_chase_stops"` entry, lines 6904–6916). And it omits the guard term, which the
   expression has (`num_guard_at_depth_max_returned == 0`, lines 6133–6135). The docstring writes the ways as the code
   has them: at `depth_max` or floor-limited ("the chase stop's stopped leaves are returned floor-limited"), or
   node-limited; or, by separate terms of `"converged"` and not budget misses (§6 point 4), an untrusted leaf at
   `depth_max` or a guarded leaf re-solved there, returned, citing the entries `"converged"`, `"node_limited"`,
   `"num_untrusted_regions"` and `"num_chase_stops"`. What the statement concludes, that False means some Levin call did
   not meet its request, is unchanged. `IMPLEMENTATION CHOICE`.
4. **The constant's comment is 21 lines, not about 14.** §1.1 asks for about the length of
   `DEFAULT_LEVIN_CHEBSHEV_ORDER`'s comment (14 lines). §1.1's five points with §6 point 1's three sites and §6a 6(b)'s
   seeding clause do not fit in 14 without dropping one. The census's counts by class stay in the records, as asked.
   `IMPLEMENTATION CHOICE`.
5. **The row bound is written with every term the code forms.** §1.2 point 2 asks for "the absolute bound this implies
   for the row exactly as the code forms it". The docstring adds two details §1.2 does not give, both from the code:
   the log-width share's denominator, `total_log_width`, is summed over every sub-interval, `numeric_quad`'s included
   (lines 795 and 821 at the dispatch SHA), so the Levin calls' shares sum to at most the row's `atol`; and the bound
   is written per call, `sum_i max((1 + z_response) * atol_i, rtol * |V_i|)`, its absolute part
   $(1+z_{\rm response})\sum_i{\rm atol}_i$ as the board's §2.4 has it. This adds to §1.2; it contradicts nothing in
   it. `IMPLEMENTATION CHOICE`.

No `UNINTENDED DRIFT`.

## Verification performed

**Each §1 statement against the code at `c1e45039`** (line numbers at that SHA):
- `_refinable` (5271–5272): `leaf.depth < depth_max and not leaf.region._phase_limited`; `_push_candidate`
  (5274–5288) keeps `untrusted_refinable` for refinable leaves only, so an untrusted leaf at the cap is never in it.
- Step 1 (comment 5820–5837, code 5838–5862): the running test `running_eprime <= running_request` (5841), its
  confirmation on `_sum_leaves_ascending` (5842–5846), else `num_resum_rejections` (5861–5862); on both passing, every
  leaf `not checked and not phase_limited` is checked and the loop continues (5847–5856); the budget `break` only with
  none unchecked and `untrusted_refinable` empty (5857–5860). The only other exit is step 3, `_pop_candidate()` None
  (5866–5868). No other `break` or `return` inside the loop (5775–6040).
- `converged = budget_met and num_untrusted == 0 and num_guard_at_depth_max_returned == 0` (6133–6135);
  `budget_met = abserr_total <= max(atol, rtol*|val|)` (6131–6132); `num_unchecked` is counted (6109) and not in it.
- Seeding: one depth-0 leaf without windows, one per range between windows and per window piece with them (5736–5771);
  bisection at the midpoint (`break_point`, 2238–2239).
- `ComputeTargets/QuadSourceIntegral.py`: `total_log_width` over every sub-interval (795); `atol_sub` (821) passed to
  both `numeric_quad_integral` and `phase_group_Levin_integral`; `WKB_Levin_converged` True (806), ANDed with the
  Levin payload only (867), returned as `"total_converged"` (924); `atol_group = atol / len(groups)` (1057), passed
  with `rtol` unchanged to each `adaptive_levin_sincos` (1062–1073); the sum scaled by `1 + z_resp` after the calls
  (1075–1078); `"converged": all(...)` (1083); `numeric_quad_integral` returns `simple_quadrature`'s `data`,
  `"value"`, `"abserr"` (scaled, 1776–1780), no flag (`Quadrature/simple_quadrature.py`, `_quadrature_quad_impl`
  returns `data`, `value`, `abserr`), and the row reads only those (838–849); `analytic_integral` calls
  `_three_bessel_integrals` for `0pt5` (1598) and `2pt5` (1610), each taking `_three_bessel_Levin` (eight calls,
  1345–1427) when its Levin range is non-empty (1144, 1196–1219), its flag into `metadata["analytic"]["converged"]`
  (948); the property `total_converged` (1987) returns `_total_converged`, set from `payload["total_converged"]`
  (1895, 2321).

**Each number against Part D's records and the board's §2.4:**
- 289,482 calls, 18,560 units: `docs/levin-phase-floor/08/factfinding/out/cmd/02_index.out` ("units 18560; calls
  289482"). 144,741 = 107,416 + 37,325 at each rtol: `out/tables/D-atol.md` rows 17–20. 9,280 rows: `D-conv.md`.
  Code `51ed6f69`: the board's 08 row; Part D's log header.
- `h-1e-8-0-12783|group|4`, 14 unchecked leaves at depth 20, 2.5723 at caps 20/22/24/28, depth 22 and no leaf at the
  cap from cap 24, $|\Delta v|/(e_{20}+e_C) = 1.662\times10^{-7}$: `D-cap.md`; every leaf floor-limited at 24 and 28 and
  no call at 1e-7 with a leaf at the cap: Part D's `log.md` (Predictions and verdicts, D-cap); §2.4.
- 6,183 and 7,704 rows with `total_abserr > rtol·|total|` of 9,280; `total_converged` False on 1 and 17 rows:
  `D-conv.md` ("Every row"); §2.4.

**§3's check** (`docs/levin-phase-floor/08a/scripts/ast_check.py`, SHA-256 `db20ca14…`), base `c1e45039`:

| run | `levin_quadrature.py` (blob) | verdict | `QuadSourceIntegral.py` (blob) | verdict | exit |
|---|---|---|---|---|---|
| the tree committed (`ast_check.out`) | `d51660e4…` | EQUAL | `205f5fcd…` | EQUAL | 0 |
| breakage: `DEFAULT_LEVIN_MAX_DEPTH = 21` (`breakage_run1_depth21.out`) | `f700df20…` | **UNEQUAL** | `205f5fcd…` | EQUAL | 1 |
| reverted (`breakage_run2_reverted.out`) | `d51660e4…` | EQUAL | `205f5fcd…` | EQUAL | 0 |

Docstrings changed, by qualified name: `QuadSourceIntegral.total_abserr`, `QuadSourceIntegral.total_converged`,
`phase_group_Levin_integral`; none in `levin_quadrature.py` (its change is a comment). The reverted run's output is
byte-identical to `ast_check.out`. `black --check` on the three `.py` files: unchanged.

**The seven roots**, before (at `c1e45039`, the tree clean) and after (the tree committed):

| root | before | after |
|---|---|---|
| AdaptiveLevin | 163, OK | 163, OK |
| ComputeTargets | 784, 1 failure: `test_tk_wkb_phase … test_wall_time_per_object` (0.0605 s > 0.06 s); re-run alone, OK | 784, OK |
| CosmologyModels | 39, OK | 39, OK |
| LiouvilleGreen | 156, OK (skipped=1) | 156, OK (skipped=1) |
| ObjectFactories | 280, OK | 280, OK |
| RunDrivers | 127, OK | 127, OK |
| tools | 64, OK | 64, OK |

Every count equals the orchestrator's baselines at `ba43c47f`. The one failure before is the known wall-clock flake: it
was re-run alone once, and passed (1 test, OK), before it was called a flake.

**`git diff --stat`** names only `AdaptiveLevin/levin_quadrature.py` and `ComputeTargets/QuadSourceIntegral.py`, with
the records `docs/levin-phase-floor/08a/`, this log and the board's 08a row.

## Observations not acted on

1. **The driver's `"converged"` docstring entry overstates the untrusted-at-cap case** (§6 point 5).
   `adaptive_levin_sincos`'s entry (lines 6870–6874 at the dispatch SHA) says "The driver refines until both hold, so
   False means no subinterval could be refined further". An untrusted leaf at `depth_max` does not hold the stop open
   (`_refinable`, `_push_candidate`), so a call can stop on its budget, met, and be False by `num_untrusted == 0`
   alone. The entry also omits the guard term (`num_guard_at_depth_max_returned == 0`). Not edited: outside §1's sites.
2. **The comment on the returned `"converged"` key** (`_adaptive_levin`, lines 6285–6289 at the dispatch SHA) says
   "False means every leaf still holding error back is at depth_max or floor-limited, or a leaf at depth_max failed the
   trust check one level down". It omits the node-limited stop and the guard term, both of which make it False.
3. **The not-converged warning** (from line 6162 at the dispatch SHA) logs "the aggregate error estimate exceeds what was requested" for
   every unconverged call, including one whose budget is met and which is False only by `num_untrusted` or the guard
   term. Its "no leaf … could be refined further" branch ends "consider … a larger depth_max" (line 6186), which G3's basis
   (raising the cap changes no census call's convergence) does not support at 08's code.
4. **The rounding edge** (§6 point 1). The running test is taken on exact sums and confirmed on the ascending re-sum
   before a budget stop; `budget_met` is computed on the returned sums, and the debug line marks `DISAGREE` when the
   running stop and `budget_met` differ. A call that ends at step 3 with an unchecked leaf could then, in principle,
   report `budget_met` True. Unmeasured; no issue opened, as §6 point 1 directs.
5. **The `atol_sub` comment** (line 821 at the dispatch SHA) says "the caller's atol bounds the whole integral". The
   share is formed in unscaled units, so in the row's units (after the $1+z_{\rm response}$ scaling) the absolute part
   is $(1+z_{\rm response})\sum_i{\rm atol}_i$, and the calls' `rtol` terms are not bounded by `atol` at all. The
   comment describes how the share is formed, by log-width, and does not contradict §1.2; it is left as it is.
6. **`phase_group_Levin_integral`'s docstring** says each group receives `atol / n_groups` "so that the linear sum of
   the groups' error bounds is bounded by atol". That holds for the `atol` terms in unscaled units; the returned
   `"abserr"` is scaled by $1+z_{\rm response}$, and a group whose `rtol` term is larger is not bounded by its share.
   Left as it is: the `:return:` gained only the sentence §1.2 allows.
7. **A stale reference in a test docstring.** `ComputeTargets/tests/test_phase_groups.py` line 810 cites "the integrand
   WKB_Levin_integral hands to the driver today (QuadSourceIntegral.py:1099-1105)"; no `WKB_Levin_integral` exists
   in the module at the dispatch SHA, and those lines hold `phase_group_Levin_integral`'s per-group metadata. Outside
   this prompt's paths.

## State handed on

- 08a's two G3 answers (Q4 (iii) (a), Q4 (v) (a)) are in the code text. No computed value, default, rule or flag
  changed. The three open issues it names stay open: `[08D-atol-share-is-formed-in-unscaled-units]` is next, then a
  row-level `total_converged` (G3 Q4 (v) (b)).
- No issue moved; `docs/OPEN_ISSUES.md` unchanged.
