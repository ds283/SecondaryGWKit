# Prompt 08 — the trust check's blind spot, then fact-finding for layer 3 and `rtol`

**Campaign:** [`README.md`](README.md) · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-11-30, on the user's decisions:
- **At G2, 2026-10-27** (the board's Decisions, **G2** and **G2 Q4 (iii)–(v), Q5**): after 07's guard, *"the next
  fact-finding exercise to answer Q4(iii)-(v) and Q5"*, answered at a new gate, G3.
- **At 06m's results, 2026-11-06:** `[06m-calls-flagged-unconverged-within-their-request]` is 08's, with what
  `total_converged` means (*"if that is prompt 08, we can look at it there"*).
- **At 07's V5, 2026-11-10** (Decisions, **G2 L2, reopened**): whether any call should reach the depth cap, with
  the cap experiment: *"Include the cap experiment in prompt 08."*
- **At 07d's Part A′ stop, 2026-11-24:** *"Go with V93T10, and put the blind spot in 08"*;
  `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]` and `[07d-trusted-q-beats-cc93-on-knotted-group-leaves]`
  are 08's.
- **At 07d's records commit, 2026-11-30** (Decisions, **07d Part C**): 07d's census showed the blind spot at census
  scale, five converged calls dishonest at 1.68–4.18 under 07d's code and two under 07c's, each carried by one
  trusted coarse Levin leaf over 79–178 amplitude-table knots. Asked whether the blind spot should come first or
  run beside the fact-finding, the user: *"Then please write 08. Make the blind spot the first part."*

**Where it runs:** in four parts.
- **Part A, §2, the blind spot measured:** on the Mac Studio, Ray-free, with no lock, in a worktree at the
  dispatch SHA, whose code is 07d's (`2e6fee05`). It counts the trusted Levin leaves of 07d's census by the
  table knots they span, measures on a leaf sample why their solve, halves and quarters share an error, scores
  candidate trust tests and declarations, and runs the best as variants on every referenced call. **It ends at a
  planned stop**, where the user chooses the fix with the tables in front of them. The orchestrator writes the
  choice into §1, §3 and §9 as an amendment, committed and pushed before Part B.
- **Part B, §1, §3 and §4, the code:** on the laptop, by a fresh-context subagent, in the main checkout at `HEAD`.
  One commit.
- **Part C, §5 and §6:** on the Mac Studio, after the code commit is pushed. **§5 is rehearsal R34,** under the
  lock, against 07d's R33. **§6 is the census,** Ray-free, on 06's certified scratch copy of A3 v2, with 07d's
  census as the "before". **This census is Part D's "before", and G3's.**
- **Part D, §10, the fact-finding:** on the Mac Studio, Ray-free, on Part C's census and the code it ran: the depth
  cap and whether any call should reach it, the length-share `local_atol` branch, what `total_converged` means,
  and `rtol`. **It ends at gate G3**, where the user answers Q4 (iii)–(v), Q5 and L2 on its tables. It changes no
  code.

The records of Parts A, C and D are committed on the laptop afterwards: Part A's with §9's amendment, Part C's in
08's records commit, and Part D's with the board's G3 write-up.

**Closes, in its records commit, on the user's word:**
- **`[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`**, if:
  - the chosen fix makes every one of §2.1's carrier calls (R2-28 at both rtols, `R:a:W2-0-12977-5`, the five
    calls of 07d's refs7 and the 13905 control) honest or unconverged against its reference;
  - §6's predictions hold;
  - and §2.2's census count of trusted leaves of the kind that carries the error, under the fix, is zero or
    each remaining one is shown bounded.

  Otherwise it is narrowed by the measurement.
- **`[07d-trusted-q-beats-cc93-on-knotted-group-leaves]`**, if the value a region returns is chosen on §2.4's
  measurement, whether or not it changes.

**Closes or narrows at G3, on the user's answers:** `[06m-calls-flagged-unconverged-within-their-request]`,
`[07c-stopped-leaf-declaration-overstates]` and `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`,
each by what the user decides `total_converged` means; and G2's L2, as reopened.

**Recommended model:** **Opus**, for every agent.

**Read first:**
1. **The board's §3 entries,** with every narrowing:
   - this prompt's: `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]` (with 07d's census cases),
     `[07d-trusted-q-beats-cc93-on-knotted-group-leaves]`, `[06m-calls-flagged-unconverged-within-their-request]`
     and `[07c-stopped-leaf-declaration-overstates]`;
   - beside them: `[07d-levin-own-declaration-understates-below-20pi]`,
     `[07d-levin-declaration-at-making-understates-on-knotted-leaves]`, `[07d-cc-fallback-does-not-split-at-table-knots]`,
     `[07d-high-v-levin-leaves-understate-far-below-budget]`, `[07d-v4-cannot-reference-high-v-levin-leaves]`,
     `[07d-leaf-reference-understates-its-own-error]`, `[07d-f0-steps-where-the-nearest-table-node-switches]`,
     `[06m-levin-floor-misses-node-rounding-far-from-the-origin]`,
     `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]` and
     `[06g-node-limited-stop-can-end-a-call-refinement-would-converge]`;
   - §2.3, Gate G2 (Q4 (iii)–(v), Q5, L2, and §2.3.1, 06a's census), and §2's row for G3;
   - the Decisions rows **G2**, **G2 L2, decided**, **G2 L2, reopened**, **06m results**, **07d Part A′ stop** and
     **07d Part C**.
2. **07d's prompt,** [`07d-six-pi-gate-and-cc-estimate.md`](07d-six-pi-gate-and-cc-estimate.md): §9.2–§9.4 (Part A′,
   its leaf references v4 and the 48-point rule, its (K) and (KT) knot bisections and why they were not chosen);
   and 07b's §0 and §1.1 (the rate rules, the first answer to an error the trust check cannot see).
3. **`AdaptiveLevin/levin_quadrature.py`:**
   - **the trust check:** `_check_leaf`, `_solve_halves`, `_trust_noise_yardstick`, `_leaf_rate_rule` and the
     constants `_LEVIN_TRUST_MAX_RATIO`, `_LEVIN_EDGE_RATE_RATIO_MAX` and `_LEVIN_LEAF_RATE_RANGE_MAX`, with their
     comments (the comment above `_LEVIN_TRUST_MAX_RATIO` names what the test cannot see);
   - **the value returned:** `_set_value`, and why a trusted leaf returns $Q$ (06g);
   - **the depth cap and convergence:** `DEFAULT_LEVIN_MAX_DEPTH`, the per-region acceptance test and its
     length-share `local_atol`, `_split_could_meet_budget`, the node-limited stop, the chase stop and how
     `converged` is formed;
   - **the Levin solve:** `_adaptive_levin_subregion_impl` and its Chebyshev order (`chebyshev_order`, $N$).
4. **07d's Part C records,** `docs/levin-phase-floor/07d/`: `refs7/` and `diag5/` (log, `out/classification.md`,
   `out/leaves_diag5.json`, `out/replays/`, `orchestrator_check/`), `census/` (log, `out/scores/summary.json`,
   `scripts/`), `review/` (`review.md`, `final/newly_unconverged.md`), and `KEPT_ON_MAC_STUDIO.md`.
5. **07d's Part A′ records,** `docs/levin-phase-floor/07d/measurement-a2/`: `log.md`, `issues.md`, the leaf reference
   scripts (`leafref_07d.py`'s v4 and the 48-point rule), `out/tables/t4b_routes_by_kind_knots.md`, and the
   addendum's `out/dissect_b.md` and `out/edge_vp_add.json`.
6. **For Part D:** 06a's census (`VERIFICATION.md` §6a, G2 §2.3.1), 06m's (§6m.3), 07's (§7.4), and
   `QuadSourceIntegral.py`'s `compute_QuadSource_integral` and `phase_group_Levin_integral` (the per-call `atol`
   share and `rtol`, and how `total_converged` is formed).

**Gate (Part A):**
- 07d's records (`657ae5eb`) and this prompt's commit are on `origin/handover-remedial`.
- **The laptop:** the main checkout is clean. `runregistrykit list` shows nothing `running` or stale on either
  machine.
- **The code is 07d's:** `git diff --stat 2e6fee05 <dispatch SHA> -- AdaptiveLevin ComputeTargets LiouvilleGreen
  tools` is empty.
- **On the Mac Studio:**
  - 07d's census checkpoint is `529ed915…`, and its run directory
    `levin-phase-floor-07d-census-20261125T131837` matches the SHA-256 in 07d's `census/KEPT_ON_MAC_STUDIO.txt`;
  - refs7's captures and inputs match `refs7/KEPT_ON_MAC_STUDIO.txt`; V93T10's replay records match Part A′'s
    listing;
  - A3 v2's scratch copy matches its certification;
  - **the user has said the Mac Studio is free** of other projects' long runs.

---

## 0. What this prompt is

### 0.1 The blind spot

`_check_leaf` trusts a leaf from three of its own solves: the leaf's value $V_P$, its halves' sum, and its
quarters' sum $Q$. With $\delta_1 = |V_P - (V_L+V_R)|$, $\delta_2 = |(V_L+V_R) - Q|$ and $r = \delta_2/\delta_1$, it
trusts a leaf with $r < 1/4$ (or $r < 1$ at the noise level), declares $\max(\text{abserr}, \delta_1)/(1-r)$, and
returns $Q$. The comment above `_LEVIN_TRUST_MAX_RATIO` says what this cannot see: **an error that the leaf, its
halves and its quarters share.** 07b found such errors beside stationary-point windows and on leaves whose rate
ranges widely, and answered them with the rate rules. What is left:
- **R2-28** (07c): one depth-4 trusted leaf at 1.25 of its $e'$, the call 1.10–1.14 of its abserr under every code
  since 07b. Levin solves at $N \pm 8$ on its pieces scatter at about the error's size.
- **`R:a:W2-0-12977-5`** (07d's Part A′ addendum): $V_P$, the halves and three quarters share $-3.6$ to
  $-4.0\times10^{-31}$; at $12\pi$ the fourth quarter goes to ${\rm CC}_{93}$, the check trusts the region at 0.12
  of its true error, and the call is dishonest at 2.79. On 49 checks near the edge, $V_P$ is about 35× more accurate
  than the $Q$ returned.
- **07d's census** (refs7 and diag5): five calls converged at both codes and dishonest under 07d's, 1.68–4.18, and
  two the other way, 3.79 under 07c's. On each, **one trusted Levin leaf carries the call's error**: depth 1–4,
  $V/\pi$ 58–450, 79–178 table knots inside, $r$ 0.03–0.20, its true error 2.6–15× its declaration. Every Levin
  sub-solve is bit-identical at the two codes. The codes differ only in which calls expose the leaf: an earlier stop
  elsewhere in the call, or an accurate ${\rm CC}_{93}$ quarter at $9.20\pi$ or $9.95\pi$ that removes the dissent
  which made 07c's check refuse.
- **The knots, a correlation only:** across both codes, the 7 Levin leaves that understate on these calls all span
  60 or more knots, and none of 249 spanning fewer than 20 does. No solve split at the knots was run.

**What is not known:** how many census calls carry such a leaf; whether the shared error is the Chebyshev
collocation failing to resolve the amplitudes' piecewise structure (which a solve at another order, or one split at
the knots, would see) or something else; and what a trust test that sees it costs. 07d's (K) and (KT), a fallback
bisection at the knot nearest the midpoint, made R2-28 honest and three other regression calls dishonest (1.19–1.56),
cause unmeasured: a knot-aware rule must be scored on every referenced call, not only on the carriers.

### 0.2 Why the blind spot comes first

Part D's questions are answered by reading declared errors: whether a call at the cap would converge with more
depth, whether a call within its request should be called converged, whether `1e-7` gives up accuracy that
`1e-8` keeps. A trusted leaf that hides its error biases every one of those answers, and 07d's census shows it at
census scale. So the fix is measured, chosen and run through a census first, and Part D reads that census.

### 0.3 The fact-finding (G3)

From G2 (§2.3), with 07's guard and every prompt since in place:
- **Q4 (iii), the depth cap,** with L2 as reopened: is `DEFAULT_LEVIN_MAX_DEPTH = 20` a cost guard only; should
  reaching it mark a call unconverged; should any call reach it at all. The experiment: the calls with a leaf at the
  cap, re-run at caps 22, 24 and 28.
- **Q4 (iv), the length-share `local_atol` branch** of the per-region acceptance test: whether it ever decides.
- **Q4 (v), what `total_converged` means:** calls within their request flagged by an untrusted leaf at the cap
  (06m's 114 and 07's 64); stopped leaves whose declaration overstates (07c); node-limited stops just over the
  request; rows whose calls cancel, so that a row meets `rtol` per call and not against its own total; infinite
  declared errors.
- **Q5, `rtol`:** what `1e-7` gives up against `1e-8`, in accuracy against references and in the declared errors.

Cost is not an argument either way (README §5 rule 4). Part D measures; the user decides at G3.

### 0.4 What it does not do

- **No integrand provider changes.** If the chosen fix needs the amplitude tables' knots, it takes them through a
  generic argument of the integrator, supplied by the caller (§1's constraint), not by the integrator reading the
  project's tables.
- **No change to the Clenshaw–Curtis route** chosen in 07d (V93T10), except where §2's measurement shows a candidate
  needs one; that is reported at the stop, not done.
- **Part D changes no code** and moves no constant. The cap experiment runs the cap as a variant in the harness.
- `[07d-v4-cannot-reference-high-v-levin-leaves]` is not fixed here. Leaves of $V/\pi \gtrsim 10^3$ are referenced
  at call level only (§2.3).

---

## 1. The code (Part B)

*Written at §2's stop, as §9's amendment, from the user's choice.* What is fixed now:
- **The integrator stays generic** (this repository's practice: generic infrastructure never names a project's
  tables): `levin_quadrature.py` names no project table. Anything the fix needs from the integrand (knots, a smoothness scale) arrives through an
  argument of `adaptive_levin_sincos` and the driver, documented, defaulting to the current behaviour, and
  `QuadSourceIntegral` supplies it.
- **Every refusal or declaration change the fix makes is counted** in the result, as 07b's and 07d's counts are, and
  the census records the counts on every call.
- **Bit identity elsewhere:** a call in which the fix does not act equals 07d's code bit for bit.
- **The constants' comments state their basis,** from §2's tables, conservatively (the campaign's practice: a
  cut-off starts generous, with a stated basis).

**As amended at Part A″'s stop (§9.3), the fix is variant VKDH5.** The user, on Part A: *"OK, let's go for VKDV"*; on
the knots, *"yes, it should supply knots to the integrator"* and, for the analytic components, *"I think we want
(b)"*; on $K$'s own error, *"Agreed, keep VKDV as replayed"*; and on Part A″'s tables, *"Go with VKDH5"*. VKDH5 is
VKDV with one change: a trusted Levin leaf returns $K$ only if it spans at least five knots, and $Q$ otherwise, with
the same declaration either way. The reference implementation is Part A″'s variant,
`docs/levin-phase-floor/08/measurement-add/scripts/variants_add/levin_quadrature_VKDH5.py` (SHA-256 `77b9b113…`). Its
diff against Part A's VKDV module is `measurement-add/out/variants/VKDH5.diff` (`d3c26e6a…`, two lines changed and
one added, each marked "prompt 08 addendum"), and VKDV's against 07d's module is `measurement/out/variants/VKDV.diff`
(`c726782b…`, every line marked `variant 08`). The names below replace the variant's (`knots_08`, `ks_08`, `dS_08`,
`alt_08`, the `num_08_*` counts and the `_V08_*` constants). The variant's other signals and actions (`_V08_SIGNAL`
`N2` and `CK`, `_V08_ACTION` `R` and `D`) are inert in VKDH5 and are not carried.

### 1.1 The change in `_check_leaf`

On a leaf the trust check trusts, after the rate rules, if it is a Levin leaf (`not leaf.is_direct`) and the call
was given knots:
1. **The knots inside it.** With $[\ell, h]$ the leaf's span ordered, the knots $k$ with $\ell < k < h$ (strictly);
   $m$ of them. If $m \ge$ `_LEVIN_KNOT_MIN_KNOTS` (1), the leaf is **re-solved on its knot intervals**
   $[\ell, k_1], [k_1, k_2], \dots, [k_m, h]$.
2. **Each interval** is solved by `_adaptive_levin_subregion` with the call's own arguments, exactly as the
   variant passes them: the call's `chebyshev_order` and `rtol`, `force_direct=False` (so an interval below
   `CC_GATE_PHASE_VARIATION` goes to Clenshaw–Curtis, as any region would), `guard_rates`,
   `guard_sign_change_phases`, the vectorize cache and the diagnostics path. The intervals' values are summed by
   `math.fsum`: that sum is $K$.
3. **It declares** $D + |K - Q|$, where $D = \max(\text{abserr}, \delta_1)/(1 - r)$ is the trust declaration it
   declares today. Nothing else in the leaf's declaration, floors or flags changes.
4. **The value it returns:** $K$ (`_set_value(leaf, K, "knots")`, a new value kind) if $m \ge$
   `_LEVIN_KNOT_VALUE_MIN_KNOTS` (5); otherwise $Q$, as today (`"quarters"`). The declaration of item 3 is the same
   whichever value is returned.
5. **It stays trusted.** The fix refuses nothing; $r$, $\delta_1$, $\delta_2$ and the chase stop's record of the
   check are unchanged.

The intervals' solves are made by calling `_adaptive_levin_subregion` directly, as the variant does (Part A's
deviation 17), so they are **outside every existing count** (`num_cc_solves` among them) and are counted only by
§1.4's counts. A call in which no leaf is re-solved is the same computation as 07d's code.

**Not added (the user's ruling, §9.2.1):** $K$'s own error on its intervals.

### 1.2 The argument, and what `QuadSourceIntegral` supplies

- **`adaptive_levin_sincos(..., knots=None)`** and **`_adaptive_levin(..., knots=None)`**: an optional sequence of
  $x$ (the integration variable) at which some ingredient of the integrand changes representation (a spline or
  table knot, a node, a declared break). The driver sorts it once. Knots outside a leaf are ignored. `None` (the
  default) is 07d's behaviour exactly. An empty sequence is the same computation, recorded as supplied.
  `adaptive_levin_sincos` only passes it through; its body is otherwise unchanged. The docstrings say what a knot is,
  what the driver does with one, and that the integrator names no table: the caller says where its integrand's
  pieces join.
- **`ComputeTargets/QuadSourceIntegral.py` supplies the knots** on every `adaptive_levin_sincos` call it makes, from
  the objects it builds the integrand from. **The list equals the one Part A″ gave the variant,** value for value
  (each call's SHA-256 is in `measurement-add/state/knots_lists_add.json`), so that X8 can hold:
  - **group calls** (`phase_group_Levin_integral`): the interior edges of `tools.filon_reference.production_edges`
    (each active constituent's phase-spline knots; the Green's function amplitude spline's knots; every cumulative
    table's nodes, its nearest-node switch midpoints and its declared breaks; merged where closer than $10^{-9}$;
    strictly inside the call's span);
  - **analytic calls** (`_three_bessel_Levin`): what Part A″'s extended reader (`measurement-add/scripts/knots_add.py`,
    `call_knots`) reads, **on every component**: each component's $\log(x_*/c)$ and its near-region interpolants'
    breakpoints less $\log c$, for the components whose near region the span reaches, strictly inside the span. On
    the three-Bessel J calls the amplitudes are `f[0]`'s (the $\sin\theta$ component); on the Y calls `f[0]` is the constant
    `lambda x: 0.0` and they are `f[1]`'s (the $\cos\theta$ component). The call's list is the union over components (no call of Part A″'s has two
    components with knots, its deviation 5). An analytic call whose span reaches no near region gets an empty list.

  `production_edges` and the extended reader read these by walking a captured integrand's closures. **Part B finds
  the route by which `QuadSourceIntegral` has these objects in hand**, without walking closures and without the
  integrator naming any of them, and says it in the log. A list that cannot be made equal to the readers' on every
  call kind is a stop (§8).

### 1.3 Where it does not act

On Part A″'s 4,294 replayed calls every call is given a list. The fix does not act:
- **on calls with no knot inside a trusted Levin leaf:** 2,970 of the 4,294 (1,973 analytic calls with no knot
  inside the span, 997 calls with knots and no trusted Levin leaf spanning one). Each equals 07d's code in value,
  abserr, `converged`, `num_regions`, maximum depth and every returned leaf (two (Rb) calls, `h-1e-8-0-33786` #5 and
  `h-1e-8-1-10772` #4, have no leaves in 07d's census record to compare, and equal it at call level);
- **on Clenshaw–Curtis leaves,** untrusted leaves, and leaves spanning no knot;
- **on callers that pass no knots** (`knots=None`): LiouvilleGreen's and every test's that does not pass them.

**Where it acts but returns $Q$:** a trusted Levin leaf over 1–4 knots is re-declared and returns $Q$. On the 4,294,
1,324 calls have a leaf re-solved; on 440 of them no leaf returns $K$, and 354 of all 1,324 equal 07d's code at call
level, their leaves not.

### 1.4 Counts in the result

Added to `_adaptive_levin`'s result, as 07d's counts were, with their docstring:
- **`num_knot_checks`:** trusted Levin leaves re-solved on their knot intervals. Each is re-declared, so it equals the
  variant's `num_08_checks` and `num_08_redeclared` (equal on every one of Part A″'s replays; `num_08_refusals` is 0
  on each);
- **`num_knot_values`:** of those, the leaves that return $K$ (`num_08_value_changed`);
- **`num_knot_solves`:** the interval solves (`num_08_extra_solves`);
- **`knots_supplied`:** whether the call was given knots (`not num_08_no_knots`).

A call is **untouched** iff `num_knot_checks` is 0. On the 4,294: 26,955 checks, 19,772 values, 672,377 solves.

### 1.5 The constants and their basis

- **`_LEVIN_KNOT_MIN_KNOTS = 1`:** a trusted Levin leaf spanning any knot is re-solved and re-declared. Basis (§2's
  tables 2 and 3): the shared error is the collocation's failure to resolve the amplitudes' piecewise structure; the
  leaf re-solved between its knots leaves a median $8.3\times10^{-5}$ of it on the 86 understating leaves; they occur
  from the 1–4 knot band up (2 at 1–4, 2 at 5–19); SK1 detects 85 of 86, and no higher threshold detects more. The
  added term has no multiplier. Its margin, measured: on every B-M leaf with a settled reference and a knot re-solve
  (1,440 sample, 350 carrier), the value VKDH5 returns against $e' + |K-Q|$ is bounded on 1,198 and understates on
  none; the largest decided ratio is 0.743 on the sample (`1-4|g|10-20#024`, 2 knots, where $Q$ is returned) and
  0.442 on the carriers (`measurement-add/out/tables/a2_leaves.md`).
- **`_LEVIN_KNOT_VALUE_MIN_KNOTS = 5`:** $K$ is returned only on a leaf spanning at least five knots. Basis, leaf level
  (Part A's B-M leaves with a settled reference, sample and carriers; where one of $K$ and $Q$ is decidedly closer to
  the reference): at 1 knot $K$ is closer on 9 and $Q$ on 9; at 2–4, 15 and 33; at 5–19, 55 and 36; at 20–59, 101
  and 23; at 60+, 205 and 0. Call level, on the 493 scored referenced calls, distances from the reference: VKDH5 is
  closer than VKD (which returns $Q$ everywhere) on 247 and farther on 90; closer than VKDV ($T = 1$) on 148 and
  farther on 109; closer than VKDH20 on 162 and farther on 99; and more than 10× farther than the better of VKD and
  VKDV on 13 calls, the fewest of the five codes (VKD 153, VKDV 27, VKDH20 49, VKDH60 113)
  (`measurement-add/orchestrator_check/stop/`). The threshold is not resolved finer than the bands measured:
  5 is the lowest band edge above which $K$ is closer more often than $Q$.

The comments state both, that the margin is thinnest on 1–4-knot leaves at $V/\pi$ 10–20, and that $K$ is
unmeasured at leaf level on the three-Bessel Y calls' `f[1]` component
(`[08-addendum-k-unmeasured-on-sine-component-leaves]`).

### 1.6 Docstrings and comments

The comment above `_LEVIN_TRUST_MAX_RATIO` (what the trust test cannot see) gains what is now done about it where the
caller gives knots, and where it is not (no knots). `_check_leaf`'s docstring, `_set_value`'s value kinds and the
result-dict docstring are updated. The agent lists each with its line.

## 2. The measurement — Part A, on the Mac Studio, a planned stop

Ray-free, no lock, in a worktree at the dispatch SHA. Records under `var/levin-phase-floor-08/measurement/`. Long
steps are registered runs (`runregistrykit`), launched detached, projected first. Every call or leaf it replays at
07d's code must reproduce 07d's census record (or Part A′'s replay record) bit for bit: one that does not is a stop.

### 2.1 The calls

- **The carriers:** R2-28 (`c-*-0-13757-5`, both rtols); `R:a:W2-0-12977-5`; refs7's seven (`h-1e-8-0-33853` #4,
  `h-1e-8-0-12591` #5, `h-1e-8-3-37337` #1, `h-1e-7-0-12977` #3, `h-1e-8-0-33699` #4 and the control
  `h-1e-8-3-13905` #2 and #3), with refs7's references and diag5's leaf references.
- **The referenced sets,** for honesty under every variant: 07b's U4 190, 07c Part A's R4, R5 and R2-28, 07d Part A's
  (Rt) and (Ra), 06b's 24 and the regression sets of Part A′'s table 7 (296 scored calls). Their references are
  committed.
- **New call references (Rb),** to measure the rate the census does not show: 30 census calls drawn with a seed
  written first, from calls holding a trusted Levin leaf over 20 or more knots (§2.2's count), stratified by the
  leaf's knot band and call kind; read by refs7's method (split FCC at r1 and r2, QAWO where its cost allows),
  projected first. A call whose reference spread is not below a tenth of its abserr is reported, not scored.

### 2.2 The count (B-C)

Over 07d's census, from its region pickles (`regions_*.pkl`) and the objects of the scratch copy:
- **every returned trusted Levin leaf** with its call, depth, span, $V/\pi$, $r$, $\delta_1$, its declaration and its
  share of the call's abserr;
- **the table knots inside it,** by `tools.filon_reference.production_edges` (Part A′'s reader), by kind; where the
  reader cannot read a component (`[07d-knot-readers-miss-the-three-bessel-sine-component]`), the leaf is counted
  as unread, not as knot-free;
- **the tables:** trusted Levin leaves and the calls holding them, by knot band (0, 1–4, 5–19, 20–59, 60+), call
  kind, $V/\pi$ band and rtol; the share of each call's abserr such leaves declare.

First establish what the region pickles hold. If they do not hold a quantity this needs, say which, and project
the cost of a census replay with a leaf instrument before running one.

### 2.3 The mechanism (B-M), on a leaf sample

**A leaf sample** of trusted Levin leaves from §2.2's population, drawn by stratum (knot band × call kind × $V/\pi$
band, $V/\pi$ below $10^3$ where v4 can reference), in a seeded order fixed before any leaf is solved, filled leaf
by leaf to **at least 40 scored leaves a stratum** or exhausted; every drawn leaf reported, scored or not. diag5's
carrying leaves and the carriers' leaves are added, unstratified. Referenced by Part A′'s v4, with the 48-point
composite Gauss–Legendre rule where v4 is undecided; a leaf whose reference does not settle is reported, not scored.

On each scored leaf:
1. **The levels' true errors:** $V_P$, $V_L+V_R$, $Q$, each against the reference; the shared part (the smallest of
   the three in magnitude, signed) against $\delta_1$ and $\delta_2$; whether the three share a sign.
2. **Order:** $V_P$, the halves and the quarters re-solved at Chebyshev order $N \pm 8$ and $2N$, each against the
   reference. Whether the shared error moves with the order, and by how much against itself.
3. **Knots:** the leaf solved as a sum of Levin solves on its knot intervals (and on groups of $m$ adjacent
   intervals, $m$ at the agent's choice, stated), against the reference; and with the leaf split at the knot
   nearest its midpoint, as 07d's (K) did.
4. **Another method:** ${\rm CC}_{93}$, ${\rm CC}_{185}$ and the leaf's own composite Clenshaw–Curtis on its knot
   intervals, where $V$ allows, against the reference.
5. **The value returned:** which of $V_P$, $Q$ and ${\rm CC}_{93}$ is closest, by knot band
   (`[07d-trusted-q-beats-cc93-on-knotted-group-leaves]`).

**The question it answers:** whether the shared error is the collocation's failure to resolve piecewise structure,
and which signal, computed from solves the driver could make, separates the leaves that understate from those that
do not.

### 2.4 The candidate signals (B-S)

Each scored on §2.3's leaves for what it would detect (understating leaves it refuses) and what it costs (honest
leaves it refuses, and the solves it adds):
- **(SK) knots:** refuse trust on a Levin leaf spanning more than $K$ knots; $K$ chosen on the tables.
- **(SN) order:** $\delta_N = |Q_N - Q_{N'}|$ for the $N'$ §2.3 item 2 supports; refuse when it exceeds the
  declaration, or add it to the declaration.
- **(SX) another method:** the difference between $Q$ and a Clenshaw–Curtis value of the leaf, where $V$ allows,
  used as (SN).
- **(SV) the value:** return $V_P$ or ${\rm CC}_{93}$ in place of $Q$ where §2.3 item 5 shows it closer, with the
  declaration unchanged.
- **Others at the agent's choice,** up to six signals in all, each with its basis.

A signal is **qualified** if it detects every understating leaf of the sample and of the carriers, within a stated
margin. If none qualifies, say so, with the best.

### 2.5 The variants

At most eight, each a copy of 07d's module changed only where marked, built from qualified signals (or the best,
flagged), each run on every call of §2.1 at both rtols, with replay records kept:
- the trust test or declaration of each qualified signal;
- each with the value choice of (SV), where §2.3 item 5 supports it;
- **for any variant that needs knots,** the harness supplies them from `production_edges` through the argument §1
  requires; on calls whose knots it cannot read, the variant behaves as 07d's code, counted.

**Scored, by 07's rule:** honest / dishonest / unconverged on every referenced call; the carriers; `converged`
changes against 07d; regions and wall against 07d; the solves each adds. A variant **qualifies** if no referenced
call that is honest or unconverged at 07d's code becomes dishonest under it, and every carrier is honest or
unconverged.

### 2.6 The tables, fixed before the run

In `out/tables/`, their columns written into `state/` before any variant runs:
1. B-C: trusted Levin leaves and calls by knot band, kind, $V/\pi$ band and rtol.
2. B-M: per stratum, the levels' errors, the shared part against $\delta_1$, the order and knot re-solves, the
   other method, the value closest.
3. B-S: each signal's detections and false refusals, per stratum and on the carriers, with its added solves.
4. The variants on every referenced call, on the carriers and on (Rb).
5. The cost of each variant against 07d's, per call kind.

### 2.7 Stop and report

Report to the orchestrator with the tables, every deviation classified, and an `issues.md`. Do not choose. The
user chooses at the stop, from the tables.

## 3. Tests (Part B)

*Written at §2's stop, as §9's amendment.* At least: a constructed integrand whose amplitude is piecewise
polynomial with many knots in a leaf, on which 07d's code trusts a leaf that understates and the fix does not;
the carriers' captured integrands (R2-28 and one of diag5's), each honest or unconverged; every call of a test where
the fix does not act bit-identical to 07d's code; and the breakages §9 names, each caught.

**As amended for VKDH5 (§9.3).** In `AdaptiveLevin/tests/`, in a new module the agent names, unless a test says
otherwise. Ray-free and store-free, as every test root is.
- **(a) A constructed piecewise integrand.** An amplitude that is piecewise polynomial with many knots (at least 20)
  inside one region, with a derivative jump at each, times $\cos$ and $\sin$ of a phase with $V$ of a few tens of
  $\pi$ over the region, with a closed-form or independently computed integral. At production's $N = 24$:
  - **without knots** (`knots=None`, 07d's code), a trusted Levin leaf over the knots declares less than its true
    error (the blind spot, reproduced; if the agent cannot construct one, it stops and asks);
  - **with the knots,** that leaf returns $K$ (value kind `"knots"`), declares $D + |K - Q|$ with $D$ and $Q$
    recomputed in the test from the leaf's own solves, and the declaration is at or above its true error; the call
    is honest or unconverged.
- **(b) The argument.** `knots=None` and `knots=[]` give the same value, abserr, `converged`, regions and leaves as
  07d's code on (a)'s integrand and on one existing test's, with `num_knot_checks` 0; knots outside every trusted
  Levin leaf (outside the span, or only inside Clenshaw–Curtis leaves) the same; unsorted knots the same as sorted.
- **(c) The two thresholds,** on trusted Levin leaves spanning exactly 1, 4 and 5 knots (the knots placed by the
  test): the leaf over one knot is re-solved as two intervals; the leaves over 1 and 4 knots are re-declared
  $D + |K - Q|$ and return $Q$ (value kind `"quarters"`, value equal to $Q$ recomputed in the test); the leaf over 5
  returns $K$ (`"knots"`) with the same form of declaration.
- **(d) The counts.** On (a) with knots, `num_knot_checks` equals the trusted Levin leaves spanning a knot,
  `num_knot_values` those of them spanning at least five, and `num_knot_solves` the intervals solved, each counted
  by the test through a wrapper of `_adaptive_levin_subregion`; `num_cc_solves` counts none of the interval solves
  (an interval below the gate goes to Clenshaw–Curtis without being counted there), as in the variant.
- **(e) `QuadSourceIntegral`'s knots,** in `ComputeTargets/tests/`, with the stand-in model pattern or
  `StoreFixtures/`: on a constructed group call, a constructed three-Bessel analytic call whose knots are on the
  J calls' `f[0]` and one whose knots are on the Y calls' `f[1]` (with `f[0]` constant), the list
  the caller passes equals §1.2's readers' (`production_edges`' interior edges; the extended reader's), value for
  value; and an analytic call whose span reaches no near region gets an empty list, not `None`.
- **(f) The captured integrands** (R2-28, diag5's `h-1e-8-0-33853` #4 and the Y call (`f[1]`)
  `d:h-1e-7-2-1577|a18`): captures are pickles on the Mac Studio and cannot be test fixtures, so these are **replays
  in Part B's records**, not unit tests: a script in `docs/levin-phase-floor/08/code/` runs them at the commit from
  hashed copies of their captures, each equal to VKDH5's replay record (§9.3.5's table) and honest against its
  reference.

**Breakages,** each recorded with the test that catches it, then reverted:
- **(i)** $K$ returned with the declaration left at $D$: (a)'s bound must fail;
- **(ii)** $Q$ returned on every leaf, with $D + |K-Q|$ declared (VKD): (a)'s and (c)'s value-kind and value
  assertions must fail;
- **(iii)** `adaptive_levin_sincos` not passing `knots` to the driver: (a) must fail;
- **(iv)** `_LEVIN_KNOT_MIN_KNOTS` set to 2: (c) must fail;
- **(v)** the interval solves counted in `num_cc_solves` or the driver's own solve counts: (d) must fail;
- **(vi)** `QuadSourceIntegral` passing no knots: (e) must fail;
- **(vii)** `_LEVIN_KNOT_VALUE_MIN_KNOTS` set to 1 (VKDV) and, separately, to 6: (c) must fail each time;
- **(viii)** `QuadSourceIntegral` reading only `f[0]` on analytic calls (Part A's reader): (e)'s `f[1]` case
  must fail.

**Existing tests are predicted unchanged:** no existing test passes `knots`, so every existing assertion holds at the
commit as at the parent. A changed existing assertion is reported as a deviation, with why.

**The LiouvilleGreen draws** (07d's `docs/levin-phase-floor/07d/code/lg_draws_07d.py`, copied, recording
`num_knot_checks`): no LiouvilleGreen call passes knots, so all 4,320 draw calls are predicted bit-identical at the
parent and the commit. One that is not is a stop.

## 4. Records of the code (Part B)

As 07d §4: the log `logs/08-trust-blind-spot-and-g3-fact-finding.md`, the code's records under
`docs/levin-phase-floor/08/code/`, the board's row, and no issue moved in the code commit.

## 5. Rehearsal R34 — on the Mac Studio, after the code commit is pushed

As 07d §5, with:
- records under `var/levin-phase-floor-08/rehearsal/`;
- slug `r34-08`, `--prompt 08`, `--job-name levin-phase-floor-08`, and the fingerprint `1b332ffa…`; R33's command
  line, as recorded in 07d's rehearsal (`out/r33_launch_check.txt`), with only the names changed.

**The parent rehearsal is R33** (`levin-phase-floor-07d-r33-07d-20261125T024452`, `var/datastores/levin-phase-floor-07d-r33*`,
kept), built at `80804e75`, whose code is `2e6fee05`'s. S0′ through the readers are 07d §5's items 1–6 with R33 for
R32 and R34 for R33. **S3** reports every row whose new declaration is smaller and fails, with its calls' refusals.

## 6. The census — on the Mac Studio, Ray-free, on A3 v2's scratch copy

07d's census harness (`docs/levin-phase-floor/07d/census/scripts/`) is copied, changed where marked "prompt 08", and
re-run at the code commit. The "before" is 07d's census (`levin-phase-floor-07d-census-20261125T131837`, checkpoint
`529ed915…`). The harness records the fix's counts on every call, and the per-leaf records §2.2 needed if the region
pickles did not hold them, so that Part D and later prompts can count without a replay.

**Gate X0, before the run:** as 07d's Z0, with 07d for 07c: the parent's code is 07d's; the harness reproduces 07d's
census at the parent on the 100 K0 units; the instrument changes nothing; the new code is deterministic; the
projection from K0. Beyond 48 hours is a stop.

**Predictions, fixed before the run,** copied unchanged into `state/predictions.md` with §9's additions:
- **X1 — nothing else moves.** Every call in which the fix does not act equals 07d's call bit for bit in value,
  abserr, `converged`, `num_regions` and maximum depth; every row all of whose calls are such equals 07d's totals.
- **X2–X3, X5–X7:** as 07d's Z2–Z3 and Z5–Z7.
- **X4 — honest where it is referenced:** every referenced call of §2.1, (Rb) and the carriers included, scored from
  the census by 07's rule, honest or unconverged.
- **X8 — the code is the chosen variant:** every census call Part A replayed equals the variant's replay record.
- **X9 — the blind spot under the fix:** §2.2's count re-taken on this census; every trusted Levin leaf of the kind
  the fix addresses is refused, re-declared or bounded as §9 states.

**Descriptive, not scored:** as 07d's, against 07d's census; and where the fix acts, by knot band.

## 7. Acceptance

- **Part A:** §2.6's tables complete and its stop reached, every replay reproducing 07d's census.
- **Part B:** §1 as amended; §3's tests passing and breakages caught; the seven roots rising only by the tests
  added; the LiouvilleGreen draws with no new failure.
- **Part C:** §5's S0′–S4 and §6's X0 hold; X1–X9 scored, and X10 (§9.4).
- **Part D:** §10.6's tables complete, and the board's G3 write-up made.

## 8. Stop conditions — stop and ask

- A replay at 07d's code that does not reproduce its census record or replay record.
- Part A's projection beyond 36 hours, before the rest runs.
- **In Part A,** no signal qualifies on the carriers: report before scoring the variants.
- **In Part B:** an acceptance test that cannot pass without a change outside §1 as amended; a LiouvilleGreen test
  failing at the commit that passes at the parent; an output differing from the chosen variant's replay record on a
  call the review replays; a knot list from `QuadSourceIntegral` that cannot be made equal to §1.2's readers'; a
  LiouvilleGreen draw call not bit-identical (§9.3).
- **In Part C:** S0′ failing; the projection beyond 48 hours; a call X1 says is untouched differing from 07d's, or X8
  failing, before anything else is scored; a lock held; X10 failing, before anything else is scored (§9.4).
- **In Part D:** the cap experiment's projection beyond 12 hours; a call that changes at cap 20 in the harness
  against Part C's census (the harness is wrong).

## 9. Amendments at §2's stop

*Written by the orchestrator at §2.7's stop, from the user's words, quoted.*

### 9.1 At Part A's stop, 2026-12-01: the rulings (recorded; §1, §3 and §9.2 not yet written)

**Part A** ran on the Mac Studio from 2026-11-30 12:04Z to 2026-12-01, in the worktree `SecondaryGWKit-lpf08-b97e619`
at `b97e6198` (code `2e6fee05`), and stopped at §2.7 with no §8 condition met: ten registered runs, 14.4 h, 19
deviations, 8 proposed issues. Its records are on the Mac Studio in `var/levin-phase-floor-08/measurement/` (3.9 GB,
35,275 files; `KEPT_ON_MAC_STUDIO.txt` lists 153 files, 3.15 GiB), not yet copied back. The laptop orchestrator's
independent check of §A.3 passed on all seven points.

**What it found** (its tables `t1_bc`, `t2_bm`, `t2b_accounting`, `t3_bs`, `t4_variants`, `t5_cost`):
- **B-C:** 2,021,782 trusted Levin leaves in 211,579 calls; group leaves over 20–59 knots 136,960 / 131,055 and over
  60+ knots 69,829 / 71,632 (`1e-7` / `1e-8`); in 1,428 / 1,298 calls the 60+-knot leaves declare at least 0.9 of the
  call's abserr.
- **B-M:** 1,414 scored leaves, 86 understating, concentrated in group leaves over 60+ knots at $V/\pi$ 60–$10^3$ (50 of
  97 scored). On all 86, $V_P$, the halves and $Q$ share a sign; the shared part is a median 1.6 $\delta_1$. Order
  barely helps ($2N$ leaves 0.19 of $|te_Q|$); re-solving the leaf on its knot intervals leaves $8.3\times10^{-5}$.
- **B-S:** SKS ($|K - Q|$, $K$ the leaf re-solved on its knot intervals) detects 84 of 86 with 11 false refusals of
  1,328 against $e'$; no signal detects all 86. One miss (`0|a|60-1e3#139`) rests on a reference that is not settled.
- **The variants** on 493 scored referenced calls (honest / dishonest / unconverged): 07d's code 480 / 12 / 1; VKR,
  VKR5, VKD and VKDV 492 / 0 / 1, no convergence change over 4,294 calls; VCKR 478 / 0 / 15; VN2R 488 / 4 / 1, not
  qualifying. Group cost (regions / wall): VKDV 1.004 / 2.21, on the replayed set, not census-weighted.
- **The orchestrator's check found:** the refusal variants refuse against 07d's trust declaration $D$, not $e'$, so at
  the code's own threshold VKR's false refusals are 54 and VKR5's 15 (tables 3 and t2b score against $e'$); the
  signals carry no margin; five strata end below 40 scored and unexhausted (`0|a|60-1e3` 6, `1-4|a|60-1e3` 5,
  `1-4|g|60-1e3` 14, `5-19|a|60-1e3` 11, `unread|a|60-1e3` 7), logged by the agent as an implementation choice (its
  deviation 12); deviation 7 (an unregistered probe past ten minutes) and deviation 8 (probe leaves read before the
  projection was reported) are rule breaches.

**The user's rulings:**
- **The fix is VKDV** (`scripts/variants_08/levin_quadrature_VKDV.py`: `_V08_SIGNAL = 'K'`, `_V08_ACTION = 'DV'`,
  `_V08_MIN_KNOTS = 1`). On a trusted Levin leaf spanning at least one table knot, it re-solves the leaf on its knot
  intervals, returns that value $K$, and declares $D + |K - Q|$. Asked why VKDV rather than VKD (the same verdicts and
  cost; VKD keeps $Q$ and widens the declaration), the orchestrator answered that VKDV returns the better value for the
  same declared error (R2-28 at 0.00017 of its abserr against 0.51), at no extra cost, while VKD is the smaller change.
  The user: *"OK, let's go for VKDV."*
- **The under-filled strata:** *"for now, just record these and move on."* They are recorded here and to be opened as
  an issue in the amendment commit.
- **`QuadSourceIntegral` supplies the knots:** *"yes, it should supply knots to the integrator."* So §1's generic
  argument (`knots=None`, as the variant has it) is supplied by `ComputeTargets/QuadSourceIntegral.py`, which is in
  Part B's paths, and §5 states what R34 then moves outside `QuadSourceIntegral` (predicted: nothing).

**Open, for the user when §1 is written:** the orchestrator proposed adding $K$'s own declared error on its intervals to
VKDV's declaration, since VKDV returns $K$. VKDV as replayed does not. Adding it makes the code differ from the
replayed variant, so X8 would need the variant re-run with the term (or X8 restated). The user has not ruled on it.
*Ruled 2026-12-01, after a measurement: §9.2.1.*

*Not yet done:* §1, §3 and §9.2 (the predictions' additions) written; Part A's records copied back; the amendment
committed and pushed as Part B's dispatch SHA (orchestrator note §A.4).

### 9.2 At Part A's stop, 2026-12-01 (continued): two rulings, a finding, and an addendum first

Written by the laptop orchestrator that took over at the handover (`orchestrator/handover-08-2026-12-01.md`).
Part A's records are in `docs/levin-phase-floor/08/measurement/`, copied by a list made on the Mac Studio (4,826
files, each re-hashed on the laptop; the rest listed in `KEPT_ON_MAC_STUDIO.txt`, `KEPT_REPLAYS_ON_MAC_STUDIO/` and
`DUPLICATES_IN_GIT.txt`), with the orchestrator's checks in `orchestrator_check/` (its README says what each is).

#### 9.2.1 $K$'s own error: not added

Asked whether the declaration should also carry $K$'s own error on its intervals, the user: *"measure K's error on
the carriers first"*. The orchestrator re-solved every leaf VKDV acts on in its replays of 78 captured calls (the 18
carrier calls and 60 others): 1,918 leaves, each reproducing $K$ and $D + |K-Q|$ by hex. The intervals' own errors
as a leaf would declare them, summed, are $E$ (`orchestrator_check/k_own_error/`):
- on the 51 carrier leaves whose reference decides, $K$'s true error is at most 0.38 of $D + |K-Q|$ (median 0.030);
- $E$ is of the size of $K$'s error, not a bound (the true error up to 1.10 of it), and exceeds the whole
  declaration on 380 of 1,918 leaves, by up to 875×, all unreferenced;
- added to the calls' abserrs, $E$ moves them by at most 39 %, and no call crosses its request.

The user: *"Agreed, keep VKDV as replayed"*: the declaration is $D + |K-Q|$, whichever value is returned.

#### 9.2.2 Knots on every analytic component: (b)

Part A's analytic reader reads no knots on 1,760 of the 3,499 analytic calls it replayed: on a three-Bessel Y call
`f[0]` is `lambda x: 0.0`, with no closure, and the knots are in `f[1]`
(`[07d-knot-readers-miss-the-three-bessel-sine-component]`). `QuadSourceIntegral` has every component's tables in
hand. Offered (a), supplying only what Part A's reader read, so that the code is what was replayed, or (b), supplying
every component's knots, the user: *"I think we want (b)."* So the addendum reads them (§9.2.4 item 1), and §1
requires `QuadSourceIntegral` to supply them.

#### 9.2.3 What the orchestrator found on VKDV's value

The declaration $e' + |K-Q|$ bounds $K$ on every B-M leaf with a settled reference and a knot re-solve (1,790; 1,171
decided, none understating), but on few-knot leaves the margin is thin (0.950 at worst) because **$K$ is there less
accurate than $Q$** and $|K - Q|$ carries $K$'s error. By knot band, on the leaves where one is decidedly closer to the
reference (`orchestrator_check/k_own_error/k_vs_q_leaves.out`):

| knots | $K$ closer | $Q$ closer |
|---|---|---|
| 1 | 9 | 9 |
| 2–4 | 15 | 33 |
| 5–19 | 55 | 36 |
| 20–59 | 101 | 23 |
| 60+ | 205 | 0 |

On 17 leaves (1–11 knots, most with an interval at Clenshaw–Curtis below the gate) $K$'s error passes 07d's whole
declaration $e'$, by up to 88×. At call level (`k_vs_q_calls.out`, from table 4), of 341 scored referenced calls on
which VKDV and VKD return different values and one is decidedly closer, VKDV is closer on 239 and farther on 100,
by up to 142× on group calls and 3,120× on one analytic call (honest throughout: at most 0.23 of its abserr). VKD returns $Q$, 07d's value, with
the same declaration, so it is never less accurate than 07d's code, and is less accurate than VKDV wherever $K$ is
the better value. Part A's case for VKDV over VKD (*"the better value for the same declared error"*) holds on
knot-dense leaves and not on few-knot ones. Asked whether to score a hybrid that returns $K$ only on knot-dense
leaves, the user: *"yes, let's at least score the hybrid to see what it does."*

#### 9.2.4 The addendum (Part A″): the hybrid scored, with every analytic component's knots

On the Mac Studio, as Part A ran (§2's rules: Ray-free, no lock, A3 v2's scratch copy read-only, `--cpus 6`), in a
worktree at this amendment's commit, whose code is 07d's. Records under `var/levin-phase-floor-08/measurement-add/`;
long steps registered (slug prefix `add-`), launched detached, projected first. **Part A's records are read-only**:
its harness is copied, changed where marked "prompt 08 addendum".
1. **The reader.** Part A's analytic reader extended to the Y calls' `f[1]` component (read from `f[1]` where `f[0]` has no
   closure), with the knots it reads stated per component. On every analytic call Part A's reader read, the new
   reader's list equals the old one value for value; a difference is a stop. Every one of the 4,294 calls' knot lists
   recorded with its SHA-256.
2. **The variants,** each Part A's VKDV module changed only where marked: on a trusted Levin leaf spanning at least
   one knot, $K$ is formed and the declaration is $D + |K-Q|$ as in VKDV and VKD; the leaf **returns $K$ if it spans
   at least $T$ knots, else $Q$**. **VKDH5, VKDH20 and VKDH60** ($T$ = 5, 20, 60). `num_08_value_changed` counts
   the leaves returning $K$.
3. **The runs:** VKD, VKDV, VKDH5, VKDH20 and VKDH60 on all 4,294 of Part A's calls, with the extended reader's
   knots. **Reproduction first:** on the group calls and on the analytic calls whose knots Part A read, VKD and VKDV
   must equal Part A's records bit for bit (value, abserr, `converged`, regions, depth, counts and every returned
   leaf); one that does not is a stop.
4. **The tables,** their columns fixed in `state/` before the runs:
   - **A1, honesty,** as table 4: honest / dishonest / unconverged on the 493 scored referenced calls, by set; the
     carriers; `converged` changes against 07d's code; qualification as §2.5;
   - **A2, accuracy,** the purpose of the addendum: for each code, on the scored referenced calls, $|v - {\rm ref}|$
     against VKD's and against VKDV's (closer / farther / undecided, decided beyond twice the reference's spread), by
     kind and set, with every call more than 10× farther than the better of the two listed; and the
     same at leaf level on Part A's B-M leaves by knot band (which value each $T$ returns, against $Q$ and $K$);
   - **A3, the newly knotted analytic calls** (the 1,760): per code, the counts, `converged` changes against 07d's
     code, and the referenced ones' verdicts;
   - **A4, cost,** as table 5, per kind.
5. **Stop and report** with the tables, every deviation classified, and an `issues.md`. Do not choose. The user
   chooses $T$ (or VKD, or VKDV) from A1 and A2, and §1, §3 and the predictions' additions are then written as
   §9.3, the orchestrator having drafted them for VKDV already.

**Projection beyond 12 hours is a stop.** Part A's replay of seven codes on the same calls took 2 h 54 min.

#### 9.2.5 The issues, ruled

Part A's `issues.md` proposes eight. On the user's word (*"Issues: fine"*), in this commit:
- **Opened, one:** `[08-blind-spot-unmeasured-where-leaf-references-reach-their-noise]`, from item 3 with the
  under-filled strata (*"for now, just record these and move on"*) and item 4. Not assigned.
- **Folded into `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`:** items 1 and 2, with §9.2.1 and §9.2.3.
- **Folded into `[07d-v4-cannot-reference-high-v-levin-leaves]`:** three trusted leaves at $V/\pi$
  $5\times10^{10}$–$3\times10^{11}$ declaring $D = 0$, where VKDV declares only $|K-Q|$ and $E$ is 50–70× that.
- **Dropped:** items 5 and 6 (variants not chosen), 7 (a rule breach, in §9.1 and the log's deviation 7) and 8 (a
  method note, the log's deviation 11).

*§1, §3 and the predictions' additions: §9.3.*

### 9.3 At Part A″'s stop, 2026-12-01: VKDH5, and §1 and §3 written

Written by the laptop orchestrator. Part A″'s records are in `docs/levin-phase-floor/08/measurement-add/`, copied by a
list made on the Mac Studio (222 files, each re-hashed on the laptop; the rest listed in `KEPT_ON_MAC_STUDIO.txt`,
`KEPT_REPLAYS_ON_MAC_STUDIO/`, `KEPT_KNOTS_ON_MAC_STUDIO.txt` and `DUPLICATES_IN_GIT.txt`), with the orchestrator's
checks in `orchestrator_check/` (its README says what each is).

#### 9.3.1 What Part A″ found

It ran on the Mac Studio on 2026-12-01 from 11:32Z to 13:40Z, in the worktree `SecondaryGWKit-lpf08-6afe63f` at
`6afe63f6` (code `2e6fee05`), and stopped at §9.2.4 item 5 with no stop condition met: two registered runs
(`add-knots-20261201T113824`, 7 s; `add-replay-20261201T114203`, 1 h 51 min against 3.10 h projected), 13
deviations (1 structurally required, 9 implementation choices, 3 unintended drift), 2 proposed issues.
- **The reader:** on all 2,534 calls Part A's reader read, the extended reader's list equals Part A's value for value.
  It reads the other 1,760 analytic calls through `f[1]`: 972 with no knot inside the span, 160 with 1–4, 628 with
  5–19, none with more.
- **Reproduction:** VKD and VKDV equal Part A's records bit for bit on those 2,534 calls.
- **A1, honesty:** every code, VKD, VKDV, VKDH5, VKDH20 and VKDH60, is 492 honest / 0 dishonest / 1 unconverged of
  493 scored (07d's code 480 / 12 / 1), with no `converged` change on the 4,294, and qualifies. On the 82 referenced
  calls among the 1,760 newly read, every code is honest on all 82 (table A3).
- **A2, accuracy,** each code's $|v - {\rm ref}|$ compared with another code's, decided beyond twice the reference's
  spread: against VKD, VKDV is closer on 239 calls and farther on 106, VKDH5 247 and 90, VKDH20 227 and 101, VKDH60
  130 and 85. More than 10× farther from the reference than the better of VKD and VKDV: 07d's code 158 calls, VKD
  153, VKDV 27, VKDH5 13, VKDH20 49, VKDH60 113. At leaf level, the value each code returns against the other value
  (closer / farther): VKDV 328 / 69, VKDH5 345 / 52, VKDH20 320 / 77, VKDH60 254 / 143, VKD 69 / 328.
- **A4, cost** against 07d's code: regions 1.0041 on group calls under every code, wall about 2.2 on group calls and
  1.06 on analytic calls; the codes form the same $K$ and differ only in the value returned.

**The orchestrator's check** (`orchestrator_check/stop/`) passed: the extended reader on ten analytic calls (five
Part A read, five it did not) equals an independent closure search by hex; VKD and VKDV reproduce Part A's records
on three calls; each hybrid differs from VKDV in the two marked lines and its constant; R2-28 re-run under VKDH20
equals the agent's record; A1 and A2 re-scored from the records in exact fractions equal the agent's.

**A breach of Part A's records, repaired on the user's word.** At 11:32:45Z, before its own "before" snapshot of the
protected inputs (taken at 11:33Z), the agent ran Part A's `scripts/rec08.sh` with an empty command. That appended
54 bytes to Part A's `out/commands.log` (SHA-256 then `d6a8cc08…`; its first 3,451,249 bytes still `2cdfa7c2…`, the
value in Part A's `KEPT_ON_MAC_STUDIO.txt`) and created `out/cmd/.txt` (125 bytes). The agent's log does not report it;
its deviation 3 (an empty `rec_add.sh` from a failed `sed`) is the nearest. The user: *"restore Part A's
`commands.log` and delete the stray `cmd/.txt` on the Mac Studio."* Both done by the orchestrator on 2026-12-01: the
log truncated to 3,451,249 bytes (SHA-256 `2cdfa7c2…` again), the stray file deleted. Recorded in
`orchestrator_check/README.md`; the agent's records are left as written.

#### 9.3.2 The ruling: VKDH5

Asked whether the trade-off was VKDH20's caution against its calls farther from the reference, and how often VKDH5
and VKDH20 are each closer to the reference, the orchestrator scored them head to head
(`orchestrator_check/stop/chk_h5_h20.out`): VKDH5 closer on 162 calls, VKDH20 on 99, the same value on 162,
undecided on 70; the loser more than 10× farther on 36 calls for VKDH20 and 5 for VKDH5. The two differ only on
leaves of 5–19 knots. VKDH20's one advantage is caution: no analytic leaf spans 20 knots, so it never returns $K$ on
the Y calls' `f[1]` leaves, where $K$ is unmeasured at leaf level. The user: *"Go with VKDH5"*. §1 and §3 are written for
it above.

#### 9.3.3 The census's cost

On Part A″'s 4,294 replays VKDH5 takes, against 07d's code, 1.0041 of the regions and 2.24 of the wall on the 795
group calls, and 1.063 of the wall on the 3,499 analytic calls (table A4); the interval solves are 672,377 on 26,955
re-solved leaves. 07d's census took 79,457 s (22.07 h). If the whole census scaled as these group calls, it would take
about 49 h, past §6's 48-hour stop; the replayed group calls were drawn toward knot-dense leaves, so the
census-weighted figure is likely lower. **§6's harness projects it** from X0's K0 run at the new code. Beyond 48 hours
is a stop, reported with what would be cut.

#### 9.3.4 Additions to §5's and §6's predictions

- **X1** counts a call untouched if `num_knot_checks` is 0, and compares value, abserr, `converged`, `num_regions` and
  the maximum depth. On Part A″'s 4,294 replays, 2,970 are untouched, and each equals 07d's code in those and in every
  returned leaf it has (§1.3). 1,324 are touched; 354 of them equal 07d's code at call level, their leaves not.
- **X4.** Every referenced call of §2.1 is predicted honest or unconverged, as in VKDH5's replays: 492 honest and 1
  unconverged (the regression call unconverged at 07d's code too) of 493 scored, and the 82 referenced newly knotted
  analytic calls honest. The carriers' ratios under VKDH5: R2-28 0.000132 and 0.000133 (1.10 at 07d's code);
  `R:a:W2-0-12977-5` 0.00033 and 0.00215; refs7's seven at both rtols $9.9\times10^{-7}$–0.00072; (Rb)'s
  `h-1e-*-2-21710` #3 $6.4\times10^{-5}$ (1.10 at 07d's code).
- **X8 — the code is VKDH5.** Every census call among Part A″'s 4,294 VKDH5 replay records
  (`measurement-add/KEPT_REPLAYS_ON_MAC_STUDIO/VKDH5.txt`) equals its record bit for bit in value, abserr,
  `converged`, `num_regions` and maximum depth, and in the counts by §1.4's mapping (`num_knot_checks` to
  `num_08_checks`, `num_knot_values` to `num_08_value_changed`, `num_knot_solves` to `num_08_extra_solves`). A
  record whose rtol override no census call has is not scored. **Holds** if all do.
- **X9 — the blind spot under the fix.** §2.2's count re-taken on the census, with the knots `QuadSourceIntegral`
  supplied: every returned trusted Levin leaf that spans one or more knots declares $D + |K - Q|$; it has value kind
  `"knots"` if it spans five or more, and `"quarters"` if it spans 1–4. **Holds** if so. Reported by knot band, kind
  and $V/\pi$ band, with the Y calls (`f[1]`) apart. A census call given no list (`knots_supplied` false) is
  listed: none is predicted.
- **§5, R34 against R33.** Outside `QuadSourceIntegral` nothing moves (no provider changes). Inside it, a row may move
  only if one of its calls has `num_knot_checks` above 0; every other row equals R33's. S3 is scored as written; a row
  past its bound is reported with its calls' `num_knot_checks`.
- **Descriptive, added:** `num_knot_checks`, `num_knot_values` and `num_knot_solves` by kind, knot band, $V/\pi$ band
  and rtol; the share of each call's abserr the re-solved leaves declare; `converged` changes against 07d's in each
  direction, with the calls listed (none predicted: none on the 4,294); values moved past the sum of the two codes'
  abserrs, listed for references (orchestrator note §0.1).

#### 9.3.5 Part B's review calls

Part B's review replays these calls from copies of their captures at the code commit, each equal to VKDH5's replay
record (`measurement-add/out/replays/VKDH5/`) in `float.hex`, counts included:

| call | why | value | abserr | regions | depth | converged | checks / values / solves |
|---|---|---|---|---|---|---|---|
| R2-28 (`c-1e-7-0-13757-5`) | a carrier; scored against its reference | `-0x1.654fbb8b39413p-96` | `0x1.2fe1f1b98b719p-121` | 92 | 12 | yes | 15 / 9 / 488 |
| `h-1e-8-0-33853` #4 | refs7's worst (4.18 at 07d's code); scored | `-0x1.bdb2b1ad905b4p-81` | `0x1.2670d0ec16d1ep-107` | 43 | 8 | yes | 15 / 11 / 255 |
| `d:h-1e-7-2-1577\|a18` | knots on `f[1]` (14); one leaf returns $K$, one $Q$; referenced | `0x1.3f74fdfb0edfap-45` | `0x1.4974601cc5487p-81` | 15 | 4 | yes | 2 / 1 / 11 |
| `R:a:R2-21` | one leaf re-solved, under five knots, returns $Q$; equal to 07d's at call level | `0x1.2ee37d4214665p-47` | `0x1.27e222c031f6ap-84` | 5 | 3 | yes | 1 / 0 / 4 |
| `R:a:R2-27` | an empty list; equal to 07d's | `0x1.3d166564682cep-50` | `0x1.e975a4fc38548p-86` | 1 | 0 | yes | 0 / 0 / 0 |
| `R:a:R2-23` | knots on `f[1]` (3), none inside a trusted Levin leaf; equal to 07d's | `0x1.0ad00b751b38ep-38` | `0x1.d8f1ca6d0c9abp-77` | 1 | 0 | yes | 0 / 0 / 0 |

Each of these must also make `QuadSourceIntegral`'s list equal the readers' (its SHA-256 in
`measurement-add/state/knots_lists_add.json`).

#### 9.3.6 The issues, ruled

Part A″'s `issues.md` proposes two. The user: *"Yes to both; open it for Part C and fold into R2-28"*:
- **Opened, assigned to Part C:** `[08-addendum-k-unmeasured-on-sine-component-leaves]`. Part A's B-M sample read its
  knots with Part A's reader, so its 238 sampled leaves on the newly knotted analytic calls carry no $K$, and $K$
  against $Q$ is unmeasured at leaf level on the Y calls' `f[1]` leaves. VKDH5 returns $K$ on 90 such leaves of the 4,294
  replays; at call level, the 82 referenced calls are honest under every code, and VKDH5 is farther from the
  reference than 07d's code on two (`d:h-1e-*-2-1577|a18`, 0.0023 → 0.0036 and 0.0010 → 0.0023 of the abserr). Part C
  runs the B-M measurement ($K$ and $Q$ against v4 or the 48-point rule) on a stratified sample of these calls'
  trusted Levin leaves with the knots the census supplied, beside the census, and reports it with X1–X9.
- **Folded into `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`:** VKD's call value differs from 07d's on 33 of
  the 4,294 calls although every leaf returns $Q$, because the wider declarations move where the driver refines (of
  the 21 scored, closer to the reference on 19, farther on 1 by a factor of 1.000, undecided on 1). §9.2.3's "never
  less accurate than 07d's code" holds leaf by leaf, not call by call; under VKDH5 the same holds for calls whose
  leaves all return $Q$ (88 of the 440 such calls differ from 07d's at call level).

### 9.4 At Part B's landing, 2026-12-02: two rulings for Part C

Part B's code is `51ed6f69`, reviewed under the orchestrator note's §B and pushed on the user's word
(`docs/levin-phase-floor/08/code/orchestrator_check/`). Two of its findings were put to the user.

**K on a reversed span: the code negates it.** VKDH5 sums the knot intervals of the leaf's ordered span. On a leaf with
$a > b$ that sum is $\int_\ell^h = -\int_a^b$, so the variant declares about $2|Q|$ and, at five or more knots,
returns the wrong sign. Part B's code negates $K$ there (its deviation 2). No call that passes knots has a reversed
span: `QuadSourceIntegral`'s spans ascend, and LiouvilleGreen passes no knots. On every ascending span the code equals
VKDH5 bit for bit, so X8 is unaffected. The user: *"Keep the negation"*. §1.1 item 2 is read with it. **X9 adds:** a
census call given knots whose span is reversed is listed; none is predicted.

**Every census call's knot list is checked against the readers'.** `QuadSourceIntegral` reads the knots through
attributes the objects keep private (`_spline`, `_leading`, `_friction_F`, `_corrections`), as the readers do. An
object of another shape contributes no knots, silently (Part B's deviation 4 and observation 2). The review calls,
test (e) and X8 check lists only on calls Part A″ replayed. The user: *"add the check"*. So:
- **X10 — the knots supplied are the readers'.** On every census call that `QuadSourceIntegral` gives knots, the
  harness reads the readers' list from the same call's integrand (the interior edges of
  `tools.filon_reference.production_edges` for a group call; Part A″'s `knots_add.call_knots` for a three-Bessel
  call, every component) and compares it with the list passed, value for value by hex. It records each call's list
  length and SHA-256 (of the JSON of the hex list, separators `,` and `:`, as Part A″'s `knots_lists_add.json`).
  **Holds** if every call's lists are equal. A call where they differ is a stop before anything else is scored, as
  X8 is.
- **X0** projects the census with the check on. Part A″ read 4,294 calls' lists in 7 s.

### 9.5 At Part C's records, 2026-12-08: the name of the component, and the issues

**The name.** `adaptive_levin_sincos` integrates $f_0 \sin\theta + f_1 \cos\theta$. The three-Bessel J calls carry
their amplitudes on `f[0]`, the $\sin\theta$ component; the Y calls on `f[1]` (with `f[0]` the constant
`lambda x: 0.0`), the $\cos\theta$ component. Until Part C this prompt called the Y calls' component the "sine
component" and the J calls' the "cosine component". The user: *"Fix the naming error at the records commit."* The
prose above is corrected; the issue identifiers `[07d-knot-readers-miss-the-three-bessel-sine-component]` and
`[08-addendum-k-unmeasured-on-sine-component-leaves]` keep their names, each with a note on the board. Every reader and
measurement selected the component by index, so nothing computed depends on the name.

**Part C's result and the issues** are on the board (Decisions, **08 Part C**) and in `VERIFICATION.md` §8. The user,
on the orchestrator's proposed rulings: *"Yes, go ahead with the issue rulings as recommended"*. The header's two
issues close, with `[08-addendum-k-unmeasured-on-sine-component-leaves]`; four open, none assigned; one narrows.

## 10. The fact-finding — Part D, on the Mac Studio, after Part C

Ray-free, no lock, in a worktree at Part D's dispatch SHA, whose code is Part B's. Records under
`var/levin-phase-floor-08/factfinding/`. The "before" is Part C's census. Every replay at cap 20 must equal Part C's
census record bit for bit.

### 10.1 The depth cap (D-cap), Q4 (iii) and L2

- **The population:** every call of Part C's census with a returned leaf at `depth_max`, at both rtols, by kind
  (untrusted at the cap, stopped, floor-limited, window piece), with its row.
- **The experiment:** each re-run at caps 22, 24 and 28, the cap a harness variant, one registered run each,
  projected first. Per call: `converged`, value, abserr, regions, depth reached, wall; the value moved against the
  sum of the two abserrs.
- **References:** for up to 30 of them, drawn with a seed written first, where the cap's runs disagree with each
  other beyond their abserrs; scored at each cap.
- **The question it answers:** does depth beyond 20 converge these calls, and is the answer it reaches honest; is a
  leaf at the cap ever the only thing between a call and its request.

### 10.2 The length-share `local_atol` (D-atol), Q4 (iv)

- Read the per-region acceptance test and report, with its line, how `local_atol` is formed and where it is
  compared.
- Over Part C's census: for every call, whether the `atol` share ever exceeds `rtol`$|v|$ at any accepted region
  (from the census records, or a replay with an instrument if they do not hold it, projected first), and on how
  many calls it decides an acceptance.
- **The question it answers:** whether the branch is dead in production, and if not, where it decides.

### 10.3 What `total_converged` means (D-conv), Q4 (v)

Every unconverged call and every row with `total_converged` false in Part C's census, classified:
- error within the request, flagged by an untrusted leaf at the cap (06m's class);
- error within the request, flagged by another rule (name it);
- over the request: budget missed with a stopped leaf (07c's declaration, `[07c-stopped-leaf-declaration-overstates]`),
  node-limited just over (`[06g-node-limited-stop-can-end-a-call-refinement-would-converge]`), floor-limited, other;
- infinite declared error.

For rows: `total_abserr/|total|` against `rtol`, with the rows whose calls cancel (the largest call's $|v|$ over
$|{\rm total}|$), so that each call meets its request and the row does not
(`[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`). For referenced calls, each class's honesty.

**The question it answers:** what a consumer reading `total_converged`, or `total_abserr/|total|`, would keep and
discard, and whether either says what the row met.

### 10.4 `rtol` (D-rtol), Q5

From Part C's census at both rtols:
- per row, $|{\rm total}(10^{-7}) - {\rm total}(10^{-8})|$ against `total_abserr`$(10^{-7})$, by band and class;
- every referenced call at both rtols, its ratio at each;
- regions and wall at each rtol;
- the rows where `1e-7`'s declared error exceeds `rtol`$|{\rm total}|$.

**The question it answers:** what accuracy `1e-7` gives up against `1e-8`, measured against references, not against
declarations alone.

### 10.5 What it does not do

It changes no code and recommends nothing in its own records. The orchestrator writes the G3 questions, with the
evidence and its recommendation apart, as G2's §2.3 was.

### 10.6 The tables, fixed before the run, and the report

1. D-cap: the population by kind; each cap's outcome per call; references; cost.
2. D-atol: the branch's reach.
3. D-conv: the classes, for calls and rows; honesty per class; the cancelling rows.
4. D-rtol: the row comparison, the referenced calls at both rtols, the cost.

Report to the orchestrator with the tables, every deviation classified, and an `issues.md`. **Part D ends at G3.**
