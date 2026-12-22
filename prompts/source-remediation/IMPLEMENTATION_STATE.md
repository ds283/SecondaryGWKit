# Implementation state — source remediation campaign

**Campaign:** [`README.md`](README.md) · **Source audit:** [`docs/spec-code-audit-2026-09.md`](../../docs/spec-code-audit-2026-09.md)
**Baseline commit:** `e9a43a2` (`main`, clean)
**Last updated:** 2026-12-22 — `[05-numeric-region-is-now-the-accuracy-floor]` and
`[06-source-spline-residual-vs-handover]` **narrowed** by `prompts/handover` prompt 28a, which measured
them up to horizon crossing; still assigned to its prompt 30 (`handover` README §7 D10).
Previously 2026-12-20 — `[05-numeric-region-is-now-the-accuracy-floor]` and
`[06-source-spline-residual-vs-handover]` **narrowed** by `prompts/handover` prompt 28, which
measured them against the $T$ hand-over's depth, and **assigned** to its prompt 30 on the user's
decision (`handover` README §7 D9).
Previously 2026-12-18 — `[07-lg-derivative-truncation-at-handover]` **closed** (§4) by
`prompts/handover` prompt 25, which found the Liouville–Green terms below its level fixed in
advance at every rung, on production's repaired producers. `[05-numeric-region-is-now-the-accuracy-floor]` and
`[06-source-spline-residual-vs-handover]` narrowed by it with its figures for `Tnum` and `f`, and
left to `handover` prompt 28.
Previously 2026-10-27 — `[05-numeric-region-is-now-the-accuracy-floor]`,
`[06-source-spline-residual-vs-handover]` and `[07-lg-derivative-truncation-at-handover]` narrowed
by `prompts/handover` prompt 13 (B2), which measured each as a term of the seam's residue.
Previously: 2026-10-25 — `[08-handover-clamp-error]` and
`[12-handover-clamp-error-in-production]` closed by `prompts/handover` prompt 12 (board item B1,
the $T_k$ hand-over by overlap; moved to §4), and `[05-numeric-region-is-now-the-accuracy-floor]`
and `[06-source-spline-residual-vs-handover]` narrowed by it. Previously: 2026-09-14 —
`[01-genericeos-tz-spline-floor]` closed by `prompts/qcd-background-audit/` prompt 06 (moved to
§4). Previously: 2026-09-10, prompt 13 complete, plus a post-campaign tidy-up commit
(`[10-classify-levin-keyerror]` closed; the three `analyse_*.py` scripts re-run over the complete
3185-row run, verification document §5.1.2) and a triage pass over §3.
**Seven issues remain open in §3** (eight until 2026-12-18, ten until 2026-10-25), all now assigned or classified — three
to the **hand-over campaign** (`[12-phase-spline-error-grows-with-x]`, `[05-…]`, `[06-…]`,
which are one seam and cannot be separated by measurement; the
two clamp issues that were with them closed on 2026-10-25, and `[07-lg-derivative-truncation-…]` on 2026-12-18), one to the **`AdaptiveLevin`
Clenshaw–Curtis fallback** campaign, two error-bound completeness items awaiting that work, and
two inert floors recorded so a later reader does not misread a residual. They are indexed
project-wide in [`docs/OPEN_ISSUES.md`](../../docs/OPEN_ISSUES.md).

**The campaign's twelve prompts are all landed and verified against a live scoped pipeline run**
([`docs/source-remediation-verification.md`](../../docs/source-remediation-verification.md)):
every offline test passes, all four audit §4 items are closed, and `total` reproduces
`analytic_rad` to 1e-6–1e-4 where the response redshift is a few oscillations inside the horizon.
**The source integral now completes at production redshifts.** Prompt 12 found a run-blocking
tolerance defect in prompt 08's region guard (43 % of work items) and two accuracy items; prompt
13 closed the run-blocker (§4 `[12-region-check-absolute-tolerance]`, and a second guard with the
same defect that it was masking), and `main.py`'s `--quad-source-integral-queue` stage now computes
and stores all 3185 work items of that configuration (verification document §5.1.1). The two
accuracy items — `[12-atol-too-loose-for-the-source-integral]` and
`[12-handover-clamp-error-in-production]` — **remain open** and may not be fixed inside this
campaign. (The second closed on 2026-10-25, by `prompts/handover` prompt 12.)

> **Maintenance rule.** Every prompt updates this file *in its own commit*, before committing.
> Set your row's status, fill in the commit SHA, model and log link, update the item-level table,
> and add or clear entries in §3 (Active issues). Do not edit rows other than your own except to
> close an issue you resolved. **Any change to §3 or §4 must also update the project-wide index
> [`docs/OPEN_ISSUES.md`](../../docs/OPEN_ISSUES.md) in the same commit** (see `CLAUDE.md`).

---

## 1. Status board

Legend: ⬜ not started · 🟡 in flight · ✅ complete · ⚠️ complete with deviations · ⛔ blocked

### Workstream A — independent correctness and hygiene fixes

| # | Prompt | Items | Model | Status | Commit | Log |
|---|---|---|---|---|---|---|
| 01 | [GenericEOS sound speed](01-genericeos-sound-speed.md) | A1 | Opus | ⚠️ | *"Exclude Lambda from the GenericEOS perturbation sound speed"* (SHA not embedded, see log deviation 4) | [`logs/01-genericeos-sound-speed.md`](logs/01-genericeos-sound-speed.md) |
| 02 | [WKB value hygiene](02-wkb-value-hygiene.md) | B1, B2, B3, B4, A6, B9, B10 | Sonnet | ✅ | *"Fix WKB value, policy and label hygiene slips"* | [`logs/02-wkb-value-hygiene.md`](logs/02-wkb-value-hygiene.md) |
| 03 | [Background derivative ends](03-background-derivative-ends.md) | A7 | Opus | ⚠️ | *"Remove the grid-end bias in the background derivative splines"* (SHA not embedded, per prompt 01 log deviation 4) | [`logs/03-background-derivative-ends.md`](logs/03-background-derivative-ends.md) |

### Workstream D — scheduling

| # | Prompt | Items | Model | Status | Commit | Log |
|---|---|---|---|---|---|---|
| 04 | [Triangle filter](04-triangle-filter.md) | A5 | Sonnet | ✅ | *"Filter QuadSourceIntegral work items to triangle-closing triples"* (serialised onto Workstream C after prompt 09) | [`logs/04-triangle-filter.md`](logs/04-triangle-filter.md) |

### Workstream B — transfer-function LG representation and the source grid

| # | Prompt | Items | Model | Status | Commit | Log |
|---|---|---|---|---|---|---|
| 05 | [`TkSourceFunctions`](05-tk-source-functions.md) | A2 (1/3) | Opus | ⚠️ | *"Add a two-region LG representation of T_k for source consumers"* (SHA not embedded, per prompt 01 log deviation 4) | [`logs/05-tk-source-functions.md`](logs/05-tk-source-functions.md) |
| 06 | [`QuadSource` regions](06-quadsource-regions.md) | A3, A2 (2/3) | Opus | ⚠️ | *"Restrict QuadSource to the region where both T_k are numeric"* (SHA not embedded, per prompt 01 log deviation 4) | [`logs/06-quadsource-regions.md`](logs/06-quadsource-regions.md) |

### Workstream C — the source time integral

| # | Prompt | Items | Model | Status | Commit | Log |
|---|---|---|---|---|---|---|
| 07 | [Phase-group algebra](07-phase-group-algebra.md) | A4 (1/3) | Fable | ⚠️ | *"Add the phase-group decomposition of the source integrand"* (SHA not embedded, per prompt 01 log deviation 4) | [`logs/07-phase-group-algebra.md`](logs/07-phase-group-algebra.md) |
| 08 | [`QuadSourceIntegral` phase-group integration](08-qsi-phase-group-integration.md) | A4 (2/3), A2 (3/3) | Fable | ⚠️ | *"Partition the source time integral and Levin-integrate its phase groups"* (SHA not embedded, per prompt 01 log deviation 4) | [`logs/08-qsi-phase-group-integration.md`](logs/08-qsi-phase-group-integration.md) |
| 09 | [Errors, schema, tolerances](09-qsi-errors-schema-tolerances.md) | B5, B6, B7, B8, B11 | Opus | ⚠️ | *"Record b, an error bound and honest tolerances on QuadSourceIntegral"* (SHA not embedded, per prompt 01 log deviation 4) | [`logs/09-qsi-errors-schema-tolerances.md`](logs/09-qsi-errors-schema-tolerances.md) |
| 10 | [`main.py` plumbing](10-qsi-main-plumbing.md) | A4 (3/3) | Opus | ⚠️ | *"Supply the transfer functions to the source integral stage"* (SHA not embedded, per prompt 01 log deviation 4) | [`logs/10-qsi-main-plumbing.md`](logs/10-qsi-main-plumbing.md) |

### Workstream E — close-out

| # | Prompt | Items | Model | Status | Commit | Log |
|---|---|---|---|---|---|---|
| 11 | [Spec annotations](11-spec-annotations.md) | audit §6 | Sonnet | ✅ | *"Record the spec-code audit's three recommended annotations"* (SHA not embedded, per prompt 01 log deviation 4) | [`logs/11-spec-annotations.md`](logs/11-spec-annotations.md) |
| 12 | [Verification](12-verification.md) | audit §4; campaign | Opus | ⚠️ | *"Verify the source-remediation campaign against a live scoped run"* (SHA not embedded, per prompt 01 log deviation 4) | [`logs/12-verification.md`](logs/12-verification.md) |

### Workstream F — post-verification remediation

Opened by prompt 12's findings. Not part of the original twelve.

| # | Prompt | Items | Model | Status | Commit | Log |
|---|---|---|---|---|---|---|
| 13 | [Region-guard tolerance](13-region-guard-tolerance.md) | §4 `[12-region-check-absolute-tolerance]` | Opus | ⚠️ | *"Compare the source-integral region guards in log(1+z)"* (SHA not embedded, per prompt 01 log deviation 4) | [`logs/13-region-guard-tolerance.md`](logs/13-region-guard-tolerance.md) |

**Progress:** 13 of 13 complete. **The source integral now runs to completion at production
redshifts**: `main.py`'s own `--quad-source-integral-queue` stage computes and stores all 3185
work items of the prompt 12 configuration (verification document §5.1.1). Prompt 13 found and
fixed a *second* guard with the same units defect, which the first had been masking, so its
commit exceeds its prompt's stated file scope by the user's decision (log 13 deviation 1). The two
accuracy issues prompt 12 opened, `[12-atol-too-loose-for-the-source-integral]` and
`[12-handover-clamp-error-in-production]`, remain open and are now measurable on 3185 items.

---

## 2. Item-level tracking

Traceability from the audit's finding IDs to the prompt that discharges them.

| ID | Severity | Description | Prompt | Status |
|---|---|---|---|---|
| A1 | **DEFECT, physics** | `LambdaCDM_GenericEOS.wPerturbations` divides by the total density incl. $\rho_\Lambda$ | 01 | ✅ |
| A2 | **DEFECT, representation** | `QuadSource` splines the oscillating source; unusable beyond ~95 cycles | 05, 06, 08 | ✅ (3/3: `QuadSourceIntegral` reads the $f$ spline only on the both-numeric region and assembles the oscillatory region from `TkSourceFunctions` via `phase_groups`; nothing splines an oscillation any more. **Verified live by prompt 12**: real `QuadSource` rows store 360–560 of the grid's 784 redshifts, their spline residual at the hand-over is 1.4e-04 of envelope, and `total` reproduces `analytic_rad` to 1.2e-06–1.4e-04 where the oracle is valid) |
| A3 | **DEFECT, regression** | `compute_quad_source` walks the full grid against a both-ends-truncated $T_k$ grid → `IndexError` | 06 | ✅ |
| A4 | **DEFECT, known** | Levin call receives only $\theta_G$; no $T_q,T_r$ input to the Levin decision | 07, 08, 10 | ✅ (3/3: `main.py`'s QuadSourceIntegral stage looks up `TkNumericIntegration`/`TkWKBIntegration` for every $q$ and $r$ once per batch and ships them as `Tq_numeric`/`Tq_WKB`/`Tr_numeric`/`Tr_WKB`, so the Levin decision sees the composed phase. No `QuadSourcePolicy.Levin_threshold` was reinstated — the user accepted prompt 08 §6's cost; see `[10-levin-wholesale-cc-fallback]`. **Exercised end to end by prompt 12**: 1813 real work items computed through the production task on stored rows, six of the eight phase-group regimes reached — including "$T_q$ and $T_r$ with $G$ smooth" for the $q\approx r\gg k$ shape — and the two empty rows are unreachable by construction because `combinations_with_replacement` gives $q\le r$. The stage itself was blocked by `[12-region-check-absolute-tolerance]` until prompt 13; it now completes and stores all 3185 items) |
| A5 | **DEFECT, known** | 92 % of scheduled $(k,q,r)$ triples are not triangles | 04 | ✅ |
| A6 | **DEFECT, policy** | `"WKB_minimal"` tests `numeric_clearance` | 02 | ✅ |
| A7 | **DEFECT, accuracy** | `_build_derivative` end bias (ε″ 30 % at the $z=0.1$ end for GenericEOS models) | 03 | ✅ |
| B1 | diagnostic | `TkWKBValue.analytic_*_w` return `_rad` | 02 | ✅ |
| B2 | diagnostic | `GkWKBValue.analytic_*_w` return `_rad` | 02 | ✅ |
| B3 | dead code | pre-flight WKB warnings omit `fabs` | 02 | ✅ |
| B4 | wrong exception | `_init_efolds_suph` typo (Tk and Gk WKB) | 02 | ✅ |
| B5 | tolerance | `Y3` Levin call uses module constants, not passed tolerances | 09 | ✅ (all eight analytic Levin calls take the caller's `atol`/`rtol`; `LEVIN_ABSERR`/`LEVIN_RELERR` deleted — no other user. No numerical change at the shipped tolerances, where the retired `LEVIN_RELERR` *was* `DEFAULT_QUADRATURE_RTOL`) |
| B6 | tolerance | `analytic_integral` ignores its `atol`/`rtol` | 09 | ✅ (both `_three_bessel_integrals` calls forwarded; `analytic_rad` bit-identical on all 18 exact fixtures at `atol` 1e-21 → 1e-25, worst time ratio 1.05, so `atol_serial`/`rtol_serial` now describe `analytic_rad` for free) |
| B7 | provenance | no `b` column on `QuadSourceIntegral` | 09 | ✅ (non-null `b` column, property, carried by the task result; plus a numerical guard that the supplied Bessel phase splines were built at that `b` — `bessel_phase()` records no order, so the check compares its own `bessel_j` against `scipy.jv` against the local envelope) |
| B8 | error bound | `total` has no error bound | 09 | ✅ (`total_abserr` = linear sum of every sub-interval's absolute error, plus `total_converged`/`total_phase_limited`; **a quadrature bound only** — see `[09-abserr-is-a-quadrature-bound]`) |
| B9 | consistency | `Levin_z` θ-spline chunking differs from the evaluated spline | 02 (evaluate) | ✅ (left as-is, commented) |
| B10 | cosmetic | `QuadSource` spline wrapper labelled `"T_k"` | 02 | ✅ |
| B11 | robustness | region-nonempty guards use a ratio in $z$ not $1+z$ | 09 | ✅ (confirmed: the guard is `MIN_SUBINTERVAL_LOG_WIDTH` = 1e-7 in $\log(1+z')$, its value now justified in the comment; merged hand-overs are recorded in `metadata["partition"]["skipped"]`; tested at $z_{\rm resp}=0$ exactly, where the retired ratio guard divided by zero) |
| §4.1 | UNVERIFIED | continuity of $G$ at `crossover_z` | 12 | ✅ (**closed, no step**: 40 of the 62 `mixed` policies of the live run evaluated, `\|G_num−G_WKB\|/max` median **7.4e-08**, worst **4.0e-06**; verification document §5.5) |
| §4.2 | UNVERIFIED | reachability of A6 | 12 | ✅ (**closed, affirmative**: 1 of 462 policy rows is quality `minimal`, so A6 was a live defect, not a dead branch. Also 7 of 462 are type `fail`/`incomplete` — log 12 observation 1; verification document §5.5) |
| §4.3 | UNVERIFIED | whether `has_WKB_violation` modes should be rejected | 12 (measure only) | ✅ (**moot in this configuration**: the flag is set on 0 of 7 `TkWKBIntegration` and 0 of 5488 `GkWKBIntegration` rows, so no comparison past a violation point was possible and no policy decision is forced. `T_WKB` vs `analytic_T_rad` on the rows that exist: median 7.1e-05–1.3e-03 of envelope, worst 5.8e-02; verification document §5.5) |
| §4.4 | UNVERIFIED | A7 end bias on a real GenericEOS run | 12 | ✅ (**closed**: on a real `QCD_Cosmology` background over z ∈ [0.1, 1.0168e13], every end/interior ratio is inside prompt 03's 10× criterion — worst 8.45, and ≤ 0.76 with the most accurate finite-difference reference — against 3.0e-01/3.8e-01 before the fix. A1 also confirmed in stored data: `wPerturbations` is bit-identical to the Λ-free form; verification document §5.5) |
| §6 | spec edits | close spec 02 Q9, record spec 04 Q7 convention, annotate spec 01 R16/Q4 | 11 | ✅ (three "Audit note (2026-09), not author sign-off" bullets added to specs 01/02/04 §0 blocks, plus a new §8 Disposition table in the audit document mapping every A/B finding to its commit) |

**Out of scope (do not schedule):** Tier 2 LG output from `QuadSourceIntegral`; `OneLoopIntegral`;
`csSquared(z)`; `z_response` averaging. See `README.md` §1.1.

---

## 3. Active and unresolved issues

- **[03-derivative-pad-clamp-on-coarse-grids]** *(opened by prompt 03, 2026-09-08)* — the padded
  fit grid `compute_background` now uses for spline-derived background derivatives clamps its
  low-end padding so that `1+z` never drops below `0.9*(1+z_min)`, because the `GenericEOS`/QCD
  models can only be evaluated down to `z ≈ -0.19` (their `T(z)` spline range). On `main.py`'s grid
  (100 samples per decade) the clamp does not bind and every end-point relative error is within
  2.4x the interior median. On a grid of 50 samples per decade it does bind, the effective padding
  falls to ~2.5 grid spacings, and the end/interior ratios rise to 329 (ε) and 73 (w″) — still 3-7
  orders of magnitude better than before the fix in absolute terms (ε″ 6.0e-08 at the z=0.1 end
  against 3.0e-01 before). **Impact:** anyone who reduces `source_samples_log10z` below ~100, and
  prompt 12 if it verifies A7 on a coarser grid than the production one. **Next step:** nothing is
  required at the shipped resolution. If a coarser grid is ever wanted, either raise
  `DERIVATIVE_FIT_REFINE` (the clamp is on the *padding* only, so refinement is unaffected) or
  extend the GenericEOS `T(z)` spline below `DEFAULT_MIN_TEMPERATURE_Z_REDSHIFT = -0.2` and relax
  `DERIVATIVE_FIT_PAD_FLOOR`.

- **[05-numeric-region-is-now-the-accuracy-floor]** *(opened by prompt 05, 2026-09-08; interpretation partially superseded by `docs/lg-phase-and-handover-followup-2026-09.md` — the residual is mostly a spline end-interval effect at the hand-over, and the LG phase-spline error grows linearly with $x$)* — with
  the new `TkSourceFunctions`, the Liouville-Green branch of $T_k$ reproduces an exact
  oscillation to 6.1e-06 of the local envelope on `main.py`'s 100-per-log10(1+z) grid (all of it
  phase-spline fit error, falling as $\Delta^4$ to 3.0e-08 at 300/decade, and bounded by the
  ~125-cycle chunk range rather than by the total cycle count). The *numeric* branch on the same
  grid gives 7.4e-06 in $T$ and 2.7e-04 in $dT/dz$ between grid points at 3.5 e-folds
  sub-horizon — one to two orders worse, and unimprovable without a denser grid, since the
  numeric branch is by construction a spline through stored samples. **Impact:** prompt 06 (the
  numeric region should be kept as short as LG validity allows, because its lower end is its
  worst point), prompt 08's error budget, and prompt 12's tolerances. Also: comparing the LG
  branch against `scipy.special.jv` rather than against `bessel_phase`'s own $m\sin\vartheta$
  saturates at 2.0e-06 under refinement — that is `bessel_phase`'s phase-function error, out of
  scope here (README §5 item 8). **Next step:** nothing required at the shipped resolution;
  raising `source_samples_per_log10z` is the only lever, and it costs the numeric branch alone.
  **Narrowed by prompt 12 (2026-09-09):** measured on real `TkWKBValue` rows, the LG branch is
  *worse* than this fixture suggested at production $x$ — `T_WKB` against the exact
  `analytic_T_rad` is a median 7.1e-05 to 1.3e-03 of envelope per mode (worst 5.8e-02), because the
  production phase spline covers $x$ up to $2.7\times10^5$ with a few hundred samples and its fit
  error grows linearly with $x$. See `docs/source-remediation-verification.md` §5.5 and
  `[12-handover-clamp-error-in-production]`.
  **Assigned (2026-09-10):** the hand-over campaign, with `[08-handover-clamp-error]`, `[12-handover-clamp-error-in-production]` and `[12-phase-spline-error-grows-with-x]`. These are all the same seam and must be attacked together. (*2026-09-10, later the same day:* `[12-phase-spline-error-grows-with-x]` was reassigned to `prompts/GkTk-remedial/` — see its own entry — since the re-spline term is fixed on the consumer side without moving the hand-over; the other two remain here.)
  **Narrowed 2026-10-25 by `prompts/handover` prompt 12 (board item B1): the $T_k$ hand-over part
  is gone, and the entry stays open for the rest.** The numeric grid no longer *ends* at the
  hand-over. `TkSourceFunctions`' numeric spline now runs `HANDOVER_OVERLAP_NODES = 2` nodes past
  the switch node, the point below which the Liouville–Green branch is used. So the interval the
  numeric branch is evaluated on is no longer its spline's end interval. On this entry's own
  measure, `TestNumericRegion.test_reproduces_exact_solution` between grid points, the numeric
  branch moves:
  - at $w=1/3$, from 7.4e-06 to **8.6e-07** in $T$ and from 2.7e-04 to **6.5e-05** in $dT/dz$;
  - at $w=0.2$, from 1.3e-06 to **1.6e-07** and from 2.7e-04 to **3.2e-05**.

  Source: [`docs/handover/HANDOVER-B1.md`](../../docs/handover/HANDOVER-B1.md) §4. **What stays
  open is not the $T_k$ hand-over:**
  - the numeric branch's interior floor: it is still a spline through stored samples, and
    `source_samples_per_log10z` is still the only lever;
  - the Liouville–Green side, which B1 did not change: its row still begins at the switch node, and
    B1 measured nothing there beyond the continuity record;
  - the production-$x$ note above, which is `[12-phase-spline-error-grows-with-x]`'s.
  **Narrowed 2026-10-27 by `prompts/handover` prompt 13 (board item B2): measured as a term of the
  seam's residue, on the realistic fixture at 100 per decade.** The numeric $T$ branch (`T.T`,
  `T.dT_dz`, read in the Levin sub-intervals where that $T$ is smooth, with $T = 1$ above its
  grid) contributes $A_{\rm Tnum} = B_{\rm Tnum}$ in $N$:
  - `together`: $-4.9\times10^{-5}$ to $+1.37\times10^{-4}$, 1.2–9% of the residue;
  - `T-first`: $+1.0\times10^{-6}$ to $+8.2\times10^{-6}$, opposite in sign to the source-spline
    term;
  - `q-smooth`, where $T_q$ is smooth everywhere: $-1.43\times10^{-4}$ to $+3.7\times10^{-5}$,
    largely cancelled by the Liouville–Green term.

  The lever is still `source_samples_per_log10z`
  ([`docs/handover/SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §4.2).
  **Narrowed 2026-12-18 by `prompts/handover` prompt 25: re-measured on production's repaired
  producers, where the Liouville–Green term no longer offsets it.** The realistic fixture's WKB
  rows are now production's (`TkWKBIntegration`, `GkWKBIntegration`). The numeric $T$ samples are
  still exact, so this is the spline's error alone. $A_{\rm Tnum} = B_{\rm Tnum}$ at every rung, in
  $N$:
  - `together`: $-4.9\times10^{-5}$ to $+1.373\times10^{-4}$, 0.012–0.093 of the residue $D$;
  - `T-first`: $+9.8\times10^{-7}$ to $+8.2\times10^{-6}$, $-0.126$ to $-0.106$ of $D$, against
    the source-spline term;
  - `q-smooth`: $-1.432\times10^{-4}$ to $+3.72\times10^{-5}$, **0.9985–1.0001 of $D$**. B2's
    Liouville–Green term cancelled much of it; now nothing does, and `Tnum` bounds $D$ there at
    every rung.

  Its values are unchanged from B2's to the printed figures. What moved is that it now stands
  alone beside `f` ([`docs/handover/SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §8.2).
  **Left to `handover` prompt 28**, which trades it against depth and grid density.
  **Narrowed 2026-12-20 by `prompts/handover` prompt 28: the numeric $T$'s error falls with the
  stop's depth** ([`docs/handover/T-STOP-DEPTH.md`](../../docs/handover/T-STOP-DEPTH.md) Q3, Q5 and
  §3; `t-stop-depth/out/tables_partA.md` A.2, `tables_partB.md` B.1–B.3).
  - **Part A, on production's grid:** the consumer's spline of $T$, as a fraction of the envelope,
    is $2.0$–$4.8\times10^{-5}$ (LambdaCDM) and $2.7\times10^{-6}$–$6.7\times10^{-5}$ (QCD) at
    today's stop. At the minimum #1 it is $2.9$–$9.0\times10^{-7}$ and
    $1.7\times10^{-8}$–$8.8\times10^{-7}$. The solver's own error does not depend on the stop.
  - **Part B, on 25's fixture:** $|A_{\rm Tnum}|$ in $N$ goes from today's depth ($N = 3.5$) to
    $N = 2.25$:

    | shape | $b = 0$, $N = 3.5$ | $b = 0$, $N = 2.25$ | $b = 0.2$, $N = 3.5$ | $b = 0.2$, $N = 2.25$ |
    |---|---|---|---|---|
    | `together` | $1.9\times10^{-6}$–$1.4\times10^{-4}$ | $3.4$–$6.2\times10^{-8}$ | $6.9$–$9.7\times10^{-6}$ | $1.9\times10^{-9}$–$1.0\times10^{-8}$ |
    | `T-first` | $9.8\times10^{-7}$–$8.2\times10^{-6}$ | $3.0\times10^{-9}$–$7.4\times10^{-8}$ | $3.4$–$6.4\times10^{-7}$ | $2.2$–$8.5\times10^{-9}$ |
    | `q-smooth` | $1.3\times10^{-5}$–$1.4\times10^{-4}$ | $7.1\times10^{-7}$–$3.1\times10^{-6}$ | $1.0\times10^{-5}$–$7.8\times10^{-5}$ | $1.0$–$3.8\times10^{-6}$ |

    `Tnum` bounds $D$ on `q-smooth` at every depth.
  - **What stays open:** the numeric branch's interior floor, and where the hand-over is placed.
  **Assigned (2026-12-20):** `prompts/handover` prompt 30, which owns the remedy of the user's
  decision D9 (`handover` README §7): option (d) now, the stop at the minimum #1, which needs
  `find_phase_extremum` to return a minimum. D9 also widens the remedy from choosing among
  extrema to a measured optimisation of where the hand-over happens, balancing the solver's and
  the representation's fidelity on both sides, for $T$ and $G$ alike. `handover`'s sequence from
  prompt 29 is to be replanned, and that may move this entry to another prompt.
  **Narrowed 2026-12-22 by `prompts/handover` prompt 28a: the numeric $T$'s error keeps falling above
  $z_{e2}$, to a floor** ([`docs/handover/T-HAND-OVER-PLACE.md`](../../docs/handover/T-HAND-OVER-PLACE.md) Q3, Q5
  and §1). The consumer's $T$, per envelope, medians over $k$:

  | | today's stop | minimum #1 | $N = 1.5$ | $N = 1$ |
  |---|---|---|---|---|
  | LambdaCDM | $4.50\times10^{-5}$ | $7.35\times10^{-7}$ | $9.48\times10^{-9}$ | $7.42\times10^{-10}$ |
  | QCD | $3.35\times10^{-5}$ | $4.51\times10^{-7}$ | $1.23\times10^{-8}$ | $7.38\times10^{-9}$ |

  - On QCD the consumer's $dT/dz$ stops falling at about $10^{-6}$, beside the discontinuity
    (`[28a-the-numerical-side-has-a-floor-at-qcds-discontinuity]`, on `handover`'s board).
  - On LambdaCDM the numerical region is no longer the floor at $N \le 1.25$: the representation's $dT/dz$ is.
  - **What stays open:** the remedy. The place is provisionally $N = 1.5$ on both models (`handover` README §7
    **D10**, which supersedes D9's (d)). The grid's density is the other lever: refining by two divides this
    error by about 15 at today's stop. **Still assigned to `handover` prompt 30.**

- **[06-source-spline-residual-vs-handover]** *(opened by prompt 06, 2026-09-08)* — with the
  grid now truncated at the both-numeric hand-over, the spline of $f$ inside that region is
  accurate to **4.5e-04 of the local oscillation envelope** at the realistic hand-over, and
  degrades to $O(1)$ if the hand-over is allowed to fall to the bottom of `main.py`'s search
  window. Measured on the exact analytic radiation source, $q=r=k$, 100 samples per
  log10 z, region from 5 e-folds super-horizon down to the stated hand-over, error
  normalised to the local envelope (the `QS_03_spline_error.py` measure). In radiation with
  $a_0$ absorbed, $x = k c_s a_0\eta = e^N/\sqrt3$ at $N$ e-folds inside the horizon,
  independently of $k$:

  | hand-over | $x$ | cycles of $f$ | max err / envelope |
  |---|---|---|---|
  | `z_exit_subh_e3` (where `find_phase_minimum` normally stops) | 11.6 | 3.7 | **4.493e-04** |
  | `z_exit_subh_e6` (window bottom) | 232.9 | 74.1 | 1.220e+00 |
  | `0.85 · z_exit_subh_e6` (latest possible) | 272.1 | 86.6 | 1.129e+00 |

  $f$ is quadratic in $T$ and so oscillates at *twice* the transfer-function phase, halving
  the nodes per half-cycle; that is why this is one to two orders worse than either
  `TkSourceFunctions` branch (6.1e-06 LG, 7.4e-06 numeric — issue
  `[05-numeric-region-is-now-the-accuracy-floor]`). **Impact:** the all-smooth region, not the
  oscillatory one, is now the dominant term in prompt 08's error budget; do not set a
  tolerance there below ~1e-3, and prompt 12 should not read a residual of this size as a
  physics defect. **Next step:** nothing at the shipped settings. If tighter agreement is ever
  wanted the knobs are the `mode="stop"` search window
  (`TkNumericIntegration.py:130-131`, `z_exit_subh_e3`/`z_exit_subh_e6`) — a hand-over closer
  to horizon crossing shortens the oscillatory part of the smooth region — or
  `source_samples_per_log10z`. Neither was touched here.
  **Narrowed by prompt 12 (2026-09-09):** measured on 12 real `QuadSource` rows, the residual at
  log-midpoints in the lowest quarter of the region is **1.4e-05 to 1.4e-04** of envelope (node
  residual 9.6e-06 to 1.3e-04), i.e. the realistic hand-over is nearer the first row of the table
  above than the last, and the spline is not the limiting error inside the both-numeric region.
  See `docs/source-remediation-verification.md` §5.7.
  **Assigned (2026-09-10):** the hand-over campaign, with `[08-handover-clamp-error]`, `[12-handover-clamp-error-in-production]` and `[12-phase-spline-error-grows-with-x]`. These are all the same seam and must be attacked together. (*2026-09-10, later the same day:* `[12-phase-spline-error-grows-with-x]` was reassigned to `prompts/GkTk-remedial/` — see its own entry — since the re-spline term is fixed on the consumer side without moving the hand-over; the other two remain here.)
  **Narrowed 2026-10-25 by `prompts/handover` prompt 12 (board item B1): the source spline no
  longer ends at the hand-over.** `QuadSource` now stores $f$ down to the earlier switch node and
  `HANDOVER_OVERLAP_NODES = 2` nodes below it, so the spline is not evaluated in an end interval at
  the seam. On rehearsal R8 each production-shaped `QuadSource` row gained exactly 3 nodes, with
  the values at the old nodes bit-identical. On A2's realistic fixture at $x_{\rm resp}=980$ that
  end interval was a large part of what A2 called the representation term. The source overlap
  alone moves $N+9/8$ by +5.1e-03 (`together`) and −3.6e-04 (T-first), and not at all in `q-smooth`,
  whose all-smooth sub-interval ends above the $T$ seam
  ([`docs/handover/HANDOVER-B1.md`](../../docs/handover/HANDOVER-B1.md) §2.2). **What stays open:**
  $f$ still oscillates at twice the transfer-function phase, so the interior residual above (1.4e-05
  to 1.4e-04 of envelope on real rows) and its growth to $O(1)$ for a hand-over at the bottom of the
  search window are unchanged. `together`'s 3.5e-03 after B1, larger than A2's representation term
  there, is not attributed; that is `handover` B2's.
  **Narrowed 2026-10-27 by `prompts/handover` prompt 13 (board item B2): the interior residual is
  attributed, and it is the largest term.** On the realistic fixture at 100 per decade (production's
  $G$ and $T$ constructions, production's seam), the spline of $f$ on the all-smooth sub-interval
  contributes $A_f = B_f$ (additive at every rung):
  - **`together`:** 0.88–1.02 of the seam's residue, $7.7\times10^{-5}$ to $3.4\times10^{-3}$ in $N$.
    `together`'s $+3.623\times10^{-3}$ at $x_{\rm resp}=980$ is **93% this term**, so it is now
    attributed;
  - **`T-first`:** 1.22–1.26 of the residue, $1.0\times10^{-5}$ to $7.4\times10^{-5}$;
  - **`q-smooth`:** $\le2.4\times10^{-8}$, because its all-smooth sub-interval ends above the $T$ seam.

  This is the interior residual this entry records, integrated: B1 removed the end interval.
  **What stays open:** the remedy (a denser source grid, or E1/E2's depth), and the size on
  production's curvature-criterion grid, which this fixture does not have
  ([`docs/handover/SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §4.1).
  **Narrowed 2026-12-18 by `prompts/handover` prompt 25: on production's repaired producers it is
  the residue.** With the realistic fixture's WKB rows production's, $A_f = B_f$ at every rung, in
  $N$:
  - **`together`:** 0.907–0.988 of $D$, from $-1.049\times10^{-3}$ to $+3.375\times10^{-3}$. At
    $x_{\rm resp}=980$ it is **96.1 %** of $D = +3.512\times10^{-3}$;
  - **`T-first`:** 1.106–1.126 of $D$, $-7.4\times10^{-5}$ to $-1.0\times10^{-5}$;
  - **`q-smooth`:** at most $2.4\times10^{-8}$ (0.0015 of $D$).

  `f` bounds $D$ on `together` and `T-first` at every rung. B2's Liouville–Green term beside it is
  gone, so `together`'s residue at 980 fell by B2's `TLG`, $1.1\times10^{-4}$, to two figures
  ([`docs/handover/SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §8.2–§8.3).
  **Left to `handover` prompt 28**, which trades it against depth and grid density.
  **Narrowed 2026-12-20 by `prompts/handover` prompt 28: the source spline's error falls with the
  stop's depth, faster than $x_T^4$** ([`docs/handover/T-STOP-DEPTH.md`](../../docs/handover/T-STOP-DEPTH.md)
  Q2, Q5 and §3; `t-stop-depth/out/tables_partA.md` A.2, `tables_partB.md` B.1–B.3 and B.6).
  - **Part A, on production's grid:** the worst error of $f$'s spline per envelope is
    $2.27$–$3.47\times10^{-4}$ (LambdaCDM) and $1.56\times10^{-5}$–$4.38\times10^{-4}$ (QCD) at today's
    stop, the maximum #4. At the minimum #1 it is $1.25$–$2.57\times10^{-6}$ and
    $1.37\times10^{-6}$–$7.20\times10^{-5}$. On LambdaCDM it scales as $x_T^{5.1}$ between the maxima.
  - **Part B, on 25's fixture:** $|A_f|$ in $N$ goes from today's depth ($N = 3.5$) to $N = 2.25$:
    - `together`: from $7.7\times10^{-5}$–$3.4\times10^{-3}$ to $4.5\times10^{-8}$–$6.8\times10^{-6}$ at
      $b = 0$, and from $5.5\times10^{-6}$–$3.2\times10^{-5}$ to $2.9$–$3.4\times10^{-7}$ at $b = 0.2$;
    - `T-first`: from $1.0\times10^{-5}$–$7.4\times10^{-5}$ to $7.3\times10^{-8}$–$9.3\times10^{-7}$ at
      $b = 0$;
    - `q-smooth`: flat in depth, at most $2.4\times10^{-8}$
      (`[28-q-smooths-f-term-does-not-move-with-the-t-depth]`).

    `f` bounds $D$ on `together` and `T-first` at most depths. At $N = 2.25$, `together` 980's $|D|$ is
    $6.8\times10^{-6}$, against $3.5\times10^{-3}$ at 3.5.
  - **What stays open:** where the hand-over is placed, and the source grid's density.
  **Assigned (2026-12-20):** `prompts/handover` prompt 30, which owns the remedy of the user's
  decision D9 (`handover` README §7): option (d) now, the stop at the minimum #1, which needs
  `find_phase_extremum` to return a minimum. D9 also widens the remedy from choosing among
  extrema to a measured optimisation of where the hand-over happens, balancing the solver's and
  the representation's fidelity on both sides, for $T$ and $G$ alike. `handover`'s sequence from
  prompt 29 is to be replanned, and that may move this entry to another prompt.
  **Narrowed 2026-12-22 by `prompts/handover` prompt 28a: $f$'s spline falls to a floor on production's grid,
  and stops bounding $D$ on the fixture** ([`docs/handover/T-HAND-OVER-PLACE.md`](../../docs/handover/T-HAND-OVER-PLACE.md)
  Q3, Q6, §1 and §2).
  - **Production's grid**, medians at today's stop, the minimum #1 and $N = 1.5$: $2.52\times10^{-4}$,
    $2.34\times10^{-6}$ and $5.75\times10^{-8}$ on LambdaCDM, with a floor of $1.91\times10^{-8}$; $2.25\times10^{-4}$,
    $1.66\times10^{-5}$ and $1.24\times10^{-5}$ on QCD, where the discontinuity sets it
    (`[28a-the-numerical-side-has-a-floor-at-qcds-discontinuity]`, on `handover`'s board).
  - **The fixture:** `f` bounds $|D|$ at 11 of 16 rungs at $N = 2.25$, at both $b$, and at none at $N \le 0.75$.
  - **What stays open:** the remedy, as `[05-numeric-region-is-now-the-accuracy-floor]`: the place is
    provisionally $N = 1.5$ (`handover` README §7 **D10**). **Still assigned to `handover` prompt 30.**

- **[12-phase-spline-error-grows-with-x]** *(measured in `docs/lg-phase-and-handover-followup-2026-09.md`
  §2, 2026-09-08; measured on real rows by prompt 12, 2026-09-09; **split out into its own issue
  2026-09-10** — it was buried in `[05-numeric-region-is-now-the-accuracy-floor]`'s "Narrowed by
  prompt 12" note, where it was easy to read as a closed floor)* — **the largest unquantified
  accuracy term in the chain, and the only one whose size at the shipped configuration has not
  been measured.**

  A phase stored as `(theta_div_2pi, theta_mod_2pi)` on a $\log(1+z)$ grid and re-splined by the
  consumer has an interpolation error that **grows linearly with the accumulated phase $x$**. With
  $u=\log(1+z)$ and $x=kc_sa_0\eta$, $d\theta/du\simeq x$ in radiation, so every derivative of
  $\theta(u)$ is $O(x)$ and the cubic-spline error is $\simeq h^4x/384$. Confirmed in both scalings
  (followup §2.2): 6.9e-07 rad at $x=10^3$ and 6.2e-06 at $x=10^4$ against a prediction of 7.3e-07
  and 7.3e-06, and $\times81$ smaller at 300 per decade. The last interval is a further order worse
  (6.1e-06 and 6.0e-05) — that end effect is `[05-numeric-region-is-now-the-accuracy-floor]`.

  **Prompt 05's contrary claim is wrong and is superseded here.** Log 05 states the floor is set by
  `phase_spline`'s ~125-cycle chunk range rather than by the total cycle count. Chunking protects
  *floating-point precision*, not interpolation error, so it does not bound this at all.

  **Where it bites** (followup §2.3): the `TkSourceFunctions` WKB region; the identically
  constructed `GkSourcePolicyData._create_functions` phase spline (`:657-671`), which every
  `QuadSourceIntegral` region evaluating $G$ inherits; and the Levin phase input, since the phase
  groups $\theta_G\pm\theta_q\pm\theta_r$ are sums of three such splines. **Not** the production
  phase *solve* — `WKB_phase_function.stage_2_evolution` integrates $Q$ with
  $\theta=\theta_{\rm init}+\omega_{\rm init}(1+u)Q$ precisely to avoid accumulating error in a
  large $\theta$; the accuracy is lost afterwards, in the store-and-re-spline round trip.

  **Why it is not closed as a floor.** The two measurements above stop at $x=10^4$ (the fixture's
  $k$ puts $x=10^5$ below $z=0$). Prompt 12 reached $x\approx2.7\times10^5$ on real `TkWKBValue`
  rows and found `T_WKB` against the exact `analytic_T_rad` at a median 7.1e-05–1.3e-03 of envelope
  per mode, worst 5.8e-02. Extrapolating $h^4x/384$ to the **shipped** configuration
  ($x\sim1.4\times10^7$ at `z_end` for the largest $k$, audit QS-5) gives $\sim10^{-2}$ rad, i.e.
  $\sim1\%$ of envelope in $\sin\theta$ — followup §0 item 2 marks that an *inference*. And the
  campaign's own live verification cannot bound it: **run A's largest $x$ was 4.63e+05**, because
  it used `zend = 1e7` rather than the production `0.1` (verification document §4.1, §6 item 1).
  Production therefore reaches ~30x further in $x$ than anything measured end to end.

  **Impact:** every stored `total` sub-horizon, entangled with
  `[12-handover-clamp-error-in-production]` — prompt 12 could not separate the two by measurement
  alone at these $x$, and says so. Also every test tolerance in prompts 05/07/08 that cites 6e-6:
  the right figure is $h^4x/384$ at the relevant $x$.
  **Next step:** the hand-over campaign, alongside `[08-handover-clamp-error]` — the two must be
  attacked together because they cannot be separated by measurement. The levers are the stored
  representation (store $\theta$ at higher density, or store enough to reconstruct it without a
  cubic fit) rather than anything in `QuadSourceIntegral`. Note the oracle ceiling as well:
  `bessel_phase` itself is good to ~$x\times10^{-8}$ in phase (followup §2.4), so no fixture-based
  test can assert better than that sub-horizon.
  **Assigned (2026-09-10):** to the **Gk/Tk WKB phase remedial campaign**
  (`prompts/GkTk-remedial/`, mechanism M14, prompts 09 and 10), which replaces the store-and-re-spline
  round trip by evaluating the leading term $k\,\Delta\tau$ from a per-model conformal-time table and
  splining only the small residual — the "store enough to reconstruct it without a cubic fit" lever
  named above. Reassigned from the hand-over campaign because that campaign's planning (review
  §13.2, §13.3) showed the term is separable after all: it is fixed on the consumer side without
  moving the hand-over. The clamp error `[12-handover-clamp-error-in-production]` stays with the
  hand-over campaign.
  **Narrowed by `prompts/handover` prompt 02 (2026-09-20) — the first end-to-end measurement of
  this term in `total`, and it is flat rather than linear.** This entry's "Why it is not closed as
  a floor" says the two direct measurements stop at $x = 10^4$ and that production reaches ~30×
  further than anything measured end to end. Prompt 02 measured the whole representation floor as
  it reaches `total` — realistic flavour minus exact flavour at fixed seam, scored against
  Kohri–Terada eq. (22) and the head at 50 digits — on three shapes with $x = k\tau$ from
  $1.4\times10^2$ to $1.6\times10^8$. **It is 4.08e-05 to 2.68e-03 and does not grow:** fitted
  slopes of $\log|\text{term}|$ against $\log x$ are **−0.06, −0.15, −0.12**, where $h^4x/384$
  rises by a factor of $10^5$ over the same ladder. At the bottom rung the measured term is 3700×
  *larger* than $h^4x/384$; at the top it is 250× *smaller*. **The prediction this entry is built
  on is therefore not what reaches `total` any more, and the reason is this entry's own assigned
  remedy working:** `TkSourceFunctions` stopped re-splining the growing phase when `GkTk-remedial`
  prompt 10 replaced the round trip with a `PrimitivePhase`, so the transfer-function sector no
  longer carries the term. This is the first confirmation of that fix in `total` rather than in
  $\theta$. **One caveat, and it is why this is a narrowing and not a closure:** the fixture's
  *Green's-function* phase is still a raw `phase_spline`, one campaign behind production's
  `_build_phase` — `prompts/handover` `[02-realistic-fixture-Gk-phase-is-the-superseded-construction]`
  — so the figures above are an **upper bound** for $G$, carrying a term production has already
  removed, and a clean measurement of the $G$ sector needs that fixture rebuilt first. Measurement:
  [`docs/handover/REALISTIC-LARGE-X.md`](../../docs/handover/REALISTIC-LARGE-X.md) §5.

- **[10-levin-wholesale-cc-fallback]** *(opened by prompt 10, 2026-09-09)* — the user's decision on
  `[08-levin-fallback-cost-ratio]` (now §4) accepts prompt 08 §6's cost here and asks for the fix
  in the Levin driver instead: *"make the Levin integrator more intelligent about choosing a
  fallback, so that it routes the integrand [to] the Clenshaw–Curtis wholesale at the outset,
  rather than finding that adaptive Levin needs many bisections which end up in Clenshaw–Curtis
  anyway."* The measurement supports this reading — 2.65–3.56× the wall-clock for only 1.00–1.44×
  the integrand evaluations, i.e. per-region overhead across the 20–28 Clenshaw–Curtis regions the
  driver's own total-variation gate produced, not wasted integrand work. The lever is
  `AdaptiveLevin/levin_quadrature.py` (log 08 observation 3: a coarser first bisection, or plain
  adaptive quadrature when the *whole* call's phase span is below a few $2\pi$), which README §1.1
  and §5 item 8 place outside this campaign. **Impact:** a wall-clock factor ≲3.6× on the weakly
  oscillatory sub-intervals only (a few cycles of $\theta_G$ with both $T$ smooth); no accuracy or
  stored-number consequence, so it does not block prompt 12 — but prompt 12's timings will include
  it. **Next step:** a campaign allowed to edit `AdaptiveLevin/`. Nothing in
  `QuadSourceIntegral`/`QuadSourcePolicy` should be changed for it: a threshold there would
  re-decide from $\theta_G$ alone what the driver decides from the composed phase, which is defect
  A4 in weaker form.
  **Assigned (2026-09-10):** the campaign that improves how `AdaptiveLevin` chooses its
  Clenshaw-Curtis fallback. Nothing in this repository's source-integral layer should change
  for it.

- **[09-abserr-is-a-quadrature-bound]** *(opened by prompt 09, 2026-09-09)* — the new
  `total_abserr` column is the linear sum of the sub-intervals' quadrature error estimates
  (scipy's, and the Levin driver's), and that is **all** it is: it measures 1.3e-11 to 1.5e-7 of
  `|total|` on the 36 acceptance fixtures, while `|total − analytic_rad|` is 1e0–1.6e4 times
  larger with exact ingredients (there the limit is `analytic_rad`'s own phase/modulus spline
  floor, audit QI-1/QI-11) and up to 4.4e4 times larger with realistic ones (the QuadSource
  spline of $f$, the LG closed forms, and above all the hand-over clamp of
  `[08-handover-clamp-error]`). The bound *is* correct for what it claims: re-running each exact
  case at `rtol = 1e-11` moves `total` by at most 0.65 of the two runs' summed bounds.
  Relatedly, **`total_converged` is `False` on 14 of the 36 fixtures** — all realistic — because
  the Levin driver cannot reach `rtol = 1e-8` against a re-splined phase; none is phase-limited.
  **Impact:** prompt 12 must add the board's representation floors to `total_abserr` before
  judging any residual, and must not read `total_converged = False` as a failure or a physics
  defect; anyone querying the column should know it excludes representation error.
  **Next step:** nothing for this campaign. A meaningful *total* error would need the
  representation error propagated (the hand-over clamp first — `[08-handover-clamp-error]`
  option (c) is the cheap one), which is upstream of this module.

- **[12-atol-too-loose-for-the-source-integral]** *(opened by prompt 12, 2026-09-09)* — the
  quantity the quadrature's `atol` is compared against is `total/(1 + z_response)`, and on the live
  run that has median **3.6e-26**, p25 9.8e-30, max 7.3e-21: **1044 of 1813 completed work items
  (58 %) have a raw integral smaller than `DEFAULT_QUADRATURE_ATOL = 1e-25`**, so their tolerance
  is satisfied before any work is done. Consequences measured: `total_abserr` exceeds `|total|` on
  276 rows (15 %); tightening `rtol` alone from 1e-8 to 1e-11 leaves **all 159** re-run values
  *bit-identical*, because `atol` binds; tightening `atol` to 1e-32 (with `rtol = 1e-10`) leaves
  `total` unchanged to 2.4e-08 at z = 8.4e11 but moves it by a median 1.7e-04 (max 1.9) at
  z = 3.0e10, and there halves the residual against `analytic_rad` from 1.53e-03 to 7.6e-04. So at
  pipeline tolerances the source integral is *absolute*-tolerance limited over most of the
  production (k,q,r,z) range, and `atol_serial` does not describe a converged calculation.
  **Impact:** anyone reading `total`, `total_abserr` or `total_converged` sub-horizon; and the
  accuracy of every stored `total` at low z_response. **Next step:** the user's choice among
  scaling `atol` with the integrand's own magnitude, making the source integral `rtol`-only, or
  simply lowering `DEFAULT_QUADRATURE_ATOL` for this stage — all production changes, none of them
  in prompt 12's scope. See `docs/source-remediation-verification.md` §5.4.

  > **Narrowed 2026-09-18 by `prompts/tolerance-convergence` prompt 06 (board item T11); the entry
  > above is not rewritten and its live-run figures stand.** Two things have happened since it was
  > opened, and the second is new.
  >
  > **(i) The third of the three options was taken.** `DEFAULT_QUADRATURE_ATOL` has read **`1e-32`**
  > since this campaign's own prompt 12, and the primary record is the comment at
  > `config/defaults.py:160-165`: *"was 1e-25; tightened per … 1e-32 is the exact value the
  > source-remediation campaign measured (log 12) as halving the residual against the analytic
  > oracle at an unconverged test point."* So "lowering `DEFAULT_QUADRATURE_ATOL` for this stage"
  > was chosen and shipped, and the index row's `1e-25` was seven decades stale.
  >
  > **(ii) The regime has inverted, and `atol` no longer binds anywhere that was measured.**
  > `docs/tolerance-convergence/QUADSOURCE-READONLY.md` §§4–6, offline on the two flavours of
  > `ComputeTargets/tests/test_quadsource_integral.py`, 18 cases: at `1e-32`, `atol` is inert over
  > **twenty-eight decades** and binds only at `1e-16` and looser, while `rtol` becomes the binding
  > half and moves the answer by about a decade per decade. **The consequence for this entry is that
  > its own `rtol` finding no longer transfers:** `1e-8 → 1e-11` was bit-identical on 159 live items
  > *because* `atol` bound at `1e-25`, and at `1e-32` the same three decades move `total` by a
  > factor of 274 on the fixture. That is a change of regime, not a correction — the live
  > measurement was right about the tree it was taken on.
  >
  > **What is not closed, and why.** Whether 58 % of *production* work items still meet their
  > tolerance before doing any work is a **live-run** question, and prompt 06 had no live run
  > (offline by decision, README §7 D11 of that campaign). The census, the regime mix and the
  > median/p25/max of `total/(1 + z_response)` above are untouched by anything measured there. What
  > prompt 06 adds is that the *accuracy* consequence is bounded: the representation floor the
  > realistic fixture carries dominates the quadrature error at the production pair by **×3.46e+04
  > to ×2.15e+11**, so under README §6.1 rule 4 the pair is `unchanged` and the quadrature tolerance
  > is not the limiting parameter of the source integral.
  >
  > **Next step, revised:** re-take the 58 % census on a live run at `atol = 1e-32` — it is the one
  > half of this entry that a fixture cannot answer. The production *decision* the entry asks for
  > has been made.

> Add an entry here whenever a prompt finishes with something unresolved: a verification step that
> could not be run, an assumption that could not be confirmed, a deviation that a later prompt has
> to work around, a measured cost that changes a later prompt's decision. Format:
>
> - **[NN-shortname]** *(opened by prompt NN, YYYY-MM-DD)* — description. **Impact:** who is
>   affected. **Next step:** what would close it.
>
> Move closed entries to §4 rather than deleting them.

---

## 4. Resolved issues

- **[07-lg-derivative-truncation-at-handover]** *(opened by prompt 07, 2026-09-08; **closed 2026-12-18** by `prompts/handover` prompt 25)* — the
  derivative pieces `TkSourceFunctions` supplies in closed form, `omega = sqrt(Tk_omegaEff_sq)`
  and the R23/R24 `dlnM_dz`, are the Liouville–Green frequency and amplitude derivative, and
  differ from the exact $d\theta/dz$ and $d\ln M/dz$ by the LG truncation, $O(x^{-4})$ relative
  (log 05 deviation 5 measured 8.5e-6 at $w=1/3$, 7.0e-5 at $w=0.2$ in $d\ln M/dz$ at the
  hand-over). Because $f$ is dominated by $DT_qDT_r$ sub-horizon, this is the accuracy floor of
  the *oscillatory* integrand $G f/H^2$ near the hand-over even when $M$ and $\theta$ are exact:
  **7.0e-6 ($w=1/3$) and 1.4e-4 ($w=0.2$) of the envelope** at $x\approx20$ on the production
  grid, falling to 3e-6 / 6.5e-6 for $x>100$, and grid-independent (6.3e-6 / 1.1e-4 at
  300/decade). Replacing only `omega` and `dlnM_dz` by exact values drops it to 1.5e-6, which is
  `bessel_phase`'s own floor. With the production-matched LG representation (amplitude and phase
  also LG-truncated) the numeric↔LG seam mismatch of one factor is 4e-5 / 1e-3 at grid nodes.
  **Impact:** prompt 08 — an exact-fixture comparison in the oscillatory regions cannot be
  asserted below ~5e-4, and a region-boundary consistency check at the hand-over should allow
  ~2e-3; prompt 12 — the same numbers are not physics defects. **Next step:** nothing for this
  campaign. The floor falls as $x^{-4}$, so a hand-over deeper inside the horizon (the
  `mode="stop"` search window, `TkNumericIntegration.py:130-131`) or the overlap of
  `docs/lg-phase-and-handover-followup-2026-09.md` §1.4 would reduce it; both are out of scope
  here.
  **Assigned (2026-09-10):** the hand-over campaign, with `[08-handover-clamp-error]`, `[12-handover-clamp-error-in-production]` and `[12-phase-spline-error-grows-with-x]`. These are all the same seam and must be attacked together. (*2026-09-10, later the same day:* `[12-phase-spline-error-grows-with-x]` was reassigned to `prompts/GkTk-remedial/` — see its own entry — since the re-spline term is fixed on the consumer side without moving the hand-over; the other two remain here.)
  **Narrowed 2026-10-27 by `prompts/handover` prompt 13 (board item B2): measured as a term of the
  seam's residue, on the realistic fixture at its fixed hand-over $x_T\approx19.1$.** `omega` and
  `dlnM_dz` (term `TLG`) contribute, in $N$:
  - `together`: $-3.3\times10^{-5}$ to $+1.1\times10^{-4}$ (3.1% of `together`'s residue at 980);
  - `T-first`: $+9.5\times10^{-7}$ to $+5.0\times10^{-6}$;
  - `q-smooth`: $-9.0\times10^{-5}$ to $+1.41\times10^{-4}$ add-one, against $-3.6\times10^{-5}$
    to $+5.2\times10^{-5}$ remove-one. There it largely cancels the numeric-$T$ term.

  Its per-term value depends on the Levin subdivision, through an interaction with $G$ and with
  the numeric $T$ (`handover`'s `[13-the-tlg-term-depends-on-the-levin-subdivision]`). Nothing
  here is a depth scan; that is `handover` E2's
  ([`docs/handover/SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §4.3, §4.6).
  **Closed 2026-12-18 by `prompts/handover` prompt 25 (its acceptance item 8).** The closed forms
  this entry records are gone: since `handover` prompt 22 `TkWKBIntegration` stores the exact
  $\omega$ and $d\ln M/dz$ from the exact-phase solve, and prompt 24 certified it at store level.
  Prompt 25 measured what is left **in $N$**, on the realistic fixture with production's
  producers. `omega` is in term `Tphase` and `dlnM_dz` in term `Tamp`. Both are below the levels
  fixed before the run in all 64 verdicts:
  - `Tphase` at most $2.9\times10^{-10}$ of the rung's scale, 0.0020 of its level;
  - `Tamp` at most $4.3\times10^{-11}$, 0.0026 of its level.

  At `together` 980 the two together are $4.1\times10^{-10}$ in $N$; B2's `TLG` was
  $+1.106\times10^{-4}$. The dependence on the Levin subdivision went with the mismatch (`handover`'s
  `[13-…]`, closed the same day) ([`docs/handover/SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §8.4).

- **[08-handover-clamp-error]** *(opened by prompt 08, 2026-09-09; **closed 2026-10-25** by
  `prompts/handover` prompt 12, board item B1 — the closure is the last paragraph of this entry)* — in production the WKB grid
  of each $T_k$ starts at the largest source-grid point *below* `z_init` (`main.py:695-697`;
  `TkWKBIntegration` stores no sample at `z_init`), so `TkSourceFunctions.WKB_region[0]` sits up
  to one grid step below `crossover_z` and no accessor of that factor is evaluable in between
  (§5 note 6). `QuadSourceIntegral` partitions at `crossover_z` and, as note 6 prescribes, clamps
  the LG accessors to `WKB_region[0]` across the gap (allowed up to
  `HANDOVER_CLAMP_MAX_GRID_STEPS = 1.5` mean grid steps; the gap is recorded in
  `metadata["partition"]`). Measured on the production-shaped fixture
  (`Fixture(drop_first_WKB_sample=True)`, $b=0$, $x_{\rm resp}=100$): a one-step gap
  (2.3e-2 in $\log(1+z)$) changes `total` by **5.1e-3** — at $x\approx19$ the held phase is
  wrong by up to 0.44 rad over the gap. The error scales as gap$^2$, so a uniformly distributed
  gap averages ~1/3 of this. **This is now the largest single error term in the chain**, an order
  of magnitude above the spline and LG floors (`[06-source-spline-residual-vs-handover]`,
  `[07-lg-derivative-truncation-at-handover]`). **Impact:** every production
  `QuadSourceIntegral`; prompt 12 must expect residuals of this size against `analytic_rad`
  and should report the recorded `clamp_gaps_log1pz`. **Next step:** the user's choice among
  (a) an LG sample at `z_init` (main.py / TkWKBIntegration — but `z_init` is not a stored
  `redshift`), (b) the overlap of `docs/lg-phase-and-handover-followup-2026-09.md` §1.4, or
  (c) a first-order Taylor extension of the LG phase and amplitude across the gap using the
  closed-form `omega`/`dlnM_dz` inside `QuadSourceIntegral`'s clamp adapter (estimated ~100×
  smaller error; log 08 deviation 2). None is in prompts 09–10's scope.
  **Confirmed and enlarged by prompt 12 (2026-09-09):** the gap is present on essentially every
  production row (median 1.2e-02, max 2.2e-02 in $\log(1+z)$) and costs one to two orders more
  than the 5.1e-03 measured here. Superseded for magnitude by
  `[12-handover-clamp-error-in-production]`; the three remedies above are unchanged and are now
  the campaign's main outstanding accuracy decision.
  **Narrowed by `prompts/handover` prompt 02 (2026-09-20), on that campaign's board and in
  [`docs/handover/REALISTIC-LARGE-X.md`](../../docs/handover/REALISTIC-LARGE-X.md):** the clamp
  term is now **separated from the representation floor it was entangled with**, scored against
  Kohri–Terada eq. (22) and the head at 50 digits, on a $2\times2\times$(shape $\times$
  $x_{\rm resp}$) factorial. The clamp term is **3.91e-03 to 9.12e-01** and the representation term
  **4.08e-05 to 2.68e-03** — a ratio of **11.6 to 1034**, which confirms the hand-over campaign
  README §2 (b)'s "two to four orders" with the low end widened to one order on the shape where the
  clamp is weakest. Two qualifications travel with the number. **(i) The gap measured is
  production's maximum, not its typical one:** it is 1.00 of the fixture's own WKB grid step and
  1.00 of the mean source-grid step, which is **1.92×** the production median of 1.2e-02 and
  **1.05×** the production maximum of 2.2e-02. On this entry's own gap$^2$ scaling a median-gap row
  would show $(1.2/2.30)^2 = 0.27$ of the figures above. **(ii) The clamp term is
  $x_{\rm resp}$-independent** (fitted slopes −0.07/+0.03/+0.03 over five decades), because the
  fixture pins the hand-over at $x_T = 19.1$ for every $k$ and the held phase is therefore
  0.44 rad at every rung — so these figures are one depth, not a depth scan. The three remedies are
  unchanged, and the measurement adds one fact about choosing between them: the $2\times2$ is
  **additive** (interaction ≤ 2.82e-05 of the clamp term), so removing the gap should recover the
  clamp term in full whichever representation it is applied to.
  **Closed 2026-10-25 by `prompts/handover` prompt 12 (board item B1), by remedy (b), the
  overlap.** The user decided `handover` README §7 D1 as (b), with the Liouville–Green
  initialisation kept at the phase extremum. The consumers now switch representation at the
  **switch node**, the largest source-grid node strictly below $z_{\rm init}$ and the
  Liouville–Green row's first sample, matched by redshift identity. They keep
  `HANDOVER_OVERLAP_NODES = 2` numeric nodes below it, in the $T_k$ numeric spline and in the stored
  `QuadSource` values (`ComputeTargets/handover.py`). Both representations are stored at the switch
  and overlap nodes, so there is no gap to bridge:
  - `HANDOVER_CLAMP_MAX_GRID_STEPS`, `_ClampedTk`, `_ClampedSource` and the clamp's helpers are
    removed;
  - every representation gets `_check_region_covers`, with no tolerance;
  - `metadata["partition"]` records `handover` ($z_{\rm init}$, $z_{\rm sw}$ and the continuity
    residuals at the shared nodes) in place of `clamp_gaps_log1pz` and `max_clamp_gap_log1pz`.

  No producer, grid or schema changed: the numeric samples below $z_{\rm init}$ were always stored.
  **Verified** offline by prompt 12 §4.2's tests (a)–(g), with both deliberate breakages caught
  (`ComputeTargets` 737 → 742). End to end on A2's realistic fixture at $x_{\rm resp}=980$, T-first
  gives $N+9/8 = -6.0\times10^{-5}$, against A2's $+3.4\times10^{-4}$ with the gap closed by hand
  and $-3.6\times10^{-3}$ clamped. **Rehearsal R8** on the Mac Studio
  (`handover-12-r8-reference-20261025T210551`, 2026-10-25), a production-shaped store built at B1's
  tree: all 864 `QuadSourceIntegral` rows carry `partition.handover` and none records a clamp.
  Its fingerprint, `1b332ffa…`, differs from R3's in `QuadSource` only, which the user ruled is
  what B1 should show. Measurement:
  [`docs/handover/HANDOVER-B1.md`](../../docs/handover/HANDOVER-B1.md);
  log: [`prompts/handover/logs/12-remove-the-tk-gap.md`](../handover/logs/12-remove-the-tk-gap.md).

- **[12-handover-clamp-error-in-production]** *(opened by prompt 12, 2026-09-09; supersedes the
  magnitude estimate in `[08-handover-clamp-error]`; **closed 2026-10-25** by `prompts/handover`
  prompt 12, board item B1 — the closure is the last paragraph of this entry)* — the hand-over clamp is present on
  essentially every production row, and it costs one to two orders of magnitude more than prompt
  08's single-factor fixture predicted. Measured gaps in $\log(1+z)$: `Tq` on 1666 sub-intervals
  and `Tr` on 1798, median **1.2e-02**, max **2.2e-02** (≈ 1.0 mean source-grid step, against the
  `HANDOVER_CLAMP_MAX_GRID_STEPS = 1.5` allowance); the `QuadSource` spline was clamped on 108.
  Effect on `total` vs `analytic_rad` at z_response = 7.63e09, where the oracle's own fixed-w phase
  deficit is a negligible 1.6e-4 rad: rows with **no** clamp gap agree to **6.2e-05**, rows with a
  gap give **6.6e-02 – 4.6e-01**, and by regime 0 / 2 / 3 oscillatory factors give 6.2e-05 /
  7.8e-03 / **2.7e-01** (the same ordering at z = 1.45e09). Log 08 measured 5.1e-03 for a
  one-grid-step gap on a fixture with one clamped factor and $x_{\rm resp}\le980$; production has
  two clamped factors and reaches $x_{\rm resp}\approx2.7\times10^5$. A third term is entangled
  with it: on real rows `T_WKB` differs from the exact `analytic_T_rad` by a median 7.1e-05–1.3e-03
  of envelope (worst 5.8e-02), against 6.1e-06 for log 05's fixture, because the production phase
  spline covers $x$ to $2.7\times10^5$ with a few hundred samples. **Impact:** every stored `total`
  whose integration range crosses a transfer-function hand-over — i.e. every sub-horizon row.
  **Next step:** choose among `[08-handover-clamp-error]`'s three remedies (an LG sample at
  `z_init`; the overlap of `docs/lg-phase-and-handover-followup-2026-09.md` §1.4; the first-order
  Taylor extension of log 08 deviation 2), then re-run the harness and compare against
  `docs/source-remediation-verification.md` §5.3. Separating the clamp from the LG phase error
  needs one of those changes; it cannot be done by measurement alone at these $x$.
  **Narrowed by `prompts/handover` prompt 02 (2026-09-20): the last sentence above is discharged.**
  The separation *can* be done by measurement, and was, without any of the three changes — because
  the reference no longer moves (Kohri–Terada eq. (22) and the head at 50 digits) and because the
  four cells of a factorial block share one reference value bit for bit, so it cancels identically
  in every difference and each term carries only the two pipelines' own declared errors. On a
  $2\times2$ of flavour (exact / realistic) $\times$ seam (gap closed / gap open), over three
  shapes and $x_{\rm resp}$ from 980 to $10^8$: **clamp term 3.91e-03 – 9.12e-01, representation
  term 4.08e-05 – 2.68e-03, ratio 11.6 – 1034**, every term at least 3.5e+03 times its own error
  bar, and the **interaction ≤ 2.82e-05 of the clamp term** — the $2\times2$ is additive, so the
  two are genuinely independent and this entry's "entangled" is now quantified rather than
  asserted. The two families also bracket this entry's own production census: the clamped band
  6.6e-02 – 4.6e-01 sits inside the clamp-term range and the unclamped 6.2e-05 inside the
  representation-term range. The third term this entry names as entangled — `T_WKB` against
  `analytic_T_rad`, attributed to a phase spline covering $x$ to $2.7\times10^5$ — is **no longer
  in that path**: `TkSourceFunctions` carries a `PrimitivePhase` since `GkTk-remedial` prompt 10,
  and the representation term measured here is flat in $x$ rather than growing (see
  `[12-phase-spline-error-grows-with-x]`). **Next step is unchanged** — choose among
  `[08-handover-clamp-error]`'s three remedies — but it no longer waits on a measurement, and the
  additivity above says what the choice should buy. Measurement:
  [`docs/handover/REALISTIC-LARGE-X.md`](../../docs/handover/REALISTIC-LARGE-X.md) §4, and
  `prompts/handover/logs/02-realistic-flavour-large-x-harness.md`.

  **Narrowed 2026-10-25 by `prompts/handover` prompt 11, on all of A3 v2.** A3 v2 is the
  production-shaped store at `(1e-32, 1e-7)`, 9280 rows. Read from each sub-interval's
  `clamp_gaps_log1pz`:
  - **The gap is on 6791 rows** (73 %): every row with a Levin sub-interval, and none of the 2489
    rows without one. `Tq` is clamped in 6440 rows and `Tr` in 6791.
  - **Its size is this entry's.** The median is 1.15e-02 and the maximum 2.26e-02 in
    $\log(1+z)$. The maximum is 0.98 mean source-grid step, which is the "≈ 1.0" above, against
    the 1.5-step allowance. No gap is within 1 % of the allowance.
  - **The `QuadSource` spline is clamped on 423 sub-intervals**, all in the seam band.

  Against `analytic_rad` in the seam band ($z_{\rm response} > 10^5$, 6080 rows):
  - rows with no clamp agree to a median of 4.98e-06;
  - rows with one of `Tq`, `Tr` clamped give a median of 6.6e-02;
  - rows with both clamped give 5.5e-03;
  - the maxima run to 96.9 (`handover` board, `[11-seam-band-rows-deviate-from-the-oracle-by-up-to-two-orders]`).

  The strata are tied to $z_{\rm response}$: the unclamped rows exist only at $\ge10^9$. So this
  confirms the clamp's presence and size at full coverage, but does **not** separate its error from
  the oracle's own deficit or the representation term. That separation is still `handover` prompt
  02's, on fixtures. The next step is unchanged: `handover` README §7 D1. Measurement:
  [`docs/handover/A3-V2-VERIFICATION.md`](../../docs/handover/A3-V2-VERIFICATION.md) §5.

  **Closed 2026-10-25 by `prompts/handover` prompt 12 (board item B1), with
  `[08-handover-clamp-error]` above, whose closing paragraph says how.** The clamp this entry
  measured on production rows no longer exists at B1's tree. R8, a production-shaped rehearsal
  store built there, has 864 of 864 `QuadSourceIntegral` rows with `partition.handover` and none
  with a clamp gap. Three things this entry touches stay open elsewhere:
  - A3 v2's stored rows were built before B1 and keep their clamp; a store is read at its own SHA.
  - The seam-band rows of A3 v2 that deviate from the oracle by up to two orders are the `handover`
    board's `[11-seam-band-rows-deviate-from-the-oracle-by-up-to-two-orders]`.
  - The residue after the gap is `handover` B2's to score. On A2's three shapes at
    $x_{\rm resp}=980$ B1 leaves $N+9/8$ at $-6.0\times10^{-5}$ (T-first), $-5.4\times10^{-5}$
    (q-smooth) and $+3.5\times10^{-3}$ (together), the last larger than A2's representation term
    there ([`HANDOVER-B1.md`](../../docs/handover/HANDOVER-B1.md) §2.2).

- **[01-genericeos-tz-spline-floor]** *(opened by prompt 01, 2026-09-08; **closed 2026-09-14** by `prompts/qcd-background-audit/` prompt 06 — the closure is the last paragraph of this entry)* — every quantity a
  `LambdaCDM_GenericEOS`/QCD model returns inherits the interpolation error of the 500-point
  `T(z)` spline built in `_build_T_z_spline`. Measured against the exact closed form for a
  pure-radiation EOS: ~1.3e-9 relative at `max_z = 1e4`, ~6.6e-9 at `1e6`, ~6.4e-7 at the class
  default `max_z = 1e20` (the error scales as `h^4` in the `ln(1+z)` grid spacing, amplified
  fourfold by `rho_r ∝ T^4`). This is why prompt 01's regression test asserts 1e-8 rather than
  the 1e-10 its prompt requested. **Impact:** any later test or verification that compares a
  GenericEOS/QCD model against a closed form — prompt 12 in particular — must not set a
  tolerance below this, nor read a residual of that size as a physics defect. Prompt 05's tests
  use a constant-$w$ stand-in, so they are unaffected. **Next step:** nothing is required for
  this campaign. If tighter agreement is ever wanted, `_build_T_z_spline`'s `samples=500` would
  have to become tunable, or `max_z` reduced (it cannot go below ~3500: the constructor solves
  for matter–radiation equality at $z=3403$ and the spline must cover it).
  **Provenance (user, 2026-09-10):** the fixed 500-point grid was a quick hot-fix, put in with the
  intention of returning to it. **Stays open deliberately** — the open question is whether the
  spline *grid* is adequately defined (its sample count and its range), not the interpolation as
  such — but no action is scheduled and it does not block anything. A future fix should make the
  count (or the target accuracy) a parameter rather than a literal; note that the sample density,
  not the spline order, is the whole lever here, because the error scales as $h^4$ in the
  $\ln(1+z)$ spacing and $\rho_r\propto T^4$ amplifies it fourfold.
  **Two sign bugs in the grid's *range* were fixed on 2026-09-10** and are not part of what stays
  open. (a) `_build_T_z_spline` applied its 5 % buffer to $z$ rather than to $1+z$; with
  `min_z = DEFAULT_MIN_TEMPERATURE_Z_REDSHIFT = -0.2` that gave $-0.19$, *narrowing* the range at
  the end where padding was wanted, so the model could not be evaluated at its own declared floor.
  The buffer is now applied to $1+z$, which is positive throughout, giving $[-0.24, 1.05(1+z_{\max})-1]$.
  (b) Both wrappers in `ComputeTargets/spline_wrappers.py` tested their reject-versus-clamp
  threshold as `0.99 * min_log_z` / `1.01 * max_log_z`, which is only outward-going for a positive
  bound; for the negative `min_log_z` of this spline it moved *inward* and rejected a band inside
  the declared range. `_outward()` follows the sign of the bound and returns exactly the retired
  expressions when the bound is positive — which every other spline in the repository has, so
  nothing else changed. Effect on stored numbers: $T(z)$ over $z\in[0,10^4]$ moves by a median
  **1.3e-10** and at most **3.5e-10** relative, an order of magnitude below this issue's own
  interpolation floor. Note the padding is deliberate — the constructor needs $z=0$ for CMB
  matching plus a margin below it for accurate numerical derivatives there — and the user has
  confirmed nothing will ask for results below $z=0$. `DERIVATIVE_FIT_PAD_FLOOR = 0.9` keeps the
  background derivative grid at $z\ge-0.1$, well inside both the old and the new floor, so
  `[03-derivative-pad-clamp-on-coarse-grids]` is unaffected.
  **Narrowed by `prompts/qcd-background-audit/` prompts 04 and 05 (2026-09-14).** The audit
  (`docs/qcd-background-audit-2026-09.md` §3) separated this issue into three independent defects,
  and two of them are now closed, both without changing the sample count:
  (i) the node *values* were root-solved to `rtol=1e-4`, so neighbouring nodes carried
  uncorrelated errors up to 2.496e-05 — prompt 04 tightened `_solve_T_z` to
  `xtol=1e-300, rtol=1e-14` and the node solve is now bit-identical to the defining equation;
  (ii) the *quantity* tabulated was $T$ itself, which over twenty decades is almost entirely the
  $(1+z)$ ramp known in closed form — prompt 05 tabulates the entropy factor
  $F(u)=\log\big(T/[T_{\rm CMB}(1+z)]\big)$ instead and multiplies the ramp back in on evaluation.
  On the audit's 640-point probe set at the production `max_z = 1e20`, the relative error in
  $T(z)$ goes **7.177e-04 / 1.323e-05 / 1.890e-07** (max / p90 / median) →
  **7.236e-04 / 8.912e-08 / 2.599e-10**, and on a constant-$g_s$ equation of state the
  representation is now **exact** — 2.928e-16, about 1.3 ulp, against 1.940e-07 — because $F$ is
  identically zero there and the spline of a constant is that constant. That is what moved
  `test_temperature_spline.py`'s `INTERPOLATION_FLOOR` from 1.3e-9 to 1.0e-15.
  **What is left of this issue** is the max, which is untouched by either fix and untouched by the
  sample count (measured at 500, 1,000, 2,000 and 3,000 nodes): one spline is being run straight
  across the three redshifts at which $T(z)$ genuinely *jumps*, so its worst error is pinned near
  the jump height whatever the density. The sample count is therefore **not** the lever this entry
  assumed — segmentation is — and that is `qcd-background-audit` prompt 06. The count is now
  reachable as `DEFAULT_T_Z_SPLINE_SAMPLES` / `DEFAULT_T_Z_SPLINE_ORDER` with the measured
  accuracy of each candidate tabulated beside it, which answers the "make the count or the target
  accuracy a parameter rather than a literal" half of the note above.
  **Closed by `prompts/qcd-background-audit/` prompt 06, 2026-09-14.** The third and last defect
  was that a single spline ran straight across the three redshifts at which $T(z)$ genuinely
  *jumps*, which pinned the maximum error near the jump height at every node count. The entropy
  factor is now interpolated **one spline per branch**, with the segment edges located by
  *bisecting the monotone* $T(z)$ (never by root-finding on $T(z)-T_{\rm break}$, which has no root
  at a discontinuity), at 3,000 nodes of order 5. On the audit's 640-point probe set at the
  production `max_z = 1e20` the relative error in $T(z)$ is **6.807e-11 / 3.237e-15 / 1.765e-16**
  (max / p90 / median), from 7.177e-04 / 1.323e-05 / 1.890e-07 when this entry was opened, and
  $H(z)$ on the production grid is **1.690e-10 / 6.276e-15 / 2.804e-16**. The entry's own question
  — whether the fixed 500-point grid is adequately defined — is answered twice over: the count and
  the order are now `DEFAULT_T_Z_SPLINE_SAMPLES` / `DEFAULT_T_Z_SPLINE_ORDER` with eight measured
  candidates tabulated beside them, so the "make the count or the target accuracy a parameter
  rather than a literal" note is met; and the *density* turned out not to be the lever this entry
  assumed — segmentation was. The price is that the tabulation now declares 2,411 break points
  instead of 404, which is `qcd-background-audit`'s
  `[05-break-point-set-grew-with-the-node-count]` and prompt 07's to remove. Full record:
  `prompts/qcd-background-audit/logs/06-segment-at-the-jumps.md`.

- **[transfer-remedial-qsi-phase-groups]** *(opened by `prompts/transfer-remedial` prompt 09,
  2026-09-10 — a hand-off from that campaign, not from a prompt of this one; **closed
  2026-09-11** by `prompts/qsi-phase-groups` prompt 01)* —
  `ComputeTargets/QuadSourceIntegral.py`'s `_three_bessel_Levin` (`:1175-1442`) makes eight
  `adaptive_levin_sincos` calls whose phases are signed sums of three `bessel_phase` `raw_theta`
  values (`:1226, :1267, :1308, :1349`), supplying **no `theta_deriv`** and no `theta_abserr` — so
  `need_theta_Cheb` is `True` there and Levin obtains $\theta'$ by spectral differentiation of the
  raw phase, exactly the route `LiouvilleGreen/three_bessel_integrals.py`'s phase-group assembly
  was rewritten to avoid (`prompts/transfer-remedial` prompt 07). The gap survived this campaign's
  own rewrite of this file (prompts 08–10, `4afd531`/`ffc50ae`/`815217b`) and is now anomalous
  within it: the sibling module's phase-group route passes `theta_deriv`
  (`three_bessel_integrals.py:1008`, `LEVIN_USE_THETA_DERIV = True` at `:93`) while these eight
  calls do not, and that module's own comment at `:74` notes they are the odd one out. Checked
  against this board before filing: item B6 above (`atol`/`rtol` forwarding, prompt 09) is the only
  existing record against these call sites — the missing derivative and the missing declared error
  are not tracked anywhere else in this campaign. **Impact:** the analytic-branch comparison in
  `QuadSourceIntegral` inherits none of `prompts/transfer-remedial`'s eight-order Bessel-oracle
  improvement or its phase-group restructuring: its Levin phase input is as noisy near resonance as
  before that campaign, and its reported `abserr` cannot see the phase construction's own accuracy.
  **Next step:** there is a working pattern to copy rather than a design to invent —
  `LiouvilleGreen/three_bessel_integrals.py` now supplies `theta_abserr` and assembles
  $Kt+C+R(t)$ from the leading coefficients (formed once, before multiplying by $t$) plus
  `phase.residual`; its `levin_theta()` is the four-key dict
  (`theta`, `theta_mod_2pi`, `theta_deriv`, `theta_abserr`) to imitate for each of
  `_three_bessel_Levin`'s eight calls, with `theta_deriv` from `phase.residual_log_deriv`/
  `phase.theta_deriv` and `theta_abserr` from summing the three constituents'
  `phase.theta_abserr_at` at their own arguments. Full detail, including the measured cancellation
  numbers this pattern removes in the sibling module, is in
  `docs/transfer-remedial-verification.md`.
  **Assigned (2026-09-11):** `prompts/qsi-phase-groups` prompt 01 owns this. It was filed here when
  this campaign was already complete at 13 of 13, so no prompt remained to discharge it; rather
  than leave it on a closed board, a one-prompt campaign was opened for it. This entry stays open
  until that prompt lands, and is then closed by it.

  **Closed (2026-09-11)** by `prompts/qsi-phase-groups` prompt 01, which is the campaign this
  entry was assigned to. All eight calls now pass `BesselPhaseGroup.levin_theta()` — the four-key
  dict — from `LiouvilleGreen/three_bessel_integrals.py`, the pattern the "Next step" above named.
  Measured at this call site's own orders and coefficients, the group phase error falls from
  5.15e-08 rad to 1.38e-12 and the group log-derivative from 2.28e-08 to 9.64e-12 at exact
  resonance; `analytic_rad` moved by at most 1.02e-08 relative on the eighteen
  `TestAnalyticOracle` fixtures, which pass unchanged at their existing thresholds. See
  `prompts/qsi-phase-groups/logs/01-three-bessel-levin-phase-groups.md`. Nothing else on this
  board changed.

- **[09-WKB_quad-columns-are-vestigial]** *(opened by prompt 09, 2026-09-09; **closed
  2026-09-10** by the post-campaign tidy-up, at the user's direction)* — `WKB_quad` and its six
  `WKB_quad_*` timing columns had been identically `0.0`/`None` since prompt 08 retired direct
  quadrature of an oscillatory Green's function. Prompt 09 asked for them to be dropped "unless
  you find a reader"; there was one, `extract_QuadSourceIntegral_data.py`, which was out of scope
  for the campaign (README §5 item 8), so they stayed.
  **How it was closed**, reader first: `extract_QuadSourceIntegral_data.py` no longer accumulates
  the `WKB_quad` redshift range, no longer draws the red `axvspan` for it, no longer emits the
  `WKB_quad` CSV column, and `extract_common.add_region_labels` lost its `z_min_WKB_quad`/
  `z_max_WKB_quad` parameters and the `"WKB numeric: [...]"` annotation (it had one caller). Then
  the seven columns went from the factory's schema, both `SELECT` lists and both payload builders;
  and `QuadSourceIntegral` lost the `WKB_quad`/`WKB_quad_data` properties, the two payload keys and
  the four `_WKB_quad*` assignments. The registered schema is 40 columns, down from 47.
  **Verified:** 88 `ComputeTargets` tests pass, with `test_WKB_quad_columns_are_kept` inverted to
  `test_WKB_quad_columns_are_gone` (which also asserts the `numeric_quad_*`/`WKB_Levin_*` siblings
  survived and that the properties are gone). A fresh scoped pipeline run stores **3185 of 3185**
  `QuadSourceIntegral` rows, its sqlite table carries no `WKB_quad*` column, and its 3185 `total`
  values are **bit-identical** to the pre-drop run's. `analyse_quadsource_integral.py --shards`
  reproduces every statistic exactly, and `extract_QuadSourceIntegral_data.py` completes its
  `LambdaCDM` pass, writing 408 files (286 plots) with no `WKB_quad` column in any CSV header.
  **Migration:** `Datastore._ensure_tables` only creates a table that does not exist — there is no
  column reconciliation — and the old `WKB_quad` column is `NOT NULL` with no default, so **an
  insert into a datastore created before this commit will fail** with a not-null violation. Rebuild
  with `--drop-actions quad-source-integral`, which drops `QuadSourceIntegral` and
  `QuadSourceIntegral_tags` together. Rows had to be rebuilt since prompt 09 changed the schema
  anyway.

- **[07-phase-spline-chunking-precision]** *(opened by prompt 07, 2026-09-08; **closed WONTFIX
  2026-09-10** by the user's decision)* — the rationale for composing phases as a signed sum of
  `theta_mod_2pi` remainders rather than reducing the sum of `raw_theta` (reconciliation document
  §3.1) holds only within `phase_spline`'s first two chunks. `chunk_logstep=125` is geometric in
  the cycle count (`phase_spline.py:460-476`: chunk boundaries at 0, 126, 11751, 1.1e6, … cycles),
  so above ~7e4 rad the rebased spline values are as large as the raw phase and both routes round
  identically: measured 3.8e-8 rad at $|\Psi|=2.2\times10^6$ rad on exact quadratic data, against
  1.8e-15 rad for the remainder route when the constituents' remainders are exact.
  **Closed because there is nothing to fix and the mechanism is going away.** 4e-8 rad is far
  below the phase-spline *fit* error of `[12-phase-spline-error-grows-with-x]`, and `sin`/`cos` are
  unaffected at any accuracy this pipeline reaches — so no consumer is harmed today. The user
  expects the chunked splines themselves to be **removed** as part of the work on the numerical
  precision of the $T_k$ and $G_k$ calculations, which would retire `chunk_logstep` and this issue
  with it; a linear `chunk_step` in `phase_spline` is therefore not worth doing as an interim.
  **What survives as a standing caution** (§5 note 15): the remainder sum is not a precision
  guarantee and must not be cited as one, and `phase_spline`'s composition is not where any phase
  inaccuracy in this pipeline comes from — see `[12-phase-spline-error-grows-with-x]` for where it
  does come from.

- **[10-classify-levin-keyerror]** *(opened by prompt 10, 2026-09-09; **closed 2026-09-10** by
  the post-campaign tidy-up commit, outside the numbered prompts)* — latent and pre-existing:
  `GkSourcePolicyData._classify_Levin` assigned `payload["Levin_z"]` only inside its
  `for z_source` loop, so a Green's function whose $|d\theta_G/d\log(1+z)|$ never exceeds
  `policy.Levin_threshold` anywhere in its WKB range left the key absent and made
  `apply_GkSource_policy:58` raise `KeyError: 'Levin_z'`, aborting the `--gk-source-policy-queue`
  stage. Prompt 10 was not allowed to edit that file and no row was available to test
  reachability. **How it was closed:** the payload is initialised as `{"Levin_z": None}`, so the
  loop's non-crossing path reports what the function's own early-return path already reported.
  `None` is the correct value, not a placeholder: `Levin_z` has been diagnostic-only since prompt
  10, and no crossing means no Levin quadrature is indicated. **Reachability confirmed**, which
  prompt 10 could not do: driving `_classify_Levin` through duck-typed stand-ins with a linear
  phase of 50 rad per unit $\log(1+z)$ against `Levin_threshold = 1e4` raises
  `KeyError: 'Levin_z'` on the pre-fix tree and returns `Levin_z = None` after. Three tests in the
  new `ComputeTargets/tests/test_gk_source_policy.py` cover the non-crossing path, the crossing
  path (unchanged: still reports the redshift and records `Levin_z_dtheta_dlogz`) and the three
  early-return classifications, so the two ways of reporting "no `Levin_z`" cannot drift apart.

- **[12-region-check-absolute-tolerance]** *(opened by prompt 12, 2026-09-09; **closed by
  prompt 13, 2026-09-10**)* — was **run-blocking**. `_check_region_covers` compared a sub-interval
  end against a factor's region boundary with an **absolute** tolerance, `DEFAULT_FLOAT_PRECISION
  = 1e-7`, while `build_partition` recovers that end as `z = exp(log(1+z)) − 1`; at z ≈ 5e14 one
  ulp of `1+z` is ~0.06, so the *sign* of the round-trip rounding decided whether the guard fired,
  and because the Green's-function region always ends exactly at `z_response` the bottom of the
  lowest sub-interval always coincides with a region boundary. 1372 of 3185 production work items
  raised, and `RayWorkPool` propagates the first failure, so `main.py`'s
  `--quad-source-integral-queue` stage aborted and stored nothing.
  **How it was closed:** both comparisons are now made in the integration variable `log(1+z)` with
  `MIN_SUBINTERVAL_LOG_WIDTH` as the tolerance — the expression shape the `Tq`/`Tr` branch of the
  same loop already used — converting only in the safe direction (z → log(1+z), ~1 ulp,
  non-amplifying). Widening the tolerance in z was rejected: it keeps the lossy conversion and
  would be ~$10^9\times$ wider than needed.
  **The prompt's scope was one guard; there were two.** `numeric_quad_integral` re-checks the same
  `Gk numeric` region over the same sub-interval, in z, with the same absolute tolerance, and
  `build_partition` had been raising first and masking it — so fixing only the named guard took the
  run from 1813 to 2414 of 3185, with 771 new failures there. On the user's decision prompt 13
  fixed both in one commit (log 13 deviation 1).
  **Verified live:** `run_quadsource_integrals.py` over the identical work list completes
  **3185 of 3185 with zero failures**, the 1813 items prompt 12 had measured are **bit-identical**
  (worst relative difference 0.000e+00 on `total`, `numeric_quad`, `WKB_Levin`, `total_abserr`,
  `analytic_rad`), and `main.py`'s own stage on a fresh datastore reports
  `ALL WORK ITEMS COMPLETE in time 1m 19.7s` over `3185 lookup / 3185 compute / 3185 store` and
  leaves **3185 `QuadSourceIntegral` rows** with finite `total`. Four regression tests in
  `ComputeTargets/tests/test_quadsource_integral.py::TestRegionCoverageTolerance` cover both
  guards, in both directions, and assert that a region genuinely short of the sub-interval still
  raises. See `docs/source-remediation-verification.md` §5.1 and §5.1.1 and
  [`logs/13-region-guard-tolerance.md`](logs/13-region-guard-tolerance.md).

- **[08-pipeline-non-runnable-until-10]** *(opened by prompt 08, 2026-09-09)* —
  `QuadSourceIntegral.compute()` requires the payload keys `Tq_numeric`, `Tq_WKB`,
  `Tr_numeric`, `Tr_WKB` (the `TkNumericIntegration`/`TkWKBIntegration` objects for $q$ and $r$)
  and raises `RuntimeError` naming any that are missing, while `main.py` supplied only
  `GkPolicy`, `source`, `b`, `Bessel_0pt5`, `Bessel_2pt5`. **Impact:** the
  `--quad-source-integral-queue` stage could not start between prompts 08 and 10. This replaced
  `[06-qsi-blocked-until-08]` below: the stage was already non-runnable, for a different reason,
  since prompt 06.
  **Resolved by prompt 10 (2026-09-09):** the QuadSourceIntegral stage of `main.py` now looks up
  both transfer-function objects for every distinct $q$ and $r$ of the batch (two new
  `RayWorkPool` queues, fully populated — no `_do_not_populate`), caches them by
  `wavenumber_exit_time.store_id` and assembles the nine-key payload in the new module-level
  `build_QuadSourceIntegral_payload`. **The path has not been executed**: no Ray cluster or
  datastore was available, so prompt 12's live run is its first exercise.

- **[08-levin-fallback-cost-ratio]** *(opened by prompt 08, 2026-09-09)* — prompt 08 §6 measured
  the case the retired `LEVIN_MIN_2PI_CYCLES = 10` gate used to send to direct quadrature ("$G$
  oscillatory, both $T$ smooth", $\theta_G$ turning over 3.5–5.4 cycles, realistic fixtures,
  `rtol = 1e-8`): the new single-group `adaptive_levin_sincos` call (total-variation gate →
  Clenshaw–Curtis on every one of its 20–28 regions) is **2.65–3.56× slower in wall-clock** than
  the old `WKB_quad_integral`, above the README §4.1 / prompt 08 §6 trigger of 3× on the three
  $b=0$ rows (3.31, 3.51, 3.56; the $b=0.2$ rows give 3.19, 2.82, 2.65), while doing only
  **1.00–1.44× the integrand evaluations**. Accuracy is the same (both at the fixture floor,
  2e-5–1.6e-4). Full table: log 08 deviation 10.
  **Resolved by the user's decision, executed in prompt 10 (2026-09-09):** accept §6 as it stands.
  No threshold is reinstated — `QuadSourcePolicy` stays persisted and threaded but read by nothing
  (its new class docstring says why), and prompt 08's dead `LEVIN_MIN_2PI_CYCLES`/
  `LEVIN_MIN_PHASE_DIFF` are deleted. The requested remedy — a driver that routes a weakly
  oscillatory integrand to Clenshaw–Curtis wholesale at the outset — is
  `[10-levin-wholesale-cc-fallback]` in §3, out of scope here.

- **[06-qsi-blocked-until-08]** *(opened by prompt 06, 2026-09-08)* — all three regions of
  `compute_QuadSource_integral` read `source_f.source(log_z_source, z_is_log=True)`
  (`QuadSourceIntegral.py:958, 1028, 1102`), and `ZSplineWrapper` raises `RuntimeError` more
  than 1 % (in $\log(1+z)$) below its `min_z` (`spline_wrappers.py:50-53`). Before prompt 06
  that call returned a meaningless spline value below the hand-over; it now raises. **Impact:**
  between prompt 06 and prompt 08 the `--quad-source-integral-queue` stage cannot complete for
  any $(k,q,r,z_{\rm resp})$ whose integration range reaches below
  `QuadSource.numeric_region[1]` — i.e. essentially all of them at production settings. This is
  README §4's stopping-point note for 06 made concrete, and it fails loudly rather than storing
  a wrong number. `QuadSourceIntegral.py:1424` checks only `source.z_sample.max.z`, which the
  truncation does not change, so the ingredient compatibility check still passes.
  **Next step:** prompts 07 and 08, which assemble the region below the hand-over from
  `TkSourceFunctions` instead of from a sampled $f$. Nothing else closes it.
  **Resolved by prompt 08 (2026-09-09):** `compute_QuadSource_integral` now reads the
  `QuadSource` spline only on `source.numeric_region` (clamped, see
  `[08-handover-clamp-error]`) and assembles everything below the hand-over from
  `TkSourceFunctions` through `phase_groups`. The stage is still non-runnable, for the payload
  reason recorded in `[08-pipeline-non-runnable-until-10]`.

---

## 5. Standing notes for implementers

1. **Datastores holding `GenericEOS`/QCD models are stale after prompt 01.** The fix to
   `LambdaCDM_GenericEOS.wPerturbations` changes $c_s^2$ (by a factor 3.21 at $z=0$, 1.28 at
   $z=1$, $<1\%$ for $z\gtrsim5$) and therefore the stored `BackgroundModel` columns
   `wPerturbations`, `d_wPerturbations_dz`, `d2_wPerturbations_dz2`, and everything computed from
   them — `TkNumericIntegration`, `TkWKBIntegration` ($\omega_{\rm eff}^2$, the LG friction) and
   all downstream rows. No migration is possible or attempted: those rows must be rebuilt. Plain
   `LambdaCDM` datastores are unaffected; that class was always correct.
2. **Datastores built before this campaign are stale after prompt 06** (`QuadSource` rows have
   fewer redshifts per pair) **and unreadable after prompt 09** — the `QuadSourceIntegral` table
   gained four columns in prompt 09: `b` (Float, **non-null**), `total_abserr` (Float, nullable),
   `total_converged` and `total_phase_limited` (Boolean, nullable). No migration is attempted;
   the table must be rebuilt, which prompt 08's change of what `total` *means* already required.
   `WKB_quad` and its six `WKB_quad_*` timing columns were kept
   (`[09-WKB_quad-columns-are-vestigial]`). The verification prompt rebuilds from scratch; do not try to migrate. The
   `QuadSource`/`QuadSourceValue` **schema is unchanged** by prompt 06, so old rows are still
   *readable* — which is the hazard: a pre-06 row carries a value per source redshift, so
   `QuadSource.numeric_region` reconstructed from it extends below the both-numeric hand-over
   and the dense-output spline will happily be evaluated in the oscillatory region it cannot
   represent. Prune or re-tag pre-06 `QuadSource` rows rather than reusing them.
3. **Existing `BackgroundModel` rows built with a `GenericEOS`/QCD cosmology are stale after
   prompt 03** in the outermost few redshifts of `d_lnH_dz`, `d2_lnH_dz2`, `d3_lnH_dz3`,
   `d_wPerturbations_dz` and `d2_wPerturbations_dz2` (the change is ≤3e-08 relative and confined to
   the grid ends). Rows built with plain `LambdaCDM` are bit-identical; that class supplies analytic
   derivatives and its branch was not touched. Those rows are being rebuilt for prompt 01 anyway.
4. **`b_value = 0.0` is hardwired in `main.py:419`.** Nothing in this campaign changes that, but
   prompt 09 makes `b` persisted so that a future non-zero run is distinguishable.
5. **The phase sign convention is $d\theta/dz = +\omega_{\rm eff}$ integrated towards smaller
   $z$, so every stored phase is negative and decreasing** (audit §3.2). Composed phases
   $\theta_G\pm\theta_q\pm\theta_r$ inherit this. Nothing depends on the sign, but tests that
   assert monotonicity must assert the right direction.
6. **`TkSourceFunctions` region boundaries are not a single point.** `WKB_region[0]` can sit up
   to one grid step *below* `crossover_z`, because `main.py:695-697` truncates the WKB grid to
   the largest grid point at or below `z_init` and `phase_spline` cannot be extrapolated.
   Partition on `crossover_z`, but clamp quadrature nodes to `numeric_region`/`WKB_region`; every
   accessor raises outside its own range. See `logs/05-tk-source-functions.md` deviation 3.
7. **`QuadSource` is now only the *smooth part* of the source term.** After prompt 06 its
   stored values, its `z_sample` and its dense-output spline all cover exactly
   `numeric_region = (z_source_sample.max.z, max(crossover_z_q, crossover_z_r, Tq_z_min, Tr_z_min))`
   — the region where both $T_q$ and $T_r$ are still numeric, plus the exactly-known
   super-horizon region above it. Read the region from `QuadSource.numeric_region` (or
   `QuadSourceFunctions.numeric_region`; that namedtuple is now `("source", "numeric_region")`),
   which survives a datastore round-trip. The individual hand-over redshifts
   `crossover_z_q`/`crossover_z_r` are **not** persisted and come back `None`, so recompute them
   with `ComputeTargets.QuadSource.numeric_crossover_z(Tk)` = `k_exit.z_exit - Tk.stop_deltaz_subh`.
   `numeric_region[1]` can sit up to one grid step *above* `max(crossover_z_q, crossover_z_r)`;
   trust the region, not the crossovers. See `logs/06-quadsource-regions.md` deviations 1-3.
8. **`ComputeTargets.phase_groups` is the only place the phase-group algebra lives.** Its
   `build_phase_groups(regime, *, Gk, Tq, Tr, model_functions, w_background)` returns 1, 2 or 4
   `PhaseGroup`s whose callables all take $\log(1+z')$, include $1/H^2$ but **not**
   $(1+z_{\rm resp})$, and are scalar-only; a smooth $T$ is the same `TkSourceFunctions` object
   with the regime flag `False`, a smooth $G$ is `Gk_f.numeric_Gk`. `g.levin_theta()` is the
   `theta` dict for `adaptive_levin_sincos`; `evaluate_sum`/`evaluate_envelope` are for
   consistency checks only. Do not re-derive or re-type the coefficients anywhere else — the
   sympy script `ComputeTargets/tests/sympy_phase_groups.py` verifies this module's code path and
   would not see a copy. See `logs/07-phase-group-algebra.md` "State handed to the next prompt".
9. **`evaluate_QuadSource_integral` is the testable entry point of the source time integral**
   (`ComputeTargets/QuadSourceIntegral.py`); the `@ray.remote` `compute_QuadSource_integral`
   only resolves the proxies and calls it. `QuadSourceIntegral.compute()` requires the payload
   keys in `QuadSourceIntegral.REQUIRED_PAYLOAD_KEYS` (the five old ones plus `Tq_numeric`,
   `Tq_WKB`, `Tr_numeric`, `Tr_WKB`). `WKB_quad` is identically `0.0`; the per-part error
   estimates are in `metadata["numeric_quad"]["abserr"]` and `metadata["WKB_Levin"]["abserr"]`,
   the region record in `metadata["partition"]`. `numeric_quad` and `WKB_Levin` cancel by up to
   5× on the test fixtures, so bound `total`'s error by summing the parts' absolute errors, never
   by scaling a relative one. See `logs/08-qsi-phase-group-integration.md` "State handed to the
   next prompt".
10. **Prompt 09 added four fields to the task's return dict and to the object**: `b`,
    `total_abserr` (the sum of the parts' absolute errors — a *quadrature* bound, see
    `[09-abserr-is-a-quadrature-bound]`), `total_converged` and `total_phase_limited`, each with
    a matching column and property. `b` still arrives through `compute()`'s payload and is
    carried out on the result. Every tolerance in the analytic branch is now the caller's, so
    `atol_serial`/`rtol_serial` describe `analytic_rad`; `LEVIN_ABSERR`/`LEVIN_RELERR` are gone.
    `evaluate_QuadSource_integral` now also rejects Bessel phase splines that were not built at
    the payload's `b` (`_check_bessel_order`, tolerance `BESSEL_ORDER_CHECK_TOL = 1e-3` of the
    local envelope), and `metadata["partition"]` carries `skipped` and
    `min_subinterval_log_width`. See `logs/09-qsi-errors-schema-tolerances.md`.
11. **`main.py`'s QuadSourceIntegral stage assembles its payload in one module-level function**,
    `build_QuadSourceIntegral_payload(z_response, k, q, r, Gk_cache, source_cache,
    Tk_numeric_cache, Tk_WKB_cache, b_value, Bessel_0pt5_proxy, Bessel_2pt5_proxy)` (prompt 10),
    next to prompt 04's `closes_triangle`. It supplies all nine
    `REQUIRED_PAYLOAD_KEYS` and raises after the stage's `!! MISSING DATA WARNING` prints if any
    ingredient is unavailable. The stage requires **validated, fully populated**
    `TkNumericIntegration` *and* `TkWKBIntegration` rows (no `_do_not_populate`: `TkSourceFunctions`
    reads `.values`) with the six production tags for every mode appearing as $q$ or $r$ — a
    scoped run must complete both Tk stages for all of them. The payload is ~15–30 % larger than
    before and the four `Tk` objects are re-serialised per work item, which makes the object-store
    TODO at `main.py:2618-2623` a better investment than it was. `main.py` cannot be imported;
    `ComputeTargets/tests/test_main_plumbing.load_main_py_functions` extracts a named top-level
    function from it with `ast` instead. No `QuadSourcePolicy` reaches the integrator, by decision
    (§4 `[08-levin-fallback-cost-ratio]`); `GkSourcePolicyData.Levin_z` and both
    `Levin_threshold` fields are diagnostic only. See `logs/10-qsi-main-plumbing.md`.
12. **The campaign has been exercised live, and the harness that did it is committed** (prompt 12,
    `docs/source-remediation-verification.md` and `docs/source-remediation-verification/`).
    `scoped_pipeline_run.py` runs `main.py`'s own pipeline on a chosen wavenumber sample and
    cosmology without editing production code (it patches `ray.init` to bootstrap a local
    instance, optionally filters `build_model_list`, and substitutes the two hardcoded 50-point
    `np.logspace` k grids in `main.py`'s source before `exec`ing it);
    `run_quadsource_integrals.py` drives the production `compute_QuadSource_integral` over an
    arbitrary work list at arbitrary `atol`/`rtol` and records failures instead of aborting; the
    three `analyse_*.py` scripts reproduce every table of the verification document from a
    datastore. **Anyone re-running the campaign after fixing
    `[12-region-check-absolute-tolerance]` should re-run all five and compare.** Reference
    numbers from the 2026-09-09 run (7 modes over 1e5–1e7 /Mpc, 100 samples per log10(1+z),
    `zend = 1e7`, `LambdaCDM` Planck2018): 4.5 minutes and 66 MB for the whole pipeline through
    `GkSourcePolicyData`; 0.095 s median per source-integral work item; `total` vs `analytic_rad`
    1.2e-06–1.4e-04 for $x_{\rm resp}\lesssim10$. **Prompt 13 re-ran two of the five** against the
    same datastore, which is still readable and which the harness does not modify:
    `run_quadsource_integrals.py` now completes 3185 of 3185 (was 1813) with the 1813 bit-identical,
    and `scoped_pipeline_run.py` on a fresh path takes 5 minutes and 79 MB for the whole pipeline
    *including* the source-integral stage (1 m 19.7 s for its 3185 items). **The three
    `analyse_*.py` scripts were then re-run too** (2026-09-10, verification document §5.1.2): all
    five run unchanged and consume the datastore, and §5.2–§5.8 stand as written — over 3185 rows
    the §5.2 residual distribution *improves* slightly (median 1.69e-04 against 4.8e-04; p90 0.570
    against 0.58) because the newly unblocked items sit at the top of the redshift grid, and §5.5's
    and §5.7's figures reproduce to the digit. **One trap:** `analyse_background.py` picks the
    parametrized-EOS model out of `build_model_list` and, given a datastore that holds no
    `GenericEOS` background (run A or run C, both `LambdaCDM`), prints a meaningless A1 line
    without warning. Give it run B's `QCD_Cosmology` datastore.
13. **Both region-coverage guards in `QuadSourceIntegral.py` compare in `log(1+z)`**, with
    `MIN_SUBINTERVAL_LOG_WIDTH` as the tolerance (prompt 13; §4
    `[12-region-check-absolute-tolerance]`). `_check_region_covers` takes the sub-interval ends as
    *both* the `log(1+z)` values, which decide, and the `z` values, which only print;
    `numeric_quad_integral` uses the `log_min_z`/`log_max_z` it already computes for the
    quadrature. **A new region check must be written the same way.** `z -> log(1+z)` costs ~1 ulp
    and does not amplify; `log(1+z) -> z` is irreducibly lossy above z ~ 1e8 (at z ~ 5e14 the
    recoverable `1+z` has a granularity of ~0.02), so it must not appear in any equality-like
    comparison. It remains harmless where the recovered `z` is used as a *quadrature limit*:
    0.02 absolute at z = 5e14 is 4e-17 relative, far below every tolerance in the chain, so
    `build_partition`'s `z_hi = exp(log_hi) - 1.0` is correct as it stands and should not be
    "finished".
14. **The verification runs never reached production $x$.** Run A used `zend = 1e7` to keep the
    whole run inside radiation domination, where `analytic_rad` is a valid oracle, so its largest
    accumulated phase was $x = 4.63\times10^5$ against $x\sim1.4\times10^7$ at the production
    `zend = 0.1` for the largest $k$. Any statement of the form "verified live" in this campaign
    carries that ceiling. `[12-phase-spline-error-grows-with-x]` is the term this matters most for,
    because it grows linearly in $x$.
15. **The signed sum of `theta_mod_2pi` remainders is not a precision guarantee** and must not be
    cited as one (the surviving content of `[07-phase-spline-chunking-precision]`, closed WONTFIX).
    `phase_spline`'s composition is not where phase inaccuracy in this pipeline comes from; the
    store-and-re-spline round trip is — `[12-phase-spline-error-grows-with-x]`.
