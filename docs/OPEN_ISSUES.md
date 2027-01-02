# Open issues — project-wide index

**Last updated:** 2027-01-02 · **170 open** across twenty-two campaigns.

This file exists so that an issue opened by one campaign is not lost when that campaign closes.
It is an **index, not a record**: one line per issue, pointing at the campaign status board that
holds the measurements, the impact statement and the next step. Never put issue content here — if
the two disagree, the board is right.

> **Maintenance rule.** Whenever you add, narrow or close an entry in a campaign board's
> §3 (Active and unresolved issues) or §4 (Resolved issues), update this file **in the same
> commit**. Add the line, move it between sections here, or delete it, and correct the count and
> the date above. See `CLAUDE.md`.

**Boards.** [`source-remediation`](../prompts/source-remediation/IMPLEMENTATION_STATE.md) ·
[`levin-refactor`](../prompts/levin-refactor/IMPLEMENTATION_STATE.md) ·
[`backport-modules`](../prompts/backport-modules/IMPLEMENTATION_STATE.md) ·
[`transfer-remedial`](../prompts/transfer-remedial/IMPLEMENTATION_STATE.md) ·
[`GkTk-remedial`](../prompts/GkTk-remedial/IMPLEMENTATION_STATE.md) ·
[`qsi-phase-groups`](../prompts/qsi-phase-groups/IMPLEMENTATION_STATE.md) ·
[`phase-representation`](../prompts/phase-representation/IMPLEMENTATION_STATE.md) ·
[`qcd-background-audit`](../prompts/qcd-background-audit/IMPLEMENTATION_STATE.md) ·
[`tolerance-convergence`](../prompts/tolerance-convergence/IMPLEMENTATION_STATE.md) ·
[`background-solver-robustness`](../prompts/background-solver-robustness/IMPLEMENTATION_STATE.md) ·
[`radiation-oracle`](../prompts/radiation-oracle/IMPLEMENTATION_STATE.md) ·
[`handover`](../prompts/handover/IMPLEMENTATION_STATE.md) ·
[`datastore-readback`](../prompts/datastore-readback/IMPLEMENTATION_STATE.md) ·
[`run-registry`](../prompts/run-registry/IMPLEMENTATION_STATE.md) ·
[`test-suite-runtime`](../prompts/test-suite-runtime/IMPLEMENTATION_STATE.md) ·
[`datastore-portability`](../prompts/datastore-portability/IMPLEMENTATION_STATE.md) ·
[`store-fingerprint`](../prompts/store-fingerprint/IMPLEMENTATION_STATE.md) ·
[`store-retirement`](../prompts/store-retirement/IMPLEMENTATION_STATE.md) ·
[`datastore-integrity`](../prompts/datastore-integrity/IMPLEMENTATION_STATE.md) ·
[`a3-v2-readiness`](../prompts/a3-v2-readiness/IMPLEMENTATION_STATE.md) ·
[`datastore-generic`](../prompts/datastore-generic/IMPLEMENTATION_STATE.md) ·
[`datastore-generic-followup`](../prompts/datastore-generic-followup/IMPLEMENTATION_STATE.md) ·
[`dk-and-rpk-migration`](../prompts/dk-and-rpk-migration/IMPLEMENTATION_STATE.md) ·
[`runregistry-extraction`](../prompts/runregistry-extraction/IMPLEMENTATION_STATE.md) ·
[`rrk-v020-adoption`](../prompts/rrk-v020-adoption/IMPLEMENTATION_STATE.md) ·
[`py313-venv`](../prompts/py313-venv/IMPLEMENTATION_STATE.md) ·
[`levin-phase-floor`](../prompts/levin-phase-floor/IMPLEMENTATION_STATE.md) ·
[`perturbation-sound-speed`](../prompts/perturbation-sound-speed/IMPLEMENTATION_STATE.md)

**Two** of these hold no open issue and are listed for their §4. `test-suite-runtime` closed
`transfer-remedial`'s `[08-3bessel-plot-cost-dominates-the-suite]` on 2026-09-19;
`radiation-oracle` closed `[01-general-w-normalisation-is-predicted-not-measured]` on 2026-09-20,
when `prompts/handover` prompt 01 measured $N(b)$ (§1.9 below). The `handover` board was created by
that prompt on 2026-09-20 and holds **seven** — two opened by prompt 01, two by prompt 02 the same
day, and **three opened 2026-09-23 by its A3 baseline pipeline run**, which is not a prompt: a read
of that run's cost found the shipped `QuadSourceIntegral` tolerance pair unreachable on production's
squeezed $(k, q, r)$ triples, and the user stopped the run. An eighth, **opened 2026-10-16 by a
measurement of a hard-killed run ahead of A3 v2**, a `runregistrykit` defect fixed in RunRegistryKit's
`v0.2.0`, was closed on 2026-10-19 by `rrk-v020-adoption` prompt 03, on that board's §4. A ninth was
opened on 2026-10-22 by the planning of its prompts 06 and 07, which make the Mac Studio ready for
A3 v2 and launch it, and a tenth the same day by prompt 06; an eleventh was opened on 2026-10-25 by prompt 08, after
the A3 v2 build, and a twelfth the same day by the diagnosis of the eleventh. Prompt 09 closed the twelfth on
2026-10-25, on that board's §4, and opened a thirteenth and a fourteenth. The
`datastore-readback` board was created by its prompt 01 on 2026-09-22; the audit that prompt ran
opened two and one of them has already closed on that board's §4. The `run-registry` board was
created by its prompt 01 on 2026-09-22 and holds **three** — one from prompt 01, narrowed by
prompt 02, and two opened by prompt 02 when it closed that campaign at 2 / 2. The
`datastore-portability` board was created by its prompt 01 on 2026-09-24. That prompt closed
`run-registry`'s `[04-sharded-store-paths-are-absolute-…]` on the `run-registry` board's §4, and it
opened two issues of its own. A third was opened the same day on the user's
layering decision after that prompt's review, and prompt 02 closed one of prompt 01's the same
day, on that board's §4. Prompt 03 closed the third the same day and opened one (§1.12). The
`store-fingerprint` board was created on 2026-09-24 by its audit, which opened eight (§1.13); its
prompt 01 closed one of them on 2026-09-25, on that board's §4, and its prompt 02 opened one the
same day. Its prompt 03 closed two the same day: `[00-inventory-run-prunes-unvalidated-rows-by-default]`
on its own §4, and `qcd-background-audit`'s `[03-qcd-inventory-does-not-report-the-representation]`
on that board's §4. Its prompt 04 closed `run-registry`'s
`[04-a-runs-product-is-named-but-never-fingerprinted]` the same day, on that board's §4. Every row
above is on a board. The three `handover` rows a document review indexed on 2026-09-19 without one
were opened on that board on 2026-10-25 by its prompt 03 (A3), which opened two more of its own. The `levin-phase-floor` board
(2026-10-25) holds nine issues of its own: two opened by its prompt 01, two by its prompt 03 (a third was closed at
G1 on 2026-10-26), one by its prompt 04 (a second was closed by its prompt 05a on 2026-10-26), three by its prompt 05
and one by its prompt 05a. The one opened in writing 05a was closed by 05a the same day.
The four other rows of §1.24 were assigned to it from other boards and stay on them. **It closed on 2026-12-12**; §1.24 says where its open issues went.

---

## 1. Assigned to a future campaign

Work is identified and owned; the issue is parked deliberately, not forgotten.

### 1.1 The hand-over campaign

The numeric→Liouville–Green seam of $T_k$ and $G_k$. The first eight are **one place** and must be
attacked together — prompt 12 of `source-remediation` could not separate their contributions by
measurement alone at production $x$. (`[11-stop-point-root-tolerance]` joined them 2026-09-12: the
numeric stop point $z_{\rm init}$ is a `root_scalar` root, so where the seam sits and how precisely
it is located are the same decision. `[08-handover-clamp-error]` and
`[12-handover-clamp-error-in-production]` closed 2026-10-25 with `handover` B1, so fewer than eight
remain.) Background reading:
[`docs/lg-phase-and-handover-followup-2026-09.md`](lg-phase-and-handover-followup-2026-09.md).

**Planned 2026-09-19 as [`prompts/handover/`](../prompts/handover/README.md)** — five workstreams.
**Started 2026-09-20:** prompt 00 (the Domènech reconnaissance) and prompt 01 (workstream **A1**,
the general-$b$ oracle) have landed, and the board
[`prompts/handover/IMPLEMENTATION_STATE.md`](../prompts/handover/IMPLEMENTATION_STATE.md) now
exists. Every row below still closes on the board named in its own line. The plan also draws in
`[12-phase-spline-error-grows-with-x]` (§1.4),
`[20-wkb-rows-consume-numeric-initial-data]` (§1.15 from 2026-09-26; closed 2026-09-29 by datastore-integrity prompt 07), `[00-consumer-anchoring-floor]` (§1.4; §1.24 since 2026-10-25; closed for $G_k$ 2026-10-26 by levin-phase-floor prompt 05),
`[02-consumer-phi-below-the-storage-granularity]` (§1.6; §1.24 since 2026-10-26; closed 2026-10-27 by levin-phase-floor prompt 06) and
`[01-general-w-normalisation-is-predicted-not-measured]` (§1.9); those rows are **not** moved here,
because none has changed status — except the last, which **prompt 01 closed on 2026-09-20**, on the
`radiation-oracle` board that owns it, emptying §1.9.

**Three rows were indexed on 2026-09-19 before they had a board row**, from a review of the
campaign documents (README §2 (o) and (p)). Prompt 03 (A3) opened them on the board on 2026-10-25,
with two of its own. Workstream **C2** owns `[03-gksource-policy-accepts-a-value-that-raises]` and
`[03-quadsource-policy-vocabulary-differs]`, and **B3** owns
`[03-gk-classification-is-diagnosed-and-ignored]`. **On 2026-12-18** the user re-scoped prompt 27 to C2 alone,
and B3 went to prompt 30 with the $G$ policy layer's removal. Prompt 27 Part B closed C2's two the same day, and
opened three `[27-…]` rows from its reading.

| Issue | Board | Hook |
|---|---|---|
| `[05-numeric-region-is-now-the-accuracy-floor]` | source-remediation — `handover` prompt 30 (assigned 2026-12-20) | A cubic spline loses 1–2 orders in its last two intervals, and the numeric grid *ended* at the hand-over. **Narrowed 2026-10-25** by `handover` 12 (B1): the numeric $T_k$ spline now runs two nodes past the switch node, and this entry's measure falls 7.4e-06 → 8.6e-07 in $T$, 2.7e-04 → 6.5e-05 in $dT/dz$. Open for what is not the hand-over: the numeric branch's interior floor (lever: `source_samples_per_log10z`) and the unchanged LG side. **Narrowed 2026-10-27** by `handover` 13 (B2): measured as a term of the seam's residue on the realistic fixture, $10^{-6}$–$1.4\times10^{-4}$ in $N$ (SEAM-RESIDUE.md §4.2). **Narrowed 2026-12-18** by `handover` 25: on production's producers, `Tnum` is 0.9985–1.0001 of the residue on `q-smooth` and up to $1.4\times10^{-4}$ in $N$ (SEAM-RESIDUE.md §8). Left to prompt 28. **Narrowed 2026-12-20** by `handover` 28: the consumer's $T$, up to $4.8\times10^{-5}$ (LambdaCDM) and $6.7\times10^{-5}$ (QCD) of the envelope at today's stop, is $\le 9.0\times10^{-7}$ at the minimum #1; D9 takes (d) now and widens the remedy to optimising where the hand-over happens. **Narrowed 2026-12-22** by `handover` 28a: it falls to $9.5\times10^{-9}$ (LambdaCDM) and $1.2\times10^{-8}$ (QCD) at $N = 1.5$, the provisional place (D10). |
| `[06-source-spline-residual-vs-handover]` | source-remediation — `handover` prompt 30 (assigned 2026-12-20) | $f$ oscillates at twice the transfer-function phase, so its spline is the worst of the three; 1.4e-04 of envelope on real rows, but $O(1)$ if the hand-over is allowed to fall to the bottom of `main.py`'s search window. **Narrowed 2026-10-25** by `handover` 12 (B1): the source spline no longer ends at the hand-over; that end interval moved A2's $N+9/8$ by up to 5.1e-03 (HANDOVER-B1.md §2.2). The interior residual and the window-bottom $O(1)$ are unchanged. **Narrowed 2026-10-27** by `handover` 13 (B2): the interior residual is the residue's largest term, 0.88–1.02 of it on `together` (93% of its $3.6\times10^{-3}$ at 980) and 1.22–1.26 on `T-first` (SEAM-RESIDUE.md §4.1). **Narrowed 2026-12-18** by `handover` 25: on production's producers, `f` is 0.91–0.99 of the residue on `together` (96% of $3.5\times10^{-3}$ at 980) and 1.11–1.13 on `T-first` (SEAM-RESIDUE.md §8). Left to prompt 28. **Narrowed 2026-12-20** by `handover` 28: $f$'s spline, up to $3.5\times10^{-4}$ (LambdaCDM) and $4.4\times10^{-4}$ (QCD) of the envelope at today's stop, is up to $2.6\times10^{-6}$ and $7.2\times10^{-5}$ at the minimum #1; D9 takes (d) now and widens the remedy to optimising where the hand-over happens. **Narrowed 2026-12-22** by `handover` 28a: $5.8\times10^{-8}$ (LambdaCDM) and $1.2\times10^{-5}$ (QCD, set by its discontinuity) at $N = 1.5$, the provisional place (D10). |
| `[11-stop-point-root-tolerance]` | GkTk-remedial | `find_phase_extremum`'s `root_scalar(xtol=1e-6, rtol=1e-4)` places the stop point only to $\sim10^{-4}z$, so $|G'|/(|G|\omega)$ there is 9.8e-6 (pre-prompt-11) to 6.5e-5, not the 1e-12 prompt 11 §3 asked to assert. Harmless downstream — `store()` rotates $(G,G')$ — but $z_{\rm init}$ is this root, so tightening it is a hand-over-campaign decision with a datastore regeneration attached. |
| `[03-numeric-g-consumer-spline-is-the-dominant-error-near-the-hand-over]` | tolerance-convergence — `handover` prompt 30 (assigned 2026-12-24) | The consumer of the numeric $G_k$ is a cubic `make_interp_spline` in $\log(1+z_{\rm source})$ over the **source-grid** nodes (`GkSourcePolicyData.py:654-680`), and its interpolation error is **1.6e-04 to 1.9e-04** of the envelope three e-folds inside the horizon and up to **9.4e-03** at four, where `main.py:1884` stops building the target — against **2.6e-07** for the solver at the production `(1e-10, 1e-8)`. Measured at 50 $k$ on three models, **version-2 grid at each cosmology's own anchor**, floor uncertainty 0.00 %, probe within 5.6e-12 of the exact $G$ on the control. It confirms review §10.1's inherited 1e-5–1e-4 and shows the "two orders" understates the dominance (×631 to ×37,700). The cause is spacing, not tolerance: the source lattice carries up to **1.24 rad** of $G$'s oscillation per interval there, and the density criterion that sets it is sized for the phase-residual spline, not for $G$. **Assigned 2026-09-17 on the user's D1 acceptance: the source grid's spacing at the hand-over is post-campaign work.** A design decision, not a tuning one — the density criterion gains $G$'s oscillation as a second consumer, the hand-over moves deeper, or `GkSourcePolicyData` splines the LG amplitude and phase instead. **Narrowed 2026-12-24** by `handover` 29: still 3.9e-3 and 2.6e-3 (medians) in consumed rows; below 1e-7 with $G$ at $N = 0$, which the user chose. |
| `[03-gk-classification-is-diagnosed-and-ignored]` | handover — owner **B3**, prompt 30 (assigned 2026-12-18) | `_classify_crossover` can return `quality="incomplete"` or `type="fail"` and **nothing acts on either**: `quality` is read only by a plot label, summary statistics, a dump trigger and `_classify_Levin`'s early return, and `main.py:3175-3205` feeds the row into the source-integral queue with no filter. Every `incomplete` route then raises inside `build_partition`, because $G$ has no clamp — `mixed`/`incomplete` sets `crossover_z` *above* `primary_WKB_largest_z`. The 462-row census found 7 `fail` rows (1.5 %); §5.5 records that the source integral did not reach them, which is luck rather than design. A fail-late contract. **Narrowed 2026-10-25** by `handover` 11: A3 v2's shipping grid has no `fail` or `incomplete` row (one `minimal`) — not exercised, still unenforced. Also: `_classify_crossover` has **no test** (`test_gk_source_policy.py` covers only `_classify_Levin`), and `main.py:2929` fires the dump without checking `--dump-incomplete`, so the Ray task dies of `TypeError` unobserved. |
| `[03-the-g-crossover-is-one-super-horizon-node-on-every-complete-row]` | handover — prompt 30b (assigned 2026-12-24) | On all 71 `mixed`/`complete` rows of A3 v2, `crossover_z` is one node, $3.12\times10^{15}$, super-horizon at every $k$, and the overlap is 8.8–17 e-folds, not README §2 (q)'s half e-fold. The seam that ships is not where B4 and D1 assume it is. For the user's ruling before B4 or D1 is written. **Narrowed 2026-12-24** by 29: both sides are good to 2e-7 or better there; decided by D11, and 30 closes it. |
| `[03-gksource-wkb-holes-above-the-primary-run]` | handover — prompt 30b (assigned 2026-12-24) | 12 of 1160 `GkSource` rows have a WKB hole above $z_{e4}$; one is what makes A3 v2's single `minimal` row. Small. |
| `[11-seam-band-rows-deviate-from-the-oracle-by-up-to-two-orders]` | handover | **Narrowed 2026-12-13** by prompt 15: at today's code the 96.9 and 20.5 rows agree; 42 seam-band rows at $z$ 1.1e10–1.1e11 still disagree, every one where `analytic_rad` is unconverged, plus 35 unresolved. Needs a converged reference. Not assigned. |
| `[19-the-phase-differs-across-junction-depths-where-a-break-point-changes-side]` | handover | Under option (d), $R$ to $z = 0.1$ differs across junction depths by $2.16\times10^{-4}$ rad ($T$) and $6.89\times10^{-5}$ ($G$) at the $k$ whose break point lies in $K$'s band at some depths only; for $G$ the stop's $\delta$ does not absorb it. **Decided 2026-12-15:** production fixes $n = 5$; $G$'s unexplained sum stays open. |
| `[26-depth-cap-unconverges-qcd-group-calls-whose-budget-is-met]` | handover | On QCD, 96 group calls report `converged` False only because a leaf is untrusted at `depth_max` = 20 with the budget met; they make `total_converged` False on 65 rows whose totals are right. A change would be 26R. Not assigned. |
| `[26-tksourcesegment-getattr-recurses-when-unpickled]` | handover | `TkSourceSegment.__getattr__` reads `_parent` before cloudpickle restores it, and recurses; any tool that reloads a captured call holding one needs a guard. Not assigned. |
| `[15-analytic-rad-is-unconverged-where-the-seam-band-disagrees]` | handover | The constant-$w$ oracle (`analytic_rad`, now `ConstantWSourceIntegral.value`, with its flag `converged`) reports itself unconverged on 605 of 6080 seam-band rows, `abserr` up to 342× its value, moving up to 0.68 between `rtol`s; it cannot judge `total` there. Not assigned. |
| `[25-the-g-term-and-the-stored-rows-grow-with-x-resp]` | handover | On production's producers, Part A's stored-row error grows as $(1.8$–$4.5)\times10^{-16}\,x_{\rm resp}$ ($3.75\times10^{-8}$ of the envelope at $10^8$), and the residue's `G` term as $x_{\rm resp}^{0.9\text{–}1.1}$ ($2.7\times10^{-9}$ in $N$ at $10^8$). Production's $x\sim4\times10^{12}$ not measured. |
| `[27-wkb-reference-production-z-init-lambdacdm-is-stale]` | handover | The test tree's LambdaCDM production $z_{\rm init}$ constant is $3.6\times10^{-13}$ off what the solver now gives, and its grid's digest is not A3 v2's. Not assigned. |
| `[27-the-default-lambdacdm-grid-stores-unconsumed-fail-rows]` | handover — prompts 29 and 30 (assigned 2026-12-18) | `main.py`'s default LambdaCDM grid writes a `fail` policy row at the top response node of all 50 $k$, by $(N-1) \bmod 12$ arithmetic; none is consumed. Explains POLICY-GEOMETRY's 7 "unexplained" `fail` rows. **Narrowed 2026-12-24** by 29: 30's check must be on consumed rows only. |
| `[27-classify-levin-builds-the-wkb-phase-twice]` | handover — prompt 30 (assigned 2026-12-18) | `_classify_Levin` builds the WKB phase for the diagnostic `Levin_z` that `_create_functions` builds again; cost only, not measured. |
| `[28-the-wkb-rows-keep-the-two-stage-phase-builds-fields]` | handover — prompt 34 (assigned 2026-12-18) | Both WKB producers still fill `stage_1_data`/`stage_2_data`, now cost bookkeeping under the old phase solve's names, and $T$ an always-empty `friction_data`; the factories keep their columns. No value depends on them. Cleanup of the old phase build, by the user. |
| `[28-a-declared-point-in-the-first-interval-below-a-stop-fails-the-bar-in-dt-dz]` | handover | On QCD at $k = 3.7\times10^5$, the maximum #2 puts $z = 1.19\times10^{10}$ in the first interval below the stop; the consumer's $dT/dz$ there is 10× prompt 18's bar. Matters only if the stop moves to #2 or shallower. **Narrowed 2026-12-22** by 28a: does not occur at $N = 1.5$, the provisional place. |
| `[28-the-b02-target-is-farther-from-e-than-its-own-o1x-at-x-980]` | handover | At $b = 0.2$, E is outside the Domènech target's own $O(1/x)$ at the three 980 rungs (1.4–33×) and `T-first` $10^5$; cancels in $D$, but E is uncertified there. |
| `[28-q-smooths-f-term-does-not-move-with-the-t-depth]` | handover | On `q-smooth`, $A_f$ is flat in the $T$ depth (0.55–1.4 of its $N = 3.5$ value), against the $x_T^4$ prediction; its source in $z$ is not located. **Narrowed 2026-12-22** by 28a: it does move, but only above $N = 1.5$. |
| `[28-the-2theta-self-fit-reads-1e-7-to-8e-4-at-some-qcd-k-at-every-stop]` | handover | Prompt 18's $2\theta$ self-fit reads $10^{-7}$–$8\times10^{-4}$ on QCD where its window ends at a declared point, the same at every stop and at odds with (c); not usable there. |
| `[28-the-dt-dz-control-is-12-to-21-percent-above-prompt-23s-q12]` | handover | Part A's control of prompt 23's Q12 agrees in $T$ to four figures but reads 1.12× (LambdaCDM) and 1.21× (QCD) in $dT/dz$; the splining code is unchanged since prompt 23, so it is what is measured. Not investigated. |
| `[28-which-outputs-a-record-keeps-is-not-decided]` | handover | Which of a registered run's outputs a record keeps; prompt 28's `out/` is 104 MB with its runs' `cells/`. The user's question, to revisit. |
| `[28a-the-stop-search-jumps-its-window-where-omega-is-small]` | handover — prompt 30a (assigned 2026-12-24) | `find_phase_extremum`'s step can exceed its window near $\omega_{\rm eff}^2 = 0$: it raises from $z_{e0}$, and from $z_{e1}$ returns the wrong maximum silently at two QCD $k$. No effect at today's $z_{e3}$ start. |
| `[28a-t-and-g-share-one-top-efolds]` | handover — prompt 30a (assigned 2026-12-24) | `TOP_EFOLDS` is one constant for both sectors, with no recorded reason; raising it for $T$, as $N = 1.5$ needs, recomputes every $G$ WKB row too. Top 0 asks for an attribute that is not stored. **Narrowed 2026-12-24** by 29: $G$ solves at tops 1, 0 and −1; the tops must now differ ($T$ 1.5, $G$ 0). |
| `[28a-the-consumers-omega-is-worst-at-its-first-node]` | handover — prompt 30a (assigned 2026-12-24) | The consumer's $\omega$, from its $\phi$ spline's derivative, is worst at the spline's end, and limits how shallow the hand-over can go in $dT/dz$. **Narrowed 2026-12-24:** splining the stored exact rate instead gains about 100 times on LambdaCDM and 10 on QCD at $N = 1.5$. |
| `[28a-tphase-passes-prompt-25s-level-on-q-smooth-at-shallow-depth]` | handover | On `q-smooth`, `Tphase` passes prompt 25's level at depths up to $N = 1.25$, by up to 22.8×, and sets the largest $\lvert D\rvert$ there; no reference covers that shape. |
| `[28a-the-numerical-side-has-a-floor-at-qcds-discontinuity]` | handover | On `QCD_Cosmology` the numerical side's $dT/dz$ and $f$ splines are worst beside a declared point; no depth moves that. **Narrowed 2027-01-02** by 29a: splitting the splines there would take $dT/dz$'s median from $1.9\times10^{-6}$ to $6.1\times10^{-8}$ and halve $f$'s. Not assigned. |
| `[28a-compute-refuses-a-hand-over-above-the-turning-point]` | handover | `TkWKBIntegration.compute()` refuses where the Liouville–Green $\omega_{\rm eff}^2 < 0$, though the exact phase solves there. No effect at $N = 1.5$. |
| `[28a-g-seed-comment-no-longer-describes-the-fixture]` | handover — prompt 30b (assigned 2026-12-24) | `G_SEED_EFOLDS_SUBH`'s comment says both factors hand over at one depth; in 28 and 28a $T$ moves and $G$ does not. **Narrowed 2026-12-24:** $G$'s depth is settled at $N = 0$; 30 corrects the comment. |
| `[29-a-source-node-at-the-hand-over-depth-is-decided-by-rounding]` | handover — prompt 30b (assigned 2026-12-24) | The cut is strict and the switch and sample limit inclusive, so a node exactly on the hand-over depth gives one bad row a $k$. None on the grids that ship. |
| `[29-the-test-oracles-exact-bessel-phase-miscounts-turns-at-small-x]` | handover | A test helper's whole-turn count is wrong at small $x$ for $\nu \ne 1/2$, partly in silence. No committed figure found affected. Not assigned. |
| `[29a-a-levin-call-ending-at-a-declared-point-reads-the-background-from-the-far-side]` | handover | On `QCD_Cosmology` a sub-interval that ends at a declared point reads $H$, $w$ and $c_s^2$ there from the other side; one sampled declared error missed by 1,204×, $1.1\times10^{-7}$ of its total. Not assigned. |
| `[29a-one-declared-error-fails-by-ten-times-on-a-one-sided-integrand]` | handover | The same call, with that fault removed, is still 10.5× its declared error from the reference, $10^{-9}$ of its total; cause not established. Not assigned. |
| `[29a-the-numerical-T-errs-by-6e-5-at-one-k-on-qcd-cosmology]` | handover | The $T$ solver errs by $6.0\times10^{-5}$ in $dT/dz$ at $k = 1.345\times10^7$, outside the horizon; smaller cases on `QCD_Consistent`. Cause not established. Not assigned. |
| `[29a-gs-consumed-phase-rate-differs-from-the-exact-one-by-two-parts-in-a-thousand]` | handover | On `QCD_Cosmology`, across $z = 4.253\times10^7$, the rate from $G$'s splines is up to 0.2 % off the exact one and moves stationary points; perhaps the accepted ripple, not tested. Not assigned. |
| `[29a-the-phase-sides-dT-error-jumps-between-neighbouring-depths]` | handover — for prompt 30a to read | The phase side's $dT/dz$ error changes about 4× between depths 0.025 e-folds apart, so two depths compared at one $k$ say little. Not assigned. |
| `[31-qcds-t-depends-on-where-it-starts]` | handover — prompt 31 (assigned 2026-12-24) | On QCD, $T$ moves by $1.9\times10^{-3}$ (median) to $5.8\times10^{-3}$ between a start 5 and 11 e-folds outside the horizon: $w$ varies there, and $c_s^2 = p/\rho$ does not conserve the curvature perturbation. Needs §1.16's first two rows settled: the sound speed alone leaves up to $1.7\times10^{-3}$. |
| `[00-tk-superhorizon-ic-series]` | GkTk-remedial — `handover` prompt 31 (assigned 2026-12-24) | $T = 1$, $T' = 0$ at 5 e-folds costs $2.5\times10^{-6}$ in $T$, the largest known error in the source integral away from QCD once 30 lands. A start at 8, or the series, removes it. |
| `[08-quadsource-knots-read-through-private-attributes]` | levin-phase-floor | `QuadSourceIntegral` reads the knots through private attributes; an object of another shape would give a short list silently (X10 checked the census) |
| `[06-ray-task-output-does-not-reach-the-launch-log]` | levin-phase-floor | A Ray task's warning may never reach a build's launch log; 06's warning grep found 0 lines, but no task printed, so it was not tested |

**Assigned here 2026-12-12**, at `levin-phase-floor`'s close, on the user's word: the three rows above
from that board, each on `handover`'s path (that board's §3 says how). They stay on the `levin-phase-floor` board.

### 1.2 The `QuadSourceIntegral` phase-groups campaign

`prompts/qsi-phase-groups` — one prompt, opened and completed 2026-09-11. `_three_bessel_Levin`'s
eight Levin calls were the last Bessel-phase consumer in the tree assembled by summing raw phases;
they now pass `BesselPhaseGroup.levin_theta()`.

| Issue | Board | Hook |
|---|---|---|
| `[06-analytic-rad-is-computed-at-the-callers-tolerance]` | qsi-phase-groups | **Narrowed 2027-01-01:** the oracle is now `ConstantWSourceIntegral.value`, with its tolerances in its own key. It is still computed at the source integrals' pair, and moves up to ×1.25e+06 more than `total` does; a fixed pair of its own is to be chosen. Measurement: `docs/tolerance-convergence/QUADSOURCE-READONLY.md` §2.1. |

Prompt 01's own three entries are all closed. The one thing it left behind is a *different* call
site and is indexed in §2 below.

### 1.3 The `AdaptiveLevin` Clenshaw–Curtis fallback campaign

| Issue | Board | Hook |
|---|---|---|
| `[10-levin-wholesale-cc-fallback]` | source-remediation | 2.65–3.56× wall clock for 1.00–1.44× integrand evaluations, i.e. per-region overhead, not wasted work. Route wholesale to Clenshaw–Curtis at the outset instead of bisecting into it. **Do not** re-add a threshold in `QuadSourcePolicy` — that is defect A4 in weaker form. |
| `[03-fallback-cost-on-difference-groups]` | levin-refactor | The total-variation gate now tests the Levin branch's eagerly computed comparison children too; structurally required, but raises evaluation counts 2.2–3.4× on three-Bessel groups. |
| `[04-roundoff-floor-can-be-infinite]` | levin-refactor | `phase_err`/`abserr_roundoff`/`total_err` can be `+inf` at an interior stationary point inside a strongly oscillatory Levin region. **Narrowed 2026-10-25 (`handover` A3 v2 findings §2.5):** five A3 v2 rows presumably store `total_abserr` = +inf; not confirmed against the store. **Narrowed again 2026-10-25 (`levin-phase-floor` 01):** confirmed — 558 rows, 803 group records, mostly zero-phase `q−r` and `Gqr` on $q = r$. **Narrowed 2026-12-12 (`levin-phase-floor`'s close):** at that campaign's 08 code no row and no call stores an infinite error at either `rtol` (08's Part D); `_roundoff_floor` still returns `+inf` by design. |
| `[04-theta-abserr-cc-branch-proxy]` | levin-refactor | The endpoint term is exact on a Levin region but a 50/50 split of a lumped proxy on a Clenshaw–Curtis one, which has no Levin antiderivative to weight by. |
| `[05-zero-width-span-raises]` | levin-refactor | `adaptive_levin_sincos((5.0, 5.0), …)` raises `ValueError` from `build_Levin_data()`; the early return the README describes does not exist. |
| `[06e-cc-declared-phase-term-is-a-crude-proxy]` | levin-phase-floor | The Clenshaw–Curtis fallback's declared-`theta_abserr` endpoint term uses an integrand-scale proxy for $|p|$; 99.4 % of the summed floor on 06e's census, the largest term on 38 % of floor-limited calls at `1e-8`. **Narrowed 2026-10-31** by 06f: a median 6× the call's first-order response (cancellation within a leaf; proxy 1.05×, combination 1.0×), and it reaches no call's request on 06e's census. Remedy for the user. **Narrowed 2026-11-01** by 06h: with the larger declaration the term is the largest floor term on twice as many calls (2,493 → 5,137 at `1e-7`), still at most 0.34 of a request |
| `[06g-node-limited-stop-can-end-a-call-refinement-would-converge]` | levin-phase-floor | 06g's $e' + |\sum E|$ combination and node-limited stop unconverge synthetic fallback calls far from the origin that the parent converged, where refinement lowers $|\sum E|$; none in the LiouvilleGreen draws. 06g §5's V8 counts it on the census **Narrowed 2026-11-03** by 06g's census: three calls lost at `1e-8`, none at `1e-7` |
| `[07-cc-interior-nodes-shift-with-a-rounded-midpoint]` | levin-phase-floor | Where ${\rm fl}(a+b)$ rounds, a Clenshaw–Curtis leaf's interior nodes all shift by up to half an ulp of $x$ (06e pinned only the ends): an error $\approx\delta(g(b)-g(a))$ per leaf, flat under splitting, measured by $E$. Explains 07's §2.2 failure at $10^{-10}$ on $[0,1]$, where the parent's dyadic leaves escape it. Remedy for the user after 07 |
| `[07-cc-fallback-ignores-a-reversed-span]` | levin-phase-floor | The Clenshaw–Curtis fallback weights by the span's length, unsigned, so a reversed `x_span` returns the forward value, not its negative; a Levin region keeps the sign. No production span is reversed; 07's window path keeps the sign |
| `[07d-cc-fallback-does-not-split-at-table-knots]` | levin-phase-floor | Heavily knotted group leaves show structure at the tables' knots, not noise; splitting at them lowers ${\rm CC}_{47}$'s error on ~76% of group leaves. V93T10 bounds them; accuracy and cost, not honesty |
| `[20-adaptivelevins-parent-comparison-tests-need-this-repositorys-history]` | handover → `AdaptiveLevin` (2026-12-17) | Five `AdaptiveLevin` tests run an earlier `levin_quadrature.py` fetched with `git show`, and each of those sources imports `utilities`. Blocks extracting `AdaptiveLevin` with its tests. |

**Five rows joined 2026-12-12**, at `levin-phase-floor`'s close, on the user's word: the fallback's residue
from that campaign. They stay on the `levin-phase-floor` board. `[20-adaptivelevins-parent-…]` joined
2026-12-17 from `handover`'s re-plan, on the user's word; it stays on the `handover` board.

### 1.4 The $T_k$ / $G_k$ numerical-precision campaign

Ran as [`prompts/GkTk-remedial/`](../prompts/GkTk-remedial/README.md) (2026-09-10 to 2026-09-13;
13 prompts plus seven follow-ups — 14, 15, 16, 17, 18, 19, 20 — **all twenty executed**).
`[07-phase-spline-chunking-precision]` was closed WONTFIX on the expectation that this campaign
**removes** the chunked splines — its prompt 08 has done so. The close-out measurements are
[`docs/gktk-remedial-verification.md`](gktk-remedial-verification.md); the rows below are what
prompt 13 left open.

| Issue | Board | Hook |
|---|---|---|
| `[12-phase-spline-error-grows-with-x]` | source-remediation | Stored-phase re-spline error $\simeq h^4x/384$, growing **linearly in $x$**; ~1 % of envelope extrapolated to production. **Reassigned here from §1.1** (2026-09-10): the campaign's prompts 09–10 evaluate the leading term from a table and spline only the residual. **Narrowed 2026-09-20** by `handover` prompt 02: measured end to end in `total` for the first time, to $x = 1.6\times10^8$, and it is **flat, not linear** — 4.08e-05–2.68e-03 against an $h^4x/384$ that rises by $10^5$ over the same ladder. Prompts 09–10's fix confirmed in `total`. |
| `[07-tk-per-object-cost-is-all-setup]` | GkTk-remedial | A `TkWKBIntegration` object at $k=3\times10^8$ costs 0.049–0.052 s, straddling prompt 07 §3 item 6's 0.05 s; all of it is setup. 5,840 of its 11,376 integrand evaluations build a per-$k$ residual table that, at one object per $k$, nothing amortises, and 5,536 are the leading table's off-grid anchor panel recomputed once per sample — the split prompt 14 applied to $\rho$ but not to $\tau_s$. **Widened by prompt 09:** the same recomputation would hit any consumer with an off-grid anchor, which is prompt 10's $z_{\rm init}$. |
| `[08-docs-scripts-reference-removed-chunking]` | GkTk-remedial | Two `docs/` reproduction scripts (`t5_spline.py`, `measure.py`) read `phase_spline` internals (`_chunk_list`, `_splines`, `_match_chunk`) that prompt 08 deleted with chunking; they documented the chunked tree they ran on and were not edited. |
| `[10-transfer-remedial-tolerance-comments-stale]` | GkTk-remedial | Five tolerance comments `8ba9159` wrote in `test_tk_source_functions.py` now describe the consumer re-spline prompt 10 deleted and quote numbers three to four orders above the new measurements. Not edited — `8ba9159`'s text was a stop condition for prompt 10 — and every assertion still passes. |
| `[13-scoped-run-driver-k-grid-literal]` | GkTk-remedial | `docs/source-remediation-verification/scoped_pipeline_run.py` matches a `main.py` k-grid literal that `f17f2d4` renamed to `NUMBER_SOURCE_K_VALUES`/`NUMBER_RESPONSE_K_VALUES`, so it finds zero occurrences and raises rather than running. The `source-remediation` Layer 2 is not reproducible by its own documented command; prompt 13 copied the driver into `docs/gktk-remedial/` rather than editing another campaign's file. |

---

### 1.5 The tolerance and convergence campaign

Planned as [`prompts/tolerance-convergence/`](../prompts/tolerance-convergence/README.md)
(2026-09-12; **rebased 2026-09-16 at `acd5b8e`, re-anchored the same day at `bc6dc97` onto the
tree `prompts/background-solver-robustness` left — six prompts plus the insertions 02a, 04b, 05b
and 06a; CLOSED 2026-09-18, all thirteen prompts landed**). **Prompt 06a closed the campaign on
2026-09-18** with `docs/TOLERANCE-CONVERGENCE.md` (the narrative close-out) and
`docs/TOLERANCE-PROVENANCE.md` (the durable deliverable README §1.2 asked for — one entry per
accuracy parameter in the pipeline, all 44 rows of `docs/tolerance-convergence/TOLERANCE-INVENTORY.md`
§5.4, each with the measurement, its floor, its cost and its citation, or a statement that its
provenance cannot be established). **Prompt 04b landed
the regenerated `convergence` block of `ComputeTargets/tests/wkb_reference_data.json` on
2026-09-18** — `recommended_scheme` `branch`, orders 4 / 4 / 4 / 4, `branch+knots` kept as a
control — repaired the two tests that read its reference floor as a threshold, and took
`QCD_BREAK_POINT_ALIGNMENT_TOL` from 1.5e-04 to 3.0e-14, closing
`[01-convergence-block-has-a-separate-generator]` and
`[04-convergence-floor-used-as-a-test-threshold]`. One reusable
convergence test applied to every accuracy parameter in the pipeline on all three models, anchored
to the constant-$w$ closed forms in `ComputeTargets/analytic_{Gk,Tk}.py`, and the parameters
decoupled so each quantity carries its own justified one. **Unblocked** by `prompts/GkTk-remedial`
prompts 18 and 19 (2026-09-13): the numeric ODE is split at the cosmology's declared
non-smoothness, *which* kind is the sector's choice, and `[17-qcd-reference-not-converged]` is
**closed**. `prompts/qcd-background-audit` then improved the same figures again — worst QCD
reference-convergence drift **7.08e-09** ($T_k$) and **3.67e-09** ($G_k$) against the 3.4e-08
criterion, zero offenders at all 50 production wavenumbers
(`docs/qcd-background-audit/PER-SECTOR-POLICY.md` §2, §4).

**The rebase changed the campaign's subject**
([`RECONCILIATION.md`](../prompts/tolerance-convergence/RECONCILIATION.md) scores every claim of the
2026-09-12 plan against the tree). The plan counted five compute targets sharing two constants
across four object types; measured, **eight** object types are keyed on an accuracy parameter, the
shared pair keys six of them, and of those six **only one uses the value it is given**. Two targets
the plan never mentioned are now in scope: `wavenumber_exit_time`, a live `root_scalar` in
$\log(1+z)$ that fixes where every grid begins, and `BackgroundModel`, whose three Gauss orders are
the largest instance of the case where the knob is an integer order rather than a tolerance.

**Prompt 02 took that count against the tree, 2026-09-16, and it is off by one in the same
direction.** [`docs/tolerance-convergence/TOLERANCE-INVENTORY.md`](tolerance-convergence/TOLERANCE-INVENTORY.md)
derives the keyed tables from `Datastore/SQL/Datastore.py`'s factory map rather than from any
document: **nine** object types are keyed on an `atol`/`rtol` pair, not eight — the ninth,
`OneLoopIntegral`, is a schema with no computation behind it — and two policy tables are keyed on
`Levin_threshold` besides. Every row of README §2 (a) is **confirmed**; what is wrong is the
count, and the campaign's own one-sentence summary, which says one of the six `(atol, rtol)`
sharers uses the value when **two** do. Seventeen accuracy parameters set the accuracy of a stored
quantity and sit in no lookup key at all, of which `[20-wkb-gauss-orders-not-in-lookup-key]` named
five. **Four of those five are now keyed** — prompt 05, 2026-09-18, closed that issue: the three
background Gauss orders and the two WKB sectors' $N_\rho$ are columns filtered on in `build()`,
and `RESIDUAL_WKB_REGION_MARGIN` is measured not to need one.

**Two cost figures this index previously carried were wrong and are corrected here.** (i) A QCD
$T_k$ numeric object is **8,986** right-hand-side evaluations under its own `BREAK_POINT_ALL`
policy, not ~31.5k: `qcd-background-audit` prompt 07 took the ~404 spline knots out of
`integration_break_points`, so the wider policy costs **+0.99 %** rather than +220 %
(`PER-SECTOR-POLICY.md` §5). (ii) The ~65,000-objects-per-model sector is $G_k$, not $T_k$:
`TkNumericIntegration` is one object per $k$, 50 per model. One decade of `rtol` at +23–25 %
evaluations is therefore free where it was measured and is the campaign's whole compute decision
where it was not.

| Issue | Board | Hook |
|---|---|---|
| `[04b-break-point-print-string-describes-a-superseded-block]` | tolerance-convergence | `test_background_tau.test_qcd_break_points` prints "the convergence block still records *n* knots, from before prompt 06". With the block regenerated by prompt 04b, *n* is the **current** interior-knot count (2,411, and the test measures the same), so the number is right and the characterisation is wrong. Nothing asserts on it and the assertion it sits beside is unaffected; it is recorded because prompt 04b's own commit made it stale, and its grant in that module was two constants, not a `print`. One clause to delete, for any prompt given that module. |
| `[00-three-production-grid-reproductions]` | tolerance-convergence | **Four** constructions in the test tree were each called "the production source grid" and are different grids. **Narrowed again by prompt 01, 2026-09-16**: the generations are now named and bit-identically hoisted into `wkb_reference.source_grid(SOURCE_GRID_V0/_V1/_V2, …)`, with no default, and the four sites repointed. What is left is the bare `production_source_grid` name, which **28 call sites in 20 files** outside that prompt's scope still import; all are v0 and correct, none says so. |
| `[01-density-criterion-imposed-outside-the-wkb-region]` | tolerance-convergence | `source_grid_spacing_profile` imposes the fourth-derivative spline criterion over `residual_node_range`'s band, which reaches **1.5–2.1 e-folds outside the horizon** — ~5 e-folds beyond the phase spline it protects. 69% of the samples v2 adds on QCD lie above horizon crossing for the smallest production $k$. **Narrowed 2026-09-17** — prompt 02a made the grid buildable without touching the band. **Correction, 2026-09-17: prompt 02a's guarded-node census was briefly recorded here as “the direct measure of the overreach”; it is not, and that claim is withdrawn.** All 53 guards are one node, interior to the band and sub-horizon in 42 of the 53 cases, at a declared break — `[02a-stencil-reaches-across-a-declared-break-before-the-mask]`. **This issue is still without a measurement**; the 69% figure above remains its only evidence. Unjustified rather than wrong; the decision remains **T7**.. **MEASURED by prompt 04, 2026-09-17, for the first time** (`ORDER-AUDIT.md` §8), and it is larger in e-folds and much smaller in consequence than the body claims: in the `Gk` sector **4 %–49 %** of the band's nodes are super-horizon with the band top **13.0 e-folds** outside on Radiation and LambdaCDM and 3.66 on QCD; in the `Tk` sector it is **zero at every wavenumber on every model**, $\omega_T^2 > 0$ already requiring the mode to be inside the sound horizon. Rebuilding the grid with `main.source_grid_spacing_profile` executed unmodified over a horizon-limited band costs **QCD 114 of 2,034 samples and the other two cosmologies none**. **Still unassigned**; the decision now has a cost to set against it. |
| `[02a-stencil-reaches-across-a-declared-break-before-the-mask]` | tolerance-convergence | `source_grid_spacing_profile` evaluates its five-point stencil (reach **2.0e-03** in $u$) over every band node **before** applying the declared-crossing mask (**6.0e-03**), so a node the criterion has already decided to discard is still evaluated and its arms land across the break, where $H$ steps and $\omega^2$ goes non-positive. This was a hard crash until `effb70b`. Measured: all **53** guarded cases on QCD at its own anchor are the **same** node, **1.000e-03** in $u$ from the third declared break, interior to the band and **sub-horizon in 42 of 53**. Because every guarded node is inside the mask, prompt 02a's guard changes **no `usable` outcome** and can alter no profile. But **the published grids' zero is lattice alignment, not construction** — LambdaCDM's anchor straddles the break at 7.582e-03 — so a change to `z_init` or `samples_per_log10z` could start guarding. Reordering the mask would have prevented all 53; it is unmeasured against the published digests. |
| `[02-oneloopintegral-is-a-ninth-keyed-object-type]` | tolerance-convergence | **README §2 (a) counts eight keyed object types; there are nine.** `OneLoopIntegral` carries `atol_serial`/`rtol_serial` as indexed non-nullable foreign keys into `tolerance` and filters on both, is registered, sharded and budgeted — and `main.py` never builds one, its `compute()` being a label-replacing stub with an inverted guard. Object count 0. Prompt 02 §8's stop condition: **unassigned, the user decides** whether prompt 05 decouples it, before any row exists to invalidate, or whether decoupling a target that computes nothing is premature. |
| `[02-shared-atol-doubles-as-a-float-comparison-epsilon]` | tolerance-convergence | `DEFAULT_ABS_TOLERANCE` is also a bare `fabs(a − b) <` epsilon at seven sites with no connection to the $G_k$ ODE (`GkSource.py:96`, `:104`, `:275`; `numeric_with_phase_cut.py:618`, `:737`, `:790`; `WKBtools.py:83`). Nothing is wrong at 1e-10; the hazard was that the prompt entitled to retune the constant would move all seven with it, in modules outside its file list. **Narrowed by prompt 05a, 2026-09-18:** it left the value at 1e-10 and gave the solver-reaching targets their own constants, so the pair is now *only* the epsilon — no object type keys on either name. Tidying, not a hazard. |
| `[03a-tk-numeric-excursion-is-sporadic-in-rtol]` | tolerance-convergence | `TkNumericIntegration`'s maximum envelope-relative error over the production grid is **not monotone in `rtol`**. Measured at 50 $k$ × 3 models × nine settings, v2 grid at each cosmology's own anchor, `BREAK_POINT_ALL`: worst over three models runs 3.36e-04 (`1e-8`), 6.60e-04 (`3e-9`), 9.08e-04 (`1e-9`), 5.76e-04 (`3e-10`), 1.31e-04 (`1e-10`), **3.88e-08** (`3e-11`). From `1e-9` down, **exactly one** of the 150 runs is above 3e-6 at each setting and it is a **different** run each time. It is prompt 17 §7 (b)'s step-selection accident, and `atol` selects which wavenumber draws it (median ≤2.1×, maximum up to 205×). So README §6.1's `rtol = 3e-11` is the loosest that clears *in this sweep*, not a bound. **The user accepted `3e-11` on 2026-09-17 with this caveat standing**, so it ships as a measured setting and not as a bound, and prompt 05's provenance note must say which. **Unassigned.** |
| `[03a-qcd-v2-grid-sample-count-is-not-reproducible]` | tolerance-convergence | Rebuilding the version-2 source grid at a perturbed anchor changes the **number of samples** on `QCD_Cosmology`: 2034 → 2032 / 2016 / 2022 / 2013 / 2029 / 2018 / 2025 at relative shifts of 1e-14 … 1e-6, while LambdaCDM stays at 1778 and Radiation at 2306 throughout. 1e-14 is six orders below the displacement the production anchor solve achieves. The base lattice cannot move at that shift, so what moves is the density criterion's **integer subdivision vector** — which removed one of the two options `[02a-grid-digest-not-reproducible]` offered (digest the determining data, "whose ties are a measured 6e-3 clear"), and means a QCD grid rebuilt elsewhere may hold a different *number* of redshift rows, not merely different bits. That issue **closed** with prompt 05a on 2026-09-18, on the tolerance ordering rather than on the digest, so this row is where the residue now lives: the digest is still bit-exact. **Unassigned.** |
| `[03a-scipy-rtol-floor-is-the-wrong-floor-for-a-root-solve]` | tolerance-convergence | `convergence_reference.SCIPY_RTOL_FLOOR = 100 eps` is `solve_ivp`'s clamp, and `TolerancePair.rtol_step_is_effective` applies it to **any** pair — including one driving `_solve_horizon_exit`, whose floor is `brentq`'s `4 eps = 8.88e-16`. So a root-solve `rtol = 1e-15` is reported as "silently ignored" when it is not; the measured displacement there is 7.11e-15, one ulp of $u$, which proves the step was applied. Cosmetic today; the hazard is a later prompt stopping its root-solve axis a decade early. The floor belongs to the method, not to the pair. **Unassigned, additive fix.** |
| `[03-outermost-z-source-is-not-the-least-favourable]` | tolerance-convergence | `gk_geometry` takes one source redshift per wavenumber, the outermost, "the longest and therefore the least favourable run", and prompt 03 §2.2 makes that the premise on which fifty runs per model **bound** a 29,000–58,000-object sector. Measured at 3 $k$ × 3 models × 7 source redshifts against converged references: **it is not the worst at any of the nine probes** (×1.01 to ×1.45), because the maximum is *flat* in $z_{\rm source}$ with no trend — what rises monotonically is the median, and what falls is the evaluation count. So the sweep characterises the sector to ~1.5× and does not bound it; no figure in `GK-NUMERIC-SWEEP.md` may be quoted as a maximum over the $(k, z_{\rm source})$ plane. Nothing turns on 1.5× against a 700× floor. **Prompt 03 §9's stop: the user decides** whether a genuine bound is wanted or whether the wording should say "representative". |
| `[00-gk-numeric-never-swept-and-carries-the-cost]` | tolerance-convergence | "The error is set by `rtol`" is one clean measurement in the 50-object sector and one `(atol, rtol)` diagonal in the 65,000-object one. $G_k$ numeric has never been swept in either axis, and review §10.1 puts the consumer spline that reads it two orders above its solver error — so the honest answer may be "tighten nothing". Assigned to prompt 03. |
| `[12-tk-numeric-atol-largest-k-excursion]` | GkTk-remedial → tolerance-convergence | Prompt 12's `atol=1e-13` left excursions above README §6's 3e-6 of the envelope that prompt 17 measured across the production grid: 3 / 13 / 8 of 50 wavenumbers on Radiation / LambdaCDM / QCD, worst 8.64e-4. **Re-taken by prompt 03a, 2026-09-17** on the version-2 grid under `BREAK_POINT_ALL`: **1 / 9 / 4**, worst **3.36e-04** — most of the improvement from the grid, not the policy — and `rtol = 3e-11` takes it to 0 / 150 and 3.88e-08. **The user settled the constant 2026-09-12: `1e-13` stays** — `atol` is not the lever. What remains is the `rtol` retuning. **Assigned (2026-09-12): `prompts/tolerance-convergence`**; its cost figures corrected at the 2026-09-16 rebase, and its sweep re-taken on the v2 grid. |
| `[06a-readme-and-config-comments-state-the-superseded-quadrature-rtol-regime]` | tolerance-convergence | README §6.2's `QuadSourceIntegral` row, the comment at `config/defaults.py:163` and the comment at `ComputeTargets/QuadSourceIntegral.py:1550` all still state `source-remediation` log 12's "`rtol` confirmed non-binding" finding, measured at `atol = 1e-25`. At the shipped `atol = 1e-32` the regime has inverted — `atol` is inert over twenty-eight decades and `rtol` is the only lever, moving `total` by ×274 over three decades (`docs/tolerance-convergence/QUADSOURCE-READONLY.md` §§4–6). The *value* is unaffected — `docs/TOLERANCE-PROVENANCE.md` records the current finding — but none of the three sites was in prompt 06a's file grant. **Next step:** a prompt given any of the three corrects the comment; README §6.2's rule-8 freeze bars moving a parameter, not correcting prose that is now factually wrong. **Narrowed 2026-10-02:** `a3-v2-readiness` prompt 01 corrected the `QuadSourceIntegral.py` site, and its review rewrote the `atol` comment; open on README §6.2's row alone. |

---

### 1.6 The phase-representation campaign

[`prompts/phase-representation/`](../prompts/phase-representation/README.md) (2026-09-13; two
prompts, **01 executed, 02 blocked; CLOSED at 1 / 2 on 2026-09-13**). Both close a defect that `prompts/GkTk-remedial` prompt 13
**measured and was forbidden to fix**, a verification prompt being barred from touching production
code. Both are about how a WKB phase is represented and reconstructed for a consumer: one in the
`(cycle count, remainder)` pair the producers store, one in the spline the consumers build. The
measurements are `docs/gktk-remedial-verification.md` §3.5, §3.6 and §3.7 and are re-runnable from
`docs/gktk-remedial/verify_production_path.py`. Prompt 01 closed
`[13-wkb-mod-2pi-cycle-count-inconsistent]` on 2026-09-13 — the cycle count now comes from the
exact `fmod` remainder and the production geometry is 0 inconsistent of 77,975. **Prompt 02
stopped** on its own §2 item 2 without changing production code: the remedy the remaining issue
names does not construct, and the issue's own attribution did not survive measurement. The
README §7 D2 decision was then taken on the evidence of
[`qcd-background-audit-2026-09.md`](qcd-background-audit-2026-09.md) — 404 of the 407
`BREAK_POINT_ALL` points are knots of the `T(z)` spline, so the remedy is upstream — and the
campaign was **closed**, its remaining issue passing to the `qcd-background-audit` campaign (§1.7). Close-out:
`docs/gktk-remedial-verification.md` §8.

Its one remaining row, `[02-consumer-phi-below-the-storage-granularity]`, was assigned to
`levin-phase-floor` on 2026-10-26 and closed there by its prompt 06 on 2026-10-27. The board's §4 is
the record.

---

### 1.7 The QCD background campaign

[`prompts/qcd-background-audit/`](../prompts/qcd-background-audit/README.md) (2026-09-13; twelve
prompts in four workstreams, closed at 12 / 12 on 2026-09-15 and **reopened the same day as
workstream E**, four more prompts, **all four of which have now landed: 16 / 16** — the ungated
chain 01–09 completed 2026-09-14, workstream D's prompts 10, 11 and 12 ran on 2026-09-15, prompt 13
closed the defect prompt 12 was forbidden to act on, prompt 14 gave a run a name and the grid's
construction a version, prompt 15 took prompt 12's density recommendation and prompt 16 retired the
samples-per-decade tag it left false). It
implements [`qcd-background-audit-2026-09.md`](qcd-background-audit-2026-09.md), which measured that
`QCD_Cosmology`'s temperature is a cubic spline over 500 points solved to `rtol=1e-4`, built as $T$
against $\log(1+z)$ and run across three points at which $T(z)$ genuinely **jumps** — so the
background carries a systematic **3.461e-08** relative error in conformal time, worth of order
**1.4e5 rad** at $k=3\times10^8$/Mpc against a 9.15e-04 rad floor. That error is **common mode
between every producer and every consumer**, which is why no test in the tree can see it and why
`docs/gktk-remedial-verification.md` §3.5 reads 1.00 ulp while §5 of the audit is true. The
campaign replaces the representation with a segmented entropy-factor spline (prompts 04–06),
collapses `BREAK_POINT_ALL` to 3 (07–08) — it was 407 when the audit was written and prompt 06's
node count took it to 2,414, **all but three of them knots of that auxiliary interpolant rather
than cosmology** — and adds the background-against-background test that would
have caught it (01). It was a **precondition for `prompts/tolerance-convergence`** (§1.5), whose
QCD half would otherwise have been measured against a background about to move; the campaign closed
and merged (`acd5b8e`) and that campaign was rebased on its result on 2026-09-16.

**Prompt 01 landed 2026-09-14** and that test now exists:
`CosmologyModels/tests/test_T_z_representation.py`, scored against
`CosmologyModels/tests/T_z_reference.py`, seven cases, no production file touched. It reproduced
the audit's 3.4605e-08 in conformal time in 0.013 s, and pins the branch joins below.

**Prompts 02–06 landed 2026-09-14, and T1 is closed.** The datastore can now see the
representation (`T_Z_REPRESENTATION_VERSION`, at **4**), the node solve is exact, the entropy
factor is what is tabulated, and it is tabulated **one spline per branch** with the segment edges
*bisected* onto the jumps at 3,000 nodes of order 5. $T(z)$ on the audit's probe set reads
**6.807e-11 / 3.237e-15 / 1.765e-16** against the shipped 7.177e-04 / 1.323e-05 / 1.890e-07, $H(z)$
on the production grid **1.690e-10 / 6.276e-15 / 2.804e-16**, and the conformal-time guard reads
**0.0** — the shipped background's $\int\mathrm{d}z/H$ is bit-identical to the exact background's
at all 17 digits, so the 1.4e5 rad at $k=3\times10^8$/Mpc is 0.000e+00 rad.

**Prompt 07 landed 2026-09-14, and G1 is closed.** `integration_break_points` declares the
equation of state's temperature crossings and nothing else: `BREAK_POINT_ALL` on the production
source grid is **3** (from 407 when the audit was written and 2,414 after prompt 06's node count)
and `BREAK_POINT_DISCONTINUITY` **2**, none of them a knot of anything, all three bit-identical to
prompt 06's bisected segment edges. The knots were dropped **on measurement, not on principle**: at
order 5 the first discontinuous derivative of the interpolant is the *fifth*, three levels below
the deepest one anything in the tree builds, and the observable residual across a knot is 6.3e-12
in $H$ against the **2.1e-04** the old 500-node cubic lattice carried. The QCD `BackgroundModel`
build falls from 16,580 integrand evaluations to **6,936** — 0.17 % above LambdaCDM's break-free
6,924 — with the references unmoved (they are adaptive quadratures and never saw the panel
structure), `cs_tau` and `friction_F` scoring against them unchanged to every digit printed and
`tau` moving 2.104e-15 → 2.254e-15, at 12 % of its 1.879e-14 floor.
`T_Z_REPRESENTATION_VERSION` is **5**.

**Prompt 08 landed 2026-09-14 and found "state (a)": the $T_k$ sector no longer needs
`BREAK_POINT_ALL`.** `GkTk-remedial` prompt 19 chose it on measurement — 3 of 50 QCD wavenumbers
above the 3.4e-08 convergence criterion with the jumps alone, worst 1.97e-07 — against knots
carrying the $10^{-4}$-level defect prompts 04–07 have since removed. Re-taken across the full
matrix (50 wavenumbers × 2 sectors × 2 policies × 3 models, 744 s,
[`per_sector_policy_remeasure.py`](qcd-background-audit/per_sector_policy_remeasure.py) →
[`PER-SECTOR-POLICY.md`](qcd-background-audit/PER-SECTOR-POLICY.md)): QCD $T_k$ converges at **all
50** under *either* policy (**7.08e-09** under `BREAK_POINT_ALL`, **8.85e-09** under
`BREAK_POINT_DISCONTINUITY`, zero offenders in both), $G_k$ improved to **3.67e-09** under both,
and the two models that declare nothing are **bit-identical between the policies** with prompt 19's
grid totals reproduced as exact integers. The wider policy now costs **+0.99 %** of the $T_k$
evaluations rather than +220 % — a QCD object is 8,986 where prompt 19 measured 31,521.
**Neither `BREAK_POINT_KIND` was changed**: they are in a datastore lookup key and the two policies
still differ by up to 2.86e-04 of the envelope on QCD, so that is README §7 **D5**, reported to the
user and not decided, with the recommendation to leave both alone. What *is* still load-bearing is
the **jumps**: with the declaration suppressed altogether, 19 of 50 QCD $T_k$ wavenumbers go above
the criterion, worst 9.61e-06.

**Prompt 09 landed 2026-09-14 and closed the ungated chain.** Verification only; no production file
in the diff and `T_Z_REPRESENTATION_VERSION` unchanged at **5**. The record is
[`qcd-background-verification.md`](qcd-background-verification.md), with a dated **§9** appended to
[`gktk-remedial-verification.md`](gktk-remedial-verification.md) (121 insertions, 0 deletions,
nothing at or above §8 touched). `verify_production_path.py` was re-run **unedited** at the base and
at the close: **every LambdaCDM number is bit-identical** — all six of its §3.5 rows, all six of its
§3.6 `theta_deriv` column groups and all six of its §3.7 rows, with §3.7 unchanged (0 inconsistent)
for both models — and `LambdaCDM(Planck2018)` and
`RadiationModel` are **byte-identical** over 7,007 `float.hex` lines across the whole nine-commit
span. The audit script's §1 and §2 — the equation of state — are character-for-character identical.
On QCD every producer number improved: all six $\theta_G$/$\theta_T$ rows fell towards their
representation floor — all six were above the script's printed `eps*|theta|_max` floor at the base,
by 1.07× to 5.94×, and three are now below it with the other three within 11 % of it — while `tau`
goes 2.104e-14 → **2.254e-15** and `cs_tau` 2.108e-14 → **2.212e-15**, and per-object build costs
$G_k$ 8,380 → **6,892** and $T_k$ 12,896 →
**11,532** integrand evaluations. **Two consumer rows went the other way**, by 4.25× and 4.39×
(§3.5's QCD $k=10^5$ pair, 8.1062e-06 and 1.3982e-05 rad), and the cause is measured rather than
guessed: the old `T(z)` spline's knot lattice smeared the equation of state's genuine step over ~4
production grid intervals, leaving **25.55 %** of it inside the crossing's own interval, where the
corrected background puts **99.84 %** of a step 2.78× taller there. That is
`[13-consumer-spline-crosses-eos-break-points]` seen undiluted — the campaign's one un-discharged
consequence, recorded as a miss of README §6.4's "nothing got worse" and left to **prompt 10**.
The counterpart is §3.6's QCD $T_k$ row at $k=10^7$, **1,413× better** and now carrying LambdaCDM's
own end-condition signature. Suites 11 → **30**, 339 → **359**, 148 → **148** (full set).

**Prompt 10 landed 2026-09-15 and re-attributed that consequence.** Verification and measurement
only; **no production file in the diff** and `T_Z_REPRESENTATION_VERSION` unchanged at **5**. It
re-took `prompts/phase-representation` prompt 02's measurement on the corrected background, scoring
**nine knot schemes** over all twelve (model, sector, $k$) rows with
[`consumer_knot_scheme_scan.py`](qcd-background-audit/consumer_knot_scheme_scan.py) (one command,
~120 s, no Ray, no datastore), and **none of them helps**: the repeated multiplicity-`spline_order`
($C^0$) knot vector the issue's own next step named is **2.09× and 2.10× worse**, per-segment
splines **5.00× and 5.06× worse**, and the best of four controls is 1.21× better against the 4.25×
and 4.39× that would have to be recovered. Prompt 02's kink fit, re-taken as the `GkTk-remedial`
board required, is still **window-dependent** — $[\varphi']$ moves two orders and changes sign
between 1-, 2- and 3-interval windows — which is the signature of smooth-but-*unresolved* data and
the reason a $C^0$ knot has no corner to turn. **What fixes it is samples**: refining the ±5 grid
intervals around the crossing by 2× (10 extra samples in 1,016) takes the two rows to **1.64 ulp**
and **74.60 ulp**, both inside the 1e-06 rad consumer target, where refining the crossing's own
interval alone stalls at 1.96×. The `theta_deriv` residue is split and attributed: the break points'
share is **35.8 % / 35.5 %** and only at $k=10^5$, while
`[02-consumer-phi-below-the-storage-granularity]`'s is **100 %** of the two QCD $G_k$ rows that miss
$10^{-6}$ (recovered $\varphi$ spans 6.0 and 2.0 ulp there; removing $\varphi'$ altogether
*improves* them 1.53× and 15.9×). `PrimitivePhase` therefore keeps `make_interp_spline`'s default
knots, on measurement, and the defect moves to the source grid. Record:
[`qcd-background-verification.md`](qcd-background-verification.md) §8. Suites 30 / 339 → **361** /
143 (fast set).

**Prompt 11 landed 2026-09-15 and closed it.** The production source grid now carries what the
cosmology declares: a pair straddling each of `QCD_Cosmology`'s three equation-of-state crossings at
a quarter of a grid interval, the eleven intervals around each refined by two, and the two equality
redshifts -- **41 extra samples in 1,732 (2.37 %)**, taking the two rows to **1.61 ulp**
(3.8296e-07 rad, $G_k$) and **65.78 ulp** (4.9012e-07 rad, $T_k$), both inside the 1e-06 rad
consumer target and both better than the campaign base. **The two straddling samples are not the
remedy on their own**: measured alone they buy 1.96× and 1.98× and leave both rows outside the
target, which is prompt 10's "the feature is three to five grid intervals wide" confirmed on the
grid actually built. The standoff was scored from 1/2 of an interval down to 1e-4 of one and is a
*fraction of the grid spacing*, not an absolute number -- below ~1/32 the pair saturates 1.5×--1.7×
**worse** than no pair at all, because the slope it implies drowns in
`[02-consumer-phi-below-the-storage-granularity]`'s storage granularity, which is why
`BREAK_POINT_STANDOFF = 1e-12` must not be borrowed for a sample location. LambdaCDM's grid is
**bit-identical, element for element**, and `main.py` gates the whole path on the cosmology
declaring something so that it stays that way. `winnow` now retains a protected set, and the grid
tags carry a digest of the grid's own values, which closes the equal-length collision and
**invalidates every stored object of eight types** -- the bill is quantified in log 11 §5 and
[`qcd-background-verification.md`](qcd-background-verification.md) §9.6. Suites 30 / 361 → **380** /
143 (fast set).

**Prompt 12 landed 2026-09-15 and closed the campaign, by measuring and recommending rather than
by changing anything.** No production file is in its diff, `T_Z_REPRESENTATION_VERSION` is **5**
before and after, and no grid was changed. The uniform `source_samples_per_log10z = 100` is wrong
in **both** directions: scored against the phase residual itself — not against $\varphi$ recovered
from a stored $\theta$, which is floor-limited by
`[02-consumer-phi-below-the-storage-granularity]` — the consumer's cubic misses the storage floor
by **7.86×** and **7.84×** in the top decade of the $T_k$ band at $k=10^5$ on LambdaCDM and QCD,
and has up to **2.1e+19** of headroom at the bottom of the range, the spacing being constant to
four digits across fourteen decades. The criterion that fixes it,
$h^4|\varphi''''|/384 \le \varepsilon$ with $\varphi' = -(1+z)C/(\omega+\omega_0)$, is
**computable before the grid exists** from $H$, $c_s^2$ and $k$ (0.01–0.27 s against
`compute_background`'s 0.599 s) and predicts the realised error **to ±2 %** over 500-odd intervals
in the $T_k$ sector on both models at all three wavenumbers. One universal envelope grid gives QCD
1,773 → **1,761** samples with every row at 0.14× its target, or **1,015** (1.75× fewer) at twice
today's spacing; LambdaCDM 1,732 → **1,634** or **842** (2.06× fewer). A second candidate —
equidistributing $\varphi$ itself — is **refuted** at 114,281 samples. Above $k\approx10^7$ none of
this is visible, the floor growing like $k$ while $\varphi$ falls like $1/k$. Audit §9's $k\tau$
bullet is discharged and the answer is that **no grid size exists**: the median response interval
advances 30 to 47 complete cycles at the smallest production $k$, and four samples per cycle would
need $6\times10^6$ to $1.8\times10^{10}$ times the response samples the grid carries. The two
issues below are prompt 12's; the first **is** the recommendation, recorded so that it outlives the
campaign, and the decision is the user's. Record:
[`grid_density_criterion.py`](qcd-background-audit/grid_density_criterion.py) (one command, 88.4 s,
no Ray, no datastore) → [`qcd-background-verification.md`](qcd-background-verification.md) §10.
Suites 30 / 380 / 143 (fast set), unchanged.

**Prompt 13 landed 2026-09-15 and closed the defect prompt 12 opened.** `BackgroundModel` splined
background quantities at **two** sites — `compute_background`'s order-5 fit of $\log H$ over a
padded, 3× refined copy of the source grid, and `_create_functions`'s cubic through the *stored*
samples — and neither was split at `integration_break_points`, while $H$ genuinely **steps** at two
of the three declared crossings. Both now fit **one spline per branch**, dispatching on
$u=\log(1+z)$ and refusing a branch too narrow for `order + 1` nodes rather than dropping the order
or fitting across the step. `epsilon` against a central difference of the cosmology's own `Hubble`
on the production grid: `T_LO` **2.036e-02 → 1.931e-09**, `T_120_MEV` **1.034e-03 → 4.070e-09**,
both inside the 3.907e-09 that holds away from a crossing, and the `EOS_T_LO` control
**1.609e-09 → 1.609e-09**, the same float. **Neither site is redundant** — the fit alone leaves
1.91e-04 at `T_120_MEV`. `BREAK_POINT_ALL` rather than the two jumps, on measurement:
`d_wPerturbations_dz` at `EOS_T_LO` is **346 % wrong** without the third crossing and 7.8e-04 with
it. The production configuration of the four-way table goes **2.4859e-05 → 5.8437e-08 rad** at QCD
$T_k$, $k=10^5$ (**425×**), the background's grid has stopped mattering (four cells agreeing to four
digits where they spanned 300×), and the maximum has left the crossing.
`T_Z_REPRESENTATION_VERSION` is **6**; the QCD fixture was regenerated (`rho_G` 7.278e-02 largest
relative move) while `tau`, `cs_tau` and `friction_F` did not move by a bit; integrand counts are
exactly unchanged; and every cosmology that declares nothing is **byte-identical**. Suites
30 / 380 → **392** / 148 (full set).

**Prompt 14 landed 2026-09-15 and closed the other thing prompt 11 left behind** —
`[11-background-model-not-keyed-on-the-source-grid]`, deleted from this index. A run is now **named
at write time** (`main.py --run-label`; a `store_tag` carried by and filtered on for everything the
run writes, in `TkProductionTag`'s manner) and **verified at read time**:
`SOURCE_GRID_CONSTRUCTION_VERSION = 1` names the grid's *algorithm* beside prompt 11's content
digest, `sqla_BackgroundModelFactory` gains `source_grid_digest` and `source_grid_construction`
columns and filters on both, and all six `extract_*.py` — whose exclusion the user lifted **for that
prompt only** — select on the run label and **refuse a mixture, naming every generation found**,
rather than picking. A pre-prompt-14 store cannot be computed into (a `RuntimeError` naming the
campaign, "regenerated", "no migration") and can still be **read**, reported as an unknown
generation — the archival requirement, with the measured limit recorded below. No background
number moves:
`T_Z_REPRESENTATION_VERSION` is **6** before and after and the production grid is **byte-identical**
(3,814 `float.hex()` lines, MD5 `d5ecc0aa85f38578d8c57c051d3f11e0`). Suites 30 / 392 → **424** / 148
(full set).

**Opened by prompt 15**, which closed
`[12-source-grid-density-is-uniform-over-a-curvature-that-spans-eight-orders]` — the user took
prompt 12's recommendation and the source grid's base density is now set by the measured curvature
criterion, under the cap `SOURCE_GRID_MAX_SPACING_FACTOR = 1.0` ("never coarser than the uniform
lattice puts there, anywhere"). QCD 1,773 → **1,996**, LambdaCDM 1,732 → **1,778**, the two rows
that missed their storage floor **7.86 → 0.69** and **7.84 → 0.11** ulp in the production
configuration, `SOURCE_GRID_CONSTRUCTION_VERSION` **1 → 2**, `T_Z_REPRESENTATION_VERSION` still 6
and no background value moved. Suites 30 / 424 → **439** / 143 (fast set):

| Issue | Board | Hook |
|---|---|---|
| `[15-the-edge-factor-is-applied-at-the-band-edge-not-at-the-consumers-own-end]` | qcd-background-audit | The criterion uses the cubic's *interior* error constant; prompt 15 measured the realised constant at the outermost intervals of a band at **9.9× / 4.3× / 1.2×** that (the not-a-knot end condition), and tightens the target there with `SOURCE_GRID_SPLINE_EDGE_INTERVALS = 3`, `SOURCE_GRID_SPLINE_EDGE_FACTOR = 10.0`. But a production `PrimitivePhase` spline ends at its object's own anchor, *inside* the band, where the same amplification applies and no tightening does — so such an end can carry up to 10ε where the criterion promises ε. Not measured in either direction. **Next step:** score one QCD $T_k$ object at $k=10^5$ at its own anchor against the residual oracle; log 15 deviation 3 costs both remedies. |
| `[15-the-grid-now-depends-on-the-wavenumber-sample-and-no-tag-says-so]` | qcd-background-audit | The grid was a pure function of $(z_{\rm init}, z_{\rm end}, \texttt{samples\_per\_log10z})$; the criterion's envelope is taken over every wavenumber the run serves, so it now also depends on the wavenumber sample — a hard-coded `NUMBER_SOURCE_K_VALUES = 50` at `main.py:3292`. Caught by the content digest and the construction version (different grids get different tags and `BackgroundModel` refuses the mixture). **Prompt 16 closed the tag half** (`SourceSamplesPerLog10ZTag`, which mislabelled the base density, is retired outright); **the wavenumber-set half is the user's explicit no-action decision** (2026-09-15, quoted on the board) — no `SourceKSampleTag`, bear it in mind at calculation time instead. Correctness unaffected. **Next step:** none. |

**Opened by prompt 14** — the first from a measurement it made in passing, the second in the
user's framing with nothing built towards it:

| Issue | Board | Hook |
|---|---|---|
| `[14-archival-read-stops-at-the-pre-gktk-value-columns]` | qcd-background-audit | Prompt 14's read path makes a **pre-prompt-14** store readable — the missing grid-identity columns are caught, the query re-issued without them, the row reported as an unknown generation. It does **not** make a **pre-`GkTk-remedial` 03/04** store readable: that refusal, on `BackgroundModelValue.tau_lo_Mpc`, is unconditional on both paths. Measured on the only datastore in the tree, which is exactly that old: the prompt-14 fallback fires and finds the row, then the `tau_lo_Mpc` message stops it. The two guards differ in kind — a grid identity is metadata never *recorded*, `tau_lo_Mpc` a value never *computed* — so softening the second means fabricating background values. **Next step:** if the oldest stores must stay archival, it needs a reader that stops at `BackgroundModel` and never asks for the value rows. A design, not a patch; nobody has asked for it. |
| `[14-no-archive-of-grid-construction-algorithms]` | qcd-background-audit | A datastore records *which* construction built its grid, but the **code** of a superseded construction lives only in git history, so a run written under version 1 cannot be re-derived once version 2 has replaced `build_z_sample` — which prompt 15 will do. Harmless today (there is one construction); it bites the first time someone wants to reproduce, rather than merely re-read, an archived run. Prompt 14 built nothing beyond the version integer that would be its key, deliberately: an archive means every retired constructor kept alive and tested forever. **Next step:** none proposed — the decision is the user's, and the first thing to settle is whether a retired construction must keep *running* or only be *readable*. |

**Narrowed by `background-solver-robustness` prompt 07 (2026-09-16):**

| Issue | Board | Hook |
|---|---|---|

**Opened by prompt 13**, which closed `[12-background-derivative-fit-grid-rings-at-a-step]`:

| Issue | Board | Hook |
|---|---|---|
| `[13-segmenting-costs-accuracy-on-a-grid-that-does-not-resolve-the-crossing]` | qcd-background-audit | A segment edge creates two *interior* spline ends that **cannot be padded** — beyond an edge lies the other branch, and the cosmology exposes no continuation past the crossing; at the stored-sample site the node set *is* the grid, so there is nothing to pad with. Accuracy at a crossing is therefore set by how close the nearest samples are, and on a grid that does not resolve one a cut is worse than the smooth fit it replaces: at the `EOS_T_LO` control `epsilon` goes **1.889e-09 → 8.190e-08** on the uniform base grid, **43× worse**, while on prompt 11's production grid it is the same float. Harmless today. **But `[12-source-grid-density-…]`'s cap-2× column is coarser than the base grid everywhere** and its §10.5 table was taken on a tree in which no spline was segmented. **Priced by prompt 15 and it did not bind** (2026-09-15): the cap that shipped only ever refines, so the production grid is a strict superset of the one this was measured on and the three-crossing row is 1.6896e-09 / 1.9824e-09 / 4.0453e-09, identical to the shipped grid's at two crossings and better at the third. **Open, narrowed:** the statement is still true and still unguarded. **Next step:** a test that pins that row, so a later coarsening announces itself. |
| `[13-crossing-neighbourhood-refinement-was-sized-at-k-1e5]` | qcd-background-audit | `SOURCE_GRID_BREAK_HALF_WIDTH = 5` and `SOURCE_GRID_BREAK_REFINEMENT = 2` were fixed by prompt 10's ladder at $k=10^5$, and prompt 10's "the crossing is a $k=10^5$ phenomenon" was scored against $\varphi$ recovered from a **stored** $\theta$, whose granularity at $k=10^7$ is 3.05e-05 rad — larger than the effect. Against prompt 12's residual oracle the production configuration at QCD $T_k$, $k=10^7$ reads **5.6892e-05 rad near a crossing**, **59.7 ulp** of the band's span against 0.008 ulp away from one ($G_k$ is 1.59 ulp, at the floor). It improved **7.9×** in prompt 13 and is in the same regime as the 65.78 ulp prompt 11 shipped and called a success, so not a regression — the statement is that the neighbourhood was sized for one wavenumber. **Prompt 15 did not take it** (2026-09-15): its §2 item 3 requires prompt 11's neighbourhoods to survive unchanged and its criterion masks the neighbourhood of every crossing out, so the density change cannot reach this figure. **Next step:** re-run prompt 10's ±$n$ × $m$ ladder at $k=10^7$ against the residual oracle, and say whether the half-width should depend on the band; it is a separate lever from the base density and sits beside it in `build_z_sample`. |

**Opened by this campaign and owned by no prompt of it.** The chain is closed, so each of these
waits on a prompt that has the right files in scope; the board holds the measurements.

| Issue | Board | Hook |
|---|---|---|
| `[00-eos-branch-joins-do-not-match]` | qcd-background-audit | `QCD_EOS`'s branch joins at $10^{16}$, 0.12 and $10^{-5}$ GeV jump by +1.395e-02, −3.744e-04 and −2.284e-03 in $g_s$, forcing steps in $T(z)$; the join at 0.002 GeV matches to 1.751e-11, and that asymmetry is the evidence the other three are a transcription defect. Origin of the 4.4e-04 jump in $H(z)$ at $z=4.24\times10^7$ that `GkTk-remedial` log 02 measured without attribution. **Upstream data fixture; pinned in a test by prompt 01 (2026-09-14), which confirmed every figure here to the digits quoted; not repaired.** The question for its authors is that campaign's README §7 D6. |
| `[04-unsplit-tk-run-now-meets-the-criterion]` | qcd-background-audit | `test_split_converges_where_unsplit_does_not` asserted that an unsplit $T_k$ numeric run *fails* the 3.4e-08 criterion at $k=4.972\times10^7$/Mpc. False since prompt 05: unsplit drift 1.0213e-06 → **2.2767e-08** (45× better) while the split run barely moved, so most of what the split rescued was the old representation's interpolation noise, not the jump in $H(z)$. First measured evidence that `BREAK_POINT_KIND = BREAK_POINT_ALL` may no longer be load-bearing — README §2 (f), §7 **D5**, and `BREAK_POINT_KIND` is in a datastore lookup key. One wavenumber of fifty; **not decided by prompt 05**. **Prompt 08 took the column across all fifty** (2026-09-14): unsplit, QCD $T_k$ is above the criterion at **19 of 50** wavenumbers, worst **9.61e-06** at $k=4.223\times10^7$ — this entry's own $k$ reads 2.91e-08 and passes, but it is not representative, so splitting at the **jumps** is still load-bearing and only the `ALL`-vs-`DISCONTINUITY` distinction is vestigial (7.08e-09 against 8.85e-09, zero offenders either way). **Narrowed, not closed:** the assertion in the tree is still pinned to a $k$ at which its original statement is false. **Next step:** re-point `test_split_converges_where_unsplit_does_not` at $k=4.223\times10^7$, where unsplit is 9.61e-06 against a split 5.60e-10; out of bounds for prompt 08. |
| `[08-gk-declared-split-buys-nothing-measurably]` | qcd-background-audit | The $G_k$ numeric sector splits at the declared jumps; prompt 08 measured what that buys on QCD — worst reference-convergence drift **3.67e-09** split against **3.52e-09** unsplit over 50 wavenumbers, zero above the criterion either way, 13,343 against 13,320 evaluations per object. Within the noise of the measure it buys nothing, unlike $T_k$ where suppressing the split puts 19 of 50 above the criterion. No action proposed: it costs 0.17 %, it is the mechanism $T_k$ needs, and `BREAK_POINT_KIND` is in a lookup key. Recorded so a later reader weighing README §7 D5 need not re-derive it. |

---

### 1.8 The background solver robustness campaign

Planned as [`prompts/background-solver-robustness/`](../prompts/background-solver-robustness/README.md)
(2026-09-16 at `f023eb8`; grown to **nine prompts in five workstreams** when the user decided
README §7 D2 — **and closed on 2026-09-16 with all seven authorised prompts landed**, 01–06 and 09;
workstream D, prompts 07 and 08, was **authorised by the user on 2026-09-16, after that
close-out, and has since landed in full — all nine prompts are now complete**). It implements
[`AUDIT.md`](../prompts/background-solver-robustness/AUDIT.md), which measured that
`LambdaCDM_GenericEOS._find_rho_equality` is an **unbracketed secant** at `xtol=1e-6, rtol=1e-4` —
two orders looser than the file's other two solves, which `prompts/qcd-background-audit` tightened —
that returns the right answer to **−4.00e-16** relative in one to three evaluations **because its
caller hands it the closed-form root**, not because its tolerances are adequate; and whose failure
mode (`ValueError` at −30 % of the guess, a `T(z)` bounds error from negative $z$ at −50 %) escapes
its own `converged` guard entirely. **The campaign changes no computed quantity**: both results are
printed with `:.4g` and discarded. What it buys is a solve correct by construction, a reachable
guard, and provenance `docs/TOLERANCE-PROVENANCE.md` can state — which is why
[`AUDIT.md`](../prompts/background-solver-robustness/AUDIT.md) §7 wants it to land **before**
`prompts/tolerance-convergence` prompt 02 runs, and that campaign has not started. **It did land
first**, and that campaign's 2026-09-16 re-anchor records the three solves as arriving already
settled, with provenance prompt 02 lifts rather than re-derives.

**Prompt 02 shipped that fix on 2026-09-16** and closed `[00-equality-solve-is-unbracketed-and-loose]`
on that board's §4: a $\sqrt2$ geometric bracket in $1+z$, clamped to the $T(z)$ representation's
own bounds at both ends and at the guess, then Brent at `xtol=1e-300, rtol=8.9e-16` — Brent's own
$4\varepsilon$ floor, and **not** the campaign's original `rtol=1e-14`, which was measured to stop
7 ulp from the independent reference because the residual is a cancellation between two densities
of order $10^{112}$ whose sign change spans several floats (the user amended that campaign's
README §7 **D1** on the measurement). The two matter–radiation roots moved **+3 and +1 ulp, onto**
the reference; the two matter–$\Lambda$ roots are bit-identical; both printed banner lines are
unchanged; `T_Z_REPRESENTATION_VERSION` stays 6.

[`RECONCILIATION.md`](../prompts/background-solver-robustness/RECONCILIATION.md) scores the audit
against the tree at `f023eb8`: **every figure reproduces to the digit**, and one conclusion does
not. Audit §2.1's *"the blast radius of this solve is two banner lines"* is true of the **solve**
and false of the **quantity** — `main.py:553-555` (`:549-551` before prompt 03) recomputes both
equality redshifts from the same closed forms and forces them into the production source grid,
whose content digest is a `BackgroundModel` lookup-key column, so on `QCD_Cosmology` they are
production sample locations inside a datastore identity.

**Prompt 03 wrote that down on 2026-09-16**, changing no production behaviour: one docstring
sentence in `main.py` and one new test. It measured the **three closed-form sites identical bit for
bit** on `QCD_Cosmology`, the pure-radiation stand-in and `LambdaCDM(Planck2018)`, on both pairs,
despite `LambdaCDM.py` reaching `math.pow` where the other two get the builtin; the production
source-grid digests are `a2c32f67` (QCD, 1,996 samples) and `60a3205a` (LambdaCDM, 1,778),
**identical at `7fdc49b`, `921f41c` and prompt 03's commit**; and README §7 **D2** option (iii) is
priced at a single measured number — substituting the solve's answer for the closed form in
`feature_z` takes the QCD digest to `4849552b` on a 7-ulp move in one sample of 1,996, invalidating
eight stored object types. The campaign recommended **(i)**; **the user decided (iii)** on
2026-09-16, since regeneration is not a cost in the build phase and the closed form at that site is
only accidentally right. That adds **prompt 09 and workstream E** to the campaign — nine prompts in
five workstreams.

**Prompt 09 shipped it on 2026-09-16 and closed the issue.** `BaseCosmology` now declares
`z_matter_radiation_equality` and `z_matter_lambda_equality`; `LambdaCDM` answers with the closed
form, which is exact for a model with no equation of state; `LambdaCDM_GenericEOS` answers with the
bracketed solve its constructor already ran; `main.py` asks and computes nothing, with **no
fallback**. The `QCD_Cosmology` production source-grid digest is **`4849552b`** at 1,996 samples,
moved from `a2c32f67` on **exactly one** sample (index 1540, +7 ulp) — the value prompt 03
predicted — and `LambdaCDM(Planck2018)` is `60a3205a` at 1,778, unmoved. No regeneration follows
(the user, 2026-09-16: this is the build phase).

**Prompt 06 closed the campaign on 2026-09-16.** All seven prompts authorised at that point
landed (01–06 and 09). **The user then opened README §7 D3's gate on 2026-09-16**, so workstream D
(07, 08) was authorised, and both prompts have since landed.
[`PROVENANCE.md`](../prompts/background-solver-robustness/PROVENANCE.md) settles all three of the
file's `root_scalar` sites in the shape `docs/TOLERANCE-PROVENANCE.md` will want, and
`prompts/tolerance-convergence`'s board and README §3.2 now point at it instead of carrying an
unowned bullet. **`AUDIT.md` §5's "fixing this changes no computed quantity in the pipeline" held
for workstreams A–C and was deliberately superseded by workstream E**, which the user added after
the audit was written: nothing moved through prompt 05 except the two matter–radiation equality
redshifts by +3 and +1 ulp *onto* the independent reference (both printed with `:.4g`, both banner
lines character-identical), and prompt 09 then moved the `QCD_Cosmology` source-grid digest on one
sample of 1,996 on purpose.

**Prompt 07 landed on 2026-09-16**, reporting `T_z_representation` in the QCD cosmology inventory
(see §1.7 above) and moving `ComputeTargets` to 452. **Prompt 08 landed on 2026-09-16**, the last
prompt on this board: it re-measured `test_wPerturbations.py`'s agreement figures (unchanged from
prompt 01), rewrote the module comment to describe the segmented entropy-factor representation
that replaced the 500-point $T(z)$ spline it used to describe, and tightened `AGREEMENT_RTOL` from
`1.0e-8` to `1.0e-14`. **Nothing on this board remains open or gated.**
`T_Z_REPRESENTATION_VERSION` is 6 at every commit; final suites `CosmologyModels` **39**,
`ComputeTargets` **452**, both OK.

**Opened by prompt 06 (2026-09-16):**

| Issue | Board | Hook |
|---|---|---|
| `[06-node-solve-comment-quotes-a-superseded-node-count]` | background-solver-robustness | `CosmologyModels/GenericEOS/LambdaCDM_GenericEOS.py:627`, inside the comment that justifies `_solve_T_z`'s `xtol=1e-300, rtol=1e-14`, says the solve is "paid once per node at build time (~500 nodes, 8.3 us each -- a few ms total)". `DEFAULT_T_Z_SPLINE_SAMPLES` has been **3,000** since `qcd-background-audit` prompt 06, and the measured count is **3,176** calls per `QCD_Cosmology(max_z=1e12)` construction — about **6×** the quoted figure, and the "a few ms" arithmetic follows it. Harmless: the figure is an aside inside an argument about *uncorrelated node scatter*, which the node count does not affect, and the tolerance is right for the reason the rest of the comment gives. But it is a stale figure inside a tolerance justification, which is the class of thing `prompts/tolerance-convergence` exists to remove. **Next step:** two numbers, in whichever prompt next has that file in scope; `prompts/background-solver-robustness/PROVENANCE.md` §1 already carries the measured count. |

**Opened by prompt 05 (2026-09-16):**

| Issue | Board | Hook |
|---|---|---|

**Opened by prompt 09 (2026-09-16):**

| Issue | Board | Hook |
|---|---|---|
| `[09-retire-tag-test-docstring-cites-a-superseded-digest]` | background-solver-robustness | `ComputeTargets/tests/test_retire_samples_per_decade_tag.py:29-32`'s module docstring says `test_source_grid.py` pins the production grids to "1,996 samples / digest `a2c32f67` (QCD) and 1,778 / `60a3205a` (LambdaCDM)". Since prompt 09 the QCD digest is `4849552b`; the count and the `LambdaCDM` half are still right. Harmless — that file asserts only `SOURCE_GRID_CONSTRUCTION_VERSION` and `T_Z_REPRESENTATION_VERSION`, the digest appears in prose explaining why it need not assert the grid, and the suite is green at 449 — but it is a stale figure in a docstring arguing that a prompt moved no grid. The file is not in prompt 09's permitted list. **Next step:** one word, in whichever prompt next has that file in scope. |

**Opened by prompt 02 (2026-09-16):**

| Issue | Board | Hook |
|---|---|---|
| `[02-bracketed-reference-is-not-the-exact-root]` | background-solver-robustness | README §3.1 makes the bracketed `brentq` reference "the anchor every measurement is scored against", and on the one pair where an exact oracle exists the anchor is the less accurate of the two. `match_rho` for matter = $\Lambda$ is exactly $\rho_{m0}(1+z)^3-\rho_\Lambda$, so the root follows in closed form from the model's own floats: at 60 digits it is `0.303423032996407410561312801228`. The closed form and the solve give `0.30342303299640738` (**−0.506 ulp, the nearest double**); `bracketed_reference` gives `0.30342303299640749` (**+1.494 ulp, the second-nearest, on the wrong side**). So `LAMBDA_CLOSED_FORM_ULP = 2` measures the reference's own error and the "−2.0 ulp" both logs report for that pair is the anchor, not the solve. Harmless — every assertion passes and the shipped answer is the better of the two — but three more prompts score in ulp against this anchor. **Next step:** prompt 03 reads it before scoring the three closed-form sites; re-wording README §3.1 around an exact oracle is a planning question and the user's, since it would change what prompt 01's tests assert. |

**Adopted from `qcd-background-audit`** — each named "whichever prompt next has these files in
scope" as its next step, and this is the first campaign that does
([`RECONCILIATION.md`](../prompts/background-solver-robustness/RECONCILIATION.md) §9.2). Each is
still that board's issue and closes on **its** §4. **All five have**: `[08-…]` by prompt 04,
`[07-t-photon-range-logic-recomputes-its-bounds]`,
`[06-t-photon-call-cost-needs-a-quiet-machine]` and
`[09-audit-script-section-5-prose-counts-the-wrong-set]` by prompt 05, and
`[03-qcd-inventory-does-not-report-the-representation]`'s `QCD_Cosmology` half by prompt 07 —
whose `BackgroundModel` half prompt 14 of that campaign widened it with stayed open, narrowed
(prompt 07's files-may-touch list did not extend there), until `store-fingerprint` prompt 03 closed
it on 2026-09-25.

### 1.9 The radiation oracle campaign

**All of this campaign's issues are closed.** The last,
`[01-general-w-normalisation-is-predicted-not-measured]`, closed on 2026-09-20 on
[its own board's §4](../prompts/radiation-oracle/IMPLEMENTATION_STATE.md): `prompts/handover`
prompt 01 landed the Domènech general-$b$ oracle and measured $N = -1.194214876033$ at $b = 0.2$,
constant over the nine fixture cases to 5.285e-13 and equal to the derived
$-(3+2b)^2/(2(2+b)^2)$ to 4.130e-13. The heading stays so that the board can be found.

### 1.10 The datastore read-back campaign

`prompts/datastore-readback` — opened 2026-09-22 after a resume of a 10 h 33 m run crashed reading
back a row it had written itself. Prompt 01 landed the one-line fix, built the static guard in the
new `Datastore/tests/` root, and swept every object factory; it opened two issues and fixed
neither, by that campaign's rule that a sweep repairing things silently cannot be reviewed.
`[01-backgroundmodelvalue-hubble]` was retired the same day as a **duplicate**: this index already
carried the same defect as `[03-backgroundmodelvalue-build-path]`, opened by `GkTk-remedial`
prompt 03 on 2026-09-11 and not noticed by prompt 01's audit. Both were closed on 2026-09-22 at the
user's direction — the real one on the `GkTk-remedial` board that owns it — and neither half turned
out to be the one-line fix it looked like.

Its one remaining issue, `[01-read-batch-is-outside-the-guard]`, was **assigned to
`prompts/datastore-integrity` prompt 04 on 2026-09-26**, and its row moved to §1.15. **That prompt
closed it the same day**, on this campaign's board's §4 (*"Extend the read-back guard to
read_batch and column existence"*); its row is deleted here. No issue remains open on this board.

### 1.11 The run registry campaign

`prompts/run-registry` — opened 2026-09-22 after a working session in which a three-hour
measurement was lost to memory, a run was orphaned with nothing on disk naming it, nineteen poll
loops accumulated that could never exit, a datastore died with a session scratchpad, and a resume
was exercised for the first time and crashed. Prompt 01 landed the `RunRegistry/` package, the
`var/runs/` layout, the lister and the six rules in `CLAUDE.md`. Prompt 02 adopted it in
`docs/gktk-remedial/scoped_pipeline_run.py` behind an opt-in `--register`, leaving
`realistic_large_x.py` outside the registry because its provenance hash is load-bearing.
**Prompt 03 closed the campaign on 2026-09-22 at 3 / 3**, splitting the manifest's overloaded
`checkpoint` field into a unit ledger and a `results` store.
On 2026-10-16 `runregistry-extraction` **transferred** `[04-runs-do-not-say-which-machine-produced-them]`
to RunRegistryKit, whose code it is since `v0.1.0`. RunRegistryKit closed it there on 2026-10-16
(`interrupted-runs` 01, `387c58f`), released it in `v0.2.0`, and `rrk-v020-adoption` 01 adopted that
release on 2026-10-18 (`0a27b0c`). Its row is deleted here; the board's §4 keeps the entry as the record.

| Issue | Board | Hook |
|---|---|---|
| `[01-var-runs-holds-unattributable-loose-files]` | run-registry | Four files — `run.out`, `run.pid`, `run.progress`, `realistic_large_x_cells.jsonl` — sit at the top level of `var/runs/` with nothing saying which run they belong to. Evidence; **must not** be moved, renamed or deleted. **Narrowed 2026-09-22** by prompt 02: all four are the successful `realistic_large_x.py` run of 2026-09-20, established from the file contents and the 10,772 s arithmetic. What is still open is that nothing on disk says so. |
| `[02-realistic-large-x-is-outside-the-registry]` | run-registry | `realistic_large_x.py` is deliberately not a registry client. Editing it by one character discards all sixty cells behind `REALISTIC-LARGE-X.md` and costs a three-hour recomputation; its records must **never** be re-stamped to preserve reuse. The row exists so the price is known before anyone proposes the change. |

### 1.12 The datastore portability campaign

`prompts/datastore-portability` was opened on 2026-09-24 to close `run-registry`'s
`[04-sharded-store-paths-are-absolute-…]`: a copied `ShardedPool` store opened against the
original's shards. **Prompt 01 closed it the same day**, on the `run-registry` board's §4. Shard
paths are now recorded relative to the primary. Legacy absolute records are read as siblings by
name and never as the absolute path, through one resolver shared with the audit tool. A missing
shard now raises before any actor exists. Its P0 measured the moved-store case on the old code,
which **opened silently** on empty, recreated shards instead of raising.
Prompt 02 landed the same day: `ShardedPool.copy_store` / `move_store` and `tools/sharded_store.py`
copy or move a closed store under a new stem and rewrite its `shards` rows, which closed
`[01-whole-store-rename-is-unsupported]` on the board's §4.
Prompt 03, the registry's version of that, was held on user decisions, and was released and written on 2026-09-24, once both were made.
Prompt 03 landed the same day: `RunRegistry/stores.py` owns the store sidecar, and `python -m RunRegistry store`
creates, adopts, copies and moves stores with it, which closed `[store-sidecar-manifests-have-no-owner]` on the board's §4.

Its two remaining issues were assigned to `prompts/store-retirement` prompt 02 on 2026-09-25, and
**that prompt closed both the same day**, on this campaign's board's §4. None is open.

### 1.13 The store fingerprint campaign

`prompts/store-fingerprint` was opened on 2026-09-24 to build what `run-registry`'s amended
`[04-a-runs-product-is-named-but-never-fingerprinted]` decided: a store's content fingerprint, as
digests in its sidecar, computed read-only from a structured inventory that names work items by
physical labels and tag sets. Its audit, `docs/store-fingerprint-audit.md`, opened eight `00-`
issues. Two of them, and the two issues from other boards above them, were assigned to its
prompts. Prompt 01 closed one, `[00-build-schema-reads-registration-before-its-none-check]`, on
2026-09-25 (that board's §4), and prompt 03 closed `[00-inventory-run-prunes-unvalidated-rows-by-default]`
and `qcd-background-audit`'s `[03-qcd-inventory-does-not-report-the-representation]` the same day
(the two boards' §4), so six `00-` rows remain below, each recorded here for its owner. Prompt 02
opened one more on 2026-09-25, the last row below, and it too is recorded here for its owner.
Prompt 04 closed `run-registry`'s `[04-a-runs-product-is-named-but-never-fingerprinted]` on
2026-09-25 (that board's §4), and its row is deleted. Prompt 05 narrowed
`[00-replicated-writes-can-diverge-across-shards]` the same day, by measuring the three original
stores, and opened none. **The user closed the campaign on 2026-09-25 at 5 / 5.** Its seven open rows
were **assigned to `prompts/datastore-integrity` on 2026-09-26**, and moved to §1.15. They stay on
this campaign's board, and close there.

### 1.14 The store retirement campaign

`prompts/store-retirement` was opened on 2026-09-25, when the user decided that a store is
removed by a registry operation that retires it, and never by `rm`: its files go, and its sidecar
stays behind as the record. Its audit, `docs/store-retirement-audit.md`, found the tree not ready
for that. A sidecar with no primary reads as broken. The history format cannot record a
retirement. `quadsource_atol_sweep.py --prepare` would overwrite the sweep store's tombstone. The
backup's primary names the live store's shards. And `CLAUDE.md` says the registry does not delete.
It opened three `00-` issues, each recorded here for its owner. It was also assigned two
`datastore-portability` issues, both to its prompt 02, which closed both on 2026-09-25 (one of
them also unblocked `--build --resume` of the A3 v2 store); their rows are now on that board's §4,
and are deleted here. Its prompts 01 and 03 each opened one more the same day, and the
orchestrator's review of its prompt 04 opened two. On 2026-09-26, after its prompt 05 retired the
two stores, the user assigned the three rows that are the campaign's own code,
`[03-the-package-docstring-…]` and the two `04-` rows, to its prompt 06, which fixed and closed all
three on the board's §4 the same day; their rows are deleted here. The other four stay unassigned.
**The user closed the campaign on 2026-09-26 at 6 / 6.** The four rows below stay open, each
recorded here for its owner. A fifth, in this campaign's code, was seen on 2026-10-02 when the user
retired `datastore-integrity` prompt 10's two stores. It had **no board row**: the user will set up
a campaign to own it, and its board takes the issue over. **Taken over on 2026-10-02 by
`prompts/a3-v2-readiness`**, whose board §3.2 now holds it; its row moved to §1.17. On 2026-10-12
`dk-and-rpk-migration` prompt 09 **narrowed** `[01-cross-filesystem-move-advice-…]`: the advice text
went to DatastoreKit, and SGK's half stays in the row above. On 2026-10-16 `runregistry-extraction`
**transferred** that half and `[00-a-copy-carries-its-sources-present-tense-fields]` to RunRegistryKit,
whose code they are since `v0.1.0`, and where both stay open (`docs/OPEN_ISSUES.md` §1.2 there). Their
rows are deleted here, and two rows remain.

| Issue | Board | Hook |
|---|---|---|
| `[00-a-sigterm-pipeline-run-is-recorded-as-failed]` | store-retirement | The 2026-09-23 A3 resume run is recorded `failed`, exit 1. The `handover` board says `killed`, and its launcher log holds a SIGTERM trace. `terminal_state` maps `SystemExit(15)` to `killed`, but this run left through `except BaseException`. One instance. |
| `[00-a-launch-log-lives-outside-its-run-directory]` | store-retirement | `var/bootstrap-a3-resume.log` is a strict superset of that run's registered logs, with 67 more lines, including the only SIGTERM record. It sits at the top of `var/`, attributed by nothing on disk. |

### 1.15 The datastore integrity campaign

`prompts/datastore-integrity` was opened on 2026-09-25, when the user asked that every known
datastore-integrity defect be fixed before the A3 v2 store is built, the first store meant to have
archival value. Its audit, `docs/datastore-integrity-audit.md`, re-verified the eleven open issues
in that class on four boards, all still present, and each wider than recorded. All eleven were
assigned to its prompts on 2026-09-26; each stays on its owning board, which carries an
**Assigned** line, and closes there. The audit opened three `00-` issues of its own, none assigned
to a prompt, and prompts 05c and 02 each opened one on 2026-09-28. Prompt 02 closed
`[00-replicated-writes-can-diverge-across-shards]` on 2026-09-28, and prompt 03 closed
`[02-wavenumber-exit-time-tolerance-is-an-inequality-key]`,
`[02-exit-time-lookup-runs-inside-the-subhorizon-loop]` and
`[03-integrationsolver-stepping-minimum-lookup]` on 2026-09-29, each on its owning board's §4; all
four rows are deleted. Prompt 03 also narrowed
`[05a-two-verification-scripts-still-query-the-exit-time-under-the-shared-pair]`, which was then
closed the same day on the tolerance-convergence board's §4, and its §1.5 row is deleted. The
orchestrator's review of prompt 03 opened one issue on 2026-09-29, closed the same day on this
campaign's board, and its row is deleted.
Prompt 06 closed `[00-quadsource-tq-serial-has-the-wrong-foreign-key]` on 2026-09-29, on the
store-fingerprint board's §4, and its row is deleted.
Prompt 07 closed `[20-wkb-rows-consume-numeric-initial-data]` on 2026-09-29, on the GkTk-remedial
board's §4, and its row is deleted; it opened two issues on this campaign's board the same day.
Prompt 08 closed `[00-quadsourcepolicy-rows-are-referenced-by-nothing]` on 2026-09-29, on the
store-fingerprint board's §4, and its row is deleted; it opened one issue on this campaign's board
the same day.
Prompt 09b closed `[07-wkb-value-reads-do-not-refuse-a-pre-07-store]` on 2026-09-30, on this
campaign's board's §4, and its row is deleted; it opened two issues on this board the same day.
Prompt 09c closed `[09a-quadsourcevalue-model-read-joins-every-source-under-its-labels]` on
2026-09-30, on this campaign's board's §4, and its row is deleted; it opened none.
Prompt 09d closed `[09b-inventory-report-renders-every-member-of-a-parent-set]` on 2026-10-01, on
this campaign's board's §4, and its row is deleted; it opened one issue on this board the same day,
which the user assigned to prompt 10.
Prompt 10 closed `[09d-distinct-lines-test-is-satisfied-by-the-label-it-cannot-police]` on
2026-10-02, on this campaign's board's §4, and its row is deleted; it opened four issues on this
board the same day, three below and one assigned to `handover` (§1.1).
**The user closed the campaign on 2026-10-02 at 12 / 12.** The eleven rows below stay open, each
recorded here for its owner. **Four of them were assigned to `prompts/a3-v2-readiness` on
2026-10-02**, with the one first assigned to `handover`, and their rows moved to §1.17; seven stay
below.
On 2026-10-12 `dk-and-rpk-migration` prompt 09 transferred `[00-the-inventory-cannot-see-a-serial-split]`
to DatastoreKit, where it stays open (`docs/OPEN_ISSUES.md` §1.2 there); its row is deleted here.

| Issue | Board | Hook |
|---|---|---|
| `[00-oneloop-factory-cannot-round-trip-a-row]` | datastore-integrity | **Narrowed 2026-09-28** by prompt 05b: `store()`'s `validated` key to no column is fixed. `OneLoopIntegral.build`/`read_batch` still put no `source_serial` in the payload, which the target reads. For when `OneLoopIntegral` is built. |
| `[00-the-5pt0-policy-pair-is-created-and-never-used]` | datastore-integrity | `main.py` creates `GkSource_policy_5pt0` and `QuadSource_policy_5pt0` and uses neither. An author's decision. |
| `[05c-read-back-guard-cannot-see-reads-in-a-comprehension]` | datastore-integrity | The read-back guard walks a comprehension's element before its target is bound, so a row read inside a comprehension is never checked (`redshift`/`wavenumber`/`QuadSourcePolicy` `read_table`, seven `validate_on_startup` sites). Nothing missed today; the fix is the guard's. |
| `[09b-gksource-members-are-not-checked-against-their-rows]` | datastore-integrity | `GkSource.store()` writes its `GkSource_parents` members unread: nothing checks each names rows for the source's `k` and model at its own `z_source`, or that its WKB row starts from its numeric row. Inert in the pipeline, where `compute()` asserts the set. |
| `[10-distinct-lines-test-cannot-fail-for-three-labelled-classes-on-the-fixture]` | datastore-integrity | The amended distinct-lines test compares within a tag set, and the fixture holds one record per tag set of `QuadSource`, `GkNumericIntegration` and `GkWKBIntegration`, so it cannot fail for them. 09d's pair tests cover them. |

### 1.16 The perturbation sound-speed campaign

[`prompts/perturbation-sound-speed/`](../prompts/perturbation-sound-speed/README.md) was seeded on 2026-09-29 with an audit and
planned on 2026-12-24: two prompts, landed on 2026-12-26 and 2026-12-28. It switched the $c_s^2$ that the transfer function reads from $p/\rho$ to
$dp/d\rho$, and nothing else, and certified it with rehearsal pairs. **It comes before `handover` 29a, 30a and 30b** (`handover` README §3). Its planning found a separate
error that the switch does not cure, closed on 2026-12-30 by §1.27's campaign.

| Issue | Board | Hook |
|---|---|---|
| `[00-the-matter-weighting-of-cs2-is-p-over-rho]` | perturbation-sound-speed | `wPerturbations` weights the plasma by $\rho_r/(\rho_r+\rho_m)$ on every model, which is $p/\rho$ and not $dp/d\rho$. Left alone by the user's decision; effect on the source integral not measured. |
| `[02-gkwkb-metadata-reused-is-not-declared-volatile]` | perturbation-sound-speed | `GkWKBIntegration.metadata.reused` depends on scheduling but is not declared volatile, so `store_value_diff` exits 1 on two builds that agree in every value. No value is wrong. |
| `[02-qcd-levin-integrals-take-longer-per-evaluation]` | perturbation-sound-speed | After the switch the QCD source integrals' Levin part took 23 % longer for 3 % more evaluations. Cost only; cause not shown. **Narrowed 2026-12-30:** the after side repeats to 0.4 %, so it is not scatter. |

### 1.17 The A3 v2 readiness campaign

`prompts/a3-v2-readiness` was opened on 2026-10-02, when the user asked what remained to fix before
the A3 v2 LambdaCDM store is built, and decided that seven defects are fixed first, by one campaign.
Five of them stay on the `datastore-integrity` board, which carries an **Assigned** line for each,
and close there; one of the five had been assigned to `handover` the same day, and was reassigned.
The sixth, seen when the user retired `datastore-integrity` prompt 10's stores, had no board, and is
taken over by this campaign's. The seventh was opened by this campaign's plan. Its audit, prompt 00,
measured the three mechanisms the held prompts rest on (2026-10-02), and opened two more; a third
was opened when 02 was written. Prompt 04 opened four (2026-10-03); the user closed one the same day.
Prompt 07, the rehearsal of A3 v2's launch, opened three (2026-10-04). Prompt 07a closed one of
them the same day, the tensor-source reader's, and opened one.
**The user closed the campaign on 2026-10-04 at 10 / 10.** The nine rows below stay open, each
recorded here for its owner.
On 2026-10-12 `dk-and-rpk-migration` prompt 09 transferred two of the nine, `[00-a-new-stores-first-open-…]`
and `[00-a-drop-action-drops-…]`, to DatastoreKit, where both stay open (`docs/OPEN_ISSUES.md` §1.2
there); their rows are deleted here. On 2026-10-16 `runregistry-extraction` transferred
`[04-a-signal-inside-a-heartbeat-write-…]` to RunRegistryKit, whose code it is since `v0.1.0`.
RunRegistryKit closed it there on 2026-10-17 (`interrupted-runs` 02, `2bf9c72`), released it in
`v0.2.0`, and `rrk-v020-adoption` 01 adopted that release on 2026-10-18 (`0a27b0c`). Its row is
deleted here; the board's §4 keeps the entry as the record.

| Issue | Board | Hook |
|---|---|---|
| `[07a-the-quadsourceintegral-extractor-reads-a-quadsource-miss-unchecked]` | a3-v2-readiness | `extract_QuadSourceIntegral_data.py` hands a labels-only `QuadSource` miss to `plot_QuadSourceIntegrand` (fails on `source.z_sample.max`, `z_sample` is `None`) and to its own `plot_tensor_source` (fails on `values`), neither naming the pair. Its pairs are in stored order, so only a row truly missing reaches it (read, not measured). Not assigned. |
| `[07-a-killed-builds-ray-agents-outlive-the-driver]` | a3-v2-readiness | After a killed `--build` exits 143, its Ray dashboard and runtime-env agents are orphaned to pid 1 and exit on their own 1–2 min later (measured at loads 65–123); `pgrep 'gcs_server\|raylet\|ray::'` can miss the runtime-env agent. A3 v2's post-kill check must wait for them by pid. Not assigned. |
| `[07-stage-counts-cannot-label-a-run-of-any-prompt-but-10]` | a3-v2-readiness | `docs/datastore-integrity-verification/stage_counts.py` labels columns by splitting the run id on `-10-`, so it raises `IndexError` on any other prompt's runs; 07 wrapped its `read`. Verification tool only. Not assigned. |
| `[04-a-sigterm-during-ray-init-meets-rays-handler-not-the-drivers]` | a3-v2-readiness | A `SIGTERM` during the ~2.3 s of `ray.init` reaches Ray's own handler, before the driver's exists, so it is recorded by `terminal_state`: `killed`/15 or `failed`/1, exit 15 or 1, not 143 (read, not measured). Not assigned. |
| `[04-the-sweeps-run-child-shares-the-sigterm-and-cluster-address-defects]` | a3-v2-readiness | `quadsource_atol_sweep.run_child`, left unchanged by prompt 04, still calls `ray.init` with no `address` (refused beside a `ray start` cluster) and installs no handler (a `SIGTERM` in a wait is `SystemExit(1)` under absl's alarm). Not A3 v2's path. Not assigned. |
| `[01-reader-tolerance-agreement-does-not-scan-object-read-batch]` | a3-v2-readiness | `test_main_plumbing.ReaderToleranceAgreementTestCase` reads only `object_get`/`object_get_vectorized`, so a reader's `object_read_batch` of a tolerance-keyed target is never compared with `main.py`. Today's one instance, the `QuadSourceIntegral` extractor, is pinned by `test_quadrature_tolerance_pin.py`. Test gap; does not block A3 v2. |

### 1.18 The datastore-generic campaign

`prompts/datastore-generic` was opened on 2026-10-04, when the user found that `ShardedPool` names
project tables and decided that the datastore layer is made generic again and that every fallback
for a store written by older code is deleted, through the campaign. Its audit
(`docs/datastore-generic-audit.md`) opened three issues, one of them a defect in current code,
`[00-old-store-refusals-misfire-on-any-database-error]`, closed by prompt 01. On 2026-10-05
`datastore-integrity`'s `[07-drop-actions-list-a-parent-table-before-its-children]` was assigned to
prompt 06, which closed it there on 2026-10-06. Prompt 09 closed
`[00-the-generic-datastore-layer-hard-codes-project-schema-facts]` on 2026-10-06, with the guard
that keeps the layer generic.

The campaign **closed on 2026-10-06 at 9 / 9**, when its closing rehearsal rebuild reproduced
`dbd8a51`'s fingerprint. Its three remaining issues were decided by the user the same day and
**assigned to `prompts/datastore-generic-followup`**, and their rows moved to §1.19. They stay on
this campaign's board, and close there. All three are now closed (§1.19), so
this campaign has no open issue.

### 1.19 The datastore-generic follow-up campaign

`prompts/datastore-generic-followup` was opened on 2026-10-06 to carry out the user's decisions on
the three issues `datastore-generic` left open (§1.18). Each prompt closes one, on
`datastore-generic`'s board. Writing it found that the drop issue undercounted: foreign keys miss
the references `QuadSourceIntegral` and `GkSource` declare without one (its README §0.2).
Prompt 01 closed the drop issue on 2026-10-07: a read-write pool now refuses such a drop.
Prompt 02 closed the resolve issue the same day: `resolve()` now gives `None` for an absent nullable
parent.
Prompt 03 closed the closed-store prefix issue the same day: each refusal states its prefix once, and
the reader wraps its own. **The campaign is closed at 3 / 3, and no issue is open here.**

### 1.20 The dk-and-rpk-migration campaign

`prompts/dk-and-rpk-migration` was opened on 2026-10-11 to adopt `datastorekit` and `raypoolkit` in
SGK, with a fingerprint rehearsal before the first swap and after each. Its prompt 02, the start-tree
rehearsal R0, opened two (2026-10-11); its prompt 04, the `datastorekit` swap, opened two more
(2026-10-11). **Its prompt 09 closed both of those on 2026-10-12**, on the board's §4: the 23 prose lines
are rewritten, and the six `docs/` probes (the user chose to repair them) import `factories` from
`config.datastore`; their rows are deleted here. It also handed the four issues inherited from the
layer to DatastoreKit: three transferred whole (§1.15 and §1.17), one narrowed (§1.14). The two rows
below stay open, unassigned.

| Issue | Board | Hook |
|---|---|---|
| `[02-the-policy-statistics-block-orders-its-lines-by-completion]` | dk-and-rpk-migration | `main.py`'s `GkSourcePolicyData SUMMARY STATISTICS` prints dicts filled in Ray completion order, so its line order varies between runs of one tree (R0's reference vs its own `resumed-b`); counts identical. L4's and 08's "line for line" can fail on order alone. Not assigned. |
| `[02-07s-store-soundness-calls-read-inventory-without-its-registry]` | dk-and-rpk-migration | `docs/a3-v2-readiness/rehearsal/store_soundness.py` calls `read_inventory(primary)`, which needs `factories` since `19f07ee`: `TypeError`. README §4.1 names it; R0 ran a copy under `docs/dk-and-rpk-migration/rehearsal/`. Verification tool only. Not assigned. |


### 1.21 The runregistry-extraction campaign

`prompts/runregistry-extraction` was opened on 2026-10-12, when the user decided that SGK's
`RunRegistry/` moves to a repository of its own, RunRegistryKit, before the A3 v2 compute run, with
the store fingerprint's encoding and algorithm moved to DatastoreKit under a version of their own
(`docs/runregistry-extraction-audit.md`). Its plan opened two issues from the audit, both assigned
to its prompt 06; the second is a DatastoreKit defect, reported by the campaign's brief to
DatastoreKit. A third was opened the same day after R0, by the plan's amendment that adopted the
shared rehearsal lock (its README §4.1). It was assigned to `handover` the same day, and its row
is in §1.1. A fourth was opened on 2026-10-14 at E1, from DatastoreKit's `v0.4.0` note, and ruled by
the user the same day. A fifth was opened on 2026-10-15 at E2, in writing prompts 05–08, and assigned
to the campaign's prompt 09. Prompt 06 closed the first, the second (SGK's half) and the fourth on
2026-10-15; their record is the board's §4. A sixth was opened the same day in 06's review, a
RunRegistryKit defect seen in passing, and assigned to prompt 09 to hand over with the fifth.
Prompt 09 closed the campaign on 2026-10-16 and closed none of the rest: it placed the fifth's four and the sixth
against `runregistrykit` at `v0.1.0`, found all five in the package, and drafted them for RunRegistryKit in a
brief, so both rows stay until the user has handed it over.
**The user handed the brief over the same day**, and RunRegistryKit accepted all five, declining none
(its `inherited-issues` board, `docs/OPEN_ISSUES.md` §1.2 there). The fifth closed and the sixth closed
as transferred, on the board's §4, and the four moved to their own boards' §4 as transferred,
two of them still open in RunRegistryKit (§1.14) and two since closed there, released in `v0.2.0` and
adopted by SGK in `rrk-v020-adoption` 01 (§1.11, §1.17). **No row remains in this section**; the
campaign's one open issue was the third, in §1.1, and `handover` prompt 05 closed it on 2026-10-16
on this campaign's board, §4. **The campaign has no open issue.**

### 1.22 The rrk-v020-adoption campaign

`prompts/rrk-v020-adoption` was planned on 2026-10-18 to move SGK's `runregistrykit` pin from
`v0.1.0` to `v0.2.0`, RunRegistryKit's `interrupted-runs` release, before the A3 v2 compute run
([board](../prompts/rrk-v020-adoption/IMPLEMENTATION_STATE.md)). Its plan opened no issue. It was
assigned `handover`'s `[a3-v2-a-hard-killed-run-blocks-its-store]`, which its prompt 03 closed on
2026-10-19 on the `handover` board's §4, once the route of `end` and then the resume had been shown
on the A3 v2 launcher. The same prompt opened `[03-a-sigkilled-drivers-gcs-server-deadlocks-in-shutdown]`,
on this campaign's board, when Ray's GCS server outlived the `SIGKILL`ed rehearsal build. Its prompt
04 closed the campaign on 2026-10-19 and narrowed that issue: what A3 v2 inherits is stated, and
what remains is the cause and any fix. The user assigned it to `handover` the same day, after the
close, and its row was in §1.1; the entry stays on this campaign's board. On 2026-12-17, at
`handover`'s re-plan, the user returned it here unowned. Its cause and any fix are Ray's or
RayPoolKit's, to be reported upstream; `CLAUDE.md` rule 5's manual step stands.

| Issue | Board | Hook |
|---|---|---|
| `[03-a-sigkilled-drivers-gcs-server-deadlocks-in-shutdown]` | rrk-v020-adoption | After a `SIGKILL` of a build's driver, Ray's GCS server is left reparented to pid 1, stuck in its own shutdown (`GcsServer::Stop()` waiting in gRPC's `Shutdown`), and does not exit; a `SIGTERM` cannot end it, a `SIGKILL` does. **Measured 2026-10-18/19** at R3's `hardkill-a`: alive 20 m 50 s, until a `SIGKILL` on the user's ruling. Bears on A3 v2's route after a hard kill: after `end`, check `ray-processes`. **Narrowed 2026-10-19** by prompt 04: what A3 v2 inherits is stated (`CLAUDE.md` rule 5, verification §3.5); what remains is the cause and any fix, which are Ray's or the launcher's. **Assigned 2026-10-19 to `handover`** by the user, which owns the A3 v2 launcher; not yet scheduled. **Narrowed 2026-10-25** by `py313-venv` 01 under Ray 2.59.0: the same stack frame for frame, alive about 1 h 56 m until a person's `SIGKILL` on the user's ruling (sample, then kill); 2.59.0 logs the `SIGTERM` it received. |

### 1.23 The py313-venv campaign

`prompts/py313-venv` was planned on 2026-10-25 to move the venv on the laptop and the Mac Studio
from Python 3.12.15 to 3.13.16, with `ray` 2.59.0 and `SQLAlchemy` 2.0.55, before the analysis
jobs queued behind `handover` 10 ([board](../prompts/py313-venv/IMPLEMENTATION_STATE.md)). Its
plan opened no issue. It was assigned `handover`'s
`[a3-v2-origin-main-moved-to-python-3.13-without-this-branch]`, which its prompt 01 closed on
2026-10-25 on the `handover` board's §4. Prompt 01 opened two issues and prompt 02 one; all three
were closed the same day, on the campaign's board, §4. The campaign closed on 2026-10-25. **No row
remains in this section.**

### 1.24 The levin-phase-floor campaign

`prompts/levin-phase-floor` was opened on 2026-10-25, on the user's decision, from
[`docs/handover/A3-V2-FINDINGS.md`](handover/A3-V2-FINDINGS.md) §2
([board](../prompts/levin-phase-floor/IMPLEMENTATION_STATE.md)). It owns A3 v2's depth-20 Levin
cost cliff and the honesty of what a `QuadSourceIntegral` row stores about its error and
convergence. Its plan opened no issue; its prompt 01 opened two, its prompt 03 three (one closed at gate G1 on 2026-10-26, one at G2 on 2026-10-27), its prompt
04 two (one closed by its prompt 05a on 2026-10-26, the other at G2 on 2026-10-27), its prompt 05 three (one closed at G2), the writing of its prompt 05a one (closed by
05a the same day), its prompt 05a one, its prompt 06 three (one closed by its prompt 07 on 2026-11-10), the user's decision on 06's P1 one, its prompt 07's Part A one (closed by the user on 2026-11-20), its prompt 06b three (one closed by its prompt 06c on 2026-10-30, one by its prompt 07b on 2026-11-18), its prompt 07's §2 two (one closed by 06c), its prompt 06c one, its prompt 07's third stop two (both closed by its prompt 06d on 2026-10-30), its prompt 07's fourth stop three (two closed by its prompt 06e on 2026-10-31), its prompt 06c's census one, its prompt 06e's census three (two closed by the user on 2026-11-20), its prompt 06f one (closed by its prompt 06h on 2026-11-01), its prompt 06h's code two and its prompt 06g's code one, the orchestrator from 06g's Part B two (one closed by its prompt 06j on 2026-11-03, the other by its prompt 06m on 2026-11-06), the orchestrator from 06m's code review two (one closed by its follow-up commit the same day), its prompt 06m's census one, assigned to its prompt 08 (closed at its gate G3 on 2026-12-08), the orchestrator at 07's §2 stop one, its prompt 07's code two, the orchestrator at 07's Part B stop 1 five (one closed by its prompt 07's amendment on 2026-11-08, two assigned to the one-loop build, §1.25) its prompt 07's census one, its prompt 07a's Part A one and its prompt 07a's Part C one (all three closed by its prompt 07b on 2026-11-18), its prompt 07b's Part A extension one (closed by its prompt 07c on 2026-11-20), its prompt 07b's records one, its prompt 07c's Part A one (closed by its prompt 08 on 2026-12-08), its prompt 07c's records three (one closed by its prompt 07d on 2026-11-30) and the orchestrator at its prompt 07d's Part A′ stop ten (one assigned to its prompt 08, which closed it on 2026-12-08), its prompt 07d's records one, the orchestrator at its prompt 08's Part A stop one, the orchestrator at its prompt 08's Part A″ stop one (closed by its prompt 08's Part C on 2026-12-08), and the orchestrator at its prompt 08's records four, and the orchestrator at its gate G3 three; its prompt 07d also closed `[07-c2-gate-threshold-was-never-measured]` and `[06d-cc-nested-estimate-measures-the-coarse-rule]` on 2026-11-30: the last forty-three rows. The three rows above them were assigned to it from §1.1 on 2026-10-25. Two more were assigned and are closed: `[00-consumer-anchoring-floor]` from §1.4, closed for $G_k$ by its prompt 05 on 2026-10-26, and `[02-consumer-phi-below-the-storage-granularity]` from §1.6, closed by its prompt 06 on 2026-10-27. **Each stays on its own board**, which is the record and is where it
is narrowed or closed. `[04-roundoff-floor-can-be-infinite]` stays in §1.3; this campaign's prompt
01 measures whether it reaches A3 v2.

**Closed 2026-12-12, on the user's word.** At the close its 42 open issues were triaged once
([`closing-triage.md`](../prompts/levin-phase-floor/orchestrator/closing-triage.md)): four closed on its board's §4, and
the rows of the other 38 moved to where each is assigned: three to `handover` (§1.1), five to the Clenshaw–Curtis
fallback campaign (§1.3), three to the one-loop build (§1.25, two of them since 2026-11-08), nineteen to a
Levin-accuracy campaign not yet planned (§1.26), three to error-bound completeness (§2) and five as inert (§3). Each
stays on the `levin-phase-floor` board, which is the record. The three `handover` rows assigned to it on 2026-10-25
closed on `handover`'s board at the same time, and `[04-roundoff-floor-can-be-infinite]` narrowed in §1.3.

### 1.25 The one-loop build

**Order, 2026-12-24, with the user:** the averaged signal from two integrals at one late redshift first, then the resonance map, then
the momentum integral. The late redshift was measured on 2026-12-30, and `handover` 31b, which waited for it, is not to be written.

The one-loop integrator over $(q, r)$ is not yet a campaign. **Its design is
[`ONE-LOOP-DESIGN.md`](one-loop-planning/ONE-LOOP-DESIGN.md)** (2026-12-31), which says what is decided, proposed and open, and
links the measurements behind it in [`docs/one-loop-planning/`](one-loop-planning/).
The rows below were opened on the `levin-phase-floor` board by the orchestrator, from 07's Part B
stop 1, and assigned here on the user's word on 2026-11-08. **Each stays on that board**, which is
the record.

| Issue | Board | Hook |
|---|---|---|
| `[07-equal-momenta-difference-group-beats-at-zero-frequency]` | levin-phase-floor | Where $G$ is smooth, the `q-r` group on $q = r$ has phase identically zero, the source's zero-frequency beat against $G$ (a case of the Kohri–Terada resonance): a ridge along $q = r$ for the outer integral, which `ONE-LOOP-DESIGN.md` §5 lists as open |
| `[07-located-resonance-crossings-are-counted-not-stored]` | levin-phase-floor | 07 locates each crossing of $k = c_s(z)(q+r)$ per call (R28's agree with the model's `wPerturbations` to $3\times10^{-8}$) but `QuadSourceIntegral` stores only the count; a check on the planning document's §5.1 resonance map |
| `[06-time-integrals-must-reach-late-resonances]` | levin-phase-floor | The time integrals must run late enough to include the QCD crossover and $e^+e^-$ annihilation for configurations that resonate then. Physics, out of 07 by the user's decision. **Narrowed 2026-12-31:** how late is measured, for flat spectra and bumps; the rule is proposed and nothing is built |

`[06-time-integrals-must-reach-late-resonances]` was assigned here on 2026-12-12, at `levin-phase-floor`'s
close, on the user's word.

### 1.26 Levin accuracy after `levin-phase-floor`

Not yet a campaign. These rows were opened on the `levin-phase-floor` board and assigned here at that campaign's close
on 2026-12-12, on the user's word ([`closing-triage.md`](../prompts/levin-phase-floor/orchestrator/closing-triage.md)
§5). Each is honest as declared where measured, understates only on leaves the trust check refuses, or concerns the
instruments; none changes the honesty of a stored value at production's `rtol`. They fall in four groups: the Levin
solve's error model, the declarations' tightness, the phase producers' precision, and the reference tools that score
them. **Each stays on that board**, which is the record.

| Issue | Board | Hook |
|---|---|---|
| `[07d-levin-own-declaration-understates-below-20pi]` | levin-phase-floor | Before its trust check the Levin route's declaration understates on about a fifth of band leaves up to $20\pi$, all group (408 on Part A's v3; ratio median 1.22, p99 326); none returned understates at $10\pi$ once the check acts |
| `[07d-levin-declaration-at-making-understates-on-knotted-leaves]` | levin-phase-floor | On the visited band 36–44 of ~100 knotted group leaves at each $T$ understate on the Levin declaration at making; untrusted and bisected, so nothing returned carries it |
| `[07d-high-v-levin-leaves-understate-far-below-budget]` | levin-phase-floor | Three Levin regions at $V = 662$–$1{,}530\pi$ on one call declare 0.0096–0.51 of their error under every code, ~$10^5$ below budget; frequency not measured |
| `[06m-levin-floor-misses-node-rounding-far-from-the-origin]` | levin-phase-floor | The Levin branch's eq. (151) floor has no term for node rounding: on 06m's constructed cell at $x \approx 3\times10^5$ Levin leaves carry $\Delta_1$ $3.8\times10^3$–$1.3\times10^5$× their floor. The trust check refuses and refines them, so no call is dishonest; whether production reaches it is not measured. Kept open to see whether it is reproduced |
| `[07c-stopped-leaf-declaration-overstates]` | levin-phase-floor | A leaf 07c's stop returns untrusted declares $\max(\text{residual},\delta_1)/(1-r)$; with $r$ near 1 one call's abserr is 242× 07b's, and 26 LiouvilleGreen draw calls lose `converged`. Honest, not tight. **Narrowed 2026-12-08 at G3** to one census call at 08's code (`h-1e-8-1-11248` #4, 5.47× its request), for a row-level `total_converged` prompt. |
| `[08-k-loses-to-q-on-three-bessel-cos-component-leaves]` | levin-phase-floor | On the Y calls' `f[1]` leaves at 5–19 knots the knot re-solve $K$ is less accurate than $Q$ more often (39 to 55), yet VKDH5 returns $K$ there; honest, but the value threshold may need to differ by call kind |
| `[08-analytic-knot-redeclaration-leaves-abserr-unchanged]` | levin-phase-floor | 35,801 of 38,464 analytic calls whose leaves 08 re-solves on their knots keep a stored abserr bit-identical to 07d's, though each re-solved leaf adds $\|K-Q\|$; unexplained |
| `[08-knot-redeclared-leaves-outside-x9]` | levin-phase-floor | 76,867 re-solved leaves returned floor-limited lie outside X9's check, and nine of them record no declared resolution |
| `[07c-integrand-noise-above-the-cc-floor]` | levin-phase-floor | The integrand's scatter (`theta_mod_2pi`'s, undeclared) is now carried by 07d's sampled noise term, honest where referenced but overstating (group median 1.02×, p99 41×, max 57,180×) and leaving six census calls unconverged. **Narrowed 2026-11-30** by 07d. Next: a declared phase error for group calls. Not assigned |
| `[05a-t-phase-abscissa-rounding-remains]` | levin-phase-floor | $T$'s phase is evaluated at $z = {\rm expm1}(u)$ rounded, about $\varepsilon\tfrac{z}{1+z}|d\theta_T/du|$ of jitter, the size of the floor 05a removed wherever $z \gg 1$. Sampled in $u$ under 05a it is 0.14–0.29 of that term, up to 0.22 $\varepsilon|\theta_T|$; no Levin call moved. A leading term in $u$ would remove it: producer work, G1 Q3's 06+. **Narrowed 2026-11-01** by 06i: in $G$'s phase too, σ ≈ $4.6\times10^{-17}|d\theta/du|$ on Z3's six group calls, and it floors sampled references (why Gauss–Legendre dropped samples 1 and 13) |
| `[07d-analytic-phase-steps-at-its-2pi-wraps]` | levin-phase-floor | `theta_mod_2pi` on analytic leaves shows step structure at its $2\pi$ wraps (plateau185/LS 3.5, lag-1 0.18); its size against abserr is not measured. Next: `BesselPhaseGroup`'s reduction |
| `[07d-f0-steps-where-the-nearest-table-node-switches]` | levin-phase-floor | $f_0$ steps by ~13 ulps (median $2.9\times10^{-15}$ of $|f_0|$) at each midpoint where the nearest table node switches; an integrand defect. For the tables' interpolation |
| `[06h-platform-sin-cos-are-not-correctly-rounded]` | levin-phase-floor | `bessel_phase.py` says the platform's sin/cos were verified correctly rounded to 1e16; on the laptop they reach 0.85 ulp (atan2 0.72), faithful only. Whether `EVALUATION_FLOOR` still covers a constituent's evaluation is not shown. Re-derive it and correct the docstrings when `bessel_phase.py` is next opened |
| `[06h-builtin-sum-is-compensated-on-scalars]` | levin-phase-floor | Python 3.12+ `sum()` compensates exact floats but not arrays, so a phase callable summing with it can give scalar and array results that differ in the last bit, which `_detect_vectorized` forbids; the parent's `theta_abserr` did (06h replaced it); `residual` and `theta_deriv` still use it, no difference seen. The source integral's phase groups did too, cured by `phase-arrays` 01 (2026-12-30) |
| `[07d-leaf-reference-understates-its-own-error]` | levin-phase-floor | v4 settles one doubling early where $\hat\sigma$ is large ($\epsilon_{\rm v4}$ 0.44–0.90 of its error on 7 of 84 leaves); the smooth-phase reference scatters above the error on some leaves. For the reference rule |
| `[07d-v4-cannot-reference-high-v-levin-leaves]` | levin-phase-floor | v4 and its 48-point rule cannot reference Levin leaves of $V/\pi \gtrsim 10^3$ (stated errors up to $4\times10^{-23}$, above the calls' errors), so a call's leaf errors cannot be summed there. For the reference tools (`tools.filon_reference` per leaf). **2026-12-01:** three trusted leaves at $V/\pi \sim 10^{11}$ declare $D = 0$ |
| `[26-route-b-cannot-settle-declared-errors-above-1e8-cycles]` | handover | On QCD group calls of $2\times10^8$–$4.7\times10^{10}$ cycles, route B's FCC at resolutions 1 and 2 disagrees beyond the declared error in 18 of 32, and QAWO is 2.6–260 cpu-h a call; no affordable reference settles a declared error there. Added 2026-12-18 from `handover` 26 (reference tools) |
| `[07d-route-a-qawo-cost-scales-with-k-and-span]` | levin-phase-floor | Route A's QAWO needs $10^5$–$8\times10^9$ panels at $|K| \sim 10^7$–$3\times10^8$, so 43 of 46 (Ra)/(Rt) readings rest on FCC alone. For `tools/filon_reference.py` |
| `[07d-knot-readers-miss-the-three-bessel-sine-component]` | levin-phase-floor | `production_edges` and Part A's analytic reader walk `f[0]`'s closure, which the three-Bessel Y calls lack (their amplitudes are on `f[1]`, the $\cos\theta$ component; "sine" is a misnomer). **Narrowed 2026-12-08** by 08: `QuadSourceIntegral` and Part A″'s reader read `f[1]`; the `tools/` readers still do not. For `tools/filon_reference.py` |
| `[08-blind-spot-unmeasured-where-leaf-references-reach-their-noise]` | levin-phase-floor | Seven strata of 08's leaf sample end below 40 scored (two exhausted with none), where the leaf references' stated errors exceed $e'$ by 10–$10^{13}$: the blind spot is unmeasured for analytic and 0–4-knot group leaves at $V/\pi$ 60–$10^3$ |

### 1.27 The consistent QCD equation of state campaign

[`prompts/qcd-consistent-eos/`](../prompts/qcd-consistent-eos/README.md) was planned on 2026-12-28, and has six prompts, all landed by 2026-12-31. `QCD_Cosmology` stays as it is, for comparison with
published work, and a third cosmology is added whose $g_\rho$, $g_s$, $w$ and $c_s^2$ come from one pressure function. **It comes before `handover` 29a.**

| Issue | Board | Hook |
|---|---|---|
| `[05-t-grows-outside-the-horizon-on-qcd-cosmology]` | qcd-consistent-eos | On `QCD_Cosmology` $T$ grows by 5 % outside the horizon through $e^\pm$ annihilation, where it should return to its early value; `QCD_Consistent` is right. For $k$ below about 1e3/Mpc, outside the production range |
| `[04-the-production-k-grid-was-chosen-for-a-pbh-spike]` | qcd-consistent-eos | The 50 production $k$, 1e5–3e8/Mpc, were set in 2024 for a solar-mass black-hole spike, not for the QCD transition. The crossover ($k\approx2\times10^6$) is inside; whether the ends and the density suffice is not measured. The user wants the range and density revisited, not necessarily now |
| `[02a-the-qcd-source-grid-follows-differencing-noise]` | qcd-consistent-eos | `main.py` differences $H$ and $c_s^2$ to set the grid's density, and about 190 of `QCD_Cosmology`'s 2034 nodes come from the noise. Denser than needed, not less accurate; for after 04, when that cosmology may move |
| `[03-the-recorded-steps-in-h-leave-out-the-step-in-t]` | qcd-consistent-eos | `QCD_EOS`'s docstrings say $H$ steps by 4.4e-4 at 10 keV and 1.0e-4 at 120 MeV; it steps by 2.0e-3 and 1.4e-4, because $T(z)$ steps too. Text only: both points are declared, so no value is wrong |
| `[02-two-levin-test-modules-import-each-other]` | qcd-consistent-eos | `test_levin_chase_stop` and `test_levin_cc_estimate` import each other, so the first cannot be run alone; the root's own command passes |

---

## 2. Error-bound completeness

A family: several layers compute an error estimate that is correct for what it claims and does not
bound the true error. Closing any of them properly needs the representation error of §1.1 first.

| Issue | Board | Hook |
|---|---|---|
| `[09-abserr-is-a-quadrature-bound]` | source-remediation | `total_abserr` is the linear sum of quadrature estimates and nothing else; the true residual is up to 4.4e4× larger. `total_converged = False` is not a failure. |
| `[12-atol-too-loose-for-the-source-integral]` | source-remediation | **Narrowed 2026-09-18.** The production decision was taken — `DEFAULT_QUADRATURE_ATOL` is **`1e-32`**, not the `1e-25` this row quoted — and prompt 06 of tolerance-convergence measured the regime as inverted at that value. What is still open is the live-run half: whether 58 % of production work items still meet their tolerance before doing any work. |
| `[09-abserr-does-not-bound-phase-spline-floor]` | levin-refactor | `quad_JJJ`/`quad_YJJ`'s `abserr` misses the true error against the analytic oracle by up to 11.5× on 5 of 7 three-Bessel closed forms. **Measured false on the current tree** (`transfer-remedial` prompt 08): 7 of 7 now bound, `true/reported` between 9.8e-06 and 1.5e-04. **Narrowed 2026-11-18** by `levin-phase-floor` 07b: in the LiouvilleGreen draws 434 of 1,080 three-Bessel results are converged and further from their closed form than their `abserr`, the worst by $4.89\times10^6$; attributed to the Bessel phase's fit error, not measured |
| `[09-quadsource-total-error-incomplete]` | levin-refactor | Partly superseded: `source-remediation` prompt 09 added `total_abserr`. Re-read against the current tree before acting. |
| `[01-cosmological-group-declares-no-phase-error]` | qsi-phase-groups | The ninth `adaptive_levin_sincos` call in `QuadSourceIntegral.py` — `phase_group_Levin_integral`'s, over cosmological `phase_spline` phases — still supplies three keys, not four; `phase_spline` reports no fit accuracy to declare. |
| `[09A-numeric-quad-declared-error-understates-at-the-seam]` | levin-phase-floor | At seam rows `numeric_quad`'s declared error (scipy `quad`) does not bound its error against a reference, by up to about 18× at `1e-7`, and `quad` reports nothing; the error is at most about 1e-6 of its value. Off `handover`'s path |
| `[06c-budget-can-stop-on-a-pre-asymptotic-residual]` | levin-phase-floor | Under 06c's one budget a leaf still pre-asymptotic can carry nearly the whole budget on a residual that understates its error (`test_converged_flag`'s Gaussian bump, dishonest by 4 % under 06c's first code commit). **Narrowed 2026-10-28** by 06c's trust check one level down: honest there, by $1.8\times10^{-4}$; the widening is an extrapolation, not a bound. **Narrowed 2026-10-29:** a noise level for the check was tried and withdrawn ($8uM$ cannot see phase-argument rounding; a phase-scaled $8uAP$ overstates it and unconverges five calls); the near-singular `test_YJJ_log_singularity` cases reported `converged` and dishonest (44 → 228) are input conditioning. 06c ships with no noise rule; production rate is 06c §5's X1; the noise question waits for after 07. **Widened 2026-10-29** by 06d: its own fallback floor removed the eq. (151) cover from 203 near-singular cases, now converged-dishonest (228 → 431 of 800, worst $8.1\times10^5$); whether production reaches the regime is open. **Narrowed 2026-10-30** by 06c's census X1: one call of 23 returns 7 trusted or floor-limited leaves and is 1.375× its declared error, reachable by refinement; the trust check passed it. **Narrowed 2026-10-31** by 06e's Z3: sample 3 is 1.245× its error (06c's code 1.197×), a leaf at $r = 0.51$ whose quarters are themselves off; the extrapolation fails there. **Assigned in part 2026-10-31:** slowly converging leaves passed by the trust check go to prompt 06g **Narrowed 2026-11-03** by 06g: Z3's sample 3 now 0.037 of its error (06h 1.241); 06g's part closing for the user. **Narrowed 2026-11-03** by 06j's Part W: on 22 calls 06h trusted a pre-asymptotic leaf ($r$ 0.26–0.67) and was 2.4–20× out; 06g's rule (b) refines each, 06g honest on all 22 **Narrowed 2026-11-20** by the user: 06g's part closes; open for the near-singular `test_YJJ_log_singularity` class (worst $8.1\times10^5$) and the noise question |
| `[07b-large-raw-phase-calls-can-be-marginally-dishonest]` | levin-phase-floor | On synthetic calls with raw phases up to $10^{11}$, converged calls lie 1.0–3.0× their declared error with no leaf 07b's rules refuse; likely the undeclared rounding of a large raw phase in the endpoint terms, not measured. Production reaches $4.1\times10^{12}$ (group) and $8.9\times10^{12}$ (analytic). **Noted 2026-12-18** by `handover` 26: on QCD 5 referenced group calls at $8\times10^9$–$1.3\times10^{11}$ rad lie 1.4–7.9× beyond their declared error (FCC-only references), at most 0.025 of their request |

The last three rows joined 2026-12-12, at `levin-phase-floor`'s close, on the user's word.

---

## 3. Inert — recorded so a later reader does not misread a residual

No action defined. These are floors on what a test may *assert*, not on what the code computes.

| Issue | Board | Hook |
|---|---|---|
| `[03-derivative-pad-clamp-on-coarse-grids]` | source-remediation | The background derivative-fit padding is clamped near $z=0$; harmless at the shipped 100 samples/decade, binds at 50. A trap only if `source_samples_log10z` is lowered. |
| `[01-lambdacdm-hubble-rounding-floor]` | GkTk-remedial | `LambdaCDM.Hubble` carries 2–9e-15 relative in double precision, which floors $\Delta\tau$ over one grid interval at $4$–$6\times10^{-5}$ rad at $k=3\times10^8$ whatever the Gauss order or storage width. |
| `[02-qcd-reference-floor]` | GkTk-remedial | The QCD $\tau$/$\tau_s$ references in `wkb_reference_data.json` are themselves good only to 1.9e-14 relative, which is exactly where prompt 02's order-4 tables land. Do not assert tighter for QCD $\tau$ at the nodes. **Narrowed by `qcd-background-audit` prompt 06 (2026-09-14):** the circularity is gone — the references are now built on a background that reproduces the defining equation to 6.807e-11 — and the model-against-JSON agreement is 2.104e-15 / 2.212e-15, an order *below* the recorded floor. The floor itself needs prompt 08's `residual_convergence.py` re-run before this can close. |
| `[03-qcd-short-baseline-reference-endpoint-rounding]` | GkTk-remedial | The QCD short-baseline references in `wkb_reference_data.json` integrate between rounded `log1p(z)` endpoints and carry up to ulp(u)/W ≈ 1e-13 relative on the 37 % fractions; the shipped table agrees with an exact-endpoint `quad` to ≤ 8.8e-16. Assert README §6's 1e-13 for QCD short baselines, not the JSON's self-agreement. |
| `[04-background-rhs-evaluations-count]` | GkTk-remedial | `compute_background` builds three tables but `IntegrationData` has one counter, which prompt 03's test pins to the $\tau$ table alone; the other two counts are payload keys, so the persisted `RHS_evaluations` understates the build 3×. |
| `[06-metadata-column-headroom]` | GkTk-remedial | The WKB integrations' `metadata` column is `String(256)`. **Narrowed by prompt 14:** with its `rho_reused` key the longest payload is 227 characters, so 29 remain; a test now asserts the length rather than letting it overflow. SQLite does not enforce it, PostgreSQL would. Count before adding a key. |
| `[06-docs-scripts-reference-removed-ode]` | GkTk-remedial | Nine `docs/` reproduction scripts import symbols the campaign removed: seven the phase ODE (`integrate_phase_function`, `stage_*_evolution`, `DEFAULT_OMEGA_WKB_SQ_MAX`, prompt 06), and `TK_04_WKB_reconstruction.py` and `baseline_k1e5.py` the friction ODE `friction_RHS` (prompt 07, relocated into prompt 04's test). They documented the tree they ran on and were not edited. |
| `[14-rhs-evaluations-depend-on-build-order]` | GkTk-remedial | The WKB integrations' `RHS_evaluations` now counts only what a call spent, so the first object of a $(model, k, sector)$ in a worker stores ~7,000 and every later one a few hundred; which is first depends on the scheduler. Payload data, part of no lookup key. |
| `[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]` | handover | Option (d) with R1 carries a $2\theta$ ripple above QCD's $8.64\times10^{11}$; the consumers' cubic splines at 0.2–1.4 rad per interval hand on up to $2.4\times10^{-4}$ of the envelope ($dT/dz$), against $1.5\times10^{-8}$ for the representation read directly. **Accepted 2026-12-15 by the user** (D8); moves to §3 Inert once the repair's code comment records it. **Inert 2026-12-15:** both comments in (prompts 21, 22). **2026-12-16**, prompt 23: $G$'s consumer hands on $1.423\times10^{-4}$ at QCD $k = 3\times10^8$. |
| `[29-the-ripple-of-qcds-lower-step-is-aliased-by-gs-splines]` | handover | On QCD, rows below $z = 4.253\times10^7$ carry a ripple in $G$ that the splines miss: 2.0e-3 to 2.8e-3 of the envelope at all 50 $k$, 14–20 times D8's figure. No depth moves it. **Accepted 2026-12-30 by the user:** left as it is, on `QCD_Cosmology` only; `QCD_Consistent` has no such step. **Measured 2026-12-31** in the source integral by `qcd-consistent-eos` 05: up to 4.2 % where $q$ is far below 1e5/Mpc, unseen by the stored error; accepted again. It is in the split of $G$ into amplitude and phase, not in $G$: the pair that is smooth on the source's side removes it on stored rows, untried in production. |
| `[23-q4s-rule-chose-unsplit-where-side-samples-are-up-to-541-times-better-near-a-point]` | handover | Q4's rule took $G$'s consumer unsplit on model-wide worsts, set by the ripple; per cell, near a point, side samples are better in 18 of 21 cells, up to 541× ($1.23\times10^{-6}$ against $2.28\times10^{-9}$). The user's. **Inert 2026-12-16** (the user): unsplit kept, reasoning in a code comment at `GkSourcePolicyData`; revisit if the ripple's floor falls. |
| `[20-a-null-point-shifts-ks-states-above-it-by-the-standoff]` | handover | `Collocation`'s $K$, like prompts 18–19's, carries $\alpha$ unchanged across $2\sigma$ at a point, so its states above a null point move by $2\sigma m$ ($\approx 2\times10^{-12}$ at $\sigma = 10^{-12}$), below tolerance. The user's only if a bar reaches $10^{-12}$; prompt 21's do not (all $10^{-9}$). |
| `[22-the-scaled-dlnm-dz-spline-is-worse-in-the-top-end-interval]` | handover | Option (b)'s $(1+z)\,d\ln M/dz$ spline is far better inside, but in the top end interval reads $1.95\times10^{-9}$ against $2.0\times10^{-10}$ per $\omega$ (QCD $k$ index 23). Below every tight-reference figure. |
| `[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]` | handover | On production's QCD, 260 of 800 $K_c$ solves leave intervals unaccepted (none on LambdaCDM); where all are accepted, solves still differ by up to $2\times10^{-5}$ rad and the phase budget does not bound it. Bears on the solver's domain rule and acceptance test. **Narrowed 2026-12-14** by 17's addendum 1: failures fall from 18/50 ($T$) at $e^3$ to 2 at $e^5$ and 1 at $e^7$, never zero; accepted ill-conditioned solves disagree by up to $3.5\times10^{-4}$ rad. **Narrowed 2026-12-14** by prompt 18: below a junction at $e^5$ (or $e^6$), with a 150-rad per-$k$ rule, $K_c$ solves every QCD cell with condition numbers $\le 236$; what remains is the crossing of break points (the `[18-…]` issues). **Narrowed 2026-12-15** by prompt 19: below the junction it solves all 600 cells with re-matching; above a break point in $K$'s band, up to $z_{e2}$, it is available in 12 of 163 cells (none for $T$), and accepted solves can be wrong (423× at one $k$). **Narrowed 2026-12-15** by prompt 21: both D8 comments are in the code, and the adapter solves all 200 cells at $n = 5$ with every interval accepted; what stays open is why long top segments near the hand-over fail. **Inert 2026-12-20** (D9): the junction stays at $z_{e5}$, and production never asks $K_c$ for such a segment. |
| `[06-s2-window-metric-floors-on-phi-t-structure]` | levin-phase-floor | 04's 9-sample φ metric measures $\varphi_T$'s own shape at $z \ge 1.75\times10^7$ ($\sigma_s/\sigma_{t_5}$ 0.95–1.04), so S2's $10^{-3}\sigma_{t_5}$ rule fails there |
| `[07-cc-node-term-takes-one-phase-per-node]` | levin-phase-floor | The fallback's node term takes one $\theta'$ per node, so a basis of several phases (07's generic interface) cannot supply it exactly; `_Basis_SinCos`, the only basis, has one phase |
| `[07-location-cuts-a-flat-stretch-at-every-zero-sample]` | levin-phase-floor | A phase flat over part of a span (variation above $6\pi$ elsewhere) has each exact-zero sample in the flat stretch taken as a root and a cut; a noisy cancellation would give spurious sign changes instead. No production case known |
| `[01-depth20-floor-eta-is-wrong-above-1e12]` | levin-phase-floor | `depth20_floor.py`'s $\eta(z)$ integrates only to $z = 10^{15}$: off from $1.2\times10^{13}$, negative above $10^{15}$. No effect on the findings; wrong $F$ for seam rows if reused. |
| `[03-storefixtures-standin-pickle-and-exit-rows]` | levin-phase-floor | `standin_pool` pickles with plain `pickle`, which cannot carry a `GkSource`; `real_store_fixtures`' exit-time rows lack the efold columns `TkNumericIntegration` reads. 03 worked round both in its harness; 04 needs the same. |

The last five rows joined 2026-12-12, at `levin-phase-floor`'s close, on the user's word. They are not floors on a
test; each is a trap only in the circumstance its board entry names (a reused script, a stand-in pool on a real store, a
basis of several phases, a partly flat phase, a metric scored against $\sigma_{t_5}$).

`[20-a-null-point-…]` and `[22-the-scaled-dlnm-dz-…]` joined 2026-12-17 at `handover`'s re-plan, on the user's
word: no bar reaches $10^{-12}$, and the end-interval treatment the second waited on is closed.

---

## 4. Verification debt

Something was asserted statically or on a stand-in, and a live exercise is still owed.

| Issue | Board | Hook |
|---|---|---|
| `[04-read-table-service]` | backport-modules | Audit §8 item 6; item 5 was closed live by prompt 10. |
| `[05-persist-handler-split]` | backport-modules | Audit §8 item 7: a real driver run exercising the `store_handler`/`persist_handler` split end to end. |
| `[01-scipy-jv-yv-high-order-boundary]` | transfer-remedial | The silent Amos boundary is order dependent and applies to `jv`/`yv`, not only `hankel1e`: 7.13e8 above $\nu\approx86$. Guarded in the harness; the order threshold is bracketed [85.5, 88.5], not pinned, and not yet a test. |
| `[04-achieved-estimates-exclude-the-sampling-floor]` | transfer-remedial | `NearRegionData.achieved_*` resamples the same `hankel1e` it interpolates, so it estimates interpolation error only. **Narrowed by prompt 05:** the published `theta_abserr` now adds a 3e-13 sampling floor and 4ε of evaluation arithmetic, and is tested never to under-report; only the size of the 3e-13 constant is still open. |
| `[06-levin-theta-docstring-stale]` | transfer-remedial | `levin_quadrature.py:2750` says `theta` is always used to decide subdivision; it is not (`:1038`, `:1090`), and prompt 06 has direct evidence — a `theta` that raises gives bit-identical results. `AdaptiveLevin/` is forbidden here. |
| `[06-measure-bessel-phase-num-chunks]` | transfer-remedial | Prompt 01's own diagnostic script reads `phase.num_chunks`, which prompt 05 removed, so its current-tree sections raise `AttributeError`. Not in prompt 09's file list, so left unfixed. |
| `[06-three-bessel-plot-calls-a-non-callable-phase]` | transfer-remedial | `QuadSourceIntegral_debug.three_bessel_plot` calls the phase object directly; no phase class has ever defined `__call__`, so it is dead in the same way `plot_besssel_phase.py` was. Repair-or-delete, unowned. |
| `[08-3bessel-chebyshev-order-is-now-the-limit]` | transfer-remedial | `DEFAULT_3BESSEL_CHEBYSHEV_ORDER = 12` now binds the two $(0,0,0)$ three-Bessel oracles — order 20 buys J000 and Y000 three orders — while making the other five 4×–1500× worse. A per-integrand or convergence-checked order, not a constant to bump. |
| `[08-tk-fixture-scipy-comparison-unasserted]` | transfer-remedial | `test_tk_source_functions`'s `err_scipy` is the campaign's headline downstream number (1.985e-06 → 3.021e-08) and is printed, not asserted; prompt 08 may only change comments and tolerances in that file, and prompt 09's `source-remediation` hand-off is restricted to one entry, so this was not folded in either. |
| `[09-bessel-tier-hardcoded-repo-path]` | transfer-remedial | `bessel_tier.py`'s hardcoded main-checkout `sys.path` entry silently shadows a worktree's own `LiouvilleGreen` package; a re-run from a worktree measures the wrong tree with no warning. Discovered while re-running the $\kappa=1000$ benchmark tier. |
| `[02-verify-script-builds-its-own-Gk-consumer]` | phase-representation | `docs/gktk-remedial/verify_production_path.py` calls `PrimitivePhase(...)` directly at `:557` and `:1173` instead of going through `GkSourcePolicyData._build_phase`, so six of §3.5's twelve rows and both `theta_deriv` $G_k$ columns are blind to anything the production $G_k$ call site passes. Its $T_k$ half does use `TkSourceFunctions`. Same class as `[13-scoped-run-driver-k-grid-literal]`. |

---

## 5. Standing caveat that is not an issue

**The verification runs never reached production $x$.** `source-remediation`'s run A used
`zend = 1e7` to stay inside radiation domination where `analytic_rad` is a valid oracle, so its
largest accumulated phase was $x = 4.63\times10^5$ against $x\sim1.4\times10^7$ at the production
`zend = 0.1` for the largest $k$. Every "verified live" claim in that campaign carries this
ceiling, and `[12-phase-spline-error-grows-with-x]` is the term it matters most for.
