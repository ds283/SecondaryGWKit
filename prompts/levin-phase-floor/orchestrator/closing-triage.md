# levin-phase-floor: closing triage of the open issues

*Drafted 2026-12-12 by the laptop orchestrator, after 09 completed (`4abd4aab`). For the user's one review. Nothing
here is applied until the user accepts it; the closing records commit then applies it to the board's §3/§4 and to
`docs/OPEN_ISSUES.md`.*

**Accepted 2026-12-12 by the user, as written, with all four decisions** (the `[05-b1-…]` closure, the correction note
in `A3-V2-FINDINGS.md`, `[06-time-integrals-…]` to the one-loop build, and §8's rulings): *"Yes, I accept the table and
all four decisions"*. Applied in the campaign's closing records commit (board Decisions, **Campaign close**).

The board's §3 holds **42** open entries, and the index holds the same 42 rows (40 in §1.24, 2 in §1.25). Each is
placed in one of seven destinations below, judged from its board entry as it now stands. Per `CLAUDE.md`, an assigned
issue **stays on this board** as the record; only its index row moves, and the board entry gains an
`**Assigned (2026-12-12):**` line.

**"On `handover`'s path"** means: a `handover` prompt still to come (B2a, B3, B4, C1, C2, D1, D2, E1, E2, or the next
production build) would meet it, or it could change what that build computes or certifies.

| Code | Destination | Count |
|---|---|---|
| **C** | Close now, in this campaign's §4 | 4 |
| **H** | Assign to `handover` (index §1.1): on its path | 3 |
| **E** | Index §2, error-bound completeness | 3 |
| **L3** | Index §1.3, the `AdaptiveLevin` Clenshaw–Curtis fallback campaign | 5 |
| **L** | New index §1.26, *Levin accuracy after levin-phase-floor* (no campaign yet): the Levin solve's error model, the phase producers' precision, and the reference tools that score them | 19 |
| **OL** | Index §1.25, the one-loop build | 3 (2 already there) |
| **I** | Index §3, inert: recorded so a later reader does not misread it | 5 |

## 1. Close now (C)

| Issue | Why it can close |
|---|---|
| `[01-slow-group-leading-terms-do-not-cancel]` | Measured and explained at 03 (ratio within 0.34 % of $(1-c_s)/(1+c_s)$); all that remains is the correction note it names. The closing commit adds a **dated correction note** to `docs/handover/A3-V2-FINDINGS.md` §2.2 (additive; outside this campaign's paths, so it needs your word). |
| `[05-b1-moves-stored-a3v2-totals-beyond-their-error]` | Its next step was *your* decision: whether A3 v2 is rebuilt before any physics is read from it. **Proposed: it is superseded.** A3 v2's values predate B1 and every levin-phase-floor change, the current tree cannot open it (schemas changed at 06 and 09), and `handover`'s next production build replaces it. No physics is read from A3 v2. |
| `[06b-premise-check-can-chase-a-flat-residual-to-depth-max]` | Answered by G3's D-cap: at 08's code no call at `1e-7` reaches the cap, one at `1e-8` does, held by its round-off floor (depth beyond 20 changes nothing). L2 closed at G3 on this evidence. |
| `[06c-census-budget-is-not-enforced-inside-a-levin-call]` | A defect of this campaign's census harness, which closes with it; no census verdict depended on it (06e's largest unit 105 s). |

## 2. On `handover`'s path (H)

| Issue | Which `handover` work meets it |
|---|---|
| `[08-quadsource-knots-read-through-private-attributes]` | **D1/D2** change `PrimitivePhase`, `TkSourceFunctions` and the $G_k$ spline. If a private attribute's shape changes, `QuadSourceIntegral`'s knot list shortens silently and 08's knot fix stops acting. A public knot accessor belongs with D2, or D2 checks X10 again. |
| `[06-ray-task-output-does-not-reach-the-launch-log]` | The **next production build**. Any check that greps its log for a task's warning may pass because the warning never arrives. One rehearsal shows it either way. |
| `[05-store-value-diff-compares-volatile-columns]` | **Every value-changing `handover` prompt** needs a `CLAUDE.md` rule 7 pair, and the tool's exit code cannot certify one. Each pair since 05 has classified the four volatile kinds by hand (09's P3 did). Either a small tooling prompt names them in `config/`, or each pair keeps classifying. |

## 3. Error-bound completeness (E → index §2)

| Issue | Why it belongs with the family |
|---|---|
| `[09A-numeric-quad-declared-error-understates-at-the-seam]` | `numeric_quad`'s declared error at seam rows does not bound its error (up to 18× at `1e-7`; the error itself ≤ ~1e-6 of the value). You ruled it off `handover`'s path at G4. |
| `[06c-budget-can-stop-on-a-pre-asymptotic-residual]` | What remains is the near-singular `test_YJJ_log_singularity` class: input conditioning that no estimate inside the quadrature reaches. Next step: whether production reaches those triangles. |
| `[07b-large-raw-phase-calls-can-be-marginally-dishonest]` | Possibly up to 3× understatement on synthetic calls at raw phases up to $10^{11}$; not seen on any referenced production call. |

## 4. The Clenshaw–Curtis fallback (L3 → index §1.3)

Its sibling `[04-theta-abserr-cc-branch-proxy]` is already there.

| Issue | Kind |
|---|---|
| `[06e-cc-declared-phase-term-is-a-crude-proxy]` | Declared term about 6× the first-order response; never binds a request |
| `[06g-node-limited-stop-can-end-a-call-refinement-would-converge]` | 8 calls at `1e-8` unconverged at 1.00003–1.0139 of their request; none at `1e-7` |
| `[07-cc-interior-nodes-shift-with-a-rounded-midpoint]` | A floor of about $\|g\|\,{\rm ulp}(x)$ per leaf, declared by $E$; remedy is a node map with no common shift |
| `[07-cc-fallback-ignores-a-reversed-span]` | Wrong sign on a reversed span; no production span is reversed. A small fix, with `[05-zero-width-span-raises]` already in §1.3 |
| `[07d-cc-fallback-does-not-split-at-table-knots]` | Accuracy and cost, not honesty; V93T10 bounds it |

## 5. Levin accuracy after levin-phase-floor (L → new index §1.26)

All are honest as declared where measured, or understate only on leaves the trust check refuses, or concern the
instruments. None changes a stored value's honesty at production's `rtol`.

| Issue | Group |
|---|---|
| `[07d-levin-own-declaration-understates-below-20pi]` | The Levin solve's error model |
| `[07d-levin-declaration-at-making-understates-on-knotted-leaves]` | The Levin solve's error model |
| `[07d-high-v-levin-leaves-understate-far-below-budget]` | The Levin solve's error model |
| `[06m-levin-floor-misses-node-rounding-far-from-the-origin]` | The Levin solve's error model |
| `[07c-stopped-leaf-declaration-overstates]` | Declarations: tightness |
| `[08-k-loses-to-q-on-three-bessel-cos-component-leaves]` | Declarations: the knot re-solve's threshold by call kind |
| `[08-analytic-knot-redeclaration-leaves-abserr-unchanged]` | Declarations: unexplained, honesty not affected |
| `[08-knot-redeclared-leaves-outside-x9]` | Declarations: a check not extended; nine NaN records |
| `[07c-integrand-noise-above-the-cc-floor]` | Phase precision: a declared phase error for group calls |
| `[05a-t-phase-abscissa-rounding-remains]` | Phase precision: the `expm1` abscissa, producer side |
| `[07d-analytic-phase-steps-at-its-2pi-wraps]` | Phase precision: `BesselPhaseGroup`'s reduction |
| `[07d-f0-steps-where-the-nearest-table-node-switches]` | Phase precision: the tables' nearest-node evaluation |
| `[06h-platform-sin-cos-are-not-correctly-rounded]` | Phase precision: a wrong docstring basis; `EVALUATION_FLOOR` re-derived when `bessel_phase.py` is next opened |
| `[06h-builtin-sum-is-compensated-on-scalars]` | Phase precision: a last-bit scalar/array difference, not observed |
| `[07d-leaf-reference-understates-its-own-error]` | Reference tools |
| `[07d-v4-cannot-reference-high-v-levin-leaves]` | Reference tools |
| `[07d-route-a-qawo-cost-scales-with-k-and-span]` | Reference tools (`tools/filon_reference.py`) |
| `[07d-knot-readers-miss-the-three-bessel-sine-component]` | Reference tools (`tools/filon_reference.py`; production fixed at 08) |
| `[08-blind-spot-unmeasured-where-leaf-references-reach-their-noise]` | Reference tools |

## 6. The one-loop build (OL → index §1.25)

| Issue | Note |
|---|---|
| `[07-equal-momenta-difference-group-beats-at-zero-frequency]` | Already there (2026-11-08); unchanged |
| `[07-located-resonance-crossings-are-counted-not-stored]` | Already there (2026-11-08); unchanged |
| `[06-time-integrals-must-reach-late-resonances]` | **Proposed:** a physics question about which configurations need the QCD and $e^+e^-$ epochs in range, which is the one-loop sampling's scope. The alternative is `handover`, if you want the next production build's $z$ range to answer it. |

## 7. Inert (I → index §3)

| Issue | Why inert |
|---|---|
| `[06-s2-window-metric-floors-on-phi-t-structure]` | A floor on what a metric may assert, which is §3's definition |
| `[07-cc-node-term-takes-one-phase-per-node]` | A trap only if a basis of more than one phase is added; `_Basis_SinCos` has one |
| `[07-location-cuts-a-flat-stretch-at-every-zero-sample]` | No production phase is flat over part of a span; you dropped the rule at 07 |
| `[01-depth20-floor-eta-is-wrong-above-1e12]` | A dated findings script, kept as written; a trap only if reused at seam rows |
| `[03-storefixtures-standin-pickle-and-exit-rows]` | Test support; a trap only for the next stand-in pool on a real store, which no planned prompt builds |

## 8. The four issues handed to this campaign from other boards

These are ruled on their own boards in the closing commit, as agreed.

| Issue (board) | Proposed | Evidence |
|---|---|---|
| `[a3-baseline-quadrature-tolerance-is-unreachable-on-squeezed-triangles]` (`handover`) | **Close** | The depth-20 cliff is gone. At 08's code the length-share `local_atol` is removed (since 06c), no call at `1e-7` reaches the cap, and one of 144,741 at `1e-8` does, held by its floor (G3, D-cap and D-atol). The pair `(1e-32, 1e-7)` is reachable. |
| `[a3-baseline-unconverged-rows-are-stored-and-cannot-be-removed]` (`handover`) | **Close** | Its live question was what the flag means and what a consumer gates on. Answered at G3 and G4: `total_converged` is documented (08a–08c) and false on 1 of 9,280 rows at `1e-7`; since 09 each row also stores `total_within_request` and `numeric_quad_converged`, so a consumer can decline a row without deleting it. Writing that consumer filter belongs to whoever writes the consumer. |
| `[02-levin-cost-growth-may-be-a-stale-Gk-phase-artefact]` (`handover`) | **Close** | Its question, whether the growth is the fixture's, is answered: no. The 2026-11-21 narrowing puts the growth at the $10^8$ rung in 06e's commit, honest, chased at the harness's `rtol = 1e-12`; G3 made the depth cap a cost guard. What a B2a cell costs at `1e-12` is the harness's own choice. (Alternative: narrow it and leave it on `handover`, unassigned.) |
| `[04-roundoff-floor-can-be-infinite]` (`levin-refactor`) | **Narrow**, stays in §1.3 | At 08's code no row and no call stores an infinite error at either `rtol` (08 Part D, `D-conv.md`; A3 v2 had 558 rows). `_roundoff_floor` still returns `+inf` by design, so the warning to code that sums floors stands. |

## 9. What the closing commit then does

- **Board:** close the 4 (C) entries into §4; add an `**Assigned (2026-12-12):**` line to the 3 + 3 + 5 + 19 + 1 + 5 others; refresh the stale header (it still reads 2026-11-07) and mark the campaign **closed**.
- **Index:** delete the 4 closed rows; move each other row from §1.24 into its destination; add §1.26; leave §1.24 a short closing paragraph; correct the count and the date: 144 → 137 as proposed (4 closed here, 3 on `handover`'s board).
- **Other boards:** apply §8 on `handover`'s and `levin-refactor`'s boards, and in the index rows that point at them.
- **A3-V2-FINDINGS.md:** the dated correction note for `[01-slow-group-leading-terms-do-not-cancel]`, if you agree.
- **README:** the status line, and the C5 list's outcome.
