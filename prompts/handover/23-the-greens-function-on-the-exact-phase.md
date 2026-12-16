# Prompt 23 — the Green's function on the exact phase, end to end

**Campaign:** [`README.md`](README.md) · **Board item:** **23**, the fourth of the phase repair's prompts
(README §7 **D8**; [`docs/handover/PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md) §4) ·
**Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-16, after prompt 22 landed (`d5810a082`), the user had seen its result, and the user had closed
`[21-the-fixed-stop-set-makes-the-exact-phase-cost-four-times-the-residual-table]` (`7fb04667d`). **Revised**
2026-12-16, before dispatch, on the user's decision to spline the logarithm of each amplitude (§0.1 item 6).

**Where it runs:** on the laptop, in a worktree of its own at the dispatch SHA. Orchestrated on the laptop
([`orchestrator/prompt-23.md`](orchestrator/prompt-23.md)).
**Uses:** no Ray, no lock, no datastore on disk beyond `StoreFixtures/`. Production's LambdaCDM and QCD backgrounds
are built Ray-free, as prompts 17–22 built them.
**Changes production:**
- `GkWKBIntegration` (compute and store) builds $G$ from the exact phase, `ComputeTargets/exact_phase.py`, and
  re-matches it at every declared point below its anchor;
- a new child table `GkWKBPiece`, new columns on `GkWKBValue` and on `GkSource`'s values, and the factories, the
  lookup key, the sharding and datastore configuration, the inventory and `FINGERPRINT_FORMAT` to match;
- `GkSourcePolicyData` and `GkSourceFunctions`: splines in $z_s$ split at every declared point, on a
  `SegmentedPrimitivePhase`, with the amplitude splined as its logarithm;
- `TkSourceFunctions`: $T$'s amplitude $M$ splined as its logarithm, per piece, in place of $M$ itself (§0.1 item 6).
  This is the one change to $T$'s consumer; $T$'s stored values do not move;
- `QuadSourceIntegral.build_partition`: every declared point inside $G$'s oscillatory range in $z_s$ is a partition
  edge;
- **the $\rho$ path is retired:** `cached_phase_residual`, `phase_residual.py`, `WKB_phase_function` and every key,
  label and column built on them. `phase_residual_integrand` stays, bit for bit, because it builds the source grid
  (§2.6);
- one solver label for the exact phase, for both sectors, in place of the $\rho$ table's, and `main.py` and
  `test_main_plumbing` to match.

**Commits:** one commit, made by the orchestrator after review. It holds the code, the tests, the records, the log,
the board and `docs/OPEN_ISSUES.md`.
**Closes** (design §6): `[16-the-gk-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]` on Q5;
`[18-the-representations-amplitude-jumps-with-h-at-qcds-break-points]` on Q3, now that both sectors re-match;
`[18-the-exact-phase-is-not-non-oscillatory-across-a-qcd-break-point]`, leaving the `[19-…]` issues;
`[22-phase-residual-integrand-builds-the-source-grid-and-must-outlive-phase-residual]` on Q6;
`[22-the-consumers-cubic-spline-of-m-is-wrong-by-h4-p4-over-384]` on Q12. It writes three of the code comments D8
requires, and a fourth for the logarithm's spline (§2.7).
**Recommended model:** **Opus**.

---

## 0. Why this exists

Prompt 22 put the transfer function on the exact phase, producer to consumer, and left $G$ on $\rho$ bit for bit.
This prompt does the same for the Green's function, and then removes $\rho$. Design §4 says why producer, storage
and consumers land together: a producer that stores pieces its consumer ignores is wrong on QCD at the commit
between them.

What it builds is what prompt 19 measured and the user chose (README §7 D8, option (d) with R1):
- **the representation** of design §1.2, for $G$: production's matching formula at the anchor with the exact
  $\omega$ and $d\ln\omega/dz$, then a re-match at every declared point below it. The anchor is the numerical stop
  for a seeded object and $z_s$ for a pure-WKB one. $G$ has no $e^F$;
- **the consumer** of design §1.3, for $G$: at each $z_R$, cubic splines in $\log(1+z_s)$ of the amplitude's
  logarithm and of $\varphi_G = \Theta_R + k\tau.{\rm delta}(z_s, z_R)$, split at every declared point in $z_s$.
  Design §1.3 and prompt 19 spline the amplitude itself; the logarithm is the user's decision of 2026-12-16, for
  $G$ and for $T$'s $M$ (§0.1 item 6).

**What makes it right is that it reproduces prompt 19**, through the code production will run
(`GkWKBIntegration.compute` and `.store`, then `GkSourcePolicyData`'s functions):
- **seeded objects** against Part 3's `Rep`, on all 50 $k$ of both models;
- **pure-WKB objects and the consumer** against Part 4's $G$ part, on its 12 cells.

That is this prompt's acceptance. The constant-$w$ controls of prompt 16 then show that the $x^{-2}$ error of
`[16-the-gk-lg-frequency-…]` is gone from $G$.

**This prompt makes no rehearsal pair.** `CLAUDE.md` invariant 7 certifies a prompt that changes how values are
computed by a rehearsal pair. Design §4 gives that certificate to prompt 24, for $T$ and $G$ together, after this
prompt. Record this in the log as `STRUCTURALLY REQUIRED`, citing design §4. What this prompt does certify is that
nothing outside $G$ moves (Q6).

### 0.1 What writing this prompt found

1. **Part 4's $G$ sources were all pure WKB; production's are not.**
   - Part 4's `G_part` (`p4_consumers.py:456-570`) matched every source in its band to $(0, 1)$ at $z_s$, and read
     each at one $z_R$: the largest source-grid node at or below the band's bottom.
   - Production starts a $G$ object pure-WKB only below $\sqrt{z_{e3}z_{e4}}$. Above that limit it seeds the
     object from the numerical run's stop (`Gk_WKB_numeric_parent`, `main.py:434-471`). Part 4's band runs up to
     $G$'s numerical stop, so its upper part is seeded in production.
   - **So the reproduction drives production's code on the harness's inputs:**
     - Q1 builds pure-WKB `GkWKBIntegration` objects at Part 4's band sources (the class accepts either kind) and
       compares them with Part 4's `Rep`;
     - Q1 checks seeded objects separately, against Part 3's `Rep`. That is one source per $k$ (the largest
       source-grid node at or below horizon exit), matched at production's numerical stop
       (`from_18/p2_hybrid.py:9-11`, `p3_option_d.py:290-345`).
     - Part 4 measured no consumer over seeded sources. Q4 records whether a declared point ever lies in a
       consumer's seeded $z_s$ range.
2. **Which samples end a piece in $z_s$ is measured first, and it can need a new kind of object.**
   - Part 4 put sources $2\sigma$ either side of each declared point (`side_samples`). Design §3 asked whether the
     source grid's straddling pair can end each piece instead (`CosmologyConcepts/wavenumber.py:113-126`).
   - For $T$, prompt 22's Q4 answered no: the pair left 3 points with no piece at QCD $k$ index 37.
   - **For $G$ a side sample is an object.** It is $G(z_R; u \pm 2\sigma)$ at every $z_R$. Its source is not a
     `redshift` row, since a redshift row is identified to $10^{-7}$ relative.
     - In the pure-WKB range it is a function of the cached solve alone.
     - In the seeded range it would need a numerical run from an off-grid source.
   - **This prompt therefore measures three arrangements before any production code changes (§2.1, Q4):**
     - one spline across the point (today's);
     - the straddling pair, each piece's spline extrapolated to the point;
     - Part 4's side samples.
   - It takes the simplest that hands on no more than the side samples. **If only the side samples will do, it
     stops**, and the orchestrator puts the choice of how to produce them to the user (§5).
3. **The solver label is stale.**
   - Since prompt 22, $T$ records its phase under `PHASE_SOLVER_LABEL`, `wkb-primitive-stepping4`
     (`WKB_phase_function.py:117-119`, `TkWKBIntegration.py:21-31`). That is the $\rho$ table's label, carrying
     its Gauss order, though $T$ no longer uses $\rho$.
   - This prompt gives the exact phase one label for both sectors, and registers it in `main.py`
     (`main.py:4296-4316`).
   - **$T$'s stored values do not change, but its solver reference does.** Q6 says so and compares everything else.
4. **`phase_residual_integrand` builds the source grid.**
   - `main.py`'s `source_grid_spacing_profile` (`main.py:785-940`) calls it for both sectors, and
     `ComputeTargets/tests/test_source_grid.py` imports it.
   - It must outlive `phase_residual.py`, unchanged in every bit it computes
     (`[22-phase-residual-integrand-builds-the-source-grid-and-must-outlive-phase-residual]`).
   - Q6 builds the source grid at the dispatch SHA and after, on both models, and compares in `float.hex`.
5. **The cache is keyed by store id.** `cached_exact_phase` serves one solve per (model, $k$, sector) to every $G$
   object at that $k$. That is intended: one solve serves all of a $k$'s sources.
   - Two models given one store id in a script share a solve
     (`[22-the-exact-phase-cache-shares-a-solve-between-models-given-one-store-id]`); prompt 22's own round trip fell
     into it.
   - Every script here clears the cache (`clear_exact_phase_cache`) between models and before each timed object.
6. **Both amplitudes are splined as their logarithms: the user's decision.**
   - **The issue.** `TkSourceFunctions` splines $T$'s amplitude $M$ itself, in $u = \log(1+z)$
     (`TkSourceFunctions.py:631`). `GkSourcePolicyData` splines $G$'s amplitude
     `sin_coeff*sqrt(H_ratio/sqrt(omega_WKB_sq))` itself, in $\log(1+z_s)$ (`GkSourcePolicyData.py:783-795`).
     Prompt 19's harness does the same for both. Each amplitude is near $e^{pu}$, so a cubic spline of it is wrong
     by $h^4p^4/384$ relative at mid-interval
     (`[22-the-consumers-cubic-spline-of-m-is-wrong-by-h4-p4-over-384]`).
   - **What is already known.** Prompt 22 measured it for $M$ (`t-exact-phase/out/m_spline_error.txt`): the median
     error at the stored samples' log-midpoints matched $h^4p^4/384$ to four figures ($1.17\times10^{-8}$ at
     $w = 1/3$). End intervals reach $1.19\times10^{-7}$. A spline of $\ln M$ is $2\times10^{-10}$. $\ln M$ is
     nearly linear in $u$, so its spline is near exact, and the same holds for $G$'s amplitude in $\log(1+z_s)$.
   - **The decision.** The user, 2026-12-16, asked whether to switch or measure first: *"If we already know the
     logarithm is going to be better, then we should use that."* So production splines the logarithm of each
     amplitude and exponentiates on reading, for $G$ and for $T$'s $M$.
   - **The sign.** Find out whether a stored amplitude can be negative (for example a negative $B_j$ or
     `sin_coeff`). If it can, spline $\ln\lvert A\rvert$ and carry the sign per piece: $B_j$ is constant on a piece,
     so the sign is too. An amplitude that changes sign or reaches zero within a piece is a defect: stop. The log
     says which case holds, for each sector.
   - **The harness is changed to match, in place** (item 9): `p4_consumers.py`'s `T_part` and `G_part`, and
     prompt 22's `te_common.T_part_d`, which mirrors `T_part` line for line. Each splines the logarithm, with the
     reason in a comment, as prompt 22's change to `T_part` did. No copy splining the amplitude itself is kept.
   - **What it moves.** $T$'s stored values do not move, but `TkSourceFunctions`' readings of $T$ and $dT/dz$ do
     (Q6). Q12 measures what each sector's consumer hands on before and after the switch.
   - $T$'s $d\ln M/dz$ spline stays as prompt 22 left it: $(1+z)\,d\ln M/dz$, the user's option (b). It is not
     derived from the new spline.
7. **$G$ has no $d\ln M/dz$ consumer.** Its frequency is the phase's rate: `PrimitivePhase.theta_deriv`, the
   leading term's derivative plus $\varphi_G'$. Prompt 22's option (b) therefore has no counterpart here
   (`[16-…]`, corrected 2026-12-16).
8. **Tests built on $G$'s $\rho$ path, and on $\rho$ itself.**
   - The list: `test_gk_wkb_phase`, `test_phase_residual`, `test_residual_table_reuse`, the $G$ parts of
     `test_stored_phase_residual` and `test_gauss_order_key`, `wkb_reference`, `convergence_reference`, and the
     factory tests that name `rho_gauss_order` (`ObjectFactories/tests/`).
   - Each test is rewritten on the exact phase if what it guards still exists, or removed with the $\rho$ path if it
     does not.
   - The log lists every one, with which and why (§2.9).
9. **If a decision makes production's consumer differ from Part 4's, the harness is changed to match.** As prompt 22
   changed $T$'s `consumer_d` on the user's word, change `G_part` in place, with the reason in its docstring. Never
   keep a second copy of it. Changing it is a deviation, and the log records it. Item 6's decision is one such
   change, made before Q4 runs (§2.1).

### 0.2 The questions this prompt must answer

The record document's §1 answers each question in order. Each answer opens with yes, no, or a number, and names the
output it comes from.

| # | Question | Answered by | Form |
|---|---|---|---|
| Q1 | Do production's stored $G$ rows reproduce prompt 19's representation (`bp_rep.Rep`)? (a) seeded, Part 3's source per $k$, all 50 $k$ of both models; (b) pure-WKB, every band source of Part 4's 12 $G$ cells | §2.8 | per model and kind, the largest $\lvert\Delta G\rvert/{\rm env}$ and $\lvert\Delta G'\rvert/({\rm env}\,\omega)$ at the stored samples; yes/no within the bar; the pieces' $B_j$, $\delta_j$ and anchors against `Rep`'s |
| Q2 | Does production's consumer reproduce Part 4's $G$ consumer, changed to spline the amplitude's logarithm, and what does it hand on against the tight reference? | §2.8 | per model, the largest difference from `G_part`'s `consumer_d` at Part 4's off-node sources, yes/no within the bar; the worst error against the tight reference, beside Part 4's (LambdaCDM $1.12\times10^{-7}$, QCD $1.41\times10^{-4}$) |
| Q3 | Is $G$ continuous across every re-match? | §2.8, §2.9 | the largest $\lvert\Delta G\rvert/{\rm env}$ and $\lvert\Delta G'\rvert/({\rm env}\,\omega)$ between the two pieces at a point, per model; at each point $B_j/B_{\rm equiv} - 1 - \tfrac12\Delta H/H$, beside prompt 19's $-2.37\times10^{-9}$ in $K$'s band and its $K_c$–$K_c$ figures below the junction (HYBRID-BREAKPOINTS §5.2, §7.3) |
| Q4 | Which arrangement ends each piece in $z_s$: one spline across the point, the straddling pair extrapolated, or the side samples? Does a declared point ever lie in a consumer's seeded $z_s$ range? | §2.1 | the verdict by the rule in `rules.md`; the worst consumer error with each, per model, over the band and in the intervals holding or next to a point; the count of ($k$, $z_R$) whose seeded range holds a point |
| Q5 | Is `[16-the-gk-lg-frequency-…]` gone from $G$? | §2.8, the constant-$w$ controls | the fitted $c_2$ of the stored exact $\omega$ and of the consumer's phase rate, at $w = 1/3, 2/9, 1/5, 1/9$, beside prompt 16's production figures (0.05499996, 0.07031245, 0.15624992 at 2/9, 1/5, 1/9) |
| Q6 | Does anything outside $G$ change, but $T$'s amplitude spline? | §2.8 | yes/no: $n$ of $n$ stored $T$ values identical in `float.hex` (the solver reference aside, §0.1 item 3); `TkSourceFunctions` against the changed `T_part_d`, within the bar, on prompt 22's Q2 cells; the source grid identical in `float.hex` on both models; the background's tables identical |
| Q7 | Is every declared point inside $G$'s oscillatory range in $z_s$ a partition edge, beside $T$'s, and does no phase group span one? | §2.9 | yes/no; the test, and the mutation it was seen to fail on |
| Q8 | Does a failed solve fail the $G$ object loudly, naming its store id, $k$ and sector, with nothing stored? | §2.9 | yes/no for each of the adapter's four refusals, for a seeded and a pure-WKB object |
| Q9 | Does $G$ survive the store? | §2.9 | yes/no: a `GkWKBIntegration` written through the factory to a `StoreFixtures` store and read back, then assembled into a `GkSource` and read back, builds `GkSourcePolicyData` functions identical in every `float.hex`; the key holds the adapter's settings and not `rho_gauss_order`; `FINGERPRINT_FORMAT` before and after |
| Q10 | What does a $G$ object cost now, and a `GkSourcePolicyData` build? | §2.8, the cost | per model, medians and ranges of wall time per object (compute and store; the first object of a $k$, which pays the solve, apart from the rest), and per `GkSourcePolicyData` build, against today's |
| Q11 | Is $\rho$ gone? | §2.6 | yes/no: no import of `phase_residual` (bar the integrand's new home), `cached_phase_residual`, `WKB_phase_function`, `RHO_GAUSS_ORDER` or `rho_gauss_order` outside `docs/` and `prompts/`; the one solver label both sectors record |
| Q12 | What did splining the logarithm change, for each sector? | §2.8 | per sector and model, the amplitude's spline error at the stored samples' log-midpoints before and after, on Q2's cells and on the constant-$w$ stand-ins, beside $h^4p^4/384$; the consumer's worst error against the tight reference before and after: $T$ and $dT/dz$ beside prompt 22's (LambdaCDM $1.169\times10^{-7}$ and $5.936\times10^{-8}$; QCD $1.457\times10^{-4}$ and $2.394\times10^{-4}$), $G$ beside Part 4's; whether LambdaCDM's $T$ figure was set by $M$'s spline |

---

## 1. Read first

1. README §7 **D8**, and [`PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md), all of it.
   - §1.2 is the representation, §1.3 the consumers.
   - §3 covers the storage, the side samples and the partition.
   - §5 is the comments table, §6 what happens to the issues, §7 old stores.
2. **Prompt 22, which this prompt mirrors:** [`22-the-transfer-function-on-the-exact-phase.md`](22-the-transfer-function-on-the-exact-phase.md),
   [`T-ON-THE-EXACT-PHASE.md`](../../docs/handover/T-ON-THE-EXACT-PHASE.md) (§2 what production now does, §7 what
   this prompt inherits), [`t-exact-phase/issues.md`](../../docs/handover/t-exact-phase/issues.md), and its log
   [`logs/22-…`](logs/22-the-transfer-function-on-the-exact-phase.md): its deviations, its two stops and the user's
   decisions on them, and the orchestrator's review.
3. **What it built, which this prompt reuses:**
   - `ComputeTargets/TkWKBIntegration.py`: `Tk_WKB_payload`, `_match`, `_converted`, the re-match and the exact
     formation of $\varphi$ and $\Theta$;
   - `ComputeTargets/primitive_phase.py`: `SegmentedPrimitivePhase`, `exact_leading_phase`,
     `reduce_exactly_mod_2pi`;
   - `ObjectFactories/TkWKBIntegration.py`: the `TkWKBPiece` table, its write and read in the parent's
     transaction, the key's settings from `exact_phase_settings()`;
   - `QuadSourceIntegral.build_partition`: $T$'s declared points as edges (:420-450);
   - `tools/store_value_diff.py`: `VALUE_ORDINAL_COLUMNS`;
   - the stand-ins in `ComputeTargets/tests/tk_exact_phase_standin.py` (`JumpModel`, `run_T`);
   - `ComputeTargets/TkSourceFunctions.py`, its per-piece splines (:600-640), which §0.1 item 6 changes;
   - prompt 22's records in `docs/handover/t-exact-phase/scripts/`: `te_common.T_part_d` (the $T$ harness Q6
     re-runs, changed in place), `q123_reproduction.py` and `m_spline_error.py` (which Q12 extends).
4. [`EXACT-PHASE-ADAPTER.md`](../../docs/handover/EXACT-PHASE-ADAPTER.md), §2 and §6, then
   `ComputeTargets/exact_phase.py`: `cached_exact_phase`, `ExactPhase.read`/`read_t`, the stop set and its `side`
   rules, `exact_phase_settings()`, the refusal, `clear_exact_phase_cache`.
   - This prompt calls it as it is. **A change to the adapter is a stop** unless it is a defect in it, found and
     shown. The one exception is comments and docstrings that name `phase_residual` (:8, :109, :731-747), which
     are updated as that module goes: the diff of `exact_phase.py` must touch nothing else.
5. **Production's $G$ today:**
   - `ComputeTargets/GkWKBIntegration.py`: `compute` (:364-427), `store` (:429-612; the matching formula, the
     cos-free convention, the exact phase per sample, `theta_residual`), `GkWKBValue`, the `rho_gauss_order`
     accessor;
   - `Quadrature/integrators/WKB_phase_function.py`, its $G$ path, and `ComputeTargets/phase_residual.py`, all of
     which go;
   - `ObjectFactories/GkWKBIntegration.py`: `register`, the lookup (`rho_gauss_order` at :195, :311, :341, :547,
     :605, :888, :974, :1249, :1386), `store`, `validate_on_startup`, `inventory_spec`, the value table and the
     value reads;
   - `ComputeTargets/GkSource.py` and `ObjectFactories/GkSource.py`: `assemble_GkSource_values`, the rectifier of
     $\theta$'s cycle counts, and the copy of each WKB value's columns into the source's value table (:481, :908,
     :1005, :1181);
   - `main.py`: `Gk_WKB_numeric_parent` (:434-471), `build_Gk_WKB_work` (:2154-2440), the `GkSource` build
     (:2473-2700), the solver labels (:4296-4316);
   - `config/datastore.py`, `config/sharding.py`, `config/fingerprint.py` (`FINGERPRINT_FORMAT = 7`),
     `ObjectFactories/tests/test_store_fingerprint_golden.py`, `test_fingerprint_format_guard.py`;
   - `extract_GkWKB_data.py` and `extract_GkSource_data.py`.
6. **Production's $G$ consumer:**
   - `ComputeTargets/GkSourcePolicyData.py`: `_build_phase` (:145; its docstring explains $\varphi_G$ and the
     unwrap), `_phi_samples` (:219), `_classify_Levin` (:273), `_create_functions` (:712-826);
   - `ComputeTargets/spline_wrappers.py` (`GkWKBSplineWrapper`);
   - `QuadSourceIntegral`: `_phase_group_knots` (:167), `build_partition` (:314), and where `Gk_f.phase` is read.
7. **The harness the code must reproduce,** in `docs/handover/hybrid-breakpoints/scripts/`:
   - `bp_rep.py`: `Bg`, `Piece`, `Rep` (the anchor match, then the re-match at each point, :185-293);
   - `p4_consumers.py`: `G_part` (:456-570). It builds the band, the off-node sources, the tight reference,
     `side_samples`, `split_splines`, `consumer_d`, and `option_d`, which drives the solvers;
   - `p3_option_d.py`, and `from_18/p2_hybrid.py`'s numerical $G$ (one source per $k$);
   - `from_18/from_17/p2_backgrounds.py`: `match` and `model_bundle`.
8. [`HYBRID-BREAKPOINTS.md`](../../docs/handover/HYBRID-BREAKPOINTS.md) §5.2, §7 and §8, and its outputs:
   `out/p3_option_d_shard*`, `out/p4_consumers_shard{0..4}of5.{txt,json}` (`g_k_indices`, `per_k`),
   `out/p5_readings_part3.txt`, `out/p5_readings_part4.txt`. These are the numbers Q1–Q3 compare with.
9. [`EXACT-PHASE-PROTOTYPE.md`](../../docs/handover/EXACT-PHASE-PROTOTYPE.md) §0 and its control arm, for $G$
   (`out/s02_control_and_Lx.txt`), which Q5 repeats. Prompt 22's Q5 script, `t-exact-phase/scripts/q5_controls.py`,
   did it for $T$.
10. **The stand-ins:** `ComputeTargets/tests/exact_phase_standin.py` (`ConstWModel`, `NullPointCosmology`),
    `tk_exact_phase_standin.py` (`JumpModel`), and `ComputeTargets/analytic_Gk.py` (the exact $G$ at constant $w$).
11. `StoreFixtures/real_store_fixtures.py`: a small real store, no Ray, for the round trip.

**Gate:**
- `git status --short` is empty in the worktree, and `./venv/bin/python -m runregistrykit list`, run in the main
  checkout, shows nothing `running` or stale.
- The eight test roots' counts are taken at the dispatch SHA (`CLAUDE.md`), and recorded in the log.
- **The live controls,** before the harness changes (§2.1).
  - Re-run one QCD $G$ cell of Part 4 (`p4_consumers.py --model QCD --k …`), and check that its printed $G$ line
    equals the shard's.
  - Re-run one QCD $G$ cell of Part 3 at $n = 5$ (`p3_option_d.py --model QCD --k … --sector G --n 5`), and check
    that its lines equal the shard's.
- **The domain.** Every anchor of the reproduction must lie inside the adapter's domain, below $z_{e2}$. That means
  each seeded object's numerical stop and each band source. Every $z_R$ must lie at or above its lower end. If one
  does not, stop.
- **The grids.** Record whether production's response samples are source-grid nodes, and so stops of the adapter's
  fixed set. If they are not, the log says how many are read by short integration.

---

## 2. What to do

### 2.1 First: the end arrangement in $z_s$ (Q4), and the "before" records

**Before changing any production code:**
1. Write `docs/handover/g-exact-phase/state/rules.md`. It fixes Q4's rule, the bars of §2.8, Q5's threshold, the
   cells and the comparison rules. The log records its mtime and SHA-256. Nothing that reads prompt 19's numbers
   runs before it.
2. **The "before" records of the amplitude splines (Q12),** with the harness as committed at the dispatch SHA:
   - each sector's amplitude spline error at the stored samples' log-midpoints, on Q2's cells and on `ConstWModel`
     at the four $w$ of Q5 (prompt 22's `m_spline_error.py` did this for $M$);
   - `G_part`'s `consumer_d` against the tight reference on Part 4's 12 cells, which should reproduce Part 4's
     figures.
3. **The harness change (§0.1 item 6).** Change `p4_consumers.py`'s `T_part` and `G_part`, and
   `te_common.T_part_d`, in place, to spline the amplitude's logarithm, each with its reason in a comment. Re-run
   one $T$ cell and one $G$ cell of Part 4, and say how far each moved from its shard's line. Everything from here
   on uses the changed harness.
4. **Q4.** Write a script of this prompt's own. It imports the harness read-only, through `bp_common`, as prompts
   21 and 22 did; it does not edit it beyond step 3. Run `G_part`'s construction on all 50 $k$ of both models, at
   Part 4's $z_R$ and over Part 4's band, three ways:
   - **unsplit:** one spline across every point, as production splines today;
   - **pair:** `side_samples` removed, each piece's spline extrapolated from its last source-grid node to the point;
   - **side:** with Part 4's side samples, as Part 4 ran it but for step 3's change.

   Read each at Part 4's off-node sources against the representation read directly (`Rep(...).at(z_R)`). Part 4
   found that reading within $1.91\times10^{-9}$ of the tight reference, and it needs no numerical solve. On Part
   4's 12 cells, also read against the tight reference, as Part 4 did.
   - **The rule, fixed here:** take **unsplit** if, for each model, its worst error is no larger than **side**'s at
     three significant figures, both over the band and over the intervals holding or next to a declared point.
     Otherwise take **pair** on the same test. Otherwise **side**.
   - Report the worst per model with each, and the cells where they differ most.
   - **Also report** every ($k$, $z_R$) of production's work (§2.8's sample, at least) whose seeded $z_s$ range
     holds a declared point. Seeded means at or above $\sqrt{z_{e3}z_{e4}}$ and inside the consumer's WKB range.
   - **If the verdict is side, stop** (§5). Production would then need $G$ at sources that are not `redshift`
     rows. How to produce them is a design choice for the user, with the measurement in hand:
     - stored objects;
     - values the consumer computes from the cached solve;
     - something else.
5. **The "before" records for Q6, Q10 and Q12,** at the dispatch SHA:
   - §2.8's $T$ sample stored through today's code, every value in `float.hex`;
   - `TkSourceFunctions`' $T$ and $dT/dz$ against the tight reference on prompt 22's Q2 cells, which should
     reproduce prompt 22's figures;
   - both models' source grids and background tables;
   - today's $G$ cost on the cost cells.

### 2.2 The producer: `GkWKBIntegration`

**The solve.** The WKB task calls `cached_exact_phase(model, k_exit, "Gk", model.z_sample, store_id)` inside the Ray
worker, as $T$'s does. Whatever crosses Ray is a plain payload; the remote function is a thin wrapper of a plain
function that the tests drive through `._function`. Follow `Tk_WKB_payload`'s layout unless $G$ needs otherwise,
and record any difference.

**The representation, design §1.2, as `bp_rep.Rep` builds it for $G$:**
- **Piece 0** is anchored at $z_{\rm init}$. That is the numerical stop for a seeded object (`z_init`) and $z_s$ for
  a pure-WKB one.
  - $(B_0, \delta_0)$ come from production's matching formula (`store`, STEP 1–2, the cos-free convention), with the
    exact $\omega$ and $d\ln\omega/dz$ from the reading in place of the Liouville–Green ones.
  - The initial data are `G_init` and `Gprime_init` as today: the numerical stop's for a seeded object, $(0, 1)$
    for a pure-WKB one.
- **At every declared point $u$ below the anchor and above the lowest response sample,** as $T$'s re-match does
  (`_cosmology_break_points(…, kind=BREAK_POINT_ALL)`, as the adapter takes them; never a literal):
  - $G$ and $G'$ come from the piece above: its state read at $u + \sigma$, and its phase and $1 + z$ at $u$.
  - **Its phase at $u$ is formed exactly** and reduced by `reduce_exactly_mod_2pi` before any sine or cosine.
  - They are matched with the lower side's $\omega$, $d\ln\omega/dz$ and $\epsilon$ at $u - \sigma$.
  - The new piece is anchored at $z(u)$, with $R_a = R(u - \sigma)$ and $H_a = H(u - \sigma)$.
- **On piece $j$:** $G = B_j\sqrt{H_{a_j}/H}\,\omega^{-1/2}\sin\Theta_j$.
- **The phase** is formed exactly, as prompt 22 §0.1 item 1 says and `Tk_WKB_payload` does:
  - $\Theta_j$ from `exact_leading_phase`, with the leading primitive $\tau$, reduced exactly;
  - $\varphi_j = c_j + \delta_j - R_{a_j} + R(z)$, with $c_j$ reduced exactly.

  **$\varphi$ is never the float difference of two numbers of size $k\tau$.**

**Per sample, the value row holds** (design §3):
- the amplitude $B_j\sqrt{H_{a_j}/H}\,\omega^{-1/2}$;
- the exact $\omega$;
- $\varphi$, in `theta_residual`, as $T$'s does;
- $\Theta$, as `theta_div_2pi`/`theta_mod_2pi`;
- the piece index;
- $G$ itself, in `G_WKB`.

`sin_coeff`, `cos_coeff` and `H_ratio` keep a meaning or go; the log says which, and what each consumer reads in
their place.

**The refusal (P3).** A `KummerSolveError` from the adapter fails the object. It propagates with the adapter's note
naming the store id, $k$ and sector, and nothing is stored. There is no fallback to $\rho$ and no partial row.

### 2.3 Storage: the piece table, the columns, the key, the fingerprint

- **`GkWKBPiece`**, a child table of `GkWKBIntegration`, sharded with it by `k`, on `TkWKBPiece`'s pattern. It has
  one row per piece. End samples in $z$ belong to $T$'s consumer, not $G$'s, so it holds none unless your design
  needs them; record which.
- **The new value columns** of §2.2, on `GkWKBValue`, and on `GkSource`'s value table wherever the consumer reads
  them there.
- **The key.**
  - `rho_gauss_order` leaves `GkWKBIntegration`'s key, its `inventory_spec` and every lookup.
  - The adapter's settings enter them, from `exact_phase_settings()`, read at call time as $T$'s are.
  - The payloads `main.py` builds for the lookups follow. Nothing in the key is a literal.
- **The factory** writes and reads the pieces with the object, in its transaction. `validate_on_startup` and the
  value reads (`ObjectFactories/tests/test_value_reads_parent_key.py`) follow.
- **The configuration:** `config/datastore.py` and `config/sharding.py`. Per-table facts go through the factory's
  `register()` or `config/`; the datastore layer is not touched (`datastorekit` is not this repository's).
- **`FINGERPRINT_FORMAT`** moves from 7 to 8, with a new golden file. These follow:
  - `StoreFixtures/real_store_fixtures.py`, `tools/inventory_report.py`, `tools/store_value_diff.py` (the ordinal
    column), and their tests;
  - `extract_GkWKB_data.py` and `extract_GkSource_data.py`, which read the new columns so that they do not crash on
    a new store.
- Schema changes are free here: nothing is backfilled, and old stores are read at their own SHA (design §7). No
  reader learns the old schema.

### 2.4 The consumer: `GkSourcePolicyData` on a segmented phase

Build design §1.3's $G$ consumer as the changed `G_part` builds it, with Q4's arrangement:
- at each $z_R$, cubic splines in $\log(1+z_s)$ of the amplitude's logarithm (exponentiated on reading, with the
  sign of §0.1 item 6) and of $\varphi_G = \Theta_R + k\tau.{\rm delta}(z_s, z_R)$, **one pair per piece in
  $z_s$**;
- $\varphi_G$ from the stored $\varphi$ and $k\tau.{\rm delta}(z_s, z_{\rm init})$, as `_phi_samples` forms it
  today. It is never a difference of two numbers of size $k\tau$;
- the phase as a `SegmentedPrimitivePhase` with $G$'s sign and anchor;
- $G = A\sin\Theta$ through `GkWKBSplineWrapper`, or its replacement.

**What must be re-read, not assumed:**
- **The unwrap and the rectifier.** `_phi_samples` unwraps $\varphi_G$ by whole cycles, in ascending $z_s$, and
  checks the unwrap against `GkSource`'s rectifier, which repairs the $2\pi$ wraps of $\delta\Theta$ between
  neighbouring sources.
  - With the exact phase and re-matched objects, say whether the wraps still occur and whether the rectifier still
    has work.
  - Keep, adapt or remove each, and the log says which and why. The unwrap must not cross a piece boundary.
- **`_classify_Levin`** reads `theta_deriv`, and must read the segment for its $z_s$.
- **`GkSourceFunctions`** exposes its declared points (`break_points`), as `TkSourceFunctions` does, for the
  partition.

A one-segment `SegmentedPrimitivePhase` is today's `PrimitivePhase` in `float.hex` (prompt 22's test). Keep that
test.

**$T$'s consumer, `TkSourceFunctions`:** its per-piece `"M"` spline becomes a spline of $\ln M$ (or $\ln\lvert M\rvert$
with the piece's sign), exponentiated wherever $M$ is read. Nothing else in it changes: the phase, the
$(1+z)\,d\ln M/dz$ spline, the pieces and their bounds stay as prompt 22 left them.

### 2.5 Partition edges for $G$

In `QuadSourceIntegral.build_partition`, every declared point inside $G$'s oscillatory range in $z_s$ becomes a
partition edge, beside $T$'s. The composed phase is split there, and `adaptive_levin_sincos` assumes a smooth phase
on its span.
- The points come only from the cosmology's declaration.
- A test pins it (Q7).
- Extend prompt 22's comment there to say $G$'s are edges too.

### 2.6 Retiring the $\rho$ path

**Goes:**
- `cached_phase_residual`, its cache and `RHO_GAUSS_ORDER`, and `ComputeTargets/phase_residual.py` itself;
- `Quadrature/integrators/WKB_phase_function.py` and its labels;
- `GkWKBIntegration`'s `rho_gauss_order`;
- every key, payload, column and inventory entry built on them;
- the tests whose subject goes (§2.9).

The comments in other modules that cite them are updated where they would otherwise name code that no longer exists
(`GkNumericIntegration.py:105`, `TkNumericIntegration.py:116`, `primitive_phase.py:677, :709`,
`LiouvilleGreen/WKBtools.py:60, :151`, `exact_phase.py` as §1 item 4 allows). Records under `docs/` and `prompts/`
are left as written.

**`phase_residual_integrand` stays, bit for bit.**
- Move it to a module whose name says what it is now for, or keep `phase_residual.py` holding it alone; your choice,
  recorded.
- Its callers (`main.py:785-940`, `test_source_grid.py`) import it from there.
- Q6 compares both models' source grids in `float.hex`. **A change to what it computes is a stop.**

**The solver label.**
- One `IntegrationSolver` label names the exact phase, for both sectors, in place of `wkb-primitive-stepping4`.
- Its `stepping` field is an integer, and the adapter's settings are not one. Choose what the label and its stepping
  carry, and record why.
- `main.py` registers it; `TkWKBIntegration` and `GkWKBIntegration` record it.
- `test_main_plumbing`'s sites follow, and it passes.

**$T$ must not move,** but for that label. A shared helper changed for $G$ keeps $T$'s values bit for bit, and Q6
checks it.

### 2.7 The comments D8 requires

Design §5's rows for this prompt. Each is short, at the code it shapes, and names its issue by its full board slug.
Every figure traces to its source, and the log lists each figure with that source.

1. **`GkWKBIntegration`, the re-match.** The amplitude carries $\sqrt H$, so without a re-match it jumps by
   $\tfrac12\Delta H/H$ at a discontinuity. The re-match leaves the square root's second-order term: $T$'s comment
   says this with prompt 19's figure. Give $G$'s figure from Q3, beside prompt 19's for $G$.
   `[18-the-representations-amplitude-jumps-with-h-at-qcds-break-points]`.
2. **`GkSourcePolicyData`, the segmented splines in $z_s$:** split per piece, and why, from Q4's verdict.
   `[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`.
   - Also say here that $\varphi_G$ is formed from small terms
     (`[02-consumer-phi-below-the-storage-granularity]`).
   - If Q4 took **unsplit**, the comment says why no split is needed, with Q4's figures, in place of the above.
3. **`QuadSourceIntegral.build_partition`:** $G$'s declared points are edges too.
   `[19-levins-work-on-a-window-above-a-qcd-break-point-is-up-to-79-times-a-window-below]`.
4. **The logarithm's spline,** at `TkSourceFunctions`' $M$ spline and at `GkSourcePolicyData`'s amplitude spline (one
   may point to the other): the amplitude is near $e^{pu}$, so its own cubic spline is wrong by $h^4p^4/384$
   relative at mid-interval, and its logarithm's is not, with Q12's before and after figures.
   `[22-the-consumers-cubic-spline-of-m-is-wrong-by-h4-p4-over-384]`.

### 2.8 The records: reproduction, controls, nothing else moved, cost

Write `docs/handover/g-exact-phase/scripts/`. Build both backgrounds as `p2_backgrounds.model_bundle` builds them,
importing the harness's copies read-only. The harness changes only as §2.1 step 3 changes it.

**Provenance.** Each output names its script's SHA-256, the SHA-256 of each production file it exercises, and the
git SHA it ran at.
- An output that decided something (Q4's verdict, a stop) is kept as measured.
- **Every output the record quotes is re-run at the final tree,** so that what it names is what is committed. The
  "before" records run on a checkout of the dispatch SHA with this prompt's final scripts.

**The reproduction (Q1–Q3).**
- **(a) Seeded, all 50 $k$ of both models.**
  1. Take Part 3's source per $k$ and production's numerical $G$ at the "prod" level: its stop $z$, $G$ and $G'$
     there, as `p2_hybrid` computes them.
  2. Run production: `GkWKBIntegration.compute` through its plain function, then `.store` with the fake-Ray
     stand-in, seeded with those data. Use production's response samples for that $k$.
  3. Compare every stored sample, and each piece's $B_j$, $\delta_j$ and anchor, with `Rep` built from the same
     data.
- **(b) Pure-WKB, and the consumer, on Part 4's 12 $G$ cells.**
  1. At every band source (`src_e5_i`, plus Q4's end samples where the arrangement has them), run a pure-WKB
     `GkWKBIntegration` sampled at $z_R$.
  2. Compare it with `Rep(…, 0, 1, …).at(z_R)` (Q1).
  3. Assemble the values into a `GkSource` at $z_R$, and build `GkSourcePolicyData`'s WKB functions from it, through
     a store round trip on at least one cell per model.
  4. Compare the consumer with the changed `G_part`'s `consumer_d` at every off-node source, and each with the
     tight reference, as Part 4 scored it (Q2).
- **Q3:** at every declared point crossed, the two pieces' $G$ and $G'$ at $u$, and $B_j$ against the constant
  carried across without a re-match (`Rep`'s `B_equiv`).
- **The bars,** fixed in `rules.md` before the run: production against the harness, $10^{-9}$ of the envelope for
  $G$ and of ${\rm env}\,\omega$ for $G'$, in Q1 and Q2.
  - **Basis:** prompt 22's, unchanged. The consumer is linear in the phase and the amplitude, and prompt 21 held the
    adapter to $10^{-9}$ of the harness.
  - **A reading over its bar is a stop.** Do not loosen a bar after seeing the numbers.
  - $\varphi$'s exact formation makes differences far below the bar; report their size.
- **Report beside each worst value** Part 3's or Part 4's own number for the cell, and where in the band it falls,
  as `p5_readings_part4.txt` reports it.

**The constant-$w$ controls (Q5).** Repeat prompt 16's control fit for $G$ (EXACT-PHASE-PROTOTYPE §0) on
`ConstWModel` at $w = 1/3, 2/9, 1/5, 1/9$, as prompt 22's `q5_controls.py` did for $T$. Fit $c_2$ over $x = 10$–$1000$:
- of the stored exact $\omega$ at the samples;
- of the consumer's phase rate, `theta_deriv` less the leading term's derivative, against the exact rate from
  `analytic_Gk`.

The issue is gone if $\lvert c_2\rvert \le 5\times10^{-6}$, prompt 22's threshold and basis. State it in `rules.md`
before the run.

**Nothing outside $G$ moves, but $T$'s amplitude spline (Q6).**
- **$T$'s stored values:** on prompt 22's Q6 sample (QCD $k$ indices 22 and 47, LambdaCDM 47), store $T$ through
  `TkWKBIntegration` at the dispatch SHA (§2.1) and after.
  - Every value identical in `float.hex`.
  - The solver reference aside (§0.1 item 3); the log says so.
- **$T$'s consumer:** re-run prompt 22's Q2 reproduction (`q123_reproduction.py`'s consumer part, on all its
  cells) against the changed `te_common.T_part_d`. `TkSourceFunctions`' $T$ and $dT/dz$ within the $10^{-9}$ bar
  at every off-node point; a reading over it is a stop.
- **$T$'s readings move only through $M$:** at a stated list of points, `TkSourceFunctions`' $T$ before and after
  differ by the amplitude alone. The phase and $d\ln M/dz$ readings are identical in `float.hex`.
- **The source grid:** both models, as `main.py` builds it, identical in `float.hex`.
- **The background:** its tables identical in `float.hex`.

**The cost (Q10).** On at least ten $k$ per model, spread over $k$, with several sources each, seeded and pure-WKB.
Run in one process each, best of three, on the same machine under the same load, one arm straight after the other:
- **today's:** a $G$ object (compute and store), at the dispatch SHA;
- **the new:**
  - the same object, with the adapter's cache cleared before the first object of each $k$;
  - the first object of a $k$ (which pays the solve) reported apart from the rest;
- a `GkSourcePolicyData` build at one $z_R$ per $k$, today's and the new.

**The amplitude's spline (Q12),** for each sector, before (§2.1 step 2) and after:
- the error of production's amplitude spline at the stored samples' log-midpoints, on Q2's cells and on
  `ConstWModel` at the four $w$, beside $h^4p^4/384$, as prompt 22's `m_spline_error.py` measured it for $M$;
- the consumer's worst error against the tight reference: $T$ and $dT/dz$ on prompt 22's Q2 cells, $G$ on Part 4's
  12 cells, each over the band and in its end intervals;
- **whether $M$'s spline set LambdaCDM's $T$ figure** ($1.169\times10^{-7}$; the issue says "not established cell by
  cell"): the cell and interval of the worst before and after, and what sets the worst after.

The switch was decided, not conditional on Q12 (§0.1 item 6). If the logarithm's spline is worse anywhere, report
where and by how much; that is a stop only if it breaks a bar.

**If a run is expected to take more than an hour, stop and ask.** It would then need the run registry. Shard as
prompt 19 did if that helps.

### 2.9 Tests

No Ray, no store beyond `StoreFixtures/`. The new and rewritten tests together run in under 90 s on the laptop.

**The stand-ins:**
- `ConstWModel`, at $w = 1/3$ and $w \ne 1/3$, with its exact $G$ (`analytic_Gk`);
- prompt 22's `JumpModel`. Its reference for $G$ is a tight numerical solve of $G$'s equation, split at the point
  with $G$ and $G'$ continuous (each piece at `rtol` $10^{-13}$ or tighter). State it in its docstring;
- `NullPointCosmology`, for a point where nothing jumps.

**The tests:**
- **Radiation, against zero:** at $w = 1/3$, the stored $G$, seeded and pure-WKB, against the exact $G$, below and
  above the junction.
- **Constant $w \ne 1/3$:** against the exact $G$, and the consumer's phase rate against the exact rate, with no
  $c_2/x^2$ term (Q5, in miniature).
- **The re-match.**
  - On the jump stand-in: $G$ and $G'$ continuous at the point, $G$ on each side against the reference, and the
    consumer across the point against the reference.
  - On the null stand-in: $B$ and $\delta$ unchanged to the rounding.
- **$\varphi$ is exact:** on a stand-in with a point, $\Theta$ rebuilt from the stored $\varphi$ in exact arithmetic,
  within a stated number of ulps.
- **The consumer's pieces in $z_s$**, as Q4 decided, against the reference across a point.
- **The logarithm's spline:** on `ConstWModel` at $w \ne 1/3$, where each amplitude is a power of $1+z$, $T$'s $M$
  and $G$'s amplitude from their consumers against the exact amplitude at the samples' log-midpoints, with a
  threshold that the amplitude's own spline fails. If an amplitude can be negative, a stand-in with a negative piece
  reads with the right sign.
- **The partition (Q7):**
  - on a stand-in with a point inside $G$'s oscillatory range in $z_s$, the point is an edge and no phase group
    spans it;
  - a point outside it is not added;
  - $T$'s edges are unchanged.
- **The refusal (Q8):** for each of `MAX_DEPTH`, `STRICT_TEST`, `STEP_CAP` and `RADAU_FAILED`, through the $G$ task,
  seeded and pure-WKB. The exception is raised, its note names the store id, $k$ and sector, and no object is
  stored.
- **The store (Q9):**
  - a round trip of `GkWKBIntegration`, pieces included, then of a `GkSource` assembled from it, builds identical
    functions in `float.hex`;
  - a lookup with different adapter settings misses;
  - the golden fingerprint test passes at format 8.
- **The break points come from the declaration:** a cosmology that declares nothing gives one piece; changing the
  declaration changes the pieces.
- **$\rho$ is gone (Q11):** an `ast` test that no module outside `docs/` and `prompts/` imports the retired names.
  The solver label both sectors record is the exact phase's.
- **The source grid's integrand:** `test_source_grid` passes, importing it from its new home.

**The tests built on $\rho$** (§0.1 item 8): rewrite each on the exact phase if what it guards still exists; remove
it if its subject is gone. The log has one line per test: kept, rewritten, or removed, and why. Nothing is removed
without that line.

**Each new test is seen to fail** on a mutation of what it guards, in a scratch copy, and the log records the
mutation. At least:
- the re-match removed;
- one of $G$'s declared points dropped from the partition's edges;
- the adapter's settings dropped from $G$'s key;
- $\varphi$ formed as a float difference;
- a failed solve's object stored;
- the consumer's split removed, if Q4 kept one;
- each sector's amplitude splined itself in place of its logarithm.

**Thresholds:** the measured worst with a stated margin, at least ten times the reference's own error, each with its
basis in a comment.

### 2.10 The suites

All eight roots, run before and after. Every count change is explained in the log, test by test: added, rewritten,
removed. `black --check` is clean on every new and changed file.

---

## 3. What to report

**`docs/handover/G-ON-THE-EXACT-PHASE.md`:**
- **§1, the answers:** Q1–Q12 in order, each opening with a direct answer and its number, traced to an output.
- **§2, what production now does:** the task, the representation, the pieces, the columns and key, the consumer, the
  partition, the solver label, and what of $\rho$ is gone.
- **§3, Q4:** the end arrangement and the rule's verdict.
- **§4, the reproduction:** the worst values per model and kind against the bars, with prompt 19's beside them, by
  location.
- **§5, the controls, and nothing else moved.**
- **§6, the cost, and the amplitude's spline.**
- **§7:** what prompt 24's rehearsal pair inherits (the classes that move, the label, the fingerprint), and anything
  found and not acted on.

**The records:**
- `docs/handover/g-exact-phase/scripts/` and `state/rules.md`;
- `docs/handover/g-exact-phase/out/`, each output naming its provenance (§2.8);
- `docs/handover/g-exact-phase/issues.md`, holding anything found and not acted on. The orchestrator opens issues on
  the board.

---

## 4. Acceptance

1. The Gate holds, and `state/rules.md` predates every output that reads prompt 19's numbers (mtime and SHA-256 in
   the log).
2. **Q4** was measured before any production change, and the consumer follows its verdict.
3. **The reproduction:** every cell of Q1 (a) and (b); every reading of Q1 and Q2 within its bar; Q3 reported at
   every point.
4. **Q5:** $\lvert c_2\rvert$ under its threshold at every $w$, so `[16-the-gk-lg-frequency-…]` closes.
5. **Q6:** $T$'s stored values, the source grids and the background identical in `float.hex`; `TkSourceFunctions`
   within its bar of the changed `T_part_d`, and moved only through $M$.
6. **Q11:** $\rho$ is gone, and its test passes.
7. **$\varphi$** is formed from small terms, and the test of it passes.
8. **No break point, standoff or adapter setting is a literal** in the changed production code.
9. **The four comments of §2.7 are present,** each naming its issue, and every figure in them traces to its source.
10. **The tests:** every new test seen to fail on its mutation; every test of §0.1 item 8 accounted for in the log.
11. **The suites:** every test passing, every count change explained. `black --check` is clean.
12. **Nothing outside scope changed.**
    - `git diff --stat <dispatch SHA>` lists only the files §2 names, their tests, `docs/handover/g-exact-phase/`,
      `docs/handover/G-ON-THE-EXACT-PHASE.md` and the log, and the two harness files §2.1 step 3 changes
      (`p4_consumers.py`, `te_common.py`).
    - `Collocation/` is unchanged.
    - `ComputeTargets/exact_phase.py` changes in comments only (§1 item 4).
13. **Both amplitudes are splined as their logarithms,** with the sign carried as the log records, and Q12 reports
    each sector before and after.

---

## 5. Stop conditions, the log, the commit

**Stop and ask if:**
- the Gate fails, or a live control does not reproduce its shard;
- **Q4's verdict is side** (§2.1);
- a reading of Q1 or Q2 exceeds its bar, or Q5's threshold is not met;
- any stored $T$ value, the source grid or the background moves, or `TkSourceFunctions` exceeds its bar against the
  changed `T_part_d` (Q6);
- an amplitude changes sign or reaches zero within a piece (§0.1 item 6);
- the adapter or `Collocation` needs a change that is not a shown defect;
- a table cannot be written without a change to `datastorekit`;
- anything needs Ray, a store outside `StoreFixtures/` or the lock, or a run is expected to take more than an hour;
- a test threshold cannot be set with the reference's own error ten times below it;
- `phase_residual_integrand` would have to change in what it computes.

**The log:** `prompts/handover/logs/23-the-greens-function-on-the-exact-phase.md`, in the form of prompt 22's.
- Every deviation is classified `STRUCTURALLY REQUIRED`, `IMPLEMENTATION CHOICE` or `UNINTENDED DRIFT`, including the
  deferred rehearsal pair (§0).
- It records:
  - the suite counts before and after, and every count change, test by test;
  - `rules.md`'s mtime and SHA-256;
  - each test's mutation and its failure;
  - every figure in the four comments, with its source;
  - the harness change of §2.1 step 3, as a deviation, with how far each re-run cell moved;
  - whether each sector's amplitude can be negative, and how the sign is carried;
  - the worst values of Q1–Q3, Q10 and Q12, and Q4's verdict;
  - which file versions each output names.

**The commit** is the orchestrator's, after review. It holds:
- the code, the tests, the records and the log;
- the board's row and item for 23;
- the closings of §0's header and the moves design §6 makes;
- anything `issues.md` opens, and `docs/OPEN_ISSUES.md` to match.
