# Log 23 — The Green's function on the exact phase

**Prompt:** prompts/handover/23-the-greens-function-on-the-exact-phase.md, read at the dispatch SHA `8492f61b0`.
**Commit:** none (dispatch rule). The orchestrator commits after review.
**Model:** Claude Opus 5.5, in a Claude Code session on the laptop, as a dispatched sub-agent, with sub-agents of its
own for the storage layer, the test rewrites, and three record scripts (Q5/Q12 on constant $w$, Q6, Q10).
- **The worktree.** `../SecondaryGWKit-handover-23`, on `handover-23-g` at `8492f61b0`. `HEAD` was the same at the
  start and at the end.
- **The dispatch checkout** for the "before" records: `var/handover-23-scratch/p23/dispatch`, a `git worktree` at
  `8492f61b0` (detached), removed at the end.
- **Context** was compacted once. The scratch the records rely on is the main checkout's
  `var/handover-23-scratch/p23/`.

**Date:** 2026-12-16, about 08:12–11:10 UTC.
**Result:** COMPLETE WITH DEVIATIONS, no stop.
- **The record.** [`docs/handover/G-ON-THE-EXACT-PHASE.md`](../../../docs/handover/G-ON-THE-EXACT-PHASE.md) answers
  Q1–Q12 in its §1.
- **What was not acted on** is in
  [`docs/handover/g-exact-phase/issues.md`](../../../docs/handover/g-exact-phase/issues.md) (nine items).
- **Not touched:** `IMPLEMENTATION_STATE.md`, `docs/OPEN_ISSUES.md`, the orchestrator README; `Collocation/`;
  `phase_residual_integrand` (moved byte for byte); the main checkout's tracked files; `../SecondaryGWKit-handover-14`;
  `var/handover-23-scratch/review/`.
- **`ComputeTargets/exact_phase.py`** changed in docstrings and comments only (the retired module's name).
- **The two harness files** changed as §2.1 step 3 asks (deviation 1).

## Recorded before any script read prompt 19's numbers

**`docs/handover/g-exact-phase/state/rules.md`**:
- **written:** 2026-12-16 08:22:23 UTC (mtime and birth the same);
- **SHA-256:** `baf714c8b8eab66afa8664d4929bca2c80e3c73c1825f3bb0e8cf65e74e5aed6`, the same at the end. It was not
  edited.

**Before it:** the orchestrator's set-up (scope marker `var/handover-23-scratch/marker-23` at 08:12:49, the eight
roots, `runregistrykit list`: nothing running or stale, 131 runs, 129 finished and 2 unknown; the live controls
identical to the shards).

**After it:** every script and output under `docs/handover/g-exact-phase/`. The first output to read the shards is
`out/gate.txt`, 08:28:56.

## Timeline (UTC)

| time | event |
|---|---|
| 08:12 | The orchestrator's set-up (above). |
| 08:22 | `rules.md` written. |
| 08:29 | The Gate (`out/gate.txt`): domain 100 of 100, grids true. |
| 08:29–08:34 | "Before" of the amplitude splines: `q12_g_part --label before` (12 of 12 cells reproduce Part 4), `q6_t_consumer --label before`. The harness change (rules §0); one $G$ and one $T$ cell re-run after it (`out/logs/harness_rerun_{G,T}.txt`). |
| 08:35–08:41 | Q4 on all 100 cells; `q4_summary`: **unsplit**. |
| 08:43–09:35 | The production change: the producer, the consumer, the partition, the retirement, $T$'s $\ln M$; the storage layer (sub-agent); the test rewrites (sub-agent). |
| 09:35–10:10 | `test_gk_wkb_phase` rewritten and measured; the six mutations of the producer and consumer tests. |
| 09:40–10:05 | Sub-agents: the Q9 functions round trip (three mutations); the Q5/Q12 constant-$w$, Q6 and Q10 scripts. |
| 10:05–10:14 | `q123_reproduction` written; a trial run, the five shards and the summary: every reading within its bar. The four comments' figures filled in. |
| 10:16–10:28 | The seven quick roots (all OK). |
| 10:21–10:37 | Every quoted record re-run at the final tree, and every "before" at the dispatch checkout with the final scripts. |
| 10:38–10:48 | Q10, the two arms back to back, nothing else of this prompt running. |
| 10:41–11:08 | The `ComputeTargets` root, after two carried-over hygiene tests were added: 833 OK. The dispatch checkout removed (`git worktree remove`). |

## What shipped

**Production code** (SHA-256 at the end, first 16 hex digits; every output under `out/` names the full values, and
those of the re-run outputs are these):

| file | change | SHA-256 |
|---|---|---|
| `ComputeTargets/GkWKBIntegration.py` | rewritten: `Gk_WKB_payload` on the exact phase, the re-match, `_GkPieceBuilder`, `GkWKBPiece`, the value columns | `cdc331e302fd6991` |
| `ComputeTargets/GkSource.py` | carries `amplitude`, `omega`, `piece_index`; refuses a non-positive amplitude or $\omega$ | `4c3f9d38de09f14c` |
| `ComputeTargets/GkSourcePolicyData.py` | one $\ln A$ spline and one phase in $z_s$; `break_points`; the unwrap check per piece 0 | `f6b635b66bd12554` |
| `ComputeTargets/TkSourceFunctions.py` | $\ln M$ spline per piece | `3c173aca44aa2848` |
| `ComputeTargets/QuadSourceIntegral.py` | $G$'s points are edges; `declared_points` | `148b876b6aa9f62e` |
| `ComputeTargets/TkWKBIntegration.py` | the shared label; the retired import gone | `37cb85fed86972bc` |
| `ComputeTargets/exact_phase_solver.py` | new: the one solver label | `ec41d3dc80a00a59` |
| `ComputeTargets/source_grid_density.py` | new: the integrand and the node range, moved byte for byte | `082e7000c13ed06a` |
| `ComputeTargets/exact_phase.py` | docstrings and comments only | `ad4410045f87c744` |
| `ComputeTargets/primitive_phase.py`, `GkNumericIntegration.py`, `TkNumericIntegration.py`, `LiouvilleGreen/WKBtools.py` | comments | — |
| `ObjectFactories/GkWKBIntegration.py`, `ObjectFactories/GkSource.py` | the piece table, the columns, the settings key | `d55da3c9e8ef3ee7`, `30ceda16d57159cf` |
| `config/datastore.py`, `config/sharding.py`, `config/fingerprint.py` | the table registered and sharded; `FINGERPRINT_FORMAT` 7 → 8 | `4ac7c05e22a1e2a4`, `c9d0e8524b589a3b`, `510606dfec80afe9` |
| `main.py` | the label, the integrand's import | `bd8960b2dd0a86aa` |
| `StoreFixtures/real_store_fixtures.py`, `tools/store_value_diff.py`, `extract_GkWKB_data.py`, `extract_GkSource_data.py` | the new columns and table | — |
| `ComputeTargets/phase_residual.py`, `Quadrature/integrators/WKB_phase_function.py` | deleted | — |

`inspect.getsource` of `phase_residual_integrand`, `residual_node_range` and `_check_sector` is identical before and
after the move, and the constants are equal; one comment line outside the functions names the retired module.

**Tests.** New: `ComputeTargets/tests/gk_exact_phase_standin.py`, `test_source_grid_density.py` (9),
`ObjectFactories/tests/test_gk_wkb_exact_phase_store.py` (8) and the golden
`ObjectFactories/tests/data/full_store_fingerprint_handover-23.json`. Rewritten: `test_gk_wkb_phase.py` (21 → 32).
Removed: `test_phase_residual.py` (10), `test_residual_table_reuse.py` (9). Changed: §7 below.

**Records:** `docs/handover/g-exact-phase/` (`state/rules.md`, `scripts/`, `out/`, `issues.md`) and
`docs/handover/G-ON-THE-EXACT-PHASE.md`.

## The Gate

`out/gate.txt` (re-run at the final tree): every anchor of the production objects of Q1 (a), Q1 (b) and Q10, and
every band source of Q4's 100 cells, lies below $z_{e2}$ and inside the adapter's domain; every $z_R$ and response
sample at or above its lower end: **true in 100 of 100 cells**. Every $z_R$ and response sample is a source-grid
node, so a stop of the fixed set above $t_j$ or a read of $K_c$ below it. The 100 seeded anchors (the numerical stop
is not a node) are read by a short integration; no pure-WKB anchor is.

## Deviations from the prompt

1. **The harness change (rules §0, prompt §2.1 step 3).** `STRUCTURALLY REQUIRED` (the prompt makes it). In
   `p4_consumers.py`, `G_part`'s and `T_part`'s amplitude columns hold $\ln A$ and each `consumer_d` exponentiates; the
   same in `te_common.T_part_d`. The re-run cells moved:
   - **$G$, QCD $k = 1.3454\times10^7$** (index 30): worst (d) against the tight reference $1.760\times10^{-8} \to
     8.50\times10^{-10}$, which is that cell's `d_exact`;
   - **$T$, QCD $k = 2.1637\times10^8$** (index 47): $T$ $2.850\times10^{-5} \to 2.84\times10^{-5}$, $dT/dz$
     $6.604\times10^{-5} \to 6.49\times10^{-5}$ (the ripple, not the spline, sets this cell).
2. **The rehearsal pair is deferred to prompt 24.** `STRUCTURALLY REQUIRED` (design §4). CLAUDE.md rule 7 asks a
   prompt that changes how values are computed to certify them with a before/after pair; the design gives the pair
   to prompt 24, which inherits the classes, the label and the fingerprint (record §7).
3. **Q5 and Q12's constant-$w$ sources start at $\max(8, x(z_{e2}))$, not $x = 8$.** `STRUCTURALLY REQUIRED`: the
   adapter's domain ends at $z_{e2}$ ($x = 8.87, 9.24, 11.08$ at $w = 2/9, 1/5, 1/9$). At $w = 1/9$ the consumer's fit
   reads 39 of prompt 16's 41 points.
4. **Q5's stored samples stop at $\min(z_s, z_{e3})$.** `STRUCTURALLY REQUIRED`: `GkWKBIntegration.__init__` refuses
   samples within three e-folds of re-entry, as in production; the stored-$\omega$ fit starts at $x(z_{e3}) = 20$–30.
5. **Q1 (b)'s samples are the nodes strictly below $z_s$** (rules §3 (b)), where `main.py` truncates the response
   sample with `keep="lower"`, which keeps $z_s$ itself if it is a response node. `IMPLEMENTATION CHOICE`: the rule
   was fixed before the run; the sample at $z_s$ would read $G = 0$.
6. **Q12 (a) for $G$ is read at the middle off-node source of every band interval,** not at the log-midpoints of
   consecutive samples of each piece. `IMPLEMENTATION CHOICE`: they are the only log-midpoints at which Part 4's $K$
   was stopped, and the same in the "before" arm (`q12_g_part.py`'s docstring).
7. **Q6 (c)'s exactness check reads false in both trees.** `STRUCTURALLY REQUIRED`. rules §5 (c) asks that in each
   tree `T_WKB` $= M\sin\Theta$ and `dT_WKB_dz` $= M(d\ln M/dz\,\sin\Theta + \omega\cos\Theta)$ exactly, formed from the
   public readings. `dT_WKB_dz` reads $\omega$ and $d\ln M/dz$ at $u = \log(1+z)$, recovering $1+z$ from $u$, so it
   differs from the formula on the public readings by an ulp at some points (one point in 228 in the cell probed), in
   the dispatch tree as in the final one. What the check was for holds: the phase, $d\ln M/dz$ and $\omega$ are
   identical in `float.hex` at 31,560 of 31,560 points, so $M$ is the only reading that moved.
8. **Four background helpers of the old `test_gk_wkb_phase.py` were kept verbatim.** `STRUCTURALLY REQUIRED`: the
   harness copies import `_attach_tables_from_integrands` (`docs/handover/*/ep_common.py`), and the harness may not be
   edited; without it no record script could import. `radiation_`, `lambdacdm_` and `qcd_model_with_tables` were kept
   with it for `docs/qcd-background-audit` (issues item 7).
9. **The unwrap's agreement check in `GkSourcePolicyData._phi_samples` compares neighbouring values only where both
   lie on piece 0.** `STRUCTURALLY REQUIRED`: on later pieces $\Theta$ is anchored at $z(u)$ and $c_j$ is reduced
   modulo $2\pi$, so $\varphi$ jumps by whole cycles between sources while the old check compared cycle counts.
   The rectifier is kept.
10. **`QuadSourceIntegral`'s metadata key `T_points` is now `declared_points`.** `IMPLEMENTATION CHOICE`: it now holds
    $G$'s points too; `test_quadsource_integral` (two assertions) follows.
11. **`test_phase_groups.test_the_derivative_pieces_are_no_longer_the_floor`: bar `before/2` → `before/10`.**
    `STRUCTURALLY REQUIRED`: the $\ln M$ spline lowered the floor about a hundredfold, so the old relation
    (after > before/2) failed. New measurements in its docstring: $4.261\times10^{-10} \to 2.866\times10^{-10}$ at
    $w = 1/3$, $5.734\times10^{-11} \to 1.985\times10^{-11}$ at $w = 0.2$.
12. **`TestTheConsumerInZSource` scores two classes on the jump stand-in.** `IMPLEMENTATION CHOICE`, with its basis in
    the test: one-piece sources at least 15 intervals from a point (measured $1.95\times10^{-11}$, bar $2\times10^{-10}$)
    and the rest ($1.81\times10^{-2}$, bar $5\times10^{-2}$). The first version scored every one-piece source as
    smooth and read $1.0\times10^{-2}$ beside the point: the unsplit splines carry the ripple of the re-matched
    sources a few intervals on, decaying by $2-\sqrt3$ per interval ($7.9\times10^{-13}$ at $x = 440$ rising to
    $1.0\times10^{-2}$ at $x = 281$, next to the point at 280).
13. **`q6_t_consumer.py`'s first "before" run labelled LambdaCDM's intervals with QCD's discontinuities.**
    `UNINTENDED DRIFT`, fixed before the final runs (labels only; no figure moved).
14. **`q4_summary.py` was formatted by black after its run, and re-run at the final tree.** `IMPLEMENTATION CHOICE`: it
    reads only Q4's shards, which are kept as measured; the verdict and every figure are unchanged.
15. **Q10's choices** (the Q10 sub-agent's): the pure-WKB `z_sample` keeps the source node (`main.py`'s truncation);
    the first object of a $k$ is the seeded one; construction is outside the timing, as prompt 22's; the build's
    objects are made untimed. `IMPLEMENTATION CHOICE`.
16. **Q6 (d) records the grid `source_grid(SOURCE_GRID_V2, …)` builds and `model_bundle`'s nodes beside it; the stage
    records are compared by field name without wall times.** `IMPLEMENTATION CHOICE`.
17. **Q12 for $T$ on constant $w$ reports $M$'s own spline in both arms.** `IMPLEMENTATION CHOICE`, so the "after" arm
    shows the spline production used before.
18. **The suites.** The seven quick roots ran at the final production code; a first `ComputeTargets` run was stopped
    to keep Q10's arms alone on the machine, and to take two carried-over hygiene tests (deviation 19); the root was
    then run whole. `IMPLEMENTATION CHOICE`.
19. **Two tests of the old `TestSourceHygiene` carried over into `TestRhoIsGone`** (`main.py` registers the label;
    $T$'s task reads the exact phase). `IMPLEMENTATION CHOICE`: they guard what the old ones guarded.

## The D8 comments: every figure against its source

| comment | figure | source |
|---|---|---|
| 1. `GkWKBIntegration`, the re-match | $B_j/B_{\rm equiv}-1-\tfrac12\Delta H/H = -2.370\times10^{-9}$, 225 objects | `out/q123_summary.txt`, Q3, $z = 8.644781\times10^{11}$ (K) |
| | prompt 19's $-2.37\times10^{-9}$ | HYBRID-BREAKPOINTS §5.2, R1 |
| | $G$, $G'$ continuous to $4.7\times10^{-16}$, $3.1\times10^{-14}$ | `out/q123_summary.txt`, Q3 (QCD) |
| 2. `GkSourcePolicyData`, one spline across the points | $1.42\times10^{-4}$ unsplit and side, $2.70\times10^{-4}$ pair, over QCD's band | `out/q4_summary.txt` |
| | $6.17\times10^{-6}$ unsplit against $1.54\times10^{-5}$ side, near a point | `out/q4_summary.txt` |
| | the band's worst at $k = 3\times10^8$, above the discontinuity | `out/q4_summary.txt` (Part 4 cell 49), `out/q123_summary.txt` |
| | $\varphi_G$ from small terms | `test_gk_wkb_phase.TestPhiIsExact` (1.00 ulp) |
| 3. `QuadSourceIntegral`, $G$'s points are edges | — (no figure) | `TestGreensFunctionPointsAreEdges` |
| 4a. `GkSourcePolicyData`, the logarithm | LambdaCDM $1.12\times10^{-7} \to 7.19\times10^{-10}$ | `out/q12_g_part_before.txt`, `out/q123_summary.txt` (Q2 tight) |
| 4b. `TkSourceFunctions`, the logarithm | $M$'s spline $1.18\times10^{-7} \to 2.23\times10^{-10}$; $T$ $1.169\times10^{-7} \to 1.45\times10^{-9}$ (LambdaCDM) | `out/q6_compare.txt`, Q12 (a), (b) |

`TkSourceFunctions`' module docstring carries the $h^4p^4/384$ statement with the issue's slug.

## Verification performed

### Answers, worst values and verdict

- **Q1** ($10^{-9}$ bars): seeded LambdaCDM $4.06\times10^{-15}$ / $3.85\times10^{-15}$, QCD $8.09\times10^{-15}$ /
  $8.98\times10^{-15}$; pure WKB LambdaCDM $2.86\times10^{-14}$ / $3.00\times10^{-14}$, QCD $3.11\times10^{-13}$ /
  $3.10\times10^{-13}$ ($G$ / $G'$); $B$ within $3.0\times10^{-13}$, $\delta$ within $2.0\times10^{-13}$ rad; anchors
  identical, piece counts equal.
- **Q2:** $3.37\times10^{-14}$ (LambdaCDM), $3.26\times10^{-13}$ (QCD), bar $10^{-9}$. Against the tight reference
  $7.19\times10^{-10}$ and $1.4226\times10^{-4}$.
- **Q3:** 479 re-matches; $4.7\times10^{-16}$, $3.1\times10^{-14}$; $-2.370\times10^{-9}$ in $K$'s band.
- **Q4:** unsplit.
- **Q12:** record §6.2.
- **Q10:** below; about 1.3–1.5 times today's per cached object.

### Q10, the cost

`out/q10_summary.txt`, the arms at 10:38:18 (today, at the dispatch checkout, 52.6 s) and 10:39:14 (new, 85.0 s),
load average 14 falling to 8 (other work on the machine). Medians per object, today → new: LambdaCDM first of a $k$
0.094 → 0.097 s, the rest 0.045 → 0.067 s; QCD 0.335 → 0.418 s and 0.154 → 0.194 s. The QCD solve rises with $k$ to
3.62 s at index 49 (today 0.38 s). A `GkSourcePolicyData` build is 0.3 ms in both.

### The tests and their mutations

Every new test was seen to fail on its mutation (`var/handover-23-scratch/p23/mutations/` and
`p23/storage/mutations/`):

| mutation | test | failure |
|---|---|---|
| the re-match removed (`below = []`) | `TestReMatchOnTheJumpModel` | `1 != 3` pieces; stored $G$ against the reference $1.53\times10^{-2}$ (bar $3\times10^{-11}$) |
| $G$'s declared point dropped from the partition | `TestGreensFunctionPointsAreEdges` | the edge list empty |
| $\varphi$ formed as a float difference | `TestPhiIsExact` | 217 ulp(2π) on one piece, 86.5 on three (bar 4) |
| a failed solve's object stored (`store()` swallows) | `TestRefusals` | "KummerSolveError not raised", 8 of 8 subtests |
| $G$'s amplitude splined itself | `TestTheLogarithmsSpline.test_G_amplitude` | $1.02\times10^{-8}$ (bar $10^{-9}$) |
| $T$'s $M$ splined itself | `TestTheLogarithmsSpline.test_T_amplitude` | $1.05\times10^{-8}$ (bar $10^{-9}$) |
| M1: the settings dropped from $G$'s `build()` key | `TestOtherSettingsMiss` | two misses found |
| M2: the settings dropped from the value reads | `TestOtherSettingsMiss` | two misses found |
| M3: a piece's $\delta$ written as $c$; M3b: not written | `TestTheGkWKBRoundTrip` | the column round trip; 7 errors |
| M4: `amplitude` written as `omega` | `TestTheGkWKBRoundTrip` | 2 failures |
| M5, M6: `GkSource` drops `piece_index`, does not read `omega` | `TestTheGkSourceRoundTrip` | 1 error, 1 failure |
| M7: `read_batch` drops `piece_index` | `test_the_value_reads_hand_back_the_new_columns` | 1 failure |
| M8: the piece ordinal undeclared | `tools.tests.test_store_value_diff.TestPieceOrdinal` | 2 failures |
| M9: the piece table not sharded | `test_fingerprint_format_guard` | 4 failures |
| F1, F2: a value column written wrongly (two ways) | `TestTheConsumerFunctionsRoundTrip` | `WKB_Gk` differs after `build()` |
| F3: `GkSource` reads `theta_residual` from `theta_mod_2pi` | `TestTheConsumerFunctionsRoundTrip` | `WKB_Gk` differs on the `GkSource` path only |

`TestRhoIsGone`'s scan has its own positive control (`test_the_scan_sees_a_use`, four uses found in a probe), and in
its first run it flagged this module's own `importlib` string literal, which is why it now matches only a call to
`import_module`.

**Thresholds and their bases** (each at least ten times the reference's own error; in comments at the constants):
radiation and constant $w$ $10^{-12}$ (measured $3.2\times10^{-13}$; scipy's Bessel products ~$10^{-13}$); the phase
rate in $z_s$ $3\times10^{-8}$ (measured $2.9\times10^{-9}$; mpmath at 40 digits); the jump model $3\times10^{-11}$
(measured $4.3\times10^{-12}$; the reference $1.5\times10^{-12}$); continuity $10^{-13}$ (measured
$2.3\times10^{-16}$, $1.9\times10^{-14}$); null points $10^{-11}$ / $3\times10^{-11}$ (measured $9.6\times10^{-13}$,
$8.3\times10^{-13}$, $3.2\times10^{-12}$); $\varphi$ 4 ulp (measured 1.00); the consumer $2\times10^{-10}$ (measured
$1.95\times10^{-11}$) and $5\times10^{-2}$ (measured $1.81\times10^{-2}$, the ripple of a jump ten times QCD's, which
the design accepts); the logarithm's spline $10^{-9}$ (measured $5.8\times10^{-13}$ for $G$, $1.7\times10^{-11}$ for
$T$; each amplitude's own spline $1.0\times10^{-8}$, which must exceed it).

`test_gk_wkb_phase` runs in 52 s (32 tests).

### What each old test became (§0.1 item 8)

- **`test_gk_wkb_phase.py`** (21 → 32): the module docstring accounts for each old class. `TestRadiationControl` →
  `TestRadiationAgainstZero`; `TestRealBackground` → the reproduction (a record); `TestOffGridAnchor` → every seeded
  case here, and its node-range half → `test_source_grid_density.TestNodeRange`; `TestStoreAlgebra` rewritten on
  `_match`; `TestCrossObjectConsistency` → `TestTheConsumerInZSource`; `TestPayloadContract` →
  `TestPayloadAndAttributeContract` (the `Tk` refusal and `initial_data_only` belonged to `WKB_phase_function`);
  `TestCost` removed (a wall-clock assertion with a margin near one; Q10 records the cost); `TestApplyPhaseOffset`
  removed here (`test_gk_source_primitive_phase` still exercises `apply_phase_offset`); `TestSourceHygiene` →
  `TestRhoIsGone`. New: `TestConstantW`, `TestReMatchOnTheJumpModel`, `TestNullPoints`, `TestPhiIsExact`,
  `TestTheLogarithmsSpline`, `TestRefusals`, `TestDeclarationDriven`.
- **`test_phase_residual.py`** (10) removed: the table, its evaluation count, its adaptive fallback and its cache went
  with it; the integrand's 8 value tests moved to `test_source_grid_density.py`.
- **`test_residual_table_reuse.py`** (9) removed: the table's sharing and cache are gone.
- **`test_gauss_order_key.py`** (24 → 18): six removed (the $\rho$ entry points, the no-override check, the phase
  integrator's order, the rehydrated WKB order, the payload's and the store's order); `test_an_object_with_no_order…`
  rewritten on `BackgroundModel`; `test_all_four_orders_are_four` → `test_all_three_orders_are_four`.
- **`test_stored_phase_residual.py`** (13 → 13): rewritten on `_GkPieceBuilder` with a stand-in $R$; 6 (b) renamed
  `test_the_background_table`.
- **`test_gk_source_primitive_phase.py`** (6 → 6): a local `store_algebra` calls `GK._match`.
- **`test_quadsource_integral.py`** (42 → 43): `TestGreensFunctionPointsAreEdges`; two assertions follow the key's
  new name.
- **Fakes given `piece_index = 0`:** `test_phase_groups._StoredGkValue`, `test_gk_source_policy`'s fake;
  `FakeGkPolicy` given `break_points=()`.
- **Imports moved to `source_grid_density`:** `test_source_grid.py`, `wkb_reference.py`; docstrings in
  `convergence_reference.py`.
- **`tk_exact_phase_standin.JumpModel`** takes a `sector`.
- **Storage** (sub-agent): `test_store_fingerprint_golden` (7 → 8), `tools/tests/test_store_value_diff` (6 → 7), and
  `test_database_errors_reach_the_caller`, `test_factory_select_columns`, `test_gksource_parent_set`,
  `test_read_path_mechanics`, `test_value_reads_parent_key`, `test_wkb_numeric_parent_key`,
  `test_wkb_parent_foreign_key`, `test_inventory_report_labels` changed in place for the new columns, key and table.

### The suites

| root | before | after | change |
|---|---|---|---|
| AdaptiveLevin | 171 OK | 171 OK | — |
| Collocation | 26 OK | 26 OK | — |
| CosmologyModels | 39 OK | 39 OK | — |
| LiouvilleGreen | 156 OK (1 skipped) | 156 OK (1 skipped) | — |
| ObjectFactories | 286 OK | 295 OK | +8 `test_gk_wkb_exact_phase_store`, +1 `test_store_fingerprint_golden` |
| RunDrivers | 127 OK (1 skipped) | 127 OK (1 skipped) | — |
| tools | 64 OK | 65 OK | +1 `test_store_value_diff` |
| ComputeTargets | 837 OK (1353.8 s) | 833 OK (1543.3 s) | +11 `test_gk_wkb_phase`, +9 `test_source_grid_density`, +1 `test_quadsource_integral`, −6 `test_gauss_order_key`, −10 `test_phase_residual`, −9 `test_residual_table_reuse`: 833 |

`black --check` is clean on every new or changed `.py` outside `prompts/` (63 files).

### `git diff --stat 8492f61b0`

Only the files §2 names, their tests, `docs/handover/g-exact-phase/`, `docs/handover/G-ON-THE-EXACT-PHASE.md`, this log,
and the two harness files. `Collocation/` is unchanged; `ComputeTargets/exact_phase.py` changed in docstrings and
comments only.

### The amplitudes' signs

Both amplitudes are positive by construction ($B_j$ is a square root; $\sqrt{H_a/H}$ and $\omega^{-1/2}$ positive, and
$e^F$ for $T$), so the logarithm carries no sign. Each consumer refuses one that is not positive, loudly
(`TkSourceFunctions._log_amplitude`, `GkSource.assemble_GkSource_values`), and no record met one: rules §0's check
held at every sample read.

## The review: commands to re-run

```bash
# Q1-Q3, one cell with its round trip (printed, not written; about 30 s)
PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q123_reproduction.py --model QCD --k-index 22
# Q1-Q3, all five shards in parallel (about 6 min), then the summary
PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q123_reproduction.py --shard 0 --nshards 5
PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q123_summary.py
# Q5 (about 40 s); Q12 on constant w
PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q5_controls.py
PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q12_constw.py --label after
# Q6 after, then the comparison with out/*_before
PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q6_unchanged.py --label after
PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q6_t_consumer.py --label after --shard 0 --nshards 5
PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q6_compare.py
# the new tests
PYTHONPATH=. ./venv/bin/python -m unittest ComputeTargets.tests.test_gk_wkb_phase ComputeTargets.tests.test_source_grid_density
PYTHONPATH=. ./venv/bin/python -m unittest ObjectFactories.tests.test_gk_wkb_exact_phase_store
```

## Observations not acted on

All in `docs/handover/g-exact-phase/issues.md`: prompt 19's harness cannot run its own `main` here; the Q4 rule
against the per-cell evidence; the ripple aliased in $z_s$; the `wavenumber` format defect; residual-path prose in the
$T$ factory; $G$'s factory using $T$'s private key helpers; three earlier-campaign scripts that imported the residual
tests' helpers; a stale count in `TOLERANCE-INVENTORY.md`; a cross-root test import.

## Orchestrator review (2026-12-16)

Nine of nine checks passed. What the orchestrator did itself, beyond reading:
- **Scope.** `git status` and the diff against `8492f61b0` hold only the files §2 names, their tests, the records and
  the two harness files; `Collocation/` is unchanged; `exact_phase.py`, `GkNumericIntegration`,
  `TkNumericIntegration`, `primitive_phase` and `WKBtools` change in comments and docstrings only. The bodies of
  `phase_residual_integrand`, `_check_sector`, `residual_node_range`, `SECTORS`, `_SECTOR_FUNCTIONS` and
  `RESIDUAL_WKB_REGION_MARGIN` in `source_grid_density.py` equal the dispatch's. Nothing outside the worktree changed
  after the scope marker but the IDE's own file and a gitignored test output.
- **The reproduction, own code** (`var/handover-23-scratch/review/orc_repro.py`), through the real `compute()` and
  `store()` with a fake Ray, each cell in a fresh process. Pure-WKB QCD $k$ index 40: stored $G$ and $G'$ against
  `Rep` $1.20\times10^{-13}$ of the envelope; the production consumer against the orchestrator's own unsplit
  `consumer_d` $1.18\times10^{-13}$, and against `Rep` $2.315\times10^{-6}$ at $z_s = 8.6257\times10^{11}$, the
  record's figure. LambdaCDM $k$ index 22: $3.35\times10^{-14}$, consumer $3.10\times10^{-14}$. Seeded, LambdaCDM
  $k$ index 30 and QCD $k$ index 47 (C2, four pieces): $2.36\times10^{-15}$ and $6.99\times10^{-15}$, anchors equal
  in `float.hex`, `G_WKB` equal to $A\sin\Theta$. Read with the harness's *float* leading phase in place of the
  exact one, the same cells read $3.95\times10^{-5}$ and $6.2\times10^{-4}$: exactly ulp$(k\tau)$ at the lowest
  responses ($k\tau \approx 1.4\times10^{11}$ and $2.3\times10^{12}$), and $\le 1.5\times10^{-10}$ wherever
  $\lvert k\tau\rvert < 10^6$. That is the harness's rounding, not production's, and it is why §3's comparison forms
  $\Theta$ exactly in both.
- **Q4 recomputed from the shards:** unsplit, with the record's figures; eleven cells re-run in print-only mode (QCD
  3, 5, 10, 22, 31, 37, 40, 45; LambdaCDM 0, 10, 45) match their shard lines. **Per cell, near a point, side is
  better than unsplit in 18 of the 21 cells with near intervals, by up to 541×** (QCD $k$ index 37: unsplit
  $1.23\times10^{-6}$, side $2.28\times10^{-9}$; 312× at 38, 33× at 40). `issues.md` item 2's "×50" divides by the
  cell's whole-band side worst ($2.49\times10^{-8}$), as `rules.md` asked for reporting. The rule, fixed before the
  run, compares model-wide worsts, and those are set by the representation above the discontinuity at $k$ index
  49 ($1.42\times10^{-4}$), where the arrangement does not matter. Opened as
  `[23-q4s-rule-chose-unsplit-where-side-samples-are-up-to-541-times-better-near-a-point]`.
- **The re-match by hand** (mpmath at 50 digits, `orc_rematch.py`), at all three points of QCD $k$ index 47
  seeded: $B_j$ within 0.23–0.81 ulp, $\delta_j$ within 0.13–0.40 ulp, $c_j$ within 0.17 ulp; $R_a = R(u-\sigma)$ and
  $H_a = H(u-\sigma)$ in `float.hex`.
- **$T$ and the source grid** at a dispatch-SHA checkout and at the worktree: at QCD $k$ index 47, $\theta$,
  $d\ln M/dz$ and $\omega$ equal in `float.hex` at 402 points, and $T$ moves only through $M$ (by at most
  $2.97\times10^{-6}$ relative, the ripple cell); stored $T$ at QCD $k$ index 22, 1,299 values and 3 pieces equal
  in `float.hex`, only `_phase_solver` and `_friction_solver`'s labels differing; QCD's source grid, 2,034 nodes
  equal.
- **The mutations,** re-run in the orchestrator's own copies (`review/mut/`): the re-match removed, $G$'s point
  dropped from the edges, the settings out of $G$'s key, $\varphi$ as a float difference, a failed solve stored, $G$'s
  amplitude splined itself ($1.02\times10^{-8}$ against $10^{-9}$) and $T$'s $M$ splined itself: each fails its test,
  for the reason the log gives. "The split removed" does not apply (Q4 chose unsplit).
- **Storage.** `FINGERPRINT_FORMAT` 8, the golden's moved classes, `GkWKBPiece` sharded by $k$ and written in the
  value's transaction; `main.py` registers the label from `GkWKBIntegration`'s constants. Retired names occur
  outside `docs/` and `prompts/` only in prose (`issues.md` item 5).
- **D8's comments,** figure by figure against `q123_summary.txt`, `q4_summary.txt`, `q12_g_part_before.txt`,
  `q6_compare.txt` and HYBRID-BREAKPOINTS §5.2: all trace; every slug cited exists.
- **Provenance.** All 34 output JSONs: "after" outputs name the worktree's files, "before" outputs the dispatch's
  production and harness, Q4's the dispatch's production with the changed harness (as measured); every script hash
  equals the worktree's file.
- **All eight roots** at the final tree, and `black --check` (63 files): the counts of "The suites"; every relative
  link in this log, the record and `issues.md` resolves.

Found by the review and not in the log:
- **`GkSource`'s rectifier rewrites the cycle count of re-matched values.** `assemble_GkSource_values` still walks
  `theta_div_2pi` in ascending $z_s$ and re-blocks it to remove wraps (deviation 9 keeps it). On a piece $\ge 1$,
  $\Theta$ is anchored at $z(u)$ and $c_j$ is reduced modulo $2\pi$, so its count is not comparable with a
  neighbour's, and the rectifier changes it at 162 of 165 sources at QCD $k$ index 22, 57 of 152 at 40 and 145 of
  147 at 49 (LambdaCDM $k$ index 22: 0 of 124). No value moves: $G_{\rm WKB}$ depends on $\Theta$ modulo $2\pi$, and
  `GkSourcePolicyData` reads $\varphi$, not the count; only `extract_GkSource_data.py` writes the count out. Opened
  as `[23-gksources-rectifier-rewrites-the-cycle-count-of-re-matched-values]`.
- The consumer is a `PrimitivePhase` of one segment, not a `SegmentedPrimitivePhase`: what Q4's verdict implies, not
  listed as a deviation.

Left as found, because each would change a production file whose SHA-256 the outputs record: an over-long line
in `TkSourceFunctions`' module docstring and an awkward wrap in a `WKBtools` comment. Of `issues.md`'s nine items:
item 2 is opened as above; items 6 and 9 are opened
(`[23-gs-factory-imports-ts-private-key-helpers]`, `[23-an-objectfactories-test-imports-a-stand-in-from-computetargets-tests]`);
item 3 is a further measurement on `[19-the-ripple-…]`, recorded there; item 4, the `wavenumber` format defect, which
predates this prompt, is fixed in a follow-up commit; item 5's prose is accurate as history and is left; items 1, 7
and 8 concern records of earlier prompts and campaigns, which are read at their own SHA, and are not issues.

## State handed to the next prompt

**Prompt 24** (the rehearsal pair) inherits record §7: the classes whose values move, the label
`exact-phase-stepping0`, `FINGERPRINT_FORMAT` 8 and its golden. Both sectors are on the exact phase, and $\rho$ is
gone; `phase_residual_integrand` lives in `ComputeTargets/source_grid_density.py`.
