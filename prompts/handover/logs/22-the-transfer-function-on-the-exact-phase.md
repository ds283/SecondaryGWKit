# Log 22 — The transfer function on the exact phase

**Prompt:** prompts/handover/22-the-transfer-function-on-the-exact-phase.md, read at the dispatch SHA `261f53eb0`.
**Commit:** none (dispatch rule). The orchestrator commits after review.
**Model:** Claude Opus 5.5, in Claude Code sessions on the laptop, as dispatched sub-agents.
- **The worktree.** `../SecondaryGWKit-handover-22`, on `handover-22-t` at
  `261f53eb055f7de9eb634d23b166d534bc975eaf`. `HEAD` was the same at the start and at the end.
- **Two agents and three stops.**
  - **The first agent** wrote `rules.md`, the code, the tests and most of the records. It stopped at Q5.
  - **The orchestrator** handed the work over (`prompts/handover/orchestrator/prompt-22-resume.md`) with the user's
    decision on Q5, option (b).
  - **The second agent** made (b), stopped at Q2, and finished the rest after the user's decision on that stop.
- **Context.** Each agent's context was compacted at least once. The scratch files the records rely on are in the
  main checkout's `var/handover-22-scratch/`: `p22/` is the first agent's, `p22b/` the second's.

**Date:** 2026-12-15, about 16:58–21:15 UTC.
**Result:** COMPLETE WITH DEVIATIONS, after two stops, each resolved by the user.
- **The record.** [`docs/handover/T-ON-THE-EXACT-PHASE.md`](../../../docs/handover/T-ON-THE-EXACT-PHASE.md) answers
  Q1–Q10 in its §1.
- **What was not acted on** is in
  [`docs/handover/t-exact-phase/issues.md`](../../../docs/handover/t-exact-phase/issues.md).
- **Not touched:**
  - `IMPLEMENTATION_STATE.md`, `docs/OPEN_ISSUES.md` and the orchestrator README;
  - `ComputeTargets/exact_phase.py`, `Collocation/` and `phase_residual_integrand`;
  - the main checkout's tracked files and `../SecondaryGWKit-handover-14`.
- **The one harness file changed** is `docs/handover/hybrid-breakpoints/scripts/p4_consumers.py`'s $T$ `consumer_d`,
  by the user's decision (deviation 2).

## Recorded before any script read prompt 19's numbers

**`docs/handover/t-exact-phase/state/rules.md`**:
- **written:** 2026-12-15 17:09:01 UTC (mtime `2026-12-15 17:09:01.974`, birth the same);
- **SHA-256:** `d187056e6aaa555314822332b24bbae9352d7b46b2e3aac71555c5c142997d2a`, the same at the end of the prompt.
  It was not edited.

**What came before it:** only the orchestrator's set-up, at 16:58–16:59: the scope marker, the eight roots, and the
Gate's live control, which prints one shard line and writes nothing.

**What came after it.** Every script and output under `docs/handover/t-exact-phase/` has a later birth time:
- `te_common.py` 17:10:15 and `gate.py` 17:11:00;
- the first output to read the shards, `out/gate.txt`, 17:11:07;
- `q4_end_samples.py` 17:11:51, and Q4's outputs 17:15–17:17;
- the first production change after Q4's outputs. The first agent's drafts in `p22/draft/` are not production.

## Timeline (UTC)

| time | event |
|---|---|
| 16:58–16:59 | The orchestrator: scope marker, the eight roots at the dispatch SHA, the Gate's live control. |
| 17:09 | `rules.md` written. |
| 17:11 | The Gate (`out/gate.txt`): PASS. |
| 17:13–17:16 | Q6 "before" and its determinism re-run at the dispatch tree; Q4 on all 100 cells. |
| 17:17 | Q4's verdict: the side samples are kept. |
| 17:26 | Q10 "today", at the dispatch tree. |
| 17:26–18:20 | The first agent: the production change, the tests, Q6 "after" (18:18: 0 of 147,091 differ). |
| 18:20 | Q5: $c_2$ in `dlnM_dz` over its threshold at $w = 1/5$, $1/9$. **Stop 1.** |
| — | The hand-over. The user decided option (b). |
| 19:32–19:34 | (b) made; Q5 re-run: every $w$ meets the threshold. |
| 19:36 | Q1–Q3 re-run: QCD Q2 $dT$ $1.12\times10^{-5}$, 20 of 50 cells over the bar. **Stop 2.** |
| — | The user decided to change `consumer_d` to match production. |
| 19:49–19:57 | `consumer_d` changed; the round-trip cache fix; Q1–Q3 re-run: every reading within its bar. |
| 19:50–19:56 | The six mutations. |
| 19:57 | $M$'s spline error measured. |
| 20:01 | Q10 "new" crashed at QCD $k$ index 22 on a stop outside $[t_j, t_{\rm top}]$ (deviation 9); fixed and re-run. |
| 20:05–20:49 | Q10 "new" and the sparse arm, alone on the machine. |
| 20:50–21:13 | Q6 re-run (0 of 147,091 differ); `test_gk_wkb_phase` (21, OK); Q5 re-run; the eight roots; `test_quadsource_integral` timed per test at the dispatch tree and the final tree, side by side; stale test-comment figures updated (deviation 12); black. |

## What shipped

**Production code** (SHA-256 at the end):

| file | SHA-256 |
|---|---|
| `ComputeTargets/TkWKBIntegration.py` | `db7a219c20805bc5…` (the orchestrator's review; was `af1fa7e2…`) |
| `ComputeTargets/TkSourceFunctions.py` | `7060cee1b673d5ee…` |
| `ComputeTargets/primitive_phase.py` | `feeb87127eb6c686…` |
| `ComputeTargets/QuadSourceIntegral.py` | `fc2b5d65d5ea7543…` |
| `Quadrature/integrators/WKB_phase_function.py` | `a3008a0fa9966e1b…` |
| `ObjectFactories/TkWKBIntegration.py` | `fd878b4aa0c40155…` |
| `config/datastore.py` | `095be147bad78147…` |
| `config/sharding.py` | `3d12707513d84d3f…` |
| `config/fingerprint.py` | `3a6147a6a069b8b2…` |
| `StoreFixtures/real_store_fixtures.py` | `84e8fe4d1ae46231…` |
| `extract_TkWKB_data.py` | `166f867e625b774f…` |
| `tools/store_value_diff.py` | `ed94983d2c746eb4…` |
| `docs/handover/hybrid-breakpoints/scripts/p4_consumers.py` | `fdf72a5e7a9c6ab9…` (was `defd6bef…`) |
| `docs/handover/t-exact-phase/scripts/te_common.py` | `8d693a21e4db5e57…` |
| `…/q123_reproduction.py` | `c37969f16b3f3a52…` |
| `…/q123_summary.py` | `7764e4a96c98cbc1…` |
| `…/q5_controls.py` | `3604460a3e6a948b…` |
| `…/q6_g_unchanged.py` | `89d29258d03f6387…` |
| `…/q10_cost.py` | `72bfe35fcda6faff…` |
| `…/m_spline_error.py` | `d2dd9f20fdbc372a…` |
| `…/q4_end_samples.py`, `…/q4_summary.py`, `…/gate.py`, `…/te_prod.py` | `3b1e987e…`, `ff262847…`, `daebfd09…`, `a1a27058…` (the last two after the orchestrator's review) |

**Which outputs name which file versions.** Every output names its script and the production files it exercises.
Every output under `out/` was re-run by the orchestrator at the final tree (see "Orchestrator review"), so every one
names these SHA-256s, except two "before" records, which name the dispatch SHA's production files (and its `p4_consumers.py`, `defd6bef…`) with this
prompt's final scripts: Q6 "before" and Q10 "today", each run on a checkout of `261f53eb0`.

**Tests:** the ten changed `ComputeTargets` test modules, the new stand-in module
`ComputeTargets/tests/tk_exact_phase_standin.py`, seven `ObjectFactories` test modules, the format-7 golden
fingerprint `ObjectFactories/tests/data/full_store_fingerprint_handover-22.json` and
`tools/tests/test_inventory_report_labels.py`.

**Records:**
- `docs/handover/t-exact-phase/`: `state/rules.md`, eleven scripts, `out/` and `issues.md`;
- `docs/handover/T-ON-THE-EXACT-PHASE.md`;
- this log;
- the edit to `docs/handover/hybrid-breakpoints/scripts/p4_consumers.py`.

**Why the peripheral files changed** (prompt §2.3: "the factory, key and fingerprint" and what follows them):
- `config/datastore.py`, `config/sharding.py` and `config/fingerprint.py` register `TkWKBPiece`, shard it on $k$,
  drop it with `tk-wkb`, and pin format 7.
- `StoreFixtures/real_store_fixtures.py` fills the new key columns and pieces.
- `extract_TkWKB_data.py` exports the new value columns.
- `tools/store_value_diff.py` pairs `TkWKBPiece` rows by their ordinal `piece_index` (`VALUE_ORDINAL_COLUMNS`). That
  is the pairing prompt 24 will need.

## The Gate

`out/gate.txt`, 17:11:
- **Item 1.** The shards hold 100 $T$ cells, 50 per model.
- **Item 2.** $z_{\rm init}$ is inside $(z_{\rm bot}, z_{e2})$ in 100 of 100 cells; the smallest margin is 1.29 in
  $\log(1+z)$.
- **Item 3.** On QCD at $k$ index 47, Part 4's 625 nodes are the grid's nodes 15..639. Every point's straddling pair
  is present on the grid.
- **The live control** (the orchestrator's, 16:59) printed the shard's line, identical.
- **Verdict:** PASS.

## Deviations from the prompt

1. **Option (b): $(1+z)\,d\ln M/dz$ is splined, not $d\ln M/dz$.** `IMPLEMENTATION CHOICE`, the user's decision after
   stop 1.
   - **The stop.** Q5's `dlnM_dz` $c_2$ read about $-6\times10^{-5}$ against a threshold of $5\times10^{-6}$:
     $-6.8\times10^{-5}$ at $w = 1/5$, over the threshold at $w = 1/9$ too.
   - **The cause.** A cubic spline of $d\ln M/dz \sim e^{-u}$ has relative error $h^4/384 = 7.32\times10^{-10}$ at
     mid-interval on $h = \ln10/100$. That is constant in $x$, so the $x^{-2,-4,-6}$ fit reads it as a large $c_2$.
     The other agent's diagnosis is in `p22/q5/`.
   - **The change.** `TkSourceFunctions` splines $(1+z)\,d\ln M/dz$ per piece, and divides by $1+z$ (from $z$, or
     `exp(u)` where only $u$ is in hand). The helper is `_segment_dlnM_dz`.
   - **The comments.** The module docstring and §2.7 comment 2 say why, with the $h^4/384$ figure.
   - **The result.** Q5 meets the threshold at every $w$ (largest `dlnM_dz` $c_2$ $4.9\times10^{-9}$). The
     consumer's largest relative error at $w = 1/5$ falls from $7.3\times10^{-10}$ to $7.3\times10^{-12}$.
   - **The guard.** A new test, `TestConstantW.test_the_consumers_dlnM_dz_between_samples`.
2. **`consumer_d` splines $(1+z)\,d\ln M/dz$ too.** `IMPLEMENTATION CHOICE`, the user's decision after stop 2.
   - **The stop.** With (b) in production and the harness unchanged, Q2 $dT$ read $1.121\times10^{-5}$ on QCD, with
     20 of 50 cells over the $10^{-9}$ bar. LambdaCDM read $9.37\times10^{-10}$, just within.
   - **Why the readings differed.** Before (b) they were $9.148\times10^{-13}$ and $1.521\times10^{-13}$. The two
     consumers now splined different functions. Against the exact $d\ln M/dz$, per $\omega$:
     - at QCD $k$ index 49 (above the discontinuity), (b) $2.07\times10^{-4}$ against the earlier spline's
       $2.17\times10^{-4}$;
     - at $k$ index 37, $4.27\times10^{-6}$ against $3.91\times10^{-6}$;
     - at $k$ index 23, in the top end interval, $1.95\times10^{-9}$ against $2.0\times10^{-10}$.
   - **Which was closer.** Against the tight reference, production's $dT$ was no worse than `consumer_d`'s in 50 of 50
     LambdaCDM cells and 35 of 50 QCD cells.
   - **The user's decision.** "Please just change `consumer_d` to use the same spline as production." No bar and no
     rule was changed.
   - **The change.** In `p4_consumers.py`'s `T_part`, `cols["dlnM"]` holds $(1+z)\,d\ln M/dz$, and `consumer_d`
     divides by $1+z$. `te_common.T_part_d` (its copy), and `q123_reproduction.consumer_own` were changed the same
     way. $G$'s `consumer_d` is not changed.
   - **What this does to Part 4's records.** Its committed outputs name the earlier `p4_consumers.py`
     (SHA-256 `defd6bef…`) and were measured with the earlier `consumer_d`. Part 4 was not re-run.
   - **What this does to Q4.** It was first measured with the earlier `T_part_d` (`te_common.py` SHA-256
     `0217093c…`), before any production change, and that run decided the piece table. The orchestrator re-ran it at
     the final tree: the verdict is the same, $T$'s control still holds in 100 of 100 cells, and $dT/dz$ moves as
     Q2's does (QCD side $2.403\to2.394\times10^{-4}$).
   - **What this does to Q2's control.** It still holds for $T$: Part 4's per-cell worst is reproduced bit for bit in
     100 of 100 cells. For $dT$ it is no longer bit-equal (now/Part 4 0.969–0.989 LambdaCDM, 0.948–1.071 QCD).
     `q123_summary.py` reports both.
3. **The rehearsal pair is deferred to prompt 24.** `STRUCTURALLY REQUIRED`. `CLAUDE.md` invariant 7 asks a prompt
   that changes how values are computed for a before/after rehearsal pair compared by `tools/store_value_diff.py`.
   Design §4 assigns it to prompt 24, which needs the Mac Studio. It also needs `store_value_diff` to pair rows across
   the replaced identity leaf. And $G$ (prompt 23) changes the same classes again. No rehearsal was run here.
4. **`Tk_WKB_payload(…, phase=None)`, a records-only keyword.** `IMPLEMENTATION CHOICE` (the first agent's),
   **removed in the orchestrator's review.**
   - **What it did.** It let Q10's sparse arm hand the task a solve made with other stops. Production never passed
     it.
   - **Now.** `te_prod.tk_object` patches `cached_exact_phase` for that one call, in the script, and production has
     no way to take a solve from its caller (`issues.md` §7).
5. **Q3's $B_j/B_{\rm equiv}$ reading is reported at every point, $K_c$'s included.** `IMPLEMENTATION CHOICE`, as
   `rules.md` §3 says.
   - **At $K$'s discontinuity** it is $-2.370\times10^{-9}$ in all 13 re-matches.
   - **Where $K_c$ solves**, $\alpha$ itself changes across the point, so the reading is not prompt 19's quantity.
     It is reported beside `Rep`'s own, which it matches to $8.9\times10^{-16}$.
6. **`q123_reproduction.round_trip` clears the adapter's cache first.** `STRUCTURALLY REQUIRED`, a defect in this
   prompt's script.
   - **The defect.** The in-memory store gave both models store id 1, and the adapter keys on it. So the first
     agent's QCD round trip at $k$ index 47 was served LambdaCDM's solve (1 piece). Both readings were wrong the same
     way, so it reported 0 differences.
   - **After the fix.** QCD's round trip has 4 pieces and 34,968 readings, with 0 different. `issues.md` §3.
7. **`q10_cost.py` reads `phase.junction.t_j`.** `STRUCTURALLY REQUIRED`. The script had `phase.junction["t_j"]`, and
   `junction` is an object.
8. **The Q2 summary's control is $T$ only.** `STRUCTURALLY REQUIRED` by deviation 2. `q123_summary.py` reports $dT$'s
   equality and ratio beside it.
9. **`q10_cost.sparse_stops` keeps only side stops inside $[t_j, t_{\rm top}]$.** `STRUCTURALLY REQUIRED`, a defect in
   this prompt's script.
   - **The defect.** On QCD $k$ index 22 the junction is moved, so $u - 2\sigma$ lies below $t_j$.
     `build_exact_phase(stops=…)` refuses that stop, and the run crashed.
   - **The fix.** `exact_phase.stop_set` keeps such a stop out in the same way (the point is read from $K_c$ there).
     `rules.md` §6's "the side stops of the points in $(t_j, t_{\rm top})$" is unchanged in intent.
10. **Q10 "today" first ran with an earlier `q10_cost.py`** (SHA-256 `a3d9719f…`). Superseded: the orchestrator
    re-ran both arms one after the other with the final script, "today" on a checkout of the dispatch SHA (see
    "Orchestrator review").
11. **A test removed for its wall-clock flake:** `test_tk_wkb_phase.TestCost.test_wall_time_per_object`. `IMPLEMENTATION CHOICE`
    (the first agent's). It was `CLAUDE.md`'s known flake, and its subject (the cost of the $\rho$ path) is gone. Q10 is
    the cost record.

12. **Measured figures in `test_phase_groups`' comments updated for option (b).** `IMPLEMENTATION CHOICE`. (b) moved
    figures the first agent had recorded. Their thresholds are unchanged, and the margins are restated.
    - The realistic Oracle 2 floor: $4.752\times10^{-8}$ and $2.313\times10^{-8}$ at 100/decade became
      $4.225\times10^{-8}$ and $1.007\times10^{-8}$. At 300/decade, $3.244\times10^{-10}$ became
      $3.199\times10^{-10}$.
    - The attribution test: $3.420\times10^{-8}\to3.355\times10^{-8}$ and $1.043\times10^{-8}\to1.044\times10^{-8}$
      became $4.702\times10^{-8}\to4.743\times10^{-8}$ and $2.314\times10^{-8}\to2.314\times10^{-8}$.
    - The exact-fixture seam at the nodes: $6.847\times10^{-8}$ and $1.920\times10^{-8}$ became $6.776\times10^{-8}$
      and $1.969\times10^{-8}$.
    - **Sources:** each is the module's own printed line, before (`p22/ct/test_phase_groups.log`) and after
      (`p22b/root_ComputeTargets.log`).
    - **Not stale:** the figures in `test_tk_source_functions`' and `test_tk_wkb_phase`'s comments were checked against
      their printed lines after (b), and are current.

## The D8 comments: every figure against its source

1. **`TkWKBIntegration`, the re-match** (`ComputeTargets/TkWKBIntegration.py`, at the re-match). Slug
   `[18-the-representations-amplitude-jumps-with-h-at-qcds-break-points]`.
   - **$-2.37\times10^{-9}$, the square root's second-order term:** HYBRID-BREAKPOINTS.md §5.2 (line 27, R1). This
     prompt's Q3 reads $-2.370\times10^{-9}$.
   - **"design §5 rounds it to $2.4\times10^{-9}$":** PHASE-REPAIR-DESIGN.md §5's table.
2. **`TkSourceFunctions`, the segmented splines** (at the build loop, and the module docstring). Slugs
   `[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]` and
   `[02-consumer-phi-below-the-storage-granularity]`.
   - **$h^4/384$, $7.32\times10^{-10}$ on $h = \ln10/100$:** arithmetic, $(\ln 10/100)^4/384 = 7.32\times10^{-10}$. It
     is confirmed as the median of the reverted-(b) distribution, $7.32\times10^{-10}$ (`p22b/dlnm_mid.py`).
   - **"$c_2 \sim -6\times10^{-5}$", "$-6.8\times10^{-5}$ at $w = 1/5$":** Q5's first run (the hand-over, §3; the first
     agent's `p22/q5/`).
   - **"overrides `TestBreakPointKnotsBuyWhatTheSamplesResolve`":** that test now shows both cases
     (`test_one_spline_is_better_for_a_smooth_phi`, `test_segments_with_end_samples_recover_a_jump`).
   - **"Q4 kept them":** `out/q4_summary.txt`.
3. **`QuadSourceIntegral.build_partition`.** Slug
   `[19-levins-work-on-a-window-above-a-qcd-break-point-is-up-to-79-times-a-window-below]`.
   - **"up to 79 times":** HYBRID-BREAKPOINTS.md (Q4, the issue's own figure), as the slug says.

**No literal point, standoff or setting** in the changed production code:
- the points come from `exact_phase`'s declaration-driven `points`;
- the end-sample offset is `SIDE_SAMPLE_STANDOFFS * standoff`, imported from `exact_phase`;
- the key's settings are `exact_phase_settings()` read at call time.

## Verification performed

**Q1–Q3** (`out/q123_summary.txt`, final run 19:55–19:57, after deviations 2 and 6). All 100 cells.

| reading | LambdaCDM | QCD | bar |
|---|---|---|---|
| Q1 $T$ | $8.204\times10^{-14}$ | $7.649\times10^{-13}$ | $10^{-9}$ |
| Q1 $T'$ | $7.102\times10^{-14}$ | $7.644\times10^{-13}$ | $10^{-9}$ |
| Q2 $T$ | $1.567\times10^{-13}$ | $8.353\times10^{-13}$ | $10^{-9}$ |
| Q2 $T'$ | $1.519\times10^{-13}$ | $9.151\times10^{-13}$ | $10^{-9}$ |

- **Q3:** 101 re-matches on QCD; the largest jump in $T$ is $3.654\times10^{-16}$ of env, and in $T'$
  $6.663\times10^{-14}$ of env·$\omega$. At $K$'s discontinuity, $B_j/B_{\rm equiv} - 1 - \tfrac12\Delta H/H$ reads
  $-2.370\times10^{-9}$ in every re-match.
- **Pieces:** $\lvert B/B_{\rm Rep} - 1\rvert \le 4.2\times10^{-13}$ and $\lvert\Delta\delta\rvert \le 1.3\times10^{-12}$
  rad. Anchors are identical, and piece counts equal.
- **Q2 against the tight reference, production:**

  | model | $T$ | $dT/dz$ after (b) | $dT/dz$ before (b) |
  |---|---|---|---|
  | LambdaCDM | $1.169\times10^{-7}$ | $5.936\times10^{-8}$ | $6.018\times10^{-8}$ |
  | QCD | $1.457\times10^{-4}$ | $2.394\times10^{-4}$ | $2.403\times10^{-4}$ |

- **Round trips:** LambdaCDM 30,871 readings and QCD 34,968 (4 pieces), each with 0 different.

**Q4's verdict:** the side samples are kept (`out/q4_summary.txt`). The worst per model:

| model | side $T$ | side $dT/dz$ | pair $T$ | pair $dT/dz$ |
|---|---|---|---|---|
| LambdaCDM | $1.169\times10^{-7}$ | $5.936\times10^{-8}$ | $1.169\times10^{-7}$ | $5.936\times10^{-8}$ |
| QCD | $1.457\times10^{-4}$ | $2.394\times10^{-4}$ | $\infty$ (3 points unrepresented at $k$ 37) | $\infty$ (and up to 22× where represented) |

**Q5** (`out/q5_controls.txt`, re-run at the end so that its header names the final files; the same values): every $w$ meets $\lvert c_2\rvert \le 5\times10^{-6}$.

| $w$ | `omega` $c_2$ | `dlnM_dz` $c_2$ |
|---|---|---|
| 1/3 | $-8.91\times10^{-8}$ | $1.41\times10^{-10}$ |
| 2/9 | $-6.81\times10^{-8}$ | $3.38\times10^{-9}$ |
| 1/5 | $-6.36\times10^{-8}$ | $-4.94\times10^{-9}$ |
| 1/9 | $-5.20\times10^{-8}$ | $-7.54\times10^{-10}$ |

**Q6** (`out/q6_g_after.txt`, re-run at the end against `q6_g_before.json`, taken at the dispatch tree): 147,091
recorded values, 0 differ.

**Q10** (`out/q10_cost_today.txt` and `out/q10_cost_new.txt`; 11 cells per model, best of three). Medians of the
total per object:

| model | today | new | new/today per cell | sparse | sparse/new | sparse's largest change in stored $T$ over env |
|---|---|---|---|---|---|---|
| LambdaCDM | 0.105 s | 0.211 s | 1.95 (1.76–2.93) | 1.41 s | 6.7 | $4.6\times10^{-14}$ |
| QCD | 1.164 s | 2.041 s | 1.61 (1.40–5.05) | 17.7 s (up to 482 s) | 10.3 | $7.3\times10^{-13}$ |

**$M$'s spline error** (`out/m_spline_error.txt`). The median is $h^4p^4/384$ to four figures at every $w$. The worst
is in an end interval:
- the stand-ins: $1.19\times10^{-7}$;
- LambdaCDM $k$ index 47: $1.17\times10^{-7}$;
- QCD $k$ index 47: $3.38\times10^{-5}$, the ripple.

A spline of $\ln M$ would be $2\times10^{-10}$ away from the ripple. Not acted on (`issues.md` §1).

**Each new test seen to fail on a mutation.** Each mutation was applied to a scratch copy of the worktree
(`p22b/mutate.py`, copies and logs in `p22b/mut/`):

| mutation | where | test | failure |
|---|---|---|---|
| the re-match removed (`below = []`) | `TkWKBIntegration.Tk_WKB_payload` | `TestReMatchOnTheJumpModel` | 3 failures: stored $T$ against the reference $9.48\times10^{-3}$ (bar $3\times10^{-11}$); pieces 1 ≠ 3 |
| a declared point dropped from the edges (`edges.append(u)` → `pass`) | `QuadSourceIntegral.build_partition` | `TestTransferFunctionPointsAreEdges` | "a sub-interval holds the declared point 6.2166…" |
| the adapter's settings dropped from the key (`_exact_phase_key_filter` removed) | `ObjectFactories/TkWKBIntegration.build` | `TestStoreRoundTrip` | a lookup at other settings finds the row (`other.available` True) |
| $\varphi$ formed as a float difference | `TkWKBIntegration` | `TestPhiIsExact` | 153.5 ulp($2\pi$) on one piece, 81.06 on three (bar 4) |
| a failed solve's object stored (fall-back to `build_exact_phase(refuse=False)`) | `TkWKBIntegration` | `TestRefusals` | `max_depth`, `strict_test`: "KummerSolveError not raised"; `step_cap`, `radau_failed`: `KeyError` |
| option (b) reverted | `TkSourceFunctions` | `TestConstantW.test_the_consumers_dlnM_dz_between_samples` | $7.18\times10^{-9}$ (bar $10^{-10}$) |
| $\omega$ without $\varphi'$ ($\sqrt A$ only) | `TkSourceFunctions.omega` | `TestConstantW.test_the_consumers_omega_is_the_exact_rate` | 1.32 (bar $5\times10^{-6}$) |
| a read at a point needs no side | `SegmentedPrimitivePhase.index` | `TestSegmentedPrimitivePhase` | `test_a_read_at_a_point_needs_a_side`: "ValueError not raised" |
| the re-match removed (as above) | `TkWKBIntegration` | `TestDeclarationDriven`, `TestNullPoints` | pieces `[]` ≠ `[20.44…]`; 1 ≠ 3 |
| $d\ln\omega/dz$ dropped from the matching formula | `TkWKBIntegration._match` | `TestRadiationAgainstZero`, `TestConstantW.test_stored_T_is_the_exact_solution`, `TestStoreAlgebra` | $5.6\times10^{-2}$, $4.6\times10^{-2}$ (bar $10^{-12}$); initial data $7.4\times10^{-2}$ (bar $10^{-14}$) |

**The coverage.**
- **Seen to fail:** the prompt's five mutations and (b)'s, and four more (the last four rows) that reach the remaining
  new classes that guard production behaviour.
- **Not mutated:**
  - the contract and hygiene tests (`TestPayloadAndAttributeContract`, `TestSourceHygiene`) and the fingerprint
    tests, which check structure rather than values;
  - `TestSegmentedPrimitivePhase`'s other three tests;
  - `TestBreakPointKnotsBuyWhatTheSamplesResolve`'s two additions, which document a spline property rather than
    guard production code.

**The tests of §0.1 item 4, one line each:**

Every test of a module built on $T$'s $\rho$ path, with what happened to it and why. Counts are test methods (AST),
dispatch → now.

**`ComputeTargets/tests/test_tk_wkb_phase.py`** (17 → 28). The module was rewritten on the exact phase; its
docstring records each class.
- `TestRadiationPhase.test_phase_against_the_closed_form`, `.test_residual_part_alone`: **removed**. Their subject,
  $\theta_T$ and $\rho_T$ from `WKB_phase_function`'s `Tk` sector, is gone. Replaced by `TestPhiIsExact` and
  `TestConstantW.test_the_consumers_omega_is_the_exact_rate`.
- `TestRadiationValue.test_review_12_4_table`, `.test_error_scales_as_x_init_cubed`: **removed**. They scored $T$
  against the Liouville–Green floor, and on the exact phase there is none. Replaced by
  `TestRadiationAgainstZero.test_stored_T_is_the_closed_form` (prompt §2.9).
- `TestRealBackground.test_lambdacdm_k_1e5`, `.test_lambdacdm_k_3e8`, `.test_qcd_k_3e8`: **removed**. They scored
  `rho_T` against prompt 01's references, and `rho_T` is gone from $T$. The `cs_tau` and `friction_F` tables are
  still tested by `test_background_cs_tau_friction`. $T$ on the real backgrounds is this prompt's Q1–Q3 record.
- `TestStoreAlgebra.test_initial_data_reproduced_and_sin_coeff_positive`: **rewritten** as
  `TestStoreAlgebra.test_the_initial_data_are_reproduced`.
- `TestStoreAlgebra.test_store_sets_sin_coeff_to_B_and_cos_coeff_to_zero`: **rewritten** as
  `TestStoreAlgebra.test_store_records_sin_coeff_and_the_pieces`.
- `TestPayloadAndAttributeContract`: **rewritten**, five old tests to five new ones on the exact phase's payload.
  - `test_both_solvers_resolve_through_the_label_dict` and `test_stage_2_and_friction_data_are_all_none` became
    `test_stage_and_friction_data`.
  - `test_datastore_friction_columns_are_nullable` became `test_the_friction_data_columns_are_nullable`.
  - `test_values_carry_the_friction_exponent_from_the_table` became `test_values_carry_the_friction_from_the_table`.
  - `test_theta_is_negative_and_decreasing` became `test_the_remainder_is_in_range_and_the_values_are_complete`. The
    stored phase is now $\varphi$ reduced, not $\theta$.
  - Added: `test_the_settings_are_the_adapters` and `test_the_pieces_carry_their_end_samples`.
- `TestSourceHygiene.test_tk_wkb_integration_greps_are_empty`: **rewritten** as `test_tk_wkb_integration_greps`. The
  producer calls the adapter, not `WKB_phase_function`.
- `TestCost.test_wall_time_per_object`: **removed** (deviation 11).
- **Added:**
  - `TestConstantW`: four tests, including the (b) guard;
  - `TestReMatchOnTheJumpModel`: four;
  - `TestNullPoints.test_B_and_delta_are_unchanged`;
  - `TestPhiIsExact.test_on_one_piece_and_on_three`;
  - `TestRefusals`: four, Q8;
  - `TestStoreRoundTrip.test_a_round_trip_is_identical_and_other_settings_miss`, Q9;
  - `TestDeclarationDriven`: two.

**`ComputeTargets/tests/test_t_phase_reanchor.py`** (10 → 10): **all kept**. They test `PrimitivePhase`'s anchoring
on `TkSourceFunctions`, which still exists. The fixtures store the new `M`, `dlnM_dz` and `omega` columns. They
take them from `test_tk_source_functions.LG_amplitude`, so the consumer's splines carry the same Liouville–Green
representation the tests were written on.

**`ComputeTargets/tests/test_tk_source_functions.py`** (22 → 22): **all kept**.
- **The fixtures** store `M`, `dlnM_dz`, `omega` and one piece (`FakePiece`, `one_piece`). The "exact" fixture
  stores the exact envelope, its derivative and the Wronskian rate. The "LG" fixture stores `LG_amplitude`.
- **Why that is enough.** The identities each test checks are the same identities, now of the consumer's splines.

**`ComputeTargets/tests/test_stored_phase_residual.py`** (13 → 13).
- `TestPhiIsNoiseFree.test_phi_T_and_phi_G`: **rewritten** as `test_phi_G`. $T$'s $\varphi$ is formed exactly by its
  own producer, and is tested by `TestPhiIsExact`.
- **The other twelve: kept**, with their `Tk` subtests removed and their `Gk` subtests unchanged. The `Tk` subtests
  drove `WKB_phase_function`'s `Tk` sector, which now refuses.
- **Test 6(a)** reads a $G$ `PrimitivePhase` where it read a $T$ one.
- **Test 5's refusal** of a value without the residual uses a `TkSourceFunctions` fixture.

**`ComputeTargets/tests/test_gauss_order_key.py`** (24 → 24): **all kept**.
- **The key row.** `TkWKBIntegration`'s `ORDER_COLUMNS` row is empty, and the schema test asserts that it carries no
  Gauss order.
- **The rehydrate test** runs `GkWKBIntegration` only, since $T$ has no residual-table order.
- **Where $T$'s new key is tested:** `ObjectFactories`' tests and `TestStoreRoundTrip`.

**`ComputeTargets/tests/wkb_reference.py`, `wkb_reference_data.json` and `test_wkb_reference.py`: kept, unchanged.**
- **What still uses them.** Sixteen other `ComputeTargets` test modules import `wkb_reference`. They use it for:
  - the background tables (`tau`, `cs_tau`, `friction_F`), for example `test_background_cs_tau_friction`;
  - $G$'s residual (`test_gk_wkb_phase`);
  - the production grids (`test_gauss_order_key`'s `to_redshift_array`).
- **`rho_T` and its radiation primitive** are still read by `test_phase_residual` and `test_convergence_reference`.
  Those modules test `phase_residual.py` itself, which stays until prompt 23. No test of $T$'s producer or consumer
  reads them now.

**Other modules changed by the retirement:**
- **`test_gk_wkb_phase`** (21 → 21). Two tests tested the `Tk` sector of `WKB_phase_function`, which this prompt
  retires.
  - `TestPayloadContract.test_friction_and_the_transfer_function_sector` was **rewritten** as
    `test_the_transfer_function_sector_is_refused`.
  - `TestSourceHygiene.test_tk_compute_uses_the_primitive` was **rewritten** as `test_tk_compute_uses_the_exact_phase`.
  - `_run_Tk` and `RADIATION_TK_TOL` went with them. No $G$ test changed. The module was run after the change: 21 tests, OK, in 1.4 s.
- **`test_phase_groups`** (18 → 17).
  - `TestBoundaryConsistency.test_matched_LG_fixture_seam`: **removed**. It documented the LG representation's seam
    error (audit TK-8(e)), which no longer exists for $T$.
  - `TestOracle2Bessel.test_LG_truncation_is_the_realistic_floor`: **rewritten** as
    `test_the_derivative_pieces_are_no_longer_the_floor`.
- **`test_residual_table_reuse`** (10 → 9). `TestAnchoringIsFree.test_phase_is_unchanged_in_the_transfer_function_sector`:
  **removed**. Its subject, the `Tk` payload's residual table, is gone.
- **`test_primitive_phase`** (22 → 28).
  - `TestBreakPointKnotsBuyWhatTheSamplesResolve` is **rewritten** as prompt §2.4 asks: it now shows both cases.
    - Its two tests are kept.
    - Two are added: `test_one_spline_is_better_for_a_smooth_phi` and
      `test_segments_with_end_samples_recover_a_jump`.
  - Added: `TestSegmentedPrimitivePhase`, four tests.
- **`test_quadsource_integral`** (41 → 42). Added `TestTransferFunctionPointsAreEdges`, Q7.
- **`test_quadsource_integral_parent_main`** (30 → 30). Its fixtures fill the new key.
- **`ObjectFactories`** (seven modules). The fixtures fill the `ep_*` key columns and the pieces in place of
  `rho_gauss_order`. `test_store_fingerprint_golden` (6 → 7):
  - `test_the_new_golden_is_the_old_one_with_its_encoding` is **rewritten** as
    `test_the_format_6_golden_is_the_09c_one_with_its_encoding`;
  - `test_format_7_moved_only_the_classes_keyed_on_tk_wkb` is **added**.
- **`tools/tests/test_inventory_report_labels`** (19 → 19). The fixtures fill the new key.

**The test thresholds** are in comments at their constants in `test_tk_wkb_phase.py`. Each is the measured worst
with a margin, and at least ten times the reference's own error:

| constant | measured | the reference's own error | basis |
|---|---|---|---|
| `CLOSED_FORM_TOL` $10^{-12}$ | $3.7\times10^{-13}$ | $8.7\times10^{-14}$ | |
| `JUMP_TOL` $3\times10^{-11}$ | $5.2\times10^{-12}$ | $1.55\times10^{-12}$ | |
| `DLNM_MID_TOL` $10^{-10}$ | $7.6\times10^{-12}$ | mpmath at 40 digits | the reverted (b) reads $7.2\times10^{-9}$ |
| `CONTINUITY_TOL` $10^{-13}$ | $1.4\times10^{-14}$ | | rounding |
| `NULL_POINT_TOL` $10^{-11}$ | $1.6\times10^{-12}$ | | |
| `PHI_EXACT_ULPS` 4 | 1.00 | | |
| `CONSUMER_RIPPLE_TOL` $10^{-4}$ | $2.1\times10^{-5}$ | | the accepted ripple |

**The suites after:**

All eight roots, run at 20:50–21:13 on the final tree (logs in `var/handover-22-scratch/p22b/root_*.log`). Every
test passes.

| root | before (dispatch) | after | change |
|---|---|---|---|
| AdaptiveLevin | 171 OK | 171 OK | — |
| Collocation | 26 OK | 26 OK | — |
| ComputeTargets | 821 OK (1395 s) | **837** OK (1329 s) | +16 |
| CosmologyModels | 39 OK | 39 OK | — |
| LiouvilleGreen | 156 OK (1 skipped) | 156 OK (1 skipped) | — |
| ObjectFactories | 285 OK | **286** OK | +1 |
| RunDrivers | 127 OK (1 skipped) | 127 OK (1 skipped) | — |
| tools | 64 OK | 64 OK | — |

**ComputeTargets +16, module by module** (the per-test lines above):

| module | change |
|---|---|
| `test_tk_wkb_phase` | +11 (17 → 28) |
| `test_primitive_phase` | +6 (22 → 28) |
| `test_quadsource_integral` | +1 (41 → 42) |
| `test_phase_groups` | −1 (18 → 17) |
| `test_residual_table_reuse` | −1 (10 → 9) |
| `test_gk_wkb_phase`, `test_stored_phase_residual`, `test_t_phase_reanchor`, `test_tk_source_functions`, `test_gauss_order_key`, `test_quadsource_integral_parent_main` | 0 |

So $821 + 11 + 6 + 1 - 1 - 1 = 837$.

**ObjectFactories +1:** `test_store_fingerprint_golden` 6 → 7. One test was rewritten and one added. The other six
changed modules keep their counts. **tools:** `test_inventory_report_labels` 19 → 19.

**The flake** (`test_tk_wkb_phase.TestCost.test_wall_time_per_object`) is removed (deviation 11), so nothing needed a
re-run.

**The new and rewritten tests take 6.6 s together**, against the 90 s limit (`p22b/new_tests_all.tsv`):

| tests | time |
|---|---|
| `test_tk_wkb_phase` (28 tests) | 5.49 s |
| `test_primitive_phase`'s rewritten class and the new `TestSegmentedPrimitivePhase` (8 tests) | 0.02 s |
| the Q7 test | 0.001 s |
| the two `test_gk_wkb_phase` rewrites | 0.02 s |
| `test_phase_groups`' rewrite | 0.31 s |
| `test_phi_G` | 0.23 s |
| the two fingerprint tests | 0.50 s |

**`black --check`:** clean on all 44 Python files: the 32 changed tracked files, the new
`tk_exact_phase_standin.py` and the eleven scripts.

**Acceptance item 11.** `git diff --stat 261f53eb0 -- ComputeTargets/exact_phase.py Collocation` is empty
(checked at the end). `git diff 261f53eb0 -- ComputeTargets/phase_residual.py` is empty, so `phase_residual_integrand` is
unchanged.

**No Ray, no store, no lock.** Nothing was written outside the worktree except `var/handover-22-scratch/`.

## The review: commands to re-run

```bash
# Q5 (about 9 s)
PYTHONPATH=. ./venv/bin/python docs/handover/t-exact-phase/scripts/q5_controls.py
# Q1-Q3, one cell with its round trip (printed, not written)
PYTHONPATH=. ./venv/bin/python docs/handover/t-exact-phase/scripts/q123_reproduction.py --model QCD --k-index 47
# Q1-Q3, all five shards (rewrites out/q123_*; run the five in parallel), then the summary
PYTHONPATH=. ./venv/bin/python docs/handover/t-exact-phase/scripts/q123_reproduction.py --shard 0 --nshards 5
PYTHONPATH=. ./venv/bin/python docs/handover/t-exact-phase/scripts/q123_summary.py
# M's spline error (about 30 s)
PYTHONPATH=. ./venv/bin/python docs/handover/t-exact-phase/scripts/m_spline_error.py
# Q6 after (compares with out/q6_g_before.json)
PYTHONPATH=. ./venv/bin/python docs/handover/t-exact-phase/scripts/q6_g_unchanged.py --label after
# the new tests
PYTHONPATH=. ./venv/bin/python -m unittest ComputeTargets.tests.test_tk_wkb_phase
```

## Observations not acted on

All of these are in `issues.md`:
1. **$M$'s spline error.** It is $h^4p^4/384$ in the interior and up to $1.2\times10^{-7}$ in end intervals. It is
   probably LambdaCDM's $T$ error against the tight reference ($1.169\times10^{-7}$). A spline of $\ln M$ would be
   about $2\times10^{-10}$. The user decided (b) only.
2. **Option (b) in the top end interval.** At QCD $k$ index 23 it reads $1.95\times10^{-9}$ against the earlier
   $2.0\times10^{-10}$ per $\omega$. It is reported, not changed, on the user's instruction.
3. **The adapter's cache key.** Keying on store id lets a script with reused ids share a solve.
4. **The cost of `test_quadsource_integral`.** The 447 s → 1142 s was load. Run side by side with the dispatch tree,
   it takes 1272 s → 1170 s. One test is 6.2 s → 37.8 s: the seam test, whose rebuilt fixtures now compute the consumer's new columns.
5. **What prompt 23 inherits from the harness edit.** $G$'s `consumer_d` still splines $d\ln M/dz$ itself.
6. **`phase_residual_integrand`** must be kept or moved, bit for bit, when prompt 23 retires `phase_residual.py`.
7. **The records-only `phase=` keyword.** Removed in the orchestrator's review (deviation 4).

## Orchestrator review (2026-12-15)

Nine of nine checks passed. What the orchestrator did itself, beyond reading:
- **The reproduction, own code.** QCD $k = 2.1637\times10^8$ (C2) and LambdaCDM $k$ index 20, each in a fresh
  process: production's stored rows at Part 4's node samples against `Rep` ($1.2\times10^{-14}$ and
  $7.2\times10^{-14}$), and `TkSourceFunctions.T_WKB`/`.dT_WKB_dz` against `consumer_d` at every off-node point
  (QCD $1.60\times10^{-13}$ / $1.32\times10^{-13}$, LambdaCDM $1.35\times10^{-13}$ / $8.3\times10^{-14}$), equal to
  the record's.
- **The re-match by hand,** at all three points of QCD $k$ indices 37 and 49, from the adapter's `read_t` and the
  matching formula written out afresh: $B_j$ and $\delta_j$ equal the stored pieces bit for bit in all six, and $R_a$,
  $H_a$ too. $\delta_j$ formed from the float phase `k * float(cs_tau.delta)` would differ by up to
  $1.44\times10^{-10}$ rad (lowest piece at $k = 3\times10^8$, where $k\,x = 1.9\times10^6$).
- **$\varphi$ by exact arithmetic.** $\Theta$ rebuilt from the stored $\varphi$ and the exact leading term, at 41
  samples of QCD $k = 3\times10^8$, equals the stored $\Theta$ to $2.0\times10^{-16}$ of $|\varphi|$.
- **$G$.** QCD $k$ index 47, pure-WKB and seeded, at a checkout of the dispatch SHA and at the worktree: 21,991
  stored fields identical in `float.hex`.
- **The ten mutations,** re-run in the orchestrator's own scratch copies: each fails its test, for the reason the
  log gives.
- **All eight roots,** at the final tree: the counts of "The suites after".
- **Provenance.** Several outputs named scripts or production files that differ from the committed ones (Q4, the
  Gate and Q6 "before" an earlier `te_common.py`; Q1–Q3 and $M$'s spline a `TkSourceFunctions.py` differing in one
  comment; Q10 "today" an earlier `q10_cost.py`). With deviation 4's removal, which changes
  `TkWKBIntegration.py`, every output was re-run at the final tree; Q6 "before" and Q10 "today" on a checkout of the
  dispatch SHA with the final scripts, and Q10's two arms one after the other on a quiet machine. Every figure was
  reproduced except Q10's timings, which the record now quotes, and Q4's $dT/dz$ (`consumer_d`'s change). Q4's
  control was made $T$'s only, as Q2's is (`q4_summary.py`). The agent's `out/q6_g_rerun_at_dispatch.txt`, which
  named the earlier `te_common.py`, was removed.

## State handed to the next prompt

**Prompt 23** builds $G$ on the same pattern. It can reuse:
- `SegmentedPrimitivePhase`;
- the piece table and its fingerprint test;
- `build_partition`'s `break_points` reading;
- `_match` and `_converted`, `exact_leading_phase` and `reduce_exactly_mod_2pi`;
- the stand-ins in `tk_exact_phase_standin.py`.

It meets the $d\ln M/dz$ spline question for $G$. It must keep `phase_residual_integrand`. `PHASE_SOLVER_LABEL` is
still $T$'s label until it replaces it for both sectors.
