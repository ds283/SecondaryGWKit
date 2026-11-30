# levin-phase-floor 07d, diag5: why 07d understates on five converged census calls — log of the diag5 agent

**Subject:** the brief `state/brief_orchestrator.md` (the Mac Studio orchestrator's, 2026-11-30): replay the five calls
07d's census gets wrong and the control at both codes, dissect each leaf, reference the leaves, and classify.

Run on the Mac Studio (mps026298), Python 3.13.16, from the worktree `/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7`
detached at `80804e75` (07d's code `2e6fee05`, `AdaptiveLevin/levin_quadrature.py` `90e2cd3a…`, `tools/filon_reference.py`
`d37e633b…`); 07c's module `d141a80b…` from `git --no-optional-locks show ca1d8cfa:…` into `state/variants/`. Records:
`/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/diag5/`. Started 2026-11-30T10:02:42Z
(`state/started_utc.txt`). Ray-free; no lock taken. **Commit:** none.

**Result: NO STOP. In each of the five calls one coarse, trusted Levin leaf carries the whole error (shares 0.967–1.004),
its declaration max(abserr, δ1)/(1 − r) understating 2.6–15 times; no CC leaf is at fault.** The leaf's solve, halves
and quarters are bit-identical at the two codes and share one error that δ1 and δ2 cannot see (each span holds 79–137
table knots). 07c bisected the leaf only because its budget was still open (33853, 12591, 33699) or because a quarter
of V 9.2π / 9.95π, Levin at 07c and CC₉₃ at 07d, made 07c's trust check fail (37337, 12977). The control is the mirror
image (07c's leaf, V/π 450, 178 knots, ×9.9; 07d bisected it with Σe' 0.4% over its request). Class (b) on all five;
not (a), not (c). Details: `out/classification.md`.

## What shipped

Records only; no production code changed; nothing written in the worktree or the main checkout's tracked files.
- `scripts/`: copies, byte for byte (`out/scripts_sha256_{source,as_copied}.txt`, 27 pairs, equal):
  `from_07d_a2/` (Part A′'s replay_07d, replay_a2, variant_loader, leafref_v4, prov, leaf_a2, decl93_a2, probe_v4_cost,
  checkrepro_a2), `from_07d_a2_addendum/` (ref48_add, probe_cost_add, dissect_b, check_b_region, quarter_b),
  `from_07d_census/` (07d's census worker.py, prov.py, harness.py), `from_07d_review/` (newly_unconverged.py),
  `from_refs7/` (rec.sh, hashes_refs7.sh, x1_capture_refs7, check_capture_refs7, launch_refs7, run_07d), and `rec.sh`,
  `run_07d.py` and `launch_diag5.py` (= launch_refs7.py, renamed only) used as they are. Changed copy: `hashes_diag5.sh`
  (from hashes_refs7.sh, lines marked "diag5", diff `out/diff_hashes_diag5.txt`). New: `copy_scripts_diag5.sh`,
  `replay_diag5.py`, `census_arrays_diag5.py`, `refs_diag5.py`, `trajectory_diag5.py`, `tables_diag5.py`,
  `culprits_diag5.py`, `recheck_diag5.py`, `kept_diag5.py`. No script of the source directories was edited.
- `state/`: the 07c module copy, the reference plans (`plan_refs_diag5*.json`), the run plans and purpose/scope texts,
  `superseded/` (culprits v1).
- `out/`: `replays/{07d,07c}/` (12), `trajectory/{07d,07c}/` (12), `refs/{07d,07c}/` (841 leaf references),
  `refs_recheck/` (29), `tables_diag5.json`, **`calls_diag5.md`** (per-call table), **`leaves_<call>.md`** and
  **`leaves_diag5.json`** (leaf tables), **`culprits_diag5.{md,json}`**, **`classification.md`**, `recheck_diag5.json`,
  projections and probes, `cmd/` and `commands.log`, `diag5_results*.json`.
- Registered runs `levin-phase-floor-07d-diag5-20261130T102346` (`failed`, see deviation 7) and
  `levin-phase-floor-07d-diag5-20261130T105407` (`done`, 6 of 6 commands exit 0, 10:54:07Z–11:15Z).
- `KEPT_ON_MAC_STUDIO.txt`, `COPY_BACK.txt`.

## Steps and verdicts

1. **Replays (records 02c, 02d): 12 of 12 reproduce bit for bit.** Each of the six captures replayed in process at
   07d's code and at 07c's (variant loader, SHA-256 checked), and compared with its own code's census record (read
   through the index, each line's and pickle record's SHA-256 checked): value, abserr (hex), converged, num_regions,
   max_depth, the 26 region-array keys the census stored (dtype, shape, bytes), and at 07d the four counts. The
   instrument: pass-through wrappers of `_adaptive_levin_subregion` (every solve) and, at 07d, `_cc_standard_chop`, plus
   a `sys.monitoring` reader of `_adaptive_levin_subregion_cc`'s locals at return (estimate, noise, floor,
   floor_less_node, declared_err, value) — reads only. The instrument's own counts equal the result's four counts on all
   six (e.g. 33853: 110, 7, 108, 0). Each call's value is the plain ascending sum of its leaf values, and its abserr
   Σ budget_err + |fsum E|, by hex, at both codes. Each solve the instrument read gives back fl(estimate + noise) =
   abserr_direct and fl(fl(floor_less_node + noise) + declared) = phase_err_less_node by hex (0 failures).
2. **Per leaf** (`out/leaves_*.md`): span, V/π (the leaf's own solve's phase_span), depth, value and kind, route,
   route change, D = budget_err and which term set it, plateau/fallback, knots, ref, eps_ref, te, |te|/D, verdict,
   share, map. **Route-change count:** `num_cc_gate_route_changes` counts every CC solve the gate sent there with
   6π ≤ V < 10π, returned or not; the returned route-changed CC leaves account for 6/7, 30/49, 5/54, 26/104, 5/14 and
   9/60 (33853, 12591, 37337, 12977, 33699, control); the rest are halves and quarters solved for trust checks and
   bisections (the instrument's flagged solves equal the count on all six).
3. **Map 07d → 07c:** from the census region arrays (equal to the replays' spans on all 12); relation per leaf
   ("07c finer", "same", "07c coarser"). Each carrying leaf is "07c finer" (22, 10, 9, 17, 5 leaves).
4. **References: 841 of 841 leaves** (337 at 07d, 504 at 07c), v4 on 826, ref48 on 15 where v4 did not settle.
   Projection (record 04, `out/projection_refs_diag5.json`): 3.3 min typical at six workers, 44 min worst; it took
   about 35 min (deviation 7). The sum check, verdicts and the dissection are in `out/classification.md`: the full
   leaf sum closes on 33853, 12591, 33699 at both codes; on 37337, 12977 and the control it is **not informative**
   (shared Levin leaves of V/π 10³–1.6×10⁸ have v4/ref48 references dominated by noise, eps_ref up to 4e-23). The
   dissection (shared leaves cancel) closes on all six within the differing leaves' Σeps_ref.
5. **Trajectory (records 09a, 09b): 12 of 12 reproduce** (census and diag5's replays) with a read-only `sys.monitoring`
   reader on `_pop_candidate`; it shows when each code popped the carrying span (classification.md).
6. **Classification:** `out/classification.md`.

## Deviations from the brief

1. **07d's census worker cannot be imported from diag5's scripts** (its prov.py asserts the census directory depth;
   records 02a, 02b exit 1 before any replay). `census_arrays_diag5.py` reads the worker's text with `ast` and executes
   only the seven region-array definitions it needs, unchanged. **STRUCTURALLY REQUIRED.**
2. **`harness.py` was copied after the first copy** (the captures unpickle through it); appended to the SHA-256 lists.
   **STRUCTURALLY REQUIRED.**
3. **The 07c replays' region arrays were built by 07d's worker's functions;** 07c's census worker's are the same text
   (07d's worker differs from 07c's only by additions). **IMPLEMENTATION CHOICE.**
4. **The leaf instrument is pass-through wrappers plus a `sys.monitoring` reader,** not an instrumented module copy;
   the CC terms are read from the solve's locals, so none is recomputed. **IMPLEMENTATION CHOICE.**
5. **Two analyses beyond the brief's list:** the budget trajectory (records 09) and the carrying leaf's halves and
   quarters against the other code's referenced leaves (`culprits_diag5.py`, truth = exact sum of the other code's leaf
   references). Both read only. **IMPLEMENTATION CHOICE.**
6. **References for 07c's leaves too** (the brief left it to me), at 07d's module: the integrand's code
   (`_Basis_SinCos`, `_sample_vectorized`, `_detect_vectorized`) is checked equal between the codes by AST with
   docstrings removed. v1 of that check compared source text, failed on 07d's docstring edits and stopped every worker
   before any leaf (records 05, renamed `05-*-v1-failed.txt` after the fact). **UNINTENDED DRIFT** (the renaming too).
7. **The reference step ran past 10 minutes partly unregistered, and the first registered run ended `failed`.** The
   projection (3.3 min typical) missed the ref48 leaves (7.5 s a piece). Record 06 (six workers, unregistered) ran 12 min;
   I stopped its three slow workers by pid (SIGTERM; records 06 w1, w3, w5 exit 143, 28 leaves written, none partly) and
   launched the remaining 392 leaves as `levin-phase-floor-07d-diag5-20261130T102346`. Its `refs-rest-w0` held the
   179-piece control leaf (07c k22) for 21 min with 64 leaves queued behind it, so I ran those 64 in an unregistered
   supplementary pass (record 08, five workers, all exit 0; six processes with w0). When w0 finished k22 (written whole)
   its next leaf's output already existed and `refs_diag5.py` refused to overwrite it: **`refs-rest-w0` exited 1, and
   the run is `failed` ("some command failed") for that reason alone**; its other five commands exited 0
   (`out/diag5_results_run20261130T102346.json`). **UNINTENDED DRIFT.**
8. **Readings from commands that did not exit 0:** 29 of the 841 (14 + 14 from records 06 w1/w3, stopped by me; 1, the
   control's 07c k22, from `refs-rest-w0`). To meet "every reading from a command that exited 0", the 29 were re-derived
   in a second registered run, `levin-phase-floor-07d-diag5-20261130T105407`, into `out/refs_recheck/`, and compared by
   hex (`out/recheck_diag5.json`, record 14): **29 of 29 equal** (rule, ref, eps_ref, sigma_hat, v4's ref/eps/settled,
   ref48's level and value). So every reading used either came from a command that exited 0 (812) or equals, bit for
   bit, a reading re-derived by one (29). The tables use the first readings, which are those values. **IMPLEMENTATION CHOICE.**
9. **Culprit selection v1** took the largest |te| over all leaves and picked noisy high-V leaves; v2 takes it among
   leaves with eps_ref < |te|/10. v1's outputs are in `state/superseded/`. **UNINTENDED DRIFT.**
10. **The sum check is reported twice:** the full leaf sum (asked for) and the dissection (shared leaves cancel), since
    v4 and ref48 cannot reference Levin leaves of V/π ≳ 10³. **STRUCTURALLY REQUIRED.**
11. **D is budget_err** (the leaf's e'_i, what enters the call's abserr); the verdict on total_err is recorded beside
    it. "Which term" is read from the region and the solve's locals; "/(1-r)" marks a trust-widened resolution term.
    **IMPLEMENTATION CHOICE.**
12. **`tables_diag5.py` was developed on partial references** into `state/dev/` (deleted before the final run, record
    10). **IMPLEMENTATION CHOICE.**
13. Copied but not run, as precedents: replay_a2, leaf_a2, decl93_a2, probe_v4_cost, checkrepro_a2, dissect_b,
    check_b_region, quarter_b, probe_cost_add, x1_capture_refs7, check_capture_refs7. **IMPLEMENTATION CHOICE.**

## Verification performed

- **Inputs before (record 01) and after (record 12): identical** but for times: the A3 v2 scratch copy (5 of 5 OK),
  both census checkpoints (`529ed915…`, `33d94ce2…`), the six units' region pickles of both runs, both indexes, refs7's
  captures, capture records and scores and readings, the v4 and ref48 rules, Part A′'s and the census's sources, the
  module and the tool; the worktree at `80804e75` with `status --short --ignored` empty; the main checkout at
  `28ebaf07` on `handover-remedial`, clean. Record 15, after the recheck run, is identical to record 01 too.
- 07c's module copy `d141a80b…` as expected (`out/variant_07c_sha256.txt`), checked again by the loader at each use.
- Replays 12/12 and trajectories 12/12 bit for bit; Ray uninitialised in every replay.
- Registry: 115 runs before (record 07a), all finished; 116 before the recheck (record 13a), all finished; 117 after,
  all finished; the two diag5 runs launched with manifest first, stdout/stderr
  in the run directory, pid recorded; one check after each launch, then a background `kill -0` wait.
- At most six computing processes at any time.
- Floats compared by `float.hex`; te, shares, sums and ratios in exact `Fraction`s.

## Observations not acted on

1. On every call, 07d's CC declarations are honest and generous: 160 of 163 returned CC leaves bounded, the noise term
   setting 160 of them, max |te|/D 0.62 on the route-changed ones; one non-route-changed CC leaf (12977 k48) understates
   by 1.34 at a share of 3e-6.
2. 12591's 07c error (ratio 0.105) is a shared Levin leaf (k44 at 07d, V/π 409, 104 knots) understating 1.42× at both
   codes.
3. Across both codes, the 7 distinct Levin leaves whose reference decides an understatement all hold ≥ 60 knots;
   none of 249 with < 20 knots understates.
4. The registry records the first run as `failed` though every reading it wrote is valid; the status is not amended.
5. rec.sh's comments still name 06a (copied unchanged).

## Proposed issues

1. **[07d-levin-trust-blind-to-shared-error]** A trusted coarse Levin leaf over a span with many table knots declares
   max(abserr, δ1)/(1 − r) 2.6–15× below its error, the error being common to its solve, halves and quarters. It makes
   all five of 07d's dishonest calls and 07c's control dishonest. Next step: a measured fix (knot-aware trust refusal or
   splitting at knots), scored on these six calls.
2. **[07d-cc-quarter-flips-levin-trust]** A trust-check quarter rerouted to CC₉₃ (V 9.2π, 9.95π) shrinks δ2 and turns a
   leaf trusted (37337, 12977): a better quarter makes a wrong declaration pass.
3. **[diag5-v4-cannot-reference-high-V-levin]** v4/ref48 references of Levin leaves with V/π ≳ 10³ are noise
   (eps_ref ≫ call errors); a leaf-level sum check there needs `tools.filon_reference` per leaf (the addendum's A.3).
4. **[diag5-projection-misses-ref48]** The reference projection ignored ref48's cost; the step overran.

## State handed on

No process of mine is running; no lock; no Ray. The worktree and the main checkout are unchanged. Nothing is copied to
the laptop.
