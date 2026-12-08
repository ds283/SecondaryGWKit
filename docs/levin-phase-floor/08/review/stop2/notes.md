# 08 Part C — orchestrator's checks at planned stop 2 (2026-12-02, ~16:15 UTC)

1. **The k0 run** `levin-phase-floor-08-k0-20261202T152705`: `done`, exit 0, 11 of 11, 15:27:05Z–15:59:13Z, stderr empty;
   waited on pid 12749 by one background `kill -0` loop. Parent pass 684 s, h pass 1,031 s (agent's figures).
2. **Re-runs** (`reruns.sh`, `reruns.out`; the census agent's harness, run by me with outputs here; 16:06:04Z–16:10:53Z;
   worktree `status --short --ignored` 0 lines after; the census directory's file count unchanged, 275; nothing written
   outside `review/`). Reader: `scripts/compare_stop2_08.py` (07d's stop-2 comparer, the knot counts in place of the cc
   counts); results `compare_stop2.txt`. 07d's census records grepped read-only from checkpoint `529ed915…`
   (`ck07d_lines.jsonl`).
   - two K0 units at the parent, chosen by me and not the agent's: `h-1e-7-1-14039` and `h-1e-8-3-37323` (21 Levin calls
     each). Each equals 07d's census unit in every Levin call's value and abserr (hex), `converged`, `num_regions`,
     `max_depth`, and in `total` and `total_abserr`; the four knot counts are absent at the parent (None), not 0;
   - one unit where the fix acts, `h-1e-8-0-34019` (it holds K0's one newly unconverged call), run twice at h in fresh
     workers: identical in every call and both totals, and equal to the agent's K0-at-h record of the unit. 8 of its 21
     calls act, 13 are untouched, and the 13 equal 07d's census. Against 07d, 4 group calls move: #1 converged → unconverged
     (abserr `0x1.78a9ed6a1a6adp-107` → `0x1.79720fad1a6adp-107`, 113 regions, depth 11 both; 34 / 24 / 408), #2, #3, #4
     converged both, abserr up by about 0.4–0.6 %.
3. **The predictions** (`census/state/predictions.md`, `aea91290…`, mode 0444): mtime 16:02:55.55Z, after the latest X0
   output (`out/census_projection.json`, 16:01:30Z) and before any census run (none exists). Its six verbatim blocks
   (08 §6 lines 499–509, §9.3.4 746–772, §9.4 807–830, §8 528–529; 07d §6 736–761, §9.4.5 1162–1199) each equal the
   prompt's lines exactly (`predictions_verbatim.txt`, `scripts/check_predictions_verbatim_08.py`). Its part 7 readings
   were read: X10 first, then X1 (untouched iff `num_knot_checks` 0; row clause by calls), then X8 (with each call's list
   SHA-256 against `knots_lists_add.json`); X9's population is trusted Levin leaves over ≥ 1 knot, with re-solved
   floor-limited leaves listed apart. They follow the prompt and the dispatch.
4. **The projection** (agent: 132,046 s central, 148,666 s highest, from K0 at h with X10 and X9 on): my rough check from the
   K0 walls alone (h with `knots_08_s` over parent, 3,856.1 s / 1,988.4 s = 1.939) gives 79,457 × 1.939 = 154,093 s
   (42.8 h). At 07d the same crude check overstated the census by about 13 % (25.5 h against 22.07 h). Within 48 h, but the
   margin is thinner than 07d's. Worst unit ratio 3.75; largest K0 unit wall at h 65.7 s, far below the 300 s budget
   (`projection_sanity.txt`).
5. **Protected files at stop 2** (`checks/protected_stop2_summary.txt`, `checks/extra_stop2.sha256`, 16:06:53–16:07:36Z):
   the 4,458 recorded inputs all OK; the 61,913 further files byte-identical to the before-list (listing `67089a25…` both
   times); no `-wal`/`-shm`. Lock free; registry 132 runs, all finished.
6. **A reporting slip, not a records one:** the agent's report says the quiet unit `h-1e-8-1-14543` has 18 untouched calls,
   "15 of those given a non-empty knot list"; its record (`state/x0c3_units.json`) says 10, which I count from the calls
   (0, 1, 2, 15, 16, 18–22). The record is right; the rule's choice does not depend on it (18 untouched is the unique most).

## The user's ruling at stop 2 (relayed by the laptop orchestrator, 2026-12-02)

The user's words, verbatim: "Yes, please accept these readings and launch the census". X0 (3) is read as the agent has it
(reading 2.2): the quiet unit is `h-1e-8-1-14543`, by calls. The sine-component measurement is not the census agent's; I
arrange it after stop 3 on the user's word (note §C.1), which the laptop says the user accepted with the readings.
