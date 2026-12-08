## Part C §6: the census at 08's code (Mac Studio), the census agent — log to planned stop 2

**Subject:** prompt 08 §6, with §9.3.3, §9.3.4, §9.4 and §8's Part C stops. Mac Studio (`mps026298`), 2026-12-02, by
Part C's census agent. Ray-free, no lock, no store built. Commit: none here.
- **The tree h:** the worktree `SecondaryGWKit-lpf08-2fe8c43`, detached at the dispatch SHA `2fe8c438`; code `51ed6f69`'s
  (`levin_quadrature.py` `b472367d…`, `QuadSourceIntegral.py` `9bf305e2…`). Clean with `--ignored`, no `__pycache__`.
- **The parent:** no worktree. Both of the parent's changed modules are installed in h by `variant_loader.py`:
  `state/variants/levin_quadrature_parent.py` (`90e2cd3a…`) and `state/variants/QuadSourceIntegral_parent.py`
  (`33cb161e…`), each `git show d4056584:…`, byte-identical to 2e6fee05's and 80804e75's (`out/cmd/03`).
- **The "before":** 07d's census `levin-phase-floor-07d-census-20261125T131837`, checkpoint `529ed915…`, read only.

### Done (to stop 2)

| Check | Result | Record |
|---|---|---|
| Harness is 07d's | docs copy, 07d's Mac Studio copy, this copy before changes: 273 files each, list hash `54a3f89f…` | `out/cmd/00` |
| **X0 (1), S0′** | `git diff --stat 2e6fee05 d4056584 -- . ':!docs' ':!prompts'` lists `CLAUDE.md` alone; AST check holds | `out/cmd/01`, `09`; `out/x0/x0a_ast.txt` |
| X0 (1), files loaded | parent workers (15) loaded 101 files of h, none changed parent→h or 80804e75→h; neither of h's two changed modules loaded; both variants the parent's | `out/cmd/24`; `out/x0/x0a_imports.txt` |
| Registry | 131 runs all finished before; 132 at stop 2 | `out/cmd/02`, `21`, `31` |
| Scratch copy | EQUAL to certification, `shasum -c` 5 OK; EQUAL at stop 2 | `out/cmd/04b`–`06`, `29`–`29c` |
| Protected inputs | 07d census 149/149 (ckpt `529ed915…`), 07d K0 5/5, 07d records 99/99, VKDH5 replays 4,294/4,294; 08 measurement, measurement-add, rehearsal hashed; ALL HOLD before and at stop 2, every line equal | `out/cmd/07`, `30`, `30c` |
| X0 (3) rule | `state/x0c3_rule.md` `c458c0c1…`, written 15:21:48Z before the k0 launch | — |
| Smoke (not scored) | `h-1e-8-0-33853` at h, parent, h off: parent whole equal to 07d's; X10 equal on 21/21; #4 = §9.3.5's row; on/off IDENTICAL | `out/cmd/13b`–`19`, `state/smoke/` |
| **k0 run** | `levin-phase-floor-08-k0-20261202T152705`, `done`, 11/11 exit 0, stderr empty, 15:27:05Z–15:59:13Z (parent pass 684 s, h pass 1,031 s) | `out/cmd/22b`, `23`, `out/cmd/k0/`, `out/k0_final_status.json` |
| **X0 (2)** | 100/100 K0 units at the parent equal to 07d's census whole (08's new keys set aside, 0 in 07d's records): 2,110 calls (566 group), 44,573 returned regions; 15 workers' evidence holds | `out/k0/compare_x0b.json` |
| **X0 (3)** | rule reading 2.2 (no K0 unit with a Levin call is untouched in every call: 0 of 97). `h-1e-8-0-33853` (6 acted / 15 untouched of 21) and `h-1e-8-1-14543` (5 acted / 18 untouched of 23, 15 of them given a non-empty list) IDENTICAL on/off; every instrument on every call ON, none OFF | `out/x0c3/compare_instr.json` |
| **X0 (4)** | `h-1e-8-0-33853` twice: IDENTICAL | `out/x0c4/compare_det.json` |
| **X0 (5)** | central 132,046 s (36.7 h), highest margin 148,666 s (41.3 h) < 172,800 s; conditions factor 0.996; 07d's shortfall 0.977 not applied | `out/census_projection.json`, `out/cmd/26` |
| Predictions | `state/predictions.md` `aea91290…`, 0444, 16:02:55Z, after the last X0 output and before any census | `out/cmd/27`, `28` |

**K0 at h, descriptive** (`out/k0/k0_descriptive.json`, `out/cmd/25`):
- X10: 2,110 calls, all given a list, all equal to the readers' by hex; 0 reader errors; 0 reversed; 880 empty lists.
- Acted: group 223/293 (1e-7), 208/273 (1e-8); analytic 165/792, 157/752. Checks 14,270; values 10,643; solves 355,304.
- Untouched 1,357 calls, all equal to 07d's whole; 183 of 753 acted calls equal in the five outputs.
- Instrument consistency: counts equal to the result's on every call; 0 unrecorded; 14,208 returned re-solved leaves, every
  one declares D + |K − Q| by hex; 0 trusted Levin leaves over knots unresolved; 543 returned re-solved leaves are
  floor-limited (`trusted` None, kind "own").
- `converged`: 1 newly unconverged (`h-1e-8-0-34019` group #1, abserr 1.00003 of its request, 34 checks); 0 newly converged.

### Deviations (to stop 2)

1. Harness changes (`out/scripts_diff_at_stop2.txt`, `bb7b0569…`), each marked "prompt 08": `prov.py`, `worker.py`,
   `run_k0.py`, `variant_loader.py`, `run_census.py`. STRUCTURALLY REQUIRED.
2. The parent's two modules run as variants in h; QuadSourceIntegral through a meta-path finder for its one name.
   STRUCTURALLY REQUIRED (the finder: IMPLEMENTATION CHOICE).
3. New scripts: `ast_check_08.py`, `x0a_imports_08.py`, `hash_runs_08.py`, `index_07d_08.py`, `compare_08.py`,
   `select_x0_units_08.py`, `launch_08.py`, `k0_descriptive_08.py`, `census_projection_08.py`, `write_predictions_08.py`,
   `launch_census_08.py`; `knots_add.py` copied byte for byte. IMPLEMENTATION CHOICE.
4. X9's instrument reads `_check_leaf`'s frame locals before each knot interval solve and re-forms K, |K − Q| and D;
   checked bitwise against each returned leaf. IMPLEMENTATION CHOICE.
5. X10 and X9's records are finished after the timed section (`knots_08_s`); the projection counts it. X10 uses
   `call_knots_add` for every call. IMPLEMENTATION CHOICE.
6. X0 (3)'s quiet unit by reading 2.2 of the rule (no K0 unit with a Levin call is untouched in every call).
   STRUCTURALLY REQUIRED. The acts unit `g-1e-8-0-33853` fixed by name. IMPLEMENTATION CHOICE.
7. Smoke runs and stop-2 checks ran in the session through `rec.sh`. The orchestrator's review directory is not hashed.
   IMPLEMENTATION CHOICE.
8. Failed attempts, each re-run: `04`/`05` (zsh did not split `$P`); `14` (07d's SHA check left in `run_k0.py`); `13`
   (numpy int64 in the JSON summary; `state/smoke/h_failed1` kept); `22` (a comment swallowed `purpose=`; nothing
   registered; `state/plan_k0_failed_launch1.json`); `30b` (process substitution under `sh`). UNINTENDED DRIFT.
9. The registry's `git_head` for the k0 run is the main checkout's (`28ebaf07`); the workers' hellos prove h at
   `2fe8c438`. STRUCTURALLY REQUIRED.
10. `predictions.md` adds 07d's §6 and §9.4.5 blocks as reference (X2–X3, X5–X7 are "as 07d's"), and part 7's readings.
    IMPLEMENTATION CHOICE.
11. `launch_census_08.py` and `run_census.py`'s changes are written and not run. `KEPT_ON_MAC_STUDIO.txt` is written at
    the end. IMPLEMENTATION CHOICE.

### State handed on (stop 2)

Nothing running; no lock; no Ray. The census is not launched. Launch command, on the word:
`scripts/launch_census_08.py 132046 148666`.

### The launch (after stop 2)

- **The user's word at stop 2**, relayed by the coordinator: *"Yes, please accept these readings and launch the census"*.
  X0 (3) is read by the rule's reading 2.2 (quiet unit `h-1e-8-1-14543`, compared by calls), as the user's ruling;
  deviation 6 stands as STRUCTURALLY REQUIRED.
- **The §9.3.6 sine-component measurement** is not this agent's: the coordinator arranges it after stop 3, on the user's
  word.
- **Correction to the stop-2 report** (noted by the coordinator): of the quiet unit's 18 untouched calls, **10** were given
  a non-empty knot list (calls 0, 1, 2, 15, 16, 18–22), as `state/x0c3_units.json` records; the "15" in the report was
  `select_x0_units_08.py`'s printed count of all the unit's calls given a non-empty list, acted calls included. The choice
  is unchanged (the rule's first key is the count of untouched calls). The table row above should read "10 of them".
- **A usage-limit interruption** (coordinator's resume at 18:41Z): the last recorded command was `out/cmd/33` (the
  registry, 132 runs all finished) at 16:14:09Z. Checked at 18:42Z: no `levin-phase-floor-08-census-*` run directory, no
  `state/scripts_sha256_at_census_launch.txt` (written first by the launcher), no worker process, the worktree clean. So
  nothing half-done: the launcher had not been run.
- `out/cmd/33b`–`33e`: the registry holds 132 runs, all finished. Then, before the launch:
  - h is at `2fe8c438`, clean with `--ignored`;
  - the two modules (`b472367d…`, `9bf305e2…`), `predictions.md` (`aea91290…`), `rows.json`, `x0c3_rule.md` and
    `knots_add.py` all have their stop-2 SHA-256;
  - the scripts are unchanged since stop 2 (diff `bb7b0569…`);
  - the scratch copy is EQUAL to its certification.
- `out/cmd/34`: `scripts/launch_census_08.py 132046 148666` at 2026-12-02T18:42:19Z.
  - The run is `levin-phase-floor-08-census-20261202T184219`.
  - `sh` pid 30683; driver pid 30688.
  - `run_census.py` `cb3920d7…`; 18,560 units expected.
  - The scripts' SHA-256 at the launch are in `state/scripts_sha256_at_census_launch.txt`.
- `out/cmd/35`: one check, 5 s after the launch.
  - `running`; heartbeat 18:42:19Z, stage "started worker 1e-7-k2_302 (1160 units)".
  - Six workers up; `stderr.log` empty; the worktree's `status --short --ignored` 0 lines.

### The census's end, and the stop checks (on the coordinator's resume)

**The run.** `levin-phase-floor-08-census-20261202T184219` is `done`, exit 0 (`out/cmd/40`).
- 18,560 of 18,560 units, 0 in error, 0 over budget. `stderr.log` is empty.
- Checkpoint: 3,775,913,334 bytes, 18,560 lines, SHA-256 `8817b441…`. 150 files in the run directory
  (`out/census_run_files.sha256`, `out/cmd/45b`), unchanged at the end (`out/cmd/65`).
- Wall 137,200 s (38.1 h), from `created` (2026-12-02T18:42:19Z) to the last heartbeat (2026-12-04T08:48:59Z).
  - 1.039 of the central projection; 0.923 of the highest margin; 1.727× 07d's census.
- The user's word at stop 3, relayed: *"Yes, please go ahead with your proposed six steps"*.

**In the order the dispatch set:**
1. **X10** (`out/stop3/x10.json`, `out/cmd/46`): **holds**.
   - All 289,482 calls were given a list, and every list equals the readers' by hex.
   - 0 reader errors, 0 reversed spans, 0 calls without a record; 126,976 lists were empty (analytic only).
2. **X1** (`out/stop3/compare_census_calls.json`, `.calls.jsonl`; `out/cmd/47`): **holds**.
   - 194,859 untouched calls, all equal to 07d's in the five outputs and whole.
   - 5,242 untouched rows (812 of them with Levin calls), all equal in both totals.
   - Four untouched rows differ whole only in the harness's own diagnostics (`route_07a_post_unit.n_solves`;
     `analytic_06h.parent_counterfactual.value`): `h-1e-*-2-21699` and `h-1e-*-3-877`.
3. **X8** (`out/stop3/x8.json`, `out/cmd/48b`): **holds**.
   - 4,294 files equal to their list.
   - 4,293 scored (4,278 distinct census calls), all equal in the five outputs, the three mapped counts, `knots_supplied`
     and the list's SHA-256 (against `knots_lists_add.json` and the record's own).
   - `R:r31` is not a census call and was not scored. 1,323 of the scored records are acted.

### X1–X10 scored (on the user's word)

`state/predictions.md` is unchanged (`aea91290…`, `out/cmd/66`). The summary is `out/scores/summary.json` (`out/cmd/55b`).

| Prediction | Verdict | Numbers |
|---|---|---|
| **X1** | holds | 194,859 untouched calls (67.3%): 97,372 at 1e-7 (88,187 analytic, 9,185 group) and 97,487 at 1e-8 (88,181, 9,306), all equal in the five. 5,242 untouched rows (2,617 + 2,625), all totals equal. 0 calls lack counts |
| **X2** | holds | 0 Levin leaves listed; window leaves 1,682 (analytic, 1e-7) and 526 (group, each rtol), as at 07d |
| **X3** | holds | 30,205 calls scored, 0 violations; 784 set aside (`zero_rate`, no sign change), as at 07d |
| **X4** | holds | 07b's U4: V4 33/33 honest; Part A 143 honest and 6 not scored (as at 07d); 07a's rows 8/8. R2-28 is honest here (07d 1.10). 07c Part A: R4 59 honest + 1 unconverged (`c-1e-8-3-13490-2`, 0.0035), R5 60/60, R2-28 2/2. Part A″'s set: 492 scored (`R:r31` not a census call), 491 honest + 1 unconverged (07d's census on the same calls: 479 / 12 dishonest / 1). Largest honest ratio 0.888. Carriers: R2-28 0.000132 and 0.000133; `R:a:W2-0-12977-5` 0.00033 and 0.00215; refs7's seven at both rtols 9.9e-7 to 0.00072; (Rb) `h-1e-*-2-21710` #3 6.36e-5 — each as §9.3.4 predicted |
| **X5** | holds | 0 node-partition sums on gated solves, 0 CC regions with a Levin half, 0 guarded regions; 16,340 forced solves took the node-partition sum (07d 16,340) |
| **X6** | holds | 24/24 honest and converged; ratios 1.64e-6 to 0.00137 (07d 1.81e-5 to 0.964) |
| **X7** | holds | 2,484/2,484 pairs r_g ≤ 1, 0 unpaired; largest 0.110 (07d 0.433); `3-14501` 0.00051, `3-35006` 0.00054; 3 pairs with an unconverged member |
| **X8** | holds | as above |
| **X9** | holds | Population 1,520,517 returned trusted Levin leaves over ≥ 1 knot; every one passes. By kind and band: group 1–4 341,235 (quarters), 5–19 724,287, 20–59 268,317, 60+ 141,079 (knots); analytic J 1–4 16,904 / 5–19 6,208; analytic Y 1–4 16,579 / 5–19 5,908. V/π: all ≥ 10 (group 10–20 489,548, 20–60 303,653, 60–200 224,871, 200+ 456,846). 0 calls without a list, 0 reversed spans. Outside the population: 76,867 re-solved leaves returned floor-limited (`trusted` None, kind `own`; group 70,472, J 3,126, Y 3,269) |
| **X10** | holds | as above |

#### Descriptive (not scored)
- **Acted calls** (`num_knot_checks` > 0):
  - group 28,140 / 37,325 (1e-7) and 28,019 / 37,325 (1e-8);
  - analytic J 9,663 / 53,708 and 9,667; analytic Y 9,566 / 53,708 and 9,568.
- **Checks / values / solves:**
  - group 774,120 / 594,488 / 19,944,893 (1e-7) and 775,624 / 595,216 / 20,003,139 (1e-8);
  - J 13,116 / 3,160 / 60,614 and 13,122 / 3,160 / 60,628;
  - Y 12,876 / 3,011 / 58,975 and 12,880 / 3,011 / 58,985.
- **Share of a call's abserr declared by its re-solved leaves:** group median 0.958 / 0.915 (1e-7 / 1e-8);
  analytic median 0.004–0.005. 3 group calls have a re-solved leaf without a declared resolution, so their share is
  NaN; they are counted apart.
- **`converged` against 07d's:**
  - 7 newly unconverged, all 1e-8 group calls, abserr/request 1.00003–1.0047 (listed in `out/stop3/newly_unconverged.md`).
  - 3 newly converged (`h-1e-8-1-10926` #6, `h-1e-8-0-12720` #4, `h-1e-8-3-38017` #4).
  - Unconverged under both: 1 + 12.
- **Values moved past the sum** of the two codes' abserrs: 55 group calls (18 at 1e-7, 37 at 1e-8), all converged
  under both, move/sum 1.001–8.25. Listed with identity in `out/scores/values_past_the_sum.md`.
- **Analytic acted calls with abserr bit-identical to 07d's:** 35,801 (J 17,983, Y 17,818); 25,174 of them have an
  equal value too.
  - 49,179 re-solved leaves; per call, the largest |K−Q|/D has median 1.14, p90 39, max 1.4e5.
  - 513 calls have |K−Q| = 0 on every leaf. Not attributed.
- **abserr against 07d's:** untouched 1.0; analytic acted median 1.0, max 1.41; group acted median 1.006–1.007,
  p99 2.6–2.7, min 0.235, max 22.5.
- **Row totals:**
  - 13,161 rows differ; their move over 07d's `total_abserr` has median 8.3e-5, p99 0.148 and max 2.87, and 4 rows
    move by more than it;
  - `total_converged` changes: 3 false→true, 6 true→false;
  - rows with a leaf at depth 20: 0 at 1e-7 and 1 at 1e-8, as at 07d.
- **Regions:** analytic 1.000; group 1.0008 (1e-7) and 1.0029 (1e-8); all 1.0011.
- **Unit wall over 07d's:** 2.12 (1e-7) and 2.05 (1e-8). Largest unit 88.7 s; 0 units over budget.
- Referenced sine-component calls given knots in Part A″'s set: 40, all honest, the largest ratio 0.562
  (`out/scores/x4_sine_component_referenced.txt`).

#### Deviations since the launch (numbered on from 11)
12. **Failed or replaced attempts, each re-run.** UNINTENDED DRIFT.
    - `out/cmd/30b`: process substitution under `sh`; re-run as `30c`.
    - `48`: `score_x8_08.py` stopped on `R:r31`, whose census name has no `|`; patched to list it, re-run as `48b`.
    - `52c`: `score_x4_partA2_08.py`, the same; re-run as `52d`.
    - `49`: its markdown table kept 07d's column names. Re-run as `49b`; the first outputs were replaced, and their
      SHA-256 are in `out/cmd/49`.
    - `55`: the share quantiles were taken over NaNs. Re-run as `55b`; the first summary is kept as
      `out/scores/summary_first.json`.
13. **X4 (c)** is Part A's scored set as Part A″ scored it (`score_x4_partA2_08.py`, new). It covers (Rt), (Ra), table
    7's regression sets, the carriers on refs7's references, and (Rb); it replaces 07d's `score_refs_rtra`. `R:r31` is
    not a census call: 492 scored. IMPLEMENTATION CHOICE.
14. **X8 and X4 set `R:r31` aside** (R31's rehearsal row), as 07d's deviation 15 did. IMPLEMENTATION CHOICE.
15. **X9's reading:**
    - V/π is read from the 07a record of the leaf's own solve, matched by span; the bands are <10, 10–20, 20–60,
      60–200 and 200+.
    - The population is trusted leaves only; floor-limited re-solved leaves are listed apart.

    IMPLEMENTATION CHOICE.
16. **Scorers.**
    - Copied from 07d's and changed where marked "prompt 08": `stop3_08.py` (labels relabelled), `score_08.py` (`r08`
      added), `score_v4_08.py`, `score_refs_08.py`, `score_refs_partA_08.py`, `xcheck_08.py`.
    - New: `x10_08.py`, `score_x8_08.py`, `score_x4_partA2_08.py`, `summarise_08.py` (07d's Z blocks verbatim; in
      their keys `07c`/`07b` read 07d/07c), `kept_list_08.py`.

    IMPLEMENTATION CHOICE.
17. **The stop checks and the scoring ran in the session through `rec.sh`**, not as registered runs. The longest (X1's
    comparison) took 2.6 minutes. IMPLEMENTATION CHOICE.

#### Verification (final)
- **The scratch copy:** EQUAL to its certification and to its before-hash after the census and at the end; `shasum -c`
  gives 5 OK.
- **Protected inputs:** 65,518 lines EQUAL before, at stop 2, after the census and at the end.
- **The scripts:** all 277 equal their SHA-256 at the launch.
- **The trees:** h is at `2fe8c438`, clean with `--ignored`, no `__pycache__`. The main checkout is at `28ebaf07`, clean.
- **The registry:** 133 runs, all finished. No lock was taken; no Ray process.

#### State handed on
- Nothing is running. Both registered runs are `done`.
- `KEPT_ON_MAC_STUDIO.txt` (`320c6310…`) lists the run directories, the pickles and the large files.
- No commit, no push. References and the sine-component measurement are the coordinator's.
