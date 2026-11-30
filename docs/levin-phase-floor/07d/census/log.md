## Part C §6: the census at 07d's code (Mac Studio), the census agent

**Subject:** prompt 07d §6, as amended by §9.4 (§9.4.4, §9.4.5, §9.4.7). The census is re-run at the code commit `2e6fee05`
(variant V93T10: ${\rm CC}_{4N-3}$ returned with $|{\rm CC}_{8N-7}-{\rm CC}_{4N-3}|$ plus a noise term, the gate at
$10\pi$), with 07c's census as the "before". Mac Studio (`mps026298`), 2026-11-25 to 2026-11-26, by Part C's census agent.
Ray-free, no lock, no store built. The sections below are in the order the work was done; each stop's section is kept as written then.
- **The tree h:** the worktree `SecondaryGWKit-lpf07d-80804e7`, detached at Part C's dispatch SHA `80804e75`.
  - Its code is `2e6fee05`'s: `AdaptiveLevin/levin_quadrature.py` `90e2cd3a…` (`git diff --stat 2e6fee05 80804e75 -- .
    ':!docs' ':!prompts'` is empty; `out/cmd/01`).
  - Clean with `--ignored`, no `__pycache__` (`out/cmd/01`, `20`). The main checkout is at `28ebaf07`, clean.
- **The parent:** no parent worktree. Z0's K0 run at the parent runs in h with the parent's module installed by
  `variant_loader.py`: `state/variants/levin_quadrature_parent.py`, `git show ca1d8cfa`, `d141a80b…`, blob `0c4d1b30`, the
  same as 07c's code commit `67b5af74` and 07c's census tree `cc3368ce`, and 07c's census workers' module (`out/cmd/03`).
- **The "before":** 07c's census `levin-phase-floor-07c-census-20261119T201419`, checkpoint `33d94ce2…`, read only.
- **The store:** 06's certified scratch copy of A3 v2, read only.

**Commit:** none here. The orchestrator commits these records from the laptop as `docs/levin-phase-floor/07d/census/`.

**The user's rulings, relayed by the coordinator:**
- At stop 2: *"Yes, accept the Z0(3) reading and launch the census"*.
- At the census's end: *"Yes, go ahead with Z1 and Z8, then scoring"*.

**Result:**
- **Gate Z0 holds**, all five clauses. Clause (3) holds on the reading the user accepted (deviation 4).
- **The projection** was 81,345 s central and 86,663 s at its highest margin, within 48 h.
- **The census** is `levin-phase-floor-07d-census-20261125T131837`, `done`:
  - 18,560 of 18,560 units, 0 in error, 0 over budget;
  - wall 79,457 s (22.07 h), 0.977 of the central projection;
  - 1.844× 07c's census; §9.4.4's central figure was about 28 h.
- **The stop checks pass:**
  - Z1: all 67,497 untouched calls (`num_cc_solves` 0) equal 07c's in the five outputs;
  - Z8: all 4,219 census records of V93T10's replays (4,204 distinct calls) equal the census.
- **Z1–Z8 all hold.** Z4 holds with R2-28 converged and dishonest at 1.1001 of its abserr at both rtols, as §9.4.5
  predicted. `R:a:W2-0-12977-5` is honest at 0.04976 (predicted 0.0498).
- **`converged` against 07c's census:** 10 group calls newly unconverged (1 at 1e-7, 9 at 1e-8), each listed with its
  abserr against its request and its four counts; 172 group calls newly converged. Unconverged calls fall from 178 to 16.
- **Read only and unchanged** before, at stop 2, after the census and at the end:
  - the scratch copy;
  - 07c's census, K0 runs and records;
  - the V93T10 replays;
  - 07d's Part A, Part A′ and rehearsal records.

### What shipped

No code. The records are in `var/levin-phase-floor-07d/census/`.
- **`scripts/`:** 07c's census harness (251 files, byte-identical to 07c's Mac Studio copy), changed where marked
  "prompt 07d". The diffs against 07c's copy are:
  - `out/scripts_diff_before_k0.txt`;
  - `out/scripts_diff_at_stop2.txt`;
  - `out/scripts_diff_at_end.txt` (`22edab56…`).
  - **Changed:**
    - `prov.py`;
    - `worker.py`: the four counts on every call; the 07d tree evidence; `SIX_07A`;
    - `run_k0.py`;
    - `run_census.py` (its docstring only).
  - **New:**
    - Z0: `ast_check_07d.py`, `z0a_imports_07d.py`, `hash_runs_07d.py`, `index_07c_07d.py`, `compare_07d.py`,
      `select_quiet_07d.py`, `quiet_calls_07d.py`, `select_z0_units_07d.py`, `launch_07d.py`,
      `census_projection_07d.py`;
    - the predictions: `write_predictions_07d.py`;
    - the census: `launch_census_07d.py`;
    - the stop checks: `score_z8_07d.py`, `stop3_07d.py`;
    - the scoring: `score_07d.py`, `score_v4_07d.py`, `score_refs_07d.py`, `score_refs_partA_07d.py`,
      `score_refs_rtra_07d.py`, `xcheck_07d.py`, `summarise_07d.py`;
    - the records: `kept_list_07d.py`.
- **`state/`:**
  - `predictions.md` (`4a79e565…`, 0444);
  - the parent module `variants/levin_quadrature_parent.py`;
  - `rows.json`;
  - `index_07c.json`;
  - the K0, Z0 (3)/(4) and smoke runs;
  - `score_07d_units.json`;
  - `scripts_sha256_at_census_launch.txt`.
- **`out/`:** every command and its output (`out/cmd/`, `out/commands.log`), with:
  - Z0's outputs;
  - `census_projection.json`;
  - `stop3/` (Z1, Z8, the descriptive stop list);
  - `scores/` (Z4, Z6, `summary.json`);
  - `xcheck/` (Z7);
  - the hash lists.
- **Two registered runs, `done`:**
  - `levin-phase-floor-07d-k0-20261125T100420`, 11/11;
  - `levin-phase-floor-07d-census-20261125T131837`, 18,560/18,560.

### Done so far (to the k0 launch)

| Check | Result | Record |
|---|---|---|
| The harness is 07c's | the tree's `docs/levin-phase-floor/07c/census/scripts/`, 07c's Mac Studio copy and this copy before any change: 251 files each, `diff -r` rc 0, list hash `05ead1aa…` for all three | `out/cmd/00` |
| **Z0 (1), S0′** | `git diff --stat 67b5af74 ca1d8cfa -- . ':!docs' ':!prompts'` lists `CLAUDE.md` alone (12 lines). `levin_quadrature.py` at `ca1d8cfa` = `67b5af74` = `cc3368ce` (`d141a80b…`). The AST check holds: the 15 files differing between 07c's census tree `cc3368ce` and h are the module, 13 test modules and `CLAUDE.md` | `out/cmd/01`, `09`; `out/z0/z0a_ast.txt` |
| The registry | 112 runs, all finished; nothing running or stale | `out/cmd/02`, `21` |
| The scratch copy | EQUAL to its certification; `shasum -c` against 06e's after-hashes: 5 OK; no `-wal`/`-shm` | `out/cmd/04`–`06` |
| 07c's census, K0 and records; Part A′'s V93T10 replays | census run dir 149 of 149 files equal to 07c's KEPT list, checkpoint `33d94ce2…` EQUAL, 16 pickles; K0 run dir 5 of 5; 07c's working records 95 of 95 kept files equal (`out/stop3/compare_census_calls.calls.jsonl` among them); V93T10's replays 4,220 of 4,220 equal to `KEPT_REPLAYS_ON_MAC_STUDIO/V93T10.txt`, none unlisted. 07d's measurement (37,742 files), measurement-a2 (42,920) and rehearsal (3,369) hashed for before/after | `out/cmd/07`; `out/runs_hashed_before.txt` |
| The 07d census path | `var/levin-phase-floor-07d/census/` did not exist before this agent made it | (shell, before `out/` existed) |
| rows.json | copied from 07c's `state/rows.json`, `aa523d28…`, read only | `out/cmd/08` |
| The index of 07c's checkpoint | 18,560 units, all `done` | `out/cmd/10`; `state/index_07c.json` |
| Smoke (not scored) | `h-1e-7-0-12851` at h, at the parent and at h with the instruments off. The parent's record equals 07c's census whole (four new keys set aside). At h the change acts in all 21 calls; call #20 (`d:h-1e-7-0-12851|a20`) is `0x1.a32bb1c43505ep-39`, abserr `0x1.9e1a8b9a9eda6p-76`, 7 regions, depth 3, converged, as Part B's review table; on/off IDENTICAL; the K0 import check holds on the parent smoke. Unit wall at h 19.7 s against 6.2 s at the parent and 5.79 s in 07c's census | `out/cmd/13`–`19` |

**The k0 run** (Z0 (2)–(4) and the projection's input) is `levin-phase-floor-07d-k0-20261125T100420`, launched
2026-11-25T10:04:20Z: `sh` pid 80345, driver pid 80350; 11 commands (`out/cmd/22`, `23`).

### Deviations from the prompt (so far)

1. **The harness changes** (`out/scripts_diff_before_k0.txt`), each marked "prompt 07d": `prov.py` (the tree, the
   parent's module, 07c's census and K0 runs, Part A′'s V93T10 replays); `worker.py` (the four counts on every call,
   None where the module has none; the 07d tree evidence; `SIX_07A` reads `CC_GATE_PHASE_VARIATION` where the module has
   it, `SIX_PI` where not); `run_k0.py` (the parent variant 07d's); `run_census.py` (its docstring only).
   STRUCTURALLY REQUIRED.
2. **The parent ran as a variant from `state/variants/` in h**, as the dispatch directs. STRUCTURALLY REQUIRED.
3. **New scripts:** `ast_check_07d.py`, `z0a_imports_07d.py`, `hash_runs_07d.py`, `index_07c_07d.py`, `compare_07d.py`,
   `select_quiet_07d.py`, `quiet_calls_07d.py`, `select_z0_units_07d.py`, `launch_07d.py`. IMPLEMENTATION CHOICE.
4. **Z0 (3)'s unit "where the change does not act" cannot be a unit untouched in every call.** 07d acts in a call iff it
   makes a Clenshaw–Curtis solve. Read from 07c's records:
   - 368 of the 2,110 K0 calls are predicted untouched, and no K0 unit is untouched in every call;
   - no unit of 07c's census passes even the necessary pre-filter in every Levin call (`out/cmd/11`: 0 candidates of
     18,560; `out/cmd/12`: the best units pass 20 of 23 calls; 4,430 units have no Levin call).

   So `select_z0_units_07d.py`'s rule, fixed before the run, takes a unit untouched in every call if K0 at h has one, and
   otherwise the K0 unit with the most untouched calls; clause 3 is then read on that unit whole and on its untouched
   calls. STRUCTURALLY REQUIRED.
5. **Z0 (3)/(4)'s unit where the change acts** is `h-1e-7-0-12851`, fixed by name: it holds `d:h-1e-7-0-12851|a20`, a
   route-changed call of Part B's review, and is the cheapest unit holding one of the four review calls at 07c (5.79 s).
   IMPLEMENTATION CHOICE.
6. **Smoke runs ran in the session** (`state/smoke/`, `out/cmd/13`–`19`), not scored; `13` and `14` ran concurrently (two
   workers). IMPLEMENTATION CHOICE.
7. **07d's rehearsal records were hashed** with Part A's and Part A′'s for before/after, though the rehearsal agent was
   still writing there (3,360 files at 09:52, 3,369 at the hash). A difference there is reported, not a verdict.
   IMPLEMENTATION CHOICE.

### Gate Z0 and the predictions (at planned stop 2)

**The k0 run** `levin-phase-floor-07d-k0-20261125T100420` is `done`: 11 of 11 commands, exit 0, `stderr.log` empty,
10:04:20Z to 10:27:22Z (the parent pass 488 s, the pass at h 707 s, six workers each). Its outputs are under `out/k0/`,
`out/z0c3/`, `out/z0c4/` and `out/cmd/k0/`.

| Clause | Verdict | The numbers it was scored on |
|---|---|---|
| **Z0 (1)** the parent's code is 07c's (S0′) | **holds** | S0′ lists `CLAUDE.md` alone (`out/cmd/01`, `09`). The K0 workers at the parent loaded 101 files of h, none differing between `ca1d8cfa` and h or between 07c's census tree `cc3368ce` and h; h's own `levin_quadrature.py` was not loaded; the variant was the parent's `d141a80b…` (`out/z0/z0a_imports.txt`, `out/cmd/24`) |
| **Z0 (2)** the harness reproduces 07c's census at the parent | **holds** | 100 of 100 K0 units bit-identical to 07c's census: 2,110 calls (566 group), 51,687 returned regions. Only the four new count keys were set aside (None at the parent on every call; 0 of them in 07c's records); 15 workers' evidence all holds, module `d141a80b…` (`out/k0/compare_z0b.json`) |
| **Z0 (3)** the instrument changes nothing | **holds** (reading of deviation 4, provisional) | `h-1e-7-0-12851` (the change acts in all 21 calls; 7 calls route-changed by 07a's tally) and `h-1e-7-2-1634` (23 calls: the change acts in its 3 group calls, #0–#2, and not in its 20 analytic calls, #3–#22, `num_cc_solves` 0) are IDENTICAL with the instruments on and off, whole; so each of the 20 untouched calls is identical too. The four counts are equal in both runs. 07a's, 07b's and 07c's instruments on every call of the run ON (07c's counts equal the result's), on none of the run OFF (`out/z0c3/compare_instr.json`) |
| **Z0 (4)** the new code is deterministic | **holds** | `h-1e-7-0-12851`, run twice in two fresh workers, identical on every key (`out/z0c4/compare_det.json`) |
| **Z0 (5)** the projection within 48 h | **holds** | Central 81,345 s (22.6 h; schedule model, ρ by rtol and the 720). Highest margin 86,663 s (24.1 h; overhead scaled, bootstrap 97.5th percentile). No unit projected over 300 s (largest K0 unit wall at h 50.9 s; largest unit ratio 2.77). 07c's shortfall 0.995 is below 1 and not applied. Conditions factor 1.004 (`out/census_projection.json`) |

**The projection's basis** (`scripts/census_projection_07d.py`, `out/cmd/25`):
- A unit's time t is `wall_s` plus its post-section records (07b's definition). Over the 100 K0 units: 07c's census
  1,516.2 s, K0 at the parent 1,522.1 s, K0 at h 2,917.2 s.
  - h over the parent: 1.917. h over 07c's census: 1.924.
  - On `wall_s` alone: h over 07c's census 2.133, the parent over 07c's census 1.000.
- **The conditions factor** (K0 at the parent over 07c's census, the same units, the same code) is 1.004 overall (1e-7
  0.988, 1e-8 1.023). Corrected for it, the central figure is 81,029 s. The verdict reads the uncorrected figures.
- ρ by class (rtol, in the 720): 1e-7 1.84 / 1.77, 1e-8 2.05 / 2.02. The machine load average was 6–13 during the K0
  run; the parent pass and the pass at h ran one after the other under it.
- §9.4.4's central figure was about 28 h (2.32× on Part A′'s 4,220 calls). The census-weighted K0 figure is lower
  because the post-section records and the rebuild do not scale.

**Descriptive, from K0 at h** (`out/k0/compare_k0_h_calls.json`, `.calls.jsonl`; not a prediction):

| rtol, kind | calls | acted (`num_cc_solves` > 0) | CC solves | calls with a route change / route changes | calls with the noise set / noise-set solves | resampled | acted calls equal to 07c in the five | regions h / 07c |
|---|---|---|---|---|---|---|---|---|
| 1e-7 analytic | 792 | 606 | 4,129 | 550 / 879 | 248 / 322 | 0 | 241 | 8,063 / 8,284 |
| 1e-7 group | 293 | 287 | 58,014 | 271 / 9,942 | 287 / 52,948 | 0 | 0 | 13,618 / 16,722 |
| 1e-8 analytic | 752 | 580 | 4,771 | 536 / 841 | 239 / 323 | 0 | 219 | 8,665 / 8,914 |
| 1e-8 group | 273 | 269 | 63,460 | 253 / 9,507 | 269 / 57,188 | 0 | 0 | 14,227 / 17,767 |
| **all** | **2,110** | **1,742** | **130,374** | **1,610 / 21,169** | **1,043 / 110,781** | **0** | **460** | **44,573 / 51,687 (0.862)** |

- **Untouched calls:** 368, the same count the prediction from 07c's records gave. All 368 equal 07c's in Z1's five
  outputs. Each whole record differs from 07c's in exactly two paths, `route_07a.min_margin_6pi_same.margin` (`.hex`,
  `.repr`). That is 07a's diagnostic, whose margin is now taken from the gate's threshold ($10\pi$, `SIX_07A`); it is not
  a call output.
- **`converged` against 07c's:** none newly unconverged. 8 group calls newly converged, in 5 units:
  - `h-1e-7-1-37614` #2, #3;
  - `h-1e-7-2-35010` #4;
  - `h-1e-7-3-34738` #2, #3;
  - `h-1e-8-0-13772` #1;
  - `h-1e-8-0-38451` #2, #3.

  Each has 121–625 CC solves. Unconverged K0 calls: 07c 8, h 0.
- **Units:** 3 K0 units have no Levin call. No unit with a Levin call is untouched in every call.

**The predictions:** `state/predictions.md`, SHA-256 `4a79e565b7f491f58d21bb46395e88464330daa31197667bd669f00bcb16778c`, mode
0444, mtime 2026-11-25T10:30:34.442466Z (`out/cmd/26`, `27`). It was written after the last Z0 output (10:27:21Z) and
before any census run.
- Parts 1–4 are the prompt's text, copied unchanged by line range and checked as substrings of the prompt and the file:
  - §6's predictions and descriptive items, lines 736–761;
  - §9.4.5, lines 1162–1199, with the review table;
  - §9.4.7, lines 1236–1240;
  - §8's Part C stops, lines 782–786.
- Part 5 is this agent's reading of each rule, labelled as such. Part 6 states Z0 and the projection as they stood.

**Provenance of the k0 run.** The registry's manifest records `git_head` `28ebaf07` (`git_dirty` false), the main
checkout's HEAD, because the driver's cwd is under `var/` in the main checkout. 07c's k0 run and the rehearsal's replay
carry the same. The tree the computation ran in is recorded by the workers:
- each of the 36 worker hellos (`state/k0/*/*/emit.jsonl`, `state/z0c3/*/*/emit.jsonl`, `state/z0c4/*/*/emit.jsonl`)
  records `head` = `expected_sha` = `80804e750add…`, `status_short` empty and `all_in_tree` true;
- the module is `90e2cd3a…` (`CC_GATE_PHASE_VARIATION` 31.4159…) at h and `d141a80b…` at the parent;
- compare_07d.py checks this on every worker (`worker_evidence_all_hold` true in `out/k0/compare_z0b.json`,
  `out/k0/compare_k0_h_calls.json`, `out/z0c3/compare_instr.json` and `out/z0c4/compare_det.json`);
- every compare and select output's header records h's HEAD `80804e75`, clean.

`out/cmd/28` lists the manifest's fields and the hellos.

**Read only and unchanged at stop 2:**
- The scratch copy is EQUAL to its before-hash and its certification (`out/cmd/29`–`29c`).
- 07c's census, K0 runs and records, the V93T10 replays and 07d's measurement, measurement-a2 and rehearsal records all
  hold, EQUAL before and at stop 2. The rehearsal records also did not change (`out/cmd/30`, `30b`).
- h is clean with `--ignored`, with no `__pycache__`. The main checkout is at `28ebaf07`, clean.
- The registry holds 113 runs, all finished (`out/cmd/31`).
- Disk: 110 GB free.

**Scripts at stop 2:** `out/scripts_diff_at_stop2.txt` (`6ef1d681…`, `out/cmd/32b`), against 07c's copy.
`launch_census_07d.py` is written and not run.

### Deviations (continued from 7)

8. **`census_projection_07d.py`** is 07c's model re-based on 07c's census. 07c's own shortfall (0.995) is below 1. It is
   reported and applied as max(1, it), so it never shrinks the figure. The conditions factor and the corrected central
   figure are added, as the coordinator asked. IMPLEMENTATION CHOICE.
9. **07a's route tally reads the gate's threshold** (deviation 1's `SIX_07A`). So on untouched calls the harness's own
   diagnostic `route_07a.min_margin_6pi_same.margin` differs from 07c's, and only that. It is reported under Z1 as
   descriptive, not as a call output. STRUCTURALLY REQUIRED (the module has no `SIX_PI`; the dispatch directs the read).
10. **`predictions.md` is copied by line range**, each range checked against its first and last lines (07c copied by
    opening and closing strings), and adds §9.4.7's and §8's Part C blocks and parts 5–6. IMPLEMENTATION CHOICE.
11. **The registry's `git_head` for the k0 run is the main checkout's (`28ebaf07`), not h's.** runregistrykit takes the
    head of the driver's cwd, which is under the main checkout's `var/`. The workers' hello evidence proves h at
    `80804e75`. STRUCTURALLY REQUIRED (the registry has no field for another tree; the records must live in `var/`).
12. **Stop 2's checks ran in the session through `rec.sh`**, not as registered runs. The longest (the hashes) took about
    1 minute. IMPLEMENTATION CHOICE.
13. **`KEPT_ON_MAC_STUDIO.txt` is not yet written.** It is written at the end, over the census's records too.
    IMPLEMENTATION CHOICE.

### Observations not acted on (so far)

1. **The change acts in 1,742 of 2,110 K0 calls (83%)**, and in every K0 unit that has a Levin call. On group calls it
   acts in 556 of 566, with 52–57 thousand noise-set solves at each rtol. No acted group call equals 07c's in Z1's five
   outputs.
2. **The noise term sets the declaration on most group Clenshaw–Curtis solves.** On group calls it sets 110,136 of
   121,474 CC solves (91%); on analytic calls 645 of 8,900 (7%).
3. **`num_cc_resampled` is 0 on every K0 call**, as R33's replay found.

### State handed on (at stop 2)

- **Nothing is running.** The k0 run is `done`. No lock was taken.
- **The census is not launched.** It waits on the user's word, and on the user's ruling on deviation 4 (Z0 (3)'s quiet
  unit). The launch command: `scripts/launch_census_07d.py 81345 86663`.

### The launch (after stop 2)

- **The user's word at stop 2**, relayed by the coordinator: *"Yes, accept the Z0(3) reading and launch the census"*.
- **Deviation 4 is accepted** (STRUCTURALLY REQUIRED). Z0 (3)'s quiet unit is `h-1e-7-2-1634`, the K0 unit with the most
  untouched calls (20 of 23), because no unit in 07c's census is untouched in every Levin call.
- `out/cmd/33`: the registry before the launch holds 113 runs, all finished.
- `out/cmd/34`: `scripts/launch_census_07d.py 81345 86663` at 2026-11-25T13:18:37Z.
  - The run is `levin-phase-floor-07d-census-20261125T131837`; `sh` pid 80378; driver pid 80383.
  - `run_census.py` `ecc4ac66…`; the module `90e2cd3a…`, no variant; 18,560 units expected.
  - The scripts' SHA-256 at the launch are in `state/scripts_sha256_at_census_launch.txt`.
- `out/cmd/35`: one check, 4 s after the launch.
  - `state` is running; pid 80383; heartbeat 2026-11-25T13:18:37Z, stage "started worker 1e-7-k2_302 (1160 units)".
  - Six 1e-7 workers have started (pids 80387–80392); `stderr.log` is empty.
  - No checkpoint line yet.
  - The worktree's `status --short --ignored` has 0 lines.

### The census's end, and the stop checks (on the coordinator's resume)

**The run.** `levin-phase-floor-07d-census-20261125T131837` is `done`, exit 0 (`out/cmd/40`):
- 18,560 of 18,560 units, 0 in error, 0 over budget; all 16 workers exited 0;
- `stderr.log` empty; checkpoint 3,414,675,409 bytes, 18,560 lines, SHA-256 `529ed915…` (`out/census_run_files.sha256`,
  `out/cmd/45b`);
- wall 79,457 s (22.07 h), from the manifest's `created` (2026-11-25T13:18:37Z) to the last heartbeat
  (2026-11-26T11:22:54Z).

**Z1's stop check** (`out/stop3/compare_census_calls.json`, `.calls.jsonl`; `out/cmd/46`). Every untouched call equals
07c's call in all five outputs. No stop.

| rtol, kind | untouched (`num_cc_solves` 0) | of these equal to 07c's in the five | acted | acted but equal in the five |
|---|---|---|---|---|
| 1e-7 analytic | 31,182 | 31,182 | 76,234 | 31,256 |
| 1e-7 group | 2,574 | 2,574 | 34,751 | 0 |
| 1e-8 analytic | 31,182 | 31,182 | 76,234 | 30,976 |
| 1e-8 group | 2,559 | 2,559 | 34,766 | 0 |
| **all** | **67,497** | **67,497** | **221,985** | **62,232** |

- Every untouched call's whole record differs from 07c's in exactly two paths,
  `route_07a.min_margin_6pi_same.margin` (`.hex`, `.repr`). That is 07a's diagnostic, whose margin now reads the gate's
  threshold (deviation 9); it is not a call output.
- 0 calls lack the counts. All 18,560 units: module `90e2cd3a` from the tree, no variant, h clean at its SHA, no
  foreign module. All 16 workers' evidence holds.
- The units all of whose Levin calls are untouched are 2,215 at each rtol. None has a Levin call. All 4,430 equal 07c's
  in `total` and `total_abserr`, and whole.

**Z8's stop check** (`out/stop3/z8.json`; `out/cmd/47`).
- 4,220 replay files, each equal to its SHA-256 and size in `KEPT_REPLAYS_ON_MAC_STUDIO/V93T10.txt`.
- `R:r31` is set aside: R31's rehearsal row, `r32:h-1e-7-3-122`, not a census call. That leaves 4,219 records naming
  4,204 distinct census calls.
- Every record's mapping is confirmed: its `census` field equals 07c's census call so named.
- 4,219 of 4,219 equal the census call in value and abserr (hex), `converged`, `num_regions` and max depth.
- The change acts in 3,624 of them and not in 595. Part A′ found 3,625 and 595; its 3,625 count `R:r31`. No stop.

**Descriptive at the stop check** (`out/stop3/stop3.json`, `out/stop3/newly_unconverged.md`; `out/cmd/48`).
- `converged` against 07c's census, newly unconverged: **10 group calls**. Each is a budget miss: no untrusted leaf, no
  leaf at depth 20, and the change acts in it.

  | call | abserr / request | CC solves / route changes / noise set / resampled | regions 07d / 07c | depth 07d / 07c |
  |---|---|---|---|---|
  | `h-1e-7-0-14051` group #6 (G-q-r) | 1.9137 | 1928 / 216 / 1668 / 0 | 592 / 371 | 15 / 15 |
  | `h-1e-8-0-14051` group #6 (G-q-r) | 1.9132 | 1928 / 216 / 1668 / 0 | 591 / 371 | 15 / 15 |
  | `h-1e-8-0-12660` group #0 (G) | 1.5400 | 753 / 1 / 433 / 0 | 166 / 78 | 12 / 7 |
  | `h-1e-8-0-12720` group #4 (G+q-r) | 1.0006 | 582 / 72 / 479 / 0 | 103 / 167 | 12 / 14 |
  | `h-1e-8-0-12858` group #0 (G) | 1.4971 | 737 / 1 / 430 / 0 | 162 / 79 | 9 / 7 |
  | `h-1e-8-0-14312` group #5 (G-q+r) | 1.2555 | 3483 / 267 / 2896 / 0 | 688 / 293 | 16 / 17 |
  | `h-1e-8-0-33925` group #0 (G) | 1.6607 | 757 / 1 / 433 / 0 | 167 / 79 | 9 / 7 |
  | `h-1e-8-1-10926` group #6 (G-q-r) | 1.0003 | 162 / 28 / 159 / 0 | 26 / 42 | 5 / 10 |
  | `h-1e-8-1-11248` group #4 (G+q-r) | 5.4610 | 1891 / 222 / 1618 / 0 | 576 / 109 | 16 / 13 |
  | `h-1e-8-3-38017` group #4 (G-q-r) | 1.0002 | 370 / 51 / 337 / 0 | 83 / 94 | 12 / 13 |

  `h-1e-8-1-11248` #4 carries a stopped trusted Clenshaw–Curtis leaf at depth 9 (r 1.0, share 0.899). The other nine
  have no stopped leaf.
- **Newly converged:** 172 group calls (82 at 1e-7, 90 at 1e-8). No analytic call is unconverged under either code.
- **Read only and unchanged after the census** (`out/cmd/41`–`45`):
  - the scratch copy is EQUAL to its certification and to its before-hash; `shasum -c` gives 5 OK;
  - 07c's census and K0 runs and records, the V93T10 replays, and 07d's Part A, Part A′ and rehearsal records all hold,
    EQUAL before and after.

### Z1–Z8 scored (on the user's word)

State: `state/predictions.md` (`4a79e565…`, unchanged since 2026-11-25T10:30:34Z; `out/cmd/66`). Each verdict is against
its rule as written there (part 5's reading) and in the prompt. The summary is `out/scores/summary.json`
(`out/cmd/55b`).

| Prediction | Verdict | The numbers it was scored on |
|---|---|---|
| **Z1** nothing else moves | **holds** | 67,497 untouched calls (`num_cc_solves` 0): 33,756 at 1e-7 (31,182 analytic, 2,574 group) and 33,741 at 1e-8 (31,182, 2,559). All equal 07c's in value, abserr, `converged`, `num_regions` and max depth (hex). The 2,215 + 2,215 units untouched in every call have no Levin call; all equal 07c's in both totals. 0 calls lack the counts. Coverage 23.3% of calls |
| **Z2** no Levin leaf across a stationary point | **holds** | 0 Levin leaves listed. Window leaves listed: 1,682 (analytic, 1e-7), 526 (group, each rtol), as at 07c |
| **Z3** every phase with something to locate is located | **holds** | 30,318 calls scored, 0 violations. 784 set aside (392 group calls per rtol), each `zero_rate` with no sign change |
| **Z4** honest where referenced | **holds** (R2-28 as §9.4.5 predicted) | 432 scorings: 421 honest, 1 unconverged, 6 reported and not scored, 4 converged and dishonest, all four R2-28. **(a)** 07b's U4's 190: 181 honest; 6 not scored (R2-27, R2-29, R3a-0-33666-a13, each at both rtols; stated error at most 0.107 of the abserr, above the 1/100 the rule allows); R2-28 and R2-28~o converged and dishonest at **1.1001**. **(b)** 07c Part A's 122: R4 59 honest and 1 unconverged (`c-1e-8-3-13490-2`, 0.0035); R5 60 honest; R2-28's census call at both rtols converged and dishonest at **1.1001** (`c-1e-7-0-13757-5`, `c-1e-8-0-13757-5`; 07c 1.1434). **(c)** 07d Part A's (Rt) and (Ra): 120 of 120 honest (Rt, Rt~o, Ra, Ra~o 30 each); the change acts in 98 of them, 94 route-changed; largest ratio 0.888. No other converged dishonest call. Largest honest ratio 0.964 (`R2-08~o`, 07c 0.805). `R:a:W2-0-12977-5` honest at **0.04976** (predicted 0.0498) |
| **Z5** the gate is consistent; the guard a backstop (gated solves, at $10\pi$) | **holds** | 0 node-partition sums on gated solves, 0 Clenshaw–Curtis regions with a Levin half, 0 guarded regions. Descriptive: 16,340 forced solves took the node-partition sum (07c: 18,238) |
| **Z6** 06b's 24 honest or unconverged | **holds** (as predicted) | 24 of 24 honest and converged; ratios 1.81×10⁻⁵–0.964 (07c: 1.58×10⁻⁵–0.828). The largest is `b-1e-7-3-37351` #1, 0.964 (07c 0.731) |
| **Z7** the pairs | **holds** (as predicted) | 2,484 of 2,484 pairs have r_g ≤ 1, 0 unpaired; largest 0.433 (07c 0.467). `3-14501` 0.00059, `3-35006` 0.00059 (07c 0.00046, 0.00057). 3 pairs have an unconverged member (07c: 11) |
| **Z8** the code is V93T10 | **holds** | 4,219 of 4,219 census records of V93T10's replays (4,204 distinct census calls; `R:r31` set aside, not a census call) equal the census in all five outputs. The change acts in 3,624 of them |

#### Descriptive (§6 and §9.4.5; not scored)

- **Where the change acts** (`num_cc_solves` > 0): 221,985 of 289,482 calls (76.7%).

  | rtol, kind | calls | acted | route-changed calls / regions | noise-set calls | resampled |
  |---|---|---|---|---|---|
  | 1e-7 analytic | 107,416 | 76,234 | 65,828 / 102,904 | 31,295 | 0 |
  | 1e-7 group | 37,325 | 34,751 | 31,364 / 1,065,166 | 34,751 | 0 |
  | 1e-8 analytic | 107,416 | 76,234 | 65,828 / 102,904 | 31,295 | 0 |
  | 1e-8 group | 37,325 | 34,766 | 31,380 / 1,073,006 | 34,766 | 0 |

  - **Clenshaw–Curtis solves:** 13,698,101. The noise term sets the declaration on 11,610,586 of them (84.8%).
    `num_cc_resampled` is 0 on every call.
  - **By band:** seam 117,234 of 149,482 calls (78%), mid 68,822 of 92,400 (74%), low 35,929 of 47,600 (75%).
  - **By k:** from 58% of calls (k = 3×10⁸) to 86% (k ≈ 3.1×10⁶).
  - **By 07c's class of the call** (its stop): untouched at 07c, 163,746 of 207,310; acted at 07c, 58,239 of 82,172.
  - **Windows:** all 7,300 calls with a window are acted. **The 720:** 29,182 of 30,240.
  - Tables by rtol × kind × band and rtol × kind × k are in `out/scores/summary.json` `where_the_change_acts`.
- **Route changes:** Levin → Clenshaw–Curtis in 2,343,980 regions of 194,400 calls (`num_cc_gate_route_changes`). The
  other direction is not possible: the gate's threshold rose, and nothing counts it.
- **`converged` against 07c's:**
  - newly unconverged 10 (listed above);
  - newly converged 172, all group calls the change acts in;
  - unconverged under both 6 (1e-8 group).
- **`converged` against 07b's:** newly unconverged 10 (the same ten); newly converged 365 (179 at 1e-7, 186 at 1e-8).
- **Unconverged calls:** 07d 1 + 15 (1e-7 + 1e-8), all group; 07c 82 + 96.
- **Rows with a leaf at depth 20:** 0 at 1e-7 and 1 at 1e-8 (07c: 77 and 83).
- **Rows' `total_converged`:** 124 false → true, 10 true → false.
- **Row totals against 07c's:** 13,582 rows differ. Their move over 07c's `total_abserr` has median 0.0029, p99 0.66
  and maximum 1.11; 14 rows move by more than it.
- **abserr against 07c's:**
  - untouched calls: equal.
  - acted analytic calls: median 1.00, p10 0.20–0.24, p99 7.1–7.2, maximum 2,555.
  - acted group calls: median 1.02, p01 0.19, p99 41, maximum 57,180 (1e-7) and 27,133 (1e-8).
  - 38 calls exceed 1,000×, every one converged under both codes. The largest is `h-1e-7-2-33388` #0, abserr
    1.05×10⁻³⁴ against 1.9×10⁻³⁹.
- **Values moved past the sum** of the two codes' abserrs:
  - against 07c's: **7 group calls**, all converged under both, move over the sum 1.02–2.21:
    - `h-1e-8-3-13905` #2 and #3;
    - `h-1e-8-0-33853` #4;
    - `h-1e-8-0-12591` #5;
    - `h-1e-8-3-37337` #1;
    - `h-1e-7-0-12977` #3;
    - `h-1e-8-0-33699` #4.
  - against 07b's: 7.
- **Chase stops against 07c's** (the result's counts; the stopped leaves' e′ as returned from the stop instrument in
  both codes' pickles):

  | | 07c | 07d |
  |---|---|---|
  | stops | 90,176 | 87,498 |
  | stopped leaves | 977,289 | 918,461 |
  | bisections counted | 1,281,813 | 1,226,765 |
  | sum of stopped leaves' e′ | 7.00×10⁻¹⁸ | 3.42×10⁻¹⁹ |

- **Window stops against 07c's** (`guard_07.n_windows_stopped`): 2,483 → 314. Group: 796 → 29 at 1e-7 and 785 → 31 at
  1e-8. Analytic: 451 → 127 at each rtol. 2,321 calls have a different count.
- **Cost** (`out/stop3/stop3.json`; §9.4.4):

  | | 07d | 07c | ratio |
  |---|---|---|---|
  | census wall | 79,457 s (22.07 h) | 43,080 s | 1.844 |
  | against the projection | 0.977 of the central 81,345 s; 0.917 of the highest margin 86,663 s | | |
  | against §9.4.4 | about 28 h central (2.32× on Part A′'s sample) | | 0.79 of it |
  | unit wall, 1e-7 | 105,027 s | 49,405 s | 2.126 |
  | unit wall, 1e-8 | 109,477 s | 49,325 s | 2.219 |
  | unit time with post sections, 1e-7 / 1e-8 | 169,279 / 144,006 s | 94,103 / 71,032 s | 1.80 / 2.03 |
  | largest unit wall | 74.8 s | 40.0 s | |
  | regions, all calls | 5,006,551 | 5,536,209 | 0.904 |
  | regions by rtol and kind | 1e-7 analytic 0.973, 1e-7 group 0.868, 1e-8 analytic 0.971, 1e-8 group 0.859 | | |

  0 units were over budget.

#### Deviations since stop 2 (numbered on from 13)

14. **Two failed attempts, each re-run.** UNINTENDED DRIFT (failed attempts).
    - The first Z1 comparison was written with `PYTHONPATH=$T:scripts`; zsh read `:s` as a modifier ("bad
      substitution"), as 07c's deviation 13 records. It never ran and left no record. It was re-run with the path in
      a quoted variable as `out/cmd/46`.
    - The first `summarise_07d.py` built a set inside a per-unit loop and ran quadratically. It was stopped after
      about 3 minutes with nothing written (`out/cmd/55_summarise_aborted.txt`), fixed, and re-run as `out/cmd/55b`.
15. **Z8's population** is the 4,220 files less `R:r31` (R31's rehearsal row, captured from R32, not a census call): 4,219
    records naming 4,204 distinct census calls. The dispatch's "4,205 calls" counts `R:r31`. As fixed in predictions
    part 5. IMPLEMENTATION CHOICE.
16. **Z8's mapping** is Part A's manifests (`calls_07d*.json`), the ones Part A′'s replays read. It is confirmed on
    every record by its `census` field against 07c's census. IMPLEMENTATION CHOICE.
17. **Z4 (c)** is the 120 entries of sets Rt, Rt~o, Ra and Ra~o of Part A's `out/tables/scores_07d.json`, on Part A's
    references.
    - Part A's whole referenced population (424 census entries) is scored beside it, descriptively. It agrees: only
      R2-28's four entries are converged and dishonest; one call is unconverged.
    - `R:a:W2-0-12977-5`'s verdict is read from it.

    IMPLEMENTATION CHOICE.
18. **Z4 (b)'s R5 rule** keeps 07a's abserr in the minimum, as 07c's form did, with 07c's census as the other code.
    IMPLEMENTATION CHOICE.
19. **Scorers, each copied from 07c's census harness and changed where marked "prompt 07d":**
    - `score_07d.py` adds `r07d`: the four counts, window stops and chase stops at both codes, and the stopped leaves'
      e′ from both codes' pickles;
    - `score_v4_07d.py`, `score_refs_07d.py`, `score_refs_partA_07d.py`, `xcheck_07d.py`, `stop3_07d.py` and
      `kept_list_07d.py`.

    New: `score_z8_07d.py`, `score_refs_rtra_07d.py` and `summarise_07d.py`. The summariser keeps 07c's Z2/Z3/Z5
    extraction unchanged. It drops 07c's Y9, which has no Z counterpart. IMPLEMENTATION CHOICE.
20. **"Class" in the descriptive tables** is read as 07c's class of the call (its stop counts), beside kind, window, the
    720, band and k. IMPLEMENTATION CHOICE.
21. **The stop checks and the scoring ran in the session through `rec.sh`**, not as registered runs. The longest (Z1's
    comparison) took 3.5 minutes. IMPLEMENTATION CHOICE.
22. **`KEPT_ON_MAC_STUDIO.txt` keeps, by judgment and not by size, the raw worker streams and unit records** of the Z0
    and smoke runs (`emit.jsonl`, `units.jsonl` under `state/`). Their verdicts are in `out/`. IMPLEMENTATION CHOICE.

#### Verification performed (final)

`verification.md` has the account. In brief:
- **The trees:** h is at `80804e75`, clean with `--ignored` (0 lines) and no `__pycache__`, at every check and at the
  end. The main checkout is at `28ebaf07`, clean (`out/cmd/66`).
- **Every census worker:** module `90e2cd3a` from the tree, no variant, h clean at its SHA, no Ray, no foreign module
  (18,560 of 18,560 units' evidence; 16 workers).
- **The census's scripts:** all 255 equal their SHA-256 at the launch (`out/cmd/67b`).
- **The scratch copy:** EQUAL to its certification and to its before-hash, after the census and at the end. `shasum -c`
  against 06e's after-hashes OK (5).
- **07c's census and K0 runs and records, the V93T10 replays, and 07d's Part A, Part A′ and rehearsal records:**
  before, at stop 2, after the census and at the end, every hash EQUAL (`out/runs_hashed_{before,stop2,after,end}.txt`).
- **The registry:** 114 runs, all finished (`out/cmd/65`). No lock was taken.

#### Observations not acted on (final; proposed in `issues.md`)

1. **The noise term raises many acted calls' declarations, some by orders of magnitude.**
   - It sets 84.8% of the census's 13.7 million Clenshaw–Curtis declarations.
   - The acted group calls' abserr has p99 41× 07c's.
   - 38 calls exceed 1,000×, the largest 57,180×. All are converged under both codes, with abserr near 10⁻³⁴–10⁻³⁰.
   - This is accuracy claimed, not honesty.
2. **Seven group calls move past the sum of 07c's and 07d's abserrs**, converged under both (move over the sum
   1.02–2.21).
   - So one code's declaration understates on each.
   - None is referenced.
   - `h-1e-7-0-12977` #3 is in the W2 call's unit.
3. **Ten group calls are newly unconverged.** All are budget misses at 1.0002–5.46 of the request, with no untrusted
   leaf and no leaf at depth 20. Nine have no stopped leaf.
4. **The largest honest ratios rose toward 1** (not attributed, per the dispatch):
   - Z6's largest: 0.828 → 0.964;
   - Z4's largest: 0.805 → 0.964.
5. **No unit with a Levin call is untouched in every call**, so Z1's row clause is vacuous here (deviation 4's cause).
   A later census's "nothing else moves" clause at unit level needs another reading.
6. **07a's diagnostic `route_07a.min_margin_6pi_same` now reads the 10π gate.** Its name and its 07c values are 6π's. A
   reader comparing the two codes' margins compares different thresholds.

#### State handed on

- **Nothing is running.** Both registered runs are `done`:
  - `levin-phase-floor-07d-k0-20261125T100420` (11/11);
  - `levin-phase-floor-07d-census-20261125T131837` (18,560/18,560).

  No lock was taken.
- **Kept on the Mac Studio** (`KEPT_ON_MAC_STUDIO.txt`):
  - the census run directory in full: **prompt 08's "before"**;
  - the k0 run directory;
  - every pickle, every file over 2 MB, and the raw worker streams under `census/`.
- **Read only and unchanged:** the scratch copy, 07c's census and K0 runs and records, the V93T10 replays, and 07d's Part
  A, Part A′ and rehearsal records, by hash.
- **Issues:** proposed in `issues.md`, for the laptop and the user.
- **No commit, no push.**
