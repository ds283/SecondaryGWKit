# levin-phase-floor 08, Part A″ (prompt §9.2.4): the hybrid scored, with every analytic component's knots — log of the measuring agent

**Subject:** prompt 08 §9.2.4 (items 1–5), as dispatched by the laptop orchestrator (time marker 2026-12-01T11:28:34Z).
**Commit:** none; the records are committed by the orchestrator.
**Result: at §9.2.4 item 5's planned stop. No stop condition was met.** On all 2,534 calls Part A's reader read (795
group, 1,739 analytic), the extended reader's knot list equals Part A's value for value. It also reads the other 1,760
analytic calls (the Y calls' sine component), none over 19 knots. VKD and VKDV reproduce Part A's records bit for bit on
all 2,534 calls compared. On Part A's 493 scored calls, VKD, VKDV, VKDH5, VKDH20 and VKDH60 are each 492 honest / 0
dishonest / 1 unconverged, change no call's convergence, and qualify. They differ in accuracy (table A2). Nothing is
recommended here: the user chooses T (or VKD, or VKDV).

Run on the Mac Studio (mps026298), Python 3.13.16, in the worktree `/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-6afe63f`,
detached at the dispatch SHA `6afe63f6`, whose code is 07d's (`2e6fee05`; `AdaptiveLevin/levin_quadrature.py` `90e2cd3a…`,
`tools/filon_reference.py` `d37e633b…`; `git diff --stat 2e6fee05 HEAD -- AdaptiveLevin ComputeTargets LiouvilleGreen tools`
empty). Records: `/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement-add/` (below, `R/`).
Started 2026-12-01T11:32:27Z (`state/started_utc.txt`); stopped 2026-12-01T13:40Z. Ray-free (no Ray process at any time);
no lock; no store opened. At most six computing processes at any time.

## What shipped

All under `R/`; nothing written in the worktree, in Part A's records or in any other protected input (verification.md).
- **`scripts/`:**
  - copied from Part A's records byte for byte (`out/scripts_partA_sha256_source.txt`): `a2_loader_08.py`,
    `variant_loader.py`, `harness.py` (07d's census harness: the capture pickles name the module `harness`), the
    directory `from_07d_a2/` (07d Part A′'s scripts, among them `leafref_v4.py` with Part A's reader `call_knots` and
    `replay_07d.py`), and, kept for reference but not run, `make_variants_08.py`, `plan_replay_08.py`,
    `score_variants_08.py`;
  - copied and changed only where marked "prompt 08 addendum", each with its diff in `out/`: `prov_add.py` (from
    `prov08.py`), `replay_add.py` (from `replay_08.py`), `run_add.py` (from `run_08.py`), `launch_add.py` (from
    `launch_08.py`), `rec_add.sh` (from `rec08.sh`);
  - new: `knots_add.py` (the extended reader; Part A's function text inside, diff in `out/diff_call_knots_add.txt`),
    `knots_pass_add.py`, `knots_table_add.py`, `make_variants_add.py`, `ast_check_add.py`, `plan_add.py`,
    `score_add.py`, `a2_leaves_add.py`, `protected_add.py`, `kept_add.py`; the hybrids `variants_add/levin_quadrature_VKDH{5,20,60}.py`.
- **`state/`:** `columns_tables_add.md` (fixed before any variant ran), `variants_add.json`, the two plans, their
  purposes and scopes, `knots/` (4,294 records, one per call), `knots_lists_add.json` (every call's list: count and
  SHA-256), `protected_before.tsv` and `protected_after.tsv`, `smoke/` (the smoke tests' inputs and outputs, in no
  table), `fn_call_knots_*.txt` (the two functions' text, for the diff).
- **`out/`:** `projection_add.md` (written before any run); **`tables/`**: `knots_add.md`, `a1_honesty.{md,json}`,
  `a2_accuracy.{md,json}`, `a2_leaves.{md,json}`, `a3_new_analytic.md`, `a4_cost.md`, `calls_add.json` (every call
  under every code); `variants/` (each hybrid's diff against VKDV, `ast_check_add.txt`); `replays/` (5 codes × 4,294);
  `cmd/` and `commands.log`; the runs' `*_results.json`.
- **Registered runs** (`var/runs/levin-phase-floor-08-add-*`), both `done`, every command exit 0:

  | run | what | wall |
  |---|---|---|
  | `add-knots-20261201T113824` | the knot pass, 4,294 calls, six parts | 7 s |
  | `add-replay-20261201T114203` | VKD, VKDV, VKDH5, VKDH20, VKDH60 × 4,294 calls, a stage a code, six parts | 1 h 51 m (projected 3.10 h) |

- `KEPT_ON_MAC_STUDIO.txt`, `verification.md`, `issues.md`.

## The tables

### The knots (§9.2.4 item 1; `out/tables/knots_add.md`)

- **Group calls:** 795, all read by `production_edges` (unchanged); 2 have 5–19 knots inside the span, 4 have 20–59,
  and 789 have 60 or more.
- **Analytic calls:** 3,499. Part A read 1,739 (the J calls: amplitude in `f[0]`, `f[1]` is `lambda x: 0.0`); the new
  reader's list equals Part A's on all 1,739. It also reads the other **1,760** (the Y calls: `f[0]` is
  `lambda x: 0.0`, and `f[1]` is `lambda x: -Levin_f(x)`, whose closure holds `Levin_f`, whose own closure holds the
  amplitude objects). The newly read calls carry 0 knots (972 calls), 1–4 (160) or 5–19 (628); **no analytic call has
  20 or more knots inside its span** (the J calls likewise: 1,001 / 146 / 592).
- Per component: J calls f[0] direct and f[1] no closure (1,739); Y calls f[0] no closure and f[1] via `Levin_f`
  (1,760). No call has two readable components, so the union of the components' lists is the one component's list.

### A1, honesty (`out/tables/a1_honesty.md`)

Part A's scored set, 493 calls (the rule over this addendum's codes gives the same 493: none enter, none leave).

| code | honest | dishonest | unconverged | conv lost / gained (4,294) | touched | qualifies |
|---|---|---|---|---|---|---|
| tree (07d's) | 480 | 12 | 1 | – | – | – |
| VKD | 492 | 0 | 1 | 0 / 0 | 812 | yes |
| VKDV | 492 | 0 | 1 | 0 / 0 | 1,244 | yes |
| VKDH5 | 492 | 0 | 1 | 0 / 0 | 970 | yes |
| VKDH20 | 492 | 0 | 1 | 0 / 0 | 812 | yes |
| VKDH60 | 492 | 0 | 1 | 0 / 0 | 812 | yes |
| VKD(A), VKDV(A) (Part A's) | 492 | 0 | 1 | 0 / 0 | 770 / 968 | yes |

- **Every carrier is honest under every code**; the largest carrier ratio under a hybrid is 0.00866 (R2-28 at both
  rtols under VKDH60; VKD 0.515, VKDV 0.000168, VKDH5 0.000132, VKDH20 0.00013). By set, every code is Ra 60/0/0, Rb
  60/0/0, Rt 60/0/0, refs7 14/0/0, regression 294/0/1, R2-28 4/0/0.
- **The largest |v − ref| / abserr on the scored set is 0.888 under every code** (`d:h-1e-7-1-35390|a15`, an analytic
  call no code changes).

### A2, accuracy (`out/tables/a2_accuracy.md`, `a2_leaves.md`)

**Calls** (493 scored; same value / closer / farther / undecided, decided beyond 2 spread):

| code | against VKD: all | g (353) | a (140) | median e/e_VKD | against VKDV: all | median e/e_VKDV | > 10× the better of VKD, VKDV |
|---|---|---|---|---|---|---|---|
| tree | 472/1/19/1 | 332/1/19/1 | 140/0/0/0 | 56 | 140/103/242/8 | 6 | 158 |
| VKD | – | – | – | – | 140/106/239/8 | 5.89 | 153 |
| VKDV | 140/239/106/8 | 17/234/99/3 | 123/5/7/5 | 0.17 | – | – | 27 |
| VKDH5 | 153/247/90/3 | 17/245/88/3 | 136/2/2/0 | 0.23 | 170/148/109/66 | 0.97 | **13** |
| VKDH20 | 159/227/101/6 | 19/227/101/6 | 140/0/0/0 | 0.513 | 149/148/177/19 | 1 | 49 |
| VKDH60 | 233/130/85/45 | 93/130/85/45 | 140/0/0/0 | 0.987 | 140/110/230/13 | 2.19 | 113 |

- The calls more than 10× farther than the better of VKD and VKDV are listed per code in `a2_accuracy.md`. The largest
  such factor: VKDV 3,120 (`d:h-1e-7-2-36958|a19`, an analytic call, at 0.0049 of its abserr), then 142 (`R:a:R1-x015-7`);
  VKDH5 73.3 (`R:a:v01`, 0.00064 of its abserr); VKDH20 350 (`R:a:R2-22`, 0.00024); VKDH60 6,280 (`h-1e-7-0-33699|g4`,
  0.0062 of its abserr, where VKD returns the same value). Every listed call is honest under its code.
- **Leaves** (Part A's B-M leaves with a settled reference and a K: 1,440 sample, 350 carrier; the K-against-Q counts
  pooled equal the orchestrator's `k_vs_q_leaves.out` band by band). K closer / Q closer, sample (carriers): 1 knot 3 / 5
  (6 / 4); 2–4 11 / 26 (4 / 7); 5–19 45 / 20 (10 / 16); 20–59 84 / 18 (17 / 5); 60+ 185 / 0 (20 / 0).
  The value each code returns, closer / farther than the other value, sample: VKDV 328 / 69, **VKDH5 345 / 52**, VKDH20
  320 / 77, VKDH60 254 / 143, VKD 69 / 328. Against VKDV's declaration e′ + |K − Q|, no code's returned value
  understates on any decided leaf; the largest |te|/decl on the sample is VKDV 0.95, VKDH5, VKDH20 and VKDH60 0.743, VKD
  0.92; on the carriers VKDV 0.561, the hybrids 0.442, VKD 0.937.
- Excluded at leaf level: 589 sample leaves with 0 knots and **238 unread** (the Y calls' leaves, read by Part A's
  reader as nothing: Part A's B-M has no K for them), 1 not settled, 2 in error.

### A3, the newly knotted analytic calls (`out/tables/a3_new_analytic.md`)

Of the 1,760, all are now given knots (none unread). 318 calls hold a trusted Levin leaf over a knot: 414 checks, each
redeclared, 1,788 extra solves under every code. Values changed: VKDV 414 leaves, VKDH5 90, VKDH20 and VKDH60 0 (no
leaf there has 20 knots). Calls touched against 07d's: VKD 42, VKDV 276, VKDH5 117, VKDH20 and VKDH60 42. **No
convergence change.** abserr on touched calls: at most 1.01× 07d's. 82 of the 1,760 are in the scored set: 82 honest
under every code.

### A4, cost (`out/tables/a4_cost.md`)

Against 07d's code (Part A's tree walls, same host, another session): group calls regions 1.0041 and solves 1.0041 under
every code; wall VKD 2.210, VKDV 2.207, VKDH5 2.240, VKDH20 2.206, VKDH60 2.207. Analytic wall 1.054–1.066. All calls
1.918–1.946. The extra solves are the same under every code (672,377), since every code forms K on the same leaves. The
two sessions' walls compare: on the 2,534 calls reproduced, this addendum's walls are 1.002 (VKD) and 1.001 (VKDV) of
Part A's.

## Predictions and verdicts

§9.2.4 states no numerical prediction. Its stops, and §8's that apply:
- **A reproduction of VKD or VKDV that differs from Part A's record: not met.** VKD 2,534 equal / 0 differ, VKDV 2,534 /
  0 (`replay`, `extra_08`, the three solve counts, `n_knots`, `knots_supplied`, every returned leaf, `equals_record`,
  `keys_differing_from_record`), the remaining 1,760 not compared, as the prompt says. Both stages were `stop_on_fail` and
  ran before any hybrid.
- **The extended reader's list differing from Part A's reader's on a call Part A read: not met.** 2,534 of 2,534 equal by
  hex.
- **A projection beyond 12 hours: not met.** 3.10 h projected for the replay before it ran (`out/projection_add.md`); 1 h
  51 m taken.
- §8, "a replay at 07d's code that does not reproduce": 07d's code is not replayed here (deviation 6); its records are
  Part A's, which reproduced.

## Deviations from the prompt and the brief

1. **Part A's worktree (`SecondaryGWKit-lpf08-b97e619`) no longer exists,** and Part A's provenance, driver, launcher and
   recorder name it and Part A's records directory. They are copied and changed only in those paths (`prov_add.py`,
   `run_add.py`, `launch_add.py`, `rec_add.sh`; diffs in `out/`). **STRUCTURALLY REQUIRED.**
2. **`harness.py` copied** (07d's census harness, byte for byte; it is the same file as `from_07d_a2/harness.py`). The
   capture pickles name the module `harness`, which Part A's replay found beside its scripts. The first knot smoke test
   failed on it (`out/cmd/02-knots-smoke-v1-failed.txt`, nothing written) before the copy. **UNINTENDED DRIFT.**
3. **`rec_add.sh` was first made by a `sed` whose pattern failed.** It left an empty file, and my copy of `rec08.sh` had
   already been removed. It was rewritten by hand from Part A's text, with the one changed line marked (diff
   `out/diff_rec_add.txt`). Nothing else was affected. **UNINTENDED DRIFT.**
4. **The extended reader is a new module, `knots_add.py`,** holding Part A's `call_knots` text inside a loop over the
   components, rather than `leafref_v4.py` edited in place. That file is loaded beside Part A′'s own `prov` by
   `a2_loader_08`, and a copy outside `from_07d_a2/` would not import. The changed and new lines are marked; the loop's
   body is Part A's statements re-indented one level (the `objs` line is wrapped once), which a line-by-line marker
   cannot show; `out/diff_call_knots_add.txt` shows the two functions side by side. **IMPLEMENTATION CHOICE.**
5. **Several readable components:** the call's knots are the union of the components' lists, and `n_tables` is the
   largest component's count. No call has two readable components (knots table), so neither choice acts on any call
   here. **IMPLEMENTATION CHOICE.**
6. **07d's code (`tree`) is not re-run.** It takes no knots, so Part A's tree records, which reproduced 07d's census,
   are its records here. **IMPLEMENTATION CHOICE.**
7. **VKD and VKDV are Part A's own files,** read in place (path and SHA-256 checked against Part A's
   `variants_08.json`), not copies. **IMPLEMENTATION CHOICE.**
8. **The reproduction is checked inside the replay** (`replay_add.py` compares each eligible call with Part A's
   record and exits 3 on a difference), and the VKD and VKDV stages are `stop_on_fail`, run before the hybrids.
   **IMPLEMENTATION CHOICE.**
9. **The scored set is Part A's 493,** fixed in the columns before the runs. The rule applied over this addendum's codes
   gives the same 493. **IMPLEMENTATION CHOICE.**
10. **Kinds:** g / a by the label, as Part A; a split into a-read and a-new by Part A's VKDV record's
    `knots_supplied`. **IMPLEMENTATION CHOICE.**
11. **A2 at leaf level excludes the 238 unread sample leaves** (the Y calls'). Part A's B-M records hold no K for them,
    and forming one needs leaf solves that §9.2.4 does not ask for. They are counted, and an issue is proposed.
    **IMPLEMENTATION CHOICE.**
12. **Short steps ran unregistered under `rec_add.sh`,** each well under ten minutes: the protected snapshots (11 s each),
    the plans, the variant build and AST check, the knot table, the scoring (12 s) and the leaf table (1 s). Smoke tests:
    the knot pass on 25 calls and the replay on 25 calls at VKDV and VKDH5 (two processes, about 2 min), into
    `state/smoke/`, in no table. The scoring was named in the projection as unregistered if below ten minutes.
    **IMPLEMENTATION CHOICE.**
13. **The first `ray-processes` check ran inside a compound shell command** that named `/tmp/ray-sgk`, so it listed that
    shell and its pipe (as `CLAUDE.md` warns). Re-run as a command of its own, it lists nothing. **UNINTENDED DRIFT.**

## Verification performed

See `verification.md`: Part A's records, its run directories, 07d Part A′'s V93T10 records and A3 v2's scratch copy,
unchanged (39,551 files, before and after); the worktree clean at `6afe63f6`; the main checkout clean at `28ebaf07`;
no Ray process; the module SHA-256s; the variants' AST check; the reproduction; the knot lists.

## Observations not acted on

1. **VKDH20 and VKDH60 return Q on every analytic leaf** (no analytic call spans 20 knots). On the analytic calls they
   equal VKD in value and declaration. VKDH5 returns K on analytic leaves of 5–19 knots (190 leaves).
2. **Knots on the Y calls move VKDV's value away from the reference on a few analytic calls.** Against VKDV(A) (Part A's,
   no knots there), this addendum's VKDV is farther on 6 scored analytic calls and closer on none (3 undecided). All are
   honest: e.g. `R:a:R2-01` 0.0234 → 0.0250 of its abserr. VKDH20 and VKDH60 return 07d's value on all six; VKDH5
   does on four, and on `d:h-1e-*-2-1577|a18` (both rtols) it is farther still (0.00232 → 0.0036 and 0.00101 → 0.00229 of
   the abserr, against VKDV's 0.00321 and 0.0019).
3. **VKD changes the returned value on 33 of 4,294 calls,** because its wider declarations move where the driver refines
   (regions up, e.g. 16 → 43 on `h-1e-8-0-33853|g4`). On the 21 scored, it is closer to the reference than 07d's on 19,
   farther on 1 by a factor of 1.000 (`d:h-1e-8-3-38473|g1`, 0.0188 → 0.0246 of its abserr; decided beyond twice a
   very small spread), undecided on 1. §9.2.3's "VKD returns Q, 07d's value" holds leaf by leaf, not call by call.
4. **The hybrids and VKD give identical verdicts and identical abserr-driven counts** (checks, redeclarations, extra
   solves); they differ only in the values returned. Touched counts differ only through values.
5. The Y calls' amplitudes are reachable only through a closure of a closure. Under §1, `QuadSourceIntegral` supplies
   the knots directly, so this reader is a harness device only.

## State handed on

No process of mine is running; no lock; no Ray. The worktree is clean at `6afe63f6`; the main checkout clean at
`28ebaf07`. Nothing is copied to the laptop. The registry holds 129 runs, all finished (127 before; 2 mine).
