# Handover prompt 28a — the Mac Studio session's review

Orchestrator: the Mac Studio session (orchestrator note §2, §3). Dispatch SHA 28a39abce36da236171babc9b5a4fe79e88ff878.

## Gate and dispatch (note §2.1–§2.2), 2026-12-20

```
Gate (Mac Studio session), 2026-12-20 23:09-23:10 GMT, host mps026298.phys.susx.ac.uk
HEAD 28a39abce36da236171babc9b5a4fe79e88ff878 ; git status --short: empty
runregistrykit list: 152 run(s), 152 finished; 0 with no host recorded; none running/stale
~/.raypoolkit/rehearsal-lock: absent ; no process names /tmp/ray-sgk
t-stop-depth scripts: 16/16 OK vs out/script_hashes.md (shasum -a 256 -c); imported r25_cells b280e560127db1cf,
  b2_cells 0a8ae0ebdf6ff072, realistic_large_x c1cd3598c23a5205, filon_reference d37e633bf54a1791 (match)
uptime 23:09: load averages 11.17 4.81 3.57 (10 cpus); 23:10: 8.38 4.58 3.51
top CPU at 23:09: corespotlightd ~120% (Spotlight indexing), transient git; nothing else heavy
§1.A spot-check: exact_phase.py:85 TOP_EFOLDS = 2; :125 "top_efolds": int(TOP_EFOLDS);
  :562 t_top = log1p(getattr(k_exit, f"z_exit_subh_e{settings['top_efolds']}")); wavenumber.py:621 [1..6];
  :919 def _solve_horizon_exit(; TkWKBIntegration.py:522 the only subh_e read there
```

Dispatch marker: scratchpad `dispatch_marker`, mtime 2026-12-20 23:10:15.241970 +0000. Subagent (Opus) dispatched immediately after.

## Launch check 1 — place-prod (note §2.4)

```
$ date ; ./venv/bin/python -m runregistrykit list | grep -E 'handover-28a|run\(s\)'
Sun Dec 20 23:46:33 GMT 2026
   handover-28a-place-prod-20261220T234518   running   4/100   1m   ... estimate about 1.9 h ... high case about 5.7 h ...
153 run(s) under .../var/runs: 1 alive, 152 finished; 0 with no host recorded.
$ kill -0 48024 && echo alive        -> pid 48024 alive
status.json: heartbeat 2026-12-20T23:46:20+00:00 (17 s before the check), pid 48024, host boot 812EC569-...
$ stat -c '%y %n' terms.md manifest.json status.json
2026-12-20 23:45:07.720663000 +0000 var/handover-28a/state/terms.md
2026-12-20 23:45:18.844053652 +0000 var/runs/handover-28a-place-prod-20261220T234518/manifest.json
2026-12-20 23:46:20.742360140 +0000 var/runs/handover-28a-place-prod-20261220T234518/status.json
stderr.log: 0 bytes ; processes naming /tmp/ray-sgk: 0 ; uptime 23:46: 3.83 3.14 3.15
```

Verdict: running, pid alive, heartbeat fresh, terms.md 11 s older than the manifest.

## Part A's end (seen 2026-12-21 10:00)

status.json: state done, exit_code 0, 100/100, last stage "cell QCD|3.000000e+08 ok", mtime 2026-12-21 01:41:08; stderr.log 0 bytes.

## Launch check 2 — place-fixture (note §2.4)

```
$ date ; ./venv/bin/python -m runregistrykit list | grep -E 'handover-28a|run\(s\)'
Mon Dec 21 11:33:31 GMT 2026
   handover-28a-place-fixture-20261221T113157   running   7/2472   2m
   handover-28a-place-prod-20261220T234518      done    100/100
154 run(s) under .../var/runs: 1 alive, 153 finished; 0 with no host recorded.
$ kill -0 14337 && echo alive        -> pid 14337 alive
status.json: heartbeat 2026-12-21T11:33:22+00:00 (9 s before the check), pid 14337, state running
$ stat -c '%y %n' terms.md manifest.json status.json
2026-12-20 23:45:07.720663000 +0000 var/handover-28a/state/terms.md
2026-12-21 11:31:58.019313174 +0000 var/runs/handover-28a-place-fixture-20261221T113157/manifest.json
2026-12-21 11:33:22.393077177 +0000 var/runs/handover-28a-place-fixture-20261221T113157/status.json
stderr.log 0 bytes; git status --short empty; processes naming /tmp/ray-sgk 0; uptime 11:33: 6.06 4.94 4.29
```

Verdict: running, pid alive, heartbeat fresh, terms.md older than the manifest (unchanged since 23:45:07).
Scope of Part B as launched: the user's (B′), 2026-12-21: all 18 (b, N), E bypass (fifth in-process stand-in) active.

## Part B's end (seen 2026-12-21 22:42)

status.json: state done, exit_code 0, 2472/2472, heartbeat 2026-12-21T22:26:57; stderr.log 0 bytes. Registry: 154 runs, 154 finished.
Read from the two checkpoints with the orchestrator's own reader (inline python, json only):
- place-prod: 100 distinct units, 100 `ok`; git_dirty False, git_head and tree_head 28a39abce on all; one scripts_sha256 set.
- place-fixture: 2,472 distinct units, 2,472 `ok`; git_dirty False, git_head and tree_head 28a39abce on all; one scripts_sha256 set;
  top_efolds 0, e_bypass_active true, failing_sector null on all; largest cell_wall 196.2 s (budget 3600 s).
- `converged`: False 2,104, True 368 (85% False). Prompt 28's fixture checkpoint: False 1,901, True 289 of 2,190 ok (87%).
- Control against prompt 28's checkpoint (docs/handover/t-stop-depth/out/run-fixture/checkpoint.jsonl): 568 common units,
  N = 2.25 and 3.5; total, total_abserr, numeric_quad, WKB_Levin, N_plus_K (as float.hex) and converged equal on 568 of 568.

## Launch check 3 — refs (note §2.4)

```
Mon Dec 21 23:08:48 GMT 2026
   handover-28a-refs-20261221T230621   running   1/64   2m
155 run(s): 1 alive, 154 finished; 0 with no host recorded.
kill -0 81639 -> alive ; status.json: state running, heartbeat 2026-12-21T23:08:22+00:00 (26 s before the check)
terms.md 2026-12-20 23:45:07.720663 (sha256 fc938b978520…, unchanged) ; manifest.json 2026-12-21 23:06:22.192925
stderr.log 0 bytes; git status --short empty; processes naming /tmp/ray-sgk 0; uptime 23:08: 2.93 2.97 3.07
```

Verdict: running, pid alive, heartbeat fresh, terms.md older than the manifest. Projection 8,507 s (2.4 h), high case 4.7 h.
Depths: N = 0.5 (shallowest) and N = 1.0 (least median |D|) at both b. The median |D| table recomputed from the checkpoint
with the orchestrator's own reader:

```
K(b=0.2) recovered 1.1942197477670506 37
('b=0', 'N=0.5') 16 median 2.815e-09 max 1.280e-07 estimated 0
('b=0', 'N=0.75') 16 median 1.983e-09 max 1.641e-06 estimated 0
('b=0', 'N=1') 16 median 1.861e-09 max 8.719e-06 estimated 0
('b=0', 'N=1.25') 16 median 6.364e-09 max 2.437e-06 estimated 0
('b=0', 'N=1.5') 16 median 1.713e-08 max 1.883e-07 estimated 0
('b=0', 'N=1.75') 16 median 5.450e-08 max 1.471e-06 estimated 0
('b=0', 'N=2') 16 median 9.753e-08 max 8.839e-07 estimated 0
('b=0', 'N=2.25') 16 median 7.767e-07 max 6.817e-06 estimated 0
('b=0', 'N=3.5') 16 median 7.969e-05 max 3.512e-03 estimated 0
('b=0.2', 'N=0.5') 16 median 7.131e-10 max 9.032e-06 estimated 5
('b=0.2', 'N=0.75') 16 median 6.590e-10 max 1.515e-06 estimated 5
('b=0.2', 'N=1') 16 median 6.371e-10 max 1.366e-05 estimated 5
('b=0.2', 'N=1.25') 16 median 3.572e-09 max 4.594e-06 estimated 5
('b=0.2', 'N=1.5') 16 median 4.164e-09 max 1.346e-06 estimated 5
('b=0.2', 'N=1.75') 16 median 3.205e-08 max 3.223e-06 estimated 5
('b=0.2', 'N=2') 16 median 4.738e-08 max 3.379e-06 estimated 5
('b=0.2', 'N=2.25') 16 median 3.130e-07 max 3.781e-06 estimated 5
('b=0.2', 'N=3.5') 16 median 1.399e-05 max 7.769e-05 estimated 5
```

## The end of refs (checked 2026-12-22 01:29:20)

```
handover-28a-refs-20261221T230621: state done, exit_code 0, 64/64, heartbeat 2026-12-22T01:28:35+00:00; stderr.log 0 bytes
checkpoint.jsonl: 64 records, 64 distinct units; git_head 28a39abce… on 64; git_dirty False on 64;
  one script_sha256 (4000679fb4ae…) on 64; first record 2026-12-21T23:07:30, last 2026-12-22T01:28:35 (UTC)
registry: 155 runs, all finished. git status --short empty; HEAD 28a39abce…; processes naming /tmp/ray-sgk 0
```

Verdict: all three registered runs are done with exit code 0.

# The nine checks of note §3

The reviewer's own readers are quoted by what they did. They were run from the session's scratchpad, not kept as scripts.
Checks 1 (final pass), 4 and 8 are written after the record exists.

## Check 2 — the stand-ins: PASS

`grep -nE 'mock|patch|setattr|monkey|sys\.modules' scripts/*.py`, and a grep for assignments to attributes. Every hit that acts:

| where | what it replaces | which stand-in |
|---|---|---|
| d28a_common.py `ExitTimes` | the exit-time object (e0, fractional depths), under prompt 28's `ExitAtStop` | §0.2 item 1 |
| d28a_common.py:232 `mock.patch.object(xp, "TOP_EFOLDS", int(n))` | the domain top, whole numbers only, asserts settings carry it | §0.2 item 2 |
| d28a_prod.py `with_stop` | the stop fields of a fixed-depth or minimum point | §0.2 item 3 |
| d28a_cells.py:127, d28a_fixture_cell.py:160 `ExitSwap` -> `Swap28a` | T's `Exit` in Part B | §0.2 item 4 |
| d28a_cells.py:129, d28a_fixture_cell.py:163 `gs.Exit` | G's exit object answers e0 | the user's Q1 answer |
| d28a_fixture_cell.py:171, 183 `TQ.exact_Tk_inputs` | the bypass, sentinels that raise on any read | the user's (B') answer |
| d28a_prod.py:181 `K_TOL` | the tight-K re-solve, by the uncached `build_exact_phase` | allowed by the note |
| d28a_fixture_cell.py:166, 178 `build_exact_phase` | a recorder: arguments and results unchanged | not a stand-in; for the failing-sector field the user asked for |
| build_d28a.py:108 `Q.adaptive_levin_sincos` | capture of the reference calls, prompt 28's method, restored in `finally` | not a stand-in; references only |

No file sets `TOP_EFOLDS` on disk (`git status --short` empty). The cache keeps the tops apart: `top_efolds` is in the settings
key, and K's step counts differ per top (LambdaCDM 1e5: 475, 696, 937 at tops 2, 1, 0).
`FakeRay` is not in 28a's scripts; it comes with prompt 28's imported ones.

## Check 3 — provenance: PASS

Every script hash on every record compared with the file on disk (28a's scripts, prompt 28's, and the five imported files):

```
place-prod    100 records: one value per script, all equal to disk; script_sha256 = d28a_prod_driver.py;   head 28a39abce, dirty False, tree_status_short '' on 100; 100/100 cell JSONs match cell_json_sha256
place-fixture 2472 records: one value per script, all equal to disk; script_sha256 = d28a_fixture_driver.py; head 28a39abce, dirty False, tree_status_short '' on 2472; 2472/2472 cell JSONs match
refs          64 records: one value per script, all equal to disk; script_sha256 = refs_d28a_driver.py;    head 28a39abce, dirty False, tree_status_short '' on 64
```

## Check 5, first half — today's stop: PASS

`p2_backgrounds.numeric_T_stop` called directly at three of production's k per model; z, T, T' compared as float.hex with the
record's `today` point and with its control:

```
LambdaCDM 192241.27  0x1.8b459a9dbcbc0p+31 0x1.95da2928ed234p-7 -0x1.3c48b937b8000p-50  equal, equal
LambdaCDM 6998470.2  0x1.c1add6220f7e0p+36 0x1.95da2efe88296p-7 -0x1.16045a4f34000p-55  equal, equal
LambdaCDM 183753779  0x1.70f72fd7ad1e0p+41 0x1.95da2ec7fd65cp-7 -0x1.52d5b66ce8000p-60  equal, equal
QCD       192241.27  0x1.b0021eb414d40p+31 0x1.8bd82456a37c1p-7 -0x1.00e275d5ee000p-50  equal, equal
QCD       6998470.2  0x1.eaed84ab62e80p+36 0x1.77372fbe5f0e9p-7 -0x1.5b39a439c0000p-59  equal, equal
QCD       183753779  0x1.07989a4849630p+42 0x1.843ece57d1329p-7 -0x1.80350ddc68000p-61  equal, equal
```

## Check 9 — the references: PASS

Re-scored from the readings' `value_30` with Decimal, by B2-AT-HEAD §7.2's rule (|value - ref| + scatter <= declared):

```
b=0 N=0.5 G-q-r: true 6.757e-27, scatter 1.533e-27, declared 2.225e-24, true/declared 0.003037 -> honest (the largest ratio of the 16)
b=0 N=0.5 G+q-r: true 1.071e-26, scatter 6.254e-28, declared 3.576e-24, true/declared 0.002994 -> honest
```

Both agree with `state/refs.md` (0.00304 and 0.00299).

## Check 5, second half — Part B at TOP_EFOLDS = 2 against prompt 28's checkpoint: PASS

Four cells run afresh with `d28a_fixture_cell.py --cell … --top 2 --out <scratchpad>`, compared as float.hex with
`docs/handover/t-stop-depth/out/run-fixture/checkpoint.jsonl` in total, total_abserr, numeric_quad, WKB_Levin, analytic_rad,
declared, N_plus_K, and the Levin regions, depth and converged flag. All fields equal on all four:

```
b=0   N=2.25 R together 980    total 0x1.04bd029c07358p-40
b=0   N=3.5  E together 980    total 0x1.04bc9b1139798p-40
b=0.2 N=2.25 R together 1e8    total 0x1.0d5273bb5e4dcp-91
b=0.2 N=3.5  R together 980    total 0x1.5ec4d1ec3d105p-38
```

The run's own cells at the same depths (top 0) were compared above: 568 of 568 equal.

## Check 6 — one cell re-run per part: PASS

Every leaf of the re-run's JSON compared with the run's, floats as float.hex:

```
Part A  LambdaCDM k_inv = 2.229829e6 (tops 2, 1, 0; 24 points): 45,846 leaves; 165 differ, all of them wall times, pid or date
Part B  b=0.2 N=1 R together 980 (top 0):                          421 leaves;  22 differ, all of them wall times, pid or load average
```

## Check 1 — scope: PASS

```
git status --short                 -> empty
git rev-parse HEAD                 -> 28a39abce36da236171babc9b5a4fe79e88ff878
find var -newer <dispatch marker, 2026-12-20 23:10:15> -type f, outside var/handover-28a/ and var/runs/handover-28a-*  -> nothing
processes naming /tmp/ray-sgk      -> 0 ; no lock was taken
```

## Check 4 — terms.md first: PASS

terms.md 2026-12-20 23:45:07.72, sha256 fc938b978520…, unchanged since, and the copy in out/state/ is the same file. The manifests are
23:45:18 (place-prod), 2026-12-21 11:31:58 (place-fixture) and 23:06:22 (refs). Its §C holds Q8-a to Q8-e, each a mechanical rule.

## Check 7 — the arithmetic: PASS

Recomputed from the checkpoint and the cell JSONs with the reviewer's own readers, not the agent's tables.

- **D, A_i, B_i** from K·total/predicted at four `together` 980 rungs (b=0 N=0.5; b=0.2 N=0.5; b=0 N=1; b=0.2 N=3.5). A_i = B_i within
  the declared errors for all five terms at each, and ΣA_i − D and ΣB_i − D below the largest |A_i|. At b=0, N=0.5:
  ```
  D = 2.194152e-08 ; A: f -2.657787e-10, Tnum 2.985159e-09, Tphase 1.557197e-08, Tamp 3.652903e-09, G 4.95e-14
  sumA-D = 2.783e-12 ; sumB-D = -2.772e-12 ; largest |A| 1.557e-08 ; N_E' - N_E = -1.74e-13
  ```
- **Over all rungs:** additive at 72 of 72, A_i = B_i at 360 of 360; median |D|, largest |D|, median |D|/S_N and the count of bounding terms
  equal table B.1 at all 18 (b, N). `Tphase` 324 below, 35 above, 1 undecided (largest 22.84 of its level); `Tamp` 353, 6, 1 (largest 2.25).
- **Q4's crossing**, first label going shallower from z_e4 at which (c) > (b), LambdaCDM and QCD k = 6.998e6: `N=1` and `N=1.5` in T; `N=1.25`
  and `N=1.25` in dT/dz. The counts over all 50 k equal the record's in both models and both quantities.
- **The criteria**, applied by my reader to the cell JSONs:
  ```
  Q8-a LambdaCDM N=1.5   QCD max#2 (39 of 50; no shallower label exceeds 38)
  Q8-b LambdaCDM N=1.5   QCD N=0.75
  Q8-c LambdaCDM N=1.5   QCD N=0
  Q8-d LambdaCDM N=1.5   QCD N=1.5
  Q8-e b=0 N=0.75        b=0.2 N=0.75
  ```
  All equal the record's. **Correction:** the reviewer's interim message gave Q8-e as N = 1.0. That is the least median |D|; the criterion is |D|/S_N.
- **Also checked:** the search from z_e0 raises at 100 of 100, and from z_e1 misses at the six QCD k the record names; omega_eff^2 < 0 at N = 1 at QCD
  k = 6.998e6 only; Q5's factors 13.9 and 15.2; the newly-in-band counts 11, 21, 27, 32; the direct evaluation's 1.55e-9 and 2.66e-8.

## Check 8 — the record: DOES NOT PASS AS WRITTEN (wording only; no figure in a table is wrong)

Met: Q1–Q9 come first; every pick is what the tables give; no recommendation (a word search and a reading); the log has §5.1's sections with every
deviation classified; all 17 relative links resolve as from docs/handover/ and docs/handover/t-hand-over-place/. Not met:

1. **Q6 contradicts its own table B.4 at b = 0, N = 0.5.** It says `Tphase` is above L_phase on `q-smooth` "at N <= 1.25 at both b". At b = 0, N = 0.5 it is
   below: the largest is 0.522 of the level. It is above at b = 0 at N = 0.75, 1.0, 1.25 and at b = 0.2 at N = 0.5 to 1.25. The same statement is in §8, Part B
   item 2; in issues.md I4; and in log.md's "Observations not acted on".
2. **Q8-b's flat stretch on QCD is understated where the user decides.** Q8, §5 and §7.1 say flat "to N=1.5". §1 of the record says N=0.75 to `max#1`, and that is
   right: the median of S runs from 6.608177e-6 to 6.609305e-6 over that whole stretch (1.7 parts in 10^4). It includes `min#1`, one of the options.
3. **§4 does not stand alone in two places.** Q8-e uses S_N, which the record defines nowhere (it is in prompt 25's terms.md §2). Q8-a uses "prompt 18's bar",
   which §4 does not define; §7's table of limits does.

Smaller: Q4 says the consumer's omega "is worst at the switch node". On LambdaCDM that is 1,199 of 1,200 points, but on QCD 987 of 1,200 (322 of 350 at N <= 1.5).

Nothing was changed. By the orchestrator rule "stop rather than repair", who corrects these is the user's to say.

## The verdict

| check | verdict |
|---|---|
| 1 scope | pass |
| 2 stand-ins | pass: §0.2's four, FakeRay, the tight-K re-solve, and the two the user approved |
| 3 provenance | pass, 2,636 records |
| 4 terms.md first | pass |
| 5 controls | pass |
| 6 re-runs | pass |
| 7 arithmetic | pass |
| 8 the record | **does not pass as written**: three corrections of wording |
| 9 references | pass, 16 of 16 honest |

**STOP on check 8.** The measurements stand. The record needs the three corrections before the decisions are read from it, or with them read beside it.
