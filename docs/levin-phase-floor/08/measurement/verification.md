# levin-phase-floor 08 Part A: verification

Every check below was made on the Mac Studio (mps026298) by the measuring agent; each command's output is in `out/cmd/`.

## Scope and inputs

- **The tree:** the worktree `/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-b97e619` at `b97e6198`; its
  `AdaptiveLevin/levin_quadrature.py` `90e2cd3ab177…` (07d's, `2e6fee05`) and `tools/filon_reference.py` `d37e633b…`;
  `git diff --stat 2e6fee05 HEAD -- AdaptiveLevin ComputeTargets LiouvilleGreen tools` empty. `status --short --ignored`
  empty at the start and at the end (`out/protected_after.txt`). Every leaf, replay and capture record carries the module's
  SHA-256 (or checks it before running: `prov08.check_module`, `replay_08.py`'s tree check, the census worker's tree
  evidence in every capture and knot job).
- **The main checkout:** `28ebaf07`, `status --short` empty, at the start and at the end.
- **The protected inputs, at the end** (`scripts/protected_08.py`, `out/protected_after.txt`): **4,391 files, 0 differ** —
  07d's census run directory (154 files of its KEPT list's run-directory section, checkpoint `529ed915…` among them),
  refs7's kept files, Part A′'s V93T10 replay records (4,220 listed), and A3 v2's scratch copy against
  `copy_files_certified.txt` (5 files). The orchestrator's check at the marker (12:03:47Z) found them all OK before.
- **Writes:** only `var/levin-phase-floor-08/measurement/` and the ten registered run directories
  `var/runs/levin-phase-floor-08-*`. The run directories of 07a–07d, refs7, diag5, `var/levin-phase-floor-07*` and R29–R33
  were read only (the census run directory, refs7's state and Part A′'s and 07d Part A's records). No store was opened
  but the scratch copy, read only, through the census harness's stand-in pool (`open_readonly_pool`).
- **Ray:** never started; every replay record has `ray_initialized` false; no Ray process at the end. `/tmp/ray-sgk`
  exists from earlier work and was not touched. No lock taken.
- **The registry:** 117 runs, all finished, at the start; 127, all finished, at the end (`runregistrykit list`). Each of
  this Part's ten runs: manifest first, detached, pid recorded, checked once after launch, waited on by one background
  `kill -0` loop on its sh's pid; all `done`, every command exit 0.
- **Processes:** six computing processes at most, except deviation 7 of the log (a probe launched as six background
  commands alongside nothing else).

## Reproduction (prompt section 2: a replay that does not reproduce is a stop — none)

- **Calls, at 07d's code:** 4,294 of 4,294 (`out/cmd/replay/replay-tree-p*.txt`: "716 of 716 equal their record" x4,
  "715 of 715" x2). 4,220 against Part A′'s V93T10 replay records: value, abserr, num_regions, max_depth, converged, the
  two refusal counts, the chase stop's three counts (hex/ints) and every returned leaf's record (Part A′'s
  `leaf_records`); 74 against 07d's census checkpoint: value and abserr by hex, converged, num_regions, max_depth.
- **Leaves:** 2,619 of 2,619 07d leaves measured in B-M reproduce the census's region arrays by hex in V_P, Q, δ1, δ2, r and
  the own solve's phase_span V before anything else is read (`leaf_bm_08.py` item 0).
- **Captures:** 18,560 units in the knot pass and 2,381 captured calls, every call's span (hex), notify_label and atol
  (hex) and the number of calls equal to 07d's census checkpoint record (0 unmatched, 0 errors).
- **Knot counts:** the reader's counts on diag5's carrying leaves equal diag5's (137, 103, 82, 103, 79; `out/cmd/03b`,
  `03c`); V/π and r of the carriers equal diag5's.

## The leaf references

- v4 exactly as Part A′'s `leafref_v4.py` (copied byte for byte; SHA-256 in every record header), with diag5's `one_leaf`
  (byte for byte) taking ref48 where v4 did not settle; the second 48-point pass by `ref48_add.py`'s `gl` (byte for byte),
  by the rule fixed in `state/rule_ref48_and_topup_08.md` before it ran. Each leaf's v4 verdict is kept beside its final
  one (`out/bm_leaves.json` `verdict_Q_v4`).
- The carriers' true errors at 07d's code equal diag5's: |te_Q|/e′ 15.0, 11.1, 8.9, 6.6, 2.6 on 12977 #3, 33853 #4,
  37337 #1, 12591 #5, 33699 #4 (diag5: 15.0, 11.1, 8.9, 6.6, 2.6).

## (Rb)

- 72 of 72 commands exit 0; every reading checked by `score_rb_08.py` (refs7's checks: the tool's SHA-256 and path, the
  capture's SHA-256 in every reading, the spec unchanged, one piece spanning the captured span, split ratio 1.8, QAWO
  route B, Ray uninitialised, value_30 rounding to value_hex): **no problem**. Every spread is at most 0.0045 of its call's
  abserr at 07d's code, so all 30 are scored at both rtols.

## The arithmetic

- Every error te = value − reference, and every ratio and verdict, is formed in exact `Fraction`s from doubles (hex) and
  from the readings' 30-digit decimals (`Decimal`, 60 digits; mpmath at 40 digits in `score_variants_08.py`, as
  `score_a2.py`).
- Table 4's scoring rule is Part A′'s (`score_a2.py`): spread ≤ min abserr / 100 over the codes scored for Part A's and
  refs7's references; (Rb)'s, spread < min abserr / 10 (prompt section 2.1).

## Seeds and selections

- `state/seeds_08.json` (`6b42acd7…`, mode 0444) was written at 12:31:34Z, before either draw; `state/sample_bm_order.json`
  (`925f3ee5…`, 0444) and `state/selection_rb.json` (0444) were written before any of their leaves or calls was solved.
  `select_sample_08.py` and `select_rb_08.py` re-draw them from the seed (numpy `default_rng([seed, s])`).
- `state/columns_tables.md` was written before any variant existed.
