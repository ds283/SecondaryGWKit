# levin-phase-floor 08, Part A″: verification

Every check was run on the Mac Studio (mps026298) on 2026-12-01. The outputs are in `out/cmd/` (named below) and
`out/commands.log`.

## The tree and the main checkout

- The worktree `/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-6afe63f` is at `6afe63f65d16a241f30279250678a398c9642ac7`
  (the dispatch SHA). `git status --short --ignored` was empty at the start and is empty at the end, so nothing was
  written there (every Python process ran with `-B` and `PYTHONDONTWRITEBYTECODE=1`).
- `git diff --stat 2e6fee05 HEAD -- AdaptiveLevin ComputeTargets LiouvilleGreen tools` is empty: the code is 07d's.
  `AdaptiveLevin/levin_quadrature.py` SHA-256 `90e2cd3ab17747b55cdfa36a5efaa6b409d360fb714be0fa88ac0a6bc90979fd`;
  `tools/filon_reference.py` `d37e633bf54a179114b2462529eaaa3836cccff8fe22e0250e6d36d61992c7be`.
- The main checkout is at `28ebaf0743e0555fb2c4512ce714884005a60eff`, `git status --short` empty, at the start and at
  the end. No git command that writes was run anywhere (every git call was a read, with `--no-optional-locks`).
- Every output header (prov_add.header_dict) records the writing script's SHA-256, its inputs' SHA-256, both HEADs and
  both statuses.

## The protected inputs unchanged (`01-protected-before`, `14-protected-after`, `15-protected-compare`)

`scripts/protected_add.py` hashed every file (SHA-256 and size) under:
- Part A's records, `var/levin-phase-floor-08/measurement/`;
- Part A's ten run directories, `var/runs/levin-phase-floor-08-*` (excluding this addendum's `-add-` runs);
- 07d Part A′'s V93T10 replay records, `var/levin-phase-floor-07d/measurement-a2/out/replays/V93T10/`;
- A3 v2's scratch copy, `var/levin-phase-floor-06/wider/state/a3v2_copy/`, against its certification
  (`copy_files_certified.txt`): 5 files, 0 differing, before and after.

The snapshot before (11:33Z, before any run) and the snapshot after (13:34Z, after every run and the scoring) each hold
39,551 files: **0 added, 0 removed, 0 changed.** The capture blobs this addendum read (07d's and Part A's capture
pickles) are SHA-256-checked by `replay_07d.load_capture` on every load.

## Ray and the lock

No Ray process at any time. Every result record has `ray_initialized` False. `raypoolkit.rehearsal_lock ray-processes
--ray-temp-dir /tmp/ray-sgk`, run as a command of its own at the end, lists nothing (log deviation 13). No lock was
taken. No store was opened.

## The variants

- `state/variants_add.json`: VKD and VKDV are Part A's files, SHA-256 `024654ec…` and `3c4bd526…`, checked against Part
  A's `variants_08.json` and against the files on disk before use. Each replay record holds `module_sha256` and the
  variant loader's evidence (`sha256_now`, `sys_modules_is_variant`, `package_function_is_variants`).
- VKDH5 `77b9b1134762…`, VKDH20 `d482622bf6ff…`, VKDH60 `648c8cc9a3fa…` (full digests in `variants_add.json`).
  `out/variants/ast_check_add.txt` (`05-ast-check`): each hybrid's diff against VKDV has +3 / −2 lines, every added
  line marked "prompt 08 addendum"; with its three changes undone (the value condition's added operand, `_VARIANT_08`,
  the new constant), its AST equals VKDV's. VKD's AST equals VKDV's with its two constants set to VKDV's. **ALL PASS.**

## The knots (`add-knots` run; `09-knots-table`)

4,294 calls, every part exit 0. On the 2,534 calls Part A's reader read, the new list equals the old by hex on all
2,534 and differs on 0. Every call's new list has its SHA-256 in `state/knots/` and `state/knots_lists_add.json`. Every
replay record holds the SHA-256 of the list it supplied, and `replay_add.py` refused to run a call whose list differed
from the knot pass's (none did).

## The reproduction (`add-replay` run, stages VKD and VKDV)

At VKD and VKDV, every group call and every analytic call Part A's reader read (Part A's record `knots_supplied` True)
was compared with Part A's record of that call at that code. The keys were `replay` (value, abserr, num_regions,
max_depth, converged, the two refusal counts and the chase stop's three counts), `extra_08`, `num_subregion_solves`,
`num_untrusted_regions`, `num_cc_solves`, `n_knots`, `knots_supplied`, every returned leaf (`leaves`), `equals_record`
and `keys_differing_from_record`. **VKD: 2,534 equal, 0 differ; VKDV: 2,534 equal, 0 differ** (12 parts, each printing
"0 fail to reproduce Part A's record", exit 0). The other 1,760 are not compared (they now receive knots).

## The runs

`runregistrykit list`: `levin-phase-floor-08-add-knots-20261201T113824` done 6/6;
`levin-phase-floor-08-add-replay-20261201T114203` done 30/30; 129 runs, all finished. Each was launched detached
(`nohup sh -c`, manifest first, pid recorded), checked once, and waited on by one background `kill -0` loop.

## The scoring

- The leaf table's K-against-Q counts, pooled over sample and carriers, equal the orchestrator's
  `orchestrator_check/k_own_error/k_vs_q_leaves.out` band by band (1: 9 / 9; 2–4: 15 / 33; 5–19: 55 / 36; 20–59:
  101 / 23; 60+: 205 / 0).
- Part A's VKD(A) and VKDV(A), scored here by this addendum's script, give Part A's table 4 (492 / 0 / 1, no convergence
  change).
- The rule's own scored set over this addendum's codes equals Part A's 493.
