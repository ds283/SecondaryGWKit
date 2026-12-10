# Orchestrator — prompt 09, what a row requests, and what a row's `total_converged` says

Read [`README.md`](README.md) in this directory first: it holds the rules that bind you.
**You do not write code**, and the deliberate breakages are the agent's, not yours.

**The prompt:** [`prompts/levin-phase-floor/09-row-bound-and-row-converged.md`](../09-row-bound-and-row-converged.md).

**Board item:** 09. **Model:** Opus, for every agent; you review on whatever model you were started with.

**Closes, in its records commit, on the user's word,** each under the prompt header's condition:
- `[08D-atol-share-is-formed-in-unscaled-units]`;
- `[08D-total-converged-does-not-speak-for-numeric-quad]`;
- `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`;
- `[08D-numeric-quad-moves-beyond-its-declared-error-between-rtols]`.

The prompt runs in four parts:
- **Part 0 (prompt §1), A3 v2's scratch copy rebuilt, and Part A (prompt §2), the measurement,** both on the Mac
  Studio, run by one measuring session in a worktree at the dispatch SHA. Part 0 runs first, and only if the user
  has given their word for it. Part A ends at gate G4. This note's §A.
- **Part B (prompt §3), the code,** on the laptop: a fresh-context subagent in the main checkout, one commit. This
  note's §B.
- **Part C (prompt §4),** on the Mac Studio: R35 under the lock, and a census only if G4's choice changes a call's
  request. This note's §C, completed by an addendum at its dispatch.

## 0. The order, and why

1. **Part 0 before Part A,** because Part A's replays and references read A3 v2's rows. No tree after 06 can open
   A3 v2 itself.
2. **At G4,** relay the agent's tables **as it wrote them**, with your own re-scoring beside them (§A.3). Then
   write the board's §2.5, **Gate G4**, with the evidence and your recommendation kept apart, as G3's §2.4 was.
   The user chooses. Write prompt §3 and §8 from the choice and show the text to the user. It is committed and
   pushed on their word, and that commit is Part B's dispatch SHA.
3. **Part B lands before Part C starts.**
4. **Every tree on the Mac Studio is a worktree.**
   - The main checkout there supplies the venv, the stores, `var/` and the registry, and never moves while
     anything runs.
   - Git there is read with `--no-optional-locks`.
   - Only the laptop writes git on the Mac Studio: `fetch`, `worktree add` and `remove`.
5. **Read-only throughout:**
   - A3 v2 in `var/datastores/`;
   - 06's retired copy directory `var/levin-phase-floor-06/wider/state/` (its sidecar is the retirement record);
   - R34's store `var/datastores/levin-phase-floor-08-r34*`;
   - 08's census run directory, and everything under `var/levin-phase-floor-08/`.
6. **The Mac Studio is shared.** No part is dispatched until the user says it is free. Part C's R35 needs the
   shared rehearsal lock; exit 3 from `acquire` means stop and ask (`CLAUDE.md`).
7. **After 09,** remind the user that the rebuilt copy is still live and is theirs to retire (prompt §1).

### 0.1 What 08 taught, which this note carries

- **The copy is named in four places, and each is a record.** 08's census `prov.py` (line 497) and Part D's
  `h/prov.py` (line 497) and `h/refs_common.py` (line 105) all point at 06's directory. Part A copies them and changes
  only the copy's path to `var/levin-phase-floor-09/a3v2_copy/`, each change marked "prompt 09". A harness that
  still names 06's directory fails to open, because nothing is there but the sidecar.
- **`0e32f24a…` is both A3 v2's fingerprint and the copy's** (06's `wider/log.md` lines 12 and 225). An added
  nullable column changes no identity, tag or row count. The fingerprint therefore certifies that the copy holds
  A3 v2's rows; only §1's byte check or `certify_copy.py` certifies their values.
- **A dispatch names a launcher by the parent run's recorded command line.** R35's brief quotes R34's, from
  `docs/levin-phase-floor/08/rehearsal/out/r34_launch_check.txt`.
- **Brief the review's write paths explicitly,** including its own records directory.
- **A projection costs every reference rule it runs.**
- **`ray-processes` lists the shell that names `/tmp/ray-sgk`.** Run it as a command of its own.

## A. Part 0 and Part A — on the Mac Studio

### A.0 Facts checked by the laptop orchestrator at `a0091b14`, 2026-12-09 19:12Z

Read-only, over `ssh macstudio-tunnel`:
- **The main checkout** is `handover-remedial` at `48b93a2cb`, clean, and the only worktree.
- **The registry** holds 141 runs, all finished. **The lock** is free (`~/.raypoolkit/rehearsal-lock` does not
  exist), and no Ray process of `/tmp/ray-sgk` runs.
- **No `var/levin-phase-floor-09`** exists. 64 GiB are free.
- **The machine:** load 4.7 on 10 cores. Another project's Python 3.14 process has used one core for 2 days 11
  hours, and OrbStack one more.
- **A3 v2** is in `var/datastores/` as five files and a sidecar, unchanged since 08.
- **06's copy directory** `var/levin-phase-floor-06/wider/state/a3v2_copy/` holds only the retired sidecar
  `handover-A3-v2-lambdacdm.manifest.json`.
- **08's census run directory** `levin-phase-floor-08-census-20261202T184219` holds 150 files. Its `checkpoint.jsonl`
  is 3,775,913,334 bytes; it is hashed against `8817b441…` at §A.1.
- **Part D's index** `var/levin-phase-floor-08/factfinding/state/index/` holds `calls.jsonl` (593 MB), `rows.jsonl`
  and `leaves.json`. Each equals its SHA-256 in `docs/levin-phase-floor/08/factfinding/KEPT_ON_MAC_STUDIO.txt`.
  `header.json` (880 bytes) is not listed there.
- **R34's store** `var/datastores/levin-phase-floor-08-r34*` has five files, present.
- **06's copy scripts** (`docs/levin-phase-floor/06/wider/scripts/`):
  - `make_copy.py` writes into `WIDER / "state" / "a3v2_copy"` and refuses a non-empty directory;
  - `certify_copy.py` reads the same path;
  - both take `STORE_DIR` and `WIDER` from 06's `prov.py`;
  - `fingerprint_copy.py` takes the primary's path as its argument.

  Part 0 copies them and changes only the copy's directory, each change marked "prompt 09".

### A.1 Before you dispatch

1. **The dispatch SHA.** This note is committed and pushed, and that commit is the dispatch SHA.
2. **The user's two words:** that the Mac Studio is free, and that Part 0 may rebuild the copy. Quote both in the
   brief. Without the second, Part A runs only what needs no copy: §2.1 and the record-level half of §2.3. It
   stops before the rest, and reports.
3. **On the Mac Studio, read-only:**
   - repeat §A.0's checks;
   - hash 08's census checkpoint against `8817b441…`, and its run files against
     `docs/levin-phase-floor/08/census/out/census_run_files.sha256`;
   - record the load and free disk.
4. **The worktree:** `git fetch origin` in the Mac Studio main checkout, then
   `git worktree add --detach ../SecondaryGWKit-lpf09-<dispatch short SHA> <dispatch SHA>`, with no venv in it.
5. **The marker:** `touch` a file in your scratchpad, and record the time on the Mac Studio.

### A.2 Dispatch

Start one Claude Code session on the Mac Studio, in the worktree, on Opus, with
`mcp__ccd_session__start_session`, over the saved `MacStudio` SSH connection. Its brief includes:
- **Scope:** prompt §1 and §2 are its whole scope.
- **Context:** §A.0, §0.1's first two items, the dispatch SHA, and the user's words quoted.
- **These rules:**
  - **Every command** runs with its cwd in the worktree. It calls the main checkout's `venv/bin/python` by its
    absolute path, with `PYTHONPATH` set to the worktree, and with `-B`. Nothing is written in the worktree.
  - **It writes only** `var/levin-phase-floor-09/` and its own registered run directories (slugs `a-*`). No Ray and
    no lock. The only store it opens is the rebuilt copy, read-only after certification. It never writes to A3 v2.
  - **`--cpus 6`**, with at most six worker processes, and fewer if the load it sees leaves fewer than six cores free.
    It says what it chose.
  - **Anything over ten minutes** runs as a registered detached run: launched, checked once, and waited on by one
    background `kill -0` loop. Nothing runs unregistered beyond a smoke test.
  - **Projections first,** with every reference rule costed, reported to you before any reading. More than 24 hours
    in all is a stop.
  - **Every draw's seed** is written to `state/` before the draw, and every selection is saved before any solve.
  - **Its records:**
    - `log.md` in README §5.1's form, with every deviation numbered and classified;
    - `verification.md` and `issues.md`;
    - `out/`, `scripts/` (Part 0's copies of 06's scripts under `scripts/copy/`) and `state/`;
    - `KEPT_ON_MAC_STUDIO.txt`, listing every pickle and every file over 2 MB with SHA-256 and size.
  - **It registers the copy** with `python -m runregistrykit store create` once certified, and does not retire it.
  - **It stops** at prompt §2.6, and at any of §6's Part 0 and Part A conditions, and reports to the laptop
    session. It recommends nothing.

### A.3 At G4, before you relay

Read over `ssh macstudio-tunnel`, read-only, with scratch readers of your own:
1. **Scope:**
   - `find var -newer <marker>` lists only the agent's paths;
   - the worktree's `git status --short --ignored` is empty;
   - A3 v2, 06's sidecar, R34's store and 08's index are unchanged.
2. **Part 0:** the copy's five files hashed yourself against `01_sha256_before.txt`. If the copy was certified by
   §1's second check, `fingerprint_copy.py` is re-run yourself, and `certify_copy.py`'s verdict re-read.
3. **Replays:** three calls re-run at 08's code yourself, one in the top $z_{\rm response}$ band, compared with
   08's census record in `float.hex`.
4. **A-rec:** candidates (b) and (c) re-counted at one rtol by your own reader over `calls.jsonl`, in exact
   `Fraction`s.
5. **A-run:**
   - the sample re-drawn from its seed;
   - two calls re-run under each candidate yourself, each equal to the agent's record.
6. **B-rec:**
   - three rows' `numeric_quad` replayed with `full_output` yourself, equal to 08's value and `abserr`;
   - F1–F5 re-counted at one rtol;
   - on two cancelling rows, the tighter `rtol` re-derived from $C_{\rm sum}$.
7. **C-ref:**
   - the 49 rows re-identified from 08's `D-rtol.md`, and the control re-drawn from its seed;
   - two references repeated yourself by an independent rule, each agreeing within the agent's stated reference
     error.

### A.4 The G4 write-up, and after the user's choice

Copy Part 0's and Part A's records back as 08's were: no pickles, and nothing over 2 MB, by a list made first and
decided for what is worth keeping in git, each file checked by SHA-256. Write the board's §2.5, **Gate G4: the row's
bound and its flag**. It holds Q-A, Q-B and Q-C, each with Part A's evidence and its options, and your recommendation
apart from the evidence. Commit the records and the write-up, and push on the user's word.

**The user answers G4.** Write prompt §3 and §8 from their words, quoted. They cover:
- the bound chosen, its units, and where `QuadSourceIntegral` forms it;
- the row-level flag chosen: what it tests, where it is stored, and what `total_converged` then means;
- any new column, with its factory and readers;
- `DEFAULT_QUADRATURE_ATOL`'s comment, and `total_converged`'s docstring;
- the tests and breakages;
- Part C's predictions: R35's touched classes; whether a census runs, with its predictions if it does.

Show the text to the user. On their word, commit and push it; that commit is Part B's dispatch SHA.

## B. Part B — the code, on the laptop

As 08's §B, with prompt §3 as amended in place of 08's §1:
- one fresh-context Opus subagent in the main checkout at `HEAD`, given only the prompt;
- one commit;
- the seven roots run before and after, rising only by the tests added;
- breakages applied by the agent only after the roots finish.

Review:
- the diff stays inside §3's files;
- each breakage is caught;
- the docstring and comment conclude what §3 says;
- the board and `docs/OPEN_ISSUES.md` move in the same commit.

The relaxed stop rule of 08b and 08c applies (prompt §3).

## C. Part C — R35, and a census if one is needed, on the Mac Studio

Written as an addendum at dispatch, after Part B is pushed, on the user's word that the Mac Studio is free. It
names:
- the tree;
- R35's command line, from R34's (§0.1);
- the lock protocol;
- the comparison with `tools/store_value_diff.py`, and the touched classes from §8;
- if a census runs, 08's harness with the copy's path as §0.1, and its predictions.

## 5. Stop and ask the user

- Always at G4.
- Before any dispatch, for the word that the Mac Studio is free; and before Part 0, for the word to rebuild the
  copy.
- At any stop condition of prompt §6 that an agent reports, with the agent's words.
- When a premise this note or the prompt states is found false at a dispatch.
- Before any write outside the paths named here, any deletion, and any push.

## Addendum: at G4, 2026-12-10

*Parts 0 and A done.* No stop condition was met. The divisor question was relayed and answered: *"Yes, go with C_sum and
the separate table"*. §A.3's checks were run by a review subagent, read-only first and then with re-runs on the user's
word, and every one agrees (`docs/levin-phase-floor/09/orchestrator_check/`). The records are copied back as §A.4 says,
and G4 is written up as the board's §2.5. Next: the user's answer; prompt §3 and §8 from it.

## Addendum: G4 answered, 2026-12-10

The user accepted the recommendation as given (*"Yes, I accept all those recommendations."*). It is written into prompt
§8. §B above stands with these changes:
- **Dispatch.** The agent is given prompt §3 and §8.2. Its files are those §8.2 names:
  - `Quadrature/simple_quadrature.py`, `ComputeTargets/QuadSourceIntegral.py` and `ObjectFactories/QuadSourceIntegral.py`;
  - `config/defaults.py` and `docs/TOLERANCE-PROVENANCE.md`;
  - the tests;
  - the records under `docs/levin-phase-floor/09/code/`;
  - its own log section, row and `CLAUDE.md` only if it adds record scripts that are to be left unformatted.
- **Review, added to §B's:**
  - §8.2 item 5's AST comparison lists only nodes of items 1 and 2;
  - the stand-ins' outputs are equal by `float.hex`;
  - breakages (i)–(v) are each caught;
  - `_three_bessel_quad`'s test is unchanged.
- **Issues.** Part B's commit moves no issue: §8.4 closes the three ruled issues in Part C's records commit. The
  review's "the board and `docs/OPEN_ISSUES.md` move in the same commit" reads, for Part B, as its own row and
  nothing in §3/§4.
- **Part C** is §8.3: R35 against R34 with P1–P5, no census, by a further addendum written after Part B's push.
