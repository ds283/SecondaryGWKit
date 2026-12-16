# Orchestrator note — prompt 24, certify the phase repair

**Prompt:** [`../24-certify-the-phase-repair.md`](../24-certify-the-phase-repair.md) · **Written:** 2026-12-16 ·
**Runs:**
- **Part A** on the laptop, in a worktree of its own: Ray-free, no lock, `StoreFixtures/` only;
- **Part B** on the Mac Studio, under the rehearsal lock: four builds, about 4–6 h in all.

It changes no production code. **Two stops are planned:** after Part A, to review it and agree the Mac Studio window
with the user; and after Part B, to put the certificate to the user.

## 0. Before dispatch

- **The dispatch SHA** is `handover-remedial`'s head at dispatch. It must hold this note and the prompt
  (`93fff322e`) and the rectifier's removal (`eba7455b6`). Part A runs on the laptop and needs no push.
- **Prompt 14 is paused** at its Part A stop, in `../SecondaryGWKit-handover-14` on `handover-14-b2a`, with
  uncommitted Part A edits. **Do not touch that worktree.**
- **Commit by explicit path. Never push without the user's word.** Part B needs Part A's commit on `origin`, so the
  push is put to the user at the first stop.
- **The user's window.** The Mac Studio is the user's from 16:00 on 2026-12-16 for a few hours, for a large `ollama`
  model. At each Part B dispatch, ask the user for the latest time the Mac Studio may be busy, and pass it to Part B
  as its window (prompt §2.1). Nothing is launched there before the user says so.

## 1. Part A

**Set-up.** Make a worktree `../SecondaryGWKit-handover-24` on a new branch `handover-24-cert` at the dispatch SHA,
and symlink the venv (memory `worktree-venv-symlink`). The subagent also needs a worktree at `261f53eb0` for §1.4
item 1. It makes it under `var/handover-24-scratch/`, and removes it before it reports.

**Dispatch** one Opus subagent with prompt §0–§1 and §5's stops that apply to Part A. Tell it:
- to stop at §1.5 and not continue to Part B;
- not to commit;
- that `datastorekit` is never patched (CLAUDE.md), and that a need for it is a stop.

**Review, six checks:**
1. **`dependencies.md` against the code.** Pick five classes, at least two "outside" and two "inside", and check each
   row's cited lines at HEAD and at `261f53eb0`. Confirm that `QuadSource` reads numerical $T$ only.
2. **`predictions.md` predates the tool's last edit.** Check its mtime and SHA-256 in the log. Each P3 figure must
   trace to a line of prompt 22's or 23's records.
3. **The tool runs at `261f53eb0`.** Repeat the subagent's check yourself, in a fresh worktree there, on a fixture
   built there. The reading's SHA-256 must match the log's.
4. **The pairing.** Build two fixture stores yourself that differ only by a renamed key column and a replaced solver
   row:
   - the right `--pair` pairs every row and every descendant;
   - with it omitted, the descendants are unpaired;
   - a one-ulp change planted in a descendant's value is found.
5. **Mutations.** Re-run two of the subagent's mutations, and confirm that each fails.
6. **Scope and suites.** `git diff --stat` matches §1.5 item 5. Run the `tools` root and every root that imports the
   tool, and `black --check`.

**Then commit Part A** in the worktree, fast-forward `handover-remedial` to it, and remove the worktree. Put to the
user, in plain text:
- what the tool now does;
- the predictions, in one line each;
- the cost of Part B (the LambdaCDM pair about 2 h; the QCD pair unmeasured, and likely 2–4 h);
- **two questions:** may Part A's commit be pushed, and what window may Part B use?

## 2. Part B

**Dispatch** only on the user's word, and inside the window they give. Follow memory `mac-studio-build-host`:
- start a Claude session over the saved `MacStudio` SSH connection (start_session, target `ssh`, host `MacStudio`);
- give it prompt §2 and §5, the window, the pushed SHA, and R35's path;
- Part B commits nothing. Its records go under `var/handover-24/` on the Mac Studio, and the laptop copies them back.

The Mac Studio checkout itself is only fast-forwarded, and only before the session starts: `git fetch` and
`git merge --ff-only`, after a `git status` that shows it clean. Part B's two worktrees are its own.

**If the window ends between the pairs,** Part B stops after the LambdaCDM pair's readings, releases the lock and
reports. The QCD pair is a second dispatch, in a window the user names.

**Review, seven checks** (on the copied-back records, and over SSH where a file stays on the Mac Studio):
1. **The lock and the registry.** Every step is in the log with its time. `runregistrykit list` on the Mac Studio
   shows every run `done` and nothing `running`. `raypoolkit.rehearsal_lock status` shows the lock free.
2. **The argv.** L-b against R35's manifest: equal but for the names, or the deviation explained. The two halves of
   each pair are equal but for the names.
3. **P1, recomputed.** Re-run one comparison yourself from the two readings on the Mac Studio, with the specs
   verbatim, and compare the exit code and the report's class totals.
4. **P2.** Every unpaired row is in the predicted list.
5. **P3 and P4.** Pick the three largest moves per pair and trace each to its row and its prediction. Recount Q4's
   pieces for one QCD $k$ from the after store.
6. **The readers and the stores.** Hashes before and after; R35 untouched against its `KEPT` list.
7. **Provenance.** Each output names its tree, store and reading SHA-256. The scripts are byte-identical to what ran.

## 3. After Part B

**Make the records commit** on `handover-remedial`. It holds:
- the records;
- the log's Part B section;
- the board (row and item 24, the phase repair's completion line, §3/§4);
- `docs/OPEN_ISSUES.md`;
- this README's row;
- CLAUDE.md's black paragraph for `docs/handover/certification/scripts/`.

**Put the result to the user** in plain terms:
- each pair, and whether it certifies;
- what moved, and by how much against prediction;
- the cost;
- anything opened.

**Then** suggest the re-planning pass for what is left of `handover` (the earlier sketch: resume prompt 14, E1/E2,
the unprompted groupings, then acceptance).

## 4. Stops

The prompt's §5 stops, relayed to the user as they are, plus these:
- the lock is held when Part B starts;
- the Mac Studio checkout is not clean;
- the user has not given a window.

Never `ray stop`. A `SIGKILL`ed build follows CLAUDE.md rule 5: a person runs `end`, then `ray-processes` is checked.
