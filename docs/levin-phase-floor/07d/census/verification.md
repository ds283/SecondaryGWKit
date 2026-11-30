### 7d.6 — the census (Part C §6), verification by the census agent

Records: `07d/census/` (this directory's `log.md`, `out/`, `scripts/`, `state/`). Links are in the `07d/…` form.

**The trees.**
- **h** is the worktree `SecondaryGWKit-lpf07d-80804e7` at `80804e75`. It is clean with `--ignored`, with no
  `__pycache__`:
  - at the start (`07d/census/out/cmd/01_gate_trees.txt`);
  - before K0 (`20`);
  - at stop 2 (`31_state_at_stop2.txt`);
  - at the end (`66_state_end.txt`: 0 lines).
- Its `levin_quadrature.py` is `90e2cd3a…`, `2e6fee05`'s. `git diff --stat 2e6fee05 80804e75 -- . ':!docs' ':!prompts'`
  is empty.
- **The main checkout** is at `28ebaf07`, clean, not moved. Git was read with `--no-optional-locks` only. Nothing was
  written in any tree.

**Gate Z0.**
1. **S0′:** `git diff --stat 67b5af74 ca1d8cfa -- . ':!docs' ':!prompts'` lists `CLAUDE.md` alone.
   - The parent's module is `67b5af74`'s byte for byte, `d141a80b…`, blob `0c4d1b30`
     (`07d/census/out/z0/z0a_ast.txt`, `07d/census/out/cmd/03_parent_module.txt`).
   - The K0 workers at the parent loaded no file of h that differs from the parent or from 07c's census tree, and not
     h's own module (`07d/census/out/z0/z0a_imports.txt`).
2. **K0 at the parent:** 100 of 100 units bit-identical to 07c's census, the four new count keys set aside
   (`07d/census/out/k0/compare_z0b.json`).
3. **The instrument:** `h-1e-7-0-12851` (acted in 21 of 21 calls) and `h-1e-7-2-1634` (20 of 23 calls untouched) are
   IDENTICAL on and off (`07d/census/out/z0c3/compare_instr.json`). The quiet unit's reading was accepted by the user at
   stop 2.
4. **Determinism:** `h-1e-7-0-12851`, run twice, IDENTICAL (`07d/census/out/z0c4/compare_det.json`).
5. **The projection:** 81,345 s central and 86,663 s at the highest margin, within 48 h. The conditions factor is 1.004
   (`07d/census/out/census_projection.json`).

**The k0 run's provenance.** The registry's manifest records `git_head` `28ebaf07`, the main checkout's, because the
driver's cwd is under its `var/`. The workers' 36 hello records (`state/k0/`, `state/z0c3/`, `state/z0c4/`, each
`emit.jsonl`) record:
- h's HEAD `80804e75`, clean;
- the module `90e2cd3a…` at h and `d141a80b…` at the parent.

`compare_07d.py` checks this on every worker (`07d/census/out/cmd/28_provenance_tree.txt`).

**Read only and unchanged.** Hashed before (`07d/census/out/cmd/04`–`07`), at stop 2 (`29`–`30b`), after the census
(`41`–`45`) and at the end (`60`–`64`).
- **The scratch copy** `var/levin-phase-floor-06/wider/state/a3v2_copy/`:
  - EQUAL to its certification and to its before-hash;
  - `shasum -c` against 06e's after-hashes OK (5);
  - no journal, `-wal` or `-shm`.
- **07c's census run directory:** 149 files, equal to 07c's `KEPT_ON_MAC_STUDIO.txt`; checkpoint `33d94ce2…`.
- **07c's K0 run directory:** 5 files, equal.
- **07c's census working records:** the 95 kept files equal (`out/stop3/compare_census_calls.calls.jsonl` among them);
  547 files hashed.
- **Part A′'s V93T10 replays:** 4,220 files, equal to `KEPT_REPLAYS_ON_MAC_STUDIO/V93T10.txt`.
- **07d's other records:** measurement 37,742 files, measurement-a2 42,920, rehearsal 3,369.
- **Every hash EQUAL** before, at stop 2, after and at the end (`07d/census/out/runs_hashed_{before,stop2,after,end}.txt`).

**The registry.**
- Before K0: 112 runs, all finished. At stop 2: 113. At the end: 114, all finished. Both of this agent's runs are `done`.
- No lock was taken. Nothing used Ray: every worker's `bye` has `ray_initialized` false.

**Predictions.** `07d/census/state/predictions.md`:
- SHA-256 `4a79e565b7f491f58d21bb46395e88464330daa31197667bd669f00bcb16778c`, mode 0444, mtime
  2026-11-25T10:30:34.442466Z;
- written after the last Z0 output and before the census launch (13:18:37Z), and unchanged at the end;
- its four prompt blocks are substrings of the prompt, copied by line range (`07d/census/out/cmd/26_write_predictions.txt`).

**The census** `levin-phase-floor-07d-census-20261125T131837` (`07d/census/out/cmd/34`, `35`, `40`).
- Launched on the user's word at 2026-11-25T13:18:37Z, detached (`sh` pid 80378, driver pid 80383): one check, then no
  polling.
- `done`: 18,560/18,560, exit 0, 0 in error, 0 over budget, wall 79,457 s. `stderr.log` empty. Checkpoint `529ed915…`,
  3,414,675,409 bytes.
- Every unit's evidence holds: module `90e2cd3a` from the tree, no variant, h clean at `80804e75`, no foreign module, no
  Ray.
- The scripts it ran are unchanged since the launch: 255 of 255 equal `state/scripts_sha256_at_census_launch.txt`
  (`07d/census/out/cmd/67b`).

**The stop checks.**
- **Z1:** 67,497 of 67,497 untouched calls equal 07c's in the five outputs (`07d/census/out/stop3/compare_census_calls.json`).
- **Z8:** 4,219 of 4,219 census records equal V93T10's replays. Each mapping is confirmed against 07c's census
  (`07d/census/out/stop3/z8.json`).

**Arithmetic.** Floats are compared by `float.hex`; ratios and value moves are in exact Fractions. Z4 (a) uses 07b's
scripts' mpmath at 40 digits; R2-28 is 1.1001226 at 1e-7 in both.
