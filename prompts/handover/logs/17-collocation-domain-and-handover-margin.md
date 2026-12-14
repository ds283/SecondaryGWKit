# Log 17 — The collocation phase's domain, and whether it holds to z = 0.1

**Prompt:** prompts/handover/17-collocation-domain-and-handover-margin.md, read at the dispatch SHA `33ec748a`.
**Commit:** none (dispatch rule). The orchestrator commits after review.
**Model:** Claude Opus 5.5, in a Claude Code session on the laptop, as a dispatched sub-agent. It worked in the worktree
`../SecondaryGWKit-handover-17`, on `handover-17-collocation-domain` at `33ec748a97755905c94724024f1a918e677dd742`,
which was the same at the start and at the end.
**Date:** 2026-12-14 (about 15:45–16:45 UTC).
**Result:** COMPLETE WITH DEVIATIONS. No §5 stop arose.
- **Acceptance items 1–6 hold.** QCD was built without Ray or a store, and was run.
- **Every `terms.md` reading is reported as it came out**, in
  [`docs/handover/COLLOCATION-DOMAIN.md`](../../../docs/handover/COLLOCATION-DOMAIN.md) §8.
- **Nothing is recommended** about the hand-over window or the solver's design.

## Recorded before the first Part 1 or Part 2 run

- **terms.md** written 2026-12-14 16:04:29 UTC.
  - **mtime** `2026-12-14 16:04:29.547519057 +0000`;
  - **SHA-256** `528720ace92ea1a7921e6d17e0e656615fffbac0fc7c75382b678871f64d8d38`.
  - It was not changed afterwards. The same SHA-256 and mtime were checked at the end.
- **The copies under `scripts/from_16/`**, SHA-256, each identical to `docs/handover/exact-phase/scripts/`:
  - `ep_common.py` `ea27df8dd8b6545045485e7db926570dfe70c27d35bed55f5dc21527e7a74599`;
  - `s01_references.py` `bb325e9bf78bf19669c231b72a13763728143cae3b90be27ce6045bead454ee8`;
  - `s04_Kc.py` `50b47e30e7e07335f79b236563dba3a21cad1d72e0b50909d734be404e165a05`.

## Timeline (UTC)

- **Before 15:54:** dispatch, then the Gate (below). The three files were copied into `scripts/from_16/` with
  `cp -p`, and their SHA-256s recorded above.
- **15:54:32: the control,** `c00_control.py`. It reproduces prompt 16's cell exactly: 146 of 146 lines.
- **15:55 and 16:00:** two scratch probes, not records.
  - The first looked at the version-2 grid.
  - The second ran production's `numeric_with_phase_cut` offline at two $k$ on each model.
  - Neither ran a $K_c$ solve or took a reading. `terms.md` discloses the second.
- **16:02:56:** `c01_solver_equivalence.py`. `kc_solver.py` equals the copy of `s04_Kc.py` bit for bit (deviation 2).
- **16:04:29: `terms.md` written,** before any Part 1 or Part 2 run. SHA-256 and mtime are above.
- **16:05:32:** a one-cell trial of `p1_domain.py`, then the full Part 1 run, 7.7 s, ending at 16:05:48.
- **16:08:** single-$k$ trials of `p2_backgrounds.py` on each model.
- **16:08:57–16:14:32:** Part 2's first full run, 327.5 s. It was superseded (deviation 9).
- **16:09:53:** `r1_readings.py`.
- **About 16:15–16:17:** `p2_backgrounds.py` changed to flag failed intervals (deviation 9), with test cells.
- **16:17:04–16:22:29: Part 2's run of record,** 322.5 s.
- **16:23–16:31:** `r2_readings.py`, written and re-run as its tables were checked (deviations 10 and 12). The last
  run was at 16:30:51.
- **16:24, and again about 16:35:** the review's two cells re-run (below).

**Wall time of the runs of record:** 1.5 + 7.7 + 322.5 s, plus seconds for the readings: about 5.5 min. With the
superseded run and the trials, about 12 min, well inside the ~3 h budget.

## What shipped

Nothing is committed. Everything is under `docs/handover/collocation-domain/`, plus
`docs/handover/COLLOCATION-DOMAIN.md` and this log.

**`scripts/`** (black-clean), with each script's SHA-256 at the end of the run:

| script | role | SHA-256 |
|---|---|---|
| `cd_common.py` | paths, tolerances, provenance, output headers | `fad86c3992abcade0c125effdf98ed8b4897cfec74ea8c5012b536fdfe589981` |
| `c00_control.py` | the control: the copy of `s04_Kc.py` on 16's cell, against 16's output | `e7b51abe8d5179b8e59761337f2c9b4f7e5ac69da8980e3d202c9d45c3223bb8` |
| `kc_solver.py` | 16's `Interval` with a degree parameter, a segment driver, $R$ | `e443c9256bb96ffe7649cad643f149f15de2d22472c6dc99bffbca6bb008aabd` |
| `c01_solver_equivalence.py` | `kc_solver` against the copy, bit for bit; Clenshaw–Curtis weights | `124edf4f87cd629eb2791b9cda6cf3ead98920ba025d85f2a118c51bf5300822` |
| `p1_domain.py` | Part 1, on the constant-$w$ stand-ins | `052535468c6ee07e9f1646c0536b88d0b74058b7deae64423a95f2eb75a1eccb` |
| `p2_backgrounds.py` | Part 2, on production's LambdaCDM and QCD | `03a0ecc09ea09371b95c00df0c74fa4013dc210fea7abdeab1555b3340e44025` |
| `r1_readings.py` | Part 1's readings and tables, from `p1_domain.json` | `904b6ebcb1c9d812ba8af3d15710174a37ade986bec6c6d35b38cf64b92f5c31` |
| `r2_readings.py` | Part 2's readings and tables, from `p2_backgrounds.json` | `272a03cfc3feaa665b7dcc40c913d973585f075cfd88f50992484cb378a3a1e2` |

**`scripts/from_16/`:** the three copies, byte-identical to prompt 16's, not formatted or edited.

**`out/`:**
- `c00_control.txt`, `c01_solver_equivalence.txt`;
- `p1_domain.txt` and `.json`, `p2_backgrounds.txt` and `.json`;
- `r1_readings.txt`, `r1_tables.md`, `r2_readings.txt`, `r2_tables.md`.

**Provenance.**
- Each `.txt` header names its script's SHA-256 and those of the scripts it imports.
- Each `.json` has a `provenance` block that does the same.
- The `.md` tables name their script's SHA-256 and the JSON's.
- Every one matches the table above.

**Also:** `terms.md` and `issues.md`.

## The Gate

- **The checkout.** `HEAD` was `33ec748a9775…` on `handover-17-collocation-domain`, and `git status --short` was
  empty.
- **The registry.** `./venv/bin/python -m runregistrykit list`, run read-only from the main checkout, showed no run
  `running` or stale. At the end it showed 131 runs: 100 done, 21 killed, 6 failed, 2 lost and 2 unknown.
- **The records directory.** `docs/handover/collocation-domain/` was absent.

## Deviations from the prompt

1. **STRUCTURALLY REQUIRED — the control runs the copy through a wrapper, `c00_control.py`.**
   - **Why.** The copy of `ep_common.py` reads prompt 16's outputs from an `out/` beside its own directory, which
     does not exist under `collocation-domain/scripts/`. The copy may not be edited.
   - **What the wrapper does.**
     - It imports the copies unchanged, and points `ep_common.OUT` at `docs/handover/exact-phase/out/`, which it
       reads and does not write.
     - It runs the copy's own `main()` with `--sector T --w 2/9`, which prints the cell and writes nothing.
     - It compares the printed lines, character for character, with lines 176–321 of
       `docs/handover/exact-phase/out/s04_Kc.txt`.
2. **IMPLEMENTATION CHOICE — the solver used for the runs is `kc_solver.py`, not the copy.**
   - **What it changes.** 16's `Interval` gains a degree parameter (24 or 32) and a segment driver that splits at
     break points. The domain runs from a chosen $x_{\rm top}$, and $R$ accumulates from the lowest $t$ upward.
   - **Checked.** At degree 24 it equals the copy bit for bit, on all 268 interval attempts of the control cell, in
     every field (`c01`).
3. **STRUCTURALLY REQUIRED — QCD's grid is `main.py`'s own: 2034 nodes, from its own anchor.**
   - **The contradiction.** §2.3 says both models are built "on the version-2 source grid, as prompt 16's §2.6 did:
     1778 nodes", and QCD "as `main.py` builds it".
   - **How it was resolved.** `main.py` builds QCD's grid at `PRODUCTION_Z_INIT_QCD`, which gives 2034 nodes from
     $z = 0.1$ to $3.30\times10^{16}$. QCD was built that way. LambdaCDM is on 1778 nodes, as 16's was.
   - **The route** is `test_background_tau._offline_model`'s: `compute_background`'s undecorated function, then
     `BackgroundModel`.
4. **IMPLEMENTATION CHOICE — degree 32 at all 50 $k$.** §2.3 leaves the second degree's coverage open. Every reading
   is at degrees 24 and 32, both tolerances and both $z_{\rm top}$, at every $k$.
5. **IMPLEMENTATION CHOICE — $G$'s stop is estimated, at $x_G = x_G(e^3) + 2\pi$.**
   - **Why.** Production's $G$ numeric integration starts at each source redshift, so it has no single stop per $k$.
     $T$'s stop is production's own, from `numeric_with_phase_cut`.
   - **The matching.** $G$ is matched at the estimated stop with production's own formula, at data $(1, 0)$.
   - **Stated in advance.** `terms.md` §1.2 states both.
6. **IMPLEMENTATION CHOICE — a scratch probe ran before `terms.md`.**
   - **What it ran.** Production's `numeric_with_phase_cut`, offline, at $k = 10^5$ and $3\times10^8$ on each model.
   - **Why.** To learn whether $T$'s stop could be computed without Ray.
   - **What it did not run.** No $K_c$ solve. `terms.md` discloses it.
7. **IMPLEMENTATION CHOICE — Part 1's top interval is never bisected.**
   - **Its span.** Its nominal $2\omega L$ is set by its extent in $x$, $\Lambda/2$. The actual $2\int\alpha\,dt$ is
     recorded beside it (document §2.2).
   - **Below it** the partition is 16's: one interval per decade, bisected to at most 6 levels.
8. **IMPLEMENTATION CHOICE — two readings scripts beyond the prompt's list.** `r1_readings.py` and `r2_readings.py`
   compute `terms.md`'s readings and the document's tables from the JSON outputs. The document's tables are copied
   from their `.md` outputs, not transcribed.
9. **UNINTENDED DRIFT — Part 2's first full run (16:08:57–16:14:32) did not flag failed intervals, and was
   superseded.**
   - **What was wrong.** On QCD, values read from intervals that were not accepted entered the readings: $\alpha$
     near $10^{170}$, and infinite jumps. The $Q$-continuity reading picked an infinite jump, at
     $k = 3.14\times10^5$, $T$, $z = 1.19\times10^{10}$.
   - **What changed.** `p2_backgrounds.py` now marks each reading whose point lies in a failed interval, or whose
     $R$ path crosses one. It skips such jumps when it chooses the largest jump for $Q$'s continuity. It was re-run
     in full (16:17:04–16:22:29).
   - **What was lost.** The first run's outputs were overwritten. Nothing from it is cited. In particular, its
     $Q$-continuity reading at $z = 1.19\times10^{10}$ is not in the records.
   - **No numerical setting changed.** The two runs solve the same intervals; only the bookkeeping differs.
10. **IMPLEMENTATION CHOICE — a dated addendum to `terms.md` §3.2 and §4, which were not edited (2026-12-14, after
    the first Part 2 run).**
    - **(a) Failed readings.** A reading at a point in a failed interval, or whose $R$ path crosses one, is counted as
      "solve failed". It does not hold, and enters no maximum.
    - **(b) The repair's size.** For reading 5 it is the largest *finite* one among $\Delta R$, $M$ and `dlnM_dz`. A
      cell where $R$ was lost at some points is classified on the rest, and counted as such.
    - **(c) Cost.** Ratios are taken over the $k$ whose solve has no failed interval.
    - **(d) Break points.** Reading 4 counts a jump with a failed side separately, as "a side failed".
    - **Why.** `terms.md` did not foresee failed intervals on QCD. Each rule is stated in the tables' headers.
11. **IMPLEMENTATION CHOICE — `numeric_with_phase_cut` is called with a duck-typed proxy.**
    - **Why.** Production's `ModelProxy` needs `ray.put`.
    - **What stands in.** A small `_Proxy` whose `.get()` returns the model.
    - **What is called.** The undecorated function, with the arguments `TkNumericIntegration` passes: the window
      $[z_{e3}, z_{e6}]$, production's default tolerances, `mode="stop"` and the break-point kind.
    - **No production file changed.**
12. **IMPLEMENTATION CHOICE — `r2_readings.py` changed after its first output, while its tables were checked. No value
    changed.**
    - **Bug fixes.** A `nan` size was classified as "below `TLG`"; a variable was unbound at one $k$; a maximum took
      `nan`.
    - **Presentation.** A `|` inside math in a table row is written `\vert`, so that rows keep their columns. A
      per-$k$ QCD hand-over table was added.
    - **Every output** is from the last version (16:30:51), whose SHA-256 is above.

## Verification performed

- **The control** (`out/c00_control.txt`) reproduces prompt 16's cell exactly. The copies' SHA-256s equal prompt 16's.
- **`kc_solver.py`** equals the copy bit for bit (`out/c01_solver_equivalence.txt`). Its Clenshaw–Curtis weights are
  exact to $1.1\times10^{-16}$ at degrees 24 and 32.
- **`terms.md`** predates every Part 1 and Part 2 output. Its mtime and SHA-256 are above, and were unchanged at the
  end.
- **Both tolerances, side by side.** Every reading is at both.
  - **Part 1:** `out/r1_tables.md`. The differences between them beyond the tighter band are listed in
    `out/r1_readings.txt`, "TOLERANCES SIDE BY SIDE".
  - **Part 2:** `out/r2_tables.md`.
- **The review's cells, re-run after the run of record:**
  - **`p1_domain.py --sector T --w 2/9 --xtop xT3 --L 100 --degree 24`:** 4 lines, all 4 identical to
    `out/p1_domain.txt` (`grep -F -x`).
  - **`p2_backgrounds.py --model LambdaCDM --k 1e5 --sector T --ztop e3`:** 12 lines, all 12 identical to
    `out/p2_backgrounds.txt`.
    - It also prints LambdaCDM's own 7-line banner, beginning `@@` and `|`.
    - Production's constructor writes that banner, and it is not part of the record.
- **Formatting.** `black --check` on the eight scripts under `scripts/`: every file unchanged. `from_16/` was not
  formatted, and its SHA-256s were unchanged at the end.
- **Links.** Every relative markdown link in the document, `issues.md`, `terms.md` and this log resolves.
- **The end state.**
  - `git status --short` lists only `docs/handover/collocation-domain/`, `docs/handover/COLLOCATION-DOMAIN.md` and
    this log.
  - `HEAD` is unchanged.
  - Nothing was written to the main checkout, to `var/`, or to `../SecondaryGWKit-handover-14`.
  - No Ray process was started, no store was opened, and the lock was not touched.

## The review: commands to re-run

From the worktree root:

```bash
PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/p1_domain.py --sector T --w 2/9 --xtop xT3 --L 100 --degree 24
PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/p2_backgrounds.py --model LambdaCDM --k 1e5 --sector T --ztop e3
```

- **The first** prints 4 lines: $T$ at $w = 2/9$, $x_{\rm top} = x_T(e^3)$, $2\omega L = 100$, both tolerances. Each
  must equal a line of `out/p1_domain.txt`, character for character.
- **The second** prints 12 lines. Each must equal a line of `out/p2_backgrounds.txt`, character for character. Ignore
  the model's banner. The 12 lines are:
  - the grid line;
  - the facts line;
  - four solves, three self-convergence pairs, two repairs and the $L_x$ check.

Neither carries a wall time, and each takes a few seconds. The full runs are in the document's §9.

## Observations not acted on

1. **$K_c$ with no boundary condition does not solve every segment of QCD's domain.** 260 of 800 QCD solves have
   failed intervals; LambdaCDM has none.
   - Where the top segment is short, this is Part 1's conditioning limit.
   - For longer segments the mechanism is not established.
   - `issues.md` §3 proposes it as a new issue.
2. **QCD's self-convergence exceeds the phase target in cells with no failed interval.**
   - **The size.** Up to $1.9\times10^{-5}$ rad ($G$, $z_{e3}$, $k = 9.56\times10^7$, between tolerances).
   - **What it means.** The acceptance test passed both solves, and the a-priori phase budget does not bound the
     difference.
   - `issues.md` §5.
3. **Two of QCD's three break points are jumps in $H$.** At $z = 4.25\times10^7$, $\alpha$ jumps by
   $-1.966\times10^{-3}$ at every $k$. `issues.md` §4.
4. **Degree 32 is worse conditioned than degree 24 at the same span.**
   - At nominal $2\omega L = 30$ it is not accepted in 17 of 112 $T$ cells, and Part 1's reading 1 does not hold at
     degree 32 there.
   - It is recorded in the document, and not proposed as an issue.

**What `issues.md` proposes.**
- The narrowings of `[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]` and
  `[16-the-gk-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]`, with QCD's sizes.
- The new issue in item 1 above.

The orchestrator opens and narrows them on the board.

## State handed to the next prompt

- **Nothing is committed.** The records, this log and the document are uncommitted in the worktree. They wait for
  the orchestrator's review and records commit, which holds:
  - the board's row and item for 17;
  - `[14-…]` and `[16-…]` narrowed, and the new issue opened;
  - `docs/OPEN_ISSUES.md`.
- **Prompt 14's worktree** was not read, modified or touched.

## Addendum 1 (2026-12-14, the orchestrator, after the review): the start depth

- **Why.** After the records commit the user asked what happens on QCD in plain terms. The orchestrator traced the
  failures with two scratch probes (degree 24, starts $e^3$–$e^6$, not kept as records). Every failure and every
  disagreement between settings arose in the top segment, and fewer arose at deeper starts. The user asked for the
  start-depth test to be recorded, and extended to $e^7$.
- **What was added.**
  - `docs/handover/collocation-domain/scripts/a1_start_depth.py`, SHA-256 `a7fcd7cfe5a118a3640536e9a15dc0997bb2fe2bcd3b2ec564af72ec5e76ce2d`, black-clean. It reuses
    `p2_backgrounds.segments_for` and `kc_solver.solve_segments` unchanged, at starts $e^3$–$e^7$, both models, all
    50 $k$, both sectors, degrees and tolerances.
  - `out/a1_start_depth.txt`, `out/a1_start_depth.json` and `out/a1_tables.md`, each naming that SHA-256. 68 s of wall
    time.
  - [`COLLOCATION-DOMAIN.md`](../../../docs/handover/COLLOCATION-DOMAIN.md) §10.
- **Deviations.**
  1. **IMPLEMENTATION CHOICE — run by the orchestrator after the review, not by the prompt's subagent.** No existing
     record changed; §10 is additive.
  2. **IMPLEMENTATION CHOICE — not fixed in advance.** `terms.md` does not cover it, and the scratch probes came
     first. Its readings are counts and maxima, stated as such.
  3. **IMPLEMENTATION CHOICE — $R$ is anchored at the start,** not at $T$'s stop as Part 2 did. Every setting of a
     cell shares the start, so the comparison between settings does not need the stop.
- **What it found.** Failures fall from 18/50 ($T$) and 10/50 ($G$) at $e^3$ to 1/50 and 1/50 at $e^7$, and never
  vanish. Accepted solves can disagree by up to $3.5\times10^{-4}$ rad where the condition number reaches
  $10^{8}$–$10^{10}$. With a 100-rad top-segment threshold at $e^5$, 5 ($T$) and 4 ($G$) $k$ are set aside, and every
  other cell solves at all four settings to $1.7\times10^{-11}$ rad.
