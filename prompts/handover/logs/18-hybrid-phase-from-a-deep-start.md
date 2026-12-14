# Log 18 — The hybrid phase: collocation from a deep start, carried up to the hand-over by Kummer's equation

**Prompt:** prompts/handover/18-hybrid-phase-from-a-deep-start.md, read at the dispatch SHA `adbe0322`.
**Commit:** none (dispatch rule). The orchestrator commits after review.
**Model:** Claude Opus 5.5, in a Claude Code session on the laptop, as a dispatched sub-agent. It worked in the worktree
`../SecondaryGWKit-handover-18`, on `handover-18-hybrid-phase` at `adbe03221415c27402f610f4bf7c752d4e8db79c`, which
was the same at the start and at the end. The session was interrupted once by a usage limit, after the controls and
before `terms.md`. On resumption the copies were re-checked byte for byte against their sources, and were identical.
**Date:** 2026-12-14 (about 19:45–21:15 UTC).
**Result:** COMPLETE WITH DEVIATIONS. No hard stop arose.
- The Gate, the copies and both controls held.
- The runs together took 24 min of wall time (8 parallel Part 2 shards plus Part 1).
- Every `terms.md` reading is reported as it came out in
  [`docs/handover/HYBRID-PHASE.md`](../../../docs/handover/HYBRID-PHASE.md) §9.
- **Nothing is recommended.**

## Recorded before the first Part 1 or Part 2 run

- **terms.md** written 2026-12-14 20:12:51 UTC.
  - **mtime** `2026-12-14 20:12:51.142951 +0000` (`st_mtime_ns` 1797279171142951160);
  - **SHA-256** `a287a196f90fbdbfd002d08a7a3464a297d8e8652fad0a883e68ef92e1ac412b`.
  - It was not changed afterwards. The same SHA-256 was checked at the end.
- **The copies**, made with `cp -p` at about 19:54, SHA-256, each identical to its source (`cmp`):
  - `scripts/from_16/` (from `docs/handover/exact-phase/scripts/`):
    - `ep_common.py` `ea27df8dd8b6545045485e7db926570dfe70c27d35bed55f5dc21527e7a74599`;
    - `s01_references.py` `bb325e9bf78bf19669c231b72a13763728143cae3b90be27ce6045bead454ee8`;
    - `s03_K.py` `d8963cb6febdb6347905fbfaa85c60b2ba10cb2cdc3ce9f536b1814778ecd079`;
    - `s04_Kc.py` `50b47e30e7e07335f79b236563dba3a21cad1d72e0b50909d734be404e165a05`.
  - `scripts/from_17/` (from `docs/handover/collocation-domain/scripts/`):
    - `cd_common.py` `fad86c3992abcade0c125effdf98ed8b4897cfec74ea8c5012b536fdfe589981`;
    - `kc_solver.py` `e443c9256bb96ffe7649cad643f149f15de2d22472c6dc99bffbca6bb008aabd`;
    - `p2_backgrounds.py` `03a0ecc09ea09371b95c00df0c74fa4013dc210fea7abdeab1555b3340e44025`;
    - `a1_start_depth.py` `a7fcd7cfe5a118a3640536e9a15dc0997bb2fe2bcd3b2ec564af72ec5e76ce2d`.

## Timeline (UTC)

- **About 19:45–19:53: dispatch and the Gate** (below).
- **About 19:54:** the copies, and their SHA-256s.
- **19:55–19:56: the controls,** `c00_controls.py`, run twice. The second run, after removing an unused helper, is the
  record. C1: 8 of 8 lines identical. C2: 6 of 6.
- **Then the usage-limit interruption.** On resumption, the copies were re-checked: all eight identical.
- **About 20:00–20:12:** the scripts were written. One scratch probe read QCD's background either side of its break
  points (disclosed in `terms.md`).
- **20:12:51: `terms.md` written.**
- **20:13–20:18: trials, not records.** `p1_standins.py` on one cell, then `p2_hybrid.py` on QCD $T$
  $k = 3.640\times10^6$ $n = 5$, LambdaCDM $T$ $k = 10^5$ $n = 6$, and QCD $G$ $k = 3\times10^8$ $n = 5$.
- **About 20:15–20:19:** three changes to `p2_hybrid.py` after the trials (deviations 6 and 7). Scripts formatted;
  launch SHA-256s recorded.
- **20:19:04–20:43:09: the runs of record.** `p1_standins.py` (288 s) and `p2_hybrid.py --shard i --nshards 8` for
  $i = 0..7$ (846–1434 s each), detached, at the same time.
- **About 20:45–21:05:** `p3_readings.py`, written and re-run as its tables were checked (deviation 9).
  `issues.md` and the document were written alongside.
- **About 20:55:** the review's two cells re-run (below).

## What shipped

Nothing is committed. Everything is under `docs/handover/hybrid-phase/`, plus
`docs/handover/HYBRID-PHASE.md` and this log.

**`scripts/`** (black-clean except the copies, which are byte-identical to their sources). SHA-256 at the end of
the run; the four run scripts are unchanged since launch:

| script | role | SHA-256 |
|---|---|---|
| `hp_common.py` | paths, settings, provenance; imports the copies (deviation 1) | `df80a76b54d4b90c8d5f85b225dfddb2f6675251cbdda4072c1508c71ca6f5aa` |
| `c00_controls.py` | C1 and C2 | `914b01497efd0523b81179a189a83ca7595dbdafd070a3e141b8f221f55c76c9` |
| `hybrid.py` | the hybrid: logged $K_c$, $K$'s driver, the restart rules, the variant q, the fit | `b31c9465d6a84e907a96907fc4160067cd48fd15ee747ca1080a94b88aa06edb` |
| `p1_standins.py` | Part 1 | `614f871aac27c6e060df563e178c1114763fe74bd48a24145981405ed8e45673` |
| `p2_hybrid.py` | Part 2, in shards | `174ffca51c54a758bdd4dcdcc869292dfe757686cd8be264b53ec81bd048e3ee` |
| `p3_readings.py` | the readings and tables, from the JSON | `935579be35fca8bc906477b1ebf8350b26cd05b98c57a154710e27009959fc03` |

**`out/`**: every file names its script's SHA-256 in its header or its `provenance` block.
- `c00_controls.txt`;
- `p1_standins.{txt,json}`;
- `p2_hybrid_shard{0..7}of8.{txt,json}` and `p2_samples_shard{0..7}of8.json` (the numerical check sample by sample at
  the reference setting);
- `p3_readings.txt` and `p3_tables.md`.

`out/` is 71 MB, about 40 of it the Part 2 shards' JSON and 30 the sample files (observation 4).

**Also:** `terms.md`, `issues.md`.

## The Gate

- **The checkout.** `HEAD` was `adbe03221415…` on `handover-18-hybrid-phase`, and `git status --short` was empty.
- **No production change since prompt 17's dispatch.**
  `git diff --stat 5573c5e8 adbe03221 -- AdaptiveLevin ComputeTargets CosmologyModels LiouvilleGreen Quadrature config main.py`
  was empty.
- **The registry.** `./venv/bin/python -m runregistrykit list`, read-only, showed 131 runs: 129 finished, 2 unknown,
  none running or stale. It showed the same at the end.
- **The records directory.** `docs/handover/hybrid-phase/` was absent.

## Deviations from the prompt

1. **STRUCTURALLY REQUIRED — the copies are imported through `hp_common.py`, which corrects two paths in
   `cd_common`'s namespace.**
   - **Why.** Under `from_17/`, the copy of `cd_common.py` computes `FROM_16` as `from_17/from_16` (absent) and
     `REPO` as `docs/`. `p2_backgrounds` and `a1_start_depth` would then fail at import, computing provenance of
     files that do not exist. The copies may not be edited.
   - **What it does.**
     - Puts `from_17/` and `from_16/` on `sys.path`.
     - Sets `cd_common.FROM_16`, `cd_common.EXACT_PHASE_OUT` and `cd_common.OUT = None`, then calls the copy's own
       `use_exact_phase_out()`.
     - Asserts that `ep_common` is the copy and reads prompt 16's `out/`.
   - Both controls run through it and reproduce exactly. No copy was written.
2. **IMPLEMENTATION CHOICE — $K_c$'s attempts are logged by a subclass swapped into the copy's namespace.**
   - `hybrid.LoggingInterval` subclasses `kc_solver.Interval` and only records each attempt: depth, leading span,
     acceptance, condition number. That is what the stricter test needs.
   - `solve_kc` sets `kc_solver.Interval` to it for one call of the copy's own `solve_segments`, then restores it.
     The arithmetic is the copy's.
3. **IMPLEMENTATION CHOICE — $K$ is driven by `hybrid.run_K`, not `s03_K.integrate`.**
   - It drives the copy's `KummerK` the same way: a fresh Radau stepper to each requested $t$. It adds four things:
     - the break-point stop and restart;
     - a cap of 200,000 steps;
     - a count of $Q$ evaluations (every call of `rates`);
     - the variants.
   - Stated in `terms.md` §1.1.
4. **IMPLEMENTATION CHOICE — a second variant, "c", the continuous restart at a break point, stated in `terms.md`
   §1.4 before any run.**
   - **Why.** The prompt's "same state" restart keeps $y$, so $\alpha$ jumps with $\alpha_{\rm lead}$. The scratch
     probe had shown $\alpha_{\rm lead}$ jumping by up to $2\times10^{-3}$ at QCD's break points. The prompt asks
     to "say so if anything is not continuous".
   - **Where it ran.** At (24, $10^{-11}$, both $K$ tolerances), wherever $K$ crosses a break point. The prompt's
     rule is the one every reading uses.
5. **IMPLEMENTATION CHOICE — how admixture and junction error are measured** (`terms.md` §3):
   - **Part 1:** the copy's `s03_K.admixture` model, re-implemented over $[x(e^2), x_j]$ (the copy hard-codes
     $[e^3, x_s]$).
   - **Part 2:** a self-fit of $y$, Chebyshev degree 20 in $t$ plus $\cos2\theta$, $\sin2\theta$.
   - **$\delta_j$ in Part 2:** the spread of $K_c$'s $\alpha$ at $t_j$ over its four solves.
   - **The numerical solution's own error:** from two tighter re-runs.
   - **A numerical $G$:** one source per $k$ (the largest grid node at or below horizon exit).
6. **IMPLEMENTATION CHOICE — dated addendum 1 (2026-12-14, after the trials, before the runs of record): a second
   admixture measure, against the clean $K_c$.**
   - **Why.** The trial on QCD $T$ $k = 3.64\times10^6$ gave a self-fit of $1.98\times10^{-7}$ with rms
     $4\times10^{-9}$, which looked unresolved. The fit of $y_K - y_{K_c3}$ (degree 4 plus $\cos2\theta$,
     $\sin2\theta$) gives $1.98\times10^{-7}$ with rms $1.9\times10^{-11}$: the self-fit was right.
   - **Where it is reported.** Beside the self-fit, in every window. `p2_hybrid.py` also records the clean
     $K_c$'s $y$ and $p$ jumps at each break point.
   - **The readings use the self-fit,** as `terms.md` defines them. The document reports the addendum's counts
     beside reading 2, labelled as such.
7. **IMPLEMENTATION CHOICE — Part 2 ran as 8 shards in parallel, with Part 1 alongside; BLAS threads set to 1.**
   - **Why.** The trials put serial Part 2 at about 3 h, at the prompt's limit.
   - **What it costs.** Wall times (best of three) were taken under shared load. Ratios are within a process, but
     not free of contention. $Q$-evaluation ratios are unaffected.
   - **The shards.** They take $(model, k)$ in turn. Their lines are identical to a single-cell run (below).
8. **IMPLEMENTATION CHOICE — `numeric_with_phase_cut` is called with prompt 17's `_Proxy`**, as log 17's deviation 11.
   $T$ is set up as `TkNumericIntegration` sets it up; $G$ as `GkNumericIntegration` does (initial (0, 1),
   break-point kind `DISCONTINUITY`, `config/defaults.py`'s tolerances). Production's tolerance run is asserted
   bit-identical to prompt 17's numeric stop.
9. **IMPLEMENTATION CHOICE — `p3_readings.py` changed while its tables were checked.** No run value changed.
   - **Prompt 17's repair sizes** skip points read on, or through, an interval not accepted, and cells with none left.
     That is prompt 17's own rule (log 17, deviation 10). The first version counted those cells as "negligible" or
     "infinite".
   - **The hybrid's repair size** is taken at the stop and below, as prompt 17's (`terms.md`: "as prompt 17"). The
     hybrid also reads break points above the stop, where production does not use the representation.
   - **Reading 2** gained the addendum's counts beside it.
10. **IMPLEMENTATION CHOICE — QCD's grid is `main.py`'s, 2034 nodes**, through the copy of
    `p2_backgrounds.model_bundle`, as prompt 17 (log 17, deviation 3).

No UNINTENDED DRIFT was found.

## Verification performed

- **The copies** are byte-identical to their sources (`cmp`), checked at the start, on resumption and at the end.
  Their SHA-256s are above.
- **The controls,** `out/c00_controls.txt`: C1 8/8 lines, C2 6/6, identical to the committed records.
- **`terms.md`** predates every Part 1 and Part 2 output (20:12:51 against the first record at 20:19). Its SHA-256 was
  unchanged at the end.
- **The review's cells, re-run after the runs of record:**
  - **`p1_standins.py --sector T --w 2/9 --xj e5`:** 20 lines, all identical to `out/p1_standins.txt`
    (`grep -F -x`).
  - **`p2_hybrid.py --model QCD --k 3.640e6 --sector T --n 5`:** 37 lines, identical (`diff`) to the block
    beginning `QCD k=3.6405e+06 T n=5:` in `out/p2_hybrid_shard*of8.txt`. That covers all ten settings, the
    junction (moved, span 8.25 rad) and the numerical check.
    - QCD's constructor banner (`@@`, `|`) is not part of the record.
- **Formatting.** `black --check` on the six scripts under `scripts/`: unchanged.
- **Links.** Every relative link in the document, `terms.md`, `issues.md` and this log resolves.
- **The end state.**
  - `git status --short` lists only `docs/handover/hybrid-phase/` and `docs/handover/HYBRID-PHASE.md`, plus this log.
  - `HEAD` is unchanged.
  - Nothing was written to the main checkout, to `var/`, or to `../SecondaryGWKit-handover-14`.
  - No Ray process was started, no store was opened, and the lock was not touched.

## The review: commands to re-run

From the worktree root:

```bash
PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-phase/scripts/c00_controls.py
PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-phase/scripts/p1_standins.py --sector T --w 2/9 --xj e5
PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-phase/scripts/p2_hybrid.py --model QCD --k 3.640e6 --sector T --n 5 [--samples]
PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-phase/scripts/p3_readings.py
```

## Observations not acted on

1. **The prompt's break-point restart is not the continued solution** (`issues.md`,
   `[18-k-restarted-with-the-same-state-…]`). On QCD it fails the numerical check at 13 ($T$) and 14 ($G$) $k$.
2. **QCD's $H$ jumps at its break points,** and production's representation amplitude jumps with it
   (`[18-the-representations-amplitude-jumps-with-h-…]`). The floor is $6.88\times10^{-5}$ at $8.64\times10^{11}$.
3. **The continued exact phase carries a $2\theta$ admixture above a QCD break point**
   (`[18-the-exact-phase-is-not-non-oscillatory-…]`). Prompt 17's reading 4 measured $\alpha$'s jump only.
4. **`out/` is 71 MB.** The sample files (`p2_samples_*`, about 30 MB) hold the numerical check sample by sample at the
   reference setting. Whether to commit them is the orchestrator's call; nothing reads them but a reviewer.
5. **The variant q** is cheaper on QCD (0.36–0.79 of the steps) but carries about 10× more admixture on the stand-ins.
   Prompt 16's proposed mechanism for $K$'s step explosion was not exercised: no explosion occurred from these
   junctions.

## State handed to the next prompt

- The records, the document and this log, uncommitted, in the worktree.
- `issues.md`: narrowings proposed for `[17-kc-…]`, `[14-…]` and `[16-…]`, and three new issues.
- Nothing recommended. The user decides what follows.
