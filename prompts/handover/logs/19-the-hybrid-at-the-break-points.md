# Log 19 — The hybrid at QCD's break points: carry, re-match, or re-select

**Prompt:** prompts/handover/19-the-hybrid-at-the-break-points.md, read at the dispatch SHA `0e3d296f`.
**Commit:** none (dispatch rule). The orchestrator commits after review.
**Model:** Claude Opus 5.5, in a Claude Code session on the laptop, as a dispatched sub-agent.
- It worked in the worktree `../SecondaryGWKit-handover-19`, on `handover-19-hybrid-breakpoints` at
  `0e3d296f08f19dd1f7568fc0f9ca0f6b838228bd`, which was the same at the start and at the end.
- The session's context was compacted once, while Parts 3 and 4 were running. Nothing was lost from the records.

**Date:** 2026-12-14 (about 21:45–23:25 UTC).
**Result:** COMPLETE WITH DEVIATIONS. No hard stop arose.
- The Gate, the copies and C1–C3 held.
- The runs of record took 37 min of wall time, in up to 7 parallel shards: Part 1 20 min, Part 2 5, Part 3 8, Part 4 4.
- Every `terms.md` reading is reported as it came out in
  [`docs/handover/HYBRID-BREAKPOINTS.md`](../../../docs/handover/HYBRID-BREAKPOINTS.md) §9.
- **Nothing is recommended.**

## Recorded before the first Part 1, 2, 3 or 4 run

**`terms.md`, written 2026-12-14 22:16:58 UTC.**
- **mtime** `st_mtime_ns` 1797286618392589882;
- **SHA-256** `29898f892f64912b29603b98f6e802887fb9c0a075e5831c543cce16ec6f49f2`.
- Its text was written while the controls' record run was in progress (22:13–22:16:47). It was saved to this path,
  unchanged, after that run finished and its C3 numbers had been checked against the text.

**The §2.5 addendum (`terms.md` §6), final at 2026-12-14 22:53:02.051 UTC.**
- **mtime** `st_mtime_ns` 1797288782051424893;
- **SHA-256** `a95d3996fc7bae8aeab39a431bc4184c705d72fbfa1b2c5ab1bb5d602de945c0`.
- **Its timing.** It postdates every Part 1 output (the last at 22:51:43) and predates every Part 3 and Part 4 output
  (the first at 23:03:01).
- **An earlier save at 22:52:48** (SHA-256 beginning `fb688d6d`) described R2's readability imprecisely. It was
  corrected 14 s later, before any Part 3 or 4 output (deviation 13).
- `terms.md` is unchanged since 22:53:02; the same SHA-256 was checked at the end.

**The copies**, made with `cp -Rp` at about 21:56 from `docs/handover/hybrid-phase/scripts/` into
`scripts/from_18/`. Each is identical to its source (`cmp`, then `diff -r` at the end), and its SHA-256 matches
prompt 18's log:
- **`from_18/`:**
  - `c00_controls.py` `914b01497efd0523b81179a189a83ca7595dbdafd070a3e141b8f221f55c76c9`;
  - `hp_common.py` `df80a76b54d4b90c8d5f85b225dfddb2f6675251cbdda4072c1508c71ca6f5aa`;
  - `hybrid.py` `b31c9465d6a84e907a96907fc4160067cd48fd15ee747ca1080a94b88aa06edb`;
  - `p1_standins.py` `614f871aac27c6e060df563e178c1114763fe74bd48a24145981405ed8e45673`;
  - `p2_hybrid.py` `174ffca51c54a758bdd4dcdcc869292dfe757686cd8be264b53ec81bd048e3ee`;
  - `p3_readings.py` `935579be35fca8bc906477b1ebf8350b26cd05b98c57a154710e27009959fc03`.
- **`from_18/from_16/`:**
  - `ep_common.py` `ea27df8dd8b6545045485e7db926570dfe70c27d35bed55f5dc21527e7a74599`;
  - `s01_references.py` `bb325e9bf78bf19669c231b72a13763728143cae3b90be27ce6045bead454ee8`;
  - `s03_K.py` `d8963cb6febdb6347905fbfaa85c60b2ba10cb2cdc3ce9f536b1814778ecd079`;
  - `s04_Kc.py` `50b47e30e7e07335f79b236563dba3a21cad1d72e0b50909d734be404e165a05`.
- **`from_18/from_17/`:**
  - `cd_common.py` `fad86c3992abcade0c125effdf98ed8b4897cfec74ea8c5012b536fdfe589981`;
  - `kc_solver.py` `e443c9256bb96ffe7649cad643f149f15de2d22472c6dc99bffbca6bb008aabd`;
  - `p2_backgrounds.py` `03a0ecc09ea09371b95c00df0c74fa4013dc210fea7abdeab1555b3340e44025`;
  - `a1_start_depth.py` `a7fcd7cfe5a118a3640536e9a15dc0997bb2fe2bcd3b2ec564af72ec5e76ce2d`.

Every run used `PYTHONDONTWRITEBYTECODE=1`, so no `__pycache__` was written into the copies; none is there at the end.

## Timeline (UTC)

- **About 21:45–21:55: dispatch and the Gate** (below).
- **About 21:56: the copies.**
- **21:57–21:58: C1 and C2 re-confirmed** through the copy of `p2_hybrid.py`, as the dispatch asked. Both blocks
  were identical to prompt 18's.
- **About 22:00–22:13:** `bp_common.py`, `bp_rep.py` and `c00_controls.py` were written.
  - **The first `c00_controls.py` run** ended at about 22:12. Its summary lines were then amended to report
    $B$ ratio $- \tfrac12\Delta H/H$ per configuration.
- **Accidental early trial.** While the first C2 was running, a one-cell `p1_treatments.py` trial was started by
  mistake. It was stopped by its pid about 40 s in, before it printed anything; its log was deleted unread. This is
  disclosed in `terms.md` (deviation 4).
- **22:13:14–22:16:47: `c00_controls.py`, the run of record** (210.9 s): C1 37/37, C2 37/37, C3 24/24.
- **22:16:58: `terms.md` saved** (§1–§5).
- **22:17–22:30: scripts and trials, not records.**
  - `bp_rep.py`'s $d\ln M/dz$ ripple normalisation was fixed at 22:21:45 (deviation 6).
  - `p1_treatments.py` trials on QCD $T$ $k = 2.1637\times10^8$ $n = 5$, at 22:19–22:21 and 22:30–22:31. Two fixes
    followed: R3's $K$ top, and R3 undefined below $z_{e6}$ (deviations 3 and 7).
  - `p3_option_d.py` trials at 22:30 (LambdaCDM, and QCD $T$ $k = 2.1637\times10^8$ $n = 5$), and `p4_consumers.py`
    trials at 22:31–22:33 (QCD $k = 6.8939\times10^7$). These ran before the addendum (deviation 5). Filtered
    (single-cell) runs only print; nothing was written under `out/`.
- **22:22:06: a first full Part 1** in 8 shards. One shard raised at $T$ $k = 1.1426\times10^7$ $n = 6$, because
  R3's point lies below $z_{e6}$ there. All 8 were stopped by their pids; none had written an output.
- **22:32:03–22:51:43: Part 1, the run of record,** in 7 shards. Outputs 22:44:58–22:51:43; shard walls 771–1176 s.
- **22:51:57–22:56:42: Part 2,** in 7 shards.
- **22:52:48 and 22:53:02: the addendum.**
- **22:56:54: Part 3 (5 shards) and Part 4 (3 shards) launched.**
  - **Part 3** finished at 23:03:01–23:04:55, shard walls 363–478 s.
  - **Part 4's shard 0 raised at about 23:03** ("outside every piece"). Its shards 1 and 2 were stopped by pid after
    writing; their two outputs were deleted (deviation 10).
- **23:04:12–23:08:32: Part 4, the run of record,** in 5 shards, after the fix.
- **23:05–23:13: `p5_readings.py`,** extended with the post-hoc splits of deviation 12 and re-run for all four parts.
- **23:13–23:25:** `issues.md`, the document, the review re-runs (below) and this log.

## What shipped

Nothing is committed. Everything is under `docs/handover/hybrid-breakpoints/`, plus
`docs/handover/HYBRID-BREAKPOINTS.md` and this log.

**`scripts/`** (black-clean except `from_18/`, which is byte-identical to its source). SHA-256 at the end of the run:

| script | role | SHA-256 |
|---|---|---|
| `bp_common.py` | paths, settings, provenance; imports the copies (deviation 1) | `f154479cb78d0465bd4518bf856a7932bfa003e294f1c53fef1d29a3e3b5697d` |
| `bp_rep.py` | the representation with the re-match, $K_c$ segments above a point, the ripple fits | `b7a8bdcce506f0e6425512ec26c99148361632676c7249c7927070b41d680089` |
| `c00_controls.py` | C1, C2, C3 | `dcb85aadb9a847046a3b61868e0d5bcb6731920e78563d519f57b114fe0f92a0` |
| `p1_treatments.py` | Part 1: the census, R1, R2, R3 | `e32ae0978171836cbf55e65b6149ca9283340a6ffa413cd2fc1ceb5aef3a2363` |
| `p2_levin.py` | Part 2: Levin, as production calls it | `f87307164a88951f63ccbcc1b409f0613a2c2f50c1fea7af60ff0a9d695fe38f` |
| `p3_option_d.py` | Part 3: option (d) whole, `TREATMENT = "R1"` | `2e64482171798dc5e87207f20b7117527299a2d300d9a6473d1d6eb60bd831b1` |
| `p4_consumers.py` | Part 4: the consumers' splines, both designs | `defd6befe2a4d73d3e56f677feff538c85407350842b81a4c5fdf2e26ea7d501` |
| `p5_readings.py` | the readings, from the JSON | `7436bf89edbfa6834e6e1b5a52133acdb2c19676647700a671b299fa6214536d` |

The six run scripts are unchanged since their runs of record. Every output names the SHA-256 of its script and of
every script it imports. The one exception is `c00_controls.txt`, which names `bp_rep.py` as `eb11d5c1…7b66d`, the
version before deviation 6.

**`out/`** (31 MB):
- `c00_controls.{txt,json}`;
- `p1_treatments_shard{0..6}of7.{txt,json}`;
- `p2_levin_shard{0..6}of7.{txt,json}`;
- `p3_option_d_shard{0..4}of5.{txt,json}`;
- `p4_consumers_shard{0..4}of5.{txt,json}`;
- `p5_readings_part{1..4}.txt`.

**Also:** `terms.md` and `issues.md` (`bd998ff2f97186650fd3143469f6137148f47f0e6218e280b40e7c653338268b`).

## The Gate

- **The checkout.** `HEAD` was `0e3d296f08f19dd1f7568fc0f9ca0f6b838228bd` on `handover-19-hybrid-breakpoints`, and
  `git status --short` was empty.
- **No production change since prompt 18's dispatch.**
  `git diff --stat adbe03221 0e3d296f0 -- AdaptiveLevin ComputeTargets CosmologyModels LiouvilleGreen Quadrature config main.py`
  was empty.
- **The registry.** `./venv/bin/python -m runregistrykit list`, read-only, showed 131 runs: 129 finished, 2 unknown,
  none running or stale.
- **The records directory.** `docs/handover/hybrid-breakpoints/` was absent.

## Deviations from the prompt

1. **STRUCTURALLY REQUIRED — the copies are imported through `bp_common.py`, which re-points path constants in their
   namespaces.**
   - **Why.** Under `from_18/`, the copies compute their paths from their own location, one level deeper than where
     they were written. `hp_common.REPO`, `hp_common.EXACT_PHASE_OUT` and `hp_common.OUT`, `cd_common.OUT` and
     `ep_common.OUT` would point at absent directories. The copies may not be edited.
   - **What it does.** It sets those five and asserts that the modules imported are the copies. No copy was written.
     C1 and C2 run through it and reproduce prompt 18's lines exactly.
2. **IMPLEMENTATION CHOICE — the re-match's convention, and where it applies** (`terms.md` §1.2, before any run).
   - **The convention.** The upper side's state and background are read at $u + 10^{-12}$, with the phase, $F$ and
     $1 + z$ at $u$. The lower side is read at $u - 10^{-12}$, with $\alpha$ converted at $1 + z(u)$. The new piece
     is anchored at $u$.
   - **Where it applies:** every point of kind `all`, in $K$'s band and below the junction alike, because the prompt
     asks for re-matching "at every declared point".
   - **How C3 reads it.** Where both sides are separate $K_c$ solves (R2, and below a junction), C3's agreement is
     the two solves' own difference in $\alpha$ ($5$–$7\times10^{-13}$), not rounding. It is stated in `terms.md`.
3. **IMPLEMENTATION CHOICE — R3 is undefined where the point lies below $z_{e6}$.**
   - **Why.** The moved stop would then lie below the window's end. Production's stop search then raises ("did not
     finish at a termination event").
   - **Where:** 3 cells, $T$ and $G$ at $k = 9.70\times10^6$ and $T$ at $1.14\times10^7$, all $n = 6$, where the
     moved junction put the point there.
   - **What changed.** `p1_treatments.py` guards it and records `R3_error`. The first full Part 1 (22:22) raised
     there and was stopped by pid before anything was written. The run of record is the 7-shard relaunch.
4. **UNINTENDED DRIFT — one Part 1 trial was started before `terms.md`.** It was stopped about 40 s in, inside
   production's numerical runs, before it printed anything; its log was deleted unread. No reading was taken.
   Disclosed in `terms.md`.
5. **UNINTENDED DRIFT — Part 3's treatment constant, and Part 3 and 4 trials, predate the addendum.**
   - **What happened.**
     - `p3_option_d.py` was written with `TREATMENT = "R1"` at 22:25, before any Part 1 output.
     - Single-cell trials of `p3_option_d.py` (22:30) and `p4_consumers.py` (22:31–22:33) ran before the addendum.
       They printed to the console only; filtered runs write nothing under `out/`.
   - **How the treatment was decided.** The addendum's rule (defined in every affected cell; reproducing the
     numerical solution in every one; no change to the numerical side) was applied to Part 1's outputs once they
     existed. It selects R1. The constant was not changed afterwards, so the script text predates the decision it
     encodes.
   - **The timestamps.** Every Part 3 and Part 4 output of record is after the addendum.
6. **IMPLEMENTATION CHOICE — `bp_rep.ripple_fits` changed after C3, before any Part 1 run.**
   - **The defect.** The $d\ln M/dz$ ripple was divided by the pointwise scale, which gave a meaningless
     $10^{-16}$.
   - **The fix** (22:21:45) normalises it by the window's mean scale and adds $d\ln M/dz$ over $\omega$. No other
     line changed.
   - **What it touches.** C3's readings use no ripple fit. `c00_controls.py` was not re-run, so that the record
     `terms.md` cites stays the one it cites; `c00_controls.txt` therefore names `bp_rep.py` `eb11d5c1…7b66d`.
7. **IMPLEMENTATION CHOICE — R3's $K$ runs up to the higher of the production-level and tight-level moved stops.**
   It is checked at both. The first trial stopped $K$ at the production-level stop only, and raised at the tight
   check.
8. **IMPLEMENTATION CHOICE — Part 2's integrand form, state and window.**
   - **The integrand** is written as one phase, $\theta = \phi + \delta - \delta_0$, with
     $f_{\sin} = A\cos\delta_0/\Delta t$, $f_{\cos} = A\sin\delta_0/\Delta t$ and $\theta' = \alpha$. This is the form
     production's `phase_group_Levin_integral` hands `adaptive_levin_sincos`. $\delta_0$ is the piece's $\delta$.
   - **The state above the junction** comes from quintic interpolating splines through $K$'s step ends, per segment.
   - **The windows** are held $10^{-12}$ off the point: R1 and R2 on $[u_{\rm low} + 10^{-12}, t_{\rm stop}]$, the
     baseline on $[u_{\rm low} - 10^{-12} - \Delta t, u_{\rm low} - 10^{-12}]$.
   - A knots variant was coded for a window holding a declared point. None did, so it never ran.
9. **IMPLEMENTATION CHOICE — Part 4's option (d) is recomputed per $k$, not read from Part 3's runs.**
   - **Why.** Part 3 does not stop $K$ at the band's nodes and off-node points.
   - **$T$:** a $K$ run at $n = 5$ and the reference setting, stopped at every node, off-node point and declared
     point of the band. The band's intervals run between today's switch node and the $e^5$ switch node.
   - **$G$:** the representation is matched at each source with (0, 1), and production's numerical $G$ is solved
     from each source to $z_R$ in plain mode.
   - **Unwrapping.** The phase is unwrapped (`numpy.unwrap`) before it is splined, as production's `PrimitivePhase`
     unwraps. The trial without it gave a $G$ consumer error of 1.99, from $2\pi$ jumps.
10. **UNINTENDED DRIFT — Part 4's first launch raised, and was re-run after a fix.**
    - **What happened.** At a QCD $k$ in shard 0, the spline piece between $8.64\times10^{11}$ and the next sample
      held fewer than two samples. It was dropped, and a band point fell outside every piece.
    - **What was done with the outputs.** Shards 1 and 2 had written `p4_consumers_shard{1,2}of3.*`. They were
      stopped by pid, and those four files were deleted: their script was superseded.
    - **The fix.** `side_samples` adds one sample $2\times10^{-12}$ either side of each declared point inside the
      spline's range, so that every piece reaches its ends. Part 4 was then re-run whole, in 5 shards.
    - Both launches were after the addendum.
11. **IMPLEMENTATION CHOICE — ripple readings are given for windows of at least one cycle, beside all windows.**
    `terms.md` §3.1 reading 3 says a fit over less than about one cycle is degenerate. Both are printed; the document
    quotes the $\ge 1$-cycle figures and gives the all-window maximum beside them.
12. **IMPLEMENTATION CHOICE — readings added after the runs, beside those `terms.md` defines.** None replaces a
    defined reading; each is labelled in `p5_readings_part*.txt`.
    - **Part 2:** the work counts by kind of point, and against R2 in the cells where R2 was read.
    - **Part 3, reading 2, split** by whether the band's points are the same at $n$ = 4, 5, 6. It adds
      "$R_{\rm eff}$ + the stop's matched $\delta$" and "the stop's matched $B$". For $G$ that sum does not close
      ($1.03\times10^{-4}$) although reading 1 holds; that is reported as found.
    - **Part 3, reading 6:** medians, and per-$n$ lines.
    - **Part 4:** the error by location relative to the discontinuities of Part 1's census, and the counts against
      today's baseline.
13. **IMPLEMENTATION CHOICE — the addendum was saved twice, 14 s apart, before any Part 3 or 4 output.** The first
    save described where R2 can be read imprecisely. The second states it per setting: failed intervals at
    (24, $10^{-11}$) in 73 cells. The rule and the treatment chosen did not change.

## Verification performed

- **The copies.** They are byte-identical to their sources (`cmp` at the start and mid-run; `diff -r` at the end).
  Their SHA-256s match prompt 18's log.
- **The controls,** `out/c00_controls.txt`:
  - C1 37/37 and C2 37/37 lines, identical to prompt 18's `p2_hybrid_shard{0,1}of8.txt`;
  - C3 24/24 within $B$ (§3 of the document).
- **The fourth control** (`p5_readings_part3.txt`). LambdaCDM is 300 of 300 cells identical to prompt 18's lines at
  both settings. QCD is 53 of the 53 cells where $K$ crosses no point.
- **`terms.md`.** It predates every Part 1–4 output; the addendum postdates every Part 1 output and predates every
  Part 3 and 4 output. Its SHA-256 at the end is `a95d3996…de945c0`.
- **No break point is a literal.** `grep -nE "8\.64|8\.6448|1\.187|1\.1872|4\.25|4\.253|864478|11872|1e16|1e\+16|0\.12\b|T_120|T_HI|EOS_T_LO|T_LO\b"`
  over `scripts/*.py` (not `from_18/`) found nothing (exit 1). The only reader of the points is
  `p1_treatments.declared`, which calls `_cosmology_break_points`; every solver function takes them as a list.
- **The review's cells, re-run after the runs of record** (filtered runs print only). Each printed line was looked
  up verbatim (`grep -F -x`) in the records:
  - `p1_treatments.py --k 2.1637e8 --sector T --n 5`: 34 lines, all found.
  - `p2_levin.py --k 2.5478e8 --sector G --n 5`: 4 lines, all found.
  - `p3_option_d.py --model QCD --k 3e8 --sector T --n 5`: 8 record lines, all found. Three more lines are printed
    only by filtered runs (the control's "first difference").
  - `p4_consumers.py --model QCD --k 6.8939e7`: 2 lines, both found.
- **Formatting.** `black --check` on the eight scripts under `scripts/`: unchanged.
- **The end state.**
  - `git status --short` lists only `docs/handover/HYBRID-BREAKPOINTS.md` and `docs/handover/hybrid-breakpoints/`,
    plus this log.
  - `HEAD` is unchanged.
  - Nothing was written to the main checkout, to `var/`, or to `../SecondaryGWKit-handover-14`.
  - No Ray process was started, no store was opened, and the lock was not touched.
  - Every process this session started has exited.

## The review: commands to re-run

From the worktree root:

```bash
export PYTHONDONTWRITEBYTECODE=1
PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-breakpoints/scripts/c00_controls.py
PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-breakpoints/scripts/p1_treatments.py --k 2.1637e8 --sector T --n 5
PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-breakpoints/scripts/p2_levin.py --k 2.5478e8 --sector G --n 5
PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-breakpoints/scripts/p3_option_d.py --model QCD --k 3e8 --sector T --n 5
PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-breakpoints/scripts/p4_consumers.py --model QCD --k 6.8939e7
for n in 1 2 3 4; do PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-breakpoints/scripts/p5_readings.py --part $n; done
```

- **A filtered run** (any of `--model`, `--k`, `--sector`, `--n`) prints its cells and writes nothing.
- **`c00_controls.py` rewrites `out/c00_controls.*`.** Its record would then name the current `bp_rep.py`
  (deviation 6).
- **`p5_readings.py` rewrites `out/p5_readings_part*.txt`.**

## Observations not acted on

1. **Option (d) with R1 hands the consumers the ripple** above $8.64\times10^{11}$: up to $2.4\times10^{-4}$ on QCD,
   against $1.55\times10^{-8}$ for the representation read directly. Proposed as
   `[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`.
2. **One Part 4 interval is a construction effect.** At $T$, $k = 4.2226\times10^7$, the interval holding
   $8.64\times10^{11}$ is at the top of the band. The spline piece between the point and today's switch node has
   two samples there, so it is linear, and gives $1.84\times10^{-5}$. With a node or two above the switch node, as
   production's `HANDOVER_OVERLAP_NODES` adds on the numerical side, it would be cubic. Not re-run, because the
   construction is the one `terms.md` states.
3. **Part 2's baseline is not like-for-like in cycles.** It has the same length in $t$, but lies at lower $z$, so it
   can hold far more cycles: up to $1.1\times10^3$, against R1's 62.4. Work ratios against it compare unequal
   oscillation counts in some cells.
4. **For $G$, "$R_{\rm eff}$ + the stop's $\delta$" does not close across depths** ($1.03\times10^{-4}$), although
   reading 1 holds at every $n$. $G$'s sign convention for this sum was not established (deviation 12).
5. **Even where the band's points agree across $n$,** $\alpha$ at the stop differs by $2.9$–$3.8\times10^{-10}$
   across depths on QCD. That is above $B = 10^{-10}$, so `terms.md` §4 reading 4 fails there too, on $\alpha$.
6. **QCD's lowest discontinuity** ($z = 4.25\times10^7$, $\Delta H/H = 1.97\times10^{-3}$) lies below $z_{e6}$ at
   every $k$. No reading touches it.
7. **Today's $G$ hand-over is itself in error by up to $5.6\times10^{-2}$** over its last 5 intervals (Part 4's
   baseline). It is recorded inside `[19-a-hand-over-at-e5-…]`; it may deserve an issue of its own.
8. **`out/` is 31 MB,** mostly the Part 1, 3 and 4 shards' JSON.

## State handed to the next prompt

- The records, the document and this log, uncommitted, in the worktree.
- `issues.md` proposes:
  - closure of `[18-k-restarted-…]`;
  - narrowings of `[18-the-representations-amplitude-jumps-…]`, `[18-the-exact-phase-…]`, `[17-kc-…]` and
    `[14-…]`/`[16-…]`;
  - five new issues.
- Nothing recommended. The user decides between option (d) and a hand-over at $e^5$.

## Orchestrator review (2026-12-14, committed 2026-12-15)

Added by the orchestrator after the subagent's report; nothing above is changed.

**Nine of nine checks pass.**
1. **Scope.** `git status --short` in the worktree listed only the records, the document and this log. Nothing newer
   than the dispatch marker in the main checkout, its `var/`, or `../SecondaryGWKit-handover-14`. The code diff since
   `5573c5e8` is empty.
2. **The copies and the controls.** The 14 files under `scripts/from_18/` are byte-identical to
   `docs/handover/hybrid-phase/scripts/` (`diff -r`, and SHA-256 lists compared). C1 and C2, re-run through the copy
   and compared with an independent line extractor, are 37 of 37 lines each. C3, re-run on the current `bp_rep.py`
   (`b7a8bdcc…`), reproduces every line of `out/c00_controls.txt` but the wall time. So deviation 6 changed nothing
   C3 reads.
3. **No literal break point.** A grep of the new scripts for the QCD break redshifts, their $u$, and `QCD_EOS`'s
   branch temperatures in several spellings finds nothing. `_cosmology_break_points` is called only in
   `p1_treatments.declared`, and every solver function takes `bps` as an argument.
4. **`terms.md` came first.** The pre-run text, kept in the subagent's scratch file, has SHA-256 `29898f89…`. It
   differs from the committed `terms.md` only in §6, where a placeholder line is replaced by the addendum. Its mtime
   (22:16:58) follows C1–C3's outputs and precedes the first Part 1 output (22:44:58). The addendum's mtime (22:53:02)
   follows the last Part 1 output (22:51:43) and precedes the first Part 3 output (23:03:01) and the first Part 4
   output (23:06:13).
5. **One re-match by hand.** QCD $T$, $k = 2.1637\times10^8$, $n = 5$, at $8.64\times10^{11}$, at (24, 1e-10) and
   (32, 1e-11), at both levels. The inputs were the record's $T$, $T'$ and phase at $u_b +$ standoff, with
   $\omega$ recovered from the record's $B$ and production's $H$ and friction table. Production's
   `TkWKBIntegration.store` lines, written out, were then applied at $u_b -$ standoff. $B$ and $\delta$ agree with
   the record to $2.2\times10^{-16}$. $B/B_{\rm equiv} - 1 = -6.8848\times10^{-5}$, against
   $\tfrac12\Delta H/H = -6.8846\times10^{-5}$.
6. **Re-run cells.** The Part 1 cell (QCD $T$, $k = 2.1637\times10^8$, $n = 5$, every treatment) reproduces 34 of 34
   record lines. The Part 3 cells QCD $G$, $k = 6.8939\times10^7$, $n = 5$, and LambdaCDM $T$, $k = 10^5$, $n = 5$,
   reproduce 8 of 8 each. The LambdaCDM cell's figures equal prompt 18's line at every printed digit.
7. **The answers.** §1 answers Q1–Q8 in order, each opening with a direct statement and a number, and the table has
   no empty cell. Every number in §1 and the table was found in `out/p5_readings_part*.txt` or prompt 18's
   `p3_readings.txt`, with one exception: the table's error in the interval holding the discontinuity. That figure
   was recomputed from `out/p4_consumers_shard*of5.json` as $6.213\times10^{-4}$ ($T$) and $3.81\times10^{-5}$ ($G$).
   The text "$\le 6.2\times10^{-4}$" was corrected to "at most $6.21\times10^{-4}$", with its source named.

   **One Part 4 off-node error, recomputed independently.** The $e^5$ run came from production's integrator, but
   the spline (`make_interp_spline` in $\log(1+z)$ with `HANDOVER_OVERLAP_NODES`), the quarter points, a tight
   reference re-run there, and an envelope independent of the representation were built by the orchestrator. They
   give, at the worst interval:
   - LambdaCDM, $k = 10^5$: 0.1648, against the record's 0.1652;
   - QCD, $k = 3\times10^8$: 0.0194, against 0.0192.

   The difference is the envelope's definition. The $e^5$ stops agree to every printed digit.
8. **Issue movement.** `issues.md` proposes a movement for each `[18-…]` issue, `[17-kc-…]`, `[14-…]` and
   `[16-…]`, and nothing in the records recommends a design or treatment. The board records
   `[19-kc-cannot-solve-the-segment-above-a-qcd-break-point-at-most-k]` as a narrowing of `[17-kc-…]`, as
   `issues.md` allows, so four issues are opened, not five.
9. **The records.** The new scripts and the copies are `black`-clean. Every output names its script's SHA-256, and
   all but `c00_controls.*` (deviation 6) match the committed scripts. All 30 relative links resolve, and every
   deviation is classified.

**An incident in the review, and its repair.** To re-run C3 with its output kept out of `out/`, the orchestrator
imported `c00_controls` after `bp_common`. Because `bp_common` puts `from_18/` first on `sys.path`, that import
loaded **prompt 18's** `c00_controls.py`. Its `hp.write_text`, which `bp_common` re-points to this prompt's `out/`,
overwrote `out/c00_controls.txt` with prompt 18's control output. `out/c00_controls.json` was not touched. The text
record was rebuilt two independent ways:
- from the JSON, with `c00_controls.main`'s own format strings;
- from the subagent's console log of the run of record (`c00b.log`, 22:16).

The two agree line for line (32 of 32), and the header matches the original's first 30 lines, which were read
before the overwrite. The file was restored with its original mtime, `1797286607.726924189`. It is committed as
restored, SHA-256 `fb54c481…`. The overwritten copy was kept in the orchestrator's scratch directory. C3 was then
re-run correctly, by loading the script from its path (check 2).
