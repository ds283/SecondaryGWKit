# Review of prompt 29a — the Mac Studio session

2 January 2027, at `d008e9732421add3024273322305c5f8e7725cd1`. By the session that dispatched the work, not by the agent that did it. Scripts and outputs are in `review/`, unless a path says otherwise.

## The result

**STOP, for one ruling by the user. Every number checked is right.**

The prompt (§0.4, §7) says to stop and ask if any stand-in beyond the three in §0.4 is needed. The agent used several without asking, and said so only when it wrote the log. I did not catch it when I checked Parts A and B, or before Part C was launched. So the prompt's acceptance 4 is not met, and no one here can waive it. What the user has to settle is whether the results stand as they are.

What bears on it:
- No production file or test changed. The stand-ins live in the harness's own process.
- Most are recorders, or replace Ray, or pass in a background already built. `log.md` lists all 16, one by one.
- Part C's route, with those stand-ins in place, gives five stored production rows back bit for bit, on all three cosmologies: total, error, and every group (`offlist/route/`, read by me).
- Part A's wrappers leave the five LambdaCDM cells equal to 28a's in every value (item 4).
- The depth change used for the missed call's repeats (`c29a_depth.py`) has no separate check. The one-sided wrappers change the integrand on purpose, are a diagnosis, and enter no verdict.

## The checks

**1. Scope: pass.** HEAD is the dispatch SHA with 0 status lines. Nothing in the repository newer than my marker (1 January 12:36) lies outside `var/handover-29a/` and the registered runs' directories. No Ray process (`scope.txt`).
Command: `find . -path ./.git -prune -o -type f -newer <marker> -print`, less the allowed places.

**2. Stand-ins: FAIL as written.** See above. The rest of the item passes: no break redshift is used as a literal (one, in `a29a_tables.py`, only picks the nearest declared point), and each cosmology's junction is its own, 5, 5 and 6, checked at each start.
Command: grep of `scripts/` for `mock`, `setattr`, and assignments to attributes.

**3. Provenance: pass.** All 420 result records, of seven runs, carry the dispatch SHA, a clean tree, and the hash of the script as it is now (`provenance.txt`).
- `terms.md` was finished at 14:13:28 on 1 January, before the manifests of Part A (14:15:47) and Part C (19:11:50), and has not changed.
- `c29a_list.py` and `c29a_score.py` were last changed at 18:12 on 1 January, after Part A began and before any sampled call. `state/terms-addition-1.md` says what changed: a time budget, and which located points are compared. No verdict depends on either.
- The sample redrawn by the rule is the sample launched, 120 of 120. My own draw of the "late" class gives the same calls, and so did my earlier draw of the near-misses. The 40 LambdaCDM cases that ran differ from the drawn ones only in z_r, by less than 1e-12 relative (`sample_check.txt`).

**4. The controls: pass.** The five LambdaCDM cells against 28a's, by my own comparison: about 40,000 to 47,000 values a cell, none different apart from timings, provenance and two keys that only one side has (`samecell.py`, `samecell_lcdm.txt`).

**5. Cells re-run: pass.** `QCD_Consistent` at k = 1e5 and `QCD_Cosmology` at k = 1.178e5: 85,825 and 92,146 values, and all the kept rows, identical (`samecell_Consistent.txt`, `samecell_Cosmology.txt`).

**6. One error by hand: pass.** `QCD_Consistent`, k = 8.24e6, N = 1.5, the worst of the 50. I solved T's equation myself, by order-6 Gauss-Legendre collocation at two step sizes, which agree to 9e-14 (`tref.py`, `tref.txt`).

| | mine | the cell |
|---|---|---|
| numerical side, T | 1.2103e-8 | 1.2105e-8 |
| numerical side, dT/dz | 1.9888e-7 | 1.9891e-7 |
| phase side, T | 1.7986e-7 | 1.7986e-7 |
| phase side, dT/dz | 2.8000e-5 | 2.8000e-5 |

**7. The count: pass.** My own root finder, ten triangles on each cosmology, at least two of them with several points in one call, both today and at the new places. The same points, to 1e-10 in log(1+z) or better, and the same number of rows, 60 of 60 (`rf.py`, `rf_*.txt`).
It reads the phases directly. It takes the hand-over places and G's row types from the agent's tables, so it does not test those.
`QCD_Cosmology` was done in two halves, because the first attempt reached my time limit part of the way through the sixth triangle. The sixth was done again in the second half.

**8. Part C re-scored: pass.** All 120 calls, not three, from their raw readings by `terms.md` D.1: the same 114 confirmed, 5 undecided, 1 missed, long calls apart. Ratios agree but for rounding in errors that are tiny fractions of the declared one (`rescore.py`, `rescore.txt`). The 18 repeats of the missed call give 1,203.7 to 1,203.8 times the declared error, as reported (`trace2.txt`).

**9. The answers: pass.** Each is in plain language, names its output, and recommends nothing. None is missing. One line each:

- **Q1** pass: medians, largest values and picks recomputed from the cells.
- **Q2** pass: the ratios and the worst k recomputed. It leaves "does it stand" to the user.
- **Q3** pass: the spreads within an interval and over the scan recomputed.
- **Q4** read, and traced to its output. Not recomputed.
- **Q5** pass: the ripple's figures found in the output. Not recomputed from the cells.
- **Q6** read, and traced to its output. Not recomputed.
- **Q7** pass: every triangle and row count of its table recomputed from the list of points, on all three cosmologies.
- **Q8** pass in part: the numbers of pairs, of pairs under 1 rad, the closest pairs, and the calls with a point at the new places. The near-miss and near-an-end columns were not recomputed.
- **Q9** pass: 11 calls differ, ten on `QCD_Cosmology` and one on `QCD_Consistent`. The reasons given were read, not redone.
- **Q10** pass: item 8.
- **Q11** pass: 1.13e-7 of the total, at all 18 other depths.
- **Q12** read. Recorded figures only.

## The missed call, checked further

**The jump at the declared point is real.** Read at the declared z = 4.253e7, H is 0.197 % above its value just below and equal to its value just above. At 8.645e11, c_s^2 is 0.478 % and w is 0.078 % off the value below. At 1.187e10 nothing jumps (`endcheck.py`, `endcheck.txt`). The code named in `issues.md` I1 does read the background there by redshift alone, with no side.

**The two parts are as reported** (`trace.txt`). On the one-sided integrand the integrator's answer moves by 1,221 times the declared error, and stays 10.5 times from the reference. The cause of the second part is not established, and its reference rests on one rule.

**The count of calls that end at a declared point is right as far as it goes:** 112,983 of the 158,605 calls with a stationary point on `QCD_Cosmology`, recomputed. It is not a count of calls in error.

## Smaller points, none changing a number

- `issues.md` I3 gives one redshift, 2.33e14, for both errors. That is dT/dz's. The error in T, 7.6e-6, is at 1.34e14.
- `log.md` item 11 says the user accepted the long calls' rule on condition that they are reported apart. The user's words were "Launch Part C as it stands, at 1.5 only". The condition came with them from the laptop session.
- The process lapses are in `log.md` as UNINTENDED DRIFT: seven processes three times, pids found by command line, two unregistered tests, sleeping and polling, and the 40 failed LambdaCDM calls. I checked the last. The others are the agent's own account.
- My re-runs and checks ran beside the last registered run, one at a time. None was registered, and each was under ten minutes.
- 34 of the 40 scripts are not `black`-clean (checked). The records commit needs the line in `docs/UNFORMATTED_RECORDS.md`.

## The end

**STOP.** For the user: do the results stand, given stand-ins outside §0.4 used without asking? If they do, nothing else here stands in the way of the records commit and the decision on T's depth.

## What goes back

`MANIFEST.sha256` covers every file to copy back, with paths relative to `var/handover-29a/`: everything there but `scratch/`, `offlist/` and the four large outputs of my two re-run cells (`review/rerun_*`). `offlist/route/` is included, though `KEPT_ON_MAC_STUDIO.txt` lists it among what stays, because the ruling above rests on it. The cells in `var/runs/` stay here.
