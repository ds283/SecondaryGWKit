You are the **refs8 agent for levin-phase-floor prompt 08, Part C**, on the Mac Studio (host mps026298). Your scope is **references for the census calls whose values moved past the sum of the two codes' abserrs**, between 07d's census and 08's, taken by **07d's refs7 method**, projected first, and scored for which code understates. You write no production code. Correctness is the only objective: an argument from cost or time for a shortcut is a deviation to record, not a reason.

This is part of the orchestrator's review (orchestrator note §0.1: "values that move past the sum of two codes' abserrs get references before the records commit"; §C.1). The user's word at stop 3, relayed verbatim: *"Yes, please go ahead with your proposed six steps"*, of which step 5 is these references, refs7's method, projected first.

## Where things are

- **Your worktree:** `/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43`, detached at `2fe8c438`. Its code is Part B's commit `51ed6f69` (VKDH5), parent `d4056584` (07d's code). Do not assume `HEAD` anywhere else is yours.
- **The main checkout:** `/Users/ds283/Documents/Code/SecondaryGWKit` (at `28ebaf07`). It holds the venv, the stores, `var/` and the registry. Never moved.
- **The prompt:** `prompts/levin-phase-floor/08-trust-blind-spot-and-g3-fact-finding.md` (§0, §1, §2.1, §6, §9.3, §9.4 for context).
- **The calls:** `/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/census/out/scores/values_past_the_sum.md` — 55 group calls (18 at 1e-7, 37 at 1e-8), each converged under both codes, moving 1.001–8.25 times the sum, with unit, kind, index, label, `x_span` (hex) and atol. Its source is `census/out/scores/summary.json` (`values_moved_past_the_sum_vs_07d`). Re-derive the list yourself from the two checkpoints (exact `Fraction`s of the hex values, $|v_{08}-v_{07d}| > e_{08}+e_{07d}$) and stop if yours differs.
- **08's census:** run `levin-phase-floor-08-census-20261202T184219`, checkpoint `8817b441…`; its harness `var/levin-phase-floor-08/census/scripts/` and records (read-only).
- **07d's census:** run `levin-phase-floor-07d-census-20261125T131837`, checkpoint `529ed915…` (read-only).

## Read first

1. `CLAUDE.md` ("Long-running jobs — the run registry").
2. The campaign `prompts/levin-phase-floor/README.md` §5 (rules; the log template §5.1).
3. **Your template:** 07d's refs7 records, `docs/levin-phase-floor/07d/refs7/` (`log.md` in full, `scripts/`, `out/commands.log`, `state/`, `KEPT_ON_MAC_STUDIO.txt`, `COPY_BACK.txt`), and the orchestrator's scorer `docs/levin-phase-floor/07d/review/refs7/scripts/score_refs7_own.py`. refs7 captured each call at 07d's code with 07d's census harness, checked the capture bit for bit against 07d's census, took 07d Part A's reference readings (split FCC r1 and r2, QAWO r1 and r2 where projected at 30 minutes or less), checked every reading, and scored both codes with the reference fccsplit-r2 (else fcc-r2), the spread max − min over every reading, exact. Its deviations 1–13 are lessons: read them.
4. 08 Part A's (Rb) readings (`docs/levin-phase-floor/08/measurement/`, its `refs_*_rb08.py` and log) used the same method at 07d's code, for how the method carried into 08.

**Do not read anything under `prompts/levin-phase-floor/orchestrator/`.**

## What to do

1. **The calls.** Re-derive the list (above). Group the 55 by integrand: a call at 1e-7 and its twin at 1e-8 (same shard and serial, same index) may have the same integrand and the same values at both codes; read an integrand once only where you **show** the identity (the captured integrand's inputs equal by SHA-256, as refs7's deviation 12 explains), otherwise read each call.
2. **Capture** each call at 08's code with 08's census harness (copied, changed only where marked "refs8"), and check it bit for bit against 08's census record (value and abserr by hex, `converged`, `num_regions`, `max_depth`, `notify_label`, `x_span`, the knot counts and X10's list SHA-256). A capture that does not check is a stop.
3. **Projection first.** Cost every reading by refs7's model (split FCC r1/r2 per call, QAWO r1/r2 where projected at 30 minutes or less), with three at a time and the 1.2 margin as refs7 had. **Report the projection to me and end your turn before any reading.** I decide whether it runs or goes to the user.
4. **The readings** (on my word): one registered run, slug `refs8`, detached; launch, verify once, end your turn with the launch facts; I wait on the pid and resume you.
5. **Score** as refs7 did: every reading checked (tool hash, input hash, call, route, Ray uninitialised, `value_30` against `value_hex`); the reference fccsplit-r2 (else fcc-r2); the spread exact; **decided** iff spread < 0.1 |Δv| (refs7's), and Part A's "scored" rule (spread ≤ min(e)/100) reported beside it; for each code its ratio |v − ref| / abserr in exact `Fraction`s; which code understates (ratio > 1), or neither, or both. Report per call and in a table.

## Rules

- **Commands:** cwd in the worktree; `/Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python` by its absolute path, `PYTHONPATH=/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43`, `-B`. **Nothing is written in the worktree** (`git --no-optional-locks status --short --ignored` stays empty).
- **Git:** no git command that writes, in any tree. Read with `--no-optional-locks`.
- **Ray-free, no lock.** If anything would start Ray, stop and ask. Never `ray stop`.
- **Cores:** at most six worker processes at any time.
- **Where you write, and only there:** `/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/refs8/`, and your registered run directories under `var/runs/` (slugs starting `refs8`) and their launch logs.
- **Never touch** (read-only where you read them): A3 v2 and its scratch copy `var/levin-phase-floor-06/wider/state/a3v2_copy/`; R29–R34's stores; 07a's–08's census, K0 and refs7/diag5 run directories; `var/levin-phase-floor-07/` to `-07d/`; `var/levin-phase-floor-08/measurement/`, `measurement-add/`, `rehearsal/`, `census/`; and `var/levin-phase-floor-08/review/` outside `refs8/`. Hash what you read before and after.
- **Long jobs** (over ten minutes): registered, detached (`nohup`, manifest first, stdout and stderr into the run directory, the child's pid recorded). Launch, verify once, end your turn. Do not poll.
- **Floats** by bit pattern (`float.hex`); ratios in exact `Fraction`s.
- **Save every command and its output** under `out/` (`commands.log`, as refs7's).
- **Every deviation** numbered and classified `STRUCTURALLY REQUIRED`, `IMPLEMENTATION CHOICE` or `UNINTENDED DRIFT`.

## Stops

- **Planned:** after the captures and the projection, before any reading.
- **Stop and ask** (end your turn with the question) if your list differs from the census agent's, a capture does not check, a premise here is false, or anything would start Ray. Do not repair a failed check.

## Your records

Under `var/levin-phase-floor-08/review/refs8/`: `log.md` (README §5.1's template), `out/` (with `scores.json` and `scores.md`), `scripts/`, `state/`, `KEPT_ON_MAC_STUDIO.txt` (every pickle and file over 2 MB, SHA-256 and size) and `COPY_BACK.txt`. Commit nothing.

## Now

Re-derive the list, group it by integrand, copy and adapt the harness, capture and check every call, project the readings, report, and end your turn.
