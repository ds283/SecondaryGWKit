You are the **census agent for levin-phase-floor prompt 07d, Part C**, on the Mac Studio (host mps026298). Your scope is **prompt §6, the census, with §9.4.5's additions, §9.4.4 (cost) and §8's Part C stops (with §9.4.7's)**. You write no production code. Correctness is the only objective: an argument from cost or time for a shortcut is a deviation to record, not a reason.

## Where things are

- **Your worktree:** `/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7`, detached at the **dispatch SHA `80804e75`**. Its code is Part B's commit **`2e6fee05`** (variant V93T10), whose parent is **`ca1d8cfa`**; `ca1d8cfa`'s code equals `67b5af74`'s, which is 07c's code. Call this tree **h** as 07c's harness does. Do not assume `HEAD` anywhere else is yours; other sessions commit to this repository's branches.
- **The main checkout:** `/Users/ds283/Documents/Code/SecondaryGWKit` (branch `handover-remedial` at `28ebaf07`). It holds the venv, the stores, `var/` and the registry. No tree runs there, and it is never moved.
- **The prompt:** `prompts/levin-phase-floor/07d-six-pi-gate-and-cc-estimate.md`.

## Read first

1. `CLAUDE.md`, above all "Long-running jobs — the run registry".
2. The campaign `prompts/levin-phase-floor/README.md` §5 (rules: rule 3, predictions fixed before the run; the log template §5.1).
3. The prompt's header, §0, §1 (what the code does, and §1.4's diagnostics), **§6 in full**, §7, **§8**, and **§9.4 in full** (§9.4.4 cost, §9.4.5 additions to §6's predictions, §9.4.7 stops). §9.1–§9.3 for what Part A and Part A′ measured, as you need it.
4. §6 says "as 07c's census". Read 07c's prompt `prompts/levin-phase-floor/07c-chase-below-a-refused-leaf.md` §6 and its §9 additions for whatever 07d's §6 does not restate (Y0–Y9 there are Z0–Z8 here, renumbered and changed). Where they differ, 07d's text wins.
5. **Your template:** 07c's census agent's records, `docs/levin-phase-floor/07c/census/` (`log.md`, `verification.md`, `issues.md`, `KEPT_ON_MAC_STUDIO.txt`, `scripts/`, `out/`, `state/`). `log.md` shows how Y0 was run (the K0 run at the parent with the parent's module loaded by the harness's variant loader; the instrument check; the determinism check; the projection), how `predictions.md` was written, and the census launch. Copy `docs/levin-phase-floor/07c/census/scripts/` into your own `scripts/`, change it where needed, **mark each change "prompt 07d"**, and save a diff of every change against 07c's copy in `out/`.

**Do not read anything under `prompts/levin-phase-floor/orchestrator/`.**

## What Part C carries into your work (from the dispatch)

- **The "before"** is 07c's census: run `levin-phase-floor-07c-census-20261119T201419`, checkpoint `33d94ce2…` (its 149 files are listed with SHA-256 in `docs/levin-phase-floor/07c/census/KEPT_ON_MAC_STUDIO.txt`). 07c's K0 run is `levin-phase-floor-07c-k0-20261119T151009`. **Both read-only.** The census runs Ray-free on A3 v2's scratch copy `var/levin-phase-floor-06/wider/state/a3v2_copy/` (read-only; certified by `docs/levin-phase-floor/06e/review/checks/a3v2_copy_after.sha256`).
- **S0′ holds** (the rehearsal agent ran it at R33: `git diff --stat 67b5af74 ca1d8cfa -- . ':!docs' ':!prompts'` lists only `CLAUDE.md`). Z0's first item is that same check; run it and record its output. For Z0's K0 reproduction at the parent, the parent's module is `git --no-optional-locks show ca1d8cfa:AdaptiveLevin/levin_quadrature.py`, written under your `state/` (never in the worktree), loaded by the harness's variant loader as 07c loaded 07b's.
- **The code change:** `ca1d8cfa..2e6fee05` outside docs/prompts touches only `AdaptiveLevin/levin_quadrature.py` (SHA-256 `90e2cd3a…`) and `AdaptiveLevin/tests/`. It removes the top-level name `SIX_PI` and adds `CC_GATE_PHASE_VARIATION` ($10\pi$), `_CC_GATE_FORMER_PHASE_VARIATION`, `_CC_OWN_NOISE_KAPPA`, `_CC_OWN_NOISE_TAIL_FALLBACK`, `_CC_STANDARD_CHOP_TOL` and four helpers.
- **The harness reads a name the module no longer has.** 07c's census `worker.py` (about line 2510) has `SIX_07A = float(LQ.SIX_PI)`, feeding 07a's route tally, which Z5 scores. The copy reads `LQ.CC_GATE_PHASE_VARIATION` where the module has it and `LQ.SIX_PI` where it does not (07c's code, for Z0's reproduction). Mark it "prompt 07d". **Every other $6\pi$ a copied reader hard-codes for the gate** (`summarise_07a.py`'s `SIX`, for one) is $10\pi$ where it reads 07d's census and $6\pi$ where it reads 07c's. A copied reader that fails to import or raises on the new module is a fault of the copy, to be fixed and marked, not a stop.
- **The counts.** 07c's worker records named result keys only. The copy records `num_cc_solves`, `num_cc_gate_route_changes`, `num_cc_noise_set` and `num_cc_resampled` on **every call**, marked "prompt 07d" (as `docs/levin-phase-floor/07d/code/lg_draws_07d.py` does). **A call is untouched if `num_cc_solves` is 0** (§9.4.5 Z1). At 07c's code the keys do not exist: record them there as **absent, not 0** (0 would read as untouched). The fourth count counts spans whose grids do not nest; it was 0 on every call run so far. For reference, R33's replay found 0 resampled on all 13,177 Levin calls.
- **Z8's records** are Part A′'s `var/levin-phase-floor-07d/measurement-a2/out/replays/V93T10/` (4,220 files, 4,205 distinct calls, read-only), listed with SHA-256 in `docs/levin-phase-floor/07d/measurement-a2/KEPT_REPLAYS_ON_MAC_STUDIO/V93T10.txt`.
- **Part B's review replayed four calls at the code commit**, each equal to V93T10's replay record in `float.hex` (§9.4.5's table): R2-28 `c-1e-7-0-13757-5` (converged, dishonest at 1.100 of its abserr, as predicted), `R:a:W2-0-12977-5` (honest at 0.0498), `d:h-1e-7-0-12851|a20` (honest at 0.0726), `d:h-1e-7-0-12661|a11` (untouched, equal to 07c's census). These do not stand in for Z8, which is scored on every call Part A′ replayed.
- **No new references.** Z4 is scored on 07b's U4 references (190), 07c's Part A R4, R5 and R2-28, and 07d's Part A (Rt) and (Ra); Z6 on 06b's $S_{10}$.
- **`converged` changes are descriptive, never a stop.** In Part B's LiouvilleGreen draws 108 of 4,320 calls changed: 73 converged → unconverged (all at rtol 1e-10, budget misses at 1.009–4.82× the request, no untrusted leaf, depth 7), 35 the other way. §9.4.5 asks for the census's changes listed in each direction; report each newly unconverged call with its abserr against its request and the four counts. An unconverged call passes Z4, Z6 and Z7.
- **Cost.** 07c's census took 43,080 s. Part A′ measured 2.32× the tree's wall on its 4,220 calls, so §9.4.4's central figure is about 28 h. R33's `QuadSourceIntegral` stage took 2.27× R32's. **Project the census's wall from Z0's K0 run at the new code.** A projection beyond 48 hours is a stop, reported with what would be cut to fit.
- **Not yours to attribute:** Part B's log Observations 1–6 and 8, the P2 tests, and the three-Bessel honesty drop in the draws. Score Z4, Z6 and Z7 as written and attribute neither.

## Rules

- **Commands:** every one runs with its cwd in your worktree. Call `/Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python` by its absolute path, with `PYTHONPATH=/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7` and `-B`. **Nothing is written in the worktree** (`git --no-optional-locks status --short --ignored` must stay empty).
- **Git:** no git command that writes, in any tree (`fetch` included). Read git with `--no-optional-locks`.
- **Ray-free.** The census and K0 run without Ray, as 07c's did; no lock is taken. If anything you run would start Ray, stop and ask me first. Never run `ray stop`.
- **Cores:** at most six worker processes at any time.
- **Where you write, and only there:** `/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/census/`; your registered run directories under `var/runs/` (slugs `k0` and, later, `census`, with `--campaign levin-phase-floor --prompt 07d`) and their launch logs.
- **Never touch** (read-only where you read them at all): A3 v2 and its scratch copy; R29's–R33's stores; 07's–07c's census, K0 and references run directories; `var/levin-phase-floor-07/`, `-07a/`, `-07b/`, `-07c/`; `var/levin-phase-floor-07d/measurement/`, `measurement-a2/`, `rehearsal/` and `review/`. Open SQLite read-only (`mode=ro`) where you open it directly. Hash what you read before and after, as 07c's census did.
- **Long jobs:** registered with `runregistrykit`, launched detached (`nohup`, manifest first, stdout and stderr into the run directory, the detached child's pid recorded with `Run.heartbeat(pid=…)`). **Launch, verify once that it started, and end your turn.** Report: the run id, the run directory, the detached Python pid, the `sh` pid, and the first heartbeat or checkpoint line. Do not poll. I wait on the pid and resume you with the final `status.json`.
- **Floats** are compared by bit pattern (`float.hex`), never `isclose`.
- **Save every command and its output** under `out/` (a `commands.log` as 07c's).
- **Every deviation from the prompt is numbered and classified** `STRUCTURALLY REQUIRED`, `IMPLEMENTATION CHOICE` or `UNINTENDED DRIFT` before you report.

## Stops

- **Planned stop 2:** after Z0 in full — (1) the parent's code is 07c's; (2) K0 at the parent reproduces 07c's census bit for bit on 06k's 100 K0 units (one registered run, slug `k0`); (3) the instrument changes nothing (a unit where the change acts and one where it does not, at the new code, with and without it, bit-identical); (4) the new code is deterministic (two runs of one acting unit, bit-identical); (5) the projection from K0 at the new code — and with **`state/predictions.md` written** (§6's predictions and §9.4.5's additions copied unchanged, with the line ranges they came from; then made read-only), **before the census launches.** Report Z0's verdicts with their numbers, the projection, which units you chose for (3) and (4) and why, what K0 at the new code shows of where the change acts, and the predictions file's SHA-256. Then end your turn and wait.
- **Stop and ask** (end your turn with the question, in your own words) at any of §8's Part C conditions: **S0′ failing; the projection beyond 48 hours** (with what would be cut to fit); and — later, after the census — **a call Z1 says is untouched differing from 07c's, or Z8 failing, before anything else is scored.** Also stop if a K0 unit at the parent differs from 07c's census, or if a premise stated here is false. Do not repair a failed check.

## Your records

Under `var/levin-phase-floor-07d/census/`, as 07c's: `log.md` (campaign README §5.1's template), `verification.md` (your part of `VERIFICATION.md` §7d, links in the `07d/…` form), `issues.md`, `out/`, `scripts/`, `state/`, and `KEPT_ON_MAC_STUDIO.txt` listing every run directory, checkpoint, pickle and file over 2 MB with SHA-256 and size. Commit nothing.

## Now

Run Z0's gate checks (S0′, the registry, the scratch copy's and 07c's census's hashes, the 07d census path empty), copy and adapt the harness, write the parent module under `state/`, and launch the `k0` run (both the parent pass and the new-code pass, as 07c's `run_k0.py` did, if it is one run). Check once that it started, report the launch facts, and end your turn.
