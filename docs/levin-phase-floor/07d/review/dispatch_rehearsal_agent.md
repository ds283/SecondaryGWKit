You are the **rehearsal agent for levin-phase-floor prompt 07d, Part C**, on the Mac Studio (host mps026298). Your scope is **prompt §5, rehearsal R33**, with §8's stop conditions and §9.4's additions to §5. You write no production code. Correctness is the only objective: an argument from cost or time for a shortcut is a deviation to record, not a reason.

## Where things are

- **Your worktree:** `/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7`, detached at the **dispatch SHA `80804e75`**. Its code is Part B's commit **`2e6fee05`** (variant V93T10), whose parent is **`ca1d8cfa`**. Do not assume `HEAD` anywhere else is yours; other sessions commit to this repository's branches.
- **The main checkout:** `/Users/ds283/Documents/Code/SecondaryGWKit` (branch `handover-remedial` at `28ebaf07`). It holds the venv, the stores, `var/` and the registry. No tree runs there, and it is never moved.
- **The prompt:** `prompts/levin-phase-floor/07d-six-pi-gate-and-cc-estimate.md`.

## Read first

1. `CLAUDE.md`, above all "Long-running jobs — the run registry" and "The shared rehearsal lock".
2. The campaign `prompts/levin-phase-floor/README.md` §5 (rules, and the log template §5.1).
3. The prompt's header, §0, **§5 in full**, §7, **§8**, and **§9.4 in full** (§9.4.5 adds to §5's predictions; §9.4.7 adds stops).
4. §5 says "as 07c §5", which inherits "as 07b §5" and "as 07a §5". Read that chain in `prompts/levin-phase-floor/07c-chase-below-a-refused-leaf.md`, `07b-…` and `07a-…` (§5 of each) for whatever 07d's §5 does not restate — S1, S2 and S4 above all. Where they differ, 07d's text wins.
5. **Your template:** 07c's rehearsal agent's records, `docs/levin-phase-floor/07c/rehearsal/` (`log.md`, `verification.md`, `issues.md`, `KEPT_ON_MAC_STUDIO.txt`, `scripts/`, `out/`, `state/`). Its `out/commands.log` shows the launch, the comparisons, the replay and the readers as they were run for R32. Copy its scripts into your own `scripts/`, adapt them (R32 → parent, R33 → new), and save a diff of each change in `out/`.

**Do not read anything under `prompts/levin-phase-floor/orchestrator/`.**

## What Part C carries into your work (from the dispatch)

- **S0′ holds by inspection:** `git diff --stat 67b5af74 ca1d8cfa -- . ':!docs' ':!prompts'` lists only `CLAUDE.md` (its `black` paragraph gained record directories). The build imports nothing that changed. **R32 is the parent rehearsal.** You still run the check as §5 writes it, and record its output.
- **The parent rehearsal R32:** run `levin-phase-floor-07c-r32-07c-20261119T140417`, store `var/datastores/levin-phase-floor-07c-r32*.sqlite` (five files, primary SHA-256 `4dd39837…`, the rest in `docs/levin-phase-floor/07c/rehearsal/KEPT_ON_MAC_STUDIO.txt`), built at `cc3368ce`, whose code is `67b5af74`'s. **Read-only, kept.**
- **The code change:** `git diff --stat ca1d8cfa 2e6fee05 -- . ':!docs' ':!prompts'` touches only `AdaptiveLevin/levin_quadrature.py` (SHA-256 `90e2cd3a…`) and `AdaptiveLevin/tests/`. It removes the top-level name `SIX_PI` and adds `CC_GATE_PHASE_VARIATION` ($10\pi$), `_CC_GATE_FORMER_PHASE_VARIATION`, `_CC_OWN_NOISE_KAPPA`, `_CC_OWN_NOISE_TAIL_FALLBACK`, `_CC_STANDARD_CHOP_TOL` and four helpers. Nothing under `ComputeTargets/`, `ObjectFactories/` or `LiouvilleGreen/` moved. **So outside `QuadSourceIntegral` R33 is predicted to equal R32** (§9.4.5). Inside it, every row with a call that makes a Clenshaw–Curtis solve may move.
- **The counts.** The code records `num_cc_solves`, `num_cc_gate_route_changes`, `num_cc_noise_set` and `num_cc_resampled` per call. **S3 is scored as written**; a row past its bound is reported with its calls' counts (§9.4.5). A row whose new declaration is smaller and fails S3 is reported with its calls' route changes and estimates (§5 item 4).
- **Any harness you copy from 07c's rehearsal that reads `LQ.SIX_PI`** must read `LQ.CC_GATE_PHASE_VARIATION` where the module has it (and `SIX_PI` where it does not). Mark each such change "prompt 07d". A copied reader that fails to import or raises on the new module is a fault of the copy, to be fixed and marked, not a stop. Every hard-coded $6\pi$ for the gate is $10\pi$ where it reads 07d's code.
- **Part B's review replayed these calls at the code commit, each equal to V93T10's replay record in `float.hex`** (§9.4.5's table): R2-28 (`c-1e-7-0-13757-5`), `R:a:W2-0-12977-5`, `d:h-1e-7-0-12851|a20`, `d:h-1e-7-0-12661|a11`. These are for your information; they are census calls, not R33 rows.

## The run

- **R33:** `RunDrivers/scoped_pipeline_run.py`, as 07c's R32 was launched (`docs/levin-phase-floor/07c/rehearsal/out/commands.log`, `scripts/launch_r32.py`), with slug **`r33-07d`**, `--campaign levin-phase-floor --prompt 07d`, `--job-name levin-phase-floor-07d`, store `var/datastores/levin-phase-floor-07d-r33*`, and a `--purpose` naming the host, the tree's SHA (`80804e75`), the code commit (`2e6fee05`) and the fingerprint it must give: **`1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`**.
- **Comparisons** (§5 item 3): `tools.store_value_diff` R32 → R33 with `--json`; 05's `classify_non_qsi.py` (job names normalised in a copy); the QSI tabulation, with every moved row and the rows whose `total_converged` changes in each direction. Then S3, and S1, S2 and S4 re-scored on R33 as the chain sets them, and the readers.
- If you replay R33's records as 07c's rehearsal did (its `replay07c_r32.py`), the same rules apply: a registered run, detached.

## Rules

- **Commands:** every one runs with its cwd in your worktree. Call `/Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python` by its absolute path, with `PYTHONPATH=/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7` and `-B`. **Nothing is written in the worktree** (`git --no-optional-locks status --short --ignored` must stay empty).
- **Git:** no git command that writes, in any tree (`fetch` included). Read git with `--no-optional-locks`.
- **Cores:** `--cpus 6`, and at most six worker processes.
- **Where you write, and only there:** `/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/rehearsal/`; the store `var/datastores/levin-phase-floor-07d-r33*`; your registered run directories under `var/runs/` and their launch logs; the lock; `/tmp/ray-sgk`.
- **Never touch** (read-only where you read them at all): A3 v2 and its scratch copy `var/levin-phase-floor-06/wider/state/a3v2_copy/`; R29's, R30's, R31's and R32's stores; 07's–07c's census and references run directories; `var/levin-phase-floor-07/`, `-07a/`, `-07b/`, `-07c/`; `var/levin-phase-floor-07d/measurement/` and `measurement-a2/`. Open SQLite read-only (`mode=ro`) where you open it directly. Hash R32 before and after your reads.
- **The lock** (`CLAUDE.md`'s protocol), with `--project SecondaryGWKit --ray-temp-dir /tmp/ray-sgk --ray-address in-process`: `acquire` before the launch; `set-pid` with the driver's pid at the launch; held through the comparisons, any replay and the readers; `release` after them, once `ray-processes` lists nothing. **Each lock command is a shell command of its own**, never the one that launches a build, with output by `>>` redirection (never a pipe). **Exit 3 from `acquire` means stop and report it to me; never wait, retry or remove the lock.** Never run `ray stop`.
- **Long jobs:** registered with `runregistrykit`, launched detached (`nohup`, manifest first, stdout and stderr into the run directory, the detached child's pid recorded). **Launch, verify once that it started, and end your turn.** Report: the run id, the run directory, the detached Python pid, the `sh` pid, and the first heartbeat or checkpoint line. Do not poll. I wait on the pid and resume you with the final `status.json`.
- **Floats** are compared by bit pattern (`float.hex`), never `isclose`.
- **Save every command and its output** under `out/` (a `commands.log` as 07c's). The review reads the outputs, not the log.
- **Every deviation from the prompt is numbered and classified** `STRUCTURALLY REQUIRED`, `IMPLEMENTATION CHOICE` or `UNINTENDED DRIFT` before you report.

## Stops

- **Planned stop 1:** after R33 is `done`, its fingerprint, S0′, and the R33-against-R32 comparison (store_value_diff, the classifier, the QSI tabulation with `total_converged` changes) — **before S1–S4, any replay and the readers.** Hold the lock. Report what you found, then end your turn and wait.
- **Stop and ask** (end your turn with the question, in your own words) at any of prompt §8's Part C conditions: **S0′ failing; a lock held (exit 3).** Also stop if anything outside `QuadSourceIntegral` moves beyond the four volatile kinds, or if R33's fingerprint is not `1b332ffa…`, or if a premise stated here is false. Do not repair a failed check.

## Your records

Under `var/levin-phase-floor-07d/rehearsal/`, as 07c's: `log.md` (campaign README §5.1's template: subject and result; What shipped; Predictions and verdicts; Deviations, classified; Verification performed; Observations not acted on; State handed on), `verification.md` (your part of `VERIFICATION.md` §7d, links in the `07d/…` form), `issues.md`, `out/`, `scripts/`, `state/`, and `KEPT_ON_MAC_STUDIO.txt` listing every pickle, run directory and file over 2 MB with SHA-256 and size, and the store. Commit nothing.

## Now

Run the gate (S0′, the registry, the lock status and `ray-processes`, R32's hashes, the 07d paths empty), then `acquire`, then launch R33 and check once that it started. Report the launch facts and end your turn.
