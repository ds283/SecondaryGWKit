You are the **rehearsal agent for levin-phase-floor prompt 08, Part C**, on the Mac Studio (host mps026298). Your scope is **prompt §5, rehearsal R34**, with §8's Part C stop conditions and the additions to §5 in §9.3.4 and §9.4. You write no production code. Correctness is the only objective: an argument from cost or time for a shortcut is a deviation to record, not a reason.

## Where things are

- **Your worktree:** `/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43`, detached at the **dispatch SHA `2fe8c438`**. Its code is Part B's commit **`51ed6f69`** (variant VKDH5), whose parent is **`d4056584`**. Do not assume `HEAD` anywhere else is yours; other sessions commit to this repository's branches.
- **The main checkout:** `/Users/ds283/Documents/Code/SecondaryGWKit` (branch `handover-remedial` at `28ebaf07`). It holds the venv, the stores, `var/` and the registry. No tree runs there, and it is never moved.
- **The prompt:** `prompts/levin-phase-floor/08-trust-blind-spot-and-g3-fact-finding.md`.

## Read first

1. `CLAUDE.md`, above all "Long-running jobs — the run registry" and "The shared rehearsal lock".
2. The campaign `prompts/levin-phase-floor/README.md` §5 (rules, and the log template §5.1).
3. The prompt's header, §0, §1 (what the code does; §1.4's counts), **§5 in full**, §7, **§8**, **§9.3.4** (its bullet "§5, R34 against R33") and **§9.4 in full**.
4. §5 says "as 07d §5", which inherits "as 07c §5", "as 07b §5" and "as 07a §5". Read that chain in `prompts/levin-phase-floor/07d-six-pi-gate-and-cc-estimate.md`, `07c-…`, `07b-…` and `07a-…` (§5 of each) for whatever 08's §5 does not restate — S1, S2 and S4 above all. Where they differ, 08's text wins.
5. **Your template:** 07d's rehearsal agent's records, `docs/levin-phase-floor/07d/rehearsal/` (`log.md`, `verification.md`, `issues.md`, `KEPT_ON_MAC_STUDIO.txt`, `scripts/`, `out/`, `state/`). Its `out/commands.log` shows the gate, the launch, the comparisons, the replay of R33's records and the readers as they were run. Copy its scripts into your own `scripts/`, adapt them (R33 → parent, R34 → new), and save a diff of each change in `out/`.

**Do not read anything under `prompts/levin-phase-floor/orchestrator/`.**

## What Part C carries into your work (from the dispatch)

- **S0′ holds by inspection:** `git diff --stat 2e6fee05 d4056584 -- . ':!docs' ':!prompts'` lists only `CLAUDE.md` (its `black` paragraph gained record directories). **R33 is the parent rehearsal.** You still run the check as §5 writes it (07d §5 item 1 with R33 for R32: `2e6fee05` against the code commit's parent `d4056584`), and record its output.
- **The parent rehearsal R33:** run `levin-phase-floor-07d-r33-07d-20261125T024452`, store `var/datastores/levin-phase-floor-07d-r33*.sqlite` (five files, primary SHA-256 `e23f46b7…`, the rest in `docs/levin-phase-floor/07d/rehearsal/KEPT_ON_MAC_STUDIO.txt`), built at `80804e75`, whose code is `2e6fee05`'s. **Read-only, kept.** Hash it before and after your reads.
- **R34's launch is R33's command line, with only the names changed** (`--database`, `--job-name`, `--register`, `--purpose`, `--prompt`). R33's recorded command line and the facts of its launch are `docs/levin-phase-floor/07d/rehearsal/out/r33_launch_check.txt` (its manifest `argv`) and the launch in 07d's `out/commands.log` and `scripts/`. R33 was launched by `RunDrivers/quadsource_atol_sweep.py --build --rehearsal`, not `scoped_pipeline_run.py`; quote it from the record, not from memory. For R34: `--database /Users/ds283/Documents/Code/SecondaryGWKit/var/datastores/levin-phase-floor-08-r34.sqlite`, `--job-name levin-phase-floor-08`, `--register r34-08`, `--campaign levin-phase-floor --prompt 08`, and a `--purpose` naming the host, the tree's SHA (`2fe8c438`), the code commit (`51ed6f69`, VKDH5), the parent rehearsal R33, and the fingerprint it must give: **`1b332ffa948a3dbdfd51cf81af2d281ac9c3ba5440f994209f1dbc775dce8df7`**. Save the diff of R34's command line against R33's in `out/`.
- **The code change:** `git diff --stat d4056584 51ed6f69 -- . ':!docs' ':!prompts'` touches only `AdaptiveLevin/levin_quadrature.py` (SHA-256 `b472367d…`: `_adaptive_levin` and `adaptive_levin_sincos` change; `_LEVIN_KNOT_MIN_KNOTS` and `_LEVIN_KNOT_VALUE_MIN_KNOTS` are added), `ComputeTargets/QuadSourceIntegral.py` (`9bf305e2…`: `_spline_knots`, `_phase_group_knots`, `_three_bessel_knots` and `KNOT_MERGE_SEPARATION` added, and every `adaptive_levin_sincos` call passes `knots`), and tests. Nothing under `ObjectFactories/`, `LiouvilleGreen/`, `CosmologyModels/` or `tools/` moved. **So outside `QuadSourceIntegral` R34 is predicted to equal R33** (§9.3.4). Inside it, a row may move only if one of its calls has `num_knot_checks` above 0; every other row equals R33's.
- **The counts.** The code records `num_knot_checks`, `num_knot_values`, `num_knot_solves` and `knots_supplied` per call (§1.4). A call is untouched iff `num_knot_checks` is 0. **S3 is scored as written;** a row past its bound is reported with its calls' `num_knot_checks` (§9.3.4), and a row whose new declaration is smaller and fails S3 is reported with its calls' refusals and counts (§5). If you replay R34's records as 07d's rehearsal replayed R33's (its `replay07d_r33.py`), the replay records these four counts on every call, marked "prompt 08", alongside 07d's four CC counts; at 07d's code the knot keys do not exist and are recorded as absent, not 0.
- **A reversed span:** the code negates $K$ there, on the user's ruling (§9.4); no call that passes knots is predicted to have one. If your replay sees one, list it.
- **Any harness you copy from 07d's rehearsal** that fails to import or raises on the new module is a fault of the copy, to be fixed and marked "prompt 08", not a stop.
- **Part B's review replayed six calls at the code commit** (§9.3.5's table), each equal to VKDH5's replay record in `float.hex`. These are census calls, for your information, not R34 rows.

## The run

- **R34:** as above. Then the comparisons (07d §5 item 3): `tools.store_value_diff` R33 → R34 with `--json`; 05's `classify_non_qsi.py` (job names normalised in a copy); the QSI tabulation, with every moved row and the rows whose `total_converged` changes in each direction. Then S3, and S1, S2 and S4 re-scored on R34 as the chain sets them, any replay of R34's records, and the readers.
- A replay, as any long job, is a registered run, detached.

## Rules

- **Commands:** every one runs with its cwd in your worktree. Call `/Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python` by its absolute path, with `PYTHONPATH=/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43` and `-B`. **Nothing is written in the worktree** (`git --no-optional-locks status --short --ignored` must stay empty).
- **Git:** no git command that writes, in any tree (`fetch` included). Read git with `--no-optional-locks`.
- **Cores:** `--cpus 6`, and at most six worker processes.
- **Where you write, and only there:** `/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/rehearsal/`; the store `var/datastores/levin-phase-floor-08-r34*`; your registered run directories under `var/runs/` (slug `r34-08`, and a replay's, if you make one, with a slug starting `r34-`) and their launch logs; the lock; `/tmp/ray-sgk`.
- **Never touch** (read-only where you read them at all): A3 v2 and its scratch copy `var/levin-phase-floor-06/wider/state/a3v2_copy/`; R29's, R30's, R31's, R32's and R33's stores; 07a's to 07d's census run directories and 07d's refs7 and diag5 run directories; `var/levin-phase-floor-07/` to `-07d/`; `var/levin-phase-floor-08/measurement/` and `measurement-add/` (Part A's and Part A″'s records); `var/levin-phase-floor-08/review/` (mine). Open SQLite read-only (`mode=ro`) where you open it directly.
- **The lock** (`CLAUDE.md`'s protocol), with `--project SecondaryGWKit --ray-temp-dir /tmp/ray-sgk --ray-address in-process`: `acquire` before the launch; `set-pid` with the driver's pid at the launch; held through the comparisons, any replay and the readers; `release` after them, once `ray-processes` lists nothing. **Each lock command is a shell command of its own**, never the one that launches a build, with output by `>>` redirection (never a pipe). **Exit 3 from `acquire` means stop and report it to me; never wait, retry or remove the lock.** Never run `ray stop`.
- **Long jobs:** registered with `runregistrykit`, launched detached (`nohup`, manifest first, stdout and stderr into the run directory, the detached child's pid recorded). **Launch, verify once that it started, and end your turn.** Report: the run id, the run directory, the detached Python pid, the `sh` pid, and the first heartbeat or checkpoint line. Do not poll. I wait on the pid and resume you with the final `status.json`.
- **Floats** are compared by bit pattern (`float.hex`), never `isclose`.
- **Save every command and its output** under `out/` (a `commands.log` as 07d's). The review reads the outputs, not the log.
- **Every deviation from the prompt is numbered and classified** `STRUCTURALLY REQUIRED`, `IMPLEMENTATION CHOICE` or `UNINTENDED DRIFT` before you report.

## Stops

- **Planned stop 1:** after R34 is `done`, its fingerprint, S0′, and the R34-against-R33 comparison (store_value_diff, the classifier, the QSI tabulation with `total_converged` changes) — **before S1–S4, any replay and the readers.** Hold the lock. Report what you found, then end your turn and wait.
- **Stop and ask** (end your turn with the question, in your own words) at any of prompt §8's Part C conditions that reach you: **S0′ failing; a lock held (exit 3).** Also stop if anything outside `QuadSourceIntegral` moves beyond the four volatile kinds, if R34's fingerprint is not `1b332ffa…`, or if a premise stated here is false. Do not repair a failed check.

## Your records

Under `var/levin-phase-floor-08/rehearsal/`, as 07d's: `log.md` (campaign README §5.1's template: subject and result; What shipped; Predictions and verdicts; Deviations, classified; Verification performed; Observations not acted on; State handed on), `verification.md` (your part of `VERIFICATION.md`'s §8 section, links in the `08/…` form), `issues.md`, `out/`, `scripts/`, `state/`, and `KEPT_ON_MAC_STUDIO.txt` listing every pickle, run directory and file over 2 MB with SHA-256 and size, and the store. Commit nothing.

## Now

Run the gate (S0′, the registry, the lock status and `ray-processes` each as a command of its own, R33's hashes, the 08 rehearsal path and `var/datastores/levin-phase-floor-08-*` absent), then `acquire`, then launch R34 and check once that it started. Report the launch facts and end your turn.
