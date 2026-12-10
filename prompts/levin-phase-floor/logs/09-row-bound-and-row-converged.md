# Log — prompt 09, what a row requests, and what a row's `total_converged` says

Prompt [`09-row-bound-and-row-converged.md`](../09-row-bound-and-row-converged.md); orchestrator note
[`orchestrator/prompt-09.md`](../orchestrator/prompt-09.md). One section per part (prompt §7). Parts 0 and A ran on the
Mac Studio; their own logs, in README §5.1's form, are copied back under `docs/levin-phase-floor/09/` and are the record.
This file points at them and records the orchestrator's part.

## Part 0 and Part A: the Mac Studio record (appended by the orchestrator, 2026-12-10)

- **Dispatch:** 2026-12-09 at 19:20Z, one measuring session in the worktree `SecondaryGWKit-lpf09-9380f80`, detached at
  `9380f808` (code 08c's `659558a6`), on the user's words *"Yes, kill them, push, and dispatch with Part 0"*. Before
  dispatch, on the user's word, the orchestrator ended 11 orphaned processes of another project (KYLoopTransport, a
  multiprocessing pool whose parent had died on 2026-12-07) that held one core.
- **Part 0's log:** `docs/levin-phase-floor/09/copy_records/log.md`. The copy was certified by prompt §1's second check,
  because SQLite's version stamp differs; 3 deviations.
- **Part A's log:** `docs/levin-phase-floor/09/measurement/log.md`. 14 deviations, each classified: 2
  `STRUCTURALLY REQUIRED` (9, the F2 replay's population; 10, the remedy's divisor, the user's choice), 1
  `UNINTENDED DRIFT` (13, a script first run from the records directory, re-run from the worktree with equal output),
  the rest `IMPLEMENTATION CHOICE`.
- **The one question relayed:** the remedy's divisor, because prompt §2.3's "$C_{\rm sum}$ bounds it" was false on some
  rows. The orchestrator recommended $C_{\rm sum}$, with the rows where it fails tabulated apart. The user: *"Yes, go
  with C_sum and the separate table"*. The premise's failure is the orchestrator's error in writing §2.3, recorded as
  Part A's A-2.
- **Runs:** `levin-phase-floor-09-a-nq-20261209T200514` (438 s), `-a-run-20261209T201343` (29,946 s),
  `-a-remedy-20261210T043616` (10,254 s), all finished with exit 0. Their run files are copied to the laptop's
  `var/runs/` and listed with SHA-256 in `docs/levin-phase-floor/09/laptop_rechecks/run_files.sha256`. The remedy's last
  ~17 minutes overlapped another project's job, so its cost is slightly inflated.
- **The review (note §A.3):** `docs/levin-phase-floor/09/orchestrator_check/README.md`. Every read-only recount and every
  re-run agrees with Part A's records. It found three things the agent's report did not:
  - F5's difference from F1 comes from `_three_bessel_quad`'s test, not from the analytic route's Levin calls;
  - a third reference rule flips one control row's verdict (`3-186`) within the reference's own error;
  - 22 scored C-ref values lie within their reference's error of the threshold.

  The re-runs wrote only `var/levin-phase-floor-09/orchestrator_check/` on the Mac Studio, on the user's word: *"Yes, you
  can run them, although another Claude process is running jobs on the Mac Studio."*
- **The copy-back:**
  - 670 files listed by the agent were copied and each checked by SHA-256;
  - 343 are placed under `docs/levin-phase-floor/09/` (`laptop_rechecks/copy_back.sha256`);
  - 327 that git already held byte for byte are listed in `laptop_rechecks/DUPLICATES_IN_GIT.txt`, not duplicated;
  - the scripts are records, left unformatted and added to `CLAUDE.md`'s list.
- **Gate G4** is written up as the board's §2.5. **Kept on the Mac Studio:** the rebuilt copy, live and registered, and the
  files in each record directory's `KEPT_ON_MAC_STUDIO.txt`.

## State handed on (Parts 0 and A)

- G4 awaits the user. Prompt §3 and §8 are written from the answer and pushed before Part B.
- The copy at `var/levin-phase-floor-09/a3v2_copy/` on the Mac Studio is not retired. Retiring it is the user's call
  (prompt §1).
- The worktree `SecondaryGWKit-lpf09-9380f80` remains on the Mac Studio until Part C's dispatch.
