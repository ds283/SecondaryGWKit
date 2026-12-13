# Orchestrator — prompt 15, the seam-band rows at A3 v2's code and at today's

Read [`README.md`](README.md) in this directory first, and [`prompt-11.md`](prompt-11.md), whose
arrangement this prompt reuses. **You do not write code.**

**The prompt:** [`prompts/handover/15-seam-band-rows-at-current-code.md`](../15-seam-band-rows-at-current-code.md)
**Board item:** 15 · **Closes:** `[11-seam-band-rows-deviate-from-the-oracle-by-up-to-two-orders]`,
if the prompt's acceptance item 4 holds; otherwise narrows it · **Model:** Opus, as the prompt
recommends.

## 0. What makes this dispatch unusual

**You run on the Mac Studio, as 10's and 11's orchestrators did.** You are a Claude Code session
over the saved `MacStudio` SSH connection, in `/Users/ds283/Documents/Code/SecondaryGWKit`,
started by the laptop session. You dispatch the executing agent **in that checkout**, review there,
and **commit nothing**. The records commit is made on the laptop (§4).

**Prompt 14 runs at the same time, on the laptop**, in a worktree of its own. The two share no
host, no file and no run. They meet only on the board and `docs/OPEN_ISSUES.md`, at landing;
whichever lands second resolves both by reading both sides, and re-counts the index.

**Before you start, the laptop session** (not you):
1. commits the prompt, this note and the board's row for 15, which is the dispatch SHA;
2. pushes `handover-remedial`, on the user's word (the branch was two commits ahead of `origin`
   when this note was written);
3. fast-forwards the Mac Studio's checkout to it (`git fetch` and `git merge --ff-only` there).
   **Only the laptop session writes git on the Mac Studio.** You and the agent run no git command
   that writes, `fetch` included.

**Facts checked by the laptop on 2026-12-13,** on the Mac Studio over `ssh macstudio-tunnel`,
read-only. Pass them on.
- **The checkout:** `handover-remedial` at `48b93a2c` ("Retire A3 v2's scratch copy now that
  levin-phase-floor 08 is done"), 24 commits behind the laptop, `git status --short` empty.
- **The registry:** 145 runs, all finished; nothing `running` or stale.
- **Disk:** 59 GiB free (94 % used). The prompt writes megabytes; this is not a constraint, but
  record it.
- **A3 v2:** `var/datastores/handover-A3-v2-lambdacdm.sqlite`, four shards and its sidecar
  manifest are present.
- **08's census index:** `var/levin-phase-floor-08/factfinding/state/index/rows.jsonl`, 18,560
  lines, SHA-256 `5e608395e02671be979097c7f7d17c4ee3de67513f8a2a24cf64bcce9b1ac9f4`. Its
  `header.json` names the checkpoint
  `var/runs/levin-phase-floor-08-census-20261202T184219/checkpoint.jsonl` at `8817b441…` (3.8 GB).
  A line carries `unit` (`h-1e-7-<shard>-<serial>`), `rtol_s`, `row` (`<shard>-<serial>`),
  `status` and `result` (`total`, `total_abserr`, `total_converged`, `total_phase_limited`,
  `numeric_quad`, `WKB_Levin`, `analytic_rad`, by hex).
- **A checkpoint record** has `data` with, among others, `shard`, `serial`, `row`, `stored`
  (`total`, `total_abserr`, `total_converged`, `WKB_Levin`, `numeric_quad`, …), `result` (the
  same, plus `analytic_rad` and `total_phase_limited`), `calls`, `other_calls`, `GkPolicy`,
  `rebuild_s`, `rebuild_checks_all_hold` and `tree_head`. **`result` holds no partition.**
- **The code since the census's.** The census ran at 08's code (`51ed6f69`). Since then
  `AdaptiveLevin`, `ComputeTargets`, `Quadrature` and `config` changed in 08a–08c (text) and 09
  (`5573c5e8`, two row-level columns). 09's rule 7 pair (R35 against R34) found every computed
  value bit-identical. So the census's values are today's.
- **Shell.** Every command that takes arguments from a variable runs through `bash`, not zsh.

## 1. Before you dispatch

1. **The Gate**, re-read by you, as the prompt states it. Anything else is a stop. Do not fetch.
2. **The `var/` marker:** `touch` a file in your session scratchpad immediately before dispatch.
3. **No suite baselines.** The prompt changes no tracked file.

## 2. Dispatch

One fresh-context subagent, on **Opus**, in the Mac Studio's checkout. Give it the prompt, the
dispatch SHA and §0 of this note. It does not read `orchestrator/`. Tell it plainly:
- **`HEAD` is not its own.**
- **Commit nothing, and run no git command that writes.**
- **Write only under `var/handover-15/`.** A write anywhere else is a stop: the store, its sidecar,
  the census's run directory and Part D's index above all.
- **`state/rules.md` comes before any listing.** No ranking, listing or class is computed before
  it exists.
- **Save every command and its output.**
- **Stop and ask** at any of prompt §5's conditions.
- **Recommend nothing about the build.**

## 3. The review — on the Mac Studio, after the agent reports

1. **Scope.** `git status --short` is empty and `HEAD` is the dispatch SHA. `find var -newer
   <marker>` lists only `var/handover-15/`.
2. **The inputs are unchanged.** The before and after SHA-256 of A3 v2's five files, its sidecar,
   `rows.jsonl` and the checkpoint agree; re-run `store fingerprint` without `--write` yourself:
   `0e32f24a…`.
3. **The census's scope** (`state/census_scope.md`) quotes the harness and a record, and its
   statement matches what you read in `harness.py`'s docstring.
4. **The join.** 9280 rows; 9280 units at each `rtol`; the stored totals bit for bit. Re-check
   ten rows yourself, chosen by a seed you write down first, among them the 96.9 row: A3 v2's
   `total` against `rows.jsonl` and the checkpoint's `stored`.
5. **`rules.md` first.** Its mtime precedes every listing output; its hash is in the log; each
   bound names its source. Re-derive $\tau_{\rm seam}$ yourself from SEAM-RESIDUE.md §1, and
   one decade's $\tau_{\rm oracle}$ from the rows.
6. **The classes.** Recompute $E$, $\sigma$ and the class at A and H7 for five listed rows,
   the 96.9 row among them, with a reader of your own. They agree with `rows_15.csv`.
7. **The issue movement matches the evidence.** `[11-…]` is proposed closed only if acceptance
   item 4 holds. Every D and U row at H7 is in `seam_rows_15.txt` with §3 item 5's records.
8. **The records.** `log.md` has every heading of `logs/11-a3-v2-seam-record.md` and classifies
   each deviation. `verification.md` is written as `docs/handover/SEAM-BAND-ROWS.md`, with links
   relative to `docs/handover/` (the `a3-v2/seam-rows/…` form). `issues.md` exists. Nothing in
   them recommends a build.

Write your verdict on each check to `var/handover-15/review.md`, with the commands you ran and what
they printed. End the turn with a report:
- pass or stop;
- the counts of N, D and U at A, H7 and H8, by decade;
- the 96.9 and 20.5 rows' classes at A and at H7;
- every D row at H7, in one line each.

## 4. After the review — on the laptop

The laptop session is woken when this one ends. It copies `var/handover-15/` back with `rsync -a`,
gzipping any CSV over 2 MB and recording its SHA-256, and checks every copied file by SHA-256
against a list made on the Mac Studio first. It re-checks check 4's ten rows over
`ssh macstudio-tunnel` itself. Then, in **one commit**:
- everything to `docs/handover/a3-v2/seam-rows/`;
- `verification.md` as `docs/handover/SEAM-BAND-ROWS.md`;
- `log.md` to `logs/15-seam-band-rows-at-current-code.md`;
- the board: 15's row and item; `[11-…]` closed into §4 or narrowed;
- anything `issues.md` opens;
- `docs/OPEN_ISSUES.md` to match, with the count and date corrected by counting;
- this directory's README row for 15.

Then it puts the result to the user, beside the question it was taken for: whether `handover`'s
next production build goes in before E1. **The user decides.**

## 5. Stop and ask the user

Relay verbatim; do not adjudicate. **Never write to the store, the census's records or the A3 v2
run directory**, and never run a git command that writes.
