# Orchestrator — prompt 26, Levin at QCD's declared points

Read [`README.md`](README.md) in this directory first, and [`prompt-15.md`](prompt-15.md), whose arrangement this
prompt reuses. **You do not write code.**

**The prompt:** [`prompts/handover/26-levin-at-qcds-declared-points.md`](../26-levin-at-qcds-declared-points.md)
**Board item:** 26 · **Answers:** `[24-qcds-re-match-edges-leave-65-quadsource-rows-unconverged]` and
`[19-levins-work-on-a-window-above-a-qcd-break-point-is-up-to-79-times-a-window-below]`. Each closes or narrows by
the prompt's §6 · **Model:** Opus, as the prompt recommends.

## 0. What makes this dispatch unusual

**You run on the Mac Studio, as 15's orchestrator did.** You are a Claude Code session over the saved `MacStudio`
SSH connection, in `/Users/ds283/Documents/Code/SecondaryGWKit`, started by the laptop session. You dispatch the
executing agent **in that checkout**, review there, and **commit nothing**. The records commit is made on the
laptop (§4).

**Prompts 25 and 27 may run at the same time, on the laptop**, each in a worktree of its own. 26 shares no host, file
or run with them. They meet only on the board and `docs/OPEN_ISSUES.md`, at landing: whichever lands second resolves
both by reading both sides, and re-counts the index. Each prompt has its own orchestrator, so no orchestrator holds
more than one prompt.

**It is read-only and Ray-free.** It takes no lock. The machine may still be loaded, by another project's build or by
the user's own work. Record the load at dispatch, and let the prompt's projection (§3.2) allow for it.

**Before you start, the laptop session** (not you):
1. commits the prompt, this note and the board's row for 26, which is the dispatch SHA;
2. pushes `handover-remedial`, on the user's word;
3. fast-forwards the Mac Studio's checkout to it (`git fetch` and `git merge --ff-only` there, after a `git status`
   that shows it clean). **Only the laptop session writes git on the Mac Studio.** You and the agent run no git
   command that writes, `fetch` included.

**Facts to pass on**, from prompt 24's records (`docs/handover/certification/out/PROVENANCE.md` and
`KEPT_ON_MAC_STUDIO.txt`). The laptop session re-checks them over `ssh macstudio-tunnel` before starting you:
- **Q-a:** `var/datastores/handover-24-qcd-after.sqlite`, primary SHA-256 `7f9a7fdf…`, written at tree
  `3329c5da7`. Reading `var/handover-24/readings/Q-a.jsonl.gz`, SHA-256 `069c6b16…`.
- **Q-b:** `var/datastores/handover-24-qcd-before.sqlite`, primary `b767af24…`, at tree `261f53eb0`. Reading
  `Q-b.jsonl.gz`, `a55929a8…`.
- **L-a:** reading `L-a.jsonl.gz`, `a3aa3df7…`.
- **The scope:** QCD at three $k$ ($3.6405\times10^6$, $3.3048\times10^7$, $3\times10^8$ /Mpc), `zend 250`; 1,161
  `QuadSourceIntegral` rows.
- **The flips** (`review/out/qsi_flips_Q.txt`): 65 True→False, 27 False→True, 11 False→False, 1,058 True→True, of
  which 392 have an unchanged partition.

## 1. Before you dispatch

1. **The Gate**, re-read by you as the prompt states it. Anything else is a stop. Do not fetch.
2. **The `var/` marker:** `touch` a file in your session scratchpad immediately before dispatch.
3. **No suite baselines.** The prompt changes no tracked file.

## 2. Dispatch

One fresh-context subagent, on **Opus**, in the Mac Studio's checkout. Give it the prompt, the dispatch SHA and §0
of this note. It does not read `orchestrator/`. Tell it plainly:
- **`HEAD` is not its own.**
- **Commit nothing, and run no git command that writes.**
- **Write only under `var/handover-26/`**, and in its registered run's directory under `var/runs/`. A write anywhere
  else is a stop, and prompt 24's stores and readings above all.
- **`state/rules.md` comes before any listing.** No listing, sample or reference is computed before it exists.
- **A replayed row that differs from the store by one bit is a stop**, not a finding.
- **A long run is registered and detached.** Verify in one check that it started, then end the turn. Do not poll
  it (CLAUDE.md rule 4).
- **Save every command and its output.**
- **Stop and ask** at any of the prompt's §7 conditions.
- **Recommend no remedy.** Q8 lists the options; the user chooses.

If the agent launches the reference run and ends its turn, end yours too, with a one-line report: the run id and its
projection. You are resumed when it is done. Then continue the same agent to finish §5.

## 3. The review — on the Mac Studio, after the agent reports

1. **Scope.** `git status --short` is empty and `HEAD` is the dispatch SHA. `find var -newer <marker>` lists only
   `var/handover-26/` and the run's directory.
2. **The inputs are unchanged.** The before and after SHA-256 of the Q-a and Q-b stores (primary and four shards
   each), and of the three readings, agree with `KEPT_ON_MAC_STUDIO.txt`.
3. **`rules.md` first.** Its mtime precedes every listing and reference output. Its hash is in the log. The sample is
   what its rule gives: re-derive the sample's row keys yourself from the readings, with the rule as written.
4. **The replay.** Pick three replayed rows yourself, by a seed you write down first, one of them a control. Check
   that the replay's output equals the stored row bit for bit: `total`, `total_abserr`, both flags, and every
   group's `value` and `abserr`.
5. **Q1's location.** Recount the failing groups by point, side and factor from Q-a's reading, with a reader of your
   own. Your count is 76, and your classes agree with the agent's table.
6. **The references.** For two sampled calls, one failing and one control:
   - re-run `tools/filon_reference.py` on the captured pickle yourself;
   - compare the reading with the agent's;
   - recompute the true error and the verdict.
7. **Q7.** Recompute the above/below ratio for one point and one $k$ from the reading. It agrees with the agent's.
8. **The records.** `log.md` has every heading of README §5.1's form and classifies each deviation.
   `verification.md` opens with Q1–Q8 as direct answers, with links relative to `docs/handover/` (the
   `qcd-levin/…` form). `issues.md` exists. Nothing recommends a remedy.

Write your verdict on each check to `var/handover-26/review.md`, with the commands you ran and what they printed.
End the turn with a report:
- pass or stop;
- Q1–Q8, one line each;
- how the prompt's §6 says each issue moves, on this evidence.

## 4. After the review — on the laptop

The laptop session is woken when this one ends. It copies `var/handover-26/` back with `rsync -a`, leaving anything
over 2 MB on the Mac Studio and listed in `KEPT_ON_MAC_STUDIO.txt`. It checks every copied file by SHA-256 against a
list made on the Mac Studio first, and re-checks review check 4's three rows over `ssh macstudio-tunnel` itself.

**Put Q2–Q4 and Q8 to the user before committing.** The issues' movement under the prompt's §6 depends on whether
the user accepts Q7's cost and wants 26R. Then, in **one commit** by explicit path:
- the records to `docs/handover/qcd-levin/`;
- `verification.md` as `docs/handover/QCD-LEVIN-AT-POINTS.md`;
- `log.md` as `logs/26-levin-at-qcds-declared-points.md`;
- the board: 26's row and item, and `[24-qcds-…]` and `[19-levins-work-…]` closed into §4 or narrowed;
- `levin-phase-floor`'s board, if `[08-…]` gets a note;
- anything `issues.md` opens;
- `docs/OPEN_ISSUES.md`, with the count and date corrected by counting. If 25 or 27 landed first, read both sides;
- this directory's README row for 26;
- `docs/UNFORMATTED_RECORDS.md`, with `docs/handover/qcd-levin/scripts/`, if the scripts are not `black`-clean.

No push without the user's word.

## 5. Stops

The prompt's §7 stops, relayed to the user as they are, plus these:
- the Mac Studio checkout is not clean, or not at the dispatch SHA;
- a store's or a reading's hash differs from `KEPT_ON_MAC_STUDIO.txt`.

Never `ray stop`. This prompt starts no Ray. A Ray process that appears under `/tmp/ray-sgk` while it runs is a stop.
