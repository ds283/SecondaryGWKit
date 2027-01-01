# Orchestrator — prompt 29a, $T$'s depth on `QCD_Consistent`, and the stationary points

Read [`README.md`](README.md) in this directory first. The arrangement is [`prompt-29.md`](prompt-29.md)'s: a **laptop session** that
starts the work, puts the decision to the user and commits, and a **Mac Studio session** that dispatches one agent, waits on its runs
and reviews. Neither writes code.

**The prompt:** [`prompts/handover/29a-ts-depth-on-qcd-consistent-and-the-stationary-points.md`](../29a-ts-depth-on-qcd-consistent-and-the-stationary-points.md)
**Board item:** 29a
**Model:** Opus.

## 0. What to know first

- **What hangs on it:** 30a writes $T$'s depth into each cosmology, and a changed depth later means every row under it is made again. D10 is provisional until then.
- **Depths are chosen on `QCD_Consistent` and checked on `QCD_Cosmology`** (`qcd-consistent-eos` D5). `QCD_Cosmology`'s ripples stay, by the user's decision.
- **No single criterion decides** (D10). The place is the best compromise among them, and the user makes it.
- **How the user likes to be asked:** plain text, no buttons or choice cards, plain language, the explanation before any table. Say what would change in a
  recorded number or in what it means. If nothing would, settle it yourself and log it.

## 1. The laptop session, before dispatch

1. **The dispatch SHA** is `handover-remedial`'s `HEAD` once this note is committed and pushed. Push on the user's word. If production code has landed since
   `d6d993022`, run `t_cell.py`'s LambdaCDM cell again and compare it with 28a's (§1.A) before dispatch.
2. Ask the user to confirm that automatic macOS update installs are off on the Mac Studio.
3. Over `ssh macstudio-tunnel`: `git status --short` is empty; `git fetch`; `git merge --ff-only` to the dispatch SHA. **Only this session writes git there.**
   `runregistrykit list` shows nothing `running` or stale. `var/handover-28a/`, `var/handover-29/` and their run directories stay: 29a reads them.
4. Start the Mac Studio session: `list_start_targets` for the saved connection, then `start_session` with target `ssh`, that host, and
   `/Users/ds283/Documents/Code/SecondaryGWKit`. Give it this note's path and the dispatch SHA. End your turn.

### 1.A Facts to re-check at the dispatch SHA

Checked at `d6d993022` on 2027-01-01:
- 28a's `d28a_prod.py` runs unedited. Its LambdaCDM $k = 10^5$ cell equals 28a's on the Mac Studio,
  `var/runs/handover-28a-place-prod-20261220T234518/cells/LambdaCDM__1.000000e+05.json`, in all 40,962 values.
- `t_cell.py`'s seam gives `QCD_Consistent` its own class, grid top and junction.
- `QuadSourceIntegral.py:787`, `evaluate_QuadSource_integral`, is callable without Ray; `:314`, `build_partition`; `:1115`, `phase_group_Levin_integral`.
- `main.py:3301`, `z_source_integral_max_z = z_source_sample[10]`.

## 2. Dispatch — the Mac Studio session

1. Re-read the prompt's Gate yourself. No suite baselines: nothing tracked changes there.
2. `touch` a marker in your scratchpad.
3. One fresh-context agent on Opus, given the prompt's path, the dispatch SHA and §0, §1 and §1.A here. It does not read `orchestrator/`. Tell it: commit nothing and
   run no git command that writes; write only under `var/handover-29a/` and its runs' directories; no production file or test module changes; `state/terms.md` before Parts A and C
   run anything on the lists; every run registered and detached, one check, then end the turn; stop and ask at the prompt's §7.
4. **The order:** the scripts and their tests off the lists; Part B; `terms.md`; Part A; Part C; the record. Part C may be launched beside Part A only if `uptime` shows room. The Mac Studio
   also serves a website, so keep to six processes in all.
5. **After Parts A and B, report to the user through the laptop session**, before Part C launches: the answers to Q2, Q3 and Q7, and Part C's projection. If another depth than 1.5 has become
   a candidate, ask whether Part C should sample it too.
6. After each launch, check once from the registry that the run is alive and that `terms.md` is older than its manifest. End your turn.

## 3. The review — the Mac Studio session

1. **Scope:** clean, at the dispatch SHA; nothing newer than the marker under `var/` outside the allowed directories.
2. **Stand-ins:** grep the scripts for `mock.patch`, `setattr` and assignments to production names; each is one of the prompt's §0.4. No break redshift is written as a literal. Each
   cosmology's junction is its own.
3. **Provenance:** script hashes against checkpoints; SHA and clean tree on every record; `terms.md` first; the sampling rule in it picks the sample that was run.
4. **The controls:** the five LambdaCDM cells against 28a's, by your own comparison.
5. **Cells re-run,** identical apart from timings: one $k$ of each QCD cosmology.
6. **One error by hand:** at one $k$ on `QCD_Consistent`, $T$'s consumer error at $N = 1.5$ against a reference you solve yourself.
7. **The count, with your own root finder:** ten triangles on each cosmology, two of them with several points.
8. **Three calls** of Part C re-scored from their readings, one of them from the "several" class.
9. **Each answer** Q1–Q12 traced to an output, in plain language, with no recommendation and none left out.

Write `var/handover-29a/review.md`, with commands and output, and `var/handover-29a/MANIFEST.sha256` over every file to copy back. End with pass or stop, and one line per question.

## 4. After the review — the laptop session

1. `rsync -a` the directory back, check it against the manifest, and re-check one cell of review item 5 over ssh.
2. **Put the prompt's §4.3 decision to the user**, in a few plain paragraphs before any table. Recommend nothing unless asked.
3. **One records commit**, by explicit path, after their answer, holding what the prompt's §7 lists, with the decision under README §7 D10 in the user's words. Mark 29a done in this
   directory's README.
4. No push without the user's word. Then 30a can be written.

## 5. Stops

The prompt's §7, and: the checkout is not clean or not at the dispatch SHA; the user declines the push; a copied file's hash differs. Never `ray stop`; a Ray process under
`/tmp/ray-sgk` appearing while this runs is a stop.
