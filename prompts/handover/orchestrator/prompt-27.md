# Orchestrator note — prompt 27, the $G$ policy's contract and vocabulary (B3 + C2)

**Prompt:** [`../27-the-g-policys-contract-and-vocabulary.md`](../27-the-g-policys-contract-and-vocabulary.md) ·
**Written:** 2026-12-17, with the prompt, after the re-plan · **Runs:** on the laptop, in a worktree of its own.

**Shape:** one subagent, continued across one fixed stop and perhaps a second.

> **Re-scoped 2026-12-18, after Part A (`5301e4a05`), on the user's decision: Part B is C2 alone** (the prompt's
> §8). §9 below replaces §4–§7 for Part B; §8 still applies at the end. No rehearsal pair is expected.
- **Part A** is a reading. It changes no production file. It ends in a stop where you put the options to the user.
- **Part B** implements the user's choice in the same worktree, with the same subagent.
- **A rehearsal pair** follows only if the prompt's §3.4 calls for one. It is a separate dispatch on the Mac Studio,
  under the lock, inside a window the user gives, orchestrated as prompt 24's Part B was.

Read [`README.md`](README.md) in this directory first: its rules bind you. **You do not write code.**

## 0. Before dispatch

- **The dispatch SHA** is the commit that lands this note and the prompt on `handover-remedial`. Part A and Part B
  run on the laptop, so they need no push. A pair on the Mac Studio needs Part B's commit pushed first, on the
  user's word.
- **Commit by explicit path** (`git commit -- <paths>`), never with a bare `git commit`. Other sessions work in the
  main checkout.
- **Prompts 25 and 26 may run at the same time** (the user, 2026-12-17). Run this prompt from a session of its own:
  do not orchestrate 25 or 26 from it.
  - 26 is read-only on the Mac Studio and takes no lock. It shares only the board and `docs/OPEN_ISSUES.md`.
  - 25 runs on the laptop in its own worktree. It shares the board, `docs/OPEN_ISSUES.md` and
    **`ComputeTargets/tests/test_quadsource_integral.py`**. **That module is a merge point.** If Part B under option
    (ii) or (iii) changes its stand-in for `GkSourcePolicyData` while 25 has changed its fixture, whichever of 25 and
    27 lands second merges the other's change by reading both sides, and re-runs both prompts' tests in that module.
    Tell the user before you merge; do not resolve a conflict in that module silently.
  - The board and the index: whichever lands second resolves them by reading both sides, as `handover` 03 and 04 did.
- **The prompt's §0.1 holds eight readings made while writing it.** The subagent confirms each before relying on it.
  The two that matter most:
  - item 1: `GkSourcePolicyData` is also $G$'s consumer, so "removing the layer" can only mean removing the
    classifier and the policy objects;
  - item 7: **`crossover_z` must not move by a bit** under any option. Where $G$ changes representation is prompt
    29's question.
- **C2 is decided** (delete `maximize-numeric` and its branch). Do not reopen it with the user.

## 1. Set-up and the Gate

1. **Discovery.** Run `./venv/bin/python -m runregistrykit list` in the main checkout. Report anything running or
   stale.
2. **The worktree.**
   - `git worktree add -b handover-27-policy ../SecondaryGWKit-handover-27 <dispatch SHA>`.
   - Symlink `./venv` into it, and add `venv` to `.git/worktrees/SecondaryGWKit-handover-27/info/exclude`, creating
     its `info/` directory if it is missing.
3. **Take the eight roots' counts yourself**, at the dispatch SHA, in the worktree. `ComputeTargets` takes about 30
   minutes: run it in the background, its output in a file.
4. **Touch a marker** in your scratch directory, for the scope checks.

## 2. Dispatch Part A

- **Dispatch one fresh-context Opus subagent.** Give it the prompt, the dispatch SHA, the worktree's path and this
  note's §0.
- **Tell it the order:**
  1. the Gate;
  2. §0.1's readings confirmed;
  3. Q1, Q4, Q5 and Q6 by reading;
  4. Q2 and Q3 in code, Ray-free;
  5. Q7 and the options;
  6. the record, then stop.
- **Tell it that Part A recommends no option.** It sets them out, with what each changes.
- **Tell it that it commits nothing.** The commits are yours.
- **Relay every question it asks to the user word for word.** Do not answer for the user, and do not argue for a side.

## 3. Review Part A: six checks

1. **Scope.** `git status --short` in the worktree lists only `docs/handover/g-policy/`, the log and the board.
   `git diff <dispatch SHA>` touches no `.py` file outside `docs/handover/g-policy/scripts/`. `find -newer <marker>`
   across the main checkout and `var/` shows nothing else written.
2. **§0.1's readings.** Each is confirmed or corrected with its lines. Spot-check three yourself at the dispatch SHA,
   items 2, 5 and 6 among them.
3. **Q2, re-run by you.** In a fresh process, build two of the fixtures' `GkSource` objects and compare
   `_classify_crossover`'s `crossover_z` with the script's policy-free rule, by `==`. Use a few lines of your own,
   not the record's comparison code.
4. **Q3.** Each of the five routes has a constructed `GkSource` that takes it, and a statement, with its reason,
   of whether the grid that ships can produce it.
5. **The options.** §2.3's three are set out, each with the files and tables it changes and whether a stored value
   can move. None is recommended.
6. **The record.** READING.md §1 answers Q1–Q7 directly. Every output under `out/` names the SHA-256 of the script
   that wrote it, and the copied scripts are byte-identical to the ones that ran.

If all six pass, **commit Part A** (the prompt's §2.4) by explicit path in the worktree, then fast-forward
`handover-remedial` to it, as prompt 23's note did. If `handover-remedial` has moved meanwhile (25 or 26 landed),
merge instead, resolving the board and the index by reading both sides. Report the commit.

## 4. The stop: the user's choice

Put the options to the user in plain text, not as button choices: the three options as READING.md §4 sets them
out, with Q2's and Q3's answers beside them. Also put any question the reading raised: whether to keep `Levin_z`
under (ii), where B3's refusal sits under (i). Quote the user's answer to the subagent word for word. **Part B does
not start without it.**

## 5. Continue the subagent for Part B

- **Continue the same subagent**, so it keeps Part A's context. Give it the user's words, quoted.
- **Tell it that `crossover_z` is pinned first**: a test on Q2's fixtures, written before any production change,
  passing at the dispatch SHA and again at the end.
- **Tell it to write `state/predictions.md` (§3.4) before any production change**: whether a pair is needed, and
  if so the predictions.
- **Relay every question word for word.** Likely ones:
  - a test whose subject Part B deletes;
  - a reader that must change because a table goes;
  - the fixture store's identity tests, which need two distinct policies under (i) and none under (ii);
  - whether a refusal sits in the Ray task or in `main.py`.

## 6. Review Part B: eight checks

1. **Scope.** The diff is the user's choice and nothing more. Under (i): the policy classes, `GkSourcePolicyData`,
   `main.py`'s policy stage, the fixtures, the tests. Under (ii) and (iii): also the factories, `config/`, the
   readers and `QuadSourceIntegral`'s reading of $G$. `git diff <dispatch SHA> -- Collocation/ AdaptiveLevin/
   ComputeTargets/exact_phase.py ComputeTargets/TkSourceFunctions.py ComputeTargets/handover.py` is empty.
2. **C2.** `grep -rn 'maximize-numeric\|maximize_numeric\|minimize-WKB'` over the code, `config/`, `StoreFixtures/`
   and the tests finds nothing. It may still appear in `docs/` and `prompts/` records.
3. **`crossover_z` did not move.** Run the pinning test yourself at the final tree. Then, in a fresh process at the
   dispatch SHA (a detached review worktree, removed afterwards), compute `crossover_z` for the same fixtures and
   compare with the final tree's, by `==`.
4. **The contract.** Each route of Q3 is refused where the cause is known, with a message that names the policy
   (if one remains), $(k, z_{\rm response})$ and the reason. Each test's mutation is recorded with its failure.
   Re-run two of the mutations yourself.
5. **Under (i), the dump** at `main.py`'s `validate_GkSourcePolicy_work` is gated on `--dump-incomplete`.
6. **The suites.** Re-run the eight roots yourself. No count falls except by the tests the log names as deleted
   with their subjects. The rise equals the tests added. `black --check` is clean on every changed `.py` file.
7. **§3.4's decision.** `state/predictions.md` predates every production change (its mtime against the first
   changed file's). If it says no pair is needed, check its justification against the diff yourself: no function
   that computes or stores a value changed, beyond refusals on routes Q3 found unreachable.
8. **The bookkeeping.** The log classifies every deviation and quotes the user's choice. The board moves the three
   issues to §4. `[03-the-g-crossover-…]` and `[03-gksource-wkb-holes-…]` stay open, with a dated note if their
   names changed. `docs/OPEN_ISSUES.md` matches the board by counting, with its count and date corrected.

If all eight pass, commit Part B by explicit path in the worktree and bring it onto `handover-remedial` the same
way (§3). Report the commit.

## 7. If a pair is needed

- **Do not launch from this session without the user's window.** Put the cost to the user first: the LambdaCDM
  pair is prompt 24's L-b and L-a scope, minutes each. A QCD pair is about sixteen hours for the after-build alone,
  as prompt 24's Q-b was, and is launched only if the predictions say why it is needed and the user agrees.
- Push Part B's commit on the user's word, then dispatch the pair on the Mac Studio as prompt 24's Part B was
  dispatched: [`prompt-24.md`](prompt-24.md) §2. The rehearsal lock, `set-pid` at each launch, a registered and
  detached build, **one** check, and end the turn until it ends.
- The comparison is checked against `state/predictions.md`. A value outside the predictions is a stop, reported to
  the user. It is not explained away.
- The pair's records go into a third commit, with the board's note on the certificate.

## 8. When it is done

- Remove the worktree with `git worktree remove`, and delete its branch once its commits are on
  `handover-remedial`, on the user's word.
- Report: the commits, the user's choice, the suite counts before and after, whether a pair ran and what it showed,
  and anything opened in §3.

## 9. Part B as re-scoped (2026-12-18)

The user chose route (b): C2 in Part B; B3, the classifier's tests and the dump go to prompt 30 with the layer's
removal, after 29. The prompt's §8 holds the user's words and Part B's scope. Prompt 25 landed before the re-scope,
so the merge point in `ComputeTargets/tests/test_quadsource_integral.py` is gone, and Part B does not touch that
module.

### 9.1 Before dispatch

- **The dispatch SHA for Part B** is the re-scope commit. Bring the worktree to it.
- **Re-take the eight roots' counts in the worktree at that SHA**, `ComputeTargets` in the background with its output
  in a file. The Part A baselines (at `e59d650ef`) predate prompt 25's tests.
- Touch a new scratch marker.

### 9.2 Dispatch

- **Continue Part A's subagent.** Give it the prompt's §8, the user's words as §8.1 quotes them, the dispatch SHA and
  the new baselines.
- **The order:**
  1. `state/predictions.md` (no pair, with its reason);
  2. the `crossover_z` pinning test, seen to pass at the dispatch SHA;
  3. the production change;
  4. the C2 tests, each mutated once;
  5. the eight roots;
  6. the log and the board and index edits of §8.5;
  7. stop.
- **It commits nothing.** Relay every question word for word.

### 9.3 Review Part B: seven checks

1. **Scope.** `git diff <dispatch SHA> --stat` touches only:
   - `MetadataConcepts/GkSourcePolicy.py`, `MetadataConcepts/QuadSourcePolicy.py`;
   - `ComputeTargets/GkSourcePolicyData.py`, and within it only `_classify_crossover`'s non-`maximize-WKB`
     branches;
   - `ObjectFactories/GkSourcePolicy.py` and, if §8.2 item 5 applies, `ObjectFactories/QuadSourcePolicy.py`;
   - `StoreFixtures/real_store_fixtures.py`;
   - tests;
   - the log, the board, `docs/OPEN_ISSUES.md` and `var/`.

   `git diff <dispatch SHA> -- main.py config/ extract_*.py tools/ ComputeTargets/QuadSourceIntegral.py
   ComputeTargets/GkSource.py ComputeTargets/tests/test_quadsource_integral.py` is empty. No factory's columns or
   keys change.
2. **C2.** The prompt's §8.4 item 6 grep finds nothing. Read the two constructors: one legal value, the same spelling,
   and a warning that interpolates the rejected value.
3. **`crossover_z` did not move.** Run the pinning test yourself at the final tree. Then, in a fresh process at the
   dispatch SHA (a detached review worktree, removed afterwards), compute `crossover_z` on the same objects and
   compare with the final tree's by `==`.
4. **The factory.** Re-run two of the log's mutations yourself, one of them the factory's, and see them fail.
5. **The suites.** Re-run the eight roots yourself against §9.1's baselines.
   - No count falls except by tests named as deleted with their subjects, and the rise equals the tests added.
   - Each pinned fixture value that moved is listed old and new.
   - `black --check` is clean on every changed `.py` file.
6. **No pair.** `state/predictions.md`'s mtime predates the first changed production file's. Check its reasoning
   against the diff: no function that computes or stores a production value changed.
7. **The bookkeeping.**
   - The log quotes §8.1 and classifies every deviation.
   - The two C2 issues are in §4.
   - `[03-gk-classification-…]` stays open, assigned to 30, with the notes §8.5 names.
   - The new issues are opened as §8.5 says.
   - `docs/OPEN_ISSUES.md` matches the board by counting, with its count and date corrected.

If all seven pass, commit Part B by explicit path in the worktree and bring it onto `handover-remedial` as §3 says.
Then §8.
