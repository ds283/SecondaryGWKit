# Orchestrator — prompt 08b, stale text about convergence and `atol`, left by 08a

Read [`README.md`](README.md) in this directory first: it holds the rules that bind you.
**You do not write code**, and the deliberate breakages are the agent's, not yours.

**The prompt:** [`prompts/levin-phase-floor/08b-stale-convergence-text.md`](../08b-stale-convergence-text.md)
(`5560797c`, with the depth-cap warning added before dispatch in this note's commit) · **Board
item:** 08b · **Opens and closes no issue** · **Model:** Opus.

Written 2026-12-09 at dispatch, on the user's word: *"Yes, push it, write the orchestrator note and
dispatch 08b"*. One part, on the laptop: a fresh-context subagent in the main checkout, one commit,
reviewed here. No Ray, no store, no lock, no Mac Studio. The lesson of 08a's two stops is applied
from the start: the prompt states what each text must conclude, not the mechanism, and its §4
carries 08a's narrowed stop rule (08a's prompt §6a point 7).

## A.0 Facts, checked by the orchestrator at the dispatch SHA

The line numbers are approximate; the agent checks each at `HEAD`.
- **The code is 08a's** (`6cd4257f`). Since then only records, prompts and the merge `f915e65c` have
  landed, and `git diff --stat 6cd4257f HEAD -- '*.py'` is empty.
- **`AdaptiveLevin/levin_quadrature.py`:**
  - `_adaptive_levin` begins at 4519, and `_refinable` is at 5291;
  - `budget_met` is at 6152 and `converged` at 6153, with three terms: `budget_met`,
    `num_untrusted == 0` and `num_guard_at_depth_max_returned == 0`;
  - the not-converged block starts at 6182. The first warning (6183–6191) says "the aggregate error
    estimate exceeds what was requested". The node-limited branch (6193) is correct and stays. The
    other branch (6202–6211) says "no leaf of the partition could be refined further" and advises
    "a larger depth_max". The guard warning (6213) is correct and stays;
  - the health-check comment and the depth-cap warning (6220–6245) fire on
    `max_depth >= depth_max` and say "while the call's error budget was unmet";
  - the comment on the returned `"converged"` key (6305–6308) omits the node-limited stop and the
    guard term;
  - `adaptive_levin_sincos` begins at 6706. Its `"converged"` entry (6890–6894) says "False means no
    subinterval could be refined further";
  - there are 21 `_logger.warning` calls in the file; §3's check masks all of them but admits a
    changed string only inside `_adaptive_levin`.
- **`ComputeTargets/QuadSourceIntegral.py`:**
  - the `atol_sub` comment (814–820) opens "the caller's atol bounds the whole integral", and
    `atol_sub` is at 821;
  - `phase_group_Levin_integral` begins at 1014; its `atol` paragraph (1036–1038) says "so that the
    linear sum of the groups' error bounds is bounded by atol"; `atol_group` is at 1061 and
    `scale = 1.0 + z_resp` at 1079;
  - `total_converged`'s docstring (08a's) begins at 1992.
- **`ComputeTargets/tests/test_phase_groups.py`:** the docstring of
  `test_G_only_regime_is_the_current_Levin_integrand` (807) cites `WKB_Levin_integral` and
  `QuadSourceIntegral.py:1099-1105` (810).
- **No test matches the messages:** no live module but `levin_quadrature.py` holds their text. The
  copies under `docs/` are records, and are not touched.
- **The seven roots**, run here at `6cd4257f` during 08a's review (the code is the same at the
  dispatch SHA): AdaptiveLevin 163, ComputeTargets 784, CosmologyModels 39, LiouvilleGreen 156
  (skipped=1), ObjectFactories 280, RunDrivers 127, tools 64, all OK.
- **The known flake** is `test_tk_wkb_phase … test_wall_time_per_object`: it is re-run alone, and it
  is not a stop.

## A.1 Before you dispatch

1. `git status --short` is empty apart from this note, its row, and the prompt's pre-dispatch
   addition; `runregistrykit list` shows nothing `running` or stale on the laptop.
2. Commit these. That commit is the dispatch SHA. It is pushed only on the user's word.
3. The baselines are §A.0's seven roots, copied to the scratchpad from 08a's review. `touch` a
   marker there.

## A.2 Dispatch

One fresh-context subagent, on **Opus**, in the main checkout. It is given the prompt, the dispatch
SHA, the baselines and §A.0's facts, and it does not read `orchestrator/`. It may write only:
- `AdaptiveLevin/levin_quadrature.py` and `ComputeTargets/QuadSourceIntegral.py`, in comments,
  docstrings and §1.3's log strings only;
- `ComputeTargets/tests/test_phase_groups.py`, in that one docstring only;
- `docs/levin-phase-floor/08b/`;
- `prompts/levin-phase-floor/logs/08b-stale-convergence-text.md` and the board's 08b row;
- `docs/OPEN_ISSUES.md` and the board's §3, only if it opens an issue.

Any other path is a stop. It uses no Ray and no store, writes nothing under `var/`, never runs
`git stash`, and makes one commit, not pushed. It must not assume `HEAD` is its own (README rule 7).

## A.3 The review — on the laptop

1. **Scope:**
   - `git show --stat` lists only §A.2's paths;
   - the checkout is clean;
   - nothing under `var/` is newer than the marker;
   - `git log <dispatch SHA>..HEAD` holds only the agent's commit.
2. **Nothing but text moved.** Run the agent's `ast_check.py` myself against the dispatch SHA. Then
   run my own comparison in the scratchpad, on all three files:
   - remove docstrings, mask the `_logger.warning` strings, and compare `ast.dump`;
   - list every string constant that differs, and confirm that each lies in one of §1.3's three
     warnings. The node-limited and guard warnings must be unchanged.
3. **The breakages:** re-apply both myself, `DEFAULT_LEVIN_MAX_DEPTH = 21` and the returned key
   `"converged_"`, run the agent's script on each, and confirm that each is reported unequal. Then
   `git checkout --` the file.
4. **The text, read** against prompt §1.1–§1.6, at the code:
   - §1.1 and §1.2 list all three terms of `converged`, and keep the budget misses apart from the
     two terms of their own;
   - each changed message is true of every call that can log it: a call unconverged only by the
     untrusted or guard term; a call that stopped on its budget; and a converged call at
     `depth_max`;
   - no text claims that a larger `depth_max` helps;
   - the `atol` texts say what the shares sum to, in unscaled units, and do not contradict
     `total_converged`'s docstring;
   - the test docstring names a function that exists, and gives no line numbers;
   - no text says the code sets $a_0 = 1$.
5. **The roots, re-run here:** all seven counts equal the baselines.
6. **The records:**
   - the log has README §5.1's headings, every deviation is classified, and each text is quoted
     before and after;
   - every `IMPLEMENTATION CHOICE` is checked at the lines it cites;
   - `black --check` passes on the changed files and on `ast_check.py`;
   - the commit message is in `CLAUDE.md`'s form;
   - the board's 08b row is filled in.

## A.4 Landing

If the review passes, report it to the user. On their word, push the code commit, then one residue
commit: its hash on the board's 08b row and in the log, plus this note's §A.5 recording the review.

## 5. Stop and ask the user

- the agent stops under prompt §4, or asks a question (relayed verbatim);
- any check of §A.3 fails: report it, and do not repair it;
- the agent's diff reaches outside §A.2's paths.
