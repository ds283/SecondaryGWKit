# Orchestrator — prompt 08a, the depth cap's basis and what `total_converged` means

Read [`README.md`](README.md) in this directory first: it holds the rules that bind you.
**You do not write code**, and the deliberate breakage is the agent's, not yours.

**The prompt:** [`prompts/levin-phase-floor/08a-cap-basis-and-total-converged.md`](../08a-cap-basis-and-total-converged.md)
(`ba43c47f`) · **Board item:** 08a · **Opens and closes no issue** · **Model:** Opus.

Written 2026-12-09 at dispatch, on the user's word: *"Yes, write the orchestrator note and
dispatch 08a"*. One part, on the laptop: a fresh-context subagent in the main checkout, one commit,
reviewed here. No Ray, no store, no lock, no Mac Studio.

## A.0 Facts, checked by the orchestrator at the dispatch SHA

- **The code is 08's** (VKDH5, `51ed6f69`). Since then only records and prompts have landed:
  `d205fc7b`, `1d05f841`, `ba43c47f`, and this note's commit.
- **The constant** `DEFAULT_LEVIN_MAX_DEPTH = 20` is at `AdaptiveLevin/levin_quadrature.py:284`.
  Its comment is the one line `# default maximum bisection depth. 1/2^20 is roughly 1E-6`.
- **The property** `QuadSourceIntegral.total_converged` is at
  `ComputeTargets/QuadSourceIntegral.py:1987`, with a one-line docstring.
- **How the row's flag is formed** (`QuadSourceIntegral.py`):
  - `WKB_Levin_converged` is ANDed over the Levin sub-intervals (line 867);
  - `phase_group_Levin_integral` ANDs over its groups (line 1083), each call taking
    `atol_group = atol_sub / len(groups)` and the full `rtol`;
  - `atol_sub` is the log-width share (line 821);
  - value and abserr are scaled by `1 + z_response` after the calls;
  - `numeric_quad_integral` returns `simple_quadrature`'s dict, with no convergence flag in it.
- **The driver's `converged`** is `budget_met and num_untrusted == 0 and
  num_guard_at_depth_max_returned == 0` (`levin_quadrature.py` around line 6133). The loop stops on
  the budget only once every leaf is checked or floor-limited (around lines 5820–5860), so an
  unchecked leaf is returned only by a call that did not meet its budget.
- **The seven roots** at `ba43c47f` (the code is the same at the dispatch SHA) are in §A.1 step 3.
- **The known flake** is `test_tk_wkb_phase … test_wall_time_per_object`: re-run it alone; it is
  not a stop.

## A.1 Before you dispatch

1. `git status --short` is empty, apart from this note and its row; `runregistrykit list` shows
   nothing `running` or stale on the laptop (checked 2026-12-09).
2. Commit this note and its row in `README.md`. That is the dispatch SHA. **It is not pushed
   before dispatch without the user's word**: the agent runs on the laptop and needs no remote.
3. Take the seven roots' counts at `ba43c47f`, in the scratchpad, and `touch` a marker there.

## A.2 Dispatch

One fresh-context subagent, on **Opus**, in the main checkout. It is given the prompt, the dispatch
SHA, the baselines and §A.0's facts, and it does not read `orchestrator/`. It may write only:
- `AdaptiveLevin/levin_quadrature.py` and `ComputeTargets/QuadSourceIntegral.py`, in comments and
  docstrings only;
- `docs/levin-phase-floor/08a/`;
- `prompts/levin-phase-floor/logs/08a-cap-basis-and-total-converged.md` and the board's 08a row;
- `docs/OPEN_ISSUES.md` and the board's §3, only if it opens an issue.

Any other path is a stop. It uses no Ray and no store, writes nothing under `var/`, never runs
`git stash`, and makes one commit, not pushed. It must not assume `HEAD` is its own (README rule 7).

## A.3 The review — on the laptop

1. **Scope:**
   - `git show --stat` lists only §A.2's paths;
   - the checkout is clean;
   - nothing under `var/` is newer than the marker.
2. **Nothing but text moved.** Run the agent's `ast_check.py` myself against the dispatch SHA, and
   confirm it equal on both files. Then run my own comparison, in the scratchpad: `ast.dump` with
   every docstring removed, on both files, at the dispatch SHA and at the commit.
3. **The breakage:** re-apply `DEFAULT_LEVIN_MAX_DEPTH = 21` myself in the working tree, and run the
   agent's script; it must report the file unequal. Then `git checkout --` the file.
4. **The text, read** against prompt §1.1 points 1–5 and §1.2 points 1–7, statement by statement,
   each against the code at the lines §A.0 names, and with prompt §6 points 6–7 read in.
   **Every number** is traced to
   `docs/levin-phase-floor/08/factfinding/out/tables/D-cap.md`, `D-conv.md` or the board's §2.4:
   - 144,741 calls in 9,280 rows at each rtol, 289,482 over both (prompt §6 point 2);
   - 14 leaves at depth 20;
   - 2.5723 of the request;
   - depth 22 from cap 24;
   - $1.7\times10^{-7}$;
   - 6,183 and 7,704.

   The three issue IDs must be spelled as on the board. No docstring may say the code sets
   $a_0 = 1$.
5. **The roots, re-run here:** all seven counts equal the baselines.
6. **The records:**
   - the log has README §5.1's headings, and every deviation is classified;
   - **every `IMPLEMENTATION CHOICE` deviation taken under prompt §6 point 7** is checked at
     the code lines it cites: the correction must be what the code does, and must not change
     what the statement concludes. One that does is a failed check (§5);
   - `black --check` passes on the changed files and on `ast_check.py`;
   - the commit message is in `CLAUDE.md`'s form;
   - the board's 08a row is filled in, and no §3 or §4 entry moved unless an issue was opened (with
     `docs/OPEN_ISSUES.md` in the same commit).
7. **Nothing else landed unaccounted:** `git log --oneline <dispatch SHA>..HEAD`.

## A.4 Landing

If the review passes, report it to the user. On their word, push the code commit, then one residue
commit: its hash on the board's 08a row and in the log, plus this note's §A.5 recording the review.

## 5. Stop and ask the user

- the agent stops under prompt §4, or asks a question (relayed verbatim);
- any check of §A.3 fails: report it, and do not repair it;
- the agent's diff reaches outside §A.2's paths.

## A.5 The first dispatch's stop, and the amendment (2026-12-09)

The first agent, at `b3bccc9f`, passed the Gate. It then stopped under prompt §4 with nothing
written, on three statements the code or the records contradict:
- §1.1 point 3: an untrusted leaf at the cap does not hold the budget stop open;
- §1.1 point 4: 289,482 is the census's total over both rtols, not the count at each;
- §1.2 point 1: the row's analytic calls do not enter `total_converged`.

The orchestrator confirmed each one at the lines the agent cited:
- `_refinable` at `levin_quadrature.py:5271`;
- `out/cmd/02_index.out`, which reads "units 18560; calls 289482";
- `metadata["analytic"]["converged"]` at `QuadSourceIntegral.py:948`.

All three are errors in the prompt, and the second is also in the board's §2.4. The user agreed
to the amendment (prompt §6) and to the re-dispatch. The board's §2.4 is corrected with a dated
note, and §A.3 check 4 now reads its numbers against prompt §6. The re-dispatch uses a fresh agent
at the amendment's commit. The baselines of §A.1 still apply, because no code has changed since
`ba43c47f`.

## A.6 The second dispatch's stop, and the second amendment (2026-12-09)

The second agent, at `7673a3d8`, passed the Gate and stopped under prompt §4 with nothing written,
on prompt §6 point 3's "eight per row". The analytic calls number 0, 8 or 16 per row: eight for
each Bessel order whose Levin range is non-empty (`QuadSourceIntegral.py:1144`, `:1598`, `:1610`),
and 107,416 = 8 × 13,427. It also raised three wording points: a leaf spans *at most* $2^{-d}$ of a
windowed call's span (`levin_quadrature.py:5736–5771`); the re-sum rejection path also returns
unchecked leaves (`:5839–5868`); and raising the cap changes the capped call's D-conv class, not
its convergence. The orchestrator confirmed all four at those lines. All four are errors in the
prompt; the board carries none of them.

The user agreed to the second amendment, *"with the relaxed rule"*: prompt §6 point 6 corrects
the four, and §6 point 7 narrows §4's second bullet. A detail whose correction does not change a
statement's conclusion is now written as the code has it and logged as `IMPLEMENTATION CHOICE`;
the substantive contradictions §6 point 7 lists remain stops. §A.3 check 6 now checks each such
deviation. The re-dispatch uses a fresh agent at this amendment's commit; §A.1's baselines still
apply.

## A.7 The third dispatch, and the review (2026-12-09)

The third agent, at `c1e45039`, passed the Gate and did not stop. Its commit is `6cd4257f`, with
five deviations: one `STRUCTURALLY REQUIRED` (the persisted-columns comment's one line for three
columns was split, so that only `total_converged`'s entry changed) and four `IMPLEMENTATION CHOICE`.
The review of §A.3, on the laptop:
1. **Scope:** `git show --stat` lists only §A.2's paths; the checkout was clean; nothing under
   `var/` is newer than the marker; `git log c1e45039..HEAD` holds only `6cd4257f`.
2. **Nothing but text moved:** the agent's `ast_check.py` (SHA-256 `db20ca14…`), run here against
   `c1e45039`, reports both files EQUAL; so does the orchestrator's own comparison, run on the two
   commits' blobs, with docstrings removed.
3. **The breakage:** `DEFAULT_LEVIN_MAX_DEPTH = 21`, re-applied here, is reported UNEQUAL (exit 1);
   the file was then restored with `git checkout --`.
4. **The text** was read against prompt §1, §6 and §6a, statement by statement, at the code:
   - the step-1 stop (`levin_quadrature.py` 5840–5878): when the $e'$ budget passes on both the
     running and the re-summed sums, every unchecked leaf that is not floor-limited is checked
     before the loop can stop, so an unchecked leaf is returned only after the step-3 break;
   - an untrusted leaf can be returned only at `depth_max`: `_exempt_floor_limited` and the
     stopped-window path reset a floor-limited leaf's trust to `None` (5612–5625, 5674–5684), and
     `num_untrusted` counts `trusted is False` (6126);
   - the `atol` share's `total_log_width` sums every sub-interval, `numeric_quad`'s included
     (`QuadSourceIntegral.py` 795, 821); `phase_group_Levin_integral` scales value and `abserr` by
     `1 + z_response` after the calls (1078–1081); so the row bound
     $\sum_i \max((1+z)\,\mathrm{atol}_i, \mathrm{rtol}\,|V_i|)$ holds as written;
   - every number traces: 289,482 calls (`out/cmd/02_index.out`); 14 leaves at depth 20, 2.5723,
     depth 22 from cap 24 and $1.662\times10^{-7}$, given as $1.7\times10^{-7}$ (`D-cap.md`);
     6,183 and 7,704 rows, with 1 and 17 `total_converged` False (`D-conv.md`);
   - the four issue IDs are spelled as on the board; no text says the code sets $a_0 = 1$;
   - each `IMPLEMENTATION CHOICE` was checked at the lines it cites. The chase stop's leaves are
     returned floor-limited, so §1.2 point 5's "stopped-leaf" class is no class of its own. None
     of the four changes what a statement concludes.
5. **The roots, re-run here at `6cd4257f`:** AdaptiveLevin 163, ComputeTargets 784, CosmologyModels
   39, LiouvilleGreen 156 (skipped=1), ObjectFactories 280, RunDrivers 127, tools 64: all OK, all
   equal to the baselines.
6. **The records:** the log has README §5.1's headings, and every deviation is classified;
   `black --check` passes on all three `.py` files; the commit message is in `CLAUDE.md`'s form; the
   board's 08a row is filled in; no §3 or §4 entry moved.

**Landing.** On the user's word the commits were pushed. The push met `48b93a2c`, the retirement of
A3 v2's scratch copy, pushed from the Mac Studio meanwhile. It was merged, not rebased, because the
08a commits' hashes are cited in the prompt, this note and the board (`f915e65c`). Its one conflict
was the board's neighbouring 08 and 08a rows, and each side's own row was kept. This residue commit
puts `6cd4257f` on the board's row and in the log.

**A correction to §A.0.** Its last point on the driver ("an unchecked leaf is returned only by a
call that did not meet its budget") is loose in the way prompt §6 point 1 and §6a point 6 (c)
record: the rounding edge, and the re-sum rejection path. It is left as written, and corrected here.

**The agent's observations not acted on** (log items 1–3 and 5–7) are stale comment and docstring
text in the two modules and in one test. On the user's word they go to prompt 08b. Item 4, the
rounding edge, stays an observation.
