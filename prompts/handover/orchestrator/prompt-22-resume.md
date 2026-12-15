# Resuming prompt 22 — a handover from the first orchestrator session

**Written:** 2026-12-15, by the orchestrator session that set up and dispatched prompt 22, because that session's
account was about to run out of quota. **Read by:** the agent that picks the work up. Read this first, then the
prompt and its orchestrator note, which still govern everything this document does not change:

- the prompt: [`../22-the-transfer-function-on-the-exact-phase.md`](../22-the-transfer-function-on-the-exact-phase.md);
- the orchestrator note: [`prompt-22.md`](prompt-22.md) (set-up, dispatch, the nine-check review, the commit);
- `CLAUDE.md` at the repository root, which binds everything.

**In one paragraph.** Prompt 22 is about two-thirds done in its worktree, uncommitted. Every reading so far is inside
its bar except one: the Q5 control failed at $w = 1/5$ and $w = 1/9$. The subagent stopped, as the prompt requires.
The cause is the cubic-spline interpolation error of $d\ln M/dz$ in the consumer, not an $x^{-2}$ term. **The user
has decided** to resolve it by changing the consumer (option (b) below). The work left: make that change, re-run
what it touches, finish the parts not yet done, then the review and the commit.

---

## 1. Where everything is

| What | Where |
|---|---|
| Main checkout | `/Users/ds283/Documents/Code/SecondaryGWKit`, branch `handover-remedial`, clean at `261f53eb0` |
| **Dispatch SHA** | `261f53eb055f7de9eb634d23b166d534bc975eaf` ("Require prompt 22's re-match to read the phase exactly") |
| **The worktree** | `/Users/ds283/Documents/Code/SecondaryGWKit-handover-22`, branch `handover-22-t`, at the dispatch SHA, **all work uncommitted** |
| The worktree's venv | a symlink `venv` to the main checkout's venv, excluded in `.git/worktrees/SecondaryGWKit-handover-22/info/exclude` |
| Prompt 22's records so far | `docs/handover/t-exact-phase/` in the worktree (`state/rules.md`, `scripts/`, `out/`) |
| The first session's scratch files, copied to stay durable | `var/handover-22-scratch/` in the **main checkout** (gitignored); see §1.1 |
| **Do not touch** | `../SecondaryGWKit-handover-14` (prompt 14, paused at its Part A stop, uncommitted edits) |

Run Python in the worktree as `PYTHONPATH=. ./venv/bin/python …` from its root. The harness scripts under
`docs/handover/hybrid-breakpoints/scripts/` need the repository root on `PYTHONPATH`, so they must also be run from
the root.

### 1.1 What is in `var/handover-22-scratch/`

The originals were in the first session's scratchpad, which a reboot clears.
- `counts-before.txt`: the eight roots at the dispatch SHA (§2.1).
- `live-control.txt` and `shard-line.txt`: the Gate's live control (§2.1).
- `marker-22`: the scope marker, mtime preserved (2026-12-15 16:58:33). The copy and this document were written after
  it, by the orchestrator. `find -newer` in the review will show them; they are not the subagent's.
- `p22/`: the subagent's working files. **None of them are records.**
  - `q5/diag.py` and `q5/arith.py`: the diagnosis of the Q5 failure;
  - `ct/*.log`: per-module test runs, including `test_quadsource_integral.log` (§4.2);
  - `draft/`: drafts of the production code;
  - `tt/`: scratch checks of the stand-ins and the break-point-knot test;
  - `rules_sha.txt`, `q6_determinism.txt`, `spec7.json` and a few one-off helpers.

---

## 2. What is done

### 2.1 The orchestrator's set-up (note §1), all done

- **Discovery:** `runregistrykit list` showed nothing running or stale. It lists 131 runs: 129 finished and 2
  `unknown` entries from before the registry.
- **The worktree** was created at the dispatch SHA, with the venv symlinked and excluded. `git status --short` was
  empty.
- **The eight roots at the dispatch SHA,** in the worktree. All passed.

  | Root | Tests | Result |
  |---|---|---|
  | AdaptiveLevin | 171 | OK |
  | Collocation | 26 | OK |
  | ComputeTargets | 821 | OK (1395 s) |
  | CosmologyModels | 39 | OK |
  | LiouvilleGreen | 156 | OK (1 skipped) |
  | ObjectFactories | 285 | OK |
  | RunDrivers | 127 | OK (1 skipped) |
  | tools | 64 | OK |

- **The Gate's live control:** `p4_consumers.py --model QCD --k 2.1637e8 --sector T` printed a $T$ line identical to
  the shard's, in 16.7 s wall. A filtered run writes no files.
- **The scope marker** was touched (§1.1).

### 2.2 The subagent's work, as it reported it (not yet reviewed)

One fresh-context Opus subagent ran the prompt. It reports the following, and the records in the worktree's
`docs/handover/t-exact-phase/out/` bear the numbers out. **None of it has been through the nine-check review.**

- **`rules.md`:** written first. Its mtime is 2026-12-15T17:09:01 and its SHA-256 is
  `d187056e6aaa555314822332b24bbae9352d7b46b2e3aac71555c5c142997d2a`. It is unchanged since. The earliest output
  that reads prompt 19's numbers is `q4_end_samples_shard0of5.txt`, at 17:16:16.
- **Gate:** passes (`out/gate.txt`).
  - $z_{\rm init}$ lies inside the adapter's domain in 50 of 50 cells per model.
  - Part 4's nodes are the source grid's (checked on QCD index 47).
- **Q4:** the side samples are kept, and the piece table carries end samples (`out/q4_summary.txt`).
  - On LambdaCDM the two arrangements are identical.
  - On QCD the straddling pair leaves three points unrepresented in one cell (index 37), so it is infinitely worse
    there.
- **Q1 and Q2:** within the $10^{-9}$ bars on all 100 cells (`out/q123_summary.txt`).
  - Worst Q1: LambdaCDM $8.2\times10^{-14}$, QCD $7.7\times10^{-13}$.
  - Worst Q2: LambdaCDM $1.6\times10^{-13}$, QCD $9.1\times10^{-13}$.
  - Against the tight reference, production hands on LambdaCDM $1.169\times10^{-7}$ ($T$) and $6.018\times10^{-8}$
    ($dT/dz$); QCD $1.457\times10^{-4}$ and $2.403\times10^{-4}$. This equals `consumer_d`, and Part 4's own
    figures.
  - Part 4's control is reproduced bit for bit in every cell.
- **Q3:** QCD has 101 re-matches; LambdaCDM has none.
  - Continuity: $\lvert\Delta T\rvert/{\rm env} \le 3.7\times10^{-16}$ and
    $\lvert\Delta T'\rvert/({\rm env}\,\omega) \le 6.7\times10^{-14}$.
  - At K's points, $B_j/B_{\rm equiv} - 1 - \tfrac12\Delta H/H = -2.370\times10^{-9}$, equal to `Rep`'s.
  - At $u = 17.566$, on $K_c$, it ranges over $\pm9.8\times10^{-4}$, because $\alpha$ jumps there. `Rep`'s figure is
    the same.
  - Production minus `Rep` is at most $8.9\times10^{-16}$.
- **Q6:** 147,091 recorded $G$ values, 0 differ (`out/q6_g_before.*`, `out/q6_g_after.*`).
- **Q9:** the round trip gives 0 differing `float.hex` readings. A lookup at different adapter settings misses. The
  golden fingerprint test passes at format 7.
- **Q7:** the new test `TestTransferFunctionPointsAreEdges` passes. Its mutation has not yet been run.
- **Q10, "today" only** (`out/q10_cost_today.txt`), 11 cells per model, best of 3. Median total per object:
  - LambdaCDM 0.087 s (range 0.067–0.096 s);
  - QCD 0.965 s (range 0.586–1.059 s).

  The "new" and "sparse stop set" arms have not been run.
- **Production code changed:**
  - `TkWKBIntegration` (compute and store, on the exact phase, with the re-match);
  - `TkSourceFunctions`, with its module docstring rewritten;
  - `primitive_phase` (`SegmentedPrimitivePhase`);
  - `QuadSourceIntegral` ($T$'s declared points become partition edges);
  - the `ObjectFactories` piece table, through `register()` and `config/`;
  - `WKB_phase_function`, which now refuses the Tk sector;
  - `StoreFixtures`, `extract_TkWKB_data.py`, `tools/store_value_diff.py`, the `config/` files and
    `FINGERPRINT_FORMAT`.

  `git status --short` in the worktree lists 31 modified files and 3 untracked paths:
  `ComputeTargets/tests/tk_exact_phase_standin.py`, `ObjectFactories/tests/data/full_store_fingerprint_handover-22.json`
  and `docs/handover/t-exact-phase/`.
- **Tests rewritten and passing:**
  - `test_tk_wkb_phase` (27 tests, 4.5 s), `test_tk_source_functions` (22), `test_phase_groups` (17),
    `test_stored_phase_residual` (13), `test_gauss_order_key` (24), `test_t_phase_reanchor` (10),
    `test_quadsource_integral_parent_main` (30);
  - `test_residual_table_reuse` (9, down from 10);
  - `test_primitive_phase` (28), which holds the rewritten `TestBreakPointKnotsBuyWhatTheSamplesResolve` and a new
    `TestSegmentedPrimitivePhase`. On a smooth $\varphi$, one spline gives $1.98\times10^{-8}$, against
    $5.71\times10^{-8}$ per segment with end samples. With a $10^{-3}$ jump, one spline gives $6.59\times10^{-4}$,
    against $5.71\times10^{-8}$ per segment;
  - `test_quadsource_integral`: 41 tests, OK;
  - the ObjectFactories root: 286, OK.

---

## 3. The stop, and the user's decision

**The stop.** Q5's rule (`rules.md` §4) fits the relative error of the consumer's `omega` and `dlnM_dz` on prompt
21's `ConstWModel` with prompt 16's fit (powers 2, 4, 6), over $x = 15.85$–$1000$. The threshold is
$\lvert c_2\rvert \le 5\times10^{-6}$.

| $w$ | consumer `omega` $c_2$ | consumer `dlnM_dz` $c_2$ | stored $d\ln M/dz$ $c_2$ | consumer `dlnM_dz` max rel. error | LG closed form `dlnM_dz` $c_2$ (before) |
|---|---|---|---|---|---|
| 1/3 | $-8.9\times10^{-8}$ | $2.2\times10^{-10}$ | $2.5\times10^{-10}$ | $7.3\times10^{-13}$ | $2.4\times10^{-9}$ |
| 2/9 | $-6.8\times10^{-8}$ | $3.4\times10^{-9}$ | $7.7\times10^{-10}$ | $1.0\times10^{-12}$ | $-0.0250$ |
| 1/5 | $-6.4\times10^{-8}$ | **$-6.83\times10^{-5}$** | $-3.2\times10^{-10}$ | $7.3\times10^{-10}$ | $-0.0313$ |
| 1/9 | $-5.2\times10^{-8}$ | **$-6.53\times10^{-5}$** | $9.4\times10^{-11}$ | $7.3\times10^{-10}$ | $-0.0625$ |

(From the worktree's `out/q5_controls.txt`, written by `scripts/q5_controls.py`.)

**The cause** is arithmetic, not an $x^{-2}$ term.
- The consumer splines the stored $d\ln M/dz$ in $u = \log(1+z)$ with a cubic, as design §1.3 and the prompt's §2.4
  specify. $d\ln M/dz$ behaves like $e^{-u}$, so the spline's relative error is $h^4/384$. With the stand-in's
  $h = \ln10/100$, that is $7.32\times10^{-10}$ at mid-interval and zero at a node. The measured value is
  $-7.319\times10^{-10}$ at every midpoint.
- At $w = 1/3$ and $2/9$ every fit point lands on a stored node. At $1/5$ and $1/9$ half land at mid-interval or
  quarter points, and the fit, which cannot represent a sawtooth, turns it into $c_2 \approx -6\times10^{-5}$. The
  rms/scale of 0.16–0.21 shows the model does not describe the data.
- The predicted spline error alone fits to $c_2 = -5.9\times10^{-5}$ and $-5.6\times10^{-5}$.
- The stored values are clean, at $\lvert c_2\rvert \le 7.7\times10^{-10}$. The error is in the consumer only,
  never in `TkWKBIntegration`.
- `rules.md` §4's basis allowed for the spline error in $\omega$ (through $\varphi'$) but not for the spline of
  $d\ln M/dz$ itself.
- At the dispatch SHA, `dlnM_dz` was not splined: it was the Liouville–Green closed form, read from the background
  tables. That was exact to the tables, but physically wrong at order $x^{-2}$; that error is the issue Q5 closes.

**The user's decision, 2026-12-15**, choosing among the subagent's options (a) record it as an artefact, (b) change
the consumer, (c) re-specify the measurement. In the user's words: "(b) solves the problem and does not sound like a
major piece of work."

So: **change the consumer so that $d\ln M/dz$ carries no $h^4$ spline error of that size.** The subagent's concrete
suggestion, which is the obvious form: spline $(1+z)\,d\ln M/dz$ in $u$, per piece, from the stored samples and the
end samples. It is nearly constant. `dlnM_dz(z)` then returns the spline divided by $1+z$. Use $1+z$ computed from
$z$, or `exp(u)` where only $u$ is in hand; never recover $z$ from $\log(1+z)$ in a comparison (`CLAUDE.md`,
"Redshift arithmetic").

---

## 4. What is left

### 4.1 For the prompt agent (dispatch a fresh Opus subagent with this document, the prompt and the worktree)

1. **Option (b)** in `ComputeTargets/TkSourceFunctions.py`: the per-segment `dlnM_dz` spline, where the segment
   dictionaries are built, and the `dlnM_dz` accessors on the segmented and the single-segment paths.
   - It touches the module docstring's account of the consumer and §2.7's comment 2 at the segmented splines. Say
     there, briefly, why $(1+z)\,d\ln M/dz$ is splined, with the $h^4/384$ figure and its basis.
   - It is a deviation from design §1.3 and from `p4_consumers.consumer_d`, which splines $d\ln M/dz$ itself. Log it
     as `IMPLEMENTATION CHOICE`, made by the user on 2026-12-15 after the Q5 stop, with the numbers of §3 above.
2. **Re-run what (b) touches:**
   - **Q5** (`scripts/q5_controls.py`), which must now meet $\lvert c_2\rvert \le 5\times10^{-6}$ at all four $w$.
     **`rules.md` is not changed:** the rule and threshold stand. The fix is in the code, and nothing is loosened.
   - **Q1–Q3** (all 100 cells; Q1 and Q3 should not move, since (b) does not touch the producer), and **Q9**'s
     round trip.
   - **Q2** now compares a consumer that differs from `consumer_d` in $d\ln M/dz$ by up to about
     $7\times10^{-10}$ relative. That enters $dT/dz$ through $M\,d\ln M/dz\,\sin\Theta$, suppressed against
     ${\rm env}\,\omega$ by roughly $1/x$. It is expected to stay far inside the $10^{-9}$ bar, so report its size.
     **A reading over the bar is still a stop.**
   - **Overwrite** the failed Q5 output and the Q1–Q3 outputs with the re-runs. The code they measured is gone, so
     there is nothing to keep beside them (the user's rule: the additive rule does not keep measurements of deleted
     code). The log records the stop, its numbers, the diagnosis and the decision.
3. **Finish what was not done:**
   - Q10's "new" and "sparse stop set" arms, on the same cells as `out/q10_cost_today.txt`.
   - The mutations, each seen to fail its test in a scratch copy and recorded in the log. There are at least the five
     of the prompt's §2.9 (the re-match removed, a declared point dropped from the partition edges, the adapter's
     settings dropped from the key, $\varphi$ formed as a float difference, a failed solve's object stored), and one
     more now: (b) reverted, which the constant-$w$ test should catch at $w \ne 1/3$ if its fit points fall off the
     nodes. If it does not catch it, make it.
   - `test_gk_wkb_phase` was edited and has not been run since. **It is a $G$ test, and $G$ must not move.** Find out
     why it was edited, and run it.
   - All eight roots after the change, with every count change explained test by test. The new and rewritten tests
     must total under 90 s. `black --check` must be clean on every new and changed file.
   - Every test of the prompt's §0.1 item 4 needs one line in the log: kept, rewritten or removed, and why. That
     includes `wkb_reference`, which is not in the modified list: account for it.
   - The log (`prompts/handover/logs/22-the-transfer-function-on-the-exact-phase.md`), `issues.md`, and
     `docs/handover/T-ON-THE-EXACT-PHASE.md`, whose §1 answers Q1–Q10 directly.
4. **Record the deferred rehearsal pair** as `STRUCTURALLY REQUIRED` (design §4).

### 4.2 Two findings for `issues.md` and the record (not to be acted on without the user)

- **`test_quadsource_integral` slowed from 447 s to 1142 s** (×2.6). It passed: 41 tests, the dispatch count plus
  the new Q7 test. The log is `var/handover-22-scratch/p22/ct/test_quadsource_integral.log`. The cause is not
  established. One candidate is the cost of exact-phase $T$ objects; another is the extra Levin windows from the new
  partition edges at QCD's points (`[19-levins-work-…]`). Q10 should separate them. Record it in `issues.md` and in
  Q10's answer.
- **The amplitude $M$ is splined the same way.** The prompt's §2.4 asks for it, and `consumer_d` does the same. A
  cubic spline of $M \sim e^{pu}$ carries a relative error of order $h^4p^4/384$, the same class as the
  $d\ln M/dz$ error. That error enters $T$ directly, at about $10^{-9}$ of the envelope or below. Q5 does not
  measure $M$. Measure its size on the constant-$w$ stand-in (for example, spline $\ln M$ against $M$) and report it
  in the record and `issues.md`. **Do not change it without asking the user.** It is the same kind of thing as (b),
  but the user decided only (b).

### 4.3 For the orchestrator, after the prompt agent finishes

Everything in [`prompt-22.md`](prompt-22.md) §3–§5 applies unchanged.
- **The nine-check review.** In check 1 (scope), check that `tools/store_value_diff.py` and the ObjectFactories test
  edits belong to the prompt's §2.3 ("the factory, … the inventory … and their tests follow"). Anything else is out of
  scope.
- **The one commit on `handover-remedial`.** It holds the code, the tests, the records, the document, the log, the
  board's row and item for 22, design §6's issue moves, the **Narrowed** line on `[21-the-fixed-stop-set-…]`,
  `docs/OPEN_ISSUES.md` counted, and the orchestrator README's row for 22.
- **Then remove the worktree** once the commit is checked. Delete `var/handover-22-scratch/` too, after asking the
  user.
- **This document:** commit it with prompt 22's commit, as a record of the hand-over.

**Then put the result to the user**: Q1–Q10 in order, each with its number, and Q10's stop-set figures as a decision
for them. Prompt 23 is written only after the user has seen the result.

---

## 5. How the user works (from the first session, and the memory)

- **Ask questions in plain text in the reply.** Never use `wrap_up` reply buttons or choice cards: the user wants to
  write every prompt that is sent.
- **Relay a subagent's stop word for word, and do not adjudicate it.** When the user asks for context, give it
  plainly: which code, which stage (producer or consumer), and how big the error is against what it replaced.
- **Correctness is the only objective.** Nothing is argued from cost or urgency; schema and stored-value changes are
  free.
- **Small residue of the campaign's own work** found in review is fixed in follow-up commits, never by amending.
- **Never push** without the user's word.
