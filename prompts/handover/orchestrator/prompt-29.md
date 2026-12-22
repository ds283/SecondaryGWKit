# Orchestrator — prompt 29, where the $G$ hand-over belongs

Read [`README.md`](README.md) in this directory first. The arrangement is
[`prompt-28a.md`](prompt-28a.md)'s: a **laptop session** that starts the work, puts the decisions to the user and
commits, and a **Mac Studio session** that dispatches one agent, waits on its runs and reviews. Neither writes code.

**The prompt:** [`prompts/handover/29-where-the-g-hand-over-belongs.md`](../29-where-the-g-hand-over-belongs.md)
**Board item:** 29 (D1, B4's measurement, D9 for $G$, D7)
**Model:** Opus.

## 0. What to know first

- **The sequence is the user's** (README §7 D9): $T$'s measurement (28a, done), $G$'s (this), then one remedy for both
  (30). On 2026-12-22 the user confirmed that 29 comes before any change to $T$'s production hand-over.
- **D10 holds $T$ at $N = 1.5$**, and no single criterion decides: the place is the best compromise among all of them.
  $G$'s place is open, and nobody has pre-judged it.
- **How the user likes to be asked:** plain text, no buttons or choice cards, and in plain language. Two questions
  in 28a had to be asked again because they were written in the harness's jargon. Say what would change in a recorded number or in what it means; if
  nothing would, settle it yourself and log it.
- **Say what a decision covers.** In 28a the user expected $G$ in the measurement and had to ask. When 29's choices go to
  the user, say first that they are $G$'s, with $T$ provisionally at 1.5, and that 30 fixes both.
- A setting nobody argued for, like `TOP_EFOLDS = 2`, is not a principle. Say where a limit comes from.

## 1. The laptop session, before dispatch

1. **The dispatch SHA** is `handover-remedial`'s `HEAD` once this note is committed. If anything has landed since, re-check §1.A.
2. **Push, on the user's word.** The commit that wrote this prompt is markdown only.
3. Ask the user to confirm that automatic macOS update installs are off on the Mac Studio.
4. Over `ssh macstudio-tunnel`: `git status --short` is empty; `git fetch`; `git merge --ff-only` to the dispatch SHA. **Only
   this session writes git there.** `runregistrykit list` shows nothing `running` or stale.
   `var/handover-28a/` and 28a's run directories stay: 29 may read them.
5. Start the Mac Studio session: `list_start_targets` for the saved connection (`Mac Studio`, with a space, on 2026-12-20), then
   `start_session` with target `ssh`, that host, and `/Users/ds283/Documents/Code/SecondaryGWKit`. Give it this note's path and the dispatch SHA.
   End your turn.

### 1.A Facts to re-check at the dispatch SHA

Checked at `56751b53f` on 2026-12-22:
- `main.py:466`, the switch, $\sqrt{z_{e3}z_{e4}}$; `:2058`, the cut at $z_{e4}$; `:2072`, the $0.85\,z_{e6}$ limit; `:2344`, the sample
  limit; `:3296–3304`, the consumed responses.
- `GkNumericIntegration.py:138–139`, the search window; `:330`, the refusal of a source deeper than $z_{e4}$.
- `GkWKBIntegration.py:435`, the refusal of a sample above $z_{e3}$; its `compute()` refuses $\omega_{\rm eff}^2 < 0$ at the anchor.
- `exact_phase.py:85`, `:125`, `:562`: one `TOP_EFOLDS` for both sectors, whole numbers only.
- `realistic_producers.py:68`, `G_SEED_EFOLDS_SUBH = 3.5`; the fixture's numerical $G$ is `compute_analytic_G`.
- $G$'s $\omega_{\rm eff}^2$ near the horizon (prompt §0.2), computed at the 50 $k$ from `Gk_omegaEff_sq` on `wkb_reference.LambdaCDMModel`
  and prompt 17's QCD background.

## 2. Dispatch — the Mac Studio session

1. Re-read the prompt's Gate yourself. No suite baselines: nothing tracked changes there.
2. `touch` a marker in your scratchpad.
3. One fresh-context agent on Opus, given the prompt's path, the dispatch SHA and §0, §1 and §1.A here. It does not read
   `orchestrator/`. Tell it: commit nothing and run no git command that writes; write only under `var/handover-29/` and its runs'
   directories; no production file or test module changes; `state/terms.md` before Part B or C runs anything on the lists; every run
   registered and detached, one check, then end the turn; recommend nothing; stop and ask at the prompt's §7.
4. **The order:** Part A, then Q3's solves, then `terms.md`, then Part B, then Part C, then the references, then the record. Part C may
   be launched beside Part B only if `uptime` shows room; the Mac Studio also serves a website, so keep to six processes in all.
5. **After Part A, report to the user through the laptop session** before Part B launches: whether `joined` has any `mixed` row. If it has,
   §0.2's argument is wrong somewhere, and what Part B should measure may change.
6. After each launch, check once from the registry that the run is alive and that `terms.md` is older than its manifest. End your turn.

## 3. The review — the Mac Studio session

1. **Scope:** clean, at the dispatch SHA; nothing newer than the marker under `var/` outside the allowed directories.
2. **Stand-ins:** grep the scripts for `mock.patch`, `setattr` and assignments to production names; each is one of the prompt's §0.4.
   $G$'s top is set around $G$'s solve only. No break redshift is written as a literal.
3. **Provenance:** script hashes against checkpoints; SHA and clean tree on every record; `terms.md` first.
4. **The geometry, with your own reader:** the row counts of `joined` at two depths per model, from the coverage alone.
5. **The controls:** three of prompt 23's seeded anchors per model; Part C's $(1.5, 3.5)$ cells against 28a's checkpoint, as `float.hex`.
6. **Cells re-run,** bit-identical apart from timings: one $k$ per model of Part B, and one Part C cell at a shallow $N_G$.
7. **One error by hand:** at one $k$ and one row on each side, build the reference at one midpoint yourself and difference it.
8. **The arithmetic:** $A_G$ and $D - \sum A_i$ at two cells of the independence grid; each criterion's pick from the tables.
9. **Each answer** Q1–Q10 traced to an output, in plain language, with no recommendation. The fixture's picks say that they see the
   represented side only.
10. **One reference** re-scored from its readings.

Write `var/handover-29/review.md`, with commands and output, and `var/handover-29/MANIFEST.sha256` over every file to copy back.
End with pass or stop, and one line per question.

## 4. After the review — the laptop session

1. `rsync -a` the directory back, check it against the manifest, and re-check one cell of review item 6 over ssh.
2. **Put the decisions of the prompt's §4.3 to the user**, explained in a few plain paragraphs before any table: what $G$'s hand-over is today, what
   was found, and what each option gives. Recommend nothing unless asked.
3. **One records commit**, by explicit path, after their answer, holding what the prompt's §7 lists, with README §7 **D11** in the
   user's words. Also narrow `[28a-g-seed-comment-…]`, or leave it to 30, and mark 29 done in this directory's README.
4. No push without the user's word. Then 30 can be written, with both places known.

## 5. Stops

The prompt's §7, and: the checkout is not clean or not at the dispatch SHA; the user declines the push; a copied file's hash differs. Never
`ray stop`; a Ray process under `/tmp/ray-sgk` appearing while this runs is a stop.
