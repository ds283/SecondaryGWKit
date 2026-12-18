# Handover prompt 26 — review (orchestrator note §3), on the Mac Studio, 2026-12-18

**This is a self-review.** The same session executed the prompt and ran these checks (log deviation 1). To give
them what independence it could, checks 3, 5 and 7 use a reader of their own (`review/rv.py`). It imports nothing from
`scripts/`, and its loader follows prompt 24's `qsi_flips.py`. Check 4's rows were drawn by a seed written down first
(`review/seed.txt`, 09:52:55Z). The laptop orchestrator's records commit is the first independent reading. Its §4
re-checks check 4's rows over ssh.

| # | Check | Verdict |
|---|---|---|
| 1 | Scope | **pass** |
| 2 | Inputs unchanged | **pass** |
| 3 | `rules.md` first; the sample is the rule's | **pass** |
| 4 | The replay, three rows by seed | **pass** |
| 5 | Q1's location, recounted | **pass** |
| 6 | The references, two calls | **pass** |
| 7 | Q7, one point and one $k$ | **pass** |
| 8 | The records | **pass** |

1. **Scope.** `review/final_checks.out`, 10:00:07Z:
   - `HEAD` is `fa91dc6a829be502b1676b916184cd8d75112450`, and `git status --short` is empty.
   - `find var -newer var/handover-26/.marker`, excluding `var/handover-26/*` and `var/runs/handover-26-*`, prints
     only the directories `var/handover-26` and `var/runs` themselves.
   - No `__pycache__` is newer than the marker.
   - The registry has both runs `done`, and nothing `running` or stale. The lock is free, and there are no Ray
     processes.
   - **Note:** the review's three re-replays wrote to `out/replay/review*` by the script's fixed path, and were moved
     to `review/` at once. `out/replay/` holds only the prompt's own records.
2. **Inputs unchanged.** `review/final_checks.out`, "inputs equal before". The 13 files were hashed again and `cmp`'d
   with `gate/inputs_sha256_before.txt`, which the Gate checked against `KEPT_ON_MAC_STUDIO.txt` (`gate/inputs_check.txt`,
   13 OK).
3. **`rules.md` first, and the sample is the rule's.**
   - `rules.md`'s mtime, 00:01:03.74Z, precedes Part 1's first output, 00:03:03.88Z (`logs/part1_26.out`), and every
     replay and reference output. Its SHA-256 is in the log.
   - `review/rv.py` re-derives the sample from the readings by `rules.md` §4 as written (`review/rv.out`): 3
     True→False classes, so 3 rows, and 28 control classes giving 4 rows. Both lists **equal `state/sample.json`'s rows,
     in order**.
4. **The replay.** The seed is `random.Random(20261218)`, giving 2 True→False rows and 1 control (`review/rv.out`):
   - `1e1a…/f844…/1e1a…/0x1.e1cd3f11fc993p+13`;
   - `bc65…/bc65…/bc65…/0x1.3f104caf0405ap+12`;
   - `f844…/bc65…/f844…/0x1.f3ffffffffffep+7` (the control).

   Each was re-run with `replay26.py`, not captured (`review/rr.out`):
   - the replay's own comparison with the store reproduces (17, 14 and 16 groups, no mismatch);
   - `total`, `total_abserr` and both flags equal Q-a's reading by hex, read by the review's own loader;
   - the result and every call's value, abserr, `converged` and counts equal the registered run's record.
5. **Q1's location.** The review's own count from Q-a's reading is **76** failing groups, all at
   $(4.25\times10^7, \text{below}, G{+}T_q{+}T_r)$: 13 at $k=3.64\times10^6$, 12 at $3.305\times10^7$ and 51 at
   $3\times10^8$. This agrees with `out/q1_location.txt`.
6. **The references.** `tools/filon_reference.py` was re-run, FCC at resolution 2 (the reading the record uses), on
   two captures (`review/rf.py`; `review/rf_failing.out`, `rf_control.out`):
   - **The failing call** `f844…_f1a9…_c013` (the rule's sample, $k=3.30\times10^7$, $z_{\rm response}=995$,
     G+q−r):
     - the review's reading is `0x1.e0b203605f81cp-113`, the same hex as the agent's;
     - the true error is $1.30342\times10^{-36}$, the declared error $1.9834\times10^{-36}$ and the scatter
       $8.76\times10^{-36}$, so the verdict is **between**. The agent's is between too (`review/agent_verdicts.out`).
   - **The control call** `f844…_f3ff…_c001`:
     - the review's reading is `0x1.22baa307d13c7p-96`, the same hex as the agent's;
     - the true error is $1.08\times10^{-38}$ against a declared error of $7.03\times10^{-35}$, so the verdict is
       **honest**, as the agent's is.
7. **Q7.** The review's own computation for $K$ at $k=3\times10^8$ (`review/rv.out`) gives 210 pairs, with min 0.0253,
   median **2.28** and max **107**. This equals `out/q7_work.txt`.
8. **The records** (`review/links.out`).
   - `log.md` has all five headings of the §5.1 form, and each of its 14 deviations is classified.
   - `verification.md` opens with Q1–Q8 as direct answers. All 23 of its `qcd-levin/…` links resolve to files that are
     copied, none of them kept back.
   - `issues.md` exists, with I1–I4.
   - The only "recommend" is "None is recommended" (Q8), and the only "should" is "the user's to decide" (Q4).

**Verdict: pass**, with the §7 scatter stop that the user ruled on (log deviation 5).

## The report

- **Q1.** All 76 failing groups are just below QCD's `T_LO` point ($z=4.25\times10^7$), declared by G+Tq+Tr, on
  sub-intervals 2.67–12.04 wide in $\log(1+z)$ and $6\times10^5$–$6\times10^{10}$ cycles. Every one touches a point.
- **Q2.** In the 12 referenced failing groups, the value is within the row's request in all 12 (at most 0.0041 of it),
  and within the call's request in 10 (2 between). Against the declared error: 3 honest, 6 between, 3 dishonest
  (2.75–7.86×, FCC-only references).
- **Q3.** All 8 scored unconverged rows are within their request: true error at most 0.014 of `total_abserr`. The
  flag `total_within_request` is True in 6, rightly, and False in 2 where the error is 1.5% of the request.
- **Q4.** `total_converged` False here means an untrusted leaf at the depth cap of 20 with the budget met. It does not
  mean a wrong value.
- **Q5.** It is neither the ripple nor a short, small-share or flat-phase edge. It is the depth cap with an untrusted
  leaf, on long, phase-limited sub-intervals.
- **Q6.** The 27 False→True rows' failing groups sat in wide Q-b sub-intervals holding $K$ and $4.25\times10^7$. In
  Q-a they converge in every piece.
- **Q7.** Above/below evaluations per unit $\log(1+z)$: median 0.594, maximum 107 (at $K$, $k=3\times10^8$), against
  prompt 19's 0.23–78.9. It is mostly lower above $D$.
- **Q8.** The options are listed, with none recommended: (a) state the flag's meaning; (b) consumers read
  `total_within_request`; (c) revisit untrusted-at-depth-max with the budget met (26R); (d) the edge remedies, which
  the measurements do not support; (e) large-phase declarations, which belong to `[07b-…]`.

**How the issues move under the prompt's §6, on this evidence:**
- **`[24-qcds-re-match-edges-leave-65-quadsource-rows-unconverged]`:** its close condition holds on the evidence taken.
  Every sampled row is within its request, and no referenced failing group is dishonest beyond its row's request. It
  would close with Q4's statement. But the condition is measured on 12 of the 76 failing groups, after the 6-hour cut.
  Whether that suffices, or whether the user wants 26R for Q8 (c), is the user's question at the laptop.
- **`[19-levins-work-on-a-window-above-a-qcd-break-point-is-up-to-79-times-a-window-below]`:** Q7's numbers answer
  "not measured in a real `QuadSourceIntegral`". It closes if the user accepts the cost they show, and is narrowed to
  them otherwise.
- **`[08-quadsource-knots-read-through-private-attributes]`:** no note. Every failing group received knots.
- **New, from `issues.md`:**
  - I1 `[26-depth-cap-unconverges-qcd-group-calls-whose-budget-is-met]`;
  - I3 `[26-route-b-cannot-settle-declared-errors-above-1e8-cycles]`;
  - I4 `[26-tksourcesegment-getattr-recurses-when-unpickled]`;
  - and I2 as a note on `[07b-large-raw-phase-calls-can-be-marginally-dishonest]`.
