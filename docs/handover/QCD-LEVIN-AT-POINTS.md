# Levin at QCD's declared points (handover prompt 26)

**Prompt:** [`prompts/handover/26-levin-at-qcds-declared-points.md`](../../prompts/handover/26-levin-at-qcds-declared-points.md)
· **Run on:** the Mac Studio (mps026298), main checkout at `fa91dc6a829be502b1676b916184cd8d75112450`, Python 3.13.16,
2026-12-18 · **Read-only and Ray-free:** no lock, no build, no store written.
· **Inputs:** prompt 24's Q-a store `var/datastores/handover-24-qcd-after.sqlite` and its four shards; the readings
Q-a (`069c6b16…`), Q-b (`a55929a8…`) and L-a (`a3aa3df7…`). Every SHA-256 equals
`docs/handover/certification/KEPT_ON_MAC_STUDIO.txt`, before and after
([`qcd-levin/gate/inputs_check.txt`](qcd-levin/gate/inputs_check.txt),
[`inputs_sha256_after.txt`](qcd-levin/gate/inputs_sha256_after.txt)).
· **Runs:** `handover-26-replay-qcd-20261218T003013` (67 rows, 36 min) and `handover-26-refs-qcd-20261218T010722`
(113 calls, 3.1 h), both `done` ([`qcd-levin/runs/`](qcd-levin/runs/)).

**The run stopped at §7's scatter condition.** The user ruled it a limit of the reference tool at these phases, and
the prompt was finished (§5 below, and the log). The stop: the FCC-only references do not settle the call's declared
error in 18 of 32 calls ([`qcd-levin/STOPPED.md`](qcd-levin/STOPPED.md)).

---

## The answers

**Q1. Where are the failing groups?** All 76 failing groups of the 65 True→False rows (one in 56 rows, two in 8, four
in 1) are in one place:
- **Which point and side:** the sub-interval **just below** the declared point at $z = 4.25337\times10^{7}$. This is
  QCD's `T_LO` break, where $H$ jumps by $4.4\times10^{-4}$ (`CosmologyModels/GenericEOS/QCD_EOS.py:160–162`). None
  is at the discontinuity $D$ ($8.64\times10^{11}$) or the kink $K$ ($1.19\times10^{10}$).
- **Which factor:** the edge is declared by all three factors, $G$, $T_q$ and $T_r$.
- **By $k$:** 13 at $k = 3.64\times10^{6}$, 12 at $3.30\times10^{7}$ and 51 at $3\times10^{8}$.
- **Width:** the sub-interval runs from $4.25\times10^7$ down to $z_{\rm response}$. Its width is 2.67–12.04 in
  $\log(1+z)$ (median 9.03).
- **Cycles:** $6.3\times10^{5}$ to $5.7\times10^{10}$ of the group's phase (median $4.4\times10^{9}$), and the largest
  raw phase is $4.2\times10^{7}$ to $2.3\times10^{11}$ rad.

**Yes, every failing group touches a declared point.** So do all 96 failing groups in Q-a, including the 20 in the
11 False→False rows. All of them are at the same place.

Sources: [`out/q1_location.txt`](qcd-levin/out/q1_location.txt),
[`logs/part3_26.out`](qcd-levin/logs/part3_26.out) §1 and
[`logs/failing_all_qa.out`](qcd-levin/logs/failing_all_qa.out).

**Q2. Are the failing groups' values right?** For the **12 of 76** failing groups that were referenced, the value is
right to within the row's request in every case. Not all of them are within their own declared error. The 12 are 3
from the rule's sample and 9 from the supplement; the 6-hour cut left out 64.

| Standard the true error is set against | honest | between | dishonest |
|---|---|---|---|
| the group's own declared `abserr` | 3 | 6 | 3 (2.75–7.86×) |
| its request $\max(\text{atol share}, \mathrm{rtol}\,|v|)$, which here is the share | 10 | 2 | 0 |
| the row's request, after scaling by $1+z_{\rm response}$ | 12 | 0 | 0 |

- **Against the request:** the true error is at most 0.089 of it.
- **Against the row's request:** the scaled true error is at most 0.0041 of it.
- **Which references:** 8 of the 12 have only FCC readings, because they span more than $2\times10^8$ cycles. Of those
  8, 6 have references that do not count.
- **The dishonest calls:** all 3 failing dishonest calls, and the 2 converged ones, are FCC-only calls at a raw phase of
  $8\times10^{9}$ to $1.3\times10^{11}$ rad. They are the evidence `[07b-large-raw-phase-calls-can-be-marginally-dishonest]` expected (see Q8).

Sources: [`logs/score26.out`](qcd-levin/logs/score26.out),
[`logs/score26_extra.out`](qcd-levin/logs/score26_extra.out) and §3.2 below.

**Q3. Is the row's total right when the flag says unconverged?** **Yes, in all 8 scored rows with `total_converged`
False.** These are the rule's 3 True→False rows and the supplement's 5.
- **Against `total_abserr`:** each row's true total error is at most 0.0139 of it.
- **Against the request:** with the unreferenced remainder added, it is at most 0.71 of the request (median 0.055).
- **`total_within_request` is True in 6 of the 8,** and in each of them it is right to be: (|true| + remainder) is
  0.026–0.133 of the request.
- **In the other 2 it is False, and the row is in fact within its request.** `total_abserr` exceeds the request by
  1.12× and 1.14×, but the true error is 0.015 and 0.016 of the request. So in those two rows the flag errs on the
  safe side.
- **Controls:** the 4 control rows (`total_converged` True) are all within their request too (at most 0.14 of it).

Sources: [`logs/score26.out`](qcd-levin/logs/score26.out) "rows", and the table in §3.2.

**Q4. What does `total_converged` mean now?** A statement of fact; no flag is changed.
- **In these 65 rows, a False `total_converged` marks groups that stopped at the depth cap with an untrusted leaf. It
  does not mark wrong values.**
  - The 12 failing calls that were re-run all have the same counts: budget met, `num_untrusted_regions` 1–4,
    `num_guard_at_depth_max` 0 and `max_depth` 20. That is `adaptive_levin_sincos`'s rule: "the call is not converged
    while a leaf it returns is untrusted (the trust check one level down; such a leaf is at depth_max)"
    (`AdaptiveLevin/levin_quadrature.py:6046–6058`).
  - All 76 reach depth 20 and are phase-limited. In the readings every one has `guard_at_depth_max` 0. Their abserr is
    2×10⁻⁸ to 0.71 of their request (median 8.6×10⁻⁷), so their budget is met.
  - Every scored row's total is within its request (Q3).
- **`total_within_request` tracks the row's value against its request.**
  - In Q-a, `total_converged` False with `total_within_request` True holds for 68 rows. Of the 65 True→False rows, 63
    have `total_within_request` True and 2 have it False.
  - In the 12 scored rows, `total_within_request` was never True on a row whose true error exceeded its request. It
    was False on 2 rows whose true error was 1.5% of it.
  - Whether a consumer should read it in place of `total_converged` is the user's to decide (Q8).

Sources: [`out/q5_requests.txt`](qcd-levin/out/q5_requests.txt) §3,
[`logs/part3b_26.out`](qcd-levin/logs/part3b_26.out) and [`logs/score26.out`](qcd-levin/logs/score26.out).

**Q5. Ripple or edge?** **Neither.** There is one group class: the sub-interval below $4.25\times10^7$, factor
G+Tq+Tr, regime Gqr, groups G±q±r. None of the four candidates fits it:
- **Not the ripple of R1.** That lies above $D$ at $8.64\times10^{11}$, and every failing sub-interval tops out at
  $4.25\times10^{7}$.
- **Not a short sub-interval.** The widths are 2.67–12.04 in $\log(1+z)$. No group fails in any Q-a sub-interval
  narrower than 1 (0 of 837).
- **Not a small atol share.** Each failing group's share is 1.23–22.1× the smallest in its row. Among the row's 5–6
  distinct shares it ranks 2nd to 5th from the smallest (5th of 6 for 36 of the 76), and is never the smallest. Its
  budget is met.
- **Not a flat phase.** These sub-intervals span $6.3\times10^5$ to $5.7\times10^{10}$ cycles.

**What decides it is the depth cap with an untrusted leaf.** In the replayed rows the sub-interval below
$4.25\times10^7$ holds 276 group calls, every one phase-limited:
- the 76 failing calls all reach depth 20;
- 8 converged calls reach depth 20 too, and 192 converged calls stop earlier.

The cycle count does not separate the two. By largest raw phase, the failing fraction is 6/38, 14/40, 13/56, 25/88
and 18/54 over decades from below $10^8$ to above $10^{11}$ rad.

Sources: [`logs/part3_26.out`](qcd-levin/logs/part3_26.out) §1 and §4, [`logs/part3b_26.out`](qcd-levin/logs/part3b_26.out),
[`out/q1_location.txt`](qcd-levin/out/q1_location.txt) and [`out/shares.txt`](qcd-levin/out/shares.txt).

**Q6. The 27 rows that flipped False→True.**
- **Before (Q-b):** they held 33 failing groups. Each sat in a wide sub-interval (width 7.4–23.9 in $\log(1+z)$, down
  to $z_{\rm response}$) that contained Q-a's points $K$ and $4.25\times10^7$ (21 groups), or $D$ as well (12).
- **After (Q-a):** the same group label converges in every piece the points cut that range into.
- **The 11 False→False rows:** their 15 Q-b failing groups were all in a sub-interval containing $K$ and
  $4.25\times10^7$ (11), or $D$ as well (4). In Q-a
  they fail again (20 groups), all just below $4.25\times10^7$ (Q1).
- **So the points moved the failures rather than created them.** Before, a group failed across a wide span holding
  the points. After, it fails only in the piece below `T_LO`, or not at all.

Answered from the readings alone. Source: [`out/q6_flipped.txt`](qcd-levin/out/q6_flipped.txt).

**Q7. Levin's work above and below a point.** The measure is evaluations per unit $\log(1+z)$, as a ratio of the
sub-interval just above to the one just below, in the same row, over all 1,161 rows (1,822 pairs). Overall: median
0.594, quartiles 0.216 and 1.49, maximum 107.

| Point | Median ratio by $k$ ($3.64\times10^6$ / $3.30\times10^7$ / $3\times10^8$) | Other figures |
|---|---|---|
| $D$ | 0.044 / 0.057 / 0.258 | maximum 2.35 |
| $K$ | 0.79 / 0.94 / 2.28 | at $k=3\times10^8$: q3 6.42, maximum **107** |
| $4.25\times10^7$ | 1.42 / 1.94 / 1.36 | maximum 7.52 |

- **Baseline:** in LambdaCDM, adjacent sub-intervals (split at a hand-over, not a point) give a median of 0.132 and a
  range of 0.033–4.7.
- **Against prompt 19's 0.23–78.9:** the work is mostly *lower* above $D$ than below it. The one excursion past 19's
  top is at $K$ for $k = 3\times10^8$.
- **In absolute terms the work is small.** A group call in these sub-intervals takes 7 to 1,400 evaluations
  ([`logs/part3_26.out`](qcd-levin/logs/part3_26.out) §3).
- **Per cycle,** over 744 same-label pairs in the 69 replayed rows: median 173, maximum $6\times10^5$. This ratio
  mostly measures how many more cycles the wide sub-interval below holds ($10^6$–$10^{10}$ below $4.25\times10^7$),
  not more work above.
- **So `[19-levins-work-…]`'s cost is visible in production only as the $K$ excursion.** Elsewhere the work above a
  point is a fraction of that below, or comparable.

Sources: [`out/q7_work.txt`](qcd-levin/out/q7_work.txt) and [`logs/part3_26.out`](qcd-levin/logs/part3_26.out) §3.

**Q8. The options.** No value is wrong beyond its row's request (Q2, Q3). What can mislead a consumer is the flag: in
65 QCD rows `total_converged` is False on rows whose totals are right. These are the options, each with what was
measured for it. **None is recommended.**
- **(a) No code change; state what the flag means.** `total_converged` False here means "a group call stopped at the
  depth cap with an untrusted leaf, budget met". Measured: 12 of 12 referenced failing calls are honest against the
  row's request, and 12 of 12 scored rows are within their request.
- **(b) Consumers read `total_within_request`, which is already stored.**
  - Measured: it is True on 63 of the 65 rows, and on 6 of the 8 scored unconverged rows, rightly.
  - On the other 2 it is False with the true error at 1.5% of the request.
  - No scored row had it True with the error outside its request.
  - It needs no code change, only a consumer's choice.
- **(c) Revisit how the driver treats an untrusted leaf at `depth_max` when the budget is met.** This is
  `levin-phase-floor` G3's Q4 (iii), decided on 08's census, where the cap held 1 call of 144,741.
  - Measured here: the cap holds 96 group calls in Q-a, every one with its budget met (abserr/request ≤ 0.771).
  - This would be a production change to `AdaptiveLevin/` with its own rehearsal pair (26R).
- **(d) The prompt's edge remedies:** a width floor at a point, an atol share by width rather than equal, or merging
  a short sub-interval.
  - **Measured: none touches the cause.** No failing sub-interval is short (Q5). The shares are already by log-width,
    and a failing group's share is never its row's smallest.
- **(e) The declared error at large raw phase.** 5 calls at $8\times10^9$–$1.3\times10^{11}$ rad lie 1.4–7.9× beyond
  their declared error.
  - Each is still at most 0.025 of its request and 0.0023 of its row's request.
  - This is `[07b-large-raw-phase-calls-can-be-marginally-dishonest]`, assigned to error-bound completeness, not
    to 26R.
  - Measured here only on FCC-only references, whose scatter is 0.3–2.9× the declared error on those 5.

---

## 1. Rules, sample and stops

**Rules, fixed in order before the work they govern:**

| File | SHA-256 | Written (UTC) | Before |
|---|---|---|---|
| `state/rules.md` | `22376fb3…f0a7` | 2026-12-18 00:01:03 | any listing |
| `state/rules_refs.md` | `2a91f101…d8f6` | 00:35:57 | the references (the supplement, the QAWO cap, the reading of §7's scatter stop) |
| `state/rules_cut.md` | `58aaa408…d578` | 01:07:07 | the reference run (the cut to 6 hours) |

**The sample** ([`state/sample.json`](qcd-levin/state/sample.json)). Each of the 65 rows has one class only:
$(k, 4.25\times10^7, \text{below}, G{+}T_q{+}T_r)$, which yields 10, 12 and 43 rows. So the rule gives **3 rows**, not
12, plus **4 controls** by the same rule. Those 7 rows give 104 calls.

**The supplement.** All 76 failing calls, added by `rules_refs.md` A2. It was cut first, in round-robin $k$ order, to
5 rows (9 calls) by `rules_cut.md`: the full plan projected 8.31 h on 6 processes, and the limit is 6 h with a 1.2
margin. **The 64 failing calls of the other 57 supplement rows are not referenced.**

**The readings each call got** (`rules_refs.md` A3):
- 81 calls ($\le 1.1\times10^8$ cycles) have all four readings.
- 32 calls ($2\times10^8$–$4.7\times10^{10}$ cycles) have FCC at resolutions 1 and 2 only. QAWO for them was
  projected at more than 3,600 cpu-s each.

**The stop** ([`STOPPED.md`](qcd-levin/STOPPED.md)). Read by A5, the reference does not count when its scatter exceeds
the call's declared error. That happens in 1 of 81 four-reading calls, and in **18 of 32 FCC-only calls (56%)**:
the stop. The user ruled it a limit of the reference tool at these phases, and the prompt was finished.

## 2. Part 1 — the readings

**Flips** ([`out/flips.txt`](qcd-levin/out/flips.txt)). Recomputed from the readings:
- `total_converged` from Q-b to Q-a: 65 True→False, 27 False→True and 11 False→False.
- True→True: 666 rows whose partition gained sub-intervals, and 392 unchanged.
- 769 rows gained sub-intervals.
- `total_within_request` from Q-b to Q-a: (F,F) 39, (F,T) 10, (T,F) 5, (T,T) 1,107.

**Every group** of Q-a and of Q-b, with all §2 item 1's columns:
[`out/groups_Q-a.csv.gz`](qcd-levin/out/groups_Q-a.csv.gz) (10,327 groups) and
[`out/groups_Q-b.csv`](qcd-levin/out/groups_Q-b.csv) (4,399).

**Q1's place by width** ([`out/q1_location.txt`](qcd-levin/out/q1_location.txt)). Failing groups over all groups in
sub-intervals touching a point, by width in $\log(1+z)$:

| Width | [0, 0.01) | [0.01, 0.03) | [0.03, 0.1) | [0.1, 0.3) | [0.3, 1) | [1, 3) | [3, 100) |
|---|---|---|---|---|---|---|---|
| Failing / all | 0/84 | 0/36 | 0/48 | 0/467 | 0/202 | 4/3,099 | 92/5,388 |

**Shares** ([`out/shares.txt`](qcd-levin/out/shares.txt)). The stored metadata hold no share, so each is recomputed
from the stored partition. The recomputed $A_{\rm row}$ equals the stored one exactly in all 1,161 rows.
- The atol share sets the request of all 76 failing groups.
- A failing group's share is 1.23–22.1× the smallest other share in its row (median 5.2).
- The replay records each call's actual share, its `atol`, in [`out/replay/`](qcd-levin/out/replay/).

**Requests** ([`out/q5_requests.txt`](qcd-levin/out/q5_requests.txt)), for the failing groups:
- abserr over their own request: median $8.6\times10^{-7}$, maximum 0.714;
- $|v|/|{\rm total}|$: at most $1.45\times10^{-4}$;
- scaled abserr over the row's request: at most 0.0326.

The enclosing Q-b group of the same label converged, with a value 356 to $5.4\times10^6$ times larger.

**Q7:** [`out/q7_work.txt`](qcd-levin/out/q7_work.txt), with the per-pair records in
[`out/q7_pairs.json`](qcd-levin/out/q7_pairs.json).

## 3. Part 2 — the replay and the references

### 3.1 The replay

**67 rows replayed bit for bit,** plus the first two controls in a trial run. That is 69 rows in all, 1,161 group
calls ([`out/replay/`](qcd-levin/out/replay/)).
- **What matched the store, by hex:** `total`, `total_abserr`, both flags, and every group's value, abserr and
  `converged`, as well as `numeric_quad`, `analytic_rad` and `A_row`.
- **What matched the reading:** the stored row itself.
- **Every row's six parents** were found by the store's own lookups, read-only.
- **Every group call received knots:** 1,161 of 1,161, the 76 failing ones included, with 244–1,060 knots each
  ([`logs/part3_26.out`](qcd-levin/logs/part3_26.out) §2). So nothing bears on `[08-quadsource-knots-…]`.
- **Compute time per row:** 85–345 s (median 156 s), on one process each, beside other users' load.

### 3.2 The references, one line per call

Every captured call was re-run first, and its value, abserr and `converged` equalled the capture's by hex in 113 of
113 calls.

**What the columns mean:**
- "true error" is |value − reference (b)|, where reference (b) is `tools/filon_reference.py` route B, FCC at
  resolution 2, to 30 digits.
- "scatter" is the readings' spread.
- The verdicts are `rules.md` §5's, against the declared error, the call's request, and the row's request.
- "Verdict against (a)" is given where (b) does not count, with (a)'s own abserr in place of the scatter.

**Reference (a) and (b) differ beyond (b)'s scatter in 71 of 113 calls.**
- In the four-reading calls, |a − b| is at most 0.167 of the declared error, against a scatter near $10^{-41}$.
- In the FCC-only calls, |a − b| equals the true error, because (a) repeats the production value to about $10^{-44}$.
  (a) is the same Levin route and phase, so it is not an independent check
  ([`logs/score26_extra.out`](qcd-levin/logs/score26_extra.out)).

**By number of readings** ([`logs/score26_extra.out`](qcd-levin/logs/score26_extra.out)):

| Readings | Calls | Cycles | Against declared error | Against request | True / declared |
|---|---|---|---|---|---|
| four | 81 | up to $1.1\times10^8$ | 80 honest, 1 between | 80 honest, 1 between | at most 0.168 |
| FCC only | 32 | $2\times10^8$ to $4.7\times10^{10}$ | 9 honest, 18 between, 5 dishonest | 30 honest, 2 between | median 0.51, max 7.86 |

The per-call tables are in [`out/score/calls.csv`](qcd-levin/out/score/calls.csv) and
[`out/score/rows.csv`](qcd-levin/out/score/rows.csv). Each call's full record, with all readings, the driver's counts
and (a), is in [`out/refs/`](qcd-levin/out/refs/).

| set | k, q, r | z_resp | sub [z_max, z_min] | group | cycles | conv | value | reference (b) | readings | scatter | true error | declared | share | request | true/declared | verdict: declared / request / row | (a) and (b) differ beyond scatter | verdict against (a) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TF | 3.64e+06, 3.64e+06, 3.64e+06 | 434.461 | 0 [2.62152e+16, 8.64478e+11] | G | 0.389 | T | -9.324123478e-26 | -9.324123478e-26 | fcc1 fcc2 qawo1 qawo2 | 2.12e-41 | 2.04e-36 | 6.44e-34 | 3.25e-33 | 9.32e-33 | 0.00317 | honest / honest / honest | yes | — |
| TF | 3.64e+06, 3.64e+06, 3.64e+06 | 434.461 | 1 [8.64478e+11, 6.73456e+10] | G | 4.08 | T | -1.161348759e-25 | -1.161348759e-25 | fcc1 fcc2 qawo1 qawo2 | 4.83e-36 | 4.25e-37 | 1.16e-32 | 8.04e-34 | 1.16e-32 | 3.67e-05 | honest / honest / honest | no | — |
| TF | 3.64e+06, 3.64e+06, 3.64e+06 | 434.461 | 2 [6.73456e+10, 1.18721e+10] | G+q+r | 3.15 | T | 2.492698727e-26 | 2.492698727e-26 | fcc1 fcc2 qawo1 qawo2 | 1.52e-41 | 1.44e-38 | 2.03e-33 | 1.37e-34 | 2.49e-33 | 7.09e-06 | honest / honest / honest | yes | — |
| TF | 3.64e+06, 3.64e+06, 3.64e+06 | 434.461 | 2 [6.73456e+10, 1.18721e+10] | G+q-r | 20.4 | T | 5.111993797e-27 | 5.111993797e-27 | fcc1 fcc2 qawo1 qawo2 | 8.32e-42 | 1.97e-38 | 4.98e-34 | 1.37e-34 | 5.11e-34 | 3.96e-05 | honest / honest / honest | yes | — |
| TF | 3.64e+06, 3.64e+06, 3.64e+06 | 434.461 | 2 [6.73456e+10, 1.18721e+10] | G-q+r | 20.4 | T | 5.111993797e-27 | 5.111993797e-27 | fcc1 fcc2 qawo1 qawo2 | 8.32e-42 | 1.97e-38 | 4.98e-34 | 1.37e-34 | 5.11e-34 | 3.96e-05 | honest / honest / honest | yes | — |
| TF | 3.64e+06, 3.64e+06, 3.64e+06 | 434.461 | 2 [6.73456e+10, 1.18721e+10] | G-q-r | 44 | T | -1.280023904e-27 | -1.280023904e-27 | fcc1 fcc2 qawo1 qawo2 | 1.08e-41 | 1.33e-39 | 1.36e-34 | 1.37e-34 | 1.37e-34 | 9.78e-06 | honest / honest / honest | yes | — |
| TF | 3.64e+06, 3.64e+06, 3.64e+06 | 434.461 | 3 [1.18721e+10, 4.25337e+07] | G+q+r | 979 | T | 3.189129331e-27 | 3.189129331e-27 | fcc1 fcc2 qawo1 qawo2 | 7.2e-41 | 3.16e-39 | 4.32e-34 | 4.44e-34 | 4.44e-34 | 7.31e-06 | honest / honest / honest | yes | — |
| TF | 3.64e+06, 3.64e+06, 3.64e+06 | 434.461 | 3 [1.18721e+10, 4.25337e+07] | G+q-r | 6.31e+03 | T | -7.455523688e-28 | -7.455523688e-28 | fcc1 fcc2 qawo1 qawo2 | 1.09e-41 | 3.46e-39 | 4.36e-34 | 4.44e-34 | 4.44e-34 | 7.94e-06 | honest / honest / honest | yes | — |
| TF | 3.64e+06, 3.64e+06, 3.64e+06 | 434.461 | 3 [1.18721e+10, 4.25337e+07] | G-q+r | 6.31e+03 | T | -7.455523688e-28 | -7.455523688e-28 | fcc1 fcc2 qawo1 qawo2 | 1.09e-41 | 3.46e-39 | 4.36e-34 | 4.44e-34 | 4.44e-34 | 7.94e-06 | honest / honest / honest | yes | — |
| TF | 3.64e+06, 3.64e+06, 3.64e+06 | 434.461 | 3 [1.18721e+10, 4.25337e+07] | G-q-r | 1.36e+04 | T | -3.554098826e-28 | -3.554098824e-28 | fcc1 fcc2 qawo1 qawo2 | 9.64e-41 | 2.54e-37 | 4.17e-34 | 4.44e-34 | 4.44e-34 | 0.00061 | honest / honest / honest | yes | — |
| TF | 3.64e+06, 3.64e+06, 3.64e+06 | 434.461 | 4 [4.25337e+07, 434.461] | G+q+r | 1.12e+08 | T | 2.877203617e-29 | 2.877209892e-29 | fcc1 fcc2 qawo1 qawo2 | 4.25e-34 | 6.27e-35 | 8.86e-34 | 9.05e-34 | 9.05e-34 | 0.0708 | honest / honest / honest | no | — |
| TF | 3.64e+06, 3.64e+06, 3.64e+06 | 434.461 | 4 [4.25337e+07, 434.461] | G+q-r | 3.11e+08 | T | -2.557165067e-31 | -2.556483123e-31 | fcc1 fcc2 | 2.47e-34 | 6.82e-35 | 5.18e-34 | 9.05e-34 | 9.05e-34 | 0.132 | honest / honest / honest | no | — |
| TF | 3.64e+06, 3.64e+06, 3.64e+06 | 434.461 | 4 [4.25337e+07, 434.461] | G-q+r | 3.11e+08 | T | -2.557165067e-31 | -2.556483123e-31 | fcc1 fcc2 | 2.47e-34 | 6.82e-35 | 5.18e-34 | 9.05e-34 | 9.05e-34 | 0.132 | honest / honest / honest | no | — |
| TF | 3.64e+06, 3.64e+06, 3.64e+06 | 434.461 | 4 [4.25337e+07, 434.461] | G-q-r | 5.09e+08 | **F** | 2.139327652e-31 | 2.140001736e-31 | fcc1 fcc2 | 2.22e-33 | 6.74e-35 | 5.11e-34 | 9.05e-34 | 9.05e-34 | 0.132 | between / between / honest | no | honest |
| TF | 3.305e+07, 3.64e+06, 3.305e+07 | 995.328 | 0 [2.62152e+16, 8.64478e+11] | G | 3.71 | T | 5.7643188e-30 | 5.764318711e-30 | fcc1 fcc2 qawo1 qawo2 | 1.22e-43 | 8.92e-38 | 6.13e-34 | 3.34e-33 | 3.34e-33 | 0.000146 | honest / honest / honest | yes | — |
| TF | 3.305e+07, 3.64e+06, 3.305e+07 | 995.328 | 1 [8.64478e+11, 6.58191e+11] | G | 1.04 | T | 6.714554013e-29 | 6.714554014e-29 | fcc1 fcc2 qawo1 qawo2 | 3.64e-38 | 1.2e-38 | 7.73e-35 | 8.82e-35 | 8.82e-35 | 0.000155 | honest / honest / honest | no | — |
| TF | 3.305e+07, 3.64e+06, 3.305e+07 | 995.328 | 3 [6.73456e+10, 1.18721e+10] | G+q+r | 66.5 | T | -2.797008651e-32 | -2.797008663e-32 | fcc1 fcc2 qawo1 qawo2 | 3.11e-43 | 1.28e-40 | 4.83e-35 | 1.4e-34 | 1.4e-34 | 2.65e-06 | honest / honest / honest | yes | — |
| TF | 3.305e+07, 3.64e+06, 3.305e+07 | 995.328 | 3 [6.73456e+10, 1.18721e+10] | G+q-r | 280 | T | 3.309673899e-30 | 3.309673899e-30 | fcc1 fcc2 qawo1 qawo2 | 4.35e-43 | 4.96e-41 | 1.29e-34 | 1.4e-34 | 1.4e-34 | 3.85e-07 | honest / honest / honest | yes | — |
| TF | 3.305e+07, 3.64e+06, 3.305e+07 | 995.328 | 3 [6.73456e+10, 1.18721e+10] | G-q+r | 90 | T | -3.148727301e-30 | -3.148727302e-30 | fcc1 fcc2 qawo1 qawo2 | 1.33e-43 | 1.06e-40 | 1.16e-34 | 1.4e-34 | 1.4e-34 | 9.19e-07 | honest / honest / honest | yes | — |
| TF | 3.305e+07, 3.64e+06, 3.305e+07 | 995.328 | 3 [6.73456e+10, 1.18721e+10] | G-q-r | 304 | T | -1.463429122e-30 | -1.463429122e-30 | fcc1 fcc2 qawo1 qawo2 | 1.11e-43 | 2.36e-42 | 8.94e-35 | 1.4e-34 | 1.4e-34 | 2.64e-08 | honest / honest / honest | yes | — |
| TF | 3.305e+07, 3.64e+06, 3.305e+07 | 995.328 | 4 [1.18721e+10, 4.25337e+07] | G+q+r | 2.06e+04 | T | 2.406680593e-31 | 2.406680629e-31 | fcc1 fcc2 qawo1 qawo2 | 1.89e-43 | 3.57e-39 | 1.69e-34 | 4.56e-34 | 4.56e-34 | 2.11e-05 | honest / honest / honest | yes | — |
| TF | 3.305e+07, 3.64e+06, 3.305e+07 | 995.328 | 4 [1.18721e+10, 4.25337e+07] | G+q-r | 8.67e+04 | T | -5.132353828e-31 | -5.132353843e-31 | fcc1 fcc2 qawo1 qawo2 | 7.46e-43 | 1.51e-39 | 1.74e-34 | 4.56e-34 | 4.56e-34 | 8.69e-06 | honest / honest / honest | yes | — |
| TF | 3.305e+07, 3.64e+06, 3.305e+07 | 995.328 | 4 [1.18721e+10, 4.25337e+07] | G-q+r | 2.78e+04 | T | -7.919925993e-31 | -7.919925964e-31 | fcc1 fcc2 qawo1 qawo2 | 9.77e-44 | 2.82e-39 | 2.62e-34 | 4.56e-34 | 4.56e-34 | 1.08e-05 | honest / honest / honest | yes | — |
| TF | 3.305e+07, 3.64e+06, 3.305e+07 | 995.328 | 4 [1.18721e+10, 4.25337e+07] | G-q-r | 9.4e+04 | T | -4.703133219e-31 | -4.703133225e-31 | fcc1 fcc2 qawo1 qawo2 | 1.78e-43 | 6.44e-40 | 3.5e-35 | 4.56e-34 | 4.56e-34 | 1.84e-05 | honest / honest / honest | yes | — |
| TF | 3.305e+07, 3.64e+06, 3.305e+07 | 995.328 | 5 [4.25337e+07, 995.328] | G+q+r | 8.96e+08 | T | -4.486891811e-33 | -4.487348636e-33 | fcc1 fcc2 | 1.53e-35 | 4.57e-37 | 5.44e-36 | 8.63e-34 | 8.63e-34 | 0.0839 | between / honest / honest | no | honest |
| TF | 3.305e+07, 3.64e+06, 3.305e+07 | 995.328 | 5 [4.25337e+07, 995.328] | G+q-r | 2.12e+09 | **F** | 1.821209147e-34 | 1.808174992e-34 | fcc1 fcc2 | 8.76e-36 | 1.3e-36 | 1.98e-36 | 8.63e-34 | 8.63e-34 | 0.657 | between / honest / honest | no | between |
| TF | 3.305e+07, 3.64e+06, 3.305e+07 | 995.328 | 5 [4.25337e+07, 995.328] | G-q+r | 1.03e+09 | T | -4.270359724e-33 | -4.270643212e-33 | fcc1 fcc2 | 9.11e-36 | 2.83e-37 | 7.38e-36 | 8.63e-34 | 8.63e-34 | 0.0384 | between / honest / honest | no | honest |
| TF | 3.305e+07, 3.64e+06, 3.305e+07 | 995.328 | 5 [4.25337e+07, 995.328] | G-q-r | 2.26e+09 | T | -2.859223205e-34 | -2.837798149e-34 | fcc1 fcc2 | 3.05e-36 | 2.14e-36 | 7.57e-36 | 8.63e-34 | 8.63e-34 | 0.283 | honest / honest / honest | no | — |
| TF | 3e+08, 3.64e+06, 3e+08 | 250 | 1 [7.55786e+12, 8.64478e+11] | G+r | 14.1 | T | 5.336311481e-32 | 5.336312174e-32 | fcc1 fcc2 qawo1 qawo2 | 2.27e-45 | 6.92e-39 | 1.02e-34 | 3.36e-34 | 3.36e-34 | 6.81e-05 | honest / honest / honest | yes | — |
| TF | 3e+08, 3.64e+06, 3e+08 | 250 | 1 [7.55786e+12, 8.64478e+11] | G-r | 44.6 | T | -5.136236402e-32 | -5.136236454e-32 | fcc1 fcc2 qawo1 qawo2 | 2.45e-45 | 5.21e-40 | 1.05e-34 | 3.36e-34 | 3.36e-34 | 4.97e-06 | honest / honest / honest | yes | — |
| TF | 3e+08, 3.64e+06, 3e+08 | 250 | 2 [8.64478e+11, 6.73456e+10] | G+r | 146 | T | 7.442187799e-32 | 7.4421878e-32 | fcc1 fcc2 qawo1 qawo2 | 8.35e-41 | 1.58e-42 | 2.93e-34 | 3.95e-34 | 3.95e-34 | 5.4e-09 | honest / honest / honest | yes | — |
| TF | 3e+08, 3.64e+06, 3e+08 | 250 | 2 [8.64478e+11, 6.73456e+10] | G-r | 527 | T | 2.337065875e-32 | 2.337065874e-32 | fcc1 fcc2 qawo1 qawo2 | 2.83e-40 | 4.96e-42 | 9.55e-35 | 3.95e-34 | 3.95e-34 | 5.19e-08 | honest / honest / honest | no | — |
| TF | 3e+08, 3.64e+06, 3e+08 | 250 | 3 [6.73456e+10, 1.18721e+10] | G+q+r | 698 | T | 1.655448347e-32 | 1.655448347e-32 | fcc1 fcc2 qawo1 qawo2 | 6.52e-45 | 9.25e-44 | 4.56e-37 | 1.34e-34 | 1.34e-34 | 2.02e-07 | honest / honest / honest | yes | — |
| TF | 3e+08, 3.64e+06, 3e+08 | 250 | 3 [6.73456e+10, 1.18721e+10] | G+q-r | 2.64e+03 | T | -4.089235038e-33 | -4.089235032e-33 | fcc1 fcc2 qawo1 qawo2 | 8.57e-45 | 6.03e-42 | 1.98e-38 | 1.34e-34 | 1.34e-34 | 0.000304 | honest / honest / honest | yes | — |
| TF | 3e+08, 3.64e+06, 3e+08 | 250 | 3 [6.73456e+10, 1.18721e+10] | G-q+r | 722 | T | -1.073665019e-32 | -1.073665019e-32 | fcc1 fcc2 qawo1 qawo2 | 1.91e-44 | 1.32e-43 | 4.61e-37 | 1.34e-34 | 1.34e-34 | 2.86e-07 | honest / honest / honest | yes | — |
| TF | 3e+08, 3.64e+06, 3e+08 | 250 | 3 [6.73456e+10, 1.18721e+10] | G-q-r | 2.66e+03 | T | 2.055286426e-33 | 2.055286431e-33 | fcc1 fcc2 qawo1 qawo2 | 1.17e-44 | 4.78e-42 | 1.4e-38 | 1.34e-34 | 1.34e-34 | 0.00034 | honest / honest / honest | yes | — |
| TF | 3e+08, 3.64e+06, 3e+08 | 250 | 4 [1.18721e+10, 4.25337e+07] | G+q+r | 2.16e+05 | T | -2.484978092e-33 | -2.484978093e-33 | fcc1 fcc2 qawo1 qawo2 | 3.52e-45 | 5.1e-43 | 4.62e-38 | 4.36e-34 | 4.36e-34 | 1.1e-05 | honest / honest / honest | yes | — |
| TF | 3e+08, 3.64e+06, 3e+08 | 250 | 4 [1.18721e+10, 4.25337e+07] | G+q-r | 8.17e+05 | T | 5.784140191e-34 | 5.784140192e-34 | fcc1 fcc2 qawo1 qawo2 | 2.95e-45 | 1.77e-44 | 2.61e-39 | 4.36e-34 | 4.36e-34 | 6.81e-06 | honest / honest / honest | yes | — |
| TF | 3e+08, 3.64e+06, 3e+08 | 250 | 4 [1.18721e+10, 4.25337e+07] | G-q+r | 2.23e+05 | T | -2.081424579e-33 | -2.081424579e-33 | fcc1 fcc2 qawo1 qawo2 | 1.79e-44 | 1.71e-43 | 1.79e-38 | 4.36e-34 | 4.36e-34 | 9.54e-06 | honest / honest / honest | yes | — |
| TF | 3e+08, 3.64e+06, 3e+08 | 250 | 4 [1.18721e+10, 4.25337e+07] | G-q-r | 8.24e+05 | T | 6.495370364e-34 | 6.495370364e-34 | fcc1 fcc2 qawo1 qawo2 | 2.7e-45 | 3.93e-44 | 5.6e-40 | 4.36e-34 | 4.36e-34 | 7.02e-05 | honest / honest / honest | yes | — |
| TF | 3e+08, 3.64e+06, 3e+08 | 250 | 5 [4.25337e+07, 250] | G+q+r | 2.64e+10 | T | 7.26444545e-36 | 7.292012223e-36 | fcc1 fcc2 | 7.55e-38 | 2.76e-38 | 8.14e-39 | 9.33e-34 | 9.33e-34 | 3.39 | between / honest / honest | no | honest |
| TF | 3e+08, 3.64e+06, 3e+08 | 250 | 5 [4.25337e+07, 250] | G+q-r | 4.66e+10 | **F** | -1.318250886e-36 | -1.317568121e-36 | fcc1 fcc2 | 8.44e-39 | 6.83e-40 | 3.37e-39 | 9.33e-34 | 9.33e-34 | 0.203 | between / honest / honest | no | honest |
| TF | 3e+08, 3.64e+06, 3e+08 | 250 | 5 [4.25337e+07, 250] | G-q+r | 2.67e+10 | T | 7.106833486e-36 | 7.13187892e-36 | fcc1 fcc2 | 7.83e-38 | 2.5e-38 | 2.79e-38 | 9.33e-34 | 9.33e-34 | 0.896 | between / honest / honest | no | honest |
| TF | 3e+08, 3.64e+06, 3e+08 | 250 | 5 [4.25337e+07, 250] | G-q-r | 4.68e+10 | T | -1.680979339e-36 | -1.673173149e-36 | fcc1 fcc2 | 7.22e-39 | 7.81e-39 | 9.38e-39 | 9.33e-34 | 9.33e-34 | 0.833 | between / honest / honest | yes | — |
| TF-supplement | 3.64e+06, 3e+08, 3e+08 | 250 | 4 [4.25337e+07, 250] | G+q+r | 1.97e+10 | **F** | 8.799051875e-37 | 8.659691668e-37 | fcc1 fcc2 | 5.2e-39 | 1.39e-38 | 1.77e-39 | 9.33e-34 | 9.33e-34 | 7.86 | dishonest / honest / honest | yes | honest |
| TF-supplement | 3.64e+06, 3.64e+06, 3.64e+06 | 5105.02 | 4 [4.25337e+07, 5105.02] | G+q+r | 6.31e+05 | **F** | 2.223448825e-29 | 2.2234554e-29 | fcc1 fcc2 qawo1 qawo2 | 4.45e-34 | 6.57e-35 | 5.51e-34 | 7.71e-34 | 7.71e-34 | 0.119 | honest / honest / honest | no | — |
| TF-supplement | 3.64e+06, 3.64e+06, 3.64e+06 | 5105.02 | 4 [4.25337e+07, 5105.02] | G+q-r | 4.59e+07 | **F** | 3.316297758e-32 | 3.323162977e-32 | fcc1 fcc2 qawo1 qawo2 | 3.13e-34 | 6.86e-35 | 4.1e-34 | 7.71e-34 | 7.71e-34 | 0.168 | honest / honest / honest | no | — |
| TF-supplement | 3.64e+06, 3.64e+06, 3.64e+06 | 5105.02 | 4 [4.25337e+07, 5105.02] | G-q+r | 4.59e+07 | **F** | 3.316297758e-32 | 3.323162977e-32 | fcc1 fcc2 qawo1 qawo2 | 3.13e-34 | 6.86e-35 | 4.1e-34 | 7.71e-34 | 7.71e-34 | 0.168 | honest / honest / honest | no | — |
| TF-supplement | 3.64e+06, 3.64e+06, 3.64e+06 | 5105.02 | 4 [4.25337e+07, 5105.02] | G-q-r | 9.25e+07 | **F** | 3.438151588e-31 | 3.438804912e-31 | fcc1 fcc2 qawo1 qawo2 | 2.43e-33 | 6.53e-35 | 3.89e-34 | 7.71e-34 | 7.71e-34 | 0.168 | between / between / honest | no | honest |
| TF-supplement | 3.305e+07, 3e+08, 3e+08 | 434.461 | 4 [4.25337e+07, 434.461] | G-q-r | 1.92e+10 | **F** | -1.351575783e-37 | -1.337347965e-37 | fcc1 fcc2 | 2.33e-40 | 1.42e-39 | 2.91e-40 | 9.05e-34 | 9.05e-34 | 4.89 | dishonest / honest / honest | yes | — |
| TF-supplement | 3.305e+07, 3.64e+06, 3.305e+07 | 1312.11 | 5 [4.25337e+07, 1312.11] | G+q-r | 1.75e+09 | **F** | 1.082783116e-33 | 1.086228113e-33 | fcc1 fcc2 | 9.22e-37 | 3.45e-36 | 1.25e-36 | 8.48e-34 | 8.48e-34 | 2.75 | dishonest / honest / honest | yes | — |
| TF-supplement | 3e+08, 3.64e+06, 3e+08 | 329.568 | 5 [4.25337e+07, 329.568] | G+q-r | 3.97e+10 | **F** | 7.77660737e-37 | 7.817525325e-37 | fcc1 fcc2 | 8.73e-39 | 4.09e-39 | 2.41e-39 | 9.19e-34 | 9.19e-34 | 1.7 | between / honest / honest | no | honest |
| TF-supplement | 3e+08, 3.64e+06, 3e+08 | 329.568 | 5 [4.25337e+07, 329.568] | G-q-r | 3.99e+10 | **F** | 1.271998449e-36 | 1.271582124e-36 | fcc1 fcc2 | 8.34e-39 | 4.16e-40 | 2.9e-39 | 9.19e-34 | 9.19e-34 | 0.143 | between / honest / honest | no | honest |
| control | 3.64e+06, 3e+08, 3e+08 | 329.568 | 1 [7.55786e+12, 8.64478e+11] | G+q+r | 30.2 | T | 2.21411897e-31 | 2.21411892e-31 | fcc1 fcc2 qawo1 qawo2 | 1.84e-45 | 5.01e-39 | 2.59e-35 | 1.69e-34 | 1.69e-34 | 0.000194 | honest / honest / honest | yes | — |
| control | 3.64e+06, 3e+08, 3e+08 | 329.568 | 1 [7.55786e+12, 8.64478e+11] | G+q-r | 0.343 | T | 2.219495221e-29 | 2.219495224e-29 | fcc1 fcc2 qawo1 qawo2 | 2.89e-45 | 2.64e-38 | 8.58e-35 | 1.69e-34 | 1.69e-34 | 0.000308 | honest / honest / honest | yes | — |
| control | 3.64e+06, 3e+08, 3e+08 | 329.568 | 1 [7.55786e+12, 8.64478e+11] | G-q+r | 0.343 | T | 2.219495221e-29 | 2.219495224e-29 | fcc1 fcc2 qawo1 qawo2 | 2.89e-45 | 2.64e-38 | 8.58e-35 | 1.69e-34 | 1.69e-34 | 0.000308 | honest / honest / honest | yes | — |
| control | 3.64e+06, 3e+08, 3e+08 | 329.568 | 1 [7.55786e+12, 8.64478e+11] | G-q-r | 30.9 | T | -2.524296454e-31 | -2.524296496e-31 | fcc1 fcc2 qawo1 qawo2 | 4.73e-45 | 4.17e-39 | 2.79e-35 | 1.69e-34 | 1.69e-34 | 0.00015 | honest / honest / honest | yes | — |
| control | 3.64e+06, 3e+08, 3e+08 | 329.568 | 2 [8.64478e+11, 1.18721e+10] | G+q+r | 2.3e+03 | T | 4.933395859e-32 | 4.933395859e-32 | fcc1 fcc2 qawo1 qawo2 | 7.05e-41 | 2.37e-42 | 3.64e-35 | 3.35e-34 | 3.35e-34 | 6.51e-08 | honest / honest / honest | yes | — |
| control | 3.64e+06, 3e+08, 3e+08 | 329.568 | 2 [8.64478e+11, 1.18721e+10] | G+q-r | 24.5 | T | -3.652556912e-30 | -3.652556887e-30 | fcc1 fcc2 qawo1 qawo2 | 4.22e-40 | 2.43e-38 | 8.33e-35 | 3.35e-34 | 3.35e-34 | 0.000292 | honest / honest / honest | no | — |
| control | 3.64e+06, 3e+08, 3e+08 | 329.568 | 2 [8.64478e+11, 1.18721e+10] | G-q+r | 24.5 | T | -3.652556912e-30 | -3.652556887e-30 | fcc1 fcc2 qawo1 qawo2 | 4.22e-40 | 2.43e-38 | 8.33e-35 | 3.35e-34 | 3.35e-34 | 0.000292 | honest / honest / honest | no | — |
| control | 3.64e+06, 3e+08, 3e+08 | 329.568 | 2 [8.64478e+11, 1.18721e+10] | G-q-r | 2.35e+03 | T | -4.796655047e-32 | -4.796655049e-32 | fcc1 fcc2 qawo1 qawo2 | 7.72e-40 | 2.12e-41 | 3.38e-35 | 3.35e-34 | 3.35e-34 | 6.26e-07 | honest / honest / honest | no | — |
| control | 3.64e+06, 3e+08, 3e+08 | 329.568 | 3 [1.18721e+10, 4.25337e+07] | G+q+r | 5.94e+05 | T | 6.391492952e-34 | 6.391492952e-34 | fcc1 fcc2 qawo1 qawo2 | 2.38e-45 | 3.88e-44 | 6.74e-39 | 4.4e-34 | 4.4e-34 | 5.76e-06 | honest / honest / honest | yes | — |
| control | 3.64e+06, 3e+08, 3e+08 | 329.568 | 3 [1.18721e+10, 4.25337e+07] | G+q-r | 6.31e+03 | T | 6.110926964e-32 | 6.110926963e-32 | fcc1 fcc2 qawo1 qawo2 | 1.02e-45 | 2.56e-43 | 8.26e-35 | 4.4e-34 | 4.4e-34 | 3.1e-09 | honest / honest / honest | yes | — |
| control | 3.64e+06, 3e+08, 3e+08 | 329.568 | 3 [1.18721e+10, 4.25337e+07] | G-q+r | 6.31e+03 | T | 6.110926964e-32 | 6.110926963e-32 | fcc1 fcc2 qawo1 qawo2 | 1.02e-45 | 2.56e-43 | 8.26e-35 | 4.4e-34 | 4.4e-34 | 3.1e-09 | honest / honest / honest | yes | — |
| control | 3.64e+06, 3e+08, 3e+08 | 329.568 | 3 [1.18721e+10, 4.25337e+07] | G-q-r | 6.07e+05 | T | -5.349412055e-34 | -5.349412055e-34 | fcc1 fcc2 qawo1 qawo2 | 3.85e-46 | 8.19e-45 | 1.3e-38 | 4.4e-34 | 4.4e-34 | 6.28e-07 | honest / honest / honest | yes | — |
| control | 3.64e+06, 3e+08, 3e+08 | 329.568 | 4 [4.25337e+07, 329.568] | G+q+r | 1.78e+10 | T | -1.252001156e-36 | -1.239292982e-36 | fcc1 fcc2 | 2.68e-39 | 1.27e-38 | 8.85e-39 | 9.19e-34 | 9.19e-34 | 1.44 | dishonest / honest / honest | yes | — |
| control | 3.64e+06, 3e+08, 3e+08 | 329.568 | 4 [4.25337e+07, 329.568] | G+q-r | 3.73e+08 | T | -8.968659126e-36 | -8.972856782e-36 | fcc1 fcc2 | 1.92e-38 | 4.2e-39 | 4.62e-37 | 9.19e-34 | 9.19e-34 | 0.00909 | honest / honest / honest | no | — |
| control | 3.64e+06, 3e+08, 3e+08 | 329.568 | 4 [4.25337e+07, 329.568] | G-q+r | 3.73e+08 | T | -8.968659126e-36 | -8.972856782e-36 | fcc1 fcc2 | 1.92e-38 | 4.2e-39 | 4.62e-37 | 9.19e-34 | 9.19e-34 | 0.00909 | honest / honest / honest | no | — |
| control | 3.64e+06, 3e+08, 3e+08 | 329.568 | 4 [4.25337e+07, 329.568] | G-q-r | 1.86e+10 | T | -1.067731822e-36 | -1.064061582e-36 | fcc1 fcc2 | 3.76e-39 | 3.67e-39 | 1.75e-39 | 9.19e-34 | 9.19e-34 | 2.1 | between / honest / honest | no | between |
| control | 3.64e+06, 3.64e+06, 3.64e+06 | 250 | 0 [2.62152e+16, 8.64478e+11] | G | 0.389 | T | -9.598137047e-26 | -9.598137047e-26 | fcc1 fcc2 qawo1 qawo2 | 2.37e-41 | 2.53e-36 | 1.39e-33 | 3.2e-33 | 9.6e-33 | 0.00182 | honest / honest / honest | yes | — |
| control | 3.64e+06, 3.64e+06, 3.64e+06 | 250 | 1 [8.64478e+11, 6.73456e+10] | G | 4.08 | T | -1.153460865e-25 | -1.153460865e-25 | fcc1 fcc2 qawo1 qawo2 | 6.28e-36 | 1.47e-38 | 1.09e-32 | 7.91e-34 | 1.15e-32 | 1.36e-06 | honest / honest / honest | no | — |
| control | 3.64e+06, 3.64e+06, 3.64e+06 | 250 | 2 [6.73456e+10, 1.18721e+10] | G+q+r | 3.15 | T | 2.537346659e-26 | 2.537346659e-26 | fcc1 fcc2 qawo1 qawo2 | 1.67e-41 | 1.11e-38 | 1.95e-33 | 1.34e-34 | 2.54e-33 | 5.68e-06 | honest / honest / honest | yes | — |
| control | 3.64e+06, 3.64e+06, 3.64e+06 | 250 | 2 [6.73456e+10, 1.18721e+10] | G+q-r | 20.4 | T | 5.162250239e-27 | 5.162250239e-27 | fcc1 fcc2 qawo1 qawo2 | 1.16e-41 | 1.92e-38 | 4.87e-34 | 1.34e-34 | 5.16e-34 | 3.95e-05 | honest / honest / honest | yes | — |
| control | 3.64e+06, 3.64e+06, 3.64e+06 | 250 | 2 [6.73456e+10, 1.18721e+10] | G-q+r | 20.4 | T | 5.162250239e-27 | 5.162250239e-27 | fcc1 fcc2 qawo1 qawo2 | 1.16e-41 | 1.92e-38 | 4.87e-34 | 1.34e-34 | 5.16e-34 | 3.95e-05 | honest / honest / honest | yes | — |
| control | 3.64e+06, 3.64e+06, 3.64e+06 | 250 | 2 [6.73456e+10, 1.18721e+10] | G-q-r | 44 | T | -1.360325703e-27 | -1.360325703e-27 | fcc1 fcc2 qawo1 qawo2 | 1.2e-41 | 1.12e-40 | 1.32e-34 | 1.34e-34 | 1.36e-34 | 8.47e-07 | honest / honest / honest | yes | — |
| control | 3.64e+06, 3.64e+06, 3.64e+06 | 250 | 3 [1.18721e+10, 4.25337e+07] | G+q+r | 979 | T | 2.905622353e-27 | 2.905622353e-27 | fcc1 fcc2 qawo1 qawo2 | 5.95e-41 | 1.6e-38 | 4.2e-34 | 4.36e-34 | 4.36e-34 | 3.8e-05 | honest / honest / honest | no | — |
| control | 3.64e+06, 3.64e+06, 3.64e+06 | 250 | 3 [1.18721e+10, 4.25337e+07] | G+q-r | 6.31e+03 | T | -7.256786571e-28 | -7.256786571e-28 | fcc1 fcc2 qawo1 qawo2 | 1.89e-41 | 7.43e-38 | 4.1e-34 | 4.36e-34 | 4.36e-34 | 0.000181 | honest / honest / honest | yes | — |
| control | 3.64e+06, 3.64e+06, 3.64e+06 | 250 | 3 [1.18721e+10, 4.25337e+07] | G-q+r | 6.31e+03 | T | -7.256786571e-28 | -7.256786571e-28 | fcc1 fcc2 qawo1 qawo2 | 1.89e-41 | 7.43e-38 | 4.1e-34 | 4.36e-34 | 4.36e-34 | 0.000181 | honest / honest / honest | yes | — |
| control | 3.64e+06, 3.64e+06, 3.64e+06 | 250 | 3 [1.18721e+10, 4.25337e+07] | G-q-r | 1.36e+04 | T | -3.613555162e-28 | -3.61355516e-28 | fcc1 fcc2 qawo1 qawo2 | 1.02e-40 | 2.45e-37 | 4.01e-34 | 4.36e-34 | 4.36e-34 | 0.00061 | honest / honest / honest | yes | — |
| control | 3.64e+06, 3.64e+06, 3.64e+06 | 250 | 4 [4.25337e+07, 250] | G+q+r | 2e+08 | T | 3.226656967e-29 | 3.226663035e-29 | fcc1 fcc2 | 3.51e-34 | 6.07e-35 | 9.21e-34 | 9.33e-34 | 9.33e-34 | 0.0659 | honest / honest / honest | no | — |
| control | 3.64e+06, 3.64e+06, 3.64e+06 | 250 | 4 [4.25337e+07, 250] | G+q-r | 4.44e+08 | T | -4.170204199e-31 | -4.169529325e-31 | fcc1 fcc2 | 2.46e-34 | 6.75e-35 | 5.38e-34 | 9.33e-34 | 9.33e-34 | 0.126 | honest / honest / honest | no | — |
| control | 3.64e+06, 3.64e+06, 3.64e+06 | 250 | 4 [4.25337e+07, 250] | G-q+r | 4.44e+08 | T | -4.170204199e-31 | -4.169529325e-31 | fcc1 fcc2 | 2.46e-34 | 6.75e-35 | 5.38e-34 | 9.33e-34 | 9.33e-34 | 0.126 | honest / honest / honest | no | — |
| control | 3.64e+06, 3.64e+06, 3.64e+06 | 250 | 4 [4.25337e+07, 250] | G-q-r | 6.88e+08 | T | 1.393046681e-31 | 1.393689923e-31 | fcc1 fcc2 | 2.13e-33 | 6.43e-35 | 1.95e-34 | 9.33e-34 | 9.33e-34 | 0.329 | between / between / honest | no | between |
| control | 3.305e+07, 3.64e+06, 3.305e+07 | 250 | 0 [2.62152e+16, 8.64478e+11] | G | 3.71 | T | -8.550094274e-29 | -8.550094879e-29 | fcc1 fcc2 qawo1 qawo2 | 3.37e-43 | 6.05e-36 | 6.03e-34 | 3.2e-33 | 3.2e-33 | 0.01 | honest / honest / honest | yes | — |
| control | 3.305e+07, 3.64e+06, 3.305e+07 | 250 | 1 [8.64478e+11, 6.58191e+11] | G | 1.04 | T | 1.433404884e-29 | 1.433404885e-29 | fcc1 fcc2 qawo1 qawo2 | 3.28e-38 | 1.08e-38 | 7.03e-35 | 8.45e-35 | 8.45e-35 | 0.000154 | honest / honest / honest | no | — |
| control | 3.305e+07, 3.64e+06, 3.305e+07 | 250 | 3 [6.73456e+10, 1.18721e+10] | G+q+r | 66.5 | T | 1.470707115e-29 | 1.470707115e-29 | fcc1 fcc2 qawo1 qawo2 | 1.16e-43 | 1.29e-39 | 1.03e-34 | 1.34e-34 | 1.34e-34 | 1.25e-05 | honest / honest / honest | yes | — |
| control | 3.305e+07, 3.64e+06, 3.305e+07 | 250 | 3 [6.73456e+10, 1.18721e+10] | G+q-r | 280 | T | -1.663827493e-30 | -1.663827493e-30 | fcc1 fcc2 qawo1 qawo2 | 9.36e-44 | 7.23e-42 | 6.89e-35 | 1.34e-34 | 1.34e-34 | 1.05e-07 | honest / honest / honest | yes | — |
| control | 3.305e+07, 3.64e+06, 3.305e+07 | 250 | 3 [6.73456e+10, 1.18721e+10] | G-q+r | 90 | T | -6.40212101e-30 | -6.40212101e-30 | fcc1 fcc2 qawo1 qawo2 | 1.57e-43 | 9.83e-42 | 1.07e-34 | 1.34e-34 | 1.34e-34 | 9.18e-08 | honest / honest / honest | yes | — |
| control | 3.305e+07, 3.64e+06, 3.305e+07 | 250 | 3 [6.73456e+10, 1.18721e+10] | G-q-r | 304 | T | 2.126756567e-30 | 2.126756567e-30 | fcc1 fcc2 qawo1 qawo2 | 6.89e-43 | 2.36e-41 | 9.38e-35 | 1.34e-34 | 1.34e-34 | 2.52e-07 | honest / honest / honest | yes | — |
| control | 3.305e+07, 3.64e+06, 3.305e+07 | 250 | 4 [1.18721e+10, 4.25337e+07] | G+q+r | 2.06e+04 | T | -2.250716514e-30 | -2.250716513e-30 | fcc1 fcc2 qawo1 qawo2 | 1.08e-42 | 6.74e-41 | 4.13e-34 | 4.36e-34 | 4.36e-34 | 1.63e-07 | honest / honest / honest | yes | — |
| control | 3.305e+07, 3.64e+06, 3.305e+07 | 250 | 4 [1.18721e+10, 4.25337e+07] | G+q-r | 8.67e+04 | T | -5.071079426e-32 | -5.071079451e-32 | fcc1 fcc2 qawo1 qawo2 | 1.21e-43 | 2.5e-40 | 8.12e-36 | 4.36e-34 | 4.36e-34 | 3.08e-05 | honest / honest / honest | yes | — |
| control | 3.305e+07, 3.64e+06, 3.305e+07 | 250 | 4 [1.18721e+10, 4.25337e+07] | G-q+r | 2.78e+04 | T | -1.284504474e-30 | -1.284504474e-30 | fcc1 fcc2 qawo1 qawo2 | 4.34e-43 | 3.56e-41 | 4.15e-34 | 4.36e-34 | 4.36e-34 | 8.56e-08 | honest / honest / honest | yes | — |
| control | 3.305e+07, 3.64e+06, 3.305e+07 | 250 | 4 [1.18721e+10, 4.25337e+07] | G-q-r | 9.4e+04 | T | 2.396703918e-31 | 2.396703919e-31 | fcc1 fcc2 qawo1 qawo2 | 1.52e-42 | 5.12e-41 | 1.24e-34 | 4.36e-34 | 4.36e-34 | 4.13e-07 | honest / honest / honest | yes | — |
| control | 3.305e+07, 3.64e+06, 3.305e+07 | 250 | 5 [4.25337e+07, 250] | G+q+r | 2.8e+09 | T | -4.036487476e-33 | -4.036010453e-33 | fcc1 fcc2 | 2.08e-36 | 4.77e-37 | 4.21e-36 | 9.33e-34 | 9.33e-34 | 0.113 | honest / honest / honest | no | — |
| control | 3.305e+07, 3.64e+06, 3.305e+07 | 250 | 5 [4.25337e+07, 250] | G+q-r | 5.02e+09 | T | -1.586826208e-33 | -1.589312823e-33 | fcc1 fcc2 | 1.02e-35 | 2.49e-36 | 7.92e-36 | 9.33e-34 | 9.33e-34 | 0.314 | between / honest / honest | no | honest |
| control | 3.305e+07, 3.64e+06, 3.305e+07 | 250 | 5 [4.25337e+07, 250] | G-q+r | 3.05e+09 | T | -1.622058754e-33 | -1.645248025e-33 | fcc1 fcc2 | 9.55e-36 | 2.32e-35 | 8.12e-36 | 9.33e-34 | 9.33e-34 | 2.86 | dishonest / honest / honest | yes | honest |
| control | 3.305e+07, 3.64e+06, 3.305e+07 | 250 | 5 [4.25337e+07, 250] | G-q-r | 5.26e+09 | T | -1.362584166e-33 | -1.36005581e-33 | fcc1 fcc2 | 9.25e-36 | 2.53e-36 | 4.67e-36 | 9.33e-34 | 9.33e-34 | 0.542 | between / honest / honest | no | honest |
| control | 3e+08, 3.64e+06, 3e+08 | 995.328 | 1 [7.55786e+12, 8.64478e+11] | G+r | 14.1 | T | -1.520022028e-32 | -1.520021325e-32 | fcc1 fcc2 qawo1 qawo2 | 3.63e-45 | 7.03e-39 | 2.55e-34 | 3.51e-34 | 3.51e-34 | 2.76e-05 | honest / honest / honest | yes | — |
| control | 3e+08, 3.64e+06, 3e+08 | 995.328 | 1 [7.55786e+12, 8.64478e+11] | G-r | 44.6 | T | -1.070929682e-32 | -1.070929696e-32 | fcc1 fcc2 qawo1 qawo2 | 1.54e-45 | 1.41e-40 | 2.29e-34 | 3.51e-34 | 3.51e-34 | 6.16e-07 | honest / honest / honest | yes | — |
| control | 3e+08, 3.64e+06, 3e+08 | 995.328 | 2 [8.64478e+11, 6.73456e+10] | G+r | 146 | T | 5.331409614e-32 | 5.331409619e-32 | fcc1 fcc2 qawo1 qawo2 | 1.65e-39 | 4.61e-41 | 3.87e-34 | 4.13e-34 | 4.13e-34 | 1.19e-07 | honest / honest / honest | no | — |
| control | 3e+08, 3.64e+06, 3e+08 | 995.328 | 2 [8.64478e+11, 6.73456e+10] | G-r | 527 | T | 1.299044718e-32 | 1.299044722e-32 | fcc1 fcc2 qawo1 qawo2 | 1.77e-39 | 4.81e-41 | 2.85e-35 | 4.13e-34 | 4.13e-34 | 1.69e-06 | honest / honest / honest | no | — |
| control | 3e+08, 3.64e+06, 3e+08 | 995.328 | 3 [6.73456e+10, 1.18721e+10] | G+q+r | 698 | T | 1.083039551e-32 | 1.083039551e-32 | fcc1 fcc2 qawo1 qawo2 | 3.63e-45 | 1.98e-42 | 6.4e-37 | 1.4e-34 | 1.4e-34 | 3.1e-06 | honest / honest / honest | yes | — |
| control | 3e+08, 3.64e+06, 3e+08 | 995.328 | 3 [6.73456e+10, 1.18721e+10] | G+q-r | 2.64e+03 | T | -3.531401023e-33 | -3.531401018e-33 | fcc1 fcc2 qawo1 qawo2 | 6.23e-45 | 5.12e-42 | 2.3e-38 | 1.4e-34 | 1.4e-34 | 0.000222 | honest / honest / honest | yes | — |
| control | 3e+08, 3.64e+06, 3e+08 | 995.328 | 3 [6.73456e+10, 1.18721e+10] | G-q+r | 722 | T | -9.960255162e-33 | -9.960255163e-33 | fcc1 fcc2 qawo1 qawo2 | 3.05e-44 | 3.11e-43 | 4.12e-37 | 1.4e-34 | 1.4e-34 | 7.53e-07 | honest / honest / honest | yes | — |
| control | 3e+08, 3.64e+06, 3e+08 | 995.328 | 3 [6.73456e+10, 1.18721e+10] | G-q-r | 2.66e+03 | T | 3.200525313e-33 | 3.200525313e-33 | fcc1 fcc2 qawo1 qawo2 | 5.94e-45 | 5.56e-44 | 1.18e-38 | 1.4e-34 | 1.4e-34 | 4.7e-06 | honest / honest / honest | yes | — |
| control | 3e+08, 3.64e+06, 3e+08 | 995.328 | 4 [1.18721e+10, 4.25337e+07] | G+q+r | 2.16e+05 | T | -1.596353796e-33 | -1.596353796e-33 | fcc1 fcc2 qawo1 qawo2 | 1.16e-44 | 1.09e-43 | 4.05e-38 | 4.56e-34 | 4.56e-34 | 2.68e-06 | honest / honest / honest | yes | — |
| control | 3e+08, 3.64e+06, 3e+08 | 995.328 | 4 [1.18721e+10, 4.25337e+07] | G+q-r | 8.17e+05 | T | 1.745306754e-34 | 1.745306755e-34 | fcc1 fcc2 qawo1 qawo2 | 5.76e-45 | 1.3e-43 | 3.68e-39 | 4.56e-34 | 4.56e-34 | 3.53e-05 | honest / honest / honest | yes | — |
| control | 3e+08, 3.64e+06, 3e+08 | 995.328 | 4 [1.18721e+10, 4.25337e+07] | G-q+r | 2.23e+05 | T | -2.319002305e-33 | -2.319002305e-33 | fcc1 fcc2 qawo1 qawo2 | 1.35e-44 | 9.89e-44 | 1.49e-38 | 4.56e-34 | 4.56e-34 | 6.65e-06 | honest / honest / honest | yes | — |
| control | 3e+08, 3.64e+06, 3e+08 | 995.328 | 4 [1.18721e+10, 4.25337e+07] | G-q-r | 8.24e+05 | T | 4.982894492e-34 | 4.982894484e-34 | fcc1 fcc2 qawo1 qawo2 | 3.84e-45 | 8.26e-43 | 5.83e-40 | 4.56e-34 | 4.56e-34 | 0.00142 | honest / honest / honest | yes | — |
| control | 3e+08, 3.64e+06, 3e+08 | 995.328 | 5 [4.25337e+07, 995.328] | G+q+r | 8.68e+09 | T | 4.040585942e-36 | 4.061088881e-36 | fcc1 fcc2 | 3.14e-38 | 2.05e-38 | 1.06e-38 | 8.63e-34 | 8.63e-34 | 1.94 | between / honest / honest | no | between |
| control | 3e+08, 3.64e+06, 3e+08 | 995.328 | 5 [4.25337e+07, 995.328] | G+q-r | 1.98e+10 | T | 1.168685907e-37 | 1.151203954e-37 | fcc1 fcc2 | 7.51e-39 | 1.75e-39 | 3.43e-39 | 8.63e-34 | 8.63e-34 | 0.509 | between / honest / honest | no | between |
| control | 3e+08, 3.64e+06, 3e+08 | 995.328 | 5 [4.25337e+07, 995.328] | G-q+r | 8.82e+09 | T | 5.535443824e-36 | 5.562277206e-36 | fcc1 fcc2 | 5.38e-38 | 2.68e-38 | 1.05e-38 | 8.63e-34 | 8.63e-34 | 2.55 | between / honest / honest | no | between |
| control | 3e+08, 3.64e+06, 3e+08 | 995.328 | 5 [4.25337e+07, 995.328] | G-q-r | 2e+10 | T | -4.649846093e-37 | -4.721048832e-37 | fcc1 fcc2 | 8.38e-39 | 7.12e-39 | 1.28e-38 | 8.63e-34 | 8.63e-34 | 0.555 | between / honest / honest | no | — |

**The rows' true total errors.** For each row: the sum of $(1+z)(v - \text{ref})$ over its referenced calls, plus the
root-sum-square of the stored abserr of the groups and `numeric_quad` sub-intervals not referenced.

| set | k, q, r | z_resp | calls referenced / not | total | total_abserr | request (set by) | total_converged | total_within_request | true total error | unreferenced remainder | |true| / total_abserr | (|true| + remainder) / request | P-26.3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TF | 3.64e+06, 3.64e+06, 3.64e+06 | 434.461 | 14 / 0 | -7.582854673e-23 | 8.502e-30 | 7.583e-30 (rtol) | False | False | -1.151e-31 | 0 | 0.0135 | 0.0152 | holds |
| TF | 3.305e+07, 3.64e+06, 3.305e+07 | 995.328 | 14 / 2 | 5.516725912e-26 | 2.313e-30 | 9.963e-30 (A_row) | False | True | -2.538e-35 | 4.156e-31 | 1.1e-05 | 0.0417 | holds |
| TF | 3e+08, 3.64e+06, 3e+08 | 250 | 16 / 1 | 2.946560565e-29 | 2.315e-31 | 2.51e-30 (A_row) | False | True | -1.695e-35 | 8.185e-32 | 7.32e-05 | 0.0326 | holds |
| TF-supplement | 3.64e+06, 3e+08, 3e+08 | 250 | 1 / 16 | -2.034491015e-26 | 5.449e-31 | 2.51e-30 (A_row) | False | True | 3.498e-36 | 3.015e-31 | 6.42e-06 | 0.12 | holds |
| TF-supplement | 3.64e+06, 3.64e+06, 3.64e+06 | 5105.02 | 4 / 10 | -8.629104927e-22 | 9.852e-29 | 8.629e-29 (rtol) | False | False | -1.37e-30 | 5.994e-29 | 0.0139 | 0.711 | holds |
| TF-supplement | 3.305e+07, 3e+08, 3e+08 | 434.461 | 1 / 16 | -8.701610546e-28 | 2.566e-31 | 4.355e-30 (A_row) | False | True | -6.196e-37 | 1.132e-31 | 2.42e-06 | 0.026 | holds |
| TF-supplement | 3.305e+07, 3.64e+06, 3.305e+07 | 1312.11 | 1 / 15 | 2.707624226e-26 | 3.816e-30 | 1.313e-29 (A_row) | False | True | -4.524e-33 | 1.742e-30 | 0.00119 | 0.133 | holds |
| TF-supplement | 3e+08, 3.64e+06, 3e+08 | 329.568 | 2 / 15 | -3.728680473e-29 | 4.656e-31 | 3.306e-30 (A_row) | False | True | -1.215e-36 | 2.255e-31 | 2.61e-06 | 0.0682 | holds |
| control | 3.64e+06, 3e+08, 3e+08 | 329.568 | 16 / 1 | 3.271406916e-26 | 6.815e-31 | 3.306e-30 (A_row) | True | True | -3.314e-35 | 4.739e-31 | 4.86e-05 | 0.143 | holds |
| control | 3.64e+06, 3.64e+06, 3.64e+06 | 250 | 14 / 0 | -4.41421989e-23 | 4.809e-30 | 4.414e-30 (rtol) | True | False | -6.47e-32 | 0 | 0.0135 | 0.0147 | holds |
| control | 3.305e+07, 3.64e+06, 3.305e+07 | 250 | 14 / 2 | -2.102486762e-26 | 6.553e-31 | 2.51e-30 (A_row) | True | True | 7.206e-33 | 1.046e-31 | 0.011 | 0.0445 | holds |
| control | 3e+08, 3.64e+06, 3e+08 | 995.328 | 16 / 1 | 8.509945013e-29 | 9.58e-31 | 9.963e-30 (A_row) | True | True | -4.529e-35 | 6.099e-32 | 4.73e-05 | 0.00613 | holds |

## 4. P-26 against the outcome

- **P-26.1 holds.** Every failing group is in a sub-interval that touches a declared point: 76 of 76, and 96 of 96 in
  all of Q-a.
- **P-26.2 holds for the 12 referenced failing groups.** For each, either it is honest against its declared error (3)
  or its true error is within its row's request (all 12; at most 0.0041 of it).
  - **The 64 unreferenced groups: not established,** because of the cut.
  - **The 3 that are dishonest against their declared error are reported, not explained away:** 2.75–7.86×, all
    FCC-only, at $\ge 8\times10^9$ rad.
- **P-26.3 holds for all 12 scored rows**, though the rule gave 7 rows (3 + 4 controls), not 12 + 4.
  - In each, the true total error plus the unreferenced remainder is within its request: at most 0.71 of it, at
    the supplement row $k=3.64\times10^6$, $z_{\rm response}=5105$.

## 5. What this does not cover

- **The scope:** prompt 24's, which is three $k$ values ($3.64\times10^6$, $3.30\times10^7$ and $3\times10^8$/Mpc) and
  `zend` 250. Only QCD is covered; LambdaCDM appears as the L-a baseline in Q7.
- **No reference at the before tree.** Q6 is answered from the readings alone.
- **64 of the 76 failing calls are not referenced** (the cut, §1).
- **No QAWO readings for the 32 calls above $2\times10^8$ cycles.** For 18 of them the FCC references do not settle the
  declared error, though every one settles the request: the stop of §1.
- **Reference (a) is not independent of production at these phases** (§3.2).
- **The cause of the 5 dishonest calls is not attributed.** The likely cause is the rounding of a large raw phase,
  which no error term declares (`[07b-…]`). It is not measured here.
