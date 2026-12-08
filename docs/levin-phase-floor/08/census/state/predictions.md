# levin-phase-floor 08, Part C: the census's predictions (README §5 rule 3)

# levin-phase-floor 08: section 6's predictions, fixed before the census
# written 2026-12-02T16:02:55Z on mps026298.phys.susx.ac.uk
# script write_predictions_08.py sha256 12ffc23c21d1f62cc56c4b3e4dff46b58200c19fa12039b82381b05bc25f8bb7
# tree h: /Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43 HEAD 2fe8c438e754b73642c482762c6b0c369f0c2a59 (status --short: empty)
# main checkout: /Users/ds283/Documents/Code/SecondaryGWKit HEAD 28ebaf0743e0555fb2c4512ce714884005a60eff (status --short: empty)
# input /Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43/prompts/levin-phase-floor/08-trust-blind-spot-and-g3-fact-finding.md sha256 6c1e328790af2adf91a7bc9b97333864852e72b5ad97b696527b0cec9f309f2a
# input /Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43/prompts/levin-phase-floor/07d-six-pi-gate-and-cc-estimate.md sha256 e42297e83e33a0d43c60a83363f989850fa04a4dbf49dde27eed4803324c6075

Parts 1–6 are the prompts' text, copied unchanged by line range (1–4 from 08's prompt; 5–6 from 07d's, for reference, since X2–X3 and X5–X7 are "as 07d's"); parts 7 and 8 are this agent's.

## 1. 08 §6, the predictions and the descriptive item

(`prompts/levin-phase-floor/08-trust-blind-spot-and-g3-fact-finding.md` lines 499–509, at h `2fe8c438`, copied unchanged between the two marker lines.)

<!-- begin verbatim -->
**Predictions, fixed before the run,** copied unchanged into `state/predictions.md` with §9's additions:
- **X1 — nothing else moves.** Every call in which the fix does not act equals 07d's call bit for bit in value,
  abserr, `converged`, `num_regions` and maximum depth; every row all of whose calls are such equals 07d's totals.
- **X2–X3, X5–X7:** as 07d's Z2–Z3 and Z5–Z7.
- **X4 — honest where it is referenced:** every referenced call of §2.1, (Rb) and the carriers included, scored from
  the census by 07's rule, honest or unconverged.
- **X8 — the code is the chosen variant:** every census call Part A replayed equals the variant's replay record.
- **X9 — the blind spot under the fix:** §2.2's count re-taken on this census; every trusted Levin leaf of the kind
  the fix addresses is refused, re-declared or bounded as §9 states.

**Descriptive, not scored:** as 07d's, against 07d's census; and where the fix acts, by knot band.
<!-- end verbatim -->

## 2. 08 §9.3.4, the additions to §5's and §6's predictions

(`prompts/levin-phase-floor/08-trust-blind-spot-and-g3-fact-finding.md` lines 746–772, at h `2fe8c438`, copied unchanged between the two marker lines.)

<!-- begin verbatim -->
#### 9.3.4 Additions to §5's and §6's predictions

- **X1** counts a call untouched if `num_knot_checks` is 0, and compares value, abserr, `converged`, `num_regions` and
  the maximum depth. On Part A″'s 4,294 replays, 2,970 are untouched, and each equals 07d's code in those and in every
  returned leaf it has (§1.3). 1,324 are touched; 354 of them equal 07d's code at call level, their leaves not.
- **X4.** Every referenced call of §2.1 is predicted honest or unconverged, as in VKDH5's replays: 492 honest and 1
  unconverged (the regression call unconverged at 07d's code too) of 493 scored, and the 82 referenced newly knotted
  analytic calls honest. The carriers' ratios under VKDH5: R2-28 0.000132 and 0.000133 (1.10 at 07d's code);
  `R:a:W2-0-12977-5` 0.00033 and 0.00215; refs7's seven at both rtols $9.9\times10^{-7}$–0.00072; (Rb)'s
  `h-1e-*-2-21710` #3 $6.4\times10^{-5}$ (1.10 at 07d's code).
- **X8 — the code is VKDH5.** Every census call among Part A″'s 4,294 VKDH5 replay records
  (`measurement-add/KEPT_REPLAYS_ON_MAC_STUDIO/VKDH5.txt`) equals its record bit for bit in value, abserr,
  `converged`, `num_regions` and maximum depth, and in the counts by §1.4's mapping (`num_knot_checks` to
  `num_08_checks`, `num_knot_values` to `num_08_value_changed`, `num_knot_solves` to `num_08_extra_solves`). A
  record whose rtol override no census call has is not scored. **Holds** if all do.
- **X9 — the blind spot under the fix.** §2.2's count re-taken on the census, with the knots `QuadSourceIntegral`
  supplied: every returned trusted Levin leaf that spans one or more knots declares $D + |K - Q|$; it has value kind
  `"knots"` if it spans five or more, and `"quarters"` if it spans 1–4. **Holds** if so. Reported by knot band, kind
  and $V/\pi$ band, with the sine-component calls apart. A census call given no list (`knots_supplied` false) is
  listed: none is predicted.
- **§5, R34 against R33.** Outside `QuadSourceIntegral` nothing moves (no provider changes). Inside it, a row may move
  only if one of its calls has `num_knot_checks` above 0; every other row equals R33's. S3 is scored as written; a row
  past its bound is reported with its calls' `num_knot_checks`.
- **Descriptive, added:** `num_knot_checks`, `num_knot_values` and `num_knot_solves` by kind, knot band, $V/\pi$ band
  and rtol; the share of each call's abserr the re-solved leaves declare; `converged` changes against 07d's in each
  direction, with the calls listed (none predicted: none on the 4,294); values moved past the sum of the two codes'
  abserrs, listed for references (orchestrator note §0.1).
<!-- end verbatim -->

## 3. 08 §9.4, two rulings for Part C (the reversed span, X10, X0 with the check on)

(`prompts/levin-phase-floor/08-trust-blind-spot-and-g3-fact-finding.md` lines 807–830, at h `2fe8c438`, copied unchanged between the two marker lines.)

<!-- begin verbatim -->
### 9.4 At Part B's landing, 2026-12-02: two rulings for Part C

Part B's code is `51ed6f69`, reviewed under the orchestrator note's §B and pushed on the user's word
(`docs/levin-phase-floor/08/code/orchestrator_check/`). Two of its findings were put to the user.

**K on a reversed span: the code negates it.** VKDH5 sums the knot intervals of the leaf's ordered span. On a leaf with
$a > b$ that sum is $\int_\ell^h = -\int_a^b$, so the variant declares about $2|Q|$ and, at five or more knots,
returns the wrong sign. Part B's code negates $K$ there (its deviation 2). No call that passes knots has a reversed
span: `QuadSourceIntegral`'s spans ascend, and LiouvilleGreen passes no knots. On every ascending span the code equals
VKDH5 bit for bit, so X8 is unaffected. The user: *"Keep the negation"*. §1.1 item 2 is read with it. **X9 adds:** a
census call given knots whose span is reversed is listed; none is predicted.

**Every census call's knot list is checked against the readers'.** `QuadSourceIntegral` reads the knots through
attributes the objects keep private (`_spline`, `_leading`, `_friction_F`, `_corrections`), as the readers do. An
object of another shape contributes no knots, silently (Part B's deviation 4 and observation 2). The review calls,
test (e) and X8 check lists only on calls Part A″ replayed. The user: *"add the check"*. So:
- **X10 — the knots supplied are the readers'.** On every census call that `QuadSourceIntegral` gives knots, the
  harness reads the readers' list from the same call's integrand (the interior edges of
  `tools.filon_reference.production_edges` for a group call; Part A″'s `knots_add.call_knots` for a three-Bessel
  call, every component) and compares it with the list passed, value for value by hex. It records each call's list
  length and SHA-256 (of the JSON of the hex list, separators `,` and `:`, as Part A″'s `knots_lists_add.json`).
  **Holds** if every call's lists are equal. A call where they differ is a stop before anything else is scored, as
  X8 is.
- **X0** projects the census with the check on. Part A″ read 4,294 calls' lists in 7 s.
<!-- end verbatim -->

## 4. 08 §8, Part C's stops (for reference; not predictions)

(`prompts/levin-phase-floor/08-trust-blind-spot-and-g3-fact-finding.md` lines 528–529, at h `2fe8c438`, copied unchanged between the two marker lines.)

<!-- begin verbatim -->
- **In Part C:** S0′ failing; the projection beyond 48 hours; a call X1 says is untouched differing from 07d's, or X8
  failing, before anything else is scored; a lock held; X10 failing, before anything else is scored (§9.4).
<!-- end verbatim -->

## 5. 07d §6, Z1-Z8 and the descriptive items (for reference: 08's X2-X3 and X5-X7 are "as 07d's")

(`prompts/levin-phase-floor/07d-six-pi-gate-and-cc-estimate.md` lines 736–761, at h `2fe8c438`, copied unchanged between the two marker lines.)

<!-- begin verbatim -->
**Predictions, fixed before the run** (README §5 rule 3), copied unchanged into `state/predictions.md`
with §9's additions:
- **Z1 — nothing else moves.** Every call in which the change does not act (§9 names the counts) equals
  07c's call bit for bit in value, abserr, `converged`, `num_regions` and maximum depth. Every row all of
  whose calls are such equals 07c's in `total` and `total_abserr`. **Holds** if true at both rtols.
- **Z2 — no Levin leaf is returned across a stationary point** (07a's W2).
- **Z3 — every phase with something to locate is located** (07a's W3), at the threshold Rule A reads.
- **Z4 — honest where it is referenced.** Every call referenced in 07b (U4's 190), in 07c's Part A (R4,
  R5 and R2-28) and in this prompt's Part A ((Rt) and (Ra)) is scored from the census against its
  reference by 07's rule. **Holds** if every one is honest or unconverged. R2-28 is reported against its
  own issue, as §9 predicts it.
- **Z5 — the gate is consistent, and the guard is a backstop** (07a's W5), at the new threshold.
- **Z6 — 06b's 24 are honest,** against $S_{10}$ by 06b's rule, or unconverged.
- **Z7 — the pairs:** $r_g$ over all 2,484 pairs. Every pair has $r_g \le 1$, or a member unconverged.
- **Z8 — the code is the chosen variant:** every census call Part A replayed equals the variant's replay
  record bit for bit in value, abserr, `converged`, regions and maximum depth.

**Descriptive, not scored:**
- where the change acts, by class, band, $k$ and rtol;
- regions whose route changed, in each direction;
- `converged` changes against 07c's and against 07b's, in each direction;
- rows at depth 20;
- the abserr ratio against 07c's;
- values moved past the sum of the two codes' abserrs (**the sum**, not each separately);
- window stops and chase stops against 07c's;
- regions and cost against 07c's.
<!-- end verbatim -->

## 6. 07d §9.4.5, the additions to 07d's predictions (for reference: Z5's threshold, Z6 and Z7)

(`prompts/levin-phase-floor/07d-six-pi-gate-and-cc-estimate.md` lines 1162–1199, at h `2fe8c438`, copied unchanged between the two marker lines.)

<!-- begin verbatim -->
#### 9.4.5 Additions to §5's and §6's predictions

- **Z1** counts a call untouched if `num_cc_solves` is 0. It compares value, abserr, `converged`,
  `num_regions` and the maximum depth. On Part A′'s 4,220 replays, 595 are untouched and every one is
  bit-identical to the tree.
- **Z4, on the user's ruling.** R2-28 is predicted converged and dishonest at 1.10 of its abserr at
  both rtols, as its census calls `c-1e-7-0-13757-5` and `c-1e-8-0-13757-5`. Its error is the
  blind spot's, which is 08's. **Z4 holds** if every other referenced call is honest or unconverged.
  `R:a:W2-0-12977-5` is predicted honest at 0.0498. R2-28 is reported with its ratio against
  `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`.
- **Z5** is scored at `CC_GATE_PHASE_VARIATION`. **Z3** is unchanged: Rule A reads no threshold.
- **Z6 and Z7 are predicted to hold.** No call Part A′ replayed is newly converged and dishonest under
  V93T10. The calls not replayed rest on that.
- **Z8 — the code is V93T10.** Every census call that Part A′ replayed under V93T10 (4,205 distinct
  calls; 4,220 records at both rtols) equals its replay record bit for bit in value, abserr,
  `converged`, regions and maximum depth. **Holds** if all do.
- **§5, R33 against R32.**
  - **Outside `QuadSourceIntegral`,** nothing moves (no provider changes).
  - **Inside it,** every row with a call that makes a Clenshaw–Curtis solve may move.
  - **S3** is scored as written. A row past its bound is reported with its calls' three counts.
- **Descriptive, added:**
  - the three counts by class, band, $k$ and rtol;
  - route changes in each direction (only Levin → Clenshaw–Curtis is possible);
  - `converged` changes against 07c's in each direction, with the calls listed;
  - chase stops, stopped leaves and their declarations, against 07c's;
  - window stops against 07c's.

**Part B's review** replays these calls from copies of their captures at the code commit, each equal
to V93T10's replay record in `float.hex`:

| call | why | value | abserr | regions | depth | converged |
|---|---|---|---|---|---|---|
| R2-28 (`c-1e-7-0-13757-5`) | the blind spot | `-0x1.654fbbd97572cp-96` | `0x1.1c6301b316e32p-122` | 92 | 12 | yes |
| `R:a:W2-0-12977-5` | route-changed; the call $12\pi$ broke | `-0x1.f3e1629c3c030p-80` | `0x1.d4c8e49cd7d44p-104` | 30 | 8 | yes |
| `d:h-1e-7-0-12851\|a20` | (Ra), route-changed | `0x1.a32bb1c43505ep-39` | `0x1.9e1a8b9a9eda6p-76` | 7 | 3 | yes |
| `d:h-1e-7-0-12661\|a11` | untouched, and equal to 07c's census | `0x1.e15ce4f5719b9p-46` | `0x1.4bd325169a900p-82` | 8 | 3 | yes |

The second and third are also scored against their references.
<!-- end verbatim -->


## 7. How each rule is read (this agent's readings, fixed here before the census; not the prompt's text)

Throughout: a census call is named by its unit `h-<rtol>-<shard>-<serial>`, its kind (group, in the unit's `calls`; or
analytic, in `other_calls`) and its index; 07d's census call is the one of the same name in
`levin-phase-floor-07d-census-20261125T131837` (checkpoint `529ed915…`). Floats are compared by `float.hex`; ratios are
computed in exact `Fraction`s from the hex values and the references' decimal strings. "Unconverged" is the call's
`converged` false. A unit not `done` in either census is listed and not compared. The census at h records on every call
the four counts (`num_knot_checks`, `num_knot_values`, `num_knot_solves`, `knots_supplied`), X10's record and X9's
summary (`knots_08`), and per returned region `knots_inside_08`, `knot_m_08`, `knot_K_08`, `knot_Q_08`, `knot_D_08`,
`knot_term_08`, with every knot check in the pickle (worker.py, "prompt 08"). The order at stop 3 (the dispatch): X10 on
every call, then X1's untouched calls, then X8; any failing is a stop before anything else is scored.

- **X10.** On every census call: the list passed to `adaptive_levin_sincos` (`kw["knots"]`) against the readers' list read
  from the same call's integrand by Part A″'s `knots_add.call_knots_add` (copied byte for byte, `b4c346d6…`; for a group
  call it returns `tools.filon_reference.production_edges`; for a three-Bessel call its every-component reading), each
  interior to the span, compared by hex, with each list's length and SHA-256. **Holds** if every call given knots has its
  two lists equal. A call given no list (`knots_supplied` false) is listed (none predicted); a call whose reader raised is
  listed and counts as not holding. **Stop** (§8, §9.4): any call where they differ, before anything else is scored.
- **X1.** A call is untouched iff `num_knot_checks` is 0 (§9.3.4), as its result returns it; a missing count is a fault,
  reported. Each untouched call is compared with 07d's call in value, abserr, `converged`, `num_regions` and `max_depth`.
  The row clause is read by calls (the dispatch): a row (one unit, one rtol) is untouched iff every one of its Levin calls,
  group and analytic, has `num_knot_checks` 0; each such row is compared with 07d's in `result.total` and
  `result.total_abserr` (hex). K0 at h had no such unit with a Levin call (3 K0 units have none), so the clause may be
  vacuous on Levin rows; the number is reported. **Holds** if every untouched call equals 07d's in all five at both rtols
  and every untouched row equals 07d's in both totals. Beside it, descriptive: each untouched call's whole record diffed
  against 07d's by category (compare_08.py mode `calls`; in K0 all 1,357 untouched calls were equal whole). **Stop**: any
  untouched call differing in the five, before anything else is scored.
- **X8.** The records are every file of Part A″'s `var/levin-phase-floor-08/measurement-add/out/replays/VKDH5/` (4,294,
  as listed with SHA-256 in `KEPT_REPLAYS_ON_MAC_STUDIO/VKDH5.txt`), each record's census call by Part A″'s (and Part A's)
  own mapping of its id, the mapping checked against the record's own census fields where it has them; a record whose
  rtol override no census call has, or that is not of a census call, is not scored and is listed with its reason. **Holds**
  if every scored record equals its census call here in value and abserr (hex), `converged`, `num_regions` and
  `max_depth`, and in the counts by §1.4's mapping (`num_knot_checks` = `num_08_checks`, `num_knot_values` =
  `num_08_value_changed`, `num_knot_solves` = `num_08_extra_solves`), and the census call's passed list has the SHA-256
  that `measurement-add/state/knots_lists_add.json` gives for the record's call (the dispatch). **Stop**: any failure,
  before anything else is scored.
- **X2, X3, X5** as 07d's census scored Z2, Z3 and Z5 (score_07d.py copied, changed only to read 08's census and 07d's
  as the before), Z5 at `CC_GATE_PHASE_VARIATION` ($10\pi$) on gated solves only, over the returned regions; the knot
  interval solves are made outside `_solve()` and make no region, so they enter none of the three (their routes are
  reported descriptively from the harness's 07a record, where it classes them "other").
- **X4.** Every referenced call of §2.1, scored from this census against its committed reference by 07's rule, with 07d's
  census as the other code (a call is scored if its reference's stated error is at most min(abserr)/100 over this
  census's and 07d's census's abserr for the call, otherwise reported and not scored; honest iff $|v - {\rm ref}| \le$
  abserr; unconverged here counts as "unconverged"). The sets: 07b's U4 (190); 07c Part A's R4, R5 and R2-28; 07d Part
  A's (Rt) and (Ra); the regression sets of 07d Part A′'s table 7; the carriers (R2-28 at both rtols,
  `R:a:W2-0-12977-5`, refs7's seven calls at both rtols with refs7's references); and 08 Part A's (Rb) on its committed
  readings. A call in several sets is scored once per set and counted once in the call total. **Holds** if every scored
  call is honest or unconverged. Reported beside it: §9.3.4's carrier ratios against those found, and the 82 newly knotted
  analytic referenced calls. No new reference is taken. Nothing is attributed.
- **X6.** 06b's 24 calls against $S_{10}$ by 06b's rule (scored if $|S_9 - S_{10}| \le$ abserr/100; honest iff
  $|v - S_{10}| \le$ abserr); **holds** if every one is honest or unconverged.
- **X7.** $r_g$ over 07's 2,484 pairs, 07d's xcheck copied with this census and 07d's census as the before; **holds** if
  every pair has $r_g \le 1$ or a member unconverged.
- **X9.** The population: every returned region of every census call with type Levin and `trusted` true whose span
  strictly contains at least one knot of its call's passed list (`knots_inside_08` ≥ 1). **Holds** if each such leaf was
  re-solved (`knot_m_08` equal to its `knots_inside_08`), declares $D + |K - Q|$ (its `declared_resolution` equal by hex
  to the instrument's D + |K − Q|, D = max(residual, δ₁)/(1 − r), each formed as the code forms it), and has value kind
  `"knots"` (its value equal to K) if it spans five or more knots and `"quarters"` (its value equal to Q) if 1–4.
  Reported by knot band (1–4, 5–19, 20–59, 60+), call kind (group; three-Bessel J calls, cosine component; three-Bessel Y
  calls, sine component, apart), rtol and $V/\pi$ band, $V$ read from the harness's 07a record of the leaf's own solve
  (matched by span). Listed apart, not in the population: re-solved leaves returned untrusted or floor-limited (K0 at h
  had 543, all floor-limited with `trusted` None and value kind "own"; each still declares $D + |K - Q|$); census calls
  given no list; calls given knots whose span is reversed (none predicted). §2.2's count re-taken is reported beside it.
- **`converged` changes are descriptive, never a stop** (the dispatch). Each direction listed against 07d's census; each
  newly unconverged call with its abserr against its request and its four counts. An unconverged call passes X4, X6 and
  X7.
- **The projection** (§6, §9.3.3, §9.4): from K0 at h with X10's check and X9's records on (their post-timed time
  `knots_08_s` counted in each unit's time); within 48 hours at its highest margin.
- **Descriptive** (§6 and §9.3.4), not scored: as 07d's against 07d's census (where the fix acts, by class, band, $k$ and
  rtol; `converged` changes; rows at depth 20; the abserr ratio, untouched and acted calls apart; values moved past **the
  sum** $|v_{08} - v_{07d}| > {\rm abserr}_{08} + {\rm abserr}_{07d}$ in exact arithmetic, never each separately; window
  and chase stops; regions and cost); the three counts by kind, knot band, $V/\pi$ band and rtol; the share of each
  call's abserr the re-solved leaves declare (the sum of their declared resolutions over the call's abserr); and the
  re-solved analytic leaves whose call's stored abserr is unchanged from 07d's (the rehearsal agent's proposed issue),
  shown at call level by each leaf's $D$ and $|K - Q|$, without attribution.

## 8. Gate X0 and the projection as they stood when this file was written

- **X0 (2)**: 100 of 100 K0 units at the parent equal to 07d's census (08's new keys set aside, none in 07d's records: 0); worker evidence all hold True (`out/k0/compare_x0b.json`).
- **X0 (3)** `h-1e-8-0-33853`: IDENTICAL with the instruments on and off; 21 Levin calls, 6 acted, 15 untouched (`out/x0c3/compare_instr.json`).
- **X0 (3)** `h-1e-8-1-14543`: IDENTICAL with the instruments on and off; 23 Levin calls, 5 acted, 18 untouched (`out/x0c3/compare_instr.json`).
- **X0 (4)** `h-1e-8-0-33853` run twice: IDENTICAL (`out/x0c4/compare_det.json`).
- **X10 on the K0 calls at h**: 2110 calls, 2110 given a list, 2110 equal to the readers' by hex, 0 differing, 0 reader errors, 0 reversed spans, 880 empty lists (`out/k0/k0_descriptive.json`).
- **`converged` against 07d's on the K0 calls**: 1 newly unconverged [['h-1e-8-0-34019', 'group', 1, ['0x1.79720fad1a6adp-107', '0x1.78a9ed6a1a6adp-107'], 34]], 0 newly converged (descriptive).
- **The projection**: central 132046 s, highest margin 148666 s, against the limit 172800 s; conditions factor (K0 at the parent over 07d's census) 0.9957 (`out/census_projection.json`).

