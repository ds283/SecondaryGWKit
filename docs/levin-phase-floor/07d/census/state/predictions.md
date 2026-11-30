# levin-phase-floor 07d, Part C: the census's predictions (README §5 rule 3)

# levin-phase-floor 07d: section 6's predictions, fixed before the census
# written 2026-11-25T10:30:34Z on mps026298.phys.susx.ac.uk
# script write_predictions_07d.py sha256 c3d4f39ff17d114e4a2e6a3078a1f4d7f5f2fc66a3050c6cea834a5f3fabb81a
# tree h: /Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7 HEAD 80804e750add041405155ffda31b1d5bb7fa4346 (status --short: empty)
# main checkout: /Users/ds283/Documents/Code/SecondaryGWKit HEAD 28ebaf0743e0555fb2c4512ce714884005a60eff (status --short: empty)
# input /Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7/prompts/levin-phase-floor/07d-six-pi-gate-and-cc-estimate.md sha256 e42297e83e33a0d43c60a83363f989850fa04a4dbf49dde27eed4803324c6075

Parts 1–4 are the prompt's text, copied unchanged by line range; parts 5 and 6 are this agent's.

## 1. Prompt §6, the predictions and the descriptive items

(`prompts/levin-phase-floor/07d-six-pi-gate-and-cc-estimate.md` lines 736–761, at h `80804e75`, copied unchanged between the two marker lines.)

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

## 2. Prompt §9.4.5, the additions to §5's and §6's predictions (with Part B's review table)

(`prompts/levin-phase-floor/07d-six-pi-gate-and-cc-estimate.md` lines 1162–1199, at h `80804e75`, copied unchanged between the two marker lines.)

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

## 3. Prompt §9.4.7, the stops added (for reference; not predictions)

(`prompts/levin-phase-floor/07d-six-pi-gate-and-cc-estimate.md` lines 1236–1240, at h `80804e75`, copied unchanged between the two marker lines.)

<!-- begin verbatim -->
#### 9.4.7 Stops added (into §8)

- **In Part B:** an output of the code differing from V93T10's replay record on a call the review
  replays.
- **In Part C:** Z8 failing, before anything else is scored.
<!-- end verbatim -->

## 4. Prompt §8, Part C's stops (for reference; not predictions)

(`prompts/levin-phase-floor/07d-six-pi-gate-and-cc-estimate.md` lines 782–786, at h `80804e75`, copied unchanged between the two marker lines.)

<!-- begin verbatim -->
- **In Part C:**
  - S0′ failing;
  - the census's projection beyond 48 hours;
  - a call Z1 says is untouched differing from 07c's, or Z8 failing, before anything else is scored;
  - a lock held.
<!-- end verbatim -->


## 5. How each rule is read (this agent's readings, fixed here before the census; not the prompt's text)

Throughout: a census call is named by its unit `h-<rtol>-<shard>-<serial>`, its kind (group, in the unit's `calls`; or
analytic, in `other_calls`) and its index; 07c's census call is the one of the same name in
`levin-phase-floor-07c-census-20261119T201419` (checkpoint `33d94ce2…`). Floats are compared by `float.hex`; ratios are
computed in exact `Fraction`s from the hex values and the references' decimal strings (and, where a copied 07c scorer
computes them in mpmath, both are reported). "Unconverged" is the call's `converged` false. A unit not `done` in either
census is listed and not compared. Every copied reader that hard-codes the gate's $6\pi$ reads $10\pi$
(`CC_GATE_PHASE_VARIATION`) on this census and $6\pi$ on 07c's; each such change is marked "prompt 07d".

- **Z1.** A call is untouched iff `num_cc_solves` is 0 (§9.4.5), as the call's result returns it; the census records the
  four counts on every call, and a missing count is a fault, reported. Each untouched call is compared with 07c's call in
  value, abserr, `converged`, `num_regions` and `max_depth`. A "row all of whose calls are such" is read as a unit (one
  row at one rtol) every one of whose Levin calls, group and analytic, is untouched (K0 at h had none with a Levin call,
  so this clause may be vacuous; the number is reported); it is compared with 07c's unit in `result.total` and
  `result.total_abserr`. **Holds** if every untouched call is equal in all five at both rtols and every such unit is
  equal in both totals. Beside it, descriptive: each untouched call's whole record diffed against 07c's by category
  (compare_07d.py mode `calls`). In K0 at h every untouched call's record differs from 07c's only in the harness's own
  `route_07a.min_margin_6pi_same.margin` (07a's diagnostic, whose margin is now taken from the gate's threshold,
  $10\pi$); that is not one of Z1's outputs and is reported, not scored. **Stop** (§8): any untouched call differing in
  the five, before anything else is scored.
- **Z8.** The records are every file of Part A′'s `var/levin-phase-floor-07d/measurement-a2/out/replays/V93T10/`
  (4,220, as listed with SHA-256 in `KEPT_REPLAYS_ON_MAC_STUDIO/V93T10.txt`), less any record that is not of a census
  call (`R:r31`, R31's rehearsal row, which carries no `max_depth`), each record's census call by Part A′'s own mapping of
  its id; the mapping is checked by the record's `census` field equalling 07c's census call in its outputs. The replay
  record is the file's `replay`. **Holds** if every record equals its census call here in value and abserr (hex),
  `converged`, `num_regions` and `max_depth`. **Stop** (§9.4.7): any failure, before anything else is scored. If the
  population is not 4,205 distinct census calls, the count is reported with the reason.
- **Z2, Z3, Z5** as 07c's census scored Y2, Y3 and Y5 (07a's W2, W3 and W5; score_07c.py copied), Z5 at
  `CC_GATE_PHASE_VARIATION` ($10\pi$) on gated solves only (07a's W5 ruling), the forced solves' count descriptive; Z3
  unchanged (Rule A reads no threshold).
- **Z4.** Every scoring set is scored from this census against its reference by 07's rule, with 07c's census as the
  other code: a call is scored if its reference's stated error is at most min(abserr)/100 over this census's and 07c's
  census's abserr for the call (the form 07c's Y4 used, one code on), otherwise reported and not scored; a scored call is
  honest iff $|v - {\rm ref}| \le$ abserr; a call unconverged here counts as "unconverged".
  - (a) **07b's U4's 190** and (b) **07c Part A's R4, R5 and R2-28**, as 07c's census scored them for Y4 (a) and (b),
    with this census in place of 07c's and 07c's census as the other code.
  - (c) **07d Part A's (Rt) and (Ra)**: every call those sets reference, on Part A's reference and stated error, each
    reference's census call by Part A's (and Part A′'s) mappings; the referenced calls Part A′ also scored are scored
    once here.
  - **Holds** if every scored call is honest or unconverged, except R2-28: its census calls `c-1e-7-0-13757-5` and
    `c-1e-8-0-13757-5` and its scorings in (a) (`R2-28`, `R2-28~o`), predicted converged and dishonest at 1.10 of the
    abserr (§9.4.5), each reported with its ratio against `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`; they do
    not fail Z4. Any other scored call converged and dishonest fails Z4. `R:a:W2-0-12977-5` is reported against its
    predicted 0.0498. Nothing is attributed (the dispatch: Part B's log Observations 1–6 and 8, the P2 tests and the
    three-Bessel honesty drop are not this agent's).
- **Z6.** 06b's 24 calls against $S_{10}$ by 06b's rule, as 07c scored Y6: scored if $|S_9 - S_{10}| \le$
  abserr/100; honest iff $|v - S_{10}| \le$ abserr; **holds** if every one is honest or unconverged.
- **Z7.** $r_g$ over 07's 2,484 pairs, by 07c's xcheck copied with this census and 07c's census as the before;
  **holds** if every pair has $r_g \le 1$ or a member unconverged.
- **`converged` changes are descriptive, never a stop** (the dispatch). Each newly unconverged call (converged at 07c,
  unconverged here) is listed with its abserr against its request and its four counts; an unconverged call passes Z4, Z6
  and Z7.
- **The projection** (§6, §9.4.4): within 48 hours at its highest margin, from K0 at h.
- **Descriptive** (§6 and §9.4.5), not scored: the four counts by kind, 07c's class of the call (its stop counts),
  window, the 720, band, $k$ and rtol; route changes (Levin → Clenshaw–Curtis only: `num_cc_gate_route_changes`; any
  region a copied reader finds moving the other way is listed); `converged` against 07c's and 07b's in each direction,
  with the calls listed; rows with a leaf at depth 20; the abserr ratio against 07c's, untouched and acted calls apart;
  values moved past **the sum** $|v_{07d} - v_{07c}| > {\rm abserr}_{07d} + {\rm abserr}_{07c}$ in exact arithmetic,
  never each separately; chase stops, stopped leaves and their declarations against 07c's (the stop instrument
  `chase_07c`); window stops against 07c's; regions and cost against 07c's.

## 6. Gate Z0 and the projection as they stood when this file was written

- **Z0 (2)**: 100 of 100 K0 units at the parent equal to 07c's census (the four new keys set aside, none in 07c's records: 0); worker evidence all hold True (`out/k0/compare_z0b.json`).
- **Z0 (3)** `h-1e-7-0-12851`: IDENTICAL with the instruments on and off; 21 Levin calls, 21 acted, 0 untouched (`out/z0c3/compare_instr.json`).
- **Z0 (3)** `h-1e-7-2-1634`: IDENTICAL with the instruments on and off; 23 Levin calls, 3 acted, 20 untouched (`out/z0c3/compare_instr.json`).
- **Z0 (4)** `h-1e-7-0-12851` run twice: IDENTICAL (`out/z0c4/compare_det.json`).
- **The projection**: central 81345 s, highest margin 86663 s, against the limit 172800 s; conditions factor (K0 at the parent over 07c's census) 1.0039 (`out/census_projection.json`).

