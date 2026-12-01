# levin-phase-floor 08, Part A″: the tables' columns (prompt §9.2.4 item 4), fixed before any variant runs

Written 2026-12-01T11:40Z by the measuring agent, before the knot pass and before any variant run.

**Codes:** `tree` (07d's code: Part A's replay records `out/replays/tree/`, not re-run, since 07d's code takes no knots),
VKD, VKDV, VKDH5, VKDH20, VKDH60 (this addendum's replays, every one with the extended reader's knots). Part A's own VKD and
VKDV records are shown beside them where a column says so.

**Exact arithmetic and verdicts** (Part A's table-4 rule, `score_variants_08.py`): references as Part A (07d Part A's
`scores_07d.json`; refs7's `scores.json`; (Rb) `rb_refs.json`), |v − ref| in mpmath at 40 digits; verdicts honest if
converged and |v − ref| ≤ abserr, dishonest if converged and above, else unconverged.

**The scored set** is **Part A's 493** (the calls Part A's table 4 scored, read from its `t4_variants.json`, `scored`
True). The rule's own set over this addendum's codes (spread ≤ min abserr / 100 over tree and the five codes; (Rb) / 10)
is also formed and its size reported; if it differs from 493, the calls entering or leaving are named and A1 is given
on it as a second line.

**Kinds:** g (group, by the label); a (analytic), split where a column says so into **a-read** (Part A's reader read
the call's knots: Part A's VKDV record has `knots_supplied` True) and **a-new** (the 1,760 Part A did not read).

## The knots (§9.2.4 item 1), `out/tables/knots_add.md`
- calls read by the old reader / by the new; equal value for value where the old read (a difference is a stop);
- the calls newly read, by number of knots inside the span (0, 1–4, 5–19, 20–59, 60+); calls still unread;
- per component (f[0], f[1]): how its amplitudes were found (direct / via `Levin_f` / no closure), by call kind and label;
- every call's list: count and SHA-256 (`state/knots_lists_add.json`).

## A1, honesty (as table 4), `out/tables/a1_honesty.md`
Per code (tree first; Part A's VKD and VKDV beside this addendum's):
- honest / dishonest / unconverged on the scored set, and by set (partA's sets by name, refs7, Rb);
- every scored call honest or unconverged at the tree that is dishonest under the code (named, ratio);
- the carriers (R2-28 at both rtols, R:a:W2-0-12977-5 and ~o, refs7's seven at both rtols): ratio |v − ref| / abserr and
  verdict;
- (Rb): ratio and verdict where scored, reported where not;
- `converged` changes against the tree over the 4,294 calls (lost / gained), and calls touched (not equal to the tree's
  value, abserr, converged, num_regions, max_depth);
- qualifies (§2.5: no scored call honest or unconverged at the tree becomes dishonest; every carrier honest or
  unconverged): yes / no.

## A2, accuracy, `out/tables/a2_accuracy.md`
**Calls.** For each code c, on the scored set: e_c = |v_c − ref|. Against VKD's e and against VKDV's (each a column
pair): **same value** (v_c equal to the other's by hex), **closer** (e_c < e_other − 2 spread), **farther** (e_c >
e_other + 2 spread), **undecided** otherwise; by kind (g, a) and by set. Then **every call more than 10× farther than
the better of VKD and VKDV**: e_c > 10 min(e_VKD, e_VKDV) and e_c − min(e_VKD, e_VKDV) > 2 spread, listed per code with
its name, kind, e_c / min, and |v − ref| / abserr under c, VKD and VKDV. Also per code: the largest |v − ref| / abserr
on the scored set, and the median e_c / e_VKD and e_c / e_VKDV over the decided calls.
**Leaves.** On Part A's B-M leaves (`out/bm/{b1,b2,carriers}/`) with a settled reference and a knot re-solve (K
formed: `knots.intervals.route.value`), with the reference rule of the orchestrator's `k_vs_q_leaves.py` (v4 settled,
or ref48 not moving at 2,048; a ref48 reading not moving replaces v4's), by knot band (1, 2–4, 5–19, 20–59, 60+) and
sample / carriers:
- K against Q: K closer / Q closer / undecided (|te| differing by more than 2 eps_ref decides);
- for each T (VKDV = 1, 5, 20, 60, VKD = ∞): which value the band returns (K if n ≥ T, else Q), and over all bands
  the returned value closer / farther than the other / undecided;
- the returned value against VKDV's declaration e′ + |K − Q| (e′ for D, as table 2): bounded / understates /
  undecided (v4's item 6: bounded if decl ≥ |te| + eps, understates if decl < |te| − eps), and the largest |te| / decl
  on a decided leaf, per T;
- leaves without K (unread, 0 knots) counted and excluded.

## A3, the newly knotted analytic calls (the 1,760), `out/tables/a3_new_analytic.md`
Per code: calls given knots by the new reader (and still unread, if any), by knot count band; calls with ≥ 1 trusted
Levin leaf over a knot (num_08_checks > 0); sums of num_08_checks, num_08_redeclared, num_08_value_changed,
num_08_extra_solves; calls touched against the tree; `converged` lost / gained against the tree; abserr / tree's abserr
(median, 90th percentile, max over touched calls); the referenced ones (those of the 1,760 in the scored set): each one's
verdict and ratio per code, and counts honest / dishonest / unconverged.

## A4, cost (as table 5), `out/tables/a4_cost.md`
Per code and kind (g, a-read, a-new, a): calls, regions / tree's, subregion solves / tree's, wall / tree's (summed;
the tree's walls are Part A's, from another session on the same host), calls touched, the num_08 counts summed, calls
given no knots. Beside it, on the calls VKD and VKDV reproduce, this addendum's wall / Part A's wall at the same code
(how far the two sessions' walls compare).

## Reproduction (§9.2.4 item 3), in `out/tables/a1_honesty.md`'s head
VKD and VKDV: calls compared with Part A's record (group, and analytic read by Part A), calls equal in every compared
key (replay, extra_08, the solve counts, n_knots, knots_supplied, every returned leaf, equals_record), calls differing
(a stop).
