"""levin-phase-floor prompt 08 section 6: write state/predictions.md, after Gate X0 and before the census is launched. New
in 08, after 07d's write_predictions_07d.py (a record, not edited), whose method it keeps: each block is copied **by line
range** of the prompt file in the tree h, its first and last lines checked against fixed strings, and after writing every
block is checked to be a substring of the prompt and of the written file. Blocks 1-4 are 08's prompt (section 6's
predictions; section 9.3.4's and section 9.4's additions; section 8's Part C stops); blocks 5-6 are 07d's prompt, for
reference only, because 08's X2-X3 and X5-X7 are "as 07d's Z2-Z3 and Z5-Z7". Part 7 is this agent's reading of each
rule, labelled as such; part 8 states Gate X0 and the projection as they stood, read from their output files. Refuses to
overwrite; the file is made read-only.
Usage: python -B write_predictions_08.py OUT_MD
"""

import json
import os
import stat
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import H_SHA, H_TREE, WIDER, header, sha256  # noqa: E402

P08 = H_TREE / "prompts" / "levin-phase-floor" / "08-trust-blind-spot-and-g3-fact-finding.md"
P07D = H_TREE / "prompts" / "levin-phase-floor" / "07d-six-pi-gate-and-cc-estimate.md"
BLOCKS = [  # (prompt, name, title, first line, last line (1-based, inclusive), first starts with, last starts with)
    (P08, "s6", "08 §6, the predictions and the descriptive item", 499, 509,
     "**Predictions, fixed before the run,** copied unchanged", "**Descriptive, not scored:** as 07d's"),
    (P08, "s934", "08 §9.3.4, the additions to §5's and §6's predictions", 746, 772,
     "#### 9.3.4 Additions to §5's and §6's predictions", "  abserrs, listed for references (orchestrator note"),
    (P08, "s94", "08 §9.4, two rulings for Part C (the reversed span, X10, X0 with the check on)", 807, 830,
     "### 9.4 At Part B's landing, 2026-12-02", "- **X0** projects the census with the check on."),
    (P08, "s8", "08 §8, Part C's stops (for reference; not predictions)", 528, 529,
     "- **In Part C:** S0′ failing", "  failing, before anything else is scored; a lock held; X10 failing"),
    (P07D, "z6", "07d §6, Z1-Z8 and the descriptive items (for reference: 08's X2-X3 and X5-X7 are \"as 07d's\")", 736, 761,
     "**Predictions, fixed before the run** (README §5 rule 3)", "- regions and cost against 07c's."),
    (P07D, "z945", "07d §9.4.5, the additions to 07d's predictions (for reference: Z5's threshold, Z6 and Z7)", 1162, 1199,
     "#### 9.4.5 Additions to §5's and §6's predictions", "The second and third are also scored against their references."),
]

OWN = r"""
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
"""


def x0_status():
    def load(p):
        return json.loads((WIDER / p).read_text())

    out = ["", "## 8. Gate X0 and the projection as they stood when this file was written", ""]
    w = load("out/k0/compare_x0b.json")
    out.append(f"- **X0 (2)**: {w['n_units_equal']} of {w['n_units']} K0 units at the parent equal to 07d's census "
               f"(08's new keys set aside, none in 07d's records: {w['new_keys_in_07_records']}); worker evidence all "
               f"hold {w['worker_evidence_all_hold']} (`out/k0/compare_x0b.json`).")
    i = load("out/x0c3/compare_instr.json")
    for u in i["units"]:
        a = u["counts_08"]
        out.append(f"- **X0 (3)** `{u['unit']}`: {'IDENTICAL' if u['ok'] else 'DIFFERS'} with the instruments on and "
                   f"off; {len(a)} Levin calls, {sum(1 for x in a if x[1] > 0)} acted, "
                   f"{sum(1 for x in a if x[1] == 0)} untouched (`out/x0c3/compare_instr.json`).")
    d = load("out/x0c4/compare_det.json")
    for u in d["units"]:
        out.append(f"- **X0 (4)** `{u['unit']}` run twice: {'IDENTICAL' if u['ok'] else 'DIFFERS'} "
                   f"(`out/x0c4/compare_det.json`).")
    k = load("out/k0/k0_descriptive.json")
    x = k["x10"]
    out.append(f"- **X10 on the K0 calls at h**: {x['calls']} calls, {x['supplied']} given a list, {x['equal']} equal to "
               f"the readers' by hex, {len(x['differs'])} differing, {len(x['reader_error'])} reader errors, "
               f"{len(x['reversed'])} reversed spans, {x['empty_list']} empty lists (`out/k0/k0_descriptive.json`).")
    c = k["converged_vs_07d"]
    out.append(f"- **`converged` against 07d's on the K0 calls**: {len(c['newly_unconverged'])} newly unconverged "
               f"{c['newly_unconverged']}, {len(c['newly_converged'])} newly converged (descriptive).")
    p = load("out/census_projection.json")
    out.append(f"- **The projection**: central {p['projection_central_s']:.0f} s, highest margin "
               f"{p['projection_highest_with_overbudget_s']:.0f} s, against the limit {p['limit_s']:.0f} s; conditions "
               f"factor (K0 at the parent over 07d's census) {p['conditions']['all']:.4f} (`out/census_projection.json`).")
    out.append("")
    return out


def main():
    out_p = Path(sys.argv[1])
    if out_p.exists():
        raise SystemExit(f"{out_p} exists; not overwritten")
    texts = {P08: P08.read_text(), P07D: P07D.read_text()}
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 08: section 6's predictions, fixed before the census",
                 [P08, P07D])
    doc = ["# levin-phase-floor 08, Part C: the census's predictions (README §5 rule 3)", ""]
    doc += hdr + [""]
    doc.append("Parts 1–6 are the prompts' text, copied unchanged by line range (1–4 from 08's prompt; 5–6 from 07d's, for "
               "reference, since X2–X3 and X5–X7 are \"as 07d's\"); parts 7 and 8 are this agent's.")
    doc.append("")
    blocks = []
    for n, (prompt, name, title, a, b, first, last) in enumerate(BLOCKS, 1):
        text = texts[prompt]
        lines = text.splitlines(keepends=True)
        blk = "".join(lines[a - 1:b])
        bl = blk.splitlines()
        if not bl[0].startswith(first) or not bl[-1].startswith(last):
            raise SystemExit(f"{name}: lines {a}-{b} do not open with {first!r} and close with {last!r}")
        if text.count(blk) != 1:
            raise SystemExit(f"{name}: the block does not occur exactly once in the prompt")
        blocks.append((prompt, name, blk))
        doc += [f"## {n}. {title}", "",
                f"(`prompts/levin-phase-floor/{prompt.name}` lines {a}–{b}, at h `{H_SHA[:8]}`, copied unchanged "
                "between the two marker lines.)", "", "<!-- begin verbatim -->"]
        doc.append(blk.rstrip("\n"))
        doc += ["<!-- end verbatim -->", ""]
    body = "\n".join(doc) + "\n" + OWN + "\n".join(x0_status()) + "\n"
    out_p.write_text(body)
    written = out_p.read_text()
    for prompt, name, blk in blocks:
        ok = blk.rstrip("\n") in written and blk in texts[prompt]
        print(f"{name}: substring of the prompt and of the file: {ok}; first line {blk.splitlines()[0][:80]!r}; last line "
              f"{blk.splitlines()[-1][:80]!r}")
        if not ok:
            raise SystemExit(f"{name}: not copied verbatim")
    os.chmod(out_p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    st = out_p.stat()
    print(f"wrote {out_p} sha256 {sha256(out_p)} mode {oct(st.st_mode & 0o777)} size {st.st_size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
