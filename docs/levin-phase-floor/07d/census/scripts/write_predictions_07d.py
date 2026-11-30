"""levin-phase-floor prompt 07d section 6: write state/predictions.md, after Gate Z0 and before the census is launched.
New in 07d, after 07c's write_predictions_07c.py (a record, not edited), whose method it keeps with one change: each block
of the prompt is copied **by line range** of the prompt file in the tree h (the dispatch: "each giving the prompt's line
range it came from"), and its first and last lines are checked against fixed strings, so that a range that has moved is
refused. After writing, every block is checked to be a substring of the prompt and of the written file. Part 5 is this
agent's reading of each rule, labelled as such; part 6 states Gate Z0 and the projection as they stood, read from their
output files. Refuses to overwrite; the file is made read-only.

Usage: python -B write_predictions_07d.py OUT_MD
"""

import json
import os
import stat
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import H_TREE, WIDER, header, sha256  # noqa: E402

PROMPT = H_TREE / "prompts" / "levin-phase-floor" / "07d-six-pi-gate-and-cc-estimate.md"
BLOCKS = [  # (name, title, first line, last line (1-based, inclusive), first line starts with, last line starts with)
    ("s6", "Prompt §6, the predictions and the descriptive items", 736, 761,
     "**Predictions, fixed before the run** (README §5 rule 3)", "- regions and cost against 07c's."),
    ("s945", "Prompt §9.4.5, the additions to §5's and §6's predictions (with Part B's review table)", 1162, 1199,
     "#### 9.4.5 Additions to §5's and §6's predictions", "The second and third are also scored against their references."),
    ("s947", "Prompt §9.4.7, the stops added (for reference; not predictions)", 1236, 1240,
     "#### 9.4.7 Stops added (into §8)", "- **In Part C:** Z8 failing, before anything else is scored."),
    ("s8", "Prompt §8, Part C's stops (for reference; not predictions)", 782, 786,
     "- **In Part C:**", "  - a lock held."),
]

OWN = r"""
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
"""


def z0_status():
    def load(p):
        return json.loads((WIDER / p).read_text())

    out = ["", "## 6. Gate Z0 and the projection as they stood when this file was written", ""]
    w = load("out/k0/compare_z0b.json")
    out.append(f"- **Z0 (2)**: {w['n_units_equal']} of {w['n_units']} K0 units at the parent equal to 07c's census "
               f"(the four new keys set aside, none in 07c's records: {w['new_keys_in_07_records']}); worker evidence all "
               f"hold {w['worker_evidence_all_hold']} (`out/k0/compare_z0b.json`).")
    i = load("out/z0c3/compare_instr.json")
    for u in i["units"]:
        a = u["counts_07d"]
        out.append(f"- **Z0 (3)** `{u['unit']}`: {'IDENTICAL' if u['ok'] else 'DIFFERS'} with the instruments on and "
                   f"off; {len(a)} Levin calls, {sum(1 for x in a if x[1] > 0)} acted, "
                   f"{sum(1 for x in a if x[1] == 0)} untouched (`out/z0c3/compare_instr.json`).")
    d = load("out/z0c4/compare_det.json")
    for u in d["units"]:
        out.append(f"- **Z0 (4)** `{u['unit']}` run twice: {'IDENTICAL' if u['ok'] else 'DIFFERS'} "
                   f"(`out/z0c4/compare_det.json`).")
    p = load("out/census_projection.json")
    out.append(f"- **The projection**: central {p['projection_central_s']:.0f} s, highest margin "
               f"{p['projection_highest_with_overbudget_s']:.0f} s, against the limit {p['limit_s']:.0f} s; conditions "
               f"factor (K0 at the parent over 07c's census) {p['conditions']['all']:.4f} (`out/census_projection.json`).")
    out.append("")
    return out


def main():
    out_p = Path(sys.argv[1])
    if out_p.exists():
        raise SystemExit(f"{out_p} exists; not overwritten")
    text = PROMPT.read_text()
    lines = text.splitlines(keepends=True)
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 07d: section 6's predictions, fixed before the census",
                 [PROMPT])
    doc = ["# levin-phase-floor 07d, Part C: the census's predictions (README §5 rule 3)", ""]
    doc += hdr + [""]
    doc.append("Parts 1–4 are the prompt's text, copied unchanged by line range; parts 5 and 6 are this agent's.")
    doc.append("")
    blocks = []
    for n, (name, title, a, b, first, last) in enumerate(BLOCKS, 1):
        blk = "".join(lines[a - 1:b])
        bl = blk.splitlines()
        if not bl[0].startswith(first) or not bl[-1].startswith(last):
            raise SystemExit(f"{name}: lines {a}-{b} do not open with {first!r} and close with {last!r}")
        if text.count(blk) != 1:
            raise SystemExit(f"{name}: the block does not occur exactly once in the prompt")
        blocks.append((name, blk))
        doc += [f"## {n}. {title}", "",
                f"(`prompts/levin-phase-floor/07d-six-pi-gate-and-cc-estimate.md` lines {a}–{b}, at h `80804e75`, copied "
                "unchanged between the two marker lines.)", "", "<!-- begin verbatim -->"]
        doc.append(blk.rstrip("\n"))
        doc += ["<!-- end verbatim -->", ""]
    body = "\n".join(doc) + "\n" + OWN + "\n".join(z0_status()) + "\n"
    out_p.write_text(body)
    written = out_p.read_text()
    for name, blk in blocks:
        ok = blk.rstrip("\n") in written and blk in text
        print(f"{name}: substring of the prompt and of the file: {ok}; first line {blk.splitlines()[0][:80]!r}; last line "
              f"{blk.splitlines()[-1][:80]!r}")
        if not ok:
            raise SystemExit(f"{name}: not copied verbatim")
    os.chmod(out_p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    st = out_p.stat()
    print(f"wrote {out_p} sha256 {sha256(out_p)}; mode {oct(st.st_mode & 0o777)}; mtime_ns {st.st_mtime_ns}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
