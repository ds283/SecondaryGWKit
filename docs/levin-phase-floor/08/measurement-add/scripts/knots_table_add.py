"""levin-phase-floor prompt 08, Part A'' (section 9.2.4 item 1): the knot pass tabulated. New in the addendum.

Reads state/knots/*.json (knots_pass_add.py). Writes out/tables/knots_add.md and state/knots_lists_add.json (every call:
sid, kind, label, old and new count, the new list's SHA-256, each component's reading); refuses to overwrite.
Usage: python -B knots_table_add.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov_add import ROOT, header_dict  # noqa: E402


def kband(n):
    if n is None:
        return "unread"
    return "0" if n == 0 else "1-4" if n < 5 else "5-19" if n < 20 else "20-59" if n < 60 else "60+"


def main():
    out_md, out_js = ROOT / "out" / "tables" / "knots_add.md", ROOT / "state" / "knots_lists_add.json"
    for p in (out_md, out_js):
        if p.exists():
            raise SystemExit(f"{p} exists")
    docs = [json.loads(p.read_text()) for p in sorted((ROOT / "state" / "knots").glob("*.json"))]
    c = Counter()
    bands = Counter()
    comp = Counter()
    lists = {}
    for d in docs:
        k = d["kind"]
        c[(k, "calls")] += 1
        c[(k, "old read")] += d["old_read"]
        c[(k, "new read")] += d["new_read"]
        c[(k, "equal where old read")] += d["equal_where_old_read"] is True
        c[(k, "differ where old read")] += d["equal_where_old_read"] is False
        if k == "a" and not d["old_read"]:
            c[("a", "newly read")] += d["new_read"]
            bands[("new", kband(d["new_n"]))] += 1
        if k == "a" and d["old_read"]:
            bands[("old", kband(d["new_n"]))] += 1
        if k == "g":
            bands[("g", kband(d["new_n"]))] += 1
        lab = (d["notify_label"] or "").split()[-1][0] if k == "a" else "group"
        for cc in d["components"] or []:
            comp[(lab, f"f[{cc['component']}]", cc["how"])] += 1
        lists[d["sid"]] = {"name": d["name"], "kind": k, "label": d["notify_label"], "old_n": d["old_n"],
                           "new_n": d["new_n"], "knots_sha256": d["knots_sha256"],
                           "components": [{"component": cc["component"], "how": cc["how"],
                                           "n": None if cc["knots"] is None else len(cc["knots"])}
                                          for cc in (d["components"] or [])]}
    hdr = header_dict(__file__)
    out_js.write_text(json.dumps({"header": hdr, "calls": lists}, indent=0))
    L = ["# levin-phase-floor 08 Part A″: the knot pass (section 9.2.4 item 1)", "",
         "Every one of Part A's 4,294 replayed calls read by Part A's reader (07d Part A′'s `leafref_v4.call_knots`) and by "
         "the extended reader (`scripts/knots_add.py`), the knots strictly inside the call's span. Each list's SHA-256 is "
         "in `state/knots_lists_add.json` (and each call's record in `state/knots/`).", "",
         "| kind | calls | old read | new read | equal where old read | differ where old read | newly read |",
         "|---|---|---|---|---|---|---|"]
    for k in ("g", "a"):
        L.append(f"| {k} | {c[(k, 'calls')]} | {c[(k, 'old read')]} | {c[(k, 'new read')]} | "
                 f"{c[(k, 'equal where old read')]} | {c[(k, 'differ where old read')]} | {c[(k, 'newly read')]} |")
    L += ["", "## Knots inside the span (the new reader), by band", "",
          "| calls | 0 | 1-4 | 5-19 | 20-59 | 60+ | unread |", "|---|---|---|---|---|---|---|"]
    for grp, nm in (("g", "group"), ("old", "analytic, read by Part A"), ("new", "analytic, newly read")):
        L.append(f"| {nm} | " + " | ".join(str(bands[(grp, b)]) for b in ("0", "1-4", "5-19", "20-59", "60+", "unread")) + " |")
    L += ["", "## Per component (analytic calls): how each component's amplitudes were found", "",
          "| label | component | how | calls |", "|---|---|---|---|"]
    for (lab, ci, how), n in sorted(comp.items()):
        L.append(f"| {lab} | {ci} | {how} | {n} |")
    out_md.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
