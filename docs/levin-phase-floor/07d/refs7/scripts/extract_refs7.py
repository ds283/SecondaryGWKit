"""levin-phase-floor prompt 07d, refs7 (new in refs7): the seven census calls of the brief, read from both census
checkpoints (read only, each SHA-256 checked first).

For each call (unit, index) it records, at 07c's census and at 07d's census, the call record's value and abserr (hex),
converged, num_regions, max_depth, notify_label, group and x_span (hex), and the unit's status, budget_s and wall_s. It
checks that notify_label and x_span are the same at 07c and 07d (a stop if not), recomputes the brief's ratio
|v07c - v07d| / (e07c + e07d) exactly (Fraction), and writes:
- state/selection_refs7.json: x1_capture's selection form (unit, index, notify_label, census_value, census_abserr (hex),
  census_num_regions, census_max_depth, census_converged, census_unit_budget_s, sid), the census being 07d's;
- out/census_calls_refs7.json: both codes' records.
Refuses to overwrite. Usage: python -B extract_refs7.py
"""

import json
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from prov import MAIN, header, sha256  # noqa: E402

RUN07D = MAIN / "var" / "runs" / "levin-phase-floor-07d-census-20261125T131837"
CK07D_SHA256 = "529ed91551678714ef289545804fcda09209a7b4cd51141acd955dbe577db215"
RUN07C = MAIN / "var" / "runs" / "levin-phase-floor-07c-census-20261119T201419"
CK07C_SHA256 = "33d94ce21077cd23f29da65ef967b64676db6722c081b999946bbc91c822a38e"

# the brief's seven: (unit, index, group, the brief's ratio)
CALLS = [
    ("h-1e-8-3-13905", 2, "G+q-r", "2.208"),
    ("h-1e-8-3-13905", 3, "G-q+r", "2.208"),
    ("h-1e-8-0-33853", 4, "G-q-r", "2.121"),
    ("h-1e-8-0-12591", 5, "G-q+r", "1.472"),
    ("h-1e-8-3-37337", 1, "G+q+r", "1.354"),
    ("h-1e-7-0-12977", 3, "G+q+r", "1.141"),
    ("h-1e-8-0-33699", 4, "G-q-r", "1.025"),
]


def scan(ck, units):
    found = {}
    with open(ck) as f:
        for line in f:
            head = line[:120]
            if not any(f'"unit": "{u}"' in head for u in units):
                continue
            rec = json.loads(line)
            if rec["unit"] in units:
                if rec["unit"] in found:
                    raise SystemExit(f"{ck}: {rec['unit']} recorded twice")
                found[rec["unit"]] = rec["data"]
    return found


def rec_of(d, index):
    cs = [c for c in d["calls"] if c["index"] == index]
    if len(cs) != 1:
        raise SystemExit(f"{d['unit']} {index}: {len(cs)} group calls with that index")
    c = cs[0]
    return {"value": c["value"]["hex"], "abserr": c["abserr"]["hex"], "converged": bool(c["converged"]),
            "num_regions": c["num_regions"], "max_depth": c["max_depth"], "notify_label": c["notify_label"],
            "group": c["group"], "x_span": [x["hex"] for x in c["x_span"]], "rtol": c["rtol"], "atol": c["atol"],
            "unit_status": d["status"], "unit_budget_s": d["budget_s"], "unit_wall_s": d["wall_s"]}


def main():
    sel_p = ROOT / "state" / "selection_refs7.json"
    out_p = ROOT / "out" / "census_calls_refs7.json"
    for p in (sel_p, out_p):
        if p.exists():
            raise SystemExit(f"{p} exists")
    ck7d, ck7c = RUN07D / "checkpoint.jsonl", RUN07C / "checkpoint.jsonl"
    if sha256(ck7d) != CK07D_SHA256 or sha256(ck7c) != CK07C_SHA256:
        raise SystemExit("a census checkpoint has another SHA-256")
    units = sorted({u for u, *_ in CALLS})
    f7d, f7c = scan(ck7d, units), scan(ck7c, units)
    for u in units:
        if u not in f7d or u not in f7c:
            raise SystemExit(f"{u}: missing at {'07d' if u not in f7d else '07c'}")
    sel, calls, bad = [], [], []
    for u, i, grp, ratio_brief in CALLS:
        a, b = rec_of(f7c[u], i), rec_of(f7d[u], i)
        same = a["notify_label"] == b["notify_label"] and a["x_span"] == b["x_span"]
        if not same:
            bad.append((u, i))
        if b["group"] != grp:
            bad.append((u, i, "group", b["group"]))
        v7c, e7c = Fraction(float.fromhex(a["value"])), Fraction(float.fromhex(a["abserr"]))
        v7d, e7d = Fraction(float.fromhex(b["value"])), Fraction(float.fromhex(b["abserr"]))
        ratio = abs(v7c - v7d) / (e7c + e7d)
        rel = abs(v7c - v7d) / abs(v7d)
        sid = f"{u}|g{i}"
        calls.append({"sid": sid, "unit": u, "index": i, "group": grp, "at_07c": a, "at_07d": b,
                      "label_and_span_same": same, "ratio_brief": ratio_brief, "ratio": float(ratio),
                      "ratio_fraction": f"{ratio.numerator}/{ratio.denominator}", "rel_move": float(rel)})
        sel.append({"unit": u, "index": i, "notify_label": b["notify_label"], "census_value": b["value"],
                    "census_abserr": b["abserr"], "census_num_regions": b["num_regions"],
                    "census_max_depth": b["max_depth"], "census_converged": b["converged"],
                    "census_unit_budget_s": b["unit_budget_s"], "sid": sid})
        print(f"{sid:24s} {grp:6s} label+span same {same}; 07c conv {a['converged']} 07d conv {b['converged']}; "
              f"ratio {float(ratio):.4f} (brief {ratio_brief}); rel move {float(rel):.3g}; unit status 07c "
              f"{a['unit_status']} 07d {b['unit_status']}; budget {b['unit_budget_s']} s; wall 07d {b['unit_wall_s']:.1f} s")
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 07d refs7: the seven calls at 07c and 07d", [ck7d, ck7c])
    out_p.write_text(json.dumps({"header": hdr, "calls": calls}, indent=1))
    sel_p.write_text(json.dumps(sel, indent=1))
    for l in hdr:
        print(l)
    print(f"wrote {out_p} {sha256(out_p)}")
    print(f"wrote {sel_p} {sha256(sel_p)}")
    if bad:
        print("STOP: label, span or group differs:", bad)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
