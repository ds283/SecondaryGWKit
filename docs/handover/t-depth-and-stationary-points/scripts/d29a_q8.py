"""
handover prompt 29a, Q8: calls with a near-miss, close pairs, points near an end, from Part B's lists. Writes out/q8.json and out/q8.md.

    python -B d29a_q8.py
"""

import gzip
import json
from math import pi

import h29a_common as H

V = H.HERE.parent
S, md = {}, [
    "# Q8 (scripts/d29a_q8.py, from out/count/{cosmology}.json.gz and .summary.json)",
    "",
    "A call is one group of one sub-interval of one (k, q, r, z_r). A near-miss is a minimum of |rate| that does not cross zero; the integrator itself treats one of Airy parameter below 4 as a point.",
    "The last three columns count points: within pi rad of the top of their sub-interval, of a lower edge (a switch node or a declared point), and of the first response that consumes them.",
    "",
    "| cosmology | place | calls with a point | with two or more | most | calls with a near-miss | of them Airy < 4 | neighbouring pairs | under 1 rad | closest, rad | near the top | near a lower edge | near the first response |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
]
for m in ("LambdaCDM", "QCD_Consistent", "QCD_Cosmology"):
    d = json.load(gzip.open(V / f"out/count/{m}.json.gz", "rt"))
    s = json.loads((V / f"out/count/{m}.summary.json").read_text())
    q7 = json.loads((V / "out/count/q7.json").read_text())
    for pl in d["places"]:
        near, airy = set(), set()
        for p in d["points"]:
            if p["place"] == pl and p["kind"] == "minimum":
                cell = sum(p["z"] > z for z in d["declared"])
                for j in range(p["first_row"], p["last_row"] + 1):
                    key = (p["k"], p["q"], p["r"], j, p["group"], cell)
                    near.add(key)
                    if p["airy"] is not None and p["airy"] < 4:
                        airy.add(key)
        c, w, e = q7[f"{m}|{pl}"]["calls"], s["pairs"][pl], s["ends"][pl]
        x = S[f"{m}|{pl}"] = dict(calls_with_a_point=c["with_a_point"], two_or_more=c["two_or_more"], most=c["most"], calls_with_a_near_miss=len(near), calls_with_a_near_miss_airy_below_4=len(airy), pairs=w["pairs"],
                                  pairs_below_1=w["below"]["1"], pairs_below_pi=w["below"][str(pi)], closest=w["closest"][0]["phase"] if w["closest"] else None, near_top=e["top"]["below_pi"],
                                  near_lower_edge=e["bottom edge"]["below_pi"], near_first_response=e["nearest response"]["below_pi"])  # fmt: skip
        md.append(
            f"| {m} | {pl} | "
            + " | ".join(
                "none" if v is None else f"{v:,}" if isinstance(v, int) else f"{v:.3g}"
                for v in (
                    x["calls_with_a_point"],
                    x["two_or_more"],
                    x["most"],
                    x["calls_with_a_near_miss"],
                    x["calls_with_a_near_miss_airy_below_4"],
                    x["pairs"],
                    x["pairs_below_1"],
                    x["closest"],
                    x["near_top"],
                    x["near_lower_edge"],
                    x["near_first_response"],
                )
            )
            + " |"
        )
S["provenance"] = H.provenance(__file__)
H.write_json(V / "out/q8.json", S)
(V / "out/q8.md").write_text("\n".join(md) + "\n")
print("\n".join(md[5:]))
