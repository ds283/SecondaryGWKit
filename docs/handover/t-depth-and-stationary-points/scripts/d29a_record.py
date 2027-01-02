"""
handover prompt 29a, the record: reads what exists, computes no integral. Writes
  out/declared_ends.json   calls of Part B's QCD_Cosmology list with a declared point as an end of their sub-interval, and the sample's
  out/verdicts.json, .md   the 120 verdicts by class and cosmology, long calls apart, and call by call
  out/cost.json, .md       Q12: evaluations and seconds
  out/q9.json              located points against Part B's

    python -B d29a_record.py
"""

import gzip
import json
from collections import Counter, defaultdict

import h29a_common as H
import numpy as np

V = H.HERE.parent
J = lambda p: json.loads((V / p).read_text())
MODELS = ("LambdaCDM", "QCD_Consistent", "QCD_Cosmology")
CLASSES = ("early", "partial", "several", "near an end", "near-miss", "late", "none")
rows = J("out/refs_scores.json")["rows"]
cells = {r["file"]: J("scratch/cells120/" + r["file"]) for r in rows}
g3 = lambda x: f"{x:.3g}"

# --- declared points as ends
out = {}
d = json.load(gzip.open(V / "out/count/QCD_Cosmology.json.gz", "rt"))
dec = np.log1p(np.array(d["declared"]))
ur = np.log1p(np.array(d["responses"]))
K = d["K"]
for pl in d["places"]:
    sw = np.log1p(np.array(d["switches"][pl]))
    for name, kinds in (
        ("calls with a root", ("root",)),
        ("calls with a root or a near-miss", ("root", "minimum")),
    ):
        calls = {}
        skipped = 0
        for p in d["points"]:
            if p["place"] != pl or p["kind"] not in kinds:
                continue
            tops = [t for t in p["top_u"]]
            if len(tops) != 1:  # a crossover moves with the response: today only
                skipped += 1
            a, b = sw[p["q"]], sw[p["r"]]
            g, oq, or_ = p["regime"]
            lo = -np.inf if (oq and or_) else (min(a, b) if (oq or or_) else max(a, b))
            top_dec = len(tops) == 1 and bool(np.any(np.abs(dec - tops[0]) < 1e-9))
            below = dec[dec < p["u"]]
            cell = int(np.sum(dec < p["u"]))
            for j in range(p["first_row"], p["last_row"] + 1):
                bot = len(below) > 0 and below[-1] > max(lo, ur[j])
                calls[
                    p["k"], p["q"], p["r"], j, p["group"], cell, tuple(p["regime"])
                ] = (top_dec, bool(bot), p["top_u"][0])
        c = Counter((t, b) for t, b, _ in calls.values())
        at = Counter(f"{np.expm1(x):.6e}" for t, _, x in calls.values() if t)
        o = out[f"{pl}|{name}"] = dict(
            calls=len(calls),
            top_declared=sum(n for (t, _), n in c.items() if t),
            top_by_declared_z=dict(at),
            points_whose_top_varies_with_the_response=skipped,
        )
        if (
            pl == "new"
        ):  # today a crossover of G can be the lower end, and the list does not hold it
            o.update(
                bottom_declared=sum(n for (_, b), n in c.items() if b),
                either=sum(n for (t, b), n in c.items() if t or b),
                both=c[True, True],
            )
out["what it cannot give"] = (
    "the list holds only calls with a root or a near-miss. Calls without either are not in it, so the number over all calls is not given."
)
s = []
for r in rows:
    if r["model"] != "QCD_Cosmology":
        continue
    a, b = cells[r["file"]]["span"]
    s.append(
        dict(
            file=r["file"],
            cls=r["cls"],
            long=r["long"],
            top=bool(np.any(np.abs(dec - b) < 1e-9)),
            bottom=bool(np.any(np.abs(dec - a) < 1e-9)),
            top_z=float(np.expm1(b)),
            verdict=r["verdict"],
        )
    )
# the list's ends against the sampled calls' own spans
agree = []
for r in rows:
    if r["model"] != "QCD_Cosmology":
        continue
    c = cells[r["file"]]
    pts = [
        p
        for p in d["points"]
        if p["place"] == "new"
        and [p["k"], p["q"], p["r"]] == c["case"]["index"]
        and p["group"] == r["group"]
        and abs(p["u"] - r["u"]) < 1e-9
    ]
    if not pts:
        continue  # the class without a point is not in the list
    p, (a, b) = pts[0], c["span"]
    sw = np.log1p(np.array(d["switches"]["new"]))
    lo = (
        -np.inf
        if all(p["regime"][1:])
        else (min if any(p["regime"][1:]) else max)(sw[p["q"]], sw[p["r"]])
    )
    below = dec[dec < p["u"]]
    agree.append(
        (
            bool(np.any(np.abs(dec - p["top_u"][0]) < 1e-9)),
            bool(len(below) and below[-1] > max(lo, np.log1p(r["z_r"]))),
        )
        == (bool(np.any(np.abs(dec - b) < 1e-9)), bool(np.any(np.abs(dec - a) < 1e-9)))
    )
out["list against the sampled calls' spans"] = dict(
    compared=len(agree), agree=sum(agree)
)
print(out["list against the sampled calls' spans"])
out["sample"] = dict(
    calls=len(s),
    top=sorted(x["file"] for x in s if x["top"]),
    bottom=sorted(x["file"] for x in s if x["bottom"]),
    rows=s,
)
out["provenance"] = H.provenance(__file__)
H.write_json(V / "out/declared_ends.json", out)
print(
    json.dumps(
        {k: v for k, v in out.items() if k != "provenance" and k != "sample"}, indent=1
    )
)
print("sample", len(s), out["sample"]["top"], out["sample"]["bottom"])

# --- verdicts
T, md = {}, ["# The verdicts (scripts/d29a_record.py, from out/refs_scores.json)", ""]
for long in (False, True):
    md += [f"## {'Long calls (more than 1e7 rad)' if long else 'Ordinary calls'}", ""]
    if long:
        md += [
            "The reference of a long call rests on the FCC rule alone over the whole call (two resolutions, and both again with every segment halved). QAWO was read only on the stretches round the points.",
            "",
        ]
    md += [
        "| cosmology | class | calls | confirmed | undecided | missed | largest error / declared | largest reference error / declared |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in MODELS:
        for c in (*CLASSES, "all"):
            w = [
                r
                for r in rows
                if r["model"] == m and r["long"] == long and c in (r["cls"], "all")
            ]
            if not w:
                continue
            n = Counter(r["verdict"] for r in w)
            big = max(w, key=lambda r: r["err_over_declared"])
            T[f"{'long' if long else 'ordinary'}|{m}|{c}"] = dict(calls=len(w), confirmed=n["confirmed"], undecided=n["undecided"], missed=n["missed"], largest=big["err_over_declared"], largest_call=big["file"],
                                                                 largest_confirmed=max((r["err_over_declared"] for r in w if r["verdict"] == "confirmed"), default=None), largest_e_ref=max(r["e_ref_over_declared"] for r in w),
                                                                 largest_in_total=max(r["err_in_total"] for r in w))  # fmt: skip
            md.append(
                f"| {m} | {c} | {len(w)} | {n['confirmed']} | {n['undecided']} | {n['missed']} | {g3(big['err_over_declared'])} ({big['file'][:-5]}) | {g3(max(r['e_ref_over_declared'] for r in w))} |"
            )
    md.append("")
md += [
    "## Call by call",
    "",
    'err and e_ref are over the declared error. "in total" is the error over the source integral\'s total. near/far: the response just later than the point, or much later.',
    "",
]
for long in (False, True):
    md += [
        f"### {'Long calls: reference by FCC alone over the whole call' if long else 'Ordinary calls: both rules over the whole call'}",
        "",
        "| call | class | k, q, r | z_r | near/far | group | roots | phase, rad | err | e_ref | verdict | in total |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r["long"] == long:
            md.append(
                f"| {r['file'][:-5]} | {r['cls']} | {r['k']:.4g}, {r['q']:.4g}, {r['r']:.4g} | {r['z_r']:.4g} | {'far' if r['far'] else 'near'} | {r['group']} | {r['roots']} | {g3(r['turns'])} | {g3(r['err_over_declared'])} | {g3(r['e_ref_over_declared'])} | {r['verdict']} | {g3(r['err_in_total'])} |"
            )
    md.append("")
H.write_json(V / "out/verdicts.json", dict(table=T, provenance=H.provenance(__file__)))
(V / "out/verdicts.md").write_text("\n".join(md))
print("\n".join(md[:60]))

# --- Q9
mism = [
    dict(
        call=r["file"][:-5],
        located=r["located"],
        exact=r["exact"],
        located_other=r["located_other"],
        only_located=r["only_located"],
        only_exact=r["only_exact"],
        only_consumed=r["only_consumed"],
        shift=[
            min((abs(u - v) for v in r["located"]), default=None) for u in r["exact"]
        ],
    )
    for r in rows
    if r["only_located"] or r["only_exact"] or r["only_consumed"]
]
H.write_json(V / "out/q9.json", dict(calls=len(rows), calls_with_a_difference=len(mism), by_model=dict(Counter(x["call"].split("__")[0] for x in mism)), calls_whose_exact_and_located_numbers_differ=[r["file"][:-5] for r in rows if len(r["located"]) != len(r["exact"])],
                                     rows=mism, provenance=H.provenance(__file__)))  # fmt: skip
print(
    "Q9",
    len(mism),
    [(x["call"], len(x["located"]), len(x["exact"]), x["only_consumed"]) for x in mism],
)


# --- Q12
def side(x):
    n = sum(g["evaluations"] for s in x["subintervals"] for g in s.get("groups", []))
    return dict(
        evaluations=n,
        seconds=x["seconds"],
        levin_groups=sum(len(s.get("groups", [])) for s in x["subintervals"]),
        quad_subintervals=sum(s["method"] == "quad" for s in x["subintervals"]),
    )


C, md = {"rows": []}, [
    "# What the points cost (Q12; scripts/d29a_record.py, from the 120 cells)",
    "",
    "Medians (largest). Evaluations are the integrator's own count; the numerical quadrature of a row records none. Seconds were taken with up to five calls at once.",
    "",
    "| class | cosmology | calls | the call: evaluations | seconds | the row, new: evaluations | seconds | the row, today: evaluations | seconds |",
    "|---|---|---|---|---|---|---|---|---|",
]
for r in rows:
    c = cells[r["file"]]
    C["rows"].append(
        dict(
            file=r["file"],
            cls=r["cls"],
            model=r["model"],
            long=r["long"],
            call=dict(
                evaluations=c["group"]["evaluations"], seconds=c["group"]["elapsed"]
            ),
            new=side(c["row"]),
            today=side(c["today"]),
        )
    )
mm = lambda v: f"{g3(float(np.median(v)))} ({g3(max(v))})"
for cl in CLASSES:
    for m in MODELS:
        w = [x for x in C["rows"] if x["cls"] == cl and x["model"] == m]
        if w:
            C[f"{cl}|{m}"] = {
                a
                + "|"
                + b: [float(np.median([x[a][b] for x in w])), max(x[a][b] for x in w)]
                for a in ("call", "new", "today")
                for b in ("evaluations", "seconds")
            }
            md.append(
                f"| {cl} | {m} | {len(w)} | "
                + " | ".join(
                    mm([x[a][b] for x in w])
                    for a in ("call", "new", "today")
                    for b in ("evaluations", "seconds")
                )
                + " |"
            )
C["provenance"] = H.provenance(__file__)
H.write_json(V / "out/cost.json", C)
(V / "out/cost.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
