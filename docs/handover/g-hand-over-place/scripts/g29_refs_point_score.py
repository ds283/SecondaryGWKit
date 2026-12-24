"""
handover prompt 29: the score of additions 3 and 4 for the calls of `g29_refs_point_driver.py`.
    python -B g29_refs_point_score.py CELLS_DIR      -> out/point_refs.md, .json
"""

import json
import sys
from math import expm1
from pathlib import Path

from mpmath import mp, mpf

mp.dps = 40
OUT = Path(__file__).resolve().parent.parent / "out"
f = lambda v: f"{float(v):.3g}"


def main():
    from g29_refs_point_driver import BIG, SMALL, case

    cells = Path(sys.argv[1])
    get = lambda *u: json.loads((cells / ("_".join(u).replace(":", "_") + ".json")).read_text())
    rows, txt, guards = [], [], []
    txt.append("| N_T | x_resp | N_G | edges | point at z | rad from the point to the response | rad from the point to the start of the range | reference | scatter/declared | fit noise/declared | stretch, halved/declared | stretch, direct/declared | e_ref/declared | declared/value | err/value | err/declared | verdict | with the scatter alone |\n|" + "---|" * 18)
    for c in BIG + SMALL:
        u = case(*c)
        o, S = get("own", u), get("stretch", u)
        lab = u.split(":")[-1]
        d, g = [r for r in o["calls"] if r["label"] == lab], [r for r in o["groups"] if r["label"] == lab]
        assert len(d) == len(g) == 1 and float.fromhex(d[0]["value"]) == g[0]["raw_value"] and float.fromhex(d[0]["abserr"]) == g[0]["raw_abserr"]
        v, a = mpf(g[0]["raw_value"]), mpf(g[0]["raw_abserr"])
        R = {(i, r): get("ref", u, i, str(r)) for i in ("qawo", "fcc") for r in (1, 2)}
        assert len({json.dumps(q["hashes"], sort_keys=True) for q in (o, S, *R.values())}) == 1
        assert all(q["n_edges"] == o["n_edges"] for q in R.values())
        vals = [mpf(q["reading"]["value_30"]) for q in R.values()]
        ref, sc = mpf(R["fcc", 2]["reading"]["value_30"]), max(vals) - min(vals)
        noise = mpf(R["fcc", 2]["reading"]["tmap"]["fit_noise_1sigma"])
        q = S["readings"]
        base = mpf(q["edges|fcc|2"]["value_30"])
        halved = abs(mpf(q["halved|fcc|2"]["value_30"]) - base)
        direct = max(abs(mpf(q[k]["value"]) - base) for k in ("direct|2", "direct|1"))
        e, err = max(sc, noise, halved, direct), abs(v - ref)
        rule = lambda s: "confirmed" if err + s <= a else "missed" if err - s > a else "undecided"
        located = [expm1(eval(p)["x"]) for p in d[0]["stationary_points"]]
        near = [z for z in located if abs(z - S["root_z"]) <= 1e-6 * S["root_z"]]
        verdict = rule(e) if near else "NOT LOCATED"
        rows.append(dict(N_T=c[0], x=c[1], N_G=c[2], reference=mp.nstr(ref, 25), raw_value=float(v), raw_abserr=float(a), err=float(err), e_ref=float(e), scatter=float(sc), noise=float(noise), halved=float(halved), direct=float(direct),
                         verdict=verdict, verdict_scatter=rule(sc), root_z=S["root_z"], located=located, phase_below=S["phase_below"], phase_above=S["phase_above"], n_edges=o["n_edges"], max_depth=g[0]["max_depth"], sample=o["sample_sha256"], value_hex=d[0]["value"]))
        txt.append(f"| {c[0]} | {c[1]} | {c[2]} | {o['n_edges']} | {S['root_z']:.6g} | {S['phase_below']:.3g} | {S['phase_above']:.3g} | {mp.nstr(ref, 17)} | " + " | ".join(f(t) for t in (sc / a, noise / a, halved / a, direct / a, e / a, a / abs(ref), err / abs(ref), err / a)) + f" | {verdict} | {rule(sc)} |")
    txt.append("\nThe guard's record. The analytic J4 and Y4 integrals are the radiation-era closed form's, not groups of the source integral; the points located in them are not listed.\n")
    txt.append("| N_T | x_resp | N_G | object | points located in G-q+r | at z | in any other group | window pieces | regions | depth | guard at the depth cap | converged | limited by phase rounding | cell converged |\n|" + "---|" * 14)
    for c in BIG + SMALL:
        for obj in ("R", "Ep", "Ep+f", "Ep+Tnum", "Ep+Tphase", "Ep+Tamp", "Ep+G"):
            if obj != "R" and (c in SMALL or (c[2] == "-0.5" and obj not in ("Ep", "Ep+G"))):
                continue
            d = get("own", case(*c)) if obj == "R" else get("guard", case(*c), obj)
            dep = {g["label"]: g["max_depth"] for g in d["groups"]}
            hit = [r for r in d["calls"] if r["label"] == "G-q+r"]
            other = [r["label"] for r in d["calls"] if r["label"] != "G-q+r" and not r["label"].startswith("analytic") and r["stationary_points"]]
            assert len(hit) == 1, (c, obj, len(hit))
            r = hit[0]
            zs = [expm1(eval(p)["x"]) for p in r["stationary_points"]]
            guards.append(dict(N_T=c[0], x=c[1], N_G=c[2], object=obj, z=zs, other=other, depth=dep.get("G-q+r"), cell_converged=d["converged"], status=d["status"], **{k: r[k] for k in r if k != "windows"}))
            txt.append(f"| {c[0]} | {c[1]} | {c[2]} | {obj} | {len(zs)} | {', '.join(f'{z:.6g}' for z in zs)} | {', '.join(other) or 'none'} | {r['window_pieces']} | {r['regions']} | {dep.get('G-q+r')} | {r['guard_at_depth_max']} | {r['converged']} | {r['phase_limited']} | {d['converged']} |")
    (OUT / "point_refs.md").write_text("\n".join(txt) + "\n")
    (OUT / "point_refs.json").write_text(json.dumps(dict(refs=rows, guards=guards), indent=1))
    print("\n".join(txt[: 1 + len(rows)]))
    from collections import Counter

    print("\nverdicts", Counter(r["verdict"] for r in rows), "| guard: points per call", Counter(len(g["z"]) for g in guards), "others", Counter(tuple(g["other"]) for g in guards), "at cap", sum(bool(g["guard_at_depth_max"]) for g in guards))


if __name__ == "__main__":
    main()
