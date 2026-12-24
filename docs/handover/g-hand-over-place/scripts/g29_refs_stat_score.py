"""
handover prompt 29, log stop 19: the score of state/terms-addition-partC-3-2026-12-23.md.
    python -B g29_refs_stat_score.py CELLS_DIR OWN_DIR      -> out/stationary_refs.md, .json
"""

import json
import sys
from pathlib import Path

from mpmath import mp, mpf

mp.dps = 40
OUT = Path(__file__).resolve().parent.parent / "out"
f = lambda v: f"{float(v):.3g}"


def main():
    cells, own = map(Path, sys.argv[1:3])
    rows, txt = [], []
    txt.append("| x_resp | N_G | same calculation as | reference | scatter/declared | fit noise/declared | stretch, halved edges/declared | stretch, direct/declared | e_ref/declared | declared/value | err/value | err/declared | verdict | with the scatter alone |\n|" + "---|" * 14)
    seen = {}
    for x in ("980", "1e8"):
        for n in ("0.5", "1.5", "2.5"):
            o = json.loads((own / f"own_{x}_{n}.json").read_text())
            c = [r for r in o["calls"] if r["label"] == "G+q+r"]
            g = [r for r in o["groups"] if r["label"] == "G+q+r"]
            assert len(c) == len(g) == 1 and float.fromhex(c[0]["value"]) == g[0]["raw_value"] and float.fromhex(c[0]["abserr"]) == g[0]["raw_abserr"]
            key = (x, o["sample_sha256"], c[0]["value"], c[0]["abserr"])
            same = seen.setdefault(key, n)
            v, a = mpf(g[0]["raw_value"]), mpf(g[0]["raw_abserr"])
            R = {(i, r): json.loads((cells / f"ref_{x}_{n}_{i}_{r}.json").read_text())["reading"] for i in ("qawo", "fcc") for r in (1, 2)}
            vals = [mpf(q["value_30"]) for q in R.values()]
            ref, sc = mpf(R["fcc", 2]["value_30"]), max(vals) - min(vals)
            noise = mpf(R["fcc", 2]["tmap"]["fit_noise_1sigma"])
            S = json.loads((cells / f"stretch_{x}_{n}.json").read_text())
            q = S["readings"]
            base = mpf(q["edges|fcc|2"]["value_30"])
            halved = abs(mpf(q["halved|fcc|2"]["value_30"]) - base)
            direct = max(abs(mpf(q[k]["value"]) - base) for k in ("direct|2", "direct|1"))
            e = max(sc, noise, halved, direct)
            err = abs(v - ref)
            rule = lambda s: "confirmed" if err + s <= a else "missed" if err - s > a else "undecided"
            rows.append(dict(x=x, N_G=n, same_as=same, reference=mp.nstr(ref, 25), raw_value=float(v), raw_abserr=float(a), err=float(err), e_ref=float(e), scatter=float(sc), noise=float(noise), halved=float(halved), direct=float(direct),
                             verdict=rule(e), verdict_scatter=rule(sc), root_z=S["root_z"], tmap={f"{i}{r}": w["tmap"] for (i, r), w in R.items()}, guard=c[0], max_depth=g[0]["max_depth"], num_regions=g[0]["num_regions"]))
            txt.append(f"| {x} | {n} | {'itself' if same == n else same} | {mp.nstr(ref, 17)} | " + " | ".join(f(t) for t in (sc / a, noise / a, halved / a, direct / a, e / a, a / abs(ref), err / abs(ref), err / a)) + f" | {rule(e)} | {rule(sc)} |")
    txt.append("\n| x_resp | N_G | object | points located in G+q+r | at z | window pieces | regions | depth | guard at the depth cap | converged | limited by phase rounding | cell converged |\n|" + "---|" * 12)
    from math import expm1

    txt.insert(-1, "\nEvery cell also has one point in each of the analytic J4 and Y4 integrals. Those are the radiation-era closed form's, not groups of the source integral. No other group has any.")
    guards = []
    for x in ("980", "1e8"):
        for n in ("0.5", "1.5", "2.5"):
            for obj in ("R", "Ep", "Ep+f", "Ep+Tnum", "Ep+Tphase", "Ep+Tamp", "Ep+G"):
                d = json.loads(((own / f"own_{x}_{n}.json") if obj == "R" else cells / f"guard_{x}_{n}_{obj}.json").read_text())
                dep = {g["label"]: g["max_depth"] for g in d["groups"]}
                hit = [r for r in d["calls"] if r["label"] == "G+q+r"]
                others = sum(len(r["stationary_points"]) for r in d["calls"] if r["label"] != "G+q+r" and not r["label"].startswith("analytic"))
                for r in hit:
                    zs = [expm1(eval(p)["x"]) if isinstance(eval(p), dict) else p for p in r["stationary_points"]]
                    guards.append(dict(x=x, N_G=n, object=obj, z=zs, others=others, depth=dep.get("G+q+r"), cell_converged=d["converged"], status=d["status"], **r))
                    txt.append(f"| {x} | {n} | {obj} | {len(zs)} | {', '.join(f'{z:.6g}' for z in zs)} | {r['window_pieces']} | {r['regions']} | {dep.get('G+q+r')} | {r['guard_at_depth_max']} | {r['converged']} | {r['phase_limited']} | {d['converged']} |")
                if not hit:
                    txt.append(f"| {x} | {n} | {obj} | no G+q+r call | | | | | | | | {d['converged']} |")
                if others:
                    txt.append(f"| {x} | {n} | {obj} | {others} located in other groups of the source integral | | | | | | | | |")
    (OUT / "stationary_refs.md").write_text("\n".join(txt) + "\n")
    (OUT / "stationary_refs.json").write_text(json.dumps(dict(refs=rows, guards=guards), indent=1))
    print("\n".join(txt))


if __name__ == "__main__":
    main()
