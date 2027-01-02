"""
handover prompt 29a, Part C: the score of each call, by state/terms.md section D.1. Nothing is computed again.

    python -B c29a_score.py CELLS_DIR OUT.json
"""

import json
import sys
from math import log1p
from pathlib import Path

import h29a_common as H


def score(d):
    R = d["readings"]
    v = {n: float(r["value_30"]) for n, r in R.items()}
    ref = v["fcc|2"]
    scatter = max(v.values()) - min(v.values())
    noise = float(R["fcc|2"]["tmap"]["fit_noise_1sigma"])
    halved = direct = panels = qawo = 0.0
    for s in d["stretches"]:
        a = float(s["edges"]["value_30"])
        halved += abs(float(s["halved"]["value_30"]) - a)
        direct += max(abs(s[f"direct|{x}"]["value"] - a) for x in ("2", "1"))
        if "qawo|1" in s:
            qawo += max(abs(float(s[f"qawo|{n}"]["value_30"]) - a) for n in (1, 2))
        panels += abs(s["direct|2"]["value"] - s["direct|1"]["value"])
    e = max(scatter, noise, halved, direct, qawo)
    err, a = abs(d["raw_value"] - ref), d["raw_abserr"]
    verdict = lambda e: "confirmed" if err + e <= a else "missed" if err - e > a else "undecided"
    f = d["scale"]
    used = [u for u in d["case"]["exact"] if d["span"][0] < u < d["span"][1]]
    # the integrator also treats a near-miss (kind "minimum") and a close end as a point: those are counted apart from its roots
    loc = [p["x"] for p in d["located"] if p["kind"] == "root"]
    other = [[p["kind"], p["x"], p.get("lambda")] for p in d["located"] if p["kind"] != "root"]
    fcc2 = lambda a: abs(v[a] - ref) / d["raw_abserr"]
    near = lambda u, L: any(abs(u - w) < 1e-3 for w in L)
    c = d["case"]
    of_row = [x for x in d["row"]["calls"]] if "calls" in d["row"] else None
    return dict(model=c["model"], cls=c["cls"], nth=c.get("nth"), far=c.get("far"), k=c["k"], q=c["q"], r=c["r"], z_r=c["z_r"], group=c["group"], u=c["u"],
                value=d["raw_value"], ref=ref, err=err, declared=a, err_over_declared=err / a, e_ref=e, e_ref_over_declared=e / a, scatter=scatter, noise=noise, halved=halved, direct=direct, qawo=qawo, long=d['long'], turns=d['turns'],
                direct_panels=panels, verdict=verdict(e), verdict_scatter_alone=verdict(scatter), need_e_ref=abs(a - err), err_in_total=err * f / abs(d["row"]["total"]), total=d["row"]["total"],
                total_abserr=d["row"]["total_abserr"], roots=len(d["consumed_roots"]), located=loc, located_other=other, exact=used, both_rules_whole_call=not d["long"], qawo_against_fcc2={n: fcc2(n) for n in v if n.startswith("qawo")}, qawo_against_fcc2_relative={n: abs(v[n] / ref - 1) for n in v if n.startswith("qawo")}, fcc_readings_against_fcc2={n: fcc2(n) for n in v if n.startswith("fcc") and n != "fcc|2"},
                only_located=[u for u in loc if not near(u, used)], only_exact=[u for u in used if not near(u, loc)], only_consumed=[u for u in d["consumed_roots"] if not near(u, loc)],
                phase_between=d["phase_between"], phase_to_ends=d["phase_to_ends"], total_phase=d["total_phase"], rate_worst=d["rate_against_exact"]["worst"], rate_median=d["rate_against_exact"]["median"],
                unlocated=d["unlocated"], depth=d["depth"], evaluations=d["group"].get("evaluations"), elapsed=d["group"].get("elapsed"),
                row_new={x: d["row"].get(x) for x in ("evaluations", "elapsed", "timings")}, row_today={x: d["today"].get(x) for x in ("evaluations", "elapsed", "timings", "total", "total_abserr")}, wall=d["wall"])  # fmt: skip


if __name__ == "__main__":
    rows = [dict(score(json.loads(f.read_text())), file=f.name) for f in sorted(Path(sys.argv[1]).glob("*.json"))]
    H.write_json(sys.argv[2], dict(rows=rows, provenance=H.provenance(__file__)))
    for r in rows:
        print(r["model"], r["cls"], r["group"], f"err/decl {r['err_over_declared']:.3g} e_ref/decl {r['e_ref_over_declared']:.3g} {r['verdict']} (scatter alone {r['verdict_scatter_alone']})"
              f" scatter {r['scatter']/r['declared']:.2g} noise {r['noise']/r['declared']:.2g} halved {r['halved']/r['declared']:.2g} direct {r['direct']/r['declared']:.2g}; in total {r['err_in_total']:.2g}; roots {r['roots']} located {len(r['located'])} (and {len(r['located_other'])} near-misses) exact {len(r['exact'])}")  # fmt: skip
