"""handover prompt 29, Part B: the tests of terms.md E.3 to E.5, and Q6's density at a depth, from the saved cells.   python -B g29_partb_tests.py CELLS_DIR TABLES.json
A numerical row holds the same values under every arrangement, and g29_prod.py refined each distinct row once, under `today`; so the
numerical side of joined(N) is today's numerical rows with N_r <= N."""

import json
import sys
import warnings
from pathlib import Path

import numpy as np

import g29_read as R
import g29_tables as T

warnings.simplefilter("ignore")
tab = json.loads(Path(sys.argv[2]).read_text())["cells"]
S, J = {}, {}
for p in sorted(Path(sys.argv[1]).glob("*.json")):
    d = R.load(p)
    zq, iq = np.array(d["quarter"]["z"]), np.array(d["quarter"]["i"])
    z, im, N = np.array(d["mid"]["z"]), np.array(d["mid"]["i"]), np.array(d["mid"]["N"])
    u = np.log1p(np.array(d["src"]))
    rad = np.exp(N) * (u[im] - u[im + 1])
    dd = dict(mid=dict(z=zq, i=iq, N=d["quarter"]["N"]), src=d["src"], head=d["head"])
    E = {e["row"]: e for e in R.errors(d) if "today/6" in e["arrangements"]}
    for b in d["density"]:
        r = b["row"]
        if b["place"] != "today" or b["type"] != "numeric" or b["fine"].get("num") is None:
            continue
        rr, zr = d["refq"][str(r)], d["rows"][r]["z"]
        keep = (zq > zr) & T.away_mask(dd, zr, False) & np.isfinite(b["coarse"]["num"])
        f = lambda s: np.where(keep, np.abs(b[s]["num"] - rr["G"]) / rr["A"], np.nan)
        m = np.isin(im, iq[keep]) & (z > zr) & (z < zr * np.e)
        if keep.any() and m.any():
            S.setdefault(d["model"], []).append((d["k_inv"], d["rows"][r]["N"], float(np.nanmax(np.where(m, E[r]["num"], np.nan))), float(np.nanmax(f("coarse"))), float(np.nanmax(f("fine"))), float(rad[m].max())))
    pts = d["head"]["u_points"]
    for j in d["join"]:
        lo = np.log1p(j["z_init"])
        i = int(np.argmin(np.abs(np.array(d["src"]) - j["z_s"])))
        beside = any(lo - 0.05 < q < np.log1p(j["z_s"]) + 0.05 for q in pts)
        v = max((max(abs(x["lnA"][1] - x["lnA"][2]), abs(R.wrap(x["th"][1] - x["th"][2]))) for x in j["rows"] if x["row"] != len(d["rows"]) - 1), default=np.nan)
        J.setdefault(d["model"], []).append((v, d["k_inv"], j["arrangement"], beside, np.log1p(j["z_s"])))
for m, v in S.items():
    a = np.array(v)
    hi = a[:, 2] > 1e-6
    print(m, "halving, numerical rows with error above 1e-6:", hi.sum(), "midpoint of the interval / midpoint of the half: median %.1f, 10-90%% %.1f to %.1f" % tuple(np.percentile(a[hi, 2] / a[hi, 4], (50, 10, 90))),
          "| same points %.1f" % np.median(a[hi, 3] / a[hi, 4]))
    t = np.polyfit(np.log(a[hi, 5]), np.log(a[hi, 2]), 1)
    print("   power of the error in the largest radians per interval:", round(t[0], 2))
    for lo_, hi_ in ((1e-6, 1e-5), (1e-5, 1e-4), (1e-4, 1e-3), (1e-3, 1)):
        s = (a[:, 2] > lo_) & (a[:, 2] <= hi_)
        if s.any():
            print(f"   errors {lo_:g} to {hi_:g}: {s.sum()} rows, factor {np.median(a[s,2]/a[s,4]):.1f}, radians {a[s,5].min():.2f} to {a[s,5].max():.2f}")
    for n in (0, 1, 1.5, 2, 2.5, 3, 3.5):
        x, y = [], []
        for k in np.unique(a[:, 0]):
            s = (a[:, 0] == k) & (a[:, 1] <= n)
            if s.any():
                x.append(a[s, 2].max()), y.append(a[s, 4].max())
        if x:
            print(f"   numerical side at N={n}: median over k {np.median(x):.1e} -> {np.median(y):.1e} with the interval halved")
for m, v in J.items():
    b, o = [x for x in v if x[3]], [x for x in v if not x[3]]
    print(m, "join step with the tight seed: beside a declared point", len(b), max(b)[:4] if b else "", "| elsewhere", len(o), "median %.1e largest" % np.nanmedian([x[0] for x in o]), max(o))
for m, c in tab.items():
    print(m, "plain E_rep, joined(1.5)/N by k:", " ".join(f"{float(k):.2e}:{v['joined(1.5)/N']['E_rep']['v']:.1e}" for k, v in sorted(c.items(), key=lambda q: float(q[0]))))
q = tab["QCD"]
ok = T.judged({float(k): v for k, v in q.items()})
for n in ("joined(-1)/N", "joined(-0.5)/N"):
    print(n, "median E_cons away, 40 k:", np.median([v[n]["away"]["E_cons"]["v"] for k, v in q.items() if ok[float(k)]]))
