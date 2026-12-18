"""handover prompt 26 section 2, continued (readings only; written after the sample was fixed, state/sample.json):
the failing groups' own numbers, for Q2-Q5. Writes out/q5_requests.txt:
  1. every Q-a Levin group, failing or not, by place: whether its atol share sets its request (share > rtol|v|),
     and its declared abserr against that request;
  2. the 76 failing groups one per line: |v|/|total|, abserr / own request, abserr against the row's request and
     total_abserr (scaled), and the Q-b group of the same label whose sub-interval contained this one;
  3. total_converged against total_within_request, Q-b and Q-a, all rows and by flip class.
Values are unscaled (stored / (1 + z_response)) where compared with a call's request; scaled where compared with
the row. Usage: python part1b_26.py"""

import math
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rd26  # noqa: E402

OUT = rd26.ROOT / "out"
HEAD = subprocess.run(["git", "-C", str(rd26.MAIN), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
QA, hA = rd26.load("Q-a")
QB, hB = rd26.load("Q-b")
KEYS = sorted(QA)
L = [f"# tree {HEAD} (read only); readings by SHA-256: Q-a {hA}, Q-b {hB}\n"]


def fl(row, c):
    return bool(row["cols"][c])


def q(xs, p):
    xs = sorted(xs)
    i = p * (len(xs) - 1)
    lo, hi = math.floor(i), math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def place_tag(sub, pts):
    pl = rd26.places(sub, pts)
    return "+".join(f"{rd26.point_name(z)}:{s}" for z, s in pl) or "touches none"


# 1 --------------------------------------------------------------------------------------------------------------
L.append("\n## 1. Every Q-a Levin group: does the atol share set its request? (share > rtol |v|), and abserr / request\n")
tab = defaultdict(lambda: Counter())
ratios = defaultdict(list)
for key in KEYS:
    row = QA[key]
    sc = 1.0 + key[3]
    sh, _ = rd26.shares(row)
    pts = rd26.points_of(row["meta"])
    for i, sub in enumerate(rd26.levin_subs(row["meta"])):
        tag = place_tag(sub, pts)
        for g in sub["groups"]:
            v, e = g["value"] / sc, g["abserr"] / sc
            req = max(sh[i], row["rtol"] * abs(v))
            dom = "atol sets request" if sh[i] > row["rtol"] * abs(v) else "rtol sets request"
            st = "failing" if g["converged"] is False else "converged"
            tab[tag][(dom, st)] += 1
            ratios[(tag, dom, st)].append(e / req)
for tag in sorted(tab):
    L.append(f"  {tag}: " + ", ".join(f"{k[0]} & {k[1]}: {v}" for k, v in sorted(tab[tag].items())) + "\n")
L.append("\n  abserr / own request, by (place, which sets it, status): n, median, max\n")
for k in sorted(ratios):
    xs = ratios[k]
    L.append(f"    {k}: {len(xs)}, {statistics.median(xs):.3g}, {max(xs):.3g}\n")

# 2 --------------------------------------------------------------------------------------------------------------
L.append("\n## 2. The 76 failing groups (Q-a), with the Q-b group of the same label whose sub-interval contained it\n")
L.append("  key | sub | group | |v|/|total| | abserr/own request | abserr_scaled/row request | abserr_scaled/total_abserr"
         " | share/(rtol|v|) || Q-b: sub [z_max, z_min] | converged | |v_b|/|v_a| | abserr_b/own request_b | "
         "which set Q-b's request\n")
agg = defaultdict(list)
for key in KEYS:
    a, b = QA[key], QB[key]
    if not (fl(b, "total_converged") and not fl(a, "total_converged")):
        continue
    sc = 1.0 + key[3]
    sha, _ = rd26.shares(a)
    shb, _ = rd26.shares(b)
    tot = abs(a["cols"]["total"])
    row_req = max(a["rtol"] * tot, a["meta"]["A_row"])
    for i, sub in enumerate(rd26.levin_subs(a["meta"])):
        for g in sub["groups"]:
            if g["converged"] is not False:
                continue
            v, e = g["value"] / sc, g["abserr"] / sc
            req = max(sha[i], a["rtol"] * abs(v))
            enc = [(j, s2) for j, s2 in enumerate(rd26.levin_subs(b["meta"]))
                   if s2["z_max"] >= sub["z_max"] and s2["z_min"] <= sub["z_min"]]
            if len(enc) == 1:
                j, s2 = enc[0]
                gb = [x for x in s2["groups"] if x["label"] == g["label"]]
                if gb:
                    vb, eb = gb[0]["value"] / sc, gb[0]["abserr"] / sc
                    reqb = max(shb[j], b["rtol"] * abs(vb))
                    qb = (f"sub {j} [{s2['z_max']:.4g}, {s2['z_min']:.4g}] | {gb[0]['converged']} | "
                          f"{abs(vb) / abs(v) if v else float('inf'):.3g} | {eb / reqb:.3g} | "
                          f"{'atol' if shb[j] > b['rtol'] * abs(vb) else 'rtol'}")
                    agg["vb/va"].append(abs(vb) / abs(v) if v else float("inf"))
                    agg["b_rtol_sets"].append(shb[j] <= b["rtol"] * abs(vb))
                else:
                    qb = f"sub {j}: no group {g['label']}"
            else:
                qb = f"{len(enc)} Q-b sub-intervals contain it"
            agg["v/total"].append(abs(g["value"]) / tot)
            agg["e/req"].append(e / req)
            agg["e/rowreq"].append(g["abserr"] / row_req)
            agg["e/total_abserr"].append(g["abserr"] / a["cols"]["total_abserr"])
            L.append(f"  {'/'.join(rd26.hexkey(key))} | {i} | {g['label']} | {abs(g['value']) / tot:.3g} | {e / req:.3g} | "
                     f"{g['abserr'] / row_req:.3g} | {g['abserr'] / a['cols']['total_abserr']:.3g} | "
                     f"{sha[i] / (a['rtol'] * abs(v)) if v else float('inf'):.3g} || {qb}\n")
L.append("\n  summary over the 76: min, median, max\n")
for k, xs in agg.items():
    if k == "b_rtol_sets":
        L.append(f"    Q-b's same-label group had its request set by rtol|v|: {sum(xs)} of {len(xs)}\n")
        continue
    L.append(f"    {k}: {min(xs):.3g}, {statistics.median(xs):.3g}, {max(xs):.3g}\n")

# 3 --------------------------------------------------------------------------------------------------------------
L.append("\n## 3. total_converged x total_within_request\n")
for name, R in (("Q-b", QB), ("Q-a", QA)):
    c = Counter((fl(R[k], "total_converged"), fl(R[k], "total_within_request")) for k in KEYS)
    L.append(f"  {name}, all {len(KEYS)} rows, (total_converged, total_within_request): {dict(sorted(c.items()))}\n")
cls = defaultdict(Counter)
for k in KEYS:
    f = f"{fl(QB[k], 'total_converged')}->{fl(QA[k], 'total_converged')}"
    cls[f][(fl(QB[k], "total_within_request"), fl(QA[k], "total_within_request"))] += 1
for f in sorted(cls):
    L.append(f"  total_converged {f}: total_within_request (Q-b, Q-a): {dict(sorted(cls[f].items()))}\n")
# rows with total_within_request False in Q-a: how far over, and are they the same rows as total_converged False?
over = []
for k in KEYS:
    a = QA[k]
    if not fl(a, "total_within_request"):
        req = max(a["rtol"] * abs(a["cols"]["total"]), a["meta"]["A_row"])
        over.append((a["cols"]["total_abserr"] / req, fl(a, "total_converged"), bool(a["cols"]["total_phase_limited"])))
if over:
    xs = [o[0] for o in over]
    L.append(f"  Q-a rows with total_within_request False: {len(over)}; total_abserr / request: min {min(xs):.3g}, "
             f"median {statistics.median(xs):.3g}, max {max(xs):.3g}; of them total_converged False: "
             f"{sum(1 for o in over if not o[1])}, phase-limited: {sum(1 for o in over if o[2])}\n")
(OUT / "q5_requests.txt").write_text("".join(L))
print("".join(L))
