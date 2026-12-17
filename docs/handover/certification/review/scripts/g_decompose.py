"""Orchestrator review, handover 24 Part B: split QCD G_WKB's move into phase and amplitude. After: G = amplitude*sin(theta).
Before: amplitude_A recovered as G_WKB_A / sin(theta_A) where |sin(theta_A)| > 0.5. Usage: A B"""
import gzip, json, math, sys
from collections import defaultdict
def fx(x): return float.fromhex(x) if isinstance(x, str) else x
def load(p):
    cls, rec, val = {}, {}, []
    with gzip.open(p, "rt") as f:
        for line in f:
            o = json.loads(line); t = o["t"]
            if t == "class" and o["c"] == "GkWKBIntegration": cls[o["c"]] = o
            elif t == "rec" and o["c"] in ("GkWKBIntegration", "redshift", "wavenumber", "wavenumber_exit_time"): rec.setdefault(o["c"], {})[o["d"]] = dict(o["k"])
            elif t == "val" and o["c"] == "GkWKBIntegration" and o["vt"] == "GkWKBValue": val.append(o)
    cols = cls["GkWKBIntegration"]["values"]["GkWKBValue"]["columns"]
    z = lambda d: fx(rec["redshift"][d]["z"]); ke = lambda d: fx(rec["wavenumber"][rec["wavenumber_exit_time"][d]["k"]]["k_inv_Mpc"])
    out = {}
    for o in val:
        l = rec["GkWKBIntegration"][o["p"]]
        out[(ke(l["k"]), z(l["z_source"]), tuple(z(x[2]) for x in o["n"] if x[1] == "redshift"))] = {c: fx(v) for c, v in zip(cols, o["v"])}
    return out
A, B = load(sys.argv[1]), load(sys.argv[2])
wrap = lambda x: (x + math.pi) % (2 * math.pi) - math.pi
chk = max(abs(b["G_WKB"] - b["amplitude"] * math.sin(b["theta_mod_2pi"])) / abs(b["amplitude"]) for b in B.values())
print(f"after: max |G_WKB - amplitude*sin(theta)|/amplitude = {chk:.3g}")
mx = defaultdict(lambda: [0, 0, 0, None])
for k, a in A.items():
    b = B[k]; s = math.sin(a["theta_mod_2pi"])
    if abs(s) < 0.5: continue
    amp_a = a["G_WKB"] / s
    dA = abs(abs(amp_a) / abs(b["amplitude"]) - 1); dth = abs(wrap(b["theta_mod_2pi"] - a["theta_mod_2pi"])); dG = abs(b["G_WKB"] - a["G_WKB"]) / abs(b["amplitude"])
    for g in ("all", f"piece={int(b['piece_index'])}", f"k={k[0]:.5g}"):
        m = mx[g]
        if dA > m[0]: m[0] = dA
        if dth > m[1]: m[1] = dth
        if dG > m[2]: m[2], m[3] = dG, (dth, dA, k)
for g in sorted(mx):
    m = mx[g]; print(f"{g:16s} max amplitude move {m[0]:.4g}  max wrapped phase {m[1]:.4g}  max G/amp {m[2]:.4g} at (phase {m[3][0]:.3g}, amp {m[3][1]:.3g}, key {m[3][2]})")
