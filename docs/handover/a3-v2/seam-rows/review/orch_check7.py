"""Orchestrator: A3 v2's analytic converged flag and abserr on the D rows at H7 (re-derived with orch_check56's classifier)."""
import json, sqlite3, runpy, io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    g = runpy.run_path("orch_check56.py")
rows, cls, seam = g["rows"], g["cls"], g["seam"]
D = sorted(k for k in seam if cls(k, "H7")[0] == "D")
print("D at H7:", len(D))
ST = "/Users/ds283/Documents/Code/SecondaryGWKit/var/datastores/handover-A3-v2-lambdacdm"
conv = {}
for sh in range(4):
    c = sqlite3.connect(f"file:{ST}-shard{sh:04d}.sqlite?mode=ro", uri=True)
    for k in D:
        if k[0] != sh: continue
        (md,) = c.execute("select metadata from QuadSourceIntegral where serial=?", (k[1],)).fetchone()
        a = json.loads(md)["analytic"]
        m = cls(k, "H7")[1]
        conv[k] = (a["converged"], a["abserr"], m["delta"])
    c.close()
print("A analytic converged True on:", [k for k, v in conv.items() if v[0]])
print("delta_H7 > A's analytic abserr on:", [(f"{k[0]}-{k[1]}", round(v[2] / v[1], 3)) for k, v in conv.items() if v[2] > v[1]])
