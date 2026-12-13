"""Orchestrator: the D rows at H7 from orch_check56's classifier, against the agent's seam_rows_15.txt / rows_15.csv."""
import csv, io, contextlib, runpy, sqlite3
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    g = runpy.run_path("orch_check56.py")
rows, cls, seam = g["rows"], g["cls"], g["seam"]
D = sorted((k for k in seam if cls(k, "H7")[0] == "D"), key=lambda k: (rows[k]["z"], k))
agent = {r["row"] for r in csv.DictReader(open("/Users/ds283/Documents/Code/SecondaryGWKit/var/handover-15/out/rows_15.csv")) if r["H7_class"] == "D"}
mine = {f"{a}-{b}" for a, b in D}
print("mine", len(mine), "agent listed", len(agent), "mine - agent:", sorted(mine - agent), "agent - mine:", sorted(agent - mine))
c0 = sqlite3.connect("file:/Users/ds283/Documents/Code/SecondaryGWKit/var/datastores/handover-A3-v2-lambdacdm-shard0000.sqlite?mode=ro", uri=True)
kmap = dict(c0.execute("select e.serial, w.k_inv_Mpc from wavenumber_exit_time e join wavenumber w on w.serial = e.wavenumber_serial"))
for k in D:
    a, h = cls(k, "A"), cls(k, "H7")
    t = rows[k]["trip"]
    print(f"{k[0]}-{k[1]} z={rows[k]['z']:.3e} (k,q,r)=({kmap[t[0]]:.4g},{kmap[t[1]]:.4g},{kmap[t[2]]:.4g}) A:{a[0]} sA={a[1]['sigma']:.3g} H7:{h[0]} s7={h[1]['sigma']:.3g} rho7={h[1]['rho']:.3g}")
