import numpy as np, json
z=np.load("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/out/bc_trusted_leaves.npz")
be=z["budget_err"]; dr=z["declared_resolution"]
eq=be==dr
print("trusted levin leaves", len(be), "budget_err == declared_resolution:", int(eq.sum()), "ratio be/dr min/max", float((be/dr).min()), float((be/dr).max()))
r=be/dr; print("be>dr", int((be>dr).sum()), "be<dr", int((be<dr).sum()))
# among B-M scored leaves
B="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/"
import glob
n=0;ne=0
for p in glob.glob(B+"out/bm/*/*.json"):
    d=json.load(open(p)); c=d["census"]
    if "declared_resolution" in c:
        n+=1; ne+= c["declared_resolution"]!=c["budget_err"]
print("bm records", n, "with D_trust != e'", ne)
