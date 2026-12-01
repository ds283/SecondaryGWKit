import numpy as np, json
z=np.load("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/out/bc_trusted_leaves.npz",allow_pickle=False)
for k in z.files:
    a=z[k]; print(k,a.dtype,a.shape, a[:3])
t=json.load(open("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/out/tables/t1_bc.json"))
print(json.dumps(t)[:3000])
