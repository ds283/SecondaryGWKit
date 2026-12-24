"""Review: (1) own scan for stationary points over every cell's own group ranges, 40,001 points, rates from scipy's Bessel functions; (2) distinct calculations a family."""
import json,glob,gzip,sys,numpy as np
from collections import Counter
sys.path[:0]=['.','var/handover-29/scripts']
import g29_fix as X
from scipy.special import jv,yv
from ComputeTargets.tests import test_quadsource_integral as TQ
S={s.name:s for s in TQ.SHAPES}
rate=lambda nu,x: 2/(np.pi*x*(jv(nu,x)**2+yv(nu,x)**2))
seen={}; hits=Counter(); cells=set(); fam={}; ng=0; skipped=Counter()
for f in glob.glob('var/runs/handover-29-g-fixture-20261223T052227/cells/*.json'):
    d=json.load(open(f)); fam.setdefault(d['row'],[]).append((d['object'],)+tuple(float(d[q]).hex() for q in('total','total_abserr','numeric_quad','WKB_Levin')))
    b=d['b']; w=TQ.w_of_b(b); m=TQ.FakeModel(w); sh=X.D.A2.scaled_shape(S[d['shape']],d['x_resp'])
    for g in d['groups']:
        L=g['label']; ng+=1
        if L[0]!='G' or len(L)<3: skipped[L]+=1; continue
        key=(b,d['shape'],d['x_resp'],L,g['z_min'],g['z_max'])
        if key not in seen:
            u=np.linspace(np.log1p(g['z_min']),np.log1p(g['z_max']),40001); z=np.expm1(u); tau=np.array([m.tau(z[0]),m.tau(z[-1])])
            t=np.exp(np.interp(u,[u[0],u[-1]],np.log(tau)))   # tau is a power of 1+z at constant w
            k,q,r=(sh.k,sh.q,sh.r); 
            assert abs(sh.r*w**.5*TQ.FakeModel(w).tau(TQ.z_at_tau(m,d['x_resp']/(sh.r*w**.5)))/d['x_resp']-1)<1e-9; sc=1.0
            v=-k*rate(.5+b,k*sc*t)
            for sg,p in zip(L[1::2],L[2::2]): v=v+(1 if sg=='+' else -1)*{'q':q,'r':r}[p]*w**.5*rate(1.5+b,{'q':q,'r':r}[p]*w**.5*sc*t)
            i=np.nonzero(np.sign(v[:-1])!=np.sign(v[1:]))[0]; seen[key]=[(float(k*sc*t[j])) for j in i]
        if seen[key]: hits[(d['row'],d['shape'],b,L,'N_T=%g'%d['N_T'] if b==0 else '',len(seen[key]),round(seen[key][0],3))]+=1; cells.add(f)
print('group calls',ng,'different',len(seen),'no G or single',dict(skipped)); [print(' ',k,v) for k,v in sorted(hits.items(),key=str)]; print('cells with a point',len(cells))
print({k:(len(v),len(set(v))) for k,v in fam.items()})
