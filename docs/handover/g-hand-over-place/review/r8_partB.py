"""Review: (1) E_num, E_mix, E_rep of every arrangement at all 50 LambdaCDM k recomputed from the saved cells and compared with out/partB.json;
(2) two references of G integrated from scratch (own equation, DOP853 in log(1+z), rtol 1e-12), one on each side of joined(1.5)/N."""
import json,gzip,glob,sys,numpy as np
from math import log,exp
B=json.load(open('var/handover-29/out/partB.json'))['cells']['LambdaCDM']
bad=n=0; worst=0
def load(f):
    D=json.load(gzip.open(f)); a=D['arrays']
    g=lambda s: np.array([np.nan if v is None else v for v in a[int(s[1:])]],float) if isinstance(s,str) else None
    return D,g
for f in sorted(glob.glob('var/handover-29/state/partB_cells/LambdaCDM__*.data.json.gz')):
    D,g=load(f); P=B[repr(D['k_inv'])]; z=g(D['mid']['z']); R={}
    for b in D['builds']:
        row=D['rows'][b['row']]
        if row['kind']=='lowest': continue
        ref=D['ref'][str(b['row'])]; G,A=g(ref['G']),g(ref['A']); num,rep=g(b['num']),g(b['G']); cr=b['cross']; out={}
        if num is not None:
            e=np.abs(num-G)/A
            if b['type']=='numeric': out['E_num']=e
            elif b['type']=='mixed': out['E_mix']=np.where(z>=cr,e,np.nan)
        if rep is not None:
            e=np.abs(rep-G)/A; out['E_rep']=np.where(z<cr,e,np.nan) if b['type']=='mixed' else e
        for name in b['arrangements']:
            for q,e in out.items():
                if np.isfinite(e).any(): R.setdefault((name,q),[]).append(np.nanmax(e))
    for name,p in P.items():
        for q in('E_num','E_mix','E_rep'):
            t=p[q]['v'] if p.get(q) else None; m=max(R[(name,q)]) if (name,q) in R else None; n+=1
            if (t is None)!=(m is None) or (t is not None and abs(m/t-1)>1e-9): bad+=1; bad<6 and print('DIFF',f[-32:-13],name,q,t,m)
print('figures compared',n,'different',bad)
sys.path[:0]=['.','var/handover-29/scripts']
import g29_common as C
from scipy.integrate import solve_ivp
D,g=load('var/handover-29/state/partB_cells/LambdaCDM__3.091682e+06.data.json.gz')
M=C.bundle('LambdaCDM'); kw,kx,_=C.exits(M,D['k_inv']); k=kw.k; F=M['model'].functions; z=g(D['mid']['z'])
for want,zs,side in((9,424990955101.58813,'num'),(14,848125257083.8939,'G')):
    i=int(np.argmin(abs(z/zs-1))); zs=z[i]; zr=D['rows'][want]['z']
    def f(L,y):   # y=(G, (1+z)dG/dz)
        Z=exp(L)-1; h=F.Hubble(Z); e=F.epsilon(Z); return [y[1], y[1]-e*y[1]-((1+Z)**2*(k/h)**2+e-2)*y[0]]
    s=solve_ivp(f,(log(1+zs),log(1+zr)),[0,1+zs],method='DOP853',rtol=1e-12,atol=1e-30*0+1e-3*1e-9)
    mine=s.y[0,-1]; r=D['ref'][str(want)]; A=g(r['A'])[i]
    b=[b for b in D['builds'] if b['row']==want and 'joined(1.5)/N' in b['arrangements']][0]; c=g(b[side])[i]
    print(b['type'],'z_s',zs,'z_r',zr,'mine',mine,'its ref',g(r['G'])[i],'diff/A %.2e'%((mine-g(r['G'])[i])/A),'error by mine %.6e by theirs %.6e'%(abs(c-mine)/A,abs(c-g(r['G'])[i])/A))
