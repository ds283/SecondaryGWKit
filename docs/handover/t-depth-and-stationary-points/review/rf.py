"""Orchestrator's own stationary-point finder (handover 29a review, item 7). Ten triangles of one cosmology, seed 2901.
The exact phases are read directly (read_t), no table or spline of the agent's is used for a rate. The switch nodes, z_e0 and
today's G row types are taken from b29a_k's tables."""
import sys, json, gzip, time, glob
from pathlib import Path
R=Path(__file__).resolve().parent; sys.path.insert(0,str(R.parent/'scripts'))
import h29a_common as H, numpy as np
from collections import defaultdict
model=sys.argv[1]; t0=time.time(); name=H.seam(model)
import d28a_common as C, p2_backgrounds as p2
from ComputeTargets.exact_phase import build_exact_phase
d=json.load(gzip.open(R.parent/f'out/count/{model}.json.gz','rt'))
tabs=[g for g in sorted(glob.glob(str(H.REPO/f'var/runs/handover-29a-stationary-count-*/cells/{model}__*.npz')))]
assert len(tabs)==50
T=[np.load(f) for f in tabs]; meta=[json.loads(str(t['meta'])) for t in T]
M=p2.model_bundle(name); assert H.check_junction(model,M['cosmo'])
pts=[p for p in d['points'] if p['kind']!='minimum']
cnt=defaultdict(int)
for p in pts: cnt[p['place'],p['k'],p['q'],p['r'],p['group'],tuple(p['regime'])]+=1
several=sorted({a[1:4] for a,n in cnt.items() if n>=2}); new=sorted({(p['k'],p['q'],p['r']) for p in pts if p['place']=='new' and p['z']>1e5})
late=sorted({(p['k'],p['q'],p['r']) for p in pts if p['z']<1e5})
K=[m['k'] for m in meta]
alltri=[(i,q,r) for q in range(50) for r in range(q,50) for i in range(50) if abs(K[q]-K[r])<=K[i]*(1+1e-9) and K[i]<=(K[q]+K[r])*(1+1e-9)]
rng=np.random.default_rng(2901); pick=[]
for L,n in ((several,2),(new,3),(late,2),(alltri,3)):
    L=[x for x in L if x not in pick]
    pick+=[L[j] for j in rng.choice(len(L),min(n,len(L)),replace=False)]
pick=pick[int(sys.argv[2]):] if len(sys.argv)>2 else pick
print(model,'several available',len(several),'picked',pick,flush=True)
ph={}
def phases(i):
    if i not in ph:
        kw,kx,_=p2.exit_times(M['cosmo'],M['units'],float(p2.K_INV_MPC[i])); kxs=C.ExitTimes(kx,M['cosmo'])
        o=[]
        for s,top in (('Tk',1),('Gk',-1)):
            with C.top_efolds(top): o.append(build_exact_phase(M['model'],kxs,s,M['model'].z_sample))
        ph[i]=o
    return ph[i]
def al(i,s,x):
    p=phases(i)[s]; lo,hi=p.domain_t
    return float('nan') if not lo<=x<=hi else p.read_t(float(x)).alpha
u_max=np.log1p(d['source_max']); resp=np.array(d['responses']); ur=np.log1p(resp); u_lo=ur[-1]
grid=np.linspace(u_lo+1e-7,u_max-1e-7,2741)  # my own spacing, unrelated to the source grid
memo={}
def ag(i,s):
    if (i,s) not in memo: memo[i,s]=np.array([al(i,s,x) for x in grid])
    return memo[i,s]
decl=np.log1p(np.array(d['declared'])) if d['declared'] else np.array([])
def bis(f,a,b):
    fa=f(a)
    for _ in range(70):
        m=.5*(a+b); fm=f(m)
        if fm==0 or m in(a,b): break
        if fa*fm<0: b=m
        else: a,fa=m,fm
    return .5*(a+b)
res=[];bad=0
for (i,q,r) in pick:
    for place,v in d['places'].items():
        tT,tG=v.split(',')
        sw=[np.log1p(meta[j]['stops'][tT][1]) for j in (q,r)]
        X=[]
        for j,z in enumerate(resp):
            if tG=='0': X.append(np.inf if z<float(T[i]['z_e0']) else -np.inf)
            else:
                w=meta[i]['rows'][j]; X.append({'numeric':-np.inf,'WKB':np.inf}.get(w['type'],None) if w['type']!='mixed' else np.log1p(w['crossover']))
        X=np.array(X,float); mine=[]
        for g in (1,0):
          for a in (1,0,-1):
            for b in (1,0,-1):
              if not(a or b): continue
              if g==0 and not (a==1 and b): continue
              if g==0 and q==r and b==-1: continue
              if q==r and a==0 and False: continue
              # factor q on its phase below sw[0], r below sw[1]; a zero sign means that T is numerical there
              lo=max([u_lo]+[s for s,c in zip(sw,(a,b)) if c==0]); hi=min([u_max]+[s for s,c in zip(sw,(a,b)) if c])
              if hi<=lo: continue
              f=lambda x:(al(i,1,x) if g else 0)-((a*al(q,0,x)) if a else 0)-((b*al(r,0,x)) if b else 0)
              y=(ag(i,1) if g else 0)-((a*ag(q,0)) if a else 0)-((b*ag(r,0)) if b else 0)
              m=(grid>lo)&(grid<hi); xs=np.r_[lo+1e-10,grid[m],hi-1e-10]; ys=np.r_[f(xs[0]),y[m],f(xs[-1])]
              rt=[]
              for j in range(len(xs)-1):
                  if ys[j]*ys[j+1]<0:
                      x=bis(f,xs[j],xs[j+1])
                      jump=len(decl) and np.min(abs(decl-x))<1e-9
                      rt.append((x,'jump' if jump else 'root'))
              # a pair of roots between two of my grid points: refine every local minimum of |f|
              for j in range(1,len(xs)-1):
                  if ys[j-1]*ys[j]>0 and ys[j]*ys[j+1]>0 and abs(ys[j])<abs(ys[j-1]) and abs(ys[j])<=abs(ys[j+1]):
                      lo_,hi_=xs[j-1],xs[j+1]; s=np.sign(ys[j]); gr=.6180339887
                      for _ in range(60):
                          c=hi_-gr*(hi_-lo_); e=lo_+gr*(hi_-lo_)
                          if s*f(c)<s*f(e): hi_=e
                          else: lo_=c
                      x=.5*(lo_+hi_)
                      if s*f(x)<0: rt+=[(bis(f,xs[j-1],x),'root'),(bis(f,x,xs[j+1]),'root')]
              for x,kd in rt:
                  n=int(np.sum((ur<x)&((X>x) if g else (X<=x))))
                  if n: mine.append((x,kd,n,g,a,b))
        theirs=[(p['u'],p['kind'],p['rows'],p['group'],p['rate']) for p in pts if (p['k'],p['q'],p['r'])==(i,q,r) and p['place']==place]
        mine.sort(); theirs.sort()
        ok=len(mine)==len(theirs) and all(A[2]==B[2] and (A[1]==B[1]) and abs(A[0]-B[0])<(1e-6 if A[1]=='root' else 1e-3) for A,B in zip(mine,theirs))
        bad+=not ok
        print((i,q,r),place,'mine',len(mine),'theirs',len(theirs),'OK' if ok else 'DIFFER','max du %.2g'%max([abs(A[0]-B[0]) for A,B in zip(mine,theirs)],default=0),[('%.6f'%A[0],A[1],A[2],A[3:]) for A in mine] if not ok or len(mine)>1 else '',[('%.6f'%B[0],*B[1:4]) for B in theirs] if not ok else '',flush=True)
print(model,'triangle-places that differ:',bad,'of',2*len(pick),'%.0f s'%(time.time()-t0))
