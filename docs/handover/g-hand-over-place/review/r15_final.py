"""Review: Part C's stated figures from the raw checkpoint; the new Part B near-diagonal and QCD-point figures from the saved cells; own arithmetic."""
import json,gzip,glob,numpy as np
from itertools import combinations
from math import log
from statistics import median
rec={}
for l in open('var/runs/handover-29-g-fixture-20261223T052227/checkpoint.jsonl'):
    d=json.loads(l)['data']; rec[d['b'],d['N_T'],d['N_G'],d['shape'],d['x_resp'],d['object'],d['row']]=d
scale=lambda b,s,x: abs(((rec[b,1.5,1.5,s,x,'Ep','phase'].get('ref') or {}).get('predicted')) or rec[b,1.5,1.5,s,x,'Ep','phase']['total'])
C=lambda b,nt,ng,s,x,o,r='phase':(rec[b,nt,ng,s,x,o,r]['total'],rec[b,nt,ng,s,x,o,r]['total_abserr'])
D=(-.5,0.,.5,1.,1.25,1.5,1.75,2.,2.5,3.,3.5); rung=sorted({(k[3],k[4]) for k in rec if k[-1]=='mixed'}); print(len(rung),'rungs')
for b in(0.,.2):
    big=0; mv=[0,0]; big_g=[]; below=0; meanA=[]
    for s,x in rung:
        p=scale(b,s,x); A=[]; Dd=[]
        for a,c in combinations(D,2):
            for o in('Ep+G','R'):
                u,v=C(b,1.5,a,s,x,o),C(b,1.5,c,s,x,o); big+=abs(u[0]-v[0])>u[1]+v[1]
        for n in D:
            e=C(b,1.5,n,s,x,'Ep'); A.append((C(b,1.5,n,s,x,'Ep+G')[0]-e[0])/p); Dd.append((C(b,1.5,n,s,x,'R')[0]-e[0])/p)
        mv=[max(mv[0],max(A)-min(A)),max(mv[1],max(Dd)-min(Dd))]
        i=D.index(1.5); err=(C(b,1.5,1.5,s,x,'Ep+G')[1]+C(b,1.5,1.5,s,x,'Ep')[1])/p; below+=abs(A[i])<err; meanA.append(abs(A[i]))
        try:
            e=C(b,1.5,1.5,s,x,'Ep')[0]; T={o:(next(rec[b,1.5,n,s,x,o,r]['total'] for n in D for r in('phase',) if (b,1.5,n,s,x,o,r) in rec)-e)/p for o in('Ep+f','Ep+Tnum','Ep+Tphase','Ep+Tamp')}
            t=max(map(abs,T.values()));
            if abs(A[i])>t: big_g.append((s,x,round(abs(A[i])/t,2)))
        except StopIteration: big_g.append((s,x,'no T'))
    print('b',b,'pairs beyond errors',big,'moves A_G %.2g D %.2g'%tuple(mv),'A_G below error at',below,'median %.3g max %.3g'%(median(meanA),max(meanA)),'G largest at',big_g)
mt=0;adds=0;n=0;tb=0;cross=0
for b in(0.,.2):
    for s,x in(('together',980.),('q-smooth',980.),('T-first',980.),('together',1e8)):
        p=scale(b,s,x); tab={}
        for nt in(1.,1.5,2.25):
            for g in(.5,1.5,2.5):
                q={o:C(b,nt,g,s,x,o) for o in('Ep','R','Ep+G','Ep+f','Ep+Tnum','Ep+Tphase','Ep+Tamp')}; e=q['Ep'][0]
                A={o:q[o][0]-e for o in q if o.startswith('Ep+')}; n+=1; adds+=abs(q['R'][0]-e-sum(A.values()))<=sum(v[1] for v in q.values()); tab[nt,g]=(A,q)
        for g in(.5,1.5,2.5): v=[tab[nt,g][0]['Ep+G']/p for nt in(1.,1.5,2.25)]; mt=max(mt,max(v)-min(v))
        for nt in(1.,1.5,2.25):
            for o in('Ep','Ep+f','Ep+Tnum','Ep+Tphase','Ep+Tamp'): tb+=len({tab[nt,g][1][o][0].hex() for g in(.5,1.5,2.5)})>1
        for a,c in combinations((1.,1.5,2.25),2):
            for g,h in combinations((.5,1.5,2.5),2): cross=max(cross,abs(tab[a,g][1]['R'][0]-tab[a,h][1]['R'][0]-tab[c,g][1]['R'][0]+tab[c,h][1]['R'][0])/p)
print('A_G over N_T moves %.2g'%mt,'| adds up',adds,'of',n,'| T cells that change with N_G',tb,'| R cross difference %.2g'%cross)
print('numerical rows:')
for k in sorted(k for k in rec if k[-1]=='numeric' and k[-2]=='R'):
    f=rec[k]['numeric_row']; p=abs(rec[k]['ref']['predicted']) if rec[k].get('ref') and rec[k]['ref'].get('predicted') else abs(rec[k[:5]+('Ep','numeric')]['total'])
    ph=[rec[q]['total'] for q in rec if q[0]==k[0] and q[3:]==k[3:6]+('phase',) and q[1]==k[1]]
    v=[abs(rec[k]['total']-t)/p for t in ph]; print(k[0],k[3],k[4],'N_r %.2f rad %.3g row err %.2g'%(f['N_r'],f['radians_deepest'],f['worst_error']),'in total %s'%('%.2g..%.2g'%(min(v),max(v)) if v else 'no phase row; vs exact %.2g'%(abs(rec[k]['total']-rec[k[:5]+('Ep','numeric')]['total'])/p)))
def cells(m): 
    for f in sorted(glob.glob(f'var/handover-29/state/partB_cells/{m}__*.data.json.gz')):
        d=json.load(gzip.open(f)); a=d['arrays']; yield d,(lambda s,a=a: np.array([np.nan if v is None else v for v in a[int(s[1:])]],float) if isinstance(s,str) else None)
for m in('LambdaCDM','QCD'):
    N=[];F=[];wst=[]
    for d,g in cells(m):
        z=g(d['mid']['z']); near=far=0; w=(0,)
        for b in d['builds']:
            row=d['rows'][b['row']]
            if row['kind']=='lowest' or 'joined(1.5)/N' not in b['arrangements']: continue
            G=g(b['G'])
            if G is None: continue
            r=d['ref'][str(b['row'])]; e=np.abs(G-g(r['G']))/g(r['A']); u=np.log1p(z)-np.log1p(row['z']); ok=np.isfinite(e)&(u>0)
            if (ok&(u<=1)).any(): near=max(near,np.nanmax(e[ok&(u<=1)]))
            if (ok&(u>1)).any(): far=max(far,np.nanmax(e[ok&(u>1)]))
            i=int(np.argmax(np.where(ok,e,-1))); w=max(w,(float(e[i]),float(z[i]),float(row['z'])))
        N.append(near);F.append(far); wst.append((d['k_inv'],)+w)
    print(m,'joined(1.5)/N plain: near %.2g/%.2g rest %.2g/%.2g near larger at %d'%(median(N),max(N),median(F),max(F),sum(a>b for a,b in zip(N,F))))
    if m=='QCD': print(' largest beyond the 7 low k:'); [print('  k %.4g err %.3g z_s %.5g z_r %.5g'%t) for t in sorted(wst[7:],key=lambda t:-t[1])[:6]]
