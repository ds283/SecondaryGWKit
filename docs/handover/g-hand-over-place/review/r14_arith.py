"""Review item 8 and Q7, Q8, C-d: A_G and D - sum(A_i) from the raw records, the reviewer's own arithmetic. A_i = (E'+i) - E'; D = R - E'; S_N = |E'| here, stated so."""
import json
from statistics import median
rec={}
for l in open('var/runs/handover-29-g-fixture-20261223T052227/checkpoint.jsonl'):
    r=json.loads(l); d=r['data']; rec[d['b'],d['N_T'],d['N_G'],d['shape'],d['x_resp'],d['object'],d['row']]=d
print(len(rec)); from collections import Counter
print(Counter((k[-1],k[-2]) for k in rec))
ob=['Ep+f','Ep+Tnum','Ep+Tphase','Ep+Tamp','Ep+G']
T=lambda *k: rec[k]['total']; E=lambda *k: rec[k]['total_abserr']
for row in('mixed','phase'):
  for b in(0.0,0.2):
    for (s,x) in(('together',980.),('q-smooth',980.),('T-first',980.),('together',1e8)):
        for nt in(1.,1.5,2.25):
            for ng in(.5,1.5,2.5):
                try:
                    e=T(b,nt,ng,s,x,'Ep',row); D=T(b,nt,ng,s,x,'R',row)-e; A={o:T(b,nt,ng,s,x,o,row)-e for o in ob}
                    er=sum(E(b,nt,ng,s,x,o,row) for o in ob+['Ep','R'])
                    print(row,b,s,'%g'%x,nt,ng,'A_G/E %.3g'%(A['Ep+G']/e),'D/E %.3g'%(D/e),'(D-sum)/E %.2g'%((D-sum(A.values()))/e),'err/E %.2g'%(er/abs(e)))
                except KeyError as k: print(row,b,s,x,nt,ng,'missing',k); break
for row in('mixed','phase'):
    ngs=sorted({k[2] for k in rec if k[-1]==row and k[-2]=='Ep+G' and k[1]==1.5})
    for b in(0.0,0.2):
        for ng in ngs:
            v=[(abs((T(*k)-T(*k[:5],'Ep',row))/T(*k[:5],'Ep',row)),k[3],k[4],abs((T(*k[:5],'R',row)-T(*k[:5],'Ep',row))/T(*k[:5],'Ep',row))) for k in rec if k[0]==b and k[1]==1.5 and k[2]==ng and k[-2]=='Ep+G' and k[-1]==row and k[4]>=300]
            if v: print(row,b,ng,len(v),'median %.4g max %.4g at %s'%(median(q[0] for q in v),*[max(v)[0],max(v)[1:3]]),'D median %.4g max %.4g'%(median(q[3] for q in v),max(q[3] for q in v)))
