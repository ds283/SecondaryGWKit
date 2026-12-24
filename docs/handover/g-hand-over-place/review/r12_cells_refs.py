"""Review items 6 and 10, and a count of flagged stationary points: two Part C cells re-run against the run's records; the 32 references re-scored from their readings, with the reviewer's own arithmetic."""
import json,sys
from decimal import Decimal as Dc, getcontext
from math import expm1
getcontext().prec=40
F='var/runs/handover-29-g-fixture-20261223T052227/cells/'; R='var/runs/handover-29-g-refs-20261223T052336/checkpoint.jsonl'
VOL={'elapsed','setup_time','check_time','integral_time','loadavg_before','loadavg_after','pid','reference_time','cell_wall','max_rss_MB','wall','seconds','offlist','K_seconds','time'}
def diff(a,b,p=''):
    if isinstance(a,dict) and isinstance(b,dict):
        return [x for k in sorted(set(a)|set(b),key=str) if k not in VOL for x in diff(a.get(k,'<none>'),b.get(k,'<none>'),p+'.'+str(k))]
    if isinstance(a,list) and isinstance(b,list) and len(a)==len(b): return [x for i,(s,t) in enumerate(zip(a,b)) for x in diff(s,t,f'{p}[{i}]')]
    return [] if a==b else [(p,a,b)]
for row,part in(('mixed','3.1'),('phase','3.1p')):
    a=json.load(open(F+f'{part}__b0.2__NT1.5__NG-0.5__together__980__R__{row}.json')); b=json.load(open(f'var/handover-29/review/cell/fix_{row}.json'))
    x=diff(a,b); print('re-run',row,'total',float(a['total']).hex()==float(b['total']).hex(),'groups',len(a['groups']),'non-timing differences',len(x),[(p,str(s)[:40],str(t)[:40]) for p,s,t in x[:6]])
by={}
for l in open(R):
    r=json.loads(l); d=r['data']; assert r['git_dirty'] is False and r['git_head'].startswith('9329bfa54')
    by.setdefault((d['shape'],d['b'],d['N_G'],d['label']),{})[d['impl'],d['res']]=d['reading']
n={}
for (s,b,ng,lab),rd in sorted(by.items()):
    c=json.load(open(F+f'3.1p__b{b:g}__NT1.5__NG{ng:g}__{s}__980__R__phase.json')); g,=[q for q in c['groups'] if q['label']==lab]
    v=[Dc(q['value_30']) for q in rd.values()]; ref=Dc(rd['fcc',2]['value_30']); sc=max(v)-min(v); e=abs(Dc(g['raw_value'])-ref); a=Dc(g['raw_abserr'])
    w='honest' if e+sc<=a else 'dishonest' if e-sc>a else 'between'; n[w]=n.get(w,0)+1
    print(s,b,ng,lab,len(rd),'err/declared %.3g scatter/declared %.3g'%(e/a,sc/a),w)
print(len(by),n)
