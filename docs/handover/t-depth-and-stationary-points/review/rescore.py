"""Orchestrator's re-score of every sampled call from its raw readings (review item 8), by terms.md D.1."""
import json,glob,collections
from decimal import Decimal as D
W='var/handover-29a/'; rows={(r['model'],r['cls'],r['nth'],r['k'],r['q'],r['r'],r['z_r']):r for r in json.load(open(W+'out/refs_scores.json'))['rows']}
fs=[f for f in glob.glob('var/runs/handover-29a-stationary-refs-20270101T191149/cells/QCD_*.json')]+glob.glob('var/runs/handover-29a-stationary-refs-20270102T002006/cells/*.json')
c=collections.Counter(); off=[]; show=[]
for f in fs:
    d=json.load(open(f)); R={n:D(str(r['value_30'])) for n,r in d['readings'].items()}
    ref=R['fcc|2']; parts=dict(scatter=max(R.values())-min(R.values()),noise=D(str(d['readings']['fcc|2']['tmap']['fit_noise_1sigma'])))
    parts['halved']=sum((abs(D(str(s['halved']['value_30']))-D(str(s['edges']['value_30']))) for s in d['stretches']),D(0))
    parts['direct']=sum((max(abs(D(repr(s['direct|'+x]['value']))-D(str(s['edges']['value_30']))) for x in '12') for s in d['stretches']),D(0))
    parts['qawo']=sum((max(abs(D(str(s['qawo|'+x]['value_30']))-D(str(s['edges']['value_30']))) for x in '12') for s in d['stretches'] if 'qawo|1' in s),D(0))
    e=max(parts.values()); err=abs(D(repr(d['raw_value']))-ref); a=D(repr(d['raw_abserr']))
    v='confirmed' if err+e<=a else 'missed' if err-e>a else 'undecided'
    C=d['case']; r=rows.pop((C['model'],C['cls'],C.get('nth'),C['k'],C['q'],C['r'],C['z_r']))
    c[C['model'],bool(d['long']),v]+=1
    if v!=r['verdict'] or abs(float(err/a)-r['err_over_declared'])>1e-3*max(1e-3,r['err_over_declared']) or abs(float(e/a)-r['e_ref_over_declared'])>1e-3*float(e/a): off.append((f.split('/')[-1],v,r['verdict'],float(err/a),r['err_over_declared'],float(e/a),r['e_ref_over_declared']))
    if v!='confirmed' or (C['cls'] in('several','two or more') and len(show)<12): show.append((f.split('/')[-1],C['cls'],v,'err/decl %.4g'%(err/a),'e_ref/decl %.4g'%(e/a),{n:'%.2g'%(x/a) for n,x in parts.items()},sorted(R)))
print(len(fs),'files; unmatched',len(rows),'; classes',collections.Counter(json.load(open(f))['case']['cls'] for f in fs))
for k in sorted(c): print(k,c[k])
print('differ from the agent:',off)
for s in show: print(*s)
