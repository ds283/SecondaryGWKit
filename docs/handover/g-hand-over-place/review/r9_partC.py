"""Review: Part C as-built cells at (N_T, N_G) = (1.5, 3.5) against 28a's checkpoint, by float.hex; every record's SHA, tree and script hashes."""
import json,hashlib,sys
from pathlib import Path
R=Path(sys.argv[1]); S=Path('var/handover-29/scripts')
rec=lambda p:[json.loads(l) for l in open(p)]
a={(d['b'],d['N'],d['object'],d['shape'],float(d['x_resp'])):d for d in (r['data'] for r in rec('docs/handover/t-hand-over-place/out/run-fixture/checkpoint.jsonl')) if 'object' in d}
n=bad=0; st={}; rows=rec(R/'checkpoint.jsonl'); now={}
for r in rows:
    d=r['data']; st[d['unit_status']]=st.get(d['unit_status'],0)+1
    assert r['git_head']=='9329bfa543607e0f09ee93bf7f84d313a084a149' and r['git_dirty'] is False,r['unit']
    for k,v in d['stamp'].items():
        now.setdefault(k,hashlib.sha256((S/k).read_bytes()).hexdigest()); assert now[k]==v,(r['unit'],k)
    if '|NG=3.5|' in r['unit'] and r['unit'].endswith('mixed') and d['unit_status']=='ok':
        o=a.get((d['b'],d['N'],d['object'],d['shape'],float(d['x_resp'])))
        if o is None: continue
        n+=1; bad+=any(float(o[q]).hex()!=float(d[q]).hex() for q in('total','total_abserr','numeric_quad','WKB_Levin'))
print('records',len(rows),st,'| provenance holds | controls compared',n,'different',bad)
