"""Review item 3: SHA, tree and script hashes on every record of every registered run; terms.md and its additions against the manifests."""
import json,hashlib,glob,os,re
from datetime import datetime,timezone
from pathlib import Path
H={}
for base in('var/handover-29/scripts','docs/handover'):
    for p in Path(base).rglob('*.py'): H.setdefault(hashlib.sha256(p.read_bytes()).hexdigest(),set()).add(p.name)
def hashes(x,k=''):
    if isinstance(x,dict):
        for a,b in x.items(): yield from hashes(b,a)
    elif isinstance(x,str) and re.fullmatch('[0-9a-f]{64}',x) and 'json' not in k: yield k,x
for R in sorted(glob.glob('var/runs/handover-29-*')):
    m=json.load(open(R+'/manifest.json')); s=json.load(open(R+'/status.json')); n=0; bad=[]; un={}
    f=R+'/checkpoint.jsonl'
    for l in open(f) if os.path.exists(f) else ():
        r=json.loads(l); n+=1
        if r.get('git_dirty') is not False or r['git_head']!='9329bfa543607e0f09ee93bf7f84d313a084a149' or r['script_sha256']!=m['script_sha256']: bad.append(r['unit'])
        for k,h in hashes(r):
            if h not in H: un[k]=un.get(k,0)+1
    print(os.path.basename(R),s['state'],'exit',s.get('exit_code'),'| dirty',m['git_dirty'],m['git_head'][:9],'| records',n,'bad',len(bad),'| driver now the same',m['script_sha256'] in H,'| hashes of no present script',un)
    print('    created',m['created'])
for p in sorted(glob.glob('var/handover-29/state/terms*')): print(os.path.basename(p),datetime.fromtimestamp(os.path.getmtime(p),timezone.utc).isoformat()[:19],hashlib.sha256(open(p,'rb').read()).hexdigest()[:8])
