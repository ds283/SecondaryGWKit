"""Review: every C-a, C-b, C-c pick recomputed. C-b, C-c from the (r8-checked) per-k figures; C-a's counts from the saved cells (LambdaCDM, plain)."""
import json,gzip,glob,numpy as np
d=json.load(open('var/handover-29/out/partB.json')); bad=n=0
val=lambda c,q:(np.nan if not c.get(q) else c[q]['v'])
key=lambda a:float(a[a.index('(')+1:a.index(')')])
for name,C in d['criteria'].items():
    m,fam,dep=name.split('/')[0],name.split('/')[1],name.split('/')[2].split(',')[0]
    plain='plain' in name; ks=[k for k in d['cells'][m] if not(m=='QCD' and 'pick' in name and float(k)>6.8e7)]
    assert len(ks)==C['k_judged'],name
    arr=sorted((a for a in d['cells'][m][ks[0]] if a.startswith(fam+'(') and a.endswith('/'+dep)),key=key)
    T={a:np.array([[val(p if plain else p['away'],q) for q in('E_num','E_rep','E_cons')] for p in (d['cells'][m][k][a] for k in ks)],float) for a in arr}
    for q,f in(('minimax_median',np.nanmedian),('minimax_largest',np.nanmax)):
        v={a:f(T[a][:,2]) for a in arr}; lo=min(v,key=v.get); tied=[a for a in arr if v[a]<=2*v[lo]]; n+=1
        if (lo,tied)!=(C[q]['least_at'],C[q]['tied']): bad+=1; print('DIFF',name,q,lo,tied,C[q])
    r={a:np.nanmedian(T[a][:,1])/np.nanmedian(T[a][:,0]) for a in arr}
    for q,x in(('strict',1),('within_tie',2),('clear',.5)):
        ok=[a for i,a in enumerate(arr) if all(r[b]<=x for b in arr[i:])]; got=ok[0] if ok else None; n+=1
        if got!=C['crossing'][q] and not(got is None and 'not' in str(C['crossing'][q]).lower()): bad+=1; print('DIFF',name,q,got,C['crossing'][q])
print('minimax and crossing picks compared',n,'different',bad)
cnt={}
for f in glob.glob('var/handover-29/state/partB_cells/LambdaCDM__*.data.json.gz'):
    D=json.load(gzip.open(f)); a=D['arrays']; g=lambda s:np.array([np.nan if v is None else v for v in a[int(s[1:])]],float); z=g(D['mid']['z']); fail={}
    for b in D['builds']:
        r=str(b['row'])
        if D['rows'][b['row']]['kind'] in('lowest','nearest 8') or b['G'] is None or r not in D['prod']: continue
        G,A,p,w=g(D['ref'][r]['G']),g(D['ref'][r]['A']),g(D['prod'][r]),g(b['G']); s=np.isfinite(w)
        if b['type']=='mixed': s&=z<b['cross']
        s&=np.isfinite(p)
        if not s.any(): continue
        ratio=np.max(np.abs(w-G)[s]/A[s])/np.max(np.abs(p-G)[s]/A[s])
        for x in(5,10,20):
            for name in b['arrangements']: fail.setdefault((name,x),False); fail[name,x]|=ratio>x
    for q,v in fail.items(): cnt[q]=cnt.get(q,0)+(not v)
for name in('joined/N','joined/6'):
    C=d['criteria'][f'LambdaCDM/{name}, plain']; 
    dif=[(a,x,cnt[a,x],v) for a,B in C['bar_counts'].items() for x,v in((x,B[f'{x}x']) for x in(5,10,20)) if cnt.get((a,x))!=v]
    print(name,'bar counts compared',3*len(C['bar_counts']),'different',len(dif),dif[:6],'today',[cnt['today/6',x] for x in(5,10,20)],C['bar'])
