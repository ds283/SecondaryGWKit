import json,sys,glob,numpy as np
a,b=json.load(open(sys.argv[1])),json.load(open(sys.argv[2])); o=[];n=0
def w(x,y,p):
    global n
    if isinstance(x,dict) and isinstance(y,dict):
        for q in set(x)|set(y):
            if 'wall' in q or q in('timings','provenance'): continue
            if q not in x or q not in y: o.append((p+'/'+q,'one side only'))
            else: w(x[q],y[q],p+'/'+q)
    elif isinstance(x,list) and isinstance(y,list):
        if len(x)!=len(y): o.append((p,'length'))
        for i,(u,v) in enumerate(zip(x,y)): w(u,v,p+'/%d'%i)
    else:
        n+=1
        if x!=y: o.append((p,str(x)[:70],str(y)[:70]))
w(a,b,''); print(sys.argv[2].split('/')[-1],'leaves compared',n,'differences apart from timings and provenance:',len(o),o[:8])
ra,rb=(sys.argv[i][:-5]+'.rows.npz' for i in(1,2))
import os
if os.path.exists(ra) and os.path.exists(rb):
    A,B=np.load(ra),np.load(rb); print('  kept rows identical:',A.files==B.files and all(np.array_equal(A[f],B[f],equal_nan=True) for f in A.files),len(A.files))
