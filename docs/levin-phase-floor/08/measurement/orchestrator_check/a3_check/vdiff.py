import difflib, ast, json, hashlib, glob, collections
W="/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-b97e619/AdaptiveLevin/levin_quadrature.py"
B="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/"
base=open(W).read().splitlines()
vj=json.load(open(B+"state/variants_08.json"))["variants"]
def funcs(src):
    t=ast.parse(src); out=[]
    for n in ast.walk(t):
        if isinstance(n,(ast.FunctionDef,ast.ClassDef)): out.append((n.lineno,n.end_lineno,n.name))
    return out
for V,e in vj.items():
    p=e["path"]; s=open(p).read(); h=hashlib.sha256(s.encode()).hexdigest()
    # module sha in replay records
    shas=collections.Counter(json.load(open(f))["header"]["module_sha256"] for f in glob.glob(B+f"out/replays/{V}/*.json")[:50])
    new=s.splitlines()
    sm=difflib.SequenceMatcher(None,base,new,autojunk=False)
    add=dele=0; touched_new=set(); touched_base=set()
    fn_new=funcs(s); fn_base=funcs(open(W).read())
    def enclosing(fl,ln):
        c=[f for f in fl if f[0]<=ln<=f[1]]
        return min(c,key=lambda f:f[1]-f[0])[2] if c else "<module>"
    for tag,i1,i2,j1,j2 in sm.get_opcodes():
        if tag=="equal": continue
        dele+=i2-i1; add+=j2-j1
        for ln in range(j1+1,j2+1): touched_new.add(enclosing(fn_new,ln))
        for ln in range(i1+1,i2+1): touched_base.add(enclosing(fn_base,ln))
        if tag in("insert","replace") and j2==j1: pass
    # anchor for pure insertions
    print(V, "sha ok", h==e["sha256"], "replay module shas", dict((k[:10],v) for k,v in shas.items()), "file sha", h[:10], "+%d -%d"%(add,dele))
    print("   functions touched (new side):", sorted(touched_new), " (base side):", sorted(touched_base))
# pairwise between variants
names=list(vj)
src={V:open(vj[V]["path"]).read().splitlines() for V in names}
for a in names:
    for b in names:
        if a<b:
            d=[l for l in difflib.unified_diff(src[a],src[b],lineterm="",n=0) if l[:1] in "+-" and not l.startswith(("+++","---"))]
            print("pair",a,b,len(d), d[:6] if len(d)<=6 else "")
