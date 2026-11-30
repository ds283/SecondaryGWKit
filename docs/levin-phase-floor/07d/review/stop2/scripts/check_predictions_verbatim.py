"""Orchestrator's check (07d Part C, stop 2): each verbatim block of census/state/predictions.md equals the prompt's
stated line range exactly. usage: check_predictions_verbatim.py <predictions.md> <prompt.md>"""
import hashlib, re, sys
pr, pm = open(sys.argv[1]).read(), open(sys.argv[2]).read().split("\n")
print("script", hashlib.sha256(open(__file__, 'rb').read()).hexdigest())
for p in sys.argv[1:3]: print("input", p, hashlib.sha256(open(p, 'rb').read()).hexdigest())
pat = re.compile(r"lines (\d+)–(\d+), at h `80804e75`, copied unchanged between the two marker lines\.\)\n\n<!-- begin verbatim -->\n(.*?)\n<!-- end verbatim -->", re.S)
n = 0
for a, b, body in pat.findall(pr):
    n += 1; want = "\n".join(pm[int(a) - 1:int(b)])
    print(f"lines {a}-{b}: equal {body == want} ({len(body.splitlines())} lines)")
print("blocks", n)
