"""Orchestrator's check (08 Part C, stop 2; adapted from 07d's check_predictions_verbatim.py, "prompt 08": two prompts,
the path read from each block's header): each verbatim block of census/state/predictions.md equals the stated prompt's
stated line range exactly. usage: check_predictions_verbatim_08.py <predictions.md> <tree root>"""
import hashlib, re, sys
from pathlib import Path
pr, root = open(sys.argv[1]).read(), Path(sys.argv[2])
print("script", hashlib.sha256(open(__file__, 'rb').read()).hexdigest())
print("input", sys.argv[1], hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest())
pat = re.compile(r"\(`([^`]+\.md)` lines (\d+)–(\d+), at h `2fe8c438`, copied unchanged between the two marker lines\.\)\n\n<!-- begin verbatim -->\n(.*?)\n<!-- end verbatim -->", re.S)
n = 0
for path, a, b, body in pat.findall(pr):
    n += 1; pm = (root / path).read_text().split("\n"); want = "\n".join(pm[int(a) - 1:int(b)])
    print(f"{path} lines {a}-{b}: equal {body == want} ({len(body.splitlines())} lines)")
print("blocks", n, "of", pr.count("<!-- begin verbatim -->"))
