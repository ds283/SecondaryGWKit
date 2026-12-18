# handover prompt 26: checks of figures quoted in verification.md (inline, saved)
import re, json, glob, math
from collections import Counter
txt = open('out/q6_flipped.txt').read()
ft = txt.split('== False->True')[1].split('== False->False')[0] if '== False->False' in txt else txt.split('== False->True')[1]
w = [float(x) for x in re.findall(r'Q-b sub \d+ \[[^\]]+\] width ([\d.]+)', ft)]
print('Q6 False->True: Q-b failing groups', len(w), 'width min %.4g max %.4g' % (min(w), max(w)))
q5 = open('out/q5_requests.txt').read().split('## 2.')[1].split('## 3.')[0]
conv = Counter(l.split('||')[1].split('|')[1].strip() for l in q5.splitlines() if '||' in l and l.strip().startswith('0x'))
print('Q-b enclosing group converged, over the 76:', conv)
# share ranks among the row's distinct shares (replay)
rows = {}
for p in glob.glob('out/replay/*.jsonl'):
    for l in open(p):
        r = json.loads(l); rows[tuple(r['key'])] = r
ranks = []
for k, r in rows.items():
    g = [c for c in r['calls'] if c['kind'] == 'group']
    sh = sorted({float.fromhex(c['atol']) for c in g})
    for c in g:
        if not c['converged']:
            ranks.append((sh.index(float.fromhex(c['atol'])) + 1, len(sh)))
print('failing share rank (rank, n distinct):', sorted(Counter(ranks).items()))
