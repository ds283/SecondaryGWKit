import re
from collections import Counter
txt = open('out/q6_flipped.txt').read()
parts = txt.split('== False->False')
for name, t in (('False->True', parts[0]), ('False->False', parts[1] if len(parts) > 1 else '')):
    print(name, 'points strictly inside the Q-b failing sub-interval:', Counter(re.findall(r"strictly inside: (\[[^\]]*\])", t)))
