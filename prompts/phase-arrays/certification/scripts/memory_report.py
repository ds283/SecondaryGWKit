"""phase-arrays prompt 02: the peak resident memory (ps rss) of each of a build's processes, from the
once-a-minute samples of wait_and_watch.sh. Usage: memory_report.py MEMORY.tsv ..."""

import collections
import re
import sys

for path in sys.argv[1:]:
    peak, names, times = (
        collections.defaultdict(int),
        collections.defaultdict(set),
        set(),
    )
    with open(path) as f:
        next(f)
        for line in f:
            t, pid, _, rss, cmd = line.rstrip("\n").split("\t", 4)
            times.add(t)
            peak[pid] = max(peak[pid], int(rss))
            names[pid].add(cmd.strip()[:60])
    print(f"# {path}: {len(times)} samples, {min(times)} to {max(times)}")
    print("pid | peak rss MB (1e6 bytes) | titles seen")
    for pid in sorted(peak, key=peak.get, reverse=True):
        if any(re.match(r"(ray::|.*default_worker)", n) for n in names[pid]):
            print(
                f"{pid} | {peak[pid] * 1024 / 1e6:.0f} | {'; '.join(sorted(names[pid]))}"
            )
