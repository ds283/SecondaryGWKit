"""08 Part C §C.0: the manifest of Part C's inputs, from the lists in git (run on the laptop from the repository root;
writes manifest.tsv beside this script, which check_inputs.py reads on the Mac Studio from stdin)."""
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
out = []


def add(group, sha, path):
    out.append(f"{group}\t{sha}\t{path}")


for l in open("docs/levin-phase-floor/07d/rehearsal/KEPT_ON_MAC_STUDIO.txt"):
    p = l.split()
    if len(p) == 3 and "var/datastores/levin-phase-floor-07d-r33" in p[2]:
        add("R33", p[0], p[2])
base = None
for l in open("docs/levin-phase-floor/07d/census/KEPT_ON_MAC_STUDIO.txt"):
    m = re.match(r"## run directory (var/runs/\S+/)", l)
    if m:
        base = m.group(1)
        continue
    if l.startswith("##"):
        base = None
        continue
    if l.startswith("#") or not l.strip():
        continue
    p = l.split()
    if base and len(p) == 3:
        rel = p[2].split("/", 1)[1] if p[2].startswith(base.split("/")[2]) else p[2]
        add("07d-census-run" if "census" in base else "07d-k0-run", p[0], base + rel)
for l in open("docs/levin-phase-floor/06e/review/checks/a3v2_copy_after.sha256"):
    p = l.split()
    if len(p) == 2:
        add("scratch", p[0], p[1])
for l in open("docs/levin-phase-floor/08/measurement-add/KEPT_REPLAYS_ON_MAC_STUDIO/VKDH5.txt"):
    p = l.split()
    if len(p) == 3 and not l.startswith("#"):
        add("VKDH5", p[0], p[2])
(HERE / "manifest.tsv").write_text("\n".join(out) + "\n")
print(Counter(x.split("\t")[0] for x in out))
