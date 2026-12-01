"""08 Part A'' copy-back: classify the Mac Studio inventory (Part A's classify.py, adapted to Part A'')."""
import collections
import json
import sys

S = sys.argv[1]
inv = [l.rstrip("\n").split("\t") for l in open(f"{S}/inventory.tsv")]
blobs = {}
for l in open(f"{S}/git_blobs.tsv"):
    b, p = l.rstrip("\n").split("\t", 1)
    blobs.setdefault(b, p)
kept = {}
for l in open(f"{S}/KEPT_ON_MAC_STUDIO.txt"):
    if l.startswith("#") or not l.strip():
        continue
    sha, size, path = l.split(None, 2)
    kept[path.strip().replace("/Users/ds283/Documents/Code/SecondaryGWKit/", "")] = (sha, int(size))
M = "var/levin-phase-floor-08/measurement-add/"
calls = ["a2_R_c-1e-7-0-13757-5", "a2_R_c-1e-8-0-13757-5", "a2_R_a_W2-0-12977-5", "a2_R_a_W2-0-12977-5~o",
         "a2_R_a_R2-21", "a2_R_a_R2-27", "a2_R_a_R2-23"] + [f"cap_h-{r}-{u}_g{g}" for r in ("1e-7", "1e-8")
         for u, g in (("0-33853", 4), ("0-12591", 5), ("3-37337", 1), ("0-12977", 3), ("0-33699", 4), ("3-13905", 2), ("3-13905", 3))]
review = {f"{M}out/replays/VKDH5/{c}.json" for c in calls}
review |= {f"{M}out/replays/{v}/a2_d_h-{r}-2-1577_a18.json" for v in ("VKDH5", "VKDV") for r in ("1e-7", "1e-8")}
cls = collections.defaultdict(list)
bad = []
for sha, size, blob, path in inv:
    size = int(size)
    if path in kept:
        if kept[path] != (sha, size):
            bad.append(("kept mismatch", path))
        cls["kept"].append((sha, size, path))
        continue
    if path.startswith(M + "out/replays/"):
        cls["replays"].append((sha, size, path))
        if path in review:
            cls["copy"].append((sha, size, path))
        continue
    if path.startswith(M + "state/knots/"):
        cls["knots"].append((sha, size, path))
        continue
    if size > 0 and blob in blobs:
        cls["dup"].append((sha, size, path, blobs[blob]))
        continue
    if size > 2 * 1024 * 1024 or path.endswith(".pkl"):
        bad.append(("big/pkl not in KEPT", path, size))
    cls["copy"].append((sha, size, path))
print("missing review:", sorted(review - {p for _, _, p in cls["copy"]}))
print("kept listed", len(kept), "found", len(cls["kept"]))
for k, v in cls.items():
    print(k, len(v), sum(x[1] for x in v))
print("bad:", bad[:20], len(bad))
json.dump(dict(cls), open(f"{S}/classes.json", "w"))
dirs = collections.Counter(path.rsplit("/", 1)[0] for _, _, path, _ in cls["dup"])
print("dups by dir:", dirs.most_common(20))
cd, cs = collections.Counter(), collections.Counter()
for sha, size, path in cls["copy"]:
    k = "/".join(path.split("/")[:5]) if path.startswith(M) else "/".join(path.split("/")[:3])
    cd[k] += 1
    cs[k] += size
for k in sorted(cd):
    print(f"  {cd[k]:6d} {cs[k]:11d} {k}")
