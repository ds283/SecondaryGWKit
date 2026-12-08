"""08 Part C copy-back: classify the Mac Studio inventory against the agents' kept lists (07d's method)."""
import collections, json, re, sys
V = "var/levin-phase-floor-08/"
inv, links = [], []
for l in open("inventory.tsv"):
    f = l.rstrip("\n").split("\t")
    if f[0] == "SYMLINK":
        links.append((f[3], f[4])); continue
    inv.append((f[0], int(f[1]), f[2], f[3]))
blobs = {}
for l in open("git_blobs.tsv"):
    b, p = l.rstrip("\n").split("\t", 1); blobs.setdefault(b, p)

kept = {}  # path -> (sha, size, list)
def entries(fn):
    sect = None
    for l in open(fn):
        if l.startswith("##"):
            sect = l; yield ("SECT", l); continue
        if l.startswith("#") or not l.strip(): continue
        p = l.split(None, 2)
        if len(p) == 3 and len(p[0]) == 64 and p[1].isdigit(): yield (p[0], int(p[1]), p[2].strip(), sect)
for fn, base in [("lists/KEPT_rehearsal.txt", ""), ("lists/KEPT_review.txt", V + "review/"),
                 ("lists/KEPT_review_sine.txt", V + "review/sine/"), ("lists/KEPT_review_refs8.txt", "")]:
    for e in entries(fn):
        if e[0] == "SECT": continue
        sha, size, path, _ = e
        kept[base + path if not path.startswith("var/") else path] = (sha, size, fn)
sect = None
for l in open("lists/KEPT_census.txt"):
    m = re.match(r"## run directory (var/runs/\S+/)", l)
    if m: sect = m.group(1); continue
    if l.startswith("## pickles"): sect = V + "census/"; continue
    if l.startswith("#") or not l.strip(): continue
    q = l.split(None, 2)
    if not (len(q) == 3 and len(q[0]) == 64 and q[1].isdigit()): continue
    sha, size, path = q; path = path.strip()
    full = path if path.startswith("var/") else (sect + path.split("/", 1)[1] if sect.startswith("var/runs/") and path.startswith(sect.split("/")[2]) else sect + path)
    kept[full] = (sha, int(size), "lists/KEPT_census.txt")

group_dirs = [V + "rehearsal/extract/", V + "rehearsal/state/capture/", V + "rehearsal/state/inputs/"]
RUNSMALL = {"manifest.json", "status.json", "stdout.log", "stderr.log"}
cls = collections.defaultdict(list); bad = []
seen = set()
for sha, size, blob, path in inv:
    seen.add(path)
    if path in kept:
        if kept[path][:2] != (sha, size): bad.append(("kept mismatch", path))
        cls["kept_list"].append((sha, size, path)); continue
    if any(path.startswith(g) for g in group_dirs):
        cls["kept_group"].append((sha, size, path)); continue
    if path.startswith("var/runs/"):
        name = path.split("/")[2]
        if "-census-" in name and path.split("/")[-1] not in RUNSMALL:
            bad.append(("census run file not in list", path))
        cls["runs_to_laptop"].append((sha, size, path)); continue
    if size > 0 and blob in blobs:
        cls["dup"].append((sha, size, path, blobs[blob])); continue
    if size > 2 * 1024 * 1024 or path.endswith(".pkl"):
        bad.append(("big/pkl not kept", path, size))
    cls["copy"].append((sha, size, path))
missing = sorted(set(kept) - seen)
print("kept entries", len(kept), "missing on disk:", len(missing), missing[:5])
for k, v in cls.items(): print(k, len(v), sum(x[1] for x in v))
print("bad", len(bad)); [print("  ", b) for b in bad[:30]]
print("links", len(links))
json.dump({k: v for k, v in cls.items()}, open("classes.json", "w"))
cd, cs = collections.Counter(), collections.Counter()
for sha, size, path in cls["copy"]:
    k = "/".join(path.split("/")[:4]); cd[k] += 1; cs[k] += size
for k in sorted(cd): print(f"  {cd[k]:6d} {cs[k]:11d} {k}")
