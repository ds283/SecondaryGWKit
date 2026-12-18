"""handover prompt 26, the review's check 4: the three re-replayed rows (review/review{0,1,2}.jsonl, replay26.py
re-run under the spec name review*, moved here from out/replay/) against (i) Q-a's reading read by review/rv.py's own
loader, by hex: total, total_abserr, both flags; (ii) the replay's own comparison with the store (every group's value
and abserr); (iii) the registered run's record of the same row, call for call. Usage (var/handover-26): python3 -B review/rr.py"""
import json, glob, sys
sys.argv = ["rv"]
from pathlib import Path
import importlib.util
spec = importlib.util.spec_from_file_location("rvload", "review/rv.py")
src = Path("review/rv.py").read_text().split("A = load(")[0]
ns = {}
exec(compile(src, "rv_loader", "exec"), ns)
A = ns["load"](Path("../handover-24/readings/Q-a.jsonl.gz"))
fx = ns["fx"]
old = {}
for p in glob.glob("out/replay/*.jsonl"):
    for l in open(p):
        r = json.loads(l); old[tuple(r["key"])] = r
for p in sorted(glob.glob("review/review*.jsonl")):
    for l in open(p):
        r = json.loads(l)
        k = tuple(float.fromhex(x) for x in r["key"])
        a = A[k]
        res = r["result"]
        rd = dict(total=fx(a["total"]).hex(), total_abserr=fx(a["total_abserr"]).hex(),
                  total_converged=a["total_converged"], total_within_request=a["total_within_request"])
        eq_reading = all(res[x] == rd[x] for x in rd)
        o = old[tuple(r["key"])]
        strip = lambda cs: [{kk: v for kk, v in c.items() if kk not in ("wall", "capture", "capture_sha256")} for c in cs]
        same_calls = strip(r["calls"]) == strip(o["calls"])
        print(f"{p} {'/'.join(r['key'])}: reproduces (replay vs store) {r['compare']['reproduces']}, groups compared "
              f"{r['compare']['n_groups_compared']}, mismatches {r['compare']['mismatches']}; equals the reading by hex "
              f"(total, total_abserr, both flags) {eq_reading}; result equals the registered run's {res == o['result']}; "
              f"every call's value, abserr, converged, counts equal the registered run's {same_calls}; compute {r['t_compute']:.0f} s")
