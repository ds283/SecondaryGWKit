"""Final review (08 Part C; new in 08): the re-solved returned leaves outside X9's population that do not declare
D + |K - Q| (x9.json: 1 at 1e-7, 8 at 1e-8; descriptive.json: three calls), read from their region pickles (record
SHA-256 checked). Read only but for stdout. usage: python -I -B x9_nodecl.py"""
import hashlib, json, pickle
from pathlib import Path
import numpy as np
M = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var")
FIN = M / "levin-phase-floor-08/review/final"; RC = M / "runs/levin-phase-floor-08-census-20261202T184219"
print("script", hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
ix = json.load(open(FIN / "index08.json")); assert ix["sha256"] == "8817b441023af67303b99e2bddd43ddd44a857dea3372df6f3bccfc5324d5d22"
f = open(RC / "checkpoint.jsonl", "rb")
for key, i in (("0-14051@1e-7", 6), ("0-14051@1e-8", 6), ("0-14312@1e-8", 5)):
    e = ix["units"][key]; f.seek(e[0]); raw = f.read(e[1]); assert hashlib.sha256(raw).hexdigest() == e[2]
    d = json.loads(raw)["data"]
    with open(RC / d["pickle"], "rb") as g:
        g.seek(d["pickle_offset"]); rp = g.read(d["pickle_length"])
    assert hashlib.sha256(rp).hexdigest() == d["pickle_record_sha256"]
    r = [x for x in pickle.loads(rp)["regions"] if x["index"] == i][0]
    c = [x for x in d["calls"] if x["index"] == i][0]
    for j in np.nonzero(r["knot_m_08"] != -1)[0].tolist():
        print(key, i, "leaf", j, "type", int(r["type"][j]), "trusted", int(r["trusted"][j]), "value_kind", int(r["value_kind"][j]),
              "m", int(r["knot_m_08"][j]), "declared_resolution", float(r["declared_resolution"][j]), "D+T",
              float(r["knot_D_08"][j]) + abs(float(r["knot_K_08"][j]) - float(r["knot_Q_08"][j])), "abserr", float(r["abserr"][j]))
    print("  call converged", c["converged"], "budget", {k: c["budget"].get(k) for k in ("num_floor_limited", "budget_met")})
