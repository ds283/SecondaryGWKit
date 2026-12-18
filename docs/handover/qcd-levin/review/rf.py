"""handover prompt 26, the review's check 6: re-run tools/filon_reference.py's reference reading (route B, FCC at
resolution 2, the reading the record uses as the reference) on one captured call, compare it with the agent's
(out/refs/<name>.json) by hex and at 30 digits, and recompute the true error and the verdict against the declared
error with mpmath here (rules.md section 5), from the capture's own value and abserr and the agent's scatter.
The capture is loaded with harness26.load_record (the guard of log deviation 7; it changes nothing it loads).
Usage (from the main checkout): PYTHONPATH=.:var/handover-26/scripts python -B var/handover-26/review/rf.py NAME"""

import json
import sys
import time
from pathlib import Path

import mpmath as mp

import tools.filon_reference as FR
from harness26 import load_record

name = sys.argv[1]
H = Path("var/handover-26")
cap = next(H.glob(f"state/captures/*/{name}.pkl"))
agent = json.loads((H / "out" / "refs" / f"{name}.json").read_text())
call = load_record(str(cap))
a, b = (float(v) for v in call["x_span"])
edges = [a] + [float(v) for v in (call["kw"].get("knots") or [])] + [b]
t0 = time.perf_counter()
r = FR.reading(call, "fcc", 2, route="B", edges=edges, workers=1, call_source=("harness26", "load_record", (str(cap),)))
wall = time.perf_counter() - t0
ag = next(x for x in agent["readings"] if x["impl"] == "fcc" and x["res"] == 2)
mp.mp.dps = 30
v = mp.mpf(float.fromhex(call["value"]))
e = mp.mpf(float.fromhex(call["abserr"]))
ref = mp.mpf(r["value_30"])
S = mp.mpf(agent["scatter"])
d = abs(v - ref)
verdict = "honest" if d + S <= e else ("dishonest" if d - S > e else "between")
print(json.dumps(dict(name=name, capture=str(cap), wall_s=round(wall, 1), mine_hex=r["value_hex"], agent_hex=ag["value_hex"],
                      same_hex=r["value_hex"] == ag["value_hex"], mine_30=r["value_30"], agent_30=ag["value_30"],
                      true_error=mp.nstr(d, 6), declared=mp.nstr(e, 6), scatter=mp.nstr(S, 6), verdict=verdict),
                 indent=1))
