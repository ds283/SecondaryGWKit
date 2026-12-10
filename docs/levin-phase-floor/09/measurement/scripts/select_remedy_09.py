"""levin-phase-floor prompt 09 Part A: the cancelling rows' remedy inputs (rules_09.md section 4; the divisor decided by
the user, state/remedy_decision_09.txt: C_sum). New in 09. Read only but for the two outputs.
Every unit of Part D's class R3a (rows_atol_d_all.json), in rows.json order by rtol; its divisor is its C_sum, as Part D
recorded it (a float). Writes UNITS_JSON (run_units_d.py's units form, uid g-<rtol>-<shard>-<serial>) and DIV_JSON
({"rtol_div": {uid: C_sum}}), and prints the projection inputs (the census seconds of those units).
Usage: python -B select_remedy_09.py UNITS_JSON DIV_JSON
"""

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_09 import FF, MEAS, ROWS_JSON, header_09, sha256  # noqa: E402


def main():
    up, dp = Path(sys.argv[1]), Path(sys.argv[2])
    p_cls = FF / "out/analysis/rows_atol_d_all.json"
    p_dec = MEAS / "state/remedy_decision_09.txt"
    hdr = header_09(__file__, "levin-phase-floor 09 Part A: the remedy's units and divisors", [p_cls, p_dec, ROWS_JSON])
    cls = json.loads(p_cls.read_text())
    order = {r["name"]: i for i, r in enumerate(json.loads(ROWS_JSON.read_text())["rows"])}
    units = sorted((u for u, v in cls.items() if v["class"] == "R3a"), key=lambda u: (cls[u]["rtol"], order[cls[u]["row"]]))
    div = {}
    out = []
    for u in units:
        c = cls[u]["C_sum"]
        if not (c is not None and c >= 1.0):
            raise SystemExit(f"{u}: C_sum {c}")
        uid = "g-" + u.split("-", 1)[1]
        div[uid] = c
        out.append({"uid": uid, "unit": u, "C_sum": c})
    up.write_text(json.dumps({"header": hdr, "units": out}, indent=1))
    dp.write_text(json.dumps({"header": hdr, "rtol_div": div}, indent=1))
    n = collections.Counter(cls[u]["rtol"] for u in units)
    cs = sorted(div.values())
    print(f"units {len(units)} {dict(n)}; C_sum min {cs[0]:.4g} median {cs[len(cs) // 2]:.4g} max {cs[-1]:.4g}")
    for p in (up, dp):
        print(f"{sha256(p)}  {p.name}")


if __name__ == "__main__":
    main()
