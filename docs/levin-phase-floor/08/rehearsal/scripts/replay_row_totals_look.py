"""prompt 08 r34: every replayed unit's total, total_abserr and analytic_rad against R34's (state/replay_rows.json) in
float.hex, 864 of 864 expected; Ray initialised or not per worker. Read only; imports replay08_r34's load_units only."""
import hashlib, json, sys
from collections import Counter
from pathlib import Path
Z = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/rehearsal")
sys.path.insert(0, str(Z / "scripts" / "capture"))
from replay08_r34 import load_units  # noqa: E402
print(f"# script {Path(__file__).resolve()} sha256 {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}")
rows = json.loads((Z / "state" / "replay_rows.json").read_text())["rows"]
units = load_units(Z / "state" / "capture" / "replay")
c, bad, ray = Counter(), [], Counter()
for e in rows:
    u, bye, _ = units[f"h-1e-7-{e['R34']['shard']}-{e['R34']['serial']}"]
    ray[None if bye is None else str(bye.get("ray_initialized"))] += 1
    res = u.get("result") or {}
    for k in ("total", "total_abserr", "analytic_rad"):
        ok = u["status"] == "done" and (res.get(k) or {}).get("hex") == e["R34"][k]
        c[(k, ok)] += 1
        if not ok:
            bad.append((e["key"], k))
print(f"units {len(rows)}; equal in float.hex: {dict(sorted(c.items()))}; ray_initialized {dict(ray)}; not equal {bad[:20]}")
