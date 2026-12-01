"""levin-phase-floor prompt 08 Part A (section 2.5): the replay list. New in 08 Part A.
- every call of Part A''s V93T10 replay set (``a2:<record name>``, 4,220);
- refs7's seven calls at both rtols, and (Rb)'s 30 at both rtols (``cap:<manifest>#<k>``, from this Part's capture
  manifests; a call with no capture yet is listed in the output as missing).
Writes state/sids_replay.txt and state/sids_replay_missing.json. Usage: python -B make_sids_08.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import A2_DIR, ROOT  # noqa: E402

REFS7 = [("0-33853", 4), ("0-12591", 5), ("3-37337", 1), ("0-12977", 3), ("0-33699", 4), ("3-13905", 2), ("3-13905", 3)]
out, miss_p = ROOT / "state" / "sids_replay.txt", ROOT / "state" / "sids_replay_missing.json"
if out.exists():
    raise SystemExit(f"{out} exists")
sids = [f"a2:{p.stem}" for p in sorted((A2_DIR / "out" / "replays" / "V93T10").glob("*.json"))]
caps = {}
for mp in sorted((ROOT / "state" / "captures").glob("*/captures_*.json")):
    for k, e in enumerate(json.loads(mp.read_text())["captures"]):
        if not e.get("error") and e["matched"]:
            caps.setdefault((e["unit"], e["index"]), f"cap:{mp}#{k}")
rb = json.loads((ROOT / "state" / "selection_rb.json").read_text())
want = [(row, i) for row, i in REFS7] + [("-".join(r["uid"].split("-")[-2:]), r["index"])
                                         for s in rb["strata"].values() for r in s["drawn"]]
missing = []
for row, i in want:
    for rt in ("1e-7", "1e-8"):
        s = caps.get((f"h-{rt}-{row}", i))
        if s is None:
            missing.append([f"h-{rt}-{row}", i])
        else:
            sids.append(s)
out.write_text("\n".join(sids) + "\n")
miss_p.write_text(json.dumps(missing))
print(f"{len(sids)} sids; {len(missing)} calls without a capture yet")
