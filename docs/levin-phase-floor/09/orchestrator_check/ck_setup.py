"""levin-phase-floor 09, laptop orchestrator's re-runs: writes the units files, and nothing else, into
var/levin-phase-floor-09/orchestrator_check/ (created here; it must not exist). Units chosen from ck_select.out, each
under a second of census compute (rows.jsonl's rebuild_s + wall_s) but for h-1e-8-2-34875 (14 s):
- base (08's settings): h-1e-7-2-33383 (B7, one group call), h-1e-8-2-34875 (B1, 7 group, 16 analytic),
  h-1e-7-3-753 (B5, 2 group, 16 analytic);
- (b) and (c): h-1e-7-2-33383 (B7) and h-1e-8-2-33457 (B6, 3 group calls, 2 changed by each);
- numeric_quad with full_output (the agent's F2 route): h-1e-8-3-914 (quad's limit message), h-1e-8-3-782 (round-off
  message), h-1e-7-3-480 (B7, none); entries copied from the agent's state/units_nq_09.json, cref false;
- C-ref with a rule of the orchestrator's: h-1e-7-0-33549 (a D-rtol mover, R0) and h-1e-7-3-186 (a control, R0),
  entries copied likewise, cref true, as a work spec for nq_replay_09.work.
Run: ssh macstudio-tunnel 'cd <main> && venv/bin/python -B -' < ck_setup.py
"""

import json
from pathlib import Path

MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
OC = MAIN / "var/levin-phase-floor-09/orchestrator_check"
MEAS = MAIN / "var/levin-phase-floor-09/measurement"
OC.mkdir(exist_ok=False)
(OC / "units_base.json").write_text(json.dumps({"units": [{"uid": u} for u in (
    "g-1e-7-2-33383", "g-1e-8-2-34875", "g-1e-7-3-753")]}, indent=1))
(OC / "units_bc.json").write_text(json.dumps({"units": [{"uid": u} for u in ("g-1e-7-2-33383", "g-1e-8-2-33457")]},
                                             indent=1))
nq = {u["uid"]: u for u in json.loads((MEAS / "state/units_nq_09.json").read_text())["units"]}
sel = [dict(nq[u], cref=False) for u in ("h-1e-8-3-914", "h-1e-8-3-782", "h-1e-7-3-480")]
(OC / "units_nq.json").write_text(json.dumps({"units": sel}, indent=1))
cref = [dict(nq[u], cref=True) for u in ("h-1e-7-0-33549", "h-1e-7-3-186")]
if not all(nq[u]["cref"] for u in ("h-1e-7-0-33549", "h-1e-7-3-186")):
    raise SystemExit("not the agent's C-ref units")
(OC / "cref").mkdir()
(OC / "cref/spec.json").write_text(json.dumps({"name": "ck-cref", "out_dir": str(OC / "cref"), "units": cref}))
for p in sorted(OC.rglob("*")):
    print(p.relative_to(MAIN), p.stat().st_size if p.is_file() else "dir")
