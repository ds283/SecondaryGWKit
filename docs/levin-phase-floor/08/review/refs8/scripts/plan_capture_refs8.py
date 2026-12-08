"""levin-phase-floor prompt 08, refs8 (new in refs8): the capture's plan, one command for run_refs8.py (08 Part A's
driver, cwd the worktree): x1_capture_refs8.py on state/selection_refs8.json (the 55 calls, 53 units), six workers at
most (units sharing a k_key in one worker, at most 20, as refs7), into state/capture/ and out/capture_refs8.json. It is
registered because its longest worker (k_key 1:102, 19 units whose 08 census walls sum to 802 s) is projected past ten
minutes. Projected 1,000 s (the longest worker's census unit walls plus its integrand cache); backstop 3,600 s.
Writes state/plan_capture_refs8.json (refusing to overwrite). Usage: python -B plan_capture_refs8.py
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from prov import header, sha256  # noqa: E402

TREE = "/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43"
PY = "/Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python"


def main():
    plan_p = ROOT / "state" / "plan_capture_refs8.json"
    if plan_p.exists():
        raise SystemExit(f"{plan_p} exists")
    sel = ROOT / "state" / "selection_refs8.json"
    job = {"name": "x1_capture_refs8", "pythonpath": TREE, "projected_s": 1000.0,
           "argv": [PY, "-B", str(HERE / "x1_capture_refs8.py"), str(sel), str(ROOT / "state" / "capture"),
                    str(ROOT / "out" / "capture_refs8.json"), "--workers", "6"]}
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 08 refs8: the capture's plan", [sel])
    plan = {"label": "refs8-capture", "header": hdr, "backstop_s": 3600.0, "backstop_divisor": 1, "check_after_s": 1800.0,
            "stages": [{"name": "capture", "max_parallel": 1, "jobs": [job]}]}
    plan_p.write_text(json.dumps(plan, indent=1))
    for l in hdr:
        print(l)
    print(f"wrote {plan_p} {sha256(plan_p)}")


if __name__ == "__main__":
    main()
