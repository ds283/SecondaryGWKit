"""handover prompt 29, section 3.2: B2's stationary-point scan (unedited) on every whole-phase cell of section 3.2.  -> out/scan_small.json, .txt"""

import contextlib
import io
import json
import warnings
from pathlib import Path

import g29_fix_cell  # noqa: F401
import g29_fix as X
import g29_fix_rows as W
import d28_checks as K

if __name__ == "__main__":
    warnings.simplefilter("ignore")
    cells = [c for c in W.plan() if c[0] == "3.2" and c[-1] == "phase"]
    out, txt = [], []
    for _p, b, nt, ng, shape, x, obj, row in cells:
        with contextlib.redirect_stdout(io.StringIO()), X.g_setting(ng, "phase"), X.F.setting(0, []):
            K.b2_checks.C = K.Cells(b, nt, ladder={shape: [x]})
            ok, p = K.b2_checks.stationary(lambda *_: None)
        hit = [r for r in p["rows"] if r["sign_change"]]
        out.append(dict(b=b, N_T=nt, N_G=ng, shape=shape, x=x, object=obj, ok=ok, rows=len(p["rows"]), hits=hit))
        txt.append(f"b={b:g} N_T={nt:g} N_G={ng:g} {shape} {x:g} {obj}: {len(p['rows'])} rows, " + ("no sign change" if not hit else "; ".join(f"SIGN CHANGE {h['group']} ({h['regime']}) z = {h['z_at_min']:.6g} in [{h['z_min']:.6g}, {h['z_max']:.6g}]" for h in hit)))
        print(txt[-1], flush=True)
    d = Path(__file__).resolve().parent.parent / "out"
    (d / "scan_small.json").write_text(json.dumps(out, indent=1))
    (d / "scan_small.txt").write_text("\n".join(txt) + "\n")
