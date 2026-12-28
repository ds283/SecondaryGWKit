"""perturbation-sound-speed prompt 02 §2.4 step 3: the largest change in every column of
BackgroundModelValue, TkNumericValue, TkWKBValue and QuadSourceValue (and, beside them, TkWKBPiece),
before against after, matched by physical keys (z, k or (q, r), piece index), found independently of
`--compare`'s identity pairing. Columns P1 says must not move are marked.

Usage: q3_columns.py BEFORE.jsonl.gz AFTER.jsonl.gz NAME"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rdlib import Reading, kl

pa, pb, name = sys.argv[1:]
KEEP = {"BackgroundModel", "TkNumericIntegration", "TkWKBIntegration", "QuadSource"}
A, B = Reading(pa, KEEP), Reading(pb, KEEP)
print(f"# Q3 step 3, largest change per column, pair {name}")
for tag, R, p in (("before", A, pa), ("after", B, pb)):
    print(f"# {tag}: store {R.header['store']}\n#   reading {p} sha256 {R.sha256}")

MUST_NOT_MOVE = {
    "BackgroundModelValue": {
        "Hubble_GeV", "rho_GeV", "T_photon_GeV", "T_photon_Kelvin", "wBackground",
        "tau_Mpc", "tau_lo_Mpc", "d_lnH_dz", "d2_lnH_dz2", "d3_lnH_dz3",
    },
    "TkNumericValue": {"analytic_T_rad", "analytic_Tprime_rad"},
    "TkWKBValue": {"analytic_T_rad", "analytic_Tprime_rad"},
    "QuadSourceValue": {"analytic_source_rad", "analytic_undiff_rad", "analytic_diff_rad"},
}


def index(R, c, vt):
    out = {}
    for p, z, o, v in R.table(c, vt):
        if c == "BackgroundModel":
            key = (z,)
        elif c == "QuadSource":
            key = (kl(R.kinv(c, p, "q")), kl(R.kinv(c, p, "r")), z)
        elif vt == "TkWKBPiece":
            key = (kl(R.kinv(c, p)), o["piece_index"])
        else:
            key = (kl(R.kinv(c, p)), z)
        assert key not in out, (vt, key)
        out[key] = v
    return out


def where(c, vt, key):
    if c == "BackgroundModel":
        return f"z={key[0]:.4g}"
    if c == "QuadSource":
        return f"q={key[0]} r={key[1]} z={key[2]:.4g}"
    if vt == "TkWKBPiece":
        return f"k={key[0]} piece={key[1]}"
    return f"k={key[0]} z={key[1]:.4g}"


for c, vt in (
    ("BackgroundModel", "BackgroundModelValue"),
    ("TkNumericIntegration", "TkNumericValue"),
    ("TkWKBIntegration", "TkWKBValue"),
    ("TkWKBIntegration", "TkWKBPiece"),
    ("QuadSource", "QuadSourceValue"),
):
    ia, ib = index(A, c, vt), index(B, c, vt)
    both = sorted(set(ia) & set(ib))
    print(f"\n## {vt}: rows before {len(ia)}, after {len(ib)}, paired {len(both)}, only before {len(set(ia) - set(ib))}, only after {len(set(ib) - set(ia))}")
    for col in A.cls[c]["values"][vt]["columns"]:
        nd, mx, mr, atx, atr, ints = 0, 0.0, 0.0, None, None, []
        for key in both:
            x, y = ia[key][col], ib[key][col]
            if x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y)):
                continue
            nd += 1
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                d = abs(y - x)
                if d > mx or atx is None:
                    mx, atx = d, key
                if x != 0 and (d / abs(x) > mr or atr is None):
                    mr, atr = d / abs(x), key
        mark = "  [P1: must not move]" if col in MUST_NOT_MOVE.get(vt, ()) else ""
        if nd == 0:
            print(f"  {col:22s} differ 0 of {len(both)}{mark}")
        else:
            s = f"  {col:22s} differ {nd} of {len(both)}"
            if atx is not None:
                s += f"; max |d| {mx:.4g} at {where(c, vt, atx)}"
            if atr is not None:
                s += f"; max |d|/|a| {mr:.4g} at {where(c, vt, atr)}"
            print(s + mark)
