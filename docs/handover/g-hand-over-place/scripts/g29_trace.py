"""handover prompt 29, Part B: where QCD's largest "away" E_rep, 6.4e-7 at every depth, comes from. The error interval by interval beside the step of
H at z = 4.253e7 in the row nearest 8, for the lowest k; and, for description only (terms.md's reading is not redefined), QCD's largest E_rep with that
step's cut widened from 5 to 8 and 12 intervals.   python -B g29_trace.py CELLS_DIR"""

import sys
import warnings
from pathlib import Path

import numpy as np

import g29_read as R
import g29_tables as T

warnings.simplefilter("ignore")
wide = {}
for p in sorted(Path(sys.argv[1]).glob("QCD*.json")):
    d = R.load(p)
    low, src = len(d["rows"]) - 1, np.log1p(np.array(d["src"]))
    z, idx = np.array(d["mid"]["z"]), np.array(d["mid"]["i"])
    u0 = d["head"]["jumps"][0][0]
    at = np.searchsorted(-src, -u0) - 1  # the interval holding the step
    for e in R.errors(d):
        r = e["row"]
        for a in ("joined(-1)/N", "joined(0)/N", "joined(1)/N", "joined(1.5)/N"):
            if a in e["arrangements"] and r != low and e.get("rep") is not None:
                zr = d["rows"][r]["z"]
                m = (z > zr) & T.away_mask(d, zr, True)
                for cut in (5, 8, 12):
                    v = np.where(m & (np.abs(idx - at) > cut), e["rep"], np.nan)
                    if np.isfinite(v).any():
                        j = int(np.nanargmax(v))
                        wide.setdefault((a, cut), {}).setdefault(d["k_inv"], []).append((float(v[j]), float(z[j]), d["rows"][r]["N"], int(idx[j] - at)))
        if d["k_inv"] < 1.3e5 and "joined(1)/N" in e["arrangements"] and r == low - 1:
            print(f"k={d['k_inv']:.4e} row N={d['rows'][r]['N']:.2f} z={d['rows'][r]['z']:.4e}; the step in interval {at}")
            for j in range(len(z)):
                if 0 <= idx[j] - at <= 12:
                    print(f"  interval {idx[j]-at:+3d} [{np.expm1(src[idx[j]]):.8e}, {np.expm1(src[idx[j]+1]):.8e}] consumer {e['rep'][j]:.2e} stored rows {e['stored'][j]:.2e} spline of ln A {e['split_lnA'][j]:.2e} of phi {e['split_phi'][j]:.2e} reference's own {e['ref_own'][j]:.1e} {'seeded' if e['seeded'][j] else 'started'} kept {bool(T.away_mask(d, d['rows'][r]['z'], True)[j])}")
for (a, cut), v in sorted(wide.items()):
    b = {k: max(x) for k, x in v.items()}
    k = max(b, key=lambda q: b[q][0])
    print(a, f"cut {cut:2d}: largest {b[k][0]:.2e} at k={k:.4e} z_s={b[k][1]:.4e} N_r={b[k][2]:.2f}, {b[k][3]:+d} intervals from the step; median {np.median([x[0] for x in b.values()]):.2e}")
