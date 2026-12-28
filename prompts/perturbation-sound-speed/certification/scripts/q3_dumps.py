"""perturbation-sound-speed prompt 02 §2.4 step 1: each store against its own tree's dump.
Rows are matched by k and z (exact float equality of z). Gives the largest difference in z_init,
numerical T, M, theta_residual and T_WKB (the dump's z_init, numeric T, WKB M, WKB phi, WKB T).

Usage: q3_dumps.py NAME MODEL(LambdaCDM|QCD) READING.jsonl.gz DUMP.npz"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rdlib import Reading, kl

name, model, path, dump = sys.argv[1:]
R = Reading(path, {"TkNumericIntegration", "TkWKBIntegration"})
D = np.load(dump)
print(f"# Q3 step 1, store {name} against its own tree's dump")
print(f"# store {R.header['store']}")
print(f"# reading {path} sha256 {R.sha256}\n# dump {dump}")

ks = sorted({kl(R.kinv("TkWKBIntegration", d)) for d in R.row["TkWKBIntegration"]})
print(f"k in the store: {ks}")
zinit = {
    kl(R.kinv("TkWKBIntegration", d)): v["z_init"]
    for d, v in R.rows("TkWKBIntegration").items()
}


def collect(c, vt):
    out = {}
    for p, z, _o, vals in R.table(c, vt):
        out.setdefault(kl(R.kinv(c, p)), {})[z] = vals
    return out


num = collect("TkNumericIntegration", "TkNumericValue")
wkb = collect("TkWKBIntegration", "TkWKBValue")

worst = {}
for k in ks:
    pre = f"{model}/{k}/"
    a, b = zinit[k], float(D[pre + "z_init"])
    print(f"\nk = {k}/Mpc")
    print(f"  z_init   store {a!r}  dump {b!r}  difference {a - b:+.3e}  relative {abs(a - b) / abs(b):.2e}")
    for label, table, col, zkey, dkey in (
        ("numeric T", num, "T", "numeric z", "numeric T"),
        ("M", wkb, "M", "WKB z", "WKB M"),
        ("theta_residual", wkb, "theta_residual", "WKB z", "WKB phi"),
        ("T_WKB", wkb, "T_WKB", "WKB z", "WKB T"),
    ):
        dz, dv = D[pre + zkey], D[pre + dkey]
        ref = dict(zip(map(float, dz), map(float, dv)))
        have = {z: v[col] for z, v in table[k].items()}
        both = sorted(set(ref) & set(have))
        diff = np.array([abs(have[z] - ref[z]) for z in both])
        rel = np.array(
            [abs(have[z] - ref[z]) / abs(ref[z]) if ref[z] != 0 else 0.0 for z in both]
        )
        i = int(diff.argmax())
        nbits = sum(1 for z in both if have[z] == ref[z])
        print(
            f"  {label:15s} rows store {len(have)}, dump {len(ref)}, matched {len(both)}; "
            f"largest |difference| {diff[i]:.3e} at z = {both[i]:.3g}; largest relative {rel.max():.3e}; "
            f"bit-equal {nbits}"
        )
        w = worst.setdefault(label, [0.0, 0.0, 0])
        w[0], w[1] = max(w[0], diff.max()), max(w[1], rel.max())
        w[2] += len(set(ref) ^ set(have))

print("\nover all k: (largest |difference|, largest relative, rows in one only)")
for label, (a, r, u) in worst.items():
    print(f"  {label:15s} {a:.3e}  {r:.3e}  {u}")
