"""perturbation-sound-speed prompt 02 §2.4 step 2: §1's P3 tables, filled from the two QCD
readings. Only the phase's first term, k*cs_tau.delta(z_init, z), comes from the dumps ("WKB lead"),
each tree with its own z_init and table. Nodes are chosen as predict_rehearsal.py `compare` chooses
them: the shared WKB node nearest each temperature, T from the before store's T_photon.

Usage: q3_tables.py BEFORE.jsonl.gz AFTER.jsonl.gz BEFORE.npz AFTER.npz"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rdlib import Reading, kl

pa, pb, da, db = sys.argv[1:5]
MODEL = sys.argv[5] if len(sys.argv) > 5 else "QCD"  # the dumps' name of the model
KEEP = {"BackgroundModel", "TkNumericIntegration", "TkWKBIntegration", "QuadSource"}
A, B = Reading(pa, KEEP), Reading(pb, KEEP)
D = [np.load(da), np.load(db)]
print("# Q3 step 2, P3's tables from the two QCD readings")
for tag, R, p in (("before", A, pa), ("after", B, pb)):
    print(f"# {tag}: store {R.header['store']}\n#   reading {p} sha256 {R.sha256}")
print(f"# dumps (phase's lead term only) {da} {db}")


def tables(R):
    bg = {z: v for _p, z, _o, v in R.table("BackgroundModel", "BackgroundModelValue")}
    num, wkb, pieces = {}, {}, {}
    for p, z, _o, v in R.table("TkNumericIntegration", "TkNumericValue"):
        num.setdefault(kl(R.kinv("TkNumericIntegration", p)), {})[z] = v
    for p, z, _o, v in R.table("TkWKBIntegration", "TkWKBValue"):
        wkb.setdefault(kl(R.kinv("TkWKBIntegration", p)), {})[z] = v
    for p, _z, o, v in R.table("TkWKBIntegration", "TkWKBPiece"):
        pieces.setdefault(kl(R.kinv("TkWKBIntegration", p)), []).append(o["piece_index"])
    zinit = {
        kl(R.kinv("TkWKBIntegration", d)): v["z_init"]
        for d, v in R.rows("TkWKBIntegration").items()
    }
    qs = {}
    for p, z, _o, v in R.table("QuadSource", "QuadSourceValue"):
        key = (kl(R.kinv("QuadSource", p, "q")), kl(R.kinv("QuadSource", p, "r")))
        qs.setdefault(key, {})[z] = v
    return bg, num, wkb, pieces, zinit, qs


a, b = tables(A), tables(B)
bgA, numA, wkbA, pcA, ziA, qsA = a
bgB, numB, wkbB, pcB, ziB, qsB = b
ks = sorted(wkbA, key=float)

print(f"\ngrid (BackgroundModelValue) nodes: before {len(bgA)}, after {len(bgB)}, same z: {set(bgA) == set(bgB)}")
print(f"TkNumericValue rows: before {sum(map(len, numA.values()))}, after {sum(map(len, numB.values()))}")
print(f"TkWKBValue rows: before {sum(map(len, wkbA.values()))}, after {sum(map(len, wkbB.values()))}")
print(f"T pieces (TkWKBPiece rows): before {sum(map(len, pcA.values()))}, after {sum(map(len, pcB.values()))}")
print(f"QuadSourceValue rows: before {sum(map(len, qsA.values()))}, after {sum(map(len, qsB.values()))}")

print("\n## hand-over z, TkWKBValue rows, largest change in numerical T")
for k in ks:
    both = sorted(set(numA[k]) & set(numB[k]))
    d = np.array([abs(numB[k][z]["T"] - numA[k][z]["T"]) for z in both])
    i = int(d.argmax())
    print(
        f"k = {k}: hand-over z {ziA[k]:.6g} -> {ziB[k]:.6g}; numerical rows {len(numA[k])} -> {len(numB[k])} "
        f"(z the same: {set(numA[k]) == set(numB[k])}); WKB rows {len(wkbA[k])} -> {len(wkbB[k])}; "
        f"pieces {len(pcA[k])} -> {len(pcB[k])}; largest |change| in numerical T {d[i]:.2e} at z = {both[i]:.3g}"
    )
    for z in sorted(set(wkbA[k]) ^ set(wkbB[k])):
        print(f"    WKB z in one store only ({'before' if z in wkbA[k] else 'after'}): z = {z!r}")

print("\n## amplitude M after/before - 1 and phase after - before [rad], at the node nearest each temperature")
print("phase = -(lead_after - lead_before) + theta_residual_after - theta_residual_before")
for k in ks:
    both = np.array(sorted(set(wkbA[k]) & set(wkbB[k])))
    lead = []
    for dump in D:
        pre = f"{MODEL}/{k}/"
        lead.append(dict(zip(map(float, dump[pre + "WKB z"]), map(float, dump[pre + "WKB lead"]))))
    T = np.array([bgA[z]["T_photon_GeV"] for z in both])
    top = len(both) - 1
    print(f"\nk = {k}/Mpc ({len(both)} shared nodes)")
    print("  wanted           T [GeV]    z          M after/before - 1   phase after - before")
    for label, t in (
        ("first shared", T[top]),
        ("20 MeV", 2e-2),
        ("2 MeV", 2e-3),
        ("0.1 MeV", 1e-4),
        ("10 keV", 1e-5),
        ("z = 250", T[0]),
    ):
        n = int(np.argmin(np.abs(np.log(T / t))))
        z = float(both[n])
        ratio = wkbB[k][z]["M"] / wkbA[k][z]["M"] - 1
        phase = -(lead[1][z] - lead[0][z]) + wkbB[k][z]["theta_residual"] - wkbA[k][z]["theta_residual"]
        note = "  (above the hand-over: the first shared node)" if n == top and label != "first shared" else ""
        print(f"  {label:14s} {T[n]:.2e}   {z:.2e}   {ratio:+.3e}           {phase:+.5g}{note}")

print("\n## QuadSource rows by (q, r)")
for key in sorted(qsA, key=lambda q: (float(q[0]), float(q[1]))):
    extra_b = sorted(set(qsB[key]) - set(qsA[key]))
    extra_a = sorted(set(qsA[key]) - set(qsB[key]))
    print(f"(q, r) = {key}: {len(qsA[key])} -> {len(qsB[key])}; z only before {extra_a}; z only after {extra_b}")
