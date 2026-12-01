"""levin-phase-floor prompt 08 Part A (section 2.2, B-C; section 2.6 table 1): the count. New in 08 Part A.

Inputs (read only): state/leaves/<worker>.{npz,json} (extract_leaves_08.py: every returned Levin leaf of 07d's census,
from its region pickles) and state/knots/<worker>.{npz,json} (knots_worker_08.py: the knots inside each, by kind).

Writes:
- out/bc_trusted_leaves.npz: every returned **trusted** Levin leaf (trusted == 1, type Levin) with its call (index into
  out/bc_calls.json), rtol, kind, depth, start, end (exact doubles), V/pi, r, delta1, delta2, declaration D
  (declared_resolution, max(abserr, delta1)/(1 - r)), e' (budget_err, what enters the call's abserr), total_err, its
  share of the call's abserr (e' / abserr), knots inside by kind (all, phase, G, node, mid, break; -1 unread);
- out/bc_calls.json: every call with a returned Levin leaf: uid, rtol, index, kind, group, notify_label, x_span, value,
  abserr, converged, the knot pass's reader and match, n trusted Levin leaves, and per knot band the number of trusted
  Levin leaves and the sum of their e' over the call's abserr;
- out/tables/t1_bc.{md,json}: section 2.6 table 1 (columns fixed in state/columns_tables.md before any variant ran).

Bands: knots (the reader's "all" count) 0, 1-4, 5-19, 20-59, 60+, unread; V/pi [10, 20), [20, 60), [60, 1e3), >= 1e3.
Usage: python -B tables_bc_08.py
"""

import json
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import ROOT, header_dict  # noqa: E402

KBANDS = ("0", "1-4", "5-19", "20-59", "60+", "unread")
VBANDS = ("10-20", "20-60", "60-1e3", ">=1e3")
KINDS = ("all", "phase", "G", "node", "mid", "break")


def kband(n):
    if n < 0:
        return "unread"
    if n == 0:
        return "0"
    if n < 5:
        return "1-4"
    if n < 20:
        return "5-19"
    if n < 60:
        return "20-59"
    return "60+"


def vband(vp):
    if vp < 20:
        return "10-20" if vp >= 10 else "<10"
    if vp < 60:
        return "20-60"
    if vp < 1e3:
        return "60-1e3"
    return ">=1e3"


def main():
    out_npz = ROOT / "out" / "bc_trusted_leaves.npz"
    out_calls = ROOT / "out" / "bc_calls.json"
    out_md, out_json = ROOT / "out" / "tables" / "t1_bc.md", ROOT / "out" / "tables" / "t1_bc.json"
    for p in (out_npz, out_calls, out_md, out_json):
        if p.exists():
            raise SystemExit(f"{p} exists")
    workers = sorted(p.stem for p in (ROOT / "state" / "leaves").glob("*.npz"))
    assert len(workers) == 16, workers
    inputs = []
    cols = defaultdict(list)
    calls = []
    problems = Counter()
    for w in workers:
        lp, lj = ROOT / "state" / "leaves" / f"{w}.npz", ROOT / "state" / "leaves" / f"{w}.json"
        kp, kj = ROOT / "state" / "knots" / f"{w}.npz", ROOT / "state" / "knots" / f"{w}.json"
        inputs += [lp, lj, kp, kj]
        lv, kn = np.load(lp), np.load(kp)
        lcalls = json.loads(lj.read_text())["calls"]
        kdoc = json.loads(kj.read_text())
        problems["units_error"] += kdoc["n_units_error"]
        problems["units_unmatched"] += kdoc["n_units_unmatched"]
        problems["leaves_unreached"] += kdoc["n_leaves_unreached"]
        kcall = {(c["uid"], c["index"]): c for c in kdoc["calls"]}
        if len(kn["all"]) != len(lv["call"]):
            raise SystemExit(f"{w}: knot and leaf arrays differ in length")
        tr = lv["trusted"] == 1
        base = len(calls)
        ntl = np.bincount(lv["call"][tr], minlength=len(lcalls))
        for ci, c in enumerate(lcalls):
            k = kcall.get((c["uid"], c["index"]), {})
            calls.append({**{key: c[key] for key in ("uid", "rtol", "index", "kind", "group", "notify_label", "x_span",
                                                     "value", "abserr", "converged", "n_leaves", "n_levin")},
                          "reader": k.get("reader"), "matched": k.get("matched"), "n_edges": k.get("n_edges"),
                          "n_trusted_levin": int(ntl[ci])})
        idx = np.nonzero(tr)[0]
        cols["call"].append(lv["call"][idx].astype(np.int64) + base)
        for key in ("depth", "start", "end", "V", "convergence_ratio", "delta1", "delta2", "declared_resolution",
                    "budget_err", "total_err", "abserr", "phase_err", "value", "value_own", "value_kind",
                    "window_07", "guarded_07"):
            cols[key].append(lv[key][idx])
        for key in KINDS:
            cols["knots_" + key].append(kn[key][idx])
    A = {k: np.concatenate(v) for k, v in cols.items()}
    call_abserr = np.array([float.fromhex(c["abserr"]) for c in calls])
    A["share"] = A["budget_err"] / call_abserr[A["call"]]
    A["Vpi"] = A["V"] / math.pi
    rtol = np.array([c["rtol"] for c in calls])[A["call"]]
    kind = np.array([c["kind"] for c in calls])[A["call"]]
    kb = np.array([kband(int(n)) for n in A["knots_all"]])
    vb = np.array([vband(float(v)) for v in A["Vpi"]])
    np.savez(out_npz, **A, rtol=rtol, kind=kind, kband=kb, vband=vb)
    # per call, per knot band: n and the share of the call's abserr
    per_call = defaultdict(lambda: defaultdict(lambda: [0, Fraction(0)]))
    for ci, b, e in zip(A["call"].tolist(), kb.tolist(), A["budget_err"].tolist()):
        per_call[ci][b][0] += 1
        per_call[ci][b][1] += Fraction(e)
    for ci, c in enumerate(calls):
        ab = Fraction(call_abserr[ci]) if call_abserr[ci] > 0 else None
        c["by_kband"] = {b: {"n": v[0], "share": (None if ab is None else float(v[1] / ab))}
                         for b, v in per_call.get(ci, {}).items()}
    out_calls.write_text(json.dumps({"header": header_dict(__file__, inputs=inputs), "calls": calls}))
    # table 1
    t = {"leaves": Counter(), "calls": Counter(), "share_hist": defaultdict(Counter)}
    for b, k, v, r in zip(kb.tolist(), kind.tolist(), vb.tolist(), rtol.tolist()):
        t["leaves"][(b, k, v, r)] += 1
    seen = set()
    for ci in A["call"].tolist():
        if ci in seen:
            continue
        seen.add(ci)
    calls_by = Counter()
    share_edges = (0.01, 0.1, 0.5, 0.9)
    share_hist = defaultdict(Counter)
    for ci in seen:
        c = calls[ci]
        for b, v in c["by_kband"].items():
            calls_by[(b, c["kind"], c["rtol"])] += 1
            s = v["share"]
            lab = "n/a" if s is None else ("<0.01" if s < 0.01 else "<0.1" if s < 0.1 else "<0.5" if s < 0.5 else
                                            "<0.9" if s < 0.9 else ">=0.9")
            share_hist[(b, c["kind"], c["rtol"])][lab] += 1
    doc = {"header": header_dict(__file__, inputs=[out_npz, out_calls]), "problems": dict(problems),
           "n_trusted_levin_leaves": int(len(A["call"])), "n_calls_with_trusted_levin": len(seen),
           "leaves": {"|".join(k): n for k, n in sorted(t["leaves"].items())},
           "calls": {"|".join(k): n for k, n in sorted(calls_by.items())},
           "share_hist": {"|".join(k): dict(v) for k, v in sorted(share_hist.items())}}
    out_json.write_text(json.dumps(doc, indent=1))
    L = [f"# levin-phase-floor 08 Part A: table 1 (B-C), trusted Levin leaves of 07d's census by knot band",
         f"# written {doc['header']['written']}; script {Path(__file__).name} {doc['header']['script_sha256']}", "",
         f"Trusted Levin leaves: {doc['n_trusted_levin_leaves']:,} in {doc['n_calls_with_trusted_levin']:,} calls. "
         f"Knot pass: {problems['units_error']} units in error, {problems['units_unmatched']} unmatched, "
         f"{problems['leaves_unreached']} leaves not reached.", "",
         "### Leaves by knot band, call kind and V/pi band (both rtols: 1e-7 / 1e-8)", "",
         "| knots | kind | " + " | ".join(VBANDS) + " | total |", "|---|---|" + "---|" * (len(VBANDS) + 1)]
    for b in KBANDS:
        for k in ("g", "a"):
            cells, tot7, tot8 = [], 0, 0
            for v in VBANDS:
                n7, n8 = t["leaves"].get((b, k, v, "1e-7"), 0), t["leaves"].get((b, k, v, "1e-8"), 0)
                tot7, tot8 = tot7 + n7, tot8 + n8
                cells.append(f"{n7:,} / {n8:,}")
            L.append(f"| {b} | {k} | " + " | ".join(cells) + f" | {tot7:,} / {tot8:,} |")
    L += ["", "### Calls holding a trusted Levin leaf of the band, and the share of the call's abserr such leaves declare",
          "", "(share = the sum of the band's trusted Levin leaves' e' over the call's abserr; calls counted by share)", "",
          "| knots | kind | rtol | calls | <0.01 | <0.1 | <0.5 | <0.9 | >=0.9 |", "|---|---|---|---|---|---|---|---|---|"]
    for b in KBANDS:
        for k in ("g", "a"):
            for r in ("1e-7", "1e-8"):
                n = calls_by.get((b, k, r), 0)
                if not n:
                    continue
                h = share_hist[(b, k, r)]
                L.append(f"| {b} | {k} | {r} | {n:,} | " + " | ".join(f"{h.get(x, 0):,}" for x in
                                                                     ("<0.01", "<0.1", "<0.5", "<0.9", ">=0.9")) + " |")
    out_md.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
