"""handover prompt 26 section 3.2: the two references for one captured phase-group call (replay26.py's pickle).
  (a) AdaptiveLevin.adaptive_levin_sincos on the captured call with rtol and atol each divided by 100, every other
      argument as captured (knots included);
  (b) tools/filon_reference.py, route B (a cosmological group), its four readings (QAWO and FCC at resolutions 1
      and 2), the edges the call's own knots plus its span's ends (production's knots are filon_reference's
      production_edges read from the objects: ComputeTargets.QuadSourceIntegral._phase_group_knots), tolerance for
      its own verdict the call's declared abserr (state/rules.md section 5).
Before both (v2), the captured call is re-run exactly as captured and its value and abserr compared with the
capture's by hex ("replay"); for it and for (a) the driver's own counts are recorded (num_untrusted_regions,
num_guard_at_depth_max, num_phase_limited_regions, max_depth, the abserr components), which say why a call reports
"converged" False. Each reading is written as it completes to OUT_JSON (rewritten whole), with its wall time, so a partial run keeps
what it did. v3: ref_b also when only the two FCC readings ran (state/rules_refs.md A3). Usage: PYTHONPATH=<main>:<scripts> python -B refs26.py CAPTURE_PKL OUT_JSON [--workers N]
[--readings qawo1,qawo2,fcc1,fcc2] [--no-a]"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mpmath as mp  # noqa: E402

from harness26 import load_record  # noqa: E402


def load(path):
    return load_record(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--readings", default="qawo1,qawo2,fcc1,fcc2")
    ap.add_argument("--no-a", action="store_true")
    args = ap.parse_args()

    import tools.filon_reference as FR
    from AdaptiveLevin import adaptive_levin_sincos

    t0 = time.perf_counter()
    call = load(args.capture)
    a, b = (float(v) for v in call["x_span"])
    knots = [float(v) for v in (call["kw"].get("knots") or [])]
    edges = [a] + knots + [b]
    assert all(x < y for x, y in zip(edges, edges[1:])), "edges not ascending"
    value = float.fromhex(call["value"])
    abserr = float.fromhex(call["abserr"])
    out = dict(capture=args.capture, row=call["row"], index=call["index"], notify_label=call["notify_label"],
               value=call["value"], abserr=call["abserr"], converged=call["converged"],
               atol=float(call["kw"]["atol"]).hex(), rtol=float(call["kw"]["rtol"]).hex(), n_edges=len(edges),
               load_s=time.perf_counter() - t0, readings=[], tree=call.get("tree"))
    outp = Path(args.out)

    def save():
        outp.write_text(json.dumps(out, indent=1, default=str))

    def summary(d):
        keys = ("num_untrusted_regions", "num_guard_at_depth_max", "num_phase_limited_regions", "max_depth",
                "num_regions", "evaluations", "phase_limited", "num_at_depth_max", "node_limited")
        out_ = {k: d.get(k) for k in keys if k in d}
        for k in ("abserr_resolution", "abserr_roundoff", "abserr_truncation"):
            if k in d and d[k] is not None:
                out_[k] = float(d[k]).hex()
        return out_

    t1 = time.perf_counter()
    d0 = adaptive_levin_sincos(call["x_span"], call["f"], theta=call["theta"], **call["kw"])
    out["replay"] = dict(value=float(d0["value"]).hex(), abserr=float(d0["abserr"]).hex(),
                         converged=bool(d0["converged"]),
                         same_bits=float(d0["value"]).hex() == call["value"] and float(d0["abserr"]).hex() == call["abserr"]
                         and bool(d0["converged"]) == bool(call["converged"]),
                         wall_s=time.perf_counter() - t1, **summary(d0))
    save()

    if not args.no_a:
        kw = dict(call["kw"])
        kw["atol"] = kw["atol"] / 100.0
        kw["rtol"] = kw["rtol"] / 100.0
        t1 = time.perf_counter()
        d = adaptive_levin_sincos(call["x_span"], call["f"], theta=call["theta"], **kw)
        out["ref_a"] = dict(value=float(d["value"]).hex(), abserr=float(d["abserr"]).hex(),
                            converged=bool(d["converged"]), wall_s=time.perf_counter() - t1, **summary(d))
        save()

    wanted = [w.strip() for w in args.readings.split(",") if w.strip()]
    source = ("refs26", "load", (args.capture,))
    for w in wanted:
        impl, res = w[:-1], int(w[-1])
        t1 = time.perf_counter()
        r = FR.reading(call, impl, res, route="B", edges=edges, workers=args.workers, call_source=source)
        r = {k: v for k, v in r.items() if k not in ("value_mp", "segments")}
        r["wall_s"] = time.perf_counter() - t1
        out["readings"].append(r)
        save()
    # v3 (state/rules_refs.md A3): the reference value is FCC at resolution 2 and the scatter is the spread of the
    # readings taken, which is all four when QAWO ran and the two FCC readings when it did not.
    have = {(r["impl"], r["res"]) for r in out["readings"]}
    if ("fcc", 1) in have and ("fcc", 2) in have:
        with mp.workdps(FR.DPS):
            out["scatter"] = FR.scatter(out["readings"])
        chosen = next(r for r in out["readings"] if r["impl"] == "fcc" and r["res"] == 2)
        out["ref_b"] = dict(value_hex=chosen["value_hex"], value_30=chosen["value_30"], scatter=out["scatter"],
                            n_readings=len(out["readings"]), readings=sorted(f"{i}{s}" for i, s in have),
                            tolerance=abserr, counts=out["scatter"] <= abserr)
        save()
    out["total_s"] = time.perf_counter() - t0
    save()


if __name__ == "__main__":
    main()
