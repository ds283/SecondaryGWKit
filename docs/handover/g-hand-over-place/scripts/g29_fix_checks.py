"""
handover prompt 29, section 3.4: the checks before Part C's launch, at N_T = 1.5, through g29_fix.g_setting.
    python -B g29_fix_checks.py --unit bn:B:N_G --out PATH       construction, stationary, completeness and disjointness, determinism, transparency (28a's own functions)
    python -B g29_fix_checks.py --unit control:B --out PATH      (1.5, 3.5) against 28a's checkpoint, by float.hex, at each shape's 980 and together 1e8
    python -B g29_fix_checks.py --unit same:B --out PATH         do the ladder's objects differ between N_G at a rung with no seeded source (together 980)
"""

import argparse
import json
import sys
import time
import traceback
import warnings
from pathlib import Path

import g29_fix as X

import d28_checks as K  # noqa: E402  (a record, on the path through g29_fix)

C = X.C
P28A = X.REPO / "docs/handover/t-hand-over-place/out/run-fixture/checkpoint.jsonl"
KEYS = ("total", "total_abserr", "numeric_quad", "WKB_Levin", "Levin_regions")
CHECKS = ("construction", "stationary", "completeness", "determinism", "transparency")
h = lambda v: v if isinstance(v, int) or v is None else float(v).hex()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    kind, b, *rest = a.unit.split(":")
    b, res, ok, t0 = float(b), {}, True, time.time()

    def say(t):
        print(t, flush=True)

    if kind == "bn":
        ng = float(rest[0])
        for name in CHECKS:
            log = []
            t1 = time.time()
            try:
                with X.g_setting(ng), X.F.setting(0, log):
                    good, payload = getattr(K, name)(say, b, X.N_T)
            except Exception as exc:  # noqa: BLE001
                good, payload = False, dict(error=repr(exc), traceback=traceback.format_exc())
                say(payload["traceback"])
            res[name] = dict(ok=good, seconds=time.time() - t1, tops=sorted({(e["sector"], e["top"], e["status"]) for e in log}), **payload)
            ok = ok and good
            say(f"== {name} b={b:g} N_G={ng:g}: {'HOLDS' if good else 'FAILS'} ({time.time() - t1:.0f} s)")
    elif kind == "control":
        ref = {}
        for line in P28A.read_text().splitlines():
            r = json.loads(line)
            ref[r["unit"]] = r["data"]
        for s, x in (("together", 980.0), ("T-first", 980.0), ("q-smooth", 980.0), ("together", 1.0e8)):
            for o in ("Ep", "R", "Ep+G"):
                r = X.run(b, X.N_T, 3.5, s, x, o)
                q = ref[f"b={b:g}|N=1.5|{o}|{s}|{x:g}"]
                same = {k: h(r[k]) == h(q[k]) for k in KEYS}
                ok = ok and all(same.values())
                res[f"{o}|{s}|{x:g}"] = dict(same=same, ours=h(r["total"]), p28a=h(q["total"]))
                say(f"{o} {s} {x:g}: {'bit-identical' if all(same.values()) else 'DIFFERS'} {h(r['total'])} {h(q['total'])}")
    else:
        for s in ("together", "T-first"):
            for n in (-0.5, 0.0, 1.0, 1.5, 3.5):
                r = X.run(b, X.N_T, n, s, 980.0, "Ep+G")
                res[f"{s}|{n:g}"] = {k: h(r[k]) for k in KEYS}
                say(f"E'+G {s} 980 N_G={n:g}: {h(r['total'])} abserr {h(r['total_abserr'])}")
    say(f"== {a.unit}: {'HOLDS' if ok else 'FAILS'} ({time.time() - t0:.0f} s)")
    C.write_json(a.out, dict(unit=a.unit, ok=ok, results=res, seconds=time.time() - t0, checks_sha256=C.sha256_of(__file__), g29_fix_sha256=C.sha256_of(X.__file__),
                             d28_checks_sha256=C.sha256_of(K.__file__), checkpoint_sha256=C.sha256_of(P28A), bypass=X.F.bypass_record()))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
