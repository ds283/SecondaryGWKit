"""
handover prompt 29, section 3.4 for the whole-phase rows (the ruling on log deviation 14, condition 1), through g29_fix.g_setting(N_G, "phase").
    python -B g29_fix_checks_rows.py --unit p:B:N_T:N_G --out PATH
28a's own check functions, unedited: construction and the stationary-point scan over every rung of every shape; completeness with disjointness,
determinism and transparency at x_resp = 980 on each of the three shapes. B2's functions name `together`; for another shape the adapter they
call (`d28_checks.Cells`) is given it in that name's place. Every G object must be production's producer's (`ProducerGk`), not the fallback.
"""

import argparse
import sys
import time
import traceback
import warnings
from unittest import mock

import g29_fix as X
import g29_fix_rows  # noqa: F401  (stamped with this script)

import d28_checks as K  # noqa: E402

C = X.C


def cells_on(shape):
    class Cells(K.Cells):
        def build_case(self, name, x, obj):
            return super().build_case(shape if name == "together" else name, x, obj)

        def run_cell(self, name, x, obj, instrument=True):
            r = super().run_cell(shape if name == "together" else name, x, obj, instrument=instrument)
            assert r["shape"] == shape
            return r

    return Cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    kind, *v = a.unit.split(":")
    assert kind == "p"
    b, nt, ng = map(float, v)
    res, ok, t0, built = {}, True, time.time(), {}

    def say(t):
        print(t, flush=True)

    # which class carries G in every realistic Case built
    real_can = X.TQ.producer_can_drive_G

    def can(*c):
        r = real_can(*c)
        built[r] = built.get(r, 0) + 1
        return r

    todo = [("construction", None), ("stationary", None)] + [(n, s) for s in X.D.LADDER for n in ("completeness", "determinism", "transparency")]
    for name, shape in todo:
        log, t1 = [], time.time()
        label = name if shape is None else f"{name}|{shape}"
        try:
            with X.g_setting(ng, "phase"), X.F.setting(0, log), mock.patch.object(X.TQ, "producer_can_drive_G", can), mock.patch.object(
                K, "Cells", K.Cells if shape is None else cells_on(shape)
            ):
                good, payload = getattr(K, name)(say, b, nt)
        except Exception as exc:  # noqa: BLE001
            good, payload = False, dict(error=repr(exc), traceback=traceback.format_exc())
            say(payload["traceback"])
        res[label] = dict(ok=good, seconds=time.time() - t1, tops=sorted({(e["sector"], e["top"], e["status"]) for e in log}), **payload)
        ok = ok and good
        say(f"== {label} b={b:g} N_T={nt:g} N_G={ng:g}: {'HOLDS' if good else 'FAILS'} ({time.time() - t1:.0f} s)")
    ok = ok and set(built) == {True}
    say(f"G objects by production's producer {built.get(True, 0)}, by the fallback {built.get(False, 0)}")
    say(f"== {a.unit}: {'HOLDS' if ok else 'FAILS'} ({time.time() - t0:.0f} s)")
    C.write_json(a.out, dict(unit=a.unit, ok=ok, results=res, seconds=time.time() - t0, producer=built.get(True, 0), fallback=built.get(False, 0),
                             checks_sha256=C.sha256_of(__file__), g29_fix_sha256=C.sha256_of(X.__file__), d28_checks_sha256=C.sha256_of(K.__file__), bypass=X.F.bypass_record()))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
