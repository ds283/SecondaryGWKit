"""
handover prompt 29, Part C: stand-in 6 (the ruling of 2026-12-22 on log deviation 16), and the watch on every read of the function it corrects.

`test_phase_groups.bessel_modulus_phase` counts whole turns from a large-x formula. At nu = 0.7 (G at b = 0.2) the count is wrong, raised or silent, below x = 0.0955. Here, in this process only, for nu = 0.7 and
x < 0.5 the count is zero: J > 0 there, so the phase is atan2(J, -Y), between 0 and pi. The function is its own source with two lines changed, the count and its assertion; every other line is as shipped.
It is in force only for G's whole-phase rows. As-built and numerical rows keep the function as shipped.

The watch, on every row: the smallest x read at each nu is recorded, and a read whose count is wrong raises. Below the first zero of J (x > 3 for every nu here) the true phase lies in (0, pi), so a value outside it is wrong by whole turns.

Importing this module puts both inside `g29_fix.g_setting`, and the record of them into `g29_fix.run`'s.
"""

import contextlib
import inspect
from math import pi
from unittest import mock

import g29_fix as X
from ComputeTargets.tests import test_phase_groups as P

NU, BELOW = 0.7, 0.5
shipped = P.bessel_modulus_phase
_src = inspect.getsource(shipped)
for old, new in (
    ("    cycles = round((asymptotic - principal) / TWO_PI)\n", f"    zero = abs(nu - {NU}) < 1e-9 and x < {BELOW}\n    cycles = 0 if zero else round((asymptotic - principal) / TWO_PI)\n"),
    ("    assert abs(vartheta - asymptotic) < 1.0, (nu, x, vartheta, asymptotic)\n", "    assert zero or abs(vartheta - asymptotic) < 1.0, (nu, x, vartheta, asymptotic)\n"),
):
    assert _src.count(old) == 1, old
    _src = _src.replace(old, new)
_ns = dict(vars(P))
exec(compile(_src, "g29_fix_turns:bessel_modulus_phase", "exec"), _ns)
corrected = _ns["bessel_modulus_phase"]

SEEN = {}  # nu -> [smallest x read, reads, reads at which the correction acts]


def watched(fn, correcting):
    def bessel_modulus_phase(nu, x):
        s = SEEN.setdefault(f"{nu:.3f}", [float("inf"), 0, 0])
        s[1] += 1
        if x < s[0]:
            s[0] = float(x)
        r = fn(nu, x)
        if x < 3.0:
            if correcting and x < BELOW and abs(nu - NU) < 1e-9:
                s[2] += 1
            if not 0.0 < r[1] < pi:
                raise RuntimeError(f"g29: the exact Bessel phase has a wrong turn count: nu={nu!r} x={x!r} phase={r[1]!r}")
        return r

    return bessel_modulus_phase


_setting, _run = X.g_setting, X.run


@contextlib.contextmanager
def g_setting(N_G, row="mixed"):
    on = row == "phase"
    with mock.patch.object(P, "bessel_modulus_phase", watched(corrected if on else shipped, on)), _setting(N_G, row):
        yield


def record():
    return {nu: dict(smallest_x=s[0], reads=s[1], corrected=s[2]) for nu, s in SEEN.items()}


def run(*a, **kw):
    SEEN.clear()
    rec = _run(*a, **kw)
    rec["exact_bessel_reads"] = record()
    return rec


X.g_setting, X.run = g_setting, run
