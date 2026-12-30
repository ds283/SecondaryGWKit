"""
Where does a production source integral spend its time? Runs stored QCD_Consistent rows in-process, without Ray, through
the harness of handover prompt 26 (docs/handover/qcd-levin/scripts), and profiles the Levin calls. The store is only read.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/levin-profile/profile_levin.py \\
        STORE.sqlite MODE K Q R Z_RESPONSE

MODE: rows     list the stored response redshifts of (K, Q, R) and stop
      time     run the row and compare it with the stored one; a line for each Levin call
      profile  the same under cProfile
      capture  the same, saving every Levin call's arguments to the folder CAPTURE names
K, Q, R in 1/Mpc and Z_RESPONSE are matched to the nearest stored value.
"""

import cProfile
import json
import os
import pstats
import sys
import time
import types
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "docs/handover/qcd-levin/scripts"


def load(name, edits=()):
    """A prompt-26 script as a module. They found the repository from var/handover-26/scripts, so say they are there."""
    text = (SCRIPTS / f"{name}.py").read_text()
    for a, b in edits:
        assert text.count(a) == 1, a
        text = text.replace(a, b)
    module = types.ModuleType(name)
    module.__file__ = str(ROOT / "var/handover-26/scripts" / f"{name}.py")
    sys.modules[name] = module
    exec(compile(text, name, "exec"), module.__dict__)
    return module


def main():
    store, mode = Path(sys.argv[1]), sys.argv[2]
    want = [float(v) for v in sys.argv[3:7]]
    H = load("harness26")
    R = load("replay26", [('["QCD_Cosmology"]', '["QCD_Consistent"]')])
    R.BUILD_PAYLOAD = R._load_main_payload_builder()
    import ray

    near = lambda array, v, f: min((f(a) for a in array), key=lambda a: abs(a / v - 1))
    with H.standin_ray() as cluster:
        pool, _ = H.open_readonly_pool(store, cluster)
        ctx = R.build_context(pool, print)
        key = [near(ctx[n], v, lambda a: a.k.k_inv_Mpc) for n, v in zip(("response_k", "source_k", "source_k"), want)]  # fmt: skip
        if mode == "rows":
            print(sorted((z.z for z in ctx["z_response_sample"]), reverse=True))
            return
        key.append(near(ctx["z_response_sample"], want[3], lambda a: a.z))
        print("row", key)
        row = R.rebuild(ctx, pool, tuple(key))
        real, calls = H.QSI_MOD.adaptive_levin_sincos, []

        def seen(x_span, f, theta, **kw):
            t = time.perf_counter()
            data = real(x_span, f, theta=theta, **kw)
            t = time.perf_counter() - t
            group = R.group_label(kw.get("notify_label", ""))
            if group is not None:
                th = theta["theta"]
                calls.append((group, float(x_span[0]), float(x_span[1]), abs(float(th(x_span[1])) - float(th(x_span[0]))), data["value"], data["abserr"], data["num_regions"], data["evaluations"], len(kw.get("knots") or []), t))  # fmt: skip
                if mode == "capture":
                    out = Path(os.environ["CAPTURE"]) / f"c{len(calls):03d}.pkl"
                    H.dump_record(dict(x_span=x_span, f=f, theta=theta, kw=kw, value=data["value"], abserr=data["abserr"]), out)  # fmt: skip
            return data

        with mock.patch.object(H.QSI_MOD, "adaptive_levin_sincos", seen):
            profile = cProfile.Profile() if mode == "profile" else None
            t = time.perf_counter()
            if profile:
                profile.enable()
            row["work"].compute(row["payload"])
            result = ray.get(row["work"]._compute_ref)
            if profile:
                profile.disable()
            t = time.perf_counter() - t
        same = R.compare(row["stored"], result)
        print(f"computed in {t:.1f} s (stored: {row['stored'].compute_time:.1f} s); same as stored: {same['reproduces']}, {len(same['mismatches'])} differences; total {result['total']:.12e} stored {row['stored'].total:.12e} abserr {result['total_abserr']:.1e}")  # fmt: skip
        print(
            "group | span in ln(1+z) | radians | value | abserr | regions | solves | knots | s | ms a solve"
        )
        for c in calls:
            print(f"{c[0]:>10s} {c[1]:8.3f} {c[2]:8.3f} {c[3]:9.2e} {c[4]:+.6e} {c[5]:.1e} {c[6]:5d} {c[7]:5d} {c[8]:5d} {c[9]:7.2f} {1e3 * c[9] / max(c[7], 1):7.1f}")  # fmt: skip
        if profile:
            for order, n in (("tottime", 32), ("cumulative", 60)):
                pstats.Stats(profile).strip_dirs().sort_stats(order).print_stats(n)


if __name__ == "__main__":
    main()
