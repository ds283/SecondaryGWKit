"""
`handover` prompt 22, Q6: G does not move (``state/rules.md`` §5).

For each (model, k) of rules.md §5's sample: a pure-WKB and a seeded ``GkWKBIntegration`` through
today's ``compute()`` payload (``WKB_phase_function._function``, the G path) and ``store()`` (a
fake-Ray stand-in, as ``ComputeTargets/tests/test_tk_wkb_phase.py``'s), every stored field written
in ``float.hex``; then ``GkSourcePolicyData._build_phase`` on 16 pure-WKB sources read at one z_R,
and its ``PrimitivePhase`` read at the 16 nodes and the 0.25 / 0.5 / 0.75 log points of the 15
intervals, each way of taking x.

    PYTHONPATH=. ./venv/bin/python docs/handover/t-exact-phase/scripts/q6_g_unchanged.py --label before
    PYTHONPATH=. ./venv/bin/python docs/handover/t-exact-phase/scripts/q6_g_unchanged.py --label after

writes ``out/q6_g_{label}.{json,txt}``; with ``--label after`` and ``out/q6_g_before.json``
present, it compares every recorded value with the "before" one, as strings, and writes the
comparison into the "after" output. No Ray, no store, no lock.
"""

import argparse
import json
import sys
from fractions import Fraction
from math import expm1, log1p
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import te_common as te  # noqa: E402

import importlib  # noqa: E402
from ComputeTargets.GkSourcePolicyData import _build_phase  # noqa: E402
from ComputeTargets.GkWKBIntegration import GkWKBIntegration  # noqa: E402

# the module itself: the package re-exports the class under the module's name
gk_module = importlib.import_module("ComputeTargets.GkWKBIntegration")
from CosmologyConcepts import redshift_array  # noqa: E402
from Quadrature.integrators.WKB_phase_function import (  # noqa: E402
    WKB_phase_function,
)

SCRIPT = Path(__file__).resolve()

SAMPLE = (("QCD", 22), ("QCD", 47), ("LambdaCDM", 47))
SEED_G = 0.123456789
SEED_GP = -9.87654321e-3
N_SOURCES = 16
ZR_BELOW = 60
FRACTIONS = (0.25, 0.5, 0.75)


class _FakeRay:
    @staticmethod
    def wait(refs, timeout=0):
        return list(refs), []

    @staticmethod
    def get(ref):
        return ref


class _Solver:
    def __init__(self, label):
        self.label = label
        self.store_id = 1


class _Labels(dict):
    def __missing__(self, key):
        return _Solver(key)


def _value(v):
    if isinstance(v, bool) or v is None or isinstance(v, (int, str)):
        return v
    if isinstance(v, float):
        return v.hex()
    if isinstance(v, Fraction):
        return str(v)
    if isinstance(v, _Solver):
        return f"solver {v.label}"
    if hasattr(v, "z") and hasattr(v, "store_id"):
        return [v.store_id, float(v.z).hex()]
    try:
        return float(v).hex()
    except (TypeError, ValueError):
        return repr(v)


def _record(obj, skip=()):
    out = {}
    for key, v in sorted(vars(obj).items()):
        if key in skip or "time" in key:
            continue
        if isinstance(v, dict):
            out[key] = {
                kk: _value(vv) for kk, vv in sorted(v.items()) if "time" not in kk
            }
        elif isinstance(v, (list, tuple)):
            continue
        else:
            out[key] = _value(v)
    return out


def g_object(M, kx, z_source, z_sample, z_init=None, G_init=0.0, Gp_init=1.0):
    proxy = te.p2._Proxy(M["model"])
    obj = GkWKBIntegration(
        payload=None,
        solver_labels=_Labels(),
        model=proxy,
        k=kx,
        z_source=z_source,
        numeric_serial=None if z_init is None else 1,
        z_init=z_init,
        G_init=G_init,
        Gprime_init=Gp_init,
        z_sample=z_sample,
    )
    initial_z = z_init if z_init is not None else z_source.z
    payload = WKB_phase_function._function(
        proxy,
        kx,
        initial_z,
        z_sample,
        sector="Gk",
        omega_sq=gk_module.Gk_omegaEff_sq,
        d_ln_omega_dz=gk_module.Gk_d_ln_omegaEff_dz,
        task_label="q6",
        object_label="q6",
    )
    obj._compute_ref = payload
    with mock.patch.object(gk_module, "ray", _FakeRay):
        assert obj.store() is True
    return obj


def obj_record(obj):
    return {
        "object": _record(
            obj,
            skip=(
                "_model_proxy",
                "_k_exit",
                "_solver_labels",
                "_tags",
                "_stage_1",
                "_stage_2",
                "_compute_ref",
                "_z_sample",
            ),
        ),
        "values": [_record(v) for v in obj._values],
    }


class _Src:
    def __init__(self, proxy, k, z_response):
        self.model_proxy = proxy
        self.k = k
        self.z_response = z_response


class _Row:
    def __init__(self, z_source, wkb_value):
        self.z_source = z_source
        self.WKB = wkb_value
        # pure WKB, no rectifier shift
        wkb_value.raw_theta_div_2pi = wkb_value.theta_div_2pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, choices=("before", "after"))
    args = ap.parse_args()
    prov = te.provenance(SCRIPT)
    lines, records = [], {}
    for model, ik in SAMPLE:
        M = te.p2.model_bundle(model)
        k_inv = te.p2.K_INV_MPC[ik]
        kw, kx, pl = te.p2.exit_times(M["cosmo"], M["units"], k_inv)
        grid = list(M["grid"])
        z_e4, z_e2, z_e3 = kx.z_exit_subh_e4, kx.z_exit_subh_e2, kx.z_exit_subh_e3
        key = f"{model} k index {ik} ({k_inv:.4e}/Mpc)"
        rec = {}

        # pure WKB: z_source the largest node <= z_e4, samples every node strictly below
        i_s = max(
            range(len(grid)), key=lambda i: grid[i].z if grid[i].z <= z_e4 else -1
        )
        zs = grid[i_s]
        samp = redshift_array([z for z in grid if z.z < zs.z])
        o = g_object(M, kx, zs, samp)
        rec["pure_wkb"] = obj_record(o)
        lines.append(
            f"{key}: pure WKB at z_source = {zs.z:.6e}, {len(samp)} samples, "
            f"B = {o._sin_coeff!r}"
        )

        # seeded: z_source the largest node <= z_e2; z_init off the grid below z_e3
        zs2 = max((z for z in grid if z.z <= z_e2), key=lambda z: z.z)
        z_init = expm1(log1p(z_e3) - 0.1)
        samp2 = redshift_array([z for z in grid if z.z <= z_init])
        o2 = g_object(
            M,
            kx,
            zs2,
            samp2,
            z_init=z_init,
            G_init=SEED_G,
            Gp_init=SEED_GP / (1.0 + z_init),
        )
        rec["seeded"] = obj_record(o2)
        lines.append(
            f"{key}: seeded at z_init = {z_init:.6e} (z_source {zs2.z:.6e}), {len(samp2)} "
            f"samples, B = {o2._sin_coeff!r}"
        )

        # PrimitivePhase on G's use: 16 pure-WKB sources from z_source downwards, read at z_R
        desc = sorted((z for z in grid if z.z <= zs.z), key=lambda z: -z.z)
        sources = desc[:N_SOURCES]
        z_R = desc[N_SOURCES - 1 + ZR_BELOW]
        rows = []
        for z_s in sources:
            o3 = g_object(M, kx, z_s, redshift_array([z_R]))
            rows.append(_Row(z_s, o3._values[0]))
        rows.sort(key=lambda r: r.z_source.z)
        proxy = te.p2._Proxy(M["model"])
        phase = _build_phase(_Src(proxy, kw, z_R), rows, label="q6")
        zs_asc = [r.z_source.z for r in rows]
        pts = list(zs_asc)
        for a, b in zip(zs_asc[:-1], zs_asc[1:]):
            for fr in FRACTIONS:
                pts.append(expm1(log1p(a) + fr * (log1p(b) - log1p(a))))
        readings = []
        for z in pts:
            for is_log in (False, True):
                x = log1p(z) if is_log else z
                readings.append(
                    {
                        "z": z.hex(),
                        "x_is_log": is_log,
                        "raw_theta": phase.raw_theta(x, x_is_log=is_log).hex(),
                        "theta_mod_2pi": phase.theta_mod_2pi(x, x_is_log=is_log).hex(),
                        "theta_deriv": phase.theta_deriv(x, x_is_log=is_log).hex(),
                        "theta_deriv_log": phase.theta_deriv(
                            x, x_is_log=is_log, log_derivative=True
                        ).hex(),
                        "phi": phase.phi(x, x_is_log=is_log).hex(),
                    }
                )
        rec["primitive_phase"] = {
            "z_R": z_R.z.hex(),
            "z_sources": [z.hex() for z in zs_asc],
            "phi_samples": [float(p).hex() for p in phase.phi_samples],
            "readings": readings,
        }
        lines.append(
            f"{key}: PrimitivePhase on {len(rows)} sources read at z_R = {z_R.z:.6e}, "
            f"{len(readings)} readings"
        )
        records[key] = rec

    payload = {"label": args.label, "records": records}
    before = te.OUT / "q6_g_before.json"
    if args.label == "after" and before.exists():
        old = json.loads(before.read_text())["records"]
        diffs, count = [], 0

        def walk(a, b, path):
            nonlocal count
            if isinstance(a, dict):
                if set(a) != set(b):
                    diffs.append((path, "keys", sorted(set(a) ^ set(b))))
                for kk in a:
                    if kk in b:
                        walk(a[kk], b[kk], f"{path}/{kk}")
            elif isinstance(a, list):
                if len(a) != len(b):
                    diffs.append((path, "length", len(a), len(b)))
                for i, (x, y) in enumerate(zip(a, b)):
                    walk(x, y, f"{path}[{i}]")
            else:
                count += 1
                if a != b:
                    diffs.append((path, a, b))

        walk(old, records, "")
        payload["comparison"] = {"compared": count, "differences": diffs}
        lines.append(
            f"compared with q6_g_before.json: {count} recorded values, "
            f"{len(diffs)} differ"
        )
        for d in diffs[:40]:
            lines.append(f"  DIFF {d}")
    # compact JSON: ~150k values in float.hex
    name = f"q6_g_{args.label}"
    te.OUT.mkdir(parents=True, exist_ok=True)
    (te.OUT / f"{name}.json").write_text(
        json.dumps({"provenance": prov} | payload, separators=(",", ":")) + "\n"
    )
    (te.OUT / f"{name}.txt").write_text(
        "\n".join(te.header_lines(f"{name}.txt", prov) + list(lines)) + "\n"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
