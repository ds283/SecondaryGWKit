"""
Handover prompt 27, Part A, Q2 and Q3 on a realistic geometry, Ray-free.

For one scope (a cosmology, a k list and a z_end), this reproduces main.py's G producer geometry
and classifies every GkSource it would assemble:

1. the source grid (wkb_reference.source_grid, SOURCE_GRID_V2) and main.py's response grid
   (winnow(12), the cosmology's protected points kept);
2. for each k, the numeric G runs main.py schedules (main.py:2040-2100): every z_source above
   z_e4 - DEFAULT_FLOAT_PRECISION, responses truncate(z_source, "lower") then
   truncate(0.85 z_e6, "higher-include"), mode "stop" with the window (min(z_e3, z_source), z_e6)
   as GkNumericIntegration clips it, atol 1e-10 / rtol 1e-8 (config/defaults.py), delta_logz None,
   BREAK_POINT_KIND -- called through numeric_with_phase_cut._function, so the stop point z_init
   is the integrator's own;
3. the WKB rows main.py schedules (Gk_WKB_numeric_parent, main.py:434-471 and :2313-2423): seeded
   from the numeric stop point for z_source >= sqrt(z_e3 z_e4) with responses
   <= min(z_e3, z_init); pure WKB otherwise, responses <= z_source. Every requested WKB sample is
   taken to be produced (GkWKBIntegration samples where it is asked);
4. each GkSource assembled by the production assemble_GkSource_values._function from stand-in
   GkNumericValue / GkWKBValue objects that carry only the coverage (which (z_source, z_response)
   pairs have numeric and which WKB data) -- the classifier reads nothing else;
5. _classify_crossover called directly with a maximize-WKB GkSourcePolicy, and compared with this
   script's policy-free rule (policy_free_crossover) by == on type, quality, the crossover float
   and the crossover node's redshift store id.

Output: one text file per scope, whose first line names this script's SHA-256.
"""

import argparse
import contextlib
import hashlib
import io
import multiprocessing
import sys
import time
from collections import Counter
from math import log, log10, sqrt
from types import SimpleNamespace

import numpy as np

SCRIPT_SHA256 = hashlib.sha256(open(__file__, "rb").read()).hexdigest()

# scopes: (cosmology, k list, z_end, label of the scope's record)
SCOPES = {
    "a3v2": (
        "LambdaCDM",
        lambda: np.logspace(np.log10(1e5), np.log10(3e8), 8),
        0.1,
        "A3 v2 (handover-07-a3-v2, 8 k over 1e5-3e8/Mpc, zend 0.1; census "
        "docs/handover/a3-v2/policy-geometry/out/policy_geometry_03.txt)",
    ),
    "prod-lcdm": (
        "LambdaCDM",
        lambda: np.logspace(np.log10(1e5), np.log10(3e8), 50),
        0.1,
        "main.py's defaults: 50 k over 1e5-3e8/Mpc, zend 0.1 (DEFAULT_ZEND)",
    ),
    "prod-qcd": (
        "QCD",
        lambda: np.logspace(np.log10(1e5), np.log10(3e8), 50),
        0.1,
        "main.py's defaults: 50 k over 1e5-3e8/Mpc, zend 0.1 (DEFAULT_ZEND)",
    ),
    "p24-l": (
        "LambdaCDM",
        lambda: np.logspace(np.log10(1e5), np.log10(1e6), 3),
        250.0,
        "R35 and prompt 24's L-b / L-a: 3 k over 1e5-1e6/Mpc, zend 250",
    ),
    "p24-q": (
        "QCD",
        lambda: np.logspace(np.log10(3.6405e6), np.log10(3e8), 3),
        250.0,
        "prompt 24's Q-b / Q-a: 3 k over 3.6405e6-3e8/Mpc, zend 250",
    ),
}

# A3 v2's census by k (policy_geometry_03.txt §2.1 (d)): numeric / mixed / WKB rows
A3V2_CENSUS = {
    1.000000e05: (60, 9, 76),
    3.138568e05: (56, 9, 80),
    9.850612e05: (52, 9, 84),
    3.091682e06: (47, 10, 88),
    9.703456e06: (43, 9, 93),
    3.045496e07: (39, 9, 97),
    9.558498e07: (35, 9, 101),
    3.000000e08: (31, 8, 106),
}

_STATE = {}


def _build_state(scope_name):
    from ComputeTargets.tests.convergence_reference import UNITS, _Proxy
    from ComputeTargets.tests.wkb_reference import (
        SOURCE_GRID_V2,
        LambdaCDMModel,
        QCDModel,
        source_grid,
        to_redshift_array,
    )

    model_name, ks_fn, z_end, _ = SCOPES[scope_name]
    ks = ks_fn()
    with contextlib.redirect_stdout(io.StringIO()):
        if model_name == "LambdaCDM":
            cosmology = LambdaCDMModel().cosmology
        else:
            from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
            from CosmologyModels.LambdaCDM import Planck2018
            from Units import Mpc_units

            cosmology = QCD_Cosmology(
                store_id=0, units=Mpc_units(), params=Planck2018(), max_z=1e20
            )
        # main.py's z_init_grid: the earliest exit time's z_exit_suph_e5, by the production solver
        z_init = exit_z(cosmology, float(max(ks)), -5)
        grid = source_grid(
            SOURCE_GRID_V2, z_init, z_end=z_end, cosmology=cosmology, k_inv_Mpc=ks
        )
    src = to_redshift_array(grid.z_values)
    protected_ids = {z.store_id for z in src if z.z in set(grid.protected_z)}
    resp = src.winnow(12, protect=[z for z in src if z.store_id in protected_ids])
    with contextlib.redirect_stdout(io.StringIO()):
        if model_name == "LambdaCDM":
            model = LambdaCDMModel(cosmology)
        else:
            model = QCDModel(src, cosmology)
    _STATE.update(
        dict(
            scope=scope_name,
            ks=ks,
            cosmology=cosmology,
            z_init=z_init,
            grid=grid,
            src=src,
            resp=resp,
            proxy=_Proxy(model, UNITS),
            units=UNITS,
        )
    )


def _init_worker(scope_name):
    _build_state(scope_name)


def exit_z(cosmology, k_inv_Mpc, offset_subh):
    """An exit time by the production solver, CosmologyConcepts.wavenumber._solve_horizon_exit,
    at its default tolerances (what find_horizon_exit_time calls for a wavenumber_exit_time).
    """
    from CosmologyConcepts.wavenumber import _solve_horizon_exit, wavenumber
    from Units import Mpc_units

    k = wavenumber(store_id=1, k_inv_Mpc=k_inv_Mpc, units=Mpc_units())
    return _solve_horizon_exit(cosmology, k, offset_subh=offset_subh)


def kexit_standin(cosmology, k, store_id, units):
    """A wavenumber_exit_time stand-in with the fields main.py, the integrator and
    assemble_GkSource_values read, each from the production solver."""
    from ComputeTargets.tests.convergence_reference import _Wavenumber

    return SimpleNamespace(
        k=_Wavenumber(k, store_id, units),
        store_id=store_id,
        z_exit=exit_z(cosmology, k, 0.0),
        z_exit_subh_e3=exit_z(cosmology, k, 3),
        z_exit_subh_e4=exit_z(cosmology, k, 4),
        z_exit_subh_e6=exit_z(cosmology, k, 6),
    )


# ---------------------------------------------------------------------------------------------
# the policy-free rule (Q2)
# ---------------------------------------------------------------------------------------------

# the clearance thresholds and the order of preference, restated; the script asserts that they are
# the module's, so that a drift there is seen here
RULE_CLEARANCES = {"good": 0.05, "acceptable": 0.025, "marginal": 0.01, "minimal": 0.0}
RULE_BANDS = [
    ("complete", "good", "good"),
    ("acceptable", "acceptable", "good"),
    ("acceptable", "good", "acceptable"),
    ("acceptable", "acceptable", "acceptable"),
    ("marginal", "marginal", "good"),
    ("marginal", "marginal", "acceptable"),
    ("marginal", "good", "marginal"),
    ("marginal", "acceptable", "marginal"),
    ("marginal", "marginal", "marginal"),
    ("minimal", "minimal", "minimal"),
]
MIN_POINTS = 5


def check_rule_constants():
    import importlib

    P = importlib.import_module("ComputeTargets.GkSourcePolicyData")

    assert P.CLEARANCE_GOOD == RULE_CLEARANCES["good"]
    assert P.CLEARANCE_ACCEPTABLE == RULE_CLEARANCES["acceptable"]
    assert P.CLEARANCE_MARGINAL == RULE_CLEARANCES["marginal"]
    assert P.MIN_SPLINE_DATA_POINTS == MIN_POINTS
    restated = [(q, [f"numeric_{n}", f"WKB_{w}"]) for q, n, w in RULE_BANDS]
    assert restated == P.CLASSIFICATION_BANDS, (restated, P.CLASSIFICATION_BANDS)


def policy_free_crossover(nodes):
    """
    The crossover as a consequence of a GkSource's coverage alone. ``nodes`` is the GkSource's
    source sample in *ascending* redshift, as (redshift, has_numeric, has_WKB) triples. No policy
    argument.

    - the primary WKB run is the contiguous run of WKB nodes that starts at the lowest node; the
      numeric region runs from the lowest numeric node to the top;
    - fewer than five nodes in a region means it cannot be splined;
    - with both regions splinable and overlapping, the crossover is the **highest** overlap node
      with WKB and numeric data in the first band of clearances that holds any node; with none,
      the top of the primary WKB run, at quality "minimal".

    Returns (type, quality, crossover redshift or None, diagnostics).
    """
    diag = {}
    top = len(nodes) - 1
    # primary WKB run
    wkb_top = None
    if nodes[0][2]:
        i = 0
        while i <= top and nodes[i][2]:
            i += 1
        wkb_top = i - 1
    num_low = next((i for i, n in enumerate(nodes) if n[1]), None)

    wkb_ok = wkb_top is not None and (wkb_top + 1) >= MIN_POINTS
    num_ok = (
        num_low is not None and sum(1 for n in nodes[num_low:] if n[1]) >= MIN_POINTS
    )
    if not wkb_ok and not num_ok:
        return "fail", "incomplete", None, diag
    if not wkb_ok:
        return "numeric", ("complete" if num_low == 0 else "incomplete"), None, diag
    if not num_ok:
        return "WKB", ("complete" if wkb_top == top else "incomplete"), None, diag
    if num_low >= wkb_top:
        return "mixed", "incomplete", nodes[num_low][0], diag

    lo = log(1.0 + nodes[num_low][0].z)
    hi = log(1.0 + nodes[wkb_top][0].z)
    overlap = [n for n in nodes[num_low : wkb_top + 1] if n[1] and n[2]]
    diag["overlap_nodes"] = len(overlap)
    for band, (quality, need_n, need_w) in enumerate(RULE_BANDS):
        cands = []
        for z, _, _ in overlap:
            lz = log(1.0 + z.z)
            c_num = (lz - lo) / lo
            c_wkb = (hi - lz) / hi
            if c_num > RULE_CLEARANCES[need_n] and c_wkb > RULE_CLEARANCES[need_w]:
                cands.append(z)
        if cands:
            chosen = max(cands, key=lambda z: z.z)
            diag["band"] = band
            diag["candidates"] = len(cands)
            diag["lowest_candidate"] = min(cands, key=lambda z: z.z)
            return "mixed", quality, chosen, diag
    diag["band"] = "fallback"
    diag["candidates"] = 0
    return "mixed", "minimal", nodes[wkb_top][0], diag


# ---------------------------------------------------------------------------------------------
# one wavenumber
# ---------------------------------------------------------------------------------------------


def run_k(args):
    k_index, k = args
    from ComputeTargets.GkNumericIntegration import (
        RHS,
        GkNumericIntegration,
        GkNumericValue,
    )
    from ComputeTargets.GkSource import GkSource, assemble_GkSource_values
    from ComputeTargets.GkSourcePolicyData import _classify_crossover
    from ComputeTargets.GkWKBIntegration import GkWKBValue
    from ComputeTargets.WKB_Gk import Gk_omegaEff_sq
    from config.defaults import (
        DEFAULT_FLOAT_PRECISION,
        DEFAULT_GK_NUMERIC_ABS_TOLERANCE,
        DEFAULT_GK_NUMERIC_REL_TOLERANCE,
    )
    from MetadataConcepts import GkSourcePolicy
    from Quadrature.integrators.numeric_with_phase_cut import numeric_with_phase_cut

    t0 = time.time()
    S = _STATE
    src, resp, proxy = S["src"], S["resp"], S["proxy"]
    kx = kexit_standin(S["cosmology"], float(k), k_index + 1, S["units"])
    e3, e4, e6 = kx.z_exit_subh_e3, kx.z_exit_subh_e4, kx.z_exit_subh_e6
    L2 = sqrt(e3 * e4)

    # numeric G rows: z_source -> (response ids with a value, z_init)
    numeric_cover = {}
    z_init_of = {}
    for z_s in src:
        if not z_s.z > e4 - DEFAULT_FLOAT_PRECISION:
            continue
        response_zs = resp.truncate(z_s, keep="lower").truncate(
            0.85 * e6, keep="higher-include"
        )
        if len(response_zs) == 0:
            continue
        search_begin = min(e3, z_s.z)
        out = numeric_with_phase_cut._function(
            proxy,
            kx,
            z_s,
            response_zs,
            initial_value=0.0,
            initial_deriv=1.0,
            RHS=RHS,
            omega_sq=Gk_omegaEff_sq,
            atol=DEFAULT_GK_NUMERIC_ABS_TOLERANCE,
            rtol=DEFAULT_GK_NUMERIC_REL_TOLERANCE,
            delta_logz=None,
            mode="stop",
            stop_search_window_z_begin=search_begin,
            stop_search_window_z_end=e6,
            task_label="q2q3",
            object_label="G",
            warn_unresolved_osc=False,
            break_point_kind=GkNumericIntegration.BREAK_POINT_KIND,
        )
        n = len(out["value_sample"])
        produced = list(response_zs)[:n]
        numeric_cover[z_s.store_id] = {
            z.store_id: (out["value_sample"][i], out["deriv_sample"][i])
            for i, z in enumerate(produced)
        }
        z_init_of[z_s.store_id] = kx.z_exit - out["stop_deltaz_subh"]

    # WKB rows: z_source -> response ids
    wkb_cover = {}
    seeded = 0
    for z_s in src:
        pool = resp.truncate(z_s, keep="lower")
        if len(pool) == 0:
            continue
        if z_s.z >= L2 and z_s.store_id in numeric_cover:
            seeded += 1
            pool = pool.truncate(min(e3, z_init_of[z_s.store_id]), keep="lower")
            if len(pool) == 0:
                continue
        wkb_cover[z_s.store_id] = {z.store_id for z in pool}

    policy = GkSourcePolicy(
        store_id=1, label="q2q3", Levin_threshold=1.0, numeric_policy="maximize-WKB"
    )

    rows = []
    for z_r in resp:
        z_sample = src.truncate(z_r, keep="higher")
        numeric_data = {}
        WKB_data = {}
        for z_s in z_sample:
            nc = numeric_cover.get(z_s.store_id)
            if nc is not None and z_r.store_id in nc:
                G, Gp = nc[z_r.store_id]
                v = GkNumericValue(
                    None, z_r, G, Gp, analytic_G_rad=0.0, analytic_Gprime_rad=0.0
                )
                v._parent_serial = 10**6 + z_s.store_id
                numeric_data[z_s.store_id] = v
            wc = wkb_cover.get(z_s.store_id)
            if wc is not None and z_r.store_id in wc:
                v = GkWKBValue(
                    None,
                    z_r,
                    H_ratio=1.0,
                    theta_mod_2pi=1.0,
                    theta_div_2pi=0,
                    G_WKB=float(np.sin(1.0)),
                    sin_coeff=1.0,
                    cos_coeff=0.0,
                    analytic_G_rad=0.0,
                    analytic_Gprime_rad=0.0,
                    theta_residual=0.0,
                    amplitude=1.0,
                    omega=1.0,
                    piece_index=0,
                )
                v._parent_serial = 2 * 10**6 + z_s.store_id
                WKB_data[z_s.store_id] = v
        with contextlib.redirect_stdout(io.StringIO()) as captured:
            payload = assemble_GkSource_values._function(
                kx, z_r, z_sample, numeric_data, WKB_data
            )
        warnings = captured.getvalue().count("!! WARNING")
        payload["store_id"] = 1
        # what the factory read supplies for a row whose metadata column is empty
        payload.setdefault("metadata", {})
        source = GkSource(
            payload,
            model=proxy,
            k=kx,
            z_response=z_r,
            z_sample=z_sample,
            parents=payload["parents"],
        )
        result = _classify_crossover(source, policy)

        nodes = [
            (v.z_source, v.has_numeric, v.has_WKB)
            for v in sorted(source.values, key=lambda v: v.z_source.z)
        ]
        r_type, r_quality, r_cross, diag = policy_free_crossover(nodes)

        c_float = result.get("crossover_z", None)
        # the classifier returns the crossover as a float; recover its node by exact equality
        if c_float is None:
            c_ids = []
        else:
            c_ids = [z.store_id for z in z_sample if z.z == c_float]
        rows.append(
            dict(
                k=float(k),
                z_r=z_r,
                n_sample=len(z_sample),
                type=result["type"],
                quality=result["quality"],
                crossover=c_float,
                crossover_ids=c_ids,
                rule_type=r_type,
                rule_quality=r_quality,
                rule_crossover=None if r_cross is None else r_cross.z,
                rule_crossover_id=None if r_cross is None else r_cross.store_id,
                diag={
                    kk: (vv.z if hasattr(vv, "z") else vv) for kk, vv in diag.items()
                },
                numeric_smallest=(
                    None
                    if source.numeric_smallest_z is None
                    else source.numeric_smallest_z.z
                ),
                primary_top=(
                    None
                    if source.primary_WKB_largest_z is None
                    else source.primary_WKB_largest_z.z
                ),
                n_numeric=sum(1 for n in nodes if n[1]),
                n_wkb=sum(1 for n in nodes if n[2]),
                warnings=warnings,
                metadata=result["metadata"],
            )
        )
    return dict(
        k=float(k),
        e3=e3,
        e4=e4,
        e6=e6,
        L2=L2,
        numeric_rows=len(numeric_cover),
        wkb_rows=len(wkb_cover),
        seeded=seeded,
        rows=rows,
        seconds=time.time() - t0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scope", choices=sorted(SCOPES))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k-limit", type=int, default=None)
    a = ap.parse_args()

    check_rule_constants()
    t0 = time.time()
    _build_state(a.scope)
    S = _STATE
    ks = list(S["ks"])
    if a.k_limit is not None:
        ks = ks[: a.k_limit]
    from CosmologyConcepts import redshift_grid_digest

    zs = [z.z for z in S["src"]]
    zr = [z.z for z in S["resp"]]
    src_top_ids = [z.store_id for z in S["src"]]
    top_resp = S["resp"].max
    nodes_at_or_above_top_resp = sum(1 for z in S["src"] if z.z >= top_resp.z)
    consumed_limit = S["src"][10]

    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(a.workers, initializer=_init_worker, initargs=(a.scope,)) as pool:
        results = pool.map(run_k, list(enumerate(ks)), chunksize=1)

    lines = []
    w = lines.append
    w(f"script q2q3_geometry.py sha256 {SCRIPT_SHA256}")
    w(f"python {sys.version.split()[0]}; argv {sys.argv[1:]}")
    w(f"scope {a.scope}: {SCOPES[a.scope][3]}")
    from ComputeTargets.tests.wkb_reference import (
        PRODUCTION_Z_INIT_LAMBDACDM,
        PRODUCTION_Z_INIT_QCD,
    )

    w(
        f"model {SCOPES[a.scope][0]}; z_init {S['z_init']!r} (wkb_reference's production "
        f"constants: LambdaCDM {PRODUCTION_Z_INIT_LAMBDACDM!r}, QCD {PRODUCTION_Z_INIT_QCD!r}); "
        f"z_end {SCOPES[a.scope][2]}"
    )
    w(
        f"source grid: {len(zs)} nodes, digest {redshift_grid_digest(zs)}, "
        f"protected {len(S['grid'].protected_z)}; response grid: {len(zr)} nodes, digest "
        f"{redshift_grid_digest(zr)}"
    )
    w(
        f"top response node z={top_resp.z!r}; source nodes at or above it: "
        f"{nodes_at_or_above_top_resp}; (N_source - 1) mod 12 = {(len(zs) - 1) % 12}"
    )
    w(
        f"QuadSourceIntegral consumes responses strictly below z_source_sample[10] = "
        f"{consumed_limit.z!r} (main.py:3296-3304): responses excluded = "
        f"{sum(1 for z in S['resp'] if not z.z < consumed_limit.z)}"
    )
    w(f"wavenumbers {len(ks)}; wall {time.time() - t0:.1f} s")
    w("")

    all_rows = [r for res in results for r in res["rows"]]
    tq = Counter((r["type"], r["quality"]) for r in all_rows)
    w("## classification (type, quality): rows")
    for key, n in sorted(tq.items()):
        w(f"  {key[0]:8s} {key[1]:11s} {n}")
    w(f"  total {len(all_rows)}")
    w("")

    # agreement with the rule
    mism = []
    for r in all_rows:
        same = (
            r["type"] == r["rule_type"]
            and r["quality"] == r["rule_quality"]
            and r["crossover"] == r["rule_crossover"]
            and (
                (r["crossover"] is None and r["rule_crossover_id"] is None)
                or r["crossover_ids"] == [r["rule_crossover_id"]]
            )
        )
        if not same:
            mism.append(r)
    w("## Q2: _classify_crossover against the policy-free rule")
    w(
        f"  rows compared {len(all_rows)}; equal on type, quality, crossover float (==) and "
        f"crossover node store id: {len(all_rows) - len(mism)}; differing: {len(mism)}"
    )
    for r in mism[:20]:
        w(f"  DIFF k={r['k']:.6e} z_r={r['z_r'].z:.6e} {r}")
    mixed = [r for r in all_rows if r["type"] == "mixed" and r["crossover"] is not None]
    w(
        f"  crossover nodes recovered by exact float equality: "
        f"{sum(1 for r in mixed if len(r['crossover_ids']) == 1)} of {len(mixed)} mixed rows "
        f"(each exactly one node)"
    )
    bands = Counter(str(r["diag"].get("band")) for r in mixed)
    w(f"  first non-empty band reached on mixed rows: {dict(sorted(bands.items()))}")
    multi = [r for r in mixed if r["diag"].get("candidates", 0) > 1]
    w(
        f"  mixed rows with more than one candidate in that band: {len(multi)} of {len(mixed)}"
    )
    distinct = sorted({r["crossover"] for r in mixed if r["quality"] == "complete"})
    w(
        f"  distinct crossover_z over mixed/complete rows: {len(distinct)} "
        f"{[f'{c:.7e}' for c in distinct[:6]]}"
    )
    w(
        "  | k (/Mpc) | z_response | quality | band | candidates | crossover_z (highest, "
        "chosen) | lowest candidate | overlap nodes |"
    )
    w("  |---|---|---|---|---|---|---|---|")
    for r in mixed:
        d = r["diag"]
        low = d.get("lowest_candidate")
        w(
            f"  | {r['k']:.6e} | {r['z_r'].z:.6e} | {r['quality']} | {d.get('band')} | "
            f"{d.get('candidates')} | {r['crossover']:.10e} | "
            f"{'-' if low is None else f'{low:.10e}'} | {d.get('overlap_nodes')} |"
        )
    w("")

    # Q3: route census and the unusual rows
    w("## Q3: routes reached")
    routes = Counter()
    for r in all_rows:
        if r["type"] == "fail":
            routes["fail"] += 1
        elif r["type"] in ("numeric", "WKB") and r["quality"] == "incomplete":
            routes[f"{r['type']}/incomplete"] += 1
        elif r["type"] == "mixed" and r["quality"] == "incomplete":
            routes["mixed/no-overlap"] += 1
        elif r["type"] == "mixed" and r["diag"].get("band") == "fallback":
            routes["mixed/minimal fallback"] += 1
        elif r["type"] == "mixed" and r["quality"] == "minimal":
            routes["mixed/minimal from band 9 (not the fallback)"] += 1
        else:
            routes[f"{r['type']}/{r['quality']}"] += 1
    for key, n in sorted(routes.items()):
        w(f"  {key}: {n}")
    w("")
    odd = [
        r
        for r in all_rows
        if r["quality"] in ("incomplete", "minimal") or r["type"] == "fail"
    ]
    w(f"  rows on a failure, incomplete or minimal route: {len(odd)}")
    w(
        "  | k (/Mpc) | z_response | consumed by QuadSourceIntegral | type | quality | source "
        "nodes | numeric nodes | WKB nodes | numeric_smallest_z | primary_WKB_largest_z | "
        "crossover_z | band | metadata |"
    )
    w("  |---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in odd:
        consumed = r["z_r"].z < consumed_limit.z
        w(
            f"  | {r['k']:.6e} | {r['z_r'].z:.6e} | {'yes' if consumed else 'no'} | "
            f"{r['type']} | {r['quality']} | {r['n_sample']} | {r['n_numeric']} | "
            f"{r['n_wkb']} | {r['numeric_smallest']} | {r['primary_top']} | "
            f"{r['crossover']} | {r['diag'].get('band')} | {r['metadata']} |"
        )
    w("")

    w("## by k")
    w(
        "| k (/Mpc) | z_e3 | z_e4 | z_e6 | sqrt(z_e3 z_e4) | numeric rows | WKB rows (seeded) | "
        "numeric | mixed | WKB | fail | other | assembly warnings | seconds |"
    )
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for res in results:
        c = Counter(r["type"] for r in res["rows"])
        w(
            f"| {res['k']:.6e} | {res['e3']:.6e} | {res['e4']:.6e} | {res['e6']:.6e} | "
            f"{res['L2']:.6e} | {res['numeric_rows']} | {res['wkb_rows']} ({res['seeded']}) | "
            f"{c['numeric']} | {c['mixed']} | {c['WKB']} | {c['fail']} | "
            f"{sum(v for t, v in c.items() if t not in ('numeric', 'mixed', 'WKB', 'fail'))} | "
            f"{sum(r['warnings'] for r in res['rows'])} | {res['seconds']:.1f} |"
        )
    if a.scope == "a3v2":
        w("")
        w("## A3 v2 census against this reproduction, by k (numeric / mixed / WKB)")
        ok = 0
        for res in results:
            c = Counter(r["type"] for r in res["rows"])
            mine = (c["numeric"], c["mixed"], c["WKB"])
            ref = next(
                v for kk, v in A3V2_CENSUS.items() if abs(kk / res["k"] - 1) < 1e-6
            )
            ok += mine == ref
            w(
                f"  k={res['k']:.6e}: census {ref}, here {mine}, {'equal' if mine == ref else 'DIFFERENT'}"
            )
        w(f"  equal on {ok} of {len(results)} wavenumbers")

    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
