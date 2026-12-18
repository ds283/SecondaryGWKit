"""
Handover prompt 27, Part A, Q2 and Q3 on hand-built and fixture GkSources, Ray-free.

1. Every GkSource the fixture store holds (StoreFixtures.real_store_fixtures.FULL_SHARDED_ROWS,
   completed by fill_required exactly as the store is written), rebuilt as the factory read would
   return it, and classified.
2. One hand-built GkSource per route of _classify_crossover, assembled by the production
   assemble_GkSource_values._function from a stated coverage pattern (which source nodes carry
   numeric data, which WKB), and classified under maximize-WKB; the same object under the other
   accepted value, "maximize-numeric".
3. The policy-free rule of q2q3_geometry.py, compared with the classifier on every object here by
   == on type, quality, the crossover float and the crossover node's store id.
4. The top-of-grid arithmetic behind the `fail` route on a production grid, on every source grid
   the records name, and the grids this script can rebuild.
5. Three reading checks made executable: GkSourcePolicyData has no z_response; each policy
   constructor's warning prints the default rather than the value it rejected.

Output: one text file, whose first line names this script's SHA-256.
"""

import contextlib
import hashlib
import importlib
import io
import sys
from math import log10
from types import SimpleNamespace

import numpy as np

SCRIPT_SHA256 = hashlib.sha256(open(__file__, "rb").read()).hexdigest()

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from q2q3_geometry import (  # noqa: E402
    check_rule_constants,
    exit_z,
    policy_free_crossover,
)

from ComputeTargets.GkNumericIntegration import GkNumericValue  # noqa: E402
from ComputeTargets.GkSource import (  # noqa: E402
    GkSource,
    GkSourceValue,
    assemble_GkSource_values,
)
from ComputeTargets.GkWKBIntegration import GkWKBValue  # noqa: E402
from ComputeTargets.tests.convergence_reference import (  # noqa: E402
    UNITS,
    _Proxy,
    _Wavenumber,
)
from CosmologyConcepts import redshift, redshift_array  # noqa: E402
from MetadataConcepts import GkSourcePolicy, QuadSourcePolicy  # noqa: E402

P = importlib.import_module("ComputeTargets.GkSourcePolicyData")

out = []
w = out.append


def kexit(store_id=1):
    # far from every node used below, so assemble_GkSource_values's z_e3/z_e4 warnings do not fire
    return SimpleNamespace(
        k=_Wavenumber(1.0, store_id, UNITS),
        store_id=store_id,
        z_exit=1e30,
        z_exit_subh_e3=1e29,
        z_exit_subh_e4=1e28,
        z_exit_subh_e6=1e27,
    )


PROXY = _Proxy(None, UNITS)


def build(z_values, pattern):
    """A GkSource over ``z_values`` (ascending), where ``pattern`` holds one character per node,
    lowest first: 'n' numeric only, 'w' WKB only, 'b' both."""
    assert len(z_values) == len(pattern)
    zs = [redshift(store_id=100 + i, z=float(z)) for i, z in enumerate(z_values)]
    z_sample = redshift_array(z_array=zs)
    numeric_data, WKB_data = {}, {}
    for z, c in zip(zs, pattern):
        if c in "nb":
            v = GkNumericValue(
                None, zs[0], 0.1, 0.2, analytic_G_rad=0.0, analytic_Gprime_rad=0.0
            )
            v._parent_serial = 1000 + z.store_id
            numeric_data[z.store_id] = v
        if c in "wb":
            v = GkWKBValue(
                None,
                zs[0],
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
            v._parent_serial = 2000 + z.store_id
            WKB_data[z.store_id] = v
    with contextlib.redirect_stdout(io.StringIO()):
        payload = assemble_GkSource_values._function(
            kexit(), zs[0], z_sample, numeric_data, WKB_data
        )
    payload["store_id"] = 1
    payload.setdefault("metadata", {})
    return GkSource(
        payload,
        model=PROXY,
        k=kexit(),
        z_response=zs[0],
        z_sample=z_sample,
        parents=payload["parents"],
    )


def classify(source, numeric_policy):
    with contextlib.redirect_stdout(io.StringIO()):
        policy = GkSourcePolicy(store_id=1, label="q3", numeric_policy=numeric_policy)
    try:
        return P._classify_crossover(source, policy), None
    except Exception as e:  # recorded, not hidden
        return None, f"{type(e).__name__}: {e}"


def compare(source, result):
    nodes = [
        (v.z_source, v.has_numeric, v.has_WKB)
        for v in sorted(source.values, key=lambda v: v.z_source.z)
    ]
    r_type, r_quality, r_cross, diag = policy_free_crossover(nodes)
    c = result.get("crossover_z")
    ids = [] if c is None else [z.store_id for z in source.z_sample if z.z == c]
    equal = (
        result["type"] == r_type
        and result["quality"] == r_quality
        and c == (None if r_cross is None else r_cross.z)
        and ids == ([] if r_cross is None else [r_cross.store_id])
    )
    return equal, diag, ids


def report(name, source, geometry):
    res, err = classify(source, "maximize-WKB")
    eq, diag, ids = compare(source, res)
    alt, alt_err = classify(source, "maximize-numeric")
    w(f"### {name}")
    w(f"- geometry: {geometry}")
    w(
        f"- numeric_smallest_z = "
        f"{None if source.numeric_smallest_z is None else source.numeric_smallest_z.z}; "
        f"primary_WKB_largest_z = "
        f"{None if source.primary_WKB_largest_z is None else source.primary_WKB_largest_z.z}; "
        f"z_sample min/max = {source.z_sample.min.z} / {source.z_sample.max.z}"
    )
    w(
        f"- maximize-WKB: type={res['type']} quality={res['quality']} "
        f"crossover_z={res.get('crossover_z')!r} (node ids {ids}) metadata={res['metadata']}"
    )
    w(
        f"- policy-free rule equal by ==: {eq}; band {diag.get('band')}; candidates "
        f"{diag.get('candidates')}; lowest candidate "
        f"{getattr(diag.get('lowest_candidate'), 'z', None)!r}"
    )
    if alt_err is not None:
        w(f"- maximize-numeric: raises {alt_err}")
    else:
        w(
            f"- maximize-numeric: type={alt['type']} quality={alt['quality']} "
            f"crossover_z={alt.get('crossover_z')!r}"
        )
    w("")
    return res, eq


def main():
    check_rule_constants()
    import q2q3_geometry

    w(f"script q3_routes.py sha256 {SCRIPT_SHA256}")
    w(f"imports q2q3_geometry.py sha256 {q2q3_geometry.SCRIPT_SHA256}")
    w(f"python {sys.version.split()[0]}")
    w("")

    # -----------------------------------------------------------------------------------------
    w("## 1. The fixture store's GkSources (StoreFixtures/real_store_fixtures.py)")
    w("")
    from StoreFixtures.real_store_fixtures import (
        FULL_REPLICATED_ROWS,
        FULL_SHARDED_ROWS,
        fill_required,
    )

    redshifts = {}
    for rows in [FULL_REPLICATED_ROWS] + [
        FULL_SHARDED_ROWS[s] for s in sorted(FULL_SHARDED_ROWS)
    ]:
        for row in rows.get("redshift", []):
            redshifts[row["serial"]] = row["z"]
    agree = 0
    total = 0
    for shard in sorted(FULL_SHARDED_ROWS):
        rows = fill_required(FULL_SHARDED_ROWS[shard])
        for gk in rows.get("GkSource", []):
            vals = [
                r
                for r in rows.get("GkSourceValue", [])
                if r["parent_serial"] == gk["serial"]
            ]
            z_resp = redshift(
                store_id=gk["z_response_serial"], z=redshifts[gk["z_response_serial"]]
            )
            zs = [
                redshift(
                    store_id=r["z_source_serial"], z=redshifts[r["z_source_serial"]]
                )
                for r in vals
            ]
            values = [
                GkSourceValue(
                    r["serial"],
                    z,
                    **{
                        k: r.get(k)
                        for k in (
                            "G",
                            "Gprime",
                            "theta_mod_2pi",
                            "theta_div_2pi",
                            "H_ratio",
                            "sin_coeff",
                            "cos_coeff",
                            "G_WKB",
                            "amplitude",
                            "omega",
                            "piece_index",
                        )
                    },
                )
                for r, z in zip(vals, zs)
            ]

            def opt(serial):
                return (
                    None
                    if serial is None
                    else redshift(store_id=serial, z=redshifts[serial])
                )

            payload = {
                "store_id": gk["serial"],
                "values": values,
                "numeric_smallest_z": opt(gk.get("numeric_smallest_z_serial")),
                "primary_WKB_largest_z": opt(gk.get("primary_WKB_largest_z_serial")),
                "metadata": {},
            }
            source = GkSource(
                payload,
                model=PROXY,
                k=kexit(gk["wavenumber_exit_serial"]),
                z_response=z_resp,
                z_sample=redshift_array(z_array=zs),
                parents=[(1, 1, None)],
            )
            res, eq = report(
                f"fixture shard {shard}, GkSource serial {gk['serial']}",
                source,
                f"{len(values)} values at z_source {[z.z for z in zs]}, z_response "
                f"{z_resp.z}; has_numeric {[v.has_numeric for v in values]}, has_WKB "
                f"{[v.has_WKB for v in values]}",
            )
            total += 1
            agree += eq
    w(f"fixture GkSources: {total}; policy-free rule equal on {agree}")
    w("")

    # -----------------------------------------------------------------------------------------
    w("## 2. One hand-built GkSource per route (assembled by assemble_GkSource_values)")
    w("")
    wide = list(
        np.logspace(5, 15, 41)
    )  # ln step 0.576: clearances reach the 'good' band
    narrow = list(
        np.geomspace(3.9e10, 4.3e10, 11)
    )  # ln width 0.098: clearances below 0.01
    routes = [
        (
            "R1 fail: four numeric nodes, no WKB (the top of a production response grid)",
            wide[-4:],
            "nnnn",
        ),
        (
            "R2 numeric/incomplete: three WKB-only nodes at the bottom, six numeric above",
            wide[:9],
            "wwwnnnnnn",
        ),
        (
            "R3 WKB/incomplete: six WKB-only nodes, three numeric-only above",
            wide[:9],
            "wwwwwwnnn",
        ),
        (
            "R4a mixed/incomplete, disjoint: six WKB-only nodes, six numeric-only above",
            wide[:12],
            "wwwwwwnnnnnn",
        ),
        (
            "R4b mixed/incomplete, one shared node: five WKB-only, one node with both, five "
            "numeric-only (numeric_smallest_z == primary_WKB_largest_z)",
            wide[:11],
            "wwwwwbnnnnn",
        ),
        (
            "R5 mixed/minimal by the fallback: five WKB-only, an overlap of exactly two nodes, four "
            "numeric-only",
            wide[:11],
            "wwwwwbbnnnn",
        ),
        (
            "R6 mixed/minimal from band 9 (A3 v2's one minimal row is this kind): a narrow overlap "
            "whose interior clearances are all below 0.01",
            narrow,
            "wwwbbbbbnnn",
        ),
        (
            "R7 mixed/complete with many candidates in band 0",
            wide[:30],
            "w" * 5 + "b" * 20 + "n" * 5,
        ),
        (
            "R8 numeric/complete",
            wide[:8],
            "n" * 8,
        ),
        (
            "R9 WKB/complete",
            wide[:8],
            "w" * 8,
        ),
        (
            "R10 mixed with a WKB island above a hole (the seeded-WKB hole of D7): the primary run "
            "stops at the hole",
            wide[:16],
            "wwwwwbbbbnbbbbnn",
        ),
    ]
    summary = []
    for name, zv, pat in routes:
        src = build(zv, pat)
        res, eq = report(
            name, src, f"pattern (lowest first) {pat} over z {zv[0]:.4g}..{zv[-1]:.4g}"
        )
        summary.append((name.split(" ")[0], res["type"], res["quality"], eq))
    w("| route | type | quality | policy-free rule equal |")
    w("|---|---|---|---|")
    for r in summary:
        w(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |")
    w("")

    # -----------------------------------------------------------------------------------------
    w(
        "## 3. The top of a production response grid: source nodes at or above its top node"
    )
    w("")
    w(
        "winnow(12) keeps every 12th source node counting up from the lowest (redshift.py:260-288), "
        "so the top response node has (N - 1) mod 12 source nodes above it, and its GkSource has "
        "(N - 1) mod 12 + 1 values. Above z_e3 for every k there is no WKB data there, so "
        "(N - 1) mod 12 + 1 < 5, i.e. (N - 1) mod 12 <= 3, makes that row `fail`. main.py builds a "
        "QuadSourceIntegral only below z_source_sample[10] (main.py:3296-3304), i.e. for responses "
        "with at least 12 source nodes at or above them, so a `fail` row of this kind is never read "
        "by the source integral."
    )
    w("")
    w(
        "| grid | where recorded | N source | N response | (N-1) mod 12 | values at the top response | fail predicted |"
    )
    w("|---|---|---|---|---|---|---|")
    recorded = [
        (
            "SourceRedshiftGrid_1740_8d1d43b6",
            "A3 v2 (LambdaCDM, 8 k, zend 0.1)",
            1740,
            145,
        ),
        (
            "SourceRedshiftGrid_1159_7139cb9c",
            "R35 / prompt 24 L-b, L-a (LambdaCDM, 3 k 1e5-1e6, zend 250)",
            1159,
            97,
        ),
        (
            "SourceRedshiftGrid_1468_9ef15300",
            "prompt 24 Q-b, Q-a (QCD, 3 k 3.64e6-3e8, zend 250)",
            1468,
            130,
        ),
        (
            "784 source / 66 response",
            "verification 5.5's store, 462 rows (7 k 1e5-1e7, zend 1e7; POLICY-GEOMETRY.md:370)",
            784,
            66,
        ),
    ]
    for label, where, n, nr in recorded:
        r = (n - 1) % 12
        w(
            f"| {label} | {where} | {n} | {nr} | {r} | {r + 1} | {'yes' if r <= 3 else 'no'} |"
        )
    w("")
    w(
        "Rebuilt here (wkb_reference.source_grid, SOURCE_GRID_V2; z_init the largest k's z_exit_suph_e5 by the production solver _solve_horizon_exit):"
    )
    w("")
    from ComputeTargets.tests.wkb_reference import (
        LambdaCDMModel,
        SOURCE_GRID_V2,
        source_grid,
        to_redshift_array,
    )
    from CosmologyConcepts import redshift_grid_digest
    from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
    from CosmologyModels.LambdaCDM import Planck2018
    from Units import Mpc_units

    with contextlib.redirect_stdout(io.StringIO()):
        lc = LambdaCDMModel().cosmology
        qc = QCD_Cosmology(
            store_id=0, units=Mpc_units(), params=Planck2018(), max_z=1e20
        )
    rebuilt = [
        ("A3 v2", lc, np.logspace(log10(1e5), log10(3e8), 8), 0.1),
        (
            "main.py defaults, LambdaCDM",
            lc,
            np.logspace(log10(1e5), log10(3e8), 50),
            0.1,
        ),
        ("main.py defaults, QCD", qc, np.logspace(log10(1e5), log10(3e8), 50), 0.1),
        ("R35 / prompt 24 L", lc, np.logspace(log10(1e5), log10(1e6), 3), 250.0),
        ("prompt 24 Q", qc, np.logspace(log10(3.6405e6), log10(3e8), 3), 250.0),
    ]
    w(
        "| scope | N source | digest | N response | (N-1) mod 12 | values at the top response | fail predicted |"
    )
    w("|---|---|---|---|---|---|---|")
    for name, c, ks, zend in rebuilt:
        with contextlib.redirect_stdout(io.StringIO()):
            zi = exit_z(c, float(max(ks)), -5)
            g = source_grid(SOURCE_GRID_V2, zi, z_end=zend, cosmology=c, k_inv_Mpc=ks)
        src = to_redshift_array(g.z_values)
        prot = set(g.protected_z)
        resp = src.winnow(12, protect=[z for z in src if z.z in prot])
        n = len(src)
        top = sum(1 for z in src if z.z >= resp.max.z)
        w(
            f"| {name} | {n} | {redshift_grid_digest(g.z_values)} | {len(resp)} | {(n - 1) % 12} | "
            f"{top} | {'yes' if top < 5 else 'no'} |"
        )
    w("")

    # -----------------------------------------------------------------------------------------
    w("## 4. Reading checks")
    w("")
    from ComputeTargets.GkSourcePolicyData import GkSourcePolicyData

    w(
        f"- 'z_response' in dir(GkSourcePolicyData): {'z_response' in dir(GkSourcePolicyData)} "
        f"(main.py's dump_incomplete_GkSourcePolicy reads obj.z_response)"
    )
    for cls, name in (
        (GkSourcePolicy, "GkSourcePolicy"),
        (QuadSourcePolicy, "QuadSourcePolicy"),
    ):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            obj = cls(store_id=1, numeric_policy="no-such-policy")
        w(
            f"- {name}(numeric_policy='no-such-policy') prints {buf.getvalue().strip()!r}; "
            f"object carries {obj.numeric_policy!r}; allowed list "
            f"{importlib.import_module('MetadataConcepts.' + name)._allowed_numeric_policies}"
        )
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        obj = GkSourcePolicy(store_id=1, numeric_policy="maximize-numeric")
    w(
        f"- GkSourcePolicy(numeric_policy='maximize-numeric') is accepted silently "
        f"(printed {buf.getvalue()!r}); carries {obj.numeric_policy!r}"
    )

    print("\n".join(out))


if __name__ == "__main__":
    main()
