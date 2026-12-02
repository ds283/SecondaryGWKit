"""
levin-phase-floor prompt 08, Part B, section 3 (f) and section 9.3.5: the review calls replayed at the commit from
hashed copies of their captures, each compared with VKDH5's replay record and, where it has one, scored against its
reference.

The captures are ray.cloudpickle blobs (ray.cloudpickle.loads; nothing starts Ray), each a dict holding the captured
f, theta, kw and x_span; they unpickle against 07d Part A''s harness (docs/levin-phase-floor/07d/measurement-a2/
scripts/harness.py, its lru_cache reducer), whose directory is put on sys.path. They are not in the repository: the
directory holding them is this script's argument, and each file's SHA-256 is checked against section 9.3.5's.

For each call:
1. **The route.** The objects QuadSourceIntegral builds the integrand from are recovered from the capture's closures
   (as 08's readers recover them: a group call's G, T_q and T_r functions, its regime and its group's signs; a
   three-Bessel call's Bessel phase and modulus objects and their coefficients), and QuadSourceIntegral's own helper
   (_phase_group_knots or _three_bessel_knots) is run on them. Its list must equal the readers' list for the call
   (tools.filon_reference.production_edges for a group call, Part A''s extended reader call_knots_add for an analytic
   one) by hex, and its SHA-256 (of the JSON of the hex list, separators "," and ":") must equal the call's record in
   docs/levin-phase-floor/08/measurement-add/state/knots_lists_add.json.
2. **The replay.** adaptive_levin_sincos(x_span, f, theta, **kw) at the commit, kw the capture's with rtol and atol
   taken from VKDH5's record (as Part A'''s replay_add.py took them) and knots the list of step 1, under 07d's stop
   instrument (replay_07d.StopInstrument, as Part A'' ran it). Compared with VKDH5's record
   (docs/levin-phase-floor/08/measurement-add/out/replays/VKDH5/<name>.json) in float.hex: every key of its "replay"
   (value, abserr, num_regions, max_depth, converged, the rate rules' and the chase stop's counts), the counts by
   section 1.4's mapping (num_knot_checks against num_08_checks and num_08_redeclared, num_knot_values against
   num_08_value_changed, num_knot_solves against num_08_extra_solves, knots_supplied against not num_08_no_knots,
   num_08_refusals 0), n_knots, and every returned leaf (replay_07d.leaf_records).
3. **The score,** by 07's rule, |value - ref| / abserr (honest at or below 1), for R2-28 and d:h-1e-7-2-1577|a18
   against docs/levin-phase-floor/07d/measurement/out/tables/scores_07d.json and h-1e-8-0-33853 #4 against
   docs/levin-phase-floor/07d/refs7/out/scores.json; with the reference's spread over abserr.

Usage, from the repository root:
  ./venv/bin/python docs/levin-phase-floor/08/code/replay_review_08.py CAPTURE_DIR
Writes out/replay_review_08.txt and out/replay_review_08.json. No Ray and no datastore.
"""

import hashlib
import importlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import mpmath as mp

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
DOCS = REPO / "docs/levin-phase-floor"
HARNESS_DIR = DOCS / "07d/measurement-a2/scripts"
REPLAY_07D = HARNESS_DIR / "replay_07d.py"
REPLAY_07D_SHA256 = "95cd02e909d925d226393125051d19c749f5e47a0daeabe5bc3f5ee1533a1190"
READER = DOCS / "08/measurement-add/scripts/knots_add.py"
READER_SHA256 = "b4c346d626602471eea99d11b21ecec3f133f1568beeba7fb0a2025ba3606a04"
KNOTS_LISTS = DOCS / "08/measurement-add/state/knots_lists_add.json"
RECORDS = DOCS / "08/measurement-add/out/replays/VKDH5"
SCORES_07D = DOCS / "07d/measurement/out/tables/scores_07d.json"
SCORES_REFS7 = DOCS / "07d/refs7/out/scores.json"
OUT = Path(__file__).resolve().parent / "out"

# section 9.3.5: capture file, its SHA-256, VKDH5's record name, the reference (file, key) or None
CALLS = [
    (
        "R_c-1e-7-0-13757-5.pkl",
        "6dcd388539af86b4e662fa0e9787b0ecd48171ec1aa41e92cb49095b7e4bf90f",
        "a2_R_c-1e-7-0-13757-5",
        ("07d", "R:c-1e-7-0-13757-5"),
    ),
    (
        "h-1e-8-0-33853_g4.pkl",
        "dc89b1fdb8ede70b5b1c3c402270f3af886201695d0b0f1184bf63be41cbb445",
        "cap_h-1e-8-0-33853_g4",
        ("refs7", "h-1e-8-0-33853|g4"),
    ),
    (
        "d_h-1e-7-2-1577_a18.pkl",
        "fab9ac09851994883742843b57ddcf50c3a84bb5d1e7364012da443d322e3838",
        "a2_d_h-1e-7-2-1577_a18",
        ("07d", "d:h-1e-7-2-1577|a18"),
    ),
    (
        "R_a_R2-21.pkl",
        "d952849a950d97e8cd8bb7d8844584ec5ba4dd242ab2fa23034a9d085c875eaf",
        "a2_R_a_R2-21",
        None,
    ),
    (
        "R_a_R2-27.pkl",
        "9c169e8f7507a3a4c60ccbf5776ec542a109350c477adb723e8311e41103e880",
        "a2_R_a_R2-27",
        None,
    ),
    (
        "R_a_R2-23.pkl",
        "018fa0ae95187126e1c5af2ec71eca87c44b7763ea6ba8d932e5a1594d9beb31",
        "a2_R_a_R2-23",
        None,
    ),
]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256(path):
    return sha256_bytes(Path(path).read_bytes())


def load_by_path(name, path, digest):
    if sha256(path) != digest:
        raise SystemExit(f"{path} has another SHA-256")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def knots_sha(values):
    hexes = [float(v).hex() for v in values]
    return hashlib.sha256(json.dumps(hexes, separators=(",", ":")).encode()).hexdigest()


def closure_dict(fn):
    return dict(zip(fn.__code__.co_freevars, [c.cell_contents for c in fn.__closure__]))


def route_knots(QSI, rec):
    """QuadSourceIntegral's helper, run on the objects the capture's integrand was built from."""
    f, theta, x_span = rec["f"], rec["theta"], rec["x_span"]
    label = rec.get("notify_label") or ""
    if "group" in label:
        terms_at = f[0].__closure__[2].cell_contents
        cl = closure_dict(terms_at.__wrapped__)
        G_factor, q_factor, r_factor = cl["G_factor"], cl["q_factor"], cl["r_factor"]
        regime = tuple(bool(x) for x in cl["regime"])
        active = theta["theta"].__closure__[0].cell_contents
        factors = (G_factor, q_factor, r_factor)
        signs = tuple(
            next((s for s, fac in active if fac is factor), 0) for factor in factors
        )
        Gk_f = G_factor._Gk if regime[0] else None
        knots = QSI._phase_group_knots(
            x_span, regime, signs, Gk_f, q_factor._f, r_factor._f
        )
        how = f"group: regime {regime}, signs {signs}"
    else:
        group = theta["theta"].__self__
        for component in f:
            if getattr(component, "__closure__", None) is None:
                continue
            cl = closure_dict(component)
            if "mod_Gk" not in cl:
                cl = closure_dict(cl["Levin_f"])
            break
        c = group.coefficients
        knots = QSI._three_bessel_knots(
            x_span,
            (
                (group.phases[0], c[0]),
                (group.phases[1], c[1]),
                (group.phases[2], c[2]),
                (cl["mod_Gk"], cl["k"].k),
                (cl["mod_Tk"], cl["q"].k * cl["cs"]),
                (cl["mod_Tk"], cl["r"].k * cl["cs"]),
            ),
        )
        how = f"three-Bessel {label}"
    return knots, how


def score(ref, value_hex, abserr_hex, spread):
    mp.mp.dps = 50
    v = mp.mpf(float.fromhex(value_hex))
    e = mp.mpf(float.fromhex(abserr_hex))
    return float(abs(v - mp.mpf(ref)) / e), float(mp.mpf(spread) / e)


def main():
    capture_dir = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(
        1, str(HARNESS_DIR)
    )  # the captures' lru_cache reducer (harness._rebuild_lru_cache)
    RP = load_by_path("replay_07d_08b", REPLAY_07D, REPLAY_07D_SHA256)
    KA = load_by_path("knots_add_08b", READER, READER_SHA256)
    QSI = importlib.import_module("ComputeTargets.QuadSourceIntegral")
    import AdaptiveLevin.levin_quadrature as LQ
    import ray
    import ray.cloudpickle as cp

    lists = {
        v["name"]: v for v in json.loads(KNOTS_LISTS.read_text())["calls"].values()
    }
    scores_07d = json.loads(SCORES_07D.read_text())["calls"]
    scores_refs7 = {c["sid"]: c for c in json.loads(SCORES_REFS7.read_text())["calls"]}
    inst = RP.StopInstrument(LQ)
    inst.install()
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--short"], cwd=REPO, capture_output=True, text=True
    ).stdout
    lines = [
        "levin-phase-floor 08 Part B: the review calls of section 9.3.5 replayed at the commit",
        f"script sha256 {sha256(__file__)}; git HEAD {head}; levin_quadrature.py sha256 {sha256(LQ.__file__)}; "
        f"QuadSourceIntegral.py sha256 {sha256(QSI.__file__)}",
        f"git status --short at the run: {status.strip().replace(chr(10), '; ') or 'empty'}",
        f"inputs: replay_07d.py {REPLAY_07D_SHA256}; knots_add.py {READER_SHA256}; knots_lists_add.json "
        f"{sha256(KNOTS_LISTS)}; scores_07d.json {sha256(SCORES_07D)}; refs7 scores.json {sha256(SCORES_REFS7)}",
        "",
    ]
    out = {"script_sha256": sha256(__file__), "git_head": head, "calls": []}
    n_ok = 0
    for fname, digest, name, ref in CALLS:
        blob = (capture_dir / fname).read_bytes()
        if sha256_bytes(blob) != digest:
            raise SystemExit(f"{fname} has another SHA-256")
        rec = cp.loads(blob)
        record_path = RECORDS / f"{name}.json"
        record = json.loads(record_path.read_text())
        listed = lists[name]
        # 1. the route, and the readers
        knots, how = route_knots(QSI, rec)
        lo, hi = min(rec["x_span"]), max(rec["x_span"])
        edges, _, _, _ = KA.call_knots_add(rec, lo, hi)
        readers = [e for e in edges if lo < e < hi]
        route_equal = [float(k).hex() for k in knots] == [
            float(k).hex() for k in readers
        ]
        sha_equal = knots_sha(knots) == listed["knots_sha256"] == record["knots_sha256"]
        # 2. the replay
        kw = dict(rec["kw"])
        kw["rtol"] = float.fromhex(record["rtol"])
        kw["atol"] = float.fromhex(record["atol"])
        kw["knots"] = knots
        inst.begin()
        t0 = time.perf_counter()
        result = LQ.adaptive_levin_sincos(rec["x_span"], rec["f"], rec["theta"], **kw)
        wall = time.perf_counter() - t0
        st = inst.state
        inst.state = None
        regs = result["regions"]
        got = {
            "value": RP.H(result["value"]),
            "abserr": RP.H(result["abserr"]),
            "num_regions": int(result["num_regions"]),
            "max_depth": int(max(r.depth for r in regs)),
            "converged": bool(result["converged"]),
            "num_edge_rule_refusals": int(result["num_edge_rule_refusals"]),
            "num_range_rule_refusals": int(result["num_range_rule_refusals"]),
            "num_chase_stops": int(result["num_chase_stops"]),
            "num_chase_stopped_leaves": int(result["num_chase_stopped_leaves"]),
            "num_chase_noise_bisections": int(result["num_chase_noise_bisections"]),
        }
        replay_diff = sorted(
            k for k in record["replay"] if got.get(k) != record["replay"][k]
        )
        x08 = record["extra_08"]
        counts = {
            k: result[k]
            for k in (
                "num_knot_checks",
                "num_knot_values",
                "num_knot_solves",
                "knots_supplied",
            )
        }
        counts_equal = (
            counts["num_knot_checks"]
            == x08["num_08_checks"]
            == x08["num_08_redeclared"]
            and counts["num_knot_values"] == x08["num_08_value_changed"]
            and counts["num_knot_solves"] == x08["num_08_extra_solves"]
            and counts["knots_supplied"] == (not x08["num_08_no_knots"])
            and x08["num_08_refusals"] == 0
            and len(knots) == record["n_knots"]
        )
        leaves = json.loads(
            json.dumps(RP.jsonable(RP.leaf_records(result, st["recs"] if st else [])))
        )
        leaves_equal = leaves == record["leaves"]
        equal = not replay_diff and counts_equal and leaves_equal and st["fail"] is None
        ok = equal and route_equal and sha_equal
        n_ok += ok
        row = {
            "capture": fname,
            "capture_sha256": digest,
            "record": str(record_path.relative_to(REPO)),
            "notify_label": rec.get("notify_label"),
            "route": how,
            "n_knots": len(knots),
            "route_equals_readers": route_equal,
            "knots_sha256_equals_record": sha_equal,
            "replay": got,
            "counts": counts,
            "replay_keys_differing": replay_diff,
            "counts_equal_mapped": counts_equal,
            "leaves_equal": leaves_equal,
            "stop_instrument_fail": st["fail"],
            "equals_VKDH5_record": equal,
            "wall_s": wall,
            "ray_initialized": ray.is_initialized(),
        }
        text = (
            f"{name} ({rec.get('notify_label')}): {how}; {len(knots)} knots, the readers' list {route_equal}, "
            f"SHA-256 as recorded {sha_equal}\n"
            f"   value {got['value']} abserr {got['abserr']} regions {got['num_regions']} depth {got['max_depth']} "
            f"converged {got['converged']} checks/values/solves {counts['num_knot_checks']}/"
            f"{counts['num_knot_values']}/{counts['num_knot_solves']}; equal to VKDH5's record: keys "
            f"{not replay_diff} {replay_diff or ''}, counts {counts_equal}, {len(leaves)} leaves {leaves_equal}; "
            f"wall {wall:.2f} s"
        )
        if ref is not None:
            src, key = ref
            if src == "07d":
                entry = scores_07d[key]
                ref_value, spread = entry["ref"], entry["spread"]
            else:
                entry = scores_refs7[key]
                ref_value, spread = entry["reference_30"], entry["spread"]
            ratio, spread_ratio = score(ref_value, got["value"], got["abserr"], spread)
            row["score"] = {
                "reference": ref_value,
                "reference_source": src,
                "ratio": ratio,
                "spread_over_abserr": spread_ratio,
                "verdict": (
                    "honest"
                    if ratio <= 1.0
                    else ("dishonest" if got["converged"] else "unconverged")
                ),
            }
            text += (
                f"\n   against its reference ({src}): |v - ref| / abserr = {ratio:.4g} ({row['score']['verdict']}); "
                f"spread / abserr {spread_ratio:.3g}"
            )
        lines.append(text)
        out["calls"].append(row)
        if ray.is_initialized():
            raise SystemExit("Ray was initialised")
    lines.append("")
    lines.append(
        f"{n_ok} of {len(CALLS)} calls equal VKDH5's record with the readers' list"
    )
    (OUT / "replay_review_08.txt").write_text("\n".join(lines) + "\n")
    (OUT / "replay_review_08.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(lines))
    if n_ok != len(CALLS):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
