"""levin-phase-floor prompt 08 Part A, (Rb): 07d refs7's scripts/refs_inputs_refs7.py (copied byte for byte into from_07d_refs7/)
copied, changed only where marked "prompt 08": the captures are this Part's capture manifests (capture_worker_08.py; units matched to 07d's census); a call's rtol is its census rtol from the manifest; features from refs_feats_rb08; the title names 08. refs7's text follows.

levin-phase-floor prompt 07d, refs7: 07d Part A's scripts/refs_inputs_07d.py (a record; copied unchanged into
scripts/from_07d_measurement/) copied, changed only where marked "refs7": each integrand's capture is its entry in
out/capture_refs7.json (x1_capture_refs7.py's, checked against 07d's census) in place of Part A's replay manifest;
the selection is state/selection_refs7.json (a list, each entry with ``sid``); Route B's features are
refs_feats_refs7's (refs_feats_07d's, split_steep from leafref_refs7). The set name is ``r7``. 07d Part A's text follows.

levin-phase-floor prompt 07d Part A, section 2.6: the reference readings' inputs and their cost features, for a drawn set
((Ra) or (Rt)). New in 07d.

For each drawn integrand (its call's capture, the blob's SHA-256 checked) it writes the call's own pickle
(state/refs/inputs/<key>.pkl, as one_reading.py and leafref read it), the tool's route (``route_of``), and the features the
projection reads: Route A, the panel counts of FCC and QAWO at resolutions 1 and 2 (the tool's ``RouteA.panels``); Route B,
07c Part A's features (refs_projection_07c.feats: production segments, n_split at split ratio 1.8, D_nonmono).
Writes out/refs/inputs_<SET>.json. Usage: PYTHONPATH=<tree>:<scripts> python -B refs_inputs_07d.py SET SELECTION_JSON
(SET ra or rt; the selection's ``selection`` entries carry ``sid``).
"""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE / "from_07c_measurement"))
from prov import header, sha256  # noqa: E402


def qawo_panel_count(A, res):
    """The number of panels RouteA.panels("qawo", res) returns, counted without listing them (at a large K the list
    has millions of entries): per u-segment, the tool's dyadic_tiling count of full panels plus its remainder loop,
    the same arithmetic in the same order."""
    import math

    import mpmath as mp
    from tools.filon_reference import ROUTE_A_QAWO, SLIVER_BITS

    cfg = ROUTE_A_QAWO[res]
    ee = [mp.exp(u) for u in A.u_segments(cfg["du"])]
    Kabs = abs(float(A.K_exact))
    n = 0
    for L, R in zip(ee[:-1], ee[1:]):
        h_max = min(cfg["Pmax"] / (2 * Kabs), float(R - L) / 2)
        h = math.ldexp(1.0, math.floor(math.log2(h_max)))
        count = int(mp.floor((R - L) / (2 * h)))
        n += count
        pos = L + count * (2 * h)
        rem = R - pos
        hh = h / 2
        min_width = 2 * h * 2.0 ** (-SLIVER_BITS)
        while rem >= min_width and hh > 0:
            if rem >= 2 * hh:
                n += 1
                pos = pos + 2 * hh
                rem = R - pos
            hh = hh / 2
        if rem > 0:
            n += 1
    return n


def main():
    set_, sel_p = sys.argv[1], Path(sys.argv[2])
    out_p = ROOT / "out" / "refs" / f"inputs_{set_}.json"
    if out_p.exists():
        raise SystemExit(f"{out_p} exists")
    (ROOT / "state" / "refs" / "inputs").mkdir(parents=True, exist_ok=True)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    from tools.filon_reference import _make_state, route_of

    # refs7: the captures are x1_capture_refs7.py's (out/capture_refs7.json), each with its pickle's path, offset, length
    # and SHA-256; Part A read its replay manifest (replay_07d.manifest) here
    import glob as _g08  # prompt 08: the captures are capture_worker_08.py's manifests (state/captures/*/captures_*.json)
    caps = [dict(e, sid=f"{e['unit']}|g{e['index']}") for p in sorted(_g08.glob(str(ROOT / "state" / "captures" / "*" / "captures_*.json"))) for e in json.loads(Path(p).read_text())["captures"] if not e.get("error")]  # prompt 08
    man = {f"d:{c['sid']}": c for c in caps if c['matched']}  # prompt 08: path, offset, length, sha256 in the entry; only units matched to the census
    sel = json.loads(sel_p.read_text())  # refs7: a list (Part A: ["selection"])
    rows = {}
    for e in sel:
        sid = e["sid"]
        c = man.get(f"d:{sid}")
        if c is None:
            raise SystemExit(f"{sid}: not in the replay manifest")
        key = f"{set_}-{sid.replace('|', '-')}"
        with open(c["path"], "rb") as f:
            f.seek(c["offset"])
            blob = f.read(c["length"])
        if hashlib.sha256(blob).hexdigest() != c["sha256"]:
            raise SystemExit(f"{sid}: capture blob has another SHA-256")
        pk = ROOT / "state" / "refs" / "inputs" / f"{key}.pkl"
        if not pk.exists():
            pk.write_bytes(blob)
        import ray.cloudpickle as cp

        call = cp.loads(blob)
        route = route_of(call)
        feat = {}
        if route == "A":
            st = _make_state(call, "A", None)
            A = st["route"]
            for res in (1, 2):
                feat[f"panels_fcc_r{res}"] = len(A.panels("fcc", res))
                feat[f"panels_qawo_r{res}"] = qawo_panel_count(A, res)
            feat["K_abs"] = abs(float(A.K_exact))
        else:
            from refs_feats_rb08 import feats  # prompt 08  # refs7: refs_feats_07d's copy; 07c's, copied (refs_projection_07c cannot be imported here)

            feat = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in feats(call).items()}
        rows[key] = {"sid": sid, "unit": call["unit"], "index": call["index"], "rtol": c["census"]["rtol"],  # prompt 08
                      "route": route,
                     "kind": "analytic" if route == "A" else "group", "pickle": str(pk), "pickle_sha256": c["sha256"],
                     "notify_label": call["notify_label"], "features": feat}
        print(key, route, feat, flush=True)
    hdr = header(Path(__file__).resolve(), f"levin-phase-floor 08 Part A: (Rb) reference inputs ({set_})", [sel_p])  # refs7: the title; prompt 08: the title
    out_p.write_text(json.dumps({"header": hdr, "inputs": rows}, indent=1))
    print("wrote", out_p, sha256(out_p))


if __name__ == "__main__":
    main()
