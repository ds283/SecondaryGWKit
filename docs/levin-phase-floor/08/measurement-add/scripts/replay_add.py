"""(prompt 08 addendum: Part A's replay_08.py copied as replay_add.py, changed only where marked "prompt 08 addendum":
- the variants are state/variants_add.json's (Part A's VKD and VKDV by their files, and the hybrids);
- the knots are read by the extended reader, knots_add.call_knots_add, on every analytic component (section 9.2.4
  item 1); the SHA-256 of the list supplied must equal the knot pass's record (state/knots/<name>.json);
- **reproduction** (section 9.2.4 item 3): at VKD and VKDV, on a group call and on an analytic call whose knots Part
  A's reader read (Part A's record of the call at that variant has knots_supplied True), the replay must equal Part
  A's record (out/replays/<variant>/ of Part A's records) bit for bit: ``replay`` (value, abserr, num_regions,
  max_depth, converged and the counts), ``extra_08``, the solve counts, n_knots and every returned leaf
  (``reproduces_partA``); one that does not makes the process exit 3 at its end. Elsewhere ``reproduces_partA`` is
  None. The tree (07d's code) is not replayed: its records are Part A's.)

levin-phase-floor prompt 08 Part A (sections 2.1, 2.5): replay captured calls in this process at 07d's module (the
worktree's, "tree") or at a variant of state/variants_08.json, and check each against its record. New in 08 Part A,
after 07d Part A''s replay_a2.py (copied byte for byte into from_07d_a2/; its helpers ``StopInstrument``,
``leaf_records``, ``jsonable``, ``load_capture``, ``fname`` are 07d Part A''s replay_07d.py, imported, not edited).

Calls (a sid file, one per line):
- ``a2:<name>``: a call of Part A''s V93T10 replay set (4,220), its capture, rtol and atol from Part A''s V93T10 replay
  record ``<name>.json`` (var/levin-phase-floor-07d/measurement-a2/out/replays/V93T10/, read only). **At the tree the
  replay must equal that record** in ``replay`` (value, abserr, num_regions, max_depth, converged, the two refusal
  counts, the chase stop's three counts) and ``leaves`` (every returned region, Part A''s ``leaf_records``) bit for bit
  (``equals_record``);
- ``cap:<manifest>#<k>``: entry k of one of this Part's capture manifests (capture_worker_08.py), at its census rtol
  and atol. **At the tree it must equal 07d's census record** of the call: value and abserr by hex, converged,
  num_regions, max_depth (``equals_record``).

At a variant the same comparisons are recorded (``equals_record``: the variant left the call as 07d's code returns it).
A variant whose module sets ``_V08_TAKES_KNOTS = True`` receives the call's knots through ``adaptive_levin_sincos``'s
keyword ``knots`` (the argument prompt section 1 requires): the edges strictly inside the call's span that Part A''s
reader returns (``leafref_v4.call_knots``: production_edges, else the analytic reader); ``None`` where it reads none,
counted (``knots_supplied`` False), where the variant behaves as 07d's code. Every result key starting ``num_08_`` is
recorded.

Writes OUT_DIR/<variant>/<fname(sid)>.json; refuses to overwrite.
Usage: PYTHONPATH=<tree> python -B replay_08.py VARIANT OUT_DIR SIDS_FILE PART NPARTS
"""

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_add import A2_DIR, PARTA, ROOT, TREE_LQ, header_dict, sha256  # noqa: E402  # prompt 08 addendum

V93T10_DIR = A2_DIR / "out" / "replays" / "V93T10"


def main():
    variant, out_dir, sids_p, part, nparts = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), \
        int(sys.argv[5])
    sids = [s for j, s in enumerate(x for x in sids_p.read_text().split() if x) if j % nparts == part]
    vdir = out_dir / variant
    VL = None
    vj = None
    if variant == "tree":
        import AdaptiveLevin.levin_quadrature as LQ

        module_path = TREE_LQ
    else:
        import variant_loader as VL  # 06k's, in this directory (byte-identical to Part A''s copy)

        vj = json.loads((ROOT / "state" / "variants_add.json").read_text())["variants"][variant]  # prompt 08 addendum
        LQ = VL.install(Path(vj["path"]), vj["sha256"], f"v08_{variant}")
        module_path = Path(vj["path"])
        if getattr(LQ, "_VARIANT_08", None) != variant:
            raise SystemExit("the variant's constant is not its name")
    import ray

    import AdaptiveLevin
    import a2_loader_08 as A2L

    RP, R4 = A2L.load("replay_07d", "leafref_v4")
    import knots_add as KA  # prompt 08 addendum
    import knots_pass_add as KP  # prompt 08 addendum: knots_sha
    n_repro_fail = 0  # prompt 08 addendum
    if AdaptiveLevin.levin_quadrature is not LQ or Path(LQ.__file__).resolve() != Path(module_path).resolve():
        raise SystemExit("the module the replay runs is not the one named")
    module_sha = sha256(module_path)
    if variant == "tree" and not module_sha.startswith("90e2cd3a"):
        raise SystemExit("the tree's module is not 07d's")
    takes_knots = bool(getattr(LQ, "_V08_TAKES_KNOTS", False))
    inst = RP.StopInstrument(LQ)
    inst.install()
    vdir.mkdir(parents=True, exist_ok=True)
    hdr = header_dict(__file__, inputs=[Path(RP.__file__), Path(R4.__file__), Path(KA.__file__)])  # prompt 08 addendum
    hdr.update(variant=variant, module=str(module_path), module_sha256=module_sha,
               variant_evidence=None if VL is None else RP.jsonable(VL.evidence()))
    manifests = {}
    n_eq = 0
    for sid in sids:
        if sid.startswith("cap:"):  # v3: a capture's output is named by its unit and index (the sid holds a path)
            mp_, k_ = sid[4:].rsplit("#", 1)
            if mp_ not in manifests:
                manifests[mp_] = json.loads(Path(mp_).read_text())["captures"]
            e_ = manifests[mp_][int(k_)]
            out_p = vdir / f"cap_{e_['unit']}_g{e_['index']}.json"
        else:
            out_p = vdir / f"{RP.fname(sid)}.json"
        if out_p.exists():
            raise SystemExit(f"{out_p} exists")
        if sid.startswith("a2:"):
            rec_p = V93T10_DIR / f"{sid[3:]}.json"
            record = json.loads(rec_p.read_text())
            cap = record["header"]["capture"]
            rtol, atol = record["rtol"], record["atol"]
            want = {"replay": record["replay"], "leaves": record["leaves"]}
            src = {"record": str(rec_p), "record_sha256": sha256(rec_p)}
        elif sid.startswith("cap:"):
            mp, k = sid[4:].rsplit("#", 1)
            if mp not in manifests:
                manifests[mp] = json.loads(Path(mp).read_text())["captures"]
            cap = manifests[mp][int(k)]
            cen = cap["census"]
            rtol, atol = cen["rtol"], cen["atol"]
            want = {"census": cen}
            src = {"manifest": mp, "entry": int(k)}
        else:
            raise SystemExit(f"{sid}: unknown kind")
        rec = RP.load_capture(cap)
        kw = dict(rec["kw"])
        # v2: Part A''s V93T10 records hold rtol and atol as hex strings; the census index as floats
        rtol, atol = (float.fromhex(x) if isinstance(x, str) else float(x) for x in (rtol, atol))
        kw["rtol"], kw["atol"] = rtol, atol
        knots, knots_supplied = None, None
        ksha = None  # prompt 08 addendum
        if takes_knots:
            lo, hi = min(rec["x_span"]), max(rec["x_span"])
            edges, _, _, _ = KA.call_knots_add(rec, lo, hi)  # prompt 08 addendum: the extended reader
            knots = None if edges is None else [e for e in edges if lo < e < hi]
            knots_supplied = knots is not None
            kw["knots"] = knots
            ksha = None if knots is None else KP.knots_sha([float(x).hex() for x in knots])  # prompt 08 addendum
            kp = json.loads((ROOT / "state" / "knots" / f"{out_p.stem}.json").read_text())  # prompt 08 addendum
            if kp["knots_sha256"] != ksha:  # prompt 08 addendum
                raise SystemExit(f"{sid}: the knots supplied are not the knot pass's")  # prompt 08 addendum
        inst.begin()
        t0 = time.perf_counter()
        result = LQ.adaptive_levin_sincos(rec["x_span"], rec["f"], rec["theta"], **kw)
        wall = time.perf_counter() - t0
        st = inst.state
        inst.state = None
        regs = result["regions"]
        got = {"value": RP.H(result["value"]), "abserr": RP.H(result["abserr"]), "num_regions": int(result["num_regions"]),
               "max_depth": int(max(r.depth for r in regs)), "converged": bool(result["converged"]),
               "num_edge_rule_refusals": int(result.get("num_edge_rule_refusals", -1)),
               "num_range_rule_refusals": int(result.get("num_range_rule_refusals", -1)),
               "num_chase_stops": int(result.get("num_chase_stops", -1)),
               "num_chase_stopped_leaves": int(result.get("num_chase_stopped_leaves", -1)),
               "num_chase_noise_bisections": int(result.get("num_chase_noise_bisections", -1))}
        leaves = RP.jsonable(RP.leaf_records(result, st["recs"] if st else []))
        if "replay" in want:
            diff = sorted(k for k in got if got[k] != want["replay"].get(k))
            leaves_equal = leaves == want["leaves"]
            equals = not diff and leaves_equal
        else:
            cen = want["census"]
            diff = [k for k, v in (("value", got["value"] == cen["value"]), ("abserr", got["abserr"] == cen["abserr"]),
                                   ("converged", got["converged"] == cen["converged"]),
                                   ("num_regions", got["num_regions"] == cen["num_regions"]),
                                   ("max_depth", got["max_depth"] == cen["max_depth"])) if not v]
            leaves_equal = None
            equals = not diff
        doc = {"header": hdr, "sid": sid, "variant": variant, "source": src, "capture": cap, "rtol": rtol, "atol": atol,
               "replay": got, "keys_differing_from_record": diff, "leaves_equal_record": leaves_equal,
               "equals_record": equals, "wall_s": wall, "notify_label": rec.get("notify_label"),
               "x_span": [RP.H(rec["x_span"][0]), RP.H(rec["x_span"][1])],
               "num_subregion_solves": result.get("num_subregion_solves"),
               "num_untrusted_regions": result.get("num_untrusted_regions"),
               "num_cc_solves": result.get("num_cc_solves"),
               "extra_08": {k: RP.jsonable(v) for k, v in result.items() if str(k).startswith("num_08_")},
               "takes_knots": takes_knots, "knots_supplied": knots_supplied,
               "n_knots": None if knots is None else len(knots),
               "stop_instrument": {"fail": None if st is None else st["fail"]},
               "leaves": leaves, "ray_initialized": ray.is_initialized(),
               "knots_sha256": ksha if takes_knots else None}  # prompt 08 addendum
        # prompt 08 addendum: reproduction of Part A's record at VKD and VKDV
        repro, repro_diff = None, None  # prompt 08 addendum
        pa_p = PARTA / "out" / "replays" / variant / out_p.name  # prompt 08 addendum
        if variant in ("VKD", "VKDV"):  # prompt 08 addendum
            pa = json.loads(pa_p.read_text())  # prompt 08 addendum
            if pa["sid"] != sid:  # prompt 08 addendum
                raise SystemExit(f"{sid}: Part A's record {pa_p} is of {pa['sid']}")  # prompt 08 addendum
            if "group" in (pa.get("notify_label") or "") or pa["knots_supplied"]:  # prompt 08 addendum
                keys = ("replay", "extra_08", "num_subregion_solves", "num_untrusted_regions", "num_cc_solves",  # prompt 08 addendum
                        "n_knots", "knots_supplied", "leaves", "equals_record", "keys_differing_from_record")  # prompt 08 addendum
                mine = json.loads(json.dumps(RP.jsonable(doc)))  # prompt 08 addendum: as written
                repro_diff = [k for k in keys if mine.get(k) != pa.get(k)]  # prompt 08 addendum
                repro = not repro_diff  # prompt 08 addendum
                n_repro_fail += not repro  # prompt 08 addendum
        doc["reproduces_partA"], doc["reproduction_keys_differing"] = repro, repro_diff  # prompt 08 addendum
        doc["partA_record"] = str(pa_p) if repro is not None else None  # prompt 08 addendum
        out_p.write_text(json.dumps(RP.jsonable(doc)))
        n_eq += equals
        print(f"{sid} {variant}: {'EQUALS RECORD' if equals else 'DIFFERS ' + str(diff) + ' leaves ' + str(leaves_equal)}"
              f" {wall:.2f} s; reproduces Part A {doc['reproduces_partA']} {doc['reproduction_keys_differing'] or ''}", flush=True)  # prompt 08 addendum
        if ray.is_initialized():
            raise SystemExit("Ray was initialised")
    print(f"{n_eq} of {len(sids)} equal their record")
    print(f"{n_repro_fail} fail to reproduce Part A's record")  # prompt 08 addendum
    if n_repro_fail:  # prompt 08 addendum
        sys.exit(3)  # prompt 08 addendum


if __name__ == "__main__":
    main()
