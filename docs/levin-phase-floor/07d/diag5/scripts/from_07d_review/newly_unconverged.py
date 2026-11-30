"""Final review (levin-phase-floor 07d Part C, §C.2): the ten group calls converged in 07c's census and unconverged in
07d's, broken down from the two checkpoints and their region pickles (read only; each line's and pickle record's SHA-256
checked). Asked by the laptop orchestrator for the final report. Read only but for OUT_JSON.

usage: python -I -B newly_unconverged.py OUT_JSON

For each call, at both codes: value, abserr, the request (declared_06h.request), abserr/request, converged, num_regions,
max_depth, leaves (Levin / CC), E_share (resolution, floor, truncation) and E_largest_share, abserr_eprime_sum,
abserr_fallback, abserr_roundoff, budget (budget_met, num_untrusted_found/returned, num_floor_limited), the chase
carrier (route, depth, trusted before, share), solves_by_purpose; at 07d the four counts (at 07c they do not exist; the
fallback-half solves of solves_by_purpose stand as the nearest count). From the pickle: each returned region's abserr
summed by type (0 Levin, 1 CC), the largest region (type, depth, abserr, share of the call's abserr), and how much of the
call's abserr the CC regions carry; regions over the same [start, end] at both codes are matched, and the change in the
CC regions' abserr on matched regions is reported (on unmatched ones the tree itself changed).
"""
import hashlib, json, pickle, sys
from collections import Counter
from pathlib import Path

M = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var")
SRC = {"07d": (M / "levin-phase-floor-07d/review/final/index07d.json", M / "runs/levin-phase-floor-07d-census-20261125T131837",
               "529ed91551678714ef289545804fcda09209a7b4cd51141acd955dbe577db215"),
       "07c": (M / "levin-phase-floor-07c/review/final/index07c.json", M / "runs/levin-phase-floor-07c-census-20261119T201419",
               "33d94ce21077cd23f29da65ef967b64676db6722c081b999946bbc91c822a38e")}
CALLS = [("0-14051@1e-7", 6), ("0-14051@1e-8", 6), ("0-12660@1e-8", 0), ("0-12720@1e-8", 4), ("0-12858@1e-8", 0),
         ("0-14312@1e-8", 5), ("0-33925@1e-8", 0), ("1-10926@1e-8", 6), ("1-11248@1e-8", 4), ("3-38017@1e-8", 4)]
IX = {w: json.load(open(s[0])) for w, s in SRC.items()}
for w, s in SRC.items():
    assert IX[w]["sha256"] == s[2]
f_ = lambda v: None if v is None else float.fromhex(v["hex"]) if isinstance(v, dict) else float(v)


def unit(w, key):
    e = IX[w]["units"][key]
    with open(SRC[w][1] / "checkpoint.jsonl", "rb") as f:
        f.seek(e[0]); raw = f.read(e[1])
    assert hashlib.sha256(raw).hexdigest() == e[2]
    d = json.loads(raw)["data"]
    with open(SRC[w][1] / d["pickle"], "rb") as g:
        g.seek(d["pickle_offset"]); rp = g.read(d["pickle_length"])
    assert hashlib.sha256(rp).hexdigest() == d["pickle_record_sha256"]
    return d, pickle.loads(rp)


def describe(w, key, i):
    d, p = unit(w, key)
    c = [x for x in d["calls"] if x["index"] == i][0]
    r = [x for x in p["regions"] if x["index"] == i][0]
    ab = f_(c["abserr"]); req = f_(c["declared_06h"]["request"])
    typ = r["type"].astype(int); ae = r["abserr"].astype(float)
    by = {int(t): float(ae[typ == t].sum()) for t in set(typ.tolist())}
    k = int(ae.argmax())
    ch = c.get("chase_07c") or {}; car = ch.get("carrier") or {}
    out = dict(unit=d["unit"], label=c["notify_label"].split("group ")[-1], value=c["value"]["hex"], abserr=ab, request=req,
               abserr_over_request=ab / req, converged=c["converged"], num_regions=c["num_regions"], max_depth=c["max_depth"],
               leaves=c["leaves"], E_share={a: f_(b) for a, b in c["E_share"].items()}, E_largest_share=c["E_largest_share"],
               abserr_eprime_sum=f_(c["abserr_eprime_sum"]), abserr_fallback=f_(c["abserr_fallback"]),
               abserr_roundoff=f_(c["abserr_roundoff"]),
               budget={a: c["budget"][a] for a in ("budget_met", "num_untrusted_found", "num_untrusted_returned",
                                                   "num_floor_limited", "num_at_depth_max", "disagree")},
               chase=dict(stops=c["num_chase_stops"], stopped_leaves=c["num_chase_stopped_leaves"],
                          carrier={a: (f_(car[a]) if isinstance(car.get(a), dict) else car.get(a))
                                   for a in ("type", "depth", "trusted_before", "share", "declared_resolution")} if car else None),
               solves_by_purpose=c["solves_by_purpose"],
               cc_counts={a: c.get(a) for a in ("num_cc_solves", "num_cc_gate_route_changes", "num_cc_noise_set", "num_cc_resampled")},
               regions_abserr_by_type={("Levin" if t == 0 else "CC" if t == 1 else str(t)): v for t, v in by.items()},
               regions_n_by_type={("Levin" if t == 0 else "CC" if t == 1 else str(t)): int((typ == t).sum()) for t in set(typ.tolist())},
               largest_region=dict(type="Levin" if typ[k] == 0 else "CC", depth=int(r["depth"][k]), abserr=float(ae[k]),
                                   share=float(ae[k]) / ab, trusted=int(r["trusted"][k])),
               _regions={(float(a), float(b)): (int(t), float(e)) for a, b, t, e in zip(r["start"], r["end"], typ, ae)})
    return out


res = []
for key, i in CALLS:
    D, C = describe("07d", key, i), describe("07c", key, i)
    rd, rc = D.pop("_regions"), C.pop("_regions")
    common = set(rd) & set(rc)
    cc_same = [x for x in common if rd[x][0] == 1 and rc[x][0] == 1]
    route = Counter(f"{'L' if rc[x][0] == 0 else 'CC'}->{'L' if rd[x][0] == 0 else 'CC'}" for x in common)
    m = dict(n_common_regions=len(common), n_only_07d=len(set(rd) - common), n_only_07c=len(set(rc) - common),
             common_route=dict(route),
             cc_common_abserr_07c=sum(rc[x][1] for x in cc_same), cc_common_abserr_07d=sum(rd[x][1] for x in cc_same),
             abserr_only_07d_regions=sum(rd[x][1] for x in set(rd) - common),
             abserr_only_07c_regions=sum(rc[x][1] for x in set(rc) - common))
    res.append(dict(key=key, index=i, d07=D, c07=C, matched=m))
    print(f"\n== {D['unit']} #{i} {D['label']}")
    for w, X in (("07d", D), ("07c", C)):
        print(f"  {w}: abserr/request {X['abserr_over_request']:.4g} conv {X['converged']} regions {X['num_regions']} depth "
              f"{X['max_depth']} leaves L/CC {X['leaves']['levin']}/{X['leaves']['cc']} E_share "
              f"{ {a: f'{b / X['abserr']:.3f}' for a, b in X['E_share'].items()} } largest {X['E_largest_share']}; "
              f"regions abserr by type { {a: f'{b / X['abserr']:.3f}' for a, b in X['regions_abserr_by_type'].items()} } "
              f"largest region {X['largest_region']}")
        print(f"       budget {X['budget']} chase {X['chase']} cc {X['cc_counts']} fallback-half solves "
              f"{X['solves_by_purpose'].get('fallback half, for _adaptive_levin')}")
    print("  matched:", m)
Path(sys.argv[1]).write_text(json.dumps(dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                             calls=res), indent=1, default=str))
