"""levin-phase-floor prompt 07d section 9.4.5, Z8 ("the code is V93T10"), at the census's stop check. New in 07d, after
07c's score_y8_07c.py (a record, not edited), whose form it keeps; every difference from it is "prompt 07d". Read only.

The records (state/predictions.md part 5, Z8): every file of Part A′'s
var/levin-phase-floor-07d/measurement-a2/out/replays/V93T10/ (4,220), each checked first against its SHA-256 and size
in docs/levin-phase-floor/07d/measurement-a2/KEPT_REPLAYS_ON_MAC_STUDIO/V93T10.txt. Each record's ``sid`` names its call
in Part A's manifests, var/levin-phase-floor-07d/measurement/state/calls_07d*.json ``calls`` (the manifests Part A′'s
replay_a2.py read), whose ``census`` is the census call as ``<unit>|<g|a><index>`` (g: the unit's ``calls``, a: its
``other_calls``; an entry with an ``override`` was replayed at the override's rtol, and its ``census`` names the call at
that rtol). A record whose ``census`` starts ``r32:`` (R31's rehearsal row, R32's capture) is not a census call and is set
aside, listed.

**The mapping is checked**: each record's own ``census`` field (07c's census record of the call, as Part A′ wrote it)
must equal 07c's census call so named (from 07c's checkpoint, via state/index_07c.json) in value, abserr, converged and
num_regions (and max_depth where the record has it).

**The comparison**: the record's ``replay`` (V93T10's outputs) against this census's call so named, in value and abserr
(``float.hex``), ``converged``, ``num_regions`` and ``max_depth``. Z8 holds if every record is equal in all five. Where two
records name one census call (one per rtol of the same capture, or a call named by two sets), each is compared.

Writes OUT_JSON (provenance, every record's two records and its verdict) and prints a summary. Exits 1 unless Z8 holds.
Usage: python -B score_z8_07d.py RUN_DIR OUT_JSON
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import CHECKPOINT07C_SHA256, MAIN, REPLAYS_V93T10, REPLAYS_V93T10_LIST, RUN07C, header, sha256  # noqa: E402

PART_A = MAIN / "var" / "levin-phase-floor-07d" / "measurement"
MANIFESTS = sorted((PART_A / "state").glob("calls_07d*.json"))
INDEX07C = HERE.parent / "state" / "index_07c.json"
KEYS = ("value", "abserr", "converged", "num_regions", "max_depth")
COUNTS = ("num_cc_solves", "num_cc_gate_route_changes", "num_cc_noise_set", "num_cc_resampled")


def hx(v):
    return v.get("hex") if isinstance(v, dict) else v


def parse(cs):
    unit, rest = cs.split("|")
    return unit, ("group" if rest[0] == "g" else "analytic"), int(rest[1:])


def call_of(d, kind, index):
    cs = [c for c in d.get("calls" if kind == "group" else "other_calls") or [] if c["index"] == index]
    return cs[0] if len(cs) == 1 else None


def main():
    run_dir, out_p = Path(sys.argv[1]), Path(sys.argv[2])
    ck = run_dir / "checkpoint.jsonl"
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 07d: Z8, the census against V93T10's replays",
                 MANIFESTS + [REPLAYS_V93T10_LIST, INDEX07C])
    for l in hdr:
        print(l, flush=True)
    kept = {}
    for line in REPLAYS_V93T10_LIST.read_text().splitlines():
        if line and not line.startswith("#"):
            s_, n_, rel = line.split(None, 2)
            kept[rel] = (s_, int(n_))
    files = sorted(REPLAYS_V93T10.glob("*.json"))
    bad_files = [str(f) for f in files if kept.get(str(f.relative_to(MAIN))) != (sha256(f), f.stat().st_size)]
    if bad_files or len(files) != len(kept):
        raise SystemExit(f"replay files differ from their list: {len(files)} files, {len(kept)} listed, {bad_files[:5]}")
    man = {}
    for p in MANIFESTS:
        man.update(json.loads(p.read_text())["calls"])
    recs_rep = {}
    for f in files:
        d = json.loads(f.read_text())
        if d["sid"] in recs_rep:
            raise SystemExit(f"{d['sid']} in two files")
        recs_rep[d["sid"]] = (f, d)
    missing = [s for s in recs_rep if s not in man]
    if missing:
        raise SystemExit(f"records with no manifest entry: {missing[:5]}")
    set_aside = {s: man[s]["census"] for s in recs_rep if man[s]["census"].startswith("r32:")}
    wanted = sorted(s for s in recs_rep if s not in set_aside)
    targets = {s: parse(man[s]["census"]) for s in wanted}
    units = {t[0] for t in targets.values()}
    # this census
    mine = {}
    with open(ck) as f:
        for line in f:
            u = line[10:60].split('"', 1)[0]
            if u in units:
                r = json.loads(line)
                if r["unit"] in mine:
                    raise SystemExit(f"{r['unit']} twice in the checkpoint")
                mine[r["unit"]] = r["data"]
    # 07c's census, for the mapping check
    idx = json.loads(INDEX07C.read_text())
    if idx["checkpoint_sha256"] != CHECKPOINT07C_SHA256:
        raise SystemExit("the index is not of 07c's checkpoint")
    theirs = {}
    with open(RUN07C / "checkpoint.jsonl", "rb") as f:
        for u in sorted(units):
            e = idx["units"][u]
            f.seek(e["offset"])
            theirs[u] = json.loads(f.read(e["length"]))["data"]
    rows = {}
    n_eq = n_map = 0
    for sid in wanted:
        unit, kind, index = targets[sid]
        fp, rp = recs_rep[sid]
        rep = rp["replay"]
        rep_t = [rep.get(k) for k in KEYS]
        row = {"census_sid": man[sid]["census"], "unit": unit, "kind": kind, "index": index, "set": rp.get("set"),
               "variant": rp.get("variant"), "replay": dict(zip(KEYS, rep_t)), "replay_file": fp.name}
        c7 = call_of(theirs.get(unit, {}), kind, index)
        cen7 = rp.get("census") or {}
        map_keys = [k for k in KEYS if k in cen7]
        row["mapping_ok"] = c7 is not None and all(hx(c7.get(k)) == cen7.get(k) for k in map_keys)
        n_map += row["mapping_ok"]
        d = mine.get(unit)
        c = None if d is None or d["status"] != "done" else call_of(d, kind, index)
        if c is None:
            row.update(census=None, equal=False, why="unit missing, not done, or the call not found")
        else:
            cen_t = [hx(c.get(k)) for k in KEYS]
            row["census"] = dict(zip(KEYS, cen_t))
            row["census_counts"] = [c.get(k) for k in COUNTS]
            row["differing"] = [k for k, a, b in zip(KEYS, cen_t, rep_t) if a != b]
            row["equal"] = not row["differing"]
        n_eq += bool(row["equal"])
        rows[sid] = row
    holds = n_eq == len(wanted) and n_map == len(wanted)
    doc = {"header": hdr, "run_dir": str(run_dir), "n_files": len(files), "set_aside": set_aside,
           "n_records": len(wanted), "n_equal": n_eq, "n_mapping_ok": n_map,
           "n_distinct_census_calls": len(set(targets.values())),
           "variants": sorted({str(r["variant"]) for r in rows.values()}),
           "n_acted": sum(1 for r in rows.values() if (r.get("census_counts") or [0])[0]),
           "n_untouched": sum(1 for r in rows.values() if (r.get("census_counts") or [None])[0] == 0),
           "z8_holds": holds, "failures": {k: r for k, r in rows.items() if not r["equal"] or not r["mapping_ok"]},
           "records": rows}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=1))
    print(f"files {len(files)} (all equal to their list); set aside (not census calls) {set_aside}; records {len(wanted)}; "
          f"distinct census calls {doc['n_distinct_census_calls']}; variants {doc['variants']}; mapping checked against "
          f"07c's census {n_map}; equal in all five {n_eq}; acted (num_cc_solves > 0) {doc['n_acted']}, untouched "
          f"{doc['n_untouched']}")
    for k, r in list(doc["failures"].items())[:20]:
        print(f"FAILS {k}: mapping {r['mapping_ok']}; {r.get('why') or r.get('differing')} census {r.get('census')} "
              f"replay {r['replay']}")
    print(f"Z8: {'all equal' if holds else 'NOT all equal'}")
    print(f"wrote {out_p} sha256 {sha256(out_p)}")
    return 0 if holds else 1


if __name__ == "__main__":
    sys.exit(main())
