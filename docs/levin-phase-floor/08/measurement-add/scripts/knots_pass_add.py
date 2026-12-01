"""levin-phase-floor prompt 08, Part A'' (section 9.2.4 item 1): every replayed call's knots, read by Part A's reader
and by the extended reader (knots_add.call_knots_add), and compared. New in the addendum.

For each sid of Part A's replay list (state/sids_replay.txt of Part A, read only), the call's capture is loaded exactly
as Part A's replay_08.py loads it, and the knots strictly inside the call's span are read twice:
- ``old``: Part A's reader, 07d Part A''s ``leafref_v4.call_knots`` (from_07d_a2/, byte for byte);
- ``new``: the extended reader, with each component's reading.
**Where the old reader read a list, the new list must equal it value for value (by hex); a difference is a stop**
(prompt section 9.2.4 item 1): it is recorded (``equal_where_old_read`` False) and the process exits 3 at its end.
Each call's new list is recorded as hex strings with its SHA-256 (of the JSON text of that list of hex strings,
``json.dumps(list, separators=(",", ":"))``), the same digest replay_add.py records for the list it supplies.
Writes state/knots/<fname(sid)>.json; refuses to overwrite.
Usage: PYTHONPATH=<tree> python -B knots_pass_add.py SIDS_FILE PART NPARTS [OUT_DIR (default state/knots)]
"""

import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_add import A2_DIR, ROOT, header_dict  # noqa: E402

V93T10_DIR = A2_DIR / "out" / "replays" / "V93T10"


def knots_sha(hex_list):
    return hashlib.sha256(json.dumps(hex_list, separators=(",", ":")).encode()).hexdigest()


def load_call(sid, RP, manifests):
    """(rec, out name, capture entry): as Part A's replay_08.py loads a sid."""
    if sid.startswith("a2:"):
        record = json.loads((V93T10_DIR / f"{sid[3:]}.json").read_text())
        cap = record["header"]["capture"]
        name = RP.fname(sid)
    elif sid.startswith("cap:"):
        mp, k = sid[4:].rsplit("#", 1)
        if mp not in manifests:
            manifests[mp] = json.loads(Path(mp).read_text())["captures"]
        cap = manifests[mp][int(k)]
        name = f"cap_{cap['unit']}_g{cap['index']}"
    else:
        raise SystemExit(f"{sid}: unknown kind")
    return RP.load_capture(cap), name, cap


def main():
    sids_p, part, nparts = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    sids = [s for j, s in enumerate(x for x in sids_p.read_text().split() if x) if j % nparts == part]
    import a2_loader_08 as A2L
    import knots_add as KA

    RP, R4 = A2L.load("replay_07d", "leafref_v4")
    out_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT / "state" / "knots"
    out_dir.mkdir(parents=True, exist_ok=True)
    hdr = header_dict(__file__, inputs=[Path(RP.__file__), Path(R4.__file__), Path(KA.__file__), sids_p])
    manifests = {}
    n_diff = 0
    for sid in sids:
        t0 = time.perf_counter()
        rec, name, cap = load_call(sid, RP, manifests)
        out_p = out_dir / f"{name}.json"
        if out_p.exists():
            raise SystemExit(f"{out_p} exists")
        lo, hi = min(rec["x_span"]), max(rec["x_span"])
        e_old, nt_old, note_old = R4.call_knots(rec, lo, hi)
        e_new, nt_new, note_new, comps = KA.call_knots_add(rec, lo, hi)
        old = None if e_old is None else [e for e in e_old if lo < e < hi]
        new = None if e_new is None else [e for e in e_new if lo < e < hi]
        oh = None if old is None else [float(x).hex() for x in old]
        nh = None if new is None else [float(x).hex() for x in new]
        eq = None if old is None else (nh == oh)
        n_diff += eq is False
        label = rec.get("notify_label") or ""
        doc = {"header": hdr, "sid": sid, "name": name, "notify_label": label,
               "kind": "g" if "group" in label else "a", "x_span": [float(lo).hex(), float(hi).hex()],
               "old_read": old is not None, "old_n": None if old is None else len(old), "old_n_tables": nt_old,
               "old_note": note_old, "old_knots_sha256": None if oh is None else knots_sha(oh),
               "new_read": new is not None, "new_n": None if new is None else len(new), "new_n_tables": nt_new,
               "new_note": note_new, "knots": nh, "knots_sha256": None if nh is None else knots_sha(nh),
               "components": None if comps is None else [
                   {**c, "knots": None if c["knots"] is None else [float(x).hex() for x in c["knots"]
                                                                   if lo < x < hi]} for c in comps],
               "equal_where_old_read": eq, "wall_s": time.perf_counter() - t0}
        out_p.write_text(json.dumps(doc))
        print(f"{sid}: old {doc['old_n']} new {doc['new_n']} {'EQUAL' if eq else ('DIFFERS' if eq is False else 'new only')}",
              flush=True)
    print(f"{len(sids)} calls; {n_diff} differ where the old reader read")
    if n_diff:
        sys.exit(3)


if __name__ == "__main__":
    main()
