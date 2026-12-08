"""levin-phase-floor prompt 08 section 6: an index of 07d's census checkpoint (08's "before"), read only. Copied from
07d's census scripts/index_07c_07d.py (a record, not edited), changed only where marked "prompt 08": the run is 07d's
census (prov.RUN07D), its checkpoint SHA-256 529ed915... (prov.CHECKPOINT07D_SHA256), and the title. 07d's text follows.

levin-phase-floor prompt 07d section 6: an index of 07c's census checkpoint (07d's "before"), read only. Copied from
07c's census scripts/index_07b_07c.py (a record, not edited), changed only where marked "prompt 07d": the run is 07c's
census (prov.RUN07C), its checkpoint SHA-256 33d94ce2... (prov.CHECKPOINT07C_SHA256), and the title. 07c's text follows.

levin-phase-floor prompt 07c section 6: an index of 07b's census checkpoint (07c's "before"), read only. Copied from
07b's census scripts/index_07a_07b.py (a record, not edited), changed only where marked "prompt 07c": the run is 07b's
census (prov.RUN07B), its checkpoint SHA-256 396784bc... (prov.CHECKPOINT07B_SHA256), and the title. 07b's text follows.

levin-phase-floor prompt 07b section 6: an index of 07a's census checkpoint (07b's "before"), read only. Copied from
07a's census scripts/index_07_07a.py (a record, not edited), changed only where marked "prompt 07b": the run is 07a's
census (prov.RUN07A), its checkpoint SHA-256 461df2ec... (prov.CHECKPOINT07A_SHA256), and the title. 07a's text follows.

levin-phase-floor prompt 07a section 6: an index of 07's census checkpoint (07a's "before"), read only. Copied from
07's census scripts/index_06m_07.py (a record, not edited), changed only where marked "prompt 07a": the run is 07's census
(prov.RUN07), its checkpoint SHA-256 03dfe786... (prov.CHECKPOINT07_SHA256), and the title; each unit also records,
per call, its guard_07 window and location counts, for the classing (n_windows, n_points, num_guarded_regions,
location_skipped_phases). 07's text follows.

levin-phase-floor prompt 07 section 6: an index of 06m's census checkpoint (07's "before"), read only. Copied from
06m's census scripts/index_routeB_06m.py (a record, not edited), changed only where marked "prompt 07": the run is
06m's census (prov.RUN06M), its checkpoint SHA-256 ea5bc3ab... (prov.CHECKPOINT06M_SHA256), and the title. 06m's text
follows.

levin-phase-floor prompt 06m section 5: an index of route B's census checkpoint (06l's, the "before"), read only.
Copied from 06l's scripts/index_06g.py (a record, not edited), changed only where marked "prompt 06m": the run is
route B's census (prov.RUN06L_B), its checkpoint SHA-256 5cb3d3c0... (prov.CHECKPOINT06L_B_SHA256), and the title.
06l's state/index_06g.json was deleted on 2026-11-05 (06l's KEPT_ON_MAC_STUDIO.md), and no index of route B's checkpoint
is kept; this one is built from the kept checkpoint. 06l's text follows.

levin-phase-floor prompt 06k: an index of 06g's census checkpoint, read only. New in 06k.

One pass over var/runs/levin-phase-floor-06g-census-20261101T114315/checkpoint.jsonl (its SHA-256
checked against 03adcbba... first). Per unit: its byte offset and length in the file, the line's
SHA-256, the record's status, worker, wall_s, rebuild_s, recorded time, the number of group and
other calls, the number of unconverged group calls, and the region-pickle pointer. Writes OUT_JSON.
Usage: python -B index_06g.py OUT_JSON
"""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import refs_common as RC  # noqa: E402
from prov import CHECKPOINT06L_B_SHA256, RUN06L_B, header  # noqa: E402  prompt 06m
from prov import CHECKPOINT06M_SHA256, RUN06M  # noqa: E402  prompt 07
from prov import CHECKPOINT07_SHA256, RUN07  # noqa: E402  prompt 07a
from prov import CHECKPOINT07A_SHA256, RUN07A  # noqa: E402  prompt 07b
from prov import CHECKPOINT07B_SHA256, RUN07B  # noqa: E402  prompt 07c
from prov import CHECKPOINT07C_SHA256, RUN07C  # noqa: E402  prompt 07d
from prov import CHECKPOINT07D_SHA256, RUN07D  # noqa: E402  prompt 08

CHECKPOINT06G_SHA256 = "03adcbba8a78d82d9d6b899b8eee8b9ae1659763f52deb066d2840af3d82c0fa"


def main():
    out_p = Path(sys.argv[1])
    run = RUN07D  # prompt 08 (07d: RUN07C); prompt 07d (07c: RUN07B); prompt 07c (07b: RUN07A; 07a: RUN07; 07: RUN06M; 06m: RUN06L_B; 06l: RC.census_run_06g())
    ck = run / "checkpoint.jsonl"
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 08: an index of 07d's census checkpoint", [ck])  # prompt 08  # prompt 07d  # prompt 07c  # prompt 07b  # prompt 07a  # prompt 06l: the title (06k: 06k); prompt 06m: the title
    for l in hdr:
        print(l)
    if RC.sha256(ck) != CHECKPOINT07D_SHA256:  # prompt 08 (07d: CHECKPOINT07C_SHA256); prompt 07d (07c: CHECKPOINT07B_SHA256); prompt 07c (07b: CHECKPOINT07A_SHA256; 07a: CHECKPOINT07_SHA256; 07: CHECKPOINT06M_SHA256; 06m: CHECKPOINT06L_B_SHA256)
        raise SystemExit("07d's checkpoint sha256 differs")  # prompt 08
    units = {}
    off = 0
    with open(ck, "rb") as f:
        for line in f:
            r = json.loads(line)
            d = r["data"]
            uid = r["unit"]
            if uid in units:
                raise SystemExit(f"{uid} recorded twice")
            units[uid] = {
                "offset": off,
                "length": len(line),
                "line_sha256": hashlib.sha256(line).hexdigest(),
                "recorded": r.get("recorded"),
                "status": d.get("status"),
                "worker": d.get("worker"),
                "rtol": d.get("rtol"),
                "row": d.get("row"),
                "k_key": d.get("k_key"),
                "wall_s": d.get("wall_s"),
                "rebuild_s": d.get("rebuild_s"),
                "n_group_calls": len(d.get("calls") or []),
                "n_other_calls": len(d.get("other_calls") or []),
                "n_group_unconverged": sum(1 for c in (d.get("calls") or []) if not c.get("converged")),
                "n_cache_built": len(d.get("cache_built") or []),
                "pickle": [d.get("pickle"), d.get("pickle_offset"), d.get("pickle_length"), d.get("pickle_record_sha256")],
                # prompt 07a: per call, 07's guard_07 counts: [kind, index, n_windows, n_points, num_guarded_regions,
                # num_guard_at_depth_max, location_skipped_phases]
                "guard_07": [[kind, c.get("index"), (c.get("guard_07") or {}).get("n_windows"),
                              (c.get("guard_07") or {}).get("n_points"), (c.get("guard_07") or {}).get("num_guarded_regions"),
                              (c.get("guard_07") or {}).get("num_guard_at_depth_max"),
                              (c.get("guard_07") or {}).get("location_skipped_phases")]
                             for kind, key in (("group", "calls"), ("analytic", "other_calls")) for c in d.get(key) or []],
            }
            off += len(line)
    doc = {"header": hdr, "checkpoint": str(ck), "checkpoint_sha256": CHECKPOINT07D_SHA256,  # prompt 08
           "n_units": len(units), "units": units}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc))
    walls = sorted(u["wall_s"] for u in units.values() if u["wall_s"] is not None)
    st = {}
    for u in units.values():
        st[u["status"]] = st.get(u["status"], 0) + 1
    print(f"units {len(units)}; statuses {st}; wall_s max {walls[-1]:.1f} p99 {walls[int(0.99 * len(walls))]:.1f} "
          f"median {walls[len(walls) // 2]:.2f} sum {sum(walls):.0f}")
    rb = sorted((u["rebuild_s"] or 0.0) for u in units.values())
    print(f"rebuild_s max {rb[-1]:.1f} p99 {rb[int(0.99 * len(rb))]:.2f} median {rb[len(rb) // 2]:.3f} sum {sum(rb):.0f}")
    print(f"wrote {out_p} sha256 {RC.sha256(out_p)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
