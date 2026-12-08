"""levin-phase-floor prompt 08, refs8 (new in refs8): the 55 calls grouped by integrand, and the readings' selection.

Reads out/capture_check_refs8.json (every capture checked; ``integrand_sha256``, the SHA-256 of the worker's pickle of
{f, theta, x_span}, what the reference tool reads) and state/selection_refs8.json. Calls whose digests are equal read one
integrand (the brief's rule: identity shown by SHA-256); the first in the selection's order is read, and each other
call of its group is scored on that reading. Every other call is read on its own: equal values at the two codes, or a
twin at the other rtol, or a twin group in the same unit, do not show identity.

Writes (refusing to overwrite) state/grouping_refs8.json ({integrand_sha256: [sid, ...]}, each call's reading sid) and
state/selection_readings_refs8.json (the selection's entries of the calls read, one per integrand).
Usage: python -B group_refs8.py
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from prov import header, sha256  # noqa: E402


def main():
    g_p, s_p = ROOT / "state" / "grouping_refs8.json", ROOT / "state" / "selection_readings_refs8.json"
    for p in (g_p, s_p):
        if p.exists():
            raise SystemExit(f"{p} exists")
    chk_p, sel_p = ROOT / "out" / "capture_check_refs8.json", ROOT / "state" / "selection_refs8.json"
    chk = json.loads(chk_p.read_text())
    if not chk["all_check"] or chk["ray_initialized"]:
        raise SystemExit("the captures do not all check")
    sel = json.loads(sel_p.read_text())
    dig = {r["sid"]: r["integrand_sha256"] for r in chk["rows"]}
    if sorted(dig) != sorted(e["sid"] for e in sel):
        raise SystemExit("the check's calls are not the selection's")
    groups, reading_of, keep = {}, {}, []
    for e in sel:
        d = dig[e["sid"]]
        if d not in groups:
            groups[d] = []
            keep.append(e)
        groups[d].append(e["sid"])
        reading_of[e["sid"]] = groups[d][0]
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 08 refs8: the calls grouped by integrand", [chk_p, sel_p])
    g_p.write_text(json.dumps({"header": hdr, "groups": groups, "reading_of": reading_of,
                               "n_calls": len(sel), "n_integrands": len(groups)}, indent=1))
    s_p.write_text(json.dumps(keep, indent=1))
    for l in hdr:
        print(l)
    print(f"{len(sel)} calls, {len(groups)} integrands read")
    for d, sids in groups.items():
        if len(sids) > 1:
            print(f"  one integrand ({d[:16]}): {sids}; read as {sids[0]}")
    print(f"wrote {g_p} {sha256(g_p)}")
    print(f"wrote {s_p} {sha256(s_p)}")


if __name__ == "__main__":
    main()
