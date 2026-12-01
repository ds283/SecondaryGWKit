"""levin-phase-floor prompt 08, Part A'' (section 9.2.4 item 2): the hybrids VKDH5, VKDH20 and VKDH60, each Part A's
VKDV module (scripts/variants_08/levin_quadrature_VKDV.py of Part A's records, SHA-256 3c4bd526..., read only) changed
only in lines marked "prompt 08 addendum". New in the addendum, after Part A's make_variants_08.py (its form: textual
patches, each anchor found exactly once).

What VKDV does (Part A): on a trusted Levin leaf spanning at least one of the caller's knots, K (the leaf re-solved on
its knot intervals, math.fsum of the pieces) is formed, the declaration is D + |K - Q|, and K is returned.
What a hybrid VKDH<T> changes: the same K and the same declaration; the leaf **returns K if it spans at least T knots,
else Q** (07d's value). ``num_08_value_changed`` then counts the leaves returning K. Two lines change:
- the value's condition: ``... and _V08_ACTION == "DV"`` gains ``and len(ks_08) >= _V08_VALUE_MIN_KNOTS`` (``ks_08`` is
  the leaf's interior knots, bound wherever K was formed, since ``dS_08`` is not None only there);
- the constants: ``_VARIANT_08`` is the hybrid's name, and ``_V08_VALUE_MIN_KNOTS = T`` is added.
At T = 1 a hybrid is VKDV; at T beyond any leaf's knot count it is VKD.

Writes scripts/variants_add/levin_quadrature_<name>.py, out/variants/<name>.diff (against VKDV) and
state/variants_add.json (the hybrids, and Part A's VKD and VKDV by their paths and SHA-256, read only); refuses to
overwrite.
Usage: python -B make_variants_add.py
"""

import difflib
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov_add import PARTA, ROOT, header_dict, sha256  # noqa: E402

HYBRIDS = {"VKDH5": 5, "VKDH20": 20, "VKDH60": 60}
VKDV_SHA = "3c4bd526b85dfc0ca2354dd23f6aa07afb8822898ceb237348257818be379cad"
VKD_SHA = "024654ec9fb9fe1dd7e479f15c1417468f85ec53cc88d6e3e70dba1c66677fc9"


def main():
    out_dir = ROOT / "scripts" / "variants_add"
    reg_p = ROOT / "state" / "variants_add.json"
    if reg_p.exists():
        raise SystemExit(f"{reg_p} exists")
    partA = json.loads((PARTA / "state" / "variants_08.json").read_text())["variants"]
    if partA["VKDV"]["sha256"] != VKDV_SHA or partA["VKD"]["sha256"] != VKD_SHA:
        raise SystemExit("Part A's registry does not name the VKD and VKDV replayed")
    vkdv_p = Path(partA["VKDV"]["path"])
    if sha256(vkdv_p) != VKDV_SHA or sha256(Path(partA["VKD"]["path"])) != VKD_SHA:
        raise SystemExit("Part A's VKD or VKDV file has another SHA-256")
    base = vkdv_p.read_text()
    out_dir.mkdir(parents=True, exist_ok=False)
    (ROOT / "out" / "variants").mkdir(parents=True, exist_ok=True)
    reg = {"header": header_dict(__file__, inputs=[vkdv_p, Path(partA["VKD"]["path"]), PARTA / "state" / "variants_08.json"]),
           "base": str(vkdv_p), "base_sha256": VKDV_SHA, "variants": {}}
    for name in ("VKD", "VKDV"):
        reg["variants"][name] = {**partA[name], "value_min_knots": None if name == "VKD" else 1, "from": "Part A"}
    for name, T in HYBRIDS.items():
        patches = [
            ('            if dS_08 is not None and _V08_ACTION == "DV":  # variant 08\n',
             '            if dS_08 is not None and _V08_ACTION == "DV" and len(ks_08) >= _V08_VALUE_MIN_KNOTS:  # variant 08; '
             'prompt 08 addendum: K returned at T knots or more\n'),
            ("_VARIANT_08 = 'VKDV'\n", f"_VARIANT_08 = {name!r}  # prompt 08 addendum\n"),
            ("_V08_TAKES_KNOTS = True\n", "_V08_TAKES_KNOTS = True\n"
             f"_V08_VALUE_MIN_KNOTS = {T}  # prompt 08 addendum: T, the value's knot threshold (K at T knots or more, else Q)\n"),
        ]
        src = base
        for a, b in patches:
            if src.count(a) != 1:
                raise SystemExit(f"anchor found {src.count(a)} times: {a[:80]!r}")
            src = src.replace(a, b)
        p = out_dir / f"levin_quadrature_{name}.py"
        p.write_text(src)
        diff = "".join(difflib.unified_diff(base.splitlines(True), src.splitlines(True), "VKDV", name))
        (ROOT / "out" / "variants" / f"{name}.diff").write_text(diff)
        reg["variants"][name] = {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "signal": "K",
                                 "action": "DV", "min_knots": 1, "value_min_knots": T, "from": "addendum"}
        print(name, T, reg["variants"][name]["sha256"][:12])
    reg_p.write_text(json.dumps(reg, indent=1))


if __name__ == "__main__":
    main()
