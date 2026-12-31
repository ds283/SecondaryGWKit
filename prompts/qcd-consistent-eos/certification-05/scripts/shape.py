"""qcd-consistent-eos prompt 05 §2 (P1, Q4): the shape of each new store and its row flags, read from its
reading. From prompt 04's p2_check.py and the flags part of its q34_report.py; the counts by class are what
04 kept in p2_counts.txt. Run from the tree's root.

Usage: shape.py NAME=READING ..."""

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "prompts/perturbation-sound-speed/certification/scripts"))  # fmt: skip
from rdlib import Reading

W = ("TkWKBIntegration", "GkWKBIntegration")
for spec in sys.argv[1:]:
    name, path = spec.split("=", 1)
    R = Reading(path, {"BackgroundModel", "QuadSourceIntegral", "GkSource", *W})
    print(f"# {name}: {path}\n#   sha256 {R.sha256}")
    print(f"redshift rows {len(R.rec['redshift'])}")
    values = collections.Counter(p for p, *_ in R.table("BackgroundModel", "BackgroundModelValue"))  # fmt: skip
    print(f"BackgroundModelValue rows (source redshifts) {sum(values.values())}")
    for c in ("GkSource", "QuadSourceIntegral"):
        z = {R.leaves(c, d)["z_response"] for d in R.rec[c]}
        print(f"distinct response redshifts in {c} {len(z)}; {c} rows {len(R.rec[c])}")
    for c in W:
        rows = R.rows(c)
        seen = collections.Counter(v["ep_junction_efolds"] for v in rows.values())
        pieces = sum(1 for _ in R.table(c, c.replace("Integration", "Piece")))
        print(
            f"{c}: {len(rows)} rows, ep_junction_efolds {dict(seen)}, pieces {pieces}"
        )
    v = R.rows("QuadSourceIntegral").values()
    print(f"QuadSourceIntegral rows {len(v)}: not total_converged {sum(not r['total_converged'] for r in v)}, not total_within_request {sum(not r['total_within_request'] for r in v)}, total_phase_limited {sum(bool(r['total_phase_limited']) for r in v)}")  # fmt: skip
