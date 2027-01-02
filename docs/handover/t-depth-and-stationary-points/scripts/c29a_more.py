"""handover prompt 29a: the repeats scored by c29a_score.py's rule, and the diagnoses gathered.   c29a_more.py REPEATS.json WHERE.json CELLS_DIR [CELLS_DIR ...]"""

import json
import sys
from pathlib import Path

import c29a_score as S
import h29a_common as H

rep, where = [], {}
for d in map(Path, sys.argv[3:]):
    for f in sorted(d.glob("repeat__*.json")):
        c = json.loads(f.read_text())
        rep.append(dict(S.score(c), file=f.name, depth=f.stem.rsplit("__T", 1)[1], G=c["row"].get("G_type"), readings={k: float(v["value_30"]) for k, v in c["readings"].items()}))
    for f in sorted(d.glob("where__*.json")):
        x = json.loads(f.read_text())
        x.pop("provenance")
        where[f.stem[7:]] = x
H.write_json(sys.argv[1], dict(rows=rep, provenance=H.provenance(__file__)))
H.write_json(sys.argv[2], dict(where, provenance=H.provenance(__file__)))
