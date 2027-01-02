"""Prompt 29a section 1.2: a LambdaCDM cell of Part A against prompt 28a's, by t_cell.py's own `same`, without the two keys a29a_cell.py
adds (`added_29a`, `offlist`).   python -B a29a_same.py MINE.json THEIRS.json"""
import json
import sys
import tempfile
from pathlib import Path

import h29a_common as H

sys.path.insert(0, str(H.REPO / "docs/handover/plan-checks-2027-01-01"))
import t_cell

files = []
for p in sys.argv[1:3]:
    d = json.loads(Path(p).read_text())
    d.pop("added_29a", None)
    d.pop("offlist", None)
    f = tempfile.NamedTemporaryFile("w", suffix=".json", dir=H.WORK / "scratch", delete=False)
    json.dump(d, f)
    f.close()
    files.append(f.name)
t_cell.same(*files)
for f in files:
    Path(f).unlink()
