"""
handover prompt 29a: copies the run metadata, the state, the gate, the notes and the sample's lists into out/, and hashes what stays here.

    python -B d29a_gather.py
"""

import gzip
import hashlib
import json
import shutil
from pathlib import Path

V = Path(__file__).resolve().parent.parent
RUNS = sorted((V.parent / "runs").glob("handover-29a-*"))
BIG = 1_000_000


def put(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.stat().st_size > BIG and src.suffix != ".gz":
        with open(src, "rb") as f, gzip.GzipFile(str(dst) + ".gz", "wb", mtime=0) as g:
            shutil.copyfileobj(f, g)
    else:
        shutil.copy2(src, dst)


for r in RUNS:
    for f in sorted(r.rglob("*")):
        if f.is_file() and f.relative_to(r).parts[0] != "cells":
            put(f, V / "out/runs" / r.name / f.relative_to(r))
for d in ("state", "gate", "log", "sample", "sample-lcdm-2", "sample-more"):
    for f in sorted((V / d).rglob("*")):
        if f.is_file():
            put(f, V / "out" / d / f.relative_to(V / d))

kept = [V / "offlist", V / "scratch", *(r / "cells" for r in RUNS)]
lines = []
for d in kept:
    fs = [f for f in sorted(d.rglob("*")) if f.is_file() and not f.is_symlink()]
    for f in fs:
        lines.append(
            f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(V.parent.parent)}"
        )
    print(
        len(fs),
        "files",
        sum(f.stat().st_size for f in fs),
        "bytes",
        d.relative_to(V.parent.parent),
        sum(f.is_symlink() for f in d.rglob("*")),
        "links",
    )
with gzip.GzipFile(str(V / "out/kept_sha256.txt.gz"), "wb", mtime=0) as g:
    g.write(("\n".join(lines) + "\n").encode())
for r in RUNS:
    s, m = json.loads((r / "status.json").read_text()), json.loads(
        (r / "manifest.json").read_text()
    )
    print(
        r.name,
        s,
        {
            k: m.get(k)
            for k in ("started", "started_at", "created", "git_sha", "script_sha256")
        },
    )
