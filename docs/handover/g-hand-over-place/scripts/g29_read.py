"""
handover prompt 29: read one cell of g29_prod.py and form terms.md's errors from the saved values alone. Imports
nothing of the harness. `load(path)` gives the cell; `errors(cell)` gives one record per (row, arrangement)
with arrays over the scored midpoints; `side(...)` reductions are in g29_tables.py.
"""

import gzip
import json
from pathlib import Path

import numpy as np

TWO_PI = 2 * np.pi


def arr(v):
    return np.array([np.nan if x is None else x for x in v], dtype=float)


def load(path):
    path = Path(path)
    head = json.loads(path.read_text())
    with gzip.open(path.with_name(head["data"]), "rt") as fh:
        d = json.load(fh)
    A = [arr(a) for a in d.pop("arrays")]

    def walk(o):
        if isinstance(o, str) and o.startswith("@"):
            return A[int(o[1:])]
        if isinstance(o, dict):
            return {k: walk(v) for k, v in o.items()}
        if isinstance(o, list):
            return [walk(v) for v in o]
        return o

    d = walk(d)
    d["head"] = head
    return d


def wrap(x):
    return (x + np.pi) % TWO_PI - np.pi


def theta_ref(d, r, which=""):
    """The reference's phase mod 2 pi at row r: atan2(G, (G' - G dlnM/dz)/omega)."""
    row, R = d["rows"][r], d["ref"][str(r)]
    G, Gp = R["G" + which], R["Gp" + which]
    return np.arctan2(G, (Gp - row["dlnM"] * G) / row["omega"])


def errors(d):
    """Per build: errors at `mid`, per the envelope A and the reference's rate (signed where noted)."""
    out = []
    zm = np.array(d["mid"]["z"])
    for b in d["builds"]:
        r = b["row"]
        R = d["ref"][str(r)]
        A = R["A"]
        e = dict(row=r, N_r=d["rows"][r]["N"], kind=d["rows"][r]["kind"], arrangements=b["arrangements"],
                 type=b["type"], quality=b["quality"], cross=b["cross"], z=zm)
        e["ref_own"] = np.abs(R["G2"] - R["G"]) / A
        p = d["prod"].get(str(r))
        e["solver"] = np.abs(p - R["G"]) / A if p is not None else np.full(len(zm), np.nan)
        e["num"] = np.abs(b["num"] - R["G"]) / A if b.get("num") is not None else None
        if e["num"] is not None and p is not None:
            e["num_spline"] = np.abs(b["num"] - p) / A
        if b.get("G") is not None:
            e["rep"] = np.abs(b["G"] - R["G"]) / A
            e["rate"] = np.abs(np.abs(b["rate"]) / R["rate"] - 1)
            e["lnA"] = np.abs(b["lnA"] - np.log(A))
            e["phase"] = np.abs(wrap(b["th"] - theta_ref(d, r)))
            name = b["arrangements"][0].split("/")[0]
            sd, st = d["direct"][name].get(str(r)), d["direct"]["start"].get(str(r))
            sw = d["head"]["settings"][name]["switch"]
            pick = lambda c: np.where(zm >= sw, sd[c] if sd else np.nan, st[c] if st else np.nan)
            e["seeded"] = zm >= sw
            e["stored"] = np.abs(pick("G") - R["G"]) / A  # a stored row's own error
            e["split_lnA"] = np.abs(b["lnA"] - pick("lnA"))  # the two splines' errors
            e["split_phi"] = np.abs(wrap(b["th"] - pick("th")))
        e["radians"] = None
        out.append(e)
    return out


def consumed(e):
    """What the consumer hands on: the numeric spline above the crossover, the phase below it."""
    if e["type"] == "numeric":
        return e["num"]
    if e["type"] == "WKB":
        return e["rep"]
    return np.where(e["z"] >= e["cross"], e["num"], e["rep"])
