"""handover prompt 26: a loader of prompt 24's readings (tools.store_value_diff format), a successor of the review's
qsi_flips.py / qsi_groupnorm.py load(). Per QuadSourceIntegral row: its key (k, q, r, z_response) as doubles, every
stored column, the parsed metadata, the row's atol and rtol (from its tolerance parents), and its digest. Cached as a
pickle under var/handover-26/state/cache/ keyed by the reading's SHA-256, so a second read costs nothing."""

import gzip
import hashlib
import json
import math
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # var/handover-26
MAIN = ROOT.parent.parent
READINGS = MAIN / "var" / "handover-24" / "readings"
CACHE = ROOT / "state" / "cache"

D_Z = 8.64e11
K_Z = 1.19e10


def fx(x):
    return float.fromhex(x) if isinstance(x, str) else x


def s(x):
    return x[1] if isinstance(x, list) and len(x) == 2 and x[0] == "s" else x


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _load_raw(p):
    cls, rec, row, tolrow = {}, {}, {}, {}
    with gzip.open(p, "rt") as f:
        for line in f:
            o = json.loads(line)
            t = o["t"]
            if t == "class" and o["c"] == "QuadSourceIntegral":
                cls[o["c"]] = o
            elif t == "rec" and o["c"] in ("QuadSourceIntegral", "redshift", "wavenumber", "wavenumber_exit_time", "tolerance"):
                rec.setdefault(o["c"], {})[o["d"]] = dict(o["k"])
            elif t == "row" and o["c"] == "QuadSourceIntegral":
                row[o["d"]] = o["v"]
    cols = cls["QuadSourceIntegral"]["columns"]
    z = lambda d: fx(rec["redshift"][d]["z"])
    ke = lambda d: fx(rec["wavenumber"][rec["wavenumber_exit_time"][d]["k"]]["k_inv_Mpc"])
    tol = lambda d: 10.0 ** fx(rec["tolerance"][d]["log10_tol"])
    out = {}
    for d, v in row.items():
        r = rec["QuadSourceIntegral"][d]
        key = (ke(r["k"]), ke(r["q"]), ke(r["r"]), z(r["z_response"]))
        vals = {c: (fx(x) if c != "metadata" else x) for c, x in zip(cols, v)}
        meta = json.loads(s(vals.pop("metadata")))
        out[key] = dict(digest=d, cols=vals, meta=meta, atol=tol(r["atol"]), rtol=tol(r["rtol"]),
                        rec_keys=sorted(r.keys()))
    return out


def load(name):
    p = READINGS / f"{name}.jsonl.gz"
    h = sha256(p)
    CACHE.mkdir(parents=True, exist_ok=True)
    c = CACHE / f"{name}-{h[:16]}.pkl"
    if c.exists():
        with open(c, "rb") as f:
            return pickle.load(f), h
    rows = _load_raw(p)
    with open(c, "wb") as f:
        pickle.dump(rows, f, protocol=5)
    return rows, h


def hexkey(key):
    return tuple(float(x).hex() for x in key)


def point_name(z):
    if abs(math.log(z / D_Z)) < 0.01:
        return "D"
    if abs(math.log(z / K_Z)) < 0.01:
        return "K"
    return f"P{z:.4g}"


def points_of(meta):
    """{z: factor string} from partition.declared_points (rules.md section 2)."""
    pts = {}
    for p in meta.get("partition", {}).get("declared_points", []):
        pts.setdefault(p["z"], set()).add(p["factor"])
    order = {"G": 0, "Tq": 1, "Tr": 2}
    return {z: "+".join(sorted(f, key=order.get)) for z, f in pts.items()}


def width(zmax, zmin):
    return math.log1p(zmax) - math.log1p(zmin)


def places(sub, pts):
    """The sub-interval's places against declared points: list of (point z, side). rules.md section 2."""
    out = []
    for z in pts:
        if sub["z_min"] == z:
            out.append((z, "above"))
        if sub["z_max"] == z:
            out.append((z, "below"))
    return out


def nearest(sub, pts):
    best = None
    for z in pts:
        for edge, side in ((sub["z_min"], "above"), (sub["z_max"], "below")):
            d = abs(math.log((1.0 + edge) / (1.0 + z)))
            if best is None or d < best[0]:
                best = (d, z, side)
    return best


def levin_subs(meta):
    return meta.get("WKB_Levin", {}).get("subintervals", [])


def partition_subs(meta):
    return meta.get("partition", {}).get("subintervals", [])


def shares(row):
    """atol share of each Levin group call, recomputed from the stored partition as evaluate_QuadSource_integral
    forms it: atol_sub = atol * log_width / total_log_width, group share atol_sub / n_groups. The widths are from
    the stored z by log1p (not the partition's own u), so a share is correct to a few ulps, not bit for bit.
    Returns {levin sub index: share per group}, and the recomputed A_row for comparison with the stored one."""
    parts = partition_subs(row["meta"])
    total = sum(width(p["z_max"], p["z_min"]) for p in parts)
    out = {}
    acc = []
    li = 0
    lsubs = levin_subs(row["meta"])
    for p in parts:
        a_sub = row["atol"] * width(p["z_max"], p["z_min"]) / total
        if p["method"] == "Levin":
            n = len(lsubs[li]["groups"])
            out[li] = a_sub / n
            acc.extend([a_sub / n] * n)
            li += 1
        else:
            acc.append(a_sub)
    A_row = (1.0 + row["meta"]["partition"]["z_response"]) * math.fsum(acc)
    return out, A_row
