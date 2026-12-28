"""perturbation-sound-speed prompt 02: a loader for the canonical readings written by
`tools.store_value_diff --read` (format version 1). Adapted from
docs/handover/certification/scripts/rdlib.py (handover 24): it keeps the row and value lines only of
the classes asked for, and resolves a wavenumber or redshift reference through the class's own
declared parents. Reads only the reading files."""

import gzip
import hashlib
import json


def dec(x):
    if isinstance(x, str):
        try:
            return float.fromhex(x)
        except ValueError:
            return x
    if isinstance(x, list) and len(x) == 2 and x[0] == "s":
        return x[1]
    if isinstance(x, list) and len(x) == 3 and x[0] == "r":
        return ("ref", x[1], x[2])
    return x


class Reading:
    def __init__(self, path, keep):
        self.path = path
        with open(path, "rb") as f:
            self.sha256 = hashlib.sha256(f.read()).hexdigest()
        self.cls, self.rec, self.row, self.val = {}, {}, {}, {}
        with gzip.open(path, "rt") as f:
            for line in f:
                o = json.loads(line)
                t = o["t"]
                if t == "reading":
                    self.header = o
                elif t == "class":
                    self.cls[o["c"]] = o
                elif t == "rec":
                    self.rec.setdefault(o["c"], {})[o["d"]] = o
                elif t == "row" and o["c"] in keep:
                    self.row.setdefault(o["c"], {})[o["d"]] = o["v"]
                elif t == "val" and o["c"] in keep:
                    self.val.setdefault((o["c"], o["vt"]), []).append(o)

    def leaves(self, c, d):
        return {k: v for k, v in self.rec[c][d]["k"]}

    def z(self, d):
        return float.fromhex(self.leaves("redshift", d)["z"])

    def _kinv_of(self, of, d):
        if of == "wavenumber_exit_time":
            of, d = "wavenumber", self.leaves("wavenumber_exit_time", d)["k"]
        if of != "wavenumber":
            raise ValueError(f"not a wavenumber reference: {of}")
        return float.fromhex(self.leaves("wavenumber", d)["k_inv_Mpc"])

    def kinv(self, c, d, field="k"):
        """k in 1/Mpc of the wavenumber that field of record d of class c names"""
        of = self.cls[c]["parents"][field][0]
        return self._kinv_of(of, self.leaves(c, d)[field])

    def table(self, c, vt):
        """(parent digest, z or None, ordinals dict, {column: value}) for each value row"""
        cols = self.cls[c]["values"][vt]["columns"]
        for o in self.val.get((c, vt), []):
            zs = [self.z(x[2]) for x in o["n"] if x[1] == "redshift"]
            ordn = {x[0]: dec(x[1]) for x in o.get("o", [])}
            yield (
                o["p"],
                zs[0] if zs else None,
                ordn,
                dict(zip(cols, [dec(x) for x in o["v"]])),
            )

    def rows(self, c):
        cols = self.cls[c]["columns"]
        return {
            d: dict(zip(cols, [dec(x) for x in v]))
            for d, v in self.row.get(c, {}).items()
        }


def kl(k):
    """the dumps' own spelling of a wavenumber"""
    return f"{k:.4g}"
