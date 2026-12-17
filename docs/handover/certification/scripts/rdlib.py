"""handover prompt 24 Part B: a small loader for the canonical readings written by `tools.store_value_diff --read` (format version 1).
Reads only the reading files. Used by q3_analysis.py and q4_pieces.py. A record's key leaves are digests of references; redshift and wavenumber are
replicated and identical across the trees, so their digests resolve to the same floats on both sides."""
import gzip, hashlib, json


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
    def __init__(self, path):
        self.path = path
        self.sha256 = hashlib.sha256(open(path, "rb").read()).hexdigest()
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
                elif t == "row":
                    self.row.setdefault(o["c"], {})[o["d"]] = o["v"]
                elif t == "val":
                    self.val.setdefault((o["c"], o["vt"]), []).append(o)

    def leaves(self, c, d):
        return {k: v for k, v in self.rec[c][d]["k"]}

    def z(self, d):
        return float.fromhex(self.leaves("redshift", d)["z"])

    def kinv(self, d):  # a wavenumber_exit_time digest
        kd = self.leaves("wavenumber_exit_time", d)["k"]
        return float.fromhex(self.leaves("wavenumber", kd)["k_inv_Mpc"])

    def kinv_w(self, d):  # a wavenumber digest
        return float.fromhex(self.leaves("wavenumber", d)["k_inv_Mpc"])

    def table(self, c, vt):
        """list of (parent digest, ordinal tuple, {column: decoded}) for a value table of class c"""
        cols = self.cls[c]["values"][vt]["columns"]
        out = []
        for o in self.val.get((c, vt), []):
            ordn = tuple(
                (x[0], self.z(x[2]) if x[1] == "redshift" else x[2]) for x in o["n"]
            ) + tuple((x[0], x[1]) for x in o.get("o", []))
            out.append((o["p"], ordn, dict(zip(cols, [dec(x) for x in o["v"]]))))
        return out

    def rows(self, c):
        cols = self.cls[c]["columns"]
        return {d: dict(zip(cols, [dec(x) for x in v])) for d, v in self.row.get(c, {}).items()}
