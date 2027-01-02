"""
handover prompt 29a, Part C: the sample, drawn from Part B's list by the rule of state/terms.md section D, and the run's list of units.

    python -B c29a_list.py --counts DIR --tables DIR --out CASES_DIR [--models ...] [--launch LIST.json --budget S]

DIR holds b29a_count.py's {model}.json.gz and b29a_k.py's tables. Writes one CASE file a call, sample.json, and with --launch the driver's list.
"""

import argparse
import gzip
import json
from math import log1p
from pathlib import Path

import h29a_common as H
import numpy as np

ONE = 1e5


def divide(z):
    """Section C: z = 1e5 if it lies in the widest empty stretch in log z; otherwise the middle of that stretch."""
    s = np.sort(np.log10(z))
    j = int(np.argmax(np.diff(s)))
    lo, hi = 10 ** s[j], 10 ** s[j + 1]
    return (ONE if lo < ONE < hi else float(np.sqrt(lo * hi))), (float(lo), float(hi))


def spread(m, n):
    return list(dict.fromkeys(int((j + 0.5) * m / n) for j in range(n))) if m else []


class Drawer:
    def __init__(self, d, zc):
        self.d, self.K, self.resp = d, d["K"], d["responses"]
        self.u_r = np.log1p(np.array(self.resp))
        self.P = sorted((p for p in d["points"] if p["place"] == "new"), key=lambda p: (p["k"], p["q"], p["r"], p["group"], p["u"]))
        self.today = {}
        for p in d["points"]:
            if p["place"] == "today" and p["kind"] == "root":
                self.today.setdefault((p["k"], p["q"], p["r"], p["group"]), []).append(p["u"])
        self.z_e0 = zc
        self.zdiv, self.gap = divide([p["z"] for p in self.P if p["group"] == "G+q+r" and p["kind"] == "root"])
        self.seen, self.cases = set(), []

    gained = lambda s, p: all(abs(p["u"] - u) > 1e-6 for u in s.today.get((p["k"], p["q"], p["r"], p["group"]), []))
    tri = staticmethod(lambda p: (p["k"], p["q"], p["r"]))
    # the wavenumbers the group's rate depends on: a G+r point is the same at every q
    act = staticmethod(lambda p: tuple(p[x] if y in p["group"] else None for x, y in (("k", "G"), ("q", "q"), ("r", "r"))))

    def response(self, p, far, force_near=False):
        if not far or force_near:
            return p["first_row"]
        t = 0.5 * (p["u"] + self.u_r[-1])
        return min(range(p["first_row"], p["last_row"] + 1), key=lambda j: abs(self.u_r[j] - t))

    def add(self, cls, p, j, **more):
        key = (*self.tri(p), p["group"], tuple(p["regime"]), j)
        if key in self.seen:
            return False
        self.seen.add(key)
        same = [x["u"] for x in self.P if self.tri(x) == self.tri(p) and x["group"] == p["group"] and x["regime"] == p["regime"] and x["kind"] == "root" and x["u"] > self.u_r[j]]
        k, q, r = self.tri(p)
        self.cases.append(dict(model=self.d["model"], cls=cls, k=self.K[k], q=self.K[q], r=self.K[r], index=[k, q, r], z_r=self.resp[j], group=p["group"], regime=p["regime"], u=p["u"],
                               exact=same if p["kind"] != "none" else [], nth=more.pop("nth"), **more))  # fmt: skip
        return True

    def take(self, cls, n, lists, one_triangle=True, near_if=lambda p: False):
        """One call from each list in `lists` (an ordered preference), alternating the response; a drawn call is passed over."""
        used, got = set(), 0
        for L in lists:
            for p in L:
                if one_triangle and self.act(p) in used:
                    continue
                j = self.response(p, got % 2 == 1, near_if(p))
                if self.add(cls, p, j, nth=got, far=got % 2 == 1 and not near_if(p), point={x: p[x] for x in ("z", "N_k", "N_q", "N_r", "rate", "to_top", "to_bottom", "to_next", "airy") if x in p}):
                    used.add(self.act(p))
                    got += 1
                    break
            if got == n:
                break
        return got

    def draw(self):
        roots = [p for p in self.P if p["kind"] == "root"]
        early = [p for p in roots if p["group"] == "G+q+r" and p["z"] > self.zdiv]
        count = {}
        for p in early:
            count[self.tri(p)] = count.get(self.tri(p), 0) + 1
        one = [p for p in early if count[self.tri(p)] == 1 and self.gained(p)]
        out = dict(divide=self.zdiv, gap=self.gap, pool=dict(early=len(one)))
        # early: four groups in k; in each the shallowest and the deepest shallower leg
        leg = lambda p: min(p["N_q"], p["N_r"])
        lists = []
        for g in np.array_split(np.arange(len(one)), 4):
            G = sorted((one[i] for i in g), key=leg)
            lists += [G, G[::-1]]
        out["early"] = self.take("early", 8, lists)
        firsts = [c for c in self.cases if c["cls"] == "early"]
        part = [p for p in roots if p["group"] in ("G+r", "G+q") and self.gained(p)]
        out["pool"]["partial"] = len(part)
        from_ = lambda L, n: [L[i:] + L[:i] for i in spread(len(L), n)]
        out["partial"] = self.take("partial", 6, from_(part, 6))
        pairs = sorted((p for p in roots if p.get("to_next") is not None and p.get("next_kind") == "root"), key=lambda p: p["to_next"])
        out["pool"]["several"] = len(pairs)
        got = self.take("several", 4, [pairs] * 4)
        last = max((pairs.index(p) for p in pairs for c in self.cases if c["cls"] == "several" and c["u"] == p["u"] and c["index"] == list(self.tri(p))), default=-1)
        rest = pairs[last + 1 :]
        out["several"] = got + self.take("several", 4, from_(rest, 4))

        def end(p):
            v = [(x, "top") for x in p["to_top"] if x is not None] + ([(p["to_bottom"], p["bottom_is"])] if p["to_bottom"] is not None else [])
            return min(v, default=(np.inf, None))

        ends = sorted((p for p in roots if end(p)[1]), key=lambda p: end(p)[0])
        out["near an end"] = self.take("near an end", 4, [ends] * 4, near_if=lambda p: end(p)[1] == "response")
        with_root = {(self.tri(p), p["group"], tuple(p["regime"])) for p in roots}
        miss = sorted((p for p in self.P if p["kind"] == "minimum" and (self.tri(p), p["group"], tuple(p["regime"])) not in with_root), key=lambda p: abs(p["rate"]))
        out["pool"]["near-miss"] = len(miss)
        out["near-miss"] = self.take("near-miss", 4, [miss] * 4)
        late = [p for p in roots if p["group"] == "G+q+r" and p["z"] < self.zdiv]
        out["pool"]["late"] = len(late)
        out["late"] = self.take("late", 6, from_(late, 6))
        n = 0
        K = self.K
        for c in firsts[::2]:
            k, q, r = c["index"]
            j = self.resp.index(c["z_r"])
            for kk in sorted((i for i in range(len(K)) if i != k), key=lambda i: (abs(i - k), i)):
                eps = 1e-7 * max(K[kk], K[q], K[r])
                closes = abs(K[q] - K[r]) - eps <= K[kk] <= K[q] + K[r] + eps
                held = [p for p in roots if self.tri(p) == (kk, q, r) and p["group"] == "G+q+r" and p["u"] > self.u_r[j]]
                if closes and not held and c["z_r"] < self.z_e0[kk]:
                    p = dict(k=kk, q=q, r=r, group="G+q+r", regime=c["regime"], u=c["u"], kind="none")
                    n += self.add("none", p, j, nth=n, far=c["far"], beside=c["index"])
                    break
        out["none"] = n
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=list(H.MODELS))
    ap.add_argument("--launch")
    ap.add_argument("--budget", type=int, default=28800)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    summary, units = {}, []
    for m in a.models:
        d = json.load(gzip.open(f"{a.counts}/{m}.json.gz", "rt"))
        ze = [float(np.load(f"{a.tables}/{m}__{i:02d}.npz")["z_e0"]) for i in range(50)]
        D = Drawer(d, ze)
        summary[m] = dict(D.draw(), calls=len(D.cases), cases=D.cases)
        for i, c in enumerate(D.cases):
            uid = f"{m}__{i:02d}"
            f = out / f"{uid}.json"
            H.write_json(f, c)
            units.append(dict(uid=uid, argv=[str(H.REPO / "venv/bin/python"), "-B", str(H.HERE / "c29a_refs.py"), "--case", str(f), "--out", "{RUN}/cells/" + uid + ".json"], outputs=["{RUN}/cells/" + uid + ".json"], budget_s=a.budget))
        print(m, {x: v for x, v in summary[m].items() if x != "cases"})
    H.write_json(out / "sample.json", dict(summary=summary, provenance=H.provenance(__file__)))
    if a.launch:
        H.write_json(a.launch, dict(units=units, scripts=["c29a_refs.py", "c29a_row.py", "g29_common.py", "g29_prod.py", "h29a_common.py", "run29a_driver.py"]))


if __name__ == "__main__":
    main()
