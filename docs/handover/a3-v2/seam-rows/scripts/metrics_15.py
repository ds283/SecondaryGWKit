"""handover prompt 15: the definitions of section 2, shared by distributions_15.py and listing_15.py. Standard library
only; nothing from the pipeline.

For a row at one tree T (A, H7 or H8), with that tree's total and analytic_rad:
  rho   = |total / analytic_rad - 1|
  delta = |total - analytic_rad|
  E     = the largest |analytic_rad| (tree T) among the row and the rows of the same (k, q, r) at the two z_response nodes
          on each side of it, by position in that triple's list ordered by z_response (fewer at the ends). The triple is
          matched by its stored wavenumber_exit_time serials; the list holds every A3 v2 row of the triple (all bands);
          it is ordered by the stored redshift z of each row's z_response serial (no float is recovered from log(1+z)).
  sigma = delta / E
  sign change: analytic_rad (tree T) has the opposite sign at the row and at one of the same window's neighbours
          (sign_change); the same with the adjacent nodes only, one on each side (sign_change_adjacent), recorded beside.
Decade: floor(log10 z_response), as seam_census.py's tabulate(). Seam band: z_response > 1e5.
A row has "no Levin sub-interval" (verification section 5.6, stratum 0) iff no sub-interval of A's partition has method
"Levin".
"""

import json
import math
from collections import defaultdict

TREES = ("A", "H7", "H8")


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            r["zf"] = float.fromhex(r["z"])
            rows.append(r)
    return rows


def decade(z):
    return math.floor(math.log10(z))


def is_seam(r):
    return r["zf"] > 1e5


def no_levin(r):
    return not any(s["method"] == "Levin" for s in r["A"]["subintervals"])


def windows(rows):
    """For each row (by its 'row' id): the ids of its window neighbours (two on each side, fewer at the ends) and its
    adjacent neighbours (one on each side), in its (k, q, r) triple's list ordered by stored z."""
    by_triple = defaultdict(list)
    for r in rows:
        by_triple[(r["k_serial"], r["q_serial"], r["r_serial"])].append(r)
    win, adj = {}, {}
    for t, lst in by_triple.items():
        lst.sort(key=lambda r: r["zf"])
        zs = [r["zf"] for r in lst]
        if len(set(zs)) != len(zs) or len({r["z_serial"] for r in lst}) != len(lst):
            raise RuntimeError(f"triple {t}: a z_response occurs twice")
        for i, r in enumerate(lst):
            win[r["row"]] = [lst[j]["row"] for j in range(max(0, i - 2), min(len(lst), i + 3)) if j != i]
            adj[r["row"]] = [lst[j]["row"] for j in (i - 1, i + 1) if 0 <= j < len(lst)]
    return win, adj, by_triple


def metrics(rows, tree):
    """{row id: {total, analytic_rad, rho, delta, E, sigma, n_window, sign_change, sign_change_adjacent,
    arad_over_E}} at one tree."""
    win, adj, _ = windows(rows)
    by_id = {r["row"]: r for r in rows}
    out = {}
    for r in rows:
        t = r[tree]
        tot = float.fromhex(t["total"])
        ar = float.fromhex(t["analytic_rad"])
        nb = win[r["row"]]
        E = max([abs(ar)] + [abs(float.fromhex(by_id[x][tree]["analytic_rad"])) for x in nb])
        delta = abs(tot - ar)
        rho = abs(tot / ar - 1.0) if ar != 0.0 else math.inf
        sgn = lambda x: (x > 0) - (x < 0)  # noqa
        s0 = sgn(ar)
        sc = any(sgn(float.fromhex(by_id[x][tree]["analytic_rad"])) == -s0 for x in nb) if s0 != 0 else True
        sca = any(sgn(float.fromhex(by_id[x][tree]["analytic_rad"])) == -s0 for x in adj[r["row"]]) if s0 != 0 else True
        out[r["row"]] = {
            "total": tot,
            "analytic_rad": ar,
            "rho": rho,
            "delta": delta,
            "E": E,
            "sigma": delta / E if E > 0 else math.inf,
            "n_window": len(nb),
            "sign_change": sc,
            "sign_change_adjacent": sca,
            "arad_over_E": abs(ar) / E if E > 0 else math.nan,
        }
    return out
