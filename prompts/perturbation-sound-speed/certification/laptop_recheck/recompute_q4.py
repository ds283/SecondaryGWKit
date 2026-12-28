"""perturbation-sound-speed prompt 02, the laptop's check. Recomputes CERTIFICATION.md's Q4 table, flag
counts and summed Q5 columns straight from the lines of the two readings, without the session's
`rdlib.py` or `q4_source_integral.py`; then shows how the extra Levin time is spread over the rows.
Run on the Mac Studio in `var/perturbation-sound-speed-02/readings/`, from standard input:

    ssh HOST 'cd DIR && PYTHON - Q-b.jsonl.gz Q-a.jsonl.gz' < recompute_q4.py
"""

import gzip, json, statistics as st, sys


def load(p):
    k = {}
    z = {}
    et = {}
    rows = {}
    leaf = {}
    cols = None
    for line in gzip.open(p, "rt"):
        if (
            '"QuadSourceIntegral"' not in line
            and '"wavenumber' not in line
            and '"redshift"' not in line
        ):
            continue
        if line.startswith('{"t": "val"'):
            continue
        o = json.loads(line)
        t = o["t"]
        c = o.get("c")
        if t == "class" and c == "QuadSourceIntegral":
            cols = o["columns"]
        elif t == "rec":
            l = dict((a, b) for a, b in o["k"])
            if c == "wavenumber":
                k[o["d"]] = float.fromhex(l["k_inv_Mpc"])
            elif c == "redshift":
                z[o["d"]] = float.fromhex(l["z"])
            elif c == "wavenumber_exit_time":
                et[o["d"]] = l["k"]
            elif c == "QuadSourceIntegral":
                leaf[o["d"]] = l
        elif t == "row" and c == "QuadSourceIntegral":
            rows[o["d"]] = o["v"]

    def f(x):
        try:
            return float.fromhex(x) if isinstance(x, str) else x
        except ValueError:
            return x

    def kk(d):
        return k[et[d]] if d in et else k[d]

    return {
        (
            kk(leaf[d]["k"]),
            kk(leaf[d]["q"]),
            kk(leaf[d]["r"]),
            z[leaf[d]["z_response"]],
        ): {c: f(x) for c, x in zip(cols, v)}
        for d, v in rows.items()
    }


A, B = load(sys.argv[1]), load(sys.argv[2])
print(len(A), len(B), "same keys", set(A) == set(B))
pk = {}
for q, v in A.items():
    pk[q[:3]] = max(pk.get(q[:3], 0), abs(v["total"]))


def q90(x):
    x = sorted(x)
    h = 0.9 * (len(x) - 1)
    i = int(h)
    return x[i] + (h - i) * (x[min(i + 1, len(x) - 1)] - x[i])


G = {"clean": [], "pl": [], "rest": []}
for q in A:
    a, b = A[q], B[q]
    g = (
        "pl"
        if a["total_phase_limited"] or b["total_phase_limited"]
        else "clean" if a["total_converged"] and b["total_converged"] else "rest"
    )
    G[g].append(q)
for g, qs in G.items():
    if not qs:
        print(g, 0)
        continue
    d = [abs(B[q]["total"] - A[q]["total"]) for q in qs]
    r = [x / abs(A[q]["total"]) for x, q in zip(d, qs)]
    p = [x / pk[q[:3]] for x, q in zip(d, qs)]
    m = sum(x > A[q]["total_abserr"] + B[q]["total_abserr"] for x, q in zip(d, qs))
    print(
        g,
        len(qs),
        "rel %.3e %.3e %.3e" % (st.median(r), q90(r), max(r)),
        "peak %.3e %.3e %.3e" % (st.median(p), q90(p), max(p)),
        "beyond",
        m,
    )
for c in ("analytic_rad", "eta_response", "eta_source_max"):
    print(c, "differ", sum(A[q][c] != B[q][c] for q in A))
for c in (
    "compute_time",
    "WKB_Levin_elapsed",
    "WKB_Levin_evaluations",
    "WKB_Levin_num_regions",
    "analytic_compute_time",
):
    s = [sum(v[c] or 0 for v in R.values()) for R in (A, B)]
    print(c, s, round(s[1] / s[0], 4))
for c in ("total_converged", "total_within_request", "total_phase_limited"):
    print(
        c,
        sum(not A[q][c] and bool(B[q][c]) for q in A),
        sum(bool(A[q][c]) and not B[q][c] for q in A),
    )

# how the extra Levin time is spread
g = lambda v, c: v[c] or 0
same = [q for q in A if A[q]["total"] == B[q]["total"]]
print(
    "total identical in",
    len(same),
    "z range",
    min(q[3] for q in same),
    max(q[3] for q in same),
)
d = sorted(
    ((g(B[q], "WKB_Levin_elapsed") - g(A[q], "WKB_Levin_elapsed")), q) for q in A
)
tot = sum(x for x, _ in d)
print(
    "extra Levin s",
    tot,
    "rows up",
    sum(x > 0 for x, _ in d),
    "down",
    sum(x < 0 for x, _ in d),
)
print(
    "top 10/50/200 share",
    [round(sum(x for x, _ in d[-n:]) / tot, 3) for n in (10, 50, 200)],
)
for x, q in d[-6:]:
    print(
        "%.0f" % x,
        ["%.4g" % y for y in q],
        [
            g(R[q], c)
            for R in (A, B)
            for c in (
                "WKB_Levin_elapsed",
                "WKB_Levin_evaluations",
                "WKB_Levin_num_regions",
            )
        ],
    )
r = [
    (g(B[q], "WKB_Levin_elapsed") / g(B[q], "WKB_Levin_evaluations"))
    / (g(A[q], "WKB_Levin_elapsed") / g(A[q], "WKB_Levin_evaluations"))
    for q in A
    if g(A[q], "WKB_Levin_evaluations") and g(B[q], "WKB_Levin_evaluations")
]
print(
    "time per evaluation after/before: median %.3f 10%% %.3f 90%% %.3f n %d"
    % (st.median(r), sorted(r)[len(r) // 10], sorted(r)[len(r) * 9 // 10], len(r))
)
