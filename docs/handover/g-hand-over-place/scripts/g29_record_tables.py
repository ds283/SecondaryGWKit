"""handover prompt 29: put the generated tables into scratch/draft/record.in.md -> G-HAND-OVER-PLACE.md. Every number comes from out/*.json.
python -B g29_record_tables.py"""

import json
from pathlib import Path

here = Path(__file__).resolve().parents[1]
C = json.loads((here / "out/partB.json").read_text())["criteria"]
G = json.loads((here / "out/tables_geometry.json").read_text())
import re

md = (here / "out/partB.md").read_text().split("\n")


def block(model, title):
    """{arrangement: cells} of one table of out/partB.md."""
    i = next(j for j, l in enumerate(md) if l.startswith(f"## {model}:"))
    i = next(
        j
        for j in range(i, len(md))
        if md[j] == f"### {title}: medians and largest over k"
    )
    out = {}
    for l in md[i + 4 :]:
        if not l.startswith("|"):
            return out
        c = [x.strip() for x in l.strip("|").split("|")]
        out[c[0]] = c[1:]


def sides(family, store, title):
    pick, plain = (
        f"{family}, storage to {title}, away from declared points (the pick)",
        f"{family}, storage to {title}, plain",
    )
    L, Q, P = block("LambdaCDM", pick), block("QCD", pick), block("QCD", plain)
    o = [
        "| arrangement | LambdaCDM E_num | E_mix | E_rep | E_cons | bar 5 / 10 / 20, of 50 | QCD E_num | E_mix | E_rep | E_cons | bar 5 / 10 / 20, of 40 | QCD plain E_rep |",
        "|" + "---|" * 12,
    ]
    for a in L:
        l, q = L[a], Q[a]
        o.append(
            f"| `{a}` | {l[0]} | {l[1]} | {l[2]} | {l[3]} | {l[5]} | {q[0]} | {q[1]} | {q[2]} | {q[3]} | {q[5]} | {P[a][2]} |"
        )
    return "\n".join(o)


def geometry(s):
    o = [
        "| arrangement / stored to | numerical | mixed | on the phase | fail | mixed that are minimal | least overlap, source intervals | rows with a gap in the phase values | rows holding both kinds |",
        "|" + "---|" * 9,
    ]
    for a, v in G[s].items():
        if not isinstance(v, dict) or "consumed" not in v or a.startswith("ctl"):
            continue
        c = v["consumed"]
        o.append(
            f"| `{a}` | {c['numeric']} | {c['mixed']} | {c['phase']} | {c['fail']} | {c['minimal']} | {c['least_overlap'] if c['least_overlap'] is not None else '-'} | {c['gap_rows']} | {c['both']} |"
        )
    return "\n".join(o)


def storage():
    o = [
        "| N | model | rows changed | stored to N | stored to 6 | 6 is over 2x worse / over 2x better / within 2x | numerical side at the crossover | phase side there |",
        "|" + "---|" * 8,
    ]
    m = None
    for l in (here / "out/partB_more.txt").read_text().split("\n"):
        if l.startswith("########"):
            m = l.split()[1].strip(",")
        t = re.match(
            r"\s+joined\(([-\d.]+)\)\s+rows\s+(\d+) \| median (\S+) largest (\S+) \| median (\S+) largest (\S+) \| (\d+ / \d+ / \d+) .*at it median (\S+) largest (\S+) \| median (\S+) largest (\S+)",
            l,
        )
        if t:
            g = t.groups()
            o.append(
                f"| {g[0]} | {m} | {g[1]} | {g[2]} / {g[3]} | {g[4]} / {g[5]} | {g[6]} | {g[7]} / {g[8]} | {g[9]} / {g[10]} |"
            )
    return "\n".join(o)


def join():
    o = [
        "| N | model | k with <5 / with 5 or more | step, <5 | step, 5 or more | consumer on that row, <5 | consumer on that row, 5 or more |",
        "|" + "---|" * 7,
    ]
    m, hold = None, {}
    for l in (here / "out/partB_more.txt").read_text().split("\n"):
        if l.startswith("########"):
            m = l.split()[1].strip(",")
        t = re.match(
            r"\s+N=\s*([-\d.]+) (<5|>=5)\s+(\d+) k: step median (\S+) largest (\S+); .*consumer on that row median (\S+) largest (\S+);",
            l,
        )
        if t:
            g = t.groups()
            hold[g[1]] = g
            if g[1] == ">=5":
                a, b = hold["<5"], g
                o.append(
                    f"| {g[0]} | {m} | {a[2]} / {b[2]} | {a[3]} / {a[4]} | {b[3]} / {b[4]} | {a[5]} / {a[6]} | {b[5]} / {b[6]} |"
                )
    return "\n".join(o)


def stored():
    rows, m = {}, None
    for l in (here / "out/stored_values.txt").read_text().split("\n"):
        if l.startswith("prod-"):
            m = l.split()[0]
        t = re.match(
            r"\s+(\S+)\s+numerical\s+([\d,]+) \(([\d.]+)\)\s+phase\s+([\d,]+) \(([\d.]+)\)\s+both\s+([\d,]+) \(([\d.]+)\)\s+numerical runs ([\d,]+)",
            l,
        )
        if t:
            rows.setdefault(t[1], {})[m] = t.groups()[1:]
    o = [
        "| arrangement / stored to | LambdaCDM numerical values | phase values | both, of today's | numerical runs | QCD numerical values | phase values | both, of today's | numerical runs |",
        "|" + "---|" * 9,
    ]
    for a, v in rows.items():
        o.append(
            f"| `{a}` | "
            + " | ".join(
                f"{v[s][0]} ({v[s][1]}) | {v[s][2]} ({v[s][3]}) | {v[s][5]} | {v[s][6]}"
                for s in ("prod-lcdm", "prod-qcd")
            )
            + " |"
        )
    return "\n".join(o)


def more(title):
    """{rung: cells} of one table of out/partC_more.md."""
    t = (here / "out/partC_more.md").read_text().split("\n")
    i = next(j for j, l in enumerate(t) if l == title[0])
    i = next(j for j in range(i, len(t)) if t[j] == title[1])
    out = {}
    for l in t[i + 4 :]:
        if not l.startswith("|"):
            return out
        c = [x.strip() for x in l.strip("|").split("|")]
        out[c[0]] = c[1:]


def fixture(row, b):
    head = f"# 2. {row}: A_G and |D| at each N_G, N_T = 1.5, over S_N"
    A, D = more((head, f"**|A_G|/S_N, b = {b}**")), more(
        (head, f"**|D|/S_N, b = {b}**")
    )
    o = [
        "| rung | \\|A_G\\| at N_G = -0.5 | at 1.5 | at 3.5 | most it moves over the 11 N_G | its declared error | \\|D\\| at -0.5 | at 1.5 | at 3.5 | most it moves | its declared error |",
        "|" + "---|" * 11,
    ]
    for r in A:
        a, d = A[r], D[r.replace("†", "")] if r not in D else D[r]
        o.append(
            f"| {r} | {a[0]} | {a[5]} | {a[10]} | {a[12]} | {a[11]} | {d[0]} | {d[5]} | {d[10]} | {d[12]} | {d[11]} |"
        )
    return "\n".join(o)


def independence():
    o = [
        "| b | rung | most A_G moves over N_T | the errors it is held against | T's terms over N_G | R's cross difference | the errors it is held against | the terms add up to D at |",
        "|" + "---|" * 8,
    ]
    b = None
    for l in (here / "out/partC.md").read_text().split("# AS-BUILT")[0].split("\n"):
        if l.startswith("## b = "):
            b = l.split()[3].strip(",")
        t = re.match(
            r"- (.+?): A_G over N_T, worst against its error (\S+) / (\S+) at .*? \((\S+) of S_N\); T's terms over N_G (\S+); N_R's cross difference (\S+) / (\S+) at .*; not additive at none of 9",
            l,
        )
        if t:
            g = t.groups()
            d = (
                "†"
                if (g[0].startswith("T-first") and b == "0.2")
                or (g[0].startswith("together") and b == "0")
                else ""
            )
            o.append(
                f"| {b} | {g[0]}{d} | {g[1]} | {g[2]} | {'0 exactly' if float(g[4]) == 0 else g[4]} | {g[5]} | {g[6]} | 9 of 9 |"
            )
    assert len(o) == 10
    return "\n".join(o)


def section(n):
    t = (
        (here / "out/partC_more.md")
        .read_text()
        .split(f"\n# {n}")[1]
        .split("\n# ")[0]
        .split("\n")
    )
    return "\n".join(l for l in t if l.startswith("|"))


T = dict(
    C_P0=fixture("whole phase", "0"),
    C_P2=fixture("whole phase", "0.2"),
    C_M0=fixture("as built", "0"),
    C_M2=fixture("as built", "0.2"),
    C_IND=independence(),
    C_ROW=section("7."),
    C_FAM="\n".join(
        l
        for l in (here / "out/partC_more.md").read_text().split("# 2.")[0].split("\n")
        if l.startswith("|")
    ),
    C_REFS="\n".join(
        l for l in (here / "out/g_refs.md").read_text().split("\n") if l.startswith("|")
    ),
    JOINED_N=sides("joined", "N", "N"),
    JOINED_6=sides("joined", "6", "6"),
    SHIFTED_N3=sides("shifted", "N+3", "N+3"),
    SHIFTED_6=sides("shifted", "6", "6"),
    GEOM_L=geometry("prod-lcdm"),
    GEOM_Q=geometry("prod-qcd"),
    STORAGE=storage(),
    JOIN=join(),
    STORED=stored(),
)
s = (here / "scratch/draft/record.in.md").read_text()
for k, v in T.items():
    assert s.count("{{" + k + "}}") == 1, k
    s = s.replace("{{" + k + "}}", v)
assert "{{" not in s
(here / "G-HAND-OVER-PLACE.md").write_text(s)
print({k: v.count("\n") - 1 for k, v in T.items()}, len(s))
