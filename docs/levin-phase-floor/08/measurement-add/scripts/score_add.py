"""levin-phase-floor prompt 08, Part A'' (section 9.2.4 item 4): tables A1 (honesty), A2 (accuracy, calls), A3 (the
newly knotted analytic calls) and A4 (cost), with the reproduction of Part A's VKD and VKDV. New in the addendum, after
Part A's score_variants_08.py (its references, its scoring rule and its verdicts, unchanged); columns fixed in
state/columns_tables_add.md before any variant ran.

Codes: ``tree`` (Part A's records, 07d's code), then this addendum's replays (out/replays/<code>/); Part A's VKD and
VKDV records beside them as ``VKD(A)`` and ``VKDV(A)``. The scored set is Part A's (its t4_variants.json, ``scored``);
the rule's own set over the addendum's codes is formed too and compared.
Writes out/tables/a1_honesty.{md,json}, a2_accuracy.{md,json} (calls), a3_new_analytic.md, a4_cost.md and
out/tables/calls_add.json (every call, every code); refuses to overwrite.
Usage: python -B score_add.py VARIANT [VARIANT ...]
"""

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from mpmath import mp, mpf

mp.dps = 40
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov_add import PARTA, PARTA_07D, ROOT, TREE, header_dict  # noqa: E402

fx = float.fromhex
CARRIER_SIDS = {"R:a:R2-28", "R:a:R2-28~o", "R:c-1e-7-0-13757-5", "R:c-1e-8-0-13757-5", "R:a:W2-0-12977-5",
                "R:a:W2-0-12977-5~o"}
REFS7_ROWS = {("0-33853", 4), ("0-12591", 5), ("3-37337", 1), ("0-12977", 3), ("0-33699", 4), ("3-13905", 2),
              ("3-13905", 3)}
TOUCH_KEYS = ("value", "abserr", "converged", "num_regions", "max_depth")


def num(x):
    return 0 if x is None else (float.fromhex(x) if isinstance(x, str) else x)


def kband(n):
    if n is None:
        return "unread"
    return "0" if n == 0 else "1-4" if n < 5 else "5-19" if n < 20 else "20-59" if n < 60 else "60+"


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def main():
    variants = sys.argv[1:]
    codes = ["tree"] + variants + ["VKD(A)", "VKDV(A)"]
    T = ROOT / "out" / "tables"
    outs = [T / n for n in ("a1_honesty.md", "a1_honesty.json", "a2_accuracy.md", "a2_accuracy.json",
                            "a3_new_analytic.md", "a4_cost.md", "calls_add.json")]
    for p in outs:
        if p.exists():
            raise SystemExit(f"{p} exists")
    sc_p = PARTA_07D / "out" / "tables" / "scores_07d.json"
    r7_p = TREE / "docs" / "levin-phase-floor" / "07d" / "refs7" / "out" / "scores.json"
    rb_p = PARTA / "out" / "refs" / "rb_refs.json"
    t4_p = PARTA / "out" / "tables" / "t4_variants.json"
    sc = json.loads(sc_p.read_text())["calls"]
    r7 = {}
    for c in json.loads(r7_p.read_text())["calls"]:
        uid, g = c["sid"].split("|g")
        r7[("-".join(uid.split("-")[-2:]), int(g))] = c
    rb = json.loads(rb_p.read_text())["calls"]
    t4 = json.loads(t4_p.read_text())["calls"]

    def path(code, fn):
        if code == "tree":
            return PARTA / "out" / "replays" / "tree" / fn
        if code.endswith("(A)"):
            return PARTA / "out" / "replays" / code[:-3] / fn
        return ROOT / "out" / "replays" / code / fn

    files = sorted(p.name for p in (PARTA / "out" / "replays" / "tree").glob("*.json"))
    calls = {}
    repro = {v: Counter() for v in ("VKD", "VKDV")}
    repro_bad = []
    for fn in files:
        docs = {}
        for c in codes:
            p = path(c, fn)
            if not p.exists():
                raise SystemExit(f"{p} missing")
            docs[c] = json.loads(p.read_text())
        tr = docs["tree"]
        sid = tr["sid"]
        label = tr.get("notify_label") or ""
        kind = "g" if "group" in label else ("a-read" if docs["VKDV(A)"]["knots_supplied"] else "a-new")
        for v in ("VKD", "VKDV"):
            if v in docs:
                r_ = docs[v].get("reproduces_partA")
                repro[v][{True: "equal", False: "differ", None: "not compared"}[r_]] += 1
                if r_ is False:
                    repro_bad.append((v, fn, docs[v].get("reproduction_keys_differing")))
        ref, spread, setname, rule, carrier, name = None, None, None, None, False, None
        if sid.startswith("a2:"):
            rec_sid = json.loads(Path(tr["source"]["record"]).read_text())["sid"]
            e = sc.get(rec_sid)
            if e:
                ref, spread, setname, rule = mpf(e["ref"]), float(e["spread"]), e["set"], "partA"
            carrier = rec_sid in CARRIER_SIDS
            name = rec_sid
        else:
            cap = tr["capture"]
            uid, idx = cap["unit"], cap["index"]
            row = "-".join(uid.split("-")[-2:])
            name = f"{uid}|g{idx}"
            carrier = (row, idx) in REFS7_ROWS
            if carrier:
                e = r7[(row, idx)]
                ref, spread, setname, rule = mpf(e["reference_30"]), float(e["spread"]), "refs7", "partA"
            elif f"{row}|g{idx}" in rb:
                e = rb[f"{row}|g{idx}"]
                ref, spread, setname, rule = mpf(e["reference_30"]), float(e["spread"]), "Rb", "rb"
        if t4[fn]["sid"] != sid or t4[fn]["name"] != name:
            raise SystemExit(f"{fn}: Part A's table 4 names another call")
        by = {}
        for c in codes:
            d = docs[c]
            r = d["replay"]
            b = {"value": r["value"], "abserr": r["abserr"], "converged": r["converged"],
                 "num_regions": r["num_regions"], "max_depth": r["max_depth"], "wall_s": num(d["wall_s"]),
                 "solves": int(num(d.get("num_subregion_solves"))),
                 "extra": {k: int(num(x)) for k, x in (d.get("extra_08") or {}).items()},
                 "n_knots": d.get("n_knots"), "knots_supplied": d.get("knots_supplied"),
                 "touched": c != "tree" and any(r[k] != tr["replay"][k] for k in TOUCH_KEYS)}
            if ref is not None:
                ab = fx(r["abserr"])
                err = abs(mpf(fx(r["value"])) - ref)
                b["err"] = float(err)
                b["ratio"] = float(err / mpf(ab)) if ab > 0 else float("inf")
                b["verdict"] = ("honest" if b["ratio"] <= 1 else "dishonest") if r["converged"] else "unconverged"
            by[c] = b
        own_scored = None
        if ref is not None:
            own_scored = spread <= min(fx(by[c]["abserr"]) for c in ["tree"] + variants) / (100 if rule == "partA" else 10)
        calls[fn] = {"sid": sid, "name": name, "kind": kind, "set": setname, "carrier": carrier,
                     "scored": bool(t4[fn]["scored"]), "scored_own_rule": own_scored, "spread": spread, "by": by}

    allc = ["tree"] + variants + ["VKD(A)", "VKDV(A)"]
    scored = {k: c for k, c in calls.items() if c["scored"]}
    own = {k for k, c in calls.items() if c["scored_own_rule"]}
    enter, leave = sorted(own - set(scored)), sorted(set(scored) - own)

    # ---- A1
    def a1_counts(keys):
        T1 = {c: Counter() for c in allc}
        Tset = defaultdict(lambda: {c: Counter() for c in allc})
        for k in keys:
            c_ = calls[k]
            for c in allc:
                T1[c][c_["by"][c]["verdict"]] += 1
                Tset[c_["set"].split("~")[0]][c][c_["by"][c]["verdict"]] += 1
        return T1, Tset

    T1, T1set = a1_counts(scored)
    conv = {c: Counter() for c in allc[1:]}
    touched = Counter()
    for k, c_ in calls.items():
        for c in allc[1:]:
            a, b = c_["by"]["tree"]["converged"], c_["by"][c]["converged"]
            conv[c]["lost"] += a and not b
            conv[c]["gained"] += b and not a
            touched[c] += c_["by"][c]["touched"]
    qual = {}
    for c in allc[1:]:
        nd = [(calls[k]["name"], calls[k]["by"][c]["ratio"]) for k in scored
              if calls[k]["by"]["tree"]["verdict"] in ("honest", "unconverged") and calls[k]["by"][c]["verdict"] == "dishonest"]
        cb = [calls[k]["name"] for k, c_ in calls.items() if c_["carrier"] and c_["by"][c].get("verdict") == "dishonest"]
        qual[c] = {"qualifies": not nd and not cb, "new_dishonest": nd, "carriers_dishonest": cb}
    L = ["# levin-phase-floor 08 Part A″: table A1, honesty (as table 4), on Part A's scored set", "",
         f"Columns: state/columns_tables_add.md. Scored set: Part A's, {len(scored)} calls. The rule's own set over tree and "
         f"{', '.join(variants)}: {len(own)} calls; entering {len(enter)}, leaving {len(leave)}.", "",
         "## Reproduction of Part A's VKD and VKDV (section 9.2.4 item 3)", ""]
    for v in ("VKD", "VKDV"):
        L.append(f"- {v}: {dict(repro[v])}")
    L.append(f"- differing: {repro_bad if repro_bad else 'none'}")
    L += ["", "## Verdicts", "",
          "| code | honest | dishonest | unconverged | conv lost / gained (4,294) | touched | qualifies | new dishonest | carriers dishonest |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in allc:
        q = qual.get(c, {})
        L.append(f"| {c} | {T1[c]['honest']} | {T1[c]['dishonest']} | {T1[c]['unconverged']} | "
                 + ("– | – | – |" if c == "tree" else f"{conv[c]['lost']} / {conv[c]['gained']} | {touched[c]} | "
                    f"{'yes' if q['qualifies'] else 'no'} |")
                 + f" {', '.join(f'{n} ({r:.3g})' for n, r in q.get('new_dishonest', []))} | {', '.join(q.get('carriers_dishonest', []))} |")
    L += ["", "### By set", ""]
    for s, v in sorted(T1set.items()):
        L.append(f"- **{s}**: " + "; ".join(f"{c} {v[c]['honest']}/{v[c]['dishonest']}/{v[c]['unconverged']}" for c in allc))
    if enter or leave:
        T1o, _ = a1_counts(own)
        L += ["", f"### On the rule's own set ({len(own)} calls)", "",
              "| code | honest | dishonest | unconverged |", "|---|---|---|---|"]
        for c in allc:
            L.append(f"| {c} | {T1o[c]['honest']} | {T1o[c]['dishonest']} | {T1o[c]['unconverged']} |")
        L.append("")
        L.append("Entering: " + ", ".join(calls[k]["name"] for k in enter))
        L.append("Leaving: " + ", ".join(calls[k]["name"] for k in leave))
    L += ["", "### The carriers (ratio |v − ref| / abserr, verdict)", "", "| call | " + " | ".join(allc) + " |",
          "|---|" + "---|" * len(allc)]
    for k, c_ in sorted(calls.items(), key=lambda kv: kv[1]["name"]):
        if c_["carrier"]:
            L.append(f"| {c_['name']} | " + " | ".join(f"{c_['by'][x]['ratio']:.3g} {c_['by'][x]['verdict'][:4]}" for x in allc) + " |")
    L += ["", "### (Rb) (scored where spread < min abserr / 10, Part A's flag)", "",
          "| call | scored | spread | " + " | ".join(allc) + " |", "|---|---|---|" + "---|" * len(allc)]
    for k, c_ in sorted(calls.items(), key=lambda kv: kv[1]["name"]):
        if c_["set"] == "Rb":
            L.append(f"| {c_['name']} | {c_['scored']} | {c_['spread']:.2g} | " + " | ".join(
                f"{c_['by'][x]['ratio']:.3g} {c_['by'][x]['verdict'][:4]}" for x in allc) + " |")
    hdr = header_dict(__file__, inputs=[sc_p, r7_p, rb_p, t4_p, ROOT / "state" / "columns_tables_add.md"])
    (T / "a1_honesty.md").write_text("\n".join(L) + "\n")
    (T / "a1_honesty.json").write_text(json.dumps({"header": hdr, "codes": allc, "scored": len(scored),
                                                   "own_rule": {"n": len(own), "entering": [calls[k]["name"] for k in enter],
                                                                "leaving": [calls[k]["name"] for k in leave]},
                                                   "reproduction": {v: dict(repro[v]) for v in repro}, "repro_bad": repro_bad,
                                                   "table": {c: dict(T1[c]) for c in allc},
                                                   "by_set": {s: {c: dict(v[c]) for c in allc} for s, v in T1set.items()},
                                                   "converged_changes": {c: dict(conv[c]) for c in conv},
                                                   "touched": dict(touched), "qualification": qual}, indent=1))

    # ---- A2 (calls)
    cmp = {}
    far = {c: [] for c in allc}
    worst = {}
    meds = {}
    for c in allc:
        for other in ("VKD", "VKDV"):
            cnt = defaultdict(Counter)
            rat = []
            for k, c_ in scored.items():
                b, o = c_["by"][c], c_["by"][other]
                sp = c_["spread"] or 0.0
                if fx(b["value"]) == fx(o["value"]):
                    cl = "same"
                elif b["err"] < o["err"] - 2 * sp:
                    cl = "closer"
                elif b["err"] > o["err"] + 2 * sp:
                    cl = "farther"
                else:
                    cl = "undecided"
                if cl in ("closer", "farther") and o["err"] > 0:
                    rat.append(b["err"] / o["err"])
                for grp in (("all",), (c_["kind"][0],), (c_["set"].split("~")[0],)):
                    cnt[grp[0]][cl] += 1
            cmp[(c, other)] = cnt
            meds[(c, other)] = statistics.median(rat) if rat else float("nan")
        for k, c_ in scored.items():
            b = c_["by"][c]
            best = min(c_["by"]["VKD"]["err"], c_["by"]["VKDV"]["err"])
            if b["err"] > 10 * best and b["err"] - best > 2 * (c_["spread"] or 0.0):
                far[c].append((b["err"] / best if best > 0 else float("inf"), c_["name"], c_["kind"], b["ratio"],
                               c_["by"]["VKD"]["ratio"], c_["by"]["VKDV"]["ratio"]))
        worst[c] = max((c_["by"][c]["ratio"], c_["name"]) for c_ in scored.values())
    M = ["# levin-phase-floor 08 Part A″: table A2, accuracy on the scored referenced calls", "",
         "|v − ref| against VKD's and VKDV's (this addendum's replays): same value (equal by hex) / closer / farther / "
         "undecided, decided beyond twice the reference's spread. Median e / e_other over the decided calls.", ""]
    for other in ("VKD", "VKDV"):
        M += [f"## Against {other}", "",
              "| code | group | all: same / closer / farther / undecided | g: s/c/f/u | a: s/c/f/u | median e/e_" + other + " |",
              "|---|---|---|---|---|---|"]
        for c in allc:
            cnt = cmp[(c, other)]
            f = lambda g: "/".join(str(cnt[g][x]) for x in ("same", "closer", "farther", "undecided"))  # noqa: E731
            M.append(f"| {c} | | {f('all')} | {f('g')} | {f('a')} | {meds[(c, other)]:.3g} |")
        M += ["", "By set (s/c/f/u):", ""]
        sets = sorted({c_["set"].split("~")[0] for c_ in scored.values()})
        for c in allc:
            cnt = cmp[(c, other)]
            M.append(f"- {c}: " + "; ".join(f"{s} " + "/".join(str(cnt[s][x]) for x in ("same", "closer", "farther", "undecided"))
                                            for s in sets))
        M.append("")
    M += ["## Calls more than 10× farther than the better of VKD and VKDV (decided beyond 2 spread)", ""]
    for c in allc:
        rows = sorted(far[c], reverse=True)
        M.append(f"### {c}: {len(rows)} calls" + ("" if rows else " (none)"))
        if rows:
            M += ["", "| call | kind | e / min(e_VKD, e_VKDV) | ratio under the code | under VKD | under VKDV |",
                  "|---|---|---|---|---|---|"]
            M += [f"| {r[1]} | {r[2]} | {r[0]:.3g} | {r[3]:.3g} | {r[4]:.3g} | {r[5]:.3g} |" for r in rows]
        M.append("")
    M += ["## The largest |v − ref| / abserr on the scored set", ""]
    M += [f"- {c}: {worst[c][0]:.3g} ({worst[c][1]})" for c in allc]
    (T / "a2_accuracy.md").write_text("\n".join(M) + "\n")
    (T / "a2_accuracy.json").write_text(json.dumps({"header": hdr, "compare": {f"{c}|{o}": {g: dict(v) for g, v in cnt.items()}
                                                                             for (c, o), cnt in cmp.items()},
                                                    "median_ratio": {f"{c}|{o}": v for (c, o), v in meds.items()},
                                                    "far": far, "worst": worst}, indent=1))

    # ---- A3
    new = {k: c_ for k, c_ in calls.items() if c_["kind"] == "a-new"}
    N = ["# levin-phase-floor 08 Part A″: table A3, the analytic calls Part A's reader did not read", "",
         f"{len(new)} calls (Part A's VKDV record: knots_supplied False).", "",
         "| code | given knots | unread | by knots 0 / 1-4 / 5-19 / 20-59 / 60+ | calls with a check | checks | redeclared | "
         "value changed | extra solves | touched | conv lost / gained | abserr / tree's on touched: median, p90, max |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in allc[1:]:
        bands = Counter(kband(c_["by"][c]["n_knots"]) for c_ in new.values())
        ex = Counter()
        wc = 0
        for c_ in new.values():
            for kk, vv in c_["by"][c]["extra"].items():
                ex[kk] += vv
            wc += c_["by"][c]["extra"].get("num_08_checks", 0) > 0
        tch = [c_ for c_ in new.values() if c_["by"][c]["touched"]]
        rr = [fx(c_["by"][c]["abserr"]) / fx(c_["by"]["tree"]["abserr"]) for c_ in tch if fx(c_["by"]["tree"]["abserr"]) > 0]
        lost = sum(c_["by"]["tree"]["converged"] and not c_["by"][c]["converged"] for c_ in new.values())
        gain = sum(c_["by"][c]["converged"] and not c_["by"]["tree"]["converged"] for c_ in new.values())
        N.append(f"| {c} | {sum(1 for c_ in new.values() if c_['by'][c]['knots_supplied'])} | "
                 f"{sum(1 for c_ in new.values() if not c_['by'][c]['knots_supplied'])} | "
                 + " / ".join(str(bands[b]) for b in ("0", "1-4", "5-19", "20-59", "60+"))
                 + f" | {wc} | {ex['num_08_checks']} | {ex['num_08_redeclared']} | {ex['num_08_value_changed']} | "
                 f"{ex['num_08_extra_solves']} | {len(tch)} | {lost} / {gain} | "
                 + (f"{statistics.median(rr):.4g}, {pct(rr, 0.9):.4g}, {max(rr):.4g}" if rr else "–") + " |")
    refn = {k: c_ for k, c_ in new.items() if c_["scored"]}
    N += ["", f"## The referenced ones ({len(refn)} of the {len(new)} in the scored set)", "",
          "| code | honest | dishonest | unconverged |", "|---|---|---|---|"]
    for c in allc:
        cn = Counter(c_["by"][c]["verdict"] for c_ in refn.values())
        N.append(f"| {c} | {cn['honest']} | {cn['dishonest']} | {cn['unconverged']} |")
    N += ["", "| call | knots | " + " | ".join(allc) + " |", "|---|---|" + "---|" * len(allc)]
    for k, c_ in sorted(refn.items(), key=lambda kv: kv[1]["name"]):
        N.append(f"| {c_['name']} | {c_['by']['VKDV']['n_knots']} | " + " | ".join(
            f"{c_['by'][x]['ratio']:.3g} {c_['by'][x]['verdict'][:4]}" for x in allc) + " |")
    (T / "a3_new_analytic.md").write_text("\n".join(N) + "\n")

    # ---- A4
    agg = {c: defaultdict(Counter) for c in allc}
    for c_ in calls.values():
        for kind in (c_["kind"], "a" if c_["kind"].startswith("a") else None, "all"):
            if kind is None:
                continue
            for c in allc:
                b = c_["by"][c]
                a = agg[c][kind]
                a["calls"] += 1
                a["regions"] += b["num_regions"]
                a["solves"] += b["solves"]
                a["wall_ms"] += int(1000 * b["wall_s"])
                a["touched"] += b["touched"]
                a["no_knots"] += b["knots_supplied"] is False
                for kk, vv in b["extra"].items():
                    a[kk] += vv
    P = ["# levin-phase-floor 08 Part A″: table A4, cost against 07d's code (Part A's tree records), per kind", "",
         "Walls are summed CPU seconds of single-threaded replays; the tree's (and VKD(A), VKDV(A)) are Part A's, taken "
         "on the same host in another session.", "",
         "| code | kind | calls | regions / tree | solves / tree | wall / tree | touched | no knots | checks | redeclared | "
         "value changed | extra solves |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in allc:
        for kind in ("g", "a-read", "a-new", "a", "all"):
            t, b = agg[c][kind], agg["tree"][kind]
            P.append(f"| {c} | {kind} | {t['calls']} | {t['regions'] / max(b['regions'], 1):.4f} | "
                     f"{t['solves'] / max(b['solves'], 1):.4f} | {t['wall_ms'] / max(b['wall_ms'], 1):.3f} | {t['touched']} | "
                     f"{t['no_knots']} | {t['num_08_checks']} | {t['num_08_redeclared']} | {t['num_08_value_changed']} | "
                     f"{t['num_08_extra_solves']} |")
    P += ["", "## This addendum's walls against Part A's, on the calls VKD and VKDV reproduce", ""]
    for v in ("VKD", "VKDV"):
        ks = [k for k, c_ in calls.items() if c_["kind"] in ("g", "a-read")]
        wa = sum(calls[k]["by"][v]["wall_s"] for k in ks)
        wb = sum(calls[k]["by"][f"{v}(A)"]["wall_s"] for k in ks)
        P.append(f"- {v}: {len(ks)} calls, {wa:.1f} s here against {wb:.1f} s in Part A ({wa / wb:.3f})")
    (T / "a4_cost.md").write_text("\n".join(P) + "\n")
    (T / "calls_add.json").write_text(json.dumps({"header": hdr, "codes": allc, "calls": calls}))
    print("\n".join(L[:20]))


if __name__ == "__main__":
    main()
