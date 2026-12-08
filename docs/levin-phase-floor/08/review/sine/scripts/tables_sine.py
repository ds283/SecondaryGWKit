"""levin-phase-floor 08 Part C, the f[1] leaves (the Y calls): the tables, by state/columns_tables_sine.md, with the
verdicts of state/rule_ref48_and_topup_sine.md. New here; written after the run, from its records only (no solve).

First the checks the coordinator asked to hold before scoring (each a stop, exit 3, nothing written):
- every capture of every unit matched, every capture checked by check_sine.py, every check row ok (replay equal in every
  field, knots SHA equal, components equal, f[1] only, blob SHA equal);
- every drawn leaf: no error, reproduces (V_P, Q, delta1, delta2, r, V), K/Q re-formation equal to the census (m, K, Q),
  census check (term, D, value, declared) equal, and its call's capture checked.
Then every verdict is re-formed in exact Fractions from the hex values in the leaf records and compared with the
verdicts the leaf workers recorded (a mismatch is a stop too).

Not chosen between (the user has not ruled on deviations 10 and 11): the value returned against its declaration is
tabulated under three declarations side by side -- e'08 (the census's budget_err, the rule's), the literal
e'08 + |K - Q|, and D + |K - Q| (the census's declared_resolution) -- and K against Q with and without the noise-floor
screen (Part A's screen, the rule's item 5 (k), applied to the verdict on the final reference: "at the noise floor" iff
2 noise48_min >= ||te_K| - |te_Q|| + 2 eps).

Usage: python -B tables_sine.py      writes out/tables/tables_sine.{md,json}; refuses to overwrite
"""

import json
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov_sine import MAIN, ROOT, header_dict  # noqa: E402

fx = float.fromhex
S48 = float(np.sum(np.polynomial.legendre.leggauss(48)[1] ** 2))  # as leaf_sine.py
STRATA = ["1-4|10-20", "1-4|20-60", "1-4|60-1e3", "5-19|10-20", "5-19|20-60", "5-19|60-1e3"]
FORMS = [("e8", "decl", "e'08"), ("e8t", "decl_e8_plus_term", "e'08 + |K-Q|"),
         ("Dt", "decl_D_plus_term", "D + |K-Q|")]
PARTA_ADD = MAIN / "var/levin-phase-floor-08/measurement-add/out/tables/a2_leaves.json"  # read only
CODES = ["VKDV (T=1)", "VKDH5", "VKDH20", "VKDH60", "VKD (Q)"]


def sub_band(m):
    return "1" if m == 1 else "2-4" if m <= 4 else "5-9" if m <= 9 else "10-19"


def bound(decl, te, eps):  # v4's item 6, as leaf_sine.py
    if decl >= te + eps:
        return "bounded"
    if decl < te - eps:
        return "understates"
    return "undecided"


def kq(tk, tq, eps):  # Part A''s A2, as leaf_sine.py
    return "K closer" if tk < tq - 2 * eps else "Q closer" if tk > tq + 2 * eps else "undecided"


def g(fr):
    return "–" if fr is None else f"{float(fr):.3g}"


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if not n:
        return None
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def fs(fr):
    return None if fr is None else str(fr)


def stop(msgs):
    print("STOP: the checks do not hold; nothing written")
    for m in msgs[:50]:
        print("  " + m)
    raise SystemExit(3)


def main():
    out_md, out_js = ROOT / "out/tables/tables_sine.md", ROOT / "out/tables/tables_sine.json"
    for p in (out_md, out_js):
        if p.exists():
            raise SystemExit(f"{p} exists")
    leaf_paths = sorted((ROOT / "out/leaves").glob("b*/*.json"))
    cap_paths = sorted((ROOT / "out/captures").glob("captures_*.json"))
    chk_paths = sorted((ROOT / "out/checks").glob("check_*.json"))
    batch_paths = sorted((ROOT / "state").glob("batch_*.json"))
    inputs = [ROOT / "state/columns_tables_sine.md", ROOT / "state/rule_ref48_and_topup_sine.md",
              ROOT / "state/units_sine.json", ROOT / "out/population/population_summary.json", PARTA_ADD,
              *batch_paths, *cap_paths, *chk_paths, *leaf_paths]
    hdr = header_dict(__file__, inputs=inputs)
    bad = []

    # ---- captures and their checks
    units = json.loads((ROOT / "state/units_sine.json").read_text())["units"]
    n_unit_calls = len(units)  # the planned units (a dict by uid); fixed after out/cmd/33
    cap = Counter()
    cap_keys = set()
    for p in cap_paths:
        d = json.loads(p.read_text())
        for u in d["units"]:
            cap["units"] += 1
            cap["units done, matched all"] += u["status"] == "done" and bool(u["matched_all"])
            if not (u["status"] == "done" and u["matched_all"]):
                bad.append(f"capture unit {u['uid']} in {p.name}: {u['status']} matched_all {u['matched_all']}")
        for c in d["captures"]:
            cap["calls"] += 1
            cap["calls matched"] += bool(c.get("matched"))
            if not c.get("matched") or "path" not in c:
                bad.append(f"capture {c['unit']}#{c['index']} not matched")
            else:
                cap_keys.add((c["unit"], int(c["index"])))
    chk = Counter()
    chk_ok = {}
    replay_fields = Counter()
    for p in chk_paths:
        d = json.loads(p.read_text())
        for r in d["rows"]:
            key = (r["unit"], int(r["index"]))
            chk["rows"] += 1
            for f_, v in r["replay_equal"].items():
                replay_fields[f_] += bool(v)
            for f_ in ("blob_sha_equal", "knots_sha_equal", "components_equal", "f1_only", "ok"):
                chk[f_] += bool(r[f_])
            chk_ok[key] = bool(r["ok"]) and all(r["replay_equal"].values()) and r["blob_sha_equal"] and r[
                "knots_sha_equal"] and r["components_equal"] and r["f1_only"]
            if not chk_ok[key]:
                bad.append(f"check row {key} not ok")
    if set(chk_ok) != cap_keys:
        bad.append(f"checked calls {len(chk_ok)} != captured calls {len(cap_keys)}")

    # ---- leaves
    rows = []
    leaf_chk = Counter()
    walls = defaultdict(lambda: defaultdict(list))
    n48_eq = Counter()
    mism = Counter()
    for p in leaf_paths:
        d = json.loads(p.read_text())
        key = (d["uid"], int(d["index"]))
        if d.get("error"):
            bad.append(f"leaf {d['id']}: error {d['error']}")
            continue
        if not chk_ok.get(key):
            bad.append(f"leaf {d['id']}: its call's capture not checked")
        for grp in ("reproduction", "K_Q_check", "census_check"):
            for f_, v in d[grp].items():
                leaf_chk[f"{grp}.{f_}"] += bool(v)
                if not v:
                    bad.append(f"leaf {d['id']}: {grp}.{f_} differs")
        cen, kn = d["census"], d["knots"]
        m = kn["m"]
        K, Q = F(fx(kn["K"])), F(fx(d["levels_N"]["Q"]))
        e8, dr = F(fx(cen["budget_err"])), F(fx(cen["declared_resolution"]))
        a, b = fx(cen["start"]), fx(cen["end"])
        sig = d["ref_v4"]["sigma_hat"]
        n48 = 2 * sig * math.sqrt(S48 / 4096 * (b - a) ** 2 / (m + 1))  # as leaf_sine.py
        if "noise48_min" in d:
            n48_eq["recorded, equal"] += n48 == d["noise48_min"]
            n48_eq["recorded, differ"] += n48 != d["noise48_min"]
        else:
            n48_eq["not recorded (v4 unsettled), formed here"] += 1
        fin = d.get("final_ref")
        row = {"id": d["id"], "stratum": d["stratum"], "batch": d["batch"], "pos": d["pos"], "uid": d["uid"],
               "index": d["index"], "m": m, "sub_band": sub_band(m), "settled": bool(fin),
               "rule": fin["rule"] if fin else None, "reasons": d.get("ref48_reasons", []),
               "n48": n48.hex(), "scored_recorded": d["scored"]}
        w = d["wall_s"]
        wv4 = d["ref_v4"]["wall_s"]
        w48 = (d.get("ref48") or {}).get("wall_s", 0.0)
        walls[d["stratum"]]["main"].append(w - wv4 - w48)
        walls[d["stratum"]]["v4 (with ref48 in one_leaf)"].append(wv4)
        walls[d["stratum"]]["ref48 (rule)"].append(w48)
        walls[d["stratum"]]["leaf"].append(w)
        if fin:
            R, eps = F(fx(fin["ref"])), F(fx(fin["eps"]))
            tk, tq = abs(K - R), abs(Q - R)
            v_is_K = m >= 5
            tv, to = (tk, tq) if v_is_K else (tq, tk)
            plain = kq(tk, tq, eps)
            floor_kq = F(2.0 * n48) >= abs(tk - tq) + 2 * eps
            screened = "at the noise floor" if floor_kq else plain
            if K == Q:
                ret, ret_s = "same", "same"
            else:
                ret = "closer" if tv < to - 2 * eps else "farther" if tv > to + 2 * eps else "undecided"
                ret_s = "at the noise floor" if floor_kq else ret
            row.update({"K_vs_Q": plain, "K_vs_Q_screened": screened, "returned": "K" if v_is_K else "Q",
                        "returned_vs_other": ret, "returned_vs_other_screened": ret_s,
                        "te_K": fs(tk), "te_Q": fs(tq), "te_v": fs(tv), "eps": fs(eps)})
            rec = d["verdicts"]
            for f_ in ("K_vs_Q", "returned_vs_other"):
                if rec[f_] != row[f_]:
                    mism[f_] += 1
                    bad.append(f"leaf {d['id']}: {f_} re-formed {row[f_]} recorded {rec[f_]}")
            for tag, recf, _ in FORMS:
                decl = {"e8": e8, "e8t": e8 + abs(K - Q), "Dt": dr}[tag]
                vd = bound(decl, tv, eps)
                if rec[recf] != vd:
                    mism[recf] += 1
                    bad.append(f"leaf {d['id']}: {recf} re-formed {vd} recorded {rec[recf]}")
                row[f"decl_{tag}"] = vd
                row[f"te_over_{tag}"] = fs(tv / decl)
                row[f"eps_over_{tag}"] = fs(eps / decl)
                row[f"floor_{tag}"] = F(n48) >= abs(decl - tv) + eps
            row["scored"] = row["decl_e8"] in ("bounded", "understates")
            if row["scored"] != d["scored"]:
                bad.append(f"leaf {d['id']}: scored re-formed {row['scored']} recorded {d['scored']}")
        rows.append(row)
    if bad:
        stop(bad)

    # ---- tables
    L = []
    J = {"header": hdr, "checks": {}, "T0": {}, "T1": {}, "T2": {}, "T2_settled": {}, "T3": {}, "T4": {},
         "leaves": rows}
    P = L.append
    P("# levin-phase-floor 08 Part C, the f[1] leaves (the Y calls; the prompt's \"sine component\"): the tables")
    P("")
    P(f"Written {hdr['written']} by `scripts/tables_sine.py` from the run `levin-phase-floor-08-sine-run-20261207T092949`'s "
      f"records ({len(rows)} leaf records, {len(cap_paths)} capture manifests, {len(chk_paths)} check records); "
      "columns as `state/columns_tables_sine.md` (SHA-256 a341c558…), verdicts as `state/rule_ref48_and_topup_sine.md` "
      "(29ae2979…). Every verdict re-formed here in exact `Fraction`s from the records' hex values and found equal to "
      "the one the leaf worker recorded. Ratios printed to 3 significant figures; exact in the JSON.")
    P("")
    P("**Two readings not yet ruled on are tabulated side by side, not chosen between:** the declaration the value "
      "returned is held to (deviation 10: e′₀₈, the census's `budget_err`, which the rule scores; the literal "
      "e′₀₈ + |K − Q|; and D + |K − Q|, the census's `declared_resolution`), and K against Q with and without the "
      "noise-floor screen (deviation 11's screen, Part A's, applied to the verdict on the final reference: "
      "\"at the noise floor\" iff 2 noise48_min ≥ ||te_K| − |te_Q|| + 2 eps). \"Scored\" is the rule's: settled and "
      "decided against e′₀₈; T2-all gives each form on every settled leaf, so a reading under another form does not "
      "depend on the e′₀₈ scoring.")
    P("")

    # T0
    P("## T0 — the accounting, per stratum and batch (every drawn leaf)")
    P("")
    P("Undecided = settled and the declaration verdict (against e′₀₈) undecided; of them, eps/decl above 10 and 10³, "
      "and at the noise floor (noise48_min ≥ |decl − |te_v|| + eps). Rule: the final reference "
      "(v4 / ref48 / ref48 inside `one_leaf` where v4 did not settle / v4 where ref48 moved at 2,048).")
    P("")
    P("| stratum | batch | drawn | not reproduced | K/Q differ | error | not settled | settled | rule v4 / ref48 / "
      "ref48 in one_leaf / v4 (ref48 moving) | undecided (eps/decl > 10, > 10³, at the noise floor) | scored | "
      "bounded | understates |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")

    def t0(sel):
        c = Counter()
        for r in sel:
            c["drawn"] += 1
            c["settled"] += r["settled"]
            c["not settled"] += not r["settled"]
            if r["settled"]:
                c["rule " + r["rule"]] += 1
                if r["decl_e8"] == "undecided":
                    c["undecided"] += 1
                    eo = F(r["eps_over_e8"])
                    c["und eps/decl>10"] += eo > 10
                    c["und eps/decl>1e3"] += eo > 1000
                    c["und floor"] += r["floor_e8"]
                c["scored"] += r["scored"]
                c["decl " + r["decl_e8"]] += 1  # fixed after out/cmd/33b: was c[r["decl_e8"]], which counted undecided twice
        return c

    for s in STRATA + ["all"]:
        ss = [r for r in rows if s == "all" or r["stratum"] == s]
        for bt in sorted({r["batch"] for r in ss}) + ["all"]:
            sel = [r for r in ss if bt == "all" or r["batch"] == bt]
            if bt == "all" and len({r["batch"] for r in ss}) == 1 and s != "all":
                continue
            c = t0(sel)
            J["T0"][f"{s}|{bt}"] = dict(c)
            P(f"| {s} | {bt} | {c['drawn']} | 0 | 0 | 0 | {c['not settled']} | {c['settled']} | "
              f"{c['rule v4']} / {c['rule ref48']} / {c['rule ref48 (in one_leaf)']} / "
              f"{c['rule v4 (ref48 moving at 2048)']} | {c['undecided']} ({c['und eps/decl>10']}, "
              f"{c['und eps/decl>1e3']}, {c['und floor']}) | {c['scored']} | {c['decl bounded']} | {c['decl understates']} |")
    P("")
    P("Batches by the rule's top-up (`state/batch_2.json`, `state/batch_3.json`, decided inside the run): batch 2 drawn "
      "for 1-4|60-1e3 (2 scored of 48) and 5-19|60-1e3 (6 of 48); 1-4|20-60 had 43 scored of 48 and was not topped "
      "up. Batch 3 drew nothing: after batch 2, 1-4|60-1e3 had 6 scored of 144 (4.2 %) and 5-19|60-1e3 14 of 144 "
      "(9.7 %), both below 10 %. Both strata end below 40 scored (reported here with their counts, as the rule says).")
    P("")

    # T1
    def t1_counts(sel):
        c = Counter()
        for r in sel:
            c["n"] += 1
            c["kq " + r["K_vs_Q"]] += 1
            c["kqs " + r["K_vs_Q_screened"]] += 1
            c["ret " + r["returned"]] += 1
            c["rvo " + r["returned_vs_other"]] += 1
            c["rvos " + r["returned_vs_other_screened"]] += 1
        return c

    def t1_line(label, knots, c):
        return (f"| {label} | {knots} | {c['n']} | {c['kq K closer']} / {c['kq Q closer']} / {c['kq undecided']} | "
                f"{c['kqs K closer']} / {c['kqs Q closer']} / {c['kqs undecided']} / {c['kqs at the noise floor']} | "
                f"{'K' if c['ret K'] and not c['ret Q'] else 'Q' if c['ret Q'] and not c['ret K'] else 'K ' + str(c['ret K']) + ', Q ' + str(c['ret Q'])} | "
                f"{c['rvo same']} / {c['rvo closer']} / {c['rvo farther']} / {c['rvo undecided']} | "
                f"{c['rvos same']} / {c['rvos closer']} / {c['rvos farther']} / {c['rvos undecided']} / "
                f"{c['rvos at the noise floor']} |")

    for which, pred, title in (("settled", lambda r: r["settled"], "settled leaves"),
                               ("scored", lambda r: r["settled"] and r["scored"], "scored leaves (against e′₀₈)")):
        P(f"## T1 — A2 at leaf level: K against Q, {title}")
        P("")
        P("Without the screen: decided where the two errors differ by more than 2 eps (A2). With the screen: \"at the "
          "noise floor\" where 2 noise48_min ≥ ||te_K| − |te_Q|| + 2 eps, else as without. The value returned is K at "
          "m ≥ 5, Q at 1–4 (VKDH5).")
        P("")
        P("| stratum | knots | n | K closer / Q closer / undecided | screened: K closer / Q closer / undecided / at the "
          "noise floor | value returned | returned against the other: same / closer / farther / undecided | screened: "
          "same / closer / farther / undecided / at the noise floor |")
        P("|---|---|---|---|---|---|---|---|")
        for s in STRATA:
            sel = [r for r in rows if r["stratum"] == s and pred(r)]
            c = t1_counts(sel)
            J["T1"][f"{which}|{s}|all"] = dict(c)
            P(t1_line(s, "all", c))
            for sb in ("1", "2-4", "5-9", "10-19"):
                ss = [r for r in sel if r["sub_band"] == sb]
                if ss:
                    c = t1_counts(ss)
                    J["T1"][f"{which}|{s}|{sb}"] = dict(c)
                    P(t1_line(s, sb, c))
        P("")
        P("By knot count, the strata pooled (A2's rows; the strata are sampled unequally, so these pool unweighted "
          "draws):")
        P("")
        P("| strata | knots | n | K closer / Q closer / undecided | screened: K closer / Q closer / undecided / at the "
          "noise floor | value returned | returned against the other | screened |")
        P("|---|---|---|---|---|---|---|---|")
        for sb in ("1", "2-4", "5-9", "10-19", "all"):
            sel = [r for r in rows if pred(r) and (sb == "all" or r["sub_band"] == sb)]
            c = t1_counts(sel)
            J["T1"][f"{which}|pooled|{sb}"] = dict(c)
            P(t1_line("pooled", sb, c))
        P("")

    # T2
    def worst(sel, tag):
        dec = [r for r in sel if r[f"decl_{tag}"] in ("bounded", "understates")]
        if not dec:
            return None, None, None
        w = max(dec, key=lambda r: F(r[f"te_over_{tag}"]))
        return F(w[f"te_over_{tag}"]), w, median([F(r[f"te_over_{tag}"]) for r in dec])

    P("## T2 — the value returned against its declaration, per stratum (scored leaves, as fixed)")
    P("")
    P("| stratum | scored | bounded | understates | largest decided |te|/decl (leaf, knots) | median |te|/decl | beside: "
      "against e′₀₈ + |K − Q| (bounded / understates / undecided; largest) | beside: against D + |K − Q| (bounded / "
      "understates / undecided; largest) |")
    P("|---|---|---|---|---|---|---|---|---|")
    for s in STRATA + ["all"]:
        sel = [r for r in rows if r["settled"] and r["scored"] and (s == "all" or r["stratum"] == s)]
        c = Counter(r["decl_e8"] for r in sel)
        wv, wr, med = worst(sel, "e8")
        side = {}
        for tag in ("e8t", "Dt"):
            cc = Counter(r[f"decl_{tag}"] for r in sel)
            wv2, wr2, med2 = worst(sel, tag)
            side[tag] = {"counts": dict(cc), "largest": fs(wv2), "largest_leaf": wr2["id"] if wr2 else None,
                         "median": fs(med2)}
        J["T2"][s] = {"scored": len(sel), "counts": dict(c), "largest": fs(wv),
                      "largest_leaf": wr["id"] if wr else None, "median": fs(med), "beside": side}
        P(f"| {s} | {len(sel)} | {c['bounded']} | {c['understates']} | "
          f"{g(wv)} ({wr['id'] if wr else '–'}, {wr['m'] if wr else '–'}) | {g(med)} | "
          + " | ".join(f"{side[t]['counts'].get('bounded', 0)} / {side[t]['counts'].get('understates', 0)} / "
                       f"{side[t]['counts'].get('undecided', 0)}; {g(F(side[t]['largest']) if side[t]['largest'] else None)}"
                       for t in ("e8t", "Dt")) + " |")
    P("")
    P("## T2-all — the same, every settled leaf, each declaration on its own (not one of the fixed tables; added so that "
      "no form's reading depends on the e′₀₈ scoring)")
    P("")
    P("Per form: bounded / understates / undecided (of the undecided: eps/decl > 10, > 10³, at the noise floor); the "
      "largest decided |te|/decl (leaf, knots); the median over the decided.")
    P("")
    P("| stratum | settled | " + " | ".join(f"against {lab}" for _, _, lab in FORMS) + " |")
    P("|---|---|" + "---|" * len(FORMS))
    for s in STRATA + ["all"]:
        sel = [r for r in rows if r["settled"] and (s == "all" or r["stratum"] == s)]
        cells = []
        J["T2_settled"][s] = {"settled": len(sel)}
        for tag, _, lab in FORMS:
            c = Counter(r[f"decl_{tag}"] for r in sel)
            und = [r for r in sel if r[f"decl_{tag}"] == "undecided"]
            e10 = sum(F(r[f"eps_over_{tag}"]) > 10 for r in und)
            e3 = sum(F(r[f"eps_over_{tag}"]) > 1000 for r in und)
            fl = sum(r[f"floor_{tag}"] for r in und)
            wv, wr, med = worst(sel, tag)
            J["T2_settled"][s][tag] = {"counts": dict(c), "undecided_eps_over_decl_gt_10": e10,
                                       "undecided_eps_over_decl_gt_1e3": e3, "undecided_at_noise_floor": fl,
                                       "largest": fs(wv), "largest_leaf": wr["id"] if wr else None,
                                       "largest_m": wr["m"] if wr else None, "median": fs(med)}
            cells.append(f"{c['bounded']} / {c['understates']} / {c['undecided']} ({e10}, {e3}, {fl}); "
                         f"{g(wv)} ({wr['id'] if wr else '–'}, {wr['m'] if wr else '–'}); median {g(med)}")
        P(f"| {s} | {len(sel)} | " + " | ".join(cells) + " |")
    P("")

    # T3
    pop = json.loads((ROOT / "out/population/population_summary.json").read_text())
    lv = pop["leaves_by_cls_kband_vband_rtol"]
    P("## T3 — beside it, for comparison (existing records; no new solve)")
    P("")
    P("### The population: returned trusted Levin leaves over ≥ 1 knot, f[0] (J calls) against f[1] (Y calls), both "
      "rtols (`out/population/population_summary.json`)")
    P("")
    P("| knots | V/π | f[0] 1e-7 | f[0] 1e-8 | f[0] both | f[1] 1e-7 | f[1] 1e-8 | f[1] both | f[1] drawn here |")
    P("|---|---|---|---|---|---|---|---|---|")
    drawn = Counter(r["stratum"] for r in rows)
    for kb in ("1-4", "5-19"):
        for vb in ("10-20", "20-60", "60-1e3", ">=1e3"):
            vals = {(c_, rt): lv.get(f"{c_}|{kb}|{vb}|{rt}", 0) for c_ in ("f0", "f1") for rt in ("1e-07", "1e-08")}
            J["T3"].setdefault("population", {})[f"{kb}|{vb}"] = {f"{k[0]}|{k[1]}": v for k, v in vals.items()}
            dr_ = drawn.get(f"{kb}|{vb}", 0) if vb != ">=1e3" else "not sampled"
            P(f"| {kb} | {vb} | {vals[('f0', '1e-07')]:,} | {vals[('f0', '1e-08')]:,} | "
              f"{vals[('f0', '1e-07')] + vals[('f0', '1e-08')]:,} | {vals[('f1', '1e-07')]:,} | "
              f"{vals[('f1', '1e-08')]:,} | {vals[('f1', '1e-07')] + vals[('f1', '1e-08')]:,} | {dr_} |")
    n_ge = sum(lv.get(f"f1|{kb}|>=1e3|{rt}", 0) for kb in ("1-4", "5-19") for rt in ("1e-07", "1e-08"))
    J["T3"]["f1_ge_1e3_counted_not_sampled"] = n_ge
    P("")
    P(f"f[1] leaves at V/π ≥ 10³, counted and not sampled: {n_ge:,}.")
    P("")
    A = json.loads(PARTA_ADD.read_text())
    P("### Part A's B-M results by the same bands (Part A″'s `out/tables/a2_leaves.json`, sample group; read only)")
    P("")
    P("Regrouped by Part A's stratum (knot band | kind | V/π band; g = generic, a = the f[0] analytic leaves). K against "
      "Q as Part A″'s A2 (2 eps, no screen); the value each code returns against Part A″'s e′ + |K − Q| (07d's e′), "
      "bounded / understates / undecided. Part A's leaves without K are not in its leaf list: "
      + ", ".join(f"{k} {v}" for k, v in A["excluded"].items()) + " (the J/Y leaves of its `unread|a|*` strata among "
      "\"no K (unread)\").")
    P("")
    P("| Part A stratum | n | K closer / Q closer / undecided | " + " | ".join(CODES) + " |")
    P("|---|---|---|" + "---|" * len(CODES))
    grp = defaultdict(list)
    for lf in A["leaves"]:
        if lf["group"] == "sample":
            grp[lf["id"].split("#")[0]].append(lf)

    def kb_order(k):
        kb, kind, vb = k.split("|")
        return (["1-4", "5-19", "20-59", "60+"].index(kb), kind, ["10-20", "20-60", "60-1e3"].index(vb))

    for k in sorted(grp, key=kb_order):
        sel = grp[k]
        c = Counter(lf["K_vs_Q"] for lf in sel)
        cells = []
        J["T3"].setdefault("partA", {})[k] = {"n": len(sel), "K_vs_Q": dict(c)}
        for code in CODES:
            cc = Counter(lf["returns"][code]["decl"] for lf in sel)
            J["T3"]["partA"][k][code] = dict(cc)
            cells.append(f"{cc['bounded']} / {cc['understates']} / {cc['undecided']}")
        P(f"| {k} | {len(sel)} | {c['K closer']} / {c['Q closer']} / {c['undecided']} | " + " | ".join(cells) + " |")
    P("")

    # T4
    P("## T4 — the reproduction and checks")
    P("")
    P(f"Captures: {cap['units']} units ({cap['units done, matched all']} done with every call matched); "
      f"{cap['calls']} calls captured, {cap['calls matched']} matched. Check rows: {chk['rows']} (every captured call); "
      f"blob SHA equal {chk['blob_sha_equal']}, knots SHA equal {chk['knots_sha_equal']}, components equal "
      f"{chk['components_equal']}, f[1] only {chk['f1_only']}, ok {chk['ok']}. Replay equal to the census, per field: "
      + ", ".join(f"{k} {v}" for k, v in sorted(replay_fields.items())) + ".")
    P("")
    P(f"Leaves ({len(rows)}): equal / differ per field — "
      + ", ".join(f"{k} {v} / {len(rows) - v}" for k, v in sorted(leaf_chk.items())) + ".")
    P("")
    P(f"noise48_min re-formed here against the leaf's record: {dict(n48_eq)}. Verdicts re-formed in Fractions against "
      f"the recorded: {sum(mism.values())} differ.")
    P("")
    P("Wall per leaf, seconds (mean / median / max): main = leaf − v4 − ref48 (the levels and the knot re-solve); v4 "
      "includes ref48 read inside `one_leaf` where v4 did not settle; ref48 = the rule's read.")
    P("")
    P("| stratum | leaves | main | v4 | ref48 | leaf |")
    P("|---|---|---|---|---|---|")
    for s in STRATA:
        ws = walls[s]
        cells = []
        for k in ("main", "v4 (with ref48 in one_leaf)", "ref48 (rule)", "leaf"):
            x = ws[k]
            cells.append(f"{np.mean(x):.1f} / {np.median(x):.1f} / {max(x):.1f}")
        J["T4"].setdefault("walls", {})[s] = {k: {"mean": float(np.mean(v)), "median": float(np.median(v)),
                                                  "max": float(max(v))} for k, v in ws.items()}
        P(f"| {s} | {len(ws['leaf'])} | " + " | ".join(cells) + " |")
    P("")
    J["checks"] = {"captures": dict(cap), "check_rows": dict(chk), "replay_fields": dict(replay_fields),
                   "leaf_fields": dict(leaf_chk), "noise48_min": dict(n48_eq), "verdict_mismatch": dict(mism),
                   "n_capture_manifests": len(cap_paths), "n_check_records": len(chk_paths),
                   "n_units_in_plan": n_unit_calls}
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(L) + "\n")
    out_js.write_text(json.dumps(J, indent=1) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
