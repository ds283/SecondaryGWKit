"""08 Part A's stop: on the scored referenced calls, is VKDV's value (K returned) closer to the reference than VKD's
(Q returned, the same declaration)? Run on the Mac Studio from stdin in out/tables/ (reads t4_variants.json, kept
there). |v - ref| = ratio * abserr; decided where the two errors differ by more than twice the reference's spread."""
import collections
import json

d = json.load(open("t4_variants.json"))["calls"]
fx = float.fromhex
tab = collections.Counter()
rows = []
for k, v in d.items():
    if not v.get("scored"):
        continue
    b = v["by"]
    sp = v["spread"] or 0.0
    e = {n: b[n]["ratio"] * fx(b[n]["abserr"]) for n in ("tree", "VKD", "VKDV")}
    if fx(b["VKDV"]["value"]) == fx(b["VKD"]["value"]):
        c = "same value"
    elif e["VKDV"] < e["VKD"] - 2 * sp:
        c = "VKDV closer"
    elif e["VKDV"] > e["VKD"] + 2 * sp:
        c = "VKDV farther"
    else:
        c = "undecided"
    tab[(v["kind"], c)] += 1
    if c == "VKDV farther":
        rows.append((e["VKDV"] / max(e["VKD"], 1e-300), v["name"], b["VKDV"]["ratio"], b["VKD"]["ratio"], b["tree"]["ratio"]))
for k in sorted(tab):
    print(k, tab[k])
print("VKDV farther: error VKDV/VKD, then |v-ref|/abserr under VKDV, VKD, 07d's code:")
for r in sorted(rows, reverse=True)[:12]:
    print("  %.3g  %s  %.3g %.3g %.3g" % r)
